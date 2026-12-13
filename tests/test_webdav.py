from __future__ import annotations

import os
import random
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from clatterdrive.audio import HDDAudioEngine
from clatterdrive.audio.workload import expand_workload_event
from clatterdrive.storage_events import CompositeStorageEventSink, StorageEventRecorder
from tests.helpers import _assert_provider_tree_matches_disk, _list_disk_tree, _request, _run_test_server, _wav_metrics

def test_webdav_end_to_end_directory_lifecycle(tmp_path: Path) -> None:
    backing = tmp_path / "backing"
    backing.mkdir()

    with _run_test_server(backing) as (base_url, provider):
        status, _, _ = _request(base_url, "MKCOL", "/docs")
        assert status == 201

        status, _, _ = _request(base_url, "PUT", "/docs/empty.txt", b"")
        assert status in (200, 201, 204)

        status, _, _ = _request(base_url, "PUT", "/docs/data.txt", b"hello world")
        assert status in (200, 201, 204)

        status, body, _ = _request(base_url, "GET", "/docs/data.txt")
        assert status == 200
        assert body == b"hello world"
        assert provider.vhdd.fs.files["/docs/data.txt"].size == len(b"hello world")

        status, body, _ = _request(base_url, "PROPFIND", "/docs", headers={"Depth": "1"})
        assert status == 207
        assert b"data.txt" in body
        assert b"empty.txt" in body
        assert "/docs" in provider.vhdd.fs.directories
        assert "/docs/empty.txt" in provider.vhdd.fs.files

        status, _, _ = _request(
            base_url,
            "MOVE",
            "/docs",
            headers={"Destination": f"{base_url}/archive", "Overwrite": "T"},
        )
        assert status in (201, 204)
        assert "/archive" in provider.vhdd.fs.directories
        assert "/archive/data.txt" in provider.vhdd.fs.files

        status, body, _ = _request(base_url, "GET", "/archive/data.txt")
        assert status == 200
        assert body == b"hello world"

        status, _, _ = _request(base_url, "DELETE", "/archive")
        assert status == 204
        assert "/archive" not in provider.vhdd.fs.directories
        assert "/archive/data.txt" not in provider.vhdd.fs.files
        _assert_provider_tree_matches_disk(provider, backing)


def test_webdav_empty_overwrite_emits_modeled_truncate_io(tmp_path: Path) -> None:
    backing = tmp_path / "backing"
    backing.mkdir()
    recorder = StorageEventRecorder()

    with _run_test_server(backing, event_sink=recorder) as (base_url, provider):
        status, _, _ = _request(base_url, "PUT", "/overwrite.bin", b"x" * 32768)
        assert status in (200, 201, 204)
        provider.vhdd.sync_all()
        recorder.clear()

        status, _, _ = _request(base_url, "PUT", "/overwrite.bin", b"")

        assert status in (200, 201, 204)
        assert provider.vhdd.fs.files["/overwrite.bin"].size == 0
        assert any(event.is_flush for event in recorder.snapshot())


def test_webdav_operations_emit_renderable_audio_events(tmp_path: Path) -> None:
    backing = tmp_path / "backing"
    backing.mkdir()
    tee_path = tmp_path / "webdav-audio.wav"
    audio = HDDAudioEngine(seed=0, tee_path=str(tee_path))
    recorder = StorageEventRecorder()
    event_sink = CompositeStorageEventSink([audio, recorder])

    try:
        with _run_test_server(backing, event_sink=event_sink) as (base_url, provider):
            status, _, _ = _request(base_url, "MKCOL", "/audio")
            assert status == 201

            payload = bytes(range(256)) * 512
            status, _, _ = _request(base_url, "PUT", "/audio/upload.bin", payload)
            assert status in (200, 201, 204)

            status, body, _ = _request(base_url, "GET", "/audio/upload.bin")
            assert status == 200
            assert body == payload

            status, propfind_body, _ = _request(base_url, "PROPFIND", "/audio", headers={"Depth": "1"})
            assert status == 207
            assert b"upload.bin" in propfind_body

            provider.vhdd.sync_all()

        for _ in range(32):
            audio.render_chunk(audio.chunk_size)
    finally:
        audio.stop()

    events = recorder.snapshot()
    assert events
    assert any(event.op_kind == "data" for event in events)
    assert any(event.op_kind in {"metadata", "journal"} for event in events)
    rms, peak = _wav_metrics(tee_path)
    assert rms > 0.0005
    assert peak > 0.002


def test_webdav_workload_shape_reaches_audio_event_trace(tmp_path: Path) -> None:
    backing = tmp_path / "backing"
    backing.mkdir()
    tee_path = tmp_path / "webdav-workload-shape.wav"
    audio = HDDAudioEngine(seed=1, tee_path=str(tee_path))
    recorder = StorageEventRecorder()
    event_sink = CompositeStorageEventSink([audio, recorder])

    try:
        with _run_test_server(backing, event_sink=event_sink) as (base_url, provider):
            status, _, _ = _request(base_url, "MKCOL", "/shape")
            assert status == 201

            status, _, _ = _request(base_url, "PUT", "/shape/large.bin", b"L" * (128 * 1024))
            assert status in (200, 201, 204)

            # The server can batch the upload into several commands, each of
            # which can cross a track. Check every block before other uploads
            # can contribute unrelated writeback events to the trace.
            provider.vhdd.sync_all()
            extents = provider.vhdd.fs.files["/shape/large.bin"].extents
            expected = sorted(block for _, start, count in extents for block in range(start, start + count))
            recorded: list[int] = []
            for event in recorder.snapshot():
                if event.writing and event.op_kind in {"data", "writeback"}:
                    assert event.media_lba is not None
                    assert event.transfer_ms > 0
                    recorded.extend(range(event.media_lba, event.media_lba + event.block_count))
            assert len(expected) == 32
            assert sorted(recorded) == expected

            status, _, _ = _request(base_url, "MKCOL", "/shape/small")
            assert status == 201
            for index in range(16):
                status, _, _ = _request(base_url, "PUT", f"/shape/small/file-{index:02d}.bin", b"s" * 1024)
                assert status in (200, 201, 204)

            status, _, _ = _request(base_url, "MKCOL", "/shape/frag")
            assert status == 201
            for index in range(10):
                status, _, _ = _request(base_url, "PUT", f"/shape/frag/filler-{index:02d}.bin", b"f" * 4096)
                assert status in (200, 201, 204)
            for index in range(0, 10, 2):
                status, _, _ = _request(base_url, "DELETE", f"/shape/frag/filler-{index:02d}.bin")
                assert status == 204
            status, _, _ = _request(base_url, "PUT", "/shape/frag/fragmented.bin", b"x" * (6 * 4096))
            assert status in (200, 201, 204)
            status, body, _ = _request(base_url, "GET", "/shape/frag/fragmented.bin")
            assert status == 200
            assert body == b"x" * (6 * 4096)

            status, _, _ = _request(base_url, "MKCOL", "/shape/list")
            assert status == 201
            for index in range(96):
                status, _, _ = _request(base_url, "PUT", f"/shape/list/entry-{index:03d}.txt", b"l")
                assert status in (200, 201, 204)
            status, propfind_body, _ = _request(base_url, "PROPFIND", "/shape/list", headers={"Depth": "1"})
            assert status == 207
            assert b"entry-095.txt" in propfind_body

            provider.vhdd.sync_all()

        for _ in range(64):
            audio.render_chunk(audio.chunk_size)
    finally:
        audio.stop()

    events = recorder.snapshot()
    metadata_events = [event for event in events if event.op_kind in {"journal", "metadata"}]
    assert len(metadata_events) >= 16
    assert max(event.transfer_ms for event in events) > 0.0
    assert max(event.directory_entry_count for event in events) >= 96
    assert max(event.fragmentation_score for event in events) > 1
    expanded_count = sum(len(expand_workload_event(event, audio.fs)) for event in events)
    # Extent operations already describe the physical workload. Audio must not
    # multiply them into invented seeks or transfers.
    assert expanded_count == len(events)
    rms, peak = _wav_metrics(tee_path)
    assert rms > 0.0005
    assert peak > 0.002


def test_webdav_copy_file_and_directory_tree(tmp_path: Path) -> None:
    backing = tmp_path / "backing"
    backing.mkdir()

    with _run_test_server(backing) as (base_url, provider):
        status, _, _ = _request(base_url, "MKCOL", "/docs")
        assert status == 201

        status, _, _ = _request(base_url, "MKCOL", "/docs/subdir")
        assert status == 201

        payload = b"a" * (256 * 1024)
        status, _, _ = _request(base_url, "PUT", "/docs/subdir/source.bin", payload)
        assert status in (200, 201, 204)

        status, _, _ = _request(
            base_url,
            "COPY",
            "/docs/subdir/source.bin",
            headers={"Destination": f"{base_url}/docs/subdir/source-copy.bin", "Overwrite": "T"},
        )
        assert status in (201, 204)
        assert "/docs/subdir/source-copy.bin" in provider.vhdd.fs.files
        assert provider.vhdd.fs.files["/docs/subdir/source-copy.bin"].size == len(payload)

        status, body, _ = _request(base_url, "GET", "/docs/subdir/source-copy.bin")
        assert status == 200
        assert body == payload

        status, _, _ = _request(
            base_url,
            "COPY",
            "/docs",
            headers={"Destination": f"{base_url}/docs-copy", "Depth": "infinity", "Overwrite": "T"},
        )
        assert status in (201, 204)
        assert "/docs-copy" in provider.vhdd.fs.directories
        assert "/docs-copy/subdir" in provider.vhdd.fs.directories
        assert "/docs-copy/subdir/source.bin" in provider.vhdd.fs.files
        assert "/docs-copy/subdir/source-copy.bin" in provider.vhdd.fs.files

        status, body, _ = _request(base_url, "GET", "/docs-copy/subdir/source-copy.bin")
        assert status == 200
        assert body == payload
        _assert_provider_tree_matches_disk(provider, backing)

def test_webdav_overwrite_copy_updates_simulated_tree(tmp_path: Path) -> None:
    backing = tmp_path / "backing"
    backing.mkdir()

    with _run_test_server(backing) as (base_url, provider):
        _request(base_url, "MKCOL", "/src")
        _request(base_url, "MKCOL", "/dst")
        _request(base_url, "PUT", "/src/data.bin", b"s" * 8192)
        _request(base_url, "PUT", "/dst/data.bin", b"d" * 4096)

        status, _, _ = _request(
            base_url,
            "COPY",
            "/src/data.bin",
            headers={"Destination": f"{base_url}/dst/data.bin", "Overwrite": "T"},
        )
        assert status in (201, 204)

        status, body, _ = _request(base_url, "GET", "/dst/data.bin")
        assert status == 200
        assert body == b"s" * 8192
        assert provider.vhdd.fs.files["/dst/data.bin"].size == 8192
        _assert_provider_tree_matches_disk(provider, backing)

def test_webdav_move_overwrite_updates_simulated_tree(tmp_path: Path) -> None:
    backing = tmp_path / "backing"
    backing.mkdir()

    with _run_test_server(backing) as (base_url, provider):
        _request(base_url, "MKCOL", "/src")
        _request(base_url, "MKCOL", "/dst")
        _request(base_url, "PUT", "/src/data.bin", b"m" * 12288)
        _request(base_url, "PUT", "/dst/data.bin", b"z" * 2048)

        status, _, _ = _request(
            base_url,
            "MOVE",
            "/src/data.bin",
            headers={"Destination": f"{base_url}/dst/data.bin", "Overwrite": "T"},
        )
        assert status in (201, 204)

        status, body, _ = _request(base_url, "GET", "/dst/data.bin")
        assert status == 200
        assert body == b"m" * 12288
        assert "/src/data.bin" not in provider.vhdd.fs.files
        assert provider.vhdd.fs.files["/dst/data.bin"].size == 12288
        _assert_provider_tree_matches_disk(provider, backing)

def test_webdav_directory_copy_over_existing_tree_removes_stale_entries(tmp_path: Path) -> None:
    backing = tmp_path / "backing"
    backing.mkdir()

    with _run_test_server(backing) as (base_url, provider):
        _request(base_url, "MKCOL", "/src")
        _request(base_url, "MKCOL", "/src/sub")
        _request(base_url, "PUT", "/src/sub/fresh.bin", b"fresh")

        _request(base_url, "MKCOL", "/dst")
        _request(base_url, "MKCOL", "/dst/sub")
        _request(base_url, "PUT", "/dst/sub/stale.bin", b"stale")
        _request(base_url, "PUT", "/dst/old.bin", b"old")

        status, _, _ = _request(
            base_url,
            "COPY",
            "/src",
            headers={"Destination": f"{base_url}/dst", "Depth": "infinity", "Overwrite": "T"},
        )
        assert status in (201, 204)

        assert "/dst/sub/fresh.bin" in provider.vhdd.fs.files
        assert "/dst/sub/stale.bin" not in provider.vhdd.fs.files
        assert "/dst/old.bin" not in provider.vhdd.fs.files

        status, body, _ = _request(base_url, "GET", "/dst/sub/fresh.bin")
        assert status == 200
        assert body == b"fresh"
        _assert_provider_tree_matches_disk(provider, backing)

@pytest.mark.parametrize("method", ["MOVE", "COPY"])
def test_collection_replacement_preserves_properties_and_replaces_types(tmp_path: Path, method: str) -> None:
    backing = tmp_path / "backing"
    backing.mkdir()
    with _run_test_server(backing) as (url, provider):
        for path in ("/src", "/src/dir", "/old%20tree", "/old%20tree/file"):
            assert _request(url, "MKCOL", path)[0] == 201
        for path in ("/src/dir/child", "/src/file", "/old%20tree/dir", "/old%20tree/file/stale"):
            assert _request(url, "PUT", path, path.encode())[0] in (200, 201, 204)
        props = provider.prop_manager
        props.write_property("/src/", "tag", b"root")
        props.write_property("/src/dir/child", "tag", b"child")
        props.write_property("/old%20tree/file/stale", "tag", b"stale")
        props.write_property("/src-neighbor", "tag", b"neighbor")
        status, body, _ = _request(
            url, method, "/src", headers={"Destination": f"{url}/old%20tree", "Overwrite": "T"},
        )
        assert status in (201, 204), body
        assert (backing / "old tree" / "dir" / "child").read_bytes() == b"/src/dir/child"
        assert (backing / "old tree" / "file").read_bytes() == b"/src/file"
        assert props.get_property("/old%20tree/", "tag") == b"root"
        assert props.get_property("/old%20tree/dir/child", "tag") == b"child"
        assert props.get_property("/old%20tree/file/stale", "tag") is None
        assert props.get_property("/src-neighbor", "tag") == b"neighbor"
        assert props.get_property("/src/dir/child", "tag") == (b"child" if method == "COPY" else None)
        _assert_provider_tree_matches_disk(provider, backing)
        assert _request(url, "DELETE", "/old%20tree")[0] in (200, 204)
        assert props.get_property("/old%20tree/dir/child", "tag") is None
        _assert_provider_tree_matches_disk(provider, backing)


def test_failed_directory_move_restores_displaced_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from clatterdrive.webdav.provider import _replace_backing_path

    source = tmp_path / "left"
    destination = tmp_path / "right"
    source.mkdir()
    destination.mkdir()
    (destination / "saved").write_bytes(b"preserved")
    replace = os.replace

    def fail_source_move(src: str, dest: str) -> None:
        if src == str(source):
            raise PermissionError("busy")
        replace(src, dest)

    monkeypatch.setattr(os, "replace", fail_source_move)
    with pytest.raises(PermissionError, match="busy"):
        _replace_backing_path(str(source), str(destination))
    assert (destination / "saved").read_bytes() == b"preserved"
    assert set(tmp_path.iterdir()) == {source, destination}


def test_file_copy_cannot_replace_its_own_parent(tmp_path: Path) -> None:
    backing = tmp_path / "backing"
    backing.mkdir()
    with _run_test_server(backing) as (url, provider):
        assert _request(url, "MKCOL", "/folder")[0] == 201
        assert _request(url, "PUT", "/folder/file", b"original")[0] == 201
        status, _, _ = _request(
            url, "COPY", "/folder/file", headers={"Destination": f"{url}/folder", "Overwrite": "T"},
        )
        assert status == 403
        assert (backing / "folder" / "file").read_bytes() == b"original"
        _assert_provider_tree_matches_disk(provider, backing)


def test_webdav_randomized_tree_operations_keep_simulator_in_sync(tmp_path: Path) -> None:
    random.seed(11)
    backing = tmp_path / "backing"
    backing.mkdir()

    dir_counter = 0
    file_counter = 0

    def next_dir_name() -> str:
        nonlocal dir_counter
        dir_counter += 1
        return f"dir-{dir_counter}"

    def next_file_name() -> str:
        nonlocal file_counter
        file_counter += 1
        return f"file-{file_counter}.bin"

    with _run_test_server(backing) as (base_url, provider):
        for _ in range(25):
            dirs, files = _list_disk_tree(backing)
            op = random.choice(
                ["mkdir", "put", "copy_file", "copy_dir", "move_file", "move_dir", "delete_file", "delete_dir"]
            )

            if op == "mkdir":
                parent = random.choice(dirs)
                target = (parent.rstrip("/") + "/" + next_dir_name()) if parent != "/" else "/" + next_dir_name()
                status, _, _ = _request(base_url, "MKCOL", target)
                assert status == 201
            elif op == "put":
                parent = random.choice(dirs)
                target = (parent.rstrip("/") + "/" + next_file_name()) if parent != "/" else "/" + next_file_name()
                payload = bytes([65 + (file_counter % 26)]) * random.choice([1024, 4096, 12288])
                status, _, _ = _request(base_url, "PUT", target, payload)
                assert status in (200, 201, 204)
            elif op == "copy_file" and files:
                source = random.choice(files)
                dest_parent = random.choice(dirs)
                dest = (dest_parent.rstrip("/") + "/" + next_file_name()) if dest_parent != "/" else "/" + next_file_name()
                status, _, _ = _request(
                    base_url,
                    "COPY",
                    source,
                    headers={"Destination": f"{base_url}{dest}", "Overwrite": "T"},
                )
                assert status in (201, 204)
            elif op == "copy_dir" and len(dirs) > 1:
                source = random.choice([path for path in dirs if path != "/"])
                dest_parent_choices = [
                    path for path in dirs if path != source and not path.startswith(f"{source}/")
                ]
                if not dest_parent_choices:
                    continue
                dest_parent = random.choice(dest_parent_choices)
                dest = (dest_parent.rstrip("/") + "/" + next_dir_name()) if dest_parent != "/" else "/" + next_dir_name()
                status, _, _ = _request(
                    base_url,
                    "COPY",
                    source,
                    headers={"Destination": f"{base_url}{dest}", "Depth": "infinity", "Overwrite": "T"},
                )
                assert status in (201, 204)
            elif op == "move_file" and files:
                source = random.choice(files)
                dest_parent = random.choice(dirs)
                dest = (dest_parent.rstrip("/") + "/" + next_file_name()) if dest_parent != "/" else "/" + next_file_name()
                status, _, _ = _request(
                    base_url,
                    "MOVE",
                    source,
                    headers={"Destination": f"{base_url}{dest}", "Overwrite": "T"},
                )
                assert status in (201, 204)
            elif op == "move_dir" and len(dirs) > 1:
                source = random.choice([path for path in dirs if path != "/"])
                dest_parent_choices = [
                    path for path in dirs if path != source and not path.startswith(f"{source}/")
                ]
                if not dest_parent_choices:
                    continue
                dest_parent = random.choice(dest_parent_choices)
                dest = (dest_parent.rstrip("/") + "/" + next_dir_name()) if dest_parent != "/" else "/" + next_dir_name()
                status, _, _ = _request(
                    base_url,
                    "MOVE",
                    source,
                    headers={"Destination": f"{base_url}{dest}", "Overwrite": "T"},
                )
                assert status in (201, 204)
            elif op == "delete_file" and files:
                status, _, _ = _request(base_url, "DELETE", random.choice(files))
                assert status == 204
            elif op == "delete_dir" and len(dirs) > 1:
                status, _, _ = _request(base_url, "DELETE", random.choice([path for path in dirs if path != "/"]))
                assert status == 204
            else:
                continue

            _assert_provider_tree_matches_disk(provider, backing)

def test_webdav_lazy_restart_materializes_existing_tree_consistently(tmp_path: Path) -> None:
    backing = tmp_path / "backing"
    (backing / "docs" / "deep").mkdir(parents=True)
    (backing / "docs" / "deep" / "alpha.bin").write_bytes(b"a" * 4096)
    (backing / "docs" / "beta.bin").write_bytes(b"beta")

    with _run_test_server(backing) as (base_url, provider):
        status, body, _ = _request(base_url, "GET", "/docs/deep/alpha.bin")
        assert status == 200
        assert body == b"a" * 4096
        assert "/docs/deep/alpha.bin" in provider.vhdd.fs.files

        status, body, _ = _request(base_url, "PROPFIND", "/docs", headers={"Depth": "infinity"})
        assert status == 207
        assert b"alpha.bin" in body
        assert b"beta.bin" in body
        _assert_provider_tree_matches_disk(provider, backing)

        status, _, _ = _request(base_url, "DELETE", "/docs")
        assert status == 204
        _assert_provider_tree_matches_disk(provider, backing)

def test_webdav_range_get_keeps_offsets_and_lengths_consistent(tmp_path: Path) -> None:
    backing = tmp_path / "backing"
    backing.mkdir()

    payload = bytes(range(256)) * 32

    with _run_test_server(backing) as (base_url, provider):
        status, _, _ = _request(base_url, "PUT", "/range.bin", payload)
        assert status in (200, 201, 204)

        status, body, headers = _request(
            base_url,
            "GET",
            "/range.bin",
            headers={"Range": "bytes=1024-2047"},
        )
        assert status == 206
        assert body == payload[1024:2048]
        assert headers.get("Content-Range", "").startswith("bytes 1024-2047/")
        assert provider.vhdd.fs.files["/range.bin"].size == len(payload)
        _assert_provider_tree_matches_disk(provider, backing)


def test_webdav_proppatch_round_trips_dead_properties_and_models_metadata(tmp_path: Path) -> None:
    backing = tmp_path / "backing"
    backing.mkdir()
    body = (
        b'<?xml version="1.0" encoding="utf-8"?>'
        b'<D:propertyupdate xmlns:D="DAV:" xmlns:Z="urn:example">'
        b"<D:set><D:prop><Z:color>blue</Z:color></D:prop></D:set>"
        b"</D:propertyupdate>"
    )

    with _run_test_server(backing) as (base_url, provider):
        status, _, _ = _request(base_url, "PUT", "/file.txt", b"data")
        assert status in (200, 201, 204)

        status, _, _ = _request(
            base_url,
            "PROPPATCH",
            "/file.txt",
            body,
            headers={"Content-Type": "application/xml"},
        )
        assert status == 207

        status, propfind_body, _ = _request(base_url, "PROPFIND", "/file.txt", headers={"Depth": "0"})
        assert status == 207
        color = ET.fromstring(propfind_body).find(".//{urn:example}color")
        assert color is not None
        assert color.text == "blue"
        assert provider.prop_manager.get_property("/file.txt", "{urn:example}color") is not None


def test_webdav_lock_round_trips_without_mutating_tree_shape(tmp_path: Path) -> None:
    backing = tmp_path / "backing"
    backing.mkdir()
    lock_body = (
        b'<?xml version="1.0" encoding="utf-8"?>'
        b'<D:lockinfo xmlns:D="DAV:">'
        b"<D:lockscope><D:exclusive/></D:lockscope>"
        b"<D:locktype><D:write/></D:locktype>"
        b"<D:owner><D:href>codex</D:href></D:owner>"
        b"</D:lockinfo>"
    )

    with _run_test_server(backing) as (base_url, provider):
        status, _, _ = _request(base_url, "PUT", "/file.txt", b"data")
        assert status in (200, 201, 204)

        before_children = {path: set(children) for path, children in provider.vhdd.fs.dir_children.items()}
        status, _, headers = _request(
            base_url,
            "LOCK",
            "/file.txt",
            lock_body,
            headers={"Content-Type": "application/xml", "Timeout": "Second-60"},
        )

        assert status in (200, 201)
        lock_token = headers.get("Lock-Token")
        assert lock_token
        status, _, _ = _request(base_url, "UNLOCK", "/file.txt", headers={"Lock-Token": lock_token})
        assert status == 204
        assert before_children == {path: set(children) for path, children in provider.vhdd.fs.dir_children.items()}
        _assert_provider_tree_matches_disk(provider, backing)

def test_webdav_handles_spaces_quotes_and_punctuation_in_names(tmp_path: Path) -> None:
    backing = tmp_path / "backing"
    backing.mkdir()

    directory = "/Project Files"
    filename = "/Project Files/report 'final' ! test (v1),done.txt"
    encoded_directory = urllib.parse.quote(directory)
    encoded_filename = urllib.parse.quote(filename)

    with _run_test_server(backing) as (base_url, provider):
        status, _, _ = _request(base_url, "MKCOL", encoded_directory)
        assert status == 201

        payload = b"odd names still work"
        status, _, _ = _request(base_url, "PUT", encoded_filename, payload)
        assert status in (200, 201, 204)

        status, body, _ = _request(base_url, "GET", encoded_filename)
        assert status == 200
        assert body == payload

        status, body, _ = _request(base_url, "PROPFIND", encoded_directory, headers={"Depth": "1"})
        assert status == 207
        assert b"report 'final' ! test (v1),done.txt" in body
        assert filename in provider.vhdd.fs.files
        _assert_provider_tree_matches_disk(provider, backing)

def test_webdav_zero_byte_file_copy_move_delete_paths(tmp_path: Path) -> None:
    backing = tmp_path / "backing"
    backing.mkdir()

    with _run_test_server(backing) as (base_url, provider):
        status, _, _ = _request(base_url, "MKCOL", "/docs")
        assert status == 201

        status, _, _ = _request(base_url, "PUT", "/docs/empty.bin", b"")
        assert status in (200, 201, 204)
        assert provider.vhdd.fs.files["/docs/empty.bin"].size == 0

        status, _, _ = _request(
            base_url,
            "COPY",
            "/docs/empty.bin",
            headers={"Destination": f"{base_url}/docs/empty-copy.bin", "Overwrite": "T"},
        )
        assert status in (201, 204)
        assert provider.vhdd.fs.files["/docs/empty-copy.bin"].size == 0

        status, _, _ = _request(
            base_url,
            "MOVE",
            "/docs/empty-copy.bin",
            headers={"Destination": f"{base_url}/docs/empty-moved.bin", "Overwrite": "T"},
        )
        assert status in (201, 204)
        assert "/docs/empty-copy.bin" not in provider.vhdd.fs.files
        assert provider.vhdd.fs.files["/docs/empty-moved.bin"].size == 0

        status, _, _ = _request(base_url, "DELETE", "/docs/empty.bin")
        assert status == 204
        status, _, _ = _request(base_url, "DELETE", "/docs/empty-moved.bin")
        assert status == 204
        assert "/docs/empty.bin" not in provider.vhdd.fs.files
        assert "/docs/empty-moved.bin" not in provider.vhdd.fs.files
        _assert_provider_tree_matches_disk(provider, backing)


def test_webdav_parent_reference_move_destination_stays_in_backing_root(tmp_path: Path) -> None:
    backing = tmp_path / "backing"
    backing.mkdir()

    with _run_test_server(backing) as (base_url, provider):
        payload = b"stay inside backing root"
        status, _, _ = _request(base_url, "PUT", "/source.bin", payload)
        assert status in (200, 201, 204)

        status, _, _ = _request(
            base_url,
            "MOVE",
            "/source.bin",
            headers={"Destination": f"{base_url}/../escaped.bin", "Overwrite": "T"},
        )
        assert status in (201, 204)

        assert not (backing.parent / "escaped.bin").exists()
        assert (backing / "escaped.bin").read_bytes() == payload
        status, body, _ = _request(base_url, "GET", "/escaped.bin")
        assert status == 200
        assert body == payload
        assert "/escaped.bin" in provider.vhdd.fs.files
        _assert_provider_tree_matches_disk(provider, backing)


def test_webdav_parent_reference_copy_destination_stays_in_backing_root(tmp_path: Path) -> None:
    backing = tmp_path / "backing"
    backing.mkdir()

    with _run_test_server(backing) as (base_url, provider):
        payload = b"copy stays inside backing root"
        status, _, _ = _request(base_url, "PUT", "/source.bin", payload)
        assert status in (200, 201, 204)

        status, _, _ = _request(
            base_url,
            "COPY",
            "/source.bin",
            headers={"Destination": f"{base_url}/../copy.bin", "Overwrite": "T"},
        )
        assert status in (201, 204)

        assert not (backing.parent / "copy.bin").exists()
        assert (backing / "copy.bin").read_bytes() == payload
        status, body, _ = _request(base_url, "GET", "/copy.bin")
        assert status == 200
        assert body == payload
        assert "/source.bin" in provider.vhdd.fs.files
        assert "/copy.bin" in provider.vhdd.fs.files
        _assert_provider_tree_matches_disk(provider, backing)


def test_webdav_parent_reference_directory_destinations_stay_in_backing_root(tmp_path: Path) -> None:
    backing = tmp_path / "backing"
    backing.mkdir()

    with _run_test_server(backing) as (base_url, provider):
        payload = b"directory payload"
        for path in ("/docs", "/docs/nested"):
            status, _, _ = _request(base_url, "MKCOL", path)
            assert status == 201
        status, _, _ = _request(base_url, "PUT", "/docs/nested/file.bin", payload)
        assert status in (200, 201, 204)

        status, _, _ = _request(
            base_url,
            "COPY",
            "/docs",
            headers={"Destination": f"{base_url}/../docs-copy", "Depth": "infinity", "Overwrite": "T"},
        )
        assert status in (201, 204)
        assert not (backing.parent / "docs-copy").exists()
        assert (backing / "docs-copy" / "nested" / "file.bin").read_bytes() == payload

        status, _, _ = _request(
            base_url,
            "MOVE",
            "/docs-copy",
            headers={"Destination": f"{base_url}/../docs-moved", "Overwrite": "T"},
        )
        assert status in (201, 204)
        assert not (backing.parent / "docs-moved").exists()
        assert (backing / "docs-moved" / "nested" / "file.bin").read_bytes() == payload
        status, body, _ = _request(base_url, "GET", "/docs-moved/nested/file.bin")
        assert status == 200
        assert body == payload
        assert "/docs-moved/nested/file.bin" in provider.vhdd.fs.files
        _assert_provider_tree_matches_disk(provider, backing)


def test_webdav_encoded_parent_reference_destination_stays_in_backing_root(tmp_path: Path) -> None:
    backing = tmp_path / "backing"
    backing.mkdir()

    with _run_test_server(backing) as (base_url, provider):
        payload = b"encoded parent"
        status, _, _ = _request(base_url, "PUT", "/source.bin", payload)
        assert status in (200, 201, 204)

        status, _, _ = _request(
            base_url,
            "MOVE",
            "/source.bin",
            headers={"Destination": f"{base_url}/%2E%2E/encoded.bin", "Overwrite": "T"},
        )
        assert status in (201, 204)

        assert not (backing.parent / "encoded.bin").exists()
        assert (backing / "encoded.bin").read_bytes() == payload
        assert "/encoded.bin" in provider.vhdd.fs.files
        _assert_provider_tree_matches_disk(provider, backing)


def test_webdav_large_directory_listing_handles_many_entries(tmp_path: Path) -> None:
    backing = tmp_path / "backing"
    backing.mkdir()

    with _run_test_server(backing) as (base_url, provider):
        status, _, _ = _request(base_url, "MKCOL", "/bulk")
        assert status == 201

        for index in range(96):
            payload = f"item-{index:03d}".encode("ascii")
            status, _, _ = _request(base_url, "PUT", f"/bulk/file-{index:03d}.txt", payload)
            assert status in (200, 201, 204)

        status, body, _ = _request(base_url, "PROPFIND", "/bulk", headers={"Depth": "1"})
        assert status == 207
        assert b"file-000.txt" in body
        assert b"file-095.txt" in body
        assert len(provider.vhdd.fs.dir_children["/bulk"]) == 96
        _assert_provider_tree_matches_disk(provider, backing)


def test_webdav_repeated_propfind_requests_keep_provider_state_consistent(tmp_path: Path) -> None:
    backing = tmp_path / "backing"
    backing.mkdir()

    with _run_test_server(backing) as (base_url, provider):
        _request(base_url, "MKCOL", "/docs")
        _request(base_url, "MKCOL", "/docs/deep")
        _request(base_url, "PUT", "/docs/deep/data.txt", b"propfind traffic")

        for depth in ("0", "1", "infinity") * 6:
            status, body, _ = _request(base_url, "PROPFIND", "/docs", headers={"Depth": depth})
            assert status == 207
            assert b"docs" in body

        assert "/docs/deep/data.txt" in provider.vhdd.fs.files
        _assert_provider_tree_matches_disk(provider, backing)


def test_webdav_deep_nested_rename_followed_by_propfind_and_get(tmp_path: Path) -> None:
    backing = tmp_path / "backing"
    backing.mkdir()

    with _run_test_server(backing) as (base_url, provider):
        for path in ("/alpha", "/alpha/bravo", "/alpha/bravo/charlie", "/alpha/bravo/charlie/delta"):
            status, _, _ = _request(base_url, "MKCOL", path)
            assert status == 201

        payload = b"deep payload"
        status, _, _ = _request(base_url, "PUT", "/alpha/bravo/charlie/delta/file.bin", payload)
        assert status in (200, 201, 204)

        status, _, _ = _request(
            base_url,
            "MOVE",
            "/alpha",
            headers={"Destination": f"{base_url}/renamed", "Overwrite": "T"},
        )
        assert status in (201, 204)

        status, body, _ = _request(base_url, "PROPFIND", "/renamed", headers={"Depth": "infinity"})
        assert status == 207
        assert b"file.bin" in body

        status, body, _ = _request(base_url, "GET", "/renamed/bravo/charlie/delta/file.bin")
        assert status == 200
        assert body == payload
        _assert_provider_tree_matches_disk(provider, backing)


def test_webdav_case_only_copy_and_move_do_not_duplicate_windows_paths(tmp_path: Path) -> None:
    if os.name != "nt":
        return

    backing = tmp_path / "backing"
    backing.mkdir()

    with _run_test_server(backing) as (base_url, provider):
        _request(base_url, "MKCOL", "/docs")
        payload = b"case sensitive enough"
        status, _, _ = _request(base_url, "PUT", "/docs/source.bin", payload)
        assert status in (200, 201, 204)

        status, _, _ = _request(
            base_url,
            "MOVE",
            "/docs/source.bin",
            headers={"Destination": f"{base_url}/docs/Source.bin", "Overwrite": "T"},
        )
        assert status in (201, 204)

        status, body, _ = _request(base_url, "GET", "/docs/Source.bin")
        assert status == 200
        assert body == payload

        status, _, _ = _request(
            base_url,
            "COPY",
            "/docs/Source.bin",
            headers={"Destination": f"{base_url}/docs/SOURCE.bin", "Overwrite": "T"},
        )
        assert status < 500

        casefold_matches = [
            path for path in provider.vhdd.fs.files if path.casefold() == "/docs/source.bin".casefold()
        ]
        assert len(casefold_matches) == 1
        _assert_provider_tree_matches_disk(provider, backing)
