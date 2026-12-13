"""Check the static site as shipped, without network or browser dependencies."""

from __future__ import annotations

import base64
import json
import re
import shutil
import wave
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest

from clatterdrive.config import profile_catalog
from tools import capture_workload_audio, generate_drive_lab, listening_peaks

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


class Links(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.urls: list[str] = []
        self.ids: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for name, value in attrs:
            if name == "id" and value:
                assert value not in self.ids, f"Duplicate HTML id {value}"
                self.ids.add(value)
            if name in {"href", "src"} and value:
                self.urls.append(value)


def test_local_documentation_links() -> None:
    for source in [ROOT / "README.md", *DOCS.glob("*.md"), *DOCS.rglob("*.html")]:
        body = source.read_text(encoding="utf-8")
        links = Links()
        if source.suffix == ".html":
            links.feed(body)
            assert "main" in links.ids
        else:
            links.urls.extend(re.findall(r"\]\(([^)]+)\)", body))
        for url in links.urls:
            link = urlsplit(url)
            if link.scheme or link.netloc:
                continue
            if link.path:
                target = (source.parent / unquote(link.path)).resolve()
                assert target.is_relative_to(ROOT) and target.exists(), (source, url)
                if source.suffix == ".html":
                    assert target.is_relative_to(DOCS), "Desktop bundles only ship the docs tree"
            elif source.suffix == ".html":
                assert link.fragment in links.ids, (source, url)


def test_home_player_matches_published_recordings() -> None:
    source = (DOCS / "index.html").read_text(encoding="utf-8")
    peaks = listening_peaks.listening_peaks()
    assert (DOCS / "audio/peaks.js").read_text(encoding="utf-8") == peaks
    clips = re.findall(r'data-clip="([^"]+)"[^>]*data-duration="([\d.]+)"', source)
    assert {name for name, _ in clips} == set(json.loads(peaks.split(" = ", 1)[1].rstrip(";\n")))
    for name, seconds in clips:
        with wave.open(str(DOCS / f"audio/{name}.wav")) as audio:
            assert audio.getframerate() == 44100
            assert abs(audio.getnframes() / audio.getframerate() - float(seconds)) < 0.006


def test_command_builder_uses_the_drive_catalog() -> None:
    guide = (DOCS / "start.html").read_text(encoding="utf-8")
    reference = (DOCS / "configuration.md").read_text(encoding="utf-8")
    catalog = profile_catalog()
    for category in ("drive_profiles", "acoustic_profiles", "filesystem_profiles"):
        for profile in catalog[category]:
            assert profile["name"] in reference
            if category != "filesystem_profiles":
                assert f'value="{profile["name"]}"' in guide


def test_published_workload_page_matches_saved_metrics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = DOCS / "audio/workloads"
    for path in source.glob("*.metrics.json"):
        shutil.copyfile(path, tmp_path / path.name)
    monkeypatch.setattr(capture_workload_audio, "DEFAULT_OUTPUT_DIR", tmp_path)
    page = capture_workload_audio.refresh_listening_page(tmp_path)
    assert page.read_text(encoding="utf-8") == (source / "index.html").read_text(encoding="utf-8")


def test_drive_lab_has_synchronized_traces_and_a_portable_export(tmp_path: Path) -> None:
    lab = generate_drive_lab.LAB
    script = (lab / "recordings.js").read_text(encoding="utf-8")
    recordings = json.loads(script.removeprefix("const recordings = ").rstrip(";\n"))
    for name, profile in generate_drive_lab.PROFILES.items():
        data = recordings[name]
        assert data["profile"] == profile
        with wave.open(str(lab / f"{name}.wav")) as audio:
            assert len(base64.b64decode(data["samples"])) == 4 * ((audio.getnframes() + 2) // 3)
        trace = json.loads((lab / f"{name}-events.json").read_text(encoding="utf-8"))
        passes = [e for e in trace["events"] if e["media_lba"] is not None]
        assert len(passes) == len(data["events"])
        for event, row in zip(passes, data["events"], strict=True):
            assert row[:3] == [round(event["emitted_at"], 7), event["media_lba"], event["surface"]]
    page = tmp_path / "lab.html"
    generate_drive_lab.standalone_page(recordings, page)
    html = page.read_text(encoding="utf-8")
    assert "<script src=" not in html
    assert 'rel="stylesheet"' not in html
    assert "const recordings = " in html
    assert "function select(" in html
