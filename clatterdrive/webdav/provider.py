import os
import shutil
import sys
import tempfile
import threading
from collections.abc import Iterable
from typing import Any
from urllib.parse import quote

from wsgidav import util
from wsgidav.dav_error import DAVError, HTTP_FORBIDDEN
from wsgidav.fs_dav_provider import FileResource, FilesystemProvider, FolderResource

from ..hdd import VirtualHDD
from ..hdd.core import OperationStats
from ..scheduler import OSScheduler
from ..storage_events import StorageEventSink


def _is_case_only_alias(path: str, dest_path: str) -> bool:
    return os.name == "nt" and path != dest_path and path.casefold() == dest_path.casefold()


def _resource_file_path(resource: Any) -> str:
    if hasattr(resource, "file_path"):
        return resource.file_path
    return resource._file_path


def _resource_backing_path(resource: Any, path: str) -> str:
    normalized = resource.vhdd.fs._normalize_path(path)
    return resource.provider._loc_to_file_path(normalized, resource.environ)


def _validate_directory_destination(resource: Any, destination: str) -> None:
    source = resource.vhdd.fs._normalize_path(resource.path)
    if _is_case_only_alias(source, destination):
        return
    if os.name == "nt":
        source, destination = source.casefold(), destination.casefold()
    if (source == destination
            or destination.startswith(source.rstrip("/") + "/")
            or source.startswith(destination.rstrip("/") + "/")):
        raise DAVError(HTTP_FORBIDDEN, "Source and destination directories must not overlap")


def _copy_directory_contents(source_dir: str, dest_dir: str) -> None:
    # Custom recursive COPY must preserve the provider's no-follow policy.
    # Preflight both trees before creating/removing destination entries.
    for root in (source_dir, dest_dir):
        pending = [root]
        while pending:
            path = pending.pop()
            if os.path.islink(path) or os.path.isjunction(path):
                raise DAVError(HTTP_FORBIDDEN, "Recursive copy does not support filesystem links")
            if os.path.isdir(path):
                with os.scandir(path) as entries:
                    pending.extend(entry.path for entry in entries)
    # Build a complete replacement before displacing any existing tree. This
    # also handles a file becoming a directory (or the reverse) at any depth.
    with tempfile.TemporaryDirectory(dir=os.path.dirname(dest_dir)) as staging:
        replacement = os.path.join(staging, "copy")
        shutil.copytree(source_dir, replacement)
        _replace_backing_path(replacement, dest_dir)


def _replace_backing_path(source: str, destination: str) -> None:
    if not os.path.exists(destination) or (os.path.isfile(source) and os.path.isfile(destination)):
        os.replace(source, destination)
        return
    # shutil.move would nest the source under an existing destination.
    # Use sibling renames, restoring the old destination if the second fails.
    # Keep the backup if restoration itself fails.
    staging = tempfile.mkdtemp(dir=os.path.dirname(destination))
    displaced = os.path.join(staging, "previous")
    try:
        os.replace(destination, displaced)
        try:
            os.replace(source, destination)
        except OSError:
            os.replace(displaced, destination)
            raise
    finally:
        if not os.path.exists(displaced):
            os.rmdir(staging)
    shutil.rmtree(staging)


class _InMemoryPropertyManager:
    def __init__(self) -> None:
        self._properties: dict[str, dict[str, bytes]] = {}
        self._lock = threading.Lock()

    def get_properties(self, norm_url: str, environ: dict[str, Any] | None = None) -> list[str]:
        del environ
        with self._lock:
            return sorted(self._properties.get(norm_url, {}))

    def get_property(self, norm_url: str, name: str, environ: dict[str, Any] | None = None) -> bytes | None:
        del environ
        with self._lock:
            return self._properties.get(norm_url, {}).get(name)

    def write_property(
        self,
        norm_url: str,
        name: str,
        property_value: bytes,
        dry_run: bool = False,
        environ: dict[str, Any] | None = None,
    ) -> bool:
        del environ
        if dry_run:
            return True
        with self._lock:
            self._properties.setdefault(norm_url, {})[name] = property_value
        return True

    def remove_property(
        self,
        norm_url: str,
        name: str,
        dry_run: bool = False,
        environ: dict[str, Any] | None = None,
    ) -> bool:
        del environ
        if dry_run:
            return True
        with self._lock:
            properties = self._properties.get(norm_url)
            if properties is None:
                return True
            properties.pop(name, None)
            if not properties:
                self._properties.pop(norm_url, None)
        return True

    def _remove_locked(self, url: str, recursive: bool) -> None:
        self._properties.pop(url, None)
        if recursive:
            prefix = url.rstrip("/") + "/"
            for path in list(self._properties):
                if path.startswith(prefix):
                    del self._properties[path]

    def remove_properties(self, norm_url: str, environ: dict[str, Any] | None = None) -> None:
        del environ
        with self._lock:
            self._remove_locked(norm_url, norm_url.endswith("/"))

    def _transfer(self, src: str, dest: str, *, recursive: bool, move: bool) -> None:
        prefix = src.rstrip("/") + "/"
        with self._lock:
            incoming = {
                dest + path[len(src):]: props.copy()
                for path, props in self._properties.items()
                if path == src or (recursive and path.startswith(prefix))
            }
            if move:
                self._remove_locked(src, recursive)
            self._remove_locked(dest, recursive)
            self._properties.update(incoming)

    def copy_properties(self, src_url: str, dest_url: str, environ: dict[str, Any] | None = None) -> None:
        self._transfer(src_url, dest_url, recursive=False, move=False)

    def move_properties(
        self,
        src_url: str,
        dest_url: str,
        with_children: bool,
        environ: dict[str, Any] | None = None,
    ) -> None:
        self._transfer(src_url, dest_url, recursive=with_children, move=True)

    def copy_tree_properties(self, src_url: str, dest_url: str) -> None:
        self._transfer(src_url, dest_url, recursive=True, move=False)


class _LatencyResourceMixin:
    _vhdd: VirtualHDD
    path: str
    provider: Any
    environ: dict[str, Any]
    is_collection: bool

    @property
    def vhdd(self) -> VirtualHDD:
        return self._vhdd

    def _destination_url(self, dest_path: str) -> str:
        # Match DAVResource.get_ref_url(), including the collection slash.
        return quote(self.provider.share_path + dest_path + ("/" if self.is_collection else ""))

    def _remove_displaced(self, dest_path: str) -> None:
        previous = self.vhdd._resolve_existing_path(dest_path)
        if previous in self.vhdd.fs.directories:
            self.vhdd.delete_directory(previous)
            suffix = "/"
        elif previous in self.vhdd.fs.files:
            self.vhdd.delete_path(previous, reconcile_backing=False)
            suffix = ""
        else:
            return
        if self.provider.prop_manager:
            self.provider.prop_manager.remove_properties(quote(self.provider.share_path + previous + suffix), self.environ)

    def handle_move(self, dest_path: str) -> bool:
        dest_path = self.vhdd.fs._normalize_path(dest_path)
        _validate_directory_destination(self, dest_path)
        self.vhdd.ensure_tree_known(self.path)
        self.vhdd.ensure_tree_known(self.vhdd.fs._parent_dir(dest_path))
        dest_file_path = _resource_backing_path(self, dest_path)
        if _is_case_only_alias(self.path, dest_path):
            os.rename(_resource_file_path(self), dest_file_path)
        else:
            _replace_backing_path(_resource_file_path(self), dest_file_path)
            self._remove_displaced(dest_path)
        _log_op("MOVE", f"{self.path} -> {dest_path}", self.vhdd.rename_path(self.path, dest_path))
        resource_super: Any = super()
        if self.provider.prop_manager:
            self.provider.prop_manager.move_properties(
                resource_super.get_ref_url(), self._destination_url(dest_path), self.is_collection, self.environ,
            )
        resource_super.remove_all_locks(recursive=self.is_collection)
        return True

    def prevent_locking(self) -> bool:
        return False

    def set_property_value(self, name: str, value: Any, *, dry_run: bool = False) -> Any:
        resource_super: Any = super()
        result = resource_super.set_property_value(name, value, dry_run=dry_run)
        if not dry_run and not name.startswith("{DAV:}"):
            _log_op("PROPPATCH", self.path, self.vhdd.touch_metadata(self.path))
        return result


def _stats_flags(stats: OperationStats, writeback: bool = False) -> str:
    flags = []
    if writeback and stats.cache_hit:
        flags.append("WRITE-BACK")
    elif stats.cache_hit:
        flags.append("CACHE HIT")
    elif stats.partial_hit:
        flags.append("PARTIAL CACHE")
    if stats.ready_poll_count:
        flags.append(f"NOT READY x{stats.ready_poll_count}")
    if stats.retry_count:
        flags.append(f"RETRY x{stats.retry_count}")
    if stats.maintenance_wait_ms > 0.0:
        flags.append(f"BG WAIT {stats.maintenance_wait_ms:.1f}ms")
    return "".join(f"[{flag}] " for flag in flags).strip()


def _log_op(label: str, path: str, stats: OperationStats, writeback: bool = False) -> None:
    hit_str = _stats_flags(stats, writeback=writeback)
    ext_str = f" | Extents: {stats.extents}" if stats.extents > 1 else ""
    prefix = f"{label}: {path}"
    if hit_str:
        prefix = f"{prefix} {hit_str}"
    print(
        f"{prefix} | Cyl: {stats.cyl} Head: {stats.head}{ext_str} | "
        f"Total Latency: {stats.total_ms:.2f}ms",
        file=sys.stderr,
    )


class LatencyFileResource(_LatencyResourceMixin, FileResource):
    def __init__(self, path: str, environ: dict[str, Any], file_path: str, vhdd: VirtualHDD) -> None:
        super().__init__(path, environ, file_path)
        self._vhdd = vhdd

    def get_content(self) -> Any:
        original_reader = super().get_content()
        if hasattr(original_reader, "read"):
            return LatencyReader(original_reader, self.path, self.vhdd)
        return original_reader

    def begin_write(self, *, content_type: str | None = None) -> Any:
        original_writer = super().begin_write(content_type=content_type)
        return LatencyWriter(original_writer, self.path, self.vhdd)

    def delete(self) -> None:
        self.vhdd.ensure_tree_known(self.path)
        super().delete()
        _log_op("DELETE", self.path, self.vhdd.delete_path(self.path, reconcile_backing=False))

    def handle_copy(self, dest_path: str, *, depth_infinity: bool) -> bool:
        dest_path = self.vhdd.fs._normalize_path(dest_path)
        # Validate before handing overwrite cleanup back to WsgiDAV.
        _validate_directory_destination(self, dest_path)
        if not _is_case_only_alias(self.path, dest_path):
            return False
        _log_op("COPY", f"{self.path} -> {dest_path}", self.vhdd.copy_file(self.path, dest_path))
        return True

    def move_recursive(self, dest_path: str) -> None:
        dest_path = self.vhdd.fs._normalize_path(dest_path)
        self.vhdd.ensure_tree_known(self.path)
        if _is_case_only_alias(self.path, dest_path):
            dest_file_path = _resource_backing_path(self, dest_path)
            os.rename(_resource_file_path(self), dest_file_path)
            _log_op("MOVE", f"{self.path} -> {dest_path}", self.vhdd.rename_path(self.path, dest_path))
            return
        super().move_recursive(dest_path)
        _log_op("MOVE", f"{self.path} -> {dest_path}", self.vhdd.rename_path(self.path, dest_path))

    def copy_move_single(self, dest_path: str, *, is_move: bool) -> Any:
        dest_path = self.vhdd.fs._normalize_path(dest_path)
        if is_move:
            return super().copy_move_single(dest_path, is_move=is_move)
        if _is_case_only_alias(self.path, dest_path):
            _log_op("COPY", f"{self.path} -> {dest_path}", self.vhdd.copy_file(self.path, dest_path))
            return True
        self.vhdd.ensure_tree_known(self.path)
        super().copy_move_single(dest_path, is_move=is_move)
        _log_op("COPY", f"{self.path} -> {dest_path}", self.vhdd.copy_file(self.path, dest_path))
        return True


class LatencyFolderResource(_LatencyResourceMixin, FolderResource):
    def __init__(self, path: str, environ: dict[str, Any], file_path: str, vhdd: VirtualHDD) -> None:
        super().__init__(path, environ, file_path)
        self._vhdd = vhdd

    def get_member_names(self) -> list[str]:
        stats = self.vhdd.list_directory(self.path)
        _log_op("READDIR", self.path, stats)
        return super().get_member_names()

    def get_member(self, name: str) -> Any:
        child_path = util.join_uri(self.path, name)
        return self.provider.get_resource_inst(child_path, self.environ)

    def create_collection(self, name: str) -> None:
        super().create_collection(name)
        child_path = util.join_uri(self.path, name)
        _log_op("MKCOL", child_path, self.vhdd.create_directory(child_path))

    def create_empty_resource(self, name: str) -> Any:
        resource = super().create_empty_resource(name)
        child_path = util.join_uri(self.path, name)
        _log_op("CREATE", child_path, self.vhdd.create_empty_file(child_path))
        return resource

    def delete(self) -> None:
        self.vhdd.ensure_tree_known(self.path)
        super().delete()
        _log_op("DELETE", self.path, self.vhdd.delete_directory(self.path))

    def handle_copy(self, dest_path: str, *, depth_infinity: bool) -> bool:
        dest_path = self.vhdd.fs._normalize_path(dest_path)
        _validate_directory_destination(self, dest_path)
        if _is_case_only_alias(self.path, dest_path):
            _log_op("COPY", f"{self.path} -> {dest_path}", OperationStats(op_type="COPY"))
            return True
        if not depth_infinity:
            return False

        source_file_path = _resource_file_path(self)
        dest_file_path = _resource_backing_path(self, dest_path)
        _copy_directory_contents(source_file_path, dest_file_path)
        self._remove_displaced(dest_path)
        if isinstance(self.provider.prop_manager, _InMemoryPropertyManager):
            self.provider.prop_manager.copy_tree_properties(self.get_ref_url(), self._destination_url(dest_path))
        stats = self.vhdd.copy_directory_tree(self.path, dest_path, reconcile_destination=False)
        _log_op("COPY", f"{self.path} -> {dest_path}", stats)
        return True

    def move_recursive(self, dest_path: str) -> None:
        dest_path = self.vhdd.fs._normalize_path(dest_path)
        _validate_directory_destination(self, dest_path)
        self.vhdd.ensure_tree_known(self.path)
        if _is_case_only_alias(self.path, dest_path):
            dest_file_path = _resource_backing_path(self, dest_path)
            os.rename(_resource_file_path(self), dest_file_path)
            _log_op("MOVE", f"{self.path} -> {dest_path}", self.vhdd.rename_path(self.path, dest_path))
            return
        super().move_recursive(dest_path)
        _log_op("MOVE", f"{self.path} -> {dest_path}", self.vhdd.rename_path(self.path, dest_path))

    def copy_move_single(self, dest_path: str, *, is_move: bool) -> Any:
        dest_path = self.vhdd.fs._normalize_path(dest_path)
        _validate_directory_destination(self, dest_path)
        if is_move:
            return super().copy_move_single(dest_path, is_move=is_move)
        if _is_case_only_alias(self.path, dest_path):
            _log_op("COPY", f"{self.path} -> {dest_path}", OperationStats(op_type="COPY"))
            return True
        self.vhdd.ensure_tree_known(self.path)
        super().copy_move_single(dest_path, is_move=is_move)
        if self.vhdd.fs._normalize_path(dest_path) in self.vhdd.fs.directories:
            stats = self.vhdd.refresh_directory(dest_path)
        else:
            stats = self.vhdd.create_directory(dest_path)
        _log_op("COPY", f"{self.path} -> {dest_path}", stats)
        return True


class LatencyReader:
    def __init__(self, reader: Any, path: str, vhdd: VirtualHDD) -> None:
        self.reader = reader
        self.path = path
        self.vhdd = vhdd
        try:
            self.offset = int(reader.tell())
        except Exception:
            self.offset = 0

    def read(self, size: int = -1) -> bytes:
        if size == 0:
            return b""

        data = self.reader.read(size)
        actual_size = len(data)
        if actual_size == 0:
            return data

        stats = self.vhdd.access_file(self.path, self.offset, actual_size, is_write=False)
        _log_op("READ", self.path, stats)

        self.offset += actual_size
        return data

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            new_offset = offset
            self.reader.seek(offset, whence)
        elif whence == 1:
            new_offset = self.offset + offset
            self.reader.seek(offset, whence)
        else:
            self.reader.seek(offset, whence)
            new_offset = self.reader.tell()
        self.offset = new_offset
        return self.offset

    def tell(self) -> int:
        return self.offset

    def close(self) -> None:
        if hasattr(self.reader, "close"):
            self.reader.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.reader, name)


class LatencyWriter:
    def __init__(self, writer: Any, path: str, vhdd: VirtualHDD) -> None:
        self.writer = writer
        self.path = path
        self.vhdd = vhdd
        try:
            self.offset = int(writer.tell())
        except Exception:
            self.offset = 0
        # WsgiDAV has already opened the backing file with "wb" at this point.
        # Reconciliation would observe that host-side truncation and discard the
        # old simulated extents before their modeled truncate I/O is emitted.
        self.vhdd.prepare_overwrite(self.path, reconcile_backing=False)

    def write(self, data: bytes) -> Any:
        size = len(data)
        if size == 0:
            return 0

        written = self.writer.write(data)
        actual_size = size if written is None else int(written)
        if actual_size <= 0:
            return written

        stats = self.vhdd.access_file(self.path, self.offset, actual_size, is_write=True)
        _log_op("WRITE", self.path, stats, writeback=True)
        self.offset += actual_size
        return written

    def writelines(self, lines: Iterable[bytes]) -> None:
        for chunk in lines:
            self.write(chunk)

    def close(self) -> None:
        if hasattr(self.writer, "close"):
            self.writer.close()

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            new_offset = offset
            self.writer.seek(offset, whence)
        elif whence == 1:
            new_offset = self.offset + offset
            self.writer.seek(offset, whence)
        else:
            self.writer.seek(offset, whence)
            new_offset = self.writer.tell()
        self.offset = new_offset
        return self.offset

    def tell(self) -> int:
        return self.offset

    def __getattr__(self, name: str) -> Any:
        return getattr(self.writer, name)


class HDDProvider(FilesystemProvider):
    def __init__(
        self,
        root_folder_path: str,
        *,
        event_sink: StorageEventSink | None = None,
        drive_profile: str | None = None,
        acoustic_profile: str | None = None,
        capacity_gb: float = 10.0,
        filesystem_profile: str = "generic_journaled",
        state_path: str | None = None,
        cold_start: bool = True,
        async_power_on: bool = True,
    ) -> None:
        super().__init__(root_folder_path)
        self._dead_prop_manager = _InMemoryPropertyManager()
        self.prop_manager = self._dead_prop_manager
        self.vhdd = VirtualHDD(
            root_folder_path,
            cold_start=cold_start,
            async_power_on=async_power_on,
            drive_profile=drive_profile,
            acoustic_profile=acoustic_profile,
            capacity_gb=capacity_gb,
            filesystem_profile=filesystem_profile,
            state_path=state_path,
            event_sink=event_sink,
        )
        self.scheduler = OSScheduler(self.vhdd.model, max_queue_depth=self.vhdd.model.ncq_depth)
        self.vhdd.set_scheduler(self.scheduler)

    def set_prop_manager(self, prop_manager: Any) -> None:
        self.prop_manager = prop_manager or self._dead_prop_manager

    def get_resource_inst(self, path: str, environ: dict[str, Any]) -> Any:
        path = self.vhdd.fs._normalize_path(path)
        self.vhdd.lookup_path(path)
        resource = super().get_resource_inst(path, environ)
        if resource is None:
            return None

        file_path = getattr(resource, "file_path", getattr(resource, "_file_path", None))
        if not file_path:
            file_path = os.path.join(self.root_folder_path, path.lstrip("/").replace("/", os.sep))

        if isinstance(resource, FolderResource):
            return LatencyFolderResource(resource.path, environ, file_path, self.vhdd)
        if isinstance(resource, FileResource):
            return LatencyFileResource(resource.path, environ, file_path, self.vhdd)
        return resource
