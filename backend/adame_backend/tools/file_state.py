from __future__ import annotations

import os
import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from typing import Iterable


ReadStamp = tuple[float, float, bool]

_MAX_PATHS_PER_AGENT = 4096
_MAX_GLOBAL_WRITERS = 4096


class FileStateRegistry:
    def __init__(self) -> None:
        self._reads: dict[str, dict[str, ReadStamp]] = defaultdict(dict)
        self._last_writer: dict[str, tuple[str, float]] = {}
        self._path_locks: dict[str, threading.Lock] = {}
        self._meta_lock = threading.Lock()
        self._state_lock = threading.Lock()

    def _lock_for(self, resolved: str) -> threading.Lock:
        with self._meta_lock:
            lock = self._path_locks.get(resolved)
            if lock is None:
                lock = threading.Lock()
                self._path_locks[resolved] = lock
            return lock

    @contextmanager
    def lock_path(self, resolved: str):
        lock = self._lock_for(resolved)
        lock.acquire()
        try:
            yield
        finally:
            lock.release()

    def record_read(self, task_id: str, resolved: str, *, partial: bool = False) -> None:
        if _disabled():
            return
        try:
            mtime = os.path.getmtime(resolved)
        except OSError:
            return
        now = time.time()
        with self._state_lock:
            reads = self._reads[task_id]
            reads[resolved] = (float(mtime), now, bool(partial))
            _cap_dict(reads, _MAX_PATHS_PER_AGENT)

    def note_write(self, task_id: str, resolved: str) -> None:
        if _disabled():
            return
        try:
            mtime = os.path.getmtime(resolved)
        except OSError:
            return
        now = time.time()
        with self._state_lock:
            self._last_writer[resolved] = (task_id, now)
            _cap_dict(self._last_writer, _MAX_GLOBAL_WRITERS)
            reads = self._reads[task_id]
            reads[resolved] = (float(mtime), now, False)
            _cap_dict(reads, _MAX_PATHS_PER_AGENT)

    def check_stale(self, task_id: str, resolved: str) -> str | None:
        if _disabled():
            return None
        with self._state_lock:
            stamp = self._reads.get(task_id, {}).get(resolved)
            last_writer = self._last_writer.get(resolved)

        if stamp is None and last_writer is None:
            return None

        try:
            current_mtime = os.path.getmtime(resolved)
        except OSError:
            return None

        if last_writer is not None:
            writer_id, writer_ts = last_writer
            if writer_id != task_id:
                if stamp is None:
                    return (
                        f"{resolved} was modified by another Adame worker, but this worker never read it. "
                        "Read the file before writing to avoid overwriting concurrent changes."
                    )
                read_ts = stamp[1]
                if writer_ts > read_ts:
                    return (
                        f"{resolved} was modified by another Adame worker after this worker last read it. "
                        "Re-read the file before writing."
                    )

        if stamp is not None:
            read_mtime, _read_ts, partial = stamp
            if current_mtime != read_mtime:
                return (
                    f"{resolved} changed on disk since this worker last read it. "
                    "Re-read the file before writing."
                )
            if partial:
                return (
                    f"{resolved} was last read with offset/limit pagination. "
                    "Read the complete relevant region before overwriting it."
                )

        if stamp is None:
            return f"{resolved} was not read by this worker. Read it first before writing."
        return None

    def writes_since(self, exclude_task_id: str, since_ts: float, paths: Iterable[str]) -> dict[str, list[str]]:
        if _disabled():
            return {}
        path_set = set(paths)
        out: dict[str, list[str]] = defaultdict(list)
        with self._state_lock:
            for path, (writer_id, write_ts) in self._last_writer.items():
                if writer_id == exclude_task_id or write_ts < since_ts or path not in path_set:
                    continue
                out[writer_id].append(path)
        return dict(out)

    def known_reads(self, task_id: str) -> list[str]:
        if _disabled():
            return []
        with self._state_lock:
            return list(self._reads.get(task_id, {}).keys())

    def clear(self) -> None:
        with self._state_lock:
            self._reads.clear()
            self._last_writer.clear()
        with self._meta_lock:
            self._path_locks.clear()


def _cap_dict(mapping: dict, max_items: int) -> None:
    overflow = len(mapping) - max_items
    if overflow <= 0:
        return
    for key in list(mapping.keys())[:overflow]:
        mapping.pop(key, None)


def _disabled() -> bool:
    return os.environ.get("ADAME_DISABLE_FILE_STATE_GUARD") == "1"


registry = FileStateRegistry()
