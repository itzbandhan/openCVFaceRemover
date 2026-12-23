"""Automatic mode: delete clear matches as they are found, set doubtful ones aside.

There is no undo for a deletion. The path is therefore written to a log before
each file is removed, so it can be found again in a backup.
"""

from __future__ import annotations

import csv
import logging
import os
import shutil
import stat
import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Sequence

from .cache import Cache, ScanResult
from .engine import FaceEngine
from .machine import Place
from .matching import FaceFilter, References, score
from .media import MediaItem, dir_id, walk_media
from .quarantine import Manifest, _unlink
from .scan import ScanCancelled, ScanSettings, scan

log = logging.getLogger("facequarantine")
SET_ASIDE_NAME = "_set_aside"
DELETE_AT = 0.50
SET_ASIDE_AT = 0.35
SINGLE_FRAME_DELETE_AT = 0.60  # one video frame alone must be a stronger match
FACES = FaceFilter(min_det_score=0.6, min_face_size=24)
LOG_FIELDS = ["time", "action", "path", "score", "video_seconds", "size_bytes"]


def decide(result: ScanResult, refs: References) -> tuple[str, float, float | None]:
    """Return ('delete' | 'set_aside' | 'keep', best score, video position)."""
    if result.status != "ok":
        return "keep", 0.0, None
    match = score(result, refs, FACES, DELETE_AT)
    best = match.best_score
    if best is None or best < SET_ASIDE_AT:
        return "keep", best or 0.0, None
    if best < DELETE_AT:
        return "set_aside", best, match.timestamp
    if match.timestamp is not None and best < SINGLE_FRAME_DELETE_AT \
            and len(match.matched_timestamps) < min(2, result.frame_count):
        return "set_aside", best, match.timestamp
    return "delete", best, match.timestamp


@dataclass
class Totals:
    deleted: int = 0
    deleted_bytes: int = 0
    set_aside: int = 0
    failed: list[str] = field(default_factory=list)
    unreadable: int = 0
    unread: list[str] = field(default_factory=list)  # failed twice
    closed_folders: list[str] = field(default_factory=list)
    lost_drives: list[str] = field(default_factory=list)

    def text(self) -> str:
        text = f"Deleted {self.deleted:,} files ({self.deleted_bytes / 1e9:.1f} GB)"
        return text + f", set aside {self.set_aside:,}" if self.set_aside else text


def read_totals(path: Path) -> Totals:
    """Pick up the counts of an interrupted run from its log."""
    totals = Totals()
    try:
        with open(path, encoding="utf-8", errors="surrogateescape", newline="") as handle:
            for row in csv.DictReader(handle):
                sign = {"delete": 1, "delete failed": -1}.get(row["action"], 0)
                totals.deleted += sign
                totals.deleted_bytes += sign * int(row["size_bytes"] or 0)
                totals.set_aside += row["action"] == "set aside"
    except OSError:
        pass
    return totals


class Sweeper:
    def __init__(self, places: Sequence[Place], user_home: Path, exclude: set[tuple[int, int]],
                 log_path: Path, refs: References, cancel: threading.Event,
                 on_change: Callable[[Totals], None], remember: Callable[[Path], None]) -> None:
        self.places, self.user_home, self.exclude = places, user_home, exclude
        self.log_path, self.refs, self.cancel = log_path, refs, cancel
        self.on_change, self.remember = on_change, remember
        self.totals = read_totals(log_path)
        self.place_of: dict[str, Place] = {}
        self.manifests: dict[Path, Manifest | None] = {}

    def record(self, action: str, item: MediaItem, best: float, position: float | None) -> None:
        new = not self.log_path.exists()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8", errors="surrogateescape", newline="") as handle:
            writer = csv.writer(handle)
            if new:
                writer.writerow(LOG_FIELDS)
            writer.writerow([datetime.now().isoformat(timespec="seconds"), action, item.path,
                             f"{best:.3f}", "" if position is None else f"{position:.1f}", item.size])

    def handle(self, item: MediaItem, result: ScanResult) -> None:
        action, best, position = decide(result, self.refs)
        if action == "keep":
            return
        try:
            info = os.lstat(item.path)
            if not stat.S_ISREG(info.st_mode) or (info.st_size, info.st_mtime_ns) != (item.size, item.mtime_ns):
                raise OSError("changed while the scan was running")
            if action == "delete":
                self.record("delete", item, best, position)
                try:
                    _unlink(Path(item.path))
                except OSError:
                    self.record("delete failed", item, best, position)
                    raise
                self.totals.deleted += 1
                self.totals.deleted_bytes += item.size
            else:
                self.set_aside(item, best)
                self.record("set aside", item, best, position)
                self.totals.set_aside += 1
        except FileNotFoundError:
            return  # already gone, for example a second name for the same file
        except OSError as exc:
            self.totals.failed.append(f"{item.path}: {exc}")
        self.on_change(self.totals)

    def set_aside(self, item: MediaItem, best: float) -> None:
        root = self.place_of[item.path].path
        for base in (root, self.user_home):  # the same drive if possible
            if base not in self.manifests:
                try:
                    self.manifests[base] = Manifest.create(base / SET_ASIDE_NAME, root)
                    self.remember(self.manifests[base].root)
                except OSError:
                    self.manifests[base] = None
            manifest = self.manifests[base]
            if manifest is not None:
                path = Path(item.path)
                manifest.move_in(path, path.relative_to(root), item.size, item.mtime_ns, best)
                return
        raise OSError("no writable folder to set it aside in")

    def list_files(self, progress: Callable[[int], None]) -> list[MediaItem]:
        items: list[MediaItem] = []
        writable: dict[str, bool] = {}
        for place in self.places:
            for item in walk_media(place.path, self.exclude, thorough=True,
                                   skip_paths=place.skip, skip_names={SET_ASIDE_NAME}):
                if self.cancel.is_set():
                    raise ScanCancelled
                if item.walk_error and item.media_type == "directory":
                    self.totals.closed_folders.append(item.path)
                    continue
                if item.walk_error or item.skip_reason:
                    self.totals.unreadable += item.media_type != "directory"
                    continue
                folder = os.path.dirname(item.path)
                if folder not in writable:
                    writable[folder] = os.access(folder, os.W_OK | os.X_OK)
                # What cannot be deleted by this user need not be examined.
                if not writable[folder] or not os.access(item.path, os.R_OK):
                    self.totals.unreadable += 1
                    continue
                self.place_of[item.path] = place
                items.append(item)
                progress(len(items))
        return items

    def run(self, cache: Cache, settings: ScanSettings, earlier: Sequence[ScanSettings],
            engine: Callable[[], FaceEngine], workers: int, phase: Callable[[str, int], None],
            progress: Callable[[int, int], None]) -> Totals:
        drives = {place: dir_id(place.path) for place in self.places}
        phase("Listing every photo and video", 0)
        items = self.list_files(lambda count: progress(count, 0))
        phase("Using results from earlier scans", len(items))
        todo: list[MediaItem] = []
        for n, item in enumerate(items, 1):
            if self.cancel.is_set():
                raise ScanCancelled
            known = next((r for s in (settings, *earlier)
                          if (r := cache.load(item, s.signature(item.media_type)))), None)
            if known is None:
                todo.append(item)
            else:
                self.totals.unreadable += known.status == "error"
                self.handle(item, known)
            progress(n, len(items))
        # Real photos first, then videos from short to long, so most is done early.
        todo.sort(key=lambda i: (1, i.size) if i.media_type == "video" else (0, -i.size))

        def finished(item: MediaItem, result: ScanResult) -> None:
            self.totals.unreadable += result.status == "error"
            self.handle(item, result)

        for name in ("Searching", "Trying unreadable files once more"):
            phase(name, len(todo))
            uncached = scan(todo, cache, settings, engine, workers, progress=progress, cancel=self.cancel,
                            on_result=finished, settled=self.sure)
            todo = [item for item in todo if item.path in uncached]
            if not todo:
                break
        self.totals.lost_drives = [str(p.path) for p, known in drives.items() if not _present(p, known)]
        self.totals.unread = [item.path for item in todo if os.path.lexists(item.path)]
        self.clear_thumbnails()
        return self.totals

    def sure(self, partial: ScanResult) -> bool:
        """True once a video is certain to be deleted, so the rest need not be read."""
        match = score(partial, self.refs, FACES, DELETE_AT)
        return len(match.matched_timestamps) >= 2

    def clear_thumbnails(self) -> None:
        """The file manager keeps small copies of deleted photos. It recreates what it needs."""
        folder = self.user_home / ".cache" / "thumbnails"
        if folder.is_dir() and not folder.is_symlink():
            shutil.rmtree(folder, ignore_errors=True)


def _present(place: Place, known: tuple[int, int]) -> bool:
    try:
        return dir_id(place.path) == known
    except OSError:
        return False


def _some(title: str, paths: list[str]) -> str:
    more = f"\n... and {len(paths) - 10:,} more" if len(paths) > 10 else ""
    return f"\n{len(paths):,} {title}:\n" + "\n".join(paths[:10]) + more if paths else ""


def exclusions(paths: Sequence[Path]) -> set[tuple[int, int]]:
    return {dir_id(p) for p in paths if p.exists()}


def summary(totals: Totals) -> str:
    text = totals.text() + "."
    if totals.unreadable:
        text += f"\n{totals.unreadable:,} files could not be checked (damaged, unsupported or protected)."
    return (text + _some("could not be removed", totals.failed) + _some("could not be read", totals.unread)
            + _some("folder(s) could not be opened", totals.closed_folders))

