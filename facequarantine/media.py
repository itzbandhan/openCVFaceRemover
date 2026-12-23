"""Reading media: file walking, image decoding, video frame sampling."""

from __future__ import annotations

import math
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Collection, Iterable, Iterator

# Must be set before cv2 is imported; corrupt videos otherwise flood stderr.
os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")

import cv2
import numpy as np
from PIL import Image, ImageOps

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
    HEIF_AVAILABLE = True
except ImportError:
    HEIF_AVAILABLE = False

cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
Image.MAX_IMAGE_PIXELS = 300_000_000  # allow 200 MP phone photos; errors at 2x this

HEIF_EXTS = {".heic", ".heif"}
IMAGE_EXTS = {
    ".jpg", ".jpeg", ".jpe", ".jfif", ".png", ".webp", ".gif", ".tif", ".tiff", ".bmp", ".avif",
} | (HEIF_EXTS if HEIF_AVAILABLE else set())
VIDEO_EXTS = {
    ".mp4", ".mov", ".mkv", ".m4v", ".avi", ".webm", ".mts", ".m2ts", ".3gp",
    ".wmv", ".flv", ".mpg", ".mpeg", ".vob",
}
RAW_EXTS = {
    ".dng", ".cr2", ".cr3", ".nef", ".nrw", ".arw", ".sr2", ".raf", ".orf", ".rw2",
    ".pef", ".srw", ".raw", ".rwl", ".3fr", ".iiq", ".x3f",
}
OTHER_MEDIA_EXTS = {".jxl", ".jp2", ".psd"}

# Directories macOS/Windows apps treat as databases. Moving files out of them
# corrupts the library, so they are never entered.
LIBRARY_SUFFIXES = (".photoslibrary", ".photolibrary", ".aplibrary", ".migratedphotolibrary")
SYSTEM_DIRS = {
    ".Trashes", ".Trash", ".Spotlight-V100", ".fseventsd", ".TemporaryItems",
    "$RECYCLE.BIN", "$Recycle.Bin", "System Volume Information", "lost+found",
    ".cache", ".thumbnails",
}
# Application data, not personal photos. Reported as skipped.
PROGRAM_DIRS = {"program files", "program files (x86)", "programdata", "appdata"}
# A thorough walk also enters trash, caches, app data and earlier quarantine folders.
THOROUGH_SKIP = {"System Volume Information", "lost+found", "program files", "program files (x86)"}
QUARANTINE_MARKER = ".face_quarantine"
# Cloud placeholders (iCloud, OneDrive): reading one would trigger a download.
SF_DATALESS = 0x40000000
WINDOWS_PLACEHOLDER = 0x1000 | 0x40000 | 0x400000  # offline, recall on open / data access


class MediaError(Exception):
    """The file itself is unreadable (corrupt/unsupported). Safe to cache."""


class TransientError(Exception):
    """The environment failed (disk gone, permissions, memory). Never cached."""


@dataclass(frozen=True)
class MediaItem:
    path: str
    media_type: str  # image | video | raw | other | directory
    size: int
    mtime_ns: int
    skip_reason: str = ""
    walk_error: str = ""


def dir_id(path: str | Path) -> tuple[int, int]:
    """Identity that survives symlinks and case-insensitive filesystems."""
    info = os.stat(path)
    return info.st_dev, info.st_ino


def walk_media(root: Path, exclude_ids: set[tuple[int, int]], thorough: bool = False,
               skip_paths: Collection[str] = (), skip_names: Collection[str] = ()) -> Iterator[MediaItem]:
    """Yield every media-like file under root, including ones that will be skipped."""
    errors: list[OSError] = []

    def failed(exc: OSError) -> MediaItem:
        return MediaItem(str(exc.filename), "directory", 0, 0, walk_error=str(exc))

    for folder, dirnames, filenames in os.walk(root, onerror=errors.append):
        while errors:
            yield failed(errors.pop())
        keep = []
        for name in sorted(dirnames):
            full = os.path.join(folder, name)
            if full in skip_paths or name in skip_names:
                continue
            if thorough:
                if name in THOROUGH_SKIP or name.lower() in THOROUGH_SKIP:
                    continue
            elif name in SYSTEM_DIRS or name.startswith(".Trash-"):
                continue
            if os.path.islink(full) or os.path.isjunction(full):
                continue
            if (not thorough and name.lower() in PROGRAM_DIRS) or (
                    name.lower() == "windows" and os.path.isdir(os.path.join(full, "System32"))):
                yield MediaItem(full, "directory", 0, 0, skip_reason="system or program folder")
                continue
            if name.lower().endswith(LIBRARY_SUFFIXES):
                yield MediaItem(full, "directory", 0, 0,
                                skip_reason="photo library package; export its originals to scan them")
                continue
            try:
                if dir_id(full) in exclude_ids:
                    continue
            except OSError as exc:
                yield failed(exc)
                continue
            if not thorough and os.path.exists(os.path.join(full, QUARANTINE_MARKER)):
                continue  # quarantine folder from another run
            keep.append(name)
        dirnames[:] = keep

        for name in sorted(filenames):
            if name.startswith("._"):  # AppleDouble metadata, not media
                continue
            item = classify(os.path.join(folder, name))
            if item is not None:
                yield item
    while errors:
        yield failed(errors.pop())


def classify(path: str) -> MediaItem | None:
    ext = os.path.splitext(path)[1].lower()
    reason = ""
    if ext in IMAGE_EXTS:
        kind = "image"
    elif ext in VIDEO_EXTS:
        kind = "video"
    elif ext in HEIF_EXTS:
        kind, reason = "image", "HEIC needs: pip install pillow-heif"
    elif ext in RAW_EXTS:
        kind, reason = "raw", "RAW format not supported"
    elif ext in OTHER_MEDIA_EXTS:
        kind, reason = "other", f"{ext} not supported"
    else:
        return None
    try:
        info = os.lstat(path)
    except OSError as exc:
        return MediaItem(path, kind, 0, 0, walk_error=str(exc))
    if stat.S_ISLNK(info.st_mode):
        reason = "symlink"
    elif not stat.S_ISREG(info.st_mode):
        return None
    elif (getattr(info, "st_flags", 0) & SF_DATALESS
          or getattr(info, "st_file_attributes", 0) & WINDOWS_PLACEHOLDER):
        reason = "cloud placeholder; download it first"
    return MediaItem(path, kind, info.st_size, info.st_mtime_ns, skip_reason=reason)


def _raise_if_transient(exc: BaseException) -> None:
    # Pillow reports corrupt data as OSError without an errno; a real errno
    # means the disk or permissions failed, which says nothing about the file.
    if isinstance(exc, MemoryError) or (isinstance(exc, OSError) and exc.errno):
        raise TransientError(f"{type(exc).__name__}: {exc}") from exc


def shrink(bgr: np.ndarray, max_side: int) -> np.ndarray:
    height, width = bgr.shape[:2]
    scale = max_side / max(height, width)
    if scale >= 1:
        return bgr
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)


def load_image(path: str, max_side: int) -> np.ndarray:
    """Decode to an upright BGR array no larger than max_side."""
    try:
        with Image.open(path) as img:
            img.draft("RGB", (max_side, max_side))  # JPEG: decode at reduced scale
            upright = ImageOps.exif_transpose(img)
            if upright.mode.startswith(("I", "F")):  # 16-bit/float greyscale
                data = np.asarray(upright, dtype=np.float32)
                low, high = float(data.min()), float(data.max())
                data = (data - low) * (255.0 / max(high - low, 1e-6))
                upright = Image.fromarray(data.astype(np.uint8))
            elif "A" in upright.mode or "transparency" in upright.info:
                rgba = upright.convert("RGBA")
                upright = Image.new("RGBA", rgba.size, "white")
                upright.alpha_composite(rgba)
            rgb = np.asarray(upright.convert("RGB"))
        return shrink(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), max_side)
    except Exception as exc:  # Pillow plugins raise many types on bad data
        _raise_if_transient(exc)
        raise MediaError(f"{type(exc).__name__}: {exc}") from exc


def load_frame(path: str, timestamp: float, max_side: int) -> np.ndarray:
    """One upright video frame, for previews."""
    capture = cv2.VideoCapture(path, cv2.CAP_FFMPEG)
    try:
        capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
        ok, frame = capture.read()
        if not ok or frame is None:
            raise MediaError("cannot read video frame")
        return shrink(frame, max_side)
    finally:
        capture.release()


def sample_times(duration: float, interval: float, max_frames: int) -> list[float]:
    """Midpoints of equal slices: covers the whole clip and always gives >= 1."""
    count = min(max(1, math.ceil(duration / interval)), max_frames)
    step = duration / count
    return [(i + 0.5) * step for i in range(count)]


class VideoSampler:
    """Iterate (timestamp_sec, BGR frame) at sampled points of one video."""

    def __init__(self, path: str, interval: float, max_frames: int, max_side: int) -> None:
        self.path = path
        self.interval = interval
        self.max_frames = max_frames
        self.max_side = max_side
        self.duration = 0.0
        self.frames = 0
        self.failed = 0

    def __iter__(self) -> Iterator[tuple[float, np.ndarray]]:
        self._check_readable()
        capture = cv2.VideoCapture(self.path, cv2.CAP_FFMPEG)
        try:
            if not capture.isOpened():
                self._check_readable()
                raise MediaError("cannot open video (corrupt or unsupported codec)")
            # Phone clips store rotation as metadata; without this, faces are sideways.
            capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
            fps = capture.get(cv2.CAP_PROP_FPS)
            count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
            if fps > 0 and count > 0 and math.isfinite(count / fps):
                self.duration = count / fps
                yield from self._seek(capture)
            if self.frames == 0:  # unknown length, or a container that cannot seek
                self.failed = 0
                capture.release()
                capture = cv2.VideoCapture(self.path, cv2.CAP_FFMPEG)
                capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
                yield from self._sequential(capture)
            if self.failed or self.frames == 0:
                self._check_readable()  # drive lost midway is not a bad file
            if self.frames == 0:
                raise MediaError("no decodable video frames")
        except cv2.error as exc:
            raise MediaError(f"cv2: {exc}") from exc
        finally:
            capture.release()

    def _check_readable(self) -> None:
        """cv2 reports a lost drive the same way as a corrupt file; tell them apart."""
        try:
            with open(self.path, "rb") as handle:
                handle.read(1)
        except OSError as exc:
            raise TransientError(str(exc)) from exc

    def _seek(self, capture: cv2.VideoCapture) -> Iterator[tuple[float, np.ndarray]]:
        for target in sample_times(self.duration, self.interval, self.max_frames):
            capture.set(cv2.CAP_PROP_POS_MSEC, target * 1000)
            ok, frame = capture.read()
            if not ok or frame is None:
                self.failed += 1
                continue
            self.frames += 1
            yield target, shrink(frame, self.max_side)

    def _sequential(self, capture: cv2.VideoCapture) -> Iterator[tuple[float, np.ndarray]]:
        target = 0.0
        while self.frames < self.max_frames and capture.grab():
            now = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if now + 1e-6 < target:
                continue
            ok, frame = capture.retrieve()
            if ok and frame is not None:
                self.frames += 1
                self.duration = max(self.duration, now)
                yield now, shrink(frame, self.max_side)
                target = now + self.interval


def excluded_ids(paths: Iterable[Path | None]) -> set[tuple[int, int]]:
    return {dir_id(p) for p in paths if p is not None and p.exists()}
