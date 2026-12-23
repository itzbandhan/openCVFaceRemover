"""Fill the cache: decode on worker threads, infer and store on the main thread."""

from __future__ import annotations

import logging
import queue
import threading
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from tqdm import tqdm

from .cache import Cache, ScanResult
from .engine import DETECTION_FLOOR, FaceEngine
from .media import MediaError, MediaItem, TransientError, VideoSampler, load_image

log = logging.getLogger("facequarantine")
MAX_CONSECUTIVE_FAILURES = 10


class ScanCancelled(Exception):
    """Stopped on request. Finished files stay cached."""


@dataclass(frozen=True)
class ScanSettings:
    model: str
    det_size: int
    max_side: int
    frame_interval: float
    max_frames: int

    def signature(self, media_type: str) -> str:
        """Settings that change cached content. Changing one re-scans only what it affects."""
        base = f"v1|{self.model}|det{self.det_size}|side{self.max_side}|floor{DETECTION_FLOOR}"
        if media_type == "video":
            base += f"|every{self.frame_interval:g}s|max{self.max_frames}"
        return base


@dataclass
class _Frame:
    index: int
    timestamp: float | None
    image: np.ndarray


@dataclass
class _Done:
    index: int
    result: ScanResult
    transient: bool = False


def scan(
    items: Sequence[MediaItem],
    cache: Cache,
    settings: ScanSettings,
    engine: Callable[[], FaceEngine],
    workers: int,
    label: str = "Scanning",
    progress: Callable[[int, int], None] | None = None,
    cancel: threading.Event | None = None,
    on_result: Callable[[MediaItem, ScanResult], None] | None = None,
    settled: Callable[[ScanResult], bool] | None = None,
) -> dict[str, str]:
    """Process items into the cache. Returns {path: error} for failures not cached.

    The frame queue is bounded, so memory stays flat regardless of library size.
    One model instance is shared; ONNX Runtime parallelises inside each call.
    on_result runs after each finished file. settled may end a video early; that
    partial result reaches on_result but is not cached.
    """
    if not items:
        return {}
    model = engine()
    todo: queue.SimpleQueue[int] = queue.SimpleQueue()
    for index in range(len(items)):
        todo.put(index)
    ready: queue.Queue[_Frame | _Done] = queue.Queue(maxsize=workers * 2)
    stop = threading.Event()
    ended: set[int] = set()  # videos that need no more frames

    def send(message: _Frame | _Done) -> bool:
        while not stop.is_set():
            try:
                ready.put(message, timeout=0.2)
                return True
            except queue.Full:
                continue
        return False

    def decode() -> None:
        while not stop.is_set():
            try:
                index = todo.get_nowait()
            except queue.Empty:
                return
            item, result, transient = items[index], ScanResult(), False
            try:
                if item.media_type == "video":
                    sampler = VideoSampler(item.path, settings.frame_interval,
                                           settings.max_frames, settings.max_side)
                    for timestamp, frame in sampler:
                        if not send(_Frame(index, timestamp, frame)):
                            return
                        if index in ended:
                            break
                    result.frame_count, result.duration_sec = sampler.frames, sampler.duration
                    if sampler.failed:
                        total = sampler.frames + sampler.failed
                        result.error = f"partial: {sampler.failed}/{total} sampled frames unreadable"
                else:
                    if not send(_Frame(index, None, load_image(item.path, settings.max_side))):
                        return
                    result.frame_count = 1
            except MediaError as exc:
                result = ScanResult(status="error", error=str(exc))
            except TransientError as exc:
                result, transient = ScanResult(status="error", error=str(exc)), True
            except Exception as exc:  # a worker must never die silently
                result = ScanResult(status="error", error=f"{type(exc).__name__}: {exc}")
                transient = True
            if not send(_Done(index, result, transient)):
                return

    threads = [threading.Thread(target=decode, daemon=True, name=f"decode-{n}")
               for n in range(min(workers, len(items)))]
    partial: dict[int, ScanResult] = {}
    inference_errors: dict[int, str] = {}
    uncached: dict[str, str] = {}
    consecutive = 0
    faces_found = failures = 0
    try:
        for thread in threads:
            thread.start()
        with tqdm(total=len(items), desc=label, unit="file", smoothing=0.05) as bar:
            finished = 0
            while finished < len(items):
                if cancel is not None and cancel.is_set():
                    raise ScanCancelled
                try:
                    message = ready.get(timeout=0.3)
                except queue.Empty:
                    continue
                if isinstance(message, _Frame):
                    if message.index in inference_errors or message.index in ended:
                        continue
                    bucket = partial.setdefault(message.index, ScanResult())
                    try:
                        found = model.faces(message.image)
                        consecutive = 0
                    except Exception as exc:
                        inference_errors[message.index] = f"inference {type(exc).__name__}: {exc}"
                        consecutive += 1
                        if consecutive >= MAX_CONSECUTIVE_FAILURES:
                            raise RuntimeError(
                                f"{consecutive} inference failures in a row; last: {exc}. "
                                "Try --device cpu. Finished files are cached."
                            ) from exc
                        continue
                    bucket.faces.extend(found)
                    bucket.timestamps.extend([message.timestamp] * len(found))
                    if found and settled is not None and message.timestamp is not None and settled(bucket):
                        ended.add(message.index)
                    continue

                item = items[message.index]
                bucket = partial.pop(message.index, ScanResult())
                result = message.result
                problem = inference_errors.pop(message.index, "")
                if problem or message.transient:
                    uncached[item.path] = problem or result.error
                    failures += 1
                else:
                    if result.status == "ok":
                        result.faces, result.timestamps = bucket.faces, bucket.timestamps
                        faces_found += len(result.faces)
                    else:
                        failures += 1
                    if message.index not in ended:
                        cache.store(item, settings.signature(item.media_type), result)
                    if on_result is not None:
                        on_result(item, result)
                finished += 1
                bar.update(1)
                if progress is not None:
                    progress(finished, len(items))
                bar.set_postfix(faces=faces_found, errors=failures, refresh=False)
    finally:
        stop.set()
        for thread in threads:
            if thread.ident is not None:
                thread.join(timeout=5)
    return uncached
