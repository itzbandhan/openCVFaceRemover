"""Local browser interface. Listens on 127.0.0.1 only and uploads nothing.

The page can move and delete files, so every request needs the per-launch
token, the Host header must be this address, and result files are referred to
by id, never by a path sent from the page.
"""

from __future__ import annotations

import functools
import json
import logging
import os
import secrets
import shutil
import sys
import tempfile
import threading
import time
import urllib.request
import webbrowser
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np

from . import machine
from .cache import Cache
from .cli import REF_EXTS, Row, evaluate, load_references, parser, write_report
from .engine import FaceEngine
from .matching import BadReferences
from .media import MediaError, MediaItem, TransientError, dir_id, load_frame, load_image, walk_media
from .quarantine import Manifest, ManifestError, delete_quarantined, find_manifests, rollback
from .scan import ScanCancelled, ScanSettings, scan
from .sweep import Sweeper, exclusions, summary

log = logging.getLogger("facequarantine")
STATIC = Path(__file__).parent / "static"
STATIC_TYPES = {"index.html": "text/html", "app.js": "text/javascript", "style.css": "text/css"}
QUARANTINE_NAME = "_face_quarantine"
LOWEST_SHOWN = 0.25  # the sensitivity slider cannot go below this
MIN_SWEEP_REFS = 3
MAX_UPLOAD = 100 * 1024 * 1024
MAX_JSON = 20 * 1024 * 1024
COOKIE = "fq_token"


class UserError(Exception):
    """Shown to the person as is."""


def app_home() -> Path:
    if os.environ.get("FACE_QUARANTINE_HOME"):
        return Path(os.environ["FACE_QUARANTINE_HOME"])
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA", Path.home())) / "FaceQuarantine"
    return Path.home() / ".local/share/face-quarantine"


@dataclass
class Job:
    kind: str = ""
    state: str = "idle"  # idle | running | done | cancelled | error
    phase: str = ""
    done: int = 0
    total: int = 0
    started: float = 0.0
    message: str = ""
    note: str = ""
    cancel: threading.Event = field(default_factory=threading.Event)


@dataclass
class Result:
    row: Row
    item: MediaItem
    root: Path


def outermost(folders: list[Path]) -> list[Path]:
    """Drop duplicates and folders inside another selected folder."""
    kept: dict[tuple[int, int], Path] = {}
    ids = {dir_id(f) for f in folders}
    for folder in folders:
        if not any(dir_id(parent) in ids for parent in folder.parents):
            kept.setdefault(dir_id(folder), folder)
    return list(kept.values())


def check_folder(path: str) -> Path:
    folder = Path(path)
    if not folder.is_absolute() or not folder.is_dir():
        raise UserError(f"Folder not found: {path}")
    folder = folder.resolve()
    if sys.platform != "win32" and folder.parts[1:2] in ((), ("proc",), ("sys",), ("dev",), ("etc",), ("usr",)):
        raise UserError(f"{folder} is a system folder. Pick the folders that hold your photos.")
    try:
        with tempfile.TemporaryFile(dir=folder):
            pass
    except OSError as exc:
        hint = ("" if sys.platform == "win32" else
                " If this is an old Windows drive, it may be mounted read-only: start Windows, turn off"
                " Fast Startup, shut down fully, then try again.")
        raise UserError(f"Cannot write to {folder}, so files could not be moved.{hint}") from exc
    return folder


def shortcuts() -> list[dict[str, str]]:
    home = Path.home()
    found = [("Home", home)]
    found += [(n, home / n) for n in ("Pictures", "Videos", "Downloads", "Desktop", "Documents")]
    if sys.platform == "win32":
        found += [(d, Path(d)) for d in os.listdrives()]
    else:
        user = home.name
        for base in (Path("/media") / user, Path("/run/media") / user, Path("/media"), Path("/mnt"),
                     Path("/Volumes")):
            try:
                found += [(p.name, p) for p in sorted(base.iterdir()) if p.is_dir() and p.name != user]
            except OSError:
                continue
    result = []
    for name, path in found:
        try:
            if path.is_dir():
                result.append({"name": name, "path": str(path)})
        except OSError:  # empty card reader, locked drive
            continue
    return result


class App:
    def __init__(self, home: Path, auto: bool = False) -> None:
        self.home = home
        self.auto = auto  # find and delete without review; see sweep.py
        self.sweep_file = home / "sweep.json"
        self.user_home = Path(os.environ.get("FACE_QUARANTINE_USER_HOME") or Path.home())
        self.boxes: dict[str, tuple[float, float, float, float]] = {}
        self.refs_dir = home / "refs"
        self.state_file = home / "quarantines.json"
        self.token = secrets.token_urlsafe(24)
        self.lock = threading.Lock()
        self.job = Job()
        self.results: dict[int, Result] = {}
        self.summary: dict[str, Any] = {}
        self.report: Path | None = None
        self.notes: dict[str, str] = {}
        self.refs_problem = ""
        self.max_side = 1920
        self.preview_slots = threading.Semaphore(3)
        self._engine: tuple[int, FaceEngine] | None = None
        if not (auto and self.sweep_state()):  # an unfinished run keeps its photos
            shutil.rmtree(self.refs_dir, ignore_errors=True)  # our own copies from last time
        self.refs_dir.mkdir(parents=True, exist_ok=True)
        self.notes = {p.name: "not checked yet" for p in sorted(self.refs_dir.iterdir())}

    # --- jobs: one at a time

    def start(self, kind: str, work: Callable[[], str]) -> None:
        with self.lock:
            if self.job.state == "running":
                raise UserError("Please wait for the current step to finish.")
            self.job = job = Job(kind=kind, state="running", started=time.time())

        def run() -> None:
            try:
                job.message = work()
                job.state = "done"
            except ScanCancelled:
                job.message = "Stopped. Finished files are remembered, so starting again continues from here."
                job.state = "cancelled"
            except (UserError, BadReferences, ManifestError, RuntimeError, OSError) as exc:
                log.warning("%s failed: %s", kind, exc)
                job.message, job.state = str(exc), "error"
            except Exception as exc:
                log.exception("%s failed", kind)
                job.message, job.state = f"Unexpected problem: {type(exc).__name__}: {exc}", "error"

        threading.Thread(target=run, daemon=True, name=kind).start()

    def phase(self, name: str, total: int = 0) -> None:
        if self.job.cancel.is_set():
            raise ScanCancelled
        self.job.phase, self.job.done, self.job.total, self.job.started = name, 0, total, time.time()

    def progress(self, done: int, total: int) -> None:
        self.job.done, self.job.total = done, total

    def engine(self, det_size: int, device: str) -> FaceEngine:
        if self._engine is None or self._engine[0] != det_size:
            phase = self.job.phase
            self.job.phase = "Loading the face model"
            self._engine = (det_size, FaceEngine("buffalo_l", device, det_size))
            log.info("Running on %s", self._engine[1].provider)
            self.job.phase, self.job.started = phase, time.time()
        return self._engine[1]

    def options(self, thorough: bool) -> tuple[Any, ScanSettings]:
        a = parser().parse_args(["--dry-run"])
        a.refs, a.cache = self.refs_dir, self.home / "face_cache.sqlite"
        a.maybe_threshold = LOWEST_SHOWN
        a.device = os.environ.get("FACE_QUARANTINE_DEVICE", "auto")
        if thorough:
            a.det_size, a.max_side, a.min_face_size = 1280, 2560, 24
        return a, ScanSettings(a.model, a.det_size, a.max_side, a.frame_interval, a.max_frames)

    # --- reference photos

    def add_reference(self, name: str, data: bytes) -> None:
        if self.job.state == "running":
            raise UserError("Please wait for the current step to finish.")
        name = Path(name.replace("\\", "/")).name.replace("\0", "")
        stem, ext = os.path.splitext(name)
        if ext.lower() not in REF_EXTS:
            raise UserError(f"{name}: use JPG, PNG, WebP or HEIC photos.")
        target, n = self.refs_dir / f"{stem[:80]}{ext}", 1
        while target.exists():
            target, n = self.refs_dir / f"{stem[:80]}-{n}{ext}", n + 1
        target.write_bytes(data)
        self.notes[target.name] = "not checked yet"
        self.results = {}
        self.sweep_file.unlink(missing_ok=True)  # different photos need a new confirmation

    def remove_reference(self, name: str) -> None:
        if self.job.state == "running":
            raise UserError("Please wait for the current step to finish.")
        if name in self.notes:
            (self.refs_dir / name).unlink(missing_ok=True)
            del self.notes[name]
            self.results = {}
            self.sweep_file.unlink(missing_ok=True)

    def check_references(self) -> str:
        self.phase("Checking your photos")
        a, settings = self.options(False)
        notes: dict[str, str] = {}
        cache = Cache(a.cache)
        self.refs_problem, self.boxes = "", {}
        try:
            refs = load_references(a, cache, settings, lambda: self.engine(a.det_size, a.device), notes, self.auto)
            self.boxes = refs.boxes
        except BadReferences as exc:
            self.refs_problem = str(exc)
        finally:
            cache.close()
            self.notes = {name: notes.get(name, "could not be read") for name in self.notes}
        return ""

    # --- scan

    def scan_folders(self, folders: list[Path], thorough: bool) -> str:
        self.results, self.summary, self.report = {}, {}, None
        a, settings = self.options(thorough)
        self.max_side = a.max_side
        get_engine = lambda: self.engine(a.det_size, a.device)  # noqa: E731
        cache = Cache(a.cache)
        try:
            self.phase("Checking your photos")
            refs = load_references(a, cache, settings, get_engine)
            self.phase("Listing files")
            exclude = {dir_id(self.home), dir_id(Path(__file__).parents[1])}
            items: list[MediaItem] = []
            roots: list[Path] = []
            for root in folders:
                for item in walk_media(root, exclude):
                    items.append(item)
                    roots.append(root)
                    self.job.done = len(items)
                    if self.job.cancel.is_set():
                        raise ScanCancelled
            todo = [i for i in items if not i.skip_reason and not i.walk_error
                    and cache.status(i, settings.signature(i.media_type)) is None]
            log.info("%d media files, %d to scan", len(items), len(todo))
            self.phase("Looking for faces", len(todo))
            uncached = scan(todo, cache, settings, get_engine, a.workers,
                            progress=self.progress, cancel=self.job.cancel)
            self.phase("Comparing faces")
            rows, sparse = evaluate(a, items, cache, settings, refs, uncached)
        finally:
            cache.close()
        self.results = {
            n: Result(row, item, root) for n, (row, item, root) in enumerate(zip(rows, items, roots))
            if row.best_score is not None and row.best_score >= LOWEST_SHOWN}
        counts = Counter(r.status for r in rows)
        self.summary = {
            "files": sum(1 for i in items if i.media_type != "directory"), "errors": counts["error"],
            "skipped": counts["skipped"], "no_face": counts["no_face"], "sparse_videos": sparse,
            "problems": [f"{r.path}: {r.error}" for r in rows if r.status in ("error", "skipped")][:200]}
        self.report = self.home / "reports" / f"report-{datetime.now():%Y%m%d-%H%M%S}.csv"
        write_report(self.report, rows)
        return ""

    def listing(self) -> dict[str, Any]:
        ordered = sorted(self.results.items(), key=lambda pair: -(pair[1].row.best_score or 0))
        return {"summary": self.summary, "report": str(self.report or ""), "results": [
            {"id": n, "path": r.row.path, "score": round(r.row.best_score or 0, 3),
             "type": r.row.media_type, "time": r.row.matched_timestamp_sec, "size": r.row.size_bytes}
            for n, r in ordered]}

    # --- moving, undo, delete

    def move(self, ids: list[int]) -> str:
        groups: dict[Path, list[int]] = {}
        for n in ids:
            if n in self.results:
                groups.setdefault(self.results[n].root, []).append(n)
        self.phase("Moving files", sum(map(len, groups.values())))
        moved, problems = 0, []
        for root, members in groups.items():
            manifest = Manifest.create(root / QUARANTINE_NAME, root)
            self.remember(manifest.root)
            for n in members:
                if self.job.cancel.is_set():
                    break
                result = self.results[n]
                src = Path(result.row.path)
                try:
                    manifest.move_in(src, src.relative_to(root), result.item.size,
                                     result.item.mtime_ns, result.row.best_score)
                    moved += 1
                    del self.results[n]
                except OSError as exc:
                    problems.append(f"{src}: {exc}")
                self.job.done += 1
        return self._outcome(f"Moved {moved} file(s) to quarantine.", problems)

    @staticmethod
    def _outcome(text: str, problems: list[str]) -> str:
        if problems:
            text += f" {len(problems)} had a problem:\n" + "\n".join(problems[:20])
        return text

    def _known(self) -> list[str]:
        try:
            return list(json.loads(self.state_file.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            return []

    def remember(self, folder: Path) -> None:
        known = self._known()
        if str(folder) not in known:
            temporary = self.state_file.with_suffix(".tmp")
            temporary.write_text(json.dumps([*known, str(folder)]), encoding="utf-8")
            os.replace(temporary, self.state_file)

    def quarantines(self) -> list[dict[str, Any]]:
        found = []
        for index, folder in enumerate(self._known()):
            try:
                entries = [e for m in find_manifests(Path(folder)) for e in m.entries.values()
                           if e.state in ("intent", "done") and os.path.lexists(e.dst)]
            except (ManifestError, OSError):
                continue  # drive not connected, or folder removed by hand
            if entries:
                found.append({"id": index, "path": folder, "files": len(entries),
                              "size": sum(e.size for e in entries)})
        return found

    def quarantine_path(self, index: Any) -> Path:
        known = self._known()
        if not isinstance(index, int) or not 0 <= index < len(known):
            raise UserError("Unknown quarantine folder.")
        return Path(known[index])

    def undo(self, folder: Path) -> str:
        self.phase("Putting files back")
        outcome = rollback(folder, [], False)
        self.results = {}
        return self._outcome(f"Put back {outcome.done} file(s).", outcome.problems)

    def delete(self, folder: Path) -> str:
        self.phase("Deleting files")
        outcome = delete_quarantined(folder, True, False)
        return self._outcome(f"Permanently deleted {outcome.done} file(s).", outcome.problems)

    # --- automatic mode

    def sweep_state(self) -> dict[str, Any] | None:
        """Settings of a confirmed run that has not finished, or None."""
        try:
            state = json.loads(self.sweep_file.read_text(encoding="utf-8"))
            return state if isinstance(state, dict) and "log" in state else None
        except (OSError, ValueError):
            return None

    def sweep_info(self) -> dict[str, Any]:
        return {"unfinished": self.sweep_state() is not None, "unopened": machine.unopened(),
                "places": [{"path": str(p.path), "read_only": p.read_only} for p in machine.places()]}

    def start_sweep(self, confirm: Any, erase: bool) -> None:
        if not self.auto:
            raise UserError("This is not the automatic version.")
        if self.job.state == "running":
            raise UserError("Please wait for the current step to finish.")
        if self.refs_problem or any(self.notes.values()) or len(self.notes) < MIN_SWEEP_REFS:
            raise UserError(f"Add at least {MIN_SWEEP_REFS} good photos and remove any marked in red.")
        if self.sweep_state() is None:
            if confirm != "DELETE":
                raise UserError("Type DELETE to start.")
            stamp = f"{datetime.now():%Y%m%d-%H%M%S}"
            state = {"erase": erase, "log": str(self.home / "logs" / f"deleted-{stamp}.csv")}
            temporary = self.sweep_file.with_suffix(".tmp")
            temporary.write_text(json.dumps(state), encoding="utf-8")
            os.replace(temporary, self.sweep_file)
        self.start("sweep", self.sweep)

    def sweep(self) -> str:
        state = self.sweep_state()
        if state is None:
            raise UserError("Please start again.")
        a, settings = self.options(False)
        _, thorough = self.options(True)
        get_engine = lambda: self.engine(a.det_size, a.device)  # noqa: E731
        log_path = Path(state["log"])
        cache = Cache(a.cache)
        try:
            self.phase("Checking your photos")
            notes: dict[str, str] = {}
            refs = load_references(a, cache, settings, get_engine, notes, alone=True)
            if any(notes.values()) or len(refs.names) < MIN_SWEEP_REFS:
                raise UserError("The photos of the person need checking again. Nothing was deleted by this start.")
            sweeper = Sweeper(
                machine.places(), self.user_home,
                exclusions([self.home, Path(__file__).parents[1]]), log_path, refs, self.job.cancel,
                lambda totals: setattr(self.job, "note", totals.text()), self.remember)
            self.job.note = sweeper.totals.text()
            totals = sweeper.run(cache, settings, [thorough], get_engine, a.workers, self.phase, self.progress)
        finally:
            cache.close()
        text = f"Finished. {summary(totals)}\nList of deleted files: {log_path}"
        if totals.lost_drives:
            return (f"Not finished: a drive was disconnected ({', '.join(totals.lost_drives)}). "
                    f"Connect it, then press Continue.\n{summary(totals)}")
        self.sweep_file.unlink(missing_ok=True)
        if state.get("erase"):
            for suffix in ("", "-wal", "-shm"):
                Path(f"{a.cache}{suffix}").unlink(missing_ok=True)
            shutil.rmtree(self.refs_dir, ignore_errors=True)
            self.refs_dir.mkdir(exist_ok=True)
            self.notes, self.boxes = {}, {}
            _decoded.cache_clear()
            text += "\nThe photos you added here and all saved face data have been erased."
        return text

    # --- previews

    def reference_preview(self, name: str) -> bytes:
        if name not in self.notes:
            raise KeyError(name)
        with self.preview_slots:
            if name not in self.boxes:
                return _jpeg(load_image(str(self.refs_dir / name), 320))
            # Show the face that will be searched for, so a wrong one is obvious.
            image = load_image(str(self.refs_dir / name), 1920)
            return _jpeg(_face_crop(image, self.boxes[name], 280))

    def preview(self, n: int, face: bool) -> bytes:
        row = self.results[n].row
        with self.preview_slots:
            return _preview(row.path, row.media_type, row.matched_timestamp_sec, row.face_box,
                            self.max_side, face)


def _jpeg(image: np.ndarray) -> bytes:
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        raise MediaError("cannot create preview")
    return data.tobytes()


def _face_crop(image: np.ndarray, box: tuple[float, float, float, float], size: int) -> np.ndarray:
    height, width = image.shape[:2]
    x1, y1, x2, y2 = (int(v) for v in box)
    margin = int(max(x2 - x1, y2 - y1) * 0.4)
    crop = image[max(0, y1 - margin):min(height, y2 + margin), max(0, x1 - margin):min(width, x2 + margin)]
    return cv2.resize(crop, (size, max(1, round(size * crop.shape[0] / crop.shape[1]))))


@functools.lru_cache(maxsize=6)
def _decoded(path: str, media_type: str, timestamp: float | None, max_side: int) -> np.ndarray:
    if media_type == "video":
        return load_frame(path, timestamp or 0.0, max_side)
    return load_image(path, max_side)


def _preview(path: str, media_type: str, timestamp: float | None, box: str,
             max_side: int, face: bool) -> bytes:
    image = _decoded(path, media_type, timestamp, max_side)
    height, width = image.shape[:2]
    x1, y1, x2, y2 = (int(v) for v in box.split())
    if face:
        return _jpeg(_face_crop(image, (x1, y1, x2, y2), 160))
    marked = image.copy()
    cv2.rectangle(marked, (x1, y1), (x2, y2), (60, 200, 255), max(3, max(height, width) // 160))
    scale = 480 / max(height, width)
    if scale < 1:
        marked = cv2.resize(marked, (max(1, round(width * scale)), max(1, round(height * scale))),
                            interpolation=cv2.INTER_AREA)
    return _jpeg(marked)


class Handler(BaseHTTPRequestHandler):
    app: App
    server_version = "FaceQuarantine"
    sys_version = ""

    def log_message(self, *args: Any) -> None:
        pass  # progress polling would flood the terminal

    def reply(self, code: int, body: bytes, kind: str, extra: dict[str, str] | None = None) -> None:
        self.send_response(code)
        headers = {
            "Content-Type": kind, "Content-Length": str(len(body)), "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer",
            "Content-Security-Policy": "default-src 'self'; img-src 'self'; frame-ancestors 'none'",
            **(extra or {})}
        for name, value in headers.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def json(self, data: Any, code: int = 200) -> None:
        self.reply(code, json.dumps(data).encode(), "application/json")

    def allowed(self, query: dict[str, list[str]]) -> bool:
        if self.headers.get("Host") != f"127.0.0.1:{self.server.server_address[1]}":
            return False
        cookie = SimpleCookie(self.headers.get("Cookie", ""))
        given = query.get("token", [cookie[COOKIE].value if COOKIE in cookie else ""])[0]
        return secrets.compare_digest(given.encode(), self.app.token.encode())

    def do_GET(self) -> None:
        self.dispatch(self.get)

    def do_POST(self) -> None:
        self.dispatch(self.post)

    def dispatch(self, handler: Callable[[str, dict[str, list[str]]], None]) -> None:
        url = urlsplit(self.path)
        query = parse_qs(url.query, keep_blank_values=True)
        try:
            if not self.allowed(query):
                self.close_connection = True
                self.reply(403, b"Please open the app with its start script.", "text/plain")
                return
            handler(url.path, query)
        except (UserError, ManifestError) as exc:
            self.json({"error": str(exc)}, 400)
        except (KeyError, ValueError, TypeError):
            self.json({"error": "Not found."}, 404)
        except (MediaError, TransientError, OSError, cv2.error) as exc:
            if not isinstance(exc, ConnectionError):  # the page moved on
                self.json({"error": str(exc)}, 500)

    def get(self, path: str, query: dict[str, list[str]]) -> None:
        app = self.app
        if path == "/" and "token" in query:
            self.reply(303, b"", "text/plain", {
                "Location": "/", "Set-Cookie": f"{COOKIE}={app.token}; HttpOnly; SameSite=Strict; Path=/"})
        elif path.lstrip("/") in STATIC_TYPES or path == "/":
            name = path.lstrip("/") or "index.html"
            self.reply(200, (STATIC / name).read_bytes(), STATIC_TYPES[name] + "; charset=utf-8")
        elif path == "/api/status":
            job = app.job
            self.json({"kind": job.kind, "state": job.state, "phase": job.phase, "done": job.done,
                       "total": job.total, "seconds": time.time() - job.started, "message": job.message, "note": job.note})
        elif path == "/api/mode":
            self.json({"auto": app.auto})
        elif path == "/api/sweep":
            self.json(app.sweep_info())
        elif path == "/api/refs":
            self.json({"problem": app.refs_problem,
                       "refs": [{"name": n, "problem": p} for n, p in app.notes.items()]})
        elif path == "/api/results":
            self.json(app.listing())
        elif path == "/api/quarantines":
            self.json(app.quarantines())
        elif path == "/api/ref-image":
            self.reply(200, app.reference_preview(query["name"][0]), "image/jpeg")
        elif path == "/api/preview":
            self.reply(200, app.preview(int(query["id"][0]), "face" in query), "image/jpeg")
        else:
            raise KeyError(path)

    def post(self, path: str, query: dict[str, list[str]]) -> None:
        app = self.app
        length = int(self.headers.get("Content-Length", 0))
        # A cross-site page cannot send this header without permission we never give.
        if self.headers.get("X-Face-Quarantine") != "1" or length < 0:
            self.close_connection = True
            raise KeyError(path)
        if length > (MAX_UPLOAD if path == "/api/refs/add" else MAX_JSON):
            self.close_connection = True
            raise UserError("That file is too large.")
        raw = self.rfile.read(length)
        if path == "/api/refs/add":
            app.add_reference(query["name"][0], raw)
            self.json({})
            return
        body = json.loads(raw or b"{}")
        if path == "/api/refs/remove":
            app.remove_reference(body["name"])
        elif path == "/api/refs/check":
            app.start("refs", app.check_references)
        elif path == "/api/browse":
            self.json(browse(body.get("path") or str(Path.home())))
            return
        elif path == "/api/scan":
            folders = outermost([check_folder(p) for p in body["folders"]])
            if not folders:
                raise UserError("Choose at least one folder.")
            app.start("scan", lambda: app.scan_folders(folders, bool(body.get("thorough"))))
        elif path == "/api/cancel":
            app.job.cancel.set()
        elif path == "/api/sweep/start":
            app.start_sweep(body.get("confirm"), bool(body.get("erase", True)))
        elif path == "/api/move":
            ids = [int(n) for n in body["ids"]]
            app.start("move", lambda: app.move(ids))
        elif path == "/api/undo":
            folder = app.quarantine_path(body["id"])
            app.start("undo", lambda: app.undo(folder))
        elif path == "/api/delete":
            if body.get("confirm") != "DELETE":
                raise UserError("Type DELETE to confirm.")
            folder = app.quarantine_path(body["id"])
            app.start("delete", lambda: app.delete(folder))
        elif path == "/api/quit":
            if app.job.state == "running":
                raise UserError("Please stop the current step first.")
            self.json({})
            threading.Thread(target=self.server.shutdown).start()
            return
        else:
            raise KeyError(path)
        self.json({})


def browse(path: str) -> dict[str, Any]:
    folder = Path(path)
    if not folder.is_absolute() or not folder.is_dir():
        raise UserError(f"Folder not found: {path}")
    names = []
    try:
        with os.scandir(folder) as entries:
            for entry in entries:
                try:
                    if entry.is_dir() and not entry.name.startswith((".", "$")) and entry.name != QUARANTINE_NAME:
                        names.append(entry.name)
                except OSError:
                    continue
    except OSError as exc:
        raise UserError(f"Cannot open {folder}: {exc.strerror}") from exc
    return {"path": str(folder), "parent": str(folder.parent) if folder.parent != folder else "",
            "folders": [{"name": n, "path": str(folder / n)} for n in sorted(names, key=str.lower)],
            "shortcuts": shortcuts()}


def already_running(run_file: Path) -> str | None:
    """Address of a live instance; two would fight over the same cache."""
    try:
        url = json.loads(run_file.read_text(encoding="utf-8"))["url"]
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(url.replace("/?", "/api/status?"), timeout=2):
            return url
    except (OSError, ValueError, KeyError):
        return None


def running_mode(url: str) -> bool:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url.replace("/?", "/api/mode?"), timeout=2) as response:
            return bool(json.load(response)["auto"])
    except (OSError, ValueError, KeyError):
        return False  # versions before automatic mode


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")  # odd file names must not crash printing
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    log.setLevel(logging.INFO)
    home = app_home()
    home.mkdir(parents=True, exist_ok=True)
    run_file = home / "running.json"
    show = "--no-browser" not in sys.argv
    auto = "--auto" in sys.argv
    url = already_running(run_file)
    if url and running_mode(url) != auto:
        print("Another version of this app is open. Close it with its Quit button, then try again.", file=sys.stderr)
        return 1
    if url:
        print(f"Already running: {url}")
        if show:
            webbrowser.open(url)
        return 0
    if auto:
        try:
            machine.places()
        except RuntimeError as exc:
            print(exc, file=sys.stderr)
            return 1
    app = App(home, auto)
    handler = type("BoundHandler", (Handler,), {"app": app})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.daemon_threads = True
    url = f"http://127.0.0.1:{server.server_address[1]}/?token={app.token}"
    run_file.touch(mode=0o600)
    run_file.write_text(json.dumps({"url": url}), encoding="utf-8")
    print(f"\n{'Photo Cleaner' if auto else 'Face Quarantine'} is running. If no browser opens, open this address:\n\n  {url}\n\n"
          "Keep this window open while you use it. Press Ctrl+C to quit.\n", flush=True)
    if show:
        threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        run_file.unlink(missing_ok=True)
    print("Closed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
