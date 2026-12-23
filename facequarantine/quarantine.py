"""Reversible moves: quarantine, rollback and explicit deletion.

Every move is journalled in a JSONL manifest inside the quarantine folder:
an "intent" line is flushed to disk before the file is touched and a "done"
line afterwards, so a crash at any point leaves a recoverable state.
"""

from __future__ import annotations

import errno
import fnmatch
import hashlib
import json
import logging
import os
import shutil
import stat
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable, Sequence

from tqdm import tqdm

from .media import QUARANTINE_MARKER

log = logging.getLogger("facequarantine")
MANIFEST_DIR = "_manifests"
PARTIAL_SUFFIX = ".fq-partial"
MTIME_TOLERANCE_NS = 2_000_000_000  # FAT/exFAT drives round modification times


class ManifestError(Exception):
    pass


@dataclass
class Entry:
    id: int
    src: Path
    dst: Path
    size: int
    mtime_ns: int
    score: float | None
    state: str = "intent"  # intent | done | failed | restored | deleted


@dataclass
class Outcome:
    done: int = 0
    problems: list[str] = field(default_factory=list)


def _unlink(path: Path) -> None:
    try:
        os.unlink(path)
    except PermissionError:
        if sys.platform != "win32":
            raise
        os.chmod(path, stat.S_IWRITE)  # Windows refuses to delete read-only files
        os.unlink(path)


def _sha256(path: Path) -> str:
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def safe_move(src: Path, dst: Path) -> None:
    """Move without ever overwriting dst. Across drives: copy, verify, then unlink."""
    if os.path.lexists(dst):
        raise FileExistsError(errno.EEXIST, "destination already exists", str(dst))
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.rename(src, dst)
        return
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
    info = src.stat()
    partial = dst.with_name(dst.name + PARTIAL_SUFFIX)
    try:
        if sys.platform == "darwin":  # cp keeps Finder tags and other xattrs
            subprocess.run(["/bin/cp", "-p", str(src), str(partial)],
                           check=True, capture_output=True, text=True)
            with open(partial, "rb") as handle:
                os.fsync(handle.fileno())
        else:
            with open(src, "rb") as reader, open(partial, "xb") as writer:
                shutil.copyfileobj(reader, writer, 4 * 1024 * 1024)
                writer.flush()
                os.fsync(writer.fileno())  # Windows can only sync a writable handle
            shutil.copystat(src, partial)
        if _sha256(src) != _sha256(partial):
            raise OSError("copy verification failed; original left in place")
        os.utime(partial, ns=(info.st_atime_ns, info.st_mtime_ns))
        os.rename(partial, dst)
    except subprocess.CalledProcessError as exc:
        partial.unlink(missing_ok=True)
        raise OSError(f"copy failed: {exc.stderr.strip()}") from exc
    except BaseException:
        if partial.exists():
            _unlink(partial)
        raise
    _unlink(src)


def _same_mtime(actual_ns: int, expected_ns: int) -> bool:
    return abs(actual_ns - expected_ns) <= MTIME_TOLERANCE_NS


def _restore_exact_mtime(path: Path, expected_ns: int) -> None:
    """Undo rounding by the quarantine drive, which also keeps the cache valid."""
    info = path.stat()
    if info.st_mtime_ns != expected_ns and _same_mtime(info.st_mtime_ns, expected_ns):
        os.utime(path, ns=(info.st_atime_ns, expected_ns))


def free_name(path: Path) -> Path:
    candidate, n = path, 1
    while os.path.lexists(candidate):
        candidate = path.with_name(f"{path.stem}__{n}{path.suffix}")
        n += 1
    return candidate


def prepare_folder(root: Path) -> None:
    """Create an output folder and mark it so no later scan ever enters it."""
    root.mkdir(parents=True, exist_ok=True)
    marker = root / QUARANTINE_MARKER
    if not marker.exists():
        marker.write_text("Created by face_quarantine.py. Scans skip this folder.\n")


class Manifest:
    """Append-only journal for one quarantine run."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.root: Path
        self.entries: dict[int, Entry] = {}

    @classmethod
    def create(cls, root: Path, input_root: Path) -> "Manifest":
        prepare_folder(root)
        folder = root / MANIFEST_DIR
        folder.mkdir(exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        manifest = cls(free_name(folder / f"manifest-{stamp}.jsonl"))
        manifest.root = root
        manifest._append({"op": "header", "version": 1, "quarantine": str(root),
                          "input": str(input_root)})
        return manifest

    @classmethod
    def load(cls, path: Path) -> "Manifest":
        manifest = cls(path)
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError as exc:
            raise ManifestError(f"{path} is not a quarantine manifest") from exc
        records = []
        for number, line in enumerate(lines, 1):
            try:
                records.append(json.loads(line))
            except ValueError as exc:
                if number == len(lines):  # torn final write after a crash
                    log.warning("%s: ignoring incomplete last line", path)
                    break
                raise ManifestError(f"{path}:{number}: invalid JSON") from exc
        if not records or records[0].get("op") != "header" or records[0].get("version") != 1:
            raise ManifestError(f"{path} is not a quarantine manifest")
        # Use the manifest's own location so a remounted/renamed drive still works.
        in_place = path.resolve().parent
        manifest.root = (in_place.parent if in_place.name == MANIFEST_DIR
                         else Path(records[0]["quarantine"]).resolve())
        if not (manifest.root / QUARANTINE_MARKER).is_file():
            raise ManifestError(f"{manifest.root} is not a quarantine folder (marker missing)")
        for record in records[1:]:
            if record["op"] == "intent":
                dst = manifest.root / record["dst"]
                if manifest.root not in dst.parent.resolve().parents and dst.parent.resolve() != manifest.root:
                    raise ManifestError(f"{path}: entry escapes the quarantine folder: {dst}")
                manifest.entries[record["id"]] = Entry(
                    record["id"], Path(record["src"]), dst, record["size"],
                    record["mtime_ns"], record.get("score"))
            else:
                manifest.entries[record["id"]].state = record["op"]
        return manifest

    def _append(self, record: dict) -> None:
        # Reopened per record; start on a fresh line in case the last write was torn.
        with open(self.path, "ab+") as handle:
            if handle.tell() > 0:
                handle.seek(-1, os.SEEK_END)
                if handle.read(1) != b"\n":
                    self._drop_torn_line(handle)
            handle.write(json.dumps(record).encode("ascii") + b"\n")
            handle.flush()
            os.fsync(handle.fileno())

    @staticmethod
    def _drop_torn_line(handle) -> None:
        handle.seek(0)
        handle.truncate(handle.read().rfind(b"\n") + 1)

    def mark(self, entry: Entry, state: str) -> None:
        self._append({"op": state, "id": entry.id,
                      "at": datetime.now().isoformat(timespec="seconds")})
        entry.state = state

    def move_in(self, src: Path, relative: Path, size: int, mtime_ns: int,
                score: float | None) -> Path:
        """Quarantine one file. Raises OSError, leaving the original in place."""
        info = os.lstat(src)
        if not stat.S_ISREG(info.st_mode) or (info.st_size, info.st_mtime_ns) != (size, mtime_ns):
            raise OSError("file changed since it was scanned; scan again")
        dst = free_name(self.root / relative)
        entry = Entry(len(self.entries), src, dst, size, mtime_ns, score)
        self._append({"op": "intent", "id": entry.id, "src": str(src),
                      "dst": dst.relative_to(self.root).as_posix(), "size": size,
                      "mtime_ns": mtime_ns, "score": score})
        self.entries[entry.id] = entry
        try:
            safe_move(src, dst)
        except OSError:
            # If dst exists the copy succeeded but unlinking the original did
            # not. Leave it as "intent": rollback knows how to resolve that.
            if not os.path.lexists(dst):
                self.mark(entry, "failed")
            raise
        self.mark(entry, "done")
        return dst


def find_manifests(target: Path) -> list[Manifest]:
    """Accept a manifest file or a quarantine folder (newest run first)."""
    if target.is_file():
        return [Manifest.load(target)]
    # On exFAT/FAT, macOS adds a binary "._name" companion next to each file.
    paths = sorted((p for p in (target / MANIFEST_DIR).glob("*.jsonl")
                    if not p.name.startswith("._")), reverse=True)
    if not paths:
        raise ManifestError(f"no manifests found in {target / MANIFEST_DIR}")
    return [Manifest.load(p) for p in paths]


def _selected(entry: Entry, only: Sequence[str]) -> bool:
    return not only or any(
        fnmatch.fnmatch(str(path), pattern) or str(path) == os.path.abspath(pattern)
        for pattern in only for path in (entry.src, entry.dst))


def _prune_empty(root: Path, folders: Iterable[Path]) -> None:
    for folder in sorted(set(folders), key=lambda p: len(p.parts), reverse=True):
        while folder != root and root in folder.parents:
            try:
                folder.rmdir()  # only ever succeeds on an empty directory
            except OSError:
                break
            folder = folder.parent


def rollback(target: Path, only: Sequence[str], dry_run: bool) -> Outcome:
    """Return files to their original paths."""
    outcome = Outcome()
    for manifest in find_manifests(target):
        entries = [e for e in manifest.entries.values()
                   if e.state in ("intent", "done") and _selected(e, only)]
        touched = []
        for entry in tqdm(entries, desc=f"Rollback {manifest.path.name}", unit="file"):
            in_quarantine, at_source = os.path.lexists(entry.dst), os.path.lexists(entry.src)
            try:
                if not in_quarantine:
                    if at_source:  # never moved, or already put back by hand
                        if not dry_run:
                            manifest.mark(entry, "restored")
                        continue
                    raise FileNotFoundError(f"missing from quarantine: {entry.dst}")
                if at_source:
                    # A cross-drive move interrupted in either direction leaves
                    # two identical copies; keep the original.
                    if _sha256(entry.src) != _sha256(entry.dst):
                        raise FileExistsError(f"original path is occupied, not overwriting: {entry.src}")
                    if not dry_run:
                        _unlink(entry.dst)
                elif dry_run:
                    tqdm.write(f"would restore {entry.src}")
                else:
                    safe_move(entry.dst, entry.src)
                if not dry_run:
                    _restore_exact_mtime(entry.src, entry.mtime_ns)
                    manifest.mark(entry, "restored")
                    touched.append(entry.dst.parent)
                outcome.done += 1
            except OSError as exc:
                outcome.problems.append(f"{entry.src}: {exc}")
                tqdm.write(f"NOT RESTORED {entry.src}: {exc}", file=sys.stderr)
        _prune_empty(manifest.root, touched)
    print(f"{'Would restore' if dry_run else 'Restored'} {outcome.done} file(s), "
          f"{len(outcome.problems)} problem(s).")
    return outcome


def delete_quarantined(target: Path, assume_yes: bool, dry_run: bool,
                       ask: Callable[[str], str] = input) -> Outcome:
    """Permanently delete manifest-listed files. Never touches anything else."""
    manifests = find_manifests(target)
    doomed: list[tuple[Manifest, Entry]] = []
    outcome = Outcome()
    for manifest in manifests:
        for entry in manifest.entries.values():
            if entry.state not in ("intent", "done") or not os.path.lexists(entry.dst):
                continue
            info = os.lstat(entry.dst)
            if entry.state == "intent" and os.path.lexists(entry.src):
                reason = "move was interrupted; run --rollback first"
            elif not stat.S_ISREG(info.st_mode) or info.st_size != entry.size \
                    or not _same_mtime(info.st_mtime_ns, entry.mtime_ns):
                reason = "changed since it was quarantined"
            else:
                doomed.append((manifest, entry))
                continue
            outcome.problems.append(f"{entry.dst}: {reason}")
            print(f"SKIPPED {entry.dst}: {reason}", file=sys.stderr)
    if not doomed:
        print("Nothing to delete.")
        return outcome
    size_gb = sum(e.size for _, e in doomed) / 1e9
    for _, entry in doomed[:10]:
        print(f"  {entry.dst}")
    if len(doomed) > 10:
        print(f"  ... and {len(doomed) - 10} more")
    print(f"{len(doomed)} file(s), {size_gb:.2f} GB in {manifests[0].root}")
    if dry_run:
        print("Dry run: nothing deleted.")
        return outcome
    if not assume_yes:
        if not sys.stdin.isatty():
            print("Refusing to delete without a terminal prompt; pass --yes.", file=sys.stderr)
            outcome.problems.append("not confirmed")
            return outcome
        if ask("PERMANENTLY delete these files? This cannot be undone. Type DELETE: ") != "DELETE":
            print("Cancelled; nothing deleted.")
            return outcome
    touched = []
    for manifest, entry in tqdm(doomed, desc="Deleting", unit="file"):
        try:
            _unlink(entry.dst)
            manifest.mark(entry, "deleted")
            touched.append(entry.dst.parent)
            outcome.done += 1
        except OSError as exc:
            outcome.problems.append(f"{entry.dst}: {exc}")
            tqdm.write(f"NOT DELETED {entry.dst}: {exc}", file=sys.stderr)
    _prune_empty(manifests[0].root, touched)
    print(f"Deleted {outcome.done} file(s), {len(outcome.problems)} problem(s).")
    return outcome
