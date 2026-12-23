"""Command line: scan into the cache, evaluate from the cache, then move."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import shutil
import sys
from collections import Counter
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path

from tqdm import tqdm

from .cache import Cache
from .engine import DETECTION_FLOOR, FaceEngine
from .matching import (
    BadReferences, FaceFilter, References, add_from_group, build_references, pick_reference_face, score,
)
from .media import IMAGE_EXTS, MediaItem, classify, excluded_ids, walk_media
from .quarantine import (
    Manifest, ManifestError, delete_quarantined, prepare_folder, rollback,
)
from .scan import ScanSettings, scan

log = logging.getLogger("facequarantine")
REF_EXTS = IMAGE_EXTS

# Report order: what needs review first, then problems, then everything else.
STATUS_ORDER = [
    "quarantined", "would_quarantine", "match_not_moved", "move_failed", "maybe",
    "error", "not_cached", "skipped", "no_match", "no_face",
]


@dataclass
class Row:
    path: str
    media_type: str
    best_score: float | None = None
    matched_timestamp_sec: float | None = None
    status: str = ""
    error: str = ""
    all_matched_timestamps_sec: str = ""
    faces: int = 0
    det_score: float | None = None
    best_reference: str = ""
    quarantine_path: str = ""
    size_bytes: int = 0
    face_box: str = ""  # x1 y1 x2 y2 in the downscaled image


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="face_quarantine.py",
        description="Find photos and videos of one person and move them to a reversible "
                    "quarantine. All processing is local.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    g = p.add_argument_group("scan")
    g.add_argument("--refs", type=Path, metavar="DIR", help="folder with 5-15 photos of the person")
    g.add_argument("--input", type=Path, metavar="DIR", help="media library to scan")
    g.add_argument("--quarantine", type=Path, metavar="DIR", help="move matches here")
    g.add_argument("--dry-run", action="store_true",
                   help="report only, move/restore/delete nothing")
    g.add_argument("--from-cache", action="store_true",
                   help="evaluate cached results only; never decode library files")
    g.add_argument("--retry-errors", action="store_true", help="scan files that failed before again")
    g.add_argument("--cache", type=Path, default=Path("face_cache.sqlite"), metavar="FILE")
    g.add_argument("--report", type=Path, metavar="FILE",
                   help="audit log, .csv or .jsonl (default: reports/report-<time>.csv)")
    g.add_argument("--workers", type=int, default=max(2, (os.cpu_count() or 4) // 2),
                   help="parallel decoding threads")
    g.add_argument("--verbose", action="store_true", help="log every skipped or failed file")

    g = p.add_argument_group("matching (can be changed later with --from-cache)")
    g.add_argument("--threshold", type=float, default=0.45, help="cosine similarity for a match")
    g.add_argument("--maybe-threshold", type=float, default=0.35, help="lower bound for near-misses")
    g.add_argument("--copy-maybe", type=Path, metavar="DIR", help="also copy near-misses here for review")
    g.add_argument("--min-det-score", type=float, default=0.6,
                   help=f"ignore faces detected below this confidence (minimum {DETECTION_FLOOR})")
    g.add_argument("--min-face-size", type=float, default=28,
                   help="ignore faces smaller than this many pixels after downscaling")
    g.add_argument("--min-ref-agreement", type=float, default=0.25,
                   help="drop references less similar than this to the others")

    g = p.add_argument_group("detection and video (changing these re-scans affected files)")
    g.add_argument("--device", choices=["auto", "cuda", "coreml", "cpu"], default="auto")
    g.add_argument("--model", default="buffalo_l", help="InsightFace model pack")
    g.add_argument("--det-size", type=int, default=640,
                   help="detector input size, a multiple of 32; 1280 finds smaller faces, slower")
    g.add_argument("--max-side", type=int, default=1920, help="downscale images/frames to this")
    g.add_argument("--frame-interval", type=float, default=2.0, metavar="SEC",
                   help="sample video every SEC seconds")
    g.add_argument("--max-frames", type=int, default=120,
                   help="cap per video; longer videos are sampled more sparsely across their length")

    g = p.add_argument_group("after review (use alone)")
    g.add_argument("--rollback", type=Path, metavar="MANIFEST_OR_DIR",
                   help="move quarantined files back to their original paths")
    g.add_argument("--only", action="append", default=[], metavar="PATH_OR_GLOB",
                   help="with --rollback: restore only matching files (repeatable)")
    g.add_argument("--delete-quarantine", type=Path, metavar="MANIFEST_OR_DIR",
                   help="PERMANENTLY delete quarantined files, after confirmation")
    g.add_argument("--yes", action="store_true", help="skip the deletion prompt")
    return p


def validate(p: argparse.ArgumentParser, a: argparse.Namespace) -> None:
    if a.rollback and a.delete_quarantine:
        p.error("use either --rollback or --delete-quarantine")
    if a.only and not a.rollback:
        p.error("--only works with --rollback")
    if a.rollback or a.delete_quarantine:
        if a.refs or a.input or a.quarantine:
            p.error("--rollback and --delete-quarantine cannot be combined with a scan")
        return
    if not a.refs or not a.input:
        p.error("--refs and --input are required")
    if not a.quarantine and not a.dry_run:
        p.error("pass --quarantine DIR to move matches, or --dry-run to only report")
    for name in ("refs", "input"):
        if not getattr(a, name).is_dir():
            p.error(f"--{name}: not a folder: {getattr(a, name)}")
    if not -1 <= a.maybe_threshold <= a.threshold <= 1:
        p.error("need -1 <= --maybe-threshold <= --threshold <= 1")
    if a.min_det_score < DETECTION_FLOOR:
        p.error(f"--min-det-score cannot be below {DETECTION_FLOOR}")
    if a.det_size < 32 or a.det_size % 32:
        p.error("--det-size must be a multiple of 32")
    if a.workers < 1 or a.max_frames < 1 or a.max_side < 64 or a.frame_interval <= 0:
        p.error("--workers, --max-frames, --max-side and --frame-interval must be positive")
    if a.report and a.report.suffix.lower() not in (".csv", ".jsonl"):
        p.error("--report must end in .csv or .jsonl")

    a.input, a.refs = a.input.resolve(), a.refs.resolve()
    if a.input == a.refs or a.refs in a.input.parents:
        p.error("--refs must not be, or contain, the --input folder")
    for name in ("quarantine", "copy_maybe"):
        folder = getattr(a, name)
        if folder is None:
            continue
        folder = folder.resolve()
        setattr(a, name, folder)
        if folder.exists() and not folder.is_dir():
            p.error(f"--{name.replace('_', '-')} is not a folder: {folder}")
        for other in (a.input, a.refs):
            same = folder.exists() and os.path.samefile(folder, other)
            if same or folder == other or folder in other.parents:
                p.error(f"--{name.replace('_', '-')} must not be, or contain, {other}")


def load_references(a: argparse.Namespace, cache: Cache, settings: ScanSettings, engine,
                    notes: dict[str, str] | None = None, alone: bool = False) -> References:
    """Validate the reference folder. notes receives {file name: problem, or "" if used}."""
    notes = {} if notes is None else notes
    paths = sorted(p for p in a.refs.iterdir()
                   if p.suffix.lower() in REF_EXTS and not p.name.startswith("._"))
    items = [i for i in (classify(str(p)) for p in paths) if i and not i.skip_reason and not i.walk_error]
    signature = settings.signature("image")
    uncached = scan([i for i in items if cache.status(i, signature) is None],
                    cache, settings, engine, a.workers, "References")
    accept = FaceFilter(max(a.min_det_score, 0.6), max(a.min_face_size, 40))
    chosen, groups = {}, {}
    log.info("References in %s:", a.refs)
    for item in items:
        name = os.path.basename(item.path)
        result = cache.load(item, signature)
        face, why = pick_reference_face(result, accept, alone) if result else (None, uncached.get(item.path, "failed"))
        if face is None:
            notes[name] = why
            if result and len(result.faces) > 1 and not alone:
                groups[name] = result
            else:
                log.warning("  UNUSABLE %s: %s", name, why)
        else:
            chosen[name], notes[name] = face, ""
            log.info("  ok %s (detection %.2f)", name, face.det_score)
    if groups and not chosen:
        raise BadReferences("need at least one photo where this person is alone")
    refs = build_references(chosen, a.min_ref_agreement)
    notes.update(refs.excluded)
    for name, result in groups.items():
        if add_from_group(refs, name, result, accept):
            notes[name] = ""
            log.info("  ok %s (found among %d faces)", name, len(result.faces))
        else:
            log.warning("  UNUSABLE %s: %s", name, notes[name])
    log.info("Using %d of %d reference photo(s).", len(refs.names), len(items))
    if len(refs.names) < 5:
        log.warning("Fewer than 5 usable references: expect more missed photos. "
                    "Add varied angles, lighting and ages.")
    elif len(refs.names) > 15:
        log.warning("More than 15 references adds little and slightly raises false matches.")
    return refs


def evaluate(a: argparse.Namespace, items: list[MediaItem], cache: Cache, settings: ScanSettings,
             refs: References, uncached: dict[str, str]) -> tuple[list[Row], int]:
    accept = FaceFilter(a.min_det_score, a.min_face_size)
    rows: list[Row] = []
    sparse = 0
    for item in tqdm(items, desc="Matching", unit="file"):
        row = Row(item.path, item.media_type, size_bytes=item.size)
        rows.append(row)
        if item.walk_error:
            row.status, row.error = "error", item.walk_error
            continue
        if item.skip_reason:
            row.status, row.error = "skipped", item.skip_reason
            continue
        if item.path in uncached:
            row.status, row.error = "error", uncached[item.path]
            continue
        result = cache.load(item, settings.signature(item.media_type))
        if result is None:
            row.status, row.error = "not_cached", "no cached result for this file and these settings"
            continue
        row.error = result.error
        if result.status == "error":
            row.status = "error"
            continue
        if item.media_type == "video" and result.duration_sec > a.frame_interval * a.max_frames:
            sparse += 1
        match = score(result, refs, accept, a.threshold)
        row.faces, row.det_score, row.best_reference = match.face_count, match.det_score, match.reference
        row.face_box = " ".join(f"{v:.0f}" for v in match.bbox or ())
        row.best_score, row.matched_timestamp_sec = match.best_score, match.timestamp
        row.all_matched_timestamps_sec = ";".join(f"{t:.2f}" for t in match.matched_timestamps)
        if match.best_score is None:
            row.status = "no_face"
        elif match.best_score >= a.threshold:
            row.status = "would_quarantine" if a.dry_run else "match_not_moved"
        elif match.best_score >= a.maybe_threshold:
            row.status = "maybe"
        else:
            row.status = "no_match"
    return rows, sparse


def quarantine_matches(a: argparse.Namespace, rows: list[Row], by_path: dict[str, MediaItem]) -> Path | None:
    matches = [r for r in rows if r.status == "match_not_moved"]
    if not matches:
        return None
    manifest = Manifest.create(a.quarantine, a.input)
    for row in tqdm(matches, desc="Quarantining", unit="file"):
        item, src = by_path[row.path], Path(row.path)
        try:
            dst = manifest.move_in(src, src.relative_to(a.input), item.size, item.mtime_ns, row.best_score)
            row.status, row.quarantine_path = "quarantined", str(dst)
        except OSError as exc:
            row.status, row.error = "move_failed", str(exc)
    return manifest.path


def copy_near_misses(a: argparse.Namespace, rows: list[Row]) -> None:
    prepare_folder(a.copy_maybe)
    for row in rows:
        if row.status != "maybe":
            continue
        dst = a.copy_maybe / Path(row.path).relative_to(a.input)
        if os.path.lexists(dst):
            continue
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(row.path, dst)
        except OSError as exc:
            row.error = f"copy failed: {exc}"


def write_report(path: Path, rows: list[Row]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(rows, key=lambda r: (STATUS_ORDER.index(r.status), -(r.best_score or -1.0), r.path))
    records = []
    for row in ordered:
        record = asdict(row)
        for name, digits in (("best_score", 4), ("matched_timestamp_sec", 2), ("det_score", 3)):
            if record[name] is not None:
                record[name] = round(record[name], digits)
        records.append(record)
    if path.suffix.lower() == ".jsonl":
        with open(path, "w", encoding="utf-8") as handle:
            handle.writelines(json.dumps(r) + "\n" for r in records)
    else:
        with open(path, "w", encoding="utf-8", errors="surrogateescape", newline="") as handle:
            writer = csv.DictWriter(handle, [f.name for f in fields(Row)])
            writer.writeheader()
            writer.writerows(records)


def run_scan(a: argparse.Namespace) -> int:
    settings = ScanSettings(a.model, a.det_size, a.max_side, a.frame_interval, a.max_frames)
    report = a.report or Path("reports") / f"report-{datetime.now():%Y%m%d-%H%M%S}.csv"
    loaded: list[FaceEngine] = []

    def engine() -> FaceEngine:  # loaded only if something actually needs decoding
        if not loaded:
            log.info("Loading model %s (first run downloads about 290 MB)...", a.model)
            loaded.append(FaceEngine(a.model, a.device, a.det_size))
            log.info("Running on %s", loaded[0].provider)
        return loaded[0]

    cache = Cache(a.cache)
    try:
        refs = load_references(a, cache, settings, engine)

        excluded = excluded_ids([a.refs, a.quarantine, a.copy_maybe])
        items = list(tqdm(walk_media(a.input, excluded), desc="Listing", unit="file"))
        todo: list[MediaItem] = []
        cached = 0
        for item in items:
            if item.skip_reason or item.walk_error:
                (log.warning if item.media_type == "directory" else log.debug)(
                    "skip %s: %s", item.path, item.skip_reason or item.walk_error)
                continue
            state = cache.status(item, settings.signature(item.media_type))
            if state == "ok" or (state == "error" and not a.retry_errors):
                cached += 1
            else:
                todo.append(item)
        log.info("%d media file(s): %d cached, %d to scan", len(items), cached, len(todo))
        uncached: dict[str, str] = {}
        if not a.from_cache:
            uncached = scan(todo, cache, settings, engine, a.workers)

        rows, sparse = evaluate(a, items, cache, settings, refs, uncached)
        for row in rows:
            if row.status == "error":
                log.debug("error %s: %s", row.path, row.error)
        manifest = None
        try:  # the report is written even if moving is interrupted
            if not a.dry_run:
                manifest = quarantine_matches(a, rows, {i.path: i for i in items})
            if a.copy_maybe and not a.dry_run:
                copy_near_misses(a, rows)
        finally:
            write_report(report, rows)
    finally:
        cache.close()

    counts = Counter(r.status for r in rows)
    print("\n" + "\n".join(f"{counts[s]:>8}  {s}" for s in STATUS_ORDER if counts[s]))
    if sparse:
        print(f"{sparse} long video(s) hit --max-frames and were sampled more sparsely than "
              f"every {a.frame_interval:g}s; raise --max-frames for a closer look.")
    if counts["not_cached"]:
        print("Some files are not cached for these settings; run without --from-cache to scan them.")
    print(f"Report: {report}")
    if manifest:
        print(f"Manifest: {manifest}\nUndo with: python face_quarantine.py --rollback '{manifest}'")
    return 1 if counts["move_failed"] else 0


def main(argv: list[str] | None = None) -> int:
    p = parser()
    a = p.parse_args(argv)
    validate(p, a)
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    log.setLevel(logging.DEBUG if a.verbose else logging.INFO)
    try:
        if a.rollback:
            return 1 if rollback(a.rollback, a.only, a.dry_run).problems else 0
        if a.delete_quarantine:
            return 1 if delete_quarantined(a.delete_quarantine, a.yes, a.dry_run).problems else 0
        return run_scan(a)
    except KeyboardInterrupt:
        print("\nInterrupted. Finished files are cached; run the same command to resume.", file=sys.stderr)
        return 130
    except (BadReferences, ManifestError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
