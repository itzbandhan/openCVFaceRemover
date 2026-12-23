"""Workflow and safety tests. A fake engine replaces the model, so no download:
a mostly red image contains the target, green a stranger, anything else no face.

Run: python -m unittest discover -t . tests
"""
from __future__ import annotations

import contextlib
import csv
import errno
import hashlib
import io
import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
from PIL import Image

from facequarantine import cli, media, quarantine, scan
from facequarantine.engine import Face
from facequarantine.media import sample_times

COLOURS = {"target": (200, 20, 20), "other": (20, 200, 20), "none": (20, 20, 200)}


class FakeEngine:
    provider = "fake"

    def __init__(self, *_):
        pass

    def faces(self, bgr):
        blue, green, red = bgr.reshape(-1, 3).mean(axis=0)
        vector = np.zeros(512, np.float32)
        if red > 90 and green < 90:
            vector[0] = 1
        elif green > 90 and red < 90:
            vector[0], vector[1] = 0.4, np.sqrt(1 - 0.16)  # similarity 0.40: a near-miss
        else:
            return []
        return [Face(0.9, (0, 0, 60, 60), vector)]


def snapshot(root: Path) -> dict:
    return {str(p.relative_to(root)): (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
            for p in root.rglob("*") if p.is_file()}


class WorkflowTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.lib, self.refs, self.q = (self.root / n for n in ("lib", "refs", "q"))
        for i in range(5):
            self.image(self.refs / f"r{i}.jpg", "target")
        self.image(self.lib / "a/me.jpg", "target")
        self.image(self.lib / "b/me.jpg", "target")
        self.image(self.lib / "a/friend.png", "other")
        self.image(self.lib / "sky.webp", "none")
        patcher = mock.patch.object(cli, "FaceEngine", FakeEngine)
        patcher.start()
        self.addCleanup(patcher.stop)

    @staticmethod
    def image(path: Path, kind: str, size=(100, 100)):
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", size, COLOURS[kind]).save(path)

    def run_cli(self, *args):
        self.out = io.StringIO()
        with contextlib.redirect_stdout(self.out), contextlib.redirect_stderr(self.out):
            try:
                return cli.main([str(a) for a in args])
            except SystemExit as exc:
                return exc.code

    def scan(self, *args, refs=None):
        code = self.run_cli("--refs", refs or self.refs, "--input", self.lib,
                            "--cache", self.root / "c.sqlite", "--report", self.root / "r.csv", *args)
        report = self.root / "r.csv"
        self.rows = {}
        if report.exists():
            with open(report, newline="") as handle:
                self.rows = {os.path.relpath(r["path"], self.lib): r for r in csv.DictReader(handle)}
        return code

    def manifest(self) -> Path:
        return next((self.q / "_manifests").glob("*.jsonl"))

    # --- scanning and cache

    def test_dry_run_moves_nothing_and_reports_every_status(self):
        (self.lib / "bad.jpg").write_bytes(b"not a jpeg")
        (self.lib / "bad.mp4").write_bytes(b"not a video")
        (self.lib / "shot.cr2").write_bytes(b"raw")
        (self.lib / "notes.txt").write_text("ignored")
        before = snapshot(self.lib)
        self.assertEqual(self.scan("--dry-run", "--quarantine", self.q), 0)
        self.assertEqual({k: r["status"] for k, r in self.rows.items()}, {
            "a/me.jpg": "would_quarantine", "b/me.jpg": "would_quarantine", "a/friend.png": "maybe",
            "sky.webp": "no_face", "bad.jpg": "error", "bad.mp4": "error", "shot.cr2": "skipped"})
        self.assertEqual(snapshot(self.lib), before)
        self.assertFalse(self.q.exists())

    def test_from_cache_rechecks_threshold_without_decoding(self):
        self.scan("--dry-run")
        with mock.patch.object(scan, "load_image", side_effect=AssertionError("decoded")), \
                mock.patch.object(cli, "FaceEngine", side_effect=AssertionError("model loaded")):
            self.assertEqual(self.scan("--dry-run", "--from-cache", "--threshold", "0.39"), 0)
        self.assertEqual(self.rows["a/friend.png"]["status"], "would_quarantine")

    def test_changed_file_is_rescanned_and_from_cache_flags_it(self):
        self.scan("--dry-run")
        self.image(self.lib / "sky.webp", "target", (120, 120))
        self.scan("--dry-run", "--from-cache")
        self.assertEqual(self.rows["sky.webp"]["status"], "not_cached")
        self.scan("--dry-run")
        self.assertEqual(self.rows["sky.webp"]["status"], "would_quarantine")

    def test_interrupt_then_resume_only_does_the_rest(self):
        for i in range(30):
            self.image(self.lib / f"many/{i:02}.jpg", "other")
        calls = {"n": 0}

        class Interrupting(FakeEngine):
            def faces(self, bgr):
                calls["n"] += 1
                if calls["n"] == 20:
                    raise KeyboardInterrupt
                return super().faces(bgr)

        with mock.patch.object(cli, "FaceEngine", Interrupting):
            self.assertEqual(self.scan("--quarantine", self.q), 130)
        self.assertTrue((self.lib / "a/me.jpg").exists())
        with contextlib.closing(sqlite3.connect(self.root / "c.sqlite")) as db:
            done = {row[0] for row in db.execute("SELECT path FROM files")}
        self.assertGreater(len(done), 5)
        decoded = []
        real = scan.load_image
        with mock.patch.object(scan, "load_image", side_effect=lambda p, m: decoded.append(p) or real(p, m)):
            self.assertEqual(self.scan("--dry-run"), 0)
        self.assertFalse(done & set(decoded))
        self.assertEqual(len(done) + len(decoded), 39)  # 5 refs + 34 files, each once
        self.assertEqual(len(self.rows), 34)

    def test_errors_cached_unless_transient(self):
        (self.lib / "bad.jpg").write_bytes(b"junk")
        self.scan("--dry-run")
        with mock.patch.object(scan, "load_image", side_effect=AssertionError("decoded")):
            self.scan("--dry-run")
            self.assertEqual(self.rows["bad.jpg"]["status"], "error")
        self.image(self.lib / "flaky.jpg", "target")
        real = Image.open
        with mock.patch.object(media.Image, "open", side_effect=OSError(errno.EIO, "disk gone")):
            self.scan("--dry-run")
        self.assertEqual(self.rows["flaky.jpg"]["status"], "error")
        self.assertIs(Image.open, real)
        self.scan("--dry-run")
        self.assertEqual(self.rows["flaky.jpg"]["status"], "would_quarantine")

    def test_nested_refs_quarantine_and_libraries_are_not_scanned(self):
        refs = self.lib / "refs"
        for i in range(5):
            self.image(refs / f"r{i}.jpg", "target")
        self.image(self.lib / "X.photoslibrary/originals/me.jpg", "target")
        self.q = self.lib / "quarantine"
        self.assertEqual(self.scan("--quarantine", self.q, refs=refs), 0)
        self.assertEqual(self.rows["X.photoslibrary"]["status"], "skipped")
        self.assertTrue((self.lib / "X.photoslibrary/originals/me.jpg").exists())
        self.assertEqual(len(list(refs.iterdir())), 5)
        # A later run pointed at another quarantine must not enter the first.
        self.scan("--quarantine", self.root / "q2", refs=refs)
        self.assertFalse([p for p in self.rows if "me.jpg" in p])

    def test_wrong_person_reference_is_excluded(self):
        self.image(self.refs / "zz_wrong.jpg", "other")
        with self.assertLogs("facequarantine", "WARNING") as logs:
            self.scan("--dry-run", "--min-ref-agreement", "0.5")
        self.assertIn("EXCLUDED zz_wrong.jpg", "\n".join(logs.output))
        self.assertEqual(self.rows["a/friend.png"]["status"], "maybe")

    def test_dangerous_folders_refused(self):
        for q in (self.lib, self.root):
            self.assertEqual(self.scan("--quarantine", q), 2)
        self.assertEqual(self.scan("--dry-run", refs=self.root), 2)
        self.assertEqual(self.scan(), 2)

    # --- quarantine, rollback, delete

    def test_quarantine_then_rollback_is_exact(self):
        before = snapshot(self.lib)
        self.assertEqual(self.scan("--quarantine", self.q), 0)
        self.assertTrue((self.q / "a/me.jpg").exists() and (self.q / "b/me.jpg").exists())
        self.assertFalse((self.lib / "a/me.jpg").exists())
        self.assertEqual(self.run_cli("--rollback", self.manifest()), 0)
        self.assertEqual(snapshot(self.lib), before)
        self.assertEqual(self.run_cli("--rollback", self.q), 0)  # safe to repeat
        self.assertEqual(snapshot(self.lib), before)

    def test_selective_rollback_then_delete_the_rest(self):
        self.scan("--quarantine", self.q)
        self.assertEqual(self.run_cli("--rollback", self.q, "--only", "*/b/me.jpg"), 0)
        self.assertTrue((self.lib / "b/me.jpg").exists())
        (self.q / "a/unlisted.jpg").write_text("mine")
        self.assertNotEqual(self.run_cli("--delete-quarantine", self.q), 0)  # no TTY, no --yes
        self.assertTrue((self.q / "a/me.jpg").exists())
        self.run_cli("--delete-quarantine", self.q, "--yes", "--dry-run")
        self.assertTrue((self.q / "a/me.jpg").exists())
        self.assertEqual(self.run_cli("--delete-quarantine", self.q, "--yes"), 0)
        self.assertFalse((self.q / "a/me.jpg").exists())
        self.assertTrue((self.q / "a/unlisted.jpg").exists())
        self.assertTrue((self.lib / "b/me.jpg").exists())
        self.assertEqual(self.run_cli("--delete-quarantine", self.q, "--yes"), 0)

    def test_delete_skips_changed_file_and_needs_exact_word(self):
        self.scan("--quarantine", self.q)
        (self.q / "a/me.jpg").write_bytes(b"edited since")
        with mock.patch("sys.stdin.isatty", return_value=True), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            quarantine.delete_quarantined(self.q, False, False, ask=lambda _: "yes")
            self.assertTrue((self.q / "b/me.jpg").exists())
            quarantine.delete_quarantined(self.q, False, False, ask=lambda _: "DELETE")
        self.assertFalse((self.q / "b/me.jpg").exists())
        self.assertTrue((self.q / "a/me.jpg").exists())

    def test_never_overwrites_in_either_direction(self):
        (self.q / "a").mkdir(parents=True)
        (self.q / "a/me.jpg").write_text("already here")
        self.scan("--quarantine", self.q)
        self.assertEqual((self.q / "a/me.jpg").read_text(), "already here")
        self.assertTrue((self.q / "a/me__1.jpg").exists())
        (self.lib / "a/me.jpg").write_text("new file")
        self.assertEqual(self.run_cli("--rollback", self.q), 1)
        self.assertEqual((self.lib / "a/me.jpg").read_text(), "new file")
        self.assertTrue((self.q / "a/me__1.jpg").exists())
        self.assertTrue((self.lib / "b/me.jpg").exists())

    def test_crash_after_move_before_done_is_recoverable(self):
        before = snapshot(self.lib)
        real = quarantine.Manifest.mark

        def crash(self_, entry, state):
            if state == "done":
                raise KeyboardInterrupt
            real(self_, entry, state)

        with mock.patch.object(quarantine.Manifest, "mark", crash):
            self.assertEqual(self.scan("--quarantine", self.q), 130)
        self.assertEqual(len(self.rows), 4)  # report still written
        with open(self.manifest(), "a") as handle:
            handle.write('{"op": "do')  # torn write
        self.assertEqual(self.run_cli("--rollback", self.q), 0)
        self.assertEqual(snapshot(self.lib), before)
        self.assertEqual(self.run_cli("--rollback", self.q), 0)

    def test_failed_cross_drive_unlink_keeps_one_good_original(self):
        before = snapshot(self.lib)
        real_rename, real_unlink = os.rename, os.unlink

        def rename(src, dst):
            if not str(src).endswith(quarantine.PARTIAL_SUFFIX):
                raise OSError(errno.EXDEV, "cross-device")
            real_rename(src, dst)

        def unlink(path, *a, **k):
            if str(path).startswith(str(self.lib)):
                raise PermissionError(errno.EPERM, "locked")
            real_unlink(path, *a, **k)

        with mock.patch.object(quarantine.os, "rename", rename), \
                mock.patch.object(quarantine.os, "unlink", unlink):
            self.assertEqual(self.scan("--quarantine", self.q), 1)
        self.assertEqual(snapshot(self.lib), before)
        self.assertEqual(self.run_cli("--delete-quarantine", self.q, "--yes"), 1)
        self.assertEqual(self.run_cli("--rollback", self.q), 0)
        self.assertEqual(snapshot(self.lib), before)
        self.assertFalse((self.q / "a/me.jpg").exists())

    def test_cross_drive_copy_used_on_linux_and_windows(self):
        before = snapshot(self.lib)
        real_rename = os.rename

        def rename(src, dst):
            if not str(src).endswith(quarantine.PARTIAL_SUFFIX):
                raise OSError(errno.EXDEV, "cross-device")
            real_rename(src, dst)

        with mock.patch.object(quarantine.os, "rename", rename), \
                mock.patch.object(quarantine.sys, "platform", "linux"), \
                mock.patch.object(quarantine.subprocess, "run", side_effect=AssertionError("macOS path")):
            self.assertEqual(self.scan("--quarantine", self.q), 0)
            self.assertFalse((self.lib / "a/me.jpg").exists())
            self.assertEqual(snapshot(self.q)["a/me.jpg"], before["a/me.jpg"])
            self.assertEqual(self.run_cli("--rollback", self.q), 0)
        self.assertEqual(snapshot(self.lib), before)
        self.assertFalse(list(self.q.rglob("*" + quarantine.PARTIAL_SUFFIX)))

    def test_interrupted_cross_drive_rollback_can_be_rerun(self):
        before = snapshot(self.lib)
        self.scan("--quarantine", self.q)
        real_rename, real_unlink = os.rename, os.unlink

        def rename(src, dst):
            if not str(src).endswith(quarantine.PARTIAL_SUFFIX):
                raise OSError(errno.EXDEV, "cross-device")
            real_rename(src, dst)

        def unlink(path, *a, **k):
            if str(path).startswith(str(self.q)):
                raise PermissionError(errno.EPERM, "locked")
            real_unlink(path, *a, **k)

        with mock.patch.object(quarantine.os, "rename", rename), \
                mock.patch.object(quarantine.os, "unlink", unlink):
            self.assertEqual(self.run_cli("--rollback", self.q), 1)
        self.assertTrue((self.q / "a/me.jpg").exists() and (self.lib / "a/me.jpg").exists())
        self.assertEqual(self.run_cli("--rollback", self.q), 0)
        self.assertEqual(snapshot(self.lib), before)
        self.assertFalse((self.q / "a/me.jpg").exists())

    def test_rounded_mtimes_and_appledouble_files_on_exfat(self):
        before = snapshot(self.lib)
        for command in ("--rollback", "--delete-quarantine"):
            self.scan("--quarantine", self.q)
            manifest = self.manifest()
            manifest.with_name("._" + manifest.name).write_bytes(b"\x00\x05\x16\x07\xb0")
            for path in self.q.glob("*/me.jpg"):
                os.utime(path, ns=(0, path.stat().st_mtime_ns // 10**9 * 10**9))
            if command == "--rollback":
                self.assertEqual(self.run_cli(command, self.q), 0)
                self.assertEqual(snapshot(self.lib), before)
            else:
                self.assertEqual(self.run_cli(command, self.q, "--yes"), 0)
                self.assertFalse(list(self.q.glob("*/me*.jpg")))

    def test_file_changed_after_scan_is_not_moved(self):
        self.scan("--dry-run")
        real = quarantine.Manifest.create

        def edit_first(root, input_root):
            os.utime(self.lib / "a/me.jpg", (1, 1))
            return real(root, input_root)

        with mock.patch.object(cli.Manifest, "create", edit_first):
            self.assertEqual(self.scan("--quarantine", self.q), 1)
        self.assertEqual(self.rows["a/me.jpg"]["status"], "move_failed")
        self.assertTrue((self.lib / "a/me.jpg").exists())

    def test_tampered_manifest_cannot_escape_quarantine(self):
        self.scan("--quarantine", self.q)
        path = self.manifest()
        lines = path.read_text().splitlines()
        record = json.loads(lines[1])
        record["dst"] = "../lib/sky.webp"
        path.write_text("\n".join([lines[0], json.dumps(record), *lines[2:]]) + "\n")
        self.assertEqual(self.run_cli("--delete-quarantine", self.q, "--yes"), 2)
        self.assertTrue((self.lib / "sky.webp").exists())

    def test_copy_maybe_keeps_original(self):
        self.scan("--quarantine", self.q, "--copy-maybe", self.root / "maybe")
        self.assertTrue((self.root / "maybe/a/friend.png").exists())
        self.assertTrue((self.lib / "a/friend.png").exists())

    # --- media

    def test_video_reports_timestamp(self):
        path = str(self.lib / "clip.mp4")
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 120))
        for i in range(100):  # target visible from 6s to 8s
            kind = "target" if 60 <= i < 80 else "none"
            writer.write(np.full((120, 160, 3), COLOURS[kind][::-1], np.uint8))
        writer.release()
        self.scan("--dry-run", "--frame-interval", "1")
        row = self.rows["clip.mp4"]
        self.assertEqual(row["status"], "would_quarantine")
        self.assertEqual(row["all_matched_timestamps_sec"], "6.50;7.50")

    def test_drive_lost_mid_video_is_not_cached(self):
        path = self.lib / "clip.mp4"
        path.write_bytes(b"x")
        capture = mock.Mock()
        capture.isOpened.return_value = True
        capture.get.side_effect = lambda prop: {cv2.CAP_PROP_FPS: 10, cv2.CAP_PROP_FRAME_COUNT: 100}.get(prop, 0)
        capture.read.side_effect = [(True, np.zeros((90, 90, 3), np.uint8))] + [(False, None)] * 50
        opens = [mock.mock_open(read_data=b"x")(), OSError(errno.EIO, "drive lost")]
        with mock.patch.object(media.cv2, "VideoCapture", return_value=capture), \
                mock.patch.object(media, "open", side_effect=opens, create=True):
            self.scan("--dry-run")
        self.assertIn("drive lost", self.rows["clip.mp4"]["error"])
        self.scan("--dry-run", "--from-cache")
        self.assertEqual(self.rows["clip.mp4"]["status"], "not_cached")

    def test_sample_times_cover_clip(self):
        self.assertEqual(sample_times(0.4, 2, 100), [0.2])
        times = sample_times(3600, 2, 60)
        self.assertEqual((len(times), times[0], times[-1]), (60, 30, 3570))

    def test_exif_rotation_and_downscale(self):
        path = self.lib / "rot.jpg"
        exif = Image.Exif()
        exif[0x0112] = 6
        Image.new("RGB", (4000, 2000)).save(path, exif=exif)
        self.assertEqual(media.load_image(str(path), 1000).shape, (1000, 500, 3))


if __name__ == "__main__":
    unittest.main()
