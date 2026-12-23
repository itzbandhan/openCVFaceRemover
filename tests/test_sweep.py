"""Automatic deletion. Only ever runs on folders inside a temporary directory."""
from __future__ import annotations

import csv
import json
import os
import time
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
from PIL import Image

from facequarantine import machine, media, scan, sweep, web
from facequarantine.cache import ScanResult
from facequarantine.engine import Face
from facequarantine.matching import References
from tests import test_web

COLOURS = {"target": (200, 20, 20), "doubtful": (20, 200, 20), "stranger": (200, 200, 20), "none": (20, 20, 200)}


def vector(similarity: float) -> np.ndarray:
    v = np.zeros(512, np.float32)
    v[0], v[1] = similarity, np.sqrt(1 - similarity ** 2)
    return v


class HalvesEngine:
    """Each half of the picture is one face, identified by its colour."""
    provider = "fake"

    def __init__(self, *_):
        pass

    def faces(self, bgr):
        found, width = [], bgr.shape[1]
        halves = [bgr[:, :width // 2], bgr[:, width // 2:]]
        if np.abs(halves[0].mean((0, 1)) - halves[1].mean((0, 1))).max() < 20:
            halves = halves[:1]
        for half in halves:
            blue, green, red = half.reshape(-1, 3).mean(axis=0) > 100
            if red or green:
                found.append(Face(0.9, (0, 0, 60, 60), vector(0.4 if not red else 0.0 if green else 1.0)))
        return found


def picture(path: Path, *kinds: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.zeros((100, 100, 3), np.uint8)
    data[:, :50], data[:, 50:] = COLOURS[kinds[0]], COLOURS[kinds[-1]]
    Image.fromarray(data).save(path)
    return path


def clip(path: Path, *kinds: str) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 120))
    for kind in kinds:  # two seconds each: one sampled frame
        for _ in range(20):
            writer.write(np.full((120, 160, 3), COLOURS[kind][::-1], np.uint8))
    writer.release()
    return path


class SweepTest(test_web.WebTest):
    """Reuses the HTTP helpers; the inherited tests are switched off below."""

    def setUp(self):
        super().setUp()
        self.engine.stop()
        self.engine = mock.patch.object(web, "FaceEngine", HalvesEngine)
        self.engine.start()
        self.user, self.drive = self.root / "user", self.root / "drive"
        self.user.mkdir()
        self.drive.mkdir()
        environment = mock.patch.dict(os.environ, {
            "FACE_QUARANTINE_PLACES": os.pathsep.join([str(self.user), str(self.drive)]),
            "FACE_QUARANTINE_USER_HOME": str(self.user)})
        environment.start()
        self.addCleanup(environment.stop)
        self.restart()

    def restart(self):
        self.app = web.App(self.root / "home", auto=True)
        self.server.RequestHandlerClass.app = self.app

    def refs(self, *people):
        for n, kinds in enumerate(people):
            data = picture(self.root / "up.png", *kinds).read_bytes()
            self.assertEqual(self.raw("POST", f"/api/refs/add?name=p{n}.png", data)[0], 200)
        self.post("/api/refs/check", {})
        self.wait()

    def go(self, state="done", **body):
        self.post("/api/sweep/start", {"confirm": "DELETE", **body})
        return self.wait(state)

    def log_rows(self):
        with open(next((self.root / "home/logs").glob("*.csv")), newline="") as handle:
            return list(csv.DictReader(handle))

    def test_deletes_only_photos_with_the_person(self):
        gone = [picture(self.user / "Pictures/alone.jpg", "target"),
                picture(self.user / "Pictures/together.png", "stranger", "target"),
                picture(self.user / ".local/share/Trash/files/old.jpg", "target"),
                picture(self.drive / ".Trash-1000/files/x.jpg", "target"),
                picture(self.drive / "_face_quarantine/earlier.jpg", "target"),
                clip(self.drive / "both.mp4", "none", "target", "target")]
        (self.drive / "_face_quarantine/.face_quarantine").touch()
        kept = [picture(self.user / "Pictures/me.jpg", "stranger"), picture(self.drive / "view.jpg", "none"),
                clip(self.drive / "me.mp4", "stranger", "none")]
        broken = self.user / "broken.jpg"
        broken.write_bytes(b"not a photo")
        outside = picture(self.root / "elsewhere/linked.jpg", "target")
        (self.user / "link.jpg").symlink_to(outside)
        (self.user / "linked").symlink_to(outside.parent)
        thumbnail = picture(self.user / ".cache/thumbnails/large/t.png", "none")
        doubtful = picture(self.drive / "a/maybe.jpg", "doubtful")

        self.refs(["target"], ["target"], ["target"])
        job = self.go()
        for path in gone + [thumbnail, doubtful]:
            self.assertFalse(path.exists(), path)
        for path in kept + [broken, outside]:
            self.assertTrue(path.exists(), path)
        self.assertTrue((self.drive / "_set_aside/a/maybe.jpg").exists())
        self.assertIn("Deleted 6 files", job["message"])
        self.assertEqual({r["path"] for r in self.log_rows() if r["action"] == "delete"}, set(map(str, gone)))
        # Reference copies and face data are erased; the log stays.
        self.assertEqual(list((self.root / "home/refs").iterdir()), [])
        self.assertFalse((self.root / "home/face_cache.sqlite").exists())
        # The set-aside folder can be put back from the page.
        self.post("/api/undo", {"id": self.get("/api/quarantines")[0]["id"]})
        self.wait()
        self.assertTrue(doubtful.exists())

    def test_group_photos_cannot_be_references(self):
        photo = picture(self.user / "me.jpg", "stranger")
        self.refs(["target", "stranger"], ["target", "stranger"], ["stranger", "target"], ["stranger"])
        problems = [r["problem"] for r in self.get("/api/refs")["refs"]]
        self.assertTrue(all("someone else" in p for p in problems[:3]), problems)
        self.post("/api/sweep/start", {"confirm": "DELETE"}, ok=400)
        self.assertTrue(photo.exists())

    def test_start_needs_word_enough_photos_and_automatic_mode(self):
        self.refs(["target"], ["target"])
        self.post("/api/sweep/start", {"confirm": "DELETE"}, ok=400)
        self.refs(["target"], ["target"])
        self.post("/api/sweep/start", {"confirm": "delete"}, ok=400)
        self.app.auto = False
        self.post("/api/sweep/start", {"confirm": "DELETE"}, ok=400)

    def test_stop_restart_and_continue(self):
        photos = [picture(self.user / f"{n}.jpg", "target") for n in range(40)]
        self.refs(["target"], ["target"], ["target"])

        class Slow(HalvesEngine):
            def faces(self, bgr):
                time.sleep(0.02)
                return super().faces(bgr)

        self.app._engine = (640, Slow())
        self.post("/api/sweep/start", {"confirm": "DELETE", "erase": False})
        while "Deleted" not in self.get("/api/status")["note"] or self.get("/api/status")["done"] < 3 \
                or self.get("/api/status")["phase"] != "Searching":
            time.sleep(0.01)
        self.post("/api/cancel", {})
        self.wait("cancelled")
        left = sum(p.exists() for p in photos)
        self.assertTrue(0 < left < 40)
        self.restart()
        self.assertTrue(self.get("/api/sweep")["unfinished"])
        self.post("/api/refs/check", {})
        self.wait()
        self.post("/api/sweep/start", {})  # already confirmed
        self.assertIn("Deleted 40 files", self.wait()["message"])
        self.assertFalse(any(p.exists() for p in photos))
        self.assertTrue((self.root / "home/face_cache.sqlite").exists())
        self.assertFalse(self.get("/api/sweep")["unfinished"])

    def test_changing_photos_requires_new_confirmation(self):
        (self.root / "home/sweep.json").write_text(json.dumps({"erase": True, "log": "x"}))
        self.refs(["target"], ["target"], ["target"])
        self.post("/api/sweep/start", {}, ok=400)

    def test_finished_scans_from_the_other_app_are_reused(self):
        photo = picture(self.user / "a.jpg", "target")
        hard = picture(self.user / "b.jpg", "target")
        plain = web.App(self.root / "home")
        self.app = self.server.RequestHandlerClass.app = plain
        self.refs(["target"], ["target"], ["target"])
        for thorough in (True, False):  # the normal scan replaces a.jpg's thorough entry
            hard.rename(self.root / "b.jpg") if not thorough else None
            self.post("/api/scan", {"folders": [str(self.user)], "thorough": thorough})
            self.wait()
        (self.root / "b.jpg").rename(hard)
        self.restart()
        self.refs(["target"], ["target"], ["target"])
        real, decoded = scan.load_image, []
        with mock.patch.object(scan, "load_image", side_effect=lambda p, m: decoded.append(p) or real(p, m)):
            self.go()
        self.assertEqual([p for p in decoded if "user" in p], [])
        self.assertFalse(photo.exists() or hard.exists())

    def test_file_changed_during_scan_survives(self):
        photo = picture(self.user / "a.jpg", "target")
        self.refs(["target"], ["target"], ["target"])
        real = scan.load_image

        def edit(path, side):
            data = real(path, side)
            if path == str(photo):
                os.utime(photo, (1, 1))
            return data

        with mock.patch.object(scan, "load_image", side_effect=edit):
            self.assertIn("could not be removed", self.go()["message"])
        self.assertTrue(photo.exists())

    def test_unreadable_file_is_tried_twice_and_never_blocks_finishing(self):
        once, always = (picture(self.user / n, "target") for n in ("once.jpg", "always.jpg"))
        self.refs(["target"], ["target"], ["target"])
        real, tries = scan.load_image, []

        def flaky(path, side):
            tries.append(path)
            if path == str(always) or tries.count(path) == 1:
                raise media.TransientError("read error")
            return real(path, side)

        with mock.patch.object(scan, "load_image", side_effect=flaky):
            message = self.go()["message"]
        self.assertIn(f"1 could not be read:\n{always}", message)
        self.assertFalse(once.exists())
        self.assertTrue(always.exists())
        self.assertFalse(self.get("/api/sweep")["unfinished"])
        self.assertFalse((self.root / "home/face_cache.sqlite").exists())

    @unittest.skipIf(getattr(os, "geteuid", lambda: 1)() == 0, "needs permissions")
    def test_folder_that_cannot_be_opened_is_reported(self):
        closed = self.user / "closed"
        closed.mkdir(mode=0)
        self.addCleanup(os.chmod, closed, 0o755)
        self.refs(["target"], ["target"], ["target"])
        self.assertIn(f"1 folder(s) could not be opened:\n{closed}", self.go()["message"])

    def test_lost_drive_keeps_everything_for_continue(self):
        photo = picture(self.drive / "a.jpg", "target")
        away = self.root / "away"
        self.refs(["target"], ["target"], ["target"])

        def unplug(path, side):
            if self.drive.exists():
                self.drive.rename(away)
            raise media.TransientError("drive lost")

        with mock.patch.object(scan, "load_image", side_effect=unplug):
            self.assertIn("press Continue", self.go()["message"])
        away.rename(self.drive)
        self.assertTrue(self.get("/api/sweep")["unfinished"])
        self.assertEqual(len(self.get("/api/refs")["refs"]), 3)
        self.post("/api/sweep/start", {})
        self.wait()
        self.assertFalse(photo.exists())

    def test_every_photo_format_is_read(self):
        photos = [picture(self.user / f"x{ext}", "target")
                  for ext in sorted(media.IMAGE_EXTS - media.HEIF_EXTS)]
        self.refs(["target"], ["target"], ["target"])
        self.go()
        self.assertEqual([p.name for p in photos if p.exists()], [])


for name in [n for n in dir(test_web.WebTest) if n.startswith("test_")]:
    setattr(SweepTest, name, None)  # already run by test_web


class DecideTest(unittest.TestCase):
    refs = References(["r"], vector(1.0)[None])

    def result(self, *frames, count=5):
        return ScanResult(frame_count=count, faces=[Face(0.9, (0, 0, 60, 60), vector(s)) for s, _ in frames],
                          timestamps=[t for _, t in frames])

    def test_limits(self):
        for expected, frames, count in (
                ("delete", [(0.51, None)], 1), ("set_aside", [(0.49, None)], 1), ("set_aside", [(0.36, None)], 1),
                ("keep", [(0.34, None)], 1), ("keep", [], 1),
                ("set_aside", [(0.55, 1.0)], 5), ("delete", [(0.55, 1.0), (0.52, 3.0)], 5),
                ("set_aside", [(0.55, 1.0), (0.52, 1.0)], 5),  # same frame twice
                ("delete", [(0.65, 1.0)], 5), ("delete", [(0.55, 1.0)], 1)):
            self.assertEqual(sweep.decide(self.result(*frames, count=count), self.refs)[0], expected, frames)
        self.assertEqual(sweep.decide(ScanResult(status="error"), self.refs)[0], "keep")


class MachineTest(unittest.TestCase):
    MOUNTS = r"""22 28 0:20 / /proc rw,nosuid shared:5 - proc proc rw
28 1 8:2 / / rw,relatime shared:1 - ext4 /dev/sda2 rw
30 28 8:1 / /boot/efi rw shared:2 - vfat /dev/sda1 rw
31 28 8:3 / /home rw shared:3 - ext4 /dev/sda3 rw
32 28 7:1 / /snap/core/1 ro shared:4 - squashfs /dev/loop1 ro
33 28 8:17 / /media/me/Old\040Windows ro,nosuid - fuseblk /dev/sdb1 rw
34 28 8:33 / /run/media/me/usb rw - exfat /dev/sdc1 rw
35 31 0:50 / /home/me/cloud rw - fuse.rclone gdrive: rw
36 28 0:51 / /mnt/nas rw - cifs //nas/share rw
37 28 8:3 /me/Pictures /srv/pictures rw - ext4 /dev/sda3 rw
38 28 0:60 / /run/user/1000/doc rw - fuse.portal portal rw
"""

    def test_typical_computer(self):
        found = {str(p.path): p for p in machine.parse_mounts(self.MOUNTS)}
        self.assertEqual(set(found), {"/", "/home", "/media/me/Old Windows", "/run/media/me/usb"})
        self.assertTrue(found["/media/me/Old Windows"].read_only)
        self.assertLessEqual({"/usr", "/proc", "/home", "/mnt/nas", "/srv/pictures"}, found["/"].skip)
        self.assertIn("/home/me/cloud", found["/home"].skip)
        self.assertNotIn("/home", found["/home"].skip)

    def test_btrfs_subvolumes(self):
        found = machine.parse_mounts("""1 0 0:30 /@ / rw - btrfs /dev/sda2 rw
2 1 0:30 /@home /home rw - btrfs /dev/sda2 rw
""")
        self.assertEqual([str(p.path) for p in found], ["/", "/home"])

    def test_encrypted_home_is_searched(self):
        text = self.MOUNTS.replace("31 28 8:3 / /home rw shared:3 - ext4 /dev/sda3 rw",
                                   "31 28 0:70 / /home/me rw - ecryptfs /home/.ecryptfs/me rw")
        found = {str(p.path): p for p in machine.parse_mounts(text, "/home/me")}
        self.assertIn("/home/me", found)
        self.assertIn("/home/me/cloud", found["/home/me"].skip)

    def test_home_in_var_does_not_enter_cloud_folder(self):
        text = """1 0 8:2 / / rw - ext4 /dev/sda2 rw
2 1 0:50 / /var/home/me/cloud rw - fuse.rclone gdrive: rw
"""
        found = {str(p.path): p for p in machine.parse_mounts(text, "/var/home/me")}
        self.assertEqual(set(found), {"/", "/var/home/me"})
        self.assertIn("/var/home/me/cloud", found["/var/home/me"].skip)

    def test_network_home_is_not_searched(self):
        text = "1 0 8:2 / / rw - ext4 /dev/sda2 rw\n2 1 0:9 / /home rw - nfs4 server:/home rw\n"
        self.assertEqual([str(p.path) for p in machine.parse_mounts(text, "/home/me")], ["/"])

    def test_unopened_partitions(self):
        listing = {"blockdevices": [{"path": "/dev/sda", "size": 512e9, "children": [
            {"path": "/dev/sda1", "fstype": "vfat", "size": 5e8, "mountpoint": "/boot/efi"},
            {"path": "/dev/sda2", "fstype": "ext4", "size": 2e11, "mountpoint": "/"},
            {"path": "/dev/sda3", "fstype": "ntfs", "label": "Windows", "size": 3e11, "mountpoint": None},
            {"path": "/dev/sda4", "fstype": "swap", "size": 8e9, "mountpoint": None},
            {"path": "/dev/sda5", "fstype": "ntfs", "size": "600000000", "mountpoint": None}]}]}
        self.assertEqual(machine.parse_unopened(json.dumps(listing)), ["Windows (300 GB)"])

    @unittest.skipIf(machine.sys.platform == "linux", "guard for other systems")
    def test_refuses_whole_computer_elsewhere(self):
        with mock.patch.dict(os.environ, clear=True), self.assertRaises(RuntimeError):
            machine.places()


if __name__ == "__main__":
    unittest.main()
