"""Find every local drive on a Linux computer. Nothing here needs root."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

LOCAL_FILESYSTEMS = {
    "ext2", "ext3", "ext4", "xfs", "btrfs", "f2fs", "jfs", "reiserfs", "zfs", "bcachefs",
    "ntfs", "ntfs3", "fuseblk", "vfat", "exfat", "hfsplus", "fuse.mergerfs",
}
# Folders at the top of the running system that hold programs, not personal files.
SYSTEM_PATHS = {
    f"/{name}" for name in (
        "bin", "boot", "dev", "etc", "lib", "lib32", "lib64", "libx32", "proc", "root",
        "run", "sbin", "snap", "sys", "usr", "var")}
NETWORK_FILESYSTEMS = {"nfs", "nfs4", "cifs", "smb3", "9p", "ceph", "davfs", "fuse.sshfs", "fuse.rclone"}
SMALLEST_DATA_PARTITION = 1_500_000_000  # smaller ones are boot and recovery partitions


@dataclass(frozen=True)
class Place:
    path: Path
    read_only: bool = False
    skip: frozenset[str] = field(default_factory=frozenset)  # absolute paths not to enter


def _under(path: str, parents: set[str]) -> bool:
    return any(path == p or path.startswith(p + "/") for p in parents)


def parse_mounts(text: str, home: str = "/home") -> list[Place]:
    """Turn /proc/self/mountinfo into the places to search, each visited once.

    home is always covered unless it is on a network drive, even on an unusual
    filesystem (encrypted home) or in a system folder (/var/home).
    """
    mounts = []
    for line in text.splitlines():
        left, _, right = line.partition(" - ")
        fields, after = left.split(), right.split()
        if len(fields) < 6 or len(after) < 1:
            continue
        subtree, point = (re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), f) for f in fields[3:5])
        mounts.append((fields[2], subtree, point, "ro" in fields[5].split(","), after[0]))
    # Every mount is its own place or deliberately ignored, so no walk crosses into another.
    points = {m[2] for m in mounts}
    local = [m for m in mounts if m[4] in LOCAL_FILESYSTEMS
             and (not _under(m[2], SYSTEM_PATHS) or m[2].startswith("/run/media/"))]
    places: list[Place] = []
    seen: list[tuple[str, str]] = []
    for device, subtree, point, read_only, _ in sorted(local, key=lambda m: (len(m[1]), len(m[2]))):
        prefix = subtree.rstrip("/")
        if any(device == d and (prefix == s or prefix.startswith(s + "/")) for d, s in seen):
            continue  # a second view (bind mount) of files already covered
        seen.append((device, prefix))
        skip = points - {point} | (SYSTEM_PATHS if point == "/" else set())
        places.append(Place(Path(point), read_only, frozenset(skip)))
    holding = max((m for m in mounts if m[2] == "/" or _under(home, {m[2]})), key=lambda m: len(m[2]), default=None)
    if holding is not None and holding[4] not in NETWORK_FILESYSTEMS:
        place = next((p for p in places if str(p.path) == holding[2]), None)
        if place is None or _under(home, set(place.skip)):
            places.append(Place(Path(home), holding[3], frozenset(points - {home})))
    return sorted(places, key=lambda p: str(p.path))


def parse_unopened(text: str) -> list[str]:
    """Data partitions that exist but are not open (mounted), from lsblk JSON."""
    found: list[str] = []

    def visit(device: dict) -> None:
        children = device.get("children") or []
        for child in children:
            visit(child)
        kind, size = device.get("fstype"), int(device.get("size") or 0)
        if children or device.get("mountpoint") or size < SMALLEST_DATA_PARTITION:
            return
        if kind in LOCAL_FILESYSTEMS or kind in ("crypto_LUKS", "BitLocker"):
            locked = ", locked" if kind in ("crypto_LUKS", "BitLocker") else ""
            found.append(f"{device.get('label') or device.get('path')} ({size / 1e9:.0f} GB{locked})")

    for device in json.loads(text).get("blockdevices", []):
        visit(device)
    return found


def places() -> list[Place]:
    test = os.environ.get("FACE_QUARANTINE_PLACES")  # explicit folders, used for testing
    if test:
        return [Place(Path(p).resolve()) for p in test.split(os.pathsep)]
    if sys.platform != "linux":
        raise RuntimeError("Searching the whole computer only works on Linux.")
    if os.geteuid() == 0:
        raise RuntimeError("Please run this without sudo.")
    mounts = Path("/proc/self/mountinfo").read_text(encoding="utf-8", errors="surrogateescape")
    found = parse_mounts(mounts, str(Path.home().resolve()))
    if not found:
        raise RuntimeError("No local drives found to search.")
    return found


def unopened() -> list[str]:
    if sys.platform != "linux" or os.environ.get("FACE_QUARANTINE_PLACES"):
        return []
    try:
        listing = subprocess.run(["lsblk", "-J", "-b", "-o", "PATH,FSTYPE,LABEL,SIZE,MOUNTPOINT"],
                                 capture_output=True, text=True, timeout=10, check=True)
        return parse_unopened(listing.stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        return []
