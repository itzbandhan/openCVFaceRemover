"""Resumable SQLite cache of face embeddings and per-file errors."""

from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .engine import Face
from .media import MediaItem

SCHEMA_VERSION = 1
SCHEMA = """
CREATE TABLE IF NOT EXISTS files (
    id INTEGER PRIMARY KEY,
    path NOT NULL UNIQUE,
    size INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL,
    signature TEXT NOT NULL,
    media_type TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('ok', 'error')),
    error TEXT NOT NULL,
    face_count INTEGER NOT NULL,
    frame_count INTEGER NOT NULL,
    duration_sec REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS faces (
    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    timestamp_sec REAL,
    det_score REAL NOT NULL,
    x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL, y2 REAL NOT NULL,
    embedding BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS faces_by_file ON faces(file_id);
"""


@dataclass
class ScanResult:
    """Everything learned from one file. timestamps[i] belongs to faces[i]."""

    status: str = "ok"
    error: str = ""
    frame_count: int = 0
    duration_sec: float = 0.0
    faces: list[Face] = field(default_factory=list)
    timestamps: list[float | None] = field(default_factory=list)


def _key(path: str) -> str | bytes:
    """SQLite text must be valid Unicode; odd Linux filenames are kept as bytes."""
    try:
        path.encode("utf-8")
        return path
    except UnicodeEncodeError:
        return os.fsencode(path)


class Cache:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=30)
        os.chmod(path, 0o600)  # embeddings are biometric data
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.execute("PRAGMA foreign_keys=ON")
        version = self.db.execute("PRAGMA user_version").fetchone()[0]
        if version not in (0, SCHEMA_VERSION):
            raise RuntimeError(f"{path} was made by another version; use a different --cache")
        self.db.executescript(SCHEMA)
        self.db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")

    def status(self, item: MediaItem, signature: str) -> str | None:
        """'ok'/'error' when a valid entry exists for this exact file version."""
        row = self.db.execute(
            "SELECT status FROM files WHERE path=? AND size=? AND mtime_ns=? AND signature=?",
            (_key(item.path), item.size, item.mtime_ns, signature),
        ).fetchone()
        return row[0] if row else None

    def load(self, item: MediaItem, signature: str) -> ScanResult | None:
        row = self.db.execute(
            "SELECT id, status, error, frame_count, duration_sec FROM files "
            "WHERE path=? AND size=? AND mtime_ns=? AND signature=?",
            (_key(item.path), item.size, item.mtime_ns, signature),
        ).fetchone()
        if row is None:
            return None
        result = ScanResult(status=row[1], error=row[2], frame_count=row[3], duration_sec=row[4])
        for ts, score, x1, y1, x2, y2, blob in self.db.execute(
            "SELECT timestamp_sec, det_score, x1, y1, x2, y2, embedding FROM faces "
            "WHERE file_id=? ORDER BY rowid", (row[0],)
        ):
            vector = np.frombuffer(blob, dtype="<f2").astype(np.float32)
            result.faces.append(Face(score, (x1, y1, x2, y2), vector / np.linalg.norm(vector)))
            result.timestamps.append(ts)
        return result

    def store(self, item: MediaItem, signature: str, result: ScanResult) -> None:
        """Replace this path's entry in one transaction: a file is all-or-nothing."""
        with self.db:
            self.db.execute("DELETE FROM files WHERE path=?", (_key(item.path),))
            file_id = self.db.execute(
                "INSERT INTO files (path, size, mtime_ns, signature, media_type, status, error,"
                " face_count, frame_count, duration_sec) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (_key(item.path), item.size, item.mtime_ns, signature, item.media_type,
                 result.status, result.error, len(result.faces), result.frame_count,
                 result.duration_sec),
            ).lastrowid
            self.db.executemany(
                "INSERT INTO faces VALUES (?,?,?,?,?,?,?,?)",
                [(file_id, ts, f.det_score, *f.bbox, f.embedding.astype("<f2").tobytes())
                 for f, ts in zip(result.faces, result.timestamps)],
            )

    def close(self) -> None:
        self.db.close()
