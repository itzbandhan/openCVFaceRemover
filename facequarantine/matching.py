"""Reference validation and scoring. Works purely on cached embeddings."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from .cache import ScanResult
from .engine import Face

log = logging.getLogger("facequarantine")

# A second face this much smaller than the main one is treated as background.
BACKGROUND_AREA_RATIO = 0.25
GROUP_MIN_SIMILARITY = 0.45
GROUP_MIN_MARGIN = 0.15


class BadReferences(Exception):
    """The reference set cannot be used."""


@dataclass(frozen=True)
class FaceFilter:
    min_det_score: float
    min_face_size: float

    def accepts(self, face: Face) -> bool:
        x1, y1, x2, y2 = face.bbox
        return face.det_score >= self.min_det_score and min(x2 - x1, y2 - y1) >= self.min_face_size


@dataclass
class References:
    names: list[str]
    vectors: np.ndarray  # (n, 512), L2-normalised
    excluded: dict[str, str] = field(default_factory=dict)  # name: reason
    boxes: dict[str, tuple[float, float, float, float]] = field(default_factory=dict)


def _area(face: Face) -> float:
    x1, y1, x2, y2 = face.bbox
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def pick_reference_face(result: ScanResult, accept: FaceFilter,
                        alone: bool = False) -> tuple[Face | None, str]:
    """Return the single unambiguous face, or None and the reason.

    alone rejects even small faces in the background.
    """
    if result.status == "error":
        return None, result.error
    faces = sorted((f for f in result.faces if accept.accepts(f)), key=_area, reverse=True)
    if not faces:
        weak = len(result.faces)
        return None, f"no usable face ({weak} rejected as weak/small)" if weak else "no face found"
    if alone and sum(f.det_score >= 0.5 for f in result.faces) > 1:
        return None, "someone else is in this photo; crop it so only this person is left"
    if len(faces) > 1 and _area(faces[1]) >= BACKGROUND_AREA_RATIO * _area(faces[0]):
        return None, f"{len(faces)} faces, unclear which is the target; crop to one person"
    return faces[0], ""


def build_references(faces: dict[str, Face], min_agreement: float) -> References:
    """Drop references that disagree with the rest.

    Scoring takes the best match over all references, so a single photo of the
    wrong person would quarantine everything containing that person.
    """
    names = list(faces)
    if not names:
        raise BadReferences("no usable reference photos")
    vectors = np.stack([faces[n].embedding for n in names])
    excluded: dict[str, str] = {}
    while len(names) >= 3:
        sims = vectors @ vectors.T
        np.fill_diagonal(sims, np.nan)
        agreement = np.nanmedian(sims, axis=1)
        worst = int(np.argmin(agreement))
        if agreement[worst] >= min_agreement:
            break
        log.warning("  EXCLUDED %s: does not look like the other references (similarity %.2f)",
                    names[worst], agreement[worst])
        excluded[names.pop(worst)] = "looks like a different person from the other photos"
        vectors = np.delete(vectors, worst, axis=0)
    if len(names) == 2 and float(vectors[0] @ vectors[1]) < min_agreement:
        raise BadReferences(
            f"references {names[0]} and {names[1]} look like different people; "
            "check --refs, or lower --min-ref-agreement if they really are the same person"
        )
    return References(names, vectors, excluded, {n: faces[n].bbox for n in names})


def add_from_group(refs: References, name: str, result: ScanResult, accept: FaceFilter) -> bool:
    """Use a group photo as a reference if one face clearly matches the single-face ones."""
    faces = [f for f in result.faces if accept.accepts(f)]
    sims = np.array([float((refs.vectors @ f.embedding).max()) for f in faces])
    order = np.argsort(sims)[::-1]
    if len(faces) < 2 or sims[order[0]] < GROUP_MIN_SIMILARITY \
            or sims[order[0]] - sims[order[1]] < GROUP_MIN_MARGIN:
        return False
    refs.names.append(name)
    refs.boxes[name] = faces[order[0]].bbox
    refs.vectors = np.vstack([refs.vectors, faces[order[0]].embedding])
    return True


@dataclass
class Match:
    best_score: float | None = None  # None: no usable face
    timestamp: float | None = None
    matched_timestamps: list[float] = field(default_factory=list)
    face_count: int = 0
    det_score: float | None = None
    reference: str = ""
    bbox: tuple[float, float, float, float] | None = None


def score(result: ScanResult, refs: References, accept: FaceFilter, threshold: float) -> Match:
    usable = [i for i, face in enumerate(result.faces) if accept.accepts(face)]
    if not usable:
        return Match()
    sims = np.stack([result.faces[i].embedding for i in usable]) @ refs.vectors.T
    per_face = sims.max(axis=1)
    top = int(per_face.argmax())
    hits = {result.timestamps[i] for i, s in zip(usable, per_face) if s >= threshold}
    return Match(
        best_score=float(per_face[top]),
        timestamp=result.timestamps[usable[top]],
        matched_timestamps=sorted(t for t in hits if t is not None),
        face_count=len(usable),
        det_score=result.faces[usable[top]].det_score,
        reference=refs.names[int(sims[top].argmax())],
        bbox=result.faces[usable[top]].bbox,
    )
