"""Local face detection + embedding with InsightFace on ONNX Runtime."""

from __future__ import annotations

import contextlib
import io
import logging
import os
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger("facequarantine")

# Everything at or above this is cached, so --min-det-score can be raised or
# lowered (down to here) later without decoding the library again.
DETECTION_FLOOR = 0.4

PROVIDERS = {
    "cuda": "CUDAExecutionProvider",
    "coreml": "CoreMLExecutionProvider",
    "cpu": "CPUExecutionProvider",
}


def model_root() -> Path:
    """The installed app keeps its model privately; plain CLI use shares ~/.insightface."""
    home = os.environ.get("FACE_QUARANTINE_HOME")
    return Path(home) / "insightface" if home else Path.home() / ".insightface"


@dataclass(frozen=True)
class Face:
    det_score: float
    bbox: tuple[float, float, float, float]  # pixels in the decoded (downscaled) image
    embedding: np.ndarray  # L2-normalised float32, 512-d


class FaceEngine:
    def __init__(self, model: str, device: str, det_size: int) -> None:
        try:
            import onnxruntime
            from insightface.app import FaceAnalysis
            from insightface.utils import face_align
        except ImportError as exc:
            raise RuntimeError(f"{exc}. Run: pip install -r requirements.txt") from exc

        if hasattr(onnxruntime, "disable_telemetry_events"):
            onnxruntime.disable_telemetry_events()  # official Windows builds can send usage data
        available = onnxruntime.get_available_providers()
        if device == "auto":
            device = next(d for d in PROVIDERS if PROVIDERS[d] in available)
        elif PROVIDERS[device] not in available:
            raise RuntimeError(f"--device {device} unavailable; ONNX Runtime offers {available}")
        providers = list(dict.fromkeys([PROVIDERS[device], PROVIDERS["cpu"]]))

        # insightface calls a scikit-image method that is deprecated but works.
        warnings.filterwarnings("ignore", category=FutureWarning, module=r"insightface\.")
        self._align = face_align
        with contextlib.redirect_stdout(io.StringIO()) if not sys.stderr.isatty() else contextlib.nullcontext():
            self._app = FaceAnalysis(
                name=model, root=str(model_root()), allowed_modules=["detection", "recognition"], providers=providers
            )
        # The extra small pass catches faces that fill the frame, which a
        # single large detector input can miss.
        self._app.prepare(ctx_id=0, det_thresh=DETECTION_FLOOR,
                          det_size=[(128, 128), (det_size, det_size)])
        self._detector = self._app.models["detection"]
        self._recognizer = self._app.models["recognition"]
        # A GPU build with broken drivers silently falls back; report what is real.
        self.provider = self._recognizer.session.get_providers()[0]
        if self.provider != providers[0]:
            log.warning("%s failed to start; running on %s", providers[0], self.provider)

    def faces(self, bgr: np.ndarray) -> list[Face]:
        boxes, landmarks = self._detector.detect(bgr, max_num=0)
        result: list[Face] = []
        for box, points in zip(boxes, landmarks if landmarks is not None else []):
            crop = self._align.norm_crop(bgr, landmark=points, image_size=self._recognizer.input_size[0])
            vector = self._recognizer.get_feat(crop).ravel().astype(np.float32)
            norm = float(np.linalg.norm(vector))
            if not np.isfinite(norm) or norm == 0:
                continue
            result.append(Face(float(box[4]), tuple(float(v) for v in box[:4]), vector / norm))
        return result
