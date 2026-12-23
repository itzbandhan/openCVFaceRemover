"""Run at the end of installation: fetch the face model and prove everything works."""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

from .engine import FaceEngine, model_root

MODEL = "buffalo_l"
MODEL_FILES = ("det_10g.onnx", "w600k_r50.onnx")


def ready(folder: Path) -> bool:
    import onnx

    try:
        for name in MODEL_FILES:
            onnx.checker.check_model(str(folder / name))
        return True
    except Exception:
        return False


def check_video() -> None:
    """Write a one-second clip and read it back the way a scan does."""
    import cv2
    import numpy as np

    from .media import VideoSampler

    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / "test.mp4")
        writer = cv2.VideoWriter(path, cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 120))
        for _ in range(10):
            writer.write(np.full((120, 160, 3), 200, np.uint8))
        writer.release()
        frames = [frame for _, frame in VideoSampler(path, 1, 5, 1920)]
    if not frames or abs(float(frames[0].mean()) - 200) > 10:
        raise RuntimeError("video support is not working")


def main() -> int:
    import insightface

    from . import web  # noqa: F401  proves the app itself can start
    from .media import HEIF_AVAILABLE, load_image

    folder = model_root() / "models" / MODEL
    if folder.exists() and not ready(folder):
        print("The earlier model download was incomplete. Downloading it again.")
        shutil.rmtree(folder)  # InsightFace would otherwise treat it as finished
    if not folder.exists():
        print("Downloading the face model (about 290 MB). This can take a few minutes.", flush=True)
    engine = FaceEngine(MODEL, "auto", 640)
    if not ready(folder):
        raise RuntimeError("the face model did not download correctly")

    sample = load_image(str(Path(insightface.__file__).parent / "data/images/t1.jpg"), 1920)
    found = len(engine.faces(sample))
    if found != 6:
        raise RuntimeError(f"face test found {found} faces instead of 6")
    if not HEIF_AVAILABLE:
        raise RuntimeError("HEIC photo support is missing")
    check_video()
    folder.with_suffix(".zip").unlink(missing_ok=True)  # 290 MB, no longer needed
    print(f"Check passed: found all 6 faces in the test photo, using {engine.provider}.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"Check failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        if sys.platform == "win32" and isinstance(exc, (ImportError, OSError, RuntimeError)):
            print("If this mentions a DLL, install https://aka.ms/vs/17/release/vc_redist.x64.exe "
                  "and run install.bat again.", file=sys.stderr)
        sys.exit(1)
