"""Find and quarantine photos/videos of one person, entirely on this machine."""

import sys
from pathlib import Path

__version__ = "1.1.0"


def _load_windows_runtime() -> None:
    """Load the Visual C++ DLLs that the image and AI libraries need from the msvc-runtime package.

    Many PCs already have them system-wide; a clean Windows does not. Once a DLL
    is loaded, Windows reuses it for later libraries that ask for the same name.
    """
    if sys.platform != "win32":
        return
    import ctypes

    for name in ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll", "msvcp140_1.dll"):
        for folder in (Path(sys.prefix), Path(sys.prefix) / "Scripts"):
            if (folder / name).is_file():
                ctypes.WinDLL(str(folder / name))
                break


_load_windows_runtime()  # before any submodule imports OpenCV, Pillow or ONNX Runtime
