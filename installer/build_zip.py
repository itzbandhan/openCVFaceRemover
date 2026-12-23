"""Build dist/FaceQuarantine.zip (both systems) or a smaller zip for one system.

    python installer/build_zip.py <folder with uv wheels> [linux|windows|cleaner]

"cleaner" builds dist/PhotoCleaner-linux.zip, which opens in automatic mode.

Get the wheels with: pip download --no-deps --only-binary=:all: uv==0.14.0
  --platform win_amd64   (and again with manylinux2014_x86_64)
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "installer"
TOP = "FaceQuarantine"


def add(archive: zipfile.ZipFile, name: str, data: bytes, executable: bool = False) -> None:
    info = zipfile.ZipInfo(f"{Path(archive.filename).stem.split('-')[0]}/{name}", (2026, 1, 1, 0, 0, 0))
    info.create_system = 3  # Unix, so the executable bit is kept
    info.external_attr = (0o100755 if executable else 0o100644) << 16
    info.compress_type = zipfile.ZIP_DEFLATED
    archive.writestr(info, data)


def text(path: Path, newline: str) -> bytes:
    return path.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\n", newline).encode()


def main() -> None:
    wheels = Path(sys.argv[1])
    only = sys.argv[2] if len(sys.argv) > 2 else ""
    if only not in ("", "linux", "windows", "cleaner"):
        sys.exit("The second argument must be linux, windows or cleaner.")
    cleaner = only == "cleaner"
    if cleaner:
        only = "linux"
    name = "PhotoCleaner" if cleaner else TOP
    target = ROOT / "dist" / (f"{name}-{only}.zip" if only else f"{name}.zip")
    target.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(target, "w") as archive:
        if only != "windows":
            for name in ("install.sh", "run.sh" if cleaner else "start.sh"):
                add(archive, name, text(HERE / name, "\n"), executable=True)
        if only != "linux":
            for name in ("install.bat", "start.bat"):
                add(archive, name, text(HERE / name, "\r\n"))
        add(archive, "README.txt", text(HERE / ("README-cleaner.txt" if cleaner else "README.txt"), "\r\n"))
        add(archive, "app/requirements.lock", text(HERE / "requirements.lock", "\n"))
        add(archive, "app/face_quarantine.py", text(ROOT / "face_quarantine.py", "\n"))
        for path in sorted((ROOT / "facequarantine").rglob("*")):
            if path.suffix in (".py", ".html", ".css", ".js"):
                add(archive, f"app/{path.relative_to(ROOT).as_posix()}", text(path, "\n"))
        for system, pattern, binary in (("windows", "uv-*win_amd64.whl", "uv.exe"),
                                        ("linux", "uv-*x86_64*.whl", "uv")):
            if only not in ("", system):
                continue
            wheel = zipfile.ZipFile(next(p for p in wheels.rglob(pattern) if "macos" not in p.name))
            for name in wheel.namelist():
                if name.endswith(f"/scripts/{binary}"):
                    add(archive, f"tools/{system}/{binary}", wheel.read(name), executable=True)
                elif "/licenses/" in name and system == (only or "linux"):
                    add(archive, f"tools/uv-{Path(name).name}.txt", wheel.read(name))
    print(f"{target}  {target.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
