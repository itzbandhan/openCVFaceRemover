#!/usr/bin/env bash
# Installs everything into one private folder. No administrator rights needed.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
home="${FACE_QUARANTINE_HOME:-$HOME/.local/share/face-quarantine}"

fail() { printf '\nInstallation stopped: %s\n' "$1" >&2; exit 1; }
trap 'printf "\nInstallation did not finish. Check your internet connection and run this again.\n" >&2' ERR

[ -f "$here/app/facequarantine/web.py" ] || fail "extract the whole zip first, then run install.sh from the extracted folder."
if [ -z "${FACE_QUARANTINE_UV:-}" ]; then
  [ "$(uname -s)" = Linux ] || fail "this installer is for Linux. On Windows, use install.bat."
  [ "$(uname -m)" = x86_64 ] || fail "this package supports 64-bit Intel/AMD computers, not $(uname -m)."
fi

echo "Installing into $home"
mkdir -p "$home"
# An earlier version may be installed. Keep its libraries if they are the same.
keep_libraries=no
if [ -f "$home/installed.ok" ] && [ -x "$home/venv/bin/python" ] \
   && cmp -s "$here/app/requirements.lock" "$home/app/requirements.lock"; then keep_libraries=yes; fi
rm -rf "$home/app" "$home/installed.ok"
cp -R "$here/app" "$home/app"
cp "${FACE_QUARANTINE_UV:-$here/tools/linux/uv}" "$home/uv"
chmod +x "$home/uv"
if [ -f "$here/start.sh" ]; then cp "$here/start.sh" "$home/start.sh"; chmod +x "$home/start.sh"; fi

export UV_PYTHON_INSTALL_DIR="$home/python" UV_CACHE_DIR="$home/download-cache" UV_NO_CONFIG=1
export UV_PYTHON_PREFERENCE=only-managed UV_PYTHON_INSTALL_BIN=0 UV_LINK_MODE=copy
export FACE_QUARANTINE_HOME="$home" PYTHONPATH="$home/app" PYTHONUTF8=1

if [ $keep_libraries = yes ]; then
echo; echo "Steps 1 and 2 of 3: already installed"
else
echo; echo "Step 1 of 3: Python"
"$home/uv" venv --quiet --clear --python 3.12 "$home/venv"
echo "Step 2 of 3: OpenCV, face recognition and photo/video libraries"
"$home/uv" pip install --python "$home/venv/bin/python" --no-deps --only-binary :all: --require-hashes -r "$home/app/requirements.lock"
fi
echo "Step 3 of 3: Face model and final check"
"$home/venv/bin/python" -m facequarantine.selfcheck
rm -rf "$home/download-cache"

if [ "$(uname -s)" = Linux ] && [ -f "$here/start.sh" ]; then
  menu="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
  mkdir -p "$menu"
  printf '[Desktop Entry]\nType=Application\nName=Face Quarantine\nComment=Find and set aside photos of one person\nExec="%s/start.sh"\nTerminal=true\nCategories=Graphics;\n' "$home" > "$menu/face-quarantine.desktop"
fi
grep __version__ "$home/app/facequarantine/__init__.py" > "$home/installed.ok"
if [ -f "$here/start.sh" ]; then next=start.sh; else next=run.sh; fi
printf '\nInstallation successful. To open the app, run: bash %s\n' "$next"
