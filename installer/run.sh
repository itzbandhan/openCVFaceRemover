#!/usr/bin/env bash
# Opens Photo Cleaner in the browser. Installs or updates it first if needed.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export FACE_QUARANTINE_HOME="${FACE_QUARANTINE_HOME:-$HOME/.local/share/face-quarantine}"
home="$FACE_QUARANTINE_HOME"
version="$here/app/facequarantine/__init__.py"

[ "$(id -u)" != 0 ] || { echo "Please run this without sudo." >&2; exit 1; }
[ -f "$version" ] || { echo "Extract the whole zip first, then run run.sh from the extracted folder." >&2; exit 1; }

running="$(pgrep -u "$(id -u)" -af 'facequarantine\.web' || true)"
if [ -z "$running" ]; then
  # An older installation has a different or empty version mark.
  if ! grep __version__ "$version" | cmp -s - "$home/installed.ok"; then bash "$here/install.sh"; fi
elif ! printf '%s' "$running" | grep -q -- '--auto'; then
  echo "Face Quarantine is still open. Close it with its Quit button, then run this again." >&2
  exit 1
fi

export PYTHONPATH="$home/app" PYTHONUTF8=1
cd "$home"
start=("$home/venv/bin/python" -m facequarantine.web --auto "$@")
# Keep the computer awake while the app is open.
awake=(systemd-inhibit --what=idle:sleep --who="Photo Cleaner" --why="Searching photos")
if "${awake[@]}" true 2>/dev/null; then exec "${awake[@]}" "${start[@]}"; fi
echo "Note: turn off automatic sleep in your power settings while this runs."
exec "${start[@]}"
