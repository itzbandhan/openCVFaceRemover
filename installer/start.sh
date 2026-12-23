#!/usr/bin/env bash
# Opens Face Quarantine in the browser. Installs it first if needed.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
home="${FACE_QUARANTINE_HOME:-$HOME/.local/share/face-quarantine}"

if [ ! -f "$home/installed.ok" ]; then
  [ -f "$here/install.sh" ] || { echo "Not installed. Run install.sh from the extracted zip." >&2; exit 1; }
  bash "$here/install.sh"
fi
export FACE_QUARANTINE_HOME="$home" PYTHONPATH="$home/app" PYTHONUTF8=1
cd "$home"
exec "$home/venv/bin/python" -m facequarantine.web "$@"
