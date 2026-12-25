#!/bin/bash
# Looks through your own drone footage on a network drive and takes training
# pictures from it. The drive is only read, no video is copied.
#   ./Start_Own_Footage.command <address of the drive> "<name of the folder>"
set -uo pipefail
cd "$(dirname "$0")" || exit 1
stop() { echo; echo "STOPPED: $*"; exit 1; }
[ $# -eq 2 ] || stop 'give the address of the drive and the name of the folder'
ADDRESS="$1"; NAME="$2"; OUT="$HOME/OneVisionTraining"; VOLUMES="${VOLUMES:-/Volumes}"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"

if ! command -v ffmpeg > /dev/null || ! command -v ffprobe > /dev/null; then
  command -v brew > /dev/null || stop 'ffmpeg is missing, and so is Homebrew to install it'
  echo 'Installing ffmpeg ...'; brew install ffmpeg || stop 'ffmpeg could not be installed'
fi

PY=''
for p in "$PWD/.venv/bin/python" "$HOME/Documents/Drone_EnhancedVision/.venv/bin/python"; do
  if [ -x "$p" ] && "$p" -c 'import cv2, numpy' 2> /dev/null; then PY="$p"; break; fi
done
if [ -z "$PY" ]; then
  echo 'Setting up Python ...'
  BASE="$(command -v python3.11 || command -v python3)" || stop 'Python 3 is missing'
  "$BASE" -m venv .venv && .venv/bin/python -m pip install -q numpy opencv-python || stop 'Python could not be set up'
  PY="$PWD/.venv/bin/python"
fi

look() { find "$VOLUMES" -maxdepth 5 -type d -name "$NAME" -print -quit 2> /dev/null; }
FOUND="$(look)"
if [ -z "$FOUND" ]; then
  echo "Connecting to $ADDRESS. If a window asks, sign in and choose the drive."
  open "smb://$ADDRESS" || stop "cannot open smb://$ADDRESS"
  for _ in $(seq 1 "${WAIT:-120}"); do sleep 5; FOUND="$(look)"; [ -n "$FOUND" ] && break; done
fi
[ -n "$FOUND" ] || stop "no folder \"$NAME\" on a connected drive"
echo "Found: $FOUND"

mkdir -p "$OUT"
"$PY" tools/one_vision/own_footage.py --footage "$FOUND" --out "$OUT" --look 2>&1 | tee "$OUT/report.txt" || stop 'see above'
open "$OUT/overview.jpg"
"$PY" tools/one_vision/own_footage.py --footage "$FOUND" --out "$OUT" 2>&1 | tee -a "$OUT/report.txt" || stop 'see above'
echo; echo "DONE. The numbers are above and in $OUT/report.txt"
