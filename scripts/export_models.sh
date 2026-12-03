#!/usr/bin/env bash
# Converts Ultralytics YOLO pose checkpoints to Core ML from the command line.
#
# The app normally does this itself from the Model Manager; use this script to pre-install
# models, to convert custom-trained checkpoints, or to troubleshoot conversion.
#
# Usage:
#   scripts/export_models.sh [--install] [--out DIR] [--imgsz N] MODEL...
#
#   MODEL     An Ultralytics model name (e.g. yolo26n-pose, yolo11s-pose) - downloaded automatically -
#             or a path to a .pt checkpoint.
#   --install Install the converted models straight into the app's model library.
#   --out     Output directory for .mlpackage files (default: ./models).
#   --imgsz   Input image size (default: 640).
#
# Examples:
#   scripts/export_models.sh --install yolo26n-pose yolo26s-pose
#   scripts/export_models.sh ~/Downloads/my-custom-pose.pt
#
# Uses the same private Python environment as the app:
#   ~/Library/Application Support/SimpleBodyTracker/Python/venv
# Override the base interpreter with PYTHON=/path/to/python3.12.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SUPPORT="$HOME/Library/Application Support/SimpleBodyTracker"
VENV="$SUPPORT/Python/venv"
OUT="$ROOT/models"
IMGSZ=640
INSTALL=0
MODELS=()
REQUIREMENTS=("ultralytics>=8.4.0" "coremltools>=9.0" "numpy<=2.3.5")

while [[ $# -gt 0 ]]; do
  case "$1" in
    --install) INSTALL=1 ;;
    --out) OUT="$2"; shift ;;
    --imgsz) IMGSZ="$2"; shift ;;
    -h|--help) sed -n '2,23p' "$0"; exit 0 ;;
    *) MODELS+=("$1") ;;
  esac
  shift
done

if [[ ${#MODELS[@]} -eq 0 ]]; then
  echo "usage: $0 [--install] [--out DIR] [--imgsz N] MODEL..." >&2
  echo "example: $0 --install yolo26n-pose" >&2
  exit 1
fi

python_ok() {
  "$1" -c 'import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 13) else 1)' >/dev/null 2>&1
}

if [[ ! -x "$VENV/bin/python" ]] || ! "$VENV/bin/python" -c 'import ultralytics, coremltools' >/dev/null 2>&1; then
  echo "==> Creating Python environment in $VENV"
  rm -rf "$VENV"
  mkdir -p "$(dirname "$VENV")"
  BASE="${PYTHON:-}"
  if [[ -z "$BASE" ]]; then
    for candidate in python3.12 python3.11 python3.13 python3.10 python3; do
      for dir in /opt/homebrew/bin /usr/local/bin "$HOME/.pyenv/shims" /usr/bin; do
        if [[ -x "$dir/$candidate" ]] && python_ok "$dir/$candidate"; then BASE="$dir/$candidate"; break 2; fi
      done
    done
  fi
  if [[ -n "$BASE" ]]; then
    echo "    using $BASE"
    "$BASE" -m venv "$VENV"
    "$VENV/bin/python" -m pip install --upgrade pip
    "$VENV/bin/python" -m pip install "${REQUIREMENTS[@]}"
  elif command -v uv >/dev/null 2>&1; then
    echo "    using uv to provision Python 3.12"
    uv venv --seed --python 3.12 "$VENV"
    uv pip install --python "$VENV/bin/python" "${REQUIREMENTS[@]}"
  else
    echo "error: no Python 3.10-3.13 found. Install one (brew install python@3.12) or uv (brew install uv)." >&2
    exit 1
  fi
fi

mkdir -p "$OUT"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

for model in "${MODELS[@]}"; do
  if [[ -f "$model" ]]; then
    weights="$(cd "$(dirname "$model")" && pwd)/$(basename "$model")"
  else
    name="${model%.pt}"
    weights="$name.pt"  # Ultralytics downloads official checkpoints by name
  fi
  stem="$(basename "${weights%.pt}")"
  package="$OUT/$stem.mlpackage"

  echo "==> Exporting $stem"
  (cd "$WORK" && "$VENV/bin/python" "$ROOT/scripts/export_model.py" "$weights" --output "$package" --imgsz "$IMGSZ")

  if [[ $INSTALL -eq 1 ]]; then
    dest="$SUPPORT/Models/$stem"
    echo "==> Installing into $dest"
    rm -rf "$dest"
    mkdir -p "$dest"
    cp -R "$package" "$dest/model.mlpackage"
    cat > "$dest/info.json" <<JSON
{
  "displayName" : "$stem",
  "installedAt" : "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "source" : "scripts/export_models.sh ($model)"
}
JSON
  fi
done

echo "==> Done. Core ML packages are in $OUT"
if [[ $INSTALL -eq 1 ]]; then
  echo "    Installed models appear in the app's Model Manager (compiled on first use)."
else
  echo "    Import them in the app via Model Manager > Import…, or re-run with --install."
fi
