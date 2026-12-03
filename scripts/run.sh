#!/usr/bin/env bash
# Builds (unless --no-build) and launches SimpleBodyTracker.app.
#
# Usage: scripts/run.sh [--no-build] [--logs] [build.sh options...]
#   --no-build  Launch the existing build/SimpleBodyTracker.app without rebuilding.
#   --logs      Stream the app's log messages in this terminal after launching (Ctrl-C to stop).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP="$ROOT/build/SimpleBodyTracker.app"
BUILD=1
LOGS=0
BUILD_ARGS=()

for arg in "$@"; do
  case "$arg" in
    --no-build) BUILD=0 ;;
    --logs) LOGS=1 ;;
    -h|--help) sed -n '2,7p' "$0"; exit 0 ;;
    *) BUILD_ARGS+=("$arg") ;;
  esac
done

if [[ $BUILD -eq 1 ]]; then
  "$ROOT/scripts/build.sh" ${BUILD_ARGS[@]+"${BUILD_ARGS[@]}"}
fi

if [[ ! -d "$APP" ]]; then
  echo "error: $APP not found. Run scripts/build.sh first." >&2
  exit 1
fi

# Quit a running copy so the fresh build is launched.
osascript -e 'tell application id "com.spatialworkshops.SimpleBodyTracker" to quit' >/dev/null 2>&1 || true
sleep 0.5

echo "==> Launching $APP"
# Launch through LaunchServices so macOS attributes the camera permission to the app itself.
open -n "$APP"

if [[ $LOGS -eq 1 ]]; then
  echo "==> Streaming logs (Ctrl-C to stop)"
  exec log stream --style compact --predicate 'subsystem == "com.spatialworkshops.SimpleBodyTracker"'
fi
