#!/usr/bin/env bash
# Builds SimpleBodyTracker.app into ./build.
#
# Usage: scripts/build.sh [--debug] [--universal] [--clean]
#
# Environment:
#   CODESIGN_IDENTITY  Signing identity (default "-" = ad-hoc). With a real identity the app is
#                      signed with the hardened runtime and the camera entitlement.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_NAME="SimpleBodyTracker"
CONFIG="release"
UNIVERSAL=0
CLEAN=0

for arg in "$@"; do
  case "$arg" in
    --debug) CONFIG="debug" ;;
    --universal) UNIVERSAL=1 ;;
    --clean) CLEAN=1 ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "Unknown option: $arg" >&2; exit 1 ;;
  esac
done

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "error: SimpleBodyTracker must be built on macOS (15 Sequoia or later)." >&2
  exit 1
fi
if ! command -v swift >/dev/null 2>&1; then
  echo "error: swift not found. Install Xcode 16+ (or its Command Line Tools: xcode-select --install)." >&2
  exit 1
fi

cd "$ROOT"
BUILD_DIR="$ROOT/build"
APP="$BUILD_DIR/$APP_NAME.app"

if [[ $CLEAN -eq 1 ]]; then
  echo "==> Cleaning"
  rm -rf "$ROOT/.build" "$BUILD_DIR"
fi

SWIFT_ARGS=(-c "$CONFIG")
if [[ $UNIVERSAL -eq 1 ]]; then
  SWIFT_ARGS+=(--arch arm64 --arch x86_64)
fi

echo "==> Compiling ($CONFIG)"
swift build "${SWIFT_ARGS[@]}"
BIN_DIR="$(swift build "${SWIFT_ARGS[@]}" --show-bin-path)"

echo "==> Assembling $APP"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$BIN_DIR/$APP_NAME" "$APP/Contents/MacOS/$APP_NAME"
cp "$ROOT/Resources/Info.plist" "$APP/Contents/Info.plist"
cp "$ROOT/scripts/export_model.py" "$APP/Contents/Resources/export_model.py"
if [[ -f "$ROOT/Resources/AppIcon.icns" ]]; then
  cp "$ROOT/Resources/AppIcon.icns" "$APP/Contents/Resources/AppIcon.icns"
  /usr/libexec/PlistBuddy -c "Add :CFBundleIconFile string AppIcon" "$APP/Contents/Info.plist" >/dev/null 2>&1 || true
fi
printf 'APPL????' > "$APP/Contents/PkgInfo"

IDENTITY="${CODESIGN_IDENTITY:--}"
echo "==> Signing (identity: $IDENTITY)"
if [[ "$IDENTITY" == "-" ]]; then
  codesign --force --sign - --entitlements "$ROOT/Resources/SimpleBodyTracker.entitlements" "$APP"
else
  codesign --force --options runtime --timestamp --sign "$IDENTITY" \
    --entitlements "$ROOT/Resources/SimpleBodyTracker.entitlements" "$APP"
fi

echo "==> Built $APP"
