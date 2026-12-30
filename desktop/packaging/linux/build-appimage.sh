#!/usr/bin/env bash
# Builds a portable AppImage for RED OS, Astra Linux, ALT Linux, and generic Linux (x86_64).
# Requires appimagetool in PATH.
# Usage: ./build-appimage.sh <bundle_dir> [version] [out_dir]
set -euo pipefail

BUNDLE_DIR="${1:?Usage: build-appimage.sh <bundle_dir> [version] [out_dir]}"
VERSION="${2:-0.8.17}"
OUT_DIR="${3:-dist}"
APPDIR="$(mktemp -d)/OpenCAMStudio.AppDir"
trap 'rm -rf "$(dirname "$APPDIR")"' EXIT

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$APPDIR/usr/bin"
mkdir -p "$APPDIR/usr/share/applications"
mkdir -p "$APPDIR/usr/share/mime/packages"

cp -a "$BUNDLE_DIR/." "$APPDIR/usr/bin/"
chmod +x "$APPDIR/usr/bin/opencam-desktop" || true
chmod +x "$APPDIR/usr/bin/opencam-server/opencam-server" || true

cp "$SCRIPT_DIR/opencam-studio.desktop" "$APPDIR/opencam-studio.desktop"
cp "$SCRIPT_DIR/opencam-studio.desktop" "$APPDIR/usr/share/applications/"
cp "$SCRIPT_DIR/opencam.xml" "$APPDIR/usr/share/mime/packages/"

cat > "$APPDIR/AppRun" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LD_LIBRARY_PATH="$HERE/usr/bin:$HERE/usr/bin/opencam-server:$HERE/usr/bin/opencam-server/_internal:${LD_LIBRARY_PATH:-}"
exec "$HERE/usr/bin/opencam-desktop" "$@"
EOF
chmod 0755 "$APPDIR/AppRun"

mkdir -p "$OUT_DIR"
OUT_APPIMAGE="$OUT_DIR/OpenCAM-Studio-${VERSION}-x86_64.AppImage"
ARCH=x86_64 appimagetool "$APPDIR" "$OUT_APPIMAGE"
echo "Built AppImage: $OUT_APPIMAGE"
