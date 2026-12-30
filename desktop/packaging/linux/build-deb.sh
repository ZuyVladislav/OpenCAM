#!/usr/bin/env bash
# Builds a reproducible .deb package for Astra Linux, Debian, and Ubuntu (amd64).
# Usage: ./build-deb.sh <bundle_dir> [version] [out_dir]
set -euo pipefail

BUNDLE_DIR="${1:?Usage: build-deb.sh <bundle_dir> [version] [out_dir]}"
VERSION="${2:-0.8.17}"
OUT_DIR="${3:-dist}"
ARCH="amd64"
PKG_NAME="opencam-studio"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

mkdir -p "$STAGE/DEBIAN"
mkdir -p "$STAGE/opt/$PKG_NAME"
mkdir -p "$STAGE/usr/bin"
mkdir -p "$STAGE/usr/share/applications"
mkdir -p "$STAGE/usr/share/mime/packages"

cp -a "$BUNDLE_DIR/." "$STAGE/opt/$PKG_NAME/"
chmod +x "$STAGE/opt/$PKG_NAME/opencam-desktop" || true
chmod +x "$STAGE/opt/$PKG_NAME/opencam-server/opencam-server" || true

ln -s "/opt/$PKG_NAME/opencam-desktop" "$STAGE/usr/bin/opencam-studio"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cp "$SCRIPT_DIR/opencam-studio.desktop" "$STAGE/usr/share/applications/"
cp "$SCRIPT_DIR/opencam.xml" "$STAGE/usr/share/mime/packages/"

cat > "$STAGE/DEBIAN/control" <<EOF
Package: ${PKG_NAME}
Version: ${VERSION}
Section: science
Priority: optional
Architecture: ${ARCH}
Maintainer: Vladislav Zyuzin <vlados9597@mail.ru>
Depends: libc6 (>= 2.31), libstdc++6, libgl1, libx11-6
Description: OpenCAM Studio CNC CAM platform (Apache-2.0)
 Offline turning, milling, mill-turn, 3+2/5-axis CAM suite with
 OpenCASCADE STEP import, Rust BVH/IPW simulation, and shop-floor
 postprocessors (Fanuc, Sinumerik, Haas, Heidenhain, Balt-System).
 Compatible with Astra Linux SE and Debian-based industrial systems.
EOF

cat > "$STAGE/DEBIAN/postinst" <<'EOF'
#!/usr/bin/env bash
set -e
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database -q /usr/share/applications || true
fi
if command -v update-mime-database >/dev/null 2>&1; then
  update-mime-database /usr/share/mime || true
fi
EOF
chmod 0755 "$STAGE/DEBIAN/postinst"

mkdir -p "$OUT_DIR"
OUT_DEB="$OUT_DIR/${PKG_NAME}_${VERSION}_${ARCH}.deb"
dpkg-deb --build --root-owner-group "$STAGE" "$OUT_DEB"
echo "Built Debian package: $OUT_DEB"
