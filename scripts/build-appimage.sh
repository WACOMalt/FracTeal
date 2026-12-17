#!/usr/bin/env bash
# Builds dist/FracTeal-x86_64.AppImage.
#
# The AppImage holds only the FracTeal binary, which links nothing but glibc.
# The graphics stack (Vulkan, or OpenGL through EGL as a fallback), X11 or
# Wayland and the GPU driver are loaded at run time from the system that runs
# it, so build on the oldest distro you want to support (CI uses Ubuntu 22.04,
# glibc 2.35).
#
# Needs: Rust, and appimagetool on PATH or in $APPIMAGETOOL. Without one, the script downloads it into target/.
set -euo pipefail
cd "$(dirname "$0")/.."

VERSION=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)
cargo build --release --bin fracteal

APPDIR=target/appimage/FracTeal.AppDir
rm -rf "$APPDIR"
mkdir -p "$APPDIR/usr/bin" "$APPDIR/usr/share/applications" \
         "$APPDIR/usr/share/icons/hicolor/256x256/apps" "$APPDIR/usr/share/metainfo"
install -m755 target/release/fracteal "$APPDIR/usr/bin/fracteal"
strip "$APPDIR/usr/bin/fracteal" 2>/dev/null || true
install -m644 assets/fracteal-256.png "$APPDIR/usr/share/icons/hicolor/256x256/apps/fracteal.png"
cp assets/fracteal-256.png "$APPDIR/fracteal.png"
ln -s fracteal.png "$APPDIR/.DirIcon"

cat > "$APPDIR/usr/share/applications/fracteal.desktop" <<'EOF'
[Desktop Entry]
Type=Application
Name=FracTeal
GenericName=3D Fractal Explorer
Comment=Fly through real-time ray-marched 3D fractals
Exec=fracteal
Icon=fracteal
Terminal=false
Categories=Graphics;Education;Science;
Keywords=fractal;mandelbulb;mandelbox;vulkan;opengl;3d;
StartupWMClass=fracteal
EOF
cp "$APPDIR/usr/share/applications/fracteal.desktop" "$APPDIR/fracteal.desktop"

cat > "$APPDIR/usr/share/metainfo/fracteal.appdata.xml" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<component type="desktop-application">
  <id>fracteal</id>
  <name>FracTeal</name>
  <summary>Real-time 3D fractal explorer</summary>
  <metadata_license>CC0-1.0</metadata_license>
  <description>
    <p>Fly through Mandelbulb, Mandelbox, Menger, Kleinian and other 3D fractals,
    ray-marched on the GPU with soft shadows, ambient occlusion, reflections,
    depth of field and progressive refinement.</p>
  </description>
  <launchable type="desktop-id">fracteal.desktop</launchable>
  <releases><release version="$VERSION"/></releases>
</component>
EOF

cat > "$APPDIR/AppRun" <<'EOF'
#!/bin/sh
HERE="$(dirname "$(readlink -f "$0")")"
exec "$HERE/usr/bin/fracteal" "$@"
EOF
chmod 755 "$APPDIR/AppRun"

TOOL=${APPIMAGETOOL:-$(command -v appimagetool || true)}
if [ -z "$TOOL" ]; then
  TOOL=target/appimagetool-x86_64.AppImage
  if [ ! -x "$TOOL" ]; then
    curl -fL --retry 3 -o "$TOOL" \
      https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage
    chmod 755 "$TOOL"
  fi
fi

mkdir -p dist
# Extract-and-run so appimagetool works without FUSE (containers, CI).
APPIMAGE_EXTRACT_AND_RUN=1 ARCH=x86_64 VERSION="$VERSION" \
  "$TOOL" --no-appstream "$APPDIR" dist/FracTeal-x86_64.AppImage
echo "AppImage: dist/FracTeal-x86_64.AppImage"
