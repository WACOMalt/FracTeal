#!/usr/bin/env bash
# Recompile shaders/*.{comp,vert,frag} into shaders/prebuilt/*.spv
set -euo pipefail
cd "$(dirname "$0")/.."
GLSLC=${GLSLC:-$(command -v glslc || ls -d "${ANDROID_HOME:-/opt/android-sdk}"/ndk/*/shader-tools/*/glslc 2>/dev/null | tail -1)}
[ -x "$GLSLC" ] || { echo "glslc not found; set GLSLC" >&2; exit 1; }
for s in fractal.comp fullscreen.vert present.frag egui.vert egui.frag; do
  "$GLSLC" -O --target-env=vulkan1.0 -I shaders "shaders/$s" -o "shaders/prebuilt/$s.spv"
  echo "compiled $s"
done
