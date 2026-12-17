#!/usr/bin/env bash
# Builds the browser version into dist/web: a static site (index.html,
# fracteal.js, fracteal_bg.wasm, icons) that any web server can host.
#
# Needs: the wasm32-unknown-unknown Rust target and wasm-bindgen-cli at the
# same version as the wasm-bindgen crate in Cargo.lock:
#   rustup target add wasm32-unknown-unknown
#   cargo install wasm-bindgen-cli --version <version> --locked
# wasm-opt (binaryen 116 or newer; older ones break the module's tables)
# shrinks the module when it is on PATH, or set WASM_OPT to its path.
#
# Test locally: python3 -m http.server -d dist/web 8080
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=dist/web
cargo build --profile web --lib --target wasm32-unknown-unknown
rm -rf "$OUT"
mkdir -p "$OUT"
wasm-bindgen --target web --no-typescript --out-dir "$OUT" \
  target/wasm32-unknown-unknown/web/fracteal.wasm
WASM_OPT=${WASM_OPT:-wasm-opt}
if command -v "$WASM_OPT" >/dev/null; then
  "$WASM_OPT" -Os --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext \
    --enable-mutable-globals --enable-reference-types \
    "$OUT/fracteal_bg.wasm" -o "$OUT/fracteal_bg.wasm"
fi
cp web/index.html web/manifest.webmanifest "$OUT/"
cp assets/fracteal-64.png "$OUT/icon-64.png"
cp assets/fracteal-256.png "$OUT/icon-256.png"
cp docs/icon-512.png "$OUT/icon-512.png"
ls -la "$OUT"
