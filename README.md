<p align="center"><img src="docs/icon-512.png" width="128" alt="FracTeal icon"></p>

<h1 align="center">FracTeal</h1>

<p align="center"><b>Real-time 3D fractal explorer for Android, Linux and the web</b><br>
Rust · wgpu (Vulkan, WebGPU, WebGL2) · Mandelbulber-style rendering</p>

![FracTeal](docs/banner.jpg)

FracTeal is a real-time 3D fractal explorer for Android, Linux and the web, written in Rust.
It has one renderer, built on wgpu, which picks the graphics backend for the
platform: Vulkan on Android and Linux (OpenGL / OpenGL ES if there is no Vulkan),
Metal on Apple, DX12 on Windows, and WebGPU or WebGL2 in a browser. It ray-marches
distance-estimated fractals in a fragment shader. While you
move, it renders a fast preview. When you stop, it progressively refines the
image to full resolution with Mandelbulber-style effects.

![Gallery](docs/gallery.jpg)

![UI](docs/ui.jpg)

## Features

**Formulas** (each compiled as its own shader variant, so the GPU runs only the
code of the active one):
Mandelbulb (any power, theta/phi phase), Mandelbox (scale, fold limit,
min/fixed radius, per-iteration rotation), Menger sponge and Sierpinski
(kaleidoscopic IFS with rotation), quaternion Julia (4D slice), box-bulb hybrid,
pseudo-Kleinian. Julia mode is available for the Mandelbulb, Mandelbox and hybrid.

**Rendering**
- Distance-estimated ray marching. The hit threshold follows the pixel footprint
  ("detail level"); bounding-sphere culling and a step multiplier are included.
- Sun with soft shadows. When accumulating, the light direction is sampled across
  the sun disk, so the shadows become physically soft.
- Ambient occlusion: a fast 5-tap distance-field mode, or ray-traced multi-ray AO
  that converges over samples.
- Blinn-Phong specular, a camera headlight, and Fresnel reflections with up to
  3 bounces.
- Colouring with cosine palettes driven by orbit traps (radius, iterations,
  plane), normals or radius.
- Orbit-trap emission ("fake lights"), volumetric fog with sun scattering, a
  step-count glow, and a sky gradient with a sun disk.
- Thin-lens depth of field with sub-pixel jitter anti-aliasing. The blur is set
  relative to the focus distance, so it behaves the same at every zoom depth.
  Double-tap (or "Focus on centre") focuses on a surface; the focus and blur
  sliders have no upper or lower limit and accept values like `1e-6`.
- ACES / filmic / Reinhard tone mapping, plus exposure, contrast, saturation,
  vignette, gamma and dithering.

**Deep zoom** (about a billion times closer than 32-bit floats allow)
- The camera position is kept in 64-bit floats. Close to the surface the
  renderer switches to a shader variant that computes positions in
  double-float arithmetic (a pair of 32-bit floats, about 48 significant bits)
  for the first formula iterations, until the remaining detail fits in 32-bit
  floats. The Mandelbulb uses a formula without trigonometry for whole powers,
  so the GPU's inexact `sin`/`cos`/`atan` do not limit the precision.
- Iterations are added as you get closer ("Add iterations when zoomed in"), so
  finer detail keeps appearing. A scene looks as made at its starting view; a
  saved scene stores the iterations in use when it was saved.
- The renderer stops at a precision limit: about 1e-13 of the position's size
  per pixel, or about 5e-7 when the GPU cannot do double-float. The status bar shows
  `deep`, the iterations added, and `precision limit`.
- At start-up a short self-test checks that the GPU's shader compiler keeps the
  double-float arithmetic exact. If it does not, deep zoom is turned off.

**Real-time strategy**
- *Moving:* a deterministic preview at a dynamic resolution. GPU timestamp
  queries measure the cost per pixel, and the scale adapts to hold the target
  frame rate (30 fps by default, adjustable from 20 to 120).
- *Still:* full-resolution progressive refinement into an RGBA32F accumulation
  buffer. Each frame renders a band of rows sized to the frame budget, so the UI
  stays responsive even when one full sample takes much longer than a frame.
  Refinement stops at `max samples` (256 by default), so a finished image costs
  no GPU time.
- Camera speed is proportional to the distance estimate at the camera, computed
  by a CPU port of every formula. This lets you fly into a fractal from the
  outside down to fine detail without passing through the surface.

**App**
- egui UI (through eframe and egui-wgpu). It has scenes, all parameters,
  a "Photo" button that saves a PNG, and stats.
- **My scenes**: save every setting plus the current view under a name. Loading
  a scene restores both, and **Reset view** returns to the scene's saved view.
  Scenes are JSON files in `~/.local/share/fracteal/scenes` on Linux (or
  `$XDG_DATA_HOME/fracteal/scenes`) and in the app's files folder on Android
  (`Android/data/dev.fracteal.app/files/scenes`, removed with the app).
- Touch: one finger looks around (Fly mode) or orbits (Orbit mode). Two fingers
  pinch to move forward and back, drag to pan, and twist to roll (when the
  horizon is unlocked). Double-tap sets the focus. The **Fwd** / **Back**
  buttons fly continuously.
- Desktop: left-drag looks, right-drag pans, the wheel moves, WASD/R/F flies,
  the arrow keys turn, Q/E roll (horizon unlocked), Shift goes faster,
  double-click sets the focus, and P takes a screenshot.

## Install

Every push to `main` builds a signed APK, a Linux AppImage and the web site
with GitHub Actions. Download `fracteal-apk`, `fracteal-appimage` or
`fracteal-web` from the latest run in the **Actions** tab, or take them from a
release. For the APK:

```sh
adb install -r fracteal.apk
```

## Building the Android APK

Requirements:
- Rust with the `aarch64-linux-android` target
- `cargo-ndk` (`cargo install cargo-ndk`)
- JDK 17 or newer
- Android SDK with platform 35, build-tools 35 and NDK `28.2.13676358`

```sh
export ANDROID_HOME=/path/to/android-sdk
./build-android.sh                 # → dist/fracteal.apk (arm64)
./build-android.sh x86_64          # also include x86_64 for the emulator
adb install -r dist/fracteal.apk
```

The Gradle project in `android/` runs `cargo ndk` itself (task `cargoBuild`),
so you can also open `android/` in Android Studio or run
`cd android && ./gradlew assembleRelease`. The release APK is signed with the
debug key so it installs directly. Set up your own signing config before you
publish it.

The app is a pure `NativeActivity` with no Java code. It needs Android 8.0+
(API 26) and Vulkan or OpenGL ES 3.0. Screenshots are saved to
`Android/data/dev.fracteal.app/files/`. Get them with:

```sh
adb pull /sdcard/Android/data/dev.fracteal.app/files/
```

## Linux AppImage

```sh
./scripts/build-appimage.sh        # → dist/FracTeal-x86_64.AppImage
chmod +x FracTeal-x86_64.AppImage && ./FracTeal-x86_64.AppImage
```

The AppImage contains only the FracTeal binary. It needs a Vulkan driver (Mesa
RADV/ANV, or the NVIDIA driver) or OpenGL through EGL on the system, and glibc 2.35 or newer for
the CI build. Photos go to `~/Pictures/FracTeal` (or `$FRACTEAL_PHOTO_DIR`).
Tagged releases include the AppImage next to the APK.

## Web

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130 --locked   # same version as in Cargo.lock
npm install -g binaryen                                      # optional: wasm-opt shrinks the module
./scripts/build-web.sh                                       # → dist/web
python3 -m http.server -d dist/web 8080                      # open http://localhost:8080
```

`dist/web` is a static site: copy it to any web server. Serve `.wasm` files as
`application/wasm`, and compress them (gzip or brotli): the module is about
5.8 MB, or 2.4 MB with gzip. The page uses WebGPU when the browser has it and
falls back to WebGL2. Add `?backend=webgl` or `?backend=webgpu` to the URL to
choose one. Saved scenes are kept in the browser's local storage, and Photo
downloads a PNG.

Controls: drag to look, scroll or W/S to fly, double-click to focus, or the
usual touch gestures on a phone or tablet.

## Desktop (development)

```sh
cargo run --release                              # interactive window
cargo run --release -- --list-presets
cargo run --release -- --headless --preset 5 --size 1920x1080 --samples 256 --out cathedral.png
cargo run --release -- --headless --preset 0 --cam 0,-0.95,0.95 --target 0,-0.45,0.55 --out closeup.png
cargo run --release -- --headless --preset 0 --ui --out ui.png   # render with the UI panel
cargo run --release -- --headless --preset 1 --dof 0.04 --focus auto --samples 128 --out dof.png
# deep zoom: move to 1e-9 in front of the surface, with an f64 CPU reference image
cargo run --release -- --headless --preset 0 --approach 1e-9 --cpu-reference ref.png --out deep.png
```

Deep-zoom test options: `--approach DIST` moves the camera along the view
direction to DIST in front of the surface, `--deep on|off` forces the shader
variant, `--no-auto-iterations` keeps the scene's iteration count,
`--cpu-reference FILE` also renders the same rays in f64 on the CPU (and writes
the hit distances to `FILE.f64`), and `--debug-march FILE` writes the GPU's raw
march results (t, hit, steps, threshold as f32 per pixel). With `--debug-de T`
both dumps hold the distance estimate at T along each ray instead.

Set `MB_NO_VSYNC=1` to turn off vsync, `WGPU_BACKEND=gl` (or `vulkan`) to choose
the graphics backend, and `WGPU_VALIDATION=1` for the validation layers. Headless
rendering works with no GPU through Mesa's lavapipe
(`VK_ICD_FILENAMES=.../lvp_icd.json`) or llvmpipe (`WGPU_BACKEND=gl`).

## Code map

| Path | Purpose |
|---|---|
| `shaders/fractal.wgsl` | Formulas, ray marcher, lighting, AO, shadows, reflections, DOF, accumulation |
| `shaders/present.wgsl` | Upscaling, tone mapping, colour grading |
| `shaders/blit.wgsl` | Copies finished bands into the accumulation image |
| `shaders/globals.wgsl` | Uniform block (mirrors `GpuGlobals` in `src/params.rs`), full-screen triangle |
| `src/renderer.rs` | wgpu passes: fractal pass, present pass, GPU timestamps, readback |
| `src/scheduler.rs` | Dynamic resolution and band-based progressive refinement |
| `shaders/df64.wgsl` | Double-float arithmetic for deep zoom (`df64_test.wgsl` is its self-test) |
| `src/deep.rs` | Deep zoom: when to use double-float, iterations per zoom, the precision limit |
| `src/fractal_cpu.rs` | CPU distance estimators in f64 (camera speed, collision, tap-to-focus) |
| `src/app.rs` | eframe app: input, UI, frame loop (the fractal is an egui paint callback) |
| `src/headless.rs` | Offscreen rendering to PNG |
| `src/web.rs`, `web/` | Browser entry point, page and web manifest |
| `src/ui.rs`, `src/presets.rs`, `src/params.rs` | UI, scenes, parameters |
| `android/` | Gradle project (NativeActivity manifest, icon, cargo-ndk task) |

The WGSL shaders are compiled at run time by wgpu (naga), one variant per
formula, the first time that formula is shown. There is no shader build step.

## Limitations

- Zoom is deep but not infinite: double-float gives about 48 significant bits,
  so the renderer stops about 1e-13 of the position's size per pixel. Deeper
  zooms of 3D fractals would need arbitrary precision, too slow for real time.
- Deep zoom costs speed: the double-float shader is about 1.2 to 2.5 times
  slower, and iterations added for the zoom cost more.
- On rotated displays the Android compositor rotates the image, which costs a
  little extra GPU time.
- Settings are not saved between sessions.
