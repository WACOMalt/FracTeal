//! FracTeal: a real-time 3D fractal explorer (Mandelbulb and friends).
//!
//! One wgpu renderer for every platform; wgpu picks the backend: Vulkan on
//! Android and Linux, Metal on Apple, DX12 on Windows, WebGPU or WebGL2 in a
//! browser. On desktop it can also render headlessly to PNG.

#[cfg(target_os = "android")]
pub mod android_insets;
pub mod app;
pub mod camera;
pub mod deep;
pub mod fractal_cpu;
#[cfg(all(not(target_os = "android"), not(target_arch = "wasm32")))]
pub mod headless;
pub mod params;
pub mod presets;
pub mod renderer;
pub mod scenes;
pub mod scheduler;
pub mod ui;
#[cfg(target_arch = "wasm32")]
pub mod web;

/// Android entry point (NativeActivity, via android-activity).
#[cfg(target_os = "android")]
#[no_mangle]
fn android_main(android_app: winit::platform::android::activity::AndroidApp) {
    android_logger::init_once(
        android_logger::Config::default()
            .with_max_level(log::LevelFilter::Info)
            .with_tag("fracteal"),
    );
    std::panic::set_hook(Box::new(|info| log::error!("panic: {info}")));
    let data_dir = android_app
        .external_data_path()
        .or_else(|| android_app.internal_data_path())
        .unwrap_or_else(|| std::path::PathBuf::from("/sdcard/Download"));
    log::info!("FracTeal starting, data dir {}", data_dir.display());
    android_insets::init(&android_app);
    let mut options = app::native_options();
    options.android_app = Some(android_app);
    let scenes_dir = data_dir.join("scenes");
    app::run(options, data_dir, Some(scenes_dir));
}
