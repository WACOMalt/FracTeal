//! FracTeal: a real-time Vulkan 3D fractal explorer (Mandelbulb and friends) for Android.
//!
//! The same code runs on desktop (Linux / Windows / macOS via MoltenVK) for
//! development, and can render headlessly to PNG.

#[cfg(target_os = "android")]
pub mod android_insets;
pub mod app;
pub mod camera;
pub mod egui_painter;
pub mod fractal_cpu;
pub mod gpu;
pub mod headless;
pub mod params;
pub mod presets;
pub mod renderer;
pub mod scenes;
pub mod scheduler;
pub mod swapchain;
pub mod ui;

/// Android entry point (NativeActivity, via android-activity).
#[cfg(target_os = "android")]
#[no_mangle]
fn android_main(android_app: winit::platform::android::activity::AndroidApp) {
    use winit::platform::android::EventLoopBuilderExtAndroid;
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
    let event_loop = winit::event_loop::EventLoop::builder()
        .with_android_app(android_app)
        .build()
        .expect("failed to create event loop");
    let scenes_dir = data_dir.join("scenes");
    app::run(event_loop, data_dir, Some(scenes_dir));
}
