//! Desktop entry point.
//!
//!   fracteal                 interactive window
//!   fracteal --headless [--preset N] [--size WxH] [--samples N]
//!                       [--out file.png] [--ui] [--interactive SCALE]
//!                       [--cam x,y,z] [--target x,y,z]
//!   fracteal --list-presets

#[cfg(not(target_os = "android"))]
fn main() {
    use fracteal::{app, headless};
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let args: Vec<String> = std::env::args().collect();
    let get = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    if args.iter().any(|a| a == "--list-presets") {
        for (i, p) in fracteal::presets::presets().iter().enumerate() {
            println!("{i:2}  {}", p.name);
        }
        return;
    }
    if args.iter().any(|a| a == "--headless") {
        let (width, height) = get("--size")
            .and_then(|s| {
                let (w, h) = s.split_once('x')?;
                Some((w.parse().ok()?, h.parse().ok()?))
            })
            .unwrap_or((960, 540));
        let vec3 = |name: &str| -> Option<glam::Vec3> {
            let v: Vec<f32> = get(name)?.split(',').filter_map(|x| x.parse().ok()).collect();
            (v.len() == 3).then(|| glam::Vec3::new(v[0], v[1], v[2]))
        };
        let cam = vec3("--cam");
        let target = vec3("--target");
        let tweak: Option<Box<dyn Fn(&mut fracteal::ui::Model)>> = if cam.is_some() || target.is_some() {
            Some(Box::new(move |m| {
                let pos = cam.unwrap_or(m.camera.pos);
                let tgt = target.unwrap_or(pos + m.camera.forward());
                m.camera = fracteal::camera::Camera::look_at(pos, tgt);
            }))
        } else {
            None
        };
        let opts = headless::HeadlessOpts {
            preset: get("--preset").and_then(|s| s.parse().ok()).unwrap_or(0),
            width,
            height,
            samples: get("--samples").and_then(|s| s.parse().ok()).unwrap_or(8),
            out: get("--out").unwrap_or_else(|| "render.png".into()).into(),
            ui: args.iter().any(|a| a == "--ui"),
            interactive_scale: get("--interactive").and_then(|s| s.parse().ok()),
            tweak,
        };
        if let Err(e) = headless::run(opts) {
            eprintln!("headless render failed: {e}");
            std::process::exit(1);
        }
        return;
    }
    let event_loop = winit::event_loop::EventLoop::new().expect("event loop");
    app::run(event_loop, std::env::current_dir().unwrap_or_default());
}

#[cfg(target_os = "android")]
fn main() {}
