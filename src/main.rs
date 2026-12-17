//! Desktop entry point.
//!
//!   fracteal                 interactive window
//!   fracteal --headless [--preset N] [--size WxH] [--samples N]
//!                       [--out file.png] [--ui] [--interactive SCALE]
//!                       [--cam x,y,z] [--target x,y,z]
//!                       [--dof BLUR] [--focus DIST|auto]
//!   fracteal --list-presets

#[cfg(all(not(target_os = "android"), not(target_arch = "wasm32")))]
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
        // --dof BLUR (fraction of the focus distance), --focus DIST|auto
        let dof: Option<f32> = get("--dof").and_then(|s| s.parse().ok());
        let focus = get("--focus");
        let tweak: Option<Box<dyn Fn(&mut fracteal::ui::Model)>> = if cam.is_some() || target.is_some() || dof.is_some() || focus.is_some() {
            Some(Box::new(move |m| {
                if cam.is_some() || target.is_some() {
                    let pos = cam.unwrap_or(m.camera.pos);
                    let tgt = target.unwrap_or(pos + m.camera.forward());
                    m.camera = fracteal::camera::Camera::look_at(pos, tgt);
                }
                if let Some(b) = dof {
                    m.params.dof_blur = b;
                }
                match focus.as_deref() {
                    Some("auto") => {
                        let cf = fracteal::fractal_cpu::CpuFractal::new(&m.params);
                        let pix = m.params.fov_deg.to_radians() / 1080.0;
                        match cf.raycast(m.camera.pos, m.camera.forward(), pix) {
                            Some(t) => {
                                m.params.focus_dist = t;
                                eprintln!("focus distance {}", fracteal::ui::fmt_num(t as f64));
                            }
                            None => eprintln!("--focus auto: nothing under the centre"),
                        }
                    }
                    Some(d) => m.params.focus_dist = d.parse().unwrap_or(m.params.focus_dist),
                    None => {}
                }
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
    app::run(app::native_options(), photo_dir(), scenes_dir());
}

#[cfg(any(target_os = "android", target_arch = "wasm32"))]
fn main() {}

/// Where the Photo button saves: `$FRACTEAL_PHOTO_DIR`, else
/// `<XDG pictures dir>/FracTeal`, else the working directory.
#[cfg(all(not(target_os = "android"), not(target_arch = "wasm32")))]
fn photo_dir() -> std::path::PathBuf {
    use std::path::PathBuf;
    if let Some(d) = std::env::var_os("FRACTEAL_PHOTO_DIR") {
        return PathBuf::from(d);
    }
    let home = std::env::var_os("HOME").map(PathBuf::from);
    let pictures = std::env::var_os("XDG_PICTURES_DIR")
        .map(PathBuf::from)
        .or_else(|| {
            // ~/.config/user-dirs.dirs: XDG_PICTURES_DIR="$HOME/Pictures"
            let home = home.as_ref()?;
            let cfg = std::fs::read_to_string(home.join(".config/user-dirs.dirs")).ok()?;
            let line = cfg.lines().find(|l| l.starts_with("XDG_PICTURES_DIR="))?;
            let v = line.split_once('=')?.1.trim().trim_matches('"');
            Some(PathBuf::from(v.replace("$HOME", &home.to_string_lossy())))
        })
        .or_else(|| home.map(|h| h.join("Pictures")));
    match pictures {
        Some(p) => p.join("FracTeal"),
        None => std::env::current_dir().unwrap_or_default(),
    }
}

/// Saved scenes: `$XDG_DATA_HOME/fracteal/scenes`, else
/// `~/.local/share/fracteal/scenes`.
#[cfg(all(not(target_os = "android"), not(target_arch = "wasm32")))]
fn scenes_dir() -> Option<std::path::PathBuf> {
    use std::path::PathBuf;
    let data = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")))?;
    Some(data.join("fracteal").join("scenes"))
}
