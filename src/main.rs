//! Desktop entry point.
//!
//!   fracteal                 interactive window
//!   fracteal --headless [--preset N] [--size WxH] [--samples N]
//!                       [--out file.png] [--ui] [--interactive SCALE]
//!                       [--cam x,y,z] [--target x,y,z]
//!                       [--dof BLUR] [--focus DIST|auto]
//!                       deep-zoom testing:
//!                       [--approach DIST]   move to DIST in front of the surface
//!                       [--deep on|off] [--no-auto-iterations]
//!                       [--cpu-reference file.png]  f64 CPU render (+ .f64 dump)
//!                       [--debug-march file.raw]    raw GPU march (f32 x4 per pixel)
//!                       [--debug-de T]      dump the DE at T along each ray instead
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
        let vec3 = |name: &str| -> Option<glam::DVec3> {
            let v: Vec<f64> = get(name)?.split(',').filter_map(|x| x.parse().ok()).collect();
            (v.len() == 3).then(|| glam::DVec3::new(v[0], v[1], v[2]))
        };
        let cam = vec3("--cam");
        let target = vec3("--target");
        // --dof BLUR (fraction of the focus distance), --focus DIST|auto
        let dof: Option<f32> = get("--dof").and_then(|s| s.parse().ok());
        let focus = get("--focus");
        let approach: Option<f64> = get("--approach").and_then(|s| s.parse().ok());
        let tweak: Option<Box<dyn Fn(&mut fracteal::ui::Model)>> = if cam.is_some() || target.is_some() || dof.is_some() || focus.is_some() || approach.is_some() {
            Some(Box::new(move |m| {
                if cam.is_some() || target.is_some() {
                    let pos = cam.unwrap_or(m.camera.pos);
                    let tgt = target.unwrap_or(pos + m.camera.forward().as_dvec3());
                    m.camera = fracteal::camera::Camera::look_at(pos, tgt);
                }
                if let Some(b) = dof {
                    m.params.dof_blur = b;
                }
                // --approach DIST: move along the view direction to DIST in
                // front of the surface (for testing deep zoom)
                if let Some(dist) = approach {
                    // iterations as the renderer will use them there: repeat
                    // until the count settles
                    let start = m.camera.pos;
                    let fwd = m.camera.forward().as_dvec3();
                    let mut extra = 0;
                    for _ in 0..6 {
                        let mut p = m.params.clone();
                        p.iterations += extra;
                        p.step_factor = p.step_factor.min(0.5);
                        let cf = fracteal::fractal_cpu::CpuFractal::new(&p);
                        let thr = dist * 1e-3;
                        let inside = |t: f64| cf.de(start + fwd * t) < thr;
                        let (mut lo, mut t) = (0.0f64, 0.0f64);
                        for _ in 0..1_000_000 {
                            let d = cf.de(start + fwd * t);
                            if d < thr {
                                break;
                            }
                            lo = t;
                            t += d * p.step_factor as f64;
                            if t > p.max_dist as f64 {
                                break;
                            }
                        }
                        if t > p.max_dist as f64 {
                            eprintln!("approach: no surface ahead (+{extra} iterations)");
                            break;
                        }
                        // the march can overshoot into the inside: bisect back
                        // to the boundary
                        for _ in 0..200 {
                            let mid = 0.5 * (lo + t);
                            if inside(mid) {
                                t = mid;
                            } else {
                                lo = mid;
                            }
                        }
                        m.camera.pos = start + fwd * (t - dist);
                        let prev = fracteal::deep::Depth { extra_iterations: extra, ..Default::default() };
                        let e = fracteal::deep::depth(&m.params, m.camera.pos, start, height, prev, true, true).extra_iterations;
                        eprintln!("approach: +{extra} iterations: surface at {t:e}, camera at {:?}", m.camera.pos);
                        m.depth = prev;
                        if e == extra {
                            break;
                        }
                        extra = e;
                    }
                }
                match focus.as_deref() {
                    Some("auto") => {
                        let cf = fracteal::fractal_cpu::CpuFractal::new(&m.params);
                        let pix = (m.params.fov_deg as f64).to_radians() / 1080.0;
                        match cf.raycast(m.camera.pos, m.camera.forward().as_dvec3(), pix) {
                            Some(t) => {
                                m.params.focus_dist = t as f32;
                                eprintln!("focus distance {t:e}");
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
            // --deep on|off forces the double-float shader; --no-auto-iterations
            deep: get("--deep").map(|s| s == "on"),
            auto_iterations: !args.iter().any(|a| a == "--no-auto-iterations"),
            cpu_reference: get("--cpu-reference").map(Into::into),
            debug_march: get("--debug-march").map(Into::into),
            debug_de: get("--debug-de").and_then(|s| s.parse().ok()),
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
