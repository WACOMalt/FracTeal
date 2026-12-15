//! Compiles the GLSL shaders in `shaders/` to SPIR-V.
//!
//! `glslc` is looked up in `$GLSLC`, the Android NDK (`$ANDROID_NDK_HOME`,
//! `$ANDROID_NDK_ROOT`, `$ANDROID_HOME/ndk/*`) and `PATH`. If none is found the
//! checked-in SPIR-V in `shaders/prebuilt/` is used, so a plain `cargo build`
//! always works. Run `scripts/compile-shaders.sh` to refresh the prebuilt copies.

use std::path::{Path, PathBuf};
use std::process::Command;

const SHADERS: &[&str] = &[
    "fractal.comp",
    "fullscreen.vert",
    "present.frag",
    "egui.vert",
    "egui.frag",
];

fn find_glslc() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("GLSLC") {
        return Some(PathBuf::from(p));
    }
    let host = if cfg!(target_os = "windows") {
        "windows-x86_64"
    } else if cfg!(target_os = "macos") {
        "darwin-x86_64"
    } else {
        "linux-x86_64"
    };
    let exe = if cfg!(target_os = "windows") { "glslc.exe" } else { "glslc" };
    let mut ndks = Vec::new();
    for var in ["ANDROID_NDK_HOME", "ANDROID_NDK_ROOT", "NDK_HOME"] {
        if let Ok(p) = std::env::var(var) {
            ndks.push(PathBuf::from(p));
        }
    }
    for var in ["ANDROID_HOME", "ANDROID_SDK_ROOT"] {
        if let Ok(sdk) = std::env::var(var) {
            if let Ok(rd) = std::fs::read_dir(Path::new(&sdk).join("ndk")) {
                let mut v: Vec<_> = rd.flatten().map(|e| e.path()).collect();
                v.sort();
                ndks.extend(v.into_iter().rev());
            }
        }
    }
    for ndk in ndks {
        let p = ndk.join("shader-tools").join(host).join(exe);
        if p.exists() {
            return Some(p);
        }
    }
    let ok = Command::new(exe).arg("--version").output().map(|o| o.status.success()).unwrap_or(false);
    ok.then(|| PathBuf::from(exe))
}

fn main() {
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let dir = Path::new("shaders");
    println!("cargo:rerun-if-changed=shaders/globals.glsl");
    for name in SHADERS {
        println!("cargo:rerun-if-changed=shaders/{name}");
        println!("cargo:rerun-if-changed=shaders/prebuilt/{name}.spv");
    }
    for v in ["GLSLC", "ANDROID_NDK_HOME", "ANDROID_NDK_ROOT", "ANDROID_HOME"] {
        println!("cargo:rerun-if-env-changed={v}");
    }

    let glslc = find_glslc();
    for name in SHADERS {
        let src = dir.join(name);
        let prebuilt = dir.join("prebuilt").join(format!("{name}.spv"));
        let dst = out.join(format!("{name}.spv"));
        let mut compiled = false;
        if let Some(glslc) = &glslc {
            let status = Command::new(glslc)
                .args(["-O", "--target-env=vulkan1.0", "-I"])
                .arg(dir)
                .arg(&src)
                .arg("-o")
                .arg(&dst)
                .status();
            match status {
                Ok(s) if s.success() => compiled = true,
                Ok(s) => panic!("glslc failed on {name}: {s}"),
                Err(e) => println!("cargo:warning=could not run glslc ({e}); using prebuilt SPIR-V"),
            }
        }
        if !compiled {
            std::fs::copy(&prebuilt, &dst)
                .unwrap_or_else(|e| panic!("no glslc and no prebuilt {}: {e}", prebuilt.display()));
        }
    }
}
