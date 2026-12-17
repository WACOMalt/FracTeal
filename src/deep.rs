//! Deep zoom: when to switch the fractal shader to double-float positions,
//! how many iterations the current zoom needs, and where precision runs out.
//!
//! The pixel footprint is the size of one pixel on the surface nearest to the
//! camera: distance to the surface x angle of one pixel. f32 positions have
//! 24 significant bits, double-float positions about 48.

use crate::fractal_cpu::CpuFractal;
use crate::params::{Formula, Params};
use glam::DVec3;

/// Footprint (relative to |position|) below which the double-float shader is
/// used, and above which it is left again (hysteresis). f32 positions hold
/// up to about 2^-21 (renders match an f64 reference) and break down near
/// 2^-24; this leaves a margin of 8 and keeps ordinary views on the faster
/// f32 shader.
const DEEP_ON: f64 = 1.0 / 262144.0; // 2^-18
const DEEP_OFF: f64 = 2.0 * DEEP_ON;
/// Smallest footprint (relative to |position|) that double-float resolves
/// cleanly. The camera does not go closer.
pub const LIMIT: f64 = 1.0 / 17592186044416.0; // 2^-44
/// The same for f32 positions, when the GPU cannot do double-float.
const F32_LIMIT: f64 = 1.0 / 2097152.0; // 2^-21
/// Largest footprint at which the scene's own iteration count is used
/// unchanged. A scene that starts closer uses its starting footprint, so it
/// looks as made there.
const BASE_FOOTPRINT: f64 = 1e-4;
const MAX_EXTRA_ITERATIONS: i32 = 64;

#[derive(Clone, Copy, Debug, Default)]
pub struct Depth {
    /// Use the double-float shader variant.
    pub deep: bool,
    /// Iterations added to the scene's count for this zoom.
    pub extra_iterations: i32,
    /// Pixel footprint at the nearest surface.
    pub footprint: f64,
    /// The camera is at the precision limit.
    pub at_limit: bool,
}

/// Smallest footprint (relative to |position|) the shader resolves.
pub fn limit(deep_available: bool) -> f64 {
    if deep_available {
        LIMIT
    } else {
        F32_LIMIT
    }
}

/// Scale of the position's rounding error (positions near the origin still
/// round relative to the fractal's size).
pub fn magnitude(pos: DVec3) -> f64 {
    pos.length().max(0.25)
}

/// Angle of one pixel at the full output size.
pub fn pixel_angle(p: &Params, screen_h: u32) -> f64 {
    2.0 * ((p.fov_deg as f64).to_radians() * 0.5).tan() / screen_h.max(1) as f64 / p.detail.max(0.01) as f64
}

/// How fast detail shrinks per iteration (the derivative's growth).
fn growth(p: &Params) -> f64 {
    let g = match p.formula {
        Formula::Mandelbulb => p.power as f64,
        Formula::Mandelbox => (p.box_scale as f64).abs(),
        Formula::Menger | Formula::Sierpinski => p.ifs_scale as f64,
        Formula::QuatJulia | Formula::Kleinian => 2.0,
        Formula::Hybrid => {
            let period = (p.hybrid_period.max(1) + 1) as f64;
            ((p.box_scale as f64).abs().ln() + (period - 1.0) * (p.power as f64).ln()) / period
        }
        .exp(),
    };
    g.max(1.2)
}

/// Works out the depth state for the camera at `pos`. `prev` (the last
/// frame's state) gives hysteresis; `auto_iterations` adds iterations as the
/// footprint shrinks below the footprint at `home` (the scene's starting
/// view). `deep_available`: the GPU passed the double-float self-test.
pub fn depth(
    p: &Params,
    pos: DVec3,
    home: DVec3,
    screen_h: u32,
    prev: Depth,
    auto_iterations: bool,
    deep_available: bool,
) -> Depth {
    let pix = pixel_angle(p, screen_h);
    let base = if auto_iterations { (distance(p, 0, home) * pix).min(BASE_FOOTPRINT) } else { 0.0 };
    let extra_for = |footprint: f64| {
        if auto_iterations && footprint < base {
            ((base / footprint).ln() / growth(p).ln()).ceil().min(MAX_EXTRA_ITERATIONS as f64) as i32
        } else {
            0
        }
    };
    // The surface (and so the distance to it) depends on the iteration
    // count: measure again with the new count until it settles. One less
    // than the current count keeps the current count, so it does not flip
    // between two values.
    let mut extra_iterations = if auto_iterations { prev.extra_iterations } else { 0 };
    let mut footprint = 0.0;
    for _ in 0..4 {
        footprint = distance(p, extra_iterations, pos) * pix;
        let e = extra_for(footprint);
        if e == extra_iterations || e + 1 == extra_iterations {
            break;
        }
        extra_iterations = e;
    }
    let rel = footprint / magnitude(pos);
    let deep = deep_available && if prev.deep { rel < DEEP_OFF } else { rel < DEEP_ON };
    Depth { deep, extra_iterations, footprint, at_limit: rel < limit(deep_available) }
}

/// Distance estimate at `pos` with `extra` iterations added.
pub fn distance(p: &Params, extra: i32, pos: DVec3) -> f64 {
    let mut q = p.clone();
    q.iterations += extra;
    CpuFractal::new(&q).de(pos).abs()
}

/// The shader's deep-zoom uniforms: `cam_lo` and `deep` (see globals.wgsl).
/// Hand-over from df64 to f32 iterations once |z| * HANDOVER < |dz| *
/// threshold: f32 rounding (2^-24) with a margin of 256 for the f32
/// iterations' own error.
const HANDOVER: f32 = 1.0 / 65536.0;

pub fn fill_gpu(p: &Params, pos: DVec3, deep: bool, g: &mut crate::params::GpuGlobals) {
    let hi = pos.as_vec3();
    let lo = (pos - hi.as_dvec3()).as_vec3();
    g.cam_lo = [lo.x, lo.y, lo.z, 1.0];
    let mag = magnitude(pos);
    // smallest hit threshold: the precision limit of the positions
    let floor = if deep { mag * LIMIT } else { (mag / 2097152.0).max(1e-7) };
    let power = p.power.round();
    let whole_power = if (p.power - power).abs() < 1e-4 && (2.0..=32.0).contains(&power) { power } else { 0.0 };
    let rotated = p.ifs_rot.iter().any(|a| *a != 0.0);
    g.deep = [floor as f32, HANDOVER, if rotated { 1.0 } else { 0.0 }, whole_power];
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::presets::presets;

    /// A point `dist` in front of the surface, on the way from `home`.
    fn near_surface(p: &Params, home: DVec3, dist: f64) -> DVec3 {
        let cf = CpuFractal::new(p);
        let dir = -home.normalize();
        let (mut lo, mut hi) = (0.0, home.length());
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if cf.de(home + dir * mid) > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        home + dir * (lo - dist)
    }

    #[test]
    fn iterations_and_deep_mode_follow_the_zoom() {
        let preset = &presets()[1]; // plain Mandelbulb
        let p = &preset.params;
        let home = preset.camera.pos;
        let at = |pos, deep_ok| depth(p, pos, home, 1080, Depth::default(), true, deep_ok);

        let start = at(home, true);
        assert_eq!(start.extra_iterations, 0, "the starting view uses the scene's count");
        assert!(!start.deep && !start.at_limit);

        let mut last = 0;
        for k in [2, 4, 6] {
            let d = at(near_surface(p, home, 10f64.powi(-k)), true);
            assert!(d.extra_iterations > last, "1e-{k}: {d:?}");
            last = d.extra_iterations;
        }
        let deep = at(near_surface(p, home, 1e-9), true);
        assert!(deep.deep && !deep.at_limit, "{deep:?}");
        let no_df64 = at(near_surface(p, home, 1e-9), false);
        assert!(!no_df64.deep && no_df64.at_limit, "{no_df64:?}");

        let fixed = depth(p, near_surface(p, home, 1e-9), home, 1080, Depth::default(), false, true);
        assert_eq!(fixed.extra_iterations, 0, "auto iterations off");
    }
}
