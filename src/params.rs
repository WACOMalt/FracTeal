//! Fractal, lighting and post-processing parameters, and their GPU layout.

use bytemuck::{Pod, Zeroable};
use glam::{EulerRot, Mat3, Vec3};

/// Mirrors `Globals` in shaders/globals.glsl (std140, 16 bytes per member).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default, Debug)]
pub struct GpuGlobals {
    pub cam_pos: [f32; 4],
    pub cam_right: [f32; 4],
    pub cam_up: [f32; 4],
    pub cam_fwd: [f32; 4],
    pub screen: [i32; 4],
    pub target: [i32; 4],
    pub sizes: [i32; 4],
    pub state: [i32; 4],
    pub iparams: [i32; 4],
    pub iparams2: [i32; 4],
    pub fr0: [f32; 4],
    pub fr1: [f32; 4],
    pub fr2: [f32; 4],
    pub julia_c: [f32; 4],
    pub ifs_offset: [f32; 4],
    pub rot0: [f32; 4],
    pub rot1: [f32; 4],
    pub rot2: [f32; 4],
    pub quat_c: [f32; 4],
    pub phase: [f32; 4],
    pub sun_dir: [f32; 4],
    pub sun_color: [f32; 4],
    pub ambient: [f32; 4],
    pub headlight: [f32; 4],
    pub material: [f32; 4],
    pub base_color: [f32; 4],
    pub pal_a: [f32; 4],
    pub pal_b: [f32; 4],
    pub pal_c: [f32; 4],
    pub pal_d: [f32; 4],
    pub fog: [f32; 4],
    pub glow: [f32; 4],
    pub sky_top: [f32; 4],
    pub sky_horizon: [f32; 4],
    pub trap_emit: [f32; 4],
    pub trap_point: [f32; 4],
    pub post: [f32; 4],
    pub post2: [f32; 4],
    pub cam_lo: [f32; 4],
    pub deep: [f32; 4],
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash, serde::Serialize, serde::Deserialize)]
pub enum Formula {
    Mandelbulb = 0,
    Mandelbox = 1,
    Menger = 2,
    Sierpinski = 3,
    QuatJulia = 4,
    Hybrid = 5,
    Kleinian = 6,
}

impl Formula {
    pub const ALL: [Formula; 7] = [
        Formula::Mandelbulb,
        Formula::Mandelbox,
        Formula::Menger,
        Formula::Sierpinski,
        Formula::QuatJulia,
        Formula::Hybrid,
        Formula::Kleinian,
    ];
    pub fn name(self) -> &'static str {
        match self {
            Formula::Mandelbulb => "Mandelbulb",
            Formula::Mandelbox => "Mandelbox",
            Formula::Menger => "Menger sponge",
            Formula::Sierpinski => "Sierpinski KIFS",
            Formula::QuatJulia => "Quaternion Julia",
            Formula::Hybrid => "Box-Bulb hybrid",
            Formula::Kleinian => "Pseudo-Kleinian",
        }
    }
    pub fn supports_julia(self) -> bool {
        matches!(self, Formula::Mandelbulb | Formula::Mandelbox | Formula::Hybrid)
    }
}

pub const COLOR_MODES: [&str; 5] = ["Orbit trap", "Iterations", "Plane trap", "Normals", "Radius"];
pub const AO_MODES: [&str; 3] = ["Off", "Fast (DE)", "Ray traced"];
pub const TONEMAPPERS: [&str; 4] = ["ACES filmic", "Soft filmic", "Reinhard", "Clamp"];

pub struct Palette {
    pub name: &'static str,
    pub a: [f32; 3],
    pub b: [f32; 3],
    pub c: [f32; 3],
    pub d: [f32; 3],
}

pub const PALETTES: [Palette; 10] = [
    Palette { name: "Teal", a: [0.12, 0.52, 0.52], b: [0.12, 0.36, 0.30], c: [1.0, 1.0, 1.0], d: [0.0, 0.0, 0.08] },
    Palette { name: "Teal & gold", a: [0.45, 0.55, 0.50], b: [0.40, 0.30, 0.30], c: [1.0, 1.0, 1.0], d: [0.55, 0.0, 0.05] },
    Palette { name: "Rainbow", a: [0.5, 0.5, 0.5], b: [0.5, 0.5, 0.5], c: [1.0, 1.0, 1.0], d: [0.0, 0.33, 0.67] },
    Palette { name: "Sunset", a: [0.5, 0.5, 0.5], b: [0.5, 0.5, 0.5], c: [1.0, 1.0, 1.0], d: [0.0, 0.10, 0.20] },
    Palette { name: "Coral", a: [0.5, 0.5, 0.5], b: [0.5, 0.5, 0.5], c: [1.0, 1.0, 1.0], d: [0.3, 0.20, 0.20] },
    Palette { name: "Lime", a: [0.5, 0.5, 0.5], b: [0.5, 0.5, 0.5], c: [1.0, 1.0, 0.5], d: [0.8, 0.90, 0.30] },
    Palette { name: "Copper", a: [0.5, 0.5, 0.5], b: [0.5, 0.5, 0.5], c: [1.0, 0.7, 0.4], d: [0.0, 0.15, 0.20] },
    Palette { name: "Candy", a: [0.5, 0.5, 0.5], b: [0.5, 0.5, 0.5], c: [2.0, 1.0, 0.0], d: [0.5, 0.20, 0.25] },
    Palette { name: "Earth", a: [0.8, 0.5, 0.4], b: [0.2, 0.4, 0.2], c: [2.0, 1.0, 1.0], d: [0.0, 0.25, 0.25] },
    Palette { name: "Bone", a: [0.65, 0.6, 0.55], b: [0.25, 0.22, 0.2], c: [1.0, 1.0, 1.0], d: [0.0, 0.05, 0.1] },
];

/// Saved in scene files: fields missing from an older file take their
/// default values, and unknown fields are ignored.
#[derive(Clone, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct Params {
    // ---- formula
    pub formula: Formula,
    pub iterations: i32,
    pub power: f32,
    pub bailout: f32,
    pub julia: bool,
    pub julia_c: [f32; 3],
    /// Mandelbulb theta / phi phase offsets, degrees.
    pub phase: [f32; 2],
    pub box_scale: f32,
    pub fold_limit: f32,
    pub min_radius: f32,
    pub fixed_radius: f32,
    pub ifs_scale: f32,
    pub ifs_offset: [f32; 3],
    /// Per-iteration rotation, degrees (IFS, Mandelbox, hybrid, Kleinian).
    pub ifs_rot: [f32; 3],
    pub kleinian_thickness: f32,
    pub quat_c: [f32; 4],
    pub quat_slice: f32,
    pub hybrid_period: i32,
    pub bound_radius: f32,

    // ---- ray marching
    pub max_steps: i32,
    /// Higher = finer surface detail (hit threshold = pixel footprint / detail).
    pub detail: f32,
    pub step_factor: f32,
    pub max_dist: f32,

    // ---- lighting
    pub sun_azimuth: f32,
    pub sun_elevation: f32,
    pub sun_color: [f32; 3],
    pub sun_intensity: f32,
    pub shadows: bool,
    pub shadow_softness: f32,
    pub ambient_color: [f32; 3],
    pub ambient_intensity: f32,
    pub ao_mode: i32,
    pub ao_strength: f32,
    pub ao_radius: f32,
    pub specular: f32,
    pub shininess: f32,
    pub headlight: f32,
    pub reflectivity: f32,
    pub bounces: i32,

    // ---- colouring
    pub color_mode: i32,
    pub palette: [[f32; 3]; 4],
    pub color_speed: f32,
    pub color_offset: f32,
    pub palette_mix: f32,
    pub base_color: [f32; 3],
    pub emit_color: [f32; 3],
    pub emit_intensity: f32,
    pub emit_falloff: f32,
    pub trap_point: [f32; 3],

    // ---- atmosphere
    pub fog_color: [f32; 3],
    pub fog_density: f32,
    pub glow_color: [f32; 3],
    pub glow_intensity: f32,
    pub sky_top: [f32; 3],
    pub sky_horizon: [f32; 3],
    pub sun_disk_size: f32,
    pub sun_disk_intensity: f32,

    // ---- lens / post
    pub fov_deg: f32,
    /// Depth-of-field strength: lens radius as a fraction of `focus_dist`.
    /// Relative, so a setting looks the same at every zoom depth. 0 = off.
    pub dof_blur: f32,
    pub focus_dist: f32,
    pub exposure: f32,
    pub contrast: f32,
    pub saturation: f32,
    pub vignette: f32,
    pub tonemap: i32,
    pub gamma: f32,
    pub dither: f32,
}

impl Default for Params {
    fn default() -> Self {
        let p = &PALETTES[3];
        Params {
            formula: Formula::Mandelbulb,
            iterations: 12,
            power: 8.0,
            bailout: 4.0,
            julia: false,
            julia_c: [0.3, -0.5, 0.2],
            phase: [0.0, 0.0],
            box_scale: -1.5,
            fold_limit: 1.0,
            min_radius: 0.5,
            fixed_radius: 1.0,
            ifs_scale: 3.0,
            ifs_offset: [1.0, 1.0, 1.0],
            ifs_rot: [0.0, 0.0, 0.0],
            kleinian_thickness: 0.92784,
            quat_c: [-0.2, 0.6, 0.2, 0.2],
            quat_slice: 0.0,
            hybrid_period: 1,
            bound_radius: 2.0,

            max_steps: 200,
            detail: 1.0,
            step_factor: 0.9,
            max_dist: 50.0,

            sun_azimuth: 40.0,
            sun_elevation: 45.0,
            sun_color: [1.0, 0.92, 0.8],
            sun_intensity: 2.6,
            shadows: true,
            shadow_softness: 0.08,
            ambient_color: [0.55, 0.65, 0.85],
            ambient_intensity: 0.55,
            ao_mode: 2,
            ao_strength: 0.9,
            ao_radius: 0.08,
            specular: 0.5,
            shininess: 32.0,
            headlight: 0.1,
            reflectivity: 0.0,
            bounces: 0,

            color_mode: 0,
            palette: [p.a, p.b, p.c, p.d],
            color_speed: 1.0,
            color_offset: 0.0,
            palette_mix: 0.85,
            base_color: [0.8, 0.8, 0.8],
            emit_color: [1.0, 0.45, 0.1],
            emit_intensity: 0.0,
            emit_falloff: 8.0,
            trap_point: [0.0, 0.0, 0.0],

            fog_color: [0.55, 0.62, 0.75],
            fog_density: 0.0,
            glow_color: [0.4, 0.6, 1.0],
            glow_intensity: 0.4,
            sky_top: [0.12, 0.25, 0.55],
            sky_horizon: [0.65, 0.72, 0.85],
            sun_disk_size: 1.2,
            sun_disk_intensity: 8.0,

            fov_deg: 55.0,
            dof_blur: 0.0,
            focus_dist: 2.0,
            exposure: 1.0,
            contrast: 1.05,
            saturation: 1.05,
            vignette: 0.35,
            tonemap: 0,
            gamma: 2.2,
            dither: 1.0,
        }
    }
}

impl Params {
    /// Parameters tuned for a formula (used when switching formula).
    pub fn for_formula(f: Formula) -> Params {
        let mut p = Params { formula: f, ..Default::default() };
        match f {
            Formula::Mandelbulb => {}
            Formula::Mandelbox => {
                p.iterations = 14;
                p.box_scale = -1.77;
                p.bailout = 100.0;
                p.bound_radius = 12.0;
                p.max_dist = 100.0;
                p.color_mode = 1;
                p.color_speed = 0.3;
                p.palette = pal(3);
            }
            Formula::Menger => {
                p.iterations = 8;
                p.bound_radius = 1.8;
                p.color_mode = 1;
                p.color_speed = 1.0;
                p.palette = pal(9);
                p.palette_mix = 0.5;
                p.ao_radius = 0.05;
            }
            Formula::Sierpinski => {
                p.iterations = 14;
                p.ifs_scale = 2.0;
                p.bound_radius = 2.0;
                p.color_speed = 0.2;
                p.palette = pal(4);
            }
            Formula::QuatJulia => {
                p.iterations = 11;
                p.bailout = 4.0;
                p.bound_radius = 2.5;
                p.quat_c = [-0.08, 0.0, -0.83, -0.035];
                p.color_speed = 0.6;
                p.palette_mix = 0.6;
                p.palette = pal(4);
            }
            Formula::Hybrid => {
                p.iterations = 12;
                p.box_scale = -1.5;
                p.bailout = 8.0;
                p.bound_radius = 6.0;
                p.step_factor = 0.6;
                p.palette = pal(7);
                p.color_speed = 0.4;
            }
            Formula::Kleinian => {
                p.iterations = 10;
                p.ifs_scale = 1.0;
                p.ifs_offset = [0.92436, 0.90756, 0.92436];
                p.bound_radius = 1000.0;
                p.max_dist = 30.0;
                p.color_mode = 0;
                p.color_speed = 0.6;
                p.palette = pal(8);
                p.fog_density = 0.08;
                p.ao_radius = 0.1;
            }
        }
        p
    }

    pub fn sun_dir(&self) -> Vec3 {
        let az = self.sun_azimuth.to_radians();
        let el = self.sun_elevation.to_radians();
        Vec3::new(el.cos() * az.cos(), el.cos() * az.sin(), el.sin()).normalize()
    }

    pub fn rotation(&self) -> Mat3 {
        Mat3::from_euler(
            EulerRot::XYZ,
            self.ifs_rot[0].to_radians(),
            self.ifs_rot[1].to_radians(),
            self.ifs_rot[2].to_radians(),
        )
    }

    /// Fills the parameter part of the uniform block (everything except
    /// camera, sizes and per-frame state).
    pub fn fill_gpu(&self, g: &mut GpuGlobals) {
        let v4 = |v: [f32; 3], w: f32| [v[0], v[1], v[2], w];
        let mul = |v: [f32; 3], s: f32| [v[0] * s, v[1] * s, v[2] * s];
        g.iparams = [self.iterations, self.max_steps, self.color_mode, self.ao_mode];
        g.iparams2[0] = self.shadows as i32;
        g.iparams2[1] = self.bounces;
        g.iparams2[2] = self.tonemap;
        g.fr0 = [self.power, self.bailout, 0.0, self.step_factor];
        g.fr1 = [
            self.box_scale,
            self.fold_limit,
            self.min_radius * self.min_radius,
            self.fixed_radius * self.fixed_radius,
        ];
        g.fr2 = [self.ifs_scale, self.bound_radius, self.max_dist, self.quat_slice];
        g.julia_c = v4(self.julia_c, 0.0);
        g.ifs_offset = v4(self.ifs_offset, self.kleinian_thickness);
        let r = self.rotation().transpose(); // columns of R^T are rows of R
        g.rot0 = r.x_axis.extend(0.0).to_array();
        g.rot1 = r.y_axis.extend(0.0).to_array();
        g.rot2 = r.z_axis.extend(0.0).to_array();
        g.quat_c = self.quat_c;
        g.phase = [self.phase[0].to_radians(), self.phase[1].to_radians(), self.hybrid_period as f32, 0.0];
        g.sun_dir = self.sun_dir().extend(self.shadow_softness).to_array();
        g.sun_color = v4(mul(self.sun_color, self.sun_intensity), self.specular);
        g.ambient = v4(mul(self.ambient_color, self.ambient_intensity), self.ao_strength);
        g.headlight = [self.headlight, self.headlight, self.headlight, self.shininess];
        g.material = [self.reflectivity, self.color_speed, self.color_offset, self.palette_mix];
        g.base_color = v4(self.base_color, self.ao_radius);
        g.pal_a = v4(self.palette[0], 0.0);
        g.pal_b = v4(self.palette[1], 0.0);
        g.pal_c = v4(self.palette[2], 0.0);
        g.pal_d = v4(self.palette[3], 0.0);
        g.fog = v4(self.fog_color, self.fog_density);
        g.glow = v4(self.glow_color, self.glow_intensity);
        g.sky_top = v4(self.sky_top, (self.sun_disk_size * 0.5).to_radians().cos());
        g.sky_horizon = v4(self.sky_horizon, self.sun_disk_intensity);
        g.trap_emit = v4(mul(self.emit_color, self.emit_intensity), self.emit_falloff);
        g.trap_point = v4(self.trap_point, 0.0);
        g.post = [self.exposure, self.contrast, self.saturation, self.vignette];
        g.post2 = [self.dither, self.gamma, 0.0, 0.0];
    }

    /// True if a change between `self` and `other` only affects post-processing,
    /// so the accumulated image can be kept.
    pub fn same_render(&self, other: &Params) -> bool {
        let mut a = self.clone();
        let b = other;
        a.exposure = b.exposure;
        a.contrast = b.contrast;
        a.saturation = b.saturation;
        a.vignette = b.vignette;
        a.tonemap = b.tonemap;
        a.gamma = b.gamma;
        a.dither = b.dither;
        a == *b
    }
}

pub fn pal(i: usize) -> [[f32; 3]; 4] {
    let p = &PALETTES[i];
    [p.a, p.b, p.c, p.d]
}
