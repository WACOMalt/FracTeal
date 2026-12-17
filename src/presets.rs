//! Built-in scenes.

use crate::camera::Camera;
use crate::params::{pal, Formula, Params};
use glam::Vec3;

pub struct Preset {
    pub name: &'static str,
    pub params: Params,
    pub camera: Camera,
}

fn cam(pos: [f32; 3], target: [f32; 3]) -> Camera {
    Camera::look_at(Vec3::from(pos).as_dvec3(), Vec3::from(target).as_dvec3())
}

/// Default camera for a formula (used when switching formula).
pub fn default_camera(f: Formula) -> Camera {
    match f {
        Formula::Mandelbulb => cam([1.55, -1.75, 0.95], [0.0, 0.0, -0.05]),
        Formula::Mandelbox => cam([3.6, -5.2, 3.0], [0.0, 0.0, 0.0]),
        Formula::Menger => cam([2.1, -2.6, 1.6], [0.0, 0.0, 0.0]),
        Formula::Sierpinski => cam([1.3, -1.4, 0.8], [0.0, 0.0, 0.1]),
        Formula::QuatJulia => cam([0.6, -2.4, 0.9], [0.0, 0.0, 0.0]),
        Formula::Hybrid => cam([2.8, -3.4, 2.0], [0.0, 0.0, 0.0]),
        Formula::Kleinian => cam([0.05, -0.55, 0.12], [0.6, 0.6, 0.0]),
    }
}

/// The FracTeal look: a teal Mandelbulb in a deep-teal night sky.
pub fn signature() -> Params {
    let mut p = Params::for_formula(Formula::Mandelbulb);
    p.palette = pal(0);
    p.palette_mix = 0.9;
    p.color_speed = 1.4;
    p.color_offset = 0.1;
    p.base_color = [0.75, 0.95, 0.92];
    p.sky_top = [0.0, 0.015, 0.02];
    p.sky_horizon = [0.015, 0.09, 0.10];
    p.ambient_color = [0.35, 0.8, 0.8];
    p.ambient_intensity = 0.45;
    p.sun_color = [1.0, 0.93, 0.82];
    p.sun_intensity = 2.8;
    p.sun_azimuth = 30.0;
    p.sun_elevation = 40.0;
    p.sun_disk_intensity = 0.0;
    p.glow_color = [0.08, 0.72, 0.65];
    p.glow_intensity = 0.9;
    p.specular = 0.8;
    p.shininess = 48.0;
    p.emit_color = [0.18, 0.9, 0.8];
    p.emit_intensity = 0.6;
    p.emit_falloff = 5.0;
    p
}

pub fn presets() -> Vec<Preset> {
    let mut v = Vec::new();

    v.push(Preset { name: "FracTeal", camera: default_camera(Formula::Mandelbulb), params: signature() });

    let p = Params::for_formula(Formula::Mandelbulb);
    v.push(Preset { name: "Mandelbulb", camera: default_camera(Formula::Mandelbulb), params: p });

    let mut p = Params::for_formula(Formula::Mandelbulb);
    p.iterations = 14;
    p.palette = pal(4);
    p.color_speed = 1.3;
    p.ao_radius = 0.05;
    p.fog_density = 0.12;
    p.fog_color = [0.85, 0.7, 0.6];
    p.sun_azimuth = 120.0;
    p.sun_elevation = 35.0;
    p.dof_blur = 0.005;
    p.focus_dist = 0.6;
    v.push(Preset { name: "Bulb canyon", camera: cam([0.0, -0.95, 0.95], [0.0, -0.45, 0.55]), params: p });

    let mut p = Params::for_formula(Formula::Mandelbulb);
    p.julia = true;
    p.julia_c = [0.45, 0.5, -0.35];
    p.power = 6.0;
    p.palette = pal(7);
    p.color_speed = 0.9;
    p.glow_intensity = 0.8;
    p.sky_top = [0.02, 0.02, 0.05];
    p.sky_horizon = [0.12, 0.08, 0.16];
    p.ambient_intensity = 0.3;
    p.emit_intensity = 1.5;
    p.emit_color = [1.0, 0.35, 0.8];
    p.emit_falloff = 6.0;
    v.push(Preset { name: "Julia bulb (night)", camera: cam([1.4, -1.9, 0.9], [0.0, 0.0, 0.0]), params: p });

    let p = Params::for_formula(Formula::Mandelbox);
    v.push(Preset { name: "Mandelbox", camera: default_camera(Formula::Mandelbox), params: p });

    let mut p = Params::for_formula(Formula::Mandelbox);
    p.box_scale = 2.0;
    p.iterations = 16;
    p.fog_density = 0.06;
    p.fog_color = [0.2, 0.25, 0.35];
    p.palette = pal(3);
    p.color_speed = 0.15;
    p.headlight = 0.35;
    p.sun_elevation = 70.0;
    p.ao_radius = 0.1;
    v.push(Preset { name: "Box city (scale 2)", camera: cam([0.0, -5.5, 1.0], [0.0, 0.0, 0.5]), params: p });

    let mut p = Params::for_formula(Formula::Mandelbox);
    p.box_scale = 2.5;
    p.color_mode = 1;
    p.palette = pal(3);
    p.fog_density = 0.02;
    v.push(Preset { name: "Box cathedral (scale 2.5)", camera: cam([3.6, -5.2, 3.0], [0.0, 0.0, 0.0]), params: p });

    let p = Params::for_formula(Formula::Menger);
    v.push(Preset { name: "Menger sponge", camera: default_camera(Formula::Menger), params: p });

    let mut p = Params::for_formula(Formula::Menger);
    p.ifs_rot = [12.0, 0.0, 8.0];
    p.ifs_scale = 2.9;
    p.ifs_offset = [1.0, 0.9, 1.0];
    p.palette = pal(6);
    p.color_mode = 0;
    p.color_speed = 0.3;
    p.reflectivity = 0.25;
    p.bounces = 1;
    v.push(Preset { name: "Twisted temple", camera: cam([1.9, -2.3, 1.2], [0.0, 0.0, 0.0]), params: p });

    let mut p = Params::for_formula(Formula::Sierpinski);
    p.ifs_rot = [0.0, 0.0, 18.0];
    v.push(Preset { name: "Sierpinski KIFS", camera: default_camera(Formula::Sierpinski), params: p });

    let mut p = Params::for_formula(Formula::QuatJulia);
    p.quat_c = [-0.08, 0.0, -0.83, -0.035];
    p.reflectivity = 0.3;
    p.bounces = 1;
    p.specular = 1.0;
    p.shininess = 64.0;
    v.push(Preset { name: "Quaternion Julia", camera: default_camera(Formula::QuatJulia), params: p });

    let p = Params::for_formula(Formula::Hybrid);
    v.push(Preset { name: "Box-bulb hybrid", camera: default_camera(Formula::Hybrid), params: p });

    let p = Params::for_formula(Formula::Kleinian);
    v.push(Preset { name: "Kleinian halls", camera: default_camera(Formula::Kleinian), params: p });

    v
}
