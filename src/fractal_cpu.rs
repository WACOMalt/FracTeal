//! CPU port of the distance estimators in shaders/fractal.comp.
//!
//! Used for things that need the fractal on the CPU: camera speed proportional
//! to the distance to the surface, collision avoidance and tap-to-focus.

use crate::params::{Formula, Params};
use glam::{DMat3, DVec3, DVec4};

pub struct CpuFractal {
    p: Params,
    rot: DMat3,
}

impl CpuFractal {
    pub fn new(p: &Params) -> Self {
        CpuFractal { p: p.clone(), rot: p.rotation().as_dmat3() }
    }

    pub fn de(&self, pos: DVec3) -> f64 {
        let d = match self.p.formula {
            Formula::Mandelbulb => self.bulb(pos),
            Formula::Mandelbox => self.mandelbox(pos),
            Formula::Menger => self.menger(pos),
            Formula::Sierpinski => self.sierpinski(pos),
            Formula::QuatJulia => self.quat(pos),
            Formula::Hybrid => self.hybrid(pos),
            Formula::Kleinian => self.kleinian(pos),
        };
        if d.is_finite() {
            d
        } else {
            0.0
        }
    }

    fn julia_on(&self) -> bool {
        self.p.julia && self.p.formula.supports_julia()
    }

    fn bulb_step(&self, z: &mut DVec3, dr: &mut f64, r: f64, c: DVec3) {
        let power = self.p.power as f64;
        let theta = (z.z / r).clamp(-1.0, 1.0).acos();
        let phi = z.y.atan2(z.x);
        let rp1 = r.powf(power - 1.0);
        *dr = rp1 * power * *dr + if self.julia_on() { 0.0 } else { 1.0 };
        let zr = rp1 * r;
        let theta = theta * power + (self.p.phase[0] as f64).to_radians();
        let phi = phi * power + (self.p.phase[1] as f64).to_radians();
        let st = theta.sin();
        *z = zr * DVec3::new(st * phi.cos(), st * phi.sin(), theta.cos()) + c;
    }

    fn box_step(&self, z: &mut DVec3, dr: &mut f64, c: DVec3) {
        let p = &self.p;
        let fold = p.fold_limit as f64;
        let min_r2 = (p.min_radius as f64) * (p.min_radius as f64);
        let fix_r2 = (p.fixed_radius as f64) * (p.fixed_radius as f64);
        *z = z.clamp(DVec3::splat(-fold), DVec3::splat(fold)) * 2.0 - *z;
        let r2 = z.length_squared();
        if r2 < min_r2 {
            let t = fix_r2 / min_r2;
            *z *= t;
            *dr *= t;
        } else if r2 < fix_r2 {
            let t = fix_r2 / r2;
            *z *= t;
            *dr *= t;
        }
        *z = self.rot * *z;
        *z = *z * (p.box_scale as f64) + c;
        *dr = *dr * (p.box_scale as f64).abs() + if self.julia_on() { 0.0 } else { 1.0 };
    }

    fn c_for(&self, pos: DVec3) -> DVec3 {
        if self.julia_on() {
            glam::Vec3::from(self.p.julia_c).as_dvec3()
        } else {
            pos
        }
    }

    fn bulb(&self, pos: DVec3) -> f64 {
        let c = self.c_for(pos);
        let mut z = pos;
        let mut dr = 1.0;
        for _ in 0..self.p.iterations {
            let r = z.length().max(1e-12);
            if r > (self.p.bailout as f64) {
                break;
            }
            self.bulb_step(&mut z, &mut dr, r, c);
        }
        let r = z.length();
        0.5 * r.max(1e-12).ln() * r / dr
    }

    fn mandelbox(&self, pos: DVec3) -> f64 {
        let c = self.c_for(pos);
        let mut z = pos;
        let mut dr = 1.0;
        let bail2 = (self.p.bailout as f64) * (self.p.bailout as f64);
        for _ in 0..self.p.iterations {
            self.box_step(&mut z, &mut dr, c);
            if z.length_squared() > bail2 {
                break;
            }
        }
        z.length() / dr.abs()
    }

    fn menger(&self, pos: DVec3) -> f64 {
        let scale = self.p.ifs_scale as f64;
        let off = glam::Vec3::from(self.p.ifs_offset).as_dvec3();
        let mut z = pos;
        let mut s = 1.0;
        for _ in 0..self.p.iterations {
            z = z.abs();
            if z.x < z.y {
                std::mem::swap(&mut z.x, &mut z.y);
            }
            if z.x < z.z {
                std::mem::swap(&mut z.x, &mut z.z);
            }
            if z.y < z.z {
                std::mem::swap(&mut z.y, &mut z.z);
            }
            z = self.rot * z;
            z = scale * z - off * (scale - 1.0);
            if z.z < -0.5 * off.z * (scale - 1.0) {
                z.z += off.z * (scale - 1.0);
            }
            s *= scale;
        }
        let d = z.abs() - DVec3::ONE;
        let b = d.max(DVec3::ZERO).length() + d.x.max(d.y.max(d.z)).min(0.0);
        b / s
    }

    fn sierpinski(&self, pos: DVec3) -> f64 {
        let scale = self.p.ifs_scale as f64;
        let off = glam::Vec3::from(self.p.ifs_offset).as_dvec3();
        let mut z = pos;
        let mut s = 1.0;
        for _ in 0..self.p.iterations {
            if z.x + z.y < 0.0 {
                let (x, y) = (-z.y, -z.x);
                z.x = x;
                z.y = y;
            }
            if z.x + z.z < 0.0 {
                let (x, zz) = (-z.z, -z.x);
                z.x = x;
                z.z = zz;
            }
            if z.y + z.z < 0.0 {
                let (zz, y) = (-z.y, -z.z);
                z.z = zz;
                z.y = y;
            }
            z = self.rot * z;
            z = z * scale - off * (scale - 1.0);
            s *= scale;
        }
        let t = (-z.x - z.y - z.z).max(z.x + z.y - z.z).max((-z.x + z.y + z.z).max(z.x - z.y + z.z));
        (t - off.x) * 0.57735 / s
    }

    fn quat(&self, pos: DVec3) -> f64 {
        let mut z = DVec4::new(pos.x, pos.y, pos.z, self.p.quat_slice as f64);
        let c = glam::Vec4::from(self.p.quat_c).as_dvec4();
        let mut md2 = 1.0;
        let mut mz2 = z.length_squared();
        let bail2 = ((self.p.bailout as f64) * (self.p.bailout as f64)).max(4.0);
        for _ in 0..self.p.iterations {
            md2 *= 4.0 * mz2;
            let v = DVec3::new(z.y, z.z, z.w);
            let x = z.x * z.x - v.length_squared();
            let v2 = 2.0 * z.x * v;
            z = DVec4::new(x, v2.x, v2.y, v2.z) + c;
            mz2 = z.length_squared();
            if mz2 > bail2 {
                break;
            }
        }
        0.25 * (mz2 / md2).sqrt() * mz2.max(1e-12).ln()
    }

    fn hybrid(&self, pos: DVec3) -> f64 {
        let c = self.c_for(pos);
        let mut z = pos;
        let mut dr: f64 = 1.0;
        let period = self.p.hybrid_period.max(1) + 1;
        for i in 0..self.p.iterations {
            let r = z.length().max(1e-12);
            if r > (self.p.bailout as f64) {
                break;
            }
            if i % period == 0 {
                self.box_step(&mut z, &mut dr, c);
            } else {
                self.bulb_step(&mut z, &mut dr, r, c);
            }
        }
        let r = z.length();
        0.5 * r.max(1e-12).ln() * r / dr.abs()
    }

    fn kleinian(&self, pos: DVec3) -> f64 {
        let cs = glam::Vec3::from(self.p.ifs_offset).as_dvec3();
        let size = self.p.ifs_scale as f64;
        let mut p = pos;
        let mut k = 1.0;
        for _ in 0..self.p.iterations {
            p = 2.0 * p.clamp(-cs, cs) - p;
            let r2 = p.length_squared();
            let f = (size / r2).max(1.0);
            p *= f;
            k *= f;
            p = self.rot * p;
        }
        let rxy = DVec3::new(p.x, p.y, 0.0).length();
        (rxy - (self.p.kleinian_thickness as f64)).max((rxy * p.z).abs() / p.length().max(1e-12)) / k
    }

    /// Marches a ray and returns the hit distance.
    pub fn raycast(&self, ro: DVec3, rd: DVec3, pixel_angle: f64) -> Option<f64> {
        let mut t = 0.0;
        let max_t = self.p.max_dist as f64;
        let steps = self.p.max_steps.max(64) * 2;
        for _ in 0..steps {
            let d = self.de(ro + rd * t);
            if d < (t * pixel_angle).max(crate::deep::magnitude(ro) * crate::deep::LIMIT) {
                return Some(t);
            }
            t += d * (self.p.step_factor as f64);
            if t > max_t {
                break;
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DVec3 as Vec3;

    #[test]
    fn distances_are_sane() {
        for f in Formula::ALL.into_iter().filter(|f| *f != Formula::Kleinian) {
            let p = Params::for_formula(f);
            let cf = CpuFractal::new(&p);
            let far = cf.de(Vec3::new(0.0, -30.0, 0.0));
            assert!(far > 1.0, "{f:?}: far DE {far}");
        }
        // The Mandelbulb surface crosses the +x axis somewhere in (0.5, 1.5)
        let cf = CpuFractal::new(&Params::default());
        let t = cf.raycast(Vec3::new(3.0, 0.0, 0.0), Vec3::new(-1.0, 0.0, 0.0), 1e-4).unwrap();
        assert!(t > 1.5 && t < 2.5, "bulb hit at {t}");
    }
}
