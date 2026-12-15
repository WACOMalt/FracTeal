//! Camera and touch / mouse gesture recognition.
//!
//! World is Z-up (like Mandelbulber). Camera local axes: +X right, +Y forward, +Z up.

use glam::{Quat, Vec2, Vec3};
use std::collections::HashMap;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Camera {
    pub pos: Vec3,
    pub rot: Quat,
}

impl Camera {
    pub fn look_at(pos: Vec3, target: Vec3) -> Camera {
        let mut c = Camera { pos, rot: Quat::IDENTITY };
        c.face(target);
        c
    }

    pub fn face(&mut self, target: Vec3) {
        let f = (target - self.pos).try_normalize().unwrap_or(Vec3::Y);
        let r = f.cross(Vec3::Z).try_normalize().unwrap_or(Vec3::X);
        let u = r.cross(f);
        self.rot = Quat::from_mat3(&glam::Mat3::from_cols(r, f, u)).normalize();
    }

    pub fn right(&self) -> Vec3 {
        self.rot * Vec3::X
    }
    pub fn forward(&self) -> Vec3 {
        self.rot * Vec3::Y
    }
    pub fn up(&self) -> Vec3 {
        self.rot * Vec3::Z
    }

    /// Yaw around world Z (horizon lock) or the local up axis.
    pub fn yaw(&mut self, a: f32, horizon_lock: bool) {
        let axis = if horizon_lock { Vec3::Z } else { self.up() };
        self.rot = (Quat::from_axis_angle(axis, a) * self.rot).normalize();
    }

    pub fn pitch(&mut self, a: f32, horizon_lock: bool) {
        let new = (Quat::from_axis_angle(self.right(), a) * self.rot).normalize();
        if horizon_lock {
            // don't flip over the poles
            let f = new * Vec3::Y;
            if f.z.abs() > 0.995 || (new * Vec3::Z).z < 0.0 {
                return;
            }
        }
        self.rot = new;
    }

    pub fn roll(&mut self, a: f32) {
        self.rot = (Quat::from_axis_angle(self.forward(), a) * self.rot).normalize();
    }

    /// Removes roll so the horizon is level.
    pub fn level(&mut self) {
        let t = self.pos + self.forward();
        self.face(t);
    }

    /// Rotates the camera around `pivot`.
    pub fn orbit(&mut self, pivot: Vec3, yaw: f32, pitch: f32) {
        let q_yaw = Quat::from_axis_angle(Vec3::Z, yaw);
        let new_rot = (Quat::from_axis_angle(q_yaw * self.right(), pitch) * q_yaw * self.rot).normalize();
        let f = new_rot * Vec3::Y;
        let q = if f.z.abs() > 0.995 { q_yaw } else { new_rot * self.rot.inverse() };
        self.pos = pivot + q * (self.pos - pivot);
        self.rot = (q * self.rot).normalize();
    }

    /// World-space ray direction through a pixel (px in [0,w)x[0,h)).
    pub fn ray(&self, px: Vec2, size: Vec2, fov_deg: f32) -> Vec3 {
        let tan_half = (fov_deg.to_radians() * 0.5).tan();
        let ndc = px / size * 2.0 - 1.0;
        let aspect = size.x / size.y;
        (self.forward() + self.right() * (ndc.x * tan_half * aspect) - self.up() * (ndc.y * tan_half)).normalize()
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CamMode {
    Fly,
    Orbit,
}

/// Gesture deltas accumulated between frames, in screen pixels.
#[derive(Default, Debug)]
pub struct Gestures {
    pub look: Vec2,
    pub pan: Vec2,
    /// ln of pinch ratio (>0 = fingers spreading = move in).
    pub zoom: f32,
    pub roll: f32,
    pub double_taps: Vec<Vec2>,
}

impl Gestures {
    pub fn is_empty(&self) -> bool {
        self.look == Vec2::ZERO && self.pan == Vec2::ZERO && self.zoom == 0.0 && self.roll == 0.0
    }
}

struct Touch {
    pos: Vec2,
    start: Vec2,
    start_time: Instant,
    ignored: bool,
}

#[derive(Default)]
pub struct TouchTracker {
    touches: HashMap<u64, Touch>,
    last_tap: Option<(Instant, Vec2)>,
    pub gestures: Gestures,
}

impl TouchTracker {
    pub fn active(&self) -> bool {
        self.touches.values().any(|t| !t.ignored)
    }

    pub fn start(&mut self, id: u64, pos: Vec2, over_ui: bool) {
        // A second finger joining a gesture is never treated as a UI touch.
        let ignored = over_ui && !self.active();
        self.touches.insert(id, Touch { pos, start: pos, start_time: Instant::now(), ignored });
    }

    pub fn moved(&mut self, id: u64, pos: Vec2) {
        let Some(t) = self.touches.get(&id) else { return };
        if t.ignored {
            if let Some(t) = self.touches.get_mut(&id) {
                t.pos = pos;
            }
            return;
        }
        let old = t.pos;
        let active: Vec<(u64, Vec2)> =
            self.touches.iter().filter(|(_, t)| !t.ignored).map(|(k, t)| (*k, t.pos)).collect();
        match active.len() {
            1 => self.gestures.look += pos - old,
            2 => {
                let other = active.iter().find(|(k, _)| *k != id).map(|(_, p)| *p).unwrap();
                let c_old = (old + other) * 0.5;
                let c_new = (pos + other) * 0.5;
                self.gestures.pan += c_new - c_old;
                let d_old = (old - other).length().max(1.0);
                let d_new = (pos - other).length().max(1.0);
                self.gestures.zoom += (d_new / d_old).ln();
                let a_old = (old - other).to_angle();
                let a_new = (pos - other).to_angle();
                let mut da = a_new - a_old;
                if da > std::f32::consts::PI {
                    da -= std::f32::consts::TAU;
                }
                if da < -std::f32::consts::PI {
                    da += std::f32::consts::TAU;
                }
                self.gestures.roll += da;
            }
            _ => {}
        }
        if let Some(t) = self.touches.get_mut(&id) {
            t.pos = pos;
        }
    }

    pub fn end(&mut self, id: u64) {
        let Some(t) = self.touches.remove(&id) else { return };
        if t.ignored || !self.touches.is_empty() {
            return;
        }
        let now = Instant::now();
        let is_tap = now - t.start_time < Duration::from_millis(300) && (t.pos - t.start).length() < 24.0;
        if !is_tap {
            return;
        }
        if let Some((when, p)) = self.last_tap {
            if now - when < Duration::from_millis(400) && (p - t.pos).length() < 60.0 {
                self.gestures.double_taps.push(t.pos);
                self.last_tap = None;
                return;
            }
        }
        self.last_tap = Some((now, t.pos));
    }

    pub fn cancel_all(&mut self) {
        self.touches.clear();
    }

    pub fn take(&mut self) -> Gestures {
        std::mem::take(&mut self.gestures)
    }
}
