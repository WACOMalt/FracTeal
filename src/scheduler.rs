//! Decides what the GPU renders each frame.
//!
//! * While the camera or parameters change ("interactive"), a deterministic
//!   preview is rendered at a dynamic resolution scale chosen from measured GPU
//!   time, so the frame rate stays near the target.
//! * Once the view is still, the full-resolution image is refined progressively:
//!   each frame renders a horizontal band of rows sized to fit the frame budget,
//!   and every completed sweep adds one jittered sample (AA, depth of field, soft
//!   shadows, ray-traced AO) to the running average. Rendering stops at
//!   `max_samples`, so a converged image costs no GPU time.

use crate::renderer::{ComputeTiming, Dispatch};
use std::time::Duration;
use web_time::Instant;

#[derive(Clone, PartialEq, Debug)]
pub struct Quality {
    pub target_fps: f32,
    pub auto_scale: bool,
    pub min_scale: f32,
    pub max_scale: f32,
    pub fixed_scale: f32,
    pub still_scale: f32,
    pub progressive: bool,
    pub max_samples: u32,
    pub idle_delay_ms: u32,
}

impl Default for Quality {
    fn default() -> Self {
        Quality {
            target_fps: 30.0,
            auto_scale: true,
            min_scale: 0.2,
            max_scale: 0.75,
            fixed_scale: 0.5,
            still_scale: 1.0,
            progressive: true,
            max_samples: 256,
            idle_delay_ms: 200,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FramePlan {
    pub dispatch: Option<Dispatch>,
    pub preview_size: (u32, u32),
    pub still_size: (u32, u32),
    /// `target` uniform: render size + row range.
    pub target: [i32; 4],
    /// `state` uniform: sample, mode, valid accum rows, present-from-accum.
    pub state: [i32; 4],
    pub seed: i32,
    pub interactive: bool,
}

pub struct Scheduler {
    pub scale: f32,
    last_change: Instant,
    pub sample: u32,
    rows_done: u32,
    rows_per_frame: f32,
    px_cost_ms: Option<f32>,
    row_cost_ms: Option<f32>,
    last_frame: Option<Instant>,
    pub interactive: bool,
}

fn scaled(screen: (u32, u32), s: f32) -> (u32, u32) {
    (
        ((screen.0 as f32 * s).round() as u32).clamp(8, screen.0.max(8)),
        ((screen.1 as f32 * s).round() as u32).clamp(8, screen.1.max(8)),
    )
}

impl Default for Scheduler {
    fn default() -> Self {
        Self::new()
    }
}

impl Scheduler {
    pub fn new() -> Self {
        Scheduler {
            scale: 0.4,
            last_change: Instant::now(),
            sample: 0,
            rows_done: 0,
            rows_per_frame: 32.0,
            px_cost_ms: None,
            row_cost_ms: None,
            last_frame: None,
            interactive: true,
        }
    }

    /// Something that affects the image changed: restart refinement.
    pub fn invalidate(&mut self) {
        self.last_change = Instant::now();
        self.sample = 0;
        self.rows_done = 0;
    }

    pub fn target_ms(q: &Quality) -> f32 {
        1000.0 / q.target_fps.max(1.0) * 0.8
    }

    pub fn current_scale(&self, q: &Quality) -> f32 {
        if q.auto_scale {
            self.scale.clamp(q.min_scale, q.max_scale)
        } else {
            q.fixed_scale
        }
    }

    pub fn plan(&mut self, screen: (u32, u32), q: &Quality) -> FramePlan {
        let now = Instant::now();
        let interactive =
            !q.progressive || now.duration_since(self.last_change) < Duration::from_millis(q.idle_delay_ms as u64);
        self.interactive = interactive;
        let preview = scaled(screen, self.current_scale(q));
        let still = scaled(screen, q.still_scale);

        if interactive {
            self.sample = 0;
            self.rows_done = 0;
            return FramePlan {
                dispatch: Some(Dispatch { width: preview.0, row0: 0, row1: preview.1, still: false }),
                preview_size: preview,
                still_size: still,
                target: [preview.0 as i32, preview.1 as i32, 0, preview.1 as i32],
                state: [0, 0, 0, 0],
                seed: 1,
                interactive: true,
            };
        }

        if self.sample < q.max_samples {
            if self.sample == 0 && self.rows_done == 0 && self.row_cost_ms.is_none() {
                // first still frame: estimate from the interactive cost (still
                // frames are pricier: full resolution, more effects)
                if let Some(c) = self.px_cost_ms {
                    self.rows_per_frame = Self::target_ms(q) / (c * still.0 as f32 * 2.0);
                }
            }
            let rows = (self.rows_per_frame.round() as u32).clamp(8, still.1);
            let rows = rows.div_ceil(8) * 8;
            let row0 = self.rows_done;
            let row1 = (row0 + rows).min(still.1);
            let sample = self.sample;
            let valid = if sample == 0 { row1 } else { still.1 };
            self.rows_done = row1;
            if self.rows_done >= still.1 {
                self.rows_done = 0;
                self.sample += 1;
            }
            FramePlan {
                dispatch: Some(Dispatch { width: still.0, row0, row1, still: true }),
                preview_size: preview,
                still_size: still,
                target: [still.0 as i32, still.1 as i32, row0 as i32, row1 as i32],
                state: [sample as i32, 1, valid as i32, 1],
                seed: (sample as i32).wrapping_mul(9781).wrapping_add(17),
                interactive: false,
            }
        } else {
            FramePlan {
                dispatch: None,
                preview_size: preview,
                still_size: still,
                target: [still.0 as i32, still.1 as i32, 0, 0],
                state: [self.sample as i32, 1, still.1 as i32, 1],
                seed: 0,
                interactive: false,
            }
        }
    }

    /// True while there is GPU work left (moving, or refining).
    pub fn busy(&self, q: &Quality) -> bool {
        self.interactive || self.sample < q.max_samples
    }

    pub fn time_until_still(&self, q: &Quality) -> Option<Duration> {
        let d = Duration::from_millis(q.idle_delay_ms as u64);
        let e = self.last_change.elapsed();
        (e < d).then(|| d - e)
    }

    /// Adapts resolution / band height from GPU timestamps.
    pub fn feed_timings(&mut self, timings: &[ComputeTiming], screen: (u32, u32), q: &Quality) {
        let target = Self::target_ms(q);
        for t in timings {
            let rows = t.dispatch.row1.saturating_sub(t.dispatch.row0).max(1) as f32;
            if t.dispatch.still {
                let c = t.gpu_ms / rows;
                self.row_cost_ms = Some(match self.row_cost_ms {
                    Some(o) => o * 0.6 + c * 0.4,
                    None => c,
                });
                let want = target / self.row_cost_ms.unwrap().max(1e-6);
                self.rows_per_frame = (self.rows_per_frame * 0.5 + want * 0.5).clamp(8.0, 8192.0);
            } else {
                let px = t.dispatch.width as f32 * rows;
                let c = t.gpu_ms / px.max(1.0);
                self.px_cost_ms = Some(match self.px_cost_ms {
                    Some(o) => o * 0.6 + c * 0.4,
                    None => c,
                });
                let want_px = target / self.px_cost_ms.unwrap().max(1e-12);
                let want = (want_px / (screen.0 as f32 * screen.1 as f32).max(1.0)).sqrt();
                let want = want.clamp(q.min_scale, q.max_scale);
                // ignore small changes to avoid resolution flicker
                if (want - self.scale).abs() / self.scale > 0.04 {
                    self.scale += (want - self.scale) * 0.35;
                }
            }
        }
    }

    /// Fallback when timestamp queries are unavailable: adapt from frame time.
    pub fn feed_frame_time(&mut self, q: &Quality) {
        let now = Instant::now();
        if let Some(last) = self.last_frame.replace(now) {
            let dt = now.duration_since(last).as_secs_f32() * 1000.0;
            let target = 1000.0 / q.target_fps.max(1.0);
            let k = (target / dt.max(0.1)).clamp(0.85, 1.05);
            if self.interactive {
                self.scale = (self.scale * k.sqrt()).clamp(q.min_scale, q.max_scale);
            } else {
                self.rows_per_frame = (self.rows_per_frame * k).clamp(8.0, 8192.0);
            }
        }
    }

    pub fn reset_frame_clock(&mut self) {
        self.last_frame = None;
    }
}
