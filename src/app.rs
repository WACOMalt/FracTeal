//! eframe application: input, UI and the frame loop. The fractal is drawn by
//! an egui-wgpu paint callback underneath the UI.

use crate::camera::{CamMode, Camera};
use crate::fractal_cpu::CpuFractal;
use crate::params::{GpuGlobals, Params};
use crate::renderer::{FrameRequest, Readback, Renderer};
use crate::scheduler::{FramePlan, Scheduler};
use crate::ui::{self, Model};
use eframe::egui_wgpu;
use egui::{Event, Key, PointerButton, TouchPhase};
use glam::{Vec2, Vec3};
use std::collections::HashSet;
#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;
use web_time::Instant;

pub type Error = Box<dyn std::error::Error + Send + Sync>;

/// Fills the per-frame uniform block.
pub fn build_globals(m: &Model, plan: &FramePlan, screen: (u32, u32)) -> GpuGlobals {
    let mut g = GpuGlobals::default();
    let p = &m.params;
    p.fill_gpu(&mut g);
    g.iparams[0] += m.depth.extra_iterations;
    crate::deep::fill_gpu(p, m.camera.pos, m.depth.deep, &mut g);
    let cam = &m.camera;
    let tan_half = (p.fov_deg.to_radians() * 0.5).tan();
    let aspect = screen.0 as f32 / screen.1.max(1) as f32;
    g.cam_pos = cam.pos.as_vec3().extend(tan_half).to_array();
    g.cam_right = cam.right().extend(aspect).to_array();
    g.cam_up = cam.up().extend(p.dof_blur * p.focus_dist).to_array();
    g.cam_fwd = cam.forward().extend(p.focus_dist).to_array();
    g.screen = [screen.0 as i32, screen.1 as i32, 0, 0];
    g.target = plan.target;
    g.sizes = [
        plan.preview_size.0 as i32,
        plan.preview_size.1 as i32,
        plan.still_size.0 as i32,
        plan.still_size.1 as i32,
    ];
    g.state = plan.state;
    g.iparams2[3] = plan.seed;
    let render_h = plan.target[1].max(1) as f32;
    g.fr0[2] = 2.0 * tan_half / render_h / p.detail.max(0.01);
    g
}

/// The 64 px app icon (window managers that show one).
#[cfg(not(target_arch = "wasm32"))]
pub fn icon_rgba() -> Option<(Vec<u8>, u32, u32)> {
    let mut dec = png::Decoder::new(std::io::Cursor::new(&include_bytes!("../assets/fracteal-64.png")[..]));
    dec.set_transformations(png::Transformations::EXPAND | png::Transformations::ALPHA);
    let mut reader = dec.read_info().ok()?;
    let mut buf = vec![0; reader.output_buffer_size()?];
    let info = reader.next_frame(&mut buf).ok()?;
    buf.truncate(info.buffer_size());
    Some((buf, info.width, info.height))
}

pub fn encode_png(w: u32, h: u32, rgba: &[u8]) -> Result<Vec<u8>, Error> {
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, w, h);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header()?;
        writer.write_image_data(rgba)?;
    }
    Ok(out)
}

#[cfg(not(target_arch = "wasm32"))]
pub fn save_png(path: &std::path::Path, w: u32, h: u32, rgba: &[u8]) -> Result<(), Error> {
    std::fs::write(path, encode_png(w, h, rgba)?)?;
    Ok(())
}

/// The paint callback: records the fractal pass in `prepare`, then draws the
/// tone-mapped image into egui's render pass.
struct FractalCallback {
    req: FrameRequest,
}

impl egui_wgpu::CallbackTrait for FractalCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen: &egui_wgpu::ScreenDescriptor,
        encoder: &mut wgpu::CommandEncoder,
        resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        if let Some(r) = resources.get_mut::<Renderer>() {
            r.prepare(device, queue, encoder, &self.req);
        }
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        pass: &mut wgpu::RenderPass<'static>,
        resources: &egui_wgpu::CallbackResources,
    ) {
        if let Some(r) = resources.get::<Renderer>() {
            r.paint(pass);
        }
    }
}

/// Where photos go: a folder (desktop, Android) or a browser download.
pub enum PhotoSink {
    #[cfg(not(target_arch = "wasm32"))]
    Dir(PathBuf),
    #[cfg(target_arch = "wasm32")]
    Download,
}

pub struct App {
    model: Model,
    scheduler: Scheduler,
    touches: crate::camera::TouchTracker,
    keys: HashSet<Key>,
    shift: bool,
    /// Mouse position in pixels.
    mouse_pos: Vec2,
    mouse_drag: Option<(PointerButton, bool)>,
    /// Double-click detection for the left mouse button (focus, like double tap).
    mouse_taps: crate::camera::TapDetector,

    last_render: Option<(Params, Camera, (bool, i32))>,
    last_globals: GpuGlobals,
    last_frame: Instant,
    fps_ema: f32,
    /// Frames until the cutout insets are read again (0 = now).
    insets_in: u32,
    gpu_ms_ema: f32,
    screen: (u32, u32),
    photos: PhotoSink,
    pending_photo: Option<Readback>,
    /// Double-float self-test, until its result is in.
    df64_test: Option<crate::renderer::Df64Test>,
}

impl App {
    pub fn new(cc: &eframe::CreationContext<'_>, photos: PhotoSink, scenes: Option<crate::scenes::Store>) -> App {
        ui::setup_style(&cc.egui_ctx);
        cc.egui_ctx.options_mut(|o| o.zoom_with_keyboard = false);
        let mut model = Model::default();
        let mut df64_test = None;
        if let Some(rs) = &cc.wgpu_render_state {
            df64_test = Some(crate::renderer::Df64Test::start(&rs.device, &rs.queue));
            let r = Renderer::new(&rs.adapter, &rs.device, &rs.queue, rs.target_format);
            let api = match r.backend {
                wgpu::Backend::BrowserWebGpu => "WebGPU".to_string(),
                wgpu::Backend::Gl if cfg!(target_arch = "wasm32") => "WebGL2".to_string(),
                b => format!("{b:?}"),
            };
            model.stats.device =
                if r.adapter_name.is_empty() { api } else { format!("{} ({api})", r.adapter_name) };
            model.stats.timestamps = r.timestamps_supported();
            rs.renderer.write().callback_resources.insert(r);
        } else {
            log::error!("eframe started without wgpu");
        }
        if let Some(s) = scenes {
            model.set_scene_store(s);
        }
        App {
            model,
            scheduler: Scheduler::new(),
            touches: Default::default(),
            keys: HashSet::new(),
            shift: false,
            mouse_pos: Vec2::ZERO,
            mouse_drag: None,
            mouse_taps: Default::default(),
            last_render: None,
            last_globals: GpuGlobals::default(),
            last_frame: Instant::now(),
            fps_ema: 0.0,
            insets_in: 0,
            gpu_ms_ema: 0.0,
            screen: (1, 1),
            photos,
            pending_photo: None,
            df64_test,
        }
    }

    /// True when `pos` (points) is over a UI window rather than the fractal.
    fn over_ui(ctx: &egui::Context, pos: egui::Pos2) -> bool {
        ctx.layer_id_at(pos).map(|l| l.order != egui::Order::Background).unwrap_or(false)
    }

    /// Re-reads the camera-cutout insets now and then (they change with rotation).
    fn update_safe_insets(&mut self, _ctx: &egui::Context) {
        if self.insets_in > 0 {
            self.insets_in -= 1;
            return;
        }
        self.insets_in = 30;
        #[cfg(target_os = "android")]
        if let Some(px) = crate::android_insets::cutout_insets() {
            let ppp = _ctx.pixels_per_point();
            let pt = px.map(|v| v / ppp);
            if pt != self.model.safe {
                log::info!("cutout insets (px) l{} t{} r{} b{}", px[0], px[1], px[2], px[3]);
                self.model.safe = pt;
            }
        }
    }

    /// Turns egui's input events into camera gestures.
    fn handle_input(&mut self, ctx: &egui::Context) {
        let (events, ppp, mods) = ctx.input(|i| (i.events.clone(), i.pixels_per_point, i.modifiers));
        self.shift = mods.shift;
        let wants_kb = ctx.egui_wants_keyboard_input();
        // egui-winit also turns the first finger into pointer events; while
        // fingers are down (or touch events came this frame) those are ignored.
        let touch_frame = self.touches.active() || events.iter().any(|e| matches!(e, Event::Touch { .. }));
        for e in events {
            match e {
                Event::Touch { id, phase, pos, .. } => {
                    let px = Vec2::new(pos.x, pos.y) * ppp;
                    match phase {
                        TouchPhase::Start => {
                            let over = Self::over_ui(ctx, pos);
                            self.touches.start(id.0, px, over);
                        }
                        TouchPhase::Move => self.touches.moved(id.0, px),
                        TouchPhase::End | TouchPhase::Cancel => self.touches.end(id.0),
                    }
                }
                Event::PointerMoved(pos) if !touch_frame => {
                    let px = Vec2::new(pos.x, pos.y) * ppp;
                    let d = px - self.mouse_pos;
                    self.mouse_pos = px;
                    if let Some((b, true)) = self.mouse_drag {
                        match b {
                            PointerButton::Primary => self.touches.gestures.look += d,
                            _ => self.touches.gestures.pan += d,
                        }
                    }
                }
                Event::PointerButton { pos, button, pressed, .. } if !touch_frame => {
                    self.mouse_pos = Vec2::new(pos.x, pos.y) * ppp;
                    if pressed {
                        let ours = !Self::over_ui(ctx, pos);
                        self.mouse_drag = Some((button, ours));
                        if button == PointerButton::Primary {
                            if ours {
                                self.mouse_taps.press(self.mouse_pos);
                            } else {
                                self.mouse_taps.cancel();
                            }
                        }
                    } else {
                        if button == PointerButton::Primary && self.mouse_taps.release(self.mouse_pos) {
                            self.touches.gestures.double_taps.push(self.mouse_pos);
                        }
                        self.mouse_drag = None;
                    }
                }
                Event::PointerGone if !touch_frame => self.mouse_drag = None,
                Event::MouseWheel { unit, delta, .. } => {
                    let pos = egui::pos2(self.mouse_pos.x / ppp, self.mouse_pos.y / ppp);
                    if !Self::over_ui(ctx, pos) {
                        let lines = match unit {
                            egui::MouseWheelUnit::Line => delta.y,
                            egui::MouseWheelUnit::Page => delta.y * 10.0,
                            egui::MouseWheelUnit::Point => delta.y * ppp / 40.0,
                        };
                        self.touches.gestures.zoom += lines * 0.15;
                    }
                }
                Event::Key { key, pressed, repeat, .. } => {
                    if pressed && !wants_kb {
                        if key == Key::Escape && !cfg!(target_arch = "wasm32") {
                            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                        }
                        if key == Key::P && !repeat {
                            self.model.req_screenshot = true;
                        }
                        self.keys.insert(key);
                    } else {
                        self.keys.remove(&key);
                    }
                }
                Event::WindowFocused(false) => {
                    self.keys.clear();
                    self.touches.cancel_all();
                    self.mouse_drag = None;
                }
                _ => {}
            }
        }
    }

    /// Applies touch / mouse / keyboard input to the camera.
    fn apply_controls(&mut self, dt: f32) {
        let screen = self.screen;
        let g = self.touches.take();
        let m = &mut self.model;
        let cf = CpuFractal::new(&m.params);
        let de = cf.de(m.camera.pos).abs().max(1e-300);
        m.stats.cam_de = de;
        let de = de as f32;
        let h = screen.1 as f32;
        let ang = m.params.fov_deg.to_radians() / h * m.look_sensitivity;
        let speed = m.move_speed;
        let lock = m.horizon_lock;

        if g.look != Vec2::ZERO {
            match m.cam_mode {
                CamMode::Fly => {
                    m.camera.yaw(g.look.x * ang, lock);
                    m.camera.pitch(g.look.y * ang, lock);
                }
                CamMode::Orbit => m.camera.orbit(glam::DVec3::ZERO, -g.look.x * ang * 2.5, -g.look.y * ang * 2.5),
            }
        }
        let mut step = Vec3::ZERO;
        if g.pan != Vec2::ZERO {
            step += (m.camera.right() * -g.pan.x + m.camera.up() * g.pan.y) * (de * 2.0 / h * speed);
        }
        if g.zoom != 0.0 {
            step += m.camera.forward() * (g.zoom * de * 1.5 * speed);
        }
        if g.roll != 0.0 && !lock {
            m.camera.roll(-g.roll);
        }

        // continuous movement: on-screen buttons and keyboard
        let mut dir = Vec3::ZERO;
        let mut fwd = m.hold_move;
        let k = |c: Key| self.keys.contains(&c);
        if k(Key::W) {
            fwd += 1.0;
        }
        if k(Key::S) {
            fwd -= 1.0;
        }
        dir += m.camera.forward() * fwd;
        if k(Key::D) {
            dir += m.camera.right();
        }
        if k(Key::A) {
            dir -= m.camera.right();
        }
        if k(Key::R) || k(Key::Space) {
            dir += m.camera.up();
        }
        if k(Key::F) || k(Key::C) {
            dir -= m.camera.up();
        }
        let boost = if self.shift { 4.0 } else { 1.0 };
        if dir != Vec3::ZERO {
            step += dir.normalize() * (de * speed * boost * dt * 1.5);
        }
        let key_ang = dt * 1.2 * m.look_sensitivity;
        if k(Key::ArrowLeft) {
            m.camera.yaw(key_ang, lock);
        }
        if k(Key::ArrowRight) {
            m.camera.yaw(-key_ang, lock);
        }
        if k(Key::ArrowUp) {
            m.camera.pitch(key_ang, lock);
        }
        if k(Key::ArrowDown) {
            m.camera.pitch(-key_ang, lock);
        }
        if !lock {
            if k(Key::Q) {
                m.camera.roll(-key_ang);
            }
            if k(Key::E) {
                m.camera.roll(key_ang);
            }
        }
        // never move further than a fraction of the distance to the surface, so
        // the camera cannot pass through the fractal
        let len = step.length();
        if len > 0.0 {
            let max = de * 0.7;
            let step = if len > max { step * (max / len) } else { step };
            let new_pos = m.camera.pos + step.as_dvec3();
            // stop at the precision limit: no closer than double-float resolves
            let deep_ok = m.deep_available == Some(true);
            let min_de = crate::deep::magnitude(new_pos) * crate::deep::limit(deep_ok)
                / crate::deep::pixel_angle(&m.params, screen.1);
            let new_de = cf.de(new_pos).abs();
            if new_de >= min_de || new_de >= de as f64 {
                m.camera.pos = new_pos;
            }
        }
        let was_at_limit = m.depth.at_limit;
        m.depth = crate::deep::depth(
            &m.params,
            m.camera.pos,
            m.home_camera.pos,
            screen.1,
            m.depth,
            m.auto_iterations,
            m.deep_available == Some(true),
        );
        if m.depth.at_limit && !was_at_limit {
            m.notify(if m.deep_available == Some(true) {
                "Precision limit: this is as close as the renderer can resolve"
            } else {
                "Precision limit (deep zoom is not available on this GPU)"
            });
        }

        let size = Vec2::new(screen.0 as f32, screen.1 as f32);
        let mut focus_at: Vec<Vec2> = if m.tap_to_focus { g.double_taps } else { Vec::new() };
        if std::mem::take(&mut m.req_focus_center) {
            focus_at.push(size * 0.5);
        }
        for px in focus_at {
            let rd = m.camera.ray(px, size, m.params.fov_deg);
            let pix = (m.params.fov_deg.to_radians() / size.y) as f64;
            match cf.raycast(m.camera.pos, rd.as_dvec3(), pix) {
                Some(t) => {
                    let t = t as f32;
                    m.params.focus_dist = t;
                    if m.params.dof_blur == 0.0 {
                        m.params.dof_blur = 0.02;
                    }
                    m.notify(format!("Focus distance {}", ui::fmt_num(t as f64)));
                }
                None => m.notify("Nothing to focus on there"),
            }
        }
    }

    /// Starts a photo: renders the current image into an offscreen texture
    /// and reads it back (finished in `poll_photo`).
    fn start_photo(&mut self, frame: &eframe::Frame) {
        if self.pending_photo.is_some() {
            return;
        }
        let Some(rs) = frame.wgpu_render_state() else { return };
        let (w, h) = self.screen;
        let mut rb = Readback::new(&rs.device, w, h, rs.target_format);
        let mut enc = rs.device.create_command_encoder(&Default::default());
        {
            let r = rs.renderer.read();
            let Some(fr) = r.callback_resources.get::<Renderer>() else { return };
            fr.present_to(&mut enc, &rb.view);
        }
        rb.copy(&mut enc);
        rs.queue.submit([enc.finish()]);
        rb.start_map();
        self.pending_photo = Some(rb);
    }

    /// Collects the double-float self-test's result: deep zoom is used
    /// only when the GPU computes double-float exactly.
    fn poll_df64_test(&mut self, frame: &eframe::Frame) {
        let Some(test) = &mut self.df64_test else { return };
        if let Some(rs) = frame.wgpu_render_state() {
            let _ = rs.device.poll(wgpu::PollType::Poll);
        }
        let Some(res) = test.poll() else { return };
        self.df64_test = None;
        let ok = match res {
            Ok(e) => {
                log::info!("double-float self-test: largest relative error {e:.1e}");
                e <= crate::renderer::DF64_MAX_ERROR
            }
            Err(e) => {
                log::warn!("double-float self-test failed: {e}");
                false
            }
        };
        if !ok {
            log::warn!("deep zoom disabled: this GPU does not compute double-float exactly");
        }
        self.model.deep_available = Some(ok);
    }

    fn poll_photo(&mut self, frame: &eframe::Frame) {
        let Some(rb) = &mut self.pending_photo else { return };
        if let Some(rs) = frame.wgpu_render_state() {
            let _ = rs.device.poll(wgpu::PollType::Poll);
        }
        let Some(res) = rb.try_pixels() else { return };
        let (w, h) = (rb.width, rb.height);
        self.pending_photo = None;
        let px = match res {
            Ok(px) => px,
            Err(e) => return self.model.notify(format!("Photo failed: {e}")),
        };
        let stamp = web_time::SystemTime::now()
            .duration_since(web_time::SystemTime::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let name = format!("fracteal-{stamp}.png");
        match &self.photos {
            #[cfg(not(target_arch = "wasm32"))]
            PhotoSink::Dir(dir) => {
                let path = dir.join(&name);
                let msg = format!("Saved {}", path.display());
                let dir = dir.clone();
                std::thread::spawn(move || {
                    let r = std::fs::create_dir_all(&dir).map_err(Error::from).and_then(|_| save_png(&path, w, h, &px));
                    if let Err(e) = r {
                        log::error!("saving {}: {e}", path.display());
                    }
                });
                self.model.notify(msg);
            }
            #[cfg(target_arch = "wasm32")]
            PhotoSink::Download => match encode_png(w, h, &px) {
                Ok(png) => {
                    crate::web::download(&name, &png, "image/png");
                    self.model.notify(format!("Downloaded {name}"));
                }
                Err(e) => self.model.notify(format!("Photo failed: {e}")),
            },
        }
    }

    fn wants_continuous_redraw(&self) -> bool {
        self.scheduler.busy(&self.model.quality)
            || self.touches.active()
            || !self.keys.is_empty()
            || self.model.hold_move != 0.0
            || self.mouse_drag.map(|d| d.1).unwrap_or(false)
            || self.pending_photo.is_some()
            || self.df64_test.is_some()
    }
}

impl eframe::App for App {
    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        [0.0, 0.0, 0.0, 1.0]
    }

    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        let now = Instant::now();
        let dt = now.duration_since(self.last_frame).as_secs_f32().min(0.25);
        self.last_frame = now;
        if dt > 0.0 {
            let fps = 1.0 / dt;
            self.fps_ema = if self.fps_ema == 0.0 { fps } else { self.fps_ema * 0.9 + fps * 0.1 };
        }

        // ---- GPU timings from earlier frames
        let q = self.model.quality.clone();
        let (timings, timestamps) = match frame.wgpu_render_state() {
            Some(rs) => {
                let mut r = rs.renderer.write();
                match r.callback_resources.get_mut::<Renderer>() {
                    Some(fr) => (fr.take_timings(), fr.timestamps_supported()),
                    None => (Vec::new(), false),
                }
            }
            None => (Vec::new(), false),
        };
        if timestamps {
            self.scheduler.feed_timings(&timings, self.screen, &q);
            if let Some(t) = timings.last() {
                self.gpu_ms_ema = self.gpu_ms_ema * 0.8 + t.gpu_ms * 0.2;
            }
        }

        // ---- size, input, UI
        let ppp = ctx.pixels_per_point();
        let vp = ctx.viewport_rect();
        let screen = (((vp.width() * ppp).round() as u32).max(1), ((vp.height() * ppp).round() as u32).max(1));
        if screen != self.screen {
            log::debug!("screen {}x{} px", screen.0, screen.1);
            self.screen = screen;
            self.insets_in = 0;
            self.scheduler.invalidate();
        }
        ctx.set_zoom_factor(self.model.ui_scale);
        self.update_safe_insets(&ctx);
        self.handle_input(&ctx);
        self.poll_photo(frame);
        self.poll_df64_test(frame);

        // the fractal, underneath every window
        let plan_slot = egui::Rect::from_min_size(egui::Pos2::ZERO, vp.size());
        ui::draw(ui, &mut self.model);

        if std::mem::take(&mut self.model.req_screenshot) {
            self.start_photo(frame);
        }

        // ---- camera
        self.apply_controls(dt);

        // ---- change detection
        let d = self.model.depth;
        let cur = (self.model.params.clone(), self.model.camera, (d.deep, d.extra_iterations));
        match &self.last_render {
            Some((p, c, d)) if p.same_render(&cur.0) && *c == cur.1 && *d == cur.2 => {}
            _ => self.scheduler.invalidate(),
        }
        self.last_render = Some(cur);

        // ---- plan + render
        let plan = self.scheduler.plan(screen, &q);
        let globals = build_globals(&self.model, &plan, screen);
        self.last_globals = globals;
        let p = &self.model.params;
        let req = FrameRequest {
            globals,
            formula: p.formula,
            julia: p.julia && p.formula.supports_julia(),
            deep: self.model.depth.deep,
            dispatch: plan.dispatch,
        };
        ctx.layer_painter(egui::LayerId::background())
            .add(egui_wgpu::Callback::new_paint_callback(plan_slot, FractalCallback { req }));

        if !timestamps {
            if plan.dispatch.is_some() {
                self.scheduler.feed_frame_time(&q);
            } else {
                self.scheduler.reset_frame_clock();
            }
        }
        let s = &mut self.model.stats;
        s.fps = self.fps_ema;
        s.gpu_ms = self.gpu_ms_ema;
        s.scale = self.scheduler.current_scale(&q);
        s.sample = self.scheduler.sample;
        s.interactive = plan.interactive;
        s.preview_size = plan.preview_size;
        s.still_size = plan.still_size;

        if self.wants_continuous_redraw() {
            ctx.request_repaint();
        } else if let Some(d) = self.scheduler.time_until_still(&q) {
            ctx.request_repaint_after(d);
        }
    }
}

/// wgpu set-up for every platform: our device features and limits.
pub fn wgpu_configuration() -> egui_wgpu::WgpuConfiguration {
    let mut wgpu_options = egui_wgpu::WgpuConfiguration::default();
    if let egui_wgpu::WgpuSetup::CreateNew(c) = &mut wgpu_options.wgpu_setup {
        c.device_descriptor = std::sync::Arc::new(|adapter| wgpu::DeviceDescriptor {
            label: Some("fracteal"),
            required_features: crate::renderer::wanted_features(adapter),
            required_limits: crate::renderer::wanted_limits(adapter),
            ..Default::default()
        });
    }
    wgpu_options
}

/// Native window options shared by desktop and Android.
#[cfg(not(target_arch = "wasm32"))]
pub fn native_options() -> eframe::NativeOptions {
    let mut viewport = egui::ViewportBuilder::default()
        .with_title("FracTeal")
        .with_app_id("fracteal")
        .with_inner_size([1280.0, 720.0]);
    if let Some((rgba, width, height)) = icon_rgba() {
        viewport = viewport.with_icon(egui::IconData { rgba, width, height });
    }
    let mut wgpu_options = wgpu_configuration();
    if std::env::var("MB_NO_VSYNC").is_ok() {
        wgpu_options.surface.present_mode = wgpu::PresentMode::AutoNoVsync;
    }
    eframe::NativeOptions { viewport, wgpu_options, renderer: eframe::Renderer::Wgpu, ..Default::default() }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn run(options: eframe::NativeOptions, photo_dir: PathBuf, scenes_dir: Option<PathBuf>) {
    let r = eframe::run_native(
        "FracTeal",
        options,
        Box::new(move |cc| {
            let scenes = scenes_dir.map(|d| {
                log::info!("scenes folder {}", d.display());
                crate::scenes::Store::new(d)
            });
            Ok(Box::new(App::new(cc, PhotoSink::Dir(photo_dir), scenes)))
        }),
    );
    if let Err(e) = r {
        log::error!("exited with error: {e}");
    }
}
