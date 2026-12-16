//! winit application: window / surface lifecycle, input and the frame loop.

use crate::camera::{CamMode, Camera};
use crate::fractal_cpu::CpuFractal;
use crate::gpu::{Gpu, Result};
use crate::params::{GpuGlobals, Params};
use crate::renderer::{FrameRequest, FrameResult, Renderer};
use crate::scheduler::{FramePlan, Scheduler};
use crate::swapchain::{choose_format, Swapchain};
use crate::ui::{self, Model};
use ash::vk;
use glam::{Vec2, Vec3};
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, TouchPhase, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

/// Fills the per-frame uniform block.
pub fn build_globals(m: &Model, plan: &FramePlan, screen: (u32, u32)) -> GpuGlobals {
    let mut g = GpuGlobals::default();
    let p = &m.params;
    p.fill_gpu(&mut g);
    let cam = &m.camera;
    let tan_half = (p.fov_deg.to_radians() * 0.5).tan();
    let aspect = screen.0 as f32 / screen.1.max(1) as f32;
    g.cam_pos = cam.pos.extend(tan_half).to_array();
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

/// The 64 px app icon, for window managers that show `_NET_WM_ICON` (X11).
#[cfg(all(unix, not(target_os = "android"), not(target_vendor = "apple")))]
fn window_icon() -> Option<winit::window::Icon> {
    let mut dec = png::Decoder::new(std::io::Cursor::new(&include_bytes!("../assets/fracteal-64.png")[..]));
    dec.set_transformations(png::Transformations::EXPAND | png::Transformations::ALPHA);
    let mut reader = dec.read_info().ok()?;
    let mut buf = vec![0; reader.output_buffer_size()?];
    let info = reader.next_frame(&mut buf).ok()?;
    buf.truncate(info.buffer_size());
    winit::window::Icon::from_rgba(buf, info.width, info.height).ok()
}

pub fn save_png(path: &std::path::Path, w: u32, h: u32, rgba: &[u8]) -> Result<()> {
    let file = std::fs::File::create(path)?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(file), w, h);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header()?;
    writer.write_image_data(rgba)?;
    Ok(())
}

pub struct App {
    window: Option<Arc<Window>>,
    gpu: Option<Gpu>,
    renderer: Option<Renderer>,
    surface: Option<vk::SurfaceKHR>,
    surface_format: Option<vk::SurfaceFormatKHR>,
    swapchain: Option<Swapchain>,
    needs_recreate: bool,
    vsync: bool,

    egui_ctx: egui::Context,
    egui_state: Option<egui_winit::State>,
    pending_textures: egui::TexturesDelta,
    egui_repaint_at: Option<Instant>,

    model: Model,
    scheduler: Scheduler,
    touches: crate::camera::TouchTracker,
    keys: HashSet<KeyCode>,
    mouse_pos: Vec2,
    mouse_drag: Option<(MouseButton, bool)>,
    /// Double-click detection for the left mouse button (focus, like double tap).
    mouse_taps: crate::camera::TapDetector,

    last_render: Option<(Params, Camera)>,
    last_globals: GpuGlobals,
    last_frame: Instant,
    fps_ema: f32,
    /// Frames until the cutout insets are read again (0 = now).
    insets_in: u32,
    gpu_ms_ema: f32,
    data_dir: PathBuf,
    fatal: Option<String>,
}

impl App {
    pub fn new(data_dir: PathBuf) -> Self {
        let egui_ctx = egui::Context::default();
        ui::setup_style(&egui_ctx);
        App {
            window: None,
            gpu: None,
            renderer: None,
            surface: None,
            surface_format: None,
            swapchain: None,
            needs_recreate: false,
            vsync: std::env::var("MB_NO_VSYNC").is_err(),
            egui_ctx,
            egui_state: None,
            pending_textures: Default::default(),
            egui_repaint_at: None,
            model: Model::default(),
            scheduler: Scheduler::new(),
            touches: Default::default(),
            keys: HashSet::new(),
            mouse_pos: Vec2::ZERO,
            mouse_drag: None,
            mouse_taps: Default::default(),
            last_render: None,
            last_globals: GpuGlobals::default(),
            last_frame: Instant::now(),
            fps_ema: 0.0,
            insets_in: 0,
            gpu_ms_ema: 0.0,
            data_dir,
            fatal: None,
        }
    }

    fn init_graphics(&mut self, event_loop: &ActiveEventLoop) -> Result<()> {
        if self.window.is_none() {
            #[allow(unused_mut)]
            let mut attrs = Window::default_attributes()
                .with_title("FracTeal")
                .with_inner_size(winit::dpi::LogicalSize::new(1280.0, 720.0));
            #[cfg(all(unix, not(target_os = "android"), not(target_vendor = "apple")))]
            {
                use winit::platform::{wayland::WindowAttributesExtWayland, x11::WindowAttributesExtX11};
                // App id / WM_CLASS "fracteal" matches fracteal.desktop.
                attrs = WindowAttributesExtWayland::with_name(attrs, "fracteal", "fracteal");
                attrs = WindowAttributesExtX11::with_name(attrs, "fracteal", "fracteal");
                attrs = attrs.with_window_icon(window_icon());
            }
            let window = Arc::new(event_loop.create_window(attrs)?);
            let max_tex = 4096;
            self.egui_state = Some(egui_winit::State::new(
                self.egui_ctx.clone(),
                egui::ViewportId::ROOT,
                &window,
                Some(window.scale_factor() as f32),
                None,
                Some(max_tex),
            ));
            self.window = Some(window);
        }
        let window = self.window.clone().unwrap();
        let dh = window.display_handle()?.as_raw();
        let wh = window.window_handle()?.as_raw();
        let surface = if self.gpu.is_none() {
            let (gpu, surface) = Gpu::new(Some((dh, wh)))?;
            self.model.stats.device = gpu.device_name.clone();
            self.model.stats.timestamps = gpu.timestamp_period.is_some();
            self.gpu = Some(gpu);
            surface.unwrap()
        } else {
            self.gpu.as_ref().unwrap().create_surface(dh, wh)?
        };
        let gpu = self.gpu.as_ref().unwrap();
        let format = choose_format(gpu, surface)?;
        if self.renderer.as_ref().map(|r| r.color_format != format.format).unwrap_or(true) {
            if let Some(mut r) = self.renderer.take() {
                r.destroy(gpu);
            }
            self.renderer = Some(Renderer::new(gpu, format.format)?);
            // egui's textures lived in the old renderer; a fresh context resends them
            self.egui_ctx = egui::Context::default();
            ui::setup_style(&self.egui_ctx);
            self.egui_state = Some(egui_winit::State::new(
                self.egui_ctx.clone(),
                egui::ViewportId::ROOT,
                &window,
                Some(window.scale_factor() as f32),
                None,
                Some(4096),
            ));
            self.pending_textures.clear();
        }
        self.surface = Some(surface);
        self.surface_format = Some(format);
        self.recreate_swapchain()?;
        self.scheduler.invalidate();
        window.request_redraw();
        Ok(())
    }

    fn recreate_swapchain(&mut self) -> Result<()> {
        let (Some(gpu), Some(renderer), Some(surface), Some(format), Some(window)) =
            (&self.gpu, &self.renderer, self.surface, self.surface_format, &self.window)
        else {
            return Ok(());
        };
        let size = window.inner_size();
        if size.width == 0 || size.height == 0 {
            return Ok(());
        }
        gpu.wait_idle();
        let mut old = self.swapchain.take();
        let old_handle = old.as_ref().map(|s| s.swapchain).unwrap_or_default();
        let sc = Swapchain::new(gpu, surface, format, (size.width, size.height), renderer.render_pass, old_handle, self.vsync);
        if let Some(o) = old.as_mut() {
            o.destroy(gpu);
        }
        let sc = sc?;
        self.swapchain = Some(sc);
        self.needs_recreate = false;
        self.scheduler.invalidate();
        Ok(())
    }

    fn release_surface(&mut self) {
        if let Some(gpu) = &self.gpu {
            gpu.wait_idle();
            if let Some(mut sc) = self.swapchain.take() {
                sc.destroy(gpu);
            }
            if let Some(s) = self.surface.take() {
                gpu.destroy_surface(s);
            }
        }
    }

    fn over_ui(&self, pos_px: Vec2) -> bool {
        let ppp = self.egui_ctx.pixels_per_point();
        let p = egui::pos2(pos_px.x / ppp, pos_px.y / ppp);
        self.egui_ctx
            .layer_id_at(p)
            .map(|l| l.order != egui::Order::Background)
            .unwrap_or(false)
    }

    /// Re-reads the camera-cutout insets now and then (they change with rotation).
    fn update_safe_insets(&mut self) {
        if self.insets_in > 0 {
            self.insets_in -= 1;
            return;
        }
        self.insets_in = 30;
        #[cfg(target_os = "android")]
        if let Some(px) = crate::android_insets::cutout_insets() {
            let ppp = self.egui_ctx.pixels_per_point();
            let pt = px.map(|v| v / ppp);
            if pt != self.model.safe {
                log::info!("cutout insets (px) l{} t{} r{} b{}", px[0], px[1], px[2], px[3]);
                self.model.safe = pt;
            }
        }
    }

    fn screen_size(&self) -> (u32, u32) {
        self.swapchain.as_ref().map(|s| (s.extent.width, s.extent.height)).unwrap_or((1, 1))
    }

    /// Applies touch / mouse / keyboard input to the camera.
    fn apply_controls(&mut self, dt: f32) {
        let screen = self.screen_size();
        let g = self.touches.take();
        let m = &mut self.model;
        let cf = CpuFractal::new(&m.params);
        let de = cf.de(m.camera.pos).abs().max(1e-7);
        m.stats.cam_de = de;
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
                CamMode::Orbit => m.camera.orbit(Vec3::ZERO, -g.look.x * ang * 2.5, -g.look.y * ang * 2.5),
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
        let k = |c: KeyCode| self.keys.contains(&c);
        if k(KeyCode::KeyW) {
            fwd += 1.0;
        }
        if k(KeyCode::KeyS) {
            fwd -= 1.0;
        }
        dir += m.camera.forward() * fwd;
        if k(KeyCode::KeyD) {
            dir += m.camera.right();
        }
        if k(KeyCode::KeyA) {
            dir -= m.camera.right();
        }
        if k(KeyCode::KeyR) || k(KeyCode::Space) {
            dir += m.camera.up();
        }
        if k(KeyCode::KeyF) || k(KeyCode::KeyC) {
            dir -= m.camera.up();
        }
        let boost = if k(KeyCode::ShiftLeft) { 4.0 } else { 1.0 };
        if dir != Vec3::ZERO {
            step += dir.normalize() * (de * speed * boost * dt * 1.5);
        }
        let key_ang = dt * 1.2 * m.look_sensitivity;
        if k(KeyCode::ArrowLeft) {
            m.camera.yaw(key_ang, lock);
        }
        if k(KeyCode::ArrowRight) {
            m.camera.yaw(-key_ang, lock);
        }
        if k(KeyCode::ArrowUp) {
            m.camera.pitch(key_ang, lock);
        }
        if k(KeyCode::ArrowDown) {
            m.camera.pitch(-key_ang, lock);
        }
        if !lock {
            if k(KeyCode::KeyQ) {
                m.camera.roll(-key_ang);
            }
            if k(KeyCode::KeyE) {
                m.camera.roll(key_ang);
            }
        }
        // never move further than a fraction of the distance to the surface, so
        // the camera cannot pass through the fractal
        let len = step.length();
        if len > 0.0 {
            let max = de * 0.7;
            m.camera.pos += if len > max { step * (max / len) } else { step };
        }

        let size = Vec2::new(screen.0 as f32, screen.1 as f32);
        let mut focus_at: Vec<Vec2> = if m.tap_to_focus { g.double_taps } else { Vec::new() };
        if std::mem::take(&mut m.req_focus_center) {
            focus_at.push(size * 0.5);
        }
        for px in focus_at {
            let rd = m.camera.ray(px, size, m.params.fov_deg);
            let pix = m.params.fov_deg.to_radians() / size.y;
            match cf.raycast(m.camera.pos, rd, pix) {
                Some(t) => {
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

    fn take_screenshot(&mut self) {
        let (w, h) = self.screen_size();
        let (Some(gpu), Some(renderer)) = (&self.gpu, &mut self.renderer) else { return };
        let result = (|| -> Result<PathBuf> {
            let off = renderer.create_offscreen(gpu, w, h)?;
            let req = FrameRequest {
                globals: self.last_globals,
                formula: self.model.params.formula,
                julia: self.model.params.julia && self.model.params.formula.supports_julia(),
                dispatch: None,
                egui: None,
            };
            renderer.render_offscreen(gpu, &off, &req)?;
            let px = off.pixels_rgba();
            off.destroy(gpu);
            std::fs::create_dir_all(&self.data_dir)?;
            let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs();
            let path = self.data_dir.join(format!("fracteal-{secs}.png"));
            let p2 = path.clone();
            std::thread::spawn(move || {
                if let Err(e) = save_png(&p2, w, h, &px) {
                    log::error!("saving {}: {e}", p2.display());
                }
            });
            Ok(path)
        })();
        match result {
            Ok(p) => self.model.notify(format!("Saved {}", p.display())),
            Err(e) => self.model.notify(format!("Screenshot failed: {e}")),
        }
    }

    fn frame(&mut self) -> Result<()> {
        if self.needs_recreate {
            self.recreate_swapchain()?;
        }
        if self.swapchain.is_none() || self.renderer.is_none() {
            return Ok(());
        }
        let window = self.window.clone().unwrap();
        let now = Instant::now();
        let dt = now.duration_since(self.last_frame).as_secs_f32().min(0.25);
        self.last_frame = now;
        if dt > 0.0 {
            let fps = 1.0 / dt;
            self.fps_ema = if self.fps_ema == 0.0 { fps } else { self.fps_ema * 0.9 + fps * 0.1 };
        }

        // ---- UI
        self.egui_ctx.set_zoom_factor(self.model.ui_scale);
        self.update_safe_insets();
        let raw = self.egui_state.as_mut().unwrap().take_egui_input(&window);
        let model = &mut self.model;
        let out = self.egui_ctx.run_ui(raw, |ui| ui::draw(ui, model));
        self.egui_state.as_mut().unwrap().handle_platform_output(&window, out.platform_output);
        let prims = self.egui_ctx.tessellate(out.shapes, out.pixels_per_point);
        self.pending_textures.append(out.textures_delta);
        self.egui_repaint_at = out
            .viewport_output
            .get(&egui::ViewportId::ROOT)
            .map(|v| v.repaint_delay)
            .filter(|d| *d < std::time::Duration::from_secs(3600))
            .map(|d| now + d);

        if std::mem::take(&mut self.model.req_screenshot) {
            self.take_screenshot();
        }

        // ---- camera
        self.apply_controls(dt);

        // ---- change detection
        let cur = (self.model.params.clone(), self.model.camera);
        match &self.last_render {
            Some((p, c)) if p.same_render(&cur.0) && *c == cur.1 => {}
            _ => self.scheduler.invalidate(),
        }
        self.last_render = Some(cur);

        // ---- plan + render
        let screen = self.screen_size();
        let q = self.model.quality.clone();
        let plan = self.scheduler.plan(screen, &q);
        let globals = build_globals(&self.model, &plan, screen);
        self.last_globals = globals;
        let gpu = self.gpu.as_ref().unwrap();
        let renderer = self.renderer.as_mut().unwrap();
        renderer.ensure_images(gpu, screen, screen)?;
        let p = &self.model.params;
        let req = FrameRequest {
            globals,
            formula: p.formula,
            julia: p.julia && p.formula.supports_julia(),
            dispatch: plan.dispatch,
            egui: Some(crate::renderer::EguiFrame {
                prims: &prims,
                textures: &self.pending_textures,
                pixels_per_point: out.pixels_per_point,
            }),
        };
        let res = renderer.render_to_swapchain(gpu, self.swapchain.as_ref().unwrap(), &req)?;
        match res {
            FrameResult::Presented => self.pending_textures.clear(),
            FrameResult::Recreate => {
                self.pending_textures.clear();
                self.needs_recreate = true;
            }
            FrameResult::Skipped => self.needs_recreate = true,
        }

        // ---- adapt quality
        let timings = renderer.take_timings();
        if renderer.timestamps_supported() {
            self.scheduler.feed_timings(&timings, screen, &q);
            if let Some(t) = timings.last() {
                self.gpu_ms_ema = self.gpu_ms_ema * 0.8 + t.gpu_ms * 0.2;
            }
        } else if plan.dispatch.is_some() {
            self.scheduler.feed_frame_time(&q);
        } else {
            self.scheduler.reset_frame_clock();
        }
        let s = &mut self.model.stats;
        s.fps = self.fps_ema;
        s.gpu_ms = self.gpu_ms_ema;
        s.scale = self.scheduler.current_scale(&q);
        s.sample = self.scheduler.sample;
        s.interactive = plan.interactive;
        s.preview_size = plan.preview_size;
        s.still_size = plan.still_size;
        Ok(())
    }

    fn wants_continuous_redraw(&self) -> bool {
        self.scheduler.busy(&self.model.quality)
            || self.touches.active()
            || !self.keys.is_empty()
            || self.model.hold_move != 0.0
            || self.mouse_drag.map(|d| d.1).unwrap_or(false)
            || self.needs_recreate
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        log::info!("resumed");
        if let Err(e) = self.init_graphics(event_loop) {
            log::error!("graphics init failed: {e}");
            self.fatal = Some(e.to_string());
            event_loop.exit();
        }
    }

    fn suspended(&mut self, _event_loop: &ActiveEventLoop) {
        log::info!("suspended");
        self.release_surface();
        self.touches.cancel_all();
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(window) = self.window.clone() else { return };
        let resp = self.egui_state.as_mut().unwrap().on_window_event(&window, &event);
        if resp.repaint {
            window.request_redraw();
        }
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(_) | WindowEvent::ScaleFactorChanged { .. } => {
                self.needs_recreate = true;
                self.insets_in = 0;
                window.request_redraw();
            }
            WindowEvent::Touch(t) => {
                let pos = Vec2::new(t.location.x as f32, t.location.y as f32);
                match t.phase {
                    TouchPhase::Started => {
                        let over = self.over_ui(pos);
                        self.touches.start(t.id, pos, over);
                    }
                    TouchPhase::Moved => self.touches.moved(t.id, pos),
                    TouchPhase::Ended | TouchPhase::Cancelled => self.touches.end(t.id),
                }
                window.request_redraw();
            }
            WindowEvent::CursorMoved { position, .. } => {
                let pos = Vec2::new(position.x as f32, position.y as f32);
                let d = pos - self.mouse_pos;
                self.mouse_pos = pos;
                if let Some((b, true)) = self.mouse_drag {
                    match b {
                        MouseButton::Left => self.touches.gestures.look += d,
                        _ => self.touches.gestures.pan += d,
                    }
                    window.request_redraw();
                }
            }
            WindowEvent::MouseInput { state, button, .. } => match state {
                ElementState::Pressed => {
                    let ours = !resp.consumed && !self.over_ui(self.mouse_pos);
                    self.mouse_drag = Some((button, ours));
                    if button == MouseButton::Left {
                        if ours {
                            self.mouse_taps.press(self.mouse_pos);
                        } else {
                            self.mouse_taps.cancel();
                        }
                    }
                }
                ElementState::Released => {
                    if button == MouseButton::Left && self.mouse_taps.release(self.mouse_pos) {
                        self.touches.gestures.double_taps.push(self.mouse_pos);
                        window.request_redraw();
                    }
                    self.mouse_drag = None;
                }
            },
            WindowEvent::MouseWheel { delta, .. } => {
                if !self.over_ui(self.mouse_pos) {
                    let lines = match delta {
                        MouseScrollDelta::LineDelta(_, y) => y,
                        MouseScrollDelta::PixelDelta(p) => p.y as f32 / 40.0,
                    };
                    self.touches.gestures.zoom += lines * 0.15;
                    window.request_redraw();
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    if event.state == ElementState::Pressed && !self.egui_ctx.egui_wants_keyboard_input() {
                        if code == KeyCode::Escape {
                            event_loop.exit();
                        }
                        if code == KeyCode::KeyP && !event.repeat {
                            self.model.req_screenshot = true;
                        }
                        self.keys.insert(code);
                    } else {
                        self.keys.remove(&code);
                    }
                    window.request_redraw();
                }
            }
            WindowEvent::Focused(false) => self.keys.clear(),
            WindowEvent::RedrawRequested => {
                if let Err(e) = self.frame() {
                    log::error!("frame error: {e}");
                    self.fatal = Some(e.to_string());
                    event_loop.exit();
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        let Some(window) = &self.window else { return };
        if self.swapchain.is_none() {
            event_loop.set_control_flow(ControlFlow::Wait);
            return;
        }
        if self.wants_continuous_redraw() {
            window.request_redraw();
            event_loop.set_control_flow(ControlFlow::Wait);
        } else if let Some(t) = self.egui_repaint_at {
            if t <= Instant::now() {
                window.request_redraw();
                event_loop.set_control_flow(ControlFlow::Wait);
            } else {
                event_loop.set_control_flow(ControlFlow::WaitUntil(t));
            }
        } else {
            event_loop.set_control_flow(ControlFlow::Wait);
        }
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(gpu) = self.gpu.take() {
            gpu.wait_idle();
            if let Some(mut r) = self.renderer.take() {
                r.destroy(&gpu);
            }
            if let Some(mut sc) = self.swapchain.take() {
                sc.destroy(&gpu);
            }
            if let Some(s) = self.surface.take() {
                gpu.destroy_surface(s);
            }
        }
    }
}

pub fn run(event_loop: EventLoop<()>, data_dir: PathBuf, scenes_dir: Option<PathBuf>) {
    let mut app = App::new(data_dir);
    if let Some(dir) = scenes_dir {
        log::info!("scenes folder {}", dir.display());
        app.model.set_scene_store(crate::scenes::Store::new(dir));
    }
    if let Err(e) = event_loop.run_app(&mut app) {
        log::error!("event loop error: {e}");
    }
    if let Some(f) = app.fatal {
        log::error!("exited with error: {f}");
    }
}
