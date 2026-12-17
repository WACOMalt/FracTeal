//! Offscreen rendering to PNG without a window (desktop testing, batch renders).

use crate::app::{build_globals, save_png};
use crate::renderer::{Dispatch, FrameRequest, Readback, Renderer};
use crate::scheduler::FramePlan;
use crate::ui::{self, Model};
use std::path::PathBuf;

pub type Error = crate::app::Error;

pub struct HeadlessOpts {
    pub preset: usize,
    pub width: u32,
    pub height: u32,
    pub samples: u32,
    pub out: PathBuf,
    /// Draw the UI (panel open) on top.
    pub ui: bool,
    /// Render one interactive-quality preview frame at this scale instead of
    /// accumulating samples.
    pub interactive_scale: Option<f32>,
    /// Applied to the model after the preset is loaded.
    pub tweak: Option<Box<dyn Fn(&mut Model)>>,
}

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

pub fn run(opts: HeadlessOpts) -> Result<(), Error> {
    pollster::block_on(run_async(opts))
}

async fn run_async(opts: HeadlessOpts) -> Result<(), Error> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY | wgpu::Backends::GL),
        flags: wgpu::InstanceFlags::from_build_config().with_env(),
        backend_options: wgpu::BackendOptions::from_env_or_default(),
        memory_budget_thresholds: Default::default(),
        display: None,
    });
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::from_env().unwrap_or(wgpu::PowerPreference::HighPerformance),
            force_fallback_adapter: false,
            compatible_surface: None,
            apply_limit_buckets: false,
        })
        .await?;
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("fracteal headless"),
            required_features: crate::renderer::wanted_features(&adapter),
            required_limits: crate::renderer::wanted_limits(&adapter),
            ..Default::default()
        })
        .await?;
    let mut renderer = Renderer::new(&adapter, &device, &queue, FORMAT);
    render(&device, &queue, &mut renderer, &opts)
}

fn submit_wait(device: &wgpu::Device, queue: &wgpu::Queue, enc: wgpu::CommandEncoder) -> Result<(), Error> {
    queue.submit([enc.finish()]);
    device.poll(wgpu::PollType::wait_indefinitely())?;
    Ok(())
}

fn render(device: &wgpu::Device, queue: &wgpu::Queue, renderer: &mut Renderer, opts: &HeadlessOpts) -> Result<(), Error> {
    let (w, h) = (opts.width, opts.height);
    let mut model = Model::default();
    let preset = opts.preset.min(model.presets.len() - 1);
    model.params = model.presets[preset].params.clone();
    model.camera = model.presets[preset].camera;
    model.panel_open = opts.ui;
    if let Some(t) = &opts.tweak {
        t(&mut model);
    }
    log::info!("rendering preset '{}' at {w}x{h}", model.presets[preset].name);
    let formula = model.params.formula;
    let julia = model.params.julia && formula.supports_julia();
    let t0 = web_time::Instant::now();
    let new_encoder = || device.create_command_encoder(&Default::default());

    let mut plan;
    if let Some(s) = opts.interactive_scale {
        let pw = ((w as f32 * s) as u32).max(8);
        let ph = ((h as f32 * s) as u32).max(8);
        plan = FramePlan {
            dispatch: Some(Dispatch { width: pw, row0: 0, row1: ph, still: false }),
            preview_size: (pw, ph),
            still_size: (w, h),
            target: [pw as i32, ph as i32, 0, ph as i32],
            state: [0, 0, 0, 0],
            seed: 1,
            interactive: true,
        };
        let req = FrameRequest { globals: build_globals(&model, &plan, (w, h)), formula, julia, dispatch: plan.dispatch };
        let mut enc = new_encoder();
        renderer.prepare(device, queue, &mut enc, &req);
        submit_wait(device, queue, enc)?;
    } else {
        plan = FramePlan {
            dispatch: None,
            preview_size: (w, h),
            still_size: (w, h),
            target: [w as i32, h as i32, 0, h as i32],
            state: [0, 1, h as i32, 1],
            seed: 0,
            interactive: false,
        };
        // Render in bands of rows so that slow (software) devices don't hit
        // watchdogs, like the interactive app does.
        let band = 64u32;
        for s in 0..opts.samples.max(1) {
            let mut row0 = 0;
            while row0 < h {
                let row1 = (row0 + band).min(h);
                plan.dispatch = Some(Dispatch { width: w, row0, row1, still: true });
                plan.target = [w as i32, h as i32, row0 as i32, row1 as i32];
                plan.state = [s as i32, 1, h as i32, 1];
                plan.seed = (s as i32).wrapping_mul(9781).wrapping_add(17);
                let req = FrameRequest { globals: build_globals(&model, &plan, (w, h)), formula, julia, dispatch: plan.dispatch };
                let mut enc = new_encoder();
                renderer.prepare(device, queue, &mut enc, &req);
                submit_wait(device, queue, enc)?;
                row0 = row1;
            }
            log::info!("sample {}/{} ({:.1}s)", s + 1, opts.samples, t0.elapsed().as_secs_f32());
        }
        plan.dispatch = None;
    }

    // final present pass (optionally with UI)
    let mut readback = Readback::new(device, w, h, FORMAT);
    let mut enc = new_encoder();
    let req = FrameRequest { globals: build_globals(&model, &plan, (w, h)), formula, julia, dispatch: None };
    renderer.prepare(device, queue, &mut enc, &req);
    renderer.present_to(&mut enc, &readback.view);

    if opts.ui {
        let ctx = egui::Context::default();
        ui::setup_style(&ctx);
        let ppp = (h as f32 / 720.0).max(1.0);
        ctx.set_zoom_factor(ppp);
        model.stats.device = renderer.adapter_name.clone();
        model.stats.timestamps = renderer.timestamps_supported();
        model.stats.still_size = (w, h);
        model.stats.preview_size = plan.preview_size;
        model.stats.sample = opts.samples;
        let mut textures = egui::TexturesDelta::default();
        let mut prims = Vec::new();
        for i in 0..4 {
            // advance time so window fade-in animations finish
            let raw = egui::RawInput {
                time: Some(i as f64 * 2.0),
                // in points: the zoom factor makes one point `ppp` pixels
                screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(w as f32, h as f32) / ppp)),
                ..Default::default()
            };
            let out = ctx.run_ui(raw, |ui| ui::draw(ui, &mut model));
            textures.append(out.textures_delta);
            prims = ctx.tessellate(out.shapes, out.pixels_per_point);
        }
        let mut egui_r = eframe::egui_wgpu::Renderer::new(device, FORMAT, Default::default());
        let sd = eframe::egui_wgpu::ScreenDescriptor { size_in_pixels: [w, h], pixels_per_point: ctx.pixels_per_point() };
        for (id, deltas) in &textures.set {
            for delta in deltas {
                egui_r.update_texture(device, queue, *id, delta);
            }
        }
        let extra = egui_r.update_buffers(device, queue, &mut enc, &prims, &sd);
        {
            let pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &readback.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            egui_r.render(&mut pass.forget_lifetime(), &prims, &sd);
        }
        queue.submit(extra);
    }
    readback.copy(&mut enc);
    submit_wait(device, queue, enc)?;
    readback.start_map();
    device.poll(wgpu::PollType::wait_indefinitely())?;
    let px = readback.try_pixels().ok_or("readback did not finish")??;
    save_png(&opts.out, w, h, &px)?;
    log::info!("wrote {} in {:.1}s", opts.out.display(), t0.elapsed().as_secs_f32());
    Ok(())
}
