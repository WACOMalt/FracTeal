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
    /// Force the double-float (deep zoom) shader on or off; None = automatic.
    pub deep: Option<bool>,
    /// Add iterations as the camera gets closer (like the app).
    pub auto_iterations: bool,
    /// Also write an f64 CPU reference image here (see `cpu_reference`).
    pub cpu_reference: Option<PathBuf>,
    /// Write the GPU's raw march results (f32 x4 per pixel: t, hit, steps,
    /// threshold) here instead of rendering.
    pub debug_march: Option<PathBuf>,
    /// With `debug_march` (and `cpu_reference`): dump the distance estimate
    /// at this distance along each ray instead of the march result.
    pub debug_de: Option<f64>,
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
    let mut test = crate::renderer::Df64Test::start(&device, &queue);
    device.poll(wgpu::PollType::wait_indefinitely())?;
    let deep_available = match test.poll() {
        Some(Ok(e)) => {
            log::info!("double-float self-test: largest relative error {e:.1e}");
            e <= crate::renderer::DF64_MAX_ERROR
        }
        Some(Err(e)) => {
            log::warn!("double-float self-test failed: {e}");
            false
        }
        None => {
            log::warn!("double-float self-test: no result");
            false
        }
    };
    render(&device, &queue, &mut renderer, &opts, deep_available)
}

fn submit_wait(device: &wgpu::Device, queue: &wgpu::Queue, enc: wgpu::CommandEncoder) -> Result<(), Error> {
    queue.submit([enc.finish()]);
    device.poll(wgpu::PollType::wait_indefinitely())?;
    Ok(())
}

fn render(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &mut Renderer,
    opts: &HeadlessOpts,
    deep_available: bool,
) -> Result<(), Error> {
    let (w, h) = (opts.width, opts.height);
    let mut model = Model::default();
    let preset = opts.preset.min(model.presets.len() - 1);
    model.params = model.presets[preset].params.clone();
    model.camera = model.presets[preset].camera;
    model.home_camera = model.camera;
    model.panel_open = opts.ui;
    if let Some(t) = &opts.tweak {
        t(&mut model);
    }
    log::info!("rendering preset '{}' at {w}x{h}", model.presets[preset].name);
    let formula = model.params.formula;
    let julia = model.params.julia && formula.supports_julia();
    // model.depth may hold the iteration count of --approach
    model.depth = crate::deep::depth(
        &model.params,
        model.camera.pos,
        model.home_camera.pos,
        h,
        model.depth,
        opts.auto_iterations,
        deep_available || opts.deep == Some(true),
    );
    if let Some(d) = opts.deep {
        model.depth.deep = d;
    }
    let deep = model.depth.deep;
    if let Some(path) = &opts.cpu_reference {
        let t = web_time::Instant::now();
        cpu_reference(&model, w, h, path, opts.debug_de)?;
        log::info!("CPU reference written in {:.1}s", t.elapsed().as_secs_f32());
    }
    log::info!(
        "camera footprint {:.3e}, deep {deep}, +{} iterations{}",
        model.depth.footprint,
        model.depth.extra_iterations,
        if model.depth.at_limit { ", at the precision limit" } else { "" }
    );
    let t0 = web_time::Instant::now();
    let new_encoder = || device.create_command_encoder(&Default::default());
    if let Some(path) = &opts.debug_march {
        let plan = FramePlan {
            dispatch: Some(Dispatch { width: w, row0: 0, row1: h, still: true }),
            preview_size: (w, h),
            still_size: (w, h),
            target: [w as i32, h as i32, 0, h as i32],
            state: [0, 1, h as i32, 1],
            seed: 0,
            interactive: false,
        };
        let mut globals = build_globals(&model, &plan, (w, h));
        globals.post2[3] = 1.0;
        if let Some(t) = opts.debug_de {
            globals.post2[3] = 2.0;
            globals.post2[2] = t as f32;
        }
        let req = FrameRequest { globals, formula, julia, deep, dispatch: plan.dispatch };
        let mut enc = new_encoder();
        renderer.prepare(device, queue, &mut enc, &req);
        let mut rb = Readback::new(device, w, h, renderer.hdr_format);
        renderer.copy_scratch(&mut enc, &rb.view);
        rb.copy(&mut enc);
        submit_wait(device, queue, enc)?;
        rb.start_map();
        device.poll(wgpu::PollType::wait_indefinitely())?;
        let px = rb.try_pixels().ok_or("no readback")??;
        std::fs::write(path, px)?;
        log::info!("wrote march debug {} ({:?})", path.display(), renderer.hdr_format);
        return Ok(());
    }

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
        let req = FrameRequest { globals: build_globals(&model, &plan, (w, h)), formula, julia, deep, dispatch: plan.dispatch };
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
                let req = FrameRequest { globals: build_globals(&model, &plan, (w, h)), formula, julia, deep, dispatch: plan.dispatch };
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
    let req = FrameRequest { globals: build_globals(&model, &plan, (w, h)), formula, julia, deep, dispatch: None };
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

/// Reference image computed entirely in f64 on the CPU: the same rays, hit
/// threshold and iteration count as the GPU, shaded by the surface normal
/// (black where the ray misses). For checking deep-zoom precision.
pub fn cpu_reference(model: &Model, w: u32, h: u32, out: &std::path::Path, debug_de: Option<f64>) -> Result<(), Error> {
    use glam::{DVec3, Vec2};
    let mut p = model.params.clone();
    p.iterations += model.depth.extra_iterations;
    let cf = crate::fractal_cpu::CpuFractal::new(&p);
    let cam = model.camera;
    let pix = crate::deep::pixel_angle(&p, h);
    let floor = crate::deep::magnitude(cam.pos) * crate::deep::LIMIT;
    let size = Vec2::new(w as f32, h as f32);
    let light = DVec3::new(0.4, -0.5, 0.75).normalize();
    let dump = std::sync::Mutex::new(vec![0.0f64; (w * h) as usize]);
    let dump = &dump;
    let rows: Vec<Vec<u8>> = std::thread::scope(|s| {
        let threads = 8u32;
        let handles: Vec<_> = (0..threads)
            .map(|k| {
                let cf = &cf;
                let p = &p;
                s.spawn(move || {
                    let mut out = Vec::new();
                    for y in (k..h).step_by(threads as usize) {
                        let mut row = Vec::with_capacity(w as usize * 4);
                        for x in 0..w {
                            let rd = cam.ray(Vec2::new(x as f32 + 0.5, y as f32 + 0.5), size, p.fov_deg).as_dvec3();
                            let mut t = 0.0f64;
                            let mut hit = None;
                            for _ in 0..p.max_steps {
                                let eps = (t * pix).max(floor);
                                let d = cf.de(cam.pos + rd * t);
                                if d < eps {
                                    hit = Some((t, eps));
                                    break;
                                }
                                t += d * p.step_factor as f64;
                                if t > p.max_dist as f64 {
                                    break;
                                }
                            }
                            dump.lock().unwrap()[(y * w + x) as usize] = match debug_de {
                                Some(t) => cf.de(cam.pos + rd * t),
                                None => hit.map_or(-1.0, |h| h.0),
                            };
                            let v = match hit {
                                Some((t, eps)) => {
                                    let q = cam.pos + rd * t;
                                    let e = eps * 0.5;
                                    let n = DVec3::new(
                                        cf.de(q + DVec3::X * e) - cf.de(q - DVec3::X * e),
                                        cf.de(q + DVec3::Y * e) - cf.de(q - DVec3::Y * e),
                                        cf.de(q + DVec3::Z * e) - cf.de(q - DVec3::Z * e),
                                    )
                                    .normalize_or_zero();
                                    (40.0 + 215.0 * n.dot(light).max(0.0)) as u8
                                }
                                None => 0,
                            };
                            row.extend_from_slice(&[v, v, v, 255]);
                        }
                        out.push((y, row));
                    }
                    out
                })
            })
            .collect();
        let mut all: Vec<(u32, Vec<u8>)> = handles.into_iter().flat_map(|h| h.join().unwrap()).collect();
        all.sort_by_key(|r| r.0);
        all.into_iter().map(|r| r.1).collect()
    });
    let px: Vec<u8> = rows.concat();
    crate::app::save_png(out, w, h, &px)?;
    let raw: Vec<u8> = dump.lock().unwrap().iter().flat_map(|t| t.to_le_bytes()).collect();
    std::fs::write(out.with_extension("f64"), raw)?;
    Ok(())
}
