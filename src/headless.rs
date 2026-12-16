//! Offscreen rendering to PNG without a window (desktop testing, batch renders).

use crate::app::{build_globals, save_png};
use crate::gpu::{Gpu, Result};
use crate::renderer::{Dispatch, EguiFrame, FrameRequest, Renderer};
use crate::scheduler::FramePlan;
use crate::ui::{self, Model};
use ash::vk;
use std::path::PathBuf;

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

pub fn run(opts: HeadlessOpts) -> Result<()> {
    let (gpu, _) = Gpu::new(None)?;
    let mut renderer = Renderer::new(&gpu, vk::Format::R8G8B8A8_UNORM)?;
    let result = render(&gpu, &mut renderer, &opts);
    renderer.destroy(&gpu);
    result
}

fn render(gpu: &Gpu, renderer: &mut Renderer, opts: &HeadlessOpts) -> Result<()> {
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
    renderer.ensure_images(gpu, (w, h), (w, h))?;
    let off = renderer.create_offscreen(gpu, w, h)?;
    let formula = model.params.formula;
    let julia = model.params.julia && formula.supports_julia();
    let t0 = std::time::Instant::now();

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
        let req = FrameRequest { globals: build_globals(&model, &plan, (w, h)), formula, julia, dispatch: plan.dispatch, egui: None };
        renderer.render_offscreen(gpu, &off, &req)?;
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
                let req = FrameRequest {
                    globals: build_globals(&model, &plan, (w, h)),
                    formula,
                    julia,
                    dispatch: plan.dispatch,
                    egui: None,
                };
                renderer.render_offscreen(gpu, &off, &req)?;
                row0 = row1;
            }
            log::info!("sample {}/{} ({:.1}s)", s + 1, opts.samples, t0.elapsed().as_secs_f32());
        }
        plan.dispatch = None;
    }

    // final present pass (optionally with UI)
    let ctx = egui::Context::default();
    ui::setup_style(&ctx);
    let ppp = (h as f32 / 720.0).max(1.0);
    ctx.set_zoom_factor(ppp);
    let mut textures = egui::TexturesDelta::default();
    let mut prims = Vec::new();
    if opts.ui {
        model.stats.device = gpu.device_name.clone();
        model.stats.still_size = (w, h);
        model.stats.preview_size = plan.preview_size;
        model.stats.sample = opts.samples;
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
    }
    let req = FrameRequest {
        globals: build_globals(&model, &plan, (w, h)),
        formula,
        julia,
        dispatch: None,
        egui: opts.ui.then(|| EguiFrame { prims: &prims, textures: &textures, pixels_per_point: ctx.pixels_per_point() }),
    };
    renderer.render_offscreen(gpu, &off, &req)?;
    textures.clear(); // applied
    let px = off.pixels_rgba();
    off.destroy(gpu);
    save_png(&opts.out, w, h, &px)?;
    log::info!("wrote {} in {:.1}s", opts.out.display(), t0.elapsed().as_secs_f32());
    Ok(())
}
