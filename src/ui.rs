//! egui user interface.

use crate::camera::{CamMode, Camera};
use crate::params::{Formula, Params, AO_MODES, COLOR_MODES, PALETTES, TONEMAPPERS};
use crate::presets::{default_camera, presets, Preset};
use crate::scheduler::Quality;
use egui::{Align2, Color32, RichText, Slider};
use std::time::Duration;
use web_time::Instant;

#[derive(Default, Clone)]
pub struct Stats {
    pub fps: f32,
    pub gpu_ms: f32,
    pub scale: f32,
    pub sample: u32,
    pub interactive: bool,
    pub still_size: (u32, u32),
    pub preview_size: (u32, u32),
    pub cam_de: f64,
    pub device: String,
    pub timestamps: bool,
}

pub struct Model {
    pub params: Params,
    pub camera: Camera,
    pub quality: Quality,
    pub cam_mode: CamMode,
    pub move_speed: f32,
    pub look_sensitivity: f32,
    pub horizon_lock: bool,
    pub ui_scale: f32,
    pub panel_open: bool,
    pub show_stats: bool,
    /// Areas covered by the camera cutout, `[left, top, right, bottom]` in points.
    pub safe: [f32; 4],
    pub tap_to_focus: bool,
    pub stats: Stats,
    pub message: Option<(String, Instant)>,
    pub presets: Vec<Preset>,
    /// Where "Reset view" goes: the loaded scene's saved view, or the
    /// formula's default view.
    pub home_camera: Camera,
    /// Saved scenes (None in headless renders).
    pub scenes: Option<crate::scenes::Store>,
    pub saved: Vec<crate::scenes::Entry>,
    /// Name field for saving; filled with the loaded scene's name.
    pub scene_name: String,
    /// The saved scene whose Delete was pressed once and awaits confirmation.
    pub confirm_delete: Option<std::path::PathBuf>,
    /// Set by the UI, consumed by the app.
    pub req_screenshot: bool,
    /// Set focus to the surface under the screen centre (handled by the app).
    pub req_focus_center: bool,
    /// -1..1 while the on-screen fly buttons are held.
    pub hold_move: f32,
    /// Add iterations as the camera gets closer to the surface.
    pub auto_iterations: bool,
    /// Deep-zoom state for this frame (set by the app).
    pub depth: crate::deep::Depth,
    /// The GPU passed the double-float self-test (None while it runs).
    pub deep_available: Option<bool>,
}

impl Default for Model {
    fn default() -> Self {
        let presets = presets();
        Model {
            params: presets[0].params.clone(),
            camera: presets[0].camera,
            quality: Quality::default(),
            cam_mode: CamMode::Fly,
            move_speed: 1.0,
            look_sensitivity: 1.0,
            horizon_lock: true,
            auto_iterations: true,
            depth: Default::default(),
            deep_available: None,
            ui_scale: 1.0,
            panel_open: false,
            show_stats: true,
            safe: [0.0; 4],
            tap_to_focus: true,
            stats: Stats::default(),
            message: None,
            home_camera: presets[0].camera,
            presets,
            scenes: None,
            saved: Vec::new(),
            scene_name: String::new(),
            confirm_delete: None,
            req_screenshot: false,
            req_focus_center: false,
            hold_move: 0.0,
        }
    }
}

impl Model {
    pub fn set_scene_store(&mut self, store: crate::scenes::Store) {
        self.saved = store.list();
        self.scenes = Some(store);
    }

    /// Saves the current settings and view under `scene_name` (or a new
    /// "Scene N" name). The view becomes the scene's home view.
    pub fn save_scene(&mut self) {
        let Some(store) = &self.scenes else { return };
        let mut name = self.scene_name.trim().to_string();
        if name.is_empty() {
            let mut n = self.saved.len() + 1;
            while self.saved.iter().any(|e| e.scene.name.eq_ignore_ascii_case(&format!("Scene {n}"))) {
                n += 1;
            }
            name = format!("Scene {n}");
        }
        let updating = self.saved.iter().any(|e| e.scene.name.eq_ignore_ascii_case(&name));
        let scene = crate::scenes::SavedScene {
            fracteal_scene: crate::scenes::FORMAT_VERSION,
            name: name.clone(),
            saved_at: crate::scenes::now_secs(),
            camera: self.camera,
            // with the iterations added for this zoom, so the scene looks
            // the same when loaded (its view is then the base for adding more)
            params: crate::params::Params { iterations: self.params.iterations + self.depth.extra_iterations, ..self.params.clone() },
        };
        match store.save(&scene, &self.saved) {
            Ok(path) => {
                log::info!("saved scene to {}", path.display());
                self.saved = store.list();
                self.home_camera = self.camera;
                self.scene_name = name.clone();
                self.notify(if updating { format!("Updated \u{201c}{name}\u{201d}") } else { format!("Saved \u{201c}{name}\u{201d}") });
            }
            Err(e) => self.notify(format!("Could not save: {e}")),
        }
    }

    pub fn load_scene(&mut self, i: usize) {
        let Some(e) = self.saved.get(i) else { return };
        let s = e.scene.clone();
        self.params = s.params;
        self.camera = s.camera;
        self.home_camera = s.camera;
        self.scene_name = s.name.clone();
        self.confirm_delete = None;
        self.notify(format!("Scene: {}", s.name));
    }

    pub fn delete_scene(&mut self, i: usize) {
        let (Some(store), Some(e)) = (&self.scenes, self.saved.get(i)) else { return };
        let name = e.scene.name.clone();
        match store.delete(e) {
            Ok(()) => {
                self.saved = store.list();
                self.notify(format!("Deleted \u{201c}{name}\u{201d}"));
            }
            Err(err) => self.notify(format!("Could not delete: {err}")),
        }
        self.confirm_delete = None;
    }

    pub fn notify(&mut self, msg: impl Into<String>) {
        let m = msg.into();
        log::info!("{m}");
        self.message = Some((m, Instant::now()));
    }
}

/// FracTeal brand colours.
pub mod theme {
    use egui::Color32;
    /// Primary accent (teal 500).
    pub const TEAL: Color32 = Color32::from_rgb(20, 184, 166);
    /// Highlights and text accents (teal 300).
    pub const TEAL_LIGHT: Color32 = Color32::from_rgb(94, 234, 212);
    /// Pressed / active widgets (teal 700).
    pub const TEAL_DARK: Color32 = Color32::from_rgb(15, 118, 110);
    /// Deep teal used for panel backgrounds.
    pub const DEEP: Color32 = Color32::from_rgb(8, 28, 30);
    /// Idle widget fill.
    pub const SLATE: Color32 = Color32::from_rgb(24, 48, 50);
}

pub fn setup_style(ctx: &egui::Context) {
    use egui::Stroke;
    use theme::*;
    let mut v = egui::Visuals::dark();
    v.window_fill = Color32::from_rgba_unmultiplied(DEEP.r(), DEEP.g(), DEEP.b(), 232);
    v.panel_fill = v.window_fill;
    v.window_stroke = Stroke::new(1.0, Color32::from_rgba_unmultiplied(20, 184, 166, 110));
    v.window_corner_radius = egui::CornerRadius::same(12);
    v.extreme_bg_color = Color32::from_rgb(4, 16, 18);
    v.faint_bg_color = Color32::from_rgb(14, 36, 38);
    v.hyperlink_color = TEAL_LIGHT;
    v.selection.bg_fill = TEAL_DARK;
    v.selection.stroke = Stroke::new(1.0, TEAL_LIGHT);
    v.slider_trailing_fill = true;

    let w = &mut v.widgets;
    w.noninteractive.bg_stroke = Stroke::new(1.0, Color32::from_rgb(30, 66, 68));
    w.noninteractive.fg_stroke = Stroke::new(1.0, Color32::from_rgb(196, 214, 212));
    w.inactive.bg_fill = SLATE;
    w.inactive.weak_bg_fill = SLATE;
    w.inactive.fg_stroke = Stroke::new(1.0, Color32::from_rgb(220, 236, 234));
    w.hovered.bg_fill = Color32::from_rgb(19, 78, 74);
    w.hovered.weak_bg_fill = Color32::from_rgb(19, 78, 74);
    w.hovered.bg_stroke = Stroke::new(1.0, TEAL);
    w.hovered.fg_stroke = Stroke::new(1.5, Color32::WHITE);
    w.active.bg_fill = TEAL_DARK;
    w.active.weak_bg_fill = TEAL_DARK;
    w.active.bg_stroke = Stroke::new(1.0, TEAL_LIGHT);
    w.active.fg_stroke = Stroke::new(2.0, Color32::WHITE);
    w.open.bg_fill = SLATE;
    w.open.weak_bg_fill = SLATE;
    w.open.bg_stroke = Stroke::new(1.0, TEAL);
    // Always dark: never follow a light system / browser theme.
    ctx.set_theme(egui::ThemePreference::Dark);
    ctx.set_visuals_of(egui::Theme::Dark, v);
    ctx.all_styles_mut(|s| {
        s.spacing.item_spacing = egui::vec2(8.0, 7.0);
        s.spacing.interact_size = egui::vec2(40.0, 26.0);
        s.spacing.slider_width = 150.0;
        s.spacing.button_padding = egui::vec2(10.0, 5.0);
        s.spacing.scroll.bar_width = 10.0;
        s.interaction.tooltip_delay = 0.3;
    });
}

fn sl(ui: &mut egui::Ui, v: &mut f32, r: std::ops::RangeInclusive<f32>, label: &str) -> bool {
    ui.add(Slider::new(v, r).text(label)).changed()
}
fn sl_log(ui: &mut egui::Ui, v: &mut f32, r: std::ops::RangeInclusive<f32>, label: &str) -> bool {
    ui.add(Slider::new(v, r).logarithmic(true).text(label)).changed()
}
/// Number with 4 significant digits; scientific notation outside 0.001..100000.
pub fn fmt_num(v: f64) -> String {
    let a = v.abs();
    if v == 0.0 {
        "0".into()
    } else if !(1e-3..1e5).contains(&a) {
        format!("{v:.3e}")
    } else {
        let decimals = (3 - a.log10().floor() as i32).clamp(0, 6) as usize;
        format!("{v:.decimals$}")
    }
}

/// Logarithmic slider for scale-dependent values. The range only sets where the
/// handle sits: typed or dragged values can go past it (min_positive keeps the
/// value above 0), and the value box accepts scientific notation such as 1e-6.
/// The ×0.9 / ×1.1 buttons step finely, which is easier than dragging on a phone.
fn sl_free(ui: &mut egui::Ui, v: &mut f32, r: std::ops::RangeInclusive<f32>, min_positive: f32, label: &str) -> bool {
    let mut changed = false;
    // Label and fine-step buttons on one row, the slider below: fits a phone.
    ui.horizontal(|ui| {
        ui.label(label);
        for (txt, f) in [("×0.9", 0.9), ("×1.1", 1.1)] {
            if ui.small_button(txt).clicked() {
                *v *= f;
                changed = true;
            }
        }
    });
    changed |= ui
        .add(
            Slider::new(v, r)
                .logarithmic(true)
                .clamping(egui::SliderClamping::Never)
                .custom_formatter(|n, _| fmt_num(n))
                .custom_parser(|s| s.trim().parse::<f64>().ok()),
        )
        .changed();
    if changed && *v < min_positive {
        *v = min_positive;
    }
    changed
}

fn sl_i(ui: &mut egui::Ui, v: &mut i32, r: std::ops::RangeInclusive<i32>, label: &str) -> bool {
    ui.add(Slider::new(v, r).text(label)).changed()
}
fn color(ui: &mut egui::Ui, c: &mut [f32; 3], label: &str) {
    ui.horizontal(|ui| {
        ui.color_edit_button_rgb(c);
        ui.label(label);
    });
}
fn vec3(ui: &mut egui::Ui, v: &mut [f32; 3], r: std::ops::RangeInclusive<f32>, label: &str) {
    ui.label(label);
    for (i, n) in ["x", "y", "z"].iter().enumerate() {
        ui.add(Slider::new(&mut v[i], r.clone()).text(*n));
    }
}
fn combo(ui: &mut egui::Ui, label: &str, v: &mut i32, names: &[&str]) {
    egui::ComboBox::from_label(label)
        .selected_text(names[(*v).clamp(0, names.len() as i32 - 1) as usize])
        .show_ui(ui, |ui| {
            for (i, n) in names.iter().enumerate() {
                ui.selectable_value(v, i as i32, *n);
            }
        });
}

/// The stats line, e.g. "74 fps · 28.4 ms · refining 16/256".
fn stats_text(m: &Model) -> RichText {
    let s = &m.stats;
    let mode = if s.interactive {
        format!("{:.0}% res", s.scale * 100.0)
    } else if s.sample >= m.quality.max_samples {
        "done".to_string()
    } else {
        format!("refining {}/{}", s.sample, m.quality.max_samples)
    };
    let gpu = if s.timestamps { format!(" · {:.1} ms", s.gpu_ms) } else { String::new() };
    let d = &m.depth;
    let mut depth = String::new();
    if d.deep {
        depth += " · deep";
    }
    if d.extra_iterations > 0 {
        depth += &format!(" · +{} it", d.extra_iterations);
    }
    if d.at_limit {
        depth += " · precision limit";
    }
    RichText::new(format!("{:.0} fps{gpu} · {mode}{depth}", s.fps)).monospace().color(Color32::from_rgb(170, 214, 208))
}

/// Draws the whole UI. `ui` is egui's root Ui.
pub fn draw(ui: &mut egui::Ui, m: &mut Model) {
    let ctx = ui.ctx().clone();

    let screen = ctx.content_rect();
    let [safe_l, safe_t, safe_r, safe_b] = m.safe;
    // Narrow (portrait phone): stats go on their own row under the buttons.
    let narrow = screen.width() - safe_l - safe_r < 560.0;

    // ---- top bar: wordmark, menu toggle, photo, stats
    let bar = egui::Area::new(egui::Id::unique("topbar"))
        .anchor(Align2::LEFT_TOP, egui::vec2(8.0 + safe_l, 8.0 + safe_t))
        .show(&ctx, |ui| {
            egui::Frame::new()
                .fill(Color32::from_rgba_unmultiplied(4, 20, 22, 170))
                .stroke(egui::Stroke::new(1.0, Color32::from_rgba_unmultiplied(20, 184, 166, 90)))
                .corner_radius(10)
                .inner_margin(6)
                .show(ui, |ui| {
                    let stats = m.show_stats.then(|| stats_text(m));
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Frac").strong().size(18.0).color(Color32::WHITE));
                        ui.add_space(-ui.spacing().item_spacing.x);
                        ui.label(RichText::new("Teal").strong().size(18.0).color(theme::TEAL_LIGHT));
                        ui.add_space(4.0);
                        let label = if m.panel_open { "Close" } else { "Menu" };
                        if ui.add(egui::Button::new(RichText::new(label).strong()).min_size(egui::vec2(64.0, 34.0))).clicked() {
                            m.panel_open = !m.panel_open;
                        }
                        if ui.add(egui::Button::new("Photo").min_size(egui::vec2(56.0, 34.0))).clicked() {
                            m.req_screenshot = true;
                        }
                        if let (Some(t), false) = (&stats, narrow) {
                            ui.label(t.clone());
                        }
                    });
                    if let (Some(t), true) = (stats, narrow) {
                        ui.label(t);
                    }
                });
        });
    let bar_bottom = bar.response.rect.bottom();

    // ---- toast
    if let Some((msg, t)) = &m.message {
        if t.elapsed() < Duration::from_secs(4) {
            egui::Area::new(egui::Id::unique("toast"))
                .anchor(Align2::CENTER_BOTTOM, egui::vec2(0.0, -24.0 - safe_b))
                .show(&ctx, |ui| {
                    egui::Frame::new()
                        .fill(Color32::from_rgba_unmultiplied(0, 0, 0, 190))
                        .corner_radius(8)
                        .inner_margin(10)
                        .show(ui, |ui| ui.label(RichText::new(msg).color(Color32::WHITE)));
                });
            ctx.request_repaint_after(Duration::from_millis(250));
        } else {
            m.message = None;
        }
    }

    // ---- fly buttons
    m.hold_move = 0.0;
    if m.cam_mode == CamMode::Fly {
        egui::Area::new(egui::Id::unique("flybuttons"))
            .anchor(Align2::RIGHT_BOTTOM, egui::vec2(-20.0 - safe_r, -36.0 - safe_b))
            .show(&ctx, |ui| {
                ui.vertical(|ui| {
                    let big = egui::vec2(76.0, 56.0);
                    let fill = Color32::from_rgba_unmultiplied(15, 118, 110, 170);
                    let f = ui.add(egui::Button::new(RichText::new("Fwd").size(18.0).strong()).fill(fill).min_size(big));
                    let b = ui.add(egui::Button::new(RichText::new("Back").size(18.0).strong()).fill(fill).min_size(big));
                    if f.is_pointer_button_down_on() {
                        m.hold_move = 1.0;
                    }
                    if b.is_pointer_button_down_on() {
                        m.hold_move = -1.0;
                    }
                });
            });
    }

    if !m.panel_open {
        return;
    }

    let width = (screen.width() - safe_l - safe_r - 16.0).min(380.0);
    let top = bar_bottom - screen.top() + 8.0;
    let height = (screen.height() - top - safe_b - 14.0).max(120.0);
    egui::Window::new("Settings")
        .anchor(Align2::LEFT_TOP, egui::vec2(8.0 + safe_l, top))
        .default_width(width)
        .max_height(height)
        .default_height(height)
        .resizable(false)
        .collapsible(false)
        .vscroll(true)
        .show(&ctx, |ui| {
            ui.set_width(width - 20.0);
            panel(ui, m);
        });
}

/// Saved scenes: name field with Save / Update, then one row per scene.
fn my_scenes(ui: &mut egui::Ui, m: &mut Model) {
    ui.label(RichText::new("My scenes").strong());
    ui.horizontal(|ui| {
        let exists = {
            let n = m.scene_name.trim();
            !n.is_empty() && m.saved.iter().any(|e| e.scene.name.eq_ignore_ascii_case(n))
        };
        let w = (ui.available_width() - 80.0).max(80.0);
        let edit = ui.add(egui::TextEdit::singleline(&mut m.scene_name).hint_text("Scene name").desired_width(w));
        let enter = edit.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
        let save = ui
            .button(if exists { "Update" } else { "Save" })
            .on_hover_text("Saves all settings and this view. Loading the scene, and Reset view, return to this view.");
        if save.clicked() || enter {
            m.save_scene();
        }
    });
    if m.saved.is_empty() {
        ui.label(
            RichText::new("Saved scenes appear here. Each keeps its settings and view.")
                .small()
                .color(Color32::GRAY),
        );
        return;
    }
    let (mut load, mut delete) = (None, None);
    for (i, e) in m.saved.iter().enumerate() {
        ui.horizontal(|ui| {
            let current = e.scene.name.eq_ignore_ascii_case(m.scene_name.trim());
            let mut b = egui::Button::new(&e.scene.name).min_size(egui::vec2(140.0, 0.0));
            if current {
                b = b.stroke(egui::Stroke::new(1.0, theme::TEAL_LIGHT));
            }
            if ui.add(b).clicked() {
                load = Some(i);
            }
            if m.confirm_delete.as_ref() == Some(&e.path) {
                if ui.button(RichText::new("Delete").color(Color32::from_rgb(255, 120, 110))).clicked() {
                    delete = Some(i);
                }
                if ui.small_button("Keep").clicked() {
                    m.confirm_delete = None;
                }
            } else if ui.small_button("\u{d7}").on_hover_text("Delete this scene").clicked() {
                m.confirm_delete = Some(e.path.clone());
            }
        });
    }
    if let Some(i) = load {
        m.load_scene(i);
    }
    if let Some(i) = delete {
        m.delete_scene(i);
    }
}

fn panel(ui: &mut egui::Ui, m: &mut Model) {
    egui::CollapsingHeader::new("Scenes").default_open(true).show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            let mut chosen = None;
            for (i, p) in m.presets.iter().enumerate() {
                if ui.button(p.name).clicked() {
                    chosen = Some(i);
                }
            }
            if let Some(i) = chosen {
                m.params = m.presets[i].params.clone();
                m.camera = m.presets[i].camera;
                m.home_camera = m.camera;
                let name = m.presets[i].name;
                m.notify(format!("Scene: {name}"));
            }
        });
        if m.scenes.is_some() {
            ui.separator();
            my_scenes(ui, m);
        }
    });

    egui::CollapsingHeader::new("Fractal").default_open(true).show(ui, |ui| {
        let p = &mut m.params;
        let mut f = p.formula;
        egui::ComboBox::from_label("Formula").selected_text(f.name()).show_ui(ui, |ui| {
            for x in Formula::ALL {
                ui.selectable_value(&mut f, x, x.name());
            }
        });
        if f != p.formula {
            *p = Params::for_formula(f);
            m.camera = default_camera(f);
            m.home_camera = m.camera;
        }
        let p = &mut m.params;
        // a saved deep scene can hold more iterations than the slider shows
        ui.add(Slider::new(&mut p.iterations, 1..=60).clamping(egui::SliderClamping::Edits).text("iterations"));
        ui.checkbox(&mut m.auto_iterations, "Add iterations when zoomed in").on_hover_text(
            "Finer detail appears as you get closer; the count above is used at a normal distance",
        );
        let p = &mut m.params;
        match p.formula {
            Formula::Mandelbulb => {
                sl(ui, &mut p.power, 1.5..=16.0, "power");
                sl(ui, &mut p.phase[0], -180.0..=180.0, "theta phase");
                sl(ui, &mut p.phase[1], -180.0..=180.0, "phi phase");
                sl_log(ui, &mut p.bailout, 1.5..=64.0, "bailout");
            }
            Formula::Mandelbox | Formula::Hybrid => {
                sl(ui, &mut p.box_scale, -3.0..=3.0, "scale");
                sl(ui, &mut p.fold_limit, 0.3..=2.0, "fold limit");
                sl(ui, &mut p.min_radius, 0.0..=1.5, "min radius");
                sl(ui, &mut p.fixed_radius, 0.2..=2.0, "fixed radius");
                if p.formula == Formula::Hybrid {
                    sl(ui, &mut p.power, 1.5..=12.0, "bulb power");
                    sl_i(ui, &mut p.hybrid_period, 1..=4, "bulb iters per box");
                }
                sl_log(ui, &mut p.bailout, 2.0..=1000.0, "bailout");
                vec3(ui, &mut p.ifs_rot, -180.0..=180.0, "rotation per iteration (deg)");
            }
            Formula::Menger | Formula::Sierpinski => {
                sl(ui, &mut p.ifs_scale, 1.2..=4.0, "scale");
                vec3(ui, &mut p.ifs_offset, 0.0..=2.0, "offset");
                vec3(ui, &mut p.ifs_rot, -180.0..=180.0, "rotation per iteration (deg)");
            }
            Formula::QuatJulia => {
                ui.label("julia constant c");
                for (i, n) in ["c.x", "c.y", "c.z", "c.w"].iter().enumerate() {
                    ui.add(Slider::new(&mut p.quat_c[i], -1.5..=1.5).text(*n));
                }
                sl(ui, &mut p.quat_slice, -1.0..=1.0, "4D slice (w)");
            }
            Formula::Kleinian => {
                sl(ui, &mut p.ifs_scale, 0.5..=1.5, "size");
                sl(ui, &mut p.kleinian_thickness, 0.0..=1.5, "thickness");
                vec3(ui, &mut p.ifs_offset, 0.3..=1.5, "box size");
                vec3(ui, &mut p.ifs_rot, -45.0..=45.0, "rotation per iteration (deg)");
            }
        }
        if p.formula.supports_julia() {
            ui.checkbox(&mut p.julia, "Julia mode");
            if p.julia {
                vec3(ui, &mut p.julia_c, -2.0..=2.0, "julia constant");
            }
        }
    });

    egui::CollapsingHeader::new("Ray marching").show(ui, |ui| {
        let p = &mut m.params;
        sl_log(ui, &mut p.detail, 0.1..=10.0, "detail level");
        sl_i(ui, &mut p.max_steps, 32..=1000, "max steps");
        sl(ui, &mut p.step_factor, 0.2..=1.0, "step factor");
        sl_log(ui, &mut p.max_dist, 2.0..=500.0, "max distance");
        sl_log(ui, &mut p.bound_radius, 0.5..=1000.0, "bounding radius");
    });

    egui::CollapsingHeader::new("Lighting").show(ui, |ui| {
        let p = &mut m.params;
        sl(ui, &mut p.sun_azimuth, -180.0..=180.0, "sun azimuth");
        sl(ui, &mut p.sun_elevation, -90.0..=90.0, "sun elevation");
        sl(ui, &mut p.sun_intensity, 0.0..=8.0, "sun intensity");
        color(ui, &mut p.sun_color, "sun colour");
        ui.checkbox(&mut p.shadows, "Soft shadows");
        if p.shadows {
            sl_log(ui, &mut p.shadow_softness, 0.002..=0.5, "shadow softness");
        }
        sl(ui, &mut p.ambient_intensity, 0.0..=3.0, "ambient");
        color(ui, &mut p.ambient_color, "ambient colour");
        combo(ui, "Ambient occlusion", &mut p.ao_mode, &AO_MODES);
        if p.ao_mode > 0 {
            sl(ui, &mut p.ao_strength, 0.0..=1.0, "AO strength");
            sl_log(ui, &mut p.ao_radius, 0.005..=1.0, "AO radius");
        }
        sl(ui, &mut p.specular, 0.0..=3.0, "specular");
        sl_log(ui, &mut p.shininess, 2.0..=512.0, "shininess");
        sl(ui, &mut p.headlight, 0.0..=2.0, "camera light");
        sl(ui, &mut p.reflectivity, 0.0..=1.0, "reflectivity");
        sl_i(ui, &mut p.bounces, 0..=3, "reflection bounces");
    });

    egui::CollapsingHeader::new("Colouring").show(ui, |ui| {
        let p = &mut m.params;
        combo(ui, "Colour mode", &mut p.color_mode, &COLOR_MODES);
        egui::ComboBox::from_label("Palette").selected_text("choose").show_ui(ui, |ui| {
            for pl in PALETTES.iter() {
                if ui.selectable_label(false, pl.name).clicked() {
                    p.palette = [pl.a, pl.b, pl.c, pl.d];
                }
            }
        });
        sl_log(ui, &mut p.color_speed, 0.02..=10.0, "colour speed");
        sl(ui, &mut p.color_offset, 0.0..=1.0, "colour offset");
        sl(ui, &mut p.palette_mix, 0.0..=1.0, "palette amount");
        color(ui, &mut p.base_color, "base colour");
        ui.separator();
        ui.label("Orbit-trap emission (fake lights)");
        sl(ui, &mut p.emit_intensity, 0.0..=10.0, "emission");
        color(ui, &mut p.emit_color, "emission colour");
        sl_log(ui, &mut p.emit_falloff, 0.5..=100.0, "falloff");
        vec3(ui, &mut p.trap_point, -2.0..=2.0, "trap point");
    });

    egui::CollapsingHeader::new("Atmosphere").show(ui, |ui| {
        let p = &mut m.params;
        sl_log(ui, &mut p.fog_density, 0.0001..=5.0, "fog density");
        if ui.button("No fog").clicked() {
            p.fog_density = 0.0;
        }
        color(ui, &mut p.fog_color, "fog colour");
        sl(ui, &mut p.glow_intensity, 0.0..=4.0, "glow");
        color(ui, &mut p.glow_color, "glow colour");
        color(ui, &mut p.sky_top, "sky zenith");
        color(ui, &mut p.sky_horizon, "sky horizon");
        sl(ui, &mut p.sun_disk_size, 0.0..=10.0, "sun disk size (deg)");
        sl(ui, &mut p.sun_disk_intensity, 0.0..=30.0, "sun disk brightness");
    });

    egui::CollapsingHeader::new("Camera & lens").show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.selectable_value(&mut m.cam_mode, CamMode::Fly, "Fly");
            ui.selectable_value(&mut m.cam_mode, CamMode::Orbit, "Orbit");
        });
        let p = &mut m.params;
        sl(ui, &mut p.fov_deg, 10.0..=120.0, "field of view");
        ui.label("Depth of field");
        sl_free(ui, &mut p.dof_blur, 0.0005..=0.5, 0.0, "blur");
        sl_free(ui, &mut p.focus_dist, 1e-6..=50.0, 1e-9, "focus distance");
        ui.horizontal(|ui| {
            if ui.button("Focus on centre").clicked() {
                m.req_focus_center = true;
            }
            if ui.button("No depth of field").clicked() {
                m.params.dof_blur = 0.0;
            }
        });
        ui.checkbox(&mut m.tap_to_focus, "Double-tap sets focus");
        sl_log(ui, &mut m.move_speed, 0.1..=10.0, "move speed");
        sl_log(ui, &mut m.look_sensitivity, 0.2..=5.0, "look sensitivity");
        ui.checkbox(&mut m.horizon_lock, "Lock horizon");
        ui.horizontal(|ui| {
            if ui.button("Level horizon").clicked() {
                m.camera.level();
            }
            if ui.button("Reset view").on_hover_text("Back to this scene's starting view").clicked() {
                m.camera = m.home_camera;
            }
        });
        let c = m.camera.pos;
        ui.label(format!("pos {:.15} {:.15} {:.15}\nsurface distance {:.2e}", c.x, c.y, c.z, m.stats.cam_de));
        ui.label(match m.deep_available {
            None => "Deep zoom: testing the GPU…",
            Some(true) => "Deep zoom: double precision available",
            Some(false) => "Deep zoom: not available on this GPU (zoom stops earlier)",
        });
    });

    egui::CollapsingHeader::new("Post processing").show(ui, |ui| {
        let p = &mut m.params;
        sl_log(ui, &mut p.exposure, 0.05..=10.0, "exposure");
        combo(ui, "Tone mapping", &mut p.tonemap, &TONEMAPPERS);
        sl(ui, &mut p.contrast, 0.5..=2.0, "contrast");
        sl(ui, &mut p.saturation, 0.0..=2.0, "saturation");
        sl(ui, &mut p.vignette, 0.0..=1.0, "vignette");
        sl(ui, &mut p.gamma, 1.0..=3.0, "gamma");
    });

    egui::CollapsingHeader::new("Quality & performance").show(ui, |ui| {
        let q = &mut m.quality;
        egui::ComboBox::from_label("Target fps").selected_text(format!("{:.0}", q.target_fps)).show_ui(ui, |ui| {
            for f in [20.0, 30.0, 45.0, 60.0, 90.0, 120.0] {
                ui.selectable_value(&mut q.target_fps, f, format!("{f:.0}"));
            }
        });
        ui.checkbox(&mut q.auto_scale, "Dynamic resolution while moving");
        if q.auto_scale {
            sl(ui, &mut q.min_scale, 0.1..=1.0, "min scale");
            sl(ui, &mut q.max_scale, 0.1..=1.0, "max scale");
            q.max_scale = q.max_scale.max(q.min_scale);
        } else {
            sl(ui, &mut q.fixed_scale, 0.1..=1.0, "render scale");
        }
        ui.checkbox(&mut q.progressive, "Progressive refinement when still");
        sl(ui, &mut q.still_scale, 0.25..=1.0, "still resolution");
        let mut ms = q.max_samples as i32;
        if sl_i(ui, &mut ms, 1..=4096, "max samples") {
            q.max_samples = ms.max(1) as u32;
        }
        ui.separator();
        sl(ui, &mut m.ui_scale, 0.6..=2.0, "UI scale");
        ui.checkbox(&mut m.show_stats, "Show stats");
        let s = &m.stats;
        ui.label(
            RichText::new(format!(
                "{}\npreview {}x{}  still {}x{}",
                s.device, s.preview_size.0, s.preview_size.1, s.still_size.0, s.still_size.1
            ))
            .small(),
        );
    });

    ui.separator();
    #[cfg(target_os = "android")]
    let help = "1 finger: look / orbit   2 fingers: pinch = move, drag = pan, twist = roll   double tap: focus";
    #[cfg(target_arch = "wasm32")]
    let help = "Mouse: left-drag look / orbit, right-drag pan, wheel or W/S move, A/D strafe, R/F up/down, \
                arrows turn, Q/E roll, Shift faster, double-click focus, P photo\n\
                Touch: 1 finger look / orbit, 2 fingers pinch = move, drag = pan, twist = roll, double tap focus";
    #[cfg(not(any(target_os = "android", target_arch = "wasm32")))]
    let help = "Left-drag: look / orbit   right-drag: pan   wheel or W/S: move   A/D: strafe   R/F: up/down   \
                arrows: turn   Q/E: roll (horizon unlocked)   Shift: faster   double-click: focus   P: photo";
    ui.label(RichText::new(help).small().color(Color32::GRAY));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scenes::Store;
    use glam::Vec3;

    #[test]
    fn save_reset_and_reload_a_scene() {
        let dir = std::env::temp_dir().join(format!("fracteal-ui-scenes-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        let mut m = Model::default();
        m.set_scene_store(Store::new(dir.clone()));
        m.params.power = 5.5;
        m.params.dof_blur = 0.03;
        m.camera = Camera::look_at(glam::DVec3::new(0.3, -1.1, 0.4), glam::DVec3::ZERO);
        let view = m.camera;
        m.scene_name = "  Deep dive ".into();
        m.save_scene();
        assert_eq!(m.saved.len(), 1);
        assert_eq!(m.saved[0].scene.name, "Deep dive");
        assert_eq!(m.home_camera, view, "the saved view becomes the home view");

        // empty name: automatic "Scene 2"
        m.scene_name.clear();
        m.save_scene();
        assert_eq!(m.saved.len(), 2);
        assert!(m.saved.iter().any(|e| e.scene.name == "Scene 2"));

        // a fresh session sees both and restores settings + view
        let mut m2 = Model::default();
        m2.set_scene_store(Store::new(dir.clone()));
        let i = m2.saved.iter().position(|e| e.scene.name == "Deep dive").unwrap();
        m2.camera = Camera::look_at(glam::DVec3::new(3.0, 3.0, 3.0), glam::DVec3::ZERO);
        m2.load_scene(i);
        assert_eq!(m2.params.power, 5.5);
        assert_eq!(m2.params.dof_blur, 0.03);
        assert_eq!(m2.camera, view);
        assert_eq!(m2.home_camera, view);

        let i = m2.saved.iter().position(|e| e.scene.name == "Scene 2").unwrap();
        m2.delete_scene(i);
        assert_eq!(m2.saved.len(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
