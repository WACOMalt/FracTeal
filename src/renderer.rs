//! Frame rendering with wgpu: the fractal pass (fragment-shader ray marcher)
//! and the present / tone-mapping pass. wgpu picks the backend: Vulkan on
//! Android and Linux, Metal on Apple, DX12 on Windows, WebGPU or WebGL2 in a
//! browser.
//!
//! Images (all the same HDR format, rgba32float where it can be rendered to,
//! else rgba16float):
//! * `preview`: interactive frames, drawn at a reduced resolution.
//! * `accum`: the running average of still samples.
//! * `scratch`: a still pass reads `accum`, writes the new average for its
//!   band of rows here, and the band is then copied back into `accum`.

use crate::params::{Formula, GpuGlobals};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

/// One fractal pass: rows [row0, row1) of an image `width` pixels wide.
#[derive(Clone, Copy, Debug)]
pub struct Dispatch {
    pub width: u32,
    pub row0: u32,
    pub row1: u32,
    pub still: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct ComputeTiming {
    pub gpu_ms: f32,
    pub dispatch: Dispatch,
}

#[derive(Clone, Copy, Debug)]
pub struct FrameRequest {
    pub globals: GpuGlobals,
    pub formula: Formula,
    pub julia: bool,
    /// double-float (deep zoom) shader variant
    pub deep: bool,
    pub dispatch: Option<Dispatch>,
}

const GLOBALS_WGSL: &str = include_str!("../shaders/globals.wgsl");
const DF64_WGSL: &str = include_str!("../shaders/df64.wgsl");
const FRACTAL_WGSL: &str = include_str!("../shaders/fractal.wgsl");
const PRESENT_WGSL: &str = include_str!("../shaders/present.wgsl");
const BLIT_WGSL: &str = include_str!("../shaders/blit.wgsl");

/// Device features FracTeal uses when the adapter has them.
pub fn wanted_features(adapter: &wgpu::Adapter) -> wgpu::Features {
    adapter.features() & wgpu::Features::TIMESTAMP_QUERY
}

/// Device limits: what egui-wgpu asks for (WebGL2 downlevel limits on GL).
pub fn wanted_limits(adapter: &wgpu::Adapter) -> wgpu::Limits {
    let base = if adapter.get_info().backend == wgpu::Backend::Gl {
        wgpu::Limits::downlevel_webgl2_defaults()
    } else {
        wgpu::Limits::default()
    };
    wgpu::Limits { max_texture_dimension_2d: 8192.min(adapter.limits().max_texture_dimension_2d), ..base }
}

/// The best HDR format the adapter can render to and read in a shader.
pub fn choose_hdr_format(adapter: &wgpu::Adapter) -> wgpu::TextureFormat {
    let need = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
    for f in [wgpu::TextureFormat::Rgba32Float, wgpu::TextureFormat::Rgba16Float] {
        if adapter.get_texture_format_features(f).allowed_usages.contains(need) {
            return f;
        }
    }
    log::warn!("no float render target format, falling back to rgba8");
    wgpu::TextureFormat::Rgba8Unorm
}

// ------------------------------------------------------------------ GPU timer

const IDLE: u8 = 0;
const MAPPED: u8 = 1;
const FAILED: u8 = 2;

enum SlotState {
    Idle,
    /// Recorded into a command buffer that is submitted after `prepare`.
    Recorded(Dispatch),
    /// map_async called; `ready` says when the result can be read.
    Mapping(Dispatch),
}

struct TimerSlot {
    query: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    readback: wgpu::Buffer,
    state: SlotState,
    ready: Arc<AtomicU8>,
}

struct Timer {
    slots: Vec<TimerSlot>,
    period_ns: f32,
}

impl Timer {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Timer {
        let slots = (0..4)
            .map(|_| TimerSlot {
                query: device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("fractal timer"),
                    ty: wgpu::QueryType::Timestamp,
                    count: 2,
                }),
                resolve: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("timer resolve"),
                    size: 16,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }),
                readback: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("timer readback"),
                    size: 16,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                state: SlotState::Idle,
                ready: Arc::new(AtomicU8::new(IDLE)),
            })
            .collect();
        Timer { slots, period_ns: queue.get_timestamp_period() }
    }

    /// Advances slots: maps the ones submitted since the last call and reads
    /// the finished ones.
    fn update(&mut self, out: &mut Vec<ComputeTiming>) {
        for s in &mut self.slots {
            match s.state {
                SlotState::Idle => {}
                SlotState::Recorded(d) => {
                    s.ready.store(IDLE, Ordering::Release);
                    let ready = s.ready.clone();
                    s.readback.map_async(wgpu::MapMode::Read, .., move |r| {
                        ready.store(if r.is_ok() { MAPPED } else { FAILED }, Ordering::Release);
                    });
                    s.state = SlotState::Mapping(d);
                }
                SlotState::Mapping(d) => match s.ready.load(Ordering::Acquire) {
                    MAPPED => {
                        let ts: Option<[u64; 2]> = s
                            .readback
                            .get_mapped_range(..)
                            .ok()
                            .map(|view| bytemuck::pod_read_unaligned(&view[..16]));
                        s.readback.unmap();
                        if let Some(ts) = ts.filter(|ts| ts[1] > ts[0]) {
                            let gpu_ms = ((ts[1] - ts[0]) as f64 * self.period_ns as f64 / 1.0e6) as f32;
                            out.push(ComputeTiming { gpu_ms, dispatch: d });
                        }
                        s.state = SlotState::Idle;
                    }
                    FAILED => s.state = SlotState::Idle,
                    _ => {}
                },
            }
        }
    }

    fn free_slot(&self) -> Option<usize> {
        self.slots.iter().position(|s| matches!(s.state, SlotState::Idle))
    }
}

// ------------------------------------------------------------------ images

struct Images {
    size: (u32, u32),
    // the textures are kept alive with their views
    #[allow(dead_code)]
    accum: wgpu::Texture,
    #[allow(dead_code)]
    scratch: wgpu::Texture,
    #[allow(dead_code)]
    preview: wgpu::Texture,
    accum_view: wgpu::TextureView,
    scratch_view: wgpu::TextureView,
    preview_view: wgpu::TextureView,
    fractal_bind: wgpu::BindGroup,
    present_bind: wgpu::BindGroup,
    /// blit source: `scratch`
    blit_bind: wgpu::BindGroup,
}

pub struct Renderer {
    pub target_format: wgpu::TextureFormat,
    pub hdr_format: wgpu::TextureFormat,
    pub backend: wgpu::Backend,
    pub adapter_name: String,
    globals: wgpu::Buffer,
    fractal_layout: wgpu::BindGroupLayout,
    present_layout: wgpu::BindGroupLayout,
    fractal_pipeline_layout: wgpu::PipelineLayout,
    fractal_pipelines: HashMap<(Formula, bool, bool), wgpu::RenderPipeline>,
    present_pipeline: wgpu::RenderPipeline,
    blit_layout: wgpu::BindGroupLayout,
    blit_pipeline: wgpu::RenderPipeline,
    images: Option<Images>,
    timer: Option<Timer>,
    timings: Vec<ComputeTiming>,
}

fn uniform_entry() -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<GpuGlobals>() as u64),
        },
        count: None,
    }
}

fn texture_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn fullscreen_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

impl Renderer {
    /// `target_format`: format of the surface / texture the present pass draws to.
    pub fn new(
        adapter: &wgpu::Adapter,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_format: wgpu::TextureFormat,
    ) -> Renderer {
        let info = adapter.get_info();
        let hdr_format = choose_hdr_format(adapter);
        log::info!(
            "GPU: {} ({:?}), output {target_format:?}, HDR images {hdr_format:?}, timestamps {}",
            info.name,
            info.backend,
            device.features().contains(wgpu::Features::TIMESTAMP_QUERY)
        );
        let globals = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals"),
            size: std::mem::size_of::<GpuGlobals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let fractal_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fractal"),
            entries: &[uniform_entry(), texture_entry(1)],
        });
        let present_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("present"),
            entries: &[uniform_entry(), texture_entry(1), texture_entry(2)],
        });
        let fractal_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fractal"),
            bind_group_layouts: &[Some(&fractal_layout)],
            immediate_size: 0,
        });
        let present_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("present"),
            bind_group_layouts: &[Some(&present_layout)],
            immediate_size: 0,
        });
        let srgb = target_format.is_srgb();
        let src = format!("{GLOBALS_WGSL}\nconst SRGB_TARGET: bool = {srgb};\n{PRESENT_WGSL}");
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("present"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let present_pipeline = fullscreen_pipeline(device, "present", &present_pipeline_layout, &module, target_format);
        let blit_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("blit"),
            entries: &[texture_entry(0)],
        });
        let blit_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("blit"),
            bind_group_layouts: &[Some(&blit_layout)],
            immediate_size: 0,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("blit"),
            source: wgpu::ShaderSource::Wgsl(BLIT_WGSL.into()),
        });
        let blit_pipeline = fullscreen_pipeline(device, "blit", &blit_pipeline_layout, &module, hdr_format);
        let timer = device.features().contains(wgpu::Features::TIMESTAMP_QUERY).then(|| Timer::new(device, queue));
        Renderer {
            target_format,
            hdr_format,
            backend: info.backend,
            adapter_name: info.name,
            globals,
            fractal_layout,
            present_layout,
            fractal_pipeline_layout,
            fractal_pipelines: HashMap::new(),
            present_pipeline,
            blit_layout,
            blit_pipeline,
            images: None,
            timer,
            timings: Vec::new(),
        }
    }

    pub fn timestamps_supported(&self) -> bool {
        self.timer.is_some()
    }

    /// GPU times of finished fractal passes since the last call.
    pub fn take_timings(&mut self) -> Vec<ComputeTiming> {
        std::mem::take(&mut self.timings)
    }

    /// Compiles the pipeline for a formula variant (first use only).
    fn ensure_pipeline(&mut self, device: &wgpu::Device, formula: Formula, julia: bool, deep: bool) {
        if self.fractal_pipelines.contains_key(&(formula, julia, deep)) {
            return;
        }
        let t0 = web_time::Instant::now();
        let src = format!(
            "{GLOBALS_WGSL}\n{DF64_WGSL}\nconst FORMULA: i32 = {};\nconst JULIA: bool = {julia};\nconst DEEP: bool = {deep};\n{FRACTAL_WGSL}",
            formula as i32
        );
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fractal"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let p = fullscreen_pipeline(device, "fractal", &self.fractal_pipeline_layout, &module, self.hdr_format);
        log::info!("compiled fractal pipeline {formula:?} julia={julia} deep={deep} in {:?}", t0.elapsed());
        self.fractal_pipelines.insert((formula, julia, deep), p);
    }

    /// (Re)creates the HDR images when the output size changes.
    pub fn ensure_images(&mut self, device: &wgpu::Device, size: (u32, u32)) {
        let size = (size.0.max(1), size.1.max(1));
        if self.images.as_ref().map(|i| i.size) == Some(size) {
            return;
        }
        let make = |label: &str| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.hdr_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        };
        // new textures start out zeroed (black)
        let accum = make("accum");
        let scratch = make("scratch");
        let preview = make("preview");
        let accum_view = accum.create_view(&Default::default());
        let scratch_view = scratch.create_view(&Default::default());
        let preview_view = preview.create_view(&Default::default());
        let fractal_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fractal"),
            layout: &self.fractal_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.globals.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&accum_view) },
            ],
        });
        let present_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("present"),
            layout: &self.present_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.globals.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&accum_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&preview_view) },
            ],
        });
        let blit_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("blit"),
            layout: &self.blit_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&scratch_view) }],
        });
        log::info!("HDR images {}x{}", size.0, size.1);
        self.images = Some(Images {
            size,
            accum,
            scratch,
            preview,
            accum_view,
            scratch_view,
            preview_view,
            fractal_bind,
            present_bind,
            blit_bind,
        });
    }

    /// Uploads the frame's uniforms and records its fractal pass (if any) into
    /// `encoder`. Call once per frame, before `paint`.
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        req: &FrameRequest,
    ) {
        if let Some(t) = &mut self.timer {
            t.update(&mut self.timings);
        }
        let screen = (req.globals.screen[0].max(1) as u32, req.globals.screen[1].max(1) as u32);
        self.ensure_images(device, screen);
        queue.write_buffer(&self.globals, 0, bytemuck::bytes_of(&req.globals));
        let Some(d) = req.dispatch else { return };
        if d.row1 <= d.row0 || d.width == 0 {
            return;
        }
        self.ensure_pipeline(device, req.formula, req.julia, req.deep);
        let pipeline = &self.fractal_pipelines[&(req.formula, req.julia, req.deep)];
        let img = self.images.as_ref().unwrap();
        let target = (req.globals.target[0].max(1) as u32, req.globals.target[1].max(1) as u32);
        // keep inside the images (the screen may have just changed size)
        let width = d.width.min(img.size.0);
        let row1 = d.row1.min(img.size.1);
        if d.row0 >= row1 {
            return;
        }
        let slot = self.timer.as_ref().and_then(|t| t.free_slot());
        let ts = slot.map(|i| wgpu::RenderPassTimestampWrites {
            query_set: &self.timer.as_ref().unwrap().slots[i].query,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: Some(1),
        });
        {
            let view = if d.still { &img.scratch_view } else { &img.preview_view };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("fractal"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: ts,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_viewport(0.0, 0.0, target.0.min(img.size.0) as f32, target.1.min(img.size.1) as f32, 0.0, 1.0);
            pass.set_scissor_rect(0, d.row0, width, row1 - d.row0);
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &img.fractal_bind, &[]);
            pass.draw(0..3, 0..1);
        }
        if d.still {
            // copy the new band into accum with a draw: GL cannot copy float
            // textures with copy_texture_to_texture
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("band to accum"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &img.accum_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_scissor_rect(0, d.row0, width, row1 - d.row0);
            pass.set_pipeline(&self.blit_pipeline);
            pass.set_bind_group(0, &img.blit_bind, &[]);
            pass.draw(0..3, 0..1);
        }
        if let (Some(i), Some(t)) = (slot, &mut self.timer) {
            let s = &mut t.slots[i];
            encoder.resolve_query_set(&s.query, 0..2, &s.resolve, 0);
            encoder.copy_buffer_to_buffer(&s.resolve, 0, &s.readback, 0, 16);
            s.state = SlotState::Recorded(d);
        }
    }

    /// Copies the raw HDR scratch image (the last still band) into `view`, a
    /// texture of `hdr_format` (for debugging).
    pub fn copy_scratch(&self, encoder: &mut wgpu::CommandEncoder, view: &wgpu::TextureView) {
        let Some(img) = &self.images else { return };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("debug copy"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.blit_pipeline);
        pass.set_bind_group(0, &img.blit_bind, &[]);
        pass.draw(0..3, 0..1);
    }

    /// Draws the tone-mapped image over the whole viewport of `pass`.
    pub fn paint(&self, pass: &mut wgpu::RenderPass<'_>) {
        let Some(img) = &self.images else { return };
        pass.set_pipeline(&self.present_pipeline);
        pass.set_bind_group(0, &img.present_bind, &[]);
        pass.draw(0..3, 0..1);
    }

    /// Records a present pass into `view` (a texture of `target_format`).
    pub fn present_to(&self, encoder: &mut wgpu::CommandEncoder, view: &wgpu::TextureView) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("present offscreen"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        self.paint(&mut pass);
    }
}

// ------------------------------------------------------------------ readback

/// An offscreen colour target whose pixels are read back asynchronously
/// (Photo button, headless renders).
pub struct Readback {
    pub width: u32,
    pub height: u32,
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    format: wgpu::TextureFormat,
    buffer: wgpu::Buffer,
    /// bytes per pixel
    bpp: u32,
    padded_row: u32,
    state: Arc<AtomicU8>,
    mapping: bool,
}

impl Readback {
    pub fn new(device: &wgpu::Device, width: u32, height: u32, format: wgpu::TextureFormat) -> Readback {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("readback"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        let bpp = format.block_copy_size(None).unwrap_or(4);
        let padded_row = (width * bpp).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: (padded_row * height) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Readback {
            width,
            height,
            texture,
            view,
            format,
            buffer,
            bpp,
            padded_row,
            state: Arc::new(AtomicU8::new(IDLE)),
            mapping: false,
        }
    }

    /// Records the copy of the texture into the readback buffer.
    pub fn copy(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.copy_texture_to_buffer(
            self.texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &self.buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.padded_row),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d { width: self.width, height: self.height, depth_or_array_layers: 1 },
        );
    }

    /// Starts mapping; call after the copy was submitted.
    pub fn start_map(&mut self) {
        self.state.store(IDLE, Ordering::Release);
        let s = self.state.clone();
        self.buffer.map_async(wgpu::MapMode::Read, .., move |r| {
            s.store(if r.is_ok() { MAPPED } else { FAILED }, Ordering::Release);
        });
        self.mapping = true;
    }

    /// Tightly packed pixels (RGBA8 for 8-bit formats) once the map finished
    /// (None = not yet).
    /// Err if mapping failed.
    pub fn try_pixels(&mut self) -> Option<Result<Vec<u8>, String>> {
        match self.state.load(Ordering::Acquire) {
            MAPPED => {}
            FAILED => return Some(Err("GPU readback failed".into())),
            _ => return None,
        }
        let row = (self.width * self.bpp) as usize;
        let mut px = Vec::with_capacity(row * self.height as usize);
        {
            let view = match self.buffer.get_mapped_range(..) {
                Ok(v) => v,
                Err(e) => {
                    self.mapping = false;
                    return Some(Err(format!("GPU readback failed: {e:?}")));
                }
            };
            for y in 0..self.height as usize {
                let o = y * self.padded_row as usize;
                px.extend_from_slice(&view[o..o + row]);
            }
        }
        self.buffer.unmap();
        self.mapping = false;
        self.state.store(IDLE, Ordering::Release);
        if matches!(self.format, wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb) {
            for p in px.chunks_exact_mut(4) {
                p.swap(0, 2);
            }
        }
        Some(Ok(px))
    }
}

// ------------------------------------------------------------ df64 self-test

const DF64_TEST_WGSL: &str = include_str!("../shaders/df64_test.wgsl");
const DF64_TEST_N: usize = 64;
const DF64_TEST_ROWS: u32 = 6;

/// Checks that this GPU's shader compiler keeps the double-float arithmetic
/// of the deep-zoom shader exact: some compilers rearrange the error terms,
/// which would turn deep views into noise. Runs once; the result arrives a
/// few frames later through `poll`.
pub struct Df64Test {
    readback: Readback,
    inputs: Vec<(f64, f64)>,
}

impl Df64Test {
    pub fn start(device: &wgpu::Device, queue: &wgpu::Queue) -> Df64Test {
        // reproducible inputs with all 48 bits set: a in [1, 2), b in [0.1, 0.9)
        let mut seed = 0x2545F4914F6CDD1Du64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let split = |x: f64| {
            let hi = x as f32;
            (hi, (x - hi as f64) as f32)
        };
        let mut data = Vec::with_capacity(DF64_TEST_N * 4);
        let mut inputs = Vec::with_capacity(DF64_TEST_N);
        for _ in 0..DF64_TEST_N {
            let (ah, al) = split(1.0 + rnd());
            let (bh, bl) = split(0.1 + 0.8 * rnd());
            data.extend_from_slice(&[ah, al, bh, bl]);
            inputs.push((ah as f64 + al as f64, bh as f64 + bl as f64));
        }
        let globals = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("df64 test globals"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&globals, 0, bytemuck::cast_slice(&[0.0f32, 0.0, 0.0, 1.0]));
        let input_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("df64 test inputs"),
            size: (data.len() * 4) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&input_buf, 0, bytemuck::cast_slice(&data));
        let uniform = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("df64 test"),
            entries: &[uniform(0), uniform(1)],
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("df64 test"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: globals.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: input_buf.as_entire_binding() },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("df64 test"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let src = format!(
            "struct Globals {{ camLo: vec4<f32> }};\n@group(0) @binding(0) var<uniform> G: Globals;\n{DF64_WGSL}\n{}",
            DF64_TEST_WGSL.replace("-> @location(0) vec4<f32>", "-> @location(0) vec4<u32>").replace(
                "return vec4<f32>(r, 0.0, 1.0);",
                "return vec4<u32>(bitcast<u32>(r.x), bitcast<u32>(r.y), 0u, 1u);"
            )
        );
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("df64 test"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let format = wgpu::TextureFormat::Rgba32Uint;
        let pipeline = fullscreen_pipeline(device, "df64 test", &pipeline_layout, &module, format);
        let mut readback = Readback::new(device, DF64_TEST_N as u32, DF64_TEST_ROWS, format);
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("df64 test"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &readback.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.draw(0..3, 0..1);
        }
        readback.copy(&mut enc);
        queue.submit([enc.finish()]);
        readback.start_map();
        Df64Test { readback, inputs }
    }

    /// The largest relative error of the GPU's double-float results once
    /// they arrived (about 1e-14 when the arithmetic works, 1e-8 or worse
    /// when the compiler broke it).
    pub fn poll(&mut self) -> Option<Result<f64, String>> {
        let px = match self.readback.try_pixels()? {
            Ok(p) => p,
            Err(e) => return Some(Err(e)),
        };
        let word = |i: usize| f32::from_bits(u32::from_le_bytes(px[i * 4..i * 4 + 4].try_into().unwrap()));
        let mut worst = 0.0f64;
        let mut row_worst = [0.0f64; DF64_TEST_ROWS as usize];
        for row in 0..DF64_TEST_ROWS as usize {
            for (x, &(a, b)) in self.inputs.iter().enumerate() {
                let want = match row {
                    0 => a + b,
                    1 => a * b,
                    2 => a / b,
                    3 => a.sqrt(),
                    4 => a * b + b,
                    _ => a * a - b,
                };
                let o = (row * DF64_TEST_N + x) * 4;
                let got = word(o) as f64 + word(o + 1) as f64;
                let err = ((got - want) / want).abs();
                let err = if err.is_nan() { 1.0 } else { err };
                row_worst[row] = row_worst[row].max(err);
                worst = worst.max(err);
            }
        }
        log::debug!("double-float self-test errors per operation: {:?}", row_worst.map(|e| format!("{e:.1e}")));
        Some(Ok(worst))
    }
}

/// Largest relative error at which deep zoom is used.
pub const DF64_MAX_ERROR: f64 = 1e-12;
