//! Frame rendering: fractal compute pass, present/tonemap pass and egui overlay.

use crate::egui_painter::EguiPainter;
use crate::gpu::{image_barrier, Buffer, Gpu, Image, Result};
use crate::params::{Formula, GpuGlobals};
use crate::swapchain::Swapchain;
use ash::vk;
use std::collections::HashMap;

pub const FRAMES: usize = 2;
pub const ACCUM_FORMAT: vk::Format = vk::Format::R32G32B32A32_SFLOAT;
pub const PREVIEW_FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;

struct Frame {
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    acquire: vk::Semaphore,
    query_pool: Option<vk::QueryPool>,
    pending_timing: Option<Dispatch>,
    staging: Vec<Buffer>,
}

/// One compute dispatch: rows [row0, row1) of an image `width` pixels wide.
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

pub struct EguiFrame<'a> {
    pub prims: &'a [egui::ClippedPrimitive],
    pub textures: &'a egui::TexturesDelta,
    pub pixels_per_point: f32,
}

pub struct FrameRequest<'a> {
    pub globals: GpuGlobals,
    pub formula: Formula,
    pub julia: bool,
    pub dispatch: Option<Dispatch>,
    pub egui: Option<EguiFrame<'a>>,
}

pub enum FrameResult {
    Presented,
    /// Nothing was rendered (swapchain out of date at acquire); egui texture
    /// updates were not consumed and the swapchain must be recreated.
    Skipped,
    /// Swapchain is out of date / suboptimal and must be recreated.
    Recreate,
}

/// Offscreen colour target with a host-readable copy (screenshots, headless).
pub struct Offscreen {
    pub image: Image,
    pub framebuffer: vk::Framebuffer,
    pub readback: Buffer,
}

impl Offscreen {
    /// Returns tightly packed RGBA8 pixels.
    pub fn pixels_rgba(&self) -> Vec<u8> {
        let n = (self.image.width * self.image.height * 4) as usize;
        let mut px = self.readback.read(n).to_vec();
        if matches!(self.image.format, vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB) {
            for p in px.chunks_exact_mut(4) {
                p.swap(0, 2);
            }
        }
        px
    }

    pub fn destroy(&self, gpu: &Gpu) {
        unsafe { gpu.device.destroy_framebuffer(self.framebuffer, None) };
        gpu.destroy_image(&self.image);
        gpu.destroy_buffer(&self.readback);
    }
}

pub struct Renderer {
    pub color_format: vk::Format,
    pub render_pass: vk::RenderPass,
    pub render_pass_offscreen: vk::RenderPass,
    set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    comp_shader: vk::ShaderModule,
    compute_pipelines: HashMap<(Formula, bool), vk::Pipeline>,
    present_pipeline: vk::Pipeline,
    desc_pool: vk::DescriptorPool,
    sets: Vec<vk::DescriptorSet>,
    ubos: Vec<Buffer>,
    accum: Option<Image>,
    preview: Option<Image>,
    frames: Vec<Frame>,
    frame_idx: usize,
    pub egui: EguiPainter,
    timings: Vec<ComputeTiming>,
}

fn make_render_pass(gpu: &Gpu, format: vk::Format, final_layout: vk::ImageLayout) -> Result<vk::RenderPass> {
    let att = [vk::AttachmentDescription::default()
        .format(format)
        .samples(vk::SampleCountFlags::TYPE_1)
        .load_op(vk::AttachmentLoadOp::CLEAR)
        .store_op(vk::AttachmentStoreOp::STORE)
        .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
        .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .final_layout(final_layout)];
    let refs = [vk::AttachmentReference { attachment: 0, layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL }];
    let sub = [vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .color_attachments(&refs)];
    let deps = [
        vk::SubpassDependency::default()
            .src_subpass(vk::SUBPASS_EXTERNAL)
            .dst_subpass(0)
            .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .dst_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .src_access_mask(vk::AccessFlags::empty())
            .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE),
        vk::SubpassDependency::default()
            .src_subpass(0)
            .dst_subpass(vk::SUBPASS_EXTERNAL)
            .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .dst_stage_mask(vk::PipelineStageFlags::TRANSFER)
            .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ),
    ];
    let info = vk::RenderPassCreateInfo::default().attachments(&att).subpasses(&sub).dependencies(&deps);
    Ok(unsafe { gpu.device.create_render_pass(&info, None)? })
}

impl Renderer {
    pub fn new(gpu: &Gpu, color_format: vk::Format) -> Result<Renderer> {
        let d = &gpu.device;
        // Without VK_KHR_swapchain (headless) PRESENT_SRC_KHR is not a valid layout.
        let present_layout = if gpu.swapchain_loader.is_some() {
            vk::ImageLayout::PRESENT_SRC_KHR
        } else {
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL
        };
        let render_pass = make_render_pass(gpu, color_format, present_layout)?;
        let render_pass_offscreen = make_render_pass(gpu, color_format, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
        unsafe {
            let stages = vk::ShaderStageFlags::COMPUTE | vk::ShaderStageFlags::FRAGMENT;
            let bindings = [
                vk::DescriptorSetLayoutBinding::default()
                    .binding(0)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(stages),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .descriptor_count(1)
                    .stage_flags(stages),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(2)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .descriptor_count(1)
                    .stage_flags(stages),
            ];
            let set_layout =
                d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)?;
            let sls = [set_layout];
            let pipeline_layout = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sls), None)?;

            let comp_shader = gpu.create_shader(include_bytes!(concat!(env!("OUT_DIR"), "/fractal.comp.spv")))?;

            // present pipeline
            let vs = gpu.create_shader(include_bytes!(concat!(env!("OUT_DIR"), "/fullscreen.vert.spv")))?;
            let fs = gpu.create_shader(include_bytes!(concat!(env!("OUT_DIR"), "/present.frag.spv")))?;
            let st = [
                vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vs).name(c"main"),
                vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fs).name(c"main"),
            ];
            let vi = vk::PipelineVertexInputStateCreateInfo::default();
            let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let vp = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
            let rs = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .cull_mode(vk::CullModeFlags::NONE)
                .line_width(1.0);
            let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let att = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA)];
            let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&att);
            let dyns = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
            let ds = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyns);
            let info = vk::GraphicsPipelineCreateInfo::default()
                .stages(&st)
                .vertex_input_state(&vi)
                .input_assembly_state(&ia)
                .viewport_state(&vp)
                .rasterization_state(&rs)
                .multisample_state(&ms)
                .color_blend_state(&cb)
                .dynamic_state(&ds)
                .layout(pipeline_layout)
                .render_pass(render_pass)
                .subpass(0);
            let present_pipeline = d
                .create_graphics_pipelines(gpu.pipeline_cache, &[info], None)
                .map_err(|(_, e)| e)?[0];
            d.destroy_shader_module(vs, None);
            d.destroy_shader_module(fs, None);

            let pool_sizes = [
                vk::DescriptorPoolSize { ty: vk::DescriptorType::UNIFORM_BUFFER, descriptor_count: FRAMES as u32 },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_IMAGE, descriptor_count: 2 * FRAMES as u32 },
            ];
            let desc_pool = d.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default().max_sets(FRAMES as u32).pool_sizes(&pool_sizes),
                None,
            )?;
            let layouts = vec![set_layout; FRAMES];
            let sets = d.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default().descriptor_pool(desc_pool).set_layouts(&layouts),
            )?;
            let mut ubos = Vec::new();
            for &set in &sets {
                let ubo = gpu.create_buffer(
                    std::mem::size_of::<GpuGlobals>() as u64,
                    vk::BufferUsageFlags::UNIFORM_BUFFER,
                    true,
                )?;
                let bi = [vk::DescriptorBufferInfo { buffer: ubo.buffer, offset: 0, range: vk::WHOLE_SIZE }];
                let w = vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(&bi);
                d.update_descriptor_sets(&[w], &[]);
                ubos.push(ubo);
            }

            let mut frames = Vec::new();
            for _ in 0..FRAMES {
                let query_pool = if gpu.timestamp_period.is_some() {
                    Some(d.create_query_pool(
                        &vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2),
                        None,
                    )?)
                } else {
                    None
                };
                frames.push(Frame {
                    cmd: gpu.alloc_command_buffer()?,
                    fence: d.create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None)?,
                    acquire: d.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?,
                    query_pool,
                    pending_timing: None,
                    staging: Vec::new(),
                });
            }

            let egui = EguiPainter::new(gpu, render_pass)?;
            Ok(Renderer {
                color_format,
                render_pass,
                render_pass_offscreen,
                set_layout,
                pipeline_layout,
                comp_shader,
                compute_pipelines: HashMap::new(),
                present_pipeline,
                desc_pool,
                sets,
                ubos,
                accum: None,
                preview: None,
                frames,
                frame_idx: 0,
                egui,
                timings: Vec::new(),
            })
        }
    }

    fn compute_pipeline(&mut self, gpu: &Gpu, formula: Formula, julia: bool) -> Result<vk::Pipeline> {
        if let Some(&p) = self.compute_pipelines.get(&(formula, julia)) {
            return Ok(p);
        }
        let t0 = std::time::Instant::now();
        let data: [u32; 2] = [formula as u32, julia as u32];
        let entries = [
            vk::SpecializationMapEntry { constant_id: 0, offset: 0, size: 4 },
            vk::SpecializationMapEntry { constant_id: 1, offset: 4, size: 4 },
        ];
        let spec = vk::SpecializationInfo::default().map_entries(&entries).data(bytemuck::cast_slice(&data));
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(self.comp_shader)
            .name(c"main")
            .specialization_info(&spec);
        let info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(self.pipeline_layout);
        let p = unsafe {
            gpu.device
                .create_compute_pipelines(gpu.pipeline_cache, &[info], None)
                .map_err(|(_, e)| e)?[0]
        };
        log::info!("compiled compute pipeline {formula:?} julia={julia} in {:?}", t0.elapsed());
        self.compute_pipelines.insert((formula, julia), p);
        Ok(p)
    }

    /// Size of the accumulation / preview images (None before `ensure_images`).
    pub fn image_sizes(&self) -> Option<((u32, u32), (u32, u32))> {
        Some((
            (self.accum.as_ref()?.width, self.accum.as_ref()?.height),
            (self.preview.as_ref()?.width, self.preview.as_ref()?.height),
        ))
    }

    /// (Re)creates the HDR images if their size changed. Returns true if recreated.
    pub fn ensure_images(&mut self, gpu: &Gpu, accum: (u32, u32), preview: (u32, u32)) -> Result<bool> {
        if self.image_sizes() == Some((accum, preview)) {
            return Ok(false);
        }
        gpu.wait_idle();
        if let Some(i) = self.accum.take() {
            gpu.destroy_image(&i);
        }
        if let Some(i) = self.preview.take() {
            gpu.destroy_image(&i);
        }
        let usage = vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_DST;
        let a = gpu.create_image(accum.0.max(1), accum.1.max(1), ACCUM_FORMAT, usage)?;
        let p = gpu.create_image(preview.0.max(1), preview.1.max(1), PREVIEW_FORMAT, usage)?;
        gpu.one_shot(|cmd| unsafe {
            let barriers = [a.image, p.image].map(|img| {
                image_barrier(
                    img,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::GENERAL,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::TRANSFER_WRITE,
                )
            });
            gpu.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &barriers,
            );
            let clear = vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] };
            for img in [a.image, p.image] {
                gpu.device.cmd_clear_color_image(cmd, img, vk::ImageLayout::GENERAL, &clear, &[crate::gpu::color_range()]);
            }
            let mb = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
            gpu.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &mb,
                &[],
                &[],
            );
        })?;
        for &set in &self.sets {
            let ia = [vk::DescriptorImageInfo::default().image_view(a.view).image_layout(vk::ImageLayout::GENERAL)];
            let ip = [vk::DescriptorImageInfo::default().image_view(p.view).image_layout(vk::ImageLayout::GENERAL)];
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&ia),
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&ip),
            ];
            unsafe { gpu.device.update_descriptor_sets(&writes, &[]) };
        }
        log::info!("HDR images: accum {}x{}, preview {}x{}", accum.0, accum.1, preview.0, preview.1);
        self.accum = Some(a);
        self.preview = Some(p);
        Ok(true)
    }

    /// Compute timings of finished frames since the last call.
    pub fn take_timings(&mut self) -> Vec<ComputeTiming> {
        std::mem::take(&mut self.timings)
    }

    pub fn timestamps_supported(&self) -> bool {
        self.frames[0].query_pool.is_some()
    }

    /// Waits for the current frame slot and recycles its resources.
    fn begin_frame(&mut self, gpu: &Gpu) -> Result<()> {
        let d = &gpu.device;
        let f = &mut self.frames[self.frame_idx];
        unsafe { d.wait_for_fences(&[f.fence], true, u64::MAX)? };
        if let (Some(disp), Some(pool)) = (f.pending_timing.take(), f.query_pool) {
            let mut ts = [0u64; 2];
            let ok = unsafe { d.get_query_pool_results(pool, 0, &mut ts, vk::QueryResultFlags::TYPE_64) };
            if ok.is_ok() && ts[1] > ts[0] {
                let period = gpu.timestamp_period.unwrap_or(1.0) as f64;
                let gpu_ms = ((ts[1] - ts[0]) as f64 * period / 1.0e6) as f32;
                self.timings.push(ComputeTiming { gpu_ms, dispatch: disp });
            }
        }
        for b in f.staging.drain(..) {
            gpu.destroy_buffer(&b);
        }
        self.egui.begin_frame(gpu);
        Ok(())
    }

    fn record(
        &mut self,
        gpu: &Gpu,
        req: &FrameRequest,
        framebuffer: vk::Framebuffer,
        render_pass: vk::RenderPass,
        extent: vk::Extent2D,
        offscreen: Option<&Offscreen>,
    ) -> Result<vk::CommandBuffer> {
        let d = &gpu.device;
        let fi = self.frame_idx;
        self.ubos[fi].write(0, std::slice::from_ref(&req.globals));
        let pipeline = match req.dispatch {
            Some(_) => Some(self.compute_pipeline(gpu, req.formula, req.julia)?),
            None => None,
        };
        let cmd = self.frames[fi].cmd;
        let set = self.sets[fi];
        unsafe {
            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;

            if let (Some(disp), Some(pipeline)) = (req.dispatch, pipeline) {
                let pool = self.frames[fi].query_pool;
                if let Some(pool) = pool {
                    d.cmd_reset_query_pool(cmd, pool, 0, 2);
                }
                let mb = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
                d.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::FRAGMENT_SHADER | vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &mb,
                    &[],
                    &[],
                );
                if let Some(pool) = pool {
                    d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, pool, 0);
                }
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline_layout, 0, &[set], &[]);
                let rows = disp.row1.saturating_sub(disp.row0);
                d.cmd_dispatch(cmd, disp.width.div_ceil(8), rows.div_ceil(8), 1);
                if let Some(pool) = pool {
                    d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, pool, 1);
                    self.frames[fi].pending_timing = Some(disp);
                }
                let mb = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)];
                d.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::DependencyFlags::empty(),
                    &mb,
                    &[],
                    &[],
                );
            }

            if let Some(e) = &req.egui {
                let mut staging = std::mem::take(&mut self.frames[fi].staging);
                self.egui.update_textures(gpu, cmd, e.textures, &mut staging)?;
                self.frames[fi].staging = staging;
            }

            let clear = [vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } }];
            let full = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent };
            d.cmd_begin_render_pass(
                cmd,
                &vk::RenderPassBeginInfo::default()
                    .render_pass(render_pass)
                    .framebuffer(framebuffer)
                    .render_area(full)
                    .clear_values(&clear),
                vk::SubpassContents::INLINE,
            );
            d.cmd_set_viewport(
                cmd,
                0,
                &[vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: extent.width as f32,
                    height: extent.height as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }],
            );
            d.cmd_set_scissor(cmd, 0, &[full]);
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.present_pipeline);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline_layout, 0, &[set], &[]);
            d.cmd_draw(cmd, 3, 1, 0, 0);
            if let Some(e) = &req.egui {
                self.egui.paint(gpu, cmd, fi, e.prims, e.pixels_per_point, extent)?;
            }
            d.cmd_end_render_pass(cmd);

            if let Some(off) = offscreen {
                let region = vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_extent(vk::Extent3D { width: off.image.width, height: off.image.height, depth: 1 });
                d.cmd_copy_image_to_buffer(
                    cmd,
                    off.image.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    off.readback.buffer,
                    &[region],
                );
                let bb = [vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(off.readback.buffer)
                    .size(vk::WHOLE_SIZE)];
                d.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &[],
                    &bb,
                    &[],
                );
            }
            d.end_command_buffer(cmd)?;
        }
        if let Some(e) = &req.egui {
            self.egui.free_textures(e.textures);
        }
        Ok(cmd)
    }

    pub fn render_to_swapchain(&mut self, gpu: &Gpu, sc: &Swapchain, req: &FrameRequest) -> Result<FrameResult> {
        self.begin_frame(gpu)?;
        let d = &gpu.device;
        let loader = gpu.swapchain_loader.as_ref().unwrap();
        let fi = self.frame_idx;
        let acquire = self.frames[fi].acquire;
        // SUBOPTIMAL is ignored: Android reports it on every frame when the display is
        // rotated and the app does not pre-rotate; real size changes arrive as
        // window resize events and OUT_OF_DATE.
        let (index, _suboptimal) =
            match unsafe { loader.acquire_next_image(sc.swapchain, u64::MAX, acquire, vk::Fence::null()) } {
                Ok(r) => r,
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => return Ok(FrameResult::Skipped),
                Err(e) => return Err(e.into()),
            };
        let cmd = self.record(gpu, req, sc.framebuffers[index as usize], self.render_pass, sc.extent, None)?;
        let fence = self.frames[fi].fence;
        unsafe {
            d.reset_fences(&[fence])?;
            let waits = [acquire];
            let stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
            let cmds = [cmd];
            let signals = [sc.render_finished[index as usize]];
            let submit = vk::SubmitInfo::default()
                .wait_semaphores(&waits)
                .wait_dst_stage_mask(&stages)
                .command_buffers(&cmds)
                .signal_semaphores(&signals);
            d.queue_submit(gpu.queue, &[submit], fence)?;
            let scs = [sc.swapchain];
            let idx = [index];
            let present = vk::PresentInfoKHR::default().wait_semaphores(&signals).swapchains(&scs).image_indices(&idx);
            self.frame_idx = (self.frame_idx + 1) % FRAMES;
            match loader.queue_present(gpu.queue, &present) {
                Ok(_) | Err(vk::Result::SUBOPTIMAL_KHR) => Ok(FrameResult::Presented),
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Ok(FrameResult::Recreate),
                Err(e) => Err(e.into()),
            }
        }
    }

    /// Renders into an offscreen target and waits for completion; the result
    /// can be read with `Offscreen::pixels_rgba`.
    pub fn render_offscreen(&mut self, gpu: &Gpu, off: &Offscreen, req: &FrameRequest) -> Result<()> {
        self.begin_frame(gpu)?;
        let extent = vk::Extent2D { width: off.image.width, height: off.image.height };
        let cmd = self.record(gpu, req, off.framebuffer, self.render_pass_offscreen, extent, Some(off))?;
        let fi = self.frame_idx;
        let fence = self.frames[fi].fence;
        unsafe {
            gpu.device.reset_fences(&[fence])?;
            let cmds = [cmd];
            gpu.device.queue_submit(gpu.queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], fence)?;
            gpu.device.wait_for_fences(&[fence], true, u64::MAX)?;
        }
        self.frame_idx = (self.frame_idx + 1) % FRAMES;
        Ok(())
    }

    pub fn create_offscreen(&self, gpu: &Gpu, width: u32, height: u32) -> Result<Offscreen> {
        let image = gpu.create_image(
            width,
            height,
            self.color_format,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        )?;
        let atts = [image.view];
        let framebuffer = unsafe {
            gpu.device.create_framebuffer(
                &vk::FramebufferCreateInfo::default()
                    .render_pass(self.render_pass_offscreen)
                    .attachments(&atts)
                    .width(width)
                    .height(height)
                    .layers(1),
                None,
            )?
        };
        let readback = gpu.create_buffer((width * height * 4) as u64, vk::BufferUsageFlags::TRANSFER_DST, true)?;
        Ok(Offscreen { image, framebuffer, readback })
    }

    pub fn destroy(&mut self, gpu: &Gpu) {
        gpu.wait_idle();
        let d = &gpu.device;
        self.egui.destroy(gpu);
        unsafe {
            for f in self.frames.drain(..) {
                d.destroy_fence(f.fence, None);
                d.destroy_semaphore(f.acquire, None);
                if let Some(p) = f.query_pool {
                    d.destroy_query_pool(p, None);
                }
                for b in f.staging {
                    gpu.destroy_buffer(&b);
                }
            }
            for (_, p) in self.compute_pipelines.drain() {
                d.destroy_pipeline(p, None);
            }
            d.destroy_pipeline(self.present_pipeline, None);
            d.destroy_shader_module(self.comp_shader, None);
            d.destroy_pipeline_layout(self.pipeline_layout, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
            d.destroy_descriptor_pool(self.desc_pool, None);
            d.destroy_render_pass(self.render_pass, None);
            d.destroy_render_pass(self.render_pass_offscreen, None);
        }
        for b in self.ubos.drain(..) {
            gpu.destroy_buffer(&b);
        }
        if let Some(i) = self.accum.take() {
            gpu.destroy_image(&i);
        }
        if let Some(i) = self.preview.take() {
            gpu.destroy_image(&i);
        }
    }
}
