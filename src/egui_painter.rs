//! Minimal egui renderer for Vulkan (ash).

use crate::gpu::{image_barrier, Buffer, Gpu, Image, Result};
use crate::renderer::FRAMES;
use ash::vk;
use std::collections::HashMap;

struct Texture {
    image: Image,
    set: vk::DescriptorSet,
}

pub struct EguiPainter {
    set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    sampler: vk::Sampler,
    pool: vk::DescriptorPool,
    textures: HashMap<egui::TextureId, Texture>,
    vbufs: Vec<Option<Buffer>>,
    ibufs: Vec<Option<Buffer>>,
    /// Textures freed by egui, destroyed once no in-flight frame can use them.
    pending_free: Vec<(u64, Texture)>,
    frame_counter: u64,
}

impl EguiPainter {
    pub fn new(gpu: &Gpu, render_pass: vk::RenderPass) -> Result<Self> {
        let d = &gpu.device;
        unsafe {
            let bindings = [vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
            let set_layout =
                d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)?;
            let pc = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::VERTEX).offset(0).size(8)];
            let sls = [set_layout];
            let pipeline_layout = d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&sls).push_constant_ranges(&pc),
                None,
            )?;
            let sampler = d.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .max_lod(0.0),
                None,
            )?;
            let sizes = [vk::DescriptorPoolSize { ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER, descriptor_count: 256 }];
            let pool = d.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
                    .max_sets(256)
                    .pool_sizes(&sizes),
                None,
            )?;

            let vs = gpu.create_shader(include_bytes!(concat!(env!("OUT_DIR"), "/egui.vert.spv")))?;
            let fs = gpu.create_shader(include_bytes!(concat!(env!("OUT_DIR"), "/egui.frag.spv")))?;
            let stages = [
                vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vs).name(c"main"),
                vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fs).name(c"main"),
            ];
            let vb = [vk::VertexInputBindingDescription::default()
                .binding(0)
                .stride(std::mem::size_of::<egui::epaint::Vertex>() as u32)
                .input_rate(vk::VertexInputRate::VERTEX)];
            let va = [
                vk::VertexInputAttributeDescription::default().location(0).binding(0).format(vk::Format::R32G32_SFLOAT).offset(0),
                vk::VertexInputAttributeDescription::default().location(1).binding(0).format(vk::Format::R32G32_SFLOAT).offset(8),
                vk::VertexInputAttributeDescription::default().location(2).binding(0).format(vk::Format::R8G8B8A8_UNORM).offset(16),
            ];
            let vi = vk::PipelineVertexInputStateCreateInfo::default()
                .vertex_binding_descriptions(&vb)
                .vertex_attribute_descriptions(&va);
            let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let vp = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
            let rs = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .cull_mode(vk::CullModeFlags::NONE)
                .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
                .line_width(1.0);
            let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let att = [vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::ONE)
                .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_DST_ALPHA)
                .dst_alpha_blend_factor(vk::BlendFactor::ONE)
                .alpha_blend_op(vk::BlendOp::ADD)
                .color_write_mask(vk::ColorComponentFlags::RGBA)];
            let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&att);
            let dyns = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
            let ds = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyns);
            let info = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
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
            let pipeline = d
                .create_graphics_pipelines(gpu.pipeline_cache, &[info], None)
                .map_err(|(_, e)| e)?[0];
            d.destroy_shader_module(vs, None);
            d.destroy_shader_module(fs, None);

            Ok(EguiPainter {
                set_layout,
                pipeline_layout,
                pipeline,
                sampler,
                pool,
                textures: HashMap::new(),
                vbufs: (0..FRAMES).map(|_| None).collect(),
                ibufs: (0..FRAMES).map(|_| None).collect(),
                pending_free: Vec::new(),
                frame_counter: 0,
            })
        }
    }

    /// Records texture uploads (outside a render pass). Staging buffers are pushed to
    /// `staging` and must live until the command buffer has executed.
    pub fn update_textures(
        &mut self,
        gpu: &Gpu,
        cmd: vk::CommandBuffer,
        delta: &egui::TexturesDelta,
        staging: &mut Vec<Buffer>,
    ) -> Result<()> {
        let d = &gpu.device;
        for (id, img_delta) in delta.set.iter().flat_map(|(id, v)| v.iter().map(move |d| (id, d))) {
            let egui::ImageData::Color(img) = &img_delta.image;
            let [w, h] = img.resolution();
            let (w, h) = (w as u32, h as u32);
            if w == 0 || h == 0 {
                continue;
            }
            let bytes: &[u8] = bytemuck::cast_slice(img.pixels());
            let buf = gpu.create_buffer(bytes.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC, true)?;
            buf.write(0, bytes);

            let (offset, is_new) = match img_delta.pos {
                Some([x, y]) => ([x as i32, y as i32], false),
                None => ([0, 0], true),
            };
            if is_new {
                if let Some(old) = self.textures.remove(id) {
                    self.pending_free.push((self.frame_counter, old));
                }
                let image = gpu.create_image(
                    w,
                    h,
                    vk::Format::R8G8B8A8_UNORM,
                    vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                )?;
                let sls = [self.set_layout];
                let set = unsafe {
                    d.allocate_descriptor_sets(
                        &vk::DescriptorSetAllocateInfo::default().descriptor_pool(self.pool).set_layouts(&sls),
                    )?[0]
                };
                let ii = [vk::DescriptorImageInfo::default()
                    .sampler(self.sampler)
                    .image_view(image.view)
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
                let write = vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&ii);
                unsafe { d.update_descriptor_sets(&[write], &[]) };
                self.textures.insert(*id, Texture { image, set });
            }
            let tex = self.textures.get(id).ok_or("partial update of unknown egui texture")?;
            let old_layout = if is_new { vk::ImageLayout::UNDEFINED } else { vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL };
            unsafe {
                d.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::FRAGMENT_SHADER | vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[image_barrier(
                        tex.image.image,
                        old_layout,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::AccessFlags::empty(),
                        vk::AccessFlags::TRANSFER_WRITE,
                    )],
                );
                let region = vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_offset(vk::Offset3D { x: offset[0], y: offset[1], z: 0 })
                    .image_extent(vk::Extent3D { width: w, height: h, depth: 1 });
                d.cmd_copy_buffer_to_image(
                    cmd,
                    buf.buffer,
                    tex.image.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[region],
                );
                d.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[image_barrier(
                        tex.image.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::SHADER_READ,
                    )],
                );
            }
            staging.push(buf);
        }
        Ok(())
    }

    /// Queues textures freed by egui for destruction (after this frame).
    pub fn free_textures(&mut self, delta: &egui::TexturesDelta) {
        for id in &delta.free {
            if let Some(t) = self.textures.remove(id) {
                self.pending_free.push((self.frame_counter, t));
            }
        }
    }

    /// Called once per frame after waiting on the frame's fence.
    pub fn begin_frame(&mut self, gpu: &Gpu) {
        self.frame_counter += 1;
        let now = self.frame_counter;
        let (done, keep): (Vec<_>, Vec<_>) =
            self.pending_free.drain(..).partition(|(f, _)| now > f + FRAMES as u64 + 1);
        self.pending_free = keep;
        for (_, t) in done {
            self.destroy_texture(gpu, t);
        }
    }

    fn destroy_texture(&self, gpu: &Gpu, t: Texture) {
        unsafe {
            let _ = gpu.device.free_descriptor_sets(self.pool, &[t.set]);
        }
        gpu.destroy_image(&t.image);
    }

    /// Records draw commands inside an active render pass.
    pub fn paint(
        &mut self,
        gpu: &Gpu,
        cmd: vk::CommandBuffer,
        frame: usize,
        prims: &[egui::ClippedPrimitive],
        pixels_per_point: f32,
        extent: vk::Extent2D,
    ) -> Result<()> {
        let d = &gpu.device;
        let mut vcount = 0usize;
        let mut icount = 0usize;
        for p in prims {
            if let egui::epaint::Primitive::Mesh(m) = &p.primitive {
                vcount += m.vertices.len();
                icount += m.indices.len();
            }
        }
        if vcount == 0 || icount == 0 {
            return Ok(());
        }
        let vsize = (vcount * std::mem::size_of::<egui::epaint::Vertex>()) as u64;
        let isize = (icount * 4) as u64;
        if self.vbufs[frame].as_ref().map(|b| b.size < vsize).unwrap_or(true) {
            if let Some(b) = self.vbufs[frame].take() {
                gpu.destroy_buffer(&b);
            }
            self.vbufs[frame] = Some(gpu.create_buffer(vsize.next_power_of_two(), vk::BufferUsageFlags::VERTEX_BUFFER, true)?);
        }
        if self.ibufs[frame].as_ref().map(|b| b.size < isize).unwrap_or(true) {
            if let Some(b) = self.ibufs[frame].take() {
                gpu.destroy_buffer(&b);
            }
            self.ibufs[frame] = Some(gpu.create_buffer(isize.next_power_of_two(), vk::BufferUsageFlags::INDEX_BUFFER, true)?);
        }
        let vb = self.vbufs[frame].as_ref().unwrap();
        let ib = self.ibufs[frame].as_ref().unwrap();

        let (wpx, hpx) = (extent.width as f32, extent.height as f32);
        unsafe {
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
            d.cmd_set_viewport(
                cmd,
                0,
                &[vk::Viewport { x: 0.0, y: 0.0, width: wpx, height: hpx, min_depth: 0.0, max_depth: 1.0 }],
            );
            let screen_pts = [wpx / pixels_per_point, hpx / pixels_per_point];
            d.cmd_push_constants(
                cmd,
                self.pipeline_layout,
                vk::ShaderStageFlags::VERTEX,
                0,
                bytemuck::cast_slice(&screen_pts),
            );
            d.cmd_bind_vertex_buffers(cmd, 0, &[vb.buffer], &[0]);
            d.cmd_bind_index_buffer(cmd, ib.buffer, 0, vk::IndexType::UINT32);
        }

        let mut voff = 0usize;
        let mut ioff = 0usize;
        for p in prims {
            let egui::epaint::Primitive::Mesh(mesh) = &p.primitive else { continue };
            if mesh.vertices.is_empty() || mesh.indices.is_empty() {
                continue;
            }
            vb.write(voff * std::mem::size_of::<egui::epaint::Vertex>(), &mesh.vertices);
            ib.write(ioff * 4, &mesh.indices);

            let Some(tex) = self.textures.get(&mesh.texture_id) else {
                voff += mesh.vertices.len();
                ioff += mesh.indices.len();
                continue;
            };
            let r = p.clip_rect;
            let x0 = (r.min.x * pixels_per_point).round().clamp(0.0, wpx);
            let y0 = (r.min.y * pixels_per_point).round().clamp(0.0, hpx);
            let x1 = (r.max.x * pixels_per_point).round().clamp(x0, wpx);
            let y1 = (r.max.y * pixels_per_point).round().clamp(y0, hpx);
            if x1 - x0 >= 1.0 && y1 - y0 >= 1.0 {
                unsafe {
                    d.cmd_set_scissor(
                        cmd,
                        0,
                        &[vk::Rect2D {
                            offset: vk::Offset2D { x: x0 as i32, y: y0 as i32 },
                            extent: vk::Extent2D { width: (x1 - x0) as u32, height: (y1 - y0) as u32 },
                        }],
                    );
                    d.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.pipeline_layout,
                        0,
                        &[tex.set],
                        &[],
                    );
                    d.cmd_draw_indexed(cmd, mesh.indices.len() as u32, 1, ioff as u32, voff as i32, 0);
                }
            }
            voff += mesh.vertices.len();
            ioff += mesh.indices.len();
        }
        Ok(())
    }

    pub fn destroy(&mut self, gpu: &Gpu) {
        let d = &gpu.device;
        for (_, t) in std::mem::take(&mut self.textures) {
            self.destroy_texture(gpu, t);
        }
        for (_, t) in std::mem::take(&mut self.pending_free) {
            self.destroy_texture(gpu, t);
        }
        for b in self.vbufs.iter_mut().chain(self.ibufs.iter_mut()) {
            if let Some(b) = b.take() {
                gpu.destroy_buffer(&b);
            }
        }
        unsafe {
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_pipeline_layout(self.pipeline_layout, None);
            d.destroy_descriptor_pool(self.pool, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
            d.destroy_sampler(self.sampler, None);
        }
    }
}
