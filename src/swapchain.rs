//! Swapchain management.

use crate::gpu::{Gpu, Result};
use ash::vk;

pub struct Swapchain {
    pub surface: vk::SurfaceKHR,
    pub swapchain: vk::SwapchainKHR,
    pub format: vk::Format,
    pub extent: vk::Extent2D,
    pub images: Vec<vk::Image>,
    pub views: Vec<vk::ImageView>,
    pub framebuffers: Vec<vk::Framebuffer>,
    /// One per swapchain image, signalled when rendering to that image finishes.
    pub render_finished: Vec<vk::Semaphore>,
}

/// Picks a UNORM format: the present shader applies gamma itself and egui
/// expects gamma-space blending.
pub fn choose_format(gpu: &Gpu, surface: vk::SurfaceKHR) -> Result<vk::SurfaceFormatKHR> {
    let sl = gpu.surface_loader.as_ref().unwrap();
    let formats = unsafe { sl.get_physical_device_surface_formats(gpu.pdev, surface)? };
    let pref = [vk::Format::R8G8B8A8_UNORM, vk::Format::B8G8R8A8_UNORM, vk::Format::A2B10G10R10_UNORM_PACK32];
    for p in pref {
        if let Some(f) = formats
            .iter()
            .find(|f| f.format == p && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR)
        {
            return Ok(*f);
        }
    }
    formats.first().copied().ok_or_else(|| "surface reports no formats".into())
}

impl Swapchain {
    pub fn new(
        gpu: &Gpu,
        surface: vk::SurfaceKHR,
        format: vk::SurfaceFormatKHR,
        window_size: (u32, u32),
        render_pass: vk::RenderPass,
        old: vk::SwapchainKHR,
        vsync: bool,
    ) -> Result<Swapchain> {
        let sl = gpu.surface_loader.as_ref().unwrap();
        let loader = gpu.swapchain_loader.as_ref().unwrap();
        let d = &gpu.device;
        let caps = unsafe { sl.get_physical_device_surface_capabilities(gpu.pdev, surface)? };

        // We keep preTransform = IDENTITY and let the compositor handle rotation, so
        // the images must match the window in its current orientation. On Android the
        // window (ANativeWindow) size is authoritative.
        let extent = if caps.current_extent.width != u32::MAX && !cfg!(target_os = "android") {
            caps.current_extent
        } else {
            vk::Extent2D { width: window_size.0, height: window_size.1 }
        };
        let extent = vk::Extent2D {
            width: extent.width.clamp(caps.min_image_extent.width, caps.max_image_extent.width.max(1)),
            height: extent.height.clamp(caps.min_image_extent.height, caps.max_image_extent.height.max(1)),
        };
        if extent.width == 0 || extent.height == 0 {
            return Err("zero-sized surface".into());
        }

        let mut image_count = caps.min_image_count.max(2) + 1;
        if caps.max_image_count > 0 {
            image_count = image_count.min(caps.max_image_count);
        }
        let transform = if caps.supported_transforms.contains(vk::SurfaceTransformFlagsKHR::IDENTITY) {
            vk::SurfaceTransformFlagsKHR::IDENTITY
        } else {
            caps.current_transform
        };
        let composite = [
            vk::CompositeAlphaFlagsKHR::OPAQUE,
            vk::CompositeAlphaFlagsKHR::INHERIT,
            vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
            vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
        ]
        .into_iter()
        .find(|c| caps.supported_composite_alpha.contains(*c))
        .unwrap_or(vk::CompositeAlphaFlagsKHR::OPAQUE);

        let modes = unsafe { sl.get_physical_device_surface_present_modes(gpu.pdev, surface)? };
        let present_mode = if vsync {
            vk::PresentModeKHR::FIFO
        } else if modes.contains(&vk::PresentModeKHR::MAILBOX) {
            vk::PresentModeKHR::MAILBOX
        } else if modes.contains(&vk::PresentModeKHR::IMMEDIATE) {
            vk::PresentModeKHR::IMMEDIATE
        } else {
            vk::PresentModeKHR::FIFO
        };

        let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT
            | (caps.supported_usage_flags & vk::ImageUsageFlags::TRANSFER_SRC);
        let info = vk::SwapchainCreateInfoKHR::default()
            .surface(surface)
            .min_image_count(image_count)
            .image_format(format.format)
            .image_color_space(format.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(usage)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(transform)
            .composite_alpha(composite)
            .present_mode(present_mode)
            .clipped(true)
            .old_swapchain(old);
        let swapchain = unsafe { loader.create_swapchain(&info, None)? };
        let images = unsafe { loader.get_swapchain_images(swapchain)? };
        let mut views = Vec::new();
        let mut framebuffers = Vec::new();
        let mut render_finished = Vec::new();
        for &img in &images {
            let view = unsafe {
                d.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(img)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(format.format)
                        .subresource_range(crate::gpu::color_range()),
                    None,
                )?
            };
            let atts = [view];
            let fb = unsafe {
                d.create_framebuffer(
                    &vk::FramebufferCreateInfo::default()
                        .render_pass(render_pass)
                        .attachments(&atts)
                        .width(extent.width)
                        .height(extent.height)
                        .layers(1),
                    None,
                )?
            };
            views.push(view);
            framebuffers.push(fb);
            render_finished.push(unsafe { d.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)? });
        }
        log::info!(
            "Swapchain {}x{} {:?} {:?} {} images, transform {:?}",
            extent.width,
            extent.height,
            format.format,
            present_mode,
            images.len(),
            caps.current_transform
        );
        Ok(Swapchain { surface, swapchain, format: format.format, extent, images, views, framebuffers, render_finished })
    }

    /// Destroys the swapchain and its views (not the surface). The device must be idle.
    pub fn destroy(&mut self, gpu: &Gpu) {
        let d = &gpu.device;
        unsafe {
            for &fb in &self.framebuffers {
                d.destroy_framebuffer(fb, None);
            }
            for &v in &self.views {
                d.destroy_image_view(v, None);
            }
            for &s in &self.render_finished {
                d.destroy_semaphore(s, None);
            }
            if self.swapchain != vk::SwapchainKHR::null() {
                gpu.swapchain_loader.as_ref().unwrap().destroy_swapchain(self.swapchain, None);
            }
        }
        self.framebuffers.clear();
        self.views.clear();
        self.render_finished.clear();
        self.images.clear();
        self.swapchain = vk::SwapchainKHR::null();
    }
}
