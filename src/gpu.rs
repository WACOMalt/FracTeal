//! Vulkan instance / device creation and small resource helpers.

use ash::vk;
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};
use std::ffi::{c_char, CStr};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub struct Buffer {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub size: u64,
    pub ptr: *mut u8,
}

impl Buffer {
    pub fn write<T: bytemuck::Pod>(&self, offset: usize, data: &[T]) {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        assert!(offset + bytes.len() <= self.size as usize);
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.ptr.add(offset), bytes.len()) };
    }
    pub fn read(&self, len: usize) -> &[u8] {
        assert!(len <= self.size as usize);
        unsafe { std::slice::from_raw_parts(self.ptr, len) }
    }
}

pub struct Image {
    pub image: vk::Image,
    pub memory: vk::DeviceMemory,
    pub view: vk::ImageView,
    pub width: u32,
    pub height: u32,
    pub format: vk::Format,
}

pub struct Gpu {
    pub entry: ash::Entry,
    pub instance: ash::Instance,
    debug: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    pub surface_loader: Option<ash::khr::surface::Instance>,
    pub pdev: vk::PhysicalDevice,
    pub device: ash::Device,
    pub queue: vk::Queue,
    pub queue_family: u32,
    pub mem_props: vk::PhysicalDeviceMemoryProperties,
    pub props: vk::PhysicalDeviceProperties,
    pub swapchain_loader: Option<ash::khr::swapchain::Device>,
    /// Nanoseconds per timestamp tick, if timestamps work on our queue.
    pub timestamp_period: Option<f32>,
    pub cmd_pool: vk::CommandPool,
    pub pipeline_cache: vk::PipelineCache,
    pub device_name: String,
}

unsafe extern "system" fn debug_callback(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _ty: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user: *mut std::ffi::c_void,
) -> vk::Bool32 {
    let msg = if data.is_null() || (*data).p_message.is_null() {
        "<null>".into()
    } else {
        CStr::from_ptr((*data).p_message).to_string_lossy()
    };
    if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
        log::error!("[vulkan] {msg}");
    } else if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::WARNING) {
        log::warn!("[vulkan] {msg}");
    } else {
        log::debug!("[vulkan] {msg}");
    }
    vk::FALSE
}

impl Gpu {
    /// Creates the instance and device. With `window`, a surface is created too and
    /// the chosen queue must be able to present to it.
    pub fn new(window: Option<(RawDisplayHandle, RawWindowHandle)>) -> Result<(Gpu, Option<vk::SurfaceKHR>)> {
        let entry = unsafe { ash::Entry::load()? };

        let want_validation = std::env::var("MB_VALIDATION").map(|v| v == "1").unwrap_or(false);
        let layer_name = c"VK_LAYER_KHRONOS_validation";
        let layers_avail = unsafe { entry.enumerate_instance_layer_properties()? };
        let has_validation = layers_avail.iter().any(|l| l.layer_name_as_c_str() == Ok(layer_name));
        let validation = want_validation && has_validation;
        if want_validation && !has_validation {
            log::warn!("MB_VALIDATION=1 but VK_LAYER_KHRONOS_validation is not installed");
        }

        let mut extensions: Vec<*const c_char> = Vec::new();
        if let Some((display, _)) = window {
            extensions.extend_from_slice(ash_window::enumerate_required_extensions(display)?);
        }
        let ext_avail = unsafe { entry.enumerate_instance_extension_properties(None)? };
        let has_debug_utils = ext_avail
            .iter()
            .any(|e| e.extension_name_as_c_str() == Ok(ash::ext::debug_utils::NAME));
        if validation && has_debug_utils {
            extensions.push(ash::ext::debug_utils::NAME.as_ptr());
        }
        let layers: Vec<*const c_char> = if validation { vec![layer_name.as_ptr()] } else { vec![] };

        let app_info = vk::ApplicationInfo::default()
            .application_name(c"FracTeal")
            .application_version(1)
            .engine_name(c"mb-engine")
            .api_version(vk::API_VERSION_1_0);
        let ici = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_extension_names(&extensions)
            .enabled_layer_names(&layers);
        let instance = unsafe { entry.create_instance(&ici, None)? };

        let debug = if validation && has_debug_utils {
            let loader = ash::ext::debug_utils::Instance::new(&entry, &instance);
            let info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(
                    vk::DebugUtilsMessageSeverityFlagsEXT::ERROR | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
                )
                .message_type(
                    vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                        | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                        | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
                )
                .pfn_user_callback(Some(debug_callback));
            let m = unsafe { loader.create_debug_utils_messenger(&info, None)? };
            Some((loader, m))
        } else {
            None
        };

        let surface_loader = window.map(|_| ash::khr::surface::Instance::new(&entry, &instance));
        let surface = match window {
            Some((d, w)) => Some(unsafe { ash_window::create_surface(&entry, &instance, d, w, None)? }),
            None => None,
        };

        // Pick a physical device: prefer discrete / integrated GPUs over CPU
        // implementations, and require a graphics+compute queue (that can present).
        let pdevs = unsafe { instance.enumerate_physical_devices()? };
        let mut best: Option<(i32, vk::PhysicalDevice, u32)> = None;
        for pd in pdevs {
            let props = unsafe { instance.get_physical_device_properties(pd) };
            let qfs = unsafe { instance.get_physical_device_queue_family_properties(pd) };
            let has_swapchain = unsafe { instance.enumerate_device_extension_properties(pd)? }
                .iter()
                .any(|e| e.extension_name_as_c_str() == Ok(ash::khr::swapchain::NAME));
            if surface.is_some() && !has_swapchain {
                continue;
            }
            for (i, q) in qfs.iter().enumerate() {
                let i = i as u32;
                if !q.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE) {
                    continue;
                }
                if let (Some(s), Some(sl)) = (surface, &surface_loader) {
                    let ok = unsafe { sl.get_physical_device_surface_support(pd, i, s)? };
                    if !ok {
                        continue;
                    }
                }
                let score = match props.device_type {
                    vk::PhysicalDeviceType::DISCRETE_GPU => 4,
                    vk::PhysicalDeviceType::INTEGRATED_GPU => 3,
                    vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
                    vk::PhysicalDeviceType::CPU => 1,
                    _ => 0,
                };
                if best.map(|b| score > b.0).unwrap_or(true) {
                    best = Some((score, pd, i));
                }
                break;
            }
        }
        let (_, pdev, queue_family) = best.ok_or("no suitable Vulkan device found")?;
        let props = unsafe { instance.get_physical_device_properties(pdev) };
        let mem_props = unsafe { instance.get_physical_device_memory_properties(pdev) };
        let device_name = props.device_name_as_c_str().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        log::info!(
            "Using GPU: {} (Vulkan {}.{}.{})",
            device_name,
            vk::api_version_major(props.api_version),
            vk::api_version_minor(props.api_version),
            vk::api_version_patch(props.api_version)
        );

        for f in [vk::Format::R32G32B32A32_SFLOAT, vk::Format::R16G16B16A16_SFLOAT] {
            let fp = unsafe { instance.get_physical_device_format_properties(pdev, f) };
            if !fp.optimal_tiling_features.contains(vk::FormatFeatureFlags::STORAGE_IMAGE) {
                return Err(format!("format {f:?} does not support storage images").into());
            }
        }

        let qf_props = unsafe { instance.get_physical_device_queue_family_properties(pdev) }[queue_family as usize];
        let timestamp_period = (qf_props.timestamp_valid_bits > 0
            && props.limits.timestamp_compute_and_graphics == vk::TRUE)
            .then_some(props.limits.timestamp_period);

        let prio = [1.0f32];
        let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(queue_family).queue_priorities(&prio)];
        let dev_exts: Vec<*const c_char> =
            if surface.is_some() { vec![ash::khr::swapchain::NAME.as_ptr()] } else { vec![] };
        let features = vk::PhysicalDeviceFeatures::default();
        let dci = vk::DeviceCreateInfo::default()
            .queue_create_infos(&qci)
            .enabled_extension_names(&dev_exts)
            .enabled_features(&features);
        let device = unsafe { instance.create_device(pdev, &dci, None)? };
        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        let swapchain_loader = surface.map(|_| ash::khr::swapchain::Device::new(&instance, &device));

        let cmd_pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(queue_family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?
        };
        let pipeline_cache = unsafe { device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)? };

        Ok((
            Gpu {
                entry,
                instance,
                debug,
                surface_loader,
                pdev,
                device,
                queue,
                queue_family,
                mem_props,
                props,
                swapchain_loader,
                timestamp_period,
                cmd_pool,
                pipeline_cache,
                device_name,
            },
            surface,
        ))
    }

    pub fn create_surface(&self, display: RawDisplayHandle, window: RawWindowHandle) -> Result<vk::SurfaceKHR> {
        let s = unsafe { ash_window::create_surface(&self.entry, &self.instance, display, window, None)? };
        let ok = unsafe {
            self.surface_loader
                .as_ref()
                .ok_or("instance created without surface support")?
                .get_physical_device_surface_support(self.pdev, self.queue_family, s)?
        };
        if !ok {
            return Err("queue family cannot present to the new surface".into());
        }
        Ok(s)
    }

    pub fn destroy_surface(&self, s: vk::SurfaceKHR) {
        if let Some(sl) = &self.surface_loader {
            unsafe { sl.destroy_surface(s, None) };
        }
    }

    pub fn wait_idle(&self) {
        unsafe {
            let _ = self.device.device_wait_idle();
        }
    }

    pub fn find_memory_type(&self, bits: u32, flags: vk::MemoryPropertyFlags) -> Option<u32> {
        (0..self.mem_props.memory_type_count).find(|&i| {
            bits & (1 << i) != 0 && self.mem_props.memory_types[i as usize].property_flags.contains(flags)
        })
    }

    /// Host-visible buffers are persistently mapped.
    pub fn create_buffer(&self, size: u64, usage: vk::BufferUsageFlags, host: bool) -> Result<Buffer> {
        let d = &self.device;
        unsafe {
            let buffer = d.create_buffer(
                &vk::BufferCreateInfo::default().size(size.max(4)).usage(usage).sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )?;
            let req = d.get_buffer_memory_requirements(buffer);
            let flags = if host {
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
            } else {
                vk::MemoryPropertyFlags::DEVICE_LOCAL
            };
            let mt = self
                .find_memory_type(req.memory_type_bits, flags)
                .or_else(|| (!host).then(|| self.find_memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::empty())).flatten())
                .ok_or("no memory type for buffer")?;
            let memory = d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mt), None)?;
            d.bind_buffer_memory(buffer, memory, 0)?;
            let ptr = if host {
                d.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())? as *mut u8
            } else {
                std::ptr::null_mut()
            };
            Ok(Buffer { buffer, memory, size, ptr })
        }
    }

    pub fn destroy_buffer(&self, b: &Buffer) {
        unsafe {
            self.device.destroy_buffer(b.buffer, None);
            self.device.free_memory(b.memory, None);
        }
    }

    pub fn create_image(&self, width: u32, height: u32, format: vk::Format, usage: vk::ImageUsageFlags) -> Result<Image> {
        let d = &self.device;
        unsafe {
            let image = d.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D { width, height, depth: 1 })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(usage)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )?;
            let req = d.get_image_memory_requirements(image);
            let mt = self
                .find_memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                .or_else(|| self.find_memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::empty()))
                .ok_or("no memory type for image")?;
            let memory = d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mt), None)?;
            d.bind_image_memory(image, memory, 0)?;
            let view = d.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(color_range()),
                None,
            )?;
            Ok(Image { image, memory, view, width, height, format })
        }
    }

    pub fn destroy_image(&self, img: &Image) {
        unsafe {
            self.device.destroy_image_view(img.view, None);
            self.device.destroy_image(img.image, None);
            self.device.free_memory(img.memory, None);
        }
    }

    pub fn create_shader(&self, spv: &[u8]) -> Result<vk::ShaderModule> {
        let code = ash::util::read_spv(&mut std::io::Cursor::new(spv))?;
        Ok(unsafe { self.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)? })
    }

    pub fn alloc_command_buffer(&self) -> Result<vk::CommandBuffer> {
        Ok(unsafe {
            self.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.cmd_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0]
        })
    }

    /// Records and synchronously executes a one-off command buffer.
    pub fn one_shot(&self, f: impl FnOnce(vk::CommandBuffer)) -> Result<()> {
        let d = &self.device;
        unsafe {
            let cmd = self.alloc_command_buffer()?;
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
            f(cmd);
            d.end_command_buffer(cmd)?;
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            let cmds = [cmd];
            d.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], fence)?;
            d.wait_for_fences(&[fence], true, u64::MAX)?;
            d.destroy_fence(fence, None);
            d.free_command_buffers(self.cmd_pool, &cmds);
        }
        Ok(())
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_pipeline_cache(self.pipeline_cache, None);
            self.device.destroy_command_pool(self.cmd_pool, None);
            self.device.destroy_device(None);
            if let Some((loader, m)) = self.debug.take() {
                loader.destroy_debug_utils_messenger(m, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}

pub fn color_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    }
}

pub fn image_barrier(
    image: vk::Image,
    old: vk::ImageLayout,
    new: vk::ImageLayout,
    src_access: vk::AccessFlags,
    dst_access: vk::AccessFlags,
) -> vk::ImageMemoryBarrier<'static> {
    vk::ImageMemoryBarrier::default()
        .image(image)
        .old_layout(old)
        .new_layout(new)
        .src_access_mask(src_access)
        .dst_access_mask(dst_access)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .subresource_range(color_range())
}
