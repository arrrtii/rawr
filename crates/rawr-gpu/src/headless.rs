use crate::{GpuError, RawrGpuPipeline};
use egui_wgpu::wgpu;
use rawr_optics::LensDatabase;
use std::sync::Arc;

/// Headless GPU context for automated CI tests and CLI/batch export rendering.
pub struct HeadlessGpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub pipeline: RawrGpuPipeline,
}

impl HeadlessGpu {
    pub fn new() -> Result<Self, GpuError> {
        Self::with_lens_db(Arc::new(LensDatabase::with_builtin_profiles()))
    }

    pub fn with_lens_db(lens_db: Arc<LensDatabase>) -> Result<Self, GpuError> {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::from_env().unwrap_or(desc.backends);
        let instance = wgpu::Instance::new(desc);
        let force_fallback = std::env::var_os("RAWR_FORCE_FALLBACK_ADAPTER")
            .is_some_and(|v| !v.is_empty() && v != "0");
        let adapter = if force_fallback {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: true,
                apply_limit_buckets: false,
            }))
        } else {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            }))
            .or_else(|_| {
                pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::LowPower,
                    compatible_surface: None,
                    force_fallback_adapter: true,
                    apply_limit_buckets: false,
                }))
            })
        }
        .map_err(|_| GpuError::NoAdapter)?;

        let info = adapter.get_info();
        let adapter_label = format!("{} ({:?})", info.name, info.backend);
        let adapter_limits = adapter.limits();
        let mut limits = wgpu::Limits::default().using_resolution(adapter_limits.clone());
        limits.max_buffer_size = adapter_limits.max_buffer_size;
        limits.max_storage_buffer_binding_size = limits
            .max_storage_buffer_binding_size
            .max(adapter_limits.max_storage_buffer_binding_size);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("rawr_headless_device"),
            required_features: wgpu::Features::empty(),
            required_limits: limits,
            ..Default::default()
        }))
        .map_err(|e| GpuError::DeviceRequest(e.to_string()))?;

        let mut pipeline =
            RawrGpuPipeline::new(&device, wgpu::TextureFormat::Bgra8UnormSrgb, adapter_label);
        pipeline.set_lens_db(lens_db);

        Ok(Self {
            device,
            queue,
            pipeline,
        })
    }
}
