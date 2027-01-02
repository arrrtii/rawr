use crate::bindings::PipelineLayouts;
use crate::types::surface_mode_for_format;
use crate::uniforms::ViewportUniforms;
use crate::{CompareMode, GpuError, GpuHistogram, RawrGpuPipeline, ViewportProxyMode};
use egui_wgpu::wgpu;
use rawr_optics::{LensDatabase, OPTICS_FIELD_H, OPTICS_FIELD_W, OpticsMatchInfo};
use std::path::PathBuf;
use std::sync::Arc;
use tracing::{info, warn};

const EMBEDDED_DEMOSAIC_WGSL: &str = include_str!("../../../shaders/demosaic.wgsl");
const EMBEDDED_OPTICS_DENOISE_WGSL: &str = include_str!("../../../shaders/optics_denoise.wgsl");
const EMBEDDED_PYRAMID_WGSL: &str = include_str!("../../../shaders/pyramid.wgsl");
const EMBEDDED_DEVELOP_WGSL: &str = include_str!("../../../shaders/develop.wgsl");
const EMBEDDED_HISTOGRAM_WGSL: &str = include_str!("../../../shaders/histogram.wgsl");
const EMBEDDED_VIEWPORT_WGSL: &str = include_str!("../../../shaders/viewport.wgsl");
const EMBEDDED_DOWNSAMPLE_WGSL: &str = include_str!("../../../shaders/downsample.wgsl");

impl RawrGpuPipeline {
    pub fn new(
        device: &wgpu::Device,
        target_format: wgpu::TextureFormat,
        adapter_label: String,
    ) -> Self {
        let PipelineLayouts {
            demosaic: demosaic_bgl,
            downsample: downsample_bgl,
            optics: optics_bgl,
            pyramid: pyramid_bgl,
            develop: develop_bgl,
            hist: hist_bgl,
            viewport: viewport_bgl,
        } = PipelineLayouts::new(device);

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("rawr_linear_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        let nearest_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("rawr_nearest_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let viewport_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rawr_viewport_uniform_buf"),
            size: std::mem::size_of::<ViewportUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let viewport_hdr_ubo = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rawr_viewport_hdr_ubo"),
            size: std::mem::size_of::<ViewportUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let lut3d_tex = Self::create_lut3d_texture(device, "rawr_lut3d_tex", 2);
        let lut3d_view = lut3d_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let (ai_masks_tex, ai_masks_view) = Self::create_ai_masks_texture(
            device,
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: crate::MAX_RASTER_MASK_LAYERS,
            },
        );

        let lens_blur_depth_tex =
            Self::create_depth_r8_texture(device, "rawr_lens_blur_depth_tex", 1, 1);
        let lens_blur_depth_view =
            lens_blur_depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let display_lut_tex = Self::create_lut3d_texture(device, "rawr_display_lut_tex", 2);
        let display_lut_view = display_lut_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let proof_lut_tex = Self::create_lut3d_texture(device, "rawr_proof_lut_tex", 2);
        let proof_lut_view = proof_lut_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let gamut_lut_tex = Self::create_lut3d_texture(device, "rawr_gamut_lut_tex", 2);
        let gamut_lut_view = gamut_lut_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let create_optics_field_tex = |label: &str| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: OPTICS_FIELD_W,
                    height: OPTICS_FIELD_H,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        };
        let optics_field_a_tex = create_optics_field_tex("rawr_optics_field_a");
        let optics_field_a_view =
            optics_field_a_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let optics_field_b_tex = create_optics_field_tex("rawr_optics_field_b");
        let optics_field_b_view =
            optics_field_b_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let demosaic_pipeline = Self::build_compute_pipeline(
            device,
            &demosaic_bgl,
            "rawr_demosaic",
            EMBEDDED_DEMOSAIC_WGSL,
        );
        let downsample_pipeline = Self::build_compute_pipeline(
            device,
            &downsample_bgl,
            "rawr_downsample",
            EMBEDDED_DOWNSAMPLE_WGSL,
        );
        let optics_pipeline = Self::build_compute_pipeline(
            device,
            &optics_bgl,
            "rawr_optics_denoise",
            EMBEDDED_OPTICS_DENOISE_WGSL,
        );
        let pyramid_pipeline = Self::build_compute_pipeline(
            device,
            &pyramid_bgl,
            "rawr_pyramid",
            EMBEDDED_PYRAMID_WGSL,
        );
        let develop_pipeline = Self::build_compute_pipeline(
            device,
            &develop_bgl,
            "rawr_develop",
            EMBEDDED_DEVELOP_WGSL,
        );
        let hist_pipeline = Self::build_compute_pipeline(
            device,
            &hist_bgl,
            "rawr_histogram",
            EMBEDDED_HISTOGRAM_WGSL,
        );
        let viewport_pipeline = Self::build_viewport_pipeline(
            device,
            &viewport_bgl,
            target_format,
            EMBEDDED_VIEWPORT_WGSL,
        );

        let surface_mode = surface_mode_for_format(target_format);
        info!(
            "Initialized rawr-gpu (6-shader pipeline) on {adapter_label} (surface={target_format:?}, mode={surface_mode})"
        );

        Self {
            target_format,
            surface_mode,
            adapter_label,
            demosaic_bgl,
            downsample_bgl,
            optics_bgl,
            pyramid_bgl,
            develop_bgl,
            hist_bgl,
            viewport_bgl,
            demosaic_pipeline,
            downsample_pipeline,
            optics_pipeline,
            pyramid_pipeline,
            develop_pipeline,
            hist_pipeline,
            viewport_pipeline,
            viewport_hdr_pipeline: None,
            viewport_shader_src: EMBEDDED_VIEWPORT_WGSL.to_owned(),
            proxy_mode: ViewportProxyMode::default(),
            compare_mode: CompareMode::default(),
            linear_sampler,
            nearest_sampler,
            viewport_uniform_buf,
            viewport_hdr_ubo,
            lut3d_tex,
            lut3d_view,
            lut3d_initialized: false,
            has_custom_lut3d: false,
            strands: crate::strands::StrandCache::new(device),
            ai_masks_tex,
            ai_masks_view,
            ai_masks_allocated_full: false,
            uploaded_raster_layers: std::array::from_fn(|_| None),
            raster_mask_upload_count: 0,
            lens_blur_depth_tex,
            relight_depth_view: lens_blur_depth_view.clone(),
            uploaded_relight_depth: None,
            lens_blur_depth_view,
            lens_blur_depth_initialized: false,
            has_lens_blur_depth_map: false,
            display_lut_tex,
            display_lut_view,
            has_display_icc_lut: false,
            proof_lut_tex,
            proof_lut_view,
            gamut_lut_tex,
            gamut_lut_view,
            soft_proofing_enabled: false,
            gamut_warning_enabled: false,
            dcp_cam_to_rec2020: None,
            lens_db: Arc::new(LensDatabase::with_builtin_profiles()),
            optics_field_a_tex,
            optics_field_a_view,
            optics_field_b_tex,
            optics_field_b_view,
            last_optics_info: OpticsMatchInfo::default(),
            loaded: None,
            last_queue: None,
            histogram: GpuHistogram::default(),
            last_develop_ms: 0.0,
            last_prepass_ms: 0.0,
            last_upload_ms: 0.0,
        }
    }

    /// Hot-reloads `shaders/*.wgsl` from disk when running inside the source repo (F5 in UI).
    /// Validates all shader modules & pipelines inside a `wgpu` validation error scope before
    /// swapping live pipelines so a syntax error never crashes the app or corrupts live state.
    pub fn reload_shaders_from_disk(&mut self, device: &wgpu::Device) -> Result<(), GpuError> {
        let dir = locate_shaders_dir();
        let read = |file: &str, fallback: &str| -> String {
            dir.as_ref()
                .and_then(|d| std::fs::read_to_string(d.join(file)).ok())
                .unwrap_or_else(|| fallback.to_owned())
        };

        let demosaic_src = read("demosaic.wgsl", EMBEDDED_DEMOSAIC_WGSL);
        let optics_src = read("optics_denoise.wgsl", EMBEDDED_OPTICS_DENOISE_WGSL);
        let pyramid_src = read("pyramid.wgsl", EMBEDDED_PYRAMID_WGSL);
        let strand_src = read("strands.wgsl", crate::strands::SHADER);
        let develop_src = read("develop.wgsl", EMBEDDED_DEVELOP_WGSL);
        let hist_src = read("histogram.wgsl", EMBEDDED_HISTOGRAM_WGSL);
        let viewport_src = read("viewport.wgsl", EMBEDDED_VIEWPORT_WGSL);

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let new_demosaic = Self::build_compute_pipeline(
            device,
            &self.demosaic_bgl,
            "rawr_demosaic",
            &demosaic_src,
        );
        let new_optics = Self::build_compute_pipeline(
            device,
            &self.optics_bgl,
            "rawr_optics_denoise",
            &optics_src,
        );
        let new_pyramid =
            Self::build_compute_pipeline(device, &self.pyramid_bgl, "rawr_pyramid", &pyramid_src);
        let new_strands = crate::strands::build_pipeline(device, &strand_src);
        let new_develop =
            Self::build_compute_pipeline(device, &self.develop_bgl, "rawr_develop", &develop_src);
        let new_hist =
            Self::build_compute_pipeline(device, &self.hist_bgl, "rawr_histogram", &hist_src);
        let new_viewport = Self::build_viewport_pipeline(
            device,
            &self.viewport_bgl,
            self.target_format,
            &viewport_src,
        );
        let new_viewport_hdr = self.viewport_hdr_pipeline.as_ref().map(|_| {
            Self::build_viewport_pipeline(
                device,
                &self.viewport_bgl,
                wgpu::TextureFormat::Rgba16Float,
                &viewport_src,
            )
        });

        if let Some(err) = pollster::block_on(scope.pop()) {
            warn!("Shader hot-reload validation failed: {err}");
            return Err(GpuError::ShaderReload(err.to_string()));
        }

        self.demosaic_pipeline = new_demosaic;
        self.optics_pipeline = new_optics;
        self.pyramid_pipeline = new_pyramid;
        self.strands.reload(new_strands);
        self.develop_pipeline = new_develop;
        self.hist_pipeline = new_hist;
        self.viewport_shader_src = viewport_src;
        self.viewport_pipeline = new_viewport;
        if let Some(hdr_pipeline) = new_viewport_hdr {
            self.viewport_hdr_pipeline = Some(hdr_pipeline);
        }
        info!("Reloaded WGSL shaders from {:?}", dir);
        Ok(())
    }
}

fn locate_shaders_dir() -> Option<PathBuf> {
    let cwd = std::env::current_dir().ok()?;
    let direct = cwd.join("shaders");
    if direct.is_dir() {
        return Some(direct);
    }
    let parent = cwd.parent()?.parent()?.join("shaders");
    if parent.is_dir() {
        return Some(parent);
    }
    None
}
