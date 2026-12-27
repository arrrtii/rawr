use crate::uniforms::{OpticsDenoiseUniforms, SpotGpu};
use bytemuck::Zeroable;
use egui_wgpu::wgpu;
use rawr_core::{EditRecipe, PhotoMetadata, SpotPatch, ToneCurveSettings};
use rawr_optics::{
    LensDatabase, OpticsField, OpticsQuery, OpticsResolution, geometry_inverse_homography,
};

pub(crate) fn build_optics_pass_data(
    lens_db: &LensDatabase,
    width: u32,
    height: u32,
    recipe: &EditRecipe,
    metadata: &PhotoMetadata,
    spot_count: u32,
) -> (OpticsDenoiseUniforms, OpticsResolution) {
    let query = OpticsQuery::from_metadata(metadata);
    let resolution = lens_db.resolve_full(&query, width, height, &recipe.optics);
    let aspect = width as f32 / (height.max(1) as f32);
    let geom = geometry_inverse_homography(&recipe.geometry, aspect);

    let has_geom_warp = recipe.geometry.straighten_deg.abs() > 1e-3
        || recipe.geometry.perspective_v.abs() > 1e-3
        || recipe.geometry.perspective_h.abs() > 1e-3
        || recipe.geometry.perspective_aspect.abs() > 1e-3
        || (recipe.geometry.perspective_scale - 100.0).abs() > 1e-3;

    let mut flags = 0u32;
    if !resolution.field.is_identity {
        flags |= 1;
    }
    if resolution.field.has_tca {
        flags |= 2;
    }
    if resolution.field.has_vignette {
        flags |= 4;
    }
    if resolution.field.has_warp || has_geom_warp {
        flags |= 8;
    }

    let uniforms = OpticsDenoiseUniforms {
        width,
        height,
        spot_count,
        flags,
        distortion_abcd: resolution.manual.distortion_abcd,
        vignette_k123: resolution.manual.vignette_k123,
        tca_defringe: resolution.manual.tca_defringe,
        denoise: [
            recipe.detail.denoise_luma,
            recipe.detail.denoise_chroma,
            resolution.field.width as f32,
            resolution.field.height as f32,
        ],
        geom_r0: geom[0],
        geom_r1: geom[1],
        geom_r2: geom[2],
    };
    (uniforms, resolution)
}

pub(crate) fn upload_optics_field(
    queue: &wgpu::Queue,
    field_a_tex: &wgpu::Texture,
    field_b_tex: &wgpu::Texture,
    field: &OpticsField,
) {
    let extent = wgpu::Extent3d {
        width: field.width,
        height: field.height,
        depth_or_array_layers: 1,
    };
    let layout = wgpu::TexelCopyBufferLayout {
        offset: 0,
        bytes_per_row: Some(field.width * 16),
        rows_per_image: Some(field.height),
    };
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: field_a_tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytemuck::cast_slice(&field.field_a),
        layout,
        extent,
    );
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: field_b_tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytemuck::cast_slice(&field.field_b),
        layout,
        extent,
    );
}

pub(crate) fn build_curve_lut_rgba32f(tc: &ToneCurveSettings) -> Vec<f32> {
    let parametric = [
        tc.parametric_shadows,
        tc.parametric_darks,
        tc.parametric_lights,
        tc.parametric_highlights,
    ];
    let master = ToneCurveSettings::sample_channel_lut(&tc.master_points, Some(parametric));
    let red = ToneCurveSettings::sample_channel_lut(&tc.red_points, None);
    let green = ToneCurveSettings::sample_channel_lut(&tc.green_points, None);
    let blue = ToneCurveSettings::sample_channel_lut(&tc.blue_points, None);

    let mut data = Vec::with_capacity(256 * 4);
    for i in 0..256 {
        data.push(master[i]);
        data.push(red[i]);
        data.push(green[i]);
        data.push(blue[i]);
    }
    data
}

pub(crate) fn upload_curve_lut(queue: &wgpu::Queue, curve_lut_tex: &wgpu::Texture, data: &[f32]) {
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: curve_lut_tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytemuck::cast_slice(data),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(256 * 16),
            rows_per_image: Some(1),
        },
        wgpu::Extent3d {
            width: 256,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
}

pub(crate) fn pack_spots(spots: &[SpotPatch]) -> (u32, Vec<SpotGpu>) {
    let count = spots.len();
    let mut gpu = Vec::with_capacity(count.max(1));
    for sp in spots {
        gpu.push(SpotGpu {
            target_source: [sp.target[0], sp.target[1], sp.source[0], sp.source[1]],
            params: [
                sp.radius,
                sp.feather,
                sp.opacity,
                if sp.is_heal { 1.0 } else { 0.0 },
            ],
        });
    }
    if gpu.is_empty() {
        gpu.push(SpotGpu::zeroed());
    }
    (count as u32, gpu)
}
