use crate::{MAX_POINT_COLORS, MAX_RED_EYES, OverlayOptions};
use bytemuck::{Pod, Zeroable};
use rawr_core::{EditRecipe, LightStyle, MAX_RELIGHT_LIGHTS, Relighting};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct DemosaicUniforms {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) mode: u32,
    pub(crate) cfa_width: u32,
    pub(crate) black_level: [f32; 4],
    pub(crate) white_level: [f32; 4],
    pub(crate) wb_coeffs: [f32; 4],
    pub(crate) cam_to_rec2020_r0: [f32; 4],
    pub(crate) cam_to_rec2020_r1: [f32; 4],
    pub(crate) cam_to_rec2020_r2: [f32; 4],
    pub(crate) cfa_packed: [[u32; 4]; 9],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct SpotGpu {
    pub(crate) target_source: [f32; 4],
    pub(crate) params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct OpticsDenoiseUniforms {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) spot_count: u32,
    pub(crate) flags: u32,
    pub(crate) distortion_abcd: [f32; 4],
    pub(crate) vignette_k123: [f32; 4],
    pub(crate) tca_defringe: [f32; 4],
    pub(crate) denoise: [f32; 4],
    pub(crate) geom_r0: [f32; 4],
    pub(crate) geom_r1: [f32; 4],
    pub(crate) geom_r2: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct PyramidUniforms {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) pass_dir: u32,
    pub(crate) _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct SubMaskGpu {
    pub(crate) header: [u32; 4],
    pub(crate) p0: [f32; 4],
    pub(crate) p1: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct MaskAdjustGpu {
    pub(crate) header: [u32; 4],
    pub(crate) adj0: [f32; 4],
    pub(crate) adj1: [f32; 4],
    pub(crate) adj2: [f32; 4],
    pub(crate) adj3: [f32; 4],
    pub(crate) adj4: [f32; 4],
    pub(crate) replace_target: [f32; 4],
    pub(crate) replace_source: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct DevelopUniforms {
    pub(crate) dims: [u32; 4],
    pub(crate) mask_meta: [u32; 4],
    pub(crate) light0: [f32; 4],
    pub(crate) light1: [f32; 4],
    pub(crate) presence: [f32; 4],
    pub(crate) color0: [f32; 4],
    pub(crate) effects: [f32; 4],
    pub(crate) effects1: [f32; 4],
    pub(crate) hsl_h0: [f32; 4],
    pub(crate) hsl_h1: [f32; 4],
    pub(crate) hsl_s0: [f32; 4],
    pub(crate) hsl_s1: [f32; 4],
    pub(crate) hsl_l0: [f32; 4],
    pub(crate) hsl_l1: [f32; 4],
    pub(crate) bw_m0: [f32; 4],
    pub(crate) bw_m1: [f32; 4],
    pub(crate) grade_shadows: [f32; 4],
    pub(crate) grade_midtones: [f32; 4],
    pub(crate) grade_highlights: [f32; 4],
    pub(crate) calib0: [f32; 4],
    pub(crate) calib1: [f32; 4],
    pub(crate) extra_meta: [u32; 4],
    pub(crate) lens_blur0: [f32; 4],
    pub(crate) lens_blur1: [f32; 4],
    pub(crate) pc_src: [[f32; 4]; MAX_POINT_COLORS],
    pub(crate) pc_shift: [[f32; 4]; MAX_POINT_COLORS],
    pub(crate) red_eyes: [[f32; 4]; MAX_RED_EYES],
    pub(crate) scene_meta: [u32; 4],
    pub(crate) light_positions: [[f32; 4]; MAX_RELIGHT_LIGHTS],
    pub(crate) light_colors: [[f32; 4]; MAX_RELIGHT_LIGHTS],
    pub(crate) light_axes: [[f32; 4]; MAX_RELIGHT_LIGHTS],
}

impl DevelopUniforms {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_recipe(
        width: u32,
        height: u32,
        recipe: &EditRecipe,
        overlays: OverlayOptions,
        mask_count: u32,
        submask_count: u32,
        has_lut3d: bool,
        has_depth_map: bool,
        has_custom_dcp: bool,
    ) -> Self {
        let g = &recipe.color_grading;
        let cal = &recipe.calibration;
        let eff = &recipe.effects;
        let det = &recipe.detail;
        let lb = &recipe.lens_blur;

        let pc_count = recipe.point_colors.len().min(MAX_POINT_COLORS);
        let mut pc_src = [[0.0f32; 4]; MAX_POINT_COLORS];
        let mut pc_shift = [[0.0f32; 4]; MAX_POINT_COLORS];
        let mut pc_viz_idx = 99u32;
        for (i, sw) in recipe.point_colors.iter().take(pc_count).enumerate() {
            pc_src[i] = [
                sw.src_hue_deg.rem_euclid(360.0).to_radians(),
                sw.src_sat.clamp(0.0, 1.0),
                sw.src_luma.clamp(0.0, 1.0),
                (sw.range * 0.01).clamp(0.05, 1.0),
            ];
            pc_shift[i] = [
                (sw.hue_shift * 0.01) * std::f32::consts::PI,
                (sw.sat_shift * 0.01).clamp(-1.0, 1.0),
                (sw.luma_shift * 0.01).clamp(-1.0, 1.0),
                if sw.enabled { 1.0 } else { 0.0 },
            ];
            if pc_viz_idx == 99 && sw.enabled && sw.visualize_range {
                pc_viz_idx = i as u32;
            }
        }

        let red_eye_count = recipe.red_eyes.len().min(MAX_RED_EYES);
        let mut red_eyes = [[0.0f32; 4]; MAX_RED_EYES];
        for (i, patch) in recipe.red_eyes.iter().take(red_eye_count).enumerate() {
            red_eyes[i] = [
                patch.center[0],
                patch.center[1],
                patch.radius.max(1e-4),
                (patch.pupil_darken * 0.01).clamp(0.0, 1.0),
            ];
        }

        let mut flags = overlays.flags_u32(recipe.bw.enabled);
        if has_custom_dcp {
            flags |= 16;
        }
        flags |= (recipe.camera_profile.as_u32() & 0xFF) << 8;

        let mut uniforms = Self {
            dims: [width, height, recipe.tone_mapper.as_u32(), flags],
            mask_meta: [
                mask_count,
                submask_count,
                overlays.selected_mask_u32(),
                u32::from(has_lut3d),
            ],
            light0: [
                2.0f32.powf(recipe.exposure),
                recipe.contrast,
                recipe.highlights,
                recipe.shadows,
            ],
            light1: [
                recipe.whites,
                recipe.blacks,
                recipe.temperature,
                recipe.tint,
            ],
            presence: [
                recipe.texture,
                recipe.clarity,
                recipe.dehaze,
                recipe.vibrance,
            ],
            color0: [
                recipe.saturation,
                (recipe.lut_strength * 0.01).clamp(0.0, 1.0),
                det.sharpen_amount,
                det.sharpen_masking,
            ],
            effects: [
                eff.vignette_amount,
                eff.vignette_midpoint,
                eff.vignette_feather,
                eff.grain_amount,
            ],
            effects1: [eff.grain_size, g.blending, g.balance, 0.0],
            hsl_h0: [
                recipe.hsl.hue[0],
                recipe.hsl.hue[1],
                recipe.hsl.hue[2],
                recipe.hsl.hue[3],
            ],
            hsl_h1: [
                recipe.hsl.hue[4],
                recipe.hsl.hue[5],
                recipe.hsl.hue[6],
                recipe.hsl.hue[7],
            ],
            hsl_s0: [
                recipe.hsl.saturation[0],
                recipe.hsl.saturation[1],
                recipe.hsl.saturation[2],
                recipe.hsl.saturation[3],
            ],
            hsl_s1: [
                recipe.hsl.saturation[4],
                recipe.hsl.saturation[5],
                recipe.hsl.saturation[6],
                recipe.hsl.saturation[7],
            ],
            hsl_l0: [
                recipe.hsl.luminance[0],
                recipe.hsl.luminance[1],
                recipe.hsl.luminance[2],
                recipe.hsl.luminance[3],
            ],
            hsl_l1: [
                recipe.hsl.luminance[4],
                recipe.hsl.luminance[5],
                recipe.hsl.luminance[6],
                recipe.hsl.luminance[7],
            ],
            bw_m0: [
                recipe.bw.mix[0],
                recipe.bw.mix[1],
                recipe.bw.mix[2],
                recipe.bw.mix[3],
            ],
            bw_m1: [
                recipe.bw.mix[4],
                recipe.bw.mix[5],
                recipe.bw.mix[6],
                recipe.bw.mix[7],
            ],
            grade_shadows: [
                g.shadows.hue_deg.to_radians(),
                g.shadows.saturation,
                g.shadows.luminance,
                0.0,
            ],
            grade_midtones: [
                g.midtones.hue_deg.to_radians(),
                g.midtones.saturation,
                g.midtones.luminance,
                0.0,
            ],
            grade_highlights: [
                g.highlights.hue_deg.to_radians(),
                g.highlights.saturation,
                g.highlights.luminance,
                0.0,
            ],
            calib0: [cal.red_hue, cal.red_sat, cal.green_hue, cal.green_sat],
            calib1: [cal.blue_hue, cal.blue_sat, cal.shadows_tint, 0.0],
            extra_meta: [
                pc_count as u32,
                pc_viz_idx,
                red_eye_count as u32,
                u32::from(recipe.hdr_edit),
            ],
            lens_blur0: [
                if lb.enabled { 1.0 } else { 0.0 },
                (lb.blur_amount * 0.01).clamp(0.0, 1.0),
                lb.focal_depth.clamp(0.0, 1.0),
                lb.focal_range.clamp(0.02, 0.95),
            ],
            lens_blur1: [
                (lb.bokeh_boost * 0.01).clamp(0.0, 1.0),
                f32::from(lb.blade_count.clamp(5, 9)),
                if lb.visualize_depth { 1.0 } else { 0.0 },
                if has_depth_map { 1.0 } else { 0.0 },
            ],
            pc_src,
            pc_shift,
            red_eyes,
            scene_meta: [0; 4],
            light_positions: [[0.; 4]; MAX_RELIGHT_LIGHTS],
            light_colors: [[0.; 4]; MAX_RELIGHT_LIGHTS],
            light_axes: [[0.; 4]; MAX_RELIGHT_LIGHTS],
        };
        if let Some(scene) = recipe.relight.as_deref().filter(|scene| scene.enabled) {
            uniforms.pack_lights(scene);
        }
        uniforms
    }

    fn pack_lights(&mut self, scene: &Relighting) {
        for (i, light) in scene
            .lights
            .iter()
            .filter(|l| l.enabled && l.intensity > 0.)
            .take(MAX_RELIGHT_LIGHTS)
            .enumerate()
        {
            self.scene_meta[0] += 1;
            let [x, y] = light.position.map(|p| p.clamp(0., 1.));
            self.light_positions[i] = [
                x,
                y,
                light.distance.clamp(5., 150.) * 0.01,
                light.softness.clamp(0., 100.) * 0.01,
            ];
            // Approximate tungsten to blue sky in reciprocal temperature,
            // with a neutral daylight reference. Precompute once per edit.
            let warmth = (1e6 / light.temperature_k.clamp(2000., 12000.) - 1e6 / 5500.) * 0.004;
            let r = (0.78 * warmth).exp();
            let b = (-1.6 * warmth).exp();
            let power = light.intensity.clamp(0., 300.) * 0.01 / (0.2627 * r + 0.678 + 0.0593 * b);
            self.light_colors[i] = [r * power, power, b * power, 0.];
            let (sin, cos) = light.direction_deg.to_radians().sin_cos();
            let style = match light.style {
                LightStyle::Window => 0.,
                LightStyle::Softbox => 1.,
                LightStyle::Rim => 2.,
                LightStyle::GoldenHour => 3.,
            };
            self.light_axes[i] = [cos, sin, style, 0.];
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct HistUniforms {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) _pad0: u32,
    pub(crate) _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct ViewportUniforms {
    pub(crate) canvas_size: [f32; 2],
    pub(crate) image_size: [f32; 2],
    pub(crate) pan_offset: [f32; 2],
    pub(crate) zoom: f32,
    pub(crate) split_x: f32,
    pub(crate) compare_mode: u32,
    pub(crate) surface_mode: u32,
    pub(crate) color_flags: u32,
    pub(crate) edr_max_linear: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct DownsampleUniforms {
    pub(crate) src_w: u32,
    pub(crate) src_h: u32,
    pub(crate) dst_w: u32,
    pub(crate) dst_h: u32,
}
