//! Physically motivated depth-aware atmosphere fields and editable Develop mask synthesis.
//!
//! Depth convention across RAWr (`rawr-ai`, Lens Blur, 3D Relighting):
//! `1.0` (`255`) = near foreground, `0.0` (`0`) = far background / sky.
//! We convert to relative distance `d = 1.0 - near` so optical depth increases
//! behind the user's fog-start plane while near subjects stay protected.

use super::super::types::AI_MASK_DIM;
use super::filters::{
    Rgb, box_blur, diffusion_adjustments, fog_tint_adjustments, fog_veil_adjustments, gaussian3,
    guided_filter_1ch, luma2020, sample_grid_bilinear, sample_relight_near, smoothstep,
    solve_color_transfer, solve_glow_color, sunset_glow_adjustments, volumetric_rays_adjustments,
};
use super::settings::{ATMOSPHERE_GROUP, Settings};
use crate::i18n::tr;
use rawr_color::{SRGB_TO_REC2020, srgb_to_linear};
use rawr_core::{LocalAdjustments, LocalMask, MaskCombineOp, RelightDepth, SubMask};
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};

const PREVIEW_MAX_EDGE: usize = 344;
const RAYMARCH_FULL_MAX_EDGE: usize = 448;
const MIN_EFFECTIVE_PEAK: f32 = 0.005;

/// Linear Rec.2020 developed frame with precomputed multi-scale log-luminance
/// bases so preview local clarity/texture closely match `shaders/develop.wgsl`.
pub(super) struct Frame {
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) rgb: Vec<Rgb>,
    pub(super) luma: Vec<f32>,
    pub(super) fine_base: Vec<f32>,
    pub(super) mid_base: Vec<f32>,
    pub(super) dark_veil: Vec<f32>,
}

/// Depth map aligned to a `Frame` (edge-refined once per resolution).
/// Values are nearness in `[0.0, 1.0]` (`1.0` = near foreground, `0.0` = far sky).
pub(super) struct AlignedDepth {
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) near: Vec<f32>,
}

/// Precomputed spatial fields for one evaluation (used for Effect Mask overlay and mask emission).
pub(super) struct AtmosphereFields {
    pub(super) fog: Vec<f32>,
    pub(super) glow: Vec<f32>,
    pub(super) diffusion: Vec<f32>,
    pub(super) rays: Vec<f32>,
}

impl Frame {
    /// Validate and convert an sRGB RGBA16 snapshot into a linear Rec.2020 working frame.
    /// Oversized frames (e.g. headless fallback without GPU proxy) are area-downsampled
    /// cleanly to `AI_MASK_DIM` so memory and compute stay strictly bounded.
    pub(super) fn read(w: u32, h: u32, rgba: &[u16], cancel: &AtomicBool) -> Option<Self> {
        if w == 0 || h == 0 {
            return None;
        }
        let expected = (w as usize).checked_mul(h as usize)?.checked_mul(4)?;
        if rgba.len() != expected {
            return None;
        }
        let (src_w, src_h) = (w as usize, h as usize);
        let stride = src_w.max(src_h).div_ceil(AI_MASK_DIM as usize).max(1);
        let width = src_w.div_ceil(stride);
        let height = src_h.div_ceil(stride);
        let mut rgb = Vec::with_capacity(width * height);
        for dy in 0..height {
            if dy & 15 == 0 && cancel.load(Ordering::Acquire) {
                return None;
            }
            let y0 = dy * stride;
            let y1 = (y0 + stride).min(src_h);
            for dx in 0..width {
                let x0 = dx * stride;
                let x1 = (x0 + stride).min(src_w);
                let mut sum = [0.0f32; 3];
                let count = ((x1 - x0) * (y1 - y0)) as f32;
                for y in y0..y1 {
                    let row_base = y * src_w * 4;
                    for x in x0..x1 {
                        let base = row_base + x * 4;
                        let lin = [
                            srgb_to_linear(f32::from(rgba[base]) / 65535.0),
                            srgb_to_linear(f32::from(rgba[base + 1]) / 65535.0),
                            srgb_to_linear(f32::from(rgba[base + 2]) / 65535.0),
                        ];
                        let rec = SRGB_TO_REC2020.mul_vec(lin);
                        sum[0] += rec[0].max(0.0);
                        sum[1] += rec[1].max(0.0);
                        sum[2] += rec[2].max(0.0);
                    }
                }
                rgb.push([sum[0] / count, sum[1] / count, sum[2] / count]);
            }
        }
        Self::from_rgb(width, height, rgb, cancel)
    }

    fn from_rgb(width: usize, height: usize, rgb: Vec<Rgb>, cancel: &AtomicBool) -> Option<Self> {
        let luma: Vec<f32> = rgb.iter().map(|&c| luma2020(c).max(0.0)).collect();
        let log_y: Vec<f32> = luma.iter().map(|&y| y.max(1e-6).log2()).collect();
        let dark_raw: Vec<f32> = rgb
            .iter()
            .map(|c| c[0].min(c[1]).min(c[2]).clamp(0.0, 1.0))
            .collect();
        let long = width.max(height);
        let fine_r = (long / 180).clamp(1, 5);
        let mid_r = (long / 44).clamp(3, 18);
        let fine_base = box_blur(&log_y, width, height, fine_r, cancel)?;
        let mid_base = box_blur(&log_y, width, height, mid_r, cancel)?;
        let dark_veil = box_blur(&dark_raw, width, height, (fine_r * 2).max(2), cancel)?;
        Some(Self {
            width,
            height,
            rgb,
            luma,
            fine_base,
            mid_base,
            dark_veil,
        })
    }

    pub(super) fn preview_frame(&self, cancel: &AtomicBool) -> Option<Self> {
        let stride = self
            .width
            .max(self.height)
            .div_ceil(PREVIEW_MAX_EDGE)
            .max(1);
        if stride == 1 {
            return Some(Self {
                width: self.width,
                height: self.height,
                rgb: self.rgb.clone(),
                luma: self.luma.clone(),
                fine_base: self.fine_base.clone(),
                mid_base: self.mid_base.clone(),
                dark_veil: self.dark_veil.clone(),
            });
        }
        let width = self.width.div_ceil(stride);
        let height = self.height.div_ceil(stride);
        let mut rgb = Vec::with_capacity(width * height);
        for dy in 0..height {
            if dy & 15 == 0 && cancel.load(Ordering::Acquire) {
                return None;
            }
            let y0 = dy * stride;
            let y1 = (y0 + stride).min(self.height);
            for dx in 0..width {
                let x0 = dx * stride;
                let x1 = (x0 + stride).min(self.width);
                let mut sum = [0.0f32; 3];
                let count = ((x1 - x0) * (y1 - y0)) as f32;
                for y in y0..y1 {
                    let row = y * self.width;
                    for x in x0..x1 {
                        let px = self.rgb[row + x];
                        sum[0] += px[0];
                        sum[1] += px[1];
                        sum[2] += px[2];
                    }
                }
                rgb.push([sum[0] / count, sum[1] / count, sum[2] / count]);
            }
        }
        Self::from_rgb(width, height, rgb, cancel)
    }

    /// Resample `depth` to this frame's grid and lightly snap edges to luminance silhouettes.
    pub(super) fn align_depth(
        &self,
        depth: &RelightDepth,
        cancel: &AtomicBool,
    ) -> Option<AlignedDepth> {
        let mut near = vec![0.0f32; self.width * self.height];
        let w_denom = self.width.saturating_sub(1).max(1) as f32;
        let h_denom = self.height.saturating_sub(1).max(1) as f32;
        for y in 0..self.height {
            if y & 31 == 0 && cancel.load(Ordering::Acquire) {
                return None;
            }
            let v = y as f32 / h_denom;
            let row = &mut near[y * self.width..(y + 1) * self.width];
            for (x, out) in row.iter_mut().enumerate() {
                let u = x as f32 / w_denom;
                *out = sample_relight_near(depth, [u, v]);
            }
        }
        let guide: Vec<f32> = self
            .luma
            .iter()
            .map(|&y| y.clamp(0.0, 1.0).sqrt())
            .collect();
        let radius = (self.width.min(self.height) / 96).clamp(1, 5);
        let refined = if self.width.min(self.height) >= 16 {
            guided_filter_1ch(
                &guide,
                &near,
                self.width,
                self.height,
                radius,
                0.005,
                cancel,
            )?
        } else {
            near
        };
        Some(AlignedDepth {
            width: self.width,
            height: self.height,
            near: refined,
        })
    }

    /// Compute the four spatial atmospheric fields for `settings` on this frame.
    pub(super) fn synthesize_fields(
        &self,
        depth: &AlignedDepth,
        settings: &Settings,
        high_quality: bool,
        cancel: &AtomicBool,
    ) -> Option<AtmosphereFields> {
        if depth.width != self.width || depth.height != self.height {
            return None;
        }
        let n = self.width * self.height;
        let fog = self.compute_fog_field(depth, settings, cancel)?;
        let glow = if settings.has_sunset_glow() {
            self.compute_sunset_glow_field(depth, settings, cancel)?
        } else {
            vec![0.0; n]
        };
        let diffusion = if settings.has_diffusion() {
            self.compute_diffusion_field(depth, settings, cancel)?
        } else {
            vec![0.0; n]
        };
        let rays = if settings.has_rays() {
            self.compute_volumetric_rays_field(depth, settings, high_quality, cancel)?
        } else {
            vec![0.0; n]
        };
        Some(AtmosphereFields {
            fog,
            glow,
            diffusion,
            rays,
        })
    }

    /// Build editable Develop `LocalMask` layers representing the active atmosphere.
    pub(super) fn build_masks(
        &self,
        depth: &AlignedDepth,
        settings: &Settings,
        high_quality: bool,
        cancel: &AtomicBool,
    ) -> Option<(Vec<LocalMask>, AtmosphereFields)> {
        let fields = self.synthesize_fields(depth, settings, high_quality, cancel)?;
        let color = solve_color_transfer(settings.color, settings.color_strength);
        let mut masks = Vec::with_capacity(5);

        if settings.has_fog() {
            let density = (settings.density / 100.0).clamp(0.0, 1.0);
            let aerial = (settings.aerial_perspective / 100.0).clamp(0.0, 1.0);
            let strength = (density * 0.92 + aerial * 0.55).clamp(0.0, 1.0);
            if let Some((alpha_r8, opacity)) = quantize_field(&fields.fog, strength) {
                let haze_id = LocalMask::fresh_id();
                masks.push(make_raster_mask(
                    haze_id.clone(),
                    tr("Atmosphere: Haze"),
                    self.width,
                    self.height,
                    alpha_r8,
                    opacity,
                    fog_veil_adjustments(density, aerial, color),
                ));
                if color.tinted {
                    let tint_strength = (settings.color_strength / 100.0).clamp(0.0, 1.0);
                    let tint_opacity = (0.35 + 0.65 * tint_strength).clamp(0.0, 1.0);
                    masks.push(LocalMask {
                        id: LocalMask::fresh_id(),
                        name: tr("Atmosphere: Color Tint").to_owned(),
                        opacity: tint_opacity,
                        auto_group: Some(ATMOSPHERE_GROUP.to_owned()),
                        adjustments: fog_tint_adjustments(color),
                        sub_masks: vec![SubMask::Linked {
                            mask_id: haze_id,
                            op: MaskCombineOp::Add,
                        }],
                        ..Default::default()
                    });
                }
            }
        }

        if settings.has_sunset_glow() {
            let glow_amt = (settings.sunset_glow / 100.0).clamp(0.0, 1.0);
            if let Some((alpha_r8, opacity)) = quantize_field(&fields.glow, 0.25 + 0.75 * glow_amt)
            {
                let glow_color = solve_glow_color(settings.color, settings.color_strength);
                masks.push(make_raster_mask(
                    LocalMask::fresh_id(),
                    tr("Atmosphere: Sunset Glow"),
                    self.width,
                    self.height,
                    alpha_r8,
                    opacity,
                    sunset_glow_adjustments(glow_amt, glow_color),
                ));
            }
        }

        if settings.has_diffusion() {
            let diff_amt = (settings.diffusion / 100.0).clamp(0.0, 1.0);
            if let Some((alpha_r8, opacity)) =
                quantize_field(&fields.diffusion, 0.20 + 0.80 * diff_amt)
            {
                masks.push(make_raster_mask(
                    LocalMask::fresh_id(),
                    tr("Atmosphere: Light Diffusion"),
                    self.width,
                    self.height,
                    alpha_r8,
                    opacity,
                    diffusion_adjustments(diff_amt, color),
                ));
            }
        }

        if settings.has_rays() {
            let rays_amt = (settings.rays_intensity / 100.0).clamp(0.0, 1.0);
            if let Some((alpha_r8, opacity)) = quantize_field(&fields.rays, 0.22 + 0.78 * rays_amt)
            {
                let ray_color = solve_glow_color(settings.color, settings.color_strength);
                masks.push(make_raster_mask(
                    LocalMask::fresh_id(),
                    tr("Atmosphere: Volumetric Rays"),
                    self.width,
                    self.height,
                    alpha_r8,
                    opacity,
                    volumetric_rays_adjustments(rays_amt, ray_color),
                ));
            }
        }

        Some((masks, fields))
    }

    fn compute_fog_field(
        &self,
        depth: &AlignedDepth,
        settings: &Settings,
        cancel: &AtomicBool,
    ) -> Option<Vec<f32>> {
        let n = self.width * self.height;
        if !settings.has_fog() {
            return Some(vec![0.0; n]);
        }
        let d_start = settings.fog_start_depth.clamp(0.0, 0.96);
        let falloff = (settings.falloff / 100.0).clamp(0.0, 1.0);
        let prot = (settings.near_protection / 100.0).clamp(0.0, 1.0);
        let density = (settings.density / 100.0).clamp(0.0, 1.0);
        let aerial = (settings.aerial_perspective / 100.0).clamp(0.0, 1.0);
        let height = (settings.height / 100.0).clamp(0.05, 1.0);

        let edge_band = (0.03 + 0.16 * falloff) * (1.0 - 0.62 * prot);
        let near_cut = (d_start - edge_band * 0.25).max(0.0);
        let far_cut = (d_start + edge_band.max(0.02)).min(1.0);
        let span = (1.0 - d_start).max(0.10);
        let gamma = 0.65 + 1.25 * falloff;
        let eff_density = density.max(aerial * 0.72);
        let sigma = 0.65 + 3.4 * eff_density;

        let mut fog = vec![0.0f32; n];
        let h_f = self.height as f32;
        for (y, row) in fog.chunks_exact_mut(self.width).enumerate() {
            if y & 31 == 0 && cancel.load(Ordering::Acquire) {
                return None;
            }
            let v = (y as f32 + 0.5) / h_f;
            let h_w = height_weight(v, height);
            let depth_row = &depth.near[y * self.width..(y + 1) * self.width];
            for (dst, &near) in row.iter_mut().zip(depth_row) {
                let d = (1.0 - near).clamp(0.0, 1.0);
                let subject_allow = smoothstep(near_cut, far_cut, d);
                let rel_dist = ((d - d_start).max(0.0) / span).clamp(0.0, 1.0);
                let optical = rel_dist.powf(gamma) * h_w;
                *dst = ((1.0 - (-sigma * optical).exp()) * subject_allow).clamp(0.0, 1.0);
            }
        }
        Some(fog)
    }

    fn compute_sunset_glow_field(
        &self,
        depth: &AlignedDepth,
        settings: &Settings,
        cancel: &AtomicBool,
    ) -> Option<Vec<f32>> {
        let spread = (settings.sunset_spread / 100.0).clamp(0.15, 1.0);
        let d_start = settings.fog_start_depth.clamp(0.0, 0.96);
        let prot = (settings.near_protection / 100.0).clamp(0.0, 1.0);
        let sun = settings.sun_uv;
        let (w_f, h_f) = (self.width as f32, self.height as f32);
        let aspect = [w_f / w_f.max(h_f), h_f / w_f.max(h_f)];
        let inv_core2 = 1.0 / (2.0 * (0.14 + 0.28 * spread).powi(2));
        let inv_wide2 = 1.0 / (2.0 * (0.34 + 0.72 * spread).powi(2));
        let inv_hor2 = 1.0 / (2.0 * (0.18 + 0.32 * spread).powi(2));

        let mut glow = vec![0.0f32; self.width * self.height];
        for (y, row) in glow.chunks_exact_mut(self.width).enumerate() {
            if y & 31 == 0 && cancel.load(Ordering::Acquire) {
                return None;
            }
            let v = (y as f32 + 0.5) / h_f;
            let dy = (v - sun[1]) * aspect[1];
            let hor = (-(v - sun[1]).powi(2) * inv_hor2).exp();
            let depth_row = &depth.near[y * self.width..(y + 1) * self.width];
            for (x, (dst, &near)) in row.iter_mut().zip(depth_row).enumerate() {
                let u = (x as f32 + 0.5) / w_f;
                let dx = (u - sun[0]) * aspect[0];
                let r2 = dx * dx + dy * dy;
                let lobe = 0.58 * (-r2 * inv_core2).exp() + 0.42 * (-r2 * inv_wide2).exp();
                let directional = (0.72 * lobe + 0.28 * hor * (0.35 + 0.65 * lobe)).clamp(0.0, 1.0);
                let d = (1.0 - near).clamp(0.0, 1.0);
                let fg_allow = foreground_allow(d, d_start, prot);
                *dst = (directional * (0.28 + 0.72 * d.powf(0.7)) * fg_allow).clamp(0.0, 1.0);
            }
        }
        Some(glow)
    }

    fn compute_diffusion_field(
        &self,
        depth: &AlignedDepth,
        settings: &Settings,
        cancel: &AtomicBool,
    ) -> Option<Vec<f32>> {
        let d_start = settings.fog_start_depth.clamp(0.0, 0.96);
        let prot = (settings.near_protection / 100.0).clamp(0.0, 1.0);
        let radius_pct = (settings.diffusion_radius / 100.0).clamp(0.10, 1.0);
        let n = self.width * self.height;

        let mut emit = vec![0.0f32; n];
        for i in 0..n {
            if i & 4095 == 0 && cancel.load(Ordering::Acquire) {
                return None;
            }
            let d = (1.0 - depth.near[i]).clamp(0.0, 1.0);
            let fg_allow = foreground_allow(d, d_start, prot);
            let bright = smoothstep(0.18, 0.88, self.luma[i]);
            emit[i] = bright * (0.20 + 0.80 * d.powf(0.75)) * fg_allow;
        }
        let long = self.width.max(self.height) as f32;
        let r1 = (long * (0.014 + 0.032 * radius_pct)).round().max(1.0) as usize;
        let r2 = (long * (0.038 + 0.088 * radius_pct)).round().max(2.0) as usize;
        let med = gaussian3(&emit, self.width, self.height, r1, cancel)?;
        let wide = gaussian3(&emit, self.width, self.height, r2, cancel)?;

        let mut out = vec![0.0f32; n];
        let edge_wrap = (1.0 - prot) * 0.24;
        for (i, dst) in out.iter_mut().enumerate() {
            let d = (1.0 - depth.near[i]).clamp(0.0, 1.0);
            let fg_allow = foreground_allow(d, d_start, prot);
            let shield = (fg_allow + edge_wrap * (1.0 - fg_allow)).clamp(0.0, 1.0);
            *dst = ((0.55 * med[i] + 0.45 * wide[i]) * 1.65 * shield).clamp(0.0, 1.0);
        }
        Some(out)
    }

    fn compute_volumetric_rays_field(
        &self,
        depth: &AlignedDepth,
        settings: &Settings,
        high_quality: bool,
        cancel: &AtomicBool,
    ) -> Option<Vec<f32>> {
        let max_ray_edge = if high_quality {
            RAYMARCH_FULL_MAX_EDGE
        } else {
            self.width.max(self.height)
        };
        let stride = self.width.max(self.height).div_ceil(max_ray_edge).max(1);
        let rw = self.width.div_ceil(stride);
        let rh = self.height.div_ceil(stride);
        let steps = if high_quality { 56usize } else { 32usize };

        let (depth_r, luma_r) = downsample_ray_inputs(self, depth, rw, rh, stride, cancel)?;
        let sun = settings.sun_uv;
        let d_start = settings.fog_start_depth.clamp(0.0, 0.96);
        let z_fog_plane = (1.0 - d_start).clamp(0.04, 1.0);
        let occ_gain = 0.15 + 1.15 * (settings.rays_occlusion / 100.0).clamp(0.0, 1.0);
        let (rw_f, rh_f) = (rw as f32, rh as f32);
        let aspect = [rw_f / rw_f.max(rh_f), rh_f / rw_f.max(rh_f)];

        let mut trans_grid = vec![0.0f32; rw * rh];
        let cancelled = AtomicBool::new(false);
        trans_grid
            .par_chunks_exact_mut(rw)
            .enumerate()
            .for_each(|(ry, row)| {
                if cancel.load(Ordering::Acquire) {
                    cancelled.store(true, Ordering::Release);
                    return;
                }
                let v = (ry as f32 + 0.5) / rh_f;
                for (rx, dst) in row.iter_mut().enumerate() {
                    let u = (rx as f32 + 0.5) / rw_f;
                    let du = sun[0] - u;
                    let dv = sun[1] - v;
                    let dist = (du * aspect[0]).hypot(dv * aspect[1]);
                    let z_parcel = depth_r[ry * rw + rx].min(z_fog_plane);
                    let jitter = (((rx.wrapping_mul(374_761_393))
                        .wrapping_add(ry.wrapping_mul(668_265_263))
                        >> 16)
                        & 255) as f32
                        / 255.0;
                    let step_w = (0.30 + 1.60 * dist) / steps as f32;
                    let mut occ_accum = 0.0f32;
                    for s in 1..=steps {
                        let t =
                            ((s as f32 - 0.5 + 0.5 * jitter) / steps as f32).clamp(0.005, 0.995);
                        let q = [u + du * t, v + dv * t];
                        let z_q = sample_grid_bilinear(&depth_r, rw, rh, q);
                        let l_q = sample_grid_bilinear(&luma_r, rw, rh, q);
                        let z_ray = z_parcel * (1.0 - 0.25 * t);
                        let protrusion = (z_q - (z_ray + 0.06)).max(0.0);
                        let depth_block = smoothstep(0.0, 0.22, protrusion);
                        let canopy_block = (1.0 - smoothstep(0.04, 0.36, l_q))
                            * smoothstep(0.02, 0.18, (z_q - z_ray).max(0.0));
                        occ_accum += (0.80 * depth_block + 0.20 * canopy_block) * occ_gain * step_w;
                        if occ_accum > 1.2 {
                            break;
                        }
                    }
                    *dst = (-occ_accum * 9.5).exp();
                }
            });
        if cancelled.load(Ordering::Acquire) || cancel.load(Ordering::Acquire) {
            return None;
        }
        let smooth_trans = box_blur(&trans_grid, rw, rh, 1, cancel)?;

        let decay_len = 0.22 + 0.95 * (settings.rays_length / 100.0).clamp(0.15, 1.0);
        let height = (settings.height / 100.0).clamp(0.05, 1.0);
        let prot = (settings.near_protection / 100.0).clamp(0.0, 1.0);
        let (w_f, h_f) = (self.width as f32, self.height as f32);
        let full_aspect = [w_f / w_f.max(h_f), h_f / w_f.max(h_f)];

        let mut rays = vec![0.0f32; self.width * self.height];
        for (y, row) in rays.chunks_exact_mut(self.width).enumerate() {
            if y & 31 == 0 && cancel.load(Ordering::Acquire) {
                return None;
            }
            let v = (y as f32 + 0.5) / h_f;
            let h_w = height_weight(v, height);
            let depth_row = &depth.near[y * self.width..(y + 1) * self.width];
            for (x, (dst, &near)) in row.iter_mut().zip(depth_row).enumerate() {
                let u = (x as f32 + 0.5) / w_f;
                let dist = ((sun[0] - u) * full_aspect[0]).hypot((sun[1] - v) * full_aspect[1]);
                let trans = sample_grid_bilinear(&smooth_trans, rw, rh, [u, v]);
                let radial = (-dist / decay_len).exp();
                let sun_core = 0.24 * (-(dist * dist) / (2.0 * 0.085 * 0.085)).exp();
                let d = (1.0 - near).clamp(0.0, 1.0);
                let fg_allow = foreground_allow(d, d_start, prot);
                let medium = 0.42 + 0.58 * h_w * (0.35 + 0.65 * d);
                *dst = ((trans * radial + sun_core * trans) * medium * fg_allow).clamp(0.0, 1.0);
            }
        }
        Some(rays)
    }
}

fn downsample_ray_inputs(
    frame: &Frame,
    depth: &AlignedDepth,
    rw: usize,
    rh: usize,
    stride: usize,
    cancel: &AtomicBool,
) -> Option<(Vec<f32>, Vec<f32>)> {
    if stride == 1 {
        return Some((depth.near.clone(), frame.luma.clone()));
    }
    let mut depth_r = vec![0.0f32; rw * rh];
    let mut luma_r = vec![0.0f32; rw * rh];
    for ry in 0..rh {
        if ry & 31 == 0 && cancel.load(Ordering::Acquire) {
            return None;
        }
        let y0 = ry * stride;
        let y1 = (y0 + stride).min(frame.height);
        for rx in 0..rw {
            let x0 = rx * stride;
            let x1 = (x0 + stride).min(frame.width);
            let mut max_near = 0.0f32;
            let mut sum_luma = 0.0f32;
            let count = ((x1 - x0) * (y1 - y0)) as f32;
            for y in y0..y1 {
                let row = y * frame.width;
                for x in x0..x1 {
                    max_near = max_near.max(depth.near[row + x]);
                    sum_luma += frame.luma[row + x];
                }
            }
            depth_r[ry * rw + rx] = max_near;
            luma_r[ry * rw + rx] = sum_luma / count;
        }
    }
    Some((depth_r, luma_r))
}

#[inline]
fn height_weight(v: f32, height: f32) -> f32 {
    let elev = (1.0 - v).clamp(0.0, 1.0);
    let full_blend = smoothstep(0.86, 1.0, height);
    let band = 0.12 + 0.28 * height;
    let cutoff = 1.0
        - smoothstep(
            (height - band * 0.45).max(0.0),
            (height + band * 0.65).min(1.2),
            elev,
        );
    let barometric = (-elev / (0.14 + 1.35 * height * height)).exp();
    let shaped = (0.72 * cutoff + 0.28 * barometric).clamp(0.0, 1.0);
    shaped + (1.0 - shaped) * full_blend
}

#[inline]
fn foreground_allow(d: f32, d_start: f32, prot: f32) -> f32 {
    let fg_floor = (d_start * 0.85).max(0.18 * prot);
    let fg_band = (0.14 * (1.0 - 0.65 * prot)).max(0.025);
    let allow = smoothstep(
        (fg_floor - fg_band * 0.3).max(0.0),
        (fg_floor + fg_band).min(1.0),
        d,
    );
    (1.0 - prot * (1.0 - allow)).clamp(0.0, 1.0)
}

fn quantize_field(field: &[f32], strength: f32) -> Option<(Vec<u8>, f32)> {
    let peak = field.iter().copied().fold(0.0f32, f32::max);
    let opacity = (peak * strength).clamp(0.0, 1.0);
    if opacity < MIN_EFFECTIVE_PEAK || peak <= 1e-6 {
        return None;
    }
    let scale = 255.0 / peak;
    let alpha_r8: Vec<u8> = field
        .iter()
        .map(|&v| (v * scale).clamp(0.0, 255.0).round() as u8)
        .collect();
    if alpha_r8.iter().all(|&a| a == 0) {
        return None;
    }
    Some((alpha_r8, opacity))
}

fn make_raster_mask(
    id: String,
    name: &str,
    width: usize,
    height: usize,
    alpha_r8: Vec<u8>,
    opacity: f32,
    adjustments: LocalAdjustments,
) -> LocalMask {
    LocalMask {
        id,
        name: name.to_owned(),
        opacity,
        auto_group: Some(ATMOSPHERE_GROUP.to_owned()),
        adjustments,
        sub_masks: vec![SubMask::Raster {
            label: tr("Depth-Aware Atmosphere").to_owned(),
            width: width as u32,
            height: height as u32,
            alpha_r8,
            op: MaskCombineOp::Add,
            source: None,
            depth_selection: None,
            subject_edges: None,
        }],
        ..Default::default()
    }
}
