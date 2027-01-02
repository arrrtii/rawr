//! Geometry/optics transform mapping, user-spot-safe `SpotPatch` planning,
//! clean donor patch selection, and CPU before/after Heal preview rendering.
//!
//! Matches `shaders/optics_denoise.wgsl` exactly:
//! `out_uv --(geometry_inverse_homography)--> src_uv --(optics warp)--> base_uv (sensor)`.
//! `SpotPatch` coordinates live in `out_uv`, so sensor defects are mapped forward through
//! the inverse of the optics warp and the inverse of `geometry_inverse_homography`.

use super::model::{
    ApplyOptions, PhotoSpotPlan, SENSOR_DUST_SPOT_PREFIX, SensorDefect, SensorPreviewImage,
    is_sensor_dust_spot, sanitize_spot_tag,
};
use crate::develop_panel::MAX_SPOTS;
use crate::i18n::tr;
use rawr_core::{EditRecipe, GeometrySettings, SpotPatch};
use rawr_optics::{OpticsResolution, geometry_inverse_homography};

/// Result of projecting one physical sensor defect into a photo's post-transform output space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum MappedSpot {
    Placed {
        out_uv: [f32; 2],
        out_radius: f32,
        heavy_warp: bool,
    },
    OutsideCrop,
    UnsafeTransform,
}

/// Maps coordinates bidirectionally between physical sensor UV and post-transform output UV.
pub(super) struct SensorMapper<'a> {
    width: u32,
    height: u32,
    aspect: f32,
    inv_h: [[f32; 3]; 3],
    fwd_h: Option<[[f32; 3]; 3]>,
    optics: Option<&'a OpticsResolution>,
    has_optics_warp: bool,
    has_manual_dist: bool,
    pub(super) has_geometry_transform: bool,
    pub(super) heavy_perspective: bool,
}

impl<'a> SensorMapper<'a> {
    pub(super) fn new(
        width: u32,
        height: u32,
        geometry: &GeometrySettings,
        optics: Option<&'a OpticsResolution>,
    ) -> Self {
        let aspect = (width.max(1) as f32) / (height.max(1) as f32);
        let raw_inv = geometry_inverse_homography(geometry, aspect);
        let inv_h = [
            [raw_inv[0][0], raw_inv[0][1], raw_inv[0][2]],
            [raw_inv[1][0], raw_inv[1][1], raw_inv[1][2]],
            [raw_inv[2][0], raw_inv[2][1], raw_inv[2][2]],
        ];
        let fwd_h = invert_3x3(inv_h);
        let has_manual_dist = optics.is_some_and(|res| {
            let abcd = res.manual.distortion_abcd;
            abcd[0].abs() > 1e-6
                || abcd[1].abs() > 1e-6
                || abcd[2].abs() > 1e-6
                || (abcd[3] - 1.0).abs() > 1e-6
        });
        let has_field_warp = optics.is_some_and(|res| !res.field.is_identity && res.field.has_warp);
        let has_geometry_transform = geometry != &GeometrySettings::default();
        let heavy_perspective = geometry.perspective_v.abs() > 45.0
            || geometry.perspective_h.abs() > 45.0
            || geometry.perspective_aspect.abs() > 40.0;

        Self {
            width: width.max(1),
            height: height.max(1),
            aspect,
            inv_h,
            fwd_h,
            optics,
            has_optics_warp: has_field_warp || has_manual_dist,
            has_manual_dist,
            has_geometry_transform,
            heavy_perspective,
        }
    }

    pub(super) fn has_any_transform(&self) -> bool {
        self.has_geometry_transform || self.has_optics_warp
    }

    /// Evaluates the exact shader optics warp `src_uv -> base_uv` (Green channel).
    fn apply_optics_warp(&self, src_uv: [f32; 2]) -> [f32; 2] {
        let Some(res) = self.optics else {
            return src_uv;
        };
        let mut g_uv = src_uv;
        if !res.field.is_identity && res.field.has_warp {
            let (_, sampled_g, _, _) = res.field.sample_uv(src_uv[0], src_uv[1]);
            g_uv = sampled_g;
        }
        if self.has_manual_dist {
            g_uv = apply_manual_distortion(
                g_uv,
                self.width as f32,
                self.height as f32,
                res.manual.distortion_abcd,
            );
        }
        g_uv
    }

    /// Inverts `apply_optics_warp(src_uv) == sensor_uv` via damped fixed-point iteration.
    fn invert_optics_warp(&self, sensor_uv: [f32; 2]) -> Option<[f32; 2]> {
        if !self.has_optics_warp {
            return Some(sensor_uv);
        }
        let mut src = sensor_uv;
        for _ in 0..12 {
            let warped = self.apply_optics_warp(src);
            if !warped[0].is_finite() || !warped[1].is_finite() {
                return None;
            }
            let err_u = sensor_uv[0] - warped[0];
            let err_v = sensor_uv[1] - warped[1];
            if err_u.hypot(err_v) < 2e-5 {
                return Some(src);
            }
            src[0] = (src[0] + err_u * 0.85).clamp(-0.35, 1.35);
            src[1] = (src[1] + err_v * 0.85).clamp(-0.35, 1.35);
        }
        let final_w = self.apply_optics_warp(src);
        let residual = (sensor_uv[0] - final_w[0]).hypot(sensor_uv[1] - final_w[1]);
        (residual < 0.004).then_some(src)
    }

    /// Maps an output-space UV back to physical sensor UV (matching `sample_optics_rgb`).
    pub(super) fn output_to_sensor(&self, out_uv: [f32; 2]) -> Option<[f32; 2]> {
        let src_uv = project_3x3(self.inv_h, out_uv)?;
        if !in_unit_box(src_uv, 0.0) {
            return None;
        }
        let base_uv = self.apply_optics_warp(src_uv);
        in_unit_box(base_uv, 0.0).then_some(base_uv)
    }

    /// Maps a physical sensor defect `(sensor_uv, sensor_radius)` into post-transform output space.
    pub(super) fn map_sensor_to_output(
        &self,
        sensor_uv: [f32; 2],
        sensor_radius: f32,
    ) -> MappedSpot {
        let Some(fwd) = self.fwd_h else {
            return MappedSpot::UnsafeTransform;
        };
        let Some(src_uv) = self.invert_optics_warp(sensor_uv) else {
            return MappedSpot::UnsafeTransform;
        };
        let Some(out_uv) = project_3x3(fwd, src_uv) else {
            return MappedSpot::UnsafeTransform;
        };
        if !in_unit_box(out_uv, 1e-4) {
            return MappedSpot::OutsideCrop;
        }
        let out_uv = [out_uv[0].clamp(0.0, 1.0), out_uv[1].clamp(0.0, 1.0)];

        // Confirm projective round-trip to reject points mirrored across a perspective horizon.
        let Some(round_src) = project_3x3(self.inv_h, out_uv) else {
            return MappedSpot::UnsafeTransform;
        };
        if (round_src[0] - src_uv[0]).hypot(round_src[1] - src_uv[1]) > 0.004 {
            return MappedSpot::UnsafeTransform;
        }

        // Estimate local Jacobian scale in the shader's aspect-weighted distance metric.
        let eps = sensor_radius.clamp(0.003, 0.02);
        let probe_x = [
            (src_uv[0] + eps / self.aspect).clamp(0.0, 1.0),
            src_uv[1].clamp(0.0, 1.0),
        ];
        let probe_y = [src_uv[0].clamp(0.0, 1.0), (src_uv[1] + eps).clamp(0.0, 1.0)];
        let (scale_x, scale_y) = match (project_3x3(fwd, probe_x), project_3x3(fwd, probe_y)) {
            (Some(ox), Some(oy)) => {
                let dx_in = ((probe_x[0] - src_uv[0]) * self.aspect).hypot(probe_x[1] - src_uv[1]);
                let dy_in = ((probe_y[0] - src_uv[0]) * self.aspect).hypot(probe_y[1] - src_uv[1]);
                let dx_out = aspect_dist(out_uv, ox, self.aspect);
                let dy_out = aspect_dist(out_uv, oy, self.aspect);
                let sx = if dx_in > 1e-5 { dx_out / dx_in } else { 1.0 };
                let sy = if dy_in > 1e-5 { dy_out / dy_in } else { 1.0 };
                (sx, sy)
            }
            _ => return MappedSpot::UnsafeTransform,
        };

        if !scale_x.is_finite() || !scale_y.is_finite() || scale_x < 0.1 || scale_y < 0.1 {
            return MappedSpot::UnsafeTransform;
        }
        let max_s = scale_x.max(scale_y);
        let min_s = scale_x.min(scale_y).max(1e-4);
        let anisotropy = max_s / min_s;
        let heavy_warp = self.heavy_perspective || anisotropy > 2.2 || max_s > 6.0;
        let out_radius = (sensor_radius * 0.5 * (scale_x + scale_y)).clamp(0.004, 0.12);

        MappedSpot::Placed {
            out_uv,
            out_radius,
            heavy_warp,
        }
    }

    /// Returns `true` only when `source_uv` and its 4 shader illumination-matching ring taps
    /// all resolve strictly inside the valid sensor frame (never sampling black borders).
    pub(super) fn is_clean_output_source(&self, source_uv: [f32; 2], radius: f32) -> bool {
        let margin = (radius * 0.25).max(0.003);
        if !in_unit_box(source_uv, -margin) {
            return false;
        }
        let ring = radius * 1.15;
        let taps = [
            source_uv,
            [source_uv[0] + ring / self.aspect, source_uv[1]],
            [source_uv[0] - ring / self.aspect, source_uv[1]],
            [source_uv[0], source_uv[1] + ring],
            [source_uv[0], source_uv[1] - ring],
        ];
        taps.iter().all(|&uv| {
            in_unit_box(uv, -0.002)
                && self
                    .output_to_sensor(uv)
                    .is_some_and(|s| in_unit_box(s, -0.002))
        })
    }
}

/// Describes active non-default transforms on a photo for the review UI.
pub(super) fn describe_transforms(
    geometry: &GeometrySettings,
    has_optics_warp: bool,
    heavy_warning: bool,
) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();
    if geometry.is_cropped() {
        parts.push(tr("Crop").to_owned());
    }
    if !geometry.rotate_90.is_multiple_of(4) {
        parts.push(tr_format!(
            "Rotate {0}°",
            (geometry.rotate_90 % 4) as u16 * 90
        ));
    }
    if geometry.flip_h || geometry.flip_v {
        parts.push(tr("Flip").to_owned());
    }
    if geometry.straighten_deg.abs() > 0.05 {
        parts.push(tr_format!(
            "Straighten {0}°",
            format_args!("{:+.1}", geometry.straighten_deg)
        ));
    }
    if geometry.perspective_v.abs() > 0.5
        || geometry.perspective_h.abs() > 0.5
        || geometry.perspective_aspect.abs() > 0.5
    {
        parts.push(tr("Perspective").to_owned());
    }
    if has_optics_warp {
        parts.push(tr("Lens distortion").to_owned());
    }
    if parts.is_empty() {
        return None;
    }
    let joined = parts.join(" + ");
    if heavy_warning {
        Some(tr_format!("{0} (heavy warp — review recommended)", joined))
    } else {
        Some(joined)
    }
}

/// Plans non-destructive `SpotPatch` insertions for one photo, protecting all user spots,
/// mapping sensor defects through active transforms, avoiding overlaps, selecting clean
/// border-safe donor patches, and honoring `MAX_SPOTS`.
pub(super) fn build_photo_spot_plan(
    map_id: &str,
    defects: &[SensorDefect],
    recipe: &EditRecipe,
    mapper: &SensorMapper<'_>,
    options: ApplyOptions,
    preview: Option<&SensorPreviewImage>,
) -> PhotoSpotPlan {
    let user_spots: Vec<&SpotPatch> = recipe
        .spots
        .iter()
        .filter(|s| !is_sensor_dust_spot(s))
        .collect();
    let existing_auto_spots: Vec<&SpotPatch> = recipe
        .spots
        .iter()
        .filter(|s| is_sensor_dust_spot(s))
        .collect();

    let protected_user_spots = user_spots.len();
    let replaced_auto_spots = if options.replace_previous_auto_spots {
        existing_auto_spots.len()
    } else {
        0
    };
    let kept_spots_count = if options.replace_previous_auto_spots {
        protected_user_spots
    } else {
        recipe.spots.len()
    };
    let remaining_capacity = MAX_SPOTS.saturating_sub(kept_spots_count);

    // Map all enabled defects first so donor-patch selection avoids every active defect.
    struct CandidateMapped<'a> {
        defect: &'a SensorDefect,
        out_uv: [f32; 2],
        out_radius: f32,
    }

    let mut mapped = Vec::new();
    let mut skipped_overlap_user = 0usize;
    let mut skipped_outside_crop = 0usize;
    let mut skipped_unsafe_transform = 0usize;
    let mut heavy_transform_warning = mapper.heavy_perspective;

    let mut ordered_defects: Vec<&SensorDefect> = defects.iter().filter(|d| d.enabled).collect();
    ordered_defects.sort_by(|a, b| {
        b.confidence
            .total_cmp(&a.confidence)
            .then_with(|| a.id.cmp(&b.id))
    });

    for defect in ordered_defects {
        match mapper.map_sensor_to_output(defect.sensor_uv, defect.radius) {
            MappedSpot::OutsideCrop => {
                skipped_outside_crop += 1;
            }
            MappedSpot::UnsafeTransform => {
                skipped_unsafe_transform += 1;
                heavy_transform_warning = true;
            }
            MappedSpot::Placed {
                out_uv,
                out_radius,
                heavy_warp,
            } => {
                if heavy_warp {
                    heavy_transform_warning = true;
                    if !options.allow_heavy_transforms {
                        skipped_unsafe_transform += 1;
                        continue;
                    }
                }
                // Protect existing manual/retouch user spots from overlapping auto patches.
                let overlaps_user = user_spots.iter().any(|u| {
                    aspect_dist(out_uv, u.target, mapper.aspect) <= (out_radius + u.radius) * 0.85
                });
                if overlaps_user {
                    skipped_overlap_user += 1;
                    continue;
                }
                // When keeping previous sensor-dust spots, avoid stacking duplicates on top.
                if !options.replace_previous_auto_spots
                    && existing_auto_spots.iter().any(|a| {
                        aspect_dist(out_uv, a.target, mapper.aspect)
                            <= (out_radius + a.radius) * 0.75
                    })
                {
                    continue;
                }
                mapped.push(CandidateMapped {
                    defect,
                    out_uv,
                    out_radius,
                });
            }
        }
    }

    // Collect all hazard centers in output space so donor patches never sample another defect
    // or an existing user spot.
    let mut hazards: Vec<([f32; 2], f32)> = Vec::with_capacity(user_spots.len() + mapped.len());
    for u in &user_spots {
        hazards.push((u.target, u.radius));
    }
    for m in &mapped {
        hazards.push((m.out_uv, m.out_radius));
    }

    let map_tag = sanitize_spot_tag(map_id);
    let mut added_spots = Vec::with_capacity(mapped.len().min(remaining_capacity));
    let mut skipped_capacity = 0usize;

    for m in &mapped {
        if added_spots.len() >= remaining_capacity {
            skipped_capacity += 1;
            continue;
        }
        let Some(source) =
            pick_clean_donor_source(m.out_uv, m.out_radius, mapper, &hazards, preview)
        else {
            skipped_unsafe_transform += 1;
            continue;
        };
        let spot_id = format!(
            "{SENSOR_DUST_SPOT_PREFIX}{map_tag}_{}_{}",
            m.defect.kind.short_tag(),
            sanitize_spot_tag(&m.defect.id)
        );
        added_spots.push(SpotPatch {
            id: spot_id,
            target: m.out_uv,
            source,
            radius: m.out_radius,
            feather: m.defect.feather.clamp(0.05, 1.0),
            opacity: m.defect.opacity.clamp(0.0, 1.0),
            is_heal: true,
        });
    }

    PhotoSpotPlan {
        added_spots,
        protected_user_spots,
        replaced_auto_spots,
        skipped_overlap_user,
        skipped_outside_crop,
        skipped_capacity,
        skipped_unsafe_transform,
        has_transforms: mapper.has_any_transform(),
        heavy_transform_warning,
    }
}

/// Applies a planned set of sensor-dust heal spots to `recipe`, strictly preserving every
/// existing non-`sensor_dust_` user spot.
pub(super) fn apply_spot_plan_to_recipe(
    recipe: &mut EditRecipe,
    plan: &PhotoSpotPlan,
    replace_previous_auto_spots: bool,
) -> bool {
    let before = recipe.spots.clone();
    if replace_previous_auto_spots {
        recipe.spots.retain(|s| !is_sensor_dust_spot(s));
    }
    let remaining = MAX_SPOTS.saturating_sub(recipe.spots.len());
    for spot in plan.added_spots.iter().take(remaining) {
        recipe.spots.push(spot.clone());
    }
    recipe.spots != before
}

/// Picks a clean, border-safe, hazard-free donor patch center in output UV space.
/// When `preview` is available, prefers the candidate whose surrounding tone matches the
/// target ring and has minimal texture variance.
pub(super) fn pick_clean_donor_source(
    target: [f32; 2],
    radius: f32,
    mapper: &SensorMapper<'_>,
    hazards: &[([f32; 2], f32)],
    preview: Option<&SensorPreviewImage>,
) -> Option<[f32; 2]> {
    let target_ring_rgb = preview.and_then(|img| {
        let s_uv = mapper.output_to_sensor(target)?;
        Some(sample_ring_stats(img, s_uv, radius))
    });

    let mut best: Option<([f32; 2], f32)> = None;
    for dist_mult in [2.6f32, 3.4, 4.4] {
        let dist = (radius * dist_mult).max(0.014);
        for step in 0..12 {
            let angle = (step as f32) * (std::f32::consts::TAU / 12.0);
            let cand = [
                target[0] + angle.cos() * dist / mapper.aspect,
                target[1] + angle.sin() * dist,
            ];
            if !mapper.is_clean_output_source(cand, radius) {
                continue;
            }
            let hits_hazard = hazards.iter().any(|&(h_uv, h_r)| {
                let d = aspect_dist(cand, h_uv, mapper.aspect);
                d < radius + h_r + 0.004
            });
            if hits_hazard {
                continue;
            }

            let mut score = dist_mult * 0.05;
            if let (Some(img), Some((tgt_mean, _))) = (preview, target_ring_rgb)
                && let Some(src_sensor) = mapper.output_to_sensor(cand)
            {
                let (src_mean, src_var) = sample_patch_stats(img, src_sensor, radius);
                let color_diff = (src_mean[0] - tgt_mean[0]).abs()
                    + (src_mean[1] - tgt_mean[1]).abs()
                    + (src_mean[2] - tgt_mean[2]).abs();
                score += color_diff * 2.5 + src_var.sqrt() * 3.0;
            }
            if best.is_none_or(|(_, best_score)| score < best_score) {
                best = Some((cand, score));
            }
        }
        if best.is_some() && preview.is_none() {
            break;
        }
    }
    best.map(|(uv, _)| uv)
}

/// Renders a zoomed Before and After (illumination-matched Heal) preview crop centered on
/// `defect` in sensor coordinates. When `visualize_spots` is `true`, boosts high-pass local
/// contrast in the Before crop just like Develop's Visualize Spots overlay.
pub(super) fn render_defect_before_after_crops(
    preview: &SensorPreviewImage,
    defect: &SensorDefect,
    all_defects: &[SensorDefect],
    crop_size: u32,
    visualize_spots: bool,
) -> (egui::ColorImage, egui::ColorImage) {
    let dim = crop_size.clamp(32, 256) as usize;
    let pw = preview.width.max(1) as f32;
    let ph = preview.height.max(1) as f32;
    let aspect = pw / ph;

    // Frame roughly 4.5x the defect radius on each side so surrounding context is clear.
    let half_h = (defect.radius * 4.5).clamp(0.035, 0.18);
    let half_w = half_h / aspect;
    let [tu, tv] = defect.sensor_uv;

    let identity_mapper = SensorMapper::new(
        preview.width,
        preview.height,
        &GeometrySettings::default(),
        None,
    );
    let hazards: Vec<([f32; 2], f32)> = all_defects
        .iter()
        .filter(|d| d.enabled)
        .map(|d| (d.sensor_uv, d.radius))
        .collect();
    let source = pick_clean_donor_source(
        defect.sensor_uv,
        defect.radius,
        &identity_mapper,
        &hazards,
        Some(preview),
    )
    .unwrap_or([
        (tu + defect.radius * 2.7 / aspect).clamp(0.02, 0.98),
        tv.clamp(0.02, 0.98),
    ]);

    // Precompute target & source ring color averages matching `optics_denoise.wgsl`.
    let ring_off = defect.radius * 1.15;
    let ring_offsets = [
        [ring_off / aspect, 0.0],
        [-ring_off / aspect, 0.0],
        [0.0, ring_off],
        [0.0, -ring_off],
    ];
    let mut tgt_ring = [0.0f32; 3];
    let mut src_ring = [0.0f32; 3];
    for off in ring_offsets {
        let tc = sample_rgb_bilinear(preview, tu + off[0], tv + off[1]);
        let sc = sample_rgb_bilinear(preview, source[0] + off[0], source[1] + off[1]);
        for c in 0..3 {
            tgt_ring[c] += tc[c] * 0.25;
            src_ring[c] += sc[c] * 0.25;
        }
    }
    let ratio = [
        ((tgt_ring[0] + 0.01) / (src_ring[0] + 0.01)).clamp(0.35, 2.8),
        ((tgt_ring[1] + 0.01) / (src_ring[1] + 0.01)).clamp(0.35, 2.8),
        ((tgt_ring[2] + 0.01) / (src_ring[2] + 0.01)).clamp(0.35, 2.8),
    ];

    let mut before_rgb = vec![[0.0f32; 3]; dim * dim];
    let mut after_rgba = Vec::with_capacity(dim * dim * 4);

    let radius = defect.radius.max(1e-4);
    let inner = radius * (1.0 - defect.feather.clamp(0.05, 1.0));
    let opacity = defect.opacity.clamp(0.0, 1.0);

    for py in 0..dim {
        let fy = (py as f32 + 0.5) / dim as f32;
        let v = tv + (fy * 2.0 - 1.0) * half_h;
        for px in 0..dim {
            let fx = (px as f32 + 0.5) / dim as f32;
            let u = tu + (fx * 2.0 - 1.0) * half_w;
            let base = sample_rgb_bilinear(preview, u, v);
            before_rgb[py * dim + px] = base;

            let d = aspect_dist([u, v], [tu, tv], aspect);
            let healed = if d < radius {
                let w = (1.0 - smoothstep(inner, radius, d)) * opacity;
                let src_col = sample_rgb_bilinear(preview, u - tu + source[0], v - tv + source[1]);
                [
                    mix(base[0], (src_col[0] * ratio[0]).clamp(0.0, 1.0), w),
                    mix(base[1], (src_col[1] * ratio[1]).clamp(0.0, 1.0), w),
                    mix(base[2], (src_col[2] * ratio[2]).clamp(0.0, 1.0), w),
                ]
            } else {
                base
            };
            after_rgba.push((healed[0] * 255.0).round().clamp(0.0, 255.0) as u8);
            after_rgba.push((healed[1] * 255.0).round().clamp(0.0, 255.0) as u8);
            after_rgba.push((healed[2] * 255.0).round().clamp(0.0, 255.0) as u8);
            after_rgba.push(255);
        }
    }

    let mut before_rgba = Vec::with_capacity(dim * dim * 4);
    if visualize_spots {
        // High-pass spot visualization (highlights dust blobs and pinpoint impulses cleanly).
        let luma: Vec<f32> = before_rgb
            .iter()
            .map(|c| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2])
            .collect();
        for py in 0..dim {
            for px in 0..dim {
                let c = luma[py * dim + px];
                let mut sum = 0.0f32;
                let mut cnt = 0.0f32;
                let y0 = py.saturating_sub(4);
                let y1 = (py + 4).min(dim - 1);
                let x0 = px.saturating_sub(4);
                let x1 = (px + 4).min(dim - 1);
                for sy in (y0..=y1).step_by(2) {
                    for sx in (x0..=x1).step_by(2) {
                        sum += luma[sy * dim + sx];
                        cnt += 1.0;
                    }
                }
                let local_avg = sum / cnt.max(1.0);
                let diff = (c - local_avg).abs() * 14.0;
                let v = (diff.clamp(0.0, 1.0) * 255.0).round() as u8;
                before_rgba.extend_from_slice(&[v, v, v, 255]);
            }
        }
    } else {
        for rgb in &before_rgb {
            before_rgba.push((rgb[0] * 255.0).round().clamp(0.0, 255.0) as u8);
            before_rgba.push((rgb[1] * 255.0).round().clamp(0.0, 255.0) as u8);
            before_rgba.push((rgb[2] * 255.0).round().clamp(0.0, 255.0) as u8);
            before_rgba.push(255);
        }
    }

    (
        egui::ColorImage::from_rgba_unmultiplied([dim, dim], &before_rgba),
        egui::ColorImage::from_rgba_unmultiplied([dim, dim], &after_rgba),
    )
}

fn sample_ring_stats(img: &SensorPreviewImage, uv: [f32; 2], radius: f32) -> ([f32; 3], f32) {
    let aspect = (img.width.max(1) as f32) / (img.height.max(1) as f32);
    let r = (radius * 1.4).max(0.01);
    let mut sum = [0.0f32; 3];
    let mut luma_sum = 0.0f32;
    let mut luma_sq = 0.0f32;
    const N: usize = 8;
    for k in 0..N {
        let a = (k as f32) * (std::f32::consts::TAU / N as f32);
        let c = sample_rgb_bilinear(img, uv[0] + a.cos() * r / aspect, uv[1] + a.sin() * r);
        for ch in 0..3 {
            sum[ch] += c[ch];
        }
        let y = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        luma_sum += y;
        luma_sq += y * y;
    }
    let inv = 1.0 / N as f32;
    let mean_y = luma_sum * inv;
    let var_y = (luma_sq * inv - mean_y * mean_y).max(0.0);
    ([sum[0] * inv, sum[1] * inv, sum[2] * inv], var_y)
}

fn sample_patch_stats(img: &SensorPreviewImage, uv: [f32; 2], radius: f32) -> ([f32; 3], f32) {
    let aspect = (img.width.max(1) as f32) / (img.height.max(1) as f32);
    let r = radius.max(0.006);
    let offsets = [
        [0.0, 0.0],
        [r * 0.7 / aspect, 0.0],
        [-r * 0.7 / aspect, 0.0],
        [0.0, r * 0.7],
        [0.0, -r * 0.7],
    ];
    let mut sum = [0.0f32; 3];
    let mut luma_sum = 0.0f32;
    let mut luma_sq = 0.0f32;
    for [du, dv] in offsets {
        let c = sample_rgb_bilinear(img, uv[0] + du, uv[1] + dv);
        for ch in 0..3 {
            sum[ch] += c[ch];
        }
        let y = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        luma_sum += y;
        luma_sq += y * y;
    }
    let inv = 1.0 / offsets.len() as f32;
    let mean_y = luma_sum * inv;
    let var_y = (luma_sq * inv - mean_y * mean_y).max(0.0);
    ([sum[0] * inv, sum[1] * inv, sum[2] * inv], var_y)
}

fn sample_rgb_bilinear(img: &SensorPreviewImage, u: f32, v: f32) -> [f32; 3] {
    let w = img.width as usize;
    let h = img.height as usize;
    if w == 0 || h == 0 || img.rgb8.len() < w * h * 3 {
        return [0.0; 3];
    }
    let fx = (u.clamp(0.0, 1.0) * (w as f32) - 0.5).clamp(0.0, (w - 1) as f32);
    let fy = (v.clamp(0.0, 1.0) * (h as f32) - 0.5).clamp(0.0, (h - 1) as f32);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let wx = fx - x0 as f32;
    let wy = fy - y0 as f32;

    let px = |x: usize, y: usize| -> [f32; 3] {
        let b = (y * w + x) * 3;
        [
            f32::from(img.rgb8[b]) / 255.0,
            f32::from(img.rgb8[b + 1]) / 255.0,
            f32::from(img.rgb8[b + 2]) / 255.0,
        ]
    };
    let c00 = px(x0, y0);
    let c10 = px(x1, y0);
    let c01 = px(x0, y1);
    let c11 = px(x1, y1);
    let mut out = [0.0f32; 3];
    for ch in 0..3 {
        let top = c00[ch] + (c10[ch] - c00[ch]) * wx;
        let bot = c01[ch] + (c11[ch] - c01[ch]) * wx;
        out[ch] = top + (bot - top) * wy;
    }
    out
}

/// Matches `apply_manual_distortion` in `shaders/optics_denoise.wgsl`.
fn apply_manual_distortion(uv: [f32; 2], width: f32, height: f32, abcd: [f32; 4]) -> [f32; 2] {
    let min_dim = width.min(height).max(1.0);
    let sx = width / min_dim;
    let sy = height / min_dim;
    let cx = (uv[0] - 0.5) * 2.0 * sx;
    let cy = (uv[1] - 0.5) * 2.0 * sy;
    let r = cx.hypot(cy);
    let r2 = r * r;
    let dist_scale = abcd[0] * r2 * r + abcd[1] * r2 + abcd[2] * r + abcd[3];
    [
        0.5 + (cx * dist_scale) / (2.0 * sx),
        0.5 + (cy * dist_scale) / (2.0 * sy),
    ]
}

pub(super) fn aspect_dist(a: [f32; 2], b: [f32; 2], aspect: f32) -> f32 {
    ((a[0] - b[0]) * aspect).hypot(a[1] - b[1])
}

fn in_unit_box(uv: [f32; 2], pad: f32) -> bool {
    uv[0].is_finite()
        && uv[1].is_finite()
        && uv[0] >= -pad
        && uv[0] <= 1.0 + pad
        && uv[1] >= -pad
        && uv[1] <= 1.0 + pad
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = (edge1 - edge0).max(1e-6);
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn project_3x3(m: [[f32; 3]; 3], uv: [f32; 2]) -> Option<[f32; 2]> {
    let hx = m[0][0] * uv[0] + m[0][1] * uv[1] + m[0][2];
    let hy = m[1][0] * uv[0] + m[1][1] * uv[1] + m[1][2];
    let hz = m[2][0] * uv[0] + m[2][1] * uv[1] + m[2][2];
    if !hz.is_finite() || hz.abs() < 1e-6 {
        return None;
    }
    let out = [hx / hz, hy / hz];
    (out[0].is_finite() && out[1].is_finite()).then_some(out)
}

fn invert_3x3(m: [[f32; 3]; 3]) -> Option<[[f32; 3]; 3]> {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if !det.is_finite() || det.abs() < 1e-8 {
        return None;
    }
    let inv_det = 1.0 / det;
    let c10 = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]);
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]);
    let c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    let c21 = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]);
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    Some([
        [c00 * inv_det, c10 * inv_det, c20 * inv_det],
        [c01 * inv_det, c11 * inv_det, c21 * inv_det],
        [c02 * inv_det, c12 * inv_det, c22 * inv_det],
    ])
}
