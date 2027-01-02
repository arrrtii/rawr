use crate::uniforms::{MaskAdjustGpu, SubMaskGpu};
use crate::{MAX_LOCAL_MASKS, MAX_RASTER_MASK_LAYERS, RASTER_MASK_DIM};
use bytemuck::Zeroable;
use rawr_core::{BrushDab, LocalMask, SubMask};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct UploadedRasterLayerKey {
    pub(crate) layer_id: String,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) alpha_ptr: usize,
    pub(crate) alpha_len: usize,
    pub(crate) alpha_hash: u64,
    pub(crate) matte: Option<std::sync::Arc<[u8]>>,
}

pub(crate) struct RasterLayerUpload<'a> {
    pub(crate) layer_id: &'a str,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) alpha_r8: &'a [u8],
    pub(crate) matte: Option<&'a std::sync::Arc<[u8]>>,
}

/// Fast full-slice 64-bit FxHash over all bytes of a raster alpha mask so any localized
/// in-place pixel edit invalidates the GPU layer upload cache.
pub(crate) fn fast_alpha_fingerprint(bytes: &[u8]) -> u64 {
    const FX_K: u64 = 0x517c_c1b7_2722_0a95;
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ (bytes.len() as u64);
    let (chunks, rem) = bytes.as_chunks::<8>();
    for &chunk in chunks {
        let word = u64::from_le_bytes(chunk);
        h = (h.rotate_left(5) ^ word).wrapping_mul(FX_K);
    }
    if !rem.is_empty() {
        let mut tail = [0u8; 8];
        tail[..rem.len()].copy_from_slice(rem);
        let word = u64::from_le_bytes(tail);
        h = (h.rotate_left(5) ^ word).wrapping_mul(FX_K);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h
}

pub(crate) type PackedMasks<'a> = (
    u32,
    u32,
    [MaskAdjustGpu; MAX_LOCAL_MASKS],
    Vec<SubMaskGpu>,
    Vec<RasterLayerUpload<'a>>,
);

pub(crate) fn resample_alpha_r8_to_dims(
    width: u32,
    height: u32,
    alpha_r8: &[u8],
    dst_w: u32,
    dst_h: u32,
) -> std::borrow::Cow<'_, [u8]> {
    let dw = dst_w.max(1) as usize;
    let dh = dst_h.max(1) as usize;
    if width == dst_w && height == dst_h && alpha_r8.len() == dw * dh {
        return std::borrow::Cow::Borrowed(alpha_r8);
    }
    let w = width as usize;
    let h = height as usize;
    let mut out = vec![0u8; dw * dh];
    if w == 0 || h == 0 || alpha_r8.len() < w * h {
        return std::borrow::Cow::Owned(out);
    }

    let inv_dw = 1.0 / (dw as f32);
    let inv_dh = 1.0 / (dh as f32);
    let x_taps: Vec<(usize, usize, f32)> = (0..dw)
        .map(|dx| {
            let sx = ((dx as f32 + 0.5) * inv_dw * (w as f32) - 0.5).clamp(0.0, (w - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(w - 1);
            let fx = sx - x0 as f32;
            (x0, x1, fx)
        })
        .collect();
    for dy in 0..dh {
        let sy = ((dy as f32 + 0.5) * inv_dh * (h as f32) - 0.5).clamp(0.0, (h - 1) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(h - 1);
        let fy = sy - y0 as f32;
        let row0 = &alpha_r8[y0 * w..(y0 + 1) * w];
        let row1 = &alpha_r8[y1 * w..(y1 + 1) * w];
        let dst_row = &mut out[dy * dw..(dy + 1) * dw];
        for (dst_px, &(x0, x1, fx)) in dst_row.iter_mut().zip(&x_taps) {
            let v00 = f32::from(row0[x0]);
            let v10 = f32::from(row0[x1]);
            let v01 = f32::from(row1[x0]);
            let v11 = f32::from(row1[x1]);
            let top = v00 + (v10 - v00) * fx;
            let bot = v01 + (v11 - v01) * fx;
            *dst_px = (top + (bot - top) * fy).round().clamp(0.0, 255.0) as u8;
        }
    }
    std::borrow::Cow::Owned(out)
}

pub(crate) fn resample_alpha_r8_to_mask_dim(
    width: u32,
    height: u32,
    alpha_r8: &[u8],
) -> std::borrow::Cow<'_, [u8]> {
    resample_alpha_r8_to_dims(width, height, alpha_r8, RASTER_MASK_DIM, RASTER_MASK_DIM)
}

/// Pack consecutive dabs as a shallow, ordered tree. Each branch starts with its
/// UV bounds and the number of records to skip on a miss. The shader can walk
/// the flat buffer without a stack or a new binding. Never mix brush components:
/// the operation, Auto Mask and inversion must be identical throughout a branch.
fn pack_brush(
    dst: &mut Vec<SubMaskGpu>,
    dabs: &[BrushDab],
    header: [u32; 4],
    aspect: f32,
) -> [f32; 4] {
    let mut bounds = [
        f32::INFINITY,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
    ];
    let mut include = |[x0, y0, x1, y1]: [f32; 4]| {
        bounds[0] = bounds[0].min(x0);
        bounds[1] = bounds[1].min(y0);
        bounds[2] = bounds[2].max(x1);
        bounds[3] = bounds[3].max(y1);
    };
    let start = dst.len();
    let grouped = dabs.len() >= 4;
    if grouped {
        dst.push(SubMaskGpu::zeroed());
    }
    if dabs.len() > 12 {
        for part in dabs.chunks(dabs.len().div_ceil(4)) {
            include(pack_brush(dst, part, header, aspect));
        }
    } else {
        for dab in dabs {
            let [x, y] = dab.pos;
            // Match eval_submask's minimum radius and image-height units.
            // Expand outwards slightly for rounding at a brush boundary.
            let ry = dab.radius.max(1e-4);
            let rx = ry / aspect + 1e-6;
            let ry = ry + 1e-6;
            include([x - rx, y - ry, x + rx, y + ry]);
            dst.push(SubMaskGpu {
                header,
                p0: [x, y, dab.radius, dab.feather],
                p1: [dab.flow, 0.0, 0.0, 0.0],
            });
        }
    }
    if grouped {
        dst[start] = SubMaskGpu {
            header: [6, header[1], (dst.len() - start - 1) as u32, header[3]],
            p0: bounds,
            p1: [0.; 4],
        };
    }
    bounds
}

pub(crate) fn pack_masks(masks: &[LocalMask], aspect: f32) -> PackedMasks<'_> {
    let mask_count = masks.len().min(MAX_LOCAL_MASKS);
    let mut adjs = [MaskAdjustGpu::zeroed(); MAX_LOCAL_MASKS];
    let mut sub_masks = Vec::new();
    let mut raster_layers: Vec<RasterLayerUpload<'_>> = Vec::new();

    for (m_idx, mask) in masks.iter().take(mask_count).enumerate() {
        let sub_offset = sub_masks.len() as u32;
        let mut valid = true;

        for (sub_idx, sm) in mask.sub_masks.iter().enumerate() {
            let inv_flag = if mask.is_submask_inverted(sub_idx) {
                2u32
            } else {
                0u32
            };
            match sm {
                SubMask::Linked { mask_id, op } => {
                    // Fail closed on missing/cyclic references. In particular,
                    // inverting a missing reference must never select everything.
                    if let Some(source) = rawr_core::mask_index(masks, mask_id)
                        && source < m_idx
                        && adjs[source].header[0] != 0
                    {
                        sub_masks.push(SubMaskGpu {
                            header: [7, op.as_u32(), source as u32, inv_flag],
                            p0: [0.; 4],
                            p1: [0.; 4],
                        });
                    } else {
                        valid = false;
                    }
                }
                SubMask::LinearGradient { start, end, op } => {
                    sub_masks.push(SubMaskGpu {
                        header: [0, op.as_u32(), m_idx as u32, inv_flag],
                        p0: [start[0], start[1], end[0], end[1]],
                        p1: [0.0; 4],
                    });
                }
                SubMask::RadialGradient {
                    center,
                    radius,
                    angle_rad,
                    feather,
                    invert_inner,
                    op,
                } => {
                    sub_masks.push(SubMaskGpu {
                        header: [
                            1,
                            op.as_u32(),
                            m_idx as u32,
                            u32::from(*invert_inner) | inv_flag,
                        ],
                        p0: [center[0], center[1], radius[0], radius[1]],
                        p1: [*angle_rad, *feather, 0.0, 0.0],
                    });
                }
                SubMask::Brush {
                    dabs,
                    auto_mask,
                    op,
                } => {
                    let flags = u32::from(*auto_mask) | inv_flag;
                    pack_brush(
                        &mut sub_masks,
                        dabs,
                        [2, op.as_u32(), m_idx as u32, flags],
                        aspect,
                    );
                }
                SubMask::LuminanceRange {
                    min_luma,
                    max_luma,
                    feather,
                    op,
                } => {
                    sub_masks.push(SubMaskGpu {
                        header: [3, op.as_u32(), m_idx as u32, inv_flag],
                        p0: [*min_luma, *max_luma, *feather, 0.0],
                        p1: [0.0; 4],
                    });
                }
                SubMask::ColorRange {
                    target_lab,
                    tolerance,
                    feather,
                    op,
                } => {
                    sub_masks.push(SubMaskGpu {
                        header: [4, op.as_u32(), m_idx as u32, inv_flag],
                        p0: [target_lab[0], target_lab[1], target_lab[2], *tolerance],
                        p1: [*feather, 0.0, 0.0, 0.0],
                    });
                }
                SubMask::Raster {
                    width,
                    height,
                    alpha_r8,
                    op,
                    ..
                } => {
                    if raster_layers.len() < MAX_RASTER_MASK_LAYERS as usize
                        && *width > 0
                        && *height > 0
                        && alpha_r8.len() >= (*width as usize) * (*height as usize)
                    {
                        let layer_idx = raster_layers.len() as u32;
                        let expand = mask.raster_expand.clamp(-1.0, 1.0);
                        let feather = mask.raster_feather.clamp(0.0, 1.0);
                        let edges = sm.subject_edges();
                        let matte = edges.and_then(|e| e.matte.as_ref());
                        let (w, h) = matte.map_or((*width, *height), |m| m.dimensions());
                        raster_layers.push(RasterLayerUpload {
                            layer_id: mask.id.as_str(),
                            width: w,
                            height: h,
                            alpha_r8: matte.map_or(alpha_r8.as_slice(), |m| m.pixels().as_ref()),
                            matte: matte.map(|m| m.pixels()),
                        });
                        let depth = sm.depth_selection();
                        let flags = (layer_idx << 8) | inv_flag | (u32::from(depth.is_some()) << 2);
                        // Rectangular mattes retain their native texel grid. Other layers
                        // keep their original 1024-square grid even in a mixed array.
                        let (tw, th) =
                            matte.map_or((RASTER_MASK_DIM, RASTER_MASK_DIM), |m| m.dimensions());
                        let mut record = SubMaskGpu {
                            header: [5, op.as_u32(), tw | (th << 16), flags],
                            p0: [0.0, 0.0, expand, feather],
                            p1: depth
                                .map_or([0.; 4], |d| [d.point[0], d.point[1], d.range, d.falloff]),
                        };
                        if let Some(edges) = edges {
                            let s = &edges.settings;
                            let background = matches!(sm.ai_source(), Some(rawr_core::AiMaskSource::Target {target_id}) if target_id == "background");
                            record.header[3] |= 8 | (u32::from(background) << 5);
                            record.p0[0] = s.recovery.clamp(0., 1.);
                            record.p0[1] = s.radius.clamp(0.001, 0.08);
                            record.p1 = [
                                s.contrast.clamp(0., 1.),
                                s.shift.clamp(-1., 1.),
                                s.decontaminate.clamp(0., 1.),
                                f32::from(matte.is_some()),
                            ];
                            // Refinement dabs are hints consumed only by the next raster.
                            pack_brush(
                                &mut sub_masks,
                                &s.strokes,
                                [2, 0, m_idx as u32, 16],
                                aspect,
                            );
                        }
                        sub_masks.push(record);
                    }
                }
            }
        }

        let sub_count = (sub_masks.len() as u32) - sub_offset;
        let a = &mask.adjustments;
        let swatch = |rgb: [u8; 3], value: u8| {
            let [r, g, b] = rgb.map(|c| f32::from(c) / 255.0);
            [r, g, b, f32::from(value.min(100)) / 100.0]
        };
        let (replace_target, replace_source) = a
            .replacement
            .filter(|c| c.source != c.target)
            .map(|c| (swatch(c.target, c.amount), swatch(c.source, c.range)))
            .unwrap_or_default();
        adjs[m_idx] = MaskAdjustGpu {
            replace_target,
            replace_source,
            header: [
                u32::from(mask.enabled && valid && sub_count > 0),
                u32::from(mask.inverted),
                sub_offset,
                sub_count,
            ],
            adj0: [mask.opacity, a.exposure, a.contrast, a.highlights],
            adj1: [a.shadows, a.temperature, a.tint, a.saturation],
            adj2: [a.clarity, a.sharpness, a.texture, a.skin_smooth],
            adj3: [a.sharpen, a.denoise, a.curve_midtone, a.hue_shift],
            adj4: [a.whites, a.blacks, a.dehaze, f32::from(a.protect_grading)],
        };
    }

    let submask_count = sub_masks.len() as u32;
    if sub_masks.is_empty() {
        sub_masks.push(SubMaskGpu::zeroed());
    }
    (
        mask_count as u32,
        submask_count,
        adjs,
        sub_masks,
        raster_layers,
    )
}
