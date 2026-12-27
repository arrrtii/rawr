use crate::uniforms::{MaskAdjustGpu, SubMaskGpu};
use crate::{MAX_LOCAL_MASKS, MAX_RASTER_MASK_LAYERS, RASTER_MASK_DIM};
use bytemuck::Zeroable;
use rawr_core::{LocalMask, SubMask};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct UploadedRasterLayerKey {
    pub(crate) layer_id: String,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) alpha_ptr: usize,
    pub(crate) alpha_len: usize,
    pub(crate) alpha_hash: u64,
}

pub(crate) struct RasterLayerUpload<'a> {
    pub(crate) layer_id: &'a str,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) alpha_r8: &'a [u8],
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

pub(crate) fn resample_alpha_r8_to_mask_dim(
    width: u32,
    height: u32,
    alpha_r8: &[u8],
) -> std::borrow::Cow<'_, [u8]> {
    let dst_dim = RASTER_MASK_DIM as usize;
    if width == RASTER_MASK_DIM && height == RASTER_MASK_DIM && alpha_r8.len() == dst_dim * dst_dim
    {
        return std::borrow::Cow::Borrowed(alpha_r8);
    }
    let w = width as usize;
    let h = height as usize;
    let mut out = vec![0u8; dst_dim * dst_dim];
    if w == 0 || h == 0 || alpha_r8.len() < w * h {
        return std::borrow::Cow::Owned(out);
    }

    let inv_dst = 1.0 / (dst_dim as f32);
    let x_taps: Vec<(usize, usize, f32)> = (0..dst_dim)
        .map(|dx| {
            let sx = ((dx as f32 + 0.5) * inv_dst * (w as f32) - 0.5).clamp(0.0, (w - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(w - 1);
            let fx = sx - x0 as f32;
            (x0, x1, fx)
        })
        .collect();
    for dy in 0..dst_dim {
        let sy = ((dy as f32 + 0.5) * inv_dst * (h as f32) - 0.5).clamp(0.0, (h - 1) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(h - 1);
        let fy = sy - y0 as f32;
        let row0 = &alpha_r8[y0 * w..(y0 + 1) * w];
        let row1 = &alpha_r8[y1 * w..(y1 + 1) * w];
        let dst_row = &mut out[dy * dst_dim..(dy + 1) * dst_dim];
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

pub(crate) fn pack_masks(masks: &[LocalMask]) -> PackedMasks<'_> {
    let mask_count = masks.len().min(MAX_LOCAL_MASKS);
    let mut adjs = [MaskAdjustGpu::zeroed(); MAX_LOCAL_MASKS];
    let mut sub_masks = Vec::new();
    let mut raster_layers: Vec<RasterLayerUpload<'_>> = Vec::new();

    for (m_idx, mask) in masks.iter().take(mask_count).enumerate() {
        let sub_offset = sub_masks.len() as u32;

        for (sub_idx, sm) in mask.sub_masks.iter().enumerate() {
            let inv_flag = if mask.is_submask_inverted(sub_idx) {
                2u32
            } else {
                0u32
            };
            match sm {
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
                    for dab in dabs {
                        sub_masks.push(SubMaskGpu {
                            header: [2, op.as_u32(), m_idx as u32, flags],
                            p0: [dab.pos[0], dab.pos[1], dab.radius, dab.feather],
                            p1: [dab.flow, 0.0, 0.0, 0.0],
                        });
                    }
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
                        raster_layers.push(RasterLayerUpload {
                            layer_id: mask.id.as_str(),
                            width: *width,
                            height: *height,
                            alpha_r8: alpha_r8.as_slice(),
                        });
                        sub_masks.push(SubMaskGpu {
                            header: [5, op.as_u32(), m_idx as u32, (layer_idx << 8) | inv_flag],
                            p0: [0.0, 0.0, expand, feather],
                            p1: [0.0; 4],
                        });
                    }
                }
            }
        }

        let sub_count = (sub_masks.len() as u32) - sub_offset;
        let a = &mask.adjustments;
        adjs[m_idx] = MaskAdjustGpu {
            header: [
                u32::from(mask.enabled),
                u32::from(mask.inverted),
                sub_offset,
                sub_count,
            ],
            adj0: [mask.opacity, a.exposure, a.contrast, a.highlights],
            adj1: [a.shadows, a.temperature, a.tint, a.saturation],
            adj2: [a.clarity, a.sharpness, a.texture, a.skin_smooth],
            adj3: [a.sharpen, a.denoise, a.curve_midtone, a.hue_shift],
            adj4: [a.whites, a.blacks, a.dehaze, 0.0],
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
