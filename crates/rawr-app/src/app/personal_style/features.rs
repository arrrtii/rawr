//! Pre-edit image condition feature extraction for Personal Editing Intelligence.
//!
//! Computes a deterministic 14-dimensional photography condition vector directly from a
//! decoded pre-Develop image (`DecodedImage`) plus optional EXIF ISO metadata. All work
//! runs purely on CPU with bounded strided sampling and cooperative cancellation.

use crate::i18n::tr;
use rawr_color::{REC2020_TO_SRGB, linear_to_srgb};
use rawr_decode::{DecodedImage, DecodedPixels};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};

pub(super) const FEATURE_DIM: usize = 14;

pub(super) const IDX_LUMA_P10: usize = 0;
pub(super) const IDX_LUMA_P50: usize = 1;
pub(super) const IDX_LUMA_P90: usize = 2;
pub(super) const IDX_DYNAMIC_RANGE: usize = 3;
pub(super) const IDX_SHADOW_CLIP: usize = 4;
pub(super) const IDX_HIGHLIGHT_CLIP: usize = 5;
pub(super) const IDX_WB_WARMTH: usize = 6;
pub(super) const IDX_WB_TINT: usize = 7;
pub(super) const IDX_MEAN_SAT: usize = 8;
pub(super) const IDX_SAT_P90: usize = 9;
pub(super) const IDX_SKIN_FRACTION: usize = 10;
pub(super) const IDX_SKY_FRACTION: usize = 11;
pub(super) const IDX_LOCAL_CONTRAST: usize = 12;
pub(super) const IDX_LOG_ISO: usize = 13;

/// Target upper bound on sampled pixels per image so CPU extraction stays <2 ms even on 100 MP RAWs.
const TARGET_SAMPLES: usize = 16_384;

/// Neutral prior when EXIF ISO is unavailable (roughly ISO 280).
const DEFAULT_LOG_ISO: f32 = 0.22;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ExtractError {
    Cancelled,
    InvalidImage,
}

/// Compact 14-D representation of a photo's pre-edit lighting, white balance, contrast,
/// color, subject cues, and sensor ISO conditions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub(super) struct ImageConditions {
    pub values: [f32; FEATURE_DIM],
}

impl Default for ImageConditions {
    fn default() -> Self {
        let mut values = [0.0; FEATURE_DIM];
        values[IDX_LOG_ISO] = DEFAULT_LOG_ISO;
        Self { values }
    }
}

impl ImageConditions {
    pub(super) fn is_finite(&self) -> bool {
        self.values.iter().all(|v| v.is_finite())
    }

    pub(super) fn extract_from_decoded(
        img: &DecodedImage,
        iso_fallback: Option<u32>,
        cancel: &AtomicBool,
    ) -> Result<Self, ExtractError> {
        let w = img.width as usize;
        let h = img.height as usize;
        let total_px = w.checked_mul(h).ok_or(ExtractError::InvalidImage)?;
        if w == 0 || h == 0 || total_px == 0 {
            return Err(ExtractError::InvalidImage);
        }
        let iso = img.metadata.iso.or(iso_fallback);

        match &img.pixels {
            DecodedPixels::LinearRec2020F16 { rgba_f16 } => {
                let expected = total_px.checked_mul(4).ok_or(ExtractError::InvalidImage)?;
                if rgba_f16.len() < expected {
                    return Err(ExtractError::InvalidImage);
                }
                extract_grid(w, h, iso, cancel, |x, y| {
                    let b = (y * w + x) * 4;
                    let rec = [
                        half::f16::from_bits(rgba_f16[b]).to_f32().max(0.0),
                        half::f16::from_bits(rgba_f16[b + 1]).to_f32().max(0.0),
                        half::f16::from_bits(rgba_f16[b + 2]).to_f32().max(0.0),
                    ];
                    rec2020_to_display_srgb(rec)
                })
            }
            DecodedPixels::RawMosaic {
                samples,
                cfa,
                black_level,
                white_level,
                wb_coeffs,
                cam_to_rec2020,
            } => {
                if samples.len() < total_px {
                    return Err(ExtractError::InvalidImage);
                }
                extract_grid(w, h, iso, cancel, |x, y| {
                    let mut sum = [0.0f32; 3];
                    let mut cnt = [0u32; 3];
                    let y0 = y.saturating_sub(1);
                    let y1 = (y + 1).min(h - 1);
                    let x0 = x.saturating_sub(1);
                    let x1 = (x + 1).min(w - 1);
                    for py in y0..=y1 {
                        let row = py * w;
                        for px in x0..=x1 {
                            let ch = usize::from(cfa.color_at(px, py).min(2));
                            let bl = black_level[ch];
                            let wl = white_level[ch].max(bl + 1.0);
                            let norm = ((f32::from(samples[row + px]) - bl) / (wl - bl)).max(0.0);
                            sum[ch] += norm * wb_coeffs[ch];
                            cnt[ch] += 1;
                        }
                    }
                    let cam = [
                        if cnt[0] > 0 {
                            sum[0] / cnt[0] as f32
                        } else {
                            0.0
                        },
                        if cnt[1] > 0 {
                            sum[1] / cnt[1] as f32
                        } else {
                            0.0
                        },
                        if cnt[2] > 0 {
                            sum[2] / cnt[2] as f32
                        } else {
                            0.0
                        },
                    ];
                    rec2020_to_display_srgb(cam_to_rec2020.mul_vec(cam))
                })
            }
        }
    }

    #[cfg(test)]
    pub(super) fn extract_from_srgb_rgb8(
        width: u32,
        height: u32,
        rgb: &[u8],
        iso: Option<u32>,
    ) -> Option<Self> {
        let w = width as usize;
        let h = height as usize;
        let expected = w.checked_mul(h)?.checked_mul(3)?;
        if w == 0 || h == 0 || rgb.len() < expected {
            return None;
        }
        let never = AtomicBool::new(false);
        extract_grid(w, h, iso, &never, |x, y| {
            let b = (y * w + x) * 3;
            [
                f32::from(rgb[b]) / 255.0,
                f32::from(rgb[b + 1]) / 255.0,
                f32::from(rgb[b + 2]) / 255.0,
            ]
        })
        .ok()
    }

    /// Concise photography-oriented summary labels for the UI inspector.
    pub(super) fn summary_chips(&self) -> Vec<(&'static str, String)> {
        let v = &self.values;
        let key_label = if v[IDX_LUMA_P50] < 0.25 {
            tr("Low key / dark")
        } else if v[IDX_LUMA_P50] > 0.65 {
            tr("High key / bright")
        } else {
            tr("Balanced")
        };
        let wb_label = if v[IDX_WB_WARMTH] > 0.22 {
            tr("Warm")
        } else if v[IDX_WB_WARMTH] < -0.22 {
            tr("Cool")
        } else {
            tr("Neutral")
        };
        let contrast_label = if v[IDX_DYNAMIC_RANGE] < 0.30 {
            tr("Flat")
        } else if v[IDX_DYNAMIC_RANGE] > 0.68 {
            tr("High contrast")
        } else {
            tr("Moderate")
        };
        let sat_label = if v[IDX_MEAN_SAT] < 0.14 {
            tr("Muted")
        } else if v[IDX_MEAN_SAT] > 0.38 {
            tr("Vivid")
        } else {
            tr("Natural")
        };

        let mut chips = vec![
            (
                tr("Brightness"),
                format!("{key_label} ({:.0}%)", v[IDX_LUMA_P50] * 100.0),
            ),
            (
                tr("Range"),
                format!("{contrast_label} ({:.0}%)", v[IDX_DYNAMIC_RANGE] * 100.0),
            ),
            (
                tr("WB Cast"),
                format!("{wb_label} ({:+.2})", v[IDX_WB_WARMTH]),
            ),
            (
                tr("Color"),
                format!("{sat_label} ({:.0}%)", v[IDX_MEAN_SAT] * 100.0),
            ),
        ];

        let hi_clip = v[IDX_HIGHLIGHT_CLIP] * 100.0;
        let sh_clip = v[IDX_SHADOW_CLIP] * 100.0;
        if hi_clip >= 2.0 || sh_clip >= 5.0 {
            chips.push((
                tr("Clipping"),
                format!("Sh {sh_clip:.0}% / Hi {hi_clip:.0}%"),
            ));
        }
        if v[IDX_SKIN_FRACTION] >= 0.08 {
            chips.push((
                tr("Portrait cue"),
                format!("{:.0}%", v[IDX_SKIN_FRACTION] * 100.0),
            ));
        } else if v[IDX_SKY_FRACTION] >= 0.12 {
            chips.push((
                tr("Sky cue"),
                format!("{:.0}%", v[IDX_SKY_FRACTION] * 100.0),
            ));
        }
        chips
    }
}

#[inline]
fn rec2020_to_display_srgb(rec2020: [f32; 3]) -> [f32; 3] {
    let lin = REC2020_TO_SRGB.mul_vec(rec2020);
    [
        linear_to_srgb(lin[0].clamp(0.0, 1.0)),
        linear_to_srgb(lin[1].clamp(0.0, 1.0)),
        linear_to_srgb(lin[2].clamp(0.0, 1.0)),
    ]
}

fn encode_log_iso(iso: Option<u32>) -> f32 {
    match iso {
        Some(v) if v > 0 => (((v as f32).max(50.0) / 100.0).log2() / 7.0).clamp(0.0, 1.0),
        _ => DEFAULT_LOG_ISO,
    }
}

fn extract_grid(
    w: usize,
    h: usize,
    iso: Option<u32>,
    cancel: &AtomicBool,
    mut sample_rgb: impl FnMut(usize, usize) -> [f32; 3],
) -> Result<ImageConditions, ExtractError> {
    let total_px = w.saturating_mul(h);
    let stride = (((total_px as f64) / (TARGET_SAMPLES as f64)).sqrt().ceil() as usize).max(1);
    let gw = w.div_ceil(stride);
    let gh = h.div_ceil(stride);

    let mut luma_hist = [0u32; 256];
    let mut sat_hist = [0u32; 256];
    let mut prev_row_luma = vec![0.0f32; gw];

    let mut count = 0u64;
    let mut upper_count = 0u64;
    let mut sat_sum = 0.0f64;
    let mut shadow_clip = 0u64;
    let mut highlight_clip = 0u64;
    let mut skin_count = 0u64;
    let mut sky_count = 0u64;
    let mut grad_sum = 0.0f64;
    let mut grad_count = 0u64;

    let mut neutral_rgb = [0.0f64; 3];
    let mut neutral_weight = 0.0f64;
    let mut fallback_rgb = [0.0f64; 3];

    let upper_rows = (gh / 2).max(1);

    for gy in 0..gh {
        if cancel.load(Ordering::Acquire) {
            return Err(ExtractError::Cancelled);
        }
        let y = (gy * stride).min(h - 1);
        let is_upper = gy < upper_rows;
        let mut left_luma = 0.0f32;

        for (gx, prev_cell) in prev_row_luma.iter_mut().enumerate().take(gw) {
            let x = (gx * stride).min(w - 1);
            let [r, g, b] = sample_rgb(x, y);
            let luma = (0.2126 * r + 0.7152 * g + 0.0722 * b).clamp(0.0, 1.0);
            let max_c = r.max(g).max(b);
            let min_c = r.min(g).min(b);
            let sat = ((max_c - min_c) / (max_c + 0.04)).clamp(0.0, 1.0);

            luma_hist[(luma * 255.0).round() as usize] += 1;
            sat_hist[(sat * 255.0).round() as usize] += 1;
            sat_sum += f64::from(sat);
            count += 1;

            if luma < 0.03 {
                shadow_clip += 1;
            }
            if luma > 0.96 {
                highlight_clip += 1;
            }

            fallback_rgb[0] += f64::from(r);
            fallback_rgb[1] += f64::from(g);
            fallback_rgb[2] += f64::from(b);
            if (0.06..=0.94).contains(&luma) {
                let w_neut = f64::from((1.0 - sat).powi(4));
                neutral_rgb[0] += f64::from(r) * w_neut;
                neutral_rgb[1] += f64::from(g) * w_neut;
                neutral_rgb[2] += f64::from(b) * w_neut;
                neutral_weight += w_neut;
            }

            if is_plausible_skin(r, g, b, luma, sat) {
                skin_count += 1;
            }
            if is_upper {
                upper_count += 1;
                if is_plausible_sky(r, g, b, luma, sat) {
                    sky_count += 1;
                }
            }

            if gx > 0 {
                grad_sum += f64::from((luma - left_luma).abs());
                grad_count += 1;
            }
            if gy > 0 {
                grad_sum += f64::from((luma - *prev_cell).abs());
                grad_count += 1;
            }
            left_luma = luma;
            *prev_cell = luma;
        }
    }

    if count == 0 {
        return Err(ExtractError::InvalidImage);
    }

    let inv_count = 1.0 / (count as f64);
    let luma_p10 = hist_percentile(&luma_hist, count, 0.10);
    let luma_p50 = hist_percentile(&luma_hist, count, 0.50);
    let luma_p90 = hist_percentile(&luma_hist, count, 0.90);
    let sat_p90 = hist_percentile(&sat_hist, count, 0.90);

    let cast_rgb = if neutral_weight >= 4.0 {
        [
            (neutral_rgb[0] / neutral_weight) as f32,
            (neutral_rgb[1] / neutral_weight) as f32,
            (neutral_rgb[2] / neutral_weight) as f32,
        ]
    } else {
        [
            (fallback_rgb[0] * inv_count) as f32,
            (fallback_rgb[1] * inv_count) as f32,
            (fallback_rgb[2] * inv_count) as f32,
        ]
    };
    let wb_warmth = ((cast_rgb[0] + 0.04) / (cast_rgb[2] + 0.04))
        .log2()
        .clamp(-2.5, 2.5);
    let wb_tint = (((cast_rgb[0] + 0.04) * (cast_rgb[2] + 0.04)).sqrt() / (cast_rgb[1] + 0.04))
        .log2()
        .clamp(-1.5, 1.5);

    let local_contrast = if grad_count > 0 {
        ((grad_sum / grad_count as f64) as f32 * 4.0).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let mut values = [0.0f32; FEATURE_DIM];
    values[IDX_LUMA_P10] = luma_p10;
    values[IDX_LUMA_P50] = luma_p50;
    values[IDX_LUMA_P90] = luma_p90;
    values[IDX_DYNAMIC_RANGE] = (luma_p90 - luma_p10).clamp(0.0, 1.0);
    values[IDX_SHADOW_CLIP] = (shadow_clip as f64 * inv_count) as f32;
    values[IDX_HIGHLIGHT_CLIP] = (highlight_clip as f64 * inv_count) as f32;
    values[IDX_WB_WARMTH] = wb_warmth;
    values[IDX_WB_TINT] = wb_tint;
    values[IDX_MEAN_SAT] = (sat_sum * inv_count) as f32;
    values[IDX_SAT_P90] = sat_p90;
    values[IDX_SKIN_FRACTION] = (skin_count as f64 * inv_count) as f32;
    values[IDX_SKY_FRACTION] = if upper_count > 0 {
        (sky_count as f64 / upper_count as f64) as f32
    } else {
        0.0
    };
    values[IDX_LOCAL_CONTRAST] = local_contrast;
    values[IDX_LOG_ISO] = encode_log_iso(iso);

    let cond = ImageConditions { values };
    if cond.is_finite() {
        Ok(cond)
    } else {
        Err(ExtractError::InvalidImage)
    }
}

fn hist_percentile(hist: &[u32; 256], total: u64, p: f64) -> f32 {
    let target = (p * total as f64).ceil().max(1.0) as u64;
    let mut acc = 0u64;
    for (idx, &bin) in hist.iter().enumerate() {
        acc += u64::from(bin);
        if acc >= target {
            return idx as f32 / 255.0;
        }
    }
    1.0
}

#[inline]
fn is_plausible_skin(r: f32, g: f32, b: f32, luma: f32, sat: f32) -> bool {
    if !(0.14..=0.88).contains(&luma) || !(0.10..=0.65).contains(&sat) {
        return false;
    }
    if !(r > g && g > b && (r - g) > 0.03) {
        return false;
    }
    // YCbCr skin-tone ellipsoid approximation (covers broad skin luminance & undertones).
    let cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 0.5;
    let cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 0.5;
    (0.30..=0.49).contains(&cb) && (0.52..=0.69).contains(&cr)
}

#[inline]
fn is_plausible_sky(r: f32, g: f32, b: f32, luma: f32, sat: f32) -> bool {
    luma >= 0.35 && sat >= 0.12 && b > g + 0.02 && b > r + 0.06
}
