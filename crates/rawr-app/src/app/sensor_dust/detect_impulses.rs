//! Native-resolution sensor hot-pixel and dead-pixel impulse detection.
//!
//! Runs directly on the unscaled `DecodedPixels::RawMosaic` (matching Bayer 2x2 or
//! X-Trans 6x6 same-color neighbors) or native `LinearRec2020F16` planes so single-pixel
//! sensor defects are caught without being smeared away by downscaling.

use super::detect::{DetectError, FrameCandidate, rec2020_to_srgb, srgb_luma};
use super::model::{DefectKind, ScanOptions};
use rawr_color::linear_to_srgb;
use rawr_core::CfaPattern;
use rawr_decode::{DecodedImage, DecodedPixels};
use std::sync::atomic::{AtomicBool, Ordering};

const MAX_FRAME_IMPULSES: usize = 128;

type ImpulseHit = (usize, usize, DefectKind, f32, f32);

struct RawMosaicView<'a> {
    samples: &'a [u16],
    width: usize,
    height: usize,
    cfa: &'a CfaPattern,
    black_level: &'a [f32; 4],
    white_level: &'a [f32; 4],
}

/// Detects isolated single-pixel hot and dead impulses at native sensor resolution.
pub(super) fn detect_native_impulses(
    img: &DecodedImage,
    options: ScanOptions,
    cancel: &AtomicBool,
) -> Result<Vec<FrameCandidate>, DetectError> {
    let s = options.sensitivity.clamp(0.0, 1.0);
    let hot_delta = 0.22 - 0.08 * s;
    let dead_delta = 0.20 - 0.07 * s;
    let isolation = 0.10 - 0.04 * s;

    let raw_hits = match &img.pixels {
        DecodedPixels::RawMosaic {
            samples,
            cfa,
            black_level,
            white_level,
            ..
        } => {
            let mosaic = RawMosaicView {
                samples,
                width: img.width as usize,
                height: img.height as usize,
                cfa,
                black_level,
                white_level,
            };
            detect_raw_mosaic_impulses(&mosaic, (hot_delta, dead_delta, isolation), cancel)?
        }
        DecodedPixels::LinearRec2020F16 { rgba_f16 } => detect_linear_rgb_impulses(
            rgba_f16,
            img.width as usize,
            img.height as usize,
            (hot_delta, dead_delta, isolation),
            cancel,
        )?,
    };

    // Suppress adjacent impulses within 3 px and keep strongest bounded set.
    let mut sorted = raw_hits;
    sorted.sort_by(|a, b| b.3.total_cmp(&a.3));
    let mut kept_px: Vec<(usize, usize)> = Vec::new();
    let mut out = Vec::with_capacity(sorted.len().min(MAX_FRAME_IMPULSES));
    let pixel_radius = (2.8 / (img.height.max(1) as f32)).clamp(0.0045, 0.014);

    for (x, y, kind, contrast, snr) in sorted {
        if out.len() >= MAX_FRAME_IMPULSES {
            break;
        }
        if kept_px
            .iter()
            .any(|&(kx, ky)| kx.abs_diff(x) <= 3 && ky.abs_diff(y) <= 3)
        {
            continue;
        }
        kept_px.push((x, y));
        out.push(FrameCandidate {
            kind,
            sensor_uv: [
                (x as f32 + 0.5) / img.width as f32,
                (y as f32 + 0.5) / img.height as f32,
            ],
            radius: pixel_radius,
            contrast,
            snr,
            symmetry: 1.0,
        });
    }
    Ok(out)
}

fn detect_raw_mosaic_impulses(
    mosaic: &RawMosaicView<'_>,
    thresholds: (f32, f32, f32),
    cancel: &AtomicBool,
) -> Result<Vec<ImpulseHit>, DetectError> {
    let w = mosaic.width;
    let h = mosaic.height;
    let samples = mosaic.samples;
    let cfa = mosaic.cfa;
    let black_level = mosaic.black_level;
    let white_level = mosaic.white_level;
    let step = match cfa {
        CfaPattern::XTrans6x6(_) => 6usize,
        _ => 2usize,
    };
    if w <= step * 2 || h <= step * 2 || samples.len() < w * h {
        return Ok(Vec::new());
    }
    let (hot_delta, dead_delta, isolation) = thresholds;
    let inv_range = [
        1.0 / (white_level[0] - black_level[0]).max(1.0),
        1.0 / (white_level[1] - black_level[1]).max(1.0),
        1.0 / (white_level[2] - black_level[2]).max(1.0),
    ];
    // Tight 1.2% linear pre-filter skips >99.5% of normal pixels in integer math while
    // preserving dim-sky hot pixels whose sRGB perceptual jump exceeds `hot_delta`.
    let min_span = [
        ((white_level[0] - black_level[0]).max(1.0) * 0.012) as i32,
        ((white_level[1] - black_level[1]).max(1.0) * 0.012) as i32,
        ((white_level[2] - black_level[2]).max(1.0) * 0.012) as i32,
    ];

    let mut hits = Vec::new();
    for y in step..(h - step) {
        if y.is_multiple_of(64) && cancel.load(Ordering::Acquire) {
            return Err(DetectError::Cancelled);
        }
        let row = y * w;
        let row_up = (y - step) * w;
        let row_dn = (y + step) * w;
        for x in step..(w - step) {
            let c_raw = i32::from(samples[row + x]);
            let n0 = i32::from(samples[row + x - step]);
            let n1 = i32::from(samples[row + x + step]);
            let n2 = i32::from(samples[row_up + x]);
            let n3 = i32::from(samples[row_dn + x]);

            let hi4 = n0.max(n1).max(n2).max(n3);
            let lo4 = n0.min(n1).min(n2).min(n3);
            let ch = usize::from(cfa.color_at(x, y).min(2));
            let gate = min_span[ch];
            if c_raw <= hi4 + gate && c_raw + gate >= lo4 {
                continue;
            }

            let norm = |raw: u16| -> f32 {
                linear_to_srgb(((f32::from(raw) - black_level[ch]) * inv_range[ch]).clamp(0.0, 1.0))
            };
            let val = norm(samples[row + x]);
            let mut ring = [
                norm(samples[row + x - step]),
                norm(samples[row + x + step]),
                norm(samples[row_up + x]),
                norm(samples[row_dn + x]),
                norm(samples[row_up + x - step]),
                norm(samples[row_up + x + step]),
                norm(samples[row_dn + x - step]),
                norm(samples[row_dn + x + step]),
            ];
            let (med, mad, lo8, hi8) = ring8_stats(&mut ring);

            if val > med + hot_delta && val > hi8 + isolation {
                let excess = val - med;
                let snr = excess / mad.max(0.012);
                if snr >= 5.0 {
                    hits.push((x, y, DefectKind::HotPixel, excess, snr));
                }
            } else if med > 0.14 && val < med - dead_delta && val < lo8 - isolation {
                let drop = med - val;
                let snr = drop / mad.max(0.012);
                if snr >= 5.0 {
                    hits.push((x, y, DefectKind::DeadPixel, drop / med.max(0.14), snr));
                }
            }
        }
    }
    Ok(hits)
}

fn detect_linear_rgb_impulses(
    rgba_f16: &[u16],
    w: usize,
    h: usize,
    thresholds: (f32, f32, f32),
    cancel: &AtomicBool,
) -> Result<Vec<ImpulseHit>, DetectError> {
    if w < 6 || h < 6 || rgba_f16.len() < w * h * 4 {
        return Ok(Vec::new());
    }
    let (hot_delta, dead_delta, isolation) = thresholds;

    let mut peak = vec![0.0f32; w * h];
    let mut luma = vec![0.0f32; w * h];
    for y in 0..h {
        if y.is_multiple_of(64) && cancel.load(Ordering::Acquire) {
            return Err(DetectError::Cancelled);
        }
        let row = y * w;
        for x in 0..w {
            let b = (row + x) * 4;
            let rec = [
                half::f16::from_bits(rgba_f16[b]).to_f32().max(0.0),
                half::f16::from_bits(rgba_f16[b + 1]).to_f32().max(0.0),
                half::f16::from_bits(rgba_f16[b + 2]).to_f32().max(0.0),
            ];
            let srgb = rec2020_to_srgb(rec);
            peak[row + x] = srgb[0].max(srgb[1]).max(srgb[2]);
            luma[row + x] = srgb_luma(srgb);
        }
    }

    let mut hits = Vec::new();
    for y in 2..(h - 2) {
        if y.is_multiple_of(64) && cancel.load(Ordering::Acquire) {
            return Err(DetectError::Cancelled);
        }
        let row = y * w;
        for x in 2..(w - 2) {
            let idx = row + x;
            let p_val = peak[idx];
            let y_val = luma[idx];

            // Fast r=2 ring pre-check catches both 1x1 and demosaiced 2x2 hot/dead pixels.
            let mut r2_peak = [
                peak[row + x - 2],
                peak[row + x + 2],
                peak[(y - 2) * w + x],
                peak[(y + 2) * w + x],
                peak[(y - 2) * w + x - 2],
                peak[(y - 2) * w + x + 2],
                peak[(y + 2) * w + x - 2],
                peak[(y + 2) * w + x + 2],
            ];
            let hi_fast = r2_peak.iter().copied().fold(0.0f32, f32::max);
            if p_val > hi_fast + isolation {
                let (med, mad, _, hi8) = ring8_stats(&mut r2_peak);
                let excess = p_val - med;
                if excess >= hot_delta && p_val > hi8 + isolation {
                    let (is_max, elevated) =
                        check_3x3_pinpoint(&peak, w, x, y, med + excess * 0.45, true);
                    let snr = excess / mad.max(0.014);
                    if is_max && elevated <= 3 && snr >= 5.0 {
                        hits.push((x, y, DefectKind::HotPixel, excess, snr));
                        continue;
                    }
                }
            }

            let mut r2_luma = [
                luma[row + x - 2],
                luma[row + x + 2],
                luma[(y - 2) * w + x],
                luma[(y + 2) * w + x],
                luma[(y - 2) * w + x - 2],
                luma[(y - 2) * w + x + 2],
                luma[(y + 2) * w + x - 2],
                luma[(y + 2) * w + x + 2],
            ];
            let lo_fast = r2_luma.iter().copied().fold(1.0f32, f32::min);
            if y_val + isolation < lo_fast {
                let (med, mad, lo8, _) = ring8_stats(&mut r2_luma);
                let drop = med - y_val;
                if med > 0.14 && drop >= dead_delta && y_val < lo8 - isolation {
                    let (is_min, depressed) =
                        check_3x3_pinpoint(&luma, w, x, y, med - drop * 0.45, false);
                    let snr = drop / mad.max(0.014);
                    if is_min && depressed <= 3 && snr >= 5.0 {
                        hits.push((x, y, DefectKind::DeadPixel, drop / med.max(0.14), snr));
                    }
                }
            }
        }
    }
    Ok(hits)
}

fn check_3x3_pinpoint(
    grid: &[f32],
    w: usize,
    cx: usize,
    cy: usize,
    thresh: f32,
    bright: bool,
) -> (bool, usize) {
    let center = grid[cy * w + cx];
    let mut count = 0usize;
    for dy in -1isize..=1 {
        let row = (cy as isize + dy) as usize * w;
        for dx in -1isize..=1 {
            let v = grid[row + (cx as isize + dx) as usize];
            if bright {
                if v > center + 1e-6 {
                    return (false, 9);
                }
                if v >= thresh {
                    count += 1;
                }
            } else {
                if v < center - 1e-6 {
                    return (false, 9);
                }
                if v <= thresh {
                    count += 1;
                }
            }
        }
    }
    (true, count)
}

fn ring8_stats(ring: &mut [f32; 8]) -> (f32, f32, f32, f32) {
    ring.sort_by(f32::total_cmp);
    let lo = ring[0];
    let hi = ring[7];
    let med = 0.5 * (ring[3] + ring[4]);
    let mut dev = [0.0f32; 8];
    for (i, &v) in ring.iter().enumerate() {
        dev[i] = (v - med).abs();
    }
    dev.sort_by(f32::total_cmp);
    let mad = 0.5 * (dev[3] + dev[4]);
    (med, mad, lo, hi)
}
