//! Reference bracket selection and EXIF / midtone exposure-ratio calibration.

use rawr_core::PhotoMetadata;

pub(super) fn select_middle_exposure_index(
    metadatas: Option<&[PhotoMetadata]>,
    lumas: &[Vec<f32>],
    offsets_ev: Option<&[f32]>,
) -> usize {
    let scores: Vec<f32> = if let Some(ev) = offsets_ev {
        ev.to_vec()
    } else if let Some(exif_ev) = metadatas.and_then(extract_exif_relative_exposures) {
        exif_ev
    } else {
        lumas
            .iter()
            .map(|l| {
                if l.is_empty() {
                    0.0
                } else {
                    let sum: f64 = l.iter().map(|&v| f64::from(v)).sum();
                    (sum / l.len() as f64) as f32
                }
            })
            .collect()
    };

    let mut indices: Vec<usize> = (0..lumas.len()).collect();
    indices.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]));
    indices[indices.len() / 2]
}

pub(super) fn estimate_exposure_ratios(
    metadatas: Option<&[PhotoMetadata]>,
    lumas: &[Vec<f32>],
    shifts: &[(i32, i32)],
    ref_idx: usize,
    offsets_ev: Option<&[f32]>,
    width: u32,
    height: u32,
) -> Vec<f32> {
    if let Some(ev) = offsets_ev {
        let ref_ev = ev[ref_idx];
        return ev.iter().map(|&e| 2.0f32.powf(e - ref_ev)).collect();
    }

    if let Some(exif_exp) = metadatas.and_then(extract_exif_relative_exposures) {
        let ref_e = exif_exp[ref_idx].max(1e-9);
        let ratios: Vec<f32> = exif_exp.iter().map(|&e| e / ref_e).collect();
        // Only trust EXIF ratios if they actually differ across brackets (synthetic/stripped
        // files may share identical placeholder EXIF while differing in pixel brightness).
        let has_exif_spread = ratios.iter().any(|&r| r.log2().abs() > 0.05);
        if has_exif_spread {
            return ratios;
        }
    }

    let mut ratios = vec![1.0f32; lumas.len()];
    for i in 0..lumas.len() {
        if i == ref_idx {
            continue;
        }
        ratios[i] =
            estimate_pair_exposure_ratio(&lumas[ref_idx], &lumas[i], shifts[i], width, height);
    }
    ratios
}

#[inline]
pub(super) fn exposure_sample_stride(ov_w: i32, ov_h: i32) -> i32 {
    let area = (ov_w.max(0) as i64) * (ov_h.max(0) as i64);
    (((area as f64) / 65_536.0).sqrt().round() as i32).max(1)
}

fn estimate_pair_exposure_ratio(
    ref_luma: &[f32],
    tgt_luma: &[f32],
    shift: (i32, i32),
    width: u32,
    height: u32,
) -> f32 {
    let w = width as i32;
    let h = height as i32;
    let (dx, dy) = shift;

    let x_start = (-dx).max(0);
    let x_end = (w - dx).min(w);
    let y_start = (-dy).max(0);
    let y_end = (h - dy).min(h);

    if x_start >= x_end || y_start >= y_end {
        return 1.0;
    }

    let collect_ratios = |lo: f32, hi: f32| -> Vec<f32> {
        let stride = exposure_sample_stride(x_end - x_start, y_end - y_start);
        let mut samples = Vec::new();
        let uw = width as usize;
        let mut y = y_start;
        while y < y_end {
            let r_row = (y as usize) * uw;
            let t_row = ((y + dy) as usize) * uw;
            let mut x = x_start;
            while x < x_end {
                let rv = ref_luma[r_row + (x as usize)];
                let tv = tgt_luma[t_row + ((x + dx) as usize)];
                if rv >= lo && rv <= hi && tv >= lo && tv <= hi {
                    samples.push(tv / rv);
                }
                x += stride;
            }
            y += stride;
        }
        samples
    };

    // Primary window: well-exposed midtones `0.05..0.80`.
    let mut samples = collect_ratios(0.05, 0.80);
    if samples.len() < 32 {
        // Fallback widened window for extreme ±4 EV brackets.
        samples = collect_ratios(0.01, 0.92);
    }

    if samples.is_empty() {
        // Last-resort mean ratio.
        let r_mean: f64 =
            ref_luma.iter().map(|&v| f64::from(v)).sum::<f64>() / (ref_luma.len().max(1) as f64);
        let t_mean: f64 =
            tgt_luma.iter().map(|&v| f64::from(v)).sum::<f64>() / (tgt_luma.len().max(1) as f64);
        if r_mean > 1e-6 && t_mean > 1e-6 {
            return ((t_mean / r_mean) as f32).clamp(1e-3, 1e3);
        }
        return 1.0;
    }

    let mid = samples.len() / 2;
    let (_, med, _) = samples.select_nth_unstable_by(mid, f32::total_cmp);
    med.clamp(1e-3, 1e3)
}

fn extract_exif_relative_exposures(metadatas: &[PhotoMetadata]) -> Option<Vec<f32>> {
    let mut values = Vec::with_capacity(metadatas.len());
    let all_have_aperture = metadatas.iter().all(|m| m.aperture.is_some());
    let all_have_iso = metadatas.iter().all(|m| m.iso.is_some());

    for meta in metadatas {
        let shutter = meta
            .shutter_speed
            .as_deref()
            .and_then(parse_shutter_seconds)?;
        let iso = if all_have_iso {
            meta.iso.unwrap_or(100).max(1) as f32
        } else {
            100.0
        };
        let aperture = if all_have_aperture {
            meta.aperture.unwrap_or(2.8).max(0.5)
        } else {
            2.8
        };
        let exposure = shutter * (iso / 100.0) / (aperture * aperture);
        if !exposure.is_finite() || exposure <= 0.0 {
            return None;
        }
        values.push(exposure);
    }

    Some(values)
}

fn parse_shutter_seconds(raw: &str) -> Option<f32> {
    let s = raw.trim().trim_end_matches('s').trim();
    if let Some((num, den)) = s.split_once('/') {
        let n: f32 = num.trim().parse().ok()?;
        let d: f32 = den.trim().parse().ok()?;
        if d > 0.0 && n > 0.0 {
            Some(n / d)
        } else {
            None
        }
    } else {
        let v: f32 = s.parse().ok()?;
        if v > 0.0 { Some(v) } else { None }
    }
}
