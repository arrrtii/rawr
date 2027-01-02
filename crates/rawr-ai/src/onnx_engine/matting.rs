use crate::onnx_engine::preprocess::{resize_f32_map_bilinear, resize_rgba16_crop_to_nchw_f32};
use crate::onnx_engine::{
    create_input_tensor_for_session, extract_tensor_as_f32, get_or_load_session,
};
use crate::{AiError, ModelManager};
use crate::{AiModelKind, InputNormalization};
use rawr_core::{AiMaskSource, MAX_MATTE_DIM};
use rawr_core::{SubMask, SubjectMatte};
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};

mod gaps;

const TILE: usize = 512;
const OVERLAP: usize = 96;
const UNKNOWN: u8 = 128;

fn invalid() -> AiError {
    AiError::Inference("Invalid subject mask or image dimensions".into())
}

fn check_cancel(cancel: &AtomicBool) -> Result<(), AiError> {
    if cancel.load(Ordering::Acquire) {
        Err(AiError::Cancelled)
    } else {
        Ok(())
    }
}

fn trimap(
    sub: &SubMask,
    w: usize,
    h: usize,
    bg: bool,
    cancel: &AtomicBool,
) -> Result<Vec<u8>, AiError> {
    let SubMask::Raster {
        width,
        height,
        alpha_r8,
        ..
    } = sub
    else {
        return Err(invalid());
    };
    let (mw, mh) = (*width as usize, *height as usize);
    if !sub.supports_subject_edges()
        || mw == 0
        || mh == 0
        || mw.max(mh) > MAX_MATTE_DIM as usize
        || mw.checked_mul(mh) != Some(alpha_r8.len())
    {
        return Err(invalid());
    }
    let edges = sub.subject_edges();
    let radius = edges
        .map_or(0.012, |e| e.settings.radius)
        .clamp(0.001, 0.08);
    let source: Vec<f32> = alpha_r8
        .iter()
        .map(|&a| f32::from(if bg { 255 - a } else { a }) / 255.)
        .collect();
    // Keep both sides of the original contour unknown, including confidently
    // missed hairs. Preserve background holes and interior anchors.
    let r = ((radius * mh as f32).round() as usize).clamp(2, 64);
    let avg = crate::masks::box_blur(&source, mw, mh, r);
    let coarse: Vec<_> = source
        .iter()
        .zip(avg)
        .map(|(&a, mean)| {
            if a <= 0.02 && mean < 0.006 {
                0.
            } else if a >= 0.98 && mean > 0.994 {
                1.
            } else {
                0.5
            }
        })
        .collect();
    let values = resize_f32_map_bilinear(&coarse, mw, mh, w, h);
    let mut map: Vec<_> = values
        .into_iter()
        .map(|v| {
            if v < 0.01 {
                0
            } else if v > 0.99 {
                255
            } else {
                UNKNOWN
            }
        })
        .collect();
    if let Some(edges) = edges {
        for dab in edges.settings.strokes.iter().take(16_384) {
            check_cancel(cancel)?;
            let [u, v] = dab.pos;
            if !u.is_finite() || !v.is_finite() || !dab.radius.is_finite() || dab.flow <= 0. {
                continue;
            }
            let (x, y) = (u.clamp(0., 1.) * w as f32, v.clamp(0., 1.) * h as f32);
            let radius = (dab.radius.clamp(0., 1.) * h as f32).max(1.);
            for row in (y - radius) as usize..((y + radius).ceil() as usize).min(h) {
                let dx = (radius * radius - (row as f32 + 0.5 - y).powi(2))
                    .max(0.)
                    .sqrt();
                let left = (x - dx) as usize;
                let right = ((x + dx).ceil() as usize).min(w);
                map[row * w + left..row * w + right].fill(UNKNOWN);
            }
        }
    }
    Ok(map)
}

// End-aligned tiles avoid resizing narrow border slivers to a full tile.
fn origins(size: usize) -> Vec<usize> {
    if size <= TILE {
        return vec![0];
    }
    let span = size - TILE;
    let steps = span.div_ceil(TILE - OVERLAP);
    (0..=steps).map(|i| i * span / steps).collect()
}

struct WorkingImage<'a> {
    rgba: &'a [u16],
    source_size: (usize, usize),
    w: usize,
    h: usize,
    map: Vec<u8>,
}

impl WorkingImage<'_> {
    fn tiles(&self) -> Vec<(usize, usize)> {
        let mut work = Vec::new();
        for y in origins(self.h) {
            for x in origins(self.w) {
                if (y..(y + TILE).min(self.h)).any(|j| {
                    self.map[j * self.w + x..j * self.w + (x + TILE).min(self.w)].contains(&UNKNOWN)
                }) {
                    work.push((x, y));
                }
            }
        }
        work
    }

    fn input(&self, x: usize, y: usize) -> Vec<f32> {
        let (w, h) = (self.w.min(TILE), self.h.min(TILE));
        let (sw, sh) = self.source_size;
        let (mean, std) = InputNormalization::SignedUnit.mean_std();
        let uv = [
            x as f32 / self.w as f32,
            y as f32 / self.h as f32,
            (x + w) as f32 / self.w as f32,
            (y + h) as f32 / self.h as f32,
        ];
        let rgb = resize_rgba16_crop_to_nchw_f32(self.rgba, sw, sh, uv, w, h, mean, std);
        let mut data = vec![0.; TILE * TILE * 4];
        for j in 0..TILE {
            let v = j.min(h - 1);
            for i in 0..TILE {
                let u = i.min(w - 1);
                for c in 0..3 {
                    data[c * TILE * TILE + j * TILE + i] = rgb[c * w * h + v * w + u];
                }
                data[3 * TILE * TILE + j * TILE + i] =
                    f32::from(self.map[(y + v) * self.w + x + u]) / 255.;
            }
        }
        data
    }

    fn accumulate(&self, x: usize, y: usize, prediction: &[f32], sums: &mut [[f32; 2]]) {
        let weight = |p: usize, origin: usize, size: usize| {
            let left = if origin == 0 { OVERLAP } else { p + 1 };
            let right = if origin + TILE >= size {
                OVERLAP
            } else {
                TILE - p
            };
            left.min(right).min(OVERLAP) as f32 / OVERLAP as f32
        };
        for j in 0..self.h.min(TILE) {
            for i in 0..self.w.min(TILE) {
                let index = (y + j) * self.w + x + i;
                if self.map[index] != UNKNOWN {
                    continue;
                }
                let w = weight(i, x, self.w) * weight(j, y, self.h);
                sums[index][0] += prediction[j * TILE + i].clamp(0., 1.) * w;
                sums[index][1] += w;
            }
        }
    }
}

/// Recover thin, high-contrast filaments the network can underestimate.
/// Require both kinds of trimap anchor and a local ridge matching the
/// foreground colour. A plain step or a flat patch contributes nothing.
fn strand_evidence(data: &[f32]) -> Vec<(usize, f32)> {
    const N: usize = TILE * TILE;
    let rgb = |i: usize| [data[i], data[N + i], data[2 * N + i]];
    let distance = |a: [f32; 3], b: [f32; 3]| {
        (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)
    };
    let mut result = Vec::new();
    for (i, &seed) in data[3 * N..].iter().enumerate() {
        if seed <= 0.01 || seed >= 0.99 {
            continue;
        }
        let (x, y) = (i % TILE, i / TILE);
        if x < 2 || x + 2 >= TILE || y < 2 || y + 2 >= TILE {
            continue;
        }
        let point = rgb(i);
        let ridge = [2, 2 * TILE].into_iter().any(|d| {
            let (l, r) = (rgb(i - d), rgb(i + d));
            let energy = distance(point, l).min(distance(point, r));
            energy > 0.012 && distance(l, r) < energy * 0.4
        });
        if !ridge {
            continue;
        }
        let (mut fg, mut bg) = (f32::INFINITY, f32::INFINITY);
        for r in [4, 8, 16, 32, 64, 96, 128] {
            for j in [
                y * TILE + x.saturating_sub(r),
                y * TILE + (x + r).min(TILE - 1),
                y.saturating_sub(r) * TILE + x,
                (y + r).min(TILE - 1) * TILE + x,
            ] {
                let a = data[3 * N + j];
                if a >= 0.99 {
                    fg = fg.min(distance(point, rgb(j)));
                }
                if a <= 0.01 {
                    bg = bg.min(distance(point, rgb(j)));
                }
            }
            if fg.is_finite() && bg.is_finite() {
                break;
            }
        }
        if bg.is_finite() && bg > 0.02 && fg < 0.25 * bg {
            result.push((i, 1. - 4. * fg / bg));
        }
    }
    result
}

/// Suppress isolated high-alpha dots without eroding one-pixel hairs.
/// A line has support at least two pixels away, even if it is only one
/// pixel wide. Only bridge gaps backed by a continuing trace on both sides.
fn supported_alpha(alpha: &[u8], lines: &[u8], i: usize, w: usize) -> u8 {
    if i < 4 * w || i >= alpha.len() - 4 * w || i % w < 4 || i % w + 4 >= w {
        return alpha[i];
    }
    let mut support = 0u8;
    let mut bridge = 0u8;
    for offset in [
        2,
        w + 2,
        2 * w + 2,
        2 * w + 1,
        2 * w,
        2 * w - 1,
        2 * w - 2,
        w - 2,
    ] {
        support = support.max(alpha[i - offset]).max(alpha[i + offset]);
        let pair = lines[i - offset].min(lines[i + offset]);
        if pair > bridge {
            bridge = bridge.max(pair.min(lines[i - 2 * offset]).min(lines[i + 2 * offset]));
        }
    }
    alpha[i]
        .min(support.saturating_add(support / 2))
        .max(bridge / 2)
}

pub(crate) fn run(
    rgba: &[u16],
    size: (u32, u32),
    sub: &SubMask,
    strands: Option<&[u8]>,
    models: &ModelManager,
    cancel: &AtomicBool,
    mut progress: impl FnMut(usize, usize),
) -> Result<SubjectMatte, AiError> {
    let (sw, sh) = (size.0 as usize, size.1 as usize);
    if sw == 0 || sh == 0 || sw.checked_mul(sh).and_then(|n| n.checked_mul(4)) != Some(rgba.len()) {
        return Err(invalid());
    }
    let (_, path) = models
        .resolve_installed(AiModelKind::SubjectMatting)
        .ok_or_else(|| AiError::InvalidModel("ViTMatte Small is not installed".into()))?;
    let scale = (MAX_MATTE_DIM as f32 / sw.max(sh) as f32).min(1.);
    let w = ((sw as f32 * scale).round() as usize).clamp(1, MAX_MATTE_DIM as usize);
    let h = ((sh as f32 * scale).round() as usize).clamp(1, MAX_MATTE_DIM as usize);
    let bg = matches!(sub.ai_source(), Some(AiMaskSource::Target { target_id }) if target_id == "background");
    let mut image = WorkingImage {
        rgba,
        source_size: (sw, sh),
        w,
        h,
        map: trimap(sub, w, h, bg, cancel)?,
    };
    let gap_detail = image.seed_gaps(sub, cancel)?;
    if let Some(lines) = strands {
        if lines.len() != w * h || (w, h) != (sw, sh) {
            return Err(invalid());
        }
        // Open a narrow corridor along detected strands only. Flat background
        // and enclosed gaps stay locked even far beyond the model's contour.
        for (row, values) in lines.chunks_exact(w).enumerate() {
            check_cancel(cancel)?;
            for (x, &v) in values.iter().enumerate() {
                if v < 64 {
                    continue;
                }
                for yy in row.saturating_sub(1)..=(row + 1).min(h - 1) {
                    for a in &mut image.map[yy * w + x.saturating_sub(1)..yy * w + (x + 2).min(w)] {
                        if *a == 0 {
                            *a = UNKNOWN;
                        }
                    }
                }
            }
        }
    }
    let correction = gaps::Correction::new(sub, w, h, cancel)?;
    let mut work = image.tiles();
    if let Some(local) = &correction {
        work.retain(|&(x, y)| local.touches(x, y, w, h));
    }
    check_cancel(cancel)?;
    if (work.is_empty() && correction.is_none())
        || !image.map.contains(&0)
        || !image.map.contains(&255)
    {
        return Err(AiError::Inference("ViTMatte needs both foreground and background anchors. Reduce the radius or brush area.".into()));
    }
    let cached = get_or_load_session(&path)?;
    let mut sums = vec![[0.; 2]; w * h];
    for (index, &(x, y)) in work.iter().enumerate() {
        check_cancel(cancel)?;
        progress(index + 1, work.len());
        let data = image.input(x, y);
        let local_strands = strand_evidence(&data);
        let mut session = cached.lock().unwrap_or_else(|e| e.into_inner());
        check_cancel(cancel)?;
        let tensor = create_input_tensor_for_session(&session.session, [1, 4, TILE, TILE], data)?;
        let outputs = session
            .session
            .run(ort::inputs![tensor])
            .map_err(|e| AiError::Inference(format!("ViTMatte: {e}")))?;
        if outputs.len() != 1 {
            return Err(AiError::InvalidModel(
                "Expected one ViTMatte alpha channel".into(),
            ));
        }
        let (shape, mut alpha) = extract_tensor_as_f32(&outputs[0])?;
        drop(outputs);
        drop(session);
        if shape != [1, 1, TILE as i64, TILE as i64]
            || alpha.len() != TILE * TILE
            || !alpha.iter().all(|v| v.is_finite())
        {
            return Err(AiError::InvalidModel(format!(
                "Invalid ViTMatte output {shape:?}"
            )));
        }
        for (i, confidence) in local_strands {
            // Refine weak model evidence without creating a foreground
            // where the prediction is unambiguously background.
            let weight = confidence * 0.8 * crate::masks::smoothstep(0.01, 0.12, alpha[i]);
            alpha[i] += weight * (1. - alpha[i]);
        }
        image.accumulate(x, y, &alpha, &mut sums);
    }
    check_cancel(cancel)?;
    let mut map = image.map;
    map.par_iter_mut()
        .zip(sums.par_iter())
        .enumerate()
        .for_each(|(i, (a, &[sum, weight]))| {
            if *a == UNKNOWN {
                let predicted = (255. * sum / weight.max(1e-8)).round() as u8;
                // The network can ignore a thin strand even in an unknown
                // region. Retain its measured, fractional coverage as a floor.
                let line = strands.map_or(0, |v| (0.75 * f32::from(v[i])).round() as u8);
                *a = predicted
                    .max(line)
                    .max(gap_detail.as_ref().map_or(0, |v| v[i]));
            }
        });
    drop(gap_detail);
    check_cancel(cancel)?;
    if let Some(lines) = strands {
        let predicted = map.clone();
        map.par_iter_mut().enumerate().for_each(|(i, a)| {
            if sums[i][1] > 0. {
                *a = supported_alpha(&predicted, lines, i, w);
            }
        });
    }
    if bg {
        map.par_iter_mut().for_each(|a| *a = 255 - *a);
    }
    if let Some(correction) = correction {
        correction.apply(&mut map);
    }
    check_cancel(cancel)?;
    let matte = SubjectMatte::new(w as u32, h as u32, map).ok_or_else(invalid)?;
    Ok(if let Some(edges) = sub.subject_edges() {
        matte.with_samples(&edges.settings.background_samples)
    } else {
        matte
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rawr_core::{MaskCombineOp, SubjectEdges};
    fn subject() -> SubMask {
        SubMask::Raster {
            label: "Subject".into(),
            width: 64,
            height: 64,
            op: MaskCombineOp::Add,
            alpha_r8: (0..4096)
                .map(|i| if i % 64 < 32 { 0 } else { 255 })
                .collect(),
            source: Some(AiMaskSource::Target {
                target_id: "subject".into(),
            }),
            depth_selection: None,
            subject_edges: Some(Box::new(SubjectEdges::default())),
        }
    }

    #[test]
    fn trace_cleanup_removes_islands_and_preserves_a_thin_curved_edge() {
        let mut line = [0; 225];
        for i in 1..14 {
            line[i * 15 + i] = 192;
        }
        let center = 7 * 15 + 7;
        assert_eq!(supported_alpha(&line, &line, center, 15), 192);
        line[center] = 0;
        assert_eq!(supported_alpha(&line, &line, center, 15), 96);
        assert_eq!(supported_alpha(&line, &[0; 225], center, 15), 0);
        line.fill(0);
        line[center] = 235;
        assert_eq!(supported_alpha(&line, &line, center, 15), 0);
    }

    #[test]
    fn trimap_keeps_anchors_and_blends_overlapping_tiles() {
        let map = trimap(&subject(), 800, 128, false, &AtomicBool::new(false)).unwrap();
        assert_eq!(map[0], 0);
        assert_eq!(map[400], UNKNOWN);
        assert_eq!(map[799], 255);
        let img = WorkingImage {
            rgba: &[],
            source_size: (800, 128),
            w: 800,
            h: 128,
            map,
        };
        assert_eq!(img.tiles().len(), 2);
        let mut sums = vec![[0.; 2]; 800 * 128];
        for (x, y) in img.tiles() {
            img.accumulate(x, y, &vec![0.75; TILE * TILE], &mut sums);
        }
        for (a, [sum, w]) in img.map.into_iter().zip(sums) {
            if a == UNKNOWN {
                assert!(w > 0. && (sum / w - 0.75).abs() < 0.0001);
            } else {
                assert_eq!(w, 0.);
            }
        }
    }

    #[test]
    #[ignore = "requires ViTMatte Small weights in RAWR_MATTING_MODELS"]
    fn real_vitmatte_preserves_anchors_and_recovers_hair() {
        let models = ModelManager::new(std::env::var_os("RAWR_MATTING_MODELS").unwrap().into());
        let mut rgba = Vec::new();
        for y in 0..512 {
            for x in 0..512 {
                let v = if x >= 256 || (x > 240 && y % 16 == 0) {
                    59000
                } else {
                    11000
                };
                rgba.extend([v, v, v, 65535]);
            }
        }
        let t = std::time::Instant::now();
        let matte = run(
            &rgba,
            (512, 512),
            &subject(),
            None,
            &models,
            &AtomicBool::new(false),
            |_, _| {},
        )
        .unwrap();
        let map = matte.pixels();
        let strand = map[256 * 512 + 246];
        let gap = map[260 * 512 + 246];
        println!("ViTMatte {:?}, hair {strand}, gap {gap}", t.elapsed());
        assert_eq!(map[10], 0);
        assert_eq!(map[510], 255);
        assert!(strand > gap.saturating_add(35));
    }
}
