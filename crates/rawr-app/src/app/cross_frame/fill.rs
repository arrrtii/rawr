use crate::i18n::tr;
use rawr_ai::{GenerativeFillRequest, ModelManager, burst::Patch};
use rawr_core::ComposeLayer;
use std::sync::atomic::AtomicBool;

/// Render the existing local Generative Remove solver on a bounded native
/// resolution region. Keep real context around the mask, then discard it so
/// even an imperfect reconstruction cannot change the rest of the photo.
pub(super) fn reconstruct(
    (width, height, input): (u32, u32, Vec<u16>),
    area: [f32; 4],
    models: &ModelManager,
    cancel: &AtomicBool,
    mut progress: impl FnMut(String),
) -> Result<(ComposeLayer, String), String> {
    let invalid = || tr("Invalid reconstruction region.").to_owned();
    if Patch::from_fill(area).is_none()
        || width == 0
        || height == 0
        || (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))
            != Some(input.len())
    {
        return Err(invalid());
    }
    let [x, y, u, v] = area;
    let left = (x * width as f32).floor() as u32;
    let top = (y * height as f32).floor() as u32;
    let right = ((u * width as f32).ceil() as u32).min(width);
    let bottom = ((v * height as f32).ceil() as u32).min(height);
    let padding = ((right - left).max(bottom - top) / 2).clamp(64, 512);
    let x0 = left.saturating_sub(padding);
    let y0 = top.saturating_sub(padding);
    let w = right.saturating_add(padding).min(width) - x0;
    let h = bottom.saturating_add(padding).min(height) - y0;
    if u64::from(w) * u64::from(h) > 16_000_000 {
        return Err(tr("Select a smaller area for full-resolution reconstruction.").into());
    }
    let mut pixels = Vec::with_capacity(w as usize * h as usize * 4);
    let mut mask = vec![0; w as usize * h as usize];
    for row in 0..h {
        let start = ((y0 + row) as usize * width as usize + x0 as usize) * 4;
        pixels.extend_from_slice(&input[start..start + w as usize * 4]);
        if (top..bottom).contains(&(y0 + row)) {
            let offset = row as usize * w as usize;
            mask[offset + (left - x0) as usize..offset + (right - x0) as usize].fill(255);
        }
    }
    drop(input);
    let request = GenerativeFillRequest {
        auto_select_model: true,
        num_variations: 1,
        ..Default::default()
    };
    let result =
        rawr_ai::generative_fill(&pixels, w, h, &mask, w, h, &request, models, cancel, |p| {
            progress(p.stage)
        })
        .map_err(|e| tr_format!("Reconstruction failed ({0}).", e))?;
    if result.width != w || result.height != h {
        return Err(invalid());
    }
    let output = result
        .variants
        .into_iter()
        .next()
        .ok_or_else(invalid)?
        .rgba16_srgb;
    if output.len() != pixels.len() || output == pixels {
        return Err(tr("Reconstruction did not change this region. Try another selection.").into());
    }
    let data = output
        .into_iter()
        .map(|p| ((u32::from(p) + 128) / 257) as u8)
        .collect();
    let image = image::RgbaImage::from_raw(w, h, data).ok_or_else(invalid)?;
    let local = [
        (left - x0) as f32 / w as f32,
        (top - y0) as f32 / h as f32,
        (right - x0) as f32 / w as f32,
        (bottom - y0) as f32 / h as f32,
    ];
    let label = tr_format!("Reconstructed · {0}", result.engine_label);
    let mut layer = Patch::from_fill(local)
        .and_then(|p| p.layer(&image, label))
        .ok_or_else(invalid)?;
    layer.transform.offset_uv = [(x + u) * 0.5 - 0.5, (y + v) * 0.5 - 0.5];
    layer.transform.scale = [u - x, v - y];
    Ok((layer, result.engine_label))
}
