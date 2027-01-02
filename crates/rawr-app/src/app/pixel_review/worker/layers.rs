//! Compare the actual Compose stack with each visible layer hidden. Document
//! rasters and the Develop base are shared snapshots until the worker renders.
use super::{Context, Effect, Reading, Reply, Request, TextureOptions, Worker};
use crate::i18n::tr;
use egui::ColorImage;
use rawr_gpu::{ComposeRenderOutput, ComposeRenderer};

fn sample(frame: &ComposeRenderOutput, uv: [f32; 2]) -> [u16; 4] {
    let x = (uv[0] * (frame.width - 1) as f32).round() as usize;
    let y = (uv[1] * (frame.height - 1) as f32).round() as usize;
    let i = (y * frame.width as usize + x) * 4;
    std::array::from_fn(|c| u16::from(frame.rgba8[i + c]) * 257)
}

fn texture(ctx: &Context, frame: &ComposeRenderOutput) -> egui::TextureHandle {
    ctx.load_texture(
        "layer-inspection",
        ColorImage::from_rgba_unmultiplied(
            [frame.width as usize, frame.height as usize],
            &frame.rgba8,
        ),
        TextureOptions::LINEAR,
    )
}

pub(super) fn spawn(
    app: &super::super::RawrApp,
    ctx: &Context,
    native: bool,
) -> Result<Worker, String> {
    let Some((w, h, base)) = app.compose.inspection_base() else {
        return Err(tr("Open a photo first.").into());
    };
    let limit = ctx.input(|i| i.max_texture_side) as u32;
    let mut doc = app.compose.doc.clone();
    let canvas = doc.canvas.canvas_size_override.unwrap_or([w, h]);
    let longest = w.max(h).max(canvas[0]).max(canvas[1]);
    if native && longest > limit {
        return Err(
            tr("The photo exceeds the display texture limit. Use preview size.").to_owned(),
        );
    }
    if !native
        && let Some(size) = doc.canvas.canvas_size_override.as_mut()
        && longest > limit.min(1280)
    {
        let scale = limit.min(1280) as f64 / longest as f64;
        *size = size.map(|n| (n as f64 * scale).round().max(1.) as u32);
    }
    if app.compose.active_tool == crate::compose_view::ComposeTool::Crop {
        doc.canvas.crop_uv = None;
    }
    Worker::launch(app, ctx, move |ctx, stop| {
        let mut renderer = ComposeRenderer::new();
        let limit = limit.min(1280);
        let (w, h, base) = if !native && w.max(h) > limit {
            let ratio = limit as f64 / w.max(h) as f64;
            let source = image::ImageBuffer::<image::Rgba<u8>, _>::from_raw(w, h, base.as_slice())
                .ok_or_else(|| tr("Invalid base image.").to_owned())?;
            let dim = |n: u32| (n as f64 * ratio).round().max(1.) as u32;
            let small = image::imageops::resize(
                &source,
                dim(w),
                dim(h),
                image::imageops::FilterType::Triangle,
            );
            (
                small.width(),
                small.height(),
                std::sync::Arc::new(small.into_raw()),
            )
        } else {
            (w, h, base)
        };
        if stop.stale(0) {
            return Err(tr("Cancelled").to_owned());
        }
        let visible: Vec<_> = doc
            .layers
            .iter()
            .enumerate()
            .filter(|(_, l)| l.visible)
            .map(|(i, _)| i)
            .collect();
        let mut render = move |skip: Option<usize>| {
            if let Some(i) = skip {
                doc.layers[i].visible = false;
            }
            let out = renderer.render_document_rgba8(&doc, &base, w, h, None);
            if let Some(i) = skip {
                doc.layers[i].visible = true;
            }
            out
        };
        let current = render(None);
        let tex = texture(ctx, &current);
        Ok((
            tex,
            Box::new(move |job, ctx, stale| match job {
                Request::Inspect(uv) => {
                    let rgba = sample(&current, uv);
                    let mut values = Vec::new();
                    for &index in &visible {
                        if stale() {
                            break;
                        }
                        let other = sample(&render(Some(index)), uv);
                        let delta = (0..4)
                            .map(|k| rgba[k].abs_diff(other[k]))
                            .max()
                            .unwrap_or_default();
                        if delta > 0 {
                            values.push(Reading {
                                effect: Effect::Layer(index),
                                without: [other[0], other[1], other[2]],
                                delta,
                            });
                        }
                    }
                    values.sort_by_key(|r| std::cmp::Reverse(r.delta));
                    Ok(Reply::Values([rgba[0], rgba[1], rgba[2]], values))
                }
                Request::Variant(Effect::Layer(i)) if visible.contains(&i) => {
                    Ok(Reply::Preview(texture(ctx, &render(Some(i)))))
                }
                _ => Err(tr("This selection is unavailable.").to_owned()),
            }),
        ))
    })
}
