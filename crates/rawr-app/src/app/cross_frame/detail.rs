use super::worker::{RenderScale, Worker, invalid_patch, layer_preview, rgba8};
use super::{DetailChoice, Message, OptionView, Patch, Row, Source, filename};
use crate::i18n::tr;
use egui::{Rect, pos2};
use image::RgbaImage;
use rawr_ai::burst::{self, DetailRejection};
use rawr_gpu::HeadlessGpu;

impl Worker {
    pub(super) fn detail(
        &mut self,
        base: &RgbaImage,
        gpu: &mut HeadlessGpu,
        area: [f32; 4],
    ) -> Result<(), String> {
        self.clear_generated();
        let high_res = base.width().max(base.height()) >= 1536;
        let scale = if high_res {
            RenderScale::Detail
        } else {
            RenderScale::Preview
        };
        if high_res && !self.has_detail_base() {
            self.update(Message::Progress(
                tr("Preparing detailed base crop…").into(),
            ));
            let loaded = rgba8(self.load_base(gpu, RenderScale::Detail)?)?;
            self.set_detail_base(loaded);
        }
        let analysis_base = self.detail_base_or(base);
        let base_sharpness =
            burst::detail_sharpness(analysis_base, area).ok_or_else(invalid_patch)?;
        let base_layer = Patch::from_detail(area)
            .and_then(|p| p.layer(analysis_base, String::new()))
            .ok_or_else(invalid_patch)?;
        let mut options = vec![OptionView {
            texture: layer_preview(self.ctx(), &base_layer)?,
            source: Source::Original,
            label: tr("Base photo").to_owned(),
            expression: None,
            detail: Some(DetailChoice {
                rank: None,
                sharpness: base_sharpness,
                sharpness_ratio: None,
                similarity: None,
            }),
        }];

        let mut accepted = Vec::new();
        let mut rejected_changed = 0usize;
        let mut rejected_soft = 0usize;
        let mut rejected_align = 0usize;
        for i in 1..self.frame_count() {
            let Some(frame) = self.donor(i, gpu, scale)? else {
                continue;
            };
            let analysis_base = self.detail_base_or(base);
            match burst::align_detail(analysis_base, &frame, area) {
                Ok(matched) => {
                    let layer = matched
                        .patch
                        .layer(&frame, String::new())
                        .ok_or_else(invalid_patch)?;
                    accepted.push((i, matched, layer_preview(self.ctx(), &layer)?));
                }
                Err(DetailRejection::ContentChanged) => rejected_changed += 1,
                Err(DetailRejection::NotSharper) => rejected_soft += 1,
                Err(DetailRejection::AlignmentFailed | DetailRejection::InvalidRegion) => {
                    rejected_align += 1;
                }
            }
        }
        accepted.sort_by(|a, b| {
            b.1.metrics
                .score
                .total_cmp(&a.1.metrics.score)
                .then_with(|| {
                    b.1.metrics
                        .sharpness_ratio
                        .total_cmp(&a.1.metrics.sharpness_ratio)
                })
                .then_with(|| a.0.cmp(&b.0))
        });
        for (idx, (frame_idx, matched, preview)) in accepted.into_iter().enumerate() {
            options.push(OptionView {
                texture: preview,
                source: Source::Donor(frame_idx, matched.patch),
                label: filename(self.frame_path(frame_idx)),
                expression: None,
                detail: Some(DetailChoice {
                    rank: Some(idx + 1),
                    sharpness: matched.metrics.donor_sharpness,
                    sharpness_ratio: Some(matched.metrics.sharpness_ratio),
                    similarity: Some(matched.metrics.similarity),
                }),
            });
        }
        let recommended = usize::from(options.len() > 1);
        let row = Row {
            rect: Rect::from_min_max(pos2(area[0], area[1]), pos2(area[2], area[3])),
            options,
            selected: recommended,
            recommended,
        };
        let message = detail_summary(
            row.options.len() - 1,
            rejected_changed,
            rejected_soft,
            rejected_align,
        );
        self.update(Message::Review(vec![row], message));
        Ok(())
    }
}

fn detail_summary(
    found: usize,
    rejected_changed: usize,
    rejected_soft: usize,
    rejected_align: usize,
) -> String {
    let mut parts = vec![if found > 0 {
        tr_format!("Ranked {0} sharper frame(s)", found)
    } else {
        tr("No sharper matching frame found").to_owned()
    }];
    if rejected_changed > 0 {
        parts.push(tr_format!(
            "{0} rejected (motion or expression)",
            rejected_changed
        ));
    }
    if rejected_soft > 0 {
        parts.push(tr_format!("{0} not sharper", rejected_soft));
    }
    if rejected_align > 0 {
        parts.push(tr_format!("{0} could not align", rejected_align));
    }
    parts.join(" · ")
}
