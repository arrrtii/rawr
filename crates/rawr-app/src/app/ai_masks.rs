use super::RawrApp;
use super::types::{
    AI_MASK_DIM, AiJobMsg, AiJobResult, LENS_BLUR_DEPTH_DIM, MAX_LOCAL_MASKS, PendingAiJob,
};
use crate::develop_panel::{ActiveCanvasTool, DevelopTab};
use crate::i18n::{engine_label as display_engine, tr};
use egui::Context;
use rawr_ai::{AiMaskTarget, GeneratedMask, PeopleMaskPart};
use rawr_core::{LocalAdjustments, LocalMask, MaskCombineOp};
use rawr_gpu::RawrGpuPipeline;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};

#[derive(PartialEq)]
pub(super) struct MaskRefresh {
    geometry: rawr_core::GeometrySettings,
    masks: Vec<StaleMask>,
}

#[derive(PartialEq)]
struct StaleMask {
    index: usize,
    id: String,
    sources: Vec<(usize, rawr_core::AiMaskSource)>,
}

impl RawrApp {
    pub(super) fn run_mask_job(
        &mut self,
        ctx: &Context,
        input: super::decode_gpu::MaskInput,
        label: String,
        run: impl FnOnce(u32, u32, Vec<u16>, rawr_ai::ModelManager) -> AiJobResult + Send + 'static,
    ) {
        let (tx, rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let cancelled = cancel.clone();
        let ctx = ctx.clone();
        let models = self.develop_state.model_manager.clone();
        if let Err(err) = std::thread::Builder::new()
            .name("rawr-mask".into())
            .spawn(move || {
                let result = match input.finish() {
                    _ if cancelled.load(Ordering::Acquire) => AiJobMsg::Cancelled,
                    Some((w, h, pixels)) => {
                        let result = run(w, h, pixels, models);
                        if cancelled.load(Ordering::Acquire) {
                            AiJobMsg::Cancelled
                        } else {
                            AiJobMsg::Done(Ok(result))
                        }
                    }
                    None => AiJobMsg::Done(Err(
                        tr("No developed image available for AI masking.").into()
                    )),
                };
                let _ = tx.send(result);
                ctx.request_repaint();
            })
        {
            self.error = Some(format!("{label} - {err}"));
            return;
        }
        self.develop_state.ai_busy_label = Some(label.clone());
        self.develop_state.ai_can_cancel = true;
        self.pending_ai = Some(PendingAiJob {
            session_id: self.photo_session_id,
            target_path: self.selected.clone(),
            label,
            cancel_flag: Some(cancel),
            rx,
        });
    }

    pub(super) fn commit_generated_mask(&mut self, label: Option<&str>) {
        if let Some(ctx) = self.last_ctx.clone() {
            self.commit_interactive_mask(&ctx, label);
        } else if let Some(label) = label {
            self.commit_with_label(label);
        } else {
            self.commit();
        }
        self.gpu_dirty = true;
    }

    pub(super) fn start_ai_mask(&mut self, target: AiMaskTarget, ctx: &Context) {
        if self.recipe.masks.len() >= MAX_LOCAL_MASKS {
            self.error = Some(tr_format!(
                "Maximum of {0} local masks reached.",
                MAX_LOCAL_MASKS
            ));
            return;
        }
        if self.pending_ai.is_some() {
            return;
        }
        let Some(input) = self.prepare_mask_input(rawr_gpu::AUTO_PROXY_MAX_DIM) else {
            self.error = Some(tr("No developed image available for AI masking.").into());
            return;
        };
        self.run_mask_job(
            ctx,
            input,
            tr_format!("Generating {0}...", tr(target.label())),
            move |w, h, rgba16, model_manager| {
                let generated = rawr_ai::generate_semantic_mask_with_models(
                    &rgba16,
                    w,
                    h,
                    target,
                    AI_MASK_DIM,
                    &model_manager,
                );
                AiJobResult::Mask {
                    generated,
                    custom_name: None,
                    source: Some(rawr_core::AiMaskSource::Target {
                        target_id: target.target_id().to_owned(),
                    }),
                    replace_mask_id: None,
                }
            },
        );
    }

    pub(super) fn start_lens_blur_depth(&mut self, ctx: &Context) {
        if self.pending_ai.is_some() {
            return;
        }
        let Some(input) = self.prepare_mask_input(rawr_gpu::AUTO_PROXY_MAX_DIM) else {
            self.error = Some(tr("No developed image available for Lens Blur depth map.").into());
            return;
        };
        self.run_mask_job(
            ctx,
            input,
            tr("Generating Lens Blur Depth Map...").to_owned(),
            move |w, h, rgba16, model_manager| {
                let generated = rawr_ai::generate_semantic_mask_with_models(
                    &rgba16,
                    w,
                    h,
                    AiMaskTarget::Depth,
                    LENS_BLUR_DEPTH_DIM,
                    &model_manager,
                );
                AiJobResult::LensBlurDepth(generated)
            },
        );
    }

    pub(super) fn apply_lens_blur_depth(&mut self, generated: GeneratedMask) {
        let (w, h) = (generated.width, generated.height);
        let Some(depth) = rawr_core::RelightDepth::new(w, h, generated.alpha_r8) else {
            self.error = Some(tr("Invalid depth map").to_owned());
            return;
        };
        if let Some(rs) = &self.render_state
            && let Some(p) = rs
                .renderer
                .write()
                .callback_resources
                .get_mut::<RawrGpuPipeline>()
        {
            p.set_lens_blur_depth_map(&rs.device, &rs.queue, w, h, depth.pixels());
        }
        self.lens_blur_depth = Some((self.recipe.geometry.clone(), depth));
        self.develop_state.has_lens_blur_depth = true;
        self.recipe.lens_blur.enabled = true;
        self.commit_with_label(tr("AI Lens Blur Depth"));
        self.render_image(false);
        self.error = None;
        self.status_banner = Some(tr_format!(
            "Lens Blur depth map ready in {0} ms ({1})",
            format_args!("{:.0}", generated.elapsed_ms),
            display_engine(&generated.engine_label)
        ));
    }

    pub(super) fn sample_lens_blur_depth_at_uv(&self, uv: [f32; 2]) -> f32 {
        let u = uv[0].clamp(0.0, 1.0);
        let v = uv[1].clamp(0.0, 1.0);
        if let Some((_, depth)) = &self.lens_blur_depth {
            let [w, h] = depth.size();
            let px = (u * (w - 1) as f32).round() as usize;
            let py = (v * (h - 1) as f32).round() as usize;
            return f32::from(depth.pixels()[py * w as usize + px]) / 255.0;
        }
        (v * 0.7 + 0.15).clamp(0.0, 1.0)
    }

    pub(super) fn people_mask_label(part: PeopleMaskPart, person_index: Option<usize>) -> String {
        let label = tr(part.label());
        match person_index {
            Some(idx) => format!("{} ({})", label, tr_format!("Person {0}", idx + 1)),
            None => label.to_owned(),
        }
    }

    pub(super) fn start_people_part_mask(&mut self, part: PeopleMaskPart, ctx: &Context) {
        if self.recipe.masks.len() >= MAX_LOCAL_MASKS {
            self.error = Some(tr_format!(
                "Maximum of {0} local masks reached.",
                MAX_LOCAL_MASKS
            ));
            return;
        }
        if self.pending_ai.is_some() {
            return;
        }
        let Some(input) = self.prepare_mask_input(4096) else {
            self.error = Some(tr("No developed image available for AI People masking.").into());
            return;
        };
        let person_index = self.develop_state.selected_person;
        let person_box_uv = person_index.and_then(|idx| {
            self.develop_state
                .detected_people
                .iter()
                .find(|p| p.index == idx)
                .map(|p| p.face_box_uv)
        });
        let custom_name = match person_index {
            Some(idx) => format!("AI {} (P{})", part.label(), idx + 1),
            None => format!("AI {}", part.label()),
        };
        self.run_mask_job(
            ctx,
            input,
            tr_format!(
                "Generating {0}...",
                Self::people_mask_label(part, person_index)
            ),
            move |w, h, rgba16, model_manager| {
                let mut batch = rawr_ai::generate_people_parts_batch_for_person(
                    &rgba16,
                    w,
                    h,
                    &[part],
                    person_box_uv,
                    AI_MASK_DIM,
                    &model_manager,
                );
                let generated = batch.pop().map(|(_, m)| m).unwrap_or_else(|| {
                    rawr_ai::generate_people_part_mask(
                        &rgba16,
                        w,
                        h,
                        part,
                        AI_MASK_DIM,
                        &model_manager,
                    )
                });
                AiJobResult::Mask {
                    generated,
                    custom_name: Some(custom_name),
                    source: Some(rawr_core::AiMaskSource::People {
                        parts: vec![part],
                        person_index,
                    }),
                    replace_mask_id: None,
                }
            },
        );
    }

    pub(super) fn mask_refresh(&self) -> MaskRefresh {
        let masks = self
            .recipe
            .masks
            .iter()
            .enumerate()
            .filter(|(_, mask)| mask.ai_stale && mask.has_ai_source())
            .map(|(index, mask)| StaleMask {
                index,
                id: mask.id.clone(),
                sources: mask
                    .sub_masks
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, sm)| sm.ai_source().cloned().map(|src| (idx, src)))
                    .collect(),
            })
            .collect();
        MaskRefresh {
            geometry: self.recipe.geometry.clone(),
            masks,
        }
    }

    pub(super) fn start_update_stale_ai_masks(&mut self, ctx: &Context) {
        if self.pending_ai.is_some() {
            return;
        }
        let request = self.mask_refresh();
        if request.masks.is_empty() {
            for m in &mut self.recipe.masks {
                m.ai_stale = false;
            }
            return;
        }
        let Some(input) = self.prepare_mask_input(4096) else {
            return;
        };
        self.run_mask_job(
            ctx,
            input,
            tr_format!("Updating {0} AI mask(s)...", request.masks.len()),
            move |w, h, rgba16, model_manager| {
                let start = std::time::Instant::now();
                let sources: Vec<_> = request
                    .masks
                    .iter()
                    .flat_map(|m| m.sources.iter().map(|(_, src)| src))
                    .collect();
                let mut generated = rawr_ai::recompute_ai_masks_from_sources(
                    &rgba16,
                    w,
                    h,
                    &sources,
                    AI_MASK_DIM,
                    &model_manager,
                )
                .into_iter();
                let updates = request
                    .masks
                    .iter()
                    .map(|mask| {
                        let sub_updates = mask
                            .sources
                            .iter()
                            .map(|(idx, _)| *idx)
                            .zip(&mut generated)
                            .collect();
                        (mask.index, sub_updates)
                    })
                    .collect();
                AiJobResult::RecomputedMasks {
                    request,
                    updates,
                    elapsed_ms: start.elapsed().as_secs_f32() * 1000.0,
                }
            },
        );
    }

    pub(super) fn apply_recomputed_ai_masks(
        &mut self,
        updates: Vec<(usize, Vec<(usize, GeneratedMask)>)>,
        elapsed_ms: f32,
    ) {
        let mut updated_masks = 0usize;
        for (m_idx, sub_updates) in updates {
            let Some(mask) = self.recipe.masks.get_mut(m_idx) else {
                continue;
            };
            let mut changed_any = false;
            for (s_idx, generated) in sub_updates {
                if let Some(rawr_core::SubMask::Raster {
                    width,
                    height,
                    alpha_r8,
                    subject_edges,
                    ..
                }) = mask.sub_masks.get_mut(s_idx)
                {
                    *width = generated.width;
                    *height = generated.height;
                    *alpha_r8 = generated.alpha_r8;
                    if let Some(edges) = subject_edges {
                        edges.matte = None;
                    }
                    changed_any = true;
                }
            }
            if changed_any {
                mask.ai_stale = false;
                updated_masks += 1;
            }
        }
        if updated_masks > 0 {
            self.error = None;
            self.status_banner = Some(tr_format!(
                "Updated {0} AI mask(s) for this photo in {1} ms.",
                updated_masks,
                format_args!("{:.0}", elapsed_ms)
            ));
            self.commit_generated_mask(Some(tr("Update AI Masks")));
        }
    }

    pub(super) fn start_ai_object_box(&mut self, box_uv: [f32; 4], ctx: &Context) {
        if self.recipe.masks.len() >= MAX_LOCAL_MASKS {
            self.error = Some(tr_format!(
                "Maximum of {0} local masks reached.",
                MAX_LOCAL_MASKS
            ));
            return;
        }
        if self.pending_ai.is_some() {
            return;
        }
        let Some(input) = self.prepare_mask_input(rawr_gpu::AUTO_PROXY_MAX_DIM) else {
            self.error = Some(tr("No developed image available for AI Object selection.").into());
            return;
        };
        self.run_mask_job(
            ctx,
            input,
            tr("Selecting AI Object...").to_owned(),
            move |w, h, rgba16, model_manager| {
                let generated = rawr_ai::generate_object_box_mask(
                    &rgba16,
                    w,
                    h,
                    box_uv,
                    AI_MASK_DIM,
                    &model_manager,
                );
                AiJobResult::Mask {
                    generated,
                    custom_name: Some("AI Object".to_owned()),
                    source: Some(rawr_core::AiMaskSource::ObjectBox { box_uv }),
                    replace_mask_id: None,
                }
            },
        );
    }

    pub(super) fn start_ai_object_prompt(
        &mut self,
        box_uv: Option<[f32; 4]>,
        points: Vec<rawr_core::ObjectPromptPoint>,
        brush_strokes: Vec<Vec<[f32; 2]>>,
        refine_active: bool,
        ctx: &Context,
    ) {
        if box_uv.is_none() && points.is_empty() && brush_strokes.is_empty() {
            return;
        }
        let prompt = rawr_ai::ObjectPromptInput {
            box_uv,
            points,
            brush_strokes,
        };
        if self.pending_ai.is_some() {
            // Each gesture carries the complete prompt. Coalesce clicks while SAM
            // is loading and never apply the superseded intermediate mask.
            if refine_active {
                self.queued_object_prompt = Some(prompt);
            }
            return;
        }
        let replace_mask_id = if refine_active {
            self.active_object_prompt_mask_id.clone().filter(|id| {
                self.recipe.masks.iter().enumerate().any(|(idx, m)| {
                    &m.id == id
                        && self
                            .develop_state
                            .selected_mask
                            .is_none_or(|sel| sel == idx)
                        && m.sub_masks.iter().any(|s| {
                            matches!(
                                s.ai_source(),
                                Some(
                                    rawr_core::AiMaskSource::ObjectBox { .. }
                                        | rawr_core::AiMaskSource::ObjectPrompt { .. }
                                )
                            )
                        })
                })
            })
        } else {
            None
        };
        if replace_mask_id.is_none() && self.recipe.masks.len() >= MAX_LOCAL_MASKS {
            self.error = Some(tr_format!(
                "Maximum of {0} local masks reached.",
                MAX_LOCAL_MASKS
            ));
            return;
        }
        self.run_object_prompt(prompt, replace_mask_id, ctx);
    }

    pub(super) fn run_object_prompt(
        &mut self,
        prompt: rawr_ai::ObjectPromptInput,
        replace_mask_id: Option<String>,
        ctx: &Context,
    ) {
        self.queued_object_prompt = None;
        let Some(input) = self.prepare_mask_input(rawr_gpu::AUTO_PROXY_MAX_DIM) else {
            self.error = Some(tr("No developed image available for AI Object selection.").into());
            return;
        };
        self.run_mask_job(
            ctx,
            input,
            if replace_mask_id.is_some() {
                tr("Refining AI Object...").to_owned()
            } else {
                tr("Selecting AI Object...").to_owned()
            },
            move |w, h, rgba16, model_manager| {
                let generated = rawr_ai::generate_object_prompt_mask(
                    &rgba16,
                    w,
                    h,
                    &prompt,
                    AI_MASK_DIM,
                    &model_manager,
                );
                AiJobResult::Mask {
                    generated,
                    custom_name: Some("AI Object".to_owned()),
                    source: Some(rawr_core::AiMaskSource::ObjectPrompt {
                        box_uv: prompt.box_uv,
                        points: prompt.points,
                        brush_strokes: prompt.brush_strokes,
                    }),
                    replace_mask_id,
                }
            },
        );
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn apply_generated_ai_mask(
        &mut self,
        generated: GeneratedMask,
        custom_name: Option<&str>,
    ) {
        let source = Some(rawr_core::AiMaskSource::Target {
            target_id: generated.target.target_id().to_owned(),
        });
        self.apply_generated_ai_mask_with_source(generated, custom_name, source, None);
    }

    pub(super) fn apply_generated_ai_mask_with_source(
        &mut self,
        generated: GeneratedMask,
        custom_name: Option<&str>,
        source: Option<rawr_core::AiMaskSource>,
        replace_mask_id: Option<&str>,
    ) {
        let is_object_source = matches!(
            source,
            Some(
                rawr_core::AiMaskSource::ObjectBox { .. }
                    | rawr_core::AiMaskSource::ObjectPrompt { .. }
            )
        );
        // Keep the sidecar name stable for numbering and translate only the status text.
        let base_name = custom_name.unwrap_or_else(|| generated.target.label());
        let display_name = match &source {
            Some(rawr_core::AiMaskSource::People {
                parts,
                person_index,
            }) if parts.len() == 1 => Self::people_mask_label(parts[0], *person_index),
            _ if is_object_source => tr("AI Object").to_owned(),
            _ => custom_name
                .unwrap_or_else(|| tr(generated.target.label()))
                .to_owned(),
        };
        if matches!(
            source,
            Some(
                rawr_core::AiMaskSource::People { .. } | rawr_core::AiMaskSource::UnderEyes { .. }
            )
        ) && generated.alpha_r8.iter().all(|&a| a == 0)
        {
            self.error = None;
            self.status_banner = Some(tr_format!(
                "{0}: no visible portrait features detected to mask.",
                display_name
            ));
            return;
        }
        let engine_label = generated.engine_label.clone();
        let elapsed_ms = generated.elapsed_ms;
        if let Some(target_id) = replace_mask_id {
            let Some(idx) = self.recipe.masks.iter().position(|m| m.id == target_id) else {
                return;
            };
            let mask = &mut self.recipe.masks[idx];
            let Some((sub_idx, slot)) = mask.sub_masks.iter_mut().enumerate().find(|(_, s)| {
                matches!(
                    s.ai_source(),
                    Some(
                        rawr_core::AiMaskSource::ObjectBox { .. }
                            | rawr_core::AiMaskSource::ObjectPrompt { .. }
                    )
                )
            }) else {
                return;
            };
            *slot = generated.into_submask_with_source(slot.op(), source);
            mask.ai_stale = false;
            self.develop_state.selected_mask = Some(idx);
            self.develop_state.active_submask = sub_idx;
            self.active_object_prompt_mask_id = Some(target_id.to_owned());
            if !self.canvas.tool.is_ai_object_select() {
                self.canvas.tool = ActiveCanvasTool::PanZoom;
            }
            self.overlays.selected_mask_overlay = Some(idx);
            self.error = None;
            self.status_banner = Some(tr_format!(
                "{0} refined in {1} ms ({2})",
                display_name,
                format_args!("{:.0}", elapsed_ms),
                display_engine(&engine_label)
            ));
            self.commit_generated_mask(None);
            return;
        }

        if self.recipe.masks.len() >= MAX_LOCAL_MASKS {
            self.error = Some(tr_format!(
                "Maximum of {0} local masks reached.",
                MAX_LOCAL_MASKS
            ));
            return;
        }
        let sub = generated.into_submask_with_source(MaskCombineOp::Add, source);
        let is_depth = sub.is_depth_map();
        let is_subject = sub.supports_subject_edges();
        let idx = self.recipe.masks.len();
        let existing = self
            .recipe
            .masks
            .iter()
            .filter(|m| m.name == base_name || m.name.starts_with(&format!("{base_name} ")))
            .count();
        let name = if existing == 0 {
            base_name.to_owned()
        } else {
            format!("{base_name} {}", existing + 1)
        };
        let mask_id = LocalMask::fresh_id();
        self.recipe.masks.push(LocalMask {
            id: mask_id.clone(),
            name,
            enabled: true,
            inverted: false,
            opacity: 1.0,
            sub_masks: vec![sub],
            sub_mask_inverted: Vec::new(),
            raster_feather: 0.0,
            raster_expand: 0.0,
            auto_group: None,
            ai_stale: false,
            base_adjustments: None,
            adjustments: LocalAdjustments::default(),
        });
        self.develop_state.selected_mask = Some(idx);
        self.develop_state.active_submask = 0;
        self.develop_state.reveal_subject_controls =
            is_subject && self.develop_state.active_tab == DevelopTab::Masks;
        if is_object_source {
            self.active_object_prompt_mask_id = Some(mask_id);
            if !self.canvas.tool.is_ai_object_select() {
                self.canvas.tool = ActiveCanvasTool::PanZoom;
            }
        } else if is_depth && self.develop_state.active_tab == DevelopTab::Masks {
            self.canvas.tool = ActiveCanvasTool::MaskDepth(idx);
            self.develop_state.reveal_depth_controls = true;
        } else {
            self.canvas.tool = ActiveCanvasTool::PanZoom;
        }
        self.overlays.selected_mask_overlay = Some(idx);
        self.error = None;
        self.status_banner = Some(tr_format!(
            "{0} ready in {1} ms ({2})",
            display_name,
            format_args!("{:.0}", elapsed_ms),
            display_engine(&engine_label)
        ));
        self.commit_generated_mask(None);
    }
}
