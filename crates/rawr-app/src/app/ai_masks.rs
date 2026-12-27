use super::RawrApp;
use super::types::{
    AI_MASK_DIM, AiJobMsg, AiJobResult, LENS_BLUR_DEPTH_DIM, MAX_LOCAL_MASKS, PendingAiJob,
};
use crate::develop_panel::ActiveCanvasTool;
use crate::i18n::{engine_label as display_engine, tr};
use egui::Context;
use rawr_ai::{AiMaskTarget, GeneratedMask, PeopleMaskPart};
use rawr_core::{LocalAdjustments, LocalMask, MaskCombineOp};
use rawr_gpu::RawrGpuPipeline;
use std::sync::mpsc;

impl RawrApp {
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
        let Some((w, h, rgba16)) = self.readback_or_fallback_rgba16() else {
            self.error = Some(tr("No developed image available for AI masking.").into());
            return;
        };
        let (tx, rx) = mpsc::channel();
        self.pending_ai = Some(PendingAiJob {
            session_id: self.photo_session_id,
            target_path: self.selected.clone(),
            label: tr_format!("Generating {0}...", tr(target.label())),
            cancel_flag: None,
            rx,
        });
        self.develop_state.ai_busy_label = self.pending_ai.as_ref().map(|j| j.label.clone());
        self.develop_state.ai_can_cancel = false;
        let model_manager = self.develop_state.model_manager.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let generated = rawr_ai::generate_semantic_mask_with_models(
                &rgba16,
                w,
                h,
                target,
                AI_MASK_DIM,
                &model_manager,
            );
            let _ = tx.send(AiJobMsg::Done(Ok(AiJobResult::Mask {
                generated,
                custom_name: None,
                source: Some(rawr_core::AiMaskSource::Target {
                    target_id: target.target_id().to_owned(),
                }),
                replace_mask_id: None,
            })));
            ctx.request_repaint();
        });
    }

    pub(super) fn start_lens_blur_depth(&mut self, ctx: &Context) {
        if self.pending_ai.is_some() {
            return;
        }
        let Some((w, h, rgba16)) = self.readback_or_fallback_rgba16() else {
            self.error = Some(tr("No developed image available for Lens Blur depth map.").into());
            return;
        };
        let (tx, rx) = mpsc::channel();
        self.pending_ai = Some(PendingAiJob {
            session_id: self.photo_session_id,
            target_path: self.selected.clone(),
            label: tr("Generating Lens Blur Depth Map...").to_owned(),
            cancel_flag: None,
            rx,
        });
        self.develop_state.ai_busy_label = self.pending_ai.as_ref().map(|j| j.label.clone());
        self.develop_state.ai_can_cancel = false;
        let model_manager = self.develop_state.model_manager.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let generated = rawr_ai::generate_semantic_mask_with_models(
                &rgba16,
                w,
                h,
                AiMaskTarget::Depth,
                LENS_BLUR_DEPTH_DIM,
                &model_manager,
            );
            let _ = tx.send(AiJobMsg::Done(Ok(AiJobResult::LensBlurDepth(generated))));
            ctx.request_repaint();
        });
    }

    pub(super) fn apply_lens_blur_depth(&mut self, generated: GeneratedMask) {
        let (w, h) = (generated.width, generated.height);
        if let Some(rs) = &self.render_state
            && let Some(p) = rs
                .renderer
                .write()
                .callback_resources
                .get_mut::<RawrGpuPipeline>()
        {
            p.set_lens_blur_depth_map(&rs.device, &rs.queue, w, h, &generated.alpha_r8);
        }
        self.lens_blur_depth = Some((w, h, generated.alpha_r8));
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
        if let Some((w, h, alpha)) = &self.lens_blur_depth
            && *w > 0
            && *h > 0
            && alpha.len() >= (*w as usize) * (*h as usize)
        {
            let px = (u * (*w - 1) as f32).round() as usize;
            let py = (v * (*h - 1) as f32).round() as usize;
            return f32::from(alpha[py * (*w as usize) + px]) / 255.0;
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
        let Some((w, h, rgba16)) = self.readback_or_fallback_rgba16() else {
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
        let (tx, rx) = mpsc::channel();
        self.pending_ai = Some(PendingAiJob {
            session_id: self.photo_session_id,
            target_path: self.selected.clone(),
            label: tr_format!(
                "Generating {0}...",
                Self::people_mask_label(part, person_index)
            ),
            cancel_flag: None,
            rx,
        });
        self.develop_state.ai_busy_label = self.pending_ai.as_ref().map(|j| j.label.clone());
        self.develop_state.ai_can_cancel = false;
        let model_manager = self.develop_state.model_manager.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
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
                rawr_ai::generate_people_part_mask(&rgba16, w, h, part, AI_MASK_DIM, &model_manager)
            });
            let _ = tx.send(AiJobMsg::Done(Ok(AiJobResult::Mask {
                generated,
                custom_name: Some(custom_name),
                source: Some(rawr_core::AiMaskSource::People {
                    parts: vec![part],
                    person_index,
                }),
                replace_mask_id: None,
            })));
            ctx.request_repaint();
        });
    }

    pub(super) fn start_update_stale_ai_masks(&mut self, ctx: &Context) {
        if self.pending_ai.is_some() {
            return;
        }
        let work_items: Vec<(usize, Vec<(usize, rawr_core::AiMaskSource)>)> = self
            .recipe
            .masks
            .iter()
            .enumerate()
            .filter_map(|(m_idx, mask)| {
                let subs: Vec<(usize, rawr_core::AiMaskSource)> = mask
                    .sub_masks
                    .iter()
                    .enumerate()
                    .filter_map(|(s_idx, sm)| sm.ai_source().cloned().map(|src| (s_idx, src)))
                    .collect();
                if subs.is_empty() {
                    None
                } else {
                    Some((m_idx, subs))
                }
            })
            .collect();
        if work_items.is_empty() {
            for m in &mut self.recipe.masks {
                m.ai_stale = false;
            }
            return;
        }
        let Some((w, h, rgba16)) = self.readback_or_fallback_rgba16() else {
            return;
        };

        let (tx, rx) = mpsc::channel();
        self.pending_ai = Some(PendingAiJob {
            session_id: self.photo_session_id,
            target_path: self.selected.clone(),
            label: tr_format!("Updating {0} AI mask(s)...", work_items.len()),
            cancel_flag: None,
            rx,
        });
        self.develop_state.ai_busy_label = self.pending_ai.as_ref().map(|j| j.label.clone());
        self.develop_state.ai_can_cancel = false;
        let model_manager = self.develop_state.model_manager.clone();
        let ctx = ctx.clone();

        std::thread::spawn(move || {
            let start = std::time::Instant::now();
            let needs_people = work_items.iter().any(|(_, subs)| {
                subs.iter().any(|(_, src)| {
                    matches!(
                        src,
                        rawr_core::AiMaskSource::People {
                            person_index: Some(_),
                            ..
                        } | rawr_core::AiMaskSource::UnderEyes {
                            person_index: Some(_)
                        }
                    )
                })
            });
            let people = if needs_people {
                rawr_ai::detect_portrait_people(&rgba16, w, h, &model_manager)
            } else {
                Vec::new()
            };

            // Pre-batch all global All-People parts in ONE shared pass!
            let mut global_people_parts = Vec::new();
            for (_, subs) in &work_items {
                for (_, src) in subs {
                    match src {
                        rawr_core::AiMaskSource::People {
                            parts,
                            person_index: None,
                        } => {
                            for &p in parts {
                                if !global_people_parts.contains(&p) {
                                    global_people_parts.push(p);
                                }
                            }
                        }
                        rawr_core::AiMaskSource::UnderEyes { person_index: None } => {
                            for p in [PeopleMaskPart::Eyes, PeopleMaskPart::FaceSkin] {
                                if !global_people_parts.contains(&p) {
                                    global_people_parts.push(p);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            let global_people_map: std::collections::HashMap<PeopleMaskPart, GeneratedMask> =
                if global_people_parts.is_empty() {
                    std::collections::HashMap::new()
                } else {
                    rawr_ai::generate_people_parts_batch(
                        &rgba16,
                        w,
                        h,
                        &global_people_parts,
                        AI_MASK_DIM,
                        &model_manager,
                    )
                    .into_iter()
                    .collect()
                };

            let mut updates = Vec::with_capacity(work_items.len());
            for (m_idx, subs) in work_items {
                let mut sub_updates = Vec::with_capacity(subs.len());
                for (s_idx, src) in subs {
                    let generated = match &src {
                        rawr_core::AiMaskSource::People {
                            parts,
                            person_index: None,
                        } => {
                            let refs: Vec<&GeneratedMask> = parts
                                .iter()
                                .filter_map(|p| global_people_map.get(p))
                                .collect();
                            if !refs.is_empty() {
                                rawr_ai::union_generated_masks(&refs, "People")
                            } else {
                                rawr_ai::recompute_ai_mask_from_source(
                                    &rgba16,
                                    w,
                                    h,
                                    &src,
                                    &people,
                                    AI_MASK_DIM,
                                    &model_manager,
                                )
                            }
                        }
                        rawr_core::AiMaskSource::UnderEyes { person_index: None } => {
                            match (
                                global_people_map.get(&PeopleMaskPart::Eyes),
                                global_people_map.get(&PeopleMaskPart::FaceSkin),
                            ) {
                                (Some(eyes), Some(face)) => {
                                    rawr_ai::generate_under_eyes_mask(&rgba16, w, h, eyes, face)
                                }
                                _ => rawr_ai::recompute_ai_mask_from_source(
                                    &rgba16,
                                    w,
                                    h,
                                    &src,
                                    &people,
                                    AI_MASK_DIM,
                                    &model_manager,
                                ),
                            }
                        }
                        _ => rawr_ai::recompute_ai_mask_from_source(
                            &rgba16,
                            w,
                            h,
                            &src,
                            &people,
                            AI_MASK_DIM,
                            &model_manager,
                        ),
                    };
                    sub_updates.push((s_idx, generated));
                }
                updates.push((m_idx, sub_updates));
            }

            let elapsed_ms = start.elapsed().as_secs_f32() * 1000.0;
            let _ = tx.send(AiJobMsg::Done(Ok(AiJobResult::RecomputedMasks {
                updates,
                elapsed_ms,
            })));
            ctx.request_repaint();
        });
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
                    ..
                }) = mask.sub_masks.get_mut(s_idx)
                {
                    *width = generated.width;
                    *height = generated.height;
                    *alpha_r8 = generated.alpha_r8;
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
            self.commit_with_label(tr("Update AI Masks"));
            self.gpu_dirty = true;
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
        let Some((w, h, rgba16)) = self.readback_or_fallback_rgba16() else {
            self.error = Some(tr("No developed image available for AI Object selection.").into());
            return;
        };
        let (tx, rx) = mpsc::channel();
        self.pending_ai = Some(PendingAiJob {
            session_id: self.photo_session_id,
            target_path: self.selected.clone(),
            label: tr("Selecting AI Object...").to_owned(),
            cancel_flag: None,
            rx,
        });
        self.develop_state.ai_busy_label = self.pending_ai.as_ref().map(|j| j.label.clone());
        self.develop_state.ai_can_cancel = false;
        let model_manager = self.develop_state.model_manager.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let generated = rawr_ai::generate_object_box_mask(
                &rgba16,
                w,
                h,
                box_uv,
                AI_MASK_DIM,
                &model_manager,
            );
            let _ = tx.send(AiJobMsg::Done(Ok(AiJobResult::Mask {
                generated,
                custom_name: Some("AI Object".to_owned()),
                source: Some(rawr_core::AiMaskSource::ObjectBox { box_uv }),
                replace_mask_id: None,
            })));
            ctx.request_repaint();
        });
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
        if self.pending_ai.is_some() {
            return;
        }
        let Some((w, h, rgba16)) = self.readback_or_fallback_rgba16() else {
            self.error = Some(tr("No developed image available for AI Object selection.").into());
            return;
        };
        let (tx, rx) = mpsc::channel();
        self.pending_ai = Some(PendingAiJob {
            session_id: self.photo_session_id,
            target_path: self.selected.clone(),
            label: if replace_mask_id.is_some() {
                tr("Refining AI Object...").to_owned()
            } else {
                tr("Selecting AI Object...").to_owned()
            },
            cancel_flag: None,
            rx,
        });
        self.develop_state.ai_busy_label = self.pending_ai.as_ref().map(|j| j.label.clone());
        self.develop_state.ai_can_cancel = false;
        let model_manager = self.develop_state.model_manager.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let prompt = rawr_ai::ObjectPromptInput {
                box_uv,
                points: points.clone(),
                brush_strokes: brush_strokes.clone(),
            };
            let generated = rawr_ai::generate_object_prompt_mask(
                &rgba16,
                w,
                h,
                &prompt,
                AI_MASK_DIM,
                &model_manager,
            );
            let _ = tx.send(AiJobMsg::Done(Ok(AiJobResult::Mask {
                generated,
                custom_name: Some("AI Object".to_owned()),
                source: Some(rawr_core::AiMaskSource::ObjectPrompt {
                    box_uv,
                    points,
                    brush_strokes,
                }),
                replace_mask_id,
            })));
            ctx.request_repaint();
        });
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
        let engine_label = generated.engine_label.clone();
        let elapsed_ms = generated.elapsed_ms;
        let sub = generated.into_submask_with_source(MaskCombineOp::Add, source);

        if let Some(target_id) = replace_mask_id
            && let Some(idx) = self.recipe.masks.iter().position(|m| m.id == target_id)
        {
            let mask = &mut self.recipe.masks[idx];
            if let Some(slot) = mask
                .sub_masks
                .iter_mut()
                .find(|s| matches!(s, rawr_core::SubMask::Raster { .. }))
            {
                *slot = sub;
            } else {
                mask.sub_masks.insert(0, sub);
            }
            mask.ai_stale = false;
            self.develop_state.selected_mask = Some(idx);
            self.develop_state.active_submask = 0;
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
            self.commit();
            self.gpu_dirty = true;
            return;
        }

        if self.recipe.masks.len() >= MAX_LOCAL_MASKS {
            self.error = Some(tr_format!(
                "Maximum of {0} local masks reached.",
                MAX_LOCAL_MASKS
            ));
            return;
        }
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
        let mut next_num = idx + 1;
        while self
            .recipe
            .masks
            .iter()
            .any(|m| m.id == format!("mask_{next_num}"))
        {
            next_num += 1;
        }
        let mask_id = format!("mask_{next_num}");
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
        if is_object_source {
            self.active_object_prompt_mask_id = Some(mask_id);
            if !self.canvas.tool.is_ai_object_select() {
                self.canvas.tool = ActiveCanvasTool::PanZoom;
            }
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
        self.commit();
        self.gpu_dirty = true;
    }
}
