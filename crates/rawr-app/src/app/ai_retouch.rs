use super::RawrApp;
use super::types::{AI_MASK_DIM, AiJobMsg, AiJobResult, MAX_LOCAL_MASKS, PendingAiJob};
use crate::develop_panel::ActiveCanvasTool;
use crate::i18n::{engine_label as display_engine, tr};
use egui::Context;
use rawr_ai::{GeneratedMask, PeopleMaskPart};
use rawr_core::{LocalMask, MaskCombineOp};
use std::collections::HashSet;
use std::sync::mpsc;

impl RawrApp {
    pub(super) fn start_auto_retouch_preset(&mut self, preset_id: &str, ctx: &Context) {
        if self.pending_ai.is_some() {
            return;
        }
        let Some(preset) = rawr_core::find_auto_retouch_preset(preset_id) else {
            self.error = Some(tr_format!(
                "Unknown automatic retouch preset: {0}",
                preset_id
            ));
            return;
        };

        let replace_group = (preset.kind == rawr_core::AutoRetouchKind::AdaptivePortraitSuite)
            .then(|| rawr_core::ADAPTIVE_PORTRAIT_GROUP.to_owned());
        let remaining_existing = match &replace_group {
            Some(group) => self
                .recipe
                .masks
                .iter()
                .filter(|m| m.auto_group.as_deref() != Some(group.as_str()))
                .count(),
            None => self.recipe.masks.len(),
        };
        if remaining_existing >= MAX_LOCAL_MASKS {
            self.error = Some(tr_format!(
                "Maximum of {0} local masks reached.",
                MAX_LOCAL_MASKS
            ));
            return;
        }

        let Some((w, h, rgba16)) = self.readback_or_fallback_rgba16() else {
            self.error =
                Some(tr("No developed image available for Automatic Retouch masking.").into());
            return;
        };

        let strength = self.develop_state.retouch_strength.clamp(0.25, 1.50);
        let person_index = self.develop_state.selected_person;
        let person_box_uv = person_index.and_then(|idx| {
            self.develop_state
                .detected_people
                .iter()
                .find(|p| p.index == idx)
                .map(|p| p.face_box_uv)
        });
        let preset_name = tr(preset.name).to_owned();
        let (tx, rx) = mpsc::channel();
        self.pending_ai = Some(PendingAiJob {
            session_id: self.photo_session_id,
            target_path: self.selected.clone(),
            label: tr_format!("Auto Retouch: {0}...", preset_name),
            cancel_flag: None,
            rx,
        });
        self.develop_state.ai_busy_label = self.pending_ai.as_ref().map(|j| j.label.clone());
        self.develop_state.ai_can_cancel = false;
        let model_manager = self.develop_state.model_manager.clone();
        let ctx = ctx.clone();

        std::thread::spawn(move || {
            let start = std::time::Instant::now();
            let required_parts = preset.required_parts();
            let generated_vec = rawr_ai::generate_people_parts_batch_for_person(
                &rgba16,
                w,
                h,
                &required_parts,
                person_box_uv,
                AI_MASK_DIM,
                &model_manager,
            );
            let mut mask_map: std::collections::HashMap<PeopleMaskPart, GeneratedMask> =
                generated_vec.into_iter().collect();

            let engine_label = mask_map
                .values()
                .next()
                .map(|m| m.engine_label.clone())
                .unwrap_or_else(|| "Offline Portrait Engine".to_owned());

            let mut built_masks = Vec::with_capacity(preset.layers.len());
            let mut skipped_empty = Vec::new();

            for layer in &preset.layers {
                let combined = if layer.under_eyes {
                    match (
                        mask_map.get(&PeopleMaskPart::Eyes),
                        mask_map.get(&PeopleMaskPart::FaceSkin),
                    ) {
                        (Some(eyes), Some(face)) => {
                            rawr_ai::generate_under_eyes_mask(&rgba16, w, h, eyes, face)
                        }
                        _ => continue,
                    }
                } else {
                    let part_refs: Vec<&GeneratedMask> =
                        layer.parts.iter().filter_map(|p| mask_map.get(p)).collect();
                    if part_refs.is_empty() {
                        continue;
                    }
                    if part_refs.len() == 1 {
                        part_refs[0].clone()
                    } else {
                        rawr_ai::union_generated_masks(&part_refs, layer.name)
                    }
                };

                if layer.optional_if_empty {
                    let coverage = rawr_ai::mask_coverage_fraction(&combined.alpha_r8, 32);
                    if coverage < layer.min_coverage_fraction {
                        let feature = layer
                            .name
                            .split_once(": ")
                            .map_or(layer.name, |(_, name)| name);
                        skipped_empty.push(tr(feature).to_owned());
                        continue;
                    }
                }

                let ai_source = layer.to_ai_source(person_index);
                let sub = combined.into_submask_with_source(MaskCombineOp::Add, Some(ai_source));
                let scaled_adj = layer.adjustments.scaled(strength);
                let base_adjustments = replace_group.as_ref().map(|_| scaled_adj.clone());
                let layer_name = match person_index {
                    Some(idx) => format!("{} (P{})", layer.name, idx + 1),
                    None => layer.name.to_owned(),
                };
                built_masks.push(LocalMask {
                    id: String::new(),
                    name: layer_name,
                    enabled: true,
                    inverted: false,
                    opacity: layer.opacity,
                    sub_masks: vec![sub],
                    sub_mask_inverted: Vec::new(),
                    raster_feather: layer.raster_feather,
                    raster_expand: layer.raster_expand,
                    auto_group: replace_group.clone(),
                    ai_stale: false,
                    base_adjustments,
                    adjustments: scaled_adj,
                });
            }
            mask_map.clear();

            let elapsed_ms = start.elapsed().as_secs_f32() * 1000.0;
            let _ = tx.send(AiJobMsg::Done(Ok(AiJobResult::AutoRetouchBatch {
                preset_name,
                replace_group,
                masks: built_masks,
                skipped_empty,
                engine_label,
                elapsed_ms,
            })));
            ctx.request_repaint();
        });
    }

    pub(super) fn start_user_adaptive_preset(&mut self, preset_id: &str, ctx: &Context) {
        if self.pending_ai.is_some() {
            return;
        }
        let Some(preset) = self
            .develop_state
            .user_adaptive_presets
            .iter()
            .find(|p| p.id == preset_id)
            .cloned()
        else {
            self.error = Some(tr_format!("Unknown custom adaptive preset: {0}", preset_id));
            return;
        };
        let Some((w, h, rgba16)) = self.readback_or_fallback_rgba16() else {
            self.error =
                Some(tr("No developed image available for custom Adaptive Preset.").into());
            return;
        };

        let replace_group = (preset.kind == rawr_core::AutoRetouchKind::AdaptivePortraitSuite)
            .then(|| rawr_core::ADAPTIVE_PORTRAIT_GROUP.to_owned());
        let strength = self.develop_state.retouch_strength.clamp(0.25, 1.50);
        let preset_name = preset.name.clone();
        let (tx, rx) = mpsc::channel();
        self.pending_ai = Some(PendingAiJob {
            session_id: self.photo_session_id,
            target_path: self.selected.clone(),
            label: tr_format!("Adaptive Preset: {0}...", preset_name),
            cancel_flag: None,
            rx,
        });
        self.develop_state.ai_busy_label = self.pending_ai.as_ref().map(|j| j.label.clone());
        self.develop_state.ai_can_cancel = false;
        let model_manager = self.develop_state.model_manager.clone();
        let ctx = ctx.clone();

        std::thread::spawn(move || {
            let start = std::time::Instant::now();
            let needs_people = preset.layers.iter().any(|l| {
                matches!(
                    l.source,
                    rawr_core::AiMaskSource::People {
                        person_index: Some(_),
                        ..
                    } | rawr_core::AiMaskSource::UnderEyes {
                        person_index: Some(_)
                    }
                )
            });
            let people = if needs_people {
                rawr_ai::detect_portrait_people(&rgba16, w, h, &model_manager)
            } else {
                Vec::new()
            };

            let mut built_masks = Vec::with_capacity(preset.layers.len());
            let mut engine_label = "Adaptive AI Engine".to_owned();
            for layer in &preset.layers {
                let generated = rawr_ai::recompute_ai_mask_from_source(
                    &rgba16,
                    w,
                    h,
                    &layer.source,
                    &people,
                    AI_MASK_DIM,
                    &model_manager,
                );
                engine_label = generated.engine_label.clone();
                let sub = generated
                    .into_submask_with_source(MaskCombineOp::Add, Some(layer.source.clone()));
                let scaled_adj = layer.adjustments.scaled(strength);
                let base_adjustments = replace_group.as_ref().map(|_| scaled_adj.clone());
                built_masks.push(LocalMask {
                    id: String::new(),
                    name: layer.name.clone(),
                    enabled: true,
                    inverted: layer.inverted,
                    opacity: layer.opacity,
                    sub_masks: vec![sub],
                    sub_mask_inverted: Vec::new(),
                    raster_feather: layer.raster_feather,
                    raster_expand: layer.raster_expand,
                    auto_group: replace_group.clone(),
                    ai_stale: false,
                    base_adjustments,
                    adjustments: scaled_adj,
                });
            }

            let elapsed_ms = start.elapsed().as_secs_f32() * 1000.0;
            let _ = tx.send(AiJobMsg::Done(Ok(AiJobResult::AutoRetouchBatch {
                preset_name,
                replace_group,
                masks: built_masks,
                skipped_empty: Vec::new(),
                engine_label,
                elapsed_ms,
            })));
            ctx.request_repaint();
        });
    }

    pub(super) fn start_scan_portrait_people(&mut self, ctx: &Context) {
        self.start_scan_portrait_people_inner(false, ctx);
    }

    pub(super) fn start_scan_portrait_people_inner(&mut self, silent: bool, ctx: &Context) {
        if silent {
            if self.pending_people_scan.is_some() {
                return;
            }
        } else if self.pending_ai.is_some() {
            return;
        }
        let Some((w, h, rgba16)) = self.readback_or_fallback_rgba16() else {
            if !silent {
                self.error = Some(tr("No developed image available to scan people.").into());
            }
            return;
        };
        self.develop_state.people_scanned_for_photo = true;
        let model_manager = self.develop_state.model_manager.clone();
        let ctx = ctx.clone();
        if silent {
            let (tx, rx) = mpsc::channel();
            self.pending_people_scan = Some((self.photo_session_id, self.selected.clone(), rx));
            std::thread::spawn(move || {
                let people = rawr_ai::detect_portrait_people(&rgba16, w, h, &model_manager);
                let _ = tx.send(people);
                ctx.request_repaint();
            });
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.pending_ai = Some(PendingAiJob {
            session_id: self.photo_session_id,
            target_path: self.selected.clone(),
            label: tr("Scanning portrait people...").to_owned(),
            cancel_flag: None,
            rx,
        });
        self.develop_state.ai_busy_label = self.pending_ai.as_ref().map(|j| j.label.clone());
        self.develop_state.ai_can_cancel = false;
        std::thread::spawn(move || {
            let people = rawr_ai::detect_portrait_people(&rgba16, w, h, &model_manager);
            let _ = tx.send(AiJobMsg::Done(Ok(AiJobResult::DetectedPeople {
                people,
                silent: false,
            })));
            ctx.request_repaint();
        });
    }

    pub(super) fn apply_detected_portrait_people(
        &mut self,
        people: Vec<rawr_ai::DetectedPerson>,
        silent: bool,
        ctx: &Context,
    ) {
        let count = people.len();
        self.develop_state.detected_people = people
            .into_iter()
            .map(|p| {
                let thumb = if p.thumb_w > 0
                    && p.thumb_h > 0
                    && p.thumb_rgba8.len() == (p.thumb_w * p.thumb_h * 4) as usize
                {
                    let img = egui::ColorImage::from_rgba_unmultiplied(
                        [p.thumb_w as usize, p.thumb_h as usize],
                        &p.thumb_rgba8,
                    );
                    Some(ctx.load_texture(
                        format!("portrait_person_{}", p.index),
                        img,
                        egui::TextureOptions::LINEAR,
                    ))
                } else {
                    None
                };
                crate::develop_panel::DetectedPersonUi {
                    index: p.index,
                    face_box_uv: p.face_box_uv,
                    thumb,
                }
            })
            .collect();
        self.develop_state.selected_person = None;
        if !silent {
            self.error = None;
            self.status_banner = Some(if count == 0 {
                tr("No distinct people detected in this photo.").to_owned()
            } else {
                tr_format!(
                    "Detected {0} people - pick All People or P1..P{1} to target masks.",
                    count,
                    count
                )
            });
        }
    }

    pub(super) fn start_auto_blemish_spots(&mut self, ctx: &Context) {
        if self.pending_ai.is_some() {
            return;
        }
        const MAX_SPOTS_LIMIT: usize = 32;
        let remaining = MAX_SPOTS_LIMIT.saturating_sub(self.recipe.spots.len());
        if remaining == 0 {
            self.error = Some(tr("Maximum of 32 Spot Heal patches reached.").into());
            return;
        }
        let Some((w, h, rgba16)) = self.readback_or_fallback_rgba16() else {
            self.error =
                Some(tr("No developed image available for Auto Blemish detection.").into());
            return;
        };
        let person_box_uv = self.develop_state.selected_person.and_then(|idx| {
            self.develop_state
                .detected_people
                .iter()
                .find(|p| p.index == idx)
                .map(|p| p.face_box_uv)
        });
        let max_new = remaining.min(16);
        let (tx, rx) = mpsc::channel();
        self.pending_ai = Some(PendingAiJob {
            session_id: self.photo_session_id,
            target_path: self.selected.clone(),
            label: tr("Detecting face blemishes...").to_owned(),
            cancel_flag: None,
            rx,
        });
        self.develop_state.ai_busy_label = self.pending_ai.as_ref().map(|j| j.label.clone());
        self.develop_state.ai_can_cancel = false;
        let model_manager = self.develop_state.model_manager.clone();
        let ctx = ctx.clone();

        std::thread::spawn(move || {
            let start = std::time::Instant::now();
            let batch = rawr_ai::generate_people_parts_batch_for_person(
                &rgba16,
                w,
                h,
                &[PeopleMaskPart::FaceSkin],
                person_box_uv,
                AI_MASK_DIM,
                &model_manager,
            );
            let spots = batch
                .first()
                .map(|(_, face_mask)| {
                    rawr_ai::detect_face_blemish_spots(&rgba16, w, h, face_mask, max_new)
                })
                .unwrap_or_default();
            let elapsed_ms = start.elapsed().as_secs_f32() * 1000.0;
            let _ = tx.send(AiJobMsg::Done(Ok(AiJobResult::AutoBlemishSpots {
                spots,
                elapsed_ms,
            })));
            ctx.request_repaint();
        });
    }

    pub(super) fn apply_auto_blemish_spots(
        &mut self,
        spots: Vec<rawr_core::SpotPatch>,
        elapsed_ms: f32,
    ) {
        const MAX_SPOTS_LIMIT: usize = 32;
        if spots.is_empty() {
            self.error = None;
            self.status_banner = Some(tr_format!(
                "Auto Blemishes: skin looks clean (0 discrete blemishes found in {0} ms).",
                format_args!("{:.0}", elapsed_ms)
            ));
            return;
        }
        let mut added = 0usize;
        for mut spot in spots {
            if self.recipe.spots.len() >= MAX_SPOTS_LIMIT {
                break;
            }
            spot.id = format!("auto_blemish_{}", self.recipe.spots.len() + 1);
            self.recipe.spots.push(spot);
            added += 1;
        }
        if added > 0 {
            self.error = None;
            self.status_banner = Some(tr_format!(
                "Auto Blemishes: healed {0} face spot(s) in {1} ms (editable in Heal tab).",
                added,
                format_args!("{:.0}", elapsed_ms)
            ));
            self.commit_with_label(tr("Auto-Heal Face Blemishes"));
            self.gpu_dirty = true;
        }
    }

    pub(super) fn apply_suite_amount(&mut self, commit: bool) {
        let amt = self.develop_state.suite_amount.clamp(0.0, 2.0);
        let mut touched = false;
        for mask in &mut self.recipe.masks {
            if mask.auto_group.as_deref() == Some(rawr_core::ADAPTIVE_PORTRAIT_GROUP) {
                mask.rescale_from_base(amt);
                touched = true;
            }
        }
        if touched {
            self.gpu_dirty = true;
            if commit {
                let pct = (amt * 100.0).round();
                self.commit_with_label(tr_format!(
                    "Adaptive Portrait Amount ({0}%)",
                    format_args!("{:.0}", pct)
                ));
            }
        }
    }

    pub(super) fn save_user_adaptive_preset_action(&mut self, name: String) {
        let Some(preset) = rawr_core::UserAdaptivePreset::from_recipe_masks(
            name.clone(),
            "Adaptive: User".to_owned(),
            &self.recipe.masks,
        ) else {
            self.error =
                Some(tr("No enabled semantic AI masks to save as an Adaptive Preset.").into());
            return;
        };
        let mut list = rawr_core::load_user_adaptive_presets(&self.presets_dir);
        list.retain(|p| p.id != preset.id);
        list.push(preset);
        match rawr_core::save_user_adaptive_presets(&self.presets_dir, &list) {
            Ok(()) => {
                self.develop_state.user_adaptive_presets = list;
                self.error = None;
                self.status_banner =
                    Some(tr_format!("Saved custom Adaptive Preset \"{0}\".", name));
            }
            Err(e) => {
                self.error = Some(tr_format!("Failed to save Adaptive Preset: {0}", e));
            }
        }
    }

    pub(super) fn delete_user_adaptive_preset_action(&mut self, id: &str) {
        let mut list = rawr_core::load_user_adaptive_presets(&self.presets_dir);
        let before = list.len();
        list.retain(|p| p.id != id);
        if list.len() != before {
            match rawr_core::save_user_adaptive_presets(&self.presets_dir, &list) {
                Ok(()) => {
                    self.develop_state.user_adaptive_presets = list;
                    self.error = None;
                    self.status_banner = Some(tr("Deleted custom Adaptive Preset.").to_owned());
                }
                Err(e) => {
                    self.error = Some(tr_format!("Failed to delete Adaptive Preset: {0}", e));
                }
            }
        }
    }

    pub(super) fn apply_auto_retouch_batch(
        &mut self,
        preset_name: &str,
        replace_group: Option<&str>,
        masks: Vec<LocalMask>,
        skipped_empty: &[String],
        engine_label: &str,
        elapsed_ms: f32,
    ) {
        if let Some(group) = replace_group {
            self.recipe
                .masks
                .retain(|m| m.auto_group.as_deref() != Some(group));
            self.develop_state.suite_amount = 1.0;
        }

        let first_added_idx = self.recipe.masks.len();
        let mut used_ids: HashSet<String> =
            self.recipe.masks.iter().map(|m| m.id.clone()).collect();
        let mut id_seq = self.recipe.masks.len() + 1;
        let mut added_count = 0usize;
        let mut dropped_for_limit = 0usize;

        for mut mask in masks {
            if self.recipe.masks.len() >= MAX_LOCAL_MASKS {
                dropped_for_limit += 1;
                continue;
            }
            let base_name = mask.name.clone();
            let existing = self
                .recipe
                .masks
                .iter()
                .filter(|m| m.name == base_name || m.name.starts_with(&format!("{base_name} ")))
                .count();
            if existing > 0 {
                mask.name = format!("{base_name} {}", existing + 1);
            }
            let unique_id = loop {
                let candidate = format!("mask_retouch_{id_seq}_{}", added_count + 1);
                id_seq += 1;
                if used_ids.insert(candidate.clone()) {
                    break candidate;
                }
            };
            mask.id = unique_id;
            self.recipe.masks.push(mask);
            added_count += 1;
        }

        if added_count > 0 {
            self.develop_state.selected_mask = Some(first_added_idx);
            self.develop_state.active_submask = 0;
            self.canvas.tool = ActiveCanvasTool::PanZoom;
            // Keep ruby overlay off so the retouched face/skin improvement is immediately visible;
            // user can press 'O' anytime to inspect the mask region.
            self.overlays.selected_mask_overlay = None;
            self.error = None;

            let mut msg = tr_format!(
                "{0}: {1} retouch mask(s) in {2} ms ({3})",
                preset_name,
                added_count,
                format_args!("{:.0}", elapsed_ms),
                display_engine(engine_label)
            );
            if !skipped_empty.is_empty() {
                msg.push_str(&tr_format!(
                    " | skipped empty: {0}",
                    skipped_empty.join(", ")
                ));
            }
            if dropped_for_limit > 0 {
                msg.push_str(&tr_format!(
                    " | {0} omitted ({1} mask limit)",
                    dropped_for_limit,
                    MAX_LOCAL_MASKS
                ));
            }
            self.status_banner = Some(msg);
            self.commit_with_label(tr_format!("Auto Retouch: {0}", preset_name));
            self.gpu_dirty = true;
        } else {
            self.error = None;
            self.status_banner = Some(tr_format!(
                "{0}: no visible portrait features detected to mask.",
                preset_name
            ));
        }
    }
}
