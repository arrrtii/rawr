use super::RawrApp;
use super::types::{
    AI_MASK_DIM, ComposeAiTaskResult, ComposeGenFillMsg, ComposeGenFillOutcome,
    PendingComposeGenFill,
};
use crate::compose_view::{ComposeAiMaskKind, ComposeGenerativeFillRequest};
use crate::i18n::tr;
use egui::Context;
use rawr_ai::{AiError, AiMaskTarget, GenerativeFillRequest, PeopleMaskPart};
use rawr_core::{BuiltinSkyPreset, ComposeLayerMask};
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::Instant;

impl RawrApp {
    pub(super) fn start_compose_ai_mask(
        &mut self,
        layer_id: String,
        kind: ComposeAiMaskKind,
        ctx: &Context,
    ) {
        self.run_compose_detector(
            kind,
            ctx,
            tr_format!("Generating {0} mask...", tr(kind.label())),
            tr("No developed image available for Compose AI masking."),
            move |mask, engine_label, elapsed_ms| ComposeAiTaskResult::LayerMask {
                layer_id,
                kind,
                mask,
                engine_label,
                elapsed_ms,
            },
        );
    }

    pub(super) fn start_compose_ai_sky_replacement(
        &mut self,
        preset: BuiltinSkyPreset,
        ctx: &Context,
    ) {
        self.run_compose_detector(
            ComposeAiMaskKind::Sky,
            ctx,
            tr_format!("Generating AI Sky '{0}'...", tr(preset.label())),
            tr("No developed image available for AI Sky Replacement."),
            move |mask, engine_label, elapsed_ms| ComposeAiTaskResult::SkyReplacement {
                preset,
                mask,
                engine_label,
                elapsed_ms,
            },
        );
    }

    pub(super) fn start_compose_ai_selection(&mut self, kind: ComposeAiMaskKind, ctx: &Context) {
        self.run_compose_detector(
            kind,
            ctx,
            tr_format!("Generating {0} selection...", tr(kind.label())),
            tr("No developed image available for Compose AI selection."),
            move |mask, engine_label, elapsed_ms| ComposeAiTaskResult::AiSelection {
                kind,
                mask,
                engine_label,
                elapsed_ms,
            },
        );
    }

    fn run_compose_detector(
        &mut self,
        kind: ComposeAiMaskKind,
        ctx: &Context,
        status: String,
        unavailable: &'static str,
        complete: impl FnOnce(ComposeLayerMask, String, f32) -> ComposeAiTaskResult + Send + 'static,
    ) {
        if self.compose_ai_rx.is_some() {
            self.compose.status_note = Some(tr("AI mask task already running...").to_owned());
            return;
        }
        let max_edge = if kind == ComposeAiMaskKind::PeopleFace {
            4096
        } else {
            rawr_gpu::AUTO_PROXY_MAX_DIM
        };
        let input = self.prepare_mask_input(max_edge);
        // Documents without a decoded photo can still use their Compose base.
        let base = if input.is_none() {
            let Some((w, h, bytes)) = self.compose.base_rgba8_slice() else {
                self.error = Some(unavailable.into());
                return;
            };
            Some((w, h, bytes.to_owned()))
        } else {
            None
        };
        let (tx, rx) = mpsc::channel();
        self.compose_ai_rx = Some((self.photo_session_id, self.selected.clone(), rx));
        self.compose.status_note = Some(status);
        let models = self.develop_state.model_manager.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let pixels = input.and_then(|frame| frame.finish()).or_else(|| {
                base.map(|(w, h, bytes)| {
                    (
                        w,
                        h,
                        bytes.into_iter().map(|b| u16::from(b) * 257).collect(),
                    )
                })
            });
            let Some((w, h, rgba)) = pixels else {
                let _ = tx.send(ComposeAiTaskResult::Unavailable(unavailable.into()));
                ctx.request_repaint();
                return;
            };
            let semantic = |target| {
                rawr_ai::generate_semantic_mask_with_models(
                    &rgba,
                    w,
                    h,
                    target,
                    AI_MASK_DIM,
                    &models,
                )
            };
            let generated = match kind {
                ComposeAiMaskKind::Subject => semantic(AiMaskTarget::Subject),
                ComposeAiMaskKind::Sky => semantic(AiMaskTarget::Sky),
                ComposeAiMaskKind::Depth => semantic(AiMaskTarget::Depth),
                ComposeAiMaskKind::PeopleFace => rawr_ai::generate_people_part_mask(
                    &rgba,
                    w,
                    h,
                    PeopleMaskPart::FaceSkin,
                    AI_MASK_DIM,
                    &models,
                ),
            };
            let result = if kind == ComposeAiMaskKind::PeopleFace
                && generated.alpha_r8.iter().all(|&a| a == 0)
            {
                ComposeAiTaskResult::Unavailable(
                    tr("No distinct people detected in this photo.").into(),
                )
            } else {
                let mask =
                    ComposeLayerMask::new(generated.width, generated.height, generated.alpha_r8);
                complete(mask, generated.engine_label, generated.elapsed_ms)
            };
            let _ = tx.send(result);
            ctx.request_repaint();
        });
    }

    pub(super) fn start_compose_content_aware_fill(&mut self, ctx: &Context) {
        if self.compose_ai_rx.is_some() {
            self.compose.status_note = Some(tr("AI task already running...").to_owned());
            return;
        }
        let Some(sel) = self.compose.selection.clone() else {
            self.compose.status_note =
                Some(tr("Create a selection first to run Content-Aware Fill.").to_owned());
            return;
        };
        if sel.width == 0 || sel.height == 0 || sel.alpha_r8.is_empty() {
            self.compose.status_note =
                Some(tr("Create a selection first to run Content-Aware Fill.").to_owned());
            return;
        }
        let gpu_pair = self.render_state.as_ref().map(|rs| (&rs.device, &rs.queue));
        let Some((w, h, comp_rgba8)) = self.compose.current_uncropped_composite_rgba8(gpu_pair)
        else {
            self.error = Some(tr("No composite available for Content-Aware Fill.").into());
            return;
        };
        let rgba16_srgb: Vec<u16> = comp_rgba8.par_iter().map(|&b| u16::from(b) * 257).collect();
        let (tx, rx) = mpsc::channel();
        self.compose_ai_rx = Some((self.photo_session_id, self.selected.clone(), rx));
        self.compose.status_note = Some(tr("Running Content-Aware Fill...").to_owned());
        let model_manager = self.develop_state.model_manager.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let started = Instant::now();
            let result = rawr_ai::inpaint_object_removal(
                &rgba16_srgb,
                w,
                h,
                &sel.alpha_r8,
                sel.width,
                sel.height,
                &model_manager,
            );
            let filled_rgba8: Vec<u8> = result
                .rgba16_srgb
                .par_iter()
                .map(|&v| ((u32::from(v) * 255 + 32768) / 65535) as u8)
                .collect();
            let elapsed_ms = started.elapsed().as_secs_f32() * 1000.0;
            let _ = tx.send(ComposeAiTaskResult::ContentAwareFill {
                width: result.width,
                height: result.height,
                filled_rgba8,
                engine_label: result.engine_label,
                elapsed_ms,
            });
            ctx.request_repaint();
        });
    }

    pub(super) fn start_compose_generative_fill(
        &mut self,
        req: ComposeGenerativeFillRequest,
        ctx: &Context,
    ) {
        if self.compose_ai_rx.is_some() || self.pending_gen_fill.is_some() {
            self.compose.status_note = Some(tr("AI task already running...").to_owned());
            return;
        }
        let Some(sel) = self.compose.selection.clone() else {
            self.compose.status_note =
                Some(tr("Create a selection first to run Generative Fill.").to_owned());
            return;
        };
        if sel.width == 0 || sel.height == 0 || sel.alpha_r8.is_empty() {
            self.compose.status_note =
                Some(tr("Create a selection first to run Generative Fill.").to_owned());
            return;
        }
        let gpu_pair = self.render_state.as_ref().map(|rs| (&rs.device, &rs.queue));
        let Some((w, h, comp_rgba8)) = self.compose.current_uncropped_composite_rgba8(gpu_pair)
        else {
            self.error = Some(tr("No composite available for Generative Fill.").into());
            return;
        };
        let rgba16_srgb: Vec<u16> = comp_rgba8.par_iter().map(|&b| u16::from(b) * 257).collect();
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();
        self.pending_gen_fill = Some(PendingComposeGenFill {
            session_id: self.photo_session_id,
            target_path: self.selected.clone(),
            cancel_flag: Arc::clone(&cancel_flag),
            rx,
        });
        self.compose.gen_fill_running = true;
        self.compose.gen_fill_progress = Some(tr("Starting Generative Fill...").to_owned());
        self.compose.status_note = Some(tr("Running Generative Fill...").to_owned());

        let model_manager = self.develop_state.model_manager.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let started = Instant::now();
            let ai_req = GenerativeFillRequest {
                prompt: req.prompt.clone(),
                negative_prompt: req.negative_prompt.clone(),
                model_id: req.model_id,
                auto_select_model: req.auto_select_model,
                num_variations: req.num_variations,
                seed: req.seed,
                steps: req.steps,
                guidance_scale: req.guidance_scale,
            };
            let progress_tx = tx.clone();
            let progress_ctx = ctx.clone();
            let res = rawr_ai::generative_fill(
                &rgba16_srgb,
                w,
                h,
                &sel.alpha_r8,
                sel.width,
                sel.height,
                &ai_req,
                &model_manager,
                &cancel_flag,
                |p| {
                    let _ = progress_tx.send(ComposeGenFillMsg::Progress(p.stage));
                    progress_ctx.request_repaint();
                },
            );
            match res {
                Ok(gf) => {
                    let variants: Vec<(u64, Vec<u8>)> = gf
                        .variants
                        .into_iter()
                        .map(|v| {
                            let rgba8: Vec<u8> = v
                                .rgba16_srgb
                                .par_iter()
                                .map(|&px| ((u32::from(px) * 255 + 32768) / 65535) as u8)
                                .collect();
                            (v.seed, rgba8)
                        })
                        .collect();
                    let elapsed_ms = started.elapsed().as_secs_f32() * 1000.0;
                    let _ = tx.send(ComposeGenFillMsg::Done(Ok(ComposeGenFillOutcome {
                        prompt: req.prompt,
                        negative_prompt: req.negative_prompt,
                        steps: req.steps,
                        guidance_scale: req.guidance_scale,
                        width: gf.width,
                        height: gf.height,
                        variants,
                        engine_label: gf.engine_label,
                        elapsed_ms,
                    })));
                }
                Err(AiError::Cancelled) => {
                    let _ = tx.send(ComposeGenFillMsg::Cancelled);
                }
                Err(AiError::ContentBlocked(msg)) => {
                    let _ = tx.send(ComposeGenFillMsg::Done(Err(msg)));
                }
                Err(err) => {
                    let _ = tx.send(ComposeGenFillMsg::Done(Err(tr_format!(
                        "Generative Fill failed: {0}",
                        err
                    ))));
                }
            }
            ctx.request_repaint();
        });
    }

    pub(super) fn cancel_compose_generative_fill(&mut self) {
        if let Some(job) = &self.pending_gen_fill {
            job.cancel_flag.store(true, Ordering::Release);
            self.compose.gen_fill_progress = Some(tr("Cancelling...").to_owned());
            self.compose.status_note = Some(tr("Cancelling Generative Fill...").to_owned());
        }
    }
}
