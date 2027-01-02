//! Capture the evaluated mask with the developed frame on the same GPU submission
//! sequence. The existing cancellable mask worker owns readback and analysis.
use super::{RawrApp, decode_gpu::MaskInput, types::AiJobResult};
use crate::compose_view::LiveMaskRequest;
use crate::develop_panel::{
    DevelopPanelOutput, DevelopTab,
    masks_inspector::{Inspection, inspect},
};
use crate::i18n::tr;
use crate::library_view::WorkspaceMode;
use egui::Context;
use rawr_core::{
    ComposeDocument, ComposeLayerMask, EditRecipe, MaskCombineOp, SubMask, mask_dependencies,
    mask_index,
};
use rawr_gpu::{HeadlessGpu, OverlayOptions, RawrGpuPipeline};

enum Goal {
    Inspect,
    Freeze { duplicate: bool },
    Compose(Option<LiveMaskRequest>),
}

enum Payload {
    Report(Inspection),
    Frozen { sub: SubMask, duplicate: bool },
    Compose(ComposeLayerMask, Option<LiveMaskRequest>),
}

pub(super) struct CaptureResult {
    revision: u64,
    id: String,
    payload: Payload,
}

impl RawrApp {
    pub(super) fn handle_mask_inspection(&mut self, out: &DevelopPanelOutput, ctx: &Context) {
        if let Some(idx) = out.inspect_mask {
            self.start_live_capture(idx, Goal::Inspect, ctx);
        } else if let Some((idx, duplicate)) = out.freeze_mask {
            self.start_live_capture(idx, Goal::Freeze { duplicate }, ctx);
        }
        if let Some(uv) = out.focus_issue {
            self.canvas.mask_issue = Some((uv, ctx.input(|i| i.time) + 2.));
            self.canvas
                .set_navigator_zoom(crate::develop_left_panel::NavigatorZoom::TwoToOne);
            self.canvas.pan_to_normalized(uv.into());
        }
    }

    pub(super) fn refresh_compose_masks(&mut self, ctx: &Context) {
        if self.decoded.is_none()
            || !self
                .compose
                .is_base_synced(self.selected.as_deref(), self.compose_base_revision)
        {
            return;
        }
        if let Some(id) = self
            .compose
            .sync_live_masks(&self.recipe.masks, self.pending_ai.is_some())
            && let Some(index) = mask_index(&self.recipe.masks, &id)
        {
            self.start_live_capture(index, Goal::Compose(None), ctx);
        }
    }

    pub(super) fn handle_compose_mask(&mut self, request: LiveMaskRequest, ctx: &Context) {
        match &request {
            LiveMaskRequest::CancelCapture => {
                if self.compose.live_masks.capturing {
                    self.cancel_ai_job();
                }
            }
            LiveMaskRequest::Edit(id) => {
                if let Some(index) = mask_index(&self.recipe.masks, id) {
                    self.set_mode(WorkspaceMode::Develop, ctx);
                    if self.mode != WorkspaceMode::Develop {
                        return;
                    }
                    self.develop_state.active_tab = DevelopTab::Masks;
                    self.develop_state.selected_mask = Some(index);
                    self.develop_state.active_submask = 0;
                    self.overlays.selected_mask_overlay = Some(index);
                    self.gpu_dirty = true;
                }
            }
            LiveMaskRequest::Attach { source, .. } => {
                if let Some(index) = mask_index(&self.recipe.masks, source) {
                    self.start_live_capture(index, Goal::Compose(Some(request)), ctx);
                }
            }
        }
    }

    fn start_live_capture(&mut self, index: usize, goal: Goal, ctx: &Context) {
        if self.pending_ai.is_some() || self.decoded.is_none() {
            return;
        }
        if self.gpu_dirty {
            self.render_image(false);
        }
        let masks = &self.recipe.masks;
        if index >= super::types::MAX_LOCAL_MASKS
            || !mask_dependencies(masks, index)
                .is_some_and(|deps| deps.into_iter().all(|i| !masks[i].ai_stale))
            || mask_index(masks, &masks[index].id) != Some(index)
        {
            self.error =
                Some(tr("Refresh stale masks and restore missing sources before capture.").into());
            return;
        }
        let id = masks[index].id.clone();
        let revision = self.compose_base_revision;
        let (limit, label) = match goal {
            Goal::Inspect => (1280, tr("Checking mask edges...")),
            Goal::Freeze { .. } => (rawr_core::MAX_MATTE_DIM, tr("Capturing mask...")),
            Goal::Compose(_) => (rawr_gpu::AUTO_PROXY_MAX_DIM, tr("Updating Develop mask...")),
        };
        let snapshot = self.render_state.as_ref().and_then(|rs| {
            let mut renderer = rs.renderer.write();
            let pipeline = renderer.callback_resources.get_mut::<RawrGpuPipeline>()?;
            pipeline.update_develop(
                &rs.device,
                &rs.queue,
                &self.recipe,
                OverlayOptions::capture(index),
            );
            let readback = pipeline.begin_mask_readback(&rs.device, &rs.queue, limit);
            pipeline.update_develop(&rs.device, &rs.queue, &self.recipe, self.overlays);
            readback
        });
        let Some(snapshot) = snapshot else {
            self.error =
                Some(tr("Mask capture unavailable. Load the photo in Develop and retry.").into());
            return;
        };
        let compose = matches!(goal, Goal::Compose(_));
        self.run_mask_job(
            ctx,
            MaskInput::coverage(snapshot),
            label.into(),
            move |w, h, rgba, _| {
                let alpha = || {
                    rgba.as_chunks::<4>()
                        .0
                        .iter()
                        .map(|p| ((u32::from(p[3]) + 128) / 257) as u8)
                        .collect()
                };
                let payload = match goal {
                    Goal::Inspect => Payload::Report(inspect(id.clone(), w, h, &rgba)),
                    Goal::Freeze { duplicate } => Payload::Frozen {
                        duplicate,
                        sub: SubMask::Raster {
                            label: tr("Detached selection").into(),
                            width: w,
                            height: h,
                            alpha_r8: alpha(),
                            op: MaskCombineOp::Add,
                            source: None,
                            subject_edges: None,
                            depth_selection: None,
                        },
                    },
                    Goal::Compose(req) => {
                        Payload::Compose(ComposeLayerMask::new(w, h, alpha()), req)
                    }
                };
                AiJobResult::LiveMask(Box::new(CaptureResult {
                    revision,
                    id,
                    payload,
                }))
            },
        );
        if compose {
            self.compose.live_masks.capturing = self.pending_ai.is_some();
        }
    }

    pub(super) fn finish_live_capture(&mut self, result: CaptureResult) {
        let CaptureResult {
            revision,
            id,
            payload,
        } = result;
        if self.compose_base_revision != revision || self.gpu_dirty {
            self.status_banner =
                Some(tr("The photo changed during mask capture. Try again.").into());
            return;
        }
        let Some(index) = mask_index(&self.recipe.masks, &id) else {
            return;
        };
        match payload {
            Payload::Report(report) => {
                self.status_banner = Some(tr_format!(
                    "Mask Inspector found {0} areas to review.",
                    report.issue_count()
                ));
                self.develop_state.inspection = Some(report);
            }
            Payload::Frozen { sub, duplicate } => {
                let target = if duplicate {
                    if self.recipe.masks.len() >= super::types::MAX_LOCAL_MASKS {
                        self.error = Some(tr("Mask limit reached.").into());
                        return;
                    }
                    let source = &self.recipe.masks[index];
                    self.recipe.masks.push(rawr_core::LocalMask {
                        id: rawr_core::LocalMask::fresh_id(),
                        name: tr_format!("{0} · Copy", source.name),
                        adjustments: source.adjustments.clone(),
                        ..Default::default()
                    });
                    self.recipe.masks.len() - 1
                } else {
                    index
                };
                let mask = &mut self.recipe.masks[target];
                mask.sub_masks = vec![sub];
                mask.sub_mask_inverted.clear();
                mask.raster_expand = 0.;
                mask.raster_feather = 0.;
                mask.inverted = false;
                mask.opacity = 1.;
                self.develop_state.selected_mask = Some(target);
                if self.overlays.selected_mask_overlay.is_some() {
                    self.overlays.selected_mask_overlay = Some(target);
                }
                self.develop_state.active_submask = 0;
                self.canvas.tool = crate::develop_panel::ActiveCanvasTool::PanZoom;
                self.commit_generated_mask(Some(if duplicate {
                    tr("Copy mask")
                } else {
                    tr("Detach live mask")
                }));
            }
            Payload::Compose(mask, request) => {
                if self.mode == WorkspaceMode::Compose {
                    self.compose.accept_live_mask(id, mask, request);
                }
            }
        }
    }

    pub(super) fn resolve_compose_masks(
        gpu: &mut Option<HeadlessGpu>,
        recipe: &EditRecipe,
        doc: &mut ComposeDocument,
    ) -> Result<(), String> {
        gpu.as_mut()
            .ok_or_else(|| tr("Full-resolution GPU renderer unavailable.").to_owned())?
            .resolve_live_masks(recipe, doc)
            .map_err(|err| tr_format!("Develop mask refresh failed: {0}", err))
    }
}
