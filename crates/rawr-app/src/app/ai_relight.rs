//! Prepare scene depth once. Interactive light movement never starts an AI job.
use super::RawrApp;
use super::types::{AI_MASK_DIM, AiJobResult};
use crate::develop_panel::{ActiveCanvasTool, DevelopTab, RelightAction};
use crate::i18n::{engine_label, tr};
use egui::Context;
use rawr_ai::{AiMaskTarget, GeneratedMask};
use rawr_core::{GeometrySettings, RelightDepth, Relighting, SubMask, VirtualLight};
use std::sync::{Arc, Weak};

pub(super) struct RelightResult {
    action: RelightAction,
    geometry: GeometrySettings,
    image: Weak<rawr_decode::DecodedImage>,
    copy_id: Option<String>,
    previous: Option<Box<Relighting>>,
    generated: GeneratedMask,
}

impl RawrApp {
    fn existing_depth(&self) -> Option<RelightDepth> {
        let depth = self
            .recipe
            .masks
            .iter()
            .filter(|m| !m.ai_stale)
            .flat_map(|m| &m.sub_masks)
            .filter(|sub| sub.is_depth_map())
            .find_map(|sub| {
                let SubMask::Raster {
                    width,
                    height,
                    alpha_r8,
                    ..
                } = sub
                else {
                    return None;
                };
                RelightDepth::new(*width, *height, alpha_r8)
            });
        depth.or_else(|| {
            self.lens_blur_depth
                .as_ref()
                .filter(|(geometry, _)| geometry == &self.recipe.geometry)
                .map(|(_, map)| map.clone())
        })
    }

    pub(super) fn start_relight(&mut self, action: RelightAction, ctx: &Context) {
        if self.pending_ai.is_some() {
            return;
        }
        if matches!(action, RelightAction::Start(_))
            && let Some(depth) = self.existing_depth()
        {
            self.apply_relight(action, depth, ctx);
            return;
        }
        let Some(image) = self.decoded.as_ref().map(Arc::downgrade) else {
            self.error = Some(tr("No developed image available for AI masking.").into());
            return;
        };
        // Never feed an existing virtual shadow or Lens Blur heatmap back
        // into the estimator. Restore the preview as soon as the copy is queued.
        let previous = self.recipe.relight.clone();
        let blur = self.recipe.lens_blur.enabled;
        if let Some(scene) = self.recipe.relight.as_mut() {
            scene.enabled = false;
        }
        self.recipe.lens_blur.enabled = false;
        self.gpu_dirty |= blur || previous.is_some();
        let input = self.prepare_mask_input(rawr_gpu::AUTO_PROXY_MAX_DIM);
        self.recipe.lens_blur.enabled = blur;
        self.recipe.relight.clone_from(&previous);
        let Some(input) = input else {
            self.error = Some(tr("No developed image available for AI masking.").into());
            return;
        };
        let geometry = self.recipe.geometry.clone();
        let copy_id = self.sidecar.active_copy_id.clone();
        self.run_mask_job(
            ctx,
            input,
            tr_format!("Generating {0}...", tr("Depth Map")),
            move |w, h, rgba, models| {
                let generated = rawr_ai::generate_semantic_mask_with_models(
                    &rgba,
                    w,
                    h,
                    AiMaskTarget::Depth,
                    AI_MASK_DIM,
                    &models,
                );
                AiJobResult::RelightDepth(Box::new(RelightResult {
                    action,
                    geometry,
                    image,
                    copy_id,
                    previous,
                    generated,
                }))
            },
        );
    }

    pub(super) fn finish_relight(&mut self, result: RelightResult, ctx: &Context) {
        if self.recipe.geometry != result.geometry
            || self.sidecar.active_copy_id != result.copy_id
            || self.recipe.relight != result.previous
            || !self
                .decoded
                .as_ref()
                .is_some_and(|image| std::ptr::eq(Arc::as_ptr(image), result.image.as_ptr()))
        {
            self.status_banner = Some(format!("{} - {}", tr("3D Relighting"), tr("Cancelled")));
            return;
        }
        let g = result.generated;
        let Some(depth) = RelightDepth::new(g.width, g.height, g.alpha_r8) else {
            self.error = Some(tr("Invalid depth map").into());
            return;
        };
        self.apply_relight(result.action, depth, ctx);
        self.status_banner = Some(format!(
            "{} - {}",
            tr("AI Depth Ready"),
            engine_label(&g.engine_label)
        ));
    }

    fn apply_relight(&mut self, action: RelightAction, depth: RelightDepth, ctx: &Context) {
        let geometry = self.recipe.geometry.clone();
        match action {
            RelightAction::Start(style) if self.recipe.relight.is_none() => {
                self.recipe.relight = Some(Box::new(Relighting {
                    enabled: true,
                    geometry,
                    depth,
                    lights: vec![VirtualLight::preset(style)],
                }));
                if self.develop_state.active_tab == DevelopTab::Edit {
                    self.canvas.tool = ActiveCanvasTool::Relight(0);
                }
            }
            RelightAction::Refresh => {
                let Some(scene) = self.recipe.relight.as_mut() else {
                    return;
                };
                scene.geometry = geometry;
                scene.depth = depth;
            }
            _ => return,
        }
        self.error = None;
        self.commit_interactive_mask(ctx, Some(tr("3D Relighting")));
        self.gpu_dirty = true;
    }
}
