//! Render the source for matting on a private GPU context. Neither readback
//! nor model loading holds the interactive renderer lock.
use super::RawrApp;
use super::types::{AiJobMsg, AiJobResult, PendingAiJob};
use crate::i18n::tr;
use egui::Context;
use rawr_ai::{AiError, ModelManager};
use rawr_core::{EditRecipe, LocalMask, SubMask, SubjectMatte};
use rawr_decode::DecodedImage;
use rawr_gpu::HeadlessGpu;
use rawr_optics::LensDatabase;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Weak, mpsc};

pub(super) struct MattingResult {
    pub(super) image: Weak<DecodedImage>,
    pub(super) recipe: EditRecipe,
    pub(super) mask: usize,
    pub(super) sub: usize,
    pub(super) matte: SubjectMatte,
    pub(super) cancel: Arc<AtomicBool>,
}

struct MattingTask {
    image: Arc<DecodedImage>,
    recipe: EditRecipe,
    mask: usize,
    sub: usize,
    models: ModelManager,
    lenses: Arc<LensDatabase>,
    cancel: Arc<AtomicBool>,
}

impl MattingTask {
    fn run(mut self, progress: impl FnMut(usize, usize)) -> Result<MattingResult, AiError> {
        if self.cancel.load(Ordering::Acquire) {
            return Err(AiError::Cancelled);
        }
        // Seed the strand pass from the original segmentation only. The
        // disabled component never applies local adjustments to model input.
        let masks = std::mem::take(&mut self.recipe.masks);
        let mut seed = masks[self.mask].sub_masks[self.sub].clone();
        if let SubMask::Raster { subject_edges, .. } = &mut seed {
            *subject_edges = Some(Box::default());
        }
        self.recipe.masks.push(LocalMask {
            sub_masks: vec![seed],
            enabled: false,
            ..Default::default()
        });
        let (w, h, rgba, strands) = {
            let mut gpu = HeadlessGpu::with_lens_db(self.lenses)
                .map_err(|e| AiError::Inference(e.to_string()))?;
            if self.cancel.load(Ordering::Acquire) {
                return Err(AiError::Cancelled);
            }
            let (w, h, rgba) = gpu
                .pipeline
                .render_matting_input(&gpu.device, &gpu.queue, &self.image, &self.recipe)
                .map_err(|e| AiError::Inference(e.to_string()))?;
            if self.cancel.load(Ordering::Acquire) {
                return Err(AiError::Cancelled);
            }
            let strands = gpu
                .pipeline
                .readback_matting_strands(&gpu.device, &gpu.queue)
                .map_err(|e| AiError::Inference(e.to_string()))?;
            (w, h, rgba, strands)
        };
        self.recipe.masks = masks;
        let matte = rawr_ai::matting::refine_subject_with_strands(
            &rgba,
            (w, h),
            &self.recipe.masks[self.mask].sub_masks[self.sub],
            Some(&strands),
            &self.models,
            &self.cancel,
            progress,
        )?;
        Ok(MattingResult {
            image: Arc::downgrade(&self.image),
            recipe: self.recipe,
            mask: self.mask,
            sub: self.sub,
            matte,
            cancel: self.cancel,
        })
    }
}

impl RawrApp {
    pub(super) fn start_matting(&mut self, mask: usize, sub: usize, ctx: &Context) {
        if self.pending_ai.is_some()
            || !self
                .recipe
                .masks
                .get(mask)
                .and_then(|m| m.sub_masks.get(sub))
                .is_some_and(SubMask::supports_subject_edges)
        {
            return;
        }
        let Some(image) = self.decoded.clone() else {
            self.error = Some(tr("No developed image available for AI masking.").into());
            return;
        };
        let cancel = Arc::new(AtomicBool::new(false));
        let task = MattingTask {
            image,
            recipe: self.recipe.clone(),
            mask,
            sub,
            models: self.develop_state.model_manager.clone(),
            lenses: Arc::clone(&self.lens_db),
            cancel: Arc::clone(&cancel),
        };
        let label = tr("AI Matting").to_owned();
        let name = label.clone();
        let ctx = ctx.clone();
        let (tx, rx) = mpsc::channel();
        if let Err(e) = std::thread::Builder::new()
            .name("rawr-subject-matting".into())
            .spawn(move || {
                let task_cancel = Arc::clone(&task.cancel);
                let result = task.run(|done, total| {
                    let _ = tx.send(AiJobMsg::Progress(format!("{name}  {done}/{total}")));
                    ctx.request_repaint();
                });
                let msg = match result {
                    _ if task_cancel.load(Ordering::Acquire) => AiJobMsg::Cancelled,
                    Ok(output) => AiJobMsg::Done(Ok(AiJobResult::Matte(Box::new(output)))),
                    Err(AiError::Cancelled) => AiJobMsg::Cancelled,
                    Err(e) => AiJobMsg::Done(Err(format!("{name} - {e}"))),
                };
                let _ = tx.send(msg);
                ctx.request_repaint();
            })
        {
            self.error = Some(format!("{label} - {e}"));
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

    pub(super) fn finish_matting(&mut self, result: MattingResult, ctx: &Context) {
        if result.cancel.load(Ordering::Acquire)
            || !self
                .decoded
                .as_ref()
                .is_some_and(|img| std::ptr::eq(Arc::as_ptr(img), result.image.as_ptr()))
            || self.recipe != result.recipe
        {
            self.status_banner = Some(format!("{} - {}", tr("AI Matting"), tr("Cancelled")));
            return;
        }
        let Some(SubMask::Raster { subject_edges, .. }) = self
            .recipe
            .masks
            .get_mut(result.mask)
            .and_then(|m| m.sub_masks.get_mut(result.sub))
            .filter(|s| s.supports_subject_edges())
        else {
            return;
        };
        let (w, h) = result.matte.dimensions();
        let edges = subject_edges.get_or_insert_with(|| {
            let mut edges = Box::<rawr_core::SubjectEdges>::default();
            edges.settings.recovery = 0.;
            edges
        });
        edges.matte = Some(result.matte);
        self.commit_interactive_mask(ctx, Some(tr("AI Matting")));
        self.gpu_dirty = true;
        self.status_banner = Some(format!("{}  {w}x{h}", tr("AI Matting")));
    }
}
