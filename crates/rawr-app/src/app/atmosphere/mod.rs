//! Depth-Aware Atmosphere: reuses or generates an AI depth map, renders a live
//! Develop-consistent preview on a cancellable background worker, and commits
//! editable Develop local masks through the normal undoable app path.

mod canvas;
mod engine;
mod filters;
mod panel;
mod preview;
mod settings;
#[cfg(test)]
mod tests;

use super::{
    RawrApp,
    decode_gpu::MaskInput,
    types::{AI_MASK_DIM, ActiveWorkerGuard},
};
use crate::{
    develop_panel::DevelopTab,
    i18n::{engine_label, tr},
    library_view::WorkspaceMode,
};
use egui::{Context, TextureOptions};
use rawr_ai::{AiMaskTarget, ModelManager};
use rawr_core::{GeometrySettings, LocalMask, RelightDepth, SubMask, mask_dependencies};
use rawr_decode::DecodedImage;
use settings::{Settings, count_rasters, replaceable_atmosphere_indices, slot_budget};
use std::sync::{
    Arc, Weak,
    atomic::{AtomicBool, Ordering},
    mpsc,
};
use std::time::Duration;

struct DepthCache {
    photo_session_id: u64,
    image: Weak<DecodedImage>,
    geometry: GeometrySettings,
    depth: RelightDepth,
    source_label: String,
}

impl DepthCache {
    fn matches(
        &self,
        photo_session_id: u64,
        decoded: Option<&Arc<DecodedImage>>,
        geometry: &GeometrySettings,
    ) -> bool {
        self.photo_session_id == photo_session_id
            && &self.geometry == geometry
            && decoded.is_some_and(|img| std::ptr::eq(Arc::as_ptr(img), self.image.as_ptr()))
    }
}

enum Request {
    Preview { settings: Settings, moving: bool },
    RebuildDepth(Settings),
    Apply(Settings),
}

enum Update {
    Status(String),
    DepthReady {
        depth: RelightDepth,
        source_label: String,
        sampled_start: f32,
    },
    Preview(egui::ColorImage),
    Masks(Vec<LocalMask>),
    Failed(String),
}

#[derive(Default)]
pub(super) struct Atmosphere {
    session: Option<Box<Session>>,
    cached_depth: Option<DepthCache>,
}

impl Atmosphere {
    pub(super) fn is_open(&self) -> bool {
        self.session.is_some()
    }

    pub(super) fn cancel(&mut self) {
        self.session = None;
    }
}

struct Session {
    photo: u64,
    revision: u64,
    geometry: GeometrySettings,
    image: Weak<DecodedImage>,
    replace_existing: bool,
    cancel: Arc<AtomicBool>,
    send: mpsc::SyncSender<Request>,
    receive: mpsc::Receiver<Update>,
    panel: panel::Panel,
    depth: Option<RelightDepth>,
    depth_initialized: bool,
    submitted: Settings,
    moving: bool,
    pending: bool,
    rebuilding_depth: bool,
    rebuild_requested: bool,
    applying: bool,
}

impl Drop for Session {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
    }
}

impl Session {
    fn dispatch(&mut self, moving: bool) -> Result<(), mpsc::TrySendError<Request>> {
        let refresh = self.submitted != self.panel.settings || (self.moving && !moving);
        if self.pending || !(self.applying || self.rebuild_requested || refresh) {
            return Ok(());
        }
        self.submitted = self.panel.settings;
        self.moving = moving;
        let request = if self.applying {
            Request::Apply(self.submitted)
        } else if self.rebuild_requested {
            self.rebuild_requested = false;
            Request::RebuildDepth(self.submitted)
        } else {
            Request::Preview {
                settings: self.submitted,
                moving,
            }
        };
        self.send.try_send(request)?;
        self.pending = true;
        Ok(())
    }
}

struct WorkerArgs {
    input: MaskInput,
    initial_depth: Option<(RelightDepth, String)>,
    models: ModelManager,
    initial_settings: Settings,
    requests: mpsc::Receiver<Request>,
    results: mpsc::SyncSender<Update>,
    ctx: Context,
    cancel: Arc<AtomicBool>,
}

fn estimate_depth(
    w: u32,
    h: u32,
    rgba: &[u16],
    models: &ModelManager,
    results: &mpsc::SyncSender<Update>,
    ctx: &Context,
    cancel: &AtomicBool,
) -> Option<(RelightDepth, String)> {
    let _ = results.send(Update::Status(tr("Estimating scene depth...").to_owned()));
    ctx.request_repaint();
    if cancel.load(Ordering::Acquire) {
        return None;
    }
    let generated = rawr_ai::generate_semantic_mask_with_models(
        rgba,
        w,
        h,
        AiMaskTarget::Depth,
        AI_MASK_DIM,
        models,
    );
    if cancel.load(Ordering::Acquire) {
        return None;
    }
    let depth = RelightDepth::new(generated.width, generated.height, generated.alpha_r8)?;
    let label = engine_label(&generated.engine_label);
    Some((depth, label))
}

fn worker(args: WorkerArgs) -> Option<()> {
    let WorkerArgs {
        input,
        initial_depth,
        models,
        mut initial_settings,
        requests,
        results,
        ctx,
        cancel,
    } = args;

    let (w, h, rgba) = input.finish()?;
    if cancel.load(Ordering::Acquire) {
        return Some(());
    }
    let image = engine::Frame::read(w, h, &rgba, &cancel)?;
    let preview_frame = image.preview_frame(&cancel)?;

    let (mut relight_depth, mut source_label) = match initial_depth {
        Some(existing) => existing,
        None => estimate_depth(w, h, &rgba, &models, &results, &ctx, &cancel)?,
    };

    let mut depth_full = image.align_depth(&relight_depth, &cancel)?;
    let mut depth_preview = preview_frame.align_depth(&relight_depth, &cancel)?;
    let sampled_start =
        filters::sample_relight_distance(&relight_depth, initial_settings.fog_start_uv);
    initial_settings.fog_start_depth = sampled_start;

    if results
        .send(Update::DepthReady {
            depth: relight_depth.clone(),
            source_label: source_label.clone(),
            sampled_start,
        })
        .is_err()
    {
        return Some(());
    }
    ctx.request_repaint();

    let mut request = Request::Preview {
        settings: initial_settings,
        moving: false,
    };
    loop {
        if cancel.load(Ordering::Acquire) {
            return Some(());
        }
        match request {
            Request::Preview { settings, moving } => {
                let (frame, aligned) = if moving {
                    (&preview_frame, &depth_preview)
                } else {
                    (&image, &depth_full)
                };
                let rendered =
                    preview::render_preview(frame, aligned, &settings, !moving, &cancel)?;
                if results.send(Update::Preview(rendered)).is_err() {
                    return Some(());
                }
                ctx.request_repaint();
            }
            Request::RebuildDepth(mut settings) => {
                let (next_depth, next_label) =
                    estimate_depth(w, h, &rgba, &models, &results, &ctx, &cancel)?;
                relight_depth = next_depth;
                source_label = next_label;
                depth_full = image.align_depth(&relight_depth, &cancel)?;
                depth_preview = preview_frame.align_depth(&relight_depth, &cancel)?;
                let fresh_start =
                    filters::sample_relight_distance(&relight_depth, settings.fog_start_uv);
                settings.fog_start_depth = fresh_start;
                if results
                    .send(Update::DepthReady {
                        depth: relight_depth.clone(),
                        source_label: source_label.clone(),
                        sampled_start: fresh_start,
                    })
                    .is_err()
                {
                    return Some(());
                }
                let rendered =
                    preview::render_preview(&image, &depth_full, &settings, true, &cancel)?;
                if results.send(Update::Preview(rendered)).is_err() {
                    return Some(());
                }
                ctx.request_repaint();
            }
            Request::Apply(settings) => {
                let (masks, _fields) = image.build_masks(&depth_full, &settings, true, &cancel)?;
                if masks.is_empty() {
                    let _ = results.send(Update::Failed(
                        tr("Atmosphere settings produced no visible mask coverage.").to_owned(),
                    ));
                    ctx.request_repaint();
                    return Some(());
                }
                let _ = results.send(Update::Masks(masks));
                ctx.request_repaint();
                return Some(());
            }
        }
        let Ok(next) = requests.recv() else {
            return Some(());
        };
        request = next;
    }
}

impl RawrApp {
    fn existing_atmosphere_depth(&self) -> Option<(RelightDepth, String)> {
        let from_mask = self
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
            })
            .map(|d| (d, tr("Existing AI Depth mask").to_owned()));
        if from_mask.is_some() {
            return from_mask;
        }
        if let Some(scene) = &self.recipe.relight
            && scene.geometry == self.recipe.geometry
        {
            return Some((
                scene.depth.clone(),
                tr("Existing 3D Relighting depth").to_owned(),
            ));
        }
        if let Some((geometry, depth)) = &self.lens_blur_depth
            && geometry == &self.recipe.geometry
        {
            return Some((depth.clone(), tr("Existing Lens Blur depth").to_owned()));
        }
        if let Some(cache) = &self.atmosphere.cached_depth
            && cache.matches(
                self.photo_session_id,
                self.decoded.as_ref(),
                &self.recipe.geometry,
            )
        {
            return Some((cache.depth.clone(), cache.source_label.clone()));
        }
        None
    }

    pub(super) fn open_atmosphere(&mut self, ctx: &Context) {
        if self.atmosphere.is_open()
            || self.any_modal_open()
            || self.pending_ai.is_some()
            || self.relocation_busy()
            || self.mode != WorkspaceMode::Develop
        {
            return;
        }
        let replaceable = replaceable_atmosphere_indices(&self.recipe);
        let replace_existing = !replaceable.is_empty();
        let budget = slot_budget(&self.recipe, replace_existing);
        if budget.free_masks == 0 || budget.free_rasters == 0 {
            self.error = Some(tr("Not enough free mask slots. No changes were made.").into());
            return;
        }
        let Some(image_weak) = self.decoded.as_ref().map(Arc::downgrade) else {
            self.error =
                Some(tr("No developed image available for Depth-Aware Atmosphere.").into());
            return;
        };

        // Temporarily hide replaceable atmosphere masks while queuing the clean snapshot
        // so reopening Atmosphere never stacks fog on top of a previous atmosphere pass.
        let mut hidden: Vec<usize> = Vec::new();
        for &idx in &replaceable {
            if let Some(mask) = self.recipe.masks.get_mut(idx)
                && mask.enabled
            {
                hidden.push(idx);
                mask.enabled = false;
            }
        }
        if !hidden.is_empty() {
            self.gpu_dirty = true;
        }
        let input = self.prepare_mask_input(AI_MASK_DIM);
        for &idx in &hidden {
            if let Some(mask) = self.recipe.masks.get_mut(idx) {
                mask.enabled = true;
            }
        }
        if !hidden.is_empty() {
            self.gpu_dirty = true;
        }

        let Some(input) = input else {
            self.error =
                Some(tr("No developed image available for Depth-Aware Atmosphere.").into());
            return;
        };

        let initial_depth = self.existing_atmosphere_depth();
        let initial_settings = Settings::default();
        let (send, requests) = mpsc::sync_channel(1);
        let (results, receive) = mpsc::sync_channel(4);
        let cancel = Arc::new(AtomicBool::new(false));
        let worker_cancel = cancel.clone();
        let worker_ctx = ctx.clone();
        let models = self.develop_state.model_manager.clone();
        let guard = ActiveWorkerGuard::acquire(&self.active_photo_workers);

        let started = std::thread::Builder::new()
            .name("rawr-atmosphere".into())
            .spawn(move || {
                let _guard = guard;
                let failed_msg =
                    tr("Depth-Aware Atmosphere failed. No changes were made.").to_owned();
                let res_tx = results.clone();
                let done = worker(WorkerArgs {
                    input,
                    initial_depth,
                    models,
                    initial_settings,
                    requests,
                    results,
                    ctx: worker_ctx.clone(),
                    cancel: worker_cancel.clone(),
                });
                if done.is_none() && !worker_cancel.load(Ordering::Acquire) {
                    let _ = res_tx.send(Update::Failed(failed_msg));
                    worker_ctx.request_repaint();
                }
            });
        if let Err(err) = started {
            self.error = Some(tr_format!(
                "Could not start Depth-Aware Atmosphere ({0}).",
                err
            ));
            return;
        }

        self.atmosphere.session = Some(Box::new(Session {
            photo: self.photo_session_id,
            revision: self.compose_base_revision,
            geometry: self.recipe.geometry.clone(),
            image: image_weak,
            replace_existing,
            cancel,
            send,
            receive,
            panel: panel::Panel::default(),
            depth: None,
            depth_initialized: false,
            submitted: initial_settings,
            moving: false,
            pending: true,
            rebuilding_depth: false,
            rebuild_requested: false,
            applying: false,
        }));
        ctx.request_repaint();
    }

    pub(super) fn show_atmosphere(&mut self, ctx: &Context) {
        let Some(mut session) = self.atmosphere.session.take() else {
            return;
        };
        let same_decoded = self
            .decoded
            .as_ref()
            .is_some_and(|img| std::ptr::eq(Arc::as_ptr(img), session.image.as_ptr()));
        if session.photo != self.photo_session_id
            || session.revision != self.compose_base_revision
            || session.geometry != self.recipe.geometry
            || self.mode != WorkspaceMode::Develop
            || !same_decoded
        {
            self.status_banner =
                Some(tr("Photo changed. Start Depth-Aware Atmosphere again.").into());
            return;
        }

        let fail = || tr("Depth-Aware Atmosphere failed. No changes were made.").to_owned();
        loop {
            match session.receive.try_recv() {
                Ok(Update::Status(label)) => {
                    session.panel.busy_label = Some(label);
                }
                Ok(Update::DepthReady {
                    depth,
                    source_label,
                    sampled_start,
                }) => {
                    session.depth = Some(depth.clone());
                    session.panel.depth_source = Some(source_label.clone());
                    if !session.depth_initialized || session.rebuilding_depth {
                        session.panel.settings.fog_start_depth = sampled_start;
                        session.submitted.fog_start_depth = sampled_start;
                    }
                    session.depth_initialized = true;
                    session.rebuilding_depth = false;
                    self.atmosphere.cached_depth = Some(DepthCache {
                        photo_session_id: self.photo_session_id,
                        image: session.image.clone(),
                        geometry: session.geometry.clone(),
                        depth,
                        source_label,
                    });
                }
                Ok(Update::Preview(image)) => {
                    if let Some(texture) = &mut session.panel.image {
                        texture.set(image, TextureOptions::LINEAR);
                    } else {
                        let [w, h] = image.resolution();
                        session.panel.aspect = egui::vec2(w as f32, h as f32);
                        session.panel.image = Some(ctx.load_texture(
                            "atmosphere_preview",
                            image,
                            TextureOptions::LINEAR,
                        ));
                    }
                    session.pending = false;
                    session.panel.busy_label = None;
                }
                Ok(Update::Masks(masks)) => {
                    if !session.applying || masks.is_empty() {
                        self.error = Some(fail());
                        return;
                    }
                    self.apply_atmosphere_masks(masks, session.replace_existing, ctx);
                    return;
                }
                Ok(Update::Failed(msg)) => {
                    self.error = Some(msg);
                    return;
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.error = Some(fail());
                    return;
                }
                Err(mpsc::TryRecvError::Empty) => break,
            }
        }

        let budget = slot_budget(&self.recipe, session.replace_existing);
        match session.panel.show(
            ctx,
            session.depth.as_ref(),
            budget,
            session.applying,
            session.rebuilding_depth,
        ) {
            panel::Action::Close => return,
            panel::Action::Apply => session.applying = true,
            panel::Action::RebuildDepth => {
                session.rebuilding_depth = true;
                session.rebuild_requested = true;
            }
            panel::Action::None => {}
        }

        let moving = ctx.input(|i| i.pointer.primary_down());
        if session.dispatch(moving).is_err() {
            self.error = Some(fail());
            return;
        }
        if session.pending || session.applying || session.rebuilding_depth {
            ctx.request_repaint_after(Duration::from_millis(60));
        }
        self.atmosphere.session = Some(session);
    }

    fn apply_atmosphere_masks(
        &mut self,
        masks: Vec<LocalMask>,
        replace_existing: bool,
        ctx: &Context,
    ) {
        if masks.is_empty() {
            self.error = Some(tr("Atmosphere settings produced no visible mask coverage.").into());
            return;
        }
        let new_rasters: usize = masks.iter().map(count_rasters).sum();
        let budget = slot_budget(&self.recipe, replace_existing);
        if !budget.fits(masks.len(), new_rasters) {
            self.error = Some(tr("Not enough free mask slots. No changes were made.").into());
            return;
        }

        let valid_batch = masks.iter().enumerate().all(|(idx, mask)| {
            mask_dependencies(&masks, idx).is_some()
                && mask.sub_masks.iter().all(|sub| match sub {
                    SubMask::Raster {
                        width,
                        height,
                        alpha_r8,
                        ..
                    } => {
                        *width > 0
                            && *height > 0
                            && (*width as usize)
                                .checked_mul(*height as usize)
                                .is_some_and(|n| alpha_r8.len() == n)
                            && alpha_r8.iter().any(|&a| a > 0)
                    }
                    _ => true,
                })
        });
        if !valid_batch {
            self.error = Some(tr("Depth-Aware Atmosphere failed. No changes were made.").into());
            return;
        }

        if replace_existing {
            let replaceable = replaceable_atmosphere_indices(&self.recipe);
            if !replaceable.is_empty() {
                let mut kept = Vec::with_capacity(self.recipe.masks.len() - replaceable.len());
                for (idx, mask) in self.recipe.masks.drain(..).enumerate() {
                    if !replaceable.contains(&idx) {
                        kept.push(mask);
                    }
                }
                self.recipe.masks = kept;
            }
        }

        let created = masks.len();
        let first_index = self.recipe.masks.len();
        self.recipe.masks.extend(masks);
        self.reset_tool();
        self.develop_state.active_tab = DevelopTab::Masks;
        self.develop_state.selected_mask = Some(first_index);
        self.develop_state.active_submask = 0;
        self.overlays.selected_mask_overlay = None;
        self.error = None;
        self.status_banner = Some(tr_format!(
            "Applied Depth-Aware Atmosphere ({0} editable mask(s)).",
            created
        ));
        self.commit_interactive_mask(ctx, Some(tr("Depth-Aware Atmosphere")));
        self.gpu_dirty = true;
    }
}
