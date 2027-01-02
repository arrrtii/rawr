//! Light Mapping captures one clean developed frame. The modal only edits pins.
//! Nothing touches the recipe until all requested masks can be committed together.
mod analysis;
mod panel;
#[cfg(test)]
mod tests;

use super::{
    RawrApp,
    types::{AI_MASK_DIM, ActiveWorkerGuard, MAX_LOCAL_MASKS},
};
use crate::{develop_panel::DevelopTab, i18n::tr, library_view::WorkspaceMode};
use egui::{Context, TextureOptions};
use rawr_core::{EditRecipe, LocalMask, SubMask};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
    mpsc,
};

const MAX_SOURCES: usize = 4;
type Point = [f32; 2];

#[derive(Clone, Copy, PartialEq)]
struct Pin {
    uv: Point,
    /// Optional destination for a translated shadow. The original is lifted
    /// and the destination darkened using separate editable masks.
    shadow: Option<Point>,
    exposure: f32,
    temperature: f32,
    tint: f32,
    reach: f32,
    spill: f32,
    neutralize: bool,
}

impl Pin {
    fn new(uv: Point) -> Self {
        Self {
            uv,
            shadow: None,
            exposure: 0.,
            temperature: 0.,
            tint: 0.,
            reach: 55.,
            spill: 42.,
            neutralize: false,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Default)]
enum View {
    Original,
    Adjusted,
    #[default]
    Coverage,
}

#[derive(Clone, PartialEq, Default)]
struct Map {
    pins: Vec<Pin>,
    active: usize,
    view: View,
}

impl Map {
    fn mask_count(&self) -> usize {
        self.pins.len() + self.pins.iter().filter(|pin| pin.shadow.is_some()).count()
    }
}

fn slots(recipe: &EditRecipe) -> usize {
    let rasters = recipe
        .masks
        .iter()
        .flat_map(|m| &m.sub_masks)
        .filter(|s| matches!(s, SubMask::Raster { .. }))
        .count();
    MAX_LOCAL_MASKS.saturating_sub(recipe.masks.len().max(rasters))
}

enum Request {
    Preview { map: Map, moving: bool },
    Apply(Map),
}

enum Update {
    Image(egui::ColorImage),
    Masks(Vec<LocalMask>),
    Failed,
}

#[derive(Default)]
pub(super) struct LightMapping(Option<Box<Session>>);

impl LightMapping {
    pub(super) fn is_open(&self) -> bool {
        self.0.is_some()
    }
}

struct Session {
    photo: u64,
    revision: u64,
    cancel: Arc<AtomicBool>,
    send: mpsc::SyncSender<Request>,
    receive: mpsc::Receiver<Update>,
    panel: panel::Panel,
    // At most one preview in flight. All newer pointer positions coalesce
    // into the most recent map, with no accumulation of stale frames.
    submitted: Map,
    moving: bool,
    pending: bool,
    applying: bool,
}

impl Drop for Session {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
    }
}

impl Session {
    fn dispatch(&mut self, moving: bool) -> Result<(), mpsc::TrySendError<Request>> {
        let refresh = self.submitted != self.panel.map || (self.moving && !moving);
        if self.pending || !(self.applying || refresh) {
            return Ok(());
        }
        self.submitted.clone_from(&self.panel.map);
        self.moving = moving;
        let request = if self.applying {
            Request::Apply(self.submitted.clone())
        } else {
            Request::Preview {
                map: self.submitted.clone(),
                moving,
            }
        };
        self.send.try_send(request)?;
        self.pending = true;
        Ok(())
    }
}

fn worker(
    readback: rawr_gpu::MaskReadback,
    requests: mpsc::Receiver<Request>,
    results: &mpsc::SyncSender<Update>,
    ctx: &Context,
    cancel: &AtomicBool,
) -> Option<()> {
    let (w, h, rgba) = readback.finish()?;
    let image = analysis::Frame::read(w, h, rgba, cancel)?;
    let preview = image.preview_frame();
    let mut request = Request::Preview {
        map: Map::default(),
        moving: false,
    };
    loop {
        if cancel.load(Ordering::Acquire) {
            return Some(());
        }
        let update = match request {
            Request::Preview { map, moving } => {
                let frame = if moving { &preview } else { &image };
                Update::Image(frame.render(&image, &map, cancel)?)
            }
            Request::Apply(map) => Update::Masks(image.masks(&map, cancel)?),
        };
        let finished = matches!(update, Update::Masks(_));
        if results.send(update).is_err() {
            return Some(());
        }
        ctx.request_repaint();
        if finished {
            return Some(());
        }
        let Ok(next) = requests.recv() else {
            return Some(());
        };
        request = next;
    }
}

impl RawrApp {
    pub(super) fn start_light_mapping(&mut self, ctx: &Context) {
        if self.any_modal_open() || self.pending_ai.is_some() || self.mode != WorkspaceMode::Develop
        {
            return;
        }
        if slots(&self.recipe) == 0 {
            self.error = Some(tr("Not enough free mask slots. No changes were made.").into());
            return;
        }
        // Only a developed snapshot matches the user's crop and geometry.
        // Never substitute a raw source if the viewport is unavailable.
        let Some(readback) = self.with_developed_frame(|gpu, device, queue| {
            gpu.begin_mask_readback(device, queue, AI_MASK_DIM)
        }) else {
            self.error = Some(tr("No developed image available for light mapping.").into());
            return;
        };
        let (send, requests) = mpsc::sync_channel(1);
        let (results, receive) = mpsc::sync_channel(1);
        let cancel = Arc::new(AtomicBool::new(false));
        let flag = cancel.clone();
        let ctx = ctx.clone();
        let guard = ActiveWorkerGuard::acquire(&self.active_photo_workers);
        let started = std::thread::Builder::new()
            .name("rawr-light-mapping".into())
            .spawn(move || {
                let _guard = guard;
                if worker(readback, requests, &results, &ctx, &flag).is_none()
                    && !flag.load(Ordering::Acquire)
                {
                    let _ = results.send(Update::Failed);
                    ctx.request_repaint();
                }
            });
        if let Err(e) = started {
            self.error = Some(tr_format!("Could not start light mapping ({0}).", e));
            return;
        }
        self.light_mapping.0 = Some(Box::new(Session {
            photo: self.photo_session_id,
            revision: self.compose_base_revision,
            cancel,
            send,
            receive,
            panel: panel::Panel::default(),
            submitted: Map::default(),
            moving: false,
            pending: true,
            applying: false,
        }));
    }

    pub(super) fn show_light_mapping(&mut self, ctx: &Context) {
        let Some(mut session) = self.light_mapping.0.take() else {
            return;
        };
        if session.photo != self.photo_session_id
            || session.revision != self.compose_base_revision
            || self.mode != WorkspaceMode::Develop
        {
            self.status_banner = Some(tr("Photo changed. Start light mapping again.").into());
            return;
        }
        let fail = || tr("Light mapping failed. No changes were made.").to_owned();
        match session.receive.try_recv() {
            Ok(Update::Masks(masks)) => {
                if !session.applying
                    || masks.len() != session.panel.map.mask_count()
                    || masks.is_empty()
                {
                    self.error = Some(fail());
                    return;
                }
                self.apply_light_masks(masks, session.panel.map.active, ctx);
                return;
            }
            Ok(Update::Image(image)) => {
                if let Some(texture) = &mut session.panel.image {
                    texture.set(image, TextureOptions::LINEAR);
                } else {
                    let [w, h] = image.resolution();
                    session.panel.aspect = egui::vec2(w as f32, h as f32);
                    session.panel.image =
                        Some(ctx.load_texture("light_map", image, TextureOptions::LINEAR));
                }
                session.pending = false;
            }
            Ok(Update::Failed) | Err(mpsc::TryRecvError::Disconnected) => {
                self.error = Some(fail());
                return;
            }
            Err(mpsc::TryRecvError::Empty) => {}
        }
        match session
            .panel
            .show(ctx, slots(&self.recipe), session.applying)
        {
            panel::Action::Close => return,
            panel::Action::Apply => session.applying = true,
            panel::Action::None => {}
        }
        let moving = ctx.input(|i| i.pointer.primary_down());
        if session.dispatch(moving).is_err() {
            self.error = Some(fail());
            return;
        }
        if session.pending {
            ctx.request_repaint_after(std::time::Duration::from_millis(250));
        }
        self.light_mapping.0 = Some(session);
    }

    fn apply_light_masks(&mut self, masks: Vec<LocalMask>, active: usize, ctx: &Context) {
        if slots(&self.recipe) < masks.len() {
            self.error = Some(tr("Not enough free mask slots. No changes were made.").into());
            return;
        }
        let index = self.recipe.masks.len() + active;
        self.recipe.masks.extend(masks);
        self.reset_tool();
        self.develop_state.active_tab = DevelopTab::Masks;
        self.develop_state.selected_mask = Some(index);
        self.develop_state.active_submask = 0;
        self.error = None;
        self.commit_interactive_mask(ctx, Some(tr("Light Mapping")));
        self.gpu_dirty = true;
    }
}
