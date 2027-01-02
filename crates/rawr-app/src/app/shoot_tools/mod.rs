//! Selection-scoped tools. Analysis is read-only. Only the Apply action can
//! start a guarded sidecar writer, with one shared batch undo entry.
mod delivery;
mod look;
mod object;
mod panel;
mod people;
#[cfg(test)]
mod tests;
mod timeline;
mod timeline_panel;
mod timeline_preview;
#[cfg(test)]
mod timeline_tests;
mod worker;

use super::{
    RawrApp,
    types::{AI_MASK_DIM, ActiveWorkerGuard, MAX_LOCAL_MASKS},
};
use crate::{export_dialog::ExportScope, i18n::tr, library_view::WorkspaceMode};
use egui::{ColorImage, Context, TextureHandle, Ui};
use rawr_ai::{DetectedPerson, ModelManager};
use rawr_core::{EditRecipe, LocalMask, SubMask};
use std::{
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
};

#[derive(Clone, Copy, PartialEq)]
enum Tool {
    Object(usize),
    People,
    Look,
    Timeline,
    Check,
}
impl Tool {
    fn title(self) -> &'static str {
        match self {
            Self::Object(_) => tr("Review Object Edit"),
            Self::People => tr("Person Sync"),
            Self::Look => tr("Match Look"),
            Self::Timeline => tr("Shoot Timeline"),
            Self::Check => tr("Delivery Check"),
        }
    }
}

struct Image {
    w: u32,
    h: u32,
    pixels: Vec<u16>,
}
impl Image {
    fn rgb(&self) -> Vec<u8> {
        self.pixels
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| [(p[0] >> 8) as u8, (p[1] >> 8) as u8, (p[2] >> 8) as u8])
            .collect()
    }
    fn faces(&self, models: &ModelManager) -> Vec<DetectedPerson> {
        rawr_ai::detect_portrait_people(&self.pixels, self.w, self.h, models)
    }
    fn thumb(&self, edge: u32) -> ColorImage {
        let (w, h, bytes) =
            super::color_proof::rgba16_to_rgba8_downscaled(self.w, self.h, &self.pixels, edge);
        ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &bytes)
    }
}
fn check_capacity(recipe: &EditRecipe, add: &[LocalMask]) -> Result<(), String> {
    let layers = recipe
        .masks
        .iter()
        .chain(add)
        .flat_map(|m| &m.sub_masks)
        .filter(|s| matches!(s, SubMask::Raster { .. }))
        .count();
    if recipe.masks.len() + add.len() > MAX_LOCAL_MASKS || layers > MAX_LOCAL_MASKS {
        return Err(tr("Not enough free mask slots. No changes were made.").into());
    }
    Ok(())
}
fn name(path: &Path) -> String {
    if path.as_os_str().is_empty() {
        return tr("Current photo").into();
    }
    path.file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}

struct Preview {
    image: Option<ColorImage>,
    texture: Option<TextureHandle>,
}
impl From<ColorImage> for Preview {
    fn from(image: ColorImage) -> Self {
        Self {
            image: Some(image),
            texture: None,
        }
    }
}
struct Row {
    path: PathBuf,
    before: Option<Preview>,
    after: Option<Preview>,
    faces: Vec<Preview>,
    notes: Vec<String>,
    selected: bool,
    change: Option<worker::Change>,
    failed: bool,
}
impl Row {
    fn selected(&self) -> bool {
        self.selected && self.change.as_ref().is_some_and(|c| c.valid())
    }
}
enum Message {
    Reference(Vec<Vec<LocalMask>>),
    Photo(Box<Row>),
    TimelinePhoto(Box<Row>, Box<timeline::ScannedFrame>),
    Failed(String),
    Done,
}

enum Stage {
    Setup,
    Reading(mpsc::Receiver<Message>),
    Ready,
    Applying(Arc<AtomicUsize>),
    Failed(String),
}
pub(super) struct Review {
    tool: Tool,
    paths: Vec<PathBuf>,
    active: Option<PathBuf>,
    session: u64,
    export: Option<ExportScope>,
    options: look::Options,
    rows: Vec<Row>,
    groups: Vec<Vec<LocalMask>>,
    timeline: Option<timeline::Session>,
    offers_tracking: bool,
    track_brushes: bool,
    stage: Stage,
    cancel: Arc<AtomicBool>,
    page: usize,
    inspect: Option<usize>,
    issues_only: bool,
}
impl Drop for Review {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
        if let Some(session) = &mut self.timeline {
            session.preview.stop();
        }
    }
}
impl Review {
    fn new(app: &RawrApp, tool: Tool, paths: Vec<PathBuf>, export: Option<ExportScope>) -> Self {
        let edge = ((12_000_000. / paths.len().max(1) as f32).sqrt() as u32).clamp(48, 480);
        let timeline = (tool == Tool::Timeline).then(|| {
            let metas = timeline::collect_metas(&paths, &app.entries, &app.all);
            timeline::Session::new(
                metas,
                app.lens_db.clone(),
                app.ai_cache_dir.clone(),
                app.active_photo_workers.clone(),
                edge,
            )
        });
        Self {
            tool,
            paths,
            active: app.selected.clone(),
            session: app.scope_session_id,
            export,
            options: Default::default(),
            rows: Vec::new(),
            groups: Vec::new(),
            timeline,
            offers_tracking: tool == Tool::People && app.recipe.masks.iter().any(people::painted),
            track_brushes: false,
            stage: Stage::Setup,
            cancel: Default::default(),
            page: 0,
            inspect: None,
            issues_only: false,
        }
    }
    fn start(&mut self, app: &RawrApp, ctx: &Context) {
        self.cancel.store(true, Ordering::Release);
        self.cancel = Default::default();
        self.page = 0;
        self.inspect = None;
        self.rows.clear();
        self.groups.clear();
        if let Some(session) = &mut self.timeline {
            session.reset_for_scan();
        }
        let task = worker::Scan::new(app, self);
        let (tx, rx) = mpsc::sync_channel(4);
        let ctx = ctx.clone();
        let guard = ActiveWorkerGuard::acquire(&app.active_photo_workers);
        let thread = std::thread::Builder::new()
            .name("rawr-photo-review".into())
            .spawn(move || {
                let _guard = guard;
                let send = |msg| {
                    let ok = tx.send(msg).is_ok();
                    ctx.request_repaint();
                    ok
                };
                match task.run(&send) {
                    Err(e) => {
                        send(Message::Failed(e));
                    }
                    Ok(()) => {
                        send(Message::Done);
                    }
                }
            });
        self.stage = match thread {
            Ok(_) => Stage::Reading(rx),
            Err(e) => Stage::Failed(e.to_string()),
        };
    }
    fn poll(&mut self, ctx: &Context) {
        if matches!(self.stage, Stage::Ready)
            && let Some(session) = &mut self.timeline
            && session.preview.poll(&mut session.state, &mut self.rows)
        {
            ctx.request_repaint();
        }
        let Stage::Reading(rx) = &self.stage else {
            return;
        };
        for _ in 0..4 {
            match rx.try_recv() {
                Ok(Message::Reference(groups)) => self.groups = groups,
                Ok(Message::Photo(row)) => self.rows.push(*row),
                Ok(Message::TimelinePhoto(row, frame)) => {
                    self.rows.push(*row);
                    if let Some(session) = &mut self.timeline {
                        session.state.push_scanned(*frame);
                    }
                }
                Ok(Message::Failed(e)) => {
                    self.stage = Stage::Failed(e);
                    return;
                }
                Ok(Message::Done) => {
                    if let Some(session) = &mut self.timeline {
                        session.state.finalize_scan();
                        session.state.sync_rows(&mut self.rows);
                    }
                    self.stage = Stage::Ready;
                    return;
                }
                Err(mpsc::TryRecvError::Empty) => {
                    ctx.request_repaint_after(std::time::Duration::from_millis(150));
                    return;
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.stage = Stage::Failed(tr("Analysis stopped unexpectedly.").into());
                    return;
                }
            }
        }
        ctx.request_repaint();
    }
}

impl RawrApp {
    pub(super) fn shoot_tools_menu(&mut self, ui: &mut Ui, ctx: &Context) {
        let selection = self.selected_paths.len() > 1 && self.selected.is_some();
        let click = |ui: &mut Ui, enabled, label| {
            let yes = ui
                .add_enabled(enabled, egui::Button::new(label))
                .on_disabled_hover_text(tr("Select a reference and one or more additional photos."))
                .clicked();
            if yes {
                ui.close();
            }
            yes
        };
        for tool in [Tool::People, Tool::Look] {
            if click(ui, selection, tool.title()) {
                let Some(path) = self.selected.clone() else {
                    return;
                };
                let mut paths = self.ordered_selected_paths();
                paths.retain(|p| p != &path);
                paths.insert(0, path);
                self.open_review(tool, paths, None, ctx);
            }
        }
        if ui
            .add_enabled(selection, egui::Button::new(Tool::Timeline.title()))
            .on_disabled_hover_text(tr("Select two or more photos to build a timeline."))
            .clicked()
        {
            ui.close();
            self.start_shoot_timeline(ctx);
        }
        ui.separator();
        if click(ui, selection, tr("Perfect Group Photo")) {
            self.start_group_photo(ctx);
        }
        if click(ui, self.selected.is_some(), tr("Remove from Other Frames")) {
            self.start_object_removal(ctx);
        }
        if click(
            ui,
            self.selected.is_some(),
            tr("Recover detail from nearby frames"),
        ) {
            self.start_detail_recovery(ctx);
        }
        ui.separator();
        if click(ui, self.selected.is_some(), Tool::Check.title()) {
            let paths = if selection {
                self.ordered_selected_paths()
            } else {
                self.selected.iter().cloned().collect()
            };
            self.open_review(Tool::Check, paths, None, ctx);
        }
    }

    fn delivery_paths(&self, scope: ExportScope) -> Vec<PathBuf> {
        match scope {
            ExportScope::Current => vec![self.selected.clone().unwrap_or_default()],
            ExportScope::Selected => self
                .entries
                .iter()
                .filter(|e| self.selected_paths.contains(&e.path))
                .map(|e| e.path.clone())
                .collect(),
            ExportScope::AllFiltered => self.entries.iter().map(|e| e.path.clone()).collect(),
        }
    }
    pub(super) fn review_object_edit(&mut self, index: usize, ctx: &Context) {
        let Some(path) = self.selected.clone() else {
            return;
        };
        let mut paths = self.ordered_selected_paths();
        paths.retain(|p| p != &path);
        if !paths.is_empty() {
            paths.insert(0, path);
            self.open_review(Tool::Object(index), paths, None, ctx);
        }
    }

    pub(super) fn start_shoot_timeline(&mut self, ctx: &Context) {
        let paths: Vec<PathBuf> = self
            .ordered_selected_paths()
            .into_iter()
            .filter(|p| !rawr_decode::is_video_file(p))
            .collect();
        if paths.len() < 2 {
            self.error = Some(tr("Select two or more photos for Shoot Timeline.").into());
            return;
        }
        if !self.flush_active_photo_edits_before_transition() {
            return;
        }
        self.open_review(Tool::Timeline, paths, None, ctx);
    }

    pub(super) fn start_delivery_review(&mut self, ctx: &Context, scope: ExportScope) {
        let paths = self.delivery_paths(scope);
        self.open_review(Tool::Check, paths, Some(scope), ctx);
    }
    fn open_review(
        &mut self,
        tool: Tool,
        paths: Vec<PathBuf>,
        export: Option<ExportScope>,
        ctx: &Context,
    ) {
        if paths.is_empty() || !self.can_start_bulk_edit() {
            return;
        }
        let mut review = Review::new(self, tool, paths, export);
        if tool != Tool::Look && !review.offers_tracking {
            review.start(self, ctx);
        }
        if export.is_some() {
            self.export.open = false;
        }
        self.shoot_review = Some(review);
    }
    pub(super) fn dismiss_shoot_review(&mut self) {
        if let Some(review) = self.shoot_review.take() {
            review.cancel.store(true, Ordering::Release);
            if matches!(review.stage, Stage::Applying(_)) {
                self.shoot_review = Some(review);
            } else if review.export.is_some() {
                self.export.open = true;
            }
        }
    }
    pub(super) fn show_shoot_review(&mut self, ctx: &Context) {
        let Some(mut review) = self.shoot_review.take() else {
            return;
        };
        if review.session != self.scope_session_id || review.active != self.selected {
            self.status_banner = Some(tr("Photo selection changed. Review cancelled.").into());
            return;
        }
        if matches!(review.stage, Stage::Applying(_)) && self.pending_bulk_edit.is_none() {
            return;
        }
        review.poll(ctx);
        match review.panel(ctx) {
            panel::Action::Dismiss => {
                self.shoot_review = Some(review);
                self.dismiss_shoot_review();
                return;
            }
            panel::Action::Analyze => review.start(self, ctx),
            panel::Action::Apply => review.apply(self),
            panel::Action::Develop(path) => {
                if !path.as_os_str().is_empty() {
                    self.select(Some(path), ctx);
                }
                self.set_mode(WorkspaceMode::Develop, ctx);
                return;
            }
            panel::Action::Export => {
                if let Some(scope) = review.export {
                    self.export.open = true;
                    if review.paths == self.delivery_paths(scope) {
                        self.enqueue_reviewed_export(ctx, scope);
                    } else {
                        self.error = Some(
                            tr("Export selection changed. Please run the check again.").into(),
                        );
                    }
                }
                return;
            }
            panel::Action::None => {}
        }
        self.shoot_review = Some(review);
    }
}
