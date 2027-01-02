//! Read-only Develop and Compose inspection. Closing the review cancels the private
//! worker. Only explicit guard corrections enter the normal history path.
mod effects;
mod guard;
mod panel;
#[cfg(test)]
mod tests;
mod worker;

use super::RawrApp;
use crate::{
    develop_panel::{ActiveCanvasTool, DevelopTab},
    i18n::tr,
    library_view::WorkspaceMode,
};
use effects::{Category, Effect};
use egui::{Context, TextureHandle, Ui};
use guard::Finding;
use worker::{Reading, Reply, Request, Worker};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    Inspect,
    Compare,
    Guard,
}
impl Mode {
    fn title(self) -> &'static str {
        match self {
            Self::Inspect => tr("Pixel Inspector"),
            Self::Compare => tr("Adaptive Before / After"),
            Self::Guard => tr("Natural Retouching Guard"),
        }
    }
}

#[derive(Default)]
enum Action {
    #[default]
    None,
    Close,
    Resize,
    Jump(Effect),
    Apply(usize, u8),
}

pub(super) struct Review {
    session: u64,
    compose: Option<u64>,
    layers: Vec<String>,
    revision: u64,
    worker: Worker,
    mode: Mode,
    category: Category,
    native: bool,
    photo: Option<TextureHandle>,
    alternative: Option<TextureHandle>,
    busy: bool,
    error: Option<String>,
    point: [f32; 2],
    zoom: f32,
    split: f32,
    selected: Option<Effect>,
    rgb: Option<[u16; 3]>,
    values: Vec<Reading>,
    findings: Vec<Finding>,
    recovery: u8,
}

impl Review {
    fn request(&mut self, job: Request) {
        self.error = None;
        self.alternative = None;
        self.busy = self.worker.request(job);
        if !self.busy {
            self.error = Some(tr("Preview worker stopped.").to_owned());
        }
    }
    fn refresh(&mut self) {
        self.selected = None;
        self.rgb = None;
        self.values.clear();
        self.findings.clear();
        if self.photo.is_none() {
            return;
        }
        self.request(match self.mode {
            Mode::Inspect => Request::Inspect(self.point),
            Mode::Compare => Request::Compare(self.category),
            Mode::Guard => Request::Guard,
        })
    }
    fn poll(&mut self) {
        if !self.busy {
            return;
        }
        let Some(reply) = self.worker.receive() else {
            return;
        };
        self.busy = false;
        match reply {
            Err(e) => self.error = Some(e),
            Ok(Reply::Photo(texture)) => {
                self.photo = Some(texture);
                self.refresh();
            }
            Ok(Reply::Values(rgb, values)) => {
                self.rgb = Some(rgb);
                self.values = values;
                if let Some(first) = self.values.first() {
                    let effect = first.effect;
                    self.selected = Some(effect);
                    self.request(Request::Variant(effect));
                }
            }
            Ok(Reply::Preview(texture)) => self.alternative = Some(texture),
            Ok(Reply::Warnings(findings)) => {
                self.findings = findings;
                if !self.findings.is_empty() {
                    self.select_warning(0);
                }
            }
        }
    }

    fn select_warning(&mut self, idx: usize) {
        let item = &self.findings[idx];
        self.point = item.point;
        self.selected = Some(Effect::Mask(item.index));
        self.request(Request::Variant(Effect::Restore(item.index, self.recovery)));
    }
}

impl RawrApp {
    pub(super) fn pixel_review_menu(&mut self, ui: &mut Ui) {
        if self.mode == WorkspaceMode::Compose {
            if ui
                .add_enabled(
                    self.compose.base_rgba8_slice().is_some(),
                    egui::Button::new(tr("Pixel Inspector")).shortcut_text("Shift+I"),
                )
                .clicked()
            {
                ui.close();
                self.open_pixel_review(ui.ctx(), Mode::Inspect);
            }
            return;
        }
        for (mode, shortcut) in [
            (Mode::Inspect, "Shift+I"),
            (Mode::Compare, "Shift+Y"),
            (Mode::Guard, ""),
        ] {
            if ui
                .add_enabled(
                    self.decoded.is_some(),
                    egui::Button::new(mode.title()).shortcut_text(shortcut),
                )
                .clicked()
            {
                ui.close();
                self.open_pixel_review(ui.ctx(), mode);
            }
        }
        if ui.button(tr("Personal editing profiles")).clicked() {
            ui.close();
            self.open_personal_style(ui.ctx());
        }
    }
    pub(super) fn open_pixel_review(&mut self, ctx: &Context, mode: Mode) {
        if self.any_modal_open() {
            return;
        }
        let compose = (self.mode == WorkspaceMode::Compose && mode == Mode::Inspect)
            .then(|| self.compose.document_revision());
        if compose.is_none() && (self.mode != WorkspaceMode::Develop || self.decoded.is_none()) {
            return;
        }
        let worker = match Worker::spawn(self, ctx, false) {
            Ok(w) => w,
            Err(e) => {
                self.error = Some(e);
                return;
            }
        };
        let point = ctx
            .pointer_hover_pos()
            .and_then(|pos| {
                let rect = self.last_viewport_rect?;
                if !rect.contains(pos) || self.develop_state.reference_view_active {
                    return None;
                }
                self.canvas.review_point(rect, pos, ctx.pixels_per_point())
            })
            .unwrap_or([0.5; 2]);
        self.pixel_review = Some(Review {
            session: self.photo_session_id,
            revision: self.compose_base_revision,
            worker,
            mode,
            compose,
            layers: if compose.is_some() {
                self.compose
                    .doc
                    .layers
                    .iter()
                    .map(|l| l.name.clone())
                    .collect()
            } else {
                Vec::new()
            },
            point: if compose.is_some() { [0.5; 2] } else { point },
            category: Category::Tone,
            native: false,
            photo: None,
            alternative: None,
            busy: true,
            error: None,
            zoom: 2.,
            split: 0.5,
            selected: None,
            rgb: None,
            values: Vec::new(),
            findings: Vec::new(),
            recovery: 50,
        });
    }

    pub(super) fn show_pixel_review(&mut self, ctx: &Context) {
        let Some(mut review) = self.pixel_review.take() else {
            return;
        };
        let stale = match review.compose {
            Some(id) => {
                self.mode != WorkspaceMode::Compose || self.compose.document_revision() != id
            }
            None => self.mode != WorkspaceMode::Develop || self.decoded.is_none(),
        };
        if stale
            || review.session != self.photo_session_id
            || review.revision != self.compose_base_revision
        {
            self.status_banner =
                Some(tr("Photo changed. Reopen the preview to inspect the new edit.").to_owned());
            return;
        }
        review.poll();
        match review.panel(ctx, &self.recipe) {
            Action::Close => return,
            Action::Resize => match Worker::spawn(self, ctx, !review.native) {
                Ok(worker) => {
                    review.worker = worker;
                    review.native = !review.native;
                    review.photo = None;
                    review.alternative = None;
                    review.busy = true;
                    review.error = None;
                    review.refresh();
                }
                Err(e) => review.error = Some(e),
            },
            Action::Jump(effect) => {
                self.reveal_effect(effect);
                return;
            }
            Action::Apply(i, amount) => {
                if !review.busy
                    && review.error.is_none()
                    && review.alternative.is_some()
                    && review.findings.iter().any(|f| f.index == i)
                    && i < self.recipe.masks.len()
                {
                    Effect::Restore(i, amount).apply(&mut self.recipe);
                    self.commit_interactive_mask(ctx, Some(tr("Restore natural detail")));
                    self.gpu_dirty = true;
                    self.reveal_effect(Effect::Mask(i));
                }
                return;
            }
            Action::None => {}
        }
        self.pixel_review = Some(review);
    }

    fn reveal_effect(&mut self, effect: Effect) {
        if let Effect::Layer(i) = effect {
            if let Some(layer) = self.compose.doc.layers.get(i) {
                self.compose.selected_layer_id = Some(layer.id.clone());
                self.compose.hide_inspector = false;
                self.compose.edit_mask_mode = false;
                self.compose.show_before_raw = false;
                self.show_right_panel = true;
            }
            return;
        }
        self.reset_tool();
        self.show_right_panel = true;
        self.gpu_dirty = true;
        let panel = &mut self.develop_state;
        match effect {
            Effect::Mask(i) | Effect::Restore(i, _) => {
                panel.active_tab = DevelopTab::Masks;
                panel.selected_mask = Some(i);
                panel.active_submask = 0;
            }
            Effect::Group("HEAL") => panel.active_tab = DevelopTab::Heal,
            _ => {
                panel.active_tab = DevelopTab::Edit;
                panel.reveal_section = Some(effect.control());
                // A one-frame scroll would otherwise leave the requested controls
                // hidden again on the very next frame.
                if effect.control() == "BASIC" || !panel.pinned_groups.contains(effect.control()) {
                    panel.pinned_only = false;
                }
                if matches!(effect, Effect::Group("PROFILE" | "LUT")) {
                    panel.modified_only = false;
                }
                if panel.solo_mode {
                    panel.active_solo_section = effect.control();
                }
                if let Effect::Light(i) = effect {
                    panel.active_light = i;
                    self.canvas.tool = ActiveCanvasTool::Relight(i);
                }
            }
        }
    }
}
