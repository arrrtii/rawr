//! A point-driven selection and color editor. Until Apply, previews live
//! entirely outside the active recipe and its history.
mod panel;
mod reference;
mod selection;
#[cfg(test)]
mod tests;
mod worker;

use super::{RawrApp, types};
use crate::{develop_panel::DevelopTab, i18n::tr, library_view::WorkspaceMode};
use egui::{Context, TextureHandle};
use rawr_core::{ColorReplacement, EditRecipe, LocalMask, ObjectPromptPoint, SubMask};
use selection::{Kind, Selection};
use std::sync::Arc;
use worker::{Reply, Request, Worker};

type Frame = (u32, u32, Vec<u16>);
type Photo = (Arc<Frame>, TextureHandle);

#[derive(Default)]
pub(super) struct ObjectEdit(Option<Session>);
impl ObjectEdit {
    pub(super) fn is_open(&self) -> bool {
        self.0.is_some()
    }
    pub(super) fn cancel(&mut self) {
        self.0 = None;
    }
}
#[derive(Default, PartialEq, Clone, Copy)]
enum Pick {
    #[default]
    Select,
    Include,
    Exclude,
    Source,
    Target,
}
struct Session {
    photo_id: u64,
    revision: u64,
    worker: Worker,
    request: Request,
    detected: Kind,
    original: Option<Photo>,
    reference: reference::Reference,
    preview: Option<TextureHandle>,
    mask: Option<Arc<LocalMask>>,
    pick: Pick,
    replace: bool,
    pending: bool,
    error: Option<String>,
    compare: bool,
    docked: bool,
}

enum Action {
    Edit,
    Cancel,
    Apply,
    Review,
    Perspective,
}

pub(super) fn has_space(recipe: &EditRecipe) -> bool {
    recipe.masks.len() < types::MAX_LOCAL_MASKS
        && recipe
            .masks
            .iter()
            .flat_map(|m| &m.sub_masks)
            .filter(|s| matches!(s, SubMask::Raster { .. }))
            .count()
            < types::MAX_LOCAL_MASKS
}

impl Session {
    fn poll(&mut self, ctx: &Context) {
        if self.pending {
            match self.worker.poll() {
                None => {
                    ctx.request_repaint_after(std::time::Duration::from_millis(150));
                    return;
                }
                Some(Ok(Reply::Original(frame, texture))) => self.original = Some((frame, texture)),
                Some(Ok(Reply::Preview(kind, mask, texture))) => {
                    self.detected = kind;
                    self.mask = Some(mask);
                    self.preview = Some(texture);
                }
                Some(Err(message)) => self.error = Some(message),
            }
            self.pending = false;
        }
    }

    fn set_replacement(&mut self) {
        let color = self.request.adjustments.replacement.take();
        if self.replace
            && let Some(point) = self.request.selection.points.first()
            && let Some((frame, _)) = &self.original
        {
            let source = selection::sample(frame, point.uv);
            self.request.adjustments.replacement = Some(ColorReplacement {
                source,
                ..color.unwrap_or(ColorReplacement {
                    source,
                    target: [38, 152, 195],
                    amount: 100,
                    range: 55,
                })
            });
            self.request.overlay = false;
        }
    }

    fn click(&mut self, uv: [f32; 2], mode: Pick) {
        let selection = &mut self.request.selection;
        if matches!(mode, Pick::Source | Pick::Target) {
            if let Some(color) = self.request.adjustments.replacement.as_mut()
                && let Some((photo, _)) = &self.original
            {
                let rgb = selection::sample(photo, uv);
                if mode == Pick::Source {
                    color.source = rgb
                } else {
                    color.target = rgb
                }
                self.request.overlay = false;
            }
            self.pick = Pick::Select;
            return;
        }
        let point = ObjectPromptPoint {
            uv,
            positive: mode != Pick::Exclude,
        };
        if mode == Pick::Select || selection.points.is_empty() {
            if !point.positive {
                return;
            }
            selection.points = vec![point];
            self.request.overlay = !self.replace;
            self.set_replacement();
        } else if selection.points.len() < 64 {
            selection.kind = Kind::Object;
            selection.points.push(point);
            self.request.overlay = true;
        }
    }

    fn submit(&mut self, before: Request) {
        if self.request == before || self.request.selection.points.is_empty() {
            return;
        }
        if self.request.selection != before.selection {
            self.preview = None;
            self.mask = None;
            self.detected = Kind::Auto;
        }
        self.error = None;
        self.pending = true;
        self.worker.request(self.request.clone());
    }
}

impl RawrApp {
    pub(super) fn open_object_edit(&mut self, ctx: &Context, replace: bool) {
        if self.mode != WorkspaceMode::Develop || self.any_modal_open() {
            return;
        }
        if !has_space(&self.recipe) {
            self.error = Some(tr("Not enough free mask slots. No changes were made.").into());
            return;
        }
        let worker = match Worker::spawn(self, ctx) {
            Ok(worker) => worker,
            Err(e) => {
                self.error = Some(e);
                return;
            }
        };
        let selection = Selection {
            kind: if replace { Kind::Object } else { Kind::Auto },
            ..Default::default()
        };
        self.object_edit.0 = Some(Session {
            photo_id: self.photo_session_id,
            revision: self.compose_base_revision,
            worker,
            request: Request {
                selection,
                ..Default::default()
            },
            detected: Kind::Auto,
            original: None,
            reference: Default::default(),
            preview: None,
            mask: None,
            pick: Pick::Select,
            replace,
            pending: true,
            error: None,
            compare: false,
            docked: false,
        });
        ctx.request_repaint();
    }

    pub(super) fn show_object_edit(&mut self, ctx: &Context) {
        let Some(mut session) = self.object_edit.0.take() else {
            return;
        };
        if self.photo_session_id != session.photo_id
            || self.compose_base_revision != session.revision
            || self.mode != WorkspaceMode::Develop
        {
            self.status_banner = Some(tr("The photo changed. Object preview discarded.").into());
            return;
        }
        session.poll(ctx);
        session.reference.poll(ctx);
        let before = session.request.clone();
        let action = session.show(
            ctx,
            self.selected_paths.len() > 1 && self.selected.is_some(),
        );
        session.submit(before);
        match action {
            Action::Cancel => return,
            Action::Apply | Action::Review | Action::Perspective
                if !session.pending && session.error.is_none() && has_space(&self.recipe) =>
            {
                if let Some(m) = session.mask.take() {
                    let mut mask = Arc::unwrap_or_clone(m);
                    mask.adjustments = session.request.adjustments;
                    mask.raster_expand = session.request.edge;
                    let review = matches!(action, Action::Review);
                    self.accept_object_edit(ctx, mask, review);
                    if matches!(action, Action::Perspective) {
                        self.develop_state.active_tab = DevelopTab::Edit;
                        self.canvas.tool = crate::develop_panel::ActiveCanvasTool::GuidedUpright;
                    }
                    return;
                }
            }
            _ => {}
        }
        self.object_edit.0 = Some(session);
    }

    fn accept_object_edit(&mut self, ctx: &Context, mut mask: LocalMask, review: bool) {
        let label = if mask.adjustments.replacement.is_some() {
            mask.name = tr_format!("Replace Color · {0}", mask.name);
            tr("Replace Color")
        } else {
            tr("Edit Object")
        };
        let index = self.recipe.masks.len();
        self.recipe.masks.push(mask);
        self.reset_tool();
        self.develop_state.active_tab = DevelopTab::Masks;
        self.develop_state.selected_mask = Some(index);
        self.develop_state.active_submask = 0;
        self.error = None;
        self.commit_interactive_mask(ctx, Some(label));
        self.gpu_dirty = true;
        if review {
            self.review_object_edit(index, ctx)
        }
    }
}
