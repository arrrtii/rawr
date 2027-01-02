use super::{RawrApp, types::ActiveWorkerGuard};
use crate::{
    i18n::tr,
    library_view::{LibraryAction, WorkspaceMode},
    theme,
};
use egui::{Color32, Context, Id, Ui};
use rawr_catalog::{CatalogFilter, CatalogScope};
use std::path::PathBuf;
use std::sync::mpsc;

#[derive(Clone, PartialEq, Eq)]
struct Location {
    folder: Option<PathBuf>,
    scope: CatalogScope,
    filter: CatalogFilter,
}
#[derive(Clone)]
struct Visit {
    location: Location,
    offset: f32,
}

#[derive(Default)]
pub(super) struct Navigation {
    back: Vec<Visit>,
    next: Vec<Visit>,
    current: Option<Visit>,
    name: String,
    peek: Option<(PathBuf, mpsc::Receiver<Option<egui::ColorImage>>)>,
    large: Option<(PathBuf, Option<egui::TextureHandle>)>,
}

impl Navigation {
    fn record(&mut self, location: Location) {
        if let Some(v) = &self.current
            && location == v.location
        {
            return;
        }
        if let Some(old) = self.current.take() {
            let mut query = old.location.clone();
            query.filter.search_text = location.filter.search_text.clone();
            if query != location
                || old.location.filter.search_text.is_empty()
                || location.filter.search_text.is_empty()
            {
                if self.back.len() >= 64 {
                    self.back.remove(0);
                }
                self.back.push(old);
            }
            self.next.clear();
        }
        self.current = Some(Visit {
            location,
            offset: 0.,
        });
    }
}

impl RawrApp {
    fn revisit(&mut self, forward: bool, ctx: &Context) {
        let n = &self.navigation;
        let Some(visit) = (if forward {
            n.next.last()
        } else {
            n.back.last()
        })
        .cloned() else {
            return;
        };
        if !self.flush_active_photo_edits_before_transition() {
            return;
        }
        let loc = &visit.location;
        if let Some(folder) = &loc.folder
            && Some(folder.as_path()) != self.catalog.active_folder()
        {
            if !folder.is_dir() {
                self.error = Some(tr("Folder is unavailable").to_owned());
                return;
            }
            self.open(folder.clone(), ctx);
            if Some(folder.as_path()) != self.catalog.active_folder() {
                return;
            }
        }
        self.filter = loc.filter.clone();
        let change = loc.scope != self.scope;
        self.library_action(
            LibraryAction {
                set_scope: change.then(|| loc.scope.clone()),
                filter_changed: !change,
                ..Default::default()
            },
            ctx,
        );
        self.library_view_state.restore_scroll = Some(visit.offset);
        let n = &mut self.navigation;
        let (from, to) = if forward {
            (&mut n.next, &mut n.back)
        } else {
            (&mut n.back, &mut n.next)
        };
        from.pop();
        if let Some(old) = n.current.replace(visit) {
            to.push(old);
        }
    }

    pub(super) fn library_navigation(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        self.navigation.record(Location {
            folder: self.catalog.active_folder().map(Into::into),
            scope: self.scope.clone(),
            filter: self.filter.clone(),
        });
        if !self.any_modal_open()
            && !ctx.egui_wants_keyboard_input()
            && ctx.input(|i| i.modifiers.alt)
        {
            for (key, forward) in [(egui::Key::ArrowLeft, false), (egui::Key::ArrowRight, true)] {
                if ctx.input(|i| i.key_pressed(key)) {
                    self.revisit(forward, &ctx);
                }
            }
        }
        let mut action = LibraryAction::default();
        egui::Panel::top("library_history").show(ui, |ui| {
            ui.horizontal(|ui| {
                for (forward, label, available) in [
                    (false, "< Back", !self.navigation.back.is_empty()),
                    (true, "Forward >", !self.navigation.next.is_empty()),
                ] {
                    if ui
                        .add_enabled(available, egui::Button::new(tr(label)).frame(false))
                        .clicked()
                    {
                        self.revisit(forward, &ctx);
                    }
                }
                ui.separator();
                ui.menu_button(tr("Saved filters"), |ui| {
                    let filters = &mut self.studio.settings.filters;
                    let mut remove = None;
                    for (i, (name, f)) in filters.iter().enumerate() {
                        ui.horizontal(|ui| {
                            if ui.selectable_label(*f == self.filter, name).clicked() {
                                self.filter = f.clone();
                                action.filter_changed = true;
                                ui.close();
                            }
                            if ui.small_button(tr("Remove")).clicked() {
                                remove = Some(i);
                            }
                        });
                    }
                    if let Some(i) = remove {
                        filters.remove(i);
                    }
                    ui.separator();
                    ui.add(
                        egui::TextEdit::singleline(&mut self.navigation.name)
                            .hint_text(tr("Filter name"))
                            .char_limit(48),
                    );
                    let name = self.navigation.name.trim();
                    if ui
                        .add_enabled(
                            !name.is_empty() && !filters.iter().any(|(n, _)| n == name),
                            egui::Button::new(tr("Save filter")),
                        )
                        .clicked()
                    {
                        let mut saved = self.filter.clone();
                        saved.expanded_stacks.clear();
                        filters.push((name.to_owned(), saved));
                        self.navigation.name.clear();
                        ui.close();
                    }
                });
                if ui
                    .button(tr("Cull bursts"))
                    .on_hover_text(tr(
                        "Compare selected frames or detect bursts in the current view",
                    ))
                    .clicked()
                {
                    self.start_bursts(&ctx);
                }
                ui.menu_button(tr("Photo tools"), |ui| {
                    self.shoot_tools_menu(ui, &ctx);
                    self.selection_tools_menu(ui);
                    ui.separator();
                    if ui.button(tr("Personal editing profiles")).clicked() {
                        ui.close();
                        self.open_personal_style(&ctx);
                    }
                    self.project_tools_menu(ui);
                });
                if self.batch_history.available() && ui.button(self.batch_history.label()).clicked()
                {
                    self.undo_batch();
                }
                if ui.button(tr("Compare")).clicked() {
                    self.set_mode(WorkspaceMode::Compare, &ctx);
                }
                ui.separator();
                ui.add(egui::Label::new(self.filmstrip_scope_label()).truncate())
                    .on_hover_text(tr("Hold Space over a photo to preview"));
                if ui.available_width() > 255. {
                    ui.weak(tr("Hold Space over a photo to preview"));
                }
            });
            let f = &mut self.filter;
            if f.min_rating > 0
                || f.flag.is_some()
                || f.edited_only
                || f.color_label.is_some()
                || !f.search_text.is_empty()
                || f.camera_model.is_some()
                || f.lens.is_some()
                || f.keyword.is_some()
                || f.capture_date.is_some()
            {
                ui.horizontal_wrapped(|ui| {
                    let clear = ui.small_button(tr("Clear filters")).clicked();
                    let mut chip =
                        |label: &str| clear || ui.small_button(format!("{label}  ×")).clicked();
                    if f.min_rating > 0 && chip(&tr_format!("{0}+ stars", f.min_rating)) {
                        f.min_rating = 0;
                        action.filter_changed = true;
                    }
                    if let Some(flag) = f.flag
                        && chip(tr(flag.label()))
                    {
                        f.flag = None;
                        action.filter_changed = true;
                    }
                    if f.edited_only && chip(tr("Edited")) {
                        f.edited_only = false;
                        action.filter_changed = true;
                    }
                    if let Some(c) = f.color_label
                        && chip(tr(c.to_xmp_str().unwrap_or("None")))
                    {
                        f.color_label = None;
                        action.filter_changed = true;
                    }
                    if !f.search_text.is_empty() && chip(&f.search_text) {
                        f.search_text.clear();
                        action.filter_changed = true;
                    }
                    for tag in [
                        &mut f.camera_model,
                        &mut f.lens,
                        &mut f.keyword,
                        &mut f.capture_date,
                    ] {
                        if tag.as_deref().is_some_and(&mut chip) {
                            *tag = None;
                            action.filter_changed = true;
                        }
                    }
                });
            }
        });
        if action.filter_changed {
            self.library_action(action, &ctx);
        }
    }

    pub(super) fn finish_navigation(&mut self, ui: &Ui) {
        if let Some(v) = &mut self.navigation.current {
            v.offset = self.library_view_state.grid_scroll;
        }
        if self.any_modal_open() {
            return;
        }
        let n = &mut self.navigation;
        let Some(path) = &self.library_view_state.peek else {
            return;
        };
        let ctx = ui.ctx();
        if let Some((key, rx)) = &n.peek {
            match rx.try_recv() {
                Ok(image) => {
                    n.large = Some((
                        key.clone(),
                        image.map(|i| ctx.load_texture("library_peek", i, Default::default())),
                    ));
                    n.peek = None;
                }
                Err(mpsc::TryRecvError::Disconnected) => n.peek = None,
                Err(mpsc::TryRecvError::Empty) => {}
            }
        }
        let ready = n.large.as_ref().filter(|(p, _)| p == path);
        if ready.is_none() && n.peek.is_none() {
            let (tx, rx) = mpsc::channel();
            let cache = self.catalog.thumbnail_cache().clone();
            let key = path.clone();
            let context = ctx.clone();
            n.peek = Some((path.clone(), rx));
            let guard = ActiveWorkerGuard::acquire(&self.active_photo_workers);
            let _ = std::thread::Builder::new()
                .name("rawr-library-peek".into())
                .spawn(move || {
                    let _guard = guard;
                    let image = cache.get_or_generate(&key, 1536).map(|t| {
                        egui::ColorImage::from_rgba_unmultiplied(
                            [t.width as usize, t.height as usize],
                            &t.rgba,
                        )
                    });
                    let _ = tx.send(image);
                    context.request_repaint();
                });
        }
        if let Some(tex) = ready
            .and_then(|(_, tex)| tex.as_ref())
            .or_else(|| self.thumbs.get(path))
        {
            let p = ctx.layer_painter(egui::LayerId::new(
                egui::Order::Foreground,
                Id::unique("library_peek"),
            ));
            let area = ctx.content_rect();
            let bounds = area.shrink(36.);
            let size = tex.resolution_vec2();
            let rect = egui::Rect::from_center_size(
                area.center(),
                size * (bounds.width() / size.x).min(bounds.height() / size.y),
            );
            p.rect_filled(area, 0, Color32::from_black_alpha(213));
            p.image(
                tex.id(),
                rect,
                egui::Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1., 1.)),
                Color32::WHITE,
            );
            p.text(
                egui::pos2(area.center().x, area.bottom() - 17.),
                egui::Align2::CENTER_CENTER,
                path.file_name().unwrap_or_default().to_string_lossy(),
                egui::FontId::proportional(13.),
                theme::TEXT_PRIMARY,
            );
        }
    }
}

#[cfg(test)]
#[test]
fn studio_navigation_preserves_offsets_and_coalesces_search_typing() {
    let mut history = Navigation::default();
    let mut location = Location {
        folder: None,
        scope: CatalogScope::AllPhotos,
        filter: Default::default(),
    };
    history.record(location.clone());
    history.current.as_mut().unwrap().offset = 140.;
    for q in ["s", "sk", "sky"] {
        location.filter.search_text = q.into();
        history.record(location.clone());
    }
    assert_eq!(history.back.len(), 1);
    assert_eq!(history.back[0].offset, 140.);
    location.scope = CatalogScope::QuickCollection;
    history.record(location);
    assert_eq!(history.back.len(), 2);
}
