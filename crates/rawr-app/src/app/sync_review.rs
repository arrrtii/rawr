use super::{RawrApp, types::ActiveWorkerGuard};
use crate::{
    batch_dialogs::{CopyPasteAction, CopyPasteMode},
    i18n::tr,
    theme,
};
use egui::{Color32, ColorImage, Context, Rect, TextureHandle, Ui, pos2, vec2};
use rawr_catalog::load_sidecar_checked;
use rawr_core::{CopySyncMask, EditRecipe};
use rawr_decode::{DecodeChain, DecodedImage};
use rawr_gpu::HeadlessGpu;
use std::{
    collections::HashSet,
    path::{Path, PathBuf},
    sync::mpsc,
};

struct Request {
    generation: u64,
    paths: Vec<PathBuf>,
    recipe: EditRecipe,
    mask: CopySyncMask,
}

struct Pair<T> {
    before: T,
    after: Option<T>,
    overwritten: bool,
}
type ResultSet = Vec<Result<Pair<ColorImage>, String>>;

pub(super) struct Review {
    session: u64,
    source: PathBuf,
    targets: Vec<PathBuf>,
    exclude: HashSet<PathBuf>,
    page: usize,
    key: Option<(usize, CopySyncMask)>,
    generation: u64,
    submitted: u64,
    failed: bool,
    last_source: Option<EditRecipe>,
    edited: HashSet<PathBuf>,
    jobs: mpsc::SyncSender<Request>,
    results: mpsc::Receiver<(u64, ResultSet)>,
    images: Vec<Result<Pair<TextureHandle>, String>>,
    split: f32,
    switch: Option<PathBuf>,
}

fn render(
    gpu: &mut HeadlessGpu,
    photo: &DecodedImage,
    recipe: &EditRecipe,
) -> Result<ColorImage, String> {
    let (w, h, rgba) = gpu
        .pipeline
        .try_render_preview_rgba16_srgb(&gpu.device, &gpu.queue, photo, recipe)
        .map_err(|e| e.to_string())?;
    let pixels: Vec<_> = rgba.iter().map(|c| (c >> 8) as u8).collect();
    Ok(ColorImage::from_rgba_unmultiplied(
        [w as usize, h as usize],
        &pixels,
    ))
}

fn render_pair(
    gpu: &mut HeadlessGpu,
    path: &Path,
    source: bool,
    job: &Request,
) -> Result<Pair<ColorImage>, String> {
    let decoded = DecodeChain::new()
        .decode_path(path)
        .map_err(|e| e.to_string())?;
    if source {
        return Ok(Pair {
            before: render(gpu, &decoded, &job.recipe)?,
            after: None,
            overwritten: false,
        });
    }
    let loaded = load_sidecar_checked(path);
    if let Some(e) = loaded.rawr_json_error {
        return Err(e.to_string());
    }
    let old = loaded.doc.active_recipe();
    let mut new = old.clone();
    new.apply_selective(&job.recipe, &job.mask);
    let mut selected = EditRecipe::default();
    selected.apply_selective(old, &job.mask);
    let overwritten = !selected.is_neutral() && &new != old;
    let before = render(gpu, &decoded, old)?;
    let after = if &new != old {
        Some(render(gpu, &decoded, &new)?)
    } else {
        None
    };
    Ok(Pair {
        before,
        after,
        overwritten,
    })
}

impl RawrApp {
    fn new_review(&self, ctx: &Context, source: PathBuf) -> Review {
        let (jobs, receive) = mpsc::sync_channel::<Request>(1);
        let (send, results) = mpsc::channel();
        let db = self.lens_db.clone();
        let context = ctx.clone();
        let workers = self.active_photo_workers.clone();
        let _ = std::thread::Builder::new()
            .name("rawr-sync-review".into())
            .spawn(move || {
                let mut pipeline = None;
                while let Ok(mut job) = receive.recv() {
                    let _guard = ActiveWorkerGuard::acquire(&workers);
                    let gpu = pipeline.get_or_insert_with(|| {
                        HeadlessGpu::with_lens_db(db.clone()).map_err(|e| e.to_string())
                    });
                    let mut output = Vec::new();
                    let mut idx = 0;
                    while idx < job.paths.len() {
                        match receive.try_recv() {
                            Ok(new) => {
                                job = new;
                                output.clear();
                                idx = 0;
                            }
                            Err(mpsc::TryRecvError::Disconnected) => return,
                            Err(mpsc::TryRecvError::Empty) => {}
                        }
                        let pair = match gpu {
                            Ok(gpu) => render_pair(gpu, &job.paths[idx], idx == 0, &job),
                            Err(e) => Err(e.clone()),
                        };
                        output.push(pair);
                        idx += 1;
                    }
                    if send.send((job.generation, output)).is_err() {
                        return;
                    }
                    context.request_repaint();
                }
            });
        Review {
            session: self.scope_session_id,
            source,
            targets: self.sync_targets(),
            exclude: Default::default(),
            page: 0,
            key: None,
            generation: 0,
            submitted: 0,
            failed: false,
            last_source: None,
            edited: self
                .all
                .iter()
                .filter(|e| e.is_edited)
                .map(|e| e.path.clone())
                .collect(),
            jobs,
            results,
            images: Vec::new(),
            split: 0.5,
            switch: None,
        }
    }

    pub(super) fn show_copy_paste(&mut self, ctx: &Context) {
        if !self.copy_paste_dialog.open
            || !matches!(
                self.copy_paste_dialog.mode,
                CopyPasteMode::SyncToTarget { .. }
            )
        {
            self.sync_review = None;
            if let Some(action) = self.copy_paste_dialog.show(ctx) {
                self.handle_copy_paste_action(action);
            }
            return;
        }
        let Some(source) = self.selected.clone() else {
            self.copy_paste_dialog.open = false;
            self.error = Some(tr("Select a source photo to sync settings.").to_owned());
            return;
        };
        if self.sync_review.is_none() {
            self.sync_review = Some(self.new_review(ctx, source.clone()));
        }
        let Some(review) = &mut self.sync_review else {
            return;
        };
        if review.session != self.scope_session_id || review.source != source {
            self.copy_paste_dialog.open = false;
            self.sync_review = None;
            self.status_banner = Some(
                tr("Photo selection changed. Reopen Sync to review the new targets.").to_owned(),
            );
            return;
        }
        let result = self
            .copy_paste_dialog
            .show_with_preview(ctx, |ui, mask, _| review.show(ui, &self.recipe, mask));
        if let Some(next) = review.switch.take() {
            let excluded = review.exclude.clone();
            let selection = if self.mode == crate::library_view::WorkspaceMode::Library
                && self.selected_paths.len() > 1
            {
                self.selected_paths.clone()
            } else {
                std::collections::HashSet::from([next.clone()])
            };
            if self.set_active_photo_with_selection(Some(next.clone()), selection, ctx) {
                let mut review = self.new_review(ctx, next);
                review.exclude = excluded
                    .into_iter()
                    .filter(|p| review.targets.contains(p))
                    .collect();
                self.sync_review = Some(review);
            }
            return;
        }
        if let Some(CopyPasteAction::Sync(mask)) = result {
            let paths = review
                .targets
                .iter()
                .filter(|p| !review.exclude.contains(*p))
                .cloned()
                .collect();
            self.clipboard_mask = mask;
            self.sync_folder_targets(paths);
        }
        if !self.copy_paste_dialog.open {
            self.sync_review = None;
        }
    }
}

fn name(p: &Path) -> String {
    p.file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}

impl Review {
    #[cfg(test)]
    pub(super) fn ready(&self) -> bool {
        !self.images.is_empty() && self.images.iter().all(Result::is_ok)
    }
    fn request(&mut self, ui: &Ui, recipe: &EditRecipe, mask: CopySyncMask) {
        if self.last_source.as_ref() != Some(recipe) {
            self.last_source = Some(recipe.clone());
            self.key = None;
        }
        if self.key != Some((self.page, mask)) {
            self.generation += 1;
            self.key = Some((self.page, mask));
            self.images.clear();
        }
        if self.submitted != self.generation && !self.failed {
            let paths = std::iter::once(self.source.clone())
                .chain(self.targets.iter().skip(2 * self.page).take(2).cloned())
                .collect();
            let req = Request {
                generation: self.generation,
                paths,
                recipe: recipe.clone(),
                mask,
            };
            match self.jobs.try_send(req) {
                Ok(()) => self.submitted = self.generation,
                Err(mpsc::TrySendError::Disconnected(_)) => self.failed = true,
                Err(mpsc::TrySendError::Full(_)) => {}
            }
        }
        loop {
            let (generation, results) = match self.results.try_recv() {
                Ok(data) => data,
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.failed = true;
                    break;
                }
            };
            if generation == self.generation {
                let texture = |i| ui.ctx().load_texture("sync_preview", i, Default::default());
                self.images = results
                    .into_iter()
                    .map(|pair| {
                        pair.map(|p| Pair {
                            before: texture(p.before),
                            after: p.after.map(texture),
                            overwritten: p.overwritten,
                        })
                    })
                    .collect();
            }
        }
        if self.images.is_empty() && !self.failed {
            ui.ctx()
                .request_repaint_after(std::time::Duration::from_millis(120));
        }
    }

    fn show(&mut self, ui: &mut Ui, recipe: &EditRecipe, mask: CopySyncMask) -> usize {
        ui.horizontal(|ui| {
            if let Some(Ok(pair)) = self.images.first() {
                ui.add(
                    egui::Image::new(&pair.before)
                        .fit_to_exact_size(vec2(70., 48.))
                        .maintain_aspect_ratio(true),
                )
                .on_hover_text(tr("Source"));
            } else {
                ui.allocate_ui(vec2(70., 48.), |ui| {
                    ui.label(tr("Source"));
                });
            }
            egui::ComboBox::from_id_salt("sync_source")
                .width((ui.available_width() - 208.).clamp(110., 190.))
                .wrap_mode(egui::TextWrapMode::Truncate)
                .selected_text(name(&self.source))
                .show_ui(ui, |ui| {
                    egui::ScrollArea::vertical().max_height(210.).show_rows(
                        ui,
                        20.,
                        self.targets.len(),
                        |ui, range| {
                            for path in &self.targets[range] {
                                if ui
                                    .selectable_label(false, name(path))
                                    .on_hover_text(path.display().to_string())
                                    .clicked()
                                {
                                    self.switch = Some(path.clone());
                                }
                            }
                        },
                    );
                });
            if ui
                .small_button(if self.exclude.is_empty() {
                    tr("Select none")
                } else {
                    tr("Select all")
                })
                .clicked()
            {
                if self.exclude.is_empty() {
                    self.exclude.extend(self.targets.iter().cloned());
                } else {
                    self.exclude.clear();
                }
            }
            if ui
                .add_enabled(self.page > 0, egui::Button::new("<"))
                .clicked()
            {
                self.page -= 1;
            }
            ui.label(format!(
                "{}/{}",
                self.page + 1,
                self.targets.len().div_ceil(2).max(1)
            ));
            if ui
                .add_enabled(
                    (self.page + 1) * 2 < self.targets.len(),
                    egui::Button::new(">"),
                )
                .clicked()
            {
                self.page += 1;
            }
        });
        self.request(ui, recipe, mask);
        if self.failed {
            ui.colored_label(Color32::LIGHT_RED, tr("Preview unavailable"));
        }
        let edited = self
            .targets
            .iter()
            .filter(|p| self.edited.contains(*p) && !self.exclude.contains(*p))
            .count();
        if edited > 0 {
            ui.colored_label(
                theme::appearance(ui).accent(),
                tr_format!(
                    "{0} targets have existing edits. Checked groups will be replaced.",
                    edited
                ),
            );
        }
        ui.columns(2, |columns| {
            for (i, column) in columns.iter_mut().enumerate() {
                if let Some(path) = self.targets.get(self.page * 2 + i) {
                    let mut included = !self.exclude.contains(path);
                    if column
                        .checkbox(&mut included, egui::RichText::new(name(path)).size(11.))
                        .on_hover_text(path.display().to_string())
                        .changed()
                    {
                        if included {
                            self.exclude.remove(path);
                        } else {
                            self.exclude.insert(path.clone());
                        }
                    }
                } else {
                    continue;
                }
                let (box_rect, r) = column.allocate_exact_size(
                    vec2(
                        column.available_width(),
                        (column.available_width() * 0.8).clamp(165., 235.),
                    ),
                    egui::Sense::click_and_drag(),
                );
                column.painter().rect_filled(box_rect, 1, theme::BG_DEEP);
                match self.images.get(i + 1) {
                    Some(Ok(pair)) => {
                        let sz = pair.before.resolution_vec2();
                        let rect = Rect::from_center_size(
                            box_rect.center(),
                            sz * (box_rect.size() / sz).min_elem(),
                        );
                        let uv = Rect::from_min_max(pos2(0., 0.), pos2(1., 1.));
                        column
                            .painter()
                            .image(pair.before.id(), rect, uv, Color32::WHITE);
                        if let Some(tex) = &pair.after {
                            if (r.dragged() || r.clicked())
                                && let Some(p) = r.interact_pointer_pos()
                            {
                                self.split = ((p.x - rect.left()) / rect.width()).clamp(0., 1.);
                            }
                            let x = rect.left() + rect.width() * self.split;
                            column.painter_at(rect.with_min_x(x)).image(
                                tex.id(),
                                rect,
                                uv,
                                Color32::WHITE,
                            );
                            column.painter().vline(
                                x,
                                rect.y_range(),
                                egui::Stroke::new(1.3, Color32::WHITE),
                            );
                            column.painter().circle_filled(
                                pos2(x, rect.center().y),
                                3.,
                                Color32::WHITE,
                            );
                            r.on_hover_cursor(egui::CursorIcon::ResizeHorizontal);
                            if pair.overwritten {
                                column.colored_label(
                                    theme::appearance(column).accent(),
                                    tr("Replaces existing edits"),
                                );
                            }
                        } else {
                            column.small(tr("Unchanged"));
                        }
                    }
                    Some(Err(e)) => {
                        column.small(tr("Preview unavailable")).on_hover_text(e);
                    }
                    None if self.failed => {}
                    None => {
                        column.put(box_rect, egui::Spinner::new().size(14.));
                    }
                }
            }
        });
        ui.small(tr(
            "Drag to compare existing edits on the left with the sync preview on the right.",
        ));
        self.targets.len() - self.exclude.len()
    }
}

#[cfg(test)]
#[test]
fn studio_sync_preview_renders_reduced_pairs_without_writing() {
    let temp = std::env::temp_dir().join(format!("rawr_preview_{}", std::process::id()));
    std::fs::create_dir_all(&temp).unwrap();
    let path = temp.join("sample.png");
    image::RgbImage::from_pixel(800, 600, image::Rgb([65, 65, 65]))
        .save(&path)
        .unwrap();
    let mut gpu = HeadlessGpu::new().unwrap();
    let job = Request {
        generation: 1,
        paths: vec![path.clone()],
        recipe: EditRecipe {
            exposure: 1.75,
            ..Default::default()
        },
        mask: CopySyncMask::default(),
    };
    let pair = render_pair(&mut gpu, &path, false, &job).unwrap();
    let after = pair.after.unwrap();
    assert_eq!(pair.before.resolution(), after.resolution());
    assert!(after.resolution()[0] <= 640);
    assert!(after.pixels()[0].r() > pair.before.pixels()[0].r());
    assert_eq!(std::fs::read_dir(&temp).unwrap().count(), 1);
    std::fs::remove_file(path).unwrap();
    std::fs::remove_dir(temp).unwrap();
}
