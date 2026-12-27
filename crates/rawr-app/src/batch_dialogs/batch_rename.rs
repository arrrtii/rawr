use super::{COLOR_CONFLICT, COLOR_CONFLICT_BG, COLOR_READY, section_label};
use crate::i18n::tr;
use crate::theme;
use egui::{Align, Align2, Color32, CornerRadius, Margin, RichText, ScrollArea, Stroke, Vec2};
use rawr_catalog::{BatchRenamePreview, CatalogEntry, preview_batch_rename_checked};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::Duration;

type PendingPreviewTask = (
    u64,
    Arc<AtomicBool>,
    mpsc::Receiver<Result<Vec<BatchRenamePreview>, String>>,
);

/// Modal state for safe live-preview Batch Rename.
pub struct BatchRenameDialogState {
    pub open: bool,
    pub template: String,
    pub start_seq: usize,
    pub(super) cached_key: Option<(String, usize, u64)>,
    pub(super) cached_previews: Vec<BatchRenamePreview>,
    pub(super) preview_revision: u64,
    pub(super) preview_error: Option<String>,
    pub(super) pending_preview: Option<PendingPreviewTask>,
}

impl Default for BatchRenameDialogState {
    fn default() -> Self {
        Self::new()
    }
}

fn batch_rename_targets_hash(entries: &[CatalogEntry]) -> u64 {
    let mut h = DefaultHasher::new();
    entries.len().hash(&mut h);
    for entry in entries {
        entry.path.hash(&mut h);
        entry.file_name.hash(&mut h);
        entry.capture_date.hash(&mut h);
        entry.camera_model.hash(&mut h);
        entry.mtime_unix.hash(&mut h);
    }
    h.finish()
}

impl BatchRenameDialogState {
    pub fn new() -> Self {
        Self {
            open: false,
            template: "{date}_{orig}_{seq:04}".to_owned(),
            start_seq: 1,
            cached_key: None,
            cached_previews: Vec::new(),
            preview_revision: 0,
            preview_error: None,
            pending_preview: None,
        }
    }

    pub fn open_dialog(&mut self) {
        self.cancel_pending_preview();
        self.open = true;
        self.cached_key = None;
        self.cached_previews.clear();
        self.preview_error = None;
    }

    /// Cancels any in-flight background preview computation and invalidates stale completions.
    pub fn cancel_pending_preview(&mut self) {
        if let Some((_, cancel, _)) = self.pending_preview.take() {
            cancel.store(true, Ordering::Release);
        }
        self.preview_revision = self.preview_revision.wrapping_add(1).max(1);
    }

    /// Closes the modal cleanly, cancelling any background preview worker and clearing cache keys.
    pub fn close_dialog(&mut self) {
        self.open = false;
        self.cancel_pending_preview();
        self.cached_key = None;
    }

    pub(super) fn poll_pending_preview(&mut self, ctx: &egui::Context) {
        let mut finished: Option<(u64, Result<Vec<BatchRenamePreview>, String>)> = None;
        if let Some((rev, _, rx)) = &self.pending_preview {
            let rev = *rev;
            match rx.try_recv() {
                Ok(res) => finished = Some((rev, res)),
                Err(mpsc::TryRecvError::Disconnected) => {
                    finished = Some((
                        rev,
                        Err(tr("Rename preview worker stopped unexpectedly.").to_owned()),
                    ));
                }
                Err(mpsc::TryRecvError::Empty) => {
                    ctx.request_repaint_after(Duration::from_millis(40));
                }
            }
        }
        if let Some((rev, res)) = finished {
            self.pending_preview = None;
            if rev == self.preview_revision {
                match res {
                    Ok(previews) => {
                        self.cached_previews = previews;
                        self.preview_error = None;
                    }
                    Err(err) => {
                        self.cached_previews.clear();
                        self.preview_error = Some(err);
                    }
                }
            }
        }
    }

    pub(super) fn refresh_previews_if_needed(
        &mut self,
        ctx: &egui::Context,
        target_entries: &[CatalogEntry],
    ) {
        self.poll_pending_preview(ctx);
        let targets_hash = batch_rename_targets_hash(target_entries);
        let cache_hit = self.cached_key.as_ref().is_some_and(|(tpl, seq, h)| {
            *seq == self.start_seq && *h == targets_hash && tpl == &self.template
        });
        if cache_hit {
            return;
        }
        self.cancel_pending_preview();
        self.cached_key = Some((self.template.clone(), self.start_seq, targets_hash));
        self.preview_error = None;
        if target_entries.is_empty() {
            self.cached_previews.clear();
            return;
        }
        let rev = self.preview_revision;
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_bg = Arc::clone(&cancel);
        let entries = target_entries.to_vec();
        let template = self.template.clone();
        let start_seq = self.start_seq;
        let ctx_bg = ctx.clone();
        let (tx, rx) = mpsc::channel();
        match std::thread::Builder::new()
            .name("rawr-rename-preview".into())
            .spawn(move || {
                let res =
                    preview_batch_rename_checked(&entries, &template, start_seq, Some(&cancel_bg));
                if !cancel_bg.load(Ordering::Acquire) {
                    let _ = tx.send(res);
                    ctx_bg.request_repaint();
                }
            }) {
            Ok(_) => {
                self.pending_preview = Some((rev, cancel, rx));
                ctx.request_repaint_after(Duration::from_millis(40));
            }
            Err(e) => {
                self.cached_previews.clear();
                self.preview_error = Some(tr_format!("Could not start rename preview: {0}", e));
            }
        }
    }

    /// Renders the Batch Rename modal with live before/after conflict detection.
    /// Returns `Some(previews)` when the user confirms a conflict-free rename batch.
    pub fn show(
        &mut self,
        ctx: &egui::Context,
        target_entries: &[CatalogEntry],
    ) -> Option<Vec<BatchRenamePreview>> {
        if !self.open {
            return None;
        }

        let mut open = self.open;
        let mut close = false;
        let mut confirmed: Option<Vec<BatchRenamePreview>> = None;

        let window_frame = egui::Frame::window(&ctx.global_style())
            .fill(theme::BG_PANEL)
            .stroke(Stroke::new(1.0, Color32::from_gray(72)));

        egui::Window::new(tr("Batch Rename Photos"))
            .id(egui::Id::unique("rawr_batch_rename_modal"))
            .open(&mut open)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .collapsible(false)
            .resizable(false)
            .frame(window_frame)
            .default_width(640.0)
            .show(ctx, |ui| {
                ui.set_min_width(612.0);

                // Template & Sequence controls
                section_label(ui, tr("FILENAME TEMPLATE"));
                ui.horizontal(|ui| {
                    ui.label(RichText::new(tr("Template")).color(theme::TEXT_MUTED));
                    ui.add(
                        egui::TextEdit::singleline(&mut self.template)
                            .hint_text("{date}_{orig}_{seq:04}")
                            .desired_width(360.0),
                    );
                    ui.add_space(6.0);
                    ui.label(RichText::new(tr("Start #")).color(theme::TEXT_MUTED));
                    ui.add(
                        egui::DragValue::new(&mut self.start_seq)
                            .range(0..=999_999)
                            .speed(1.0),
                    );
                });

                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(tr("Insert token:"))
                            .size(11.0)
                            .color(theme::TEXT_MUTED),
                    );
                    for token in ["{orig}", "{date}", "{camera}", "{seq:04}"] {
                        if ui.small_button(token).clicked() {
                            if !self.template.is_empty()
                                && !self.template.ends_with('_')
                                && !self.template.ends_with('-')
                                && !self.template.ends_with(' ')
                            {
                                self.template.push('_');
                            }
                            self.template.push_str(token);
                        }
                    }
                });

                // Recompute preview off the UI thread whenever template, start sequence, or targets change.
                self.refresh_previews_if_needed(ctx, target_entries);
                let preview_pending = self.pending_preview.is_some();
                let preview_count = self.cached_previews.len();
                let conflict_count = self.cached_previews.iter().filter(|p| p.conflict).count();

                ui.add_space(10.0);
                section_label(
                    ui,
                    &tr_format!("LIVE PREVIEW ({0} PHOTO(S))", target_entries.len()),
                );

                let table_max_h = (ctx.content_rect().height() - 290.0).max(200.0);
                egui::Frame::new()
                    .fill(theme::BG_CANVAS)
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(Margin::same(8))
                    .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                    .show(ui, |ui| {
                        // Column headers
                        ui.horizontal(|ui| {
                            ui.add_sized(
                                [230.0, 16.0],
                                egui::Label::new(
                                    RichText::new(tr("Original Name"))
                                        .size(10.5)
                                        .strong()
                                        .color(theme::TEXT_MUTED),
                                ),
                            );
                            ui.add_sized(
                                [20.0, 16.0],
                                egui::Label::new(
                                    RichText::new("->").size(10.5).color(theme::TEXT_MUTED),
                                ),
                            );
                            ui.add_sized(
                                [250.0, 16.0],
                                egui::Label::new(
                                    RichText::new(tr("New Name"))
                                        .size(10.5)
                                        .strong()
                                        .color(theme::TEXT_MUTED),
                                ),
                            );
                            ui.label(
                                RichText::new(tr("Status"))
                                    .size(10.5)
                                    .strong()
                                    .color(theme::TEXT_MUTED),
                            );
                        });
                        ui.separator();

                        if let Some(err) = &self.preview_error {
                            ui.add_space(16.0);
                            ui.vertical_centered(|ui| {
                                ui.label(
                                    RichText::new(err).size(11.5).strong().color(COLOR_CONFLICT),
                                );
                            });
                            ui.add_space(16.0);
                        } else if preview_pending && self.cached_previews.is_empty() {
                            ui.add_space(16.0);
                            ui.vertical_centered(|ui| {
                                ui.label(
                                    RichText::new(tr("Checking destination conflicts..."))
                                        .size(11.5)
                                        .color(theme::TEXT_MUTED),
                                );
                            });
                            ui.add_space(16.0);
                        } else if self.cached_previews.is_empty() {
                            ui.add_space(16.0);
                            ui.vertical_centered(|ui| {
                                ui.label(
                                    RichText::new(tr("No photos selected for renaming."))
                                        .size(11.5)
                                        .color(theme::TEXT_MUTED),
                                );
                            });
                            ui.add_space(16.0);
                        } else {
                            let row_height = 20.0;
                            ScrollArea::vertical()
                                .id_salt("rawr_batch_rename_preview_scroll")
                                .max_height(table_max_h)
                                .auto_shrink([false, false])
                                .show_rows(ui, row_height, preview_count, |ui, row_range| {
                                    for row in &self.cached_previews[row_range] {
                                        ui.horizontal(|ui| {
                                            ui.add_sized(
                                                [230.0, row_height],
                                                egui::Label::new(
                                                    RichText::new(&row.old_name)
                                                        .monospace()
                                                        .size(11.0)
                                                        .color(theme::TEXT_MUTED),
                                                )
                                                .truncate(),
                                            )
                                            .on_hover_text(&row.old_name);

                                            ui.add_sized(
                                                [20.0, row_height],
                                                egui::Label::new(
                                                    RichText::new("->")
                                                        .size(10.5)
                                                        .color(theme::TEXT_MUTED),
                                                ),
                                            );

                                            let new_color = if row.conflict {
                                                COLOR_CONFLICT
                                            } else {
                                                theme::TEXT_PRIMARY
                                            };
                                            ui.add_sized(
                                                [250.0, row_height],
                                                egui::Label::new(
                                                    RichText::new(&row.new_name)
                                                        .monospace()
                                                        .size(11.0)
                                                        .color(new_color),
                                                )
                                                .truncate(),
                                            )
                                            .on_hover_text(&row.new_name);

                                            if row.conflict {
                                                egui::Frame::new()
                                                    .fill(COLOR_CONFLICT_BG)
                                                    .corner_radius(CornerRadius::same(3))
                                                    .inner_margin(Margin::symmetric(6, 1))
                                                    .show(ui, |ui| {
                                                        ui.label(
                                                            RichText::new(tr("Conflict"))
                                                                .size(10.0)
                                                                .strong()
                                                                .color(Color32::WHITE),
                                                        );
                                                    });
                                            } else if row.old_name == row.new_name {
                                                ui.label(
                                                    RichText::new(tr("Unchanged"))
                                                        .size(10.0)
                                                        .color(theme::TEXT_MUTED),
                                                );
                                            } else {
                                                ui.label(
                                                    RichText::new(tr("Ready"))
                                                        .size(10.0)
                                                        .color(COLOR_READY),
                                                );
                                            }
                                        });
                                    }
                                });
                        }
                    });

                ui.add_space(10.0);
                ui.separator();
                ui.add_space(6.0);

                // Pinned footer
                let can_rename = !preview_pending
                    && self.preview_error.is_none()
                    && preview_count > 0
                    && conflict_count == 0
                    && !self.template.trim().is_empty();
                ui.horizontal(|ui| {
                    if let Some(err) = &self.preview_error {
                        ui.label(RichText::new(err).size(11.0).strong().color(COLOR_CONFLICT));
                    } else if preview_pending {
                        ui.label(
                            RichText::new(tr("Checking destination conflicts..."))
                                .size(11.0)
                                .color(theme::TEXT_MUTED),
                        );
                    } else if conflict_count > 0 {
                        ui.label(
                            RichText::new(tr_format!(
                                "{0} filename conflict(s) - add {seq:04} or adjust template.",
                                conflict_count
                            ))
                            .size(11.0)
                            .strong()
                            .color(COLOR_CONFLICT),
                        );
                    } else if self.template.trim().is_empty() {
                        ui.label(
                            RichText::new(tr("Enter a filename template."))
                                .size(11.0)
                                .color(theme::TEXT_MUTED),
                        );
                    } else {
                        ui.label(
                            RichText::new(tr(
                                "Sidecars (.xmp, .rawr.json), albums, and stacks stay synced.",
                            ))
                            .size(10.5)
                            .color(theme::TEXT_MUTED),
                        );
                    }

                    ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                        let rename_label = if preview_count == 1 {
                            tr("  Rename 1 Photo  ").to_owned()
                        } else {
                            tr_format!("  Rename {0} Photos  ", preview_count)
                        };
                        let btn = egui::Button::new(
                            RichText::new(rename_label).strong().color(Color32::WHITE),
                        )
                        .fill(theme::ACCENT_INDIGO);
                        if ui.add_enabled(can_rename, btn).clicked() {
                            confirmed = Some(std::mem::take(&mut self.cached_previews));
                            self.cached_key = None;
                            close = true;
                        }
                        if ui.button(tr("Cancel")).clicked() {
                            close = true;
                        }
                    });
                });
            });

        self.open = open && !close;
        if !self.open {
            self.cancel_pending_preview();
            self.cached_key = None;
        }
        confirmed
    }
}
