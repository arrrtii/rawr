use super::ImportDialogState;
use crate::i18n::tr;
use crate::library_view::ThumbnailTextureStore;
use crate::theme;
use egui::{Align, Align2, Color32, CornerRadius, Margin, RichText, ScrollArea, Stroke, Vec2};
use rawr_catalog::{Album, IngestMode, IngestProgress, ThumbnailCache};
use rawr_core::Preset;
use std::path::PathBuf;
use std::sync::atomic::Ordering;

const COLOR_SUCCESS: Color32 = Color32::from_rgb(34, 197, 94);
const COLOR_WARNING: Color32 = Color32::from_rgb(234, 179, 8);
const COLOR_ERROR: Color32 = Color32::from_rgb(248, 113, 113);

impl ImportDialogState {
    /// Renders the centered Import Photos modal window.
    pub fn show(
        &mut self,
        ctx: &egui::Context,
        presets: &[Preset],
        albums: &[Album],
        thumbs: &mut ThumbnailTextureStore,
        cache: &ThumbnailCache,
    ) -> bool {
        let running = self.is_running();
        let snap = self.progress_snapshot();

        if !self.open {
            return false;
        }

        let mut open = self.open;
        let mut close = false;
        let mut trigger_scan_dir: Option<PathBuf> = None;
        let mut trigger_import = false;

        let window_frame = egui::Frame::window(&ctx.global_style())
            .fill(theme::BG_PANEL)
            .stroke(Stroke::new(1.0, Color32::from_gray(72)));

        let body_max_h = (ctx.content_rect().height() - 175.0).max(340.0);
        let show_progress = running || snap.total > 0 || !snap.errors.is_empty();
        let split_body_h = if show_progress {
            (body_max_h - 118.0).max(240.0)
        } else {
            (body_max_h - 46.0).max(280.0)
        };

        egui::Window::new(tr("Import Photos"))
            .id(egui::Id::unique("rawr_import_modal"))
            .open(&mut open)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .collapsible(false)
            .resizable(false)
            .frame(window_frame)
            .default_width(920.0)
            .show(ctx, |ui| {
                ui.set_min_width(896.0);
                ui.set_max_width(920.0);

                // --- Top Bar: Source Picker, Subfolders, Rescan & Mode Selector ---
                ui.add_enabled_ui(!running, |ui| {
                    egui::Frame::new()
                        .fill(theme::BG_SURFACE)
                        .corner_radius(CornerRadius::same(6))
                        .inner_margin(Margin::symmetric(10, 8))
                        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                if ui.button(tr("Choose Source / SD Card...")).clicked()
                                    && let Some(folder) = rfd::FileDialog::new()
                                        .set_title(tr("Choose Source Folder or SD Card"))
                                        .pick_folder()
                                {
                                    trigger_scan_dir = Some(folder);
                                }

                                let src_display = if self.options.source_dir.as_os_str().is_empty()
                                {
                                    tr("No source selected").to_owned()
                                } else {
                                    self.options.source_dir.display().to_string()
                                };
                                egui::Frame::new()
                                    .fill(theme::BG_CANVAS)
                                    .corner_radius(CornerRadius::same(4))
                                    .inner_margin(Margin::symmetric(8, 4))
                                    .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                                    .show(ui, |ui| {
                                        ui.set_width(220.0);
                                        let color =
                                            if self.options.source_dir.as_os_str().is_empty() {
                                                theme::TEXT_MUTED
                                            } else {
                                                theme::TEXT_PRIMARY
                                            };
                                        ui.add(
                                            egui::Label::new(
                                                RichText::new(&src_display)
                                                    .monospace()
                                                    .size(11.0)
                                                    .color(color),
                                            )
                                            .truncate(),
                                        )
                                        .on_hover_text(&src_display);
                                    });

                                if ui
                                    .checkbox(
                                        &mut self.options.include_subfolders,
                                        tr("Include Subfolders"),
                                    )
                                    .changed()
                                    && !self.options.source_dir.as_os_str().is_empty()
                                {
                                    trigger_scan_dir = Some(self.options.source_dir.clone());
                                }

                                let can_rescan = !self.options.source_dir.as_os_str().is_empty()
                                    && !self.scanning;
                                if ui
                                    .add_enabled(can_rescan, egui::Button::new(tr("Rescan")))
                                    .clicked()
                                {
                                    trigger_scan_dir = Some(self.options.source_dir.clone());
                                }

                                ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                                    for (mode, label) in [
                                        (IngestMode::AddInPlace, tr("Add in Place")),
                                        (IngestMode::Move, tr("Move")),
                                        (IngestMode::Copy, tr("Copy")),
                                    ] {
                                        let selected = self.options.mode == mode;
                                        if ui
                                            .add(egui::Button::selectable(selected, label))
                                            .clicked()
                                            && !selected
                                        {
                                            self.options.mode = mode;
                                        }
                                    }
                                });
                            });
                        });
                });

                ui.add_space(8.0);

                // --- Split 2-Column Body (Left ~62% Candidate Grid | Right ~38% Inspector) ---
                let avail_w = ui.available_width();
                let gap_w = 12.0;
                let left_w = ((avail_w - gap_w) * 0.62).floor().max(420.0);
                let right_w = (avail_w - gap_w - left_w).max(260.0);

                ui.horizontal_top(|ui| {
                    ui.spacing_mut().item_spacing.x = gap_w;

                    // LEFT COLUMN: Candidate Photo Picker Grid
                    if let Some(folder) = self.render_candidates_column(
                        ui,
                        thumbs,
                        cache,
                        running,
                        Vec2::new(left_w, split_body_h),
                    ) {
                        trigger_scan_dir = Some(folder);
                    }

                    // RIGHT COLUMN: Ingest Settings Inspector
                    ui.vertical(|ui| {
                        ui.set_width(right_w);
                        ui.set_min_height(split_body_h);
                        ui.set_max_height(split_body_h);

                        egui::Frame::new()
                            .fill(theme::BG_SURFACE)
                            .corner_radius(CornerRadius::same(6))
                            .inner_margin(Margin::same(10))
                            .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                            .show(ui, |ui| {
                                ScrollArea::vertical()
                                    .id_salt("rawr_import_inspector_scroll")
                                    .max_height((split_body_h - 22.0).max(180.0))
                                    .auto_shrink([false, false])
                                    .show(ui, |ui| {
                                        ui.set_width((right_w - 30.0).max(220.0));
                                        ui.add_enabled_ui(!running, |ui| {
                                            self.render_inspector(
                                                ui,
                                                presets,
                                                albums,
                                                &mut trigger_scan_dir,
                                            );
                                        });
                                    });
                            });
                    });
                });

                // --- Progress Panel (Running or Completed) ---
                if show_progress {
                    ui.add_space(8.0);
                    render_ingest_progress(ui, running, &snap);
                }

                ui.add_space(10.0);
                ui.separator();
                ui.add_space(6.0);

                // --- Pinned Footer ---
                let import_count = self.effective_selected_count();
                let needs_dest = self.options.mode != IngestMode::AddInPlace
                    && self.options.dest_dir.as_os_str().is_empty();
                let can_import = !self.scanning && import_count > 0 && !needs_dest;

                ui.horizontal(|ui| {
                    if !running {
                        if needs_dest {
                            ui.label(
                                RichText::new(tr("Choose a destination folder for Copy / Move."))
                                    .size(11.0)
                                    .color(COLOR_WARNING),
                            );
                        } else if self.scanning {
                            ui.label(
                                RichText::new(tr("Scanning source directory..."))
                                    .size(11.0)
                                    .color(theme::TEXT_MUTED),
                            );
                        } else if import_count == 0 && !self.candidates.is_empty() {
                            ui.label(
                                RichText::new(tr("Select at least one photo to import."))
                                    .size(11.0)
                                    .color(theme::TEXT_MUTED),
                            );
                        }
                    }

                    ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                        if running {
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new(tr("Cancel Import"))
                                            .strong()
                                            .color(Color32::WHITE),
                                    )
                                    .fill(Color32::from_rgb(185, 28, 28)),
                                )
                                .clicked()
                            {
                                self.cancel_flag.store(true, Ordering::Release);
                            }
                        } else {
                            let import_label = if import_count == 1 {
                                tr("  Import 1 Photo  ").to_owned()
                            } else {
                                tr_format!("  Import {0} Photos  ", import_count)
                            };
                            let import_btn = egui::Button::new(
                                RichText::new(import_label).strong().color(Color32::WHITE),
                            )
                            .fill(theme::ACCENT_INDIGO);
                            if ui.add_enabled(can_import, import_btn).clicked() {
                                trigger_import = true;
                            }
                            if ui.button(tr("Close")).clicked() {
                                close = true;
                            }
                        }
                    });
                });
            });

        if !running {
            self.open = open && !close;
        }

        if let Some(dir) = trigger_scan_dir {
            self.start_scan(dir, ctx.clone());
        }
        trigger_import
    }
}

fn render_ingest_progress(ui: &mut egui::Ui, running: bool, snap: &IngestProgress) {
    egui::Frame::new()
        .fill(theme::BG_CANVAS)
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::same(8))
        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
        .show(ui, |ui| {
            let pct = (snap.fraction() * 100.0).round() as u32;
            ui.add(
                egui::ProgressBar::new(snap.fraction())
                    .text(format!("{} / {} ({pct}%)", snap.completed, snap.total)),
            );
            ui.add_space(4.0);

            if running {
                ui.label(
                    RichText::new(tr_format!("Importing: {0}", snap.current_file))
                        .size(11.0)
                        .color(theme::TEXT_PRIMARY),
                );
            } else if snap.finished {
                let status_color = if snap.errors.is_empty() {
                    COLOR_SUCCESS
                } else {
                    COLOR_WARNING
                };
                ui.label(
                    RichText::new(tr_format!(
                        "Completed: {0} imported | {1} skipped duplicate(s) | {2} error(s)",
                        snap.imported_paths.len(),
                        snap.skipped_duplicates,
                        snap.errors.len()
                    ))
                    .strong()
                    .size(11.0)
                    .color(status_color),
                );
            }

            if !snap.errors.is_empty() {
                ui.add_space(4.0);
                ScrollArea::vertical()
                    .id_salt("rawr_import_errors_scroll")
                    .max_height(52.0)
                    .show(ui, |ui| {
                        for err in &snap.errors {
                            ui.label(
                                RichText::new(format!("- {err}"))
                                    .size(10.0)
                                    .color(COLOR_ERROR),
                            );
                        }
                    });
            }
        });
}
