use super::ui::open_folder_in_file_manager;
use super::{ExportBatchState, ExportBatchStatus, ExportDialogState};
use crate::i18n::tr;
use crate::theme;
use egui::{Align, Align2, Color32, CornerRadius, Margin, RichText, ScrollArea, Stroke, Vec2};
use std::path::PathBuf;

impl ExportDialogState {
    /// Keep the queue accessible as a status dot if the localized summary won't fit.
    pub fn render_top_bar_pill(&mut self, ui: &mut egui::Ui) {
        let batches = self.batch_statuses();
        let running = batches
            .iter()
            .find(|b| b.state == ExportBatchState::Running)
            .or_else(|| batches.iter().find(|b| b.state == ExportBatchState::Queued));
        let queued_extra = batches
            .iter()
            .filter(|b| b.state == ExportBatchState::Queued)
            .count()
            .saturating_sub(usize::from(
                running.is_some_and(|b| b.state == ExportBatchState::Queued),
            ));

        let (label, dot_color, progress_frac, hover_text) = if let Some(active) = running {
            let pct = (active.fraction() * 100.0).round() as u32;
            let text = if queued_extra > 0 {
                tr_format!(
                    "Export {0}/{1} ({2}%) Q+{3}",
                    active.completed,
                    active.total,
                    pct,
                    queued_extra
                )
            } else {
                tr_format!("Export {0}/{1} ({2}%)", active.completed, active.total, pct)
            };
            let hover = if active.current_file.is_empty() {
                tr_format!(
                    "{0} - Initializing export worker (click to open Export Queue)",
                    active.label
                )
            } else {
                tr_format!(
                    "{0} - Processing {1} (click to open Export Queue)",
                    active.label,
                    active.current_file
                )
            };
            (
                text,
                Color32::from_rgb(130, 170, 255),
                Some(active.fraction()),
                hover,
            )
        } else {
            let finished: Vec<&ExportBatchStatus> =
                batches.iter().filter(|b| b.state.is_finished()).collect();
            let total_errors: usize = finished.iter().map(|b| b.errors.len()).sum();
            let total_succeeded: usize = finished.iter().map(|b| b.succeeded).sum();
            let any_cancelled = finished
                .iter()
                .any(|b| b.state == ExportBatchState::Cancelled);

            if total_errors > 0 {
                (
                    tr_format!("Export {0} err", total_errors),
                    Color32::from_rgb(234, 179, 8),
                    None,
                    tr_format!(
                        "{0} exported, {1} error(s) (click to inspect)",
                        total_succeeded,
                        total_errors
                    ),
                )
            } else if total_succeeded > 0 {
                (
                    tr_format!("Exported {0}", total_succeeded),
                    Color32::from_rgb(34, 197, 94),
                    None,
                    tr_format!(
                        "{0} photo(s) exported (click to open Export Queue)",
                        total_succeeded
                    ),
                )
            } else if any_cancelled {
                (
                    tr("Export cancelled").to_owned(),
                    theme::TEXT_MUTED,
                    None,
                    tr("Export cancelled (click to open Export Queue)").to_owned(),
                )
            } else {
                (
                    tr("Export Queue").to_owned(),
                    theme::TEXT_MUTED,
                    None,
                    tr("Open background Export Queue").to_owned(),
                )
            }
        };

        let text_color = if self.queue_popover_open {
            Color32::WHITE
        } else {
            theme::TEXT_PRIMARY
        };
        let galley =
            ui.painter()
                .layout_no_wrap(label, egui::FontId::proportional(11.0), text_color);

        let pill_height = 22.0;
        let left_pad = 8.0;
        let dot_diameter = 6.0;
        let dot_gap = 6.0;
        let right_pad = 8.0;
        let full_width = left_pad + dot_diameter + dot_gap + galley.size().x + right_pad;
        let compact = full_width > ui.available_width();
        let pill_width = if compact { pill_height } else { full_width };

        let (rect, response) =
            ui.allocate_exact_size(Vec2::new(pill_width, pill_height), egui::Sense::click());

        let bg_fill = if self.queue_popover_open || response.hovered() {
            theme::BG_SURFACE_HOVER
        } else {
            theme::BG_CONTROL
        };
        let border_color = if self.queue_popover_open || response.hovered() {
            Color32::from_gray(104)
        } else {
            theme::BORDER_SUBTLE
        };

        let radius = CornerRadius::same(11);
        let painter = ui.painter();
        painter.rect_filled(rect, radius, bg_fill);

        if let Some(frac) = progress_frac {
            let fill_w = (rect.width() * frac.clamp(0.0, 1.0)).max(0.0);
            if fill_w > 1.0 {
                let fill_rect =
                    egui::Rect::from_min_size(rect.min, Vec2::new(fill_w, rect.height()));
                painter.with_clip_rect(fill_rect).rect_filled(
                    rect,
                    radius,
                    Color32::from_rgba_unmultiplied(92, 130, 210, 56),
                );
            }
        }

        painter.rect_stroke(
            rect,
            radius,
            Stroke::new(1.0, border_color),
            egui::StrokeKind::Inside,
        );

        let dot_center = egui::pos2(rect.left() + left_pad + dot_diameter * 0.5, rect.center().y);
        painter.circle_filled(dot_center, dot_diameter * 0.5, dot_color);

        let text_pos = egui::pos2(
            rect.left() + left_pad + dot_diameter + dot_gap,
            rect.center().y - galley.size().y * 0.5,
        );
        response.widget_info(|| {
            egui::WidgetInfo::labeled(egui::Role::Button, ui.is_enabled(), galley.text())
        });
        let hover_text = if compact {
            format!("{}\n{hover_text}", galley.text())
        } else {
            painter.galley(text_pos, galley, text_color);
            hover_text
        };

        if response.on_hover_text(hover_text).clicked() {
            self.set_queue_popover_open(!self.queue_popover_open);
        }
    }

    /// Renders the compact floating **Export Queue** panel when open.
    pub fn show_queue_panel(&mut self, ctx: &egui::Context) {
        if !self.queue_popover_open {
            return;
        }

        let mut popover_open = self.queue_popover_open;
        let batches = self.batch_statuses();
        let running_count = batches
            .iter()
            .filter(|b| b.state == ExportBatchState::Running)
            .count();
        let queued_count = batches
            .iter()
            .filter(|b| b.state == ExportBatchState::Queued)
            .count();
        let finished_count = batches.iter().filter(|b| b.state.is_finished()).count();

        let mut cancel_ids: Vec<u64> = Vec::new();
        let mut open_dirs: Vec<PathBuf> = Vec::new();
        let mut clear_finished = false;
        let mut open_new_export = false;

        let window_frame = egui::Frame::window(&ctx.global_style())
            .fill(theme::BG_PANEL)
            .stroke(Stroke::new(1.0, Color32::from_gray(72)));

        egui::Window::new(tr("Export Queue"))
            .open(&mut popover_open)
            .anchor(Align2::RIGHT_TOP, Vec2::new(-12.0, 40.0))
            .collapsible(false)
            .resizable(false)
            .frame(window_frame)
            .default_width(390.0)
            .show(ctx, |ui| {
                ui.set_min_width(374.0);
                ui.set_max_width(374.0);

                ui.horizontal(|ui| {
                    let summary = if running_count > 0 && queued_count > 0 {
                        tr_format!("{0} running, {1} queued", running_count, queued_count)
                    } else if running_count > 0 {
                        tr_format!("{0} running", running_count)
                    } else if queued_count > 0 {
                        tr_format!("{0} queued", queued_count)
                    } else if finished_count > 0 {
                        tr_format!("{0} finished", finished_count)
                    } else {
                        tr("Queue idle").to_owned()
                    };
                    ui.label(RichText::new(summary).size(11.0).color(theme::TEXT_MUTED));

                    ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                        if ui.small_button(tr("New Export...")).clicked() {
                            open_new_export = true;
                        }
                        if ui
                            .add_enabled(
                                finished_count > 0,
                                egui::Button::new(tr("Clear Finished")).small(),
                            )
                            .clicked()
                        {
                            clear_finished = true;
                        }
                    });
                });

                ui.add_space(6.0);
                ui.separator();
                ui.add_space(6.0);

                if batches.is_empty() {
                    ui.label(
                        RichText::new(tr(
                            "No export batches yet. Click New Export... to queue a batch.",
                        ))
                        .size(11.5)
                        .color(theme::TEXT_MUTED),
                    );
                    return;
                }

                // Order: Running first, Queued in FIFO order, then recent finished newest-first.
                let mut ordered: Vec<&ExportBatchStatus> = Vec::with_capacity(batches.len());
                ordered.extend(
                    batches
                        .iter()
                        .filter(|b| b.state == ExportBatchState::Running),
                );
                ordered.extend(
                    batches
                        .iter()
                        .filter(|b| b.state == ExportBatchState::Queued),
                );
                ordered.extend(batches.iter().rev().filter(|b| b.state.is_finished()));

                ScrollArea::vertical()
                    .id_salt("rawr_export_queue_panel_scroll")
                    .max_height(360.0)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        for batch in ordered {
                            egui::Frame::new()
                                .fill(theme::BG_SURFACE)
                                .corner_radius(CornerRadius::same(4))
                                .inner_margin(Margin::same(8))
                                .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                                .show(ui, |ui| {
                                    ui.set_width(350.0);

                                    // Row 1: Batch label + state badge
                                    ui.horizontal(|ui| {
                                        ui.add(
                                            egui::Label::new(
                                                RichText::new(&batch.label)
                                                    .strong()
                                                    .size(11.5)
                                                    .color(theme::TEXT_PRIMARY),
                                            )
                                            .truncate(),
                                        )
                                        .on_hover_text(
                                            format!("{} [{}]", batch.label, batch.format_label),
                                        );

                                        ui.with_layout(
                                            egui::Layout::right_to_left(Align::Center),
                                            |ui| {
                                                let (badge_text, badge_color) = match batch.state {
                                                    ExportBatchState::Running => (
                                                        tr(batch.state.label()).to_owned(),
                                                        Color32::from_rgb(130, 170, 255),
                                                    ),
                                                    ExportBatchState::Queued => (
                                                        tr(batch.state.label()).to_owned(),
                                                        theme::TEXT_MUTED,
                                                    ),
                                                    ExportBatchState::Completed => (
                                                        tr(batch.state.label()).to_owned(),
                                                        Color32::from_rgb(34, 197, 94),
                                                    ),
                                                    ExportBatchState::CompletedWithErrors => (
                                                        tr_format!("{0} err", batch.errors.len()),
                                                        Color32::from_rgb(234, 179, 8),
                                                    ),
                                                    ExportBatchState::Cancelled => (
                                                        tr(batch.state.label()).to_owned(),
                                                        theme::TEXT_MUTED,
                                                    ),
                                                };
                                                ui.label(
                                                    RichText::new(badge_text)
                                                        .size(10.5)
                                                        .strong()
                                                        .color(badge_color),
                                                );
                                            },
                                        );
                                    });

                                    ui.add_space(4.0);

                                    // Row 2: Progress bar
                                    let pct = (batch.fraction() * 100.0).round() as u32;
                                    ui.add(
                                        egui::ProgressBar::new(batch.fraction())
                                            .desired_height(14.0)
                                            .text(format!(
                                                "{}/{} ({pct}%)",
                                                batch.completed, batch.total
                                            )),
                                    );

                                    ui.add_space(4.0);

                                    // Row 3: Current file / status line
                                    let subtitle = match batch.state {
                                        ExportBatchState::Running => {
                                            if batch.current_file.is_empty() {
                                                tr("Initializing GPU...").to_owned()
                                            } else {
                                                tr_format!("Processing: {0}", batch.current_file)
                                            }
                                        }
                                        ExportBatchState::Queued => {
                                            tr_format!(
                                                "Waiting in queue ({0} photo(s))",
                                                batch.total
                                            )
                                        }
                                        ExportBatchState::Completed => {
                                            tr_format!(
                                                "Exported {0}/{1} photo(s)",
                                                batch.succeeded,
                                                batch.total
                                            )
                                        }
                                        ExportBatchState::CompletedWithErrors => {
                                            tr_format!(
                                                "Exported {0}/{1} ({2} error(s))",
                                                batch.succeeded,
                                                batch.total,
                                                batch.errors.len()
                                            )
                                        }
                                        ExportBatchState::Cancelled => {
                                            tr_format!(
                                                "Cancelled ({0}/{1} exported)",
                                                batch.succeeded,
                                                batch.total
                                            )
                                        }
                                    };
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(&subtitle)
                                                .size(10.5)
                                                .color(theme::TEXT_MUTED),
                                        )
                                        .truncate(),
                                    )
                                    .on_hover_text(&subtitle);

                                    if !batch.errors.is_empty() {
                                        ui.add_space(3.0);
                                        for err in batch.errors.iter().take(3) {
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(format!("- {err}"))
                                                        .size(10.0)
                                                        .color(Color32::from_rgb(248, 113, 113)),
                                                )
                                                .truncate(),
                                            )
                                            .on_hover_text(err);
                                        }
                                        if batch.errors.len() > 3 {
                                            ui.label(
                                                RichText::new(tr_format!(
                                                    "... and {0} more error(s)",
                                                    batch.errors.len() - 3
                                                ))
                                                .size(10.0)
                                                .color(theme::TEXT_MUTED),
                                            );
                                        }
                                    }

                                    ui.add_space(5.0);

                                    // Row 4: Destination path + per-batch actions
                                    ui.horizontal(|ui| {
                                        let dir_str = batch.output_dir.display().to_string();
                                        ui.add(
                                            egui::Label::new(
                                                RichText::new(&dir_str)
                                                    .monospace()
                                                    .size(10.0)
                                                    .color(theme::TEXT_MUTED),
                                            )
                                            .truncate(),
                                        )
                                        .on_hover_text(&dir_str);

                                        ui.with_layout(
                                            egui::Layout::right_to_left(Align::Center),
                                            |ui| {
                                                if batch.state.is_active()
                                                    && ui
                                                        .small_button(tr("Cancel"))
                                                        .on_hover_text(tr(
                                                            "Cancel this export batch",
                                                        ))
                                                        .clicked()
                                                {
                                                    cancel_ids.push(batch.id);
                                                }
                                                if !batch.output_dir.as_os_str().is_empty()
                                                    && ui
                                                        .small_button(tr("Open Folder"))
                                                        .on_hover_text(
                                                            batch.output_dir.display().to_string(),
                                                        )
                                                        .clicked()
                                                {
                                                    open_dirs.push(batch.output_dir.clone());
                                                }
                                            },
                                        );
                                    });
                                });
                            ui.add_space(6.0);
                        }
                    });
            });

        for id in cancel_ids {
            self.cancel_batch(id);
        }
        for dir in open_dirs {
            open_folder_in_file_manager(&dir);
        }
        if clear_finished {
            self.clear_finished_batches();
        }
        if open_new_export {
            self.open = true;
        }
        if !popover_open {
            self.set_queue_popover_open(false);
        }
    }
}
