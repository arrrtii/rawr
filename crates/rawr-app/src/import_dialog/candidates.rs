use super::ImportDialogState;
use crate::i18n::tr;
use crate::library_view::ThumbnailTextureStore;
use crate::theme;
use egui::{
    Align, Align2, Color32, CornerRadius, FontId, Margin, Pos2, Rect, RichText, ScrollArea, Sense,
    Stroke, StrokeKind, Vec2,
};
use rawr_catalog::{IngestCandidate, ThumbnailCache};
use std::path::PathBuf;

const COLOR_DUPLICATE_BG: Color32 = Color32::from_rgb(217, 119, 6);
const UV_FULL: Rect = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
const GRID_COLS: usize = 4;

impl ImportDialogState {
    pub(super) fn render_candidates_column(
        &mut self,
        ui: &mut egui::Ui,
        thumbs: &mut ThumbnailTextureStore,
        cache: &ThumbnailCache,
        running: bool,
        size: Vec2,
    ) -> Option<PathBuf> {
        let left_w = size.x;
        let split_body_h = size.y;
        let ctx = ui.ctx().clone();
        let mut trigger_scan_dir: Option<PathBuf> = None;

        ui.vertical(|ui| {
            ui.set_width(left_w);
            ui.set_min_height(split_body_h);
            ui.set_max_height(split_body_h);

            let total_found = self.candidates.len();
            let selected_eff = self.effective_selected_count();
            let dup_count = self.candidates.iter().filter(|c| c.is_duplicate).count();

            // Grid header toolbar
            ui.add_enabled_ui(!running && !self.scanning, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    if ui
                        .add_enabled(total_found > 0, egui::Button::new(tr("Check All")).small())
                        .clicked()
                    {
                        for c in &mut self.candidates {
                            c.selected = true;
                        }
                    }
                    if ui
                        .add_enabled(
                            total_found > 0,
                            egui::Button::new(tr("Uncheck All")).small(),
                        )
                        .clicked()
                    {
                        for c in &mut self.candidates {
                            c.selected = false;
                        }
                    }
                    if ui
                        .add_enabled(total_found > 0, egui::Button::new(tr("New Only")).small())
                        .on_hover_text(tr("Select only photos not suspected as duplicates"))
                        .clicked()
                    {
                        for c in &mut self.candidates {
                            c.selected = !c.is_duplicate;
                        }
                    }

                    ui.checkbox(
                        &mut self.options.skip_duplicates,
                        tr("Skip Suspected Duplicates"),
                    );

                    ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                        let badge_text = if dup_count > 0 {
                            tr_format!(
                                "{0} of {1} selected ({2} dup)",
                                selected_eff,
                                total_found,
                                dup_count
                            )
                        } else {
                            tr_format!("{0} of {1} selected", selected_eff, total_found)
                        };
                        egui::Frame::new()
                            .fill(theme::BG_CONTROL)
                            .corner_radius(CornerRadius::same(4))
                            .inner_margin(Margin::symmetric(7, 2))
                            .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new(badge_text)
                                        .monospace()
                                        .size(10.5)
                                        .color(theme::TEXT_PRIMARY),
                                );
                            });
                    });
                });
            });

            ui.add_space(6.0);

            let grid_box_h = (split_body_h - 36.0).max(180.0);
            egui::Frame::new()
                .fill(theme::BG_CANVAS)
                .corner_radius(CornerRadius::same(6))
                .inner_margin(Margin::same(8))
                .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                .show(ui, |ui| {
                    ui.set_width((left_w - 18.0).max(380.0));
                    ui.set_min_height((grid_box_h - 18.0).max(160.0));

                    if self.scanning {
                        ui.allocate_ui_with_layout(
                            Vec2::new(ui.available_width(), (grid_box_h - 20.0).max(160.0)),
                            egui::Layout::centered_and_justified(egui::Direction::TopDown),
                            |ui| {
                                ui.vertical_centered(|ui| {
                                    ui.spinner();
                                    ui.add_space(8.0);
                                    ui.label(
                                        RichText::new(tr("Scanning source folder..."))
                                            .size(12.5)
                                            .color(theme::TEXT_PRIMARY),
                                    );
                                });
                            },
                        );
                    } else if self.options.source_dir.as_os_str().is_empty() {
                        ui.allocate_ui_with_layout(
                            Vec2::new(ui.available_width(), (grid_box_h - 20.0).max(160.0)),
                            egui::Layout::centered_and_justified(egui::Direction::TopDown),
                            |ui| {
                                ui.vertical_centered(|ui| {
                                    ui.label(
                                        RichText::new(tr("Select an SD card or folder to import"))
                                            .strong()
                                            .size(13.5)
                                            .color(theme::TEXT_PRIMARY),
                                    );
                                    ui.add_space(6.0);
                                    ui.label(
                                        RichText::new(tr(
                                            "RAW, DNG, JPEG, TIFF, and PNG photos will appear here for visual selection.",
                                        ))
                                        .size(11.0)
                                        .color(theme::TEXT_MUTED),
                                    );
                                    ui.add_space(10.0);
                                    if ui
                                        .add_enabled(
                                            !running,
                                            egui::Button::new(tr("  Choose Source / SD Card...  ")),
                                        )
                                        .clicked()
                                        && let Some(folder) = rfd::FileDialog::new()
                                            .set_title(tr("Choose Source Folder or SD Card"))
                                            .pick_folder()
                                    {
                                        trigger_scan_dir = Some(folder);
                                    }
                                });
                            },
                        );
                    } else if self.candidates.is_empty() {
                        ui.allocate_ui_with_layout(
                            Vec2::new(ui.available_width(), (grid_box_h - 20.0).max(160.0)),
                            egui::Layout::centered_and_justified(egui::Direction::TopDown),
                            |ui| {
                                ui.vertical_centered(|ui| {
                                    ui.label(
                                        RichText::new(tr("No supported photos found"))
                                            .strong()
                                            .size(13.0)
                                            .color(theme::TEXT_PRIMARY),
                                    );
                                    ui.add_space(4.0);
                                    ui.label(
                                        RichText::new(tr(
                                            "Try enabling \"Include Subfolders\" or choosing another source directory.",
                                        ))
                                        .size(11.0)
                                        .color(theme::TEXT_MUTED),
                                    );
                                });
                            },
                        );
                    } else {
                        let gap = 8.0;
                        let inner_w = (ui.available_width() - 12.0).max(320.0);
                        let card_w = ((inner_w - gap * (GRID_COLS as f32 - 1.0)) / GRID_COLS as f32)
                            .max(92.0);
                        let thumb_h = (card_w * 0.72).round();
                        let card_h = thumb_h + 44.0;
                        let num_rows = self.candidates.len().div_ceil(GRID_COLS);
                        let skip_dups = self.options.skip_duplicates;

                        ScrollArea::vertical()
                            .id_salt("rawr_import_candidates_scroll")
                            .max_height((grid_box_h - 18.0).max(160.0))
                            .auto_shrink([false, false])
                            .show_rows(ui, card_h, num_rows, |ui, row_range| {
                                ui.spacing_mut().item_spacing = Vec2::new(gap, gap);
                                for row in row_range {
                                    let start = row * GRID_COLS;
                                    let end = (start + GRID_COLS).min(self.candidates.len());
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing.x = gap;
                                        for candidate in &mut self.candidates[start..end] {
                                            let tex = thumbs.get_or_request(
                                                &candidate.path,
                                                cache,
                                                &ctx,
                                            );
                                            render_candidate_card(
                                                ui,
                                                candidate,
                                                tex,
                                                skip_dups,
                                                !running,
                                                Vec2::new(card_w, card_h),
                                                thumb_h,
                                            );
                                        }
                                    });
                                }
                            });
                    }
                });
        });

        trigger_scan_dir
    }
}

fn render_candidate_card(
    ui: &mut egui::Ui,
    candidate: &mut IngestCandidate,
    tex: Option<&egui::TextureHandle>,
    skip_duplicates: bool,
    interactive: bool,
    card_size: Vec2,
    thumb_h: f32,
) {
    let sense = if interactive {
        Sense::click()
    } else {
        Sense::hover()
    };
    let (rect, response) = ui.allocate_exact_size(card_size, sense);
    if interactive && response.clicked() {
        candidate.selected = !candidate.selected;
    }

    let skipped_dup = skip_duplicates && candidate.is_duplicate;
    let active_import = candidate.selected && !skipped_dup;
    let painter = ui.painter();

    let bg = if active_import {
        theme::BG_SURFACE
    } else if response.hovered() && interactive {
        theme::BG_CONTROL
    } else {
        theme::BG_PANEL
    };
    let border = if active_import {
        Stroke::new(1.5, theme::ACCENT_INDIGO)
    } else if response.hovered() && interactive {
        Stroke::new(1.0, theme::ACCENT_INDIGO_HOVER.gamma_multiply(0.6))
    } else {
        Stroke::new(1.0, theme::BORDER_HAIRLINE)
    };
    painter.rect(rect, CornerRadius::same(6), bg, border, StrokeKind::Inside);

    // Thumbnail area
    let thumb_rect = Rect::from_min_size(
        Pos2::new(rect.left() + 5.0, rect.top() + 5.0),
        Vec2::new((card_size.x - 10.0).max(16.0), (thumb_h - 4.0).max(16.0)),
    );
    painter.rect_filled(thumb_rect, CornerRadius::same(4), theme::BG_CANVAS);

    let tint = if active_import {
        Color32::WHITE
    } else {
        Color32::from_rgba_unmultiplied(255, 255, 255, 115)
    };
    if let Some(handle) = tex {
        let fit = aspect_fit_rect(thumb_rect.shrink(2.0), handle.resolution_vec2());
        painter.image(handle.id(), fit, UV_FULL, tint);
    } else {
        painter.text(
            thumb_rect.center(),
            Align2::CENTER_CENTER,
            "...",
            FontId::proportional(11.0),
            theme::TEXT_MUTED,
        );
    }

    // Top-left checkbox
    let cb_rect = Rect::from_min_size(
        Pos2::new(thumb_rect.left() + 5.0, thumb_rect.top() + 5.0),
        Vec2::splat(16.0),
    );
    let cb_fill = if candidate.selected {
        theme::ACCENT_INDIGO
    } else {
        Color32::from_rgba_unmultiplied(17, 17, 19, 210)
    };
    let cb_stroke = if candidate.selected {
        Stroke::new(1.0, Color32::WHITE)
    } else {
        Stroke::new(1.0, theme::TEXT_MUTED)
    };
    painter.rect(
        cb_rect,
        CornerRadius::same(3),
        cb_fill,
        cb_stroke,
        StrokeKind::Inside,
    );
    if candidate.selected {
        let p0 = Pos2::new(cb_rect.left() + 3.5, cb_rect.center().y + 0.5);
        let p1 = Pos2::new(cb_rect.center().x - 1.0, cb_rect.bottom() - 4.0);
        let p2 = Pos2::new(cb_rect.right() - 3.5, cb_rect.top() + 4.5);
        painter.line_segment([p0, p1], Stroke::new(1.8, Color32::WHITE));
        painter.line_segment([p1, p2], Stroke::new(1.8, Color32::WHITE));
    }

    // Top-right Amber "Duplicate" badge
    if candidate.is_duplicate {
        let badge_w = 54.0;
        let badge_h = 15.0;
        let badge_rect = Rect::from_min_size(
            Pos2::new(thumb_rect.right() - badge_w - 4.0, thumb_rect.top() + 5.0),
            Vec2::new(badge_w, badge_h),
        );
        painter.rect_filled(badge_rect, CornerRadius::same(3), COLOR_DUPLICATE_BG);
        painter.text(
            badge_rect.center(),
            Align2::CENTER_CENTER,
            tr("Duplicate"),
            FontId::proportional(9.5),
            Color32::WHITE,
        );
    }

    // Footer: Filename, Capture Date & File Size
    let footer_top = thumb_rect.bottom() + 4.0;
    let name_color = if active_import {
        theme::TEXT_PRIMARY
    } else {
        theme::TEXT_MUTED
    };
    let mut name_job = egui::text::LayoutJob::simple_singleline(
        candidate.file_name.clone(),
        FontId::proportional(10.5),
        name_color,
    );
    name_job.wrap = egui::text::TextWrapping::truncate_at_width((card_size.x - 12.0).max(20.0));
    painter.galley(
        Pos2::new(rect.left() + 6.0, footer_top),
        painter.layout_job(name_job),
        name_color,
    );

    let meta_y = footer_top + 16.0;
    painter.text(
        Pos2::new(rect.left() + 6.0, meta_y),
        Align2::LEFT_TOP,
        &candidate.capture_date,
        FontId::monospace(9.0),
        theme::TEXT_MUTED,
    );
    painter.text(
        Pos2::new(rect.right() - 6.0, meta_y),
        Align2::RIGHT_TOP,
        format_file_size(candidate.file_size),
        FontId::monospace(9.0),
        theme::TEXT_MUTED,
    );

    if candidate.is_duplicate && skip_duplicates {
        response.on_hover_text(tr_format!(
            "{0} - suspected duplicate (will be skipped while \"Skip Suspected Duplicates\" is checked)",
            candidate.file_name
        ));
    } else {
        response.on_hover_text(format!(
            "{}\n{} - {}",
            candidate.file_name,
            candidate.capture_date,
            format_file_size(candidate.file_size)
        ));
    }
}

fn aspect_fit_rect(bounds: Rect, image_size: Vec2) -> Rect {
    if image_size.x <= 0.0 || image_size.y <= 0.0 {
        return bounds;
    }
    let scale = (bounds.width() / image_size.x).min(bounds.height() / image_size.y);
    let fitted = image_size * scale;
    Rect::from_center_size(bounds.center(), fitted)
}

fn format_file_size(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = KB * 1024.0;
    const GB: f64 = MB * 1024.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.1} GB", b / GB)
    } else if b >= MB {
        format!("{:.1} MB", b / MB)
    } else if b >= KB {
        format!("{:.0} KB", b / KB)
    } else {
        format!("{bytes} B")
    }
}
