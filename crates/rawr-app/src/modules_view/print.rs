use super::image_ops::{cover_crop_uv, fit_rect_preserving_aspect, truncate_label};
use super::print_types::{print_pixel_dimensions, resolve_print_preview_entries};
use super::{
    ModulesAction, PaperSize, PrintBorder, PrintLayout, PrintTemplate, PrintViewState, UV_FULL,
};
use crate::i18n::tr;
use crate::library_view::ThumbnailTextureStore;
use crate::theme;
use egui::{
    Align, Align2, Color32, CornerRadius, FontId, Layout, Margin, Rect, RichText, ScrollArea,
    Sense, Stroke, StrokeKind, Ui, pos2, vec2,
};
use rawr_catalog::{CatalogEntry, ThumbnailCache};
use std::path::Path;

/// Renders the Print module: right layout inspector (`280px`) and centered darkroom paper preview.
pub fn render_print_view(
    ui: &mut Ui,
    state: &mut PrintViewState,
    entries: &[CatalogEntry],
    selected: Option<&Path>,
    thumbs: &mut ThumbnailTextureStore,
    cache: &ThumbnailCache,
) -> ModulesAction {
    let mut action = ModulesAction::default();
    let ctx = ui.ctx().clone();

    let (w_in, h_in) = state.effective_paper_inches();
    let (px_w, px_h) = print_pixel_dimensions(state);
    let cells_per_page = state.layout.cells_per_page();
    let page_count = if entries.is_empty() {
        1
    } else {
        entries.len().div_ceil(cells_per_page)
    };

    // ── Right Inspector (280px) ──────────────────────────────────────────────
    egui::Panel::right("rawr_print_inspector")
        .exact_size(280.0)
        .resizable(false)
        .frame(
            egui::Frame::new()
                .fill(theme::BG_PANEL)
                .inner_margin(Margin::same(12))
                .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE)),
        )
        .show(ui, |ui| {
            ScrollArea::vertical()
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.label(
                        RichText::new(tr("PRINT JOB"))
                            .size(11.5)
                            .strong()
                            .color(Color32::WHITE),
                    );
                    ui.add_space(8.0);

                    ui.label(
                        RichText::new(tr("Layout"))
                            .size(11.0)
                            .color(theme::TEXT_MUTED),
                    );
                    egui::ComboBox::from_id_salt("rawr_print_layout")
                        .width(ui.available_width())
                        .selected_text(tr(state.layout.label()))
                        .show_ui(ui, |ui| {
                            for l in PrintLayout::ALL {
                                ui.selectable_value(&mut state.layout, l, tr(l.label()));
                            }
                        });
                    ui.add_space(8.0);

                    ui.label(
                        RichText::new(tr("Paper Size"))
                            .size(11.0)
                            .color(theme::TEXT_MUTED),
                    );
                    egui::ComboBox::from_id_salt("rawr_print_paper")
                        .width(ui.available_width())
                        .selected_text(tr(state.paper.label()))
                        .show_ui(ui, |ui| {
                            for p in PaperSize::ALL {
                                ui.selectable_value(&mut state.paper, p, tr(p.label()));
                            }
                        });
                    if state.paper == PaperSize::Custom {
                        ui.add_space(6.0);
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(tr("Custom (in)"))
                                    .size(10.5)
                                    .color(theme::TEXT_MUTED),
                            );
                            ui.add(
                                egui::DragValue::new(&mut state.custom_w_in)
                                    .range(2.0..=44.0)
                                    .speed(0.25)
                                    .fixed_decimals(2)
                                    .suffix("\""),
                            );
                            ui.label("x");
                            ui.add(
                                egui::DragValue::new(&mut state.custom_h_in)
                                    .range(2.0..=44.0)
                                    .speed(0.25)
                                    .fixed_decimals(2)
                                    .suffix("\""),
                            );
                        });
                    }
                    ui.add_space(8.0);

                    ui.label(
                        RichText::new(tr("Orientation"))
                            .size(11.0)
                            .color(theme::TEXT_MUTED),
                    );
                    ui.horizontal(|ui| {
                        ui.selectable_value(&mut state.landscape, false, tr("Portrait"));
                        ui.selectable_value(&mut state.landscape, true, tr("Landscape"));
                    });
                    ui.add_space(8.0);

                    ui.label(
                        RichText::new(tr("Resolution (DPI)"))
                            .size(11.0)
                            .color(theme::TEXT_MUTED),
                    );
                    ui.horizontal(|ui| {
                        ui.selectable_value(&mut state.dpi, 150, "150 DPI");
                        ui.selectable_value(&mut state.dpi, 300, "300 DPI");
                    });
                    ui.add_space(8.0);

                    ui.label(
                        RichText::new(tr_format!(
                            "Margins ({0}\")",
                            format_args!("{:.2}", state.margin_inches)
                        ))
                        .size(11.0)
                        .color(theme::TEXT_MUTED),
                    );
                    ui.add(
                        egui::Slider::new(&mut state.margin_inches, 0.0..=1.5)
                            .step_by(0.05)
                            .show_value(false),
                    );
                    ui.add_space(8.0);

                    ui.label(
                        RichText::new(tr("Border"))
                            .size(11.0)
                            .color(theme::TEXT_MUTED),
                    );
                    egui::ComboBox::from_id_salt("rawr_print_border")
                        .width(ui.available_width())
                        .selected_text(tr(state.border.label()))
                        .show_ui(ui, |ui| {
                            for b in PrintBorder::ALL {
                                ui.selectable_value(&mut state.border, b, tr(b.label()));
                            }
                        });
                    ui.add_space(8.0);

                    ui.label(
                        RichText::new(tr("Sheet Header"))
                            .size(11.0)
                            .color(theme::TEXT_MUTED),
                    );
                    ui.add(
                        egui::TextEdit::singleline(&mut state.title_text)
                            .desired_width(ui.available_width())
                            .hint_text(tr("Optional header text...")),
                    );
                    ui.add_space(6.0);

                    ui.label(
                        RichText::new(tr("Identity Plate"))
                            .size(11.0)
                            .color(theme::TEXT_MUTED),
                    );
                    ui.add(
                        egui::TextEdit::singleline(&mut state.identity_plate)
                            .desired_width(ui.available_width())
                            .hint_text(tr("Studio name / watermark...")),
                    );
                    ui.add_space(6.0);

                    ui.checkbox(&mut state.crop_to_fill, tr("Crop to Fill"))
                        .on_hover_text(tr(
                            "Center-crop each image to fill its print cell completely",
                        ));
                    ui.checkbox(&mut state.show_filenames, tr("Show Filenames"));

                    ui.add_space(10.0);
                    ui.separator();
                    ui.add_space(8.0);

                    // ── Print Templates ──────────────────────────────────────
                    ui.label(
                        RichText::new(tr("PRINT TEMPLATES"))
                            .size(10.5)
                            .strong()
                            .color(theme::TEXT_MUTED),
                    );
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        let input_w = (ui.available_width() - 54.0).max(80.0);
                        ui.add(
                            egui::TextEdit::singleline(&mut state.template_name_input)
                                .desired_width(input_w)
                                .hint_text(tr("Template name...")),
                        );
                        let can_save = !state.template_name_input.trim().is_empty();
                        if ui
                            .add_enabled(
                                can_save,
                                egui::Button::new(
                                    RichText::new(tr("Save")).size(10.5).color(Color32::WHITE),
                                )
                                .fill(if can_save {
                                    theme::ACCENT_INDIGO
                                } else {
                                    theme::BG_CONTROL
                                })
                                .small(),
                            )
                            .clicked()
                        {
                            let name = state.template_name_input.trim().to_owned();
                            let tpl = PrintTemplate::from_state(name.clone(), state);
                            if let Some(existing) = state
                                .saved_templates
                                .iter_mut()
                                .find(|t| t.name.eq_ignore_ascii_case(&name))
                            {
                                *existing = tpl;
                            } else {
                                state.saved_templates.push(tpl);
                            }
                            state.template_name_input.clear();
                            action.save_print_templates = true;
                        }
                    });
                    if !state.saved_templates.is_empty() {
                        ui.add_space(4.0);
                        let mut apply_idx: Option<usize> = None;
                        let mut delete_idx: Option<usize> = None;
                        for (idx, tpl) in state.saved_templates.iter().enumerate() {
                            ui.horizontal(|ui| {
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(truncate_label(&tpl.name, 18))
                                            .size(10.5)
                                            .color(theme::TEXT_PRIMARY),
                                    )
                                    .truncate(),
                                )
                                .on_hover_text(&tpl.name);
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new("X")
                                                    .size(10.0)
                                                    .color(Color32::from_rgb(248, 113, 113)),
                                            )
                                            .small(),
                                        )
                                        .on_hover_text(tr("Delete print template"))
                                        .clicked()
                                    {
                                        delete_idx = Some(idx);
                                    }
                                    if ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new(tr("Apply"))
                                                    .size(10.0)
                                                    .color(Color32::WHITE),
                                            )
                                            .fill(theme::BG_CONTROL)
                                            .small(),
                                        )
                                        .clicked()
                                    {
                                        apply_idx = Some(idx);
                                    }
                                });
                            });
                        }
                        if let Some(idx) = apply_idx
                            && let Some(tpl) = state.saved_templates.get(idx).cloned()
                        {
                            tpl.apply_to(state);
                        }
                        if let Some(idx) = delete_idx
                            && idx < state.saved_templates.len()
                        {
                            state.saved_templates.remove(idx);
                            action.save_print_templates = true;
                        }
                    }

                    ui.add_space(10.0);
                    ui.separator();
                    ui.add_space(8.0);

                    // ── Color Management (Printer ICC) ───────────────────────
                    ui.label(
                        RichText::new(tr("COLOR MANAGEMENT (PRINTER ICC)"))
                            .size(10.5)
                            .strong()
                            .color(theme::TEXT_MUTED),
                    );
                    ui.add_space(4.0);
                    let icc_display = state
                        .printer_icc_path
                        .as_deref()
                        .and_then(|p| p.file_name())
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_else(|| tr("System Default (sRGB)").to_owned());
                    let icc_tooltip = state
                        .printer_icc_path
                        .as_deref()
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|| tr("No custom printer ICC profile selected").to_owned());
                    egui::Frame::new()
                        .fill(theme::BG_SURFACE)
                        .corner_radius(CornerRadius::same(5))
                        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                        .inner_margin(Margin::symmetric(8, 5))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.add(
                                egui::Label::new(
                                    RichText::new(&icc_display).monospace().size(10.5).color(
                                        if state.printer_icc_path.is_some() {
                                            theme::TEXT_PRIMARY
                                        } else {
                                            theme::TEXT_MUTED
                                        },
                                    ),
                                )
                                .truncate(),
                            )
                            .on_hover_text(&icc_tooltip);
                        });
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        if ui
                            .button(tr("Load Printer .icc..."))
                            .on_hover_text(tr(
                                "Convert print sheets to a custom printer/paper ICC profile",
                            ))
                            .clicked()
                        {
                            action.pick_print_icc = true;
                        }
                        if ui
                            .add_enabled(
                                state.printer_icc_path.is_some(),
                                egui::Button::new(tr("Clear")),
                            )
                            .on_hover_text(tr("Clear custom printer ICC profile"))
                            .clicked()
                        {
                            action.clear_print_icc = true;
                        }
                    });

                    ui.add_space(10.0);
                    ui.separator();
                    ui.add_space(8.0);

                    egui::Frame::new()
                        .fill(theme::BG_SURFACE)
                        .corner_radius(CornerRadius::same(6))
                        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                        .inner_margin(Margin::same(8))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.label(
                                RichText::new(format!(
                                    "{w_in:.2}\" x {h_in:.2}\"  @  {} DPI",
                                    state.dpi
                                ))
                                .monospace()
                                .size(10.5)
                                .color(theme::TEXT_PRIMARY),
                            );
                            ui.label(
                                RichText::new(tr_format!(
                                    "Output: {0} x {1} px  |  {2} page(s)",
                                    px_w,
                                    px_h,
                                    page_count
                                ))
                                .monospace()
                                .size(10.0)
                                .color(theme::TEXT_MUTED),
                            );
                        });

                    ui.add_space(12.0);
                    let row_gap = 6.0;
                    let half_w = ((ui.available_width() - row_gap) * 0.5).max(80.0);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = row_gap;
                        let os_print_btn = egui::Button::new(
                            RichText::new(tr("Print... (OS Dialog)"))
                                .size(11.0)
                                .strong()
                                .color(Color32::WHITE),
                        )
                        .fill(theme::ACCENT_INDIGO)
                        .stroke(Stroke::new(1.0, theme::ACCENT_INDIGO_HOVER))
                        .min_size(vec2(half_w, 30.0));
                        if ui
                            .add(os_print_btn)
                            .on_hover_text(tr("Open the native OS Print dialog for this sheet"))
                            .clicked()
                        {
                            action.print_via_os_dialog = true;
                        }

                        let direct_print_btn = egui::Button::new(
                            RichText::new(tr("Print Direct"))
                                .size(11.0)
                                .strong()
                                .color(Color32::WHITE),
                        )
                        .fill(theme::BG_CONTROL)
                        .stroke(Stroke::new(1.0, theme::ACCENT_INDIGO))
                        .min_size(vec2(half_w, 30.0));
                        if ui
                            .add(direct_print_btn)
                            .on_hover_text(tr(
                                "Send rendered sheet directly to the default OS printer",
                            ))
                            .clicked()
                        {
                            action.print_direct_to_printer = true;
                        }
                    });

                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = row_gap;
                        let pdf_btn = egui::Button::new(
                            RichText::new(tr("Export Print PDF..."))
                                .size(11.0)
                                .strong()
                                .color(Color32::WHITE),
                        )
                        .fill(theme::BG_CONTROL)
                        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                        .min_size(vec2(half_w, 28.0));
                        if ui.add(pdf_btn).clicked() {
                            action.export_print_pdf = true;
                        }

                        let tiff_btn = egui::Button::new(
                            RichText::new(tr("Export Sheet TIFF..."))
                                .size(11.0)
                                .strong()
                                .color(Color32::WHITE),
                        )
                        .fill(theme::BG_CONTROL)
                        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                        .min_size(vec2(half_w, 28.0));
                        if ui.add(tiff_btn).clicked() {
                            action.export_print_tiff = true;
                        }
                    });
                });
        });

    // ── Center Darkroom Sheet Preview ────────────────────────────────────────
    egui::CentralPanel::default()
        .frame(
            egui::Frame::new()
                .fill(theme::BG_CANVAS)
                .inner_margin(Margin::same(20)),
        )
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(tr("PRINT PREVIEW"))
                        .strong()
                        .size(12.0)
                        .color(Color32::WHITE),
                );
                ui.separator();
                ui.label(
                    RichText::new(tr_format!(
                        "{0} | {1} | {2} photo(s)",
                        tr(state.layout.label()),
                        tr(state.paper.label()),
                        entries.len()
                    ))
                    .size(11.5)
                    .color(theme::TEXT_MUTED),
                );
            });
            ui.add_space(10.0);

            let stage_size = ui.available_size().max(vec2(120.0, 120.0));
            let (stage_rect, _) = ui.allocate_exact_size(stage_size, Sense::hover());
            let painter = ui.painter_at(stage_rect);

            let paper_rect = fit_rect_preserving_aspect(stage_rect.shrink(16.0), vec2(w_in, h_in));

            // Subtle multi-step drop shadow behind the white paper sheet
            for (offset, alpha) in [(vec2(0.0, 8.0), 45u8), (vec2(0.0, 3.0), 90u8)] {
                painter.rect_filled(
                    paper_rect.translate(offset).expand(2.0),
                    CornerRadius::same(2),
                    Color32::from_black_alpha(alpha),
                );
            }
            painter.rect_filled(paper_rect, CornerRadius::same(1), Color32::WHITE);
            painter.rect_stroke(
                paper_rect,
                CornerRadius::same(1),
                Stroke::new(1.0, Color32::from_gray(205)),
                StrokeKind::Inside,
            );

            // Margin guides
            let mx = (state.margin_inches / w_in).clamp(0.0, 0.35) * paper_rect.width();
            let my = (state.margin_inches / h_in).clamp(0.0, 0.35) * paper_rect.height();
            let content_rect = Rect::from_min_max(
                pos2(paper_rect.left() + mx, paper_rect.top() + my),
                pos2(paper_rect.right() - mx, paper_rect.bottom() - my),
            );
            painter.rect_stroke(
                content_rect,
                CornerRadius::ZERO,
                Stroke::new(0.75, Color32::from_rgba_unmultiplied(150, 160, 185, 110)),
                StrokeKind::Inside,
            );

            // Optional sheet header
            let mut grid_rect = content_rect;
            if !state.title_text.trim().is_empty() {
                let header_h = (paper_rect.height() * 0.065).clamp(16.0, 32.0);
                let title_rect = Rect::from_min_max(
                    content_rect.min,
                    pos2(content_rect.right(), content_rect.top() + header_h),
                );
                painter.text(
                    title_rect.center(),
                    Align2::CENTER_CENTER,
                    state.title_text.trim(),
                    FontId::proportional((header_h * 0.52).clamp(10.0, 16.0)),
                    Color32::from_gray(42),
                );
                grid_rect = Rect::from_min_max(
                    pos2(content_rect.left(), title_rect.bottom() + 4.0),
                    content_rect.max,
                );
            }

            // Optional identity plate / watermark in the bottom-right footer
            if !state.identity_plate.trim().is_empty() {
                let footer_h = (paper_rect.height() * 0.045).clamp(13.0, 24.0);
                let footer_top = (content_rect.bottom() - footer_h).max(grid_rect.top() + 8.0);
                let footer_rect =
                    Rect::from_min_max(pos2(content_rect.left(), footer_top), content_rect.max);
                grid_rect = Rect::from_min_max(
                    grid_rect.min,
                    pos2(
                        grid_rect.right(),
                        (footer_rect.top() - 4.0).max(grid_rect.top() + 8.0),
                    ),
                );
                painter.text(
                    pos2(footer_rect.right() - 2.0, footer_rect.center().y),
                    Align2::RIGHT_CENTER,
                    state.identity_plate.trim(),
                    FontId::proportional((footer_h * 0.62).clamp(9.0, 13.0)),
                    Color32::from_gray(88),
                );
            }

            // Determine preview entries for page 1
            let preview_slots = resolve_print_preview_entries(state.layout, entries, selected);
            let (cols, rows) = state.layout.grid_dims();
            let gap = (paper_rect.width().min(paper_rect.height()) * 0.022).clamp(4.0, 16.0);
            let cell_w = ((grid_rect.width() - gap * (cols.saturating_sub(1) as f32))
                / cols as f32)
                .max(8.0);
            let cell_h = ((grid_rect.height() - gap * (rows.saturating_sub(1) as f32))
                / rows as f32)
                .max(8.0);

            for row in 0..rows {
                for col in 0..cols {
                    let slot_idx = row * cols + col;
                    let cell_min = pos2(
                        grid_rect.left() + col as f32 * (cell_w + gap),
                        grid_rect.top() + row as f32 * (cell_h + gap),
                    );
                    let cell_rect = Rect::from_min_size(cell_min, vec2(cell_w, cell_h));

                    let caption_h = if state.show_filenames {
                        (cell_h * 0.12).clamp(11.0, 18.0)
                    } else {
                        0.0
                    };
                    let photo_area = Rect::from_min_max(
                        cell_rect.min,
                        pos2(
                            cell_rect.right(),
                            (cell_rect.bottom() - caption_h).max(cell_rect.top() + 4.0),
                        ),
                    );

                    let Some(entry) = preview_slots.get(slot_idx).copied().flatten() else {
                        painter.rect_stroke(
                            photo_area,
                            CornerRadius::ZERO,
                            Stroke::new(0.75, Color32::from_gray(224)),
                            StrokeKind::Inside,
                        );
                        continue;
                    };

                    let inner_area = match state.border {
                        PrintBorder::WhiteMat => {
                            let mat = (photo_area.width().min(photo_area.height()) * 0.08)
                                .clamp(3.0, 14.0);
                            painter.rect_filled(
                                photo_area,
                                CornerRadius::ZERO,
                                Color32::from_gray(247),
                            );
                            painter.rect_stroke(
                                photo_area,
                                CornerRadius::ZERO,
                                Stroke::new(0.9, Color32::from_gray(195)),
                                StrokeKind::Inside,
                            );
                            photo_area.shrink(mat)
                        }
                        PrintBorder::None | PrintBorder::Hairline => photo_area,
                    };

                    if let Some(tex) = thumbs.get_or_request(&entry.path, cache, &ctx) {
                        let drawn_rect = if state.crop_to_fill {
                            let uv = cover_crop_uv(tex.resolution_vec2(), inner_area.size());
                            painter.image(tex.id(), inner_area, uv, Color32::WHITE);
                            inner_area
                        } else {
                            let fitted =
                                fit_rect_preserving_aspect(inner_area, tex.resolution_vec2());
                            painter.image(tex.id(), fitted, UV_FULL, Color32::WHITE);
                            fitted
                        };
                        match state.border {
                            PrintBorder::Hairline => {
                                painter.rect_stroke(
                                    drawn_rect,
                                    CornerRadius::ZERO,
                                    Stroke::new(1.0, Color32::from_gray(48)),
                                    StrokeKind::Outside,
                                );
                            }
                            PrintBorder::WhiteMat => {
                                painter.rect_stroke(
                                    drawn_rect,
                                    CornerRadius::ZERO,
                                    Stroke::new(0.8, Color32::from_gray(165)),
                                    StrokeKind::Outside,
                                );
                            }
                            PrintBorder::None => {}
                        }
                    } else {
                        painter.rect_filled(
                            inner_area,
                            CornerRadius::ZERO,
                            Color32::from_gray(232),
                        );
                        painter.text(
                            inner_area.center(),
                            Align2::CENTER_CENTER,
                            truncate_label(&entry.file_name, 14),
                            FontId::proportional(9.5),
                            Color32::from_gray(110),
                        );
                    }

                    if state.show_filenames && caption_h > 0.0 {
                        let cap_rect = Rect::from_min_max(
                            pos2(cell_rect.left(), photo_area.bottom()),
                            cell_rect.max,
                        );
                        painter.text(
                            cap_rect.center(),
                            Align2::CENTER_CENTER,
                            truncate_label(&entry.file_name, 22),
                            FontId::proportional((caption_h * 0.68).clamp(8.0, 11.5)),
                            Color32::from_gray(72),
                        );
                    }
                }
            }
        });

    action
}
