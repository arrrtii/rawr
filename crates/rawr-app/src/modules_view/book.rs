use super::book_export::book_page_slot_rects;
use super::image_ops::{cover_crop_uv, fit_rect_preserving_aspect, truncate_label};
use super::{BookPage, BookPageLayout, BookPaperTheme, BookViewState, ModulesAction, UV_FULL};
use crate::i18n::tr;
use crate::library_view::ThumbnailTextureStore;
use crate::theme;
use egui::{
    Align, Align2, Color32, CornerRadius, FontId, Layout, Margin, Rect, RichText, ScrollArea,
    Sense, Stroke, StrokeKind, Ui, pos2, vec2,
};
use rawr_catalog::{CatalogEntry, ThumbnailCache};

/// Renders the Photo Book module: left page strip (`200px`), right inspector (`260px`),
/// and live centered page preview canvas.
pub fn render_book_view(
    ui: &mut Ui,
    state: &mut BookViewState,
    entries: &[CatalogEntry],
    thumbs: &mut ThumbnailTextureStore,
    cache: &ThumbnailCache,
) -> ModulesAction {
    let mut action = ModulesAction::default();
    let ctx = ui.ctx().clone();

    if state.pages.is_empty() {
        state.populate_from_entries_if_empty(entries);
    }
    if !state.pages.is_empty() {
        state.active_page = state.active_page.min(state.pages.len() - 1);
    }

    // ── Left Page Strip (200px) ──────────────────────────────────────────────
    egui::Panel::left("rawr_book_pages")
        .exact_size(200.0)
        .resizable(false)
        .frame(
            egui::Frame::new()
                .fill(theme::BG_PANEL)
                .inner_margin(Margin::same(10))
                .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE)),
        )
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(tr("BOOK PAGES"))
                        .size(11.0)
                        .strong()
                        .color(Color32::WHITE),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(
                        RichText::new(format!("{}", state.pages.len()))
                            .monospace()
                            .size(11.0)
                            .color(theme::TEXT_MUTED),
                    );
                });
            });
            ui.add_space(6.0);

            ui.horizontal(|ui| {
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new(tr("+ Add Page"))
                                .size(11.0)
                                .color(Color32::WHITE),
                        )
                        .fill(theme::ACCENT_INDIGO)
                        .small(),
                    )
                    .clicked()
                {
                    state.pages.push(BookPage {
                        layout: BookPageLayout::TwoUpSideBySide,
                        photo_paths: Vec::new(),
                        caption: String::new(),
                    });
                    state.active_page = state.pages.len() - 1;
                }

                let can_remove = state.pages.len() > 1;
                if ui
                    .add_enabled(can_remove, egui::Button::new(tr("Remove Page")).small())
                    .clicked()
                {
                    state.pages.remove(state.active_page);
                    state.active_page = state.active_page.min(state.pages.len() - 1);
                }
            });

            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(tr("Order"))
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                );
                let can_move_up = state.active_page > 0;
                if ui
                    .add_enabled(can_move_up, egui::Button::new("<").small())
                    .on_hover_text(tr("Move active page earlier"))
                    .clicked()
                {
                    let idx = state.active_page;
                    let target = idx - 1;
                    state.pages.swap(idx, target);
                    state.active_page = target;
                }
                let can_move_down = state.active_page + 1 < state.pages.len();
                if ui
                    .add_enabled(can_move_down, egui::Button::new(">").small())
                    .on_hover_text(tr("Move active page later"))
                    .clicked()
                {
                    let idx = state.active_page;
                    let target = idx + 1;
                    state.pages.swap(idx, target);
                    state.active_page = target;
                }
            });

            ui.add_space(8.0);
            ui.separator();
            ui.add_space(6.0);

            ScrollArea::vertical()
                .id_salt("rawr_book_page_strip")
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    for idx in 0..state.pages.len() {
                        let is_active = idx == state.active_page;
                        let page_label = if idx == 0 {
                            tr("Cover").to_owned()
                        } else {
                            tr_format!("Page {0}", idx + 1)
                        };
                        let layout_lbl = tr(state.pages[idx].layout.label());
                        let photo_cnt = state.pages[idx].photo_paths.len();

                        let fill = if is_active {
                            theme::ACCENT_INDIGO.gamma_multiply(0.28)
                        } else {
                            theme::BG_SURFACE
                        };
                        let stroke = if is_active {
                            Stroke::new(1.2, theme::ACCENT_INDIGO)
                        } else {
                            Stroke::new(1.0, theme::BORDER_HAIRLINE)
                        };

                        let resp = egui::Frame::new()
                            .fill(fill)
                            .corner_radius(CornerRadius::same(6))
                            .stroke(stroke)
                            .inner_margin(Margin::symmetric(8, 7))
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new(&page_label)
                                            .size(12.0)
                                            .strong()
                                            .color(Color32::WHITE),
                                    );
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        ui.label(
                                            RichText::new(tr_format!("{0} img", photo_cnt))
                                                .size(10.0)
                                                .color(theme::TEXT_MUTED),
                                        );
                                    });
                                });
                                ui.label(
                                    RichText::new(layout_lbl)
                                        .size(10.5)
                                        .color(theme::TEXT_MUTED),
                                );
                            })
                            .response
                            .interact(Sense::click());
                        if resp.clicked() {
                            state.active_page = idx;
                        }
                        ui.add_space(5.0);
                    }
                });
        });

    // ── Right Inspector (260px) ──────────────────────────────────────────────
    egui::Panel::right("rawr_book_inspector")
        .exact_size(260.0)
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
                        RichText::new(tr("BOOK SETTINGS"))
                            .size(11.5)
                            .strong()
                            .color(Color32::WHITE),
                    );
                    ui.add_space(8.0);

                    ui.label(
                        RichText::new(tr("Cover Title"))
                            .size(11.0)
                            .color(theme::TEXT_MUTED),
                    );
                    ui.add(
                        egui::TextEdit::singleline(&mut state.title)
                            .desired_width(ui.available_width())
                            .hint_text(tr("Photo Book")),
                    );
                    ui.add_space(6.0);

                    ui.label(
                        RichText::new(tr("Cover Subtitle"))
                            .size(11.0)
                            .color(theme::TEXT_MUTED),
                    );
                    ui.add(
                        egui::TextEdit::singleline(&mut state.subtitle)
                            .desired_width(ui.available_width())
                            .hint_text(tr("Optional cover subtitle...")),
                    );
                    ui.add_space(8.0);

                    ui.label(
                        RichText::new(tr("Paper Theme"))
                            .size(11.0)
                            .color(theme::TEXT_MUTED),
                    );
                    egui::ComboBox::from_id_salt("rawr_book_paper_theme")
                        .width(ui.available_width())
                        .selected_text(tr(state.paper_theme.label()))
                        .show_ui(ui, |ui| {
                            for t in BookPaperTheme::ALL {
                                ui.selectable_value(&mut state.paper_theme, t, tr(t.label()));
                            }
                        });
                    ui.add_space(8.0);

                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(tr("Size (in)"))
                                .size(11.0)
                                .color(theme::TEXT_MUTED),
                        );
                        ui.add(
                            egui::DragValue::new(&mut state.page_w_in)
                                .range(4.0..=20.0)
                                .speed(0.25)
                                .suffix("\""),
                        );
                        ui.label("x");
                        ui.add(
                            egui::DragValue::new(&mut state.page_h_in)
                                .range(4.0..=20.0)
                                .speed(0.25)
                                .suffix("\""),
                        );
                    });

                    ui.add_space(10.0);
                    ui.separator();
                    ui.add_space(8.0);

                    if let Some(page) = state.pages.get_mut(state.active_page) {
                        let heading = if state.active_page == 0 {
                            tr("COVER PAGE").to_owned()
                        } else {
                            tr_format!("PAGE {0} LAYOUT", state.active_page + 1)
                        };
                        ui.label(
                            RichText::new(heading)
                                .size(11.0)
                                .strong()
                                .color(theme::TEXT_MUTED),
                        );
                        ui.add_space(6.0);

                        egui::ComboBox::from_id_salt("rawr_book_page_layout")
                            .width(ui.available_width())
                            .selected_text(tr(page.layout.label()))
                            .show_ui(ui, |ui| {
                                for l in BookPageLayout::ALL {
                                    ui.selectable_value(&mut page.layout, l, tr(l.label()));
                                }
                            });
                        ui.add_space(8.0);

                        ui.label(
                            RichText::new(tr("Page Caption"))
                                .size(11.0)
                                .color(theme::TEXT_MUTED),
                        );
                        ui.add(
                            egui::TextEdit::multiline(&mut page.caption)
                                .desired_rows(2)
                                .desired_width(ui.available_width())
                                .hint_text(tr("Optional caption or subtitle...")),
                        );
                        ui.add_space(8.0);

                        // Photo slot pickers
                        let slot_count = page.layout.slot_count();
                        ui.label(
                            RichText::new(tr("Photo Slots"))
                                .size(11.0)
                                .color(theme::TEXT_MUTED),
                        );
                        ui.add_space(4.0);

                        for slot in 0..slot_count {
                            let current_label = page
                                .photo_paths
                                .get(slot)
                                .and_then(|p| p.file_name())
                                .map(|n| n.to_string_lossy().into_owned())
                                .unwrap_or_else(|| tr("(Empty)").to_owned());

                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(format!("#{}", slot + 1))
                                        .monospace()
                                        .size(10.5)
                                        .color(theme::TEXT_MUTED),
                                );
                                egui::ComboBox::from_id_salt((
                                    "rawr_book_slot",
                                    state.active_page,
                                    slot,
                                ))
                                .width((ui.available_width() - 6.0).max(80.0))
                                .selected_text(truncate_label(&current_label, 20))
                                .show_ui(ui, |ui| {
                                    let is_empty = page.photo_paths.get(slot).is_none();
                                    if ui.selectable_label(is_empty, tr("(Empty)")).clicked()
                                        && slot < page.photo_paths.len()
                                    {
                                        page.photo_paths.remove(slot);
                                    }
                                    for entry in entries {
                                        let is_chosen =
                                            page.photo_paths.get(slot) == Some(&entry.path);
                                        if ui
                                            .selectable_label(is_chosen, &entry.file_name)
                                            .clicked()
                                        {
                                            if slot < page.photo_paths.len() {
                                                page.photo_paths[slot] = entry.path.clone();
                                            } else {
                                                while page.photo_paths.len() < slot {
                                                    page.photo_paths.push(entry.path.clone());
                                                }
                                                page.photo_paths.push(entry.path.clone());
                                            }
                                        }
                                    }
                                });
                            });
                            ui.add_space(3.0);
                        }
                    }

                    ui.add_space(12.0);
                    ui.separator();
                    ui.add_space(10.0);

                    let export_btn = egui::Button::new(
                        RichText::new(tr("Export Book PDF..."))
                            .size(12.0)
                            .strong()
                            .color(Color32::WHITE),
                    )
                    .fill(theme::ACCENT_INDIGO)
                    .stroke(Stroke::new(1.0, theme::ACCENT_INDIGO_HOVER))
                    .min_size(vec2(ui.available_width(), 30.0));
                    if ui.add(export_btn).clicked() {
                        action.export_book_pdf = true;
                    }
                });
        });

    // ── Center Live Page Preview ─────────────────────────────────────────────
    egui::CentralPanel::default()
        .frame(
            egui::Frame::new()
                .fill(theme::BG_CANVAS)
                .inner_margin(Margin::same(20)),
        )
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                let page_title = if state.active_page == 0 {
                    tr_format!("BOOK PREVIEW  |  {0} (Cover)", state.title)
                } else {
                    tr_format!(
                        "BOOK PREVIEW  |  {0} (Page {1} of {2})",
                        state.title,
                        state.active_page + 1,
                        state.pages.len()
                    )
                };
                ui.label(
                    RichText::new(page_title)
                        .strong()
                        .size(12.0)
                        .color(Color32::WHITE),
                );
            });
            ui.add_space(10.0);

            let stage_size = ui.available_size().max(vec2(140.0, 120.0));
            let (stage_rect, _) = ui.allocate_exact_size(stage_size, Sense::hover());
            let painter = ui.painter_at(stage_rect);

            let page_rect = fit_rect_preserving_aspect(
                stage_rect.shrink(18.0),
                vec2(state.page_w_in.max(1.0), state.page_h_in.max(1.0)),
            );

            // Drop shadow + themed paper background
            painter.rect_filled(
                page_rect.translate(vec2(0.0, 6.0)).expand(3.0),
                CornerRadius::same(3),
                Color32::from_black_alpha(110),
            );
            let [r, g, b] = state.paper_theme.bg_rgb();
            let paper_fill = Color32::from_rgb(r, g, b);
            painter.rect_filled(page_rect, CornerRadius::same(2), paper_fill);
            painter.rect_stroke(
                page_rect,
                CornerRadius::same(2),
                Stroke::new(1.0, theme::BORDER_HAIRLINE),
                StrokeKind::Inside,
            );

            if let Some(page) = state.pages.get(state.active_page) {
                let slots = book_page_slot_rects(page_rect, page.layout);
                let text_col = state.paper_theme.text_color();

                for (idx, slot_rect) in slots.iter().enumerate() {
                    if let Some(path) = page.photo_paths.get(idx) {
                        if let Some(tex) = thumbs.get_or_request(path, cache, &ctx) {
                            if page.layout == BookPageLayout::FullBleedCover {
                                let uv = cover_crop_uv(tex.resolution_vec2(), slot_rect.size());
                                painter.image(tex.id(), *slot_rect, uv, Color32::WHITE);
                            } else {
                                let fitted =
                                    fit_rect_preserving_aspect(*slot_rect, tex.resolution_vec2());
                                painter.image(tex.id(), fitted, UV_FULL, Color32::WHITE);
                            }
                        } else {
                            painter.rect_filled(
                                *slot_rect,
                                CornerRadius::same(2),
                                Color32::from_rgba_unmultiplied(128, 128, 138, 45),
                            );
                            painter.text(
                                slot_rect.center(),
                                Align2::CENTER_CENTER,
                                tr("Loading..."),
                                FontId::proportional(11.0),
                                text_col,
                            );
                        }
                    } else {
                        painter.rect_filled(
                            *slot_rect,
                            CornerRadius::same(2),
                            Color32::from_rgba_unmultiplied(128, 128, 138, 28),
                        );
                        painter.rect_stroke(
                            *slot_rect,
                            CornerRadius::same(2),
                            Stroke::new(1.0, Color32::from_rgba_unmultiplied(130, 130, 140, 90)),
                            StrokeKind::Inside,
                        );
                        painter.text(
                            slot_rect.center(),
                            Align2::CENTER_CENTER,
                            tr_format!("Empty Slot #{0}", idx + 1),
                            FontId::proportional(11.0),
                            text_col.gamma_multiply(0.65),
                        );
                    }
                }

                // Cover title/subtitle lower-third scrim or interior page caption
                if state.active_page == 0 && page.layout == BookPageLayout::FullBleedCover {
                    let cover_title = if !state.title.trim().is_empty() {
                        state.title.trim()
                    } else {
                        page.caption.trim()
                    };
                    let cover_subtitle = state.subtitle.trim();
                    let has_title = !cover_title.is_empty();
                    let has_subtitle = !cover_subtitle.is_empty();

                    if has_title || has_subtitle {
                        let scrim_frac = if has_title && has_subtitle {
                            0.24
                        } else {
                            0.16
                        };
                        let scrim_h = (page_rect.height() * scrim_frac).clamp(36.0, 88.0);
                        let scrim = Rect::from_min_max(
                            pos2(page_rect.left(), page_rect.bottom() - scrim_h),
                            page_rect.max,
                        );
                        painter.rect_filled(
                            scrim,
                            CornerRadius::ZERO,
                            Color32::from_black_alpha(150),
                        );
                        painter.line_segment(
                            [scrim.left_top(), scrim.right_top()],
                            Stroke::new(1.0, Color32::from_white_alpha(38)),
                        );

                        if has_title && has_subtitle {
                            let title_y = scrim.top() + scrim.height() * 0.36;
                            let sub_y = scrim.top() + scrim.height() * 0.72;
                            painter.text(
                                pos2(scrim.center().x, title_y),
                                Align2::CENTER_CENTER,
                                cover_title,
                                FontId::proportional((scrim_h * 0.31).clamp(14.0, 24.0)),
                                Color32::WHITE,
                            );
                            painter.text(
                                pos2(scrim.center().x, sub_y),
                                Align2::CENTER_CENTER,
                                cover_subtitle,
                                FontId::proportional((scrim_h * 0.19).clamp(10.5, 15.0)),
                                Color32::from_gray(215),
                            );
                        } else if has_title {
                            painter.text(
                                scrim.center(),
                                Align2::CENTER_CENTER,
                                cover_title,
                                FontId::proportional((scrim_h * 0.42).clamp(14.0, 24.0)),
                                Color32::WHITE,
                            );
                        } else {
                            painter.text(
                                scrim.center(),
                                Align2::CENTER_CENTER,
                                cover_subtitle,
                                FontId::proportional((scrim_h * 0.30).clamp(11.0, 16.0)),
                                Color32::from_gray(215),
                            );
                        }
                    }
                } else {
                    let caption_text = page.caption.trim();
                    if !caption_text.is_empty() {
                        if page.layout == BookPageLayout::FullBleedCover {
                            let band_h = (page_rect.height() * 0.14).clamp(28.0, 56.0);
                            let band = Rect::from_min_max(
                                pos2(page_rect.left(), page_rect.bottom() - band_h - 14.0),
                                pos2(page_rect.right(), page_rect.bottom() - 14.0),
                            );
                            painter.rect_filled(
                                band,
                                CornerRadius::ZERO,
                                Color32::from_black_alpha(145),
                            );
                            painter.text(
                                band.center(),
                                Align2::CENTER_CENTER,
                                caption_text,
                                FontId::proportional((band_h * 0.48).clamp(12.0, 22.0)),
                                Color32::WHITE,
                            );
                        } else {
                            let cap_y =
                                page_rect.bottom() - (page_rect.height() * 0.052).clamp(12.0, 26.0);
                            painter.text(
                                pos2(page_rect.center().x, cap_y),
                                Align2::CENTER_CENTER,
                                caption_text,
                                FontId::proportional(12.0),
                                text_col,
                            );
                        }
                    }
                }
            }
        });

    action
}
