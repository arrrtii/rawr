//! Virtualized DAM Library Grid, multi-selection action ribbon, and Spray-Can Painter bar.

use super::grid_card::{GRID_HEADER_H, paint_grid_title, render_dam_grid_card};
use super::{
    COLOR_PICKED, COLOR_REJECTED, COLOR_STAR_ON, LibraryAction, LibraryViewState, PainterMode,
    ThumbnailTextureStore, selection_changed,
};
use crate::i18n::tr;
use crate::theme;
use egui::{
    Align, Color32, CornerRadius, Margin, Rect, RichText, ScrollArea, Sense, Stroke, StrokeKind,
    Vec2,
};
use rawr_catalog::{Album, CatalogEntry, CatalogScope, ThumbnailCache};
use rawr_core::{ColorLabel, PickFlag};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

/// Full DAM virtualized Library Grid with multi-selection ribbon, Ctrl/Shift
/// click semantics, Painter batch-spray bar, photo stack pills, and rich
/// album/stack/sync context menus.
#[allow(clippy::too_many_arguments)]
pub fn render_dam_grid(
    ui: &mut egui::Ui,
    entries: &[CatalogEntry],
    active_path: Option<&Path>,
    selected_paths: &HashSet<PathBuf>,
    active_scope: &CatalogScope,
    albums: &[Album],
    view_state: &mut LibraryViewState,
    thumb_size: &mut f32,
    thumbs: &mut ThumbnailTextureStore,
    cache: &ThumbnailCache,
    has_clipboard: bool,
) -> LibraryAction {
    let mut action = LibraryAction::default();
    let ctx = ui.ctx().clone();

    egui::CentralPanel::default()
        .frame(
            egui::Frame::new()
                .fill(theme::BG_CANVAS)
                .inner_margin(Margin::same(12)),
        )
        .show(ui, |ui| {
            // Grid density controls header
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(tr("Grid Size"))
                        .size(11.0)
                        .color(theme::TEXT_MUTED),
                );
                ui.add(
                    egui::Slider::new(thumb_size, 140.0..=320.0)
                        .show_value(false)
                        .step_by(4.0),
                );
                ui.label(
                    RichText::new(format!("{} px", *thumb_size as i32))
                        .monospace()
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                );
                ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                    ui.add(egui::Label::new(
                        RichText::new(
                            tr("Ctrl/Shift-click multi-select  |  Double-click Develop  |  P/X Flag  |  1-5 Rate"),
                        )
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                    ).truncate());
                });
            });
            ui.add_space(6.0);

            // Spray-Can Painter bar when active
            if view_state.painter_mode != PainterMode::Off {
                render_painter_strip(ui, view_state);
                ui.add_space(6.0);
            }

            let painter_active = view_state.painter_mode != PainterMode::Off;

            // Multi-select action ribbon when 2+ photos are selected
            if selected_paths.len() > 1 {
                let any_stacked = entries
                    .iter()
                    .any(|e| selected_paths.contains(&e.path) && e.stack_id.is_some());

                egui::Frame::new()
                    .fill(theme::ACCENT_INDIGO.gamma_multiply(0.16))
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(Margin::symmetric(10, 6))
                    .stroke(Stroke::new(1.0, theme::ACCENT_INDIGO.gamma_multiply(0.65)))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing.x = 6.0;

                            egui::Frame::new()
                                .fill(theme::ACCENT_INDIGO)
                                .corner_radius(CornerRadius::same(10))
                                .inner_margin(Margin::symmetric(8, 2))
                                .show(ui, |ui| {
                                    ui.label(
                                        RichText::new(tr_format!("{0} selected", selected_paths.len()))
                                            .size(11.0)
                                            .strong()
                                            .color(Color32::WHITE),
                                    );
                                });

                            if ui.small_button(tr("All")).clicked() {
                                action.select_all_visible = true;
                            }
                            if ui.small_button(tr("Clear")).clicked() {
                                action.clear_multi_selection = true;
                            }

                            ui.separator();

                            if ui
                                .small_button(RichText::new(tr("Pick")).color(COLOR_PICKED))
                                .clicked()
                            {
                                action.bulk_flag = Some(PickFlag::Picked);
                            }
                            if ui
                                .small_button(RichText::new(tr("Reject")).color(COLOR_REJECTED))
                                .clicked()
                            {
                                action.bulk_flag = Some(PickFlag::Rejected);
                            }

                            ui.menu_button(tr("Rate"), |ui| {
                                for star in 0u8..=5 {
                                    let label = if star == 0 {
                                        tr("Clear Rating (0)").to_owned()
                                    } else {
                                        tr_format!("{0} Stars", star)
                                    };
                                    if ui.button(label).clicked() {
                                        action.bulk_rate = Some(star);
                                        ui.close();
                                    }
                                }
                            });

                            ui.menu_button(tr("Label"), |ui| {
                                for color in ColorLabel::ALL {
                                    let label = color.to_xmp_str().map(tr).unwrap_or(tr("None"));
                                    if ui.button(label).clicked() {
                                        action.bulk_color_label = Some(color);
                                        ui.close();
                                    }
                                }
                            });

                            ui.separator();

                            if ui.small_button(tr("Rename...")).clicked() {
                                action.open_batch_rename = true;
                            }
                            if ui.small_button(tr("Stack")).clicked() {
                                action.stack_selected = true;
                            }
                            if any_stacked && ui.small_button(tr("Unstack")).clicked() {
                                action.unstack_paths =
                                    Some(ordered_selection_paths(entries, selected_paths));
                            }

                            ui.menu_button(tr("Add to Album"), |ui| {
                                if albums.is_empty() {
                                    ui.add_enabled(false, egui::Button::new(tr("No albums yet")));
                                } else {
                                    for album in albums {
                                        if ui.button(&album.name).clicked() {
                                            action.add_to_album = Some((
                                                album.id,
                                                ordered_selection_paths(entries, selected_paths),
                                            ));
                                            ui.close();
                                        }
                                    }
                                }
                            });

                            if ui.small_button(tr("Survey")).clicked() {
                                action.open_survey_mode = true;
                            }
                            if ui.small_button(tr("Sync Edits...")).clicked() {
                                action.open_sync_selected = true;
                            }
                            if ui.small_button(tr("Export Selected...")).clicked() {
                                action.batch_export_selected = true;
                            }
                            if ui
                                .small_button(RichText::new(tr("Trash")).color(COLOR_REJECTED))
                                .clicked()
                            {
                                action.bulk_trash = true;
                            }
                        });
                    });
                ui.add_space(8.0);
            }

            if entries.is_empty() {
                let avail = ui.available_rect_before_wrap();
                let card = Rect::from_center_size(avail.center(), Vec2::new(avail.width().min(500.0), 184.0));
                ui.painter().rect(
                    card,
                    CornerRadius::same(10),
                    theme::BG_PANEL,
                    Stroke::new(1.0, theme::BORDER_HAIRLINE),
                    StrokeKind::Inside,
                );
                ui.scope_builder(egui::UiBuilder::new().max_rect(card.shrink(18.0)), |ui| {
                    ui.vertical_centered(|ui| {
                        ui.add_space(8.0);
                        ui.label(
                            RichText::new(tr("No photos to display"))
                                .strong()
                                .size(16.0)
                                .color(Color32::WHITE),
                        );
                        ui.add_space(6.0);
                        ui.label(
                            RichText::new(
                                tr("Import from an SD card, open a folder on disk, or relax active filters."),
                            )
                            .size(11.5)
                            .color(theme::TEXT_MUTED),
                        );
                        ui.add_space(12.0);
                        ui.horizontal_wrapped(|ui| {
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new(tr("  Import Photos...  ")).color(Color32::WHITE),
                                    )
                                    .fill(theme::ACCENT_INDIGO),
                                )
                                .clicked()
                            {
                                action.open_import_dialog = true;
                            }
                            if ui.button(tr("  Open Folder...  ")).clicked() {
                                action.open_folder_dialog = true;
                            }
                            if ui.button(tr("Quick Start")).clicked() {
                                action.open_quick_start = true;
                            }
                        });
                    });
                });
                return;
            }

            let gap = 10.0;
            ui.spacing_mut().item_spacing.y = gap;
            let desired_card_w = thumb_size.clamp(140.0, 320.0);
            let avail_w = (ui.available_width() - 14.0).max(desired_card_w);
            let cols = ((avail_w + gap) / (desired_card_w + gap))
                .floor()
                .max(1.0) as usize;
            let card_w = ((avail_w - gap * (cols.saturating_sub(1) as f32)) / (cols as f32))
                .max(110.0);
            let thumb_h = (card_w * 0.72).round();
            let card_h = GRID_HEADER_H + thumb_h + 26.0;
            let num_rows = entries.len().div_ceil(cols);

            let mut grid = ScrollArea::vertical();
            if selection_changed(ui, "dam_grid_selection", active_path)
                && let Some(i) = entries
                    .iter()
                    .position(|e| Some(e.path.as_path()) == active_path)
            {
                let top = (i / cols) as f32 * (card_h + gap);
                grid = grid.vertical_scroll_offset(
                    (top - (ui.available_height() - card_h) * 0.5).max(0.0),
                );
            }
            grid.id_salt("rawr_dam_grid_scroll")
                .auto_shrink([false, false])
                .show_rows(ui, card_h, num_rows, |ui, row_range| {
                    ui.spacing_mut().item_spacing = Vec2::new(gap, gap);
                    for row in row_range {
                        let start = row * cols;
                        let end = (start + cols).min(entries.len());
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = gap;
                            for (offset, entry) in entries[start..end].iter().enumerate() {
                                let is_primary = active_path.is_some_and(|p| p == entry.path.as_path());
                                let is_multi = selected_paths.contains(&entry.path);
                                let publish_status =
                                    view_state.active_publish_statuses.get(&entry.path).copied();
                                let tex = thumbs.get_or_request(&entry.path, cache, &ctx);
                                let card = ui
                                    .scope(|ui| {
                                        render_dam_grid_card(
                                            ui,
                                            entry,
                                            entries,
                                            tex,
                                            is_primary,
                                            is_multi,
                                            painter_active,
                                            publish_status,
                                            &view_state.publish_services,
                                            view_state.active_publish_service_id,
                                            selected_paths,
                                            active_scope,
                                            albums,
                                            has_clipboard,
                                            Vec2::new(card_w, card_h),
                                            thumb_h,
                                            &mut action,
                                        )
                                    })
                                    .response
                                    .rect;
                                paint_grid_title(
                                    ui.painter(),
                                    card,
                                    start + offset + 1,
                                    entry,
                                    is_primary || is_multi,
                                );
                            }
                        });
                    }
                });
        });

    action
}

fn render_painter_strip(ui: &mut egui::Ui, view_state: &mut LibraryViewState) {
    egui::Frame::new()
        .fill(theme::ACCENT_INDIGO.gamma_multiply(0.14))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::symmetric(10, 5))
        .stroke(Stroke::new(1.0, theme::ACCENT_INDIGO.gamma_multiply(0.70)))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 5.0;

                ui.label(
                    RichText::new(tr("PAINT:"))
                        .size(10.5)
                        .strong()
                        .color(theme::ACCENT_INDIGO_HOVER),
                );

                for mode in PainterMode::ACTIVE {
                    let selected = view_state.painter_mode == mode;
                    let btn = egui::Button::new(
                        RichText::new(tr(mode.label()))
                            .size(11.0)
                            .strong()
                            .color(if selected {
                                Color32::WHITE
                            } else {
                                theme::TEXT_MUTED
                            }),
                    )
                    .small()
                    .fill(if selected {
                        theme::ACCENT_INDIGO
                    } else {
                        theme::BG_SURFACE
                    })
                    .stroke(Stroke::new(
                        1.0,
                        if selected {
                            theme::ACCENT_INDIGO_HOVER
                        } else {
                            theme::BORDER_HAIRLINE
                        },
                    ));
                    if ui.add(btn).clicked() {
                        view_state.painter_mode = mode;
                    }
                }

                ui.separator();

                match view_state.painter_mode {
                    PainterMode::Off => {}
                    PainterMode::Rating => {
                        for star in 0u8..=5 {
                            let label = if star == 0 {
                                "0".to_owned()
                            } else {
                                format!("{star}*")
                            };
                            let selected = view_state.painter_rating == star;
                            let btn = egui::Button::new(RichText::new(label).size(11.0).color(
                                if selected {
                                    Color32::WHITE
                                } else {
                                    COLOR_STAR_ON
                                },
                            ))
                            .small()
                            .fill(if selected {
                                theme::ACCENT_INDIGO
                            } else {
                                theme::BG_SURFACE
                            });
                            if ui.add(btn).clicked() {
                                view_state.painter_rating = star;
                            }
                        }
                    }
                    PainterMode::Flag => {
                        for (flag, label, tint) in [
                            (PickFlag::Picked, tr("Pick"), COLOR_PICKED),
                            (PickFlag::Unflagged, tr("Unflag"), theme::TEXT_MUTED),
                            (PickFlag::Rejected, tr("Reject"), COLOR_REJECTED),
                        ] {
                            let selected = view_state.painter_flag == flag;
                            let btn = egui::Button::new(
                                RichText::new(label).size(11.0).strong().color(if selected {
                                    Color32::WHITE
                                } else {
                                    tint
                                }),
                            )
                            .small()
                            .fill(if selected {
                                theme::ACCENT_INDIGO
                            } else {
                                theme::BG_SURFACE
                            });
                            if ui.add(btn).clicked() {
                                view_state.painter_flag = flag;
                            }
                        }
                    }
                    PainterMode::Label => {
                        for label in ColorLabel::ALL {
                            let selected = view_state.painter_label == label;
                            let (swatch_rect, resp) =
                                ui.allocate_exact_size(Vec2::splat(16.0), Sense::click());
                            let center = swatch_rect.center();
                            if label == ColorLabel::None {
                                ui.painter().circle_stroke(
                                    center,
                                    5.5,
                                    Stroke::new(
                                        if selected { 2.0 } else { 1.0 },
                                        if selected {
                                            Color32::WHITE
                                        } else {
                                            theme::TEXT_MUTED
                                        },
                                    ),
                                );
                            } else {
                                let [r, g, b] = label.rgb();
                                ui.painter()
                                    .circle_filled(center, 5.5, Color32::from_rgb(r, g, b));
                                if selected {
                                    ui.painter().circle_stroke(
                                        center,
                                        7.5,
                                        Stroke::new(1.5, Color32::WHITE),
                                    );
                                }
                            }
                            let tip = label.to_xmp_str().map(tr).unwrap_or(tr("None"));
                            if resp.on_hover_text(tip).clicked() {
                                view_state.painter_label = label;
                            }
                        }
                    }
                    PainterMode::Keyword => {
                        ui.add(
                            egui::TextEdit::singleline(&mut view_state.painter_keyword)
                                .hint_text(tr("keyword..."))
                                .desired_width(132.0),
                        );
                    }
                    PainterMode::Preset => {
                        if view_state.available_preset_names.is_empty() {
                            ui.label(
                                RichText::new(tr("No presets"))
                                    .size(11.0)
                                    .italics()
                                    .color(theme::TEXT_MUTED),
                            );
                        } else {
                            if view_state.painter_preset_idx
                                >= view_state.available_preset_names.len()
                            {
                                view_state.painter_preset_idx = 0;
                            }
                            let current = view_state.available_preset_names
                                [view_state.painter_preset_idx]
                                .as_str();
                            egui::ComboBox::from_id_salt("rawr_painter_preset_combo")
                                .width(136.0)
                                .truncate()
                                .selected_text(current)
                                .show_ui(ui, |ui| {
                                    for (idx, name) in
                                        view_state.available_preset_names.iter().enumerate()
                                    {
                                        ui.selectable_value(
                                            &mut view_state.painter_preset_idx,
                                            idx,
                                            name,
                                        );
                                    }
                                });
                        }
                    }
                }

                ui.separator();

                ui.label(
                    RichText::new(tr("Click thumbnails to paint"))
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                );

                if ui
                    .add(
                        egui::Button::new(
                            RichText::new(tr("Done")).size(11.0).color(Color32::WHITE),
                        )
                        .small()
                        .fill(theme::BG_CONTROL),
                    )
                    .clicked()
                {
                    view_state.painter_mode = PainterMode::Off;
                }
            });
        });
}

pub(super) fn ordered_selection_paths(
    entries: &[CatalogEntry],
    selected_paths: &HashSet<PathBuf>,
) -> Vec<PathBuf> {
    let mut ordered = Vec::with_capacity(selected_paths.len());
    let mut seen = HashSet::with_capacity(selected_paths.len());
    for entry in entries {
        if selected_paths.contains(&entry.path) && seen.insert(entry.path.clone()) {
            ordered.push(entry.path.clone());
        }
    }
    if ordered.len() < selected_paths.len() {
        let mut remainder: Vec<PathBuf> = selected_paths
            .iter()
            .filter(|p| !seen.contains(*p))
            .cloned()
            .collect();
        remainder.sort();
        ordered.extend(remainder);
    }
    ordered
}
