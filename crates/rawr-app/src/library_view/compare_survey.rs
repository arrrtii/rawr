//! Side-by-side Compare View and multi-photo Survey Mode for culling candidate shots.

use super::{
    COLOR_PICKED, COLOR_REJECTED, LibraryAction, ThumbnailTextureStore, UV_FULL, aspect_fit_rect,
    draw_corner_badge, format_file_size, rating_button,
};
use crate::i18n::tr;
use crate::theme;
use egui::{
    Align, Align2, Color32, CornerRadius, FontId, Margin, Pos2, Rect, RichText, Sense, Stroke,
    StrokeKind, TextureHandle, Vec2,
};
use rawr_catalog::{CatalogEntry, ThumbnailCache};
use rawr_core::{ColorLabel, PickFlag};
use std::path::Path;

/// Side-by-side synchronized pan/zoom comparison of two candidate shots with quick culling controls.
pub fn render_compare_view(
    ui: &mut egui::Ui,
    primary_entry: Option<&CatalogEntry>,
    secondary_entry: Option<&CatalogEntry>,
    primary_tex: Option<&TextureHandle>,
    secondary_tex: Option<&TextureHandle>,
    sync_zoom: &mut f32,
    sync_pan: &mut Vec2,
) -> LibraryAction {
    let mut action = LibraryAction::default();
    *sync_zoom = sync_zoom.clamp(1.0, 8.0);

    egui::CentralPanel::default()
        .frame(
            egui::Frame::new()
                .fill(theme::appearance(ui).canvas())
                .inner_margin(Margin::same(10)),
        )
        .show(ui, |ui| {
            // Synchronized zoom toolbar
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(tr("SIDE-BY-SIDE COMPARE"))
                        .strong()
                        .size(11.5)
                        .color(Color32::WHITE),
                );
                ui.separator();

                for (label, z) in [(tr("Fit"), 1.0f32), ("150%", 1.5), ("200%", 2.0), ("400%", 4.0)] {
                    let active = (*sync_zoom - z).abs() < 0.05;
                    if ui.selectable_label(active, label).clicked() {
                        *sync_zoom = z;
                        if (z - 1.0).abs() < 0.01 {
                            *sync_pan = Vec2::ZERO;
                        }
                    }
                }
                if ui.small_button(tr("Reset Pan")).clicked() {
                    *sync_zoom = 1.0;
                    *sync_pan = Vec2::ZERO;
                }

                ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                    ui.add(egui::Label::new(
                        RichText::new(tr_format!("Sync Zoom: {0}%  |  Scroll to zoom, drag to pan both frames", format_args!("{:.0}", *sync_zoom * 100.0)))
                        .monospace()
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                    ).truncate());
                });
            });
            ui.add_space(6.0);

            let total_rect = ui.available_rect_before_wrap();
            let gap = 10.0;
            let half_w = ((total_rect.width() - gap) * 0.5).max(120.0);
            let left_rect =
                Rect::from_min_size(total_rect.min, Vec2::new(half_w, total_rect.height()));
            let right_rect = Rect::from_min_size(
                Pos2::new(total_rect.left() + half_w + gap, total_rect.top()),
                Vec2::new(half_w, total_rect.height()),
            );

            ui.scope_builder(egui::UiBuilder::new().max_rect(left_rect), |ui| {
                render_compare_pane(
                    ui,
                    tr("SELECT (PRIMARY)"),
                    theme::ACCENT_INDIGO,
                    primary_entry,
                    primary_tex,
                    sync_zoom,
                    sync_pan,
                    tr("Select a photo in Library or Filmstrip to inspect here."),
                    &mut action,
                );
            });

            ui.scope_builder(egui::UiBuilder::new().max_rect(right_rect), |ui| {
                render_compare_pane(
                    ui,
                    tr("CANDIDATE (SECONDARY)"),
                    Color32::from_rgb(100, 116, 139),
                    secondary_entry,
                    secondary_tex,
                    sync_zoom,
                    sync_pan,
                    tr("Right-click any photo in Library or Filmstrip -> Set as Compare Candidate."),
                    &mut action,
                );
            });
        });

    action
}

#[allow(clippy::too_many_arguments)]
fn render_compare_pane(
    ui: &mut egui::Ui,
    role_badge: &str,
    badge_color: Color32,
    entry: Option<&CatalogEntry>,
    tex: Option<&TextureHandle>,
    sync_zoom: &mut f32,
    sync_pan: &mut Vec2,
    empty_hint: &str,
    action: &mut LibraryAction,
) {
    let ctx = ui.ctx().clone();
    egui::Frame::new()
        .fill(theme::BG_PANEL)
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::same(8))
        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
        .show(ui, |ui| {
            ui.set_min_size(ui.available_size());

            // Top pane header
            ui.horizontal(|ui| {
                egui::Frame::new()
                    .fill(badge_color.gamma_multiply(0.28))
                    .corner_radius(CornerRadius::same(4))
                    .inner_margin(Margin::symmetric(6, 2))
                    .stroke(Stroke::new(1.0, badge_color))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(role_badge)
                                .size(10.0)
                                .strong()
                                .color(Color32::WHITE),
                        );
                    });

                if let Some(e) = entry {
                    ui.add_sized(
                        [ui.available_width() - 84., 20.],
                        egui::Label::new(RichText::new(&e.file_name).strong().size(12.)).truncate(),
                    )
                    .on_hover_text(&e.file_name);
                    ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                        if ui.small_button(tr("Develop")).clicked() {
                            action.open_in_develop = Some(e.path.clone());
                        }
                    });
                }
            });
            ui.add_space(6.0);

            // Synchronized zoom/pan viewport
            let controls_reserve = 36.0;
            let view_h = (ui.available_height() - controls_reserve).max(100.0);
            let view_size = Vec2::new(ui.available_width().max(80.0), view_h);
            let (view_rect, response) = ui.allocate_exact_size(view_size, Sense::click_and_drag());

            let painter = ui.painter();
            painter.rect(
                view_rect,
                CornerRadius::same(6),
                theme::appearance(ui).canvas(),
                Stroke::new(1.0, theme::BORDER_HAIRLINE),
                StrokeKind::Inside,
            );

            // Synchronized pointer pan & zoom
            if response.dragged() {
                *sync_pan += response.drag_delta();
            }
            if response.double_clicked() {
                if *sync_zoom > 1.05 {
                    *sync_zoom = 1.0;
                    *sync_pan = Vec2::ZERO;
                } else {
                    *sync_zoom = 2.5;
                }
            }
            if response.hovered() {
                let (scroll_y, pinch) = ctx.input(|i| (i.smooth_scroll_delta.y, i.zoom_delta()));
                let factor = if (pinch - 1.0).abs() > 1e-4 {
                    pinch
                } else if scroll_y.abs() > 0.1 {
                    (scroll_y * 0.0025).exp()
                } else {
                    1.0
                };
                if (factor - 1.0).abs() > 1e-4 {
                    let old_z = *sync_zoom;
                    let new_z = (old_z * factor).clamp(1.0, 8.0);
                    if (new_z - 1.0).abs() < 0.02 {
                        *sync_zoom = 1.0;
                        *sync_pan = Vec2::ZERO;
                    } else {
                        let ratio = new_z / old_z;
                        *sync_pan *= ratio;
                        *sync_zoom = new_z;
                    }
                }
            }

            if let Some(handle) = tex {
                let base_fit = aspect_fit_rect(view_rect.shrink(4.0), handle.resolution_vec2());
                let scaled_size = base_fit.size() * *sync_zoom;
                let max_pan_x = ((scaled_size.x - view_rect.width()) * 0.5).max(0.0);
                let max_pan_y = ((scaled_size.y - view_rect.height()) * 0.5).max(0.0);
                sync_pan.x = sync_pan.x.clamp(-max_pan_x, max_pan_x);
                sync_pan.y = sync_pan.y.clamp(-max_pan_y, max_pan_y);

                let img_rect = Rect::from_center_size(view_rect.center() + *sync_pan, scaled_size);
                let clipped = ui.painter().with_clip_rect(view_rect.shrink(1.0));
                clipped.image(handle.id(), img_rect, UV_FULL, Color32::WHITE);
            } else {
                let hint = if entry.is_some() {
                    tr("Loading preview...")
                } else {
                    empty_hint
                };
                let galley = painter.layout(
                    hint.to_owned(),
                    FontId::proportional(12.0),
                    theme::TEXT_MUTED,
                    (view_rect.width() - 16.).max(1.),
                );
                painter.galley(
                    view_rect.center() - galley.size() * 0.5,
                    galley,
                    theme::TEXT_MUTED,
                );
            }

            ui.add_space(6.0);

            // Bottom quick-cull strip under frame
            if let Some(e) = entry {
                ui.horizontal(|ui| {
                    let picked = e.flag == PickFlag::Picked;
                    let rejected = e.flag == PickFlag::Rejected;

                    let pick_text = RichText::new(tr("Pick")).size(11.5).color(if picked {
                        COLOR_PICKED
                    } else {
                        theme::TEXT_PRIMARY
                    });
                    if ui.selectable_label(picked, pick_text).clicked() {
                        let next = if picked {
                            PickFlag::Unflagged
                        } else {
                            PickFlag::Picked
                        };
                        action.quick_flag = Some((e.path.clone(), next));
                    }

                    let rej_text = RichText::new(tr("Reject")).size(11.5).color(if rejected {
                        COLOR_REJECTED
                    } else {
                        theme::TEXT_PRIMARY
                    });
                    if ui.selectable_label(rejected, rej_text).clicked() {
                        let next = if rejected {
                            PickFlag::Unflagged
                        } else {
                            PickFlag::Rejected
                        };
                        action.quick_flag = Some((e.path.clone(), next));
                    }

                    ui.separator();

                    for star in 1u8..=5 {
                        let active = e.rating >= star;
                        if rating_button(ui, active).clicked() {
                            let next = if e.rating == star { 0 } else { star };
                            action.quick_rate = Some((e.path.clone(), next));
                        }
                    }

                    ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                        ui.label(
                            RichText::new(format_file_size(e.file_size))
                                .monospace()
                                .size(10.5)
                                .color(theme::TEXT_MUTED),
                        );
                    });
                });
            }
        });
}

/// Multi-photo Survey Mode comparing 2-9 candidate shots side-by-side to narrow
/// down a burst until the strongest frame remains.
pub fn render_survey_view(
    ui: &mut egui::Ui,
    survey_entries: &[CatalogEntry],
    active_path: Option<&Path>,
    thumbs: &mut ThumbnailTextureStore,
    cache: &ThumbnailCache,
) -> LibraryAction {
    let mut action = LibraryAction::default();
    let ctx = ui.ctx().clone();
    let shown = &survey_entries[..survey_entries.len().min(9)];

    egui::CentralPanel::default()
        .frame(
            egui::Frame::new()
                .fill(theme::appearance(ui).canvas())
                .inner_margin(Margin::same(10)),
        )
        .show(ui, |ui| {
            // Top Survey toolbar
            ui.horizontal(|ui| {
                let header = if survey_entries.len() > shown.len() {
                    tr_format!("SURVEY MODE ({0} of {1} photos)", shown.len(), survey_entries.len())
                } else {
                    tr_format!("SURVEY MODE ({0} photos)", shown.len())
                };
                ui.label(
                    RichText::new(header)
                        .strong()
                        .size(11.5)
                        .color(Color32::WHITE),
                );
                ui.separator();
                ui.add(
                    egui::Label::new(
                        RichText::new(
                            tr("Narrow down a burst - click x to dismiss candidates, P/X to flag, 1-5 to rate, double-click to Develop"),
                        )
                        .size(11.0)
                        .color(theme::TEXT_MUTED),
                    )
                    .truncate(),
                );
            });
            ui.add_space(8.0);

            if shown.is_empty() {
                let avail = ui.available_rect_before_wrap();
                let card = Rect::from_center_size(avail.center(), Vec2::new(420.0, 140.0));
                ui.painter().rect(
                    card,
                    CornerRadius::same(10),
                    theme::BG_PANEL,
                    Stroke::new(1.0, theme::BORDER_HAIRLINE),
                    StrokeKind::Inside,
                );
                ui.scope_builder(egui::UiBuilder::new().max_rect(card.shrink(18.0)), |ui| {
                    ui.vertical_centered(|ui| {
                        ui.add_space(14.0);
                        ui.label(
                            RichText::new(tr("No photos in Survey"))
                                .strong()
                                .size(15.0)
                                .color(Color32::WHITE),
                        );
                        ui.add_space(6.0);
                        ui.label(
                            RichText::new(
                                tr("Select 2-9 photos in Library Grid and click Survey to compare a burst side-by-side."),
                            )
                            .size(11.5)
                            .color(theme::TEXT_MUTED),
                        );
                    });
                });
                return;
            }

            let (cols, rows) = survey_grid_dims(shown.len());
            let avail = ui.available_rect_before_wrap();
            let gap = 8.0;
            let tile_w =
                ((avail.width() - gap * (cols.saturating_sub(1) as f32)) / cols as f32).max(120.0);
            let tile_h =
                ((avail.height() - gap * (rows.saturating_sub(1) as f32)) / rows as f32).max(120.0);

            for (idx, entry) in shown.iter().enumerate() {
                let col = idx % cols;
                let row = idx / cols;
                let tile_min = Pos2::new(
                    avail.left() + col as f32 * (tile_w + gap),
                    avail.top() + row as f32 * (tile_h + gap),
                );
                let tile_rect = Rect::from_min_size(tile_min, Vec2::new(tile_w, tile_h));
                let is_active = active_path.is_some_and(|p| p == entry.path.as_path());
                let tex = thumbs.get_or_request(&entry.path, cache, &ctx);

                ui.scope_builder(egui::UiBuilder::new().max_rect(tile_rect), |ui| {
                    render_survey_tile(ui, entry, tex, is_active, &mut action);
                });
            }
        });

    action
}

pub(super) fn survey_grid_dims(count: usize) -> (usize, usize) {
    match count {
        0 | 1 => (1, 1),
        2 => (2, 1),
        3..=4 => (2, 2),
        5..=6 => (3, 2),
        _ => (3, 3),
    }
}

fn render_survey_tile(
    ui: &mut egui::Ui,
    entry: &CatalogEntry,
    tex: Option<&TextureHandle>,
    is_active: bool,
    action: &mut LibraryAction,
) {
    let border = if is_active {
        Stroke::new(2.0, theme::ACCENT_INDIGO)
    } else {
        Stroke::new(1.0, theme::BORDER_HAIRLINE)
    };

    egui::Frame::new()
        .fill(theme::BG_PANEL)
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::same(6))
        .stroke(border)
        .show(ui, |ui| {
            let inner_size = ui.available_size();
            ui.set_min_size(inner_size);
            ui.set_max_size(inner_size);

            // Tile header: filename + Develop + dismiss x
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                let name_w = (ui.available_width() - 88.0).max(40.0);
                ui.add_sized(
                    [name_w, 18.0],
                    egui::Label::new(RichText::new(&entry.file_name).strong().size(11.5).color(
                        if entry.flag == PickFlag::Rejected {
                            theme::TEXT_MUTED
                        } else {
                            Color32::WHITE
                        },
                    ))
                    .truncate(),
                )
                .on_hover_text(&entry.file_name);

                ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                    if ui
                        .small_button("x")
                        .on_hover_text(tr("Dismiss from Survey"))
                        .clicked()
                    {
                        action.remove_from_survey = Some(entry.path.clone());
                    }
                    if ui
                        .small_button(tr("Develop"))
                        .on_hover_text(tr("Open this candidate in Develop"))
                        .clicked()
                    {
                        action.open_in_develop = Some(entry.path.clone());
                    }
                });
            });

            ui.add_space(4.0);

            // Aspect-fit image area
            let footer_reserve = 28.0;
            let img_h = (ui.available_height() - footer_reserve).max(48.0);
            let img_size = Vec2::new(ui.available_width().max(48.0), img_h);
            let (img_rect, img_resp) = ui.allocate_exact_size(img_size, Sense::click());
            let painter = ui.painter();

            painter.rect_filled(
                img_rect,
                CornerRadius::same(4),
                theme::appearance(ui).canvas(),
            );

            let tint = if entry.flag == PickFlag::Rejected {
                Color32::from_rgba_unmultiplied(255, 255, 255, 115)
            } else {
                Color32::WHITE
            };
            if let Some(handle) = tex {
                let fit = aspect_fit_rect(img_rect.shrink(3.0), handle.resolution_vec2());
                painter.image(handle.id(), fit, UV_FULL, tint);
            } else {
                painter.text(
                    img_rect.center(),
                    Align2::CENTER_CENTER,
                    tr("Loading..."),
                    FontId::proportional(11.0),
                    theme::TEXT_MUTED,
                );
            }

            if entry.color_label != ColorLabel::None {
                let [r, g, b] = entry.color_label.rgb();
                painter.rect_filled(
                    Rect::from_min_max(
                        Pos2::new(img_rect.left() + 3.0, img_rect.top() + 2.0),
                        Pos2::new(img_rect.right() - 3.0, img_rect.top() + 5.0),
                    ),
                    CornerRadius::same(1),
                    Color32::from_rgb(r, g, b),
                );
            }

            match entry.flag {
                PickFlag::Picked => {
                    draw_corner_badge(
                        painter,
                        Pos2::new(img_rect.left() + 6.0, img_rect.top() + 6.0),
                        "P",
                        COLOR_PICKED,
                    );
                }
                PickFlag::Rejected => {
                    draw_corner_badge(
                        painter,
                        Pos2::new(img_rect.left() + 6.0, img_rect.top() + 6.0),
                        "X",
                        COLOR_REJECTED,
                    );
                }
                PickFlag::Unflagged => {}
            }

            if img_resp.double_clicked() {
                action.open_in_develop = Some(entry.path.clone());
            } else if img_resp.clicked() {
                action.select_photo = Some(entry.path.clone());
            }

            ui.add_space(4.0);

            // Bottom quick-cull strip: Pick P / Reject X / 1-5 Stars
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 3.0;
                let picked = entry.flag == PickFlag::Picked;
                let rejected = entry.flag == PickFlag::Rejected;

                if ui
                    .selectable_label(
                        picked,
                        RichText::new("P").strong().size(11.0).color(if picked {
                            COLOR_PICKED
                        } else {
                            theme::TEXT_MUTED
                        }),
                    )
                    .on_hover_text(tr("Pick (P)"))
                    .clicked()
                {
                    let next = if picked {
                        PickFlag::Unflagged
                    } else {
                        PickFlag::Picked
                    };
                    action.quick_flag = Some((entry.path.clone(), next));
                }

                if ui
                    .selectable_label(
                        rejected,
                        RichText::new("X").strong().size(11.0).color(if rejected {
                            COLOR_REJECTED
                        } else {
                            theme::TEXT_MUTED
                        }),
                    )
                    .on_hover_text(tr("Reject (X)"))
                    .clicked()
                {
                    let next = if rejected {
                        PickFlag::Unflagged
                    } else {
                        PickFlag::Rejected
                    };
                    action.quick_flag = Some((entry.path.clone(), next));
                }

                ui.separator();

                for star in 1u8..=5 {
                    let active = entry.rating >= star;
                    if rating_button(ui, active).clicked() {
                        let next = if entry.rating == star { 0 } else { star };
                        action.quick_rate = Some((entry.path.clone(), next));
                    }
                }
            });
        });
}
