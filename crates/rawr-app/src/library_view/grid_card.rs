//! Individual DAM Library Grid card rendering, status badges, stack pills, and context menu.

use super::grid::ordered_selection_paths;
use super::{
    COLOR_PICKED, COLOR_REJECTED, COLOR_STAR_ON, LibraryAction, UV_FULL, aspect_fit_rect,
    draw_corner_badge, format_file_size,
};
use crate::i18n::tr;
use crate::theme;
use egui::{
    Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Stroke, StrokeKind,
    TextureHandle, Vec2,
};
use rawr_catalog::{Album, CatalogEntry, CatalogScope, PublishItemStatus, PublishServiceRecord};
use rawr_core::{ColorLabel, PickFlag};
use std::collections::HashSet;
use std::path::PathBuf;

const COLOR_EDITED: Color32 = Color32::from_rgb(129, 140, 248);
const COLOR_QUICK_COLLECTION: Color32 = Color32::from_rgb(245, 245, 250);
const COLOR_BADGE_SP: Color32 = Color32::from_rgb(52, 211, 153);
const COLOR_BADGE_VID: Color32 = Color32::from_rgb(251, 191, 36);
const COLOR_BADGE_GPS: Color32 = Color32::from_rgb(56, 189, 248);
const COLOR_PUBLISH_NEW: Color32 = Color32::from_rgb(34, 211, 238);
const COLOR_PUBLISH_MOD: Color32 = Color32::from_rgb(245, 158, 11);
const COLOR_PUBLISH_OK: Color32 = Color32::from_rgb(52, 211, 153);

pub(super) const GRID_HEADER_H: f32 = 24.0;

pub(super) fn paint_grid_title(
    painter: &egui::Painter,
    rect: Rect,
    index: usize,
    entry: &CatalogEntry,
    selected: bool,
) {
    let center = rect.left_top() + Vec2::new(7.0, GRID_HEADER_H * 0.5);
    let ink = if selected {
        theme::TEXT_ON_SELECTED
    } else {
        theme::TEXT_PRIMARY
    };
    let number = painter.text(
        center,
        Align2::LEFT_CENTER,
        index.to_string(),
        FontId::monospace(10.0),
        if selected {
            ink
        } else {
            Color32::from_gray(180)
        },
    );
    let mut right = rect.right() - 7.0;
    if entry.color_label != ColorLabel::None {
        let [r, g, b] = entry.color_label.rgb();
        let swatch = Rect::from_center_size(Pos2::new(right - 4.0, center.y), Vec2::splat(8.0));
        painter.rect(
            swatch,
            0,
            Color32::from_rgb(r, g, b),
            Stroke::new(1.0, theme::BORDER_HAIRLINE),
            StrokeKind::Outside,
        );
        right -= 15.0;
    }
    let left = number.right() + 8.0;
    let mut name = egui::text::LayoutJob::simple_singleline(
        entry.file_name.clone(),
        FontId::proportional(11.5),
        ink,
    );
    name.wrap = egui::text::TextWrapping::truncate_at_width((right - left).max(0.0));
    name.wrap.overflow_character = Some('.');
    let galley = painter.layout_job(name);
    painter.galley(
        Pos2::new(left, center.y - galley.size().y * 0.5),
        galley,
        ink,
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_dam_grid_card(
    ui: &mut egui::Ui,
    entry: &CatalogEntry,
    all_entries: &[CatalogEntry],
    tex: Option<&TextureHandle>,
    is_primary: bool,
    is_multi: bool,
    painter_active: bool,
    publish_status: Option<PublishItemStatus>,
    publish_services: &[PublishServiceRecord],
    active_publish_service_id: Option<i64>,
    selected_paths: &HashSet<PathBuf>,
    active_scope: &CatalogScope,
    albums: &[Album],
    has_clipboard: bool,
    card_size: Vec2,
    thumb_h: f32,
    action: &mut LibraryAction,
) {
    let (rect, response) = ui.allocate_exact_size(card_size, Sense::click());
    let painter = ui.painter();
    let multi_active = selected_paths.len() > 1;

    let bg = if is_primary {
        Color32::from_gray(184)
    } else if is_multi {
        Color32::from_gray(138)
    } else if response.hovered() {
        theme::BG_SURFACE_HOVER
    } else {
        theme::BORDER_SUBTLE
    };
    let border = if painter_active && response.hovered() {
        Stroke::new(2.0, Color32::WHITE)
    } else {
        Stroke::new(1.0, theme::BORDER_HAIRLINE)
    };
    painter.rect(rect, 0, bg, border, StrokeKind::Inside);

    let thumb_rect = Rect::from_min_size(
        rect.left_top() + Vec2::new(6.0, GRID_HEADER_H),
        Vec2::new(card_size.x - 12.0, thumb_h),
    );
    painter.rect_filled(thumb_rect, 0, Color32::from_gray(20));

    let tint = if entry.flag == PickFlag::Rejected {
        Color32::from_rgba_unmultiplied(255, 255, 255, 115)
    } else {
        Color32::WHITE
    };

    if let Some(handle) = tex {
        let fit = aspect_fit_rect(thumb_rect.shrink(2.0), handle.resolution_vec2());
        painter.image(handle.id(), fit, UV_FULL, tint);
    } else {
        painter.text(
            thumb_rect.center(),
            Align2::CENTER_CENTER,
            tr("Loading..."),
            FontId::proportional(10.5),
            theme::TEXT_MUTED,
        );
    }

    if painter_active && response.hovered() {
        painter.rect_stroke(
            thumb_rect,
            0,
            Stroke::new(2.0, Color32::WHITE),
            StrokeKind::Inside,
        );
    }

    // Top-left Pick / Reject badge
    let has_flag_badge = entry.flag != PickFlag::Unflagged;
    match entry.flag {
        PickFlag::Picked => {
            draw_corner_badge(
                painter,
                Pos2::new(thumb_rect.left() + 5.0, thumb_rect.top() + 5.0),
                "P",
                COLOR_PICKED,
            );
        }
        PickFlag::Rejected => {
            draw_corner_badge(
                painter,
                Pos2::new(thumb_rect.left() + 5.0, thumb_rect.top() + 5.0),
                "X",
                COLOR_REJECTED,
            );
        }
        PickFlag::Unflagged => {}
    }

    // Stack pill badge (top-left beside flag badge)
    let stack_left = thumb_rect.left() + if has_flag_badge { 27.0 } else { 5.0 };
    let stack_pill_rect = if entry.stack_count > 1 && entry.stack_rank == 0 {
        let text = format!("x{}", entry.stack_count);
        let pill = stack_pill_bounds(Pos2::new(stack_left, thumb_rect.top() + 5.0), &text);
        let hovered = response.hover_pos().is_some_and(|p| pill.contains(p));
        draw_stack_pill(painter, pill, &text, true, hovered);
        Some(pill)
    } else if entry.stack_id.is_some() && entry.stack_rank > 0 {
        let text = format!("#{}", entry.stack_rank + 1);
        let pill = stack_pill_bounds(Pos2::new(stack_left, thumb_rect.top() + 5.0), &text);
        let hovered = response.hover_pos().is_some_and(|p| pill.contains(p));
        draw_stack_pill(painter, pill, &text, false, hovered);
        Some(pill)
    } else {
        None
    };

    // Top-right selection checkmark badge (when multi-selected), Quick Collection dot & Edited dot
    let show_check = (is_multi && !is_primary) || (is_multi && multi_active);
    if show_check {
        let check_center = Pos2::new(thumb_rect.right() - 12.0, thumb_rect.top() + 12.0);
        draw_selection_check(painter, check_center, is_primary);
    }

    let mut right_dot_x = if show_check {
        thumb_rect.right() - 28.0
    } else {
        thumb_rect.right() - 9.0
    };

    if entry.in_quick_collection {
        let qc_center = Pos2::new(right_dot_x, thumb_rect.top() + 9.0);
        painter.circle_filled(qc_center, 4.5, COLOR_QUICK_COLLECTION);
        painter.circle_stroke(qc_center, 4.5, Stroke::new(1.0, theme::BG_CANVAS));
        if response
            .hover_pos()
            .is_some_and(|p| p.distance(qc_center) <= 8.0)
        {
            response
                .clone()
                .on_hover_text(tr("In Quick Collection (B)"));
        }
        right_dot_x -= 13.0;
    }

    if entry.is_edited {
        let dot_center = Pos2::new(right_dot_x, thumb_rect.top() + 9.0);
        painter.circle_filled(dot_center, 4.5, COLOR_EDITED);
        painter.circle_stroke(dot_center, 4.5, Stroke::new(1.0, theme::BG_CANVAS));
    }

    // Bottom-right subtle metadata pills: SP (Smart Preview), VID (Video), GPS (Geotagged)
    let mut badge_right = thumb_rect.right() - 5.0;
    let badge_bottom = thumb_rect.bottom() - 5.0;
    for (present, label, color) in [
        (entry.gps_lat.is_some(), "GPS", COLOR_BADGE_GPS),
        (entry.is_video, "VID", COLOR_BADGE_VID),
        (entry.has_smart_preview, "SP", COLOR_BADGE_SP),
    ] {
        if present {
            let pill_w = (label.len() as f32 * 5.8 + 8.0).max(20.0);
            let pill_rect = Rect::from_min_max(
                Pos2::new(badge_right - pill_w, badge_bottom - 14.0),
                Pos2::new(badge_right, badge_bottom),
            );
            draw_card_tag_pill(painter, pill_rect, label, color);
            badge_right = pill_rect.left() - 4.0;
        }
    }

    // Bottom-left Publish Service status pill: NEW (cyan), MOD (amber), PUB (green)
    if let Some(status) = publish_status {
        let (pub_label, pub_color) = match status {
            PublishItemStatus::NewToPublish => (tr("NEW"), COLOR_PUBLISH_NEW),
            PublishItemStatus::ModifiedToRepublish => ("MOD", COLOR_PUBLISH_MOD),
            PublishItemStatus::UpToDate => ("PUB", COLOR_PUBLISH_OK),
        };
        let pill_w = (pub_label.len() as f32 * 5.8 + 8.0).max(24.0);
        let pill_rect = Rect::from_min_max(
            Pos2::new(thumb_rect.left() + 5.0, badge_bottom - 14.0),
            Pos2::new(thumb_rect.left() + 5.0 + pill_w, badge_bottom),
        );
        draw_card_tag_pill(painter, pill_rect, pub_label, pub_color);
    }

    // Keep the entire rating hit area below the image well.
    let stars_y = thumb_rect.bottom() + 6.0;
    let light = is_primary || is_multi;
    for i in 0..5 {
        let lit = i < entry.rating;
        let center = Pos2::new(rect.left() + 14.0 + 12.0 * f32::from(i), stars_y + 7.0);
        crate::widgets::paint_five_point_star(
            painter,
            center,
            5.0,
            match (light, lit) {
                (true, true) => theme::TEXT_ON_SELECTED,
                (true, false) => Color32::from_gray(95),
                (false, true) => COLOR_STAR_ON,
                (false, false) => Color32::from_gray(114),
            },
            lit,
        );
    }

    painter.text(
        Pos2::new(rect.right() - 8.0, stars_y + 1.0),
        Align2::RIGHT_TOP,
        format_file_size(entry.file_size),
        FontId::monospace(9.5),
        if light {
            theme::TEXT_ON_SELECTED
        } else {
            theme::TEXT_MUTED
        },
    );

    // Click & double-click interactions
    if painter_active {
        if response.clicked() {
            action.paint_photo = Some(entry.path.clone());
        }
    } else if response.double_clicked() {
        let on_stack_pill = response
            .interact_pointer_pos()
            .zip(stack_pill_rect)
            .is_some_and(|(p, r)| r.contains(p));
        if !on_stack_pill {
            action.open_in_develop = Some(entry.path.clone());
        }
    } else if response.clicked() {
        let pointer_pos = response.interact_pointer_pos();
        if let (Some(pos), Some(pill)) = (pointer_pos, stack_pill_rect)
            && pill.contains(pos)
            && let Some(sid) = entry.stack_id
        {
            action.toggle_stack_expand = Some(sid);
        } else {
            if let Some(pos) = pointer_pos
                && pos.y >= stars_y - 2.0
                && pos.y <= rect.bottom()
                && pos.x >= rect.left() + 6.0
                && pos.x <= rect.left() + 70.0
            {
                let star_idx =
                    (((pos.x - (rect.left() + 8.0)) / 12.0).floor() as i32 + 1).clamp(1, 5) as u8;
                let new_rating = if entry.rating == star_idx {
                    0
                } else {
                    star_idx
                };
                action.quick_rate = Some((entry.path.clone(), new_rating));
            }
            let (ctrl, shift) = ui
                .ctx()
                .input(|i| (i.modifiers.command || i.modifiers.ctrl, i.modifiers.shift));
            action.click_photo = Some((entry.path.clone(), ctrl, shift));
        }
    }

    attach_dam_context_menu(
        &response,
        entry,
        all_entries,
        selected_paths,
        active_scope,
        albums,
        publish_services,
        active_publish_service_id,
        has_clipboard,
        action,
    );
}

#[allow(clippy::too_many_arguments)]
fn attach_dam_context_menu(
    response: &egui::Response,
    entry: &CatalogEntry,
    all_entries: &[CatalogEntry],
    selected_paths: &HashSet<PathBuf>,
    active_scope: &CatalogScope,
    albums: &[Album],
    publish_services: &[PublishServiceRecord],
    active_publish_service_id: Option<i64>,
    has_clipboard: bool,
    action: &mut LibraryAction,
) {
    response.context_menu(|ui| {
        // Compute target paths lazily only when the context menu is actually open.
        let target_paths: Vec<PathBuf> =
            if selected_paths.contains(&entry.path) && selected_paths.len() > 1 {
                ordered_selection_paths(all_entries, selected_paths)
            } else {
                vec![entry.path.clone()]
            };
        let bulk_target = target_paths.len() > 1;
        if ui.button(tr("Open in Develop")).clicked() {
            action.open_in_develop = Some(entry.path.clone());
            ui.close();
        }
        if ui.button(tr("Set as Compare Candidate")).clicked() {
            action.set_compare_secondary = Some(entry.path.clone());
            ui.close();
        }
        if ui.button(tr("Set as Reference Photo (Develop)")).clicked() {
            action.set_reference_photo = Some(entry.path.clone());
            ui.close();
        }
        if ui.button(tr("Edit in External Editor...")).clicked() {
            action.edit_in_external = Some(entry.path.clone());
            ui.close();
        }
        if selected_paths.len() >= 2
            && ui
                .button(tr_format!("Survey Selected ({0})", selected_paths.len()))
                .clicked()
        {
            action.open_survey_mode = true;
            ui.close();
        }

        ui.separator();

        if ui.button(tr("Build Smart Preview(s)")).clicked() {
            action.build_smart_previews = Some(target_paths.clone());
            ui.close();
        }
        if ui.button(tr("Move to Folder...")).clicked() {
            action.move_photos_to_folder = Some(target_paths.clone());
            ui.close();
        }

        ui.separator();

        let qc_label = if entry.in_quick_collection {
            tr("Remove from Quick Collection (B)")
        } else {
            tr("Add to Quick Collection (B)")
        };
        if ui.button(qc_label).clicked() {
            action.toggle_quick_collection = Some(entry.path.clone());
            ui.close();
        }

        ui.menu_button(tr("Add to Album"), |ui| {
            if albums.is_empty() {
                ui.add_enabled(false, egui::Button::new(tr("No albums yet")));
            } else {
                for album in albums {
                    if ui.button(&album.name).clicked() {
                        action.add_to_album = Some((album.id, target_paths.clone()));
                        ui.close();
                    }
                }
            }
        });
        if let CatalogScope::Album(album_id) = *active_scope
            && ui.button(tr("Remove from Album")).clicked()
        {
            action.remove_from_album = Some((album_id, target_paths.clone()));
            ui.close();
        }

        if !publish_services.is_empty() {
            ui.menu_button(tr("Add to Publish Service"), |ui| {
                for svc in publish_services {
                    if ui.button(&svc.name).clicked() {
                        action.add_to_publish_service = Some((svc.id, target_paths.clone()));
                        ui.close();
                    }
                }
            });
        }
        if let Some(svc_id) = active_publish_service_id
            && ui.button(tr("Remove from Publish Service")).clicked()
        {
            action.remove_from_publish_service = Some((svc_id, target_paths.clone()));
            ui.close();
        }

        ui.separator();

        if selected_paths.len() >= 2
            && ui
                .button(tr_format!("Stack Selected ({0})", selected_paths.len()))
                .clicked()
        {
            action.stack_selected = true;
            ui.close();
        }
        if entry.stack_id.is_some() && ui.button(tr("Unstack")).clicked() {
            action.unstack_paths = Some(target_paths.clone());
            ui.close();
        }
        if entry.stack_id.is_some()
            && entry.stack_rank > 0
            && ui.button(tr("Promote to Top of Stack")).clicked()
        {
            action.promote_stack_top = Some(entry.path.clone());
            ui.close();
        }

        ui.separator();

        if ui.button(tr("Copy Settings...")).clicked() {
            action.open_copy_settings = true;
            ui.close();
        }
        if ui
            .add_enabled(has_clipboard, egui::Button::new(tr("Paste Settings...")))
            .clicked()
        {
            action.open_paste_settings = true;
            ui.close();
        }
        if ui.button(tr("Batch Rename...")).clicked() {
            action.open_batch_rename = true;
            ui.close();
        }

        ui.separator();

        if ui
            .button(RichText::new(tr("Flag as Picked (P)")).color(COLOR_PICKED))
            .clicked()
        {
            if bulk_target {
                action.bulk_flag = Some(PickFlag::Picked);
            } else {
                action.quick_flag = Some((entry.path.clone(), PickFlag::Picked));
            }
            ui.close();
        }
        if ui
            .button(RichText::new(tr("Flag as Rejected (X)")).color(COLOR_REJECTED))
            .clicked()
        {
            if bulk_target {
                action.bulk_flag = Some(PickFlag::Rejected);
            } else {
                action.quick_flag = Some((entry.path.clone(), PickFlag::Rejected));
            }
            ui.close();
        }
        if ui.button(tr("Clear Flag (U)")).clicked() {
            if bulk_target {
                action.bulk_flag = Some(PickFlag::Unflagged);
            } else {
                action.quick_flag = Some((entry.path.clone(), PickFlag::Unflagged));
            }
            ui.close();
        }
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(tr("Rate:"))
                    .size(11.0)
                    .color(theme::TEXT_MUTED),
            );
            for star in 0u8..=5 {
                if ui.small_button(star.to_string()).clicked() {
                    if bulk_target {
                        action.bulk_rate = Some(star);
                    } else {
                        action.quick_rate = Some((entry.path.clone(), star));
                    }
                    ui.close();
                }
            }
        });
        ui.separator();
        if ui
            .button(RichText::new(tr("Move to Trash...")).color(COLOR_REJECTED))
            .clicked()
        {
            if bulk_target {
                action.bulk_trash = true;
            } else {
                action.trash_photo = Some(entry.path.clone());
            }
            ui.close();
        }
    });
}

fn stack_pill_bounds(top_left: Pos2, text: &str) -> Rect {
    let w = (text.len() as f32 * 6.5 + 10.0).max(24.0);
    Rect::from_min_size(top_left, Vec2::new(w, 18.0))
}

fn draw_stack_pill(painter: &egui::Painter, rect: Rect, text: &str, is_cover: bool, hovered: bool) {
    let fill = if hovered {
        theme::ACCENT_INDIGO.gamma_multiply(0.85)
    } else if is_cover {
        Color32::from_black_alpha(195)
    } else {
        Color32::from_black_alpha(165)
    };
    let stroke_col = if hovered {
        Color32::WHITE
    } else if is_cover {
        theme::ACCENT_INDIGO_HOVER
    } else {
        theme::TEXT_MUTED
    };
    painter.rect_filled(rect, CornerRadius::same(4), fill);
    painter.rect_stroke(
        rect,
        CornerRadius::same(4),
        Stroke::new(1.0, stroke_col),
        StrokeKind::Inside,
    );
    painter.text(
        rect.center(),
        Align2::CENTER_CENTER,
        text,
        FontId::monospace(10.0),
        if is_cover || hovered {
            Color32::WHITE
        } else {
            theme::TEXT_PRIMARY
        },
    );
}

fn draw_card_tag_pill(painter: &egui::Painter, rect: Rect, text: &str, color: Color32) {
    painter.rect_filled(rect, CornerRadius::same(3), Color32::from_black_alpha(190));
    painter.rect_stroke(
        rect,
        CornerRadius::same(3),
        Stroke::new(1.0, color.gamma_multiply(0.85)),
        StrokeKind::Inside,
    );
    painter.text(
        rect.center(),
        Align2::CENTER_CENTER,
        text,
        FontId::monospace(8.5),
        color,
    );
}

fn draw_selection_check(painter: &egui::Painter, center: Pos2, is_primary: bool) {
    let fill = if is_primary {
        theme::TEXT_ON_SELECTED
    } else {
        theme::BG_SELECTED_ROW
    };
    let ink = if is_primary {
        Color32::WHITE
    } else {
        theme::TEXT_ON_SELECTED
    };
    painter.circle_filled(center, 7.5, fill);
    painter.circle_stroke(center, 7.5, Stroke::new(1.0, theme::BG_CANVAS));
    let p0 = Pos2::new(center.x - 3.4, center.y + 0.2);
    let p1 = Pos2::new(center.x - 0.8, center.y + 2.8);
    let p2 = Pos2::new(center.x + 3.6, center.y - 2.6);
    painter.add(egui::Shape::line(vec![p0, p1, p2], Stroke::new(1.6, ink)));
}
