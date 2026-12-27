//! Bottom filmstrip bar with shared curation filters, slide rendering, and photo context menu.

use super::filter_bar::{filmstrip_preset, reset_catalog_filters};
use super::{
    COLOR_PICKED, COLOR_REJECTED, COLOR_STAR_ON, LibraryAction, ThumbnailTextureStore, UV_FULL,
    aspect_fit_rect, selection_changed,
};
use crate::i18n::tr;
use crate::theme;
use egui::{
    Align, Align2, Color32, FontId, Pos2, Rect, RichText, ScrollArea, Sense, Stroke, StrokeKind,
    TextureHandle, Vec2,
};
use rawr_catalog::{CatalogEntry, CatalogFilter, ThumbnailCache};
use rawr_core::{ColorLabel, PickFlag};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

const COLOR_STAR_OFF: Color32 = Color32::from_gray(96);

/// Standalone filmstrip for callers that supply a single selection and no shared filter.
#[cfg_attr(not(test), allow(dead_code, reason = "Single-selection filmstrip API"))]
pub fn render_filmstrip_bar(
    ui: &mut egui::Ui,
    entries: &[CatalogEntry],
    selected_path: Option<&Path>,
    thumbs: &mut ThumbnailTextureStore,
    cache: &ThumbnailCache,
    scope_label: &str,
    auto_advance: bool,
) -> LibraryAction {
    let key = ui.make_persistent_id("rawr_filmstrip_filter");
    let mut filter = ui.data_mut(|d| d.get_temp::<CatalogFilter>(key).unwrap_or_default());
    let action = render_filmstrip_bar_with_filter(
        ui,
        entries,
        selected_path,
        thumbs,
        cache,
        scope_label,
        auto_advance,
        &mut filter,
        &HashSet::new(),
    );
    if action.filter_changed {
        ui.data_mut(|d| d.insert_temp(key, filter));
    }
    action
}

fn paint_vector_flag(painter: &egui::Painter, center: Pos2, flag: PickFlag, ink: Color32) {
    let p = |x, y| center + Vec2::new(x, y);
    let stroke = Stroke::new(1.0, ink);
    painter.line_segment([p(-4.5, -6.0), p(-4.5, 6.0)], stroke);
    let points = vec![p(-4.5, -5.0), p(4.5, -5.0), p(4.5, 1.0), p(-4.5, 1.0)];
    let filled = flag == PickFlag::Picked;
    painter.add(egui::Shape::convex_polygon(
        points,
        if filled { ink } else { Color32::TRANSPARENT },
        stroke,
    ));
    if flag == PickFlag::Rejected {
        painter.line_segment([p(-2.0, -4.0), p(2.0, 0.0)], stroke);
        painter.line_segment([p(-2.0, 0.0), p(2.0, -4.0)], stroke);
    }
}

fn filmstrip_filters(ui: &mut egui::Ui, filter: &mut CatalogFilter) -> bool {
    let mut changed = false;
    ui.spacing_mut().item_spacing.x = 1.0;
    ui.spacing_mut().interact_size.y = 18.0;
    ui.spacing_mut().button_padding = Vec2::new(4.0, 1.0);
    ui.spacing_mut().icon_width = 10.0;
    let preset = filmstrip_preset(filter);
    egui::ComboBox::from_id_salt("rawr_strip_preset")
        .width(100.0)
        .selected_text(RichText::new(tr(preset)).size(10.5))
        .show_ui(ui, |ui| {
            for name in ["All", "Picked", "Rated", "Edited"] {
                if ui
                    .selectable_label(preset == name, RichText::new(tr(name)).size(11.0))
                    .clicked()
                    && preset != name
                {
                    reset_catalog_filters(filter);
                    filter.flag = (name == "Picked").then_some(PickFlag::Picked);
                    filter.min_rating = u8::from(name == "Rated");
                    filter.edited_only = name == "Edited";
                    changed = true;
                }
            }
        });
    ui.add_space(6.0);
    for label in ColorLabel::ALL
        .into_iter()
        .rev()
        .filter(|l| *l != ColorLabel::None)
    {
        let (rect, response) = ui.allocate_exact_size(Vec2::new(13.0, 18.0), Sense::click());
        let square = Rect::from_center_size(rect.center(), Vec2::splat(8.0));
        let [r, g, b] = label.rgb();
        let active = filter.color_label == Some(label);
        ui.painter().rect(
            square,
            0,
            Color32::from_rgb(r, g, b),
            Stroke::new(1.0, theme::BG_DEEP),
            StrokeKind::Outside,
        );
        if active || response.hovered() {
            ui.painter().rect_stroke(
                square.expand(1.0),
                0,
                Stroke::new(
                    if active { 1.5 } else { 1.0 },
                    if active {
                        Color32::WHITE
                    } else {
                        theme::TEXT_MUTED
                    },
                ),
                StrokeKind::Outside,
            );
        }
        if response
            .on_hover_text(tr(label.to_xmp_str().unwrap_or_default()))
            .clicked()
        {
            filter.color_label = (!active).then_some(label);
            changed = true;
        }
    }
    ui.add_space(6.0);
    for star in (1..=5).rev() {
        let (rect, response) = ui.allocate_exact_size(Vec2::new(14.0, 18.0), Sense::click());
        let ink = if response.hovered() {
            Color32::WHITE
        } else if filter.min_rating >= star {
            COLOR_STAR_ON
        } else {
            COLOR_STAR_OFF
        };
        crate::widgets::paint_five_point_star(ui.painter(), rect.center(), 6.0, ink, true);
        if response
            .on_hover_text(tr_format!(
                "At least {0} stars (click again to clear)",
                star
            ))
            .clicked()
        {
            filter.min_rating = if filter.min_rating == star { 0 } else { star };
            changed = true;
        }
    }
    ui.label(RichText::new(">=").size(10.5).color(theme::TEXT_MUTED));
    ui.add_space(6.0);
    for flag in [PickFlag::Rejected, PickFlag::Unflagged, PickFlag::Picked] {
        let (rect, response) = ui.allocate_exact_size(Vec2::new(16.0, 18.0), Sense::click());
        let active = filter.flag == Some(flag);
        let ink = if active {
            Color32::WHITE
        } else if response.hovered() {
            theme::TEXT_PRIMARY
        } else {
            theme::TEXT_MUTED
        };
        paint_vector_flag(ui.painter(), rect.center(), flag, ink);
        if response.on_hover_text(tr(flag.label())).clicked() {
            filter.flag = (!active).then_some(flag);
            changed = true;
        }
    }
    ui.add_space(4.0);
    ui.label(
        RichText::new(tr("Filter :"))
            .size(10.5)
            .color(theme::TEXT_MUTED),
    );
    changed
}

fn paint_slide_badges(painter: &egui::Painter, well: Rect, entry: &CatalogEntry) {
    let mut center = well.right_bottom() - Vec2::splat(7.5);
    let ink = theme::TEXT_PRIMARY;
    let stroke = Stroke::new(1.0, ink);
    let bg = Color32::from_black_alpha(185);
    if entry.in_quick_collection {
        painter.circle_filled(center, 5.0, bg);
        painter.circle_filled(center, 2.5, ink);
        center.x -= 13.0;
    }
    if entry.is_edited {
        // CatalogEntry records edits but does not distinguish crops.
        painter.rect_filled(Rect::from_center_size(center, Vec2::splat(12.0)), 1, bg);
        let p = |x, y| center + Vec2::new(x, y);
        painter.add(egui::Shape::line(
            vec![p(-2.5, -4.5), p(-2.5, 2.5), p(4.5, 2.5)],
            stroke,
        ));
        painter.add(egui::Shape::line(
            vec![p(-4.5, -2.5), p(2.5, -2.5), p(2.5, 4.5)],
            stroke,
        ));
        center.x -= 14.0;
        painter.rect_filled(Rect::from_center_size(center, Vec2::splat(12.0)), 1, bg);
        let p = |x, y| center + Vec2::new(x, y);
        painter.line_segment([p(-4.5, -2.0), p(0.0, -2.0)], stroke);
        painter.line_segment([p(-2.0, -4.5), p(-2.0, 0.0)], stroke);
        painter.line_segment([p(-3.0, 4.5), p(3.0, -4.5)], stroke);
        painter.line_segment([p(0.5, 2.5), p(4.5, 2.5)], stroke);
    }
}

fn paint_slide(
    ui: &egui::Ui,
    response: &egui::Response,
    entry: &CatalogEntry,
    index: usize,
    texture: Option<&TextureHandle>,
    active: bool,
    selected: bool,
) {
    let painter = ui.painter();
    let rect = response.rect;
    let mat = if active {
        theme::SLIDE_MAT_ACTIVE
    } else if selected {
        Color32::from_gray(138)
    } else {
        let base = if response.hovered() {
            Color32::from_gray(98)
        } else {
            theme::SLIDE_MAT_IDLE
        };
        if entry.color_label == ColorLabel::None {
            base
        } else {
            let [r, g, b] = entry.color_label.rgb();
            base.lerp_to_gamma(Color32::from_rgb(r, g, b), 0.22)
        }
    };
    painter.rect(
        rect,
        0,
        mat,
        Stroke::new(1.0, theme::BORDER_HAIRLINE),
        StrokeKind::Inside,
    );
    let light = active || selected;
    let ink = if light {
        theme::BORDER_HAIRLINE
    } else {
        theme::TEXT_PRIMARY
    };
    painter.text(
        rect.left_top() + Vec2::new(5.0, 8.0),
        Align2::LEFT_CENTER,
        index.to_string(),
        FontId::proportional(9.5),
        if light { ink } else { Color32::from_gray(180) },
    );
    let well = Rect::from_min_max(
        rect.left_top() + Vec2::new(4.0, 15.0),
        rect.right_bottom() - Vec2::new(4.0, 14.0),
    );
    painter.rect_filled(well, 0, Color32::from_gray(20));
    if let Some(tex) = texture {
        let tint = if entry.flag == PickFlag::Rejected {
            Color32::from_white_alpha(110)
        } else {
            Color32::WHITE
        };
        painter.image(
            tex.id(),
            aspect_fit_rect(well, tex.resolution_vec2()),
            UV_FULL,
            tint,
        );
    } else {
        painter.text(
            well.center(),
            Align2::CENTER_CENTER,
            "...",
            FontId::proportional(11.0),
            theme::TEXT_MUTED,
        );
    }
    paint_slide_badges(painter, well, entry);
    let y = rect.bottom() - 7.0;
    for i in 0..entry.rating.min(5) {
        painter.circle_filled(
            Pos2::new(rect.left() + 6.0 + 4.0 * f32::from(i), y),
            1.1,
            ink,
        );
    }
    if entry.flag != PickFlag::Unflagged {
        let p = |x, dy| Pos2::new(rect.right() - 9.0 + x, y + dy);
        let stroke = Stroke::new(1.25, ink);
        if entry.flag == PickFlag::Picked {
            painter.add(egui::Shape::line(
                vec![p(-3.0, 0.0), p(-1.0, 2.0), p(3.5, -2.5)],
                stroke,
            ));
        } else {
            painter.line_segment([p(-2.5, -2.5), p(2.5, 2.5)], stroke);
            painter.line_segment([p(-2.5, 2.5), p(2.5, -2.5)], stroke);
        }
    }
}

fn filmstrip_readout(
    ui: &mut egui::Ui,
    scope: &str,
    position: usize,
    total: usize,
    selected: usize,
    filename: &str,
) {
    let status = tr_format!(
        "   {0} of {1} photos / {2} selected / ",
        position,
        total,
        selected
    );
    let font = FontId::proportional(10.5);
    let rect = ui.available_rect_before_wrap();
    if rect.width() < 1.0 {
        return;
    }
    let painter = ui.painter_at(rect);
    let counts = painter.layout_no_wrap(status.clone(), font.clone(), theme::TEXT_MUTED);
    let flexible = (rect.width() - counts.size().x).max(0.0);
    let mut x = rect.left();
    let mut draw = |text: &str, color: Color32, width: f32| {
        let mut job =
            egui::text::LayoutJob::simple_singleline(text.to_owned(), font.clone(), color);
        job.wrap = egui::text::TextWrapping::truncate_at_width(width);
        job.wrap.overflow_character = Some('.');
        let galley = painter.layout_job(job);
        let size = galley.size();
        painter.galley(Pos2::new(x, rect.center().y - size.y * 0.5), galley, color);
        x += size.x;
        x
    };
    let end = draw(scope, theme::TEXT_MUTED, flexible * 0.55);
    draw(&status, theme::TEXT_MUTED, counts.size().x);
    draw(
        filename,
        theme::TEXT_PRIMARY,
        (rect.right() - end - counts.size().x).max(0.0),
    );
    ui.allocate_rect(rect, Sense::hover())
        .on_hover_text(format!("{scope}{status}{filename}"));
}

/// Filmstrip sharing the catalog's curation filters and complete multi-selection.
#[allow(clippy::too_many_arguments)]
pub fn render_filmstrip_bar_with_filter(
    ui: &mut egui::Ui,
    entries: &[CatalogEntry],
    selected_path: Option<&Path>,
    thumbs: &mut ThumbnailTextureStore,
    cache: &ThumbnailCache,
    scope_label: &str,
    auto_advance: bool,
    filter: &mut CatalogFilter,
    selected_paths: &HashSet<PathBuf>,
) -> LibraryAction {
    let mut action = LibraryAction::default();
    let ctx = ui.ctx().clone();
    egui::Panel::bottom("rawr_filmstrip")
        .exact_size(120.0)
        .frame(egui::Frame::new().fill(theme::BG_DEEP))
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 0.0;
            let (header, _) =
                ui.allocate_exact_size(Vec2::new(ui.available_width(), 24.0), Sense::hover());
            ui.painter()
                .rect_filled(header, 0, theme::BG_SECTION_HEADER);
            for y in [header.top() + 0.5, header.bottom() - 0.5] {
                ui.painter().hline(
                    header.x_range(),
                    y,
                    Stroke::new(1.0, theme::BORDER_HAIRLINE),
                );
            }
            let inner = header.shrink2(Vec2::new(8.0, 1.0));
            let mut right = ui.new_child(
                egui::UiBuilder::new()
                    .id_salt("strip_filters")
                    .max_rect(inner)
                    .layout(egui::Layout::right_to_left(Align::Center)),
            );
            action.filter_changed = filmstrip_filters(&mut right, filter);
            let mut left = inner;
            left.max.x = (right.min_rect().left() - 10.0).max(inner.left());
            let mut row = ui.new_child(
                egui::UiBuilder::new()
                    .id_salt("strip_controls")
                    .max_rect(left)
                    .layout(egui::Layout::left_to_right(Align::Center)),
            );
            row.shrink_clip_rect(left);
            row.spacing_mut().item_spacing.x = 4.0;
            row.spacing_mut().button_padding = Vec2::new(4.0, 1.0);
            row.spacing_mut().interact_size.y = 16.0;
            for (number, tip) in [
                ("1", tr("Primary display")),
                ("2", tr("Toggle secondary display")),
            ] {
                let (rect, response) =
                    row.allocate_exact_size(Vec2::new(18.0, 16.0), Sense::click());
                row.painter().rect(
                    rect,
                    2,
                    if response.hovered() {
                        theme::BG_SURFACE_HOVER
                    } else {
                        theme::BG_CONTROL
                    },
                    Stroke::new(1.0, theme::BORDER_HAIRLINE),
                    StrokeKind::Inside,
                );
                row.painter().text(
                    rect.center(),
                    Align2::CENTER_CENTER,
                    number,
                    FontId::proportional(10.5),
                    theme::TEXT_PRIMARY,
                );
                if response.on_hover_text(tip).clicked() {
                    if number == "2" {
                        action.toggle_secondary_window = true;
                    } else {
                        ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
                    }
                }
            }

            // Also support the standalone API, whose input is not filtered by the catalog.
            let shown: Vec<_> = entries
                .iter()
                .filter(|e| {
                    e.rating >= filter.min_rating
                        && filter.flag.is_none_or(|f| f == e.flag)
                        && filter.color_label.is_none_or(|c| c == e.color_label)
                        && (!filter.edited_only || e.is_edited)
                })
                .collect();
            let active = selected_path.and_then(|path| shown.iter().position(|e| e.path == path));
            let previous = active.and_then(|i| i.checked_sub(1));
            let next = active.map_or(0, |i| i + 1);
            for (index, label, tip) in [
                (previous, "<", tr("Previous photo")),
                (Some(next), ">", tr("Next photo")),
            ] {
                let target = index.and_then(|i| shown.get(i));
                if row
                    .add_enabled(
                        target.is_some(),
                        egui::Button::new(RichText::new(label).size(12.0)).frame(false),
                    )
                    .on_hover_text(tip)
                    .clicked()
                {
                    action.select_photo = target.map(|e| e.path.clone());
                }
            }
            let advance = egui::Button::new(RichText::new(tr("Auto-Advance")).size(10.5).color(
                if auto_advance {
                    theme::TEXT_ON_SELECTED
                } else {
                    theme::TEXT_MUTED
                },
            ))
            .fill(if auto_advance {
                theme::BG_SELECTED_ROW
            } else {
                theme::BG_CONTROL
            })
            .corner_radius(2);
            if row
                .add(advance)
                .on_hover_text(tr(
                    "Auto-advance to next photo after rating or flagging (or hold Shift)",
                ))
                .clicked()
            {
                action.toggle_auto_advance = true;
            }
            row.add_space(3.0);
            let count = selected_paths.len().max(usize::from(active.is_some()));
            filmstrip_readout(
                &mut row,
                scope_label,
                active.map_or(0, |i| i + 1),
                shown.len(),
                count,
                active.map_or("", |i| shown[i].file_name.as_str()),
            );

            if shown.is_empty() {
                ui.centered_and_justified(|ui| {
                    let msg = if filmstrip_preset(filter) == "All" {
                        tr("Filmstrip empty - open a folder in Library to browse & cull shoots")
                    } else {
                        tr("No matching photos - choose All to clear filters")
                    };
                    ui.label(RichText::new(msg).size(11.5).color(theme::TEXT_MUTED));
                });
                return;
            }

            const CELL: Vec2 = Vec2::new(104.0, 84.0);
            const STRIDE: f32 = CELL.x + 4.0;
            let mut scroll = ScrollArea::horizontal()
                .id_salt("rawr_filmstrip_scroll")
                .auto_shrink([false, false]);
            if (selection_changed(ui, "filmstrip_selection", selected_path)
                || action.filter_changed)
                && let Some(i) = active
            {
                scroll = scroll.horizontal_scroll_offset(
                    (i as f32 * STRIDE + 6.0 + CELL.x * 0.5 - ui.available_width() * 0.5).max(0.0),
                );
            }
            scroll.show_viewport(ui, |ui, viewport| {
                let origin = ui.min_rect().min + Vec2::new(6.0, 4.0);
                ui.set_min_size(Vec2::new(shown.len() as f32 * STRIDE + 8.0, CELL.y + 4.0));
                let first = ((viewport.left() - 6.0) / STRIDE).floor().max(0.0) as usize;
                let end = ((viewport.right() / STRIDE).ceil() as usize).min(shown.len());
                for (i, entry) in shown.iter().enumerate().take(end).skip(first) {
                    let rect =
                        Rect::from_min_size(origin + Vec2::new(i as f32 * STRIDE, 0.0), CELL);
                    let response =
                        ui.interact(rect, ui.scope_id().with(&entry.path), Sense::click());
                    let tex = thumbs.get_or_request(&entry.path, cache, &ctx);
                    paint_slide(
                        ui,
                        &response,
                        entry,
                        i + 1,
                        tex,
                        active == Some(i),
                        selected_paths.contains(&entry.path),
                    );
                    let resp = response.on_hover_text(tr_format!(
                        "{0}\n{1}  |  {2} stars",
                        entry.file_name,
                        tr(entry.flag.label()),
                        entry.rating
                    ));
                    if resp.double_clicked() {
                        action.open_in_develop = Some(entry.path.clone());
                    } else if resp.clicked() {
                        action.select_photo = Some(entry.path.clone());
                    }
                    attach_photo_context_menu(&resp, entry, &mut action);
                }
            });
        });
    action
}

fn attach_photo_context_menu(
    response: &egui::Response,
    entry: &CatalogEntry,
    action: &mut LibraryAction,
) {
    response.context_menu(|ui| {
        if ui.button(tr("Open in Develop")).clicked() {
            action.open_in_develop = Some(entry.path.clone());
            ui.close();
        }
        if ui.button(tr("Set as Compare Candidate")).clicked() {
            action.set_compare_secondary = Some(entry.path.clone());
            ui.close();
        }
        let qc_label = if entry.in_quick_collection {
            tr("Remove from Quick Collection (B)")
        } else {
            tr("Add to Quick Collection (B)")
        };
        if ui.button(qc_label).clicked() {
            action.toggle_quick_collection = Some(entry.path.clone());
            ui.close();
        }
        ui.separator();
        if ui
            .button(RichText::new(tr("Flag: Pick")).color(COLOR_PICKED))
            .clicked()
        {
            action.quick_flag = Some((entry.path.clone(), PickFlag::Picked));
            ui.close();
        }
        if ui
            .button(RichText::new(tr("Flag: Reject")).color(COLOR_REJECTED))
            .clicked()
        {
            action.quick_flag = Some((entry.path.clone(), PickFlag::Rejected));
            ui.close();
        }
        if ui.button(tr("Unflagged")).clicked() {
            action.quick_flag = Some((entry.path.clone(), PickFlag::Unflagged));
            ui.close();
        }
        ui.separator();
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(tr("Rate:"))
                    .size(11.0)
                    .color(theme::TEXT_MUTED),
            );
            for star in 0u8..=5 {
                let label = star.to_string();
                if ui.small_button(label).clicked() {
                    action.quick_rate = Some((entry.path.clone(), star));
                    ui.close();
                }
            }
        });
        ui.separator();
        if ui
            .button(RichText::new(tr("Move to Trash")).color(COLOR_REJECTED))
            .clicked()
        {
            action.trash_photo = Some(entry.path.clone());
            ui.close();
        }
    });
}
