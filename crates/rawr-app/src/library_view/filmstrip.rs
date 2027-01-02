//! Bottom filmstrip bar with shared curation filters, slide rendering, and photo context menu.

use super::chrome::pill;
use super::filter_bar::{filmstrip_preset, reset_catalog_filters};
use super::{
    COLOR_PICKED, COLOR_REJECTED, COLOR_STAR_ON, LibraryAction, ThumbnailTextureStore,
    aspect_fit_rect, selection_changed,
};
use crate::i18n::tr;
use crate::theme;
use egui::{
    Align, Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, ScrollArea, Sense, Stroke,
    StrokeKind, TextureHandle, Vec2,
};
use rawr_catalog::{CatalogEntry, CatalogFilter, ThumbnailCache};
use rawr_core::{ColorLabel, PickFlag};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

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
        .width(106.0)
        .truncate()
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
        let (rect, response) = ui.allocate_exact_size(Vec2::new(15.0, 20.0), Sense::click());
        let square = Rect::from_center_size(rect.center(), Vec2::splat(10.0));
        let [r, g, b] = label.rgb();
        let active = filter.color_label == Some(label);
        ui.painter().rect(
            square,
            CornerRadius::same(3),
            Color32::from_rgb(r, g, b),
            Stroke::new(1.0, theme::BG_DEEP),
            StrokeKind::Outside,
        );
        if active || response.hovered() {
            ui.painter().rect_stroke(
                square.expand(1.5),
                CornerRadius::same(4),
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
            theme::TEXT_MUTED
        };
        crate::widgets::paint_five_point_star(
            ui.painter(),
            rect.center(),
            6.0,
            ink,
            filter.min_rating >= star,
        );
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
            ui.painter().rect_filled(rect, 4, theme::ACCENT_COPPER_SOFT);
            theme::ACCENT_COPPER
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

fn paint_slide_badges(painter: &egui::Painter, well: Rect, entry: &CatalogEntry, index: usize) {
    let backdrop = Color32::from_black_alpha(165);
    let number = painter.layout_no_wrap(
        index.to_string(),
        FontId::proportional(10.0),
        Color32::WHITE,
    );
    let badge = Rect::from_min_size(
        well.left_top() + Vec2::splat(2.0),
        Vec2::new((number.size().x + 7.0).max(15.0), 15.0),
    );
    painter.rect_filled(badge, CornerRadius::same(3), backdrop);
    painter.galley(badge.center() - number.size() * 0.5, number, Color32::WHITE);

    if entry.color_label != ColorLabel::None {
        let [r, g, b] = entry.color_label.rgb();
        let center = well.right_top() + Vec2::new(-7.0, 7.0);
        painter.circle_filled(center, 4.0, backdrop);
        painter.circle_filled(center, 3.0, Color32::from_rgb(r, g, b));
    }

    let y = well.bottom() - 9.0;
    let rating = entry.rating.min(5);
    if rating > 0 {
        let width = f32::from(rating) * 5.0 + 5.0;
        painter.rect_filled(
            Rect::from_min_size(
                Pos2::new(well.left() + 2.0, y - 5.0),
                Vec2::new(width, 10.0),
            ),
            5,
            backdrop,
        );
        for i in 0..rating {
            let center = Pos2::new(well.left() + 7.0 + 5.0 * f32::from(i), y);
            painter.circle_filled(center, 1.65, theme::ACCENT_COPPER);
        }
    }

    let mut center = Pos2::new(well.right() - 8.0, y);
    for (present, color) in [
        (entry.in_quick_collection, Color32::WHITE),
        (entry.is_edited, theme::ACCENT_COPPER),
    ] {
        if present {
            painter.circle_filled(center, 4.5, backdrop);
            painter.circle_filled(center, 2.5, color);
            center.x -= 11.0;
        }
    }
    if entry.flag != PickFlag::Unflagged {
        center.x -= 2.0;
        let ink = if entry.flag == PickFlag::Picked {
            Color32::WHITE
        } else {
            COLOR_REJECTED
        };
        painter.rect_filled(
            Rect::from_center_size(center, Vec2::splat(15.0)),
            4,
            backdrop,
        );
        paint_vector_flag(painter, center, entry.flag, ink);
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
    let border = if active {
        painter.rect_filled(
            rect.expand(1.5),
            CornerRadius::same(6),
            Color32::from_rgba_unmultiplied(224, 138, 60, 55),
        );
        Stroke::new(2.0, theme::appearance(ui).accent())
    } else if selected {
        Stroke::new(1.5, theme::ACCENT_COPPER_HOVER.gamma_multiply(0.55))
    } else if response.hovered() {
        Stroke::new(1.0, theme::BORDER_SUBTLE)
    } else {
        Stroke::new(1.0, theme::BORDER_HAIRLINE)
    };
    painter.rect(
        rect,
        CornerRadius::same(5),
        theme::BG_DEEP,
        border,
        StrokeKind::Inside,
    );
    let well = rect.shrink(3.0);
    if let Some(tex) = texture {
        let tint = if entry.flag == PickFlag::Rejected {
            Color32::from_white_alpha(110)
        } else {
            Color32::WHITE
        };
        egui::Image::new(tex)
            .corner_radius(3)
            .tint(tint)
            .paint_at(ui, aspect_fit_rect(well, tex.resolution_vec2()));
    } else {
        painter.text(
            well.center(),
            Align2::CENTER_CENTER,
            "...",
            FontId::proportional(11.0),
            theme::TEXT_MUTED,
        );
    }
    paint_slide_badges(painter, well, entry, index);
}

fn secondary_display(ui: &mut egui::Ui) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::new(34.0, 20.0), Sense::click());
    let tip = format!("{} (F11)", tr("Toggle secondary display"));
    response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, ui.is_enabled(), &tip));
    let bg = if response.hovered() || response.has_focus() {
        theme::BG_SURFACE_HOVER
    } else {
        theme::BG_CONTROL
    };
    let painter = ui.painter();
    painter.rect(
        rect,
        10,
        bg,
        Stroke::new(1.0, theme::BORDER_SUBTLE),
        StrokeKind::Inside,
    );
    let stroke = Stroke::new(1.0, theme::TEXT_PRIMARY);
    for offset in [Vec2::new(3.0, -2.0), Vec2::new(-3.0, 0.0)] {
        let screen = Rect::from_center_size(rect.center() + offset, Vec2::new(12.0, 8.0));
        painter.rect(screen, 1, bg, stroke, StrokeKind::Middle);
    }
    let base = rect.center() + Vec2::new(-3.0, 5.0);
    painter.vline(base.x, base.y - 1.0..=base.y + 1.0, stroke);
    painter.hline(base.x - 3.0..=base.x + 3.0, base.y + 1.0, stroke);
    response
        .on_hover_cursor(egui::CursorIcon::PointingHand)
        .on_hover_text(tip)
}

fn filmstrip_readout(
    ui: &mut egui::Ui,
    scope: &str,
    position: usize,
    total: usize,
    selected: usize,
    filename: &str,
) {
    let position = tr_format!("{0} of {1}", position, total);
    let status = if filename.is_empty() {
        format!("  ·  {position}")
    } else {
        format!("  ·  {position}  ·  ")
    };
    let font = FontId::proportional(11.0);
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
    let end = draw(scope, theme::TEXT_MUTED, flexible * 0.45);
    draw(
        &status,
        theme::TEXT_MUTED,
        counts.size().x.min(rect.width()),
    );
    draw(
        filename,
        theme::TEXT_PRIMARY,
        (rect.right() - end - counts.size().x).max(0.0),
    );
    ui.allocate_rect(rect, Sense::hover())
        .on_hover_text(format!(
            "{scope}{status}{filename}\n{}",
            tr_format!("{0} selected", selected)
        ));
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
    let size_id = egui::Id::unique("strip_size");
    let height = ui.data(|d| d.get_temp::<f32>(size_id)).unwrap_or(84.);
    egui::Panel::bottom("rawr_filmstrip")
        .exact_size(height + 36.)
        .show_separator_line(false)
        .frame(egui::Frame::new().fill(theme::BG_TOPBAR))
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 0.0;
            let (header, _) =
                ui.allocate_exact_size(Vec2::new(ui.available_width(), 28.0), Sense::hover());
            ui.painter().rect_filled(header, 0, theme::BG_TOPBAR);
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
            row.spacing_mut().interact_size.y = 20.0;
            action.toggle_secondary_window = secondary_display(&mut row).clicked();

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
                        egui::Button::new(RichText::new(label).size(13.0))
                            .min_size(Vec2::splat(20.0))
                            .frame(false),
                    )
                    .on_hover_text(tip)
                    .clicked()
                {
                    action.select_photo = target.map(|e| e.path.clone());
                }
            }
            row.spacing_mut().button_padding.x = 8.0;
            let advance = pill(tr("Auto-Advance"), auto_advance).corner_radius(10);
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

            if ui.rect_contains_pointer(ui.max_rect()) {
                let zoom = ui.input(|i| {
                    if i.modifiers.ctrl || i.modifiers.command {
                        i.zoom_delta()
                    } else {
                        1.
                    }
                });
                if zoom != 1. {
                    ui.data_mut(|d| d.insert_temp(size_id, (height * zoom).clamp(60., 176.)));
                    ui.request_repaint();
                }
            }
            let cell = Vec2::new(height * 104. / 84., height);
            let stride = cell.x + 4.;
            let mut scroll = ScrollArea::horizontal()
                .id_salt("rawr_filmstrip_scroll")
                .auto_shrink([false, false]);
            if (selection_changed(ui, "filmstrip_selection", selected_path)
                || action.filter_changed)
                && let Some(i) = active
            {
                scroll = scroll.horizontal_scroll_offset(
                    (i as f32 * stride + 6.0 + cell.x * 0.5 - ui.available_width() * 0.5).max(0.0),
                );
            }
            scroll.show_viewport(ui, |ui, viewport| {
                let origin = ui.min_rect().min + Vec2::new(6.0, 4.0);
                ui.set_min_size(Vec2::new(shown.len() as f32 * stride + 8.0, cell.y + 4.0));
                let first = ((viewport.left() - 6.0) / stride).floor().max(0.0) as usize;
                let end = ((viewport.right() / stride).ceil() as usize).min(shown.len());
                for (i, entry) in shown.iter().enumerate().take(end).skip(first) {
                    let rect =
                        Rect::from_min_size(origin + Vec2::new(i as f32 * stride, 0.0), cell);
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
