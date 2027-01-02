//! Visual Compare tab for History Branches (Split Wipe, Side-by-Side, A/B Toggle, Loupe).

use super::recipe_diff::AdjustmentChange;
use super::ui::{CompareModeUi, CompareTarget, UiDraft, UiView};
use crate::i18n::tr;
use crate::theme;
use egui::{
    Color32, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, TextureHandle,
    Ui, Vec2, pos2, vec2,
};

pub(super) fn render_compare_tab(ui: &mut Ui, body_h: f32, draft: &mut UiDraft, view: &UiView<'_>) {
    render_compare_controls(ui, draft, view);
    ui.add_space(4.0);

    if let Some(err) = view.preview_error {
        ui.colored_label(ui.visuals().error_fg_color, err);
    }

    let canvas_h = (body_h * 0.56).clamp(180.0, 360.0);
    render_compare_canvas(ui, canvas_h, draft, view);

    if draft.compare_loupe_zoom > 0
        && let Some(left) = view.left_tex
    {
        ui.add_space(4.0);
        render_compare_loupe(
            ui,
            left,
            view.right_tex,
            draft.compare_focus,
            f32::from(draft.compare_loupe_zoom),
        );
    }

    ui.add_space(6.0);
    ui.horizontal(|ui| {
        ui.strong(tr_format!(
            "Differences ({0} vs {1}: {2})",
            view.left_label,
            view.right_label,
            view.compare_diffs.len()
        ));
    });
    let diff_h = (body_h
        - canvas_h
        - if draft.compare_loupe_zoom > 0 {
            225.0
        } else {
            115.0
        })
    .max(76.0);
    egui::ScrollArea::vertical()
        .id_salt("history_branches_compare_diffs")
        .max_height(diff_h)
        .show(ui, |ui| {
            if view.compare_diffs.is_empty() {
                ui.weak(tr("Left (A) and Right (B) have identical Develop recipes."));
            } else {
                render_diff_table(
                    ui,
                    "hb_compare_diff_grid",
                    view.left_label,
                    view.right_label,
                    view.compare_diffs,
                );
            }
        });
}

fn render_compare_controls(ui: &mut Ui, draft: &mut UiDraft, view: &UiView<'_>) {
    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new("A:")
                .strong()
                .color(Color32::from_rgb(96, 165, 250)),
        );
        compare_target_combo(
            ui,
            "hb_compare_left_combo",
            &mut draft.compare_left,
            view.left_label,
            view,
            draft.selected_node_id,
            !draft.copy_selected_keys.is_empty(),
        );
        if ui
            .small_button("↔")
            .on_hover_text(tr("Swap A and B"))
            .clicked()
        {
            std::mem::swap(&mut draft.compare_left, &mut draft.compare_right);
        }
        ui.label(RichText::new("B:").strong().color(theme::ACCENT_COPPER));
        compare_target_combo(
            ui,
            "hb_compare_right_combo",
            &mut draft.compare_right,
            view.right_label,
            view,
            draft.selected_node_id,
            !draft.copy_selected_keys.is_empty(),
        );
        if view.preview_busy {
            ui.spinner();
        }
    });

    ui.horizontal_wrapped(|ui| {
        ui.selectable_value(&mut draft.compare_mode, CompareModeUi::Split, tr("Split"));
        ui.selectable_value(
            &mut draft.compare_mode,
            CompareModeUi::SideBySide,
            tr("Side by Side"),
        );
        ui.selectable_value(
            &mut draft.compare_mode,
            CompareModeUi::Toggle,
            tr("Toggle A/B"),
        );
        ui.separator();
        ui.checkbox(&mut draft.compare_hires, tr("Hi-Res 1280px"));
        ui.separator();
        ui.label(tr("Loupe:"));
        ui.selectable_value(&mut draft.compare_loupe_zoom, 0, tr("Off"));
        ui.selectable_value(&mut draft.compare_loupe_zoom, 2, "200%");
        ui.selectable_value(&mut draft.compare_loupe_zoom, 4, "400%");
        if draft.compare_mode == CompareModeUi::Toggle {
            ui.separator();
            let toggle_text = if draft.compare_toggle_show_right {
                tr("Showing B (click for A)")
            } else {
                tr("Showing A (click for B)")
            };
            if ui.button(toggle_text).clicked() {
                draft.compare_toggle_show_right = !draft.compare_toggle_show_right;
            }
        }
    });
}

pub(super) fn compare_target_combo(
    ui: &mut Ui,
    salt: &str,
    slot: &mut Option<CompareTarget>,
    selected_text: &str,
    view: &UiView<'_>,
    selected_node: Option<u64>,
    offer_copy: bool,
) {
    egui::ComboBox::from_id_salt(salt)
        .width(155.0)
        .selected_text(selected_text)
        .show_ui(ui, |ui| {
            for branch in &view.store.branches {
                let target = CompareTarget::BranchHead(branch.id.clone());
                let active = slot.as_ref() == Some(&target);
                if ui.selectable_label(active, &branch.name).clicked() {
                    *slot = Some(target);
                }
            }
            if let Some(nid) = selected_node
                && let Some(node) = view.store.node(nid)
            {
                ui.separator();
                let target = CompareTarget::Node(nid);
                let label = tr_format!("Step: {0}", node.label);
                if ui
                    .selectable_label(slot.as_ref() == Some(&target), label)
                    .clicked()
                {
                    *slot = Some(target);
                }
            }
            if view.selective_plan.is_some() && salt != "hb_copy_source_combo" {
                let target = CompareTarget::ProposedSelectiveUndo;
                if ui
                    .selectable_label(
                        slot.as_ref() == Some(&target),
                        tr("Proposed Selective Undo"),
                    )
                    .clicked()
                {
                    *slot = Some(target);
                }
            }
            if offer_copy {
                let target = CompareTarget::ProposedCopy;
                if ui
                    .selectable_label(slot.as_ref() == Some(&target), tr("Proposed Copy Result"))
                    .clicked()
                {
                    *slot = Some(target);
                }
            }
        });
}

fn render_compare_canvas(ui: &mut Ui, h: f32, draft: &mut UiDraft, view: &UiView<'_>) {
    let avail_w = ui.available_width().max(200.0);
    let (outer, _) = ui.allocate_exact_size(vec2(avail_w, h), Sense::hover());
    ui.painter()
        .rect_filled(outer, CornerRadius::same(4), theme::BG_CANVAS);
    ui.painter().rect_stroke(
        outer,
        CornerRadius::same(4),
        Stroke::new(1.0, theme::BORDER_HAIRLINE),
        StrokeKind::Inside,
    );

    if !view.has_decoded_photo {
        ui.painter().text(
            outer.center(),
            egui::Align2::CENTER_CENTER,
            tr("Open a decoded photo in Develop to render visual branch previews."),
            FontId::proportional(12.0),
            theme::TEXT_MUTED,
        );
        return;
    }

    let (Some(left), Some(right)) = (view.left_tex, view.right_tex) else {
        let msg = if view.preview_busy {
            tr("Rendering branch previews…")
        } else {
            tr("Select two branches or steps to compare visually.")
        };
        ui.painter().text(
            outer.center(),
            egui::Align2::CENTER_CENTER,
            msg,
            FontId::proportional(12.0),
            theme::TEXT_MUTED,
        );
        return;
    };

    match draft.compare_mode {
        CompareModeUi::Split => paint_split_view(ui, outer, left, right, draft, view),
        CompareModeUi::SideBySide => paint_side_by_side_view(ui, outer, left, right, draft, view),
        CompareModeUi::Toggle => paint_toggle_view(ui, outer, left, right, draft, view),
    }
}

fn fit_rect(bounds: Rect, tex_size: Vec2) -> Rect {
    let scale = (bounds.width() / tex_size.x.max(1.0)).min(bounds.height() / tex_size.y.max(1.0));
    Rect::from_center_size(bounds.center(), tex_size * scale)
}

fn paint_split_view(
    ui: &mut Ui,
    outer: Rect,
    left: &TextureHandle,
    right: &TextureHandle,
    draft: &mut UiDraft,
    view: &UiView<'_>,
) {
    let img_rect = fit_rect(outer.shrink(4.0), left.resolution_vec2());
    let uv = Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0));
    let response = ui.interact(
        img_rect,
        ui.scope_id().with("hb_split_interact"),
        Sense::click_and_drag(),
    );
    if (response.dragged() || response.clicked())
        && let Some(pos) = response.interact_pointer_pos()
    {
        draft.compare_split =
            ((pos.x - img_rect.left()) / img_rect.width().max(1.0)).clamp(0.02, 0.98);
        let focus = (img_rect.clamp(pos) - img_rect.min) / img_rect.size().max(Vec2::splat(1.0));
        draft.compare_focus = [focus.x, focus.y];
    }

    let split_x = img_rect.left() + img_rect.width() * draft.compare_split;
    let painter = ui.painter_at(img_rect);
    painter.image(right.id(), img_rect, uv, Color32::WHITE);
    painter.with_clip_rect(img_rect.with_max_x(split_x)).image(
        left.id(),
        img_rect,
        uv,
        Color32::WHITE,
    );
    painter.vline(
        split_x,
        img_rect.y_range(),
        Stroke::new(1.5, Color32::WHITE),
    );
    painter.circle_filled(pos2(split_x, img_rect.center().y), 6.0, theme::BG_TOPBAR);
    painter.circle_stroke(
        pos2(split_x, img_rect.center().y),
        6.0,
        Stroke::new(1.5, Color32::WHITE),
    );
    paint_corner_tag(
        &painter,
        img_rect.left_top() + vec2(6.0, 6.0),
        &format!("A · {}", view.left_label),
    );
    paint_corner_tag(
        &painter,
        pos2(img_rect.right() - 6.0, img_rect.top() + 6.0),
        &format!("B · {}", view.right_label),
    );
}

fn paint_side_by_side_view(
    ui: &mut Ui,
    outer: Rect,
    left: &TextureHandle,
    right: &TextureHandle,
    draft: &mut UiDraft,
    view: &UiView<'_>,
) {
    let inner = outer.shrink(4.0);
    let half_w = (inner.width() - 6.0) * 0.5;
    let left_box = Rect::from_min_size(inner.min, vec2(half_w, inner.height()));
    let right_box = Rect::from_min_size(
        pos2(inner.left() + half_w + 6.0, inner.top()),
        vec2(half_w, inner.height()),
    );
    let uv = Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0));

    for (idx, (slot_box, tex, prefix, label)) in [
        (left_box, left, "A", view.left_label),
        (right_box, right, "B", view.right_label),
    ]
    .into_iter()
    .enumerate()
    {
        let img_rect = fit_rect(slot_box, tex.resolution_vec2());
        let resp = ui.interact(
            img_rect,
            ui.scope_id().with(("hb_sbs", idx)),
            Sense::click_and_drag(),
        );
        if (resp.clicked() || resp.dragged())
            && let Some(pos) = resp.interact_pointer_pos()
        {
            let focus =
                (img_rect.clamp(pos) - img_rect.min) / img_rect.size().max(Vec2::splat(1.0));
            draft.compare_focus = [focus.x, focus.y];
        }
        let painter = ui.painter_at(img_rect);
        painter.image(tex.id(), img_rect, uv, Color32::WHITE);
        paint_corner_tag(
            &painter,
            img_rect.left_top() + vec2(6.0, 6.0),
            &format!("{prefix} · {label}"),
        );
        if draft.compare_loupe_zoom > 0 {
            let m = img_rect.min + Vec2::from(draft.compare_focus) * img_rect.size();
            painter.circle_stroke(m, 5.0, Stroke::new(1.5, theme::ACCENT_COPPER));
        }
    }
}

fn paint_toggle_view(
    ui: &mut Ui,
    outer: Rect,
    left: &TextureHandle,
    right: &TextureHandle,
    draft: &mut UiDraft,
    view: &UiView<'_>,
) {
    let tex = if draft.compare_toggle_show_right {
        right
    } else {
        left
    };
    let img_rect = fit_rect(outer.shrink(4.0), tex.resolution_vec2());
    let resp = ui.interact(
        img_rect,
        ui.scope_id().with("hb_toggle_interact"),
        Sense::click(),
    );
    if resp.clicked() {
        draft.compare_toggle_show_right = !draft.compare_toggle_show_right;
    }
    let painter = ui.painter_at(img_rect);
    painter.image(
        tex.id(),
        img_rect,
        Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0)),
        Color32::WHITE,
    );
    let tag = if draft.compare_toggle_show_right {
        format!("B · {}", view.right_label)
    } else {
        format!("A · {}", view.left_label)
    };
    paint_corner_tag(&painter, img_rect.left_top() + vec2(6.0, 6.0), &tag);
}

fn paint_corner_tag(painter: &egui::Painter, anchor: Pos2, text: &str) {
    let galley =
        painter.layout_no_wrap(text.to_owned(), FontId::proportional(10.5), Color32::WHITE);
    let size = galley.size() + vec2(10.0, 4.0);
    let x = if anchor.x > painter.clip_rect().center().x {
        (anchor.x - size.x).max(painter.clip_rect().left() + 4.0)
    } else {
        anchor.x
    };
    let rect = Rect::from_min_size(pos2(x, anchor.y), size);
    painter.rect_filled(
        rect,
        CornerRadius::same(3),
        Color32::from_rgba_unmultiplied(16, 18, 22, 200),
    );
    painter.galley(rect.min + vec2(5.0, 2.0), galley, Color32::WHITE);
}

fn render_compare_loupe(
    ui: &mut Ui,
    left: &TextureHandle,
    right: Option<&TextureHandle>,
    uv: [f32; 2],
    zoom: f32,
) {
    let (bounds, _) = ui.allocate_exact_size(vec2(ui.available_width(), 96.0), Sense::hover());
    ui.painter()
        .rect_filled(bounds, CornerRadius::same(3), theme::BG_CANVAS);
    let size = left.resolution_vec2() * zoom / ui.ctx().pixels_per_point();
    let image = Rect::from_min_size(bounds.center() - size * Vec2::from(uv), size);
    let crop = image.intersect(bounds);
    if crop.width() <= 1.0 || crop.height() <= 1.0 {
        return;
    }
    let to_uv = |p: Pos2| ((p - image.min) / size).to_pos2();
    let uv_rect = Rect::from_min_max(to_uv(crop.min), to_uv(crop.max));
    let painter = ui.painter_at(crop);
    if let Some(right) = right {
        let mid_x = bounds.center().x;
        painter.image(right.id(), crop, uv_rect, Color32::WHITE);
        painter.with_clip_rect(crop.with_max_x(mid_x)).image(
            left.id(),
            crop,
            uv_rect,
            Color32::WHITE,
        );
        painter.vline(mid_x, crop.y_range(), Stroke::new(1.0, Color32::WHITE));
    } else {
        painter.image(left.id(), crop, uv_rect, Color32::WHITE);
    }
}

fn render_diff_table(
    ui: &mut Ui,
    salt: &str,
    left_title: &str,
    right_title: &str,
    diffs: &[AdjustmentChange],
) {
    egui::Grid::new(salt)
        .striped(true)
        .num_columns(3)
        .spacing([12.0, 3.0])
        .show(ui, |ui| {
            ui.weak(tr("Adjustment"));
            ui.weak(left_title);
            ui.weak(right_title);
            ui.end_row();
            for item in diffs {
                ui.label(&item.label);
                ui.monospace(&item.from_value);
                ui.monospace(RichText::new(&item.to_value).strong());
                ui.end_row();
            }
        });
}
