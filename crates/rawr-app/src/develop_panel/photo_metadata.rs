//! EXIF summary bar, virtual copy status strip, curation/metadata popups,
//! and inline title/caption/keywords editor.

use super::state::{DevelopPanelOutput, DevelopPanelState, DevelopTab};
use super::toolbar::quiet_button;
use crate::i18n::tr;
use crate::theme;
use crate::widgets;
use egui::{Color32, CornerRadius, Rect, Sense, Stroke, StrokeKind, Ui, Vec2};
use rawr_core::{PhotoMetadata, SidecarDocument};

pub(super) fn render_photo_status(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    sidecar: &mut SidecarDocument,
    out: &mut DevelopPanelOutput,
) {
    let (id, row) = ui.allocate_space(Vec2::new(ui.available_width(), 20.0));
    let copy = sidecar
        .virtual_copies
        .iter()
        .find(|v| sidecar.active_copy_id.as_ref() == Some(&v.id));
    let name = copy.map_or(tr("Original Photo"), |v| v.name.as_str());
    let icon = Rect::from_center_size(row.left_center() + Vec2::new(10.0, 0.0), Vec2::splat(9.0));
    let painter = ui.painter();
    painter.rect_stroke(
        icon,
        1,
        Stroke::new(1.0, theme::TEXT_MUTED),
        StrokeKind::Inside,
    );
    if copy.is_some() {
        painter.rect_filled(icon.shrink(2.0), 0, theme::TEXT_PRIMARY);
    }
    let status = row.with_max_x(row.right() - 154.0);
    painter.with_clip_rect(status).text(
        status.left_center() + Vec2::new(20.0, 0.0),
        egui::Align2::LEFT_CENTER,
        name,
        egui::FontId::proportional(10.5),
        theme::TEXT_MUTED,
    );
    if ui
        .interact(status, id.with("copy"), Sense::click())
        .on_hover_text(tr_format!("{0}\nView virtual copies and snapshots", name))
        .clicked()
    {
        state.active_tab = DevelopTab::History;
    }

    let area = |start, end| {
        row.with_min_x(row.right() - start)
            .with_max_x(row.right() - end)
    };
    if quiet_button(
        ui,
        area(154.0, 122.0),
        id.with("reference"),
        tr("Ref"),
        state.reference_view_active,
    )
    .on_hover_text(tr("Reference View (Shift+R)"))
    .clicked()
    {
        out.toggle_reference_view = true;
    }
    let curation = quiet_button(
        ui,
        area(122.0, 65.0),
        id.with("curation"),
        tr("Curation"),
        false,
    );
    let metadata = quiet_button(
        ui,
        area(65.0, 0.0),
        id.with("metadata"),
        tr("Metadata"),
        false,
    )
    .on_hover_text(tr_format!(
        "Title, caption and {0} keywords",
        sidecar.curation.keywords.len()
    ));
    let popup = |response: &egui::Response| {
        egui::Popup::from_toggle_button_response(response)
            .width(row.width().max(312.0))
            .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
    };
    popup(&curation).show(|ui| {
        out.curation_changed |= widgets::curation_bar(ui, &mut sidecar.curation);
    });
    popup(&metadata).show(|ui| {
        ui.spacing_mut().item_spacing.y = 4.0;
        egui::ScrollArea::vertical()
            .max_height(280.0)
            .show(ui, |ui| {
                render_keywords_metadata_editor(ui, state, sidecar, out);
            });
    });
}

pub(super) fn render_exif_card(ui: &mut Ui, meta: &PhotoMetadata) {
    let (row, response) =
        ui.allocate_exact_size(Vec2::new(ui.available_width(), 18.0), Sense::hover());
    ui.painter().rect_filled(row, 0, theme::BG_PANEL);
    let values = [
        meta.iso.map(|v| format!("ISO {v}")),
        meta.focal_length_mm.map(|v| format!("{v:.0} mm")),
        meta.aperture.map(|v| format!("f / {v:.1}")),
        meta.shutter_speed.as_deref().map(|s| {
            let time = s
                .trim()
                .trim_end_matches("sec")
                .trim_end_matches('s')
                .trim();
            tr_format!("{0} sec", time)
        }),
    ];
    let cell_w = row.width() / 4.0;
    for (index, value) in values.iter().enumerate() {
        let center = row.left_center() + Vec2::new((index as f32 + 0.5) * cell_w, 0.0);
        ui.painter()
            .with_clip_rect(Rect::from_center_size(
                center,
                Vec2::new(cell_w, row.height()),
            ))
            .text(
                center,
                egui::Align2::CENTER_CENTER,
                value.as_deref().unwrap_or("--"),
                egui::FontId::proportional(10.5),
                Color32::from_gray(158),
            );
    }
    response.on_hover_text(
        tr_format!(
            "{0}\n{1} x {2} | {3}-bit | {4}\n{5} {6}\n{7}",
            meta.display_name,
            meta.width,
            meta.height,
            meta.bit_depth,
            meta.cfa_label,
            meta.make,
            meta.model,
            meta.lens.as_deref().unwrap_or("")
        )
        .trim(),
    );
}

fn render_keywords_metadata_editor(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    sidecar: &mut SidecarDocument,
    out: &mut DevelopPanelOutput,
) {
    ui.label(
        egui::RichText::new(tr_format!(
            "Keywords & Metadata ({0})",
            sidecar.curation.keywords.len()
        ))
        .size(11.0)
        .strong(),
    );
    // Title
    ui.label(
        egui::RichText::new(tr("Title"))
            .size(10.0)
            .color(theme::TEXT_MUTED),
    );
    let mut title_buf = sidecar.curation.title.clone().unwrap_or_default();
    let title_resp = ui.add(
        egui::TextEdit::singleline(&mut title_buf)
            .hint_text(tr("Photo title..."))
            .desired_width(ui.available_width()),
    );
    if title_resp.changed() {
        sidecar.curation.title = if title_buf.is_empty() {
            None
        } else {
            Some(title_buf)
        };
        out.curation_changed = true;
    } else if title_resp.lost_focus()
        && sidecar
            .curation
            .title
            .as_deref()
            .is_some_and(|s| s.trim().is_empty())
    {
        sidecar.curation.title = None;
        out.curation_changed = true;
    }

    ui.add_space(4.0);
    // Caption
    ui.label(
        egui::RichText::new(tr("Caption"))
            .size(10.0)
            .color(theme::TEXT_MUTED),
    );
    let mut caption_buf = sidecar.curation.caption.clone().unwrap_or_default();
    let caption_resp = ui.add(
        egui::TextEdit::multiline(&mut caption_buf)
            .hint_text(tr("Caption or notes..."))
            .desired_rows(2)
            .desired_width(ui.available_width()),
    );
    if caption_resp.changed() {
        sidecar.curation.caption = if caption_buf.is_empty() {
            None
        } else {
            Some(caption_buf)
        };
        out.curation_changed = true;
    } else if caption_resp.lost_focus()
        && sidecar
            .curation
            .caption
            .as_deref()
            .is_some_and(|s| s.trim().is_empty())
    {
        sidecar.curation.caption = None;
        out.curation_changed = true;
    }

    ui.add_space(4.0);
    // Keywords pills
    ui.label(
        egui::RichText::new(tr("Keywords"))
            .size(10.0)
            .color(theme::TEXT_MUTED),
    );
    if !sidecar.curation.keywords.is_empty() {
        let mut remove_idx: Option<usize> = None;
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
            for (idx, kw) in sidecar.curation.keywords.iter().enumerate() {
                ui.push_id(("dev_kw_pill", idx), |ui| {
                    let pill = egui::Button::new(
                        egui::RichText::new(format!("{kw} x"))
                            .size(10.5)
                            .color(theme::TEXT_PRIMARY),
                    )
                    .small()
                    .fill(theme::BG_CONTROL)
                    .corner_radius(CornerRadius::same(10));
                    if ui
                        .add(pill)
                        .on_hover_text(tr_format!("Remove keyword \"{0}\"", kw))
                        .clicked()
                    {
                        remove_idx = Some(idx);
                    }
                });
            }
        });
        if let Some(idx) = remove_idx {
            sidecar.curation.keywords.remove(idx);
            out.curation_changed = true;
        }
        ui.add_space(2.0);
    }

    // Add keyword input + '+' button
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        let input_w = (ui.available_width() - 28.0).max(80.0);
        let kw_resp = ui.add(
            egui::TextEdit::singleline(&mut state.new_keyword_input)
                .hint_text(tr("Add keyword..."))
                .desired_width(input_w),
        );
        let enter_pressed =
            kw_resp.lost_focus() && ui.ctx().input(|i| i.key_pressed(egui::Key::Enter));
        let can_add = !state.new_keyword_input.trim().is_empty();
        let add_clicked = ui
            .add_enabled(
                can_add,
                egui::Button::new(egui::RichText::new("+").strong().size(11.5))
                    .min_size(Vec2::new(24.0, 22.0)),
            )
            .on_hover_text(tr("Add keyword"))
            .clicked();

        if enter_pressed || add_clicked {
            if push_unique_keyword(&mut sidecar.curation.keywords, &state.new_keyword_input) {
                out.curation_changed = true;
            }
            state.new_keyword_input.clear();
            if enter_pressed {
                kw_resp.request_focus();
            }
        }
    });
}

pub(super) fn push_unique_keyword(keywords: &mut Vec<String>, raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return false;
    }
    if keywords.iter().any(|k| k.eq_ignore_ascii_case(trimmed)) {
        return false;
    }
    keywords.push(trimmed.to_owned());
    true
}
