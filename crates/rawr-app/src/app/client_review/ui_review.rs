//! Review Feedback tab and interactive annotated photo inspector for Client Review.
//!
//! Strict View -> Action separation: renders read-only session/feedback state + loaded
//! preview texture and emits typed `UiAction` commands without performing I/O or catalog edits.

use super::store::{
    FileAssociationStatus, ReviewSession, ReviewedPhotoRecord, SessionPhotoBinding,
};
use super::ui::{ReviewFilter, UiAction, UiDraft, UiView};
use crate::i18n::tr;
use crate::theme;
use egui::{Align2, Color32, FontId, Pos2, Rect, RichText, Sense, Stroke, Ui, Vec2, pos2, vec2};
use rawr_export::web_gallery::{
    AnnotationCategory, AnnotationKind, RegionAnnotation, ReviewDecision,
};

pub(super) fn render_review_tab(
    ui: &mut Ui,
    body_h: f32,
    draft: &mut UiDraft,
    view: &UiView<'_>,
    action: &mut UiAction,
) {
    let Some(session) = view.active_session else {
        render_empty_review_state(ui, view, action);
        return;
    };

    render_review_header(ui, session, view, action);
    ui.add_space(6.0);
    render_filter_strip(ui, session, draft);
    ui.add_space(6.0);

    let filtered: Vec<&SessionPhotoBinding> = session
        .photos
        .iter()
        .filter(|b| binding_matches_filter(session, b, draft.review_filter))
        .collect();

    if filtered.is_empty() {
        ui.weak(tr("No photographs match the selected review filter."));
        return;
    }

    let selected_binding = draft
        .selected_photo_id
        .as_deref()
        .and_then(|id| filtered.iter().copied().find(|b| b.photo_id == id))
        .unwrap_or(filtered[0]);
    if draft.selected_photo_id.as_deref() != Some(selected_binding.photo_id.as_str()) {
        *action = UiAction::SelectReviewPhoto(selected_binding.photo_id.clone());
    }

    let content_h = (body_h - 150.0).max(200.0);
    ui.horizontal_top(|ui| {
        let list_w = (ui.available_width() * 0.28).clamp(175.0, 240.0);
        ui.vertical(|ui| {
            ui.set_width(list_w);
            render_photo_list(ui, content_h, session, &filtered, selected_binding, action);
        });
        ui.separator();
        ui.vertical(|ui| {
            let right_w = (ui.available_width() - 8.0).max(260.0);
            ui.set_width(right_w);
            render_photo_inspector(
                ui,
                content_h,
                session,
                selected_binding,
                draft,
                view,
                action,
            );
        });
    });
}

fn render_empty_review_state(ui: &mut Ui, view: &UiView<'_>, action: &mut UiAction) {
    ui.strong(tr("No Client Review Session Selected"));
    ui.add_space(4.0);
    ui.label(tr(
        "Export an offline Client Review gallery from the Export tab, send the folder to your client, then import their downloaded feedback JSON here.",
    ));
    ui.add_space(8.0);
    ui.horizontal_wrapped(|ui| {
        if ui.button(tr("Create New Review Gallery")).clicked() {
            *action = UiAction::StartNewGallery;
        }
        if ui
            .add_enabled(
                !view.sessions.is_empty() && !view.importing_feedback,
                egui::Button::new(tr("Import Feedback JSON...")),
            )
            .clicked()
        {
            *action = UiAction::PickImportFeedback;
        }
    });
}

fn render_review_header(
    ui: &mut Ui,
    session: &ReviewSession,
    view: &UiView<'_>,
    action: &mut UiAction,
) {
    let counts = session.summary_counts();
    ui.horizontal_wrapped(|ui| {
        ui.strong(&session.gallery_title);
        ui.weak(tr_format!("Round {0}", session.round));
        if !session.client_name.is_empty() {
            ui.weak(tr_format!("Client: {0}", session.client_name));
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if view.importing_feedback {
                if ui.small_button(tr("Cancel Import")).clicked() {
                    *action = UiAction::CancelImport;
                }
                ui.spinner();
            } else if ui
                .button(RichText::new(tr("Import Feedback JSON...")).strong())
                .clicked()
            {
                *action = UiAction::PickImportFeedback;
            }
            if ui.small_button(tr("Open Gallery")).clicked() {
                *action = UiAction::OpenSessionGalleryInBrowser(session.session_id.clone());
            }
        });
    });

    ui.horizontal_wrapped(|ui| {
        stat_chip(
            ui,
            tr_format!("{0} photos", counts.total),
            theme::TEXT_MUTED,
        );
        stat_chip(
            ui,
            tr_format!("{0} approved", counts.approved),
            Color32::from_rgb(74, 222, 128),
        );
        stat_chip(
            ui,
            tr_format!("{0} favorites", counts.favorites),
            Color32::from_rgb(251, 113, 133),
        );
        stat_chip(
            ui,
            tr_format!("{0} revisions", counts.revision_requested),
            Color32::from_rgb(251, 191, 36),
        );
        stat_chip(
            ui,
            tr_format!("{0} pending", counts.pending),
            theme::TEXT_MUTED,
        );
        stat_chip(
            ui,
            tr_format!(
                "{0} notes ({1} open)",
                counts.total_annotations,
                counts.unresolved_annotations
            ),
            theme::ACCENT_COPPER_TEXT,
        );
    });

    if let Some(fb) = &session.feedback {
        ui.add_space(4.0);
        egui::Frame::new()
            .fill(theme::BG_SURFACE)
            .corner_radius(4.0)
            .inner_margin(6.0)
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    let reviewer = if fb.reviewer_name.trim().is_empty() {
                        tr("Client").to_owned()
                    } else {
                        fb.reviewer_name.clone()
                    };
                    let ts_secs = if fb.submitted_unix_secs > 0 {
                        fb.submitted_unix_secs
                    } else {
                        fb.imported_unix_secs
                    };
                    let date_label = format_utc_date(ts_secs);
                    ui.small(tr_format!(
                        "Feedback from {0} (Round {1}, {2}, file: {3})",
                        reviewer,
                        fb.feedback_round,
                        date_label,
                        fb.source_file_name
                    ));
                    if fb.feedback_round != session.round {
                        ui.colored_label(
                            Color32::from_rgb(251, 191, 36),
                            tr_format!(
                                "Round mismatch (session is Round {0})",
                                session.round
                            ),
                        );
                    }
                });
                let verify_summary = tr_format!(
                    "Verified: {0} on disk, {1} via session digest",
                    fb.verified_on_disk_count,
                    fb.offline_manifest_count
                );
                ui.small(RichText::new(verify_summary).color(theme::TEXT_MUTED));
                if counts.issue_count > 0 {
                    ui.colored_label(
                        Color32::from_rgb(250, 204, 21),
                        tr_format!(
                            "Verification warnings: {0} mismatched, {1} modified on disk, {2} unknown photo ID(s) rejected.",
                            fb.rejected_mismatch_count,
                            fb.modified_on_disk_count,
                            fb.unmatched_photo_ids.len()
                        ),
                    );
                }
                if !fb.general_notes.is_empty() {
                    ui.label(
                        RichText::new(tr_format!("Client note: {0}", fb.general_notes))
                            .size(11.5)
                            .color(theme::TEXT_PRIMARY),
                    );
                }
            });
    } else {
        ui.weak(tr(
            "Awaiting client feedback. Share the exported gallery folder and import the returned JSON file.",
        ));
    }
}

fn render_filter_strip(ui: &mut Ui, session: &ReviewSession, draft: &mut UiDraft) {
    let counts = session.summary_counts();
    ui.horizontal_wrapped(|ui| {
        ui.selectable_value(
            &mut draft.review_filter,
            ReviewFilter::All,
            tr_format!("All ({0})", counts.total),
        );
        ui.selectable_value(
            &mut draft.review_filter,
            ReviewFilter::Approved,
            tr_format!("Approved ({0})", counts.approved),
        );
        ui.selectable_value(
            &mut draft.review_filter,
            ReviewFilter::Favorites,
            tr_format!("Favorites ({0})", counts.favorites),
        );
        ui.selectable_value(
            &mut draft.review_filter,
            ReviewFilter::RevisionRequested,
            tr_format!("Revisions ({0})", counts.revision_requested),
        );
        ui.selectable_value(
            &mut draft.review_filter,
            ReviewFilter::Annotated,
            tr("Annotated"),
        );
        ui.selectable_value(
            &mut draft.review_filter,
            ReviewFilter::UnresolvedNotes,
            tr_format!("Open Notes ({0})", counts.unresolved_annotations),
        );
    });
}

fn render_photo_list(
    ui: &mut Ui,
    height: f32,
    session: &ReviewSession,
    filtered: &[&SessionPhotoBinding],
    selected: &SessionPhotoBinding,
    action: &mut UiAction,
) {
    egui::ScrollArea::vertical()
        .id_salt(("client_review_photo_list", &session.session_id))
        .max_height(height)
        .show(ui, |ui| {
            for binding in filtered {
                let is_sel = binding.photo_id == selected.photo_id;
                let rec = session.reviewed_for(&binding.photo_id);
                let fill = if is_sel {
                    ui.visuals().selection.bg_fill
                } else {
                    theme::BG_SURFACE
                };
                let frame = egui::Frame::new()
                    .inner_margin(6.0)
                    .corner_radius(4.0)
                    .fill(fill);
                let resp = frame
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.label(RichText::new(&binding.file_name).strong().size(12.0));
                        ui.horizontal_wrapped(|ui| {
                            if let Some(r) = rec {
                                decision_badge(ui, r.decision, r.association);
                                if r.favorite && r.association.is_verified() {
                                    ui.small(
                                        RichText::new(tr("Fav"))
                                            .color(Color32::from_rgb(251, 113, 133)),
                                    );
                                }
                                if !r.annotations.is_empty() {
                                    let open = r.unresolved_annotation_count();
                                    ui.small(
                                        RichText::new(tr_format!(
                                            "{0} note(s), {1} open",
                                            r.annotations.len(),
                                            open
                                        ))
                                        .color(theme::TEXT_MUTED),
                                    );
                                }
                            } else {
                                ui.small(RichText::new(tr("Pending")).color(theme::TEXT_MUTED));
                            }
                        });
                    })
                    .response
                    .interact(Sense::click());
                if resp.clicked() && !is_sel {
                    *action = UiAction::SelectReviewPhoto(binding.photo_id.clone());
                }
                ui.add_space(4.0);
            }
        });
}

fn render_photo_inspector(
    ui: &mut Ui,
    height: f32,
    session: &ReviewSession,
    binding: &SessionPhotoBinding,
    draft: &mut UiDraft,
    view: &UiView<'_>,
    action: &mut UiAction,
) {
    let rec = session.reviewed_for(&binding.photo_id);
    egui::ScrollArea::vertical()
        .id_salt(("client_review_inspector", &binding.photo_id))
        .max_height(height)
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.strong(&binding.file_name);
                ui.weak(format!(
                    "#{} · {}x{} · {}",
                    binding.index + 1,
                    binding.width,
                    binding.height,
                    binding.photo_id
                ));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button(tr("Open in Develop")).clicked() {
                        *action = UiAction::OpenPhotoInDevelop(binding.source_path.clone());
                    }
                    ui.checkbox(&mut draft.show_annotation_overlays, tr("Show pins"));
                });
            });

            if let Some(r) = rec {
                ui.horizontal_wrapped(|ui| {
                    decision_badge(ui, r.decision, r.association);
                    if r.favorite && r.association.is_verified() {
                        stat_chip(
                            ui,
                            tr("Client Favorite").to_owned(),
                            Color32::from_rgb(251, 113, 133),
                        );
                    }
                    let assoc_color = if r.association.is_verified() {
                        Color32::from_rgb(134, 239, 172)
                    } else {
                        Color32::from_rgb(248, 113, 113)
                    };
                    stat_chip(ui, tr(r.association.label()).to_owned(), assoc_color);
                });
                if let Some(note) = &r.association_note {
                    ui.colored_label(Color32::from_rgb(250, 204, 21), note);
                }
            }

            ui.add_space(4.0);
            let canvas_w = ui.available_width().max(220.0);
            let canvas_h = (height * 0.48).clamp(160.0, 310.0);
            render_annotated_canvas(ui, vec2(canvas_w, canvas_h), view, rec, draft);

            ui.add_space(6.0);
            if let Some(r) = rec {
                if !r.comment.is_empty() {
                    egui::Frame::new()
                        .fill(theme::BG_SURFACE)
                        .corner_radius(4.0)
                        .inner_margin(6.0)
                        .show(ui, |ui| {
                            ui.strong(tr("Client Comment / Revision Request"));
                            ui.label(&r.comment);
                        });
                    ui.add_space(4.0);
                }

                render_annotations_list(ui, &binding.photo_id, r, draft, action);

                ui.add_space(6.0);
                ui.strong(tr("Photographer Resolution Note"));
                ui.add(
                    egui::TextEdit::multiline(&mut draft.photographer_note_draft)
                        .desired_rows(2)
                        .desired_width(ui.available_width())
                        .hint_text(tr("Track edits completed or reply notes for this photo...")),
                );
                let note_dirty = draft.photographer_note_draft.trim() != r.photographer_note;
                if ui
                    .add_enabled(note_dirty, egui::Button::new(tr("Save Note")))
                    .clicked()
                {
                    *action = UiAction::SavePhotographerNote {
                        photo_id: binding.photo_id.clone(),
                        note: draft.photographer_note_draft.clone(),
                    };
                }
            } else {
                ui.weak(tr("No client feedback imported for this photo yet."));
            }
        });
}

fn render_annotated_canvas(
    ui: &mut Ui,
    size: Vec2,
    view: &UiView<'_>,
    rec: Option<&ReviewedPhotoRecord>,
    draft: &mut UiDraft,
) {
    let (outer, _) = ui.allocate_exact_size(size, Sense::hover());
    ui.painter().rect_filled(outer, 4.0, theme::BG_CANVAS);

    let Some(tex) = view.preview_texture else {
        let msg = if view.preview_loading {
            tr("Loading preview...")
        } else if let Some(err) = view.preview_error {
            err
        } else {
            tr("Preview unavailable")
        };
        ui.painter().text(
            outer.center(),
            Align2::CENTER_CENTER,
            msg,
            FontId::proportional(12.5),
            theme::TEXT_MUTED,
        );
        return;
    };

    let tex_size = tex.resolution_vec2();
    let bounds = fit_aspect_rect(outer, tex_size.x.max(1.0), tex_size.y.max(1.0));
    ui.painter().image(
        tex.id(),
        bounds,
        Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0)),
        Color32::WHITE,
    );

    let Some(rec) = rec else {
        return;
    };
    if !draft.show_annotation_overlays || rec.annotations.is_empty() {
        return;
    }

    let response = ui.interact(
        bounds,
        ui.scope_id().with("client_review_ann_canvas"),
        Sense::click(),
    );
    if response.clicked()
        && let Some(pointer) = response.interact_pointer_pos()
        && let Some(hit_id) = hit_test_annotation(bounds, &rec.annotations, pointer)
    {
        draft.selected_annotation_id = Some(hit_id);
    }

    let painter = ui.painter_at(outer);
    for (idx, ann) in rec.annotations.iter().enumerate() {
        let resolved = rec.resolved_annotations.contains(&ann.id);
        let selected = draft.selected_annotation_id.as_deref() == Some(ann.id.as_str());
        paint_annotation(&painter, bounds, ann, idx + 1, resolved, selected);
    }
}

fn paint_annotation(
    painter: &egui::Painter,
    bounds: Rect,
    ann: &RegionAnnotation,
    number: usize,
    resolved: bool,
    selected: bool,
) {
    let base_color = if resolved {
        Color32::from_rgb(74, 222, 128)
    } else {
        category_color(ann.category)
    };
    let stroke_color = if selected { Color32::WHITE } else { base_color };
    let stroke_w = if selected { 2.5 } else { 1.75 };

    match ann.kind {
        AnnotationKind::Pin => {
            let center = pos2(
                bounds.left() + bounds.width() * ann.x.clamp(0.0, 1.0),
                bounds.top() + bounds.height() * ann.y.clamp(0.0, 1.0),
            );
            let radius = if selected { 11.5 } else { 9.5 };
            painter.circle_filled(center, radius, base_color);
            painter.circle_stroke(center, radius, Stroke::new(stroke_w, stroke_color));
            painter.text(
                center,
                Align2::CENTER_CENTER,
                number.to_string(),
                FontId::proportional(11.0),
                Color32::from_rgb(16, 18, 22),
            );
        }
        AnnotationKind::Rect => {
            let min = pos2(
                bounds.left() + bounds.width() * ann.x.clamp(0.0, 1.0),
                bounds.top() + bounds.height() * ann.y.clamp(0.0, 1.0),
            );
            let max = pos2(
                bounds.left() + bounds.width() * (ann.x + ann.w).clamp(0.0, 1.0),
                bounds.top() + bounds.height() * (ann.y + ann.h).clamp(0.0, 1.0),
            );
            let rect = Rect::from_min_max(min, max);
            painter.rect_filled(rect, 2.0, base_color.gamma_multiply(0.18));
            painter.rect_stroke(
                rect,
                2.0,
                Stroke::new(stroke_w, stroke_color),
                egui::StrokeKind::Outside,
            );
            let tag_center = pos2(
                rect.left() + 9.0,
                (rect.top() - 8.0).max(bounds.top() + 9.0),
            );
            painter.circle_filled(tag_center, 9.0, base_color);
            painter.circle_stroke(tag_center, 9.0, Stroke::new(1.5, stroke_color));
            painter.text(
                tag_center,
                Align2::CENTER_CENTER,
                number.to_string(),
                FontId::proportional(10.5),
                Color32::from_rgb(16, 18, 22),
            );
        }
    }
}

fn hit_test_annotation(
    bounds: Rect,
    annotations: &[RegionAnnotation],
    pos: Pos2,
) -> Option<String> {
    for ann in annotations.iter().rev() {
        match ann.kind {
            AnnotationKind::Pin => {
                let center = pos2(
                    bounds.left() + bounds.width() * ann.x,
                    bounds.top() + bounds.height() * ann.y,
                );
                if center.distance(pos) <= 14.0 {
                    return Some(ann.id.clone());
                }
            }
            AnnotationKind::Rect => {
                let min = pos2(
                    bounds.left() + bounds.width() * ann.x,
                    bounds.top() + bounds.height() * ann.y,
                );
                let max = pos2(
                    bounds.left() + bounds.width() * (ann.x + ann.w),
                    bounds.top() + bounds.height() * (ann.y + ann.h),
                );
                if Rect::from_min_max(min, max).expand(4.0).contains(pos) {
                    return Some(ann.id.clone());
                }
            }
        }
    }
    None
}

fn render_annotations_list(
    ui: &mut Ui,
    photo_id: &str,
    rec: &ReviewedPhotoRecord,
    draft: &mut UiDraft,
    action: &mut UiAction,
) {
    ui.strong(tr_format!(
        "Region Annotations ({0})",
        rec.annotations.len()
    ));
    if rec.annotations.is_empty() {
        ui.weak(tr("No region pins or boxes on this photograph."));
        return;
    }

    for (idx, ann) in rec.annotations.iter().enumerate() {
        let resolved = rec.resolved_annotations.contains(&ann.id);
        let selected = draft.selected_annotation_id.as_deref() == Some(ann.id.as_str());
        let fill = if selected {
            ui.visuals().selection.bg_fill
        } else {
            theme::BG_SURFACE
        };
        let frame = egui::Frame::new()
            .fill(fill)
            .corner_radius(4.0)
            .inner_margin(6.0);
        let resp = frame
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal_wrapped(|ui| {
                    let kind_label = match ann.kind {
                        AnnotationKind::Pin => tr("Pin"),
                        AnnotationKind::Rect => tr("Region"),
                    };
                    ui.label(
                        RichText::new(format!(
                            "#{} {} ({})",
                            idx + 1,
                            tr(ann.category.label()),
                            kind_label
                        ))
                        .strong()
                        .color(if resolved {
                            Color32::from_rgb(74, 222, 128)
                        } else {
                            category_color(ann.category)
                        }),
                    );
                    ui.weak(format!("{:.0}%, {:.0}%", ann.x * 100.0, ann.y * 100.0));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let mut is_resolved = resolved;
                        if ui.checkbox(&mut is_resolved, tr("Resolved")).changed() {
                            *action = UiAction::ToggleAnnotationResolved {
                                photo_id: photo_id.to_owned(),
                                annotation_id: ann.id.clone(),
                            };
                        }
                    });
                });
                if !ann.comment.is_empty() {
                    ui.label(&ann.comment);
                } else {
                    ui.weak(tr("(No note text)"));
                }
            })
            .response
            .interact(Sense::click());
        if resp.clicked() {
            draft.selected_annotation_id = Some(ann.id.clone());
        }
        ui.add_space(3.0);
    }
}

fn binding_matches_filter(
    session: &ReviewSession,
    binding: &SessionPhotoBinding,
    filter: ReviewFilter,
) -> bool {
    let rec = session.reviewed_for(&binding.photo_id);
    match filter {
        ReviewFilter::All => true,
        ReviewFilter::Approved => rec
            .is_some_and(|r| r.association.is_verified() && r.decision == ReviewDecision::Approved),
        ReviewFilter::Favorites => rec.is_some_and(|r| r.association.is_verified() && r.favorite),
        ReviewFilter::RevisionRequested => rec.is_some_and(|r| {
            r.association.is_verified() && r.decision == ReviewDecision::RevisionRequested
        }),
        ReviewFilter::Annotated => {
            rec.is_some_and(|r| !r.annotations.is_empty() || !r.comment.trim().is_empty())
        }
        ReviewFilter::UnresolvedNotes => rec.is_some_and(|r| r.unresolved_annotation_count() > 0),
    }
}

fn decision_badge(ui: &mut Ui, decision: ReviewDecision, assoc: FileAssociationStatus) {
    if !assoc.is_verified() {
        stat_chip(
            ui,
            tr("Unverified").to_owned(),
            Color32::from_rgb(248, 113, 113),
        );
        return;
    }
    let color = match decision {
        ReviewDecision::Approved => Color32::from_rgb(74, 222, 128),
        ReviewDecision::RevisionRequested => Color32::from_rgb(251, 191, 36),
        ReviewDecision::Pending => theme::TEXT_MUTED,
    };
    stat_chip(ui, tr(decision.label()).to_owned(), color);
}

fn stat_chip(ui: &mut Ui, text: String, color: Color32) {
    egui::Frame::new()
        .fill(theme::BG_CARD_ELEVATED)
        .corner_radius(3.0)
        .inner_margin(egui::Margin::symmetric(6, 2))
        .show(ui, |ui| {
            ui.label(RichText::new(text).size(11.0).color(color));
        });
}

fn category_color(category: AnnotationCategory) -> Color32 {
    match category {
        AnnotationCategory::Retouch => Color32::from_rgb(245, 158, 11),
        AnnotationCategory::ColorTone => Color32::from_rgb(56, 189, 248),
        AnnotationCategory::CropFraming => Color32::from_rgb(167, 139, 250),
        AnnotationCategory::General => theme::ACCENT_COPPER,
    }
}

fn fit_aspect_rect(outer: Rect, aspect_w: f32, aspect_h: f32) -> Rect {
    let scale = (outer.width() / aspect_w.max(1.0))
        .min(outer.height() / aspect_h.max(1.0))
        .max(0.0);
    let size = vec2(aspect_w * scale, aspect_h * scale);
    Rect::from_center_size(outer.center(), size)
}

fn format_utc_date(unix_secs: u64) -> String {
    if unix_secs == 0 {
        return tr("Unknown date").to_owned();
    }
    // Howard Hinnant's civil-from-days algorithm for UTC YYYY-MM-DD formatting.
    let days = (unix_secs / 86_400) as i64;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    format!("{year:04}-{m:02}-{d:02}")
}
