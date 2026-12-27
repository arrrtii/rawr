use super::{COLOR_AMBER, COLOR_LIVE_GREEN, ModulesAction, UV_FULL};
use crate::i18n::tr;
use crate::library_view::ThumbnailTextureStore;
use crate::theme;
use egui::{
    Align, Align2, Color32, CornerRadius, FontId, Key, Layout, Margin, Rect, RichText, ScrollArea,
    Sense, Stroke, StrokeKind, Ui, pos2, vec2,
};
use rawr_ai::FaceModelId;
use rawr_catalog::{CatalogEntry, PersonRecord, ThumbnailCache};
use std::path::PathBuf;

/// Preview of an unnamed face cluster discovered during local face scanning.
#[derive(Debug, Clone)]
pub struct FaceClusterPreview {
    /// `(photo_path, box_uv)` pairs where `box_uv` is `[u0, v0, u1, v1]` in `0.0..=1.0`.
    pub photos: Vec<(PathBuf, [f32; 4])>,
    pub name_input: String,
}

/// Interactive UI state for the People module.
#[derive(Debug)]
pub struct PeopleViewState {
    pub clusters: Vec<FaceClusterPreview>,
    pub scanning: bool,
    pub renaming_person: Option<(i64, String)>,
    pub face_engine_label: String,
    pub yunet_installed: bool,
    pub sface_installed: bool,
    pub face_download_status: Option<String>,
}

impl Default for PeopleViewState {
    fn default() -> Self {
        Self {
            clusters: Vec::new(),
            scanning: false,
            renaming_person: None,
            face_engine_label: "Built-in Heuristic".to_owned(),
            yunet_installed: false,
            sface_installed: false,
            face_download_status: None,
        }
    }
}

/// Renders the People module: top action bar, named people grid, and discovered face clusters.
pub fn render_people_view(
    ui: &mut Ui,
    state: &mut PeopleViewState,
    people: &[PersonRecord],
    entries: &[CatalogEntry],
    thumbs: &mut ThumbnailTextureStore,
    cache: &ThumbnailCache,
) -> ModulesAction {
    let mut action = ModulesAction::default();
    let ctx = ui.ctx().clone();

    egui::Panel::top("rawr_people_header")
        .frame(
            egui::Frame::new()
                .fill(theme::BG_PANEL)
                .inner_margin(Margin::symmetric(14, 10))
                .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE)),
        )
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(tr("PEOPLE"))
                        .strong()
                        .size(12.5)
                        .color(Color32::WHITE),
                );
                ui.separator();

                let scan_label = if state.scanning {
                    tr("Scanning Faces...")
                } else {
                    tr("Scan Faces in Folder")
                };
                let scan_btn = egui::Button::new(
                    RichText::new(scan_label)
                        .size(12.0)
                        .strong()
                        .color(Color32::WHITE),
                )
                .fill(theme::ACCENT_INDIGO)
                .stroke(Stroke::new(1.0, theme::ACCENT_INDIGO_HOVER));
                if ui.add_enabled(!state.scanning, scan_btn).clicked() {
                    action.scan_faces = true;
                }

                ui.add_space(8.0);
                let people_label = if people.len() == 1 {
                    tr("1 named person").to_owned()
                } else {
                    tr_format!("{0} named people", people.len())
                };
                ui.label(
                    RichText::new(people_label)
                        .size(11.5)
                        .color(theme::TEXT_MUTED),
                );

                if !state.clusters.is_empty() {
                    ui.label(RichText::new("|").size(11.5).color(theme::BORDER_HAIRLINE));
                    let c_label = if state.clusters.len() == 1 {
                        tr("1 unnamed cluster").to_owned()
                    } else {
                        tr_format!("{0} unnamed clusters", state.clusters.len())
                    };
                    ui.label(
                        RichText::new(c_label)
                            .size(11.5)
                            .color(theme::ACCENT_INDIGO_HOVER),
                    );
                }

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(
                        RichText::new(tr_format!("{0} photos in folder", entries.len()))
                            .size(11.0)
                            .color(theme::TEXT_MUTED),
                    );
                });
            });

            ui.add_space(6.0);
            ui.separator();
            ui.add_space(5.0);

            // ── Compact Face Recognition Engine Bar ──────────────────────────
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                ui.label(
                    RichText::new(tr("FACE ENGINE"))
                        .size(10.0)
                        .strong()
                        .color(theme::TEXT_MUTED),
                );

                let both_ready = state.yunet_installed && state.sface_installed;
                let partial_ready = state.yunet_installed || state.sface_installed;
                let pill_text = if both_ready {
                    tr("ONNX YuNet + SFace Ready")
                } else if state.face_engine_label.trim().is_empty() {
                    tr("Built-in Heuristic")
                } else {
                    tr(&state.face_engine_label)
                };
                let (pill_fg, pill_bg, pill_stroke) = if both_ready {
                    (
                        COLOR_LIVE_GREEN,
                        COLOR_LIVE_GREEN.gamma_multiply(0.16),
                        COLOR_LIVE_GREEN.gamma_multiply(0.75),
                    )
                } else if partial_ready {
                    (
                        COLOR_AMBER,
                        COLOR_AMBER.gamma_multiply(0.16),
                        COLOR_AMBER.gamma_multiply(0.75),
                    )
                } else {
                    (
                        theme::TEXT_PRIMARY,
                        theme::BG_SURFACE,
                        theme::BORDER_HAIRLINE,
                    )
                };

                egui::Frame::new()
                    .fill(pill_bg)
                    .corner_radius(CornerRadius::same(10))
                    .stroke(Stroke::new(1.0, pill_stroke))
                    .inner_margin(Margin::symmetric(8, 2))
                    .show(ui, |ui| {
                        ui.label(RichText::new(pill_text).size(10.5).strong().color(pill_fg));
                    });

                let busy = state.face_download_status.is_some();

                // YuNet Detector control
                if state.yunet_installed {
                    ui.label(
                        RichText::new(tr("YuNet [OK]"))
                            .size(10.5)
                            .color(COLOR_LIVE_GREEN),
                    )
                    .on_hover_ui(|ui| {
                        let spec = rawr_ai::ModelManager::face_spec(FaceModelId::YuNetDetector);
                        ui.label(tr(&spec.description));
                    });
                    if ui
                        .add_enabled(
                            !busy,
                            egui::Button::new(
                                RichText::new(tr("Remove"))
                                    .size(10.0)
                                    .color(theme::TEXT_MUTED),
                            )
                            .small(),
                        )
                        .on_hover_text(tr("Delete installed YuNet face detector ONNX model"))
                        .clicked()
                    {
                        action.delete_face_model = Some(FaceModelId::YuNetDetector);
                    }
                } else if ui
                    .add_enabled(
                        !busy,
                        egui::Button::new(
                            RichText::new(tr("Download YuNet (~1 MB)"))
                                .size(10.5)
                                .color(Color32::WHITE),
                        )
                        .fill(theme::BG_CONTROL)
                        .stroke(Stroke::new(1.0, theme::ACCENT_INDIGO))
                        .small(),
                    )
                    .on_hover_text(tr(
                        "Download OpenCV Zoo YuNet ONNX neural face detector (~1 MB, MIT)",
                    ))
                    .clicked()
                {
                    action.download_face_model = Some(FaceModelId::YuNetDetector);
                }

                // SFace Recognizer control
                if state.sface_installed {
                    ui.label(
                        RichText::new(tr("SFace [OK]"))
                            .size(10.5)
                            .color(COLOR_LIVE_GREEN),
                    )
                    .on_hover_ui(|ui| {
                        let spec = rawr_ai::ModelManager::face_spec(FaceModelId::SFaceRecognizer);
                        ui.label(tr(&spec.description));
                    });
                    if ui
                        .add_enabled(
                            !busy,
                            egui::Button::new(
                                RichText::new(tr("Remove"))
                                    .size(10.0)
                                    .color(theme::TEXT_MUTED),
                            )
                            .small(),
                        )
                        .on_hover_text(tr(
                            "Delete installed SFace 128-D face recognizer ONNX model",
                        ))
                        .clicked()
                    {
                        action.delete_face_model = Some(FaceModelId::SFaceRecognizer);
                    }
                } else if ui
                    .add_enabled(
                        !busy,
                        egui::Button::new(
                            RichText::new(tr("Download SFace (~37 MB)"))
                                .size(10.5)
                                .color(Color32::WHITE),
                        )
                        .fill(theme::BG_CONTROL)
                        .stroke(Stroke::new(1.0, theme::ACCENT_INDIGO))
                        .small(),
                    )
                    .on_hover_text(tr(
                        "Download OpenCV Zoo SFace 128-D ONNX face recognizer (~37 MB, Apache-2.0)",
                    ))
                    .clicked()
                {
                    action.download_face_model = Some(FaceModelId::SFaceRecognizer);
                }

                if let Some(status) = &state.face_download_status {
                    ui.separator();
                    ui.spinner();
                    ui.label(
                        RichText::new(status)
                            .size(10.5)
                            .color(theme::ACCENT_INDIGO_HOVER),
                    );
                }
            });
        });

    egui::CentralPanel::default()
        .frame(
            egui::Frame::new()
                .fill(theme::BG_CANVAS)
                .inner_margin(Margin::same(16)),
        )
        .show(ui, |ui| {
            ScrollArea::vertical()
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    // ── Named People Grid ────────────────────────────────────
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(tr("NAMED PEOPLE"))
                                .size(11.0)
                                .strong()
                                .color(theme::TEXT_MUTED),
                        );
                        ui.label(
                            RichText::new(format!("({})", people.len()))
                                .size(11.0)
                                .color(theme::TEXT_MUTED),
                        );
                    });
                    ui.add_space(8.0);

                    if people.is_empty() {
                        egui::Frame::new()
                            .fill(theme::BG_PANEL)
                            .corner_radius(CornerRadius::same(8))
                            .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                            .inner_margin(Margin::same(16))
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new(
                                        tr("No named people yet. Click \"Scan Faces in Folder\" to group faces and assign names."),
                                    )
                                    .size(12.0)
                                    .color(theme::TEXT_MUTED),
                                );
                            });
                    } else {
                        let card_w = 176.0;
                        let spacing = 12.0;
                        let cols = ((ui.available_width() + spacing) / (card_w + spacing))
                            .floor()
                            .max(1.0) as usize;

                        for row in people.chunks(cols) {
                            ui.horizontal_top(|ui| {
                                ui.spacing_mut().item_spacing.x = spacing;
                                for person in row {
                                    render_person_card(
                                        ui,
                                        person,
                                        state,
                                        card_w,
                                        &mut action,
                                    );
                                }
                            });
                            ui.add_space(spacing);
                        }
                    }

                    ui.add_space(16.0);
                    ui.separator();
                    ui.add_space(12.0);

                    // ── Discovered Face Clusters Grid ────────────────────────
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(tr("DISCOVERED FACE CLUSTERS"))
                                .size(11.0)
                                .strong()
                                .color(theme::TEXT_MUTED),
                        );
                        ui.label(
                            RichText::new(format!("({})", state.clusters.len()))
                                .size(11.0)
                                .color(theme::TEXT_MUTED),
                        );
                    });
                    ui.add_space(8.0);

                    if state.clusters.is_empty() {
                        let msg = if state.scanning {
                            tr("Detecting and clustering faces locally...")
                        } else {
                            tr("No unconfirmed face clusters. Run a folder face scan to discover people.")
                        };
                        egui::Frame::new()
                            .fill(theme::BG_PANEL)
                            .corner_radius(CornerRadius::same(8))
                            .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                            .inner_margin(Margin::same(16))
                            .show(ui, |ui| {
                                ui.label(RichText::new(msg).size(12.0).color(theme::TEXT_MUTED));
                            });
                    } else {
                        let card_w = 204.0;
                        let spacing = 12.0;
                        let cols = ((ui.available_width() + spacing) / (card_w + spacing))
                            .floor()
                            .max(1.0) as usize;

                        let total_clusters = state.clusters.len();
                        let mut start = 0usize;
                        while start < total_clusters {
                            let end = (start + cols).min(total_clusters);
                            ui.horizontal_top(|ui| {
                                ui.spacing_mut().item_spacing.x = spacing;
                                for (idx, cluster) in state
                                    .clusters
                                    .iter_mut()
                                    .enumerate()
                                    .take(end)
                                    .skip(start)
                                {
                                    render_face_cluster_card(
                                        ui,
                                        idx,
                                        cluster,
                                        card_w,
                                        thumbs,
                                        cache,
                                        &ctx,
                                        &mut action,
                                    );
                                }
                            });
                            ui.add_space(spacing);
                            start = end;
                        }
                    }
                });
        });

    action
}

fn render_person_card(
    ui: &mut Ui,
    person: &PersonRecord,
    state: &mut PeopleViewState,
    card_w: f32,
    action: &mut ModulesAction,
) {
    let is_renaming = state
        .renaming_person
        .as_ref()
        .is_some_and(|(id, _)| *id == person.id);

    let frame_resp = egui::Frame::new()
        .fill(theme::BG_PANEL)
        .corner_radius(CornerRadius::same(8))
        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
        .inner_margin(Margin::same(10))
        .show(ui, |ui| {
            ui.set_width(card_w - 20.0);

            // Stylized portrait avatar circle with monogram initials
            let (avatar_rect, avatar_resp) =
                ui.allocate_exact_size(vec2(card_w - 20.0, 102.0), Sense::click());
            let painter = ui.painter();
            painter.rect_filled(avatar_rect, CornerRadius::same(6), theme::BG_SURFACE);
            let center = avatar_rect.center();
            let accent_hue_tint = person_avatar_color(person.id);
            painter.circle_filled(center, 32.0, accent_hue_tint);
            painter.circle_stroke(
                center,
                32.0,
                Stroke::new(1.5, Color32::from_white_alpha(38)),
            );
            painter.text(
                center,
                Align2::CENTER_CENTER,
                person_initials(&person.name),
                FontId::proportional(20.0),
                Color32::WHITE,
            );

            // Photo count pill in bottom-right of avatar stage
            let count_txt = if person.photo_count == 1 {
                tr("1 photo").to_owned()
            } else {
                tr_format!("{0} photos", person.photo_count)
            };
            let pill_rect = Rect::from_min_max(
                pos2(avatar_rect.right() - 68.0, avatar_rect.bottom() - 22.0),
                pos2(avatar_rect.right() - 6.0, avatar_rect.bottom() - 6.0),
            );
            painter.rect_filled(
                pill_rect,
                CornerRadius::same(4),
                Color32::from_black_alpha(175),
            );
            painter.text(
                pill_rect.center(),
                Align2::CENTER_CENTER,
                &count_txt,
                FontId::proportional(10.0),
                theme::TEXT_PRIMARY,
            );

            ui.add_space(8.0);

            if is_renaming {
                let mut submit_rename = false;
                let mut cancel_rename = false;
                if let Some((_, ref mut buf)) = state.renaming_person {
                    let edit = ui.add(
                        egui::TextEdit::singleline(buf)
                            .desired_width(card_w - 24.0)
                            .hint_text(tr("Person name...")),
                    );
                    if edit.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
                        submit_rename = true;
                    }
                    if ui.input(|i| i.key_pressed(Key::Escape)) {
                        cancel_rename = true;
                    }
                }
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new(tr("Save")).size(11.0).color(Color32::WHITE),
                            )
                            .fill(theme::ACCENT_INDIGO)
                            .small(),
                        )
                        .clicked()
                    {
                        submit_rename = true;
                    }
                    if ui.small_button(tr("Cancel")).clicked() {
                        cancel_rename = true;
                    }
                });
                if submit_rename {
                    if let Some((id, name)) = state.renaming_person.take() {
                        let trimmed = name.trim().to_owned();
                        if !trimmed.is_empty() {
                            action.rename_person = Some((id, trimmed));
                        }
                    }
                } else if cancel_rename {
                    state.renaming_person = None;
                }
            } else {
                ui.horizontal(|ui| {
                    ui.add(
                        egui::Label::new(
                            RichText::new(&person.name)
                                .size(12.5)
                                .strong()
                                .color(theme::TEXT_PRIMARY),
                        )
                        .truncate(),
                    );
                });
            }

            avatar_resp
        });

    let click_resp = frame_resp.inner;
    if click_resp.clicked() && !is_renaming {
        action.open_person_scope = Some(person.id);
    }
    click_resp.context_menu(|ui| {
        if ui.button(tr("Open Person Photos")).clicked() {
            action.open_person_scope = Some(person.id);
            ui.close();
        }
        if ui.button(tr("Rename...")).clicked() {
            state.renaming_person = Some((person.id, person.name.clone()));
            ui.close();
        }
        ui.separator();
        if ui
            .button(RichText::new(tr("Delete Person")).color(Color32::from_rgb(248, 113, 113)))
            .clicked()
        {
            action.delete_person = Some(person.id);
            ui.close();
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn render_face_cluster_card(
    ui: &mut Ui,
    cluster_idx: usize,
    cluster: &mut FaceClusterPreview,
    card_w: f32,
    thumbs: &mut ThumbnailTextureStore,
    cache: &ThumbnailCache,
    ctx: &egui::Context,
    action: &mut ModulesAction,
) {
    egui::Frame::new()
        .fill(theme::BG_PANEL)
        .corner_radius(CornerRadius::same(8))
        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
        .inner_margin(Margin::same(10))
        .show(ui, |ui| {
            ui.set_width(card_w - 20.0);

            // Representative face crop thumbnail
            let (face_rect, _) = ui.allocate_exact_size(vec2(card_w - 20.0, 136.0), Sense::hover());
            let painter = ui.painter();
            painter.rect_filled(face_rect, CornerRadius::same(6), theme::BG_SURFACE);

            if let Some((rep_path, box_uv)) = cluster.photos.first() {
                if let Some(tex) = thumbs.get_or_request(rep_path, cache, ctx) {
                    let uv = face_crop_uv(*box_uv);
                    let clipped = painter.with_clip_rect(face_rect);
                    clipped.image(tex.id(), face_rect, uv, Color32::WHITE);
                } else {
                    painter.text(
                        face_rect.center(),
                        Align2::CENTER_CENTER,
                        tr("Loading face..."),
                        FontId::proportional(11.0),
                        theme::TEXT_MUTED,
                    );
                }
            } else {
                painter.text(
                    face_rect.center(),
                    Align2::CENTER_CENTER,
                    tr("No face preview"),
                    FontId::proportional(11.0),
                    theme::TEXT_MUTED,
                );
            }

            painter.rect_stroke(
                face_rect,
                CornerRadius::same(6),
                Stroke::new(1.0, theme::BORDER_HAIRLINE),
                StrokeKind::Inside,
            );

            // Photo count badge
            let badge_txt = if cluster.photos.len() == 1 {
                tr("1 photo").to_owned()
            } else {
                tr_format!("{0} photos", cluster.photos.len())
            };
            let badge_rect = Rect::from_min_max(
                pos2(face_rect.right() - 68.0, face_rect.bottom() - 22.0),
                pos2(face_rect.right() - 6.0, face_rect.bottom() - 6.0),
            );
            painter.rect_filled(
                badge_rect,
                CornerRadius::same(4),
                Color32::from_black_alpha(185),
            );
            painter.text(
                badge_rect.center(),
                Align2::CENTER_CENTER,
                badge_txt,
                FontId::proportional(10.0),
                Color32::WHITE,
            );

            ui.add_space(8.0);

            // Inline naming field + Confirm button
            let mut confirm = false;
            let edit = ui.add(
                egui::TextEdit::singleline(&mut cluster.name_input)
                    .desired_width(card_w - 24.0)
                    .hint_text(tr("Name person...")),
            );
            if edit.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
                confirm = true;
            }

            ui.add_space(4.0);
            let can_confirm = !cluster.name_input.trim().is_empty();
            let confirm_btn = egui::Button::new(
                RichText::new(tr("Confirm"))
                    .size(11.5)
                    .strong()
                    .color(Color32::WHITE),
            )
            .fill(if can_confirm {
                theme::ACCENT_INDIGO
            } else {
                theme::BG_CONTROL
            })
            .min_size(vec2(card_w - 20.0, 24.0));
            if ui.add_enabled(can_confirm, confirm_btn).clicked() {
                confirm = true;
            }

            if confirm {
                let trimmed = cluster.name_input.trim().to_owned();
                if !trimmed.is_empty() {
                    action.confirm_face_cluster = Some((cluster_idx, trimmed));
                }
            }
        });
}

fn face_crop_uv(box_uv: [f32; 4]) -> Rect {
    let u0 = box_uv[0].clamp(0.0, 1.0);
    let v0 = box_uv[1].clamp(0.0, 1.0);
    let u1 = box_uv[2].clamp(0.0, 1.0);
    let v1 = box_uv[3].clamp(0.0, 1.0);
    if u1 <= u0 + 0.01 || v1 <= v0 + 0.01 {
        return UV_FULL;
    }
    let pad_u = (u1 - u0) * 0.18;
    let pad_v = (v1 - v0) * 0.18;
    Rect::from_min_max(
        pos2((u0 - pad_u).max(0.0), (v0 - pad_v).max(0.0)),
        pos2((u1 + pad_u).min(1.0), (v1 + pad_v).min(1.0)),
    )
}

fn person_initials(name: &str) -> String {
    let mut chars = String::new();
    for word in name.split_whitespace().take(2) {
        if let Some(c) = word.chars().next() {
            chars.push(c.to_ascii_uppercase());
        }
    }
    if chars.is_empty() {
        "?".to_owned()
    } else {
        chars
    }
}

fn person_avatar_color(id: i64) -> Color32 {
    const PALETTE: [Color32; 6] = [
        Color32::from_rgb(79, 82, 168),
        Color32::from_rgb(64, 108, 128),
        Color32::from_rgb(82, 118, 92),
        Color32::from_rgb(122, 92, 114),
        Color32::from_rgb(124, 98, 72),
        Color32::from_rgb(84, 94, 122),
    ];
    PALETTE[(id.unsigned_abs() as usize) % PALETTE.len()]
}
