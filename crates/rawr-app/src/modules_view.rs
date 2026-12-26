//! Specialized darkroom studio modules for `rawr`:
//! - **People**: Face clustering preview, naming confirmation, named-person grid & context actions.
//! - **Map**: Interactive pan/zoom equirectangular darkroom world map with continent polygons,
//!   pin clustering, hover thumbnail tooltips, manual GPS entry, and GPX tracklog import.
//! - **Print**: Live paper-ratio darkroom print preview, layout/paper/DPI/margin/border controls,
//!   pure-Rust Lanczos3 sheet compositor, and multi-page PDF / TIFF export.
//! - **Book**: Multi-page photo book builder with page strip, paper themes, slot assignment,
//!   live page preview, and multi-page PDF export.
//! - **Slideshow**: Full-canvas black backdrop with Ken Burns motion, crossfade, overlay HUD,
//!   and auto-advance playback.
//! - **Video & Tether**: Video clip trim card and live tethered capture HUD bar.

use crate::i18n::tr;
use crate::library_view::ThumbnailTextureStore;
use crate::theme;
use egui::{
    Align, Align2, Color32, CornerRadius, FontId, Id, Key, Layout, Margin, Mesh, Pos2, Rect,
    RichText, ScrollArea, Sense, Shape, Stroke, StrokeKind, Ui, Vec2, pos2, vec2,
};
use rawr_ai::FaceModelId;
use rawr_catalog::{
    CatalogEntry, PersonRecord, ThumbnailCache, clamp_tile_coords, lat_lon_to_tile_f64,
    tile_to_lat_lon,
};
use rawr_color::OutputColorSpace;
use rawr_export::{
    ExportFormat, ExportSettings, MetadataPolicy, OutputSharpening, PdfPageImage,
    RenderedImageBuffer, ResizeMode, WatermarkSettings, export_rendered_image, write_multipage_pdf,
};
use std::collections::{HashMap, HashSet};
use std::f32::consts::PI;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

const UV_FULL: Rect = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
const COLOR_LIVE_GREEN: Color32 = Color32::from_rgb(34, 197, 94);
const COLOR_AMBER: Color32 = Color32::from_rgb(234, 179, 8);
const COLOR_STOP_RED: Color32 = Color32::from_rgb(185, 28, 28);
const COLOR_STAR_ON: Color32 = Color32::from_rgb(234, 179, 8);
const MAX_PRINT_EXPORT_LONG_EDGE: u32 = 2400;
const MAX_OSM_TILE_REQUESTS_PER_FRAME: usize = 36;

static TEMP_EXPORT_SEQ: AtomicU64 = AtomicU64::new(1);

// ══════════════════════════════════════════════════════════════════════════════
// Shared Action Type
// ══════════════════════════════════════════════════════════════════════════════

/// User interactions emitted by People, Map, Print, Book, Slideshow, Video, and Tether UI.
#[derive(Debug, Default)]
pub struct ModulesAction {
    // ── People ───────────────────────────────────────────────────────────────
    pub scan_faces: bool,
    pub confirm_face_cluster: Option<(usize, String)>,
    pub open_person_scope: Option<i64>,
    pub rename_person: Option<(i64, String)>,
    pub delete_person: Option<i64>,
    pub download_face_model: Option<FaceModelId>,
    pub delete_face_model: Option<FaceModelId>,

    // ── Map ──────────────────────────────────────────────────────────────────
    pub import_gpx: bool,
    pub select_photo: Option<PathBuf>,
    pub set_photo_gps: Option<(PathBuf, Option<f64>, Option<f64>)>,
    pub request_osm_tiles: Vec<(u8, u32, u32)>,
    pub reverse_geocode_photo: Option<(PathBuf, f64, f64)>,

    // ── Print ────────────────────────────────────────────────────────────────
    pub export_print_pdf: bool,
    pub export_print_tiff: bool,
    pub print_via_os_dialog: bool,
    pub print_direct_to_printer: bool,
    pub pick_print_icc: bool,
    pub clear_print_icc: bool,
    pub save_print_templates: bool,

    // ── Book ─────────────────────────────────────────────────────────────────
    pub export_book_pdf: bool,

    // ── Slideshow ────────────────────────────────────────────────────────────
    pub exit_slideshow: bool,
    pub export_slideshow_mp4: bool,

    // ── Video ────────────────────────────────────────────────────────────────
    pub update_video_trim: Option<(PathBuf, Option<f32>, Option<f32>)>,
    pub open_video_external: Option<PathBuf>,
    pub seek_video_time: Option<(PathBuf, f32)>,
    pub capture_video_still: Option<(PathBuf, f32)>,
    pub export_graded_video: Option<PathBuf>,

    // ── Tether ───────────────────────────────────────────────────────────────
    pub trigger_tether_shutter: bool,
    pub stop_tether: bool,
    pub detect_tether_camera: bool,
    pub refresh_tether_settings: bool,
    pub tether_capture_usb: bool,
    pub set_tether_config: Option<(String, String)>,
    pub toggle_tether_live_view: Option<bool>,
}

impl ModulesAction {
    /// Merges another `ModulesAction` into `self` (later non-None actions win).
    pub fn merge(&mut self, other: Self) {
        self.scan_faces |= other.scan_faces;
        if other.confirm_face_cluster.is_some() {
            self.confirm_face_cluster = other.confirm_face_cluster;
        }
        if other.open_person_scope.is_some() {
            self.open_person_scope = other.open_person_scope;
        }
        if other.rename_person.is_some() {
            self.rename_person = other.rename_person;
        }
        if other.delete_person.is_some() {
            self.delete_person = other.delete_person;
        }
        if other.download_face_model.is_some() {
            self.download_face_model = other.download_face_model;
        }
        if other.delete_face_model.is_some() {
            self.delete_face_model = other.delete_face_model;
        }

        self.import_gpx |= other.import_gpx;
        if other.select_photo.is_some() {
            self.select_photo = other.select_photo;
        }
        if other.set_photo_gps.is_some() {
            self.set_photo_gps = other.set_photo_gps;
        }
        if !other.request_osm_tiles.is_empty() {
            self.request_osm_tiles.extend(other.request_osm_tiles);
        }
        if other.reverse_geocode_photo.is_some() {
            self.reverse_geocode_photo = other.reverse_geocode_photo;
        }

        self.export_print_pdf |= other.export_print_pdf;
        self.export_print_tiff |= other.export_print_tiff;
        self.print_via_os_dialog |= other.print_via_os_dialog;
        self.print_direct_to_printer |= other.print_direct_to_printer;
        self.pick_print_icc |= other.pick_print_icc;
        self.clear_print_icc |= other.clear_print_icc;
        self.save_print_templates |= other.save_print_templates;
        self.export_book_pdf |= other.export_book_pdf;
        self.exit_slideshow |= other.exit_slideshow;
        self.export_slideshow_mp4 |= other.export_slideshow_mp4;

        if other.update_video_trim.is_some() {
            self.update_video_trim = other.update_video_trim;
        }
        if other.open_video_external.is_some() {
            self.open_video_external = other.open_video_external;
        }
        if other.seek_video_time.is_some() {
            self.seek_video_time = other.seek_video_time;
        }
        if other.capture_video_still.is_some() {
            self.capture_video_still = other.capture_video_still;
        }
        if other.export_graded_video.is_some() {
            self.export_graded_video = other.export_graded_video;
        }

        self.trigger_tether_shutter |= other.trigger_tether_shutter;
        self.stop_tether |= other.stop_tether;
        self.detect_tether_camera |= other.detect_tether_camera;
        self.refresh_tether_settings |= other.refresh_tether_settings;
        self.tether_capture_usb |= other.tether_capture_usb;
        if other.set_tether_config.is_some() {
            self.set_tether_config = other.set_tether_config;
        }
        if other.toggle_tether_live_view.is_some() {
            self.toggle_tether_live_view = other.toggle_tether_live_view;
        }
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// 1. People Module
// ══════════════════════════════════════════════════════════════════════════════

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

// ══════════════════════════════════════════════════════════════════════════════
// 2. Map Module
// ══════════════════════════════════════════════════════════════════════════════

/// Interactive pan/zoom, live OSM tile cache, reverse geocoding, and manual GPS
/// coordinate state for the Map module.
#[derive(Clone)]
pub struct MapViewState {
    pub center_lat: f64,
    pub center_lon: f64,
    pub zoom: f32,
    pub lat_input: String,
    pub lon_input: String,
    pub last_selected: Option<PathBuf>,
    pub use_live_osm_tiles: bool,
    pub osm_tile_textures: HashMap<(u8, u32, u32), egui::TextureHandle>,
    pub reverse_geocode_busy: bool,
    pub last_geocode_place: Option<String>,
}

impl std::fmt::Debug for MapViewState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MapViewState")
            .field("center_lat", &self.center_lat)
            .field("center_lon", &self.center_lon)
            .field("zoom", &self.zoom)
            .field("lat_input", &self.lat_input)
            .field("lon_input", &self.lon_input)
            .field("last_selected", &self.last_selected)
            .field("use_live_osm_tiles", &self.use_live_osm_tiles)
            .field("osm_tile_textures_count", &self.osm_tile_textures.len())
            .field("reverse_geocode_busy", &self.reverse_geocode_busy)
            .field("last_geocode_place", &self.last_geocode_place)
            .finish()
    }
}

impl Default for MapViewState {
    fn default() -> Self {
        Self {
            center_lat: 20.0,
            center_lon: 0.0,
            zoom: 1.0,
            lat_input: String::new(),
            lon_input: String::new(),
            last_selected: None,
            use_live_osm_tiles: true,
            osm_tile_textures: HashMap::new(),
            reverse_geocode_busy: false,
            last_geocode_place: None,
        }
    }
}

/// Renders the Map module with interactive pan/zoom world canvas, pin clustering,
/// manual GPS editor, and GPX tracklog import trigger.
pub fn render_map_view(
    ui: &mut Ui,
    state: &mut MapViewState,
    entries: &[CatalogEntry],
    selected: Option<&Path>,
    thumbs: &mut ThumbnailTextureStore,
    cache: &ThumbnailCache,
) -> ModulesAction {
    let mut action = ModulesAction::default();
    let ctx = ui.ctx().clone();

    let selected_entry = selected.and_then(|p| entries.iter().find(|e| e.path == p));
    let selected_owned = selected.map(Path::to_path_buf);
    if state.last_selected != selected_owned {
        state.last_selected = selected_owned;
        state.last_geocode_place = None;
        if let Some(entry) = selected_entry {
            state.lat_input = entry.gps_lat.map(|v| format!("{v:.6}")).unwrap_or_default();
            state.lon_input = entry.gps_lon.map(|v| format!("{v:.6}")).unwrap_or_default();
        } else {
            state.lat_input.clear();
            state.lon_input.clear();
        }
    }

    let geotagged: Vec<&CatalogEntry> = entries
        .iter()
        .filter(|e| e.gps_lat.is_some() && e.gps_lon.is_some())
        .collect();

    // ── Top Bar ──────────────────────────────────────────────────────────────
    egui::Panel::top("rawr_map_header")
        .frame(
            egui::Frame::new()
                .fill(theme::BG_PANEL)
                .inner_margin(Margin::symmetric(14, 9))
                .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE)),
        )
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(tr("MAP"))
                        .strong()
                        .size(12.5)
                        .color(Color32::WHITE),
                );
                ui.separator();

                let gpx_btn = egui::Button::new(
                    RichText::new(tr("Load GPX Tracklog..."))
                        .size(12.0)
                        .strong()
                        .color(Color32::WHITE),
                )
                .fill(theme::ACCENT_INDIGO)
                .stroke(Stroke::new(1.0, theme::ACCENT_INDIGO_HOVER));
                if ui.add(gpx_btn).clicked() {
                    action.import_gpx = true;
                }

                ui.add_space(8.0);
                ui.label(
                    RichText::new(tr_format!("{0} / {1} geotagged", geotagged.len(), entries.len()))
                        .size(11.5)
                        .color(theme::TEXT_MUTED),
                );

                ui.separator();
                ui.checkbox(&mut state.use_live_osm_tiles, tr("Live Map Tiles (OSM)"))
                    .on_hover_text(
                        tr("Stream OpenStreetMap Web Mercator street/city tiles with instant offline vector fallback"),
                    );

                let max_zoom = if state.use_live_osm_tiles {
                    65_536.0
                } else {
                    64.0
                };
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.button(tr("Fit World")).clicked() {
                        state.center_lat = 20.0;
                        state.center_lon = 0.0;
                        state.zoom = 1.0;
                    }
                    if ui.button(tr("Zoom -")).clicked() {
                        state.zoom = (state.zoom / 1.5).clamp(1.0, max_zoom);
                    }
                    if ui.button(tr("Zoom +")).clicked() {
                        state.zoom = (state.zoom * 1.5).clamp(1.0, max_zoom);
                    }
                    ui.label(
                        RichText::new(format!("{:.1}x", state.zoom))
                            .monospace()
                            .size(11.0)
                            .color(theme::TEXT_MUTED),
                    );
                });
            });
        });

    // ── Right Sidebar (256px) ────────────────────────────────────────────────
    egui::Panel::right("rawr_map_sidebar")
        .exact_size(256.0)
        .resizable(false)
        .frame(
            egui::Frame::new()
                .fill(theme::BG_PANEL)
                .inner_margin(Margin::same(12))
                .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE)),
        )
        .show(ui, |ui| {
            ui.label(
                RichText::new(tr("SELECTED PHOTO GPS"))
                    .size(11.0)
                    .strong()
                    .color(theme::TEXT_MUTED),
            );
            ui.add_space(6.0);

            if let Some(entry) = selected_entry {
                let (thumb_rect, _) =
                    ui.allocate_exact_size(vec2(ui.available_width(), 120.0), Sense::hover());
                let painter = ui.painter();
                painter.rect_filled(thumb_rect, CornerRadius::same(6), theme::BG_CANVAS);
                if let Some(tex) = thumbs.get_or_request(&entry.path, cache, &ctx) {
                    let fit = fit_rect_preserving_aspect(thumb_rect.shrink(2.0), tex.resolution_vec2());
                    painter.image(tex.id(), fit, UV_FULL, Color32::WHITE);
                } else {
                    painter.text(
                        thumb_rect.center(),
                        Align2::CENTER_CENTER,
                        tr("Loading preview..."),
                        FontId::proportional(11.0),
                        theme::TEXT_MUTED,
                    );
                }
                painter.rect_stroke(
                    thumb_rect,
                    CornerRadius::same(6),
                    Stroke::new(1.0, theme::BORDER_HAIRLINE),
                    StrokeKind::Inside,
                );

                ui.add_space(6.0);
                ui.add(
                    egui::Label::new(
                        RichText::new(&entry.file_name)
                            .size(12.0)
                            .strong()
                            .color(theme::TEXT_PRIMARY),
                    )
                    .truncate(),
                );
                ui.add_space(6.0);

                ui.label(RichText::new(tr("Latitude (-90..90)")).size(10.5).color(theme::TEXT_MUTED));
                ui.add(
                    egui::TextEdit::singleline(&mut state.lat_input)
                        .desired_width(ui.available_width())
                        .hint_text("e.g. 35.6762"),
                );
                ui.add_space(4.0);
                ui.label(
                    RichText::new(tr("Longitude (-180..180)"))
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                );
                ui.add(
                    egui::TextEdit::singleline(&mut state.lon_input)
                        .desired_width(ui.available_width())
                        .hint_text("e.g. 139.6503"),
                );
                ui.add_space(6.0);

                let parsed_lat = state.lat_input.trim().parse::<f64>().ok().filter(|v| {
                    v.is_finite() && (-90.0..=90.0).contains(v)
                });
                let parsed_lon = state.lon_input.trim().parse::<f64>().ok().filter(|v| {
                    v.is_finite() && (-180.0..=180.0).contains(v)
                });
                let valid_coords = parsed_lat.is_some() && parsed_lon.is_some();

                ui.horizontal(|ui| {
                    let set_btn = egui::Button::new(
                        RichText::new(tr("Set GPS"))
                            .size(11.5)
                            .strong()
                            .color(Color32::WHITE),
                    )
                    .fill(if valid_coords {
                        theme::ACCENT_INDIGO
                    } else {
                        theme::BG_CONTROL
                    });
                    if ui.add_enabled(valid_coords, set_btn).clicked()
                        && let (Some(lat), Some(lon)) = (parsed_lat, parsed_lon)
                    {
                        action.set_photo_gps = Some((entry.path.clone(), Some(lat), Some(lon)));
                        state.center_lat = lat;
                        state.center_lon = lon;
                        state.zoom = state.zoom.max(4.0);
                    }

                    let has_gps = entry.gps_lat.is_some() || entry.gps_lon.is_some();
                    if ui
                        .add_enabled(has_gps, egui::Button::new(tr("Clear GPS")))
                        .clicked()
                    {
                        action.set_photo_gps = Some((entry.path.clone(), None, None));
                        state.lat_input.clear();
                        state.lon_input.clear();
                        state.last_geocode_place = None;
                    }
                });

                if let (Some(lat), Some(lon)) = (entry.gps_lat, entry.gps_lon) {
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        let lookup_btn = egui::Button::new(
                            RichText::new(if state.reverse_geocode_busy {
                                tr("Looking up...")
                            } else {
                                tr("Lookup Place Name")
                            })
                            .size(11.0)
                            .color(Color32::WHITE),
                        )
                        .fill(theme::BG_CONTROL)
                        .stroke(Stroke::new(1.0, theme::ACCENT_INDIGO));
                        if ui
                            .add_enabled(!state.reverse_geocode_busy, lookup_btn)
                            .on_hover_text(
                                tr("Reverse-geocode these GPS coordinates via OpenStreetMap Nominatim"),
                            )
                            .clicked()
                        {
                            action.reverse_geocode_photo = Some((entry.path.clone(), lat, lon));
                        }
                        if state.reverse_geocode_busy {
                            ui.spinner();
                        }
                    });

                    if let Some(place) = &state.last_geocode_place {
                        ui.add_space(4.0);
                        egui::Frame::new()
                            .fill(theme::BG_SURFACE)
                            .corner_radius(CornerRadius::same(5))
                            .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                            .inner_margin(Margin::symmetric(8, 5))
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(place)
                                            .size(10.5)
                                            .color(theme::TEXT_PRIMARY),
                                    )
                                    .wrap(),
                                );
                            });
                    }
                }
            } else {
                ui.label(
                    RichText::new(tr("Select a photo to view or assign GPS coordinates."))
                        .size(11.5)
                        .color(theme::TEXT_MUTED),
                );
            }

            ui.add_space(10.0);
            ui.separator();
            ui.add_space(8.0);

            ui.label(
                RichText::new(tr_format!("GEOTAGGED PHOTOS ({0})", geotagged.len()))
                    .size(11.0)
                    .strong()
                    .color(theme::TEXT_MUTED),
            );
            ui.add_space(6.0);

            if geotagged.is_empty() {
                ui.label(
                    RichText::new(
                        tr("No geotagged photos in this folder. Load a GPX tracklog or enter coordinates above."),
                    )
                    .size(11.0)
                    .color(theme::TEXT_MUTED),
                );
            } else {
                let row_height = 46.0;
                ScrollArea::vertical()
                    .id_salt("rawr_map_geotagged_list")
                    .auto_shrink([false, false])
                    .show_rows(ui, row_height, geotagged.len(), |ui, row_range| {
                        for entry in &geotagged[row_range] {
                            let (Some(lat), Some(lon)) = (entry.gps_lat, entry.gps_lon) else {
                                continue;
                            };
                            let is_sel = selected == Some(entry.path.as_path());
                            let fill = if is_sel {
                                theme::ACCENT_INDIGO.gamma_multiply(0.28)
                            } else {
                                theme::BG_SURFACE
                            };
                            let stroke = if is_sel {
                                Stroke::new(1.0, theme::ACCENT_INDIGO)
                            } else {
                                Stroke::new(1.0, theme::BORDER_HAIRLINE)
                            };
                            let resp = egui::Frame::new()
                                .fill(fill)
                                .corner_radius(CornerRadius::same(5))
                                .stroke(stroke)
                                .inner_margin(Margin::symmetric(8, 5))
                                .show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(&entry.file_name)
                                                .size(11.5)
                                                .color(theme::TEXT_PRIMARY),
                                        )
                                        .truncate(),
                                    );
                                    ui.label(
                                        RichText::new(format!("{lat:.4}, {lon:.4}"))
                                            .monospace()
                                            .size(10.0)
                                            .color(theme::TEXT_MUTED),
                                    );
                                })
                                .response
                                .interact(Sense::click());
                            if resp.clicked() {
                                state.center_lat = lat;
                                state.center_lon = lon;
                                state.zoom = state.zoom.max(4.0);
                                action.select_photo = Some(entry.path.clone());
                            }
                        }
                    });
            }
        });

    // ── Center Interactive Map Canvas ────────────────────────────────────────
    egui::CentralPanel::default()
        .frame(
            egui::Frame::new()
                .fill(theme::BG_CANVAS)
                .inner_margin(Margin::ZERO),
        )
        .show(ui, |ui| {
            let available = ui.available_size();
            let (rect, response) =
                ui.allocate_exact_size(available.max(vec2(160.0, 120.0)), Sense::click_and_drag());

            let max_zoom = if state.use_live_osm_tiles {
                65_536.0
            } else {
                64.0
            };
            state.zoom = state.zoom.clamp(1.0, max_zoom);
            let base_px_per_deg = ((rect.width() / 360.0).min(rect.height() / 180.0)).max(0.5);
            let base_world_px = f64::from(base_px_per_deg) * 360.0;

            let mercator_params = |zoom: f32| -> (u8, f64) {
                let world_px = (base_world_px * f64::from(zoom)).max(256.0);
                let z = (world_px / 256.0).log2().floor().clamp(0.0, 18.0) as u8;
                let tile_px = world_px / 2.0_f64.powi(i32::from(z));
                (z, tile_px)
            };

            // Drag to pan
            if response.dragged() {
                let delta = response.drag_delta();
                if state.use_live_osm_tiles {
                    let (z, tile_px) = mercator_params(state.zoom);
                    let n = 2.0_f64.powi(i32::from(z));
                    let (cx, cy) = lat_lon_to_tile_f64(state.center_lat, state.center_lon, z);
                    let next_cx = cx - f64::from(delta.x) / tile_px;
                    let next_cy = (cy - f64::from(delta.y) / tile_px).clamp(0.0, n);
                    let (lat, lon) = tile_to_lat_lon(next_cx, next_cy, z);
                    state.center_lat = lat.clamp(-85.0, 85.0);
                    state.center_lon = lon.clamp(-180.0, 180.0);
                } else {
                    let px_per_deg = f64::from(base_px_per_deg * state.zoom);
                    state.center_lon =
                        (state.center_lon - f64::from(delta.x) / px_per_deg).clamp(-180.0, 180.0);
                    state.center_lat =
                        (state.center_lat + f64::from(delta.y) / px_per_deg).clamp(-85.0, 85.0);
                }
            }

            // Scroll to zoom around pointer
            if response.hovered() {
                let scroll_y = ui.input(|i| i.smooth_scroll_delta.y);
                if scroll_y.abs() > 0.1 {
                    let old_zoom = state.zoom;
                    let factor = (1.0 + scroll_y * 0.0025).clamp(0.75, 1.35);
                    let new_zoom = (old_zoom * factor).clamp(1.0, max_zoom);
                    if let Some(pointer) = response.hover_pos() {
                        let dx = f64::from(pointer.x - rect.center().x);
                        let dy = f64::from(pointer.y - rect.center().y);
                        if state.use_live_osm_tiles {
                            let (old_z, old_tpx) = mercator_params(old_zoom);
                            let (old_cx, old_cy) =
                                lat_lon_to_tile_f64(state.center_lat, state.center_lon, old_z);
                            let (ptr_lat, ptr_lon) = tile_to_lat_lon(
                                old_cx + dx / old_tpx,
                                old_cy + dy / old_tpx,
                                old_z,
                            );
                            let (new_z, new_tpx) = mercator_params(new_zoom);
                            let n = 2.0_f64.powi(i32::from(new_z));
                            let (ptr_tx, ptr_ty) = lat_lon_to_tile_f64(ptr_lat, ptr_lon, new_z);
                            let (new_lat, new_lon) = tile_to_lat_lon(
                                ptr_tx - dx / new_tpx,
                                (ptr_ty - dy / new_tpx).clamp(0.0, n),
                                new_z,
                            );
                            state.center_lat = new_lat.clamp(-85.0, 85.0);
                            state.center_lon = new_lon.clamp(-180.0, 180.0);
                        } else {
                            let old_ppd = f64::from(base_px_per_deg * old_zoom);
                            let new_ppd = f64::from(base_px_per_deg * new_zoom);
                            let ptr_lon = state.center_lon + dx / old_ppd;
                            let ptr_lat = state.center_lat - dy / old_ppd;
                            state.center_lon = (ptr_lon - dx / new_ppd).clamp(-180.0, 180.0);
                            state.center_lat = (ptr_lat + dy / new_ppd).clamp(-85.0, 85.0);
                        }
                    }
                    state.zoom = new_zoom;
                }
            }

            // Double-click to zoom into pointer location
            if response.double_clicked()
                && let Some(pointer) = response.interact_pointer_pos()
            {
                let dx = f64::from(pointer.x - rect.center().x);
                let dy = f64::from(pointer.y - rect.center().y);
                if state.use_live_osm_tiles {
                    let (z, tile_px) = mercator_params(state.zoom);
                    let (cx, cy) = lat_lon_to_tile_f64(state.center_lat, state.center_lon, z);
                    let (lat, lon) = tile_to_lat_lon(cx + dx / tile_px, cy + dy / tile_px, z);
                    state.center_lat = lat.clamp(-85.0, 85.0);
                    state.center_lon = lon.clamp(-180.0, 180.0);
                } else {
                    let ppd = f64::from(base_px_per_deg * state.zoom);
                    state.center_lon = (state.center_lon + dx / ppd).clamp(-180.0, 180.0);
                    state.center_lat = (state.center_lat - dy / ppd).clamp(-85.0, 85.0);
                }
                state.zoom = (state.zoom * 2.0).clamp(1.0, max_zoom);
            }

            let px_per_deg = base_px_per_deg * state.zoom;
            let (merc_z, merc_tile_px) = mercator_params(state.zoom);
            let (merc_center_tx, merc_center_ty) =
                lat_lon_to_tile_f64(state.center_lat, state.center_lon, merc_z);
            let use_mercator = state.use_live_osm_tiles;

            let project = |lat: f64, lon: f64| -> Pos2 {
                if use_mercator {
                    let (tx, ty) = lat_lon_to_tile_f64(lat, lon, merc_z);
                    let x = rect.center().x + ((tx - merc_center_tx) * merc_tile_px) as f32;
                    let y = rect.center().y + ((ty - merc_center_ty) * merc_tile_px) as f32;
                    pos2(x, y)
                } else {
                    let x = rect.center().x + ((lon - state.center_lon) as f32) * px_per_deg;
                    let y = rect.center().y - ((lat - state.center_lat) as f32) * px_per_deg;
                    pos2(x, y)
                }
            };

            let painter = ui.painter_at(rect);

            // Deep darkroom ocean backdrop
            painter.rect_filled(rect, CornerRadius::ZERO, Color32::from_rgb(14, 16, 21));

            // Graticule gridlines (adaptive step based on zoom)
            let step_deg: i32 = if state.zoom >= 16.0 {
                2
            } else if state.zoom >= 6.0 {
                10
            } else if state.zoom >= 2.5 {
                15
            } else {
                30
            };
            let grid_stroke = Stroke::new(0.75, Color32::from_rgba_unmultiplied(72, 82, 102, 55));
            let axis_stroke = Stroke::new(1.0, Color32::from_rgba_unmultiplied(96, 110, 136, 95));

            let mut lon = -180;
            while lon <= 180 {
                let p0 = project(85.0, f64::from(lon));
                let p1 = project(-85.0, f64::from(lon));
                if p0.x >= rect.left() - 2.0 && p0.x <= rect.right() + 2.0 {
                    painter
                        .line_segment([p0, p1], if lon == 0 { axis_stroke } else { grid_stroke });
                    if lon % (step_deg * 2) == 0
                        && !(use_mercator && p0.x + 3.0 > rect.right() - 196.0)
                    {
                        painter.text(
                            pos2(p0.x + 3.0, rect.bottom() - 14.0),
                            Align2::LEFT_BOTTOM,
                            tr_format!("{0} deg", lon),
                            FontId::monospace(9.5),
                            Color32::from_rgba_unmultiplied(128, 138, 158, 130),
                        );
                    }
                }
                lon += step_deg;
            }

            let mut lat = -60;
            while lat <= 80 {
                let p0 = project(f64::from(lat), -180.0);
                let p1 = project(f64::from(lat), 180.0);
                if p0.y >= rect.top() - 2.0 && p0.y <= rect.bottom() + 2.0 {
                    painter
                        .line_segment([p0, p1], if lat == 0 { axis_stroke } else { grid_stroke });
                    if lat % (step_deg * 2) == 0 {
                        painter.text(
                            pos2(rect.left() + 6.0, p0.y - 2.0),
                            Align2::LEFT_BOTTOM,
                            tr_format!("{0} deg", lat),
                            FontId::monospace(9.5),
                            Color32::from_rgba_unmultiplied(128, 138, 158, 130),
                        );
                    }
                }
                lat += step_deg;
            }

            // Determine visible OSM tile coverage first so we can skip ear-clipping the
            // offline WORLD_CONTINENTS fallback polygons whenever every visible tile is ready.
            let mut loaded_osm_tiles: Vec<(egui::TextureId, Rect)> = Vec::new();
            let mut missing_tiles: Vec<(f64, (u8, u32, u32))> = Vec::new();
            if use_mercator {
                let half_w_tiles = f64::from(rect.width()) * 0.5 / merc_tile_px;
                let half_h_tiles = f64::from(rect.height()) * 0.5 / merc_tile_px;
                let min_ix = (merc_center_tx - half_w_tiles).floor() as i64;
                let max_ix = (merc_center_tx + half_w_tiles).floor() as i64;
                let min_iy = (merc_center_ty - half_h_tiles).floor() as i64;
                let max_iy = (merc_center_ty + half_h_tiles).floor() as i64;

                let mut queued_missing: HashSet<(u8, u32, u32)> = HashSet::new();
                for iy in min_iy..=max_iy {
                    for ix in min_ix..=max_ix {
                        let Some((tx, ty)) = clamp_tile_coords(ix, iy, merc_z) else {
                            continue;
                        };
                        let key = (merc_z, tx, ty);
                        if let Some(handle) = state.osm_tile_textures.get(&key) {
                            let x0 = rect.center().x
                                + ((ix as f64 - merc_center_tx) * merc_tile_px) as f32;
                            let y0 = rect.center().y
                                + ((iy as f64 - merc_center_ty) * merc_tile_px) as f32;
                            let x1 = rect.center().x
                                + (((ix + 1) as f64 - merc_center_tx) * merc_tile_px) as f32;
                            let y1 = rect.center().y
                                + (((iy + 1) as f64 - merc_center_ty) * merc_tile_px) as f32;
                            let tile_rect = Rect::from_min_max(pos2(x0, y0), pos2(x1, y1));
                            loaded_osm_tiles.push((handle.id(), tile_rect));
                        } else if queued_missing.insert(key) {
                            let dx = (ix as f64 + 0.5) - merc_center_tx;
                            let dy = (iy as f64 + 0.5) - merc_center_ty;
                            missing_tiles.push((dx * dx + dy * dy, key));
                        }
                    }
                }

                if !missing_tiles.is_empty() {
                    missing_tiles.sort_by(|a, b| a.0.total_cmp(&b.0));
                    for (_, key) in missing_tiles.iter().take(MAX_OSM_TILE_REQUESTS_PER_FRAME) {
                        action.request_osm_tiles.push(*key);
                    }
                }
            }

            let all_visible_tiles_loaded =
                use_mercator && !loaded_osm_tiles.is_empty() && missing_tiles.is_empty();

            // Stylized dark-slate continent polygons (triangulated fill + crisp coastline outline).
            // Skipped when all visible OSM tiles are loaded and cover the viewport completely.
            if !all_visible_tiles_loaded {
                let land_fill = Color32::from_rgb(31, 35, 44);
                let land_stroke = Stroke::new(1.15, Color32::from_rgb(66, 74, 92));
                for poly in WORLD_CONTINENTS {
                    let screen_pts: Vec<Pos2> = poly
                        .iter()
                        .map(|&(lon_d, lat_d)| project(lat_d, lon_d))
                        .collect();
                    if let Some(mesh) = triangulate_simple_polygon(&screen_pts, land_fill) {
                        painter.add(Shape::mesh(mesh));
                    }
                    painter.add(Shape::closed_line(screen_pts, land_stroke));
                }
            }

            // Paint loaded OpenStreetMap Web Mercator tiles seamlessly over the vector fallback.
            if !loaded_osm_tiles.is_empty() {
                let tile_tint = Color32::from_gray(236);
                for (tex_id, tile_rect) in loaded_osm_tiles {
                    painter.image(tex_id, tile_rect, UV_FULL, tile_tint);
                }
            }

            // Cluster geotagged photo pins within 20px screen distance using an O(N) spatial grid.
            struct PinCluster<'a> {
                center: Pos2,
                avg_lat: f64,
                avg_lon: f64,
                items: Vec<&'a CatalogEntry>,
            }
            let mut clusters: Vec<PinCluster<'_>> = Vec::new();
            const CLUSTER_RADIUS_PX: f32 = 20.0;
            let mut spatial_grid: HashMap<(i32, i32), Vec<usize>> = HashMap::new();

            for entry in &geotagged {
                let (Some(lat), Some(lon)) = (entry.gps_lat, entry.gps_lon) else {
                    continue;
                };
                let p = project(lat, lon);
                if !rect.expand(36.0).contains(p) {
                    continue;
                }
                let gx = (p.x / CLUSTER_RADIUS_PX).floor() as i32;
                let gy = (p.y / CLUSTER_RADIUS_PX).floor() as i32;

                let mut found_cluster: Option<usize> = None;
                'cell_search: for dy in -1..=1 {
                    for dx in -1..=1 {
                        if let Some(bucket) = spatial_grid.get(&(gx + dx, gy + dy)) {
                            for &cid in bucket {
                                if clusters[cid].center.distance(p) <= CLUSTER_RADIUS_PX {
                                    found_cluster = Some(cid);
                                    break 'cell_search;
                                }
                            }
                        }
                    }
                }

                if let Some(cid) = found_cluster {
                    let existing = &mut clusters[cid];
                    let n = existing.items.len() as f64;
                    existing.avg_lat = (existing.avg_lat * n + lat) / (n + 1.0);
                    existing.avg_lon = (existing.avg_lon * n + lon) / (n + 1.0);
                    existing.center = project(existing.avg_lat, existing.avg_lon);
                    existing.items.push(entry);
                } else {
                    let cid = clusters.len();
                    clusters.push(PinCluster {
                        center: p,
                        avg_lat: lat,
                        avg_lon: lon,
                        items: vec![entry],
                    });
                    spatial_grid.entry((gx, gy)).or_default().push(cid);
                }
            }

            // Render pins & handle hover/click
            let hover_pos = response.hover_pos();
            let click_pos = if response.clicked() {
                response.interact_pointer_pos()
            } else {
                None
            };
            let mut hovered_cluster: Option<usize> = None;

            for (idx, cluster) in clusters.iter().enumerate() {
                let count = cluster.items.len();
                let contains_selected = selected
                    .is_some_and(|sel| cluster.items.iter().any(|e| e.path.as_path() == sel));
                let radius = if count > 1 {
                    13.0
                } else if contains_selected {
                    9.5
                } else {
                    7.5
                };

                let is_hovered =
                    hover_pos.is_some_and(|hp| hp.distance(cluster.center) <= radius + 4.0);
                if is_hovered {
                    hovered_cluster = Some(idx);
                }

                // Soft shadow ring + bright indigo pin badge
                painter.circle_filled(
                    cluster.center + vec2(0.0, 2.0),
                    radius + 1.0,
                    Color32::from_black_alpha(120),
                );
                let fill = if contains_selected || is_hovered {
                    theme::ACCENT_INDIGO_HOVER
                } else {
                    theme::ACCENT_INDIGO
                };
                painter.circle_filled(cluster.center, radius, fill);
                painter.circle_stroke(
                    cluster.center,
                    radius,
                    Stroke::new(if contains_selected { 2.0 } else { 1.4 }, Color32::WHITE),
                );

                if count > 1 {
                    painter.text(
                        cluster.center,
                        Align2::CENTER_CENTER,
                        format!("{count}"),
                        FontId::proportional(10.5),
                        Color32::WHITE,
                    );
                } else {
                    painter.circle_filled(cluster.center, 2.4, Color32::WHITE);
                }

                if let Some(cp) = click_pos
                    && cp.distance(cluster.center) <= radius + 5.0
                {
                    if count == 1 || state.zoom >= max_zoom * 0.5 {
                        action.select_photo = Some(cluster.items[0].path.clone());
                    } else {
                        state.center_lat = cluster.avg_lat;
                        state.center_lon = cluster.avg_lon;
                        state.zoom = (state.zoom * 2.2).clamp(1.0, max_zoom);
                    }
                }
            }

            // Hover thumbnail tooltip for hovered pin / cluster
            if let Some(idx) = hovered_cluster {
                let cluster = &clusters[idx];
                let first = cluster.items[0];
                let tip_w = 172.0;
                let tip_h = 136.0;
                let mut tip_min = cluster.center + vec2(14.0, -tip_h * 0.5);
                tip_min.x = tip_min.x.clamp(
                    rect.left() + 8.0,
                    (rect.right() - tip_w - 8.0).max(rect.left() + 8.0),
                );
                tip_min.y = tip_min.y.clamp(
                    rect.top() + 8.0,
                    (rect.bottom() - tip_h - 8.0).max(rect.top() + 8.0),
                );
                let tip_rect = Rect::from_min_size(tip_min, vec2(tip_w, tip_h));

                painter.rect(
                    tip_rect,
                    CornerRadius::same(7),
                    Color32::from_rgba_unmultiplied(20, 20, 24, 240),
                    Stroke::new(1.0, theme::ACCENT_INDIGO),
                    StrokeKind::Inside,
                );
                let img_rect = Rect::from_min_max(
                    pos2(tip_rect.left() + 6.0, tip_rect.top() + 6.0),
                    pos2(tip_rect.right() - 6.0, tip_rect.bottom() - 36.0),
                );
                painter.rect_filled(img_rect, CornerRadius::same(4), theme::BG_SURFACE);
                if let Some(tex) = thumbs.get_or_request(&first.path, cache, &ctx) {
                    let fit = fit_rect_preserving_aspect(img_rect, tex.resolution_vec2());
                    painter.image(tex.id(), fit, UV_FULL, Color32::WHITE);
                } else {
                    painter.text(
                        img_rect.center(),
                        Align2::CENTER_CENTER,
                        tr("Preview..."),
                        FontId::proportional(10.0),
                        theme::TEXT_MUTED,
                    );
                }

                let title = if cluster.items.len() > 1 {
                    tr_format!("{0} (+{1} more)", first.file_name, cluster.items.len() - 1)
                } else {
                    first.file_name.clone()
                };
                painter.text(
                    pos2(tip_rect.left() + 8.0, tip_rect.bottom() - 24.0),
                    Align2::LEFT_CENTER,
                    truncate_label(&title, 22),
                    FontId::proportional(10.5),
                    Color32::WHITE,
                );
                painter.text(
                    pos2(tip_rect.left() + 8.0, tip_rect.bottom() - 10.0),
                    Align2::LEFT_CENTER,
                    format!("{:.4}, {:.4}", cluster.avg_lat, cluster.avg_lon),
                    FontId::monospace(9.5),
                    theme::TEXT_MUTED,
                );
            }

            // Top-right subtle HUD readout (clear of left latitude & bottom longitude graticule labels)
            let hud_w = 236.0;
            let hud_rect = Rect::from_min_size(
                pos2(
                    (rect.right() - hud_w - 10.0).max(rect.left() + 10.0),
                    rect.top() + 10.0,
                ),
                vec2(hud_w, 24.0),
            );
            painter.rect_filled(
                hud_rect,
                CornerRadius::same(5),
                Color32::from_black_alpha(165),
            );
            painter.text(
                hud_rect.left_center() + vec2(8.0, 0.0),
                Align2::LEFT_CENTER,
                tr_format!(
                    "Center: {0}, {1}  |  {2}x",
                    format_args!("{:.2}", state.center_lat),
                    format_args!("{:.2}", state.center_lon),
                    format_args!("{:.1}", state.zoom)
                ),
                FontId::monospace(10.0),
                theme::TEXT_MUTED,
            );

            if use_mercator {
                let attr_w = 172.0;
                let attr_rect = Rect::from_min_size(
                    pos2(
                        (rect.right() - attr_w - 8.0).max(rect.left() + 8.0),
                        (rect.bottom() - 24.0).max(rect.top() + 8.0),
                    ),
                    vec2(attr_w, 18.0),
                );
                painter.rect_filled(
                    attr_rect,
                    CornerRadius::same(4),
                    Color32::from_black_alpha(165),
                );
                painter.text(
                    attr_rect.center(),
                    Align2::CENTER_CENTER,
                    tr("© OpenStreetMap contributors"),
                    FontId::proportional(9.5),
                    theme::TEXT_MUTED,
                );
            }
        });

    action
}

// Stylized dark-slate world continent polygons in (lon_deg, lat_deg).
const WORLD_CONTINENTS: &[&[(f64, f64)]] = &[
    // North & Central America
    &[
        (-168.0, 66.0),
        (-156.0, 71.0),
        (-136.0, 69.0),
        (-118.0, 70.0),
        (-94.0, 69.0),
        (-82.0, 62.0),
        (-64.0, 60.0),
        (-54.0, 52.0),
        (-60.0, 45.0),
        (-70.0, 42.0),
        (-75.0, 35.0),
        (-81.0, 25.0),
        (-83.0, 29.0),
        (-90.0, 29.0),
        (-97.0, 26.0),
        (-96.0, 19.0),
        (-88.0, 21.0),
        (-84.0, 11.0),
        (-78.0, 8.0),
        (-83.0, 9.0),
        (-92.0, 15.0),
        (-105.0, 20.0),
        (-112.0, 29.0),
        (-117.0, 32.0),
        (-124.0, 40.0),
        (-125.0, 49.0),
        (-136.0, 58.0),
        (-152.0, 60.0),
        (-164.0, 55.0),
    ],
    // Greenland
    &[
        (-52.0, 60.0),
        (-42.0, 60.0),
        (-34.0, 68.0),
        (-20.0, 76.0),
        (-26.0, 82.0),
        (-48.0, 83.0),
        (-64.0, 78.0),
        (-56.0, 69.0),
    ],
    // South America
    &[
        (-78.0, 9.0),
        (-71.0, 12.0),
        (-62.0, 10.0),
        (-50.0, 2.0),
        (-35.0, -6.0),
        (-38.0, -15.0),
        (-42.0, -23.0),
        (-53.0, -34.0),
        (-64.0, -42.0),
        (-68.0, -55.0),
        (-74.0, -52.0),
        (-73.0, -38.0),
        (-70.0, -18.0),
        (-81.0, -5.0),
        (-79.0, 2.0),
    ],
    // Continental Europe
    &[
        (-9.0, 37.0),
        (-9.0, 43.0),
        (-2.0, 43.0),
        (-4.0, 48.0),
        (2.0, 51.0),
        (9.0, 55.0),
        (11.0, 58.0),
        (5.0, 61.0),
        (14.0, 68.0),
        (28.0, 71.0),
        (40.0, 66.0),
        (54.0, 68.0),
        (58.0, 56.0),
        (46.0, 47.0),
        (38.0, 45.0),
        (30.0, 46.0),
        (27.0, 41.0),
        (23.0, 38.0),
        (19.0, 40.0),
        (15.0, 45.0),
        (16.0, 40.0),
        (12.0, 42.0),
        (8.0, 44.0),
        (3.0, 42.0),
        (-5.0, 36.0),
    ],
    // British Isles
    &[
        (-6.0, 50.0),
        (1.5, 51.0),
        (1.0, 54.0),
        (-2.0, 58.0),
        (-6.0, 58.0),
        (-5.5, 53.0),
    ],
    // Africa
    &[
        (-16.0, 15.0),
        (-17.0, 21.0),
        (-10.0, 31.0),
        (-5.0, 36.0),
        (10.0, 37.0),
        (15.0, 32.0),
        (32.0, 31.0),
        (38.0, 22.0),
        (43.0, 12.0),
        (51.0, 11.0),
        (41.0, -2.0),
        (40.0, -15.0),
        (33.0, -26.0),
        (20.0, -35.0),
        (15.0, -26.0),
        (12.0, -12.0),
        (9.0, 4.0),
        (2.0, 6.0),
        (-8.0, 5.0),
        (-15.0, 11.0),
    ],
    // Madagascar
    &[
        (44.0, -25.0),
        (47.0, -25.0),
        (50.0, -15.0),
        (49.0, -12.0),
        (44.0, -18.0),
    ],
    // Asia
    &[
        (27.0, 41.0),
        (36.0, 42.0),
        (46.0, 47.0),
        (58.0, 56.0),
        (62.0, 68.0),
        (78.0, 72.0),
        (104.0, 77.0),
        (132.0, 72.0),
        (168.0, 66.0),
        (162.0, 55.0),
        (142.0, 54.0),
        (136.0, 44.0),
        (129.0, 35.0),
        (121.0, 39.0),
        (122.0, 31.0),
        (114.0, 22.0),
        (108.0, 16.0),
        (104.0, 2.0),
        (98.0, 16.0),
        (88.0, 22.0),
        (78.0, 8.0),
        (72.0, 21.0),
        (62.0, 25.0),
        (56.0, 26.0),
        (59.0, 22.0),
        (44.0, 13.0),
        (35.0, 28.0),
        (36.0, 36.0),
        (27.0, 37.0),
    ],
    // Japan
    &[
        (130.0, 32.0),
        (136.0, 34.0),
        (141.0, 38.0),
        (145.0, 44.0),
        (141.0, 45.0),
        (138.0, 38.0),
        (132.0, 35.0),
    ],
    // Indonesia / Borneo
    &[
        (96.0, 5.0),
        (106.0, -6.0),
        (118.0, -8.0),
        (119.0, 2.0),
        (110.0, 2.0),
        (104.0, -1.0),
    ],
    // Australia
    &[
        (114.0, -22.0),
        (122.0, -17.0),
        (131.0, -12.0),
        (136.0, -13.0),
        (142.0, -11.0),
        (146.0, -18.0),
        (153.0, -26.0),
        (150.0, -37.0),
        (140.0, -38.0),
        (131.0, -32.0),
        (115.0, -34.0),
        (113.0, -26.0),
    ],
    // New Zealand
    &[
        (167.0, -46.0),
        (171.0, -44.0),
        (174.0, -41.0),
        (178.0, -37.0),
        (174.0, -35.0),
        (171.0, -41.0),
        (166.5, -45.0),
    ],
    // Antarctica strip
    &[
        (-179.0, -72.0),
        (-120.0, -73.0),
        (-62.0, -64.0),
        (-20.0, -71.0),
        (40.0, -69.0),
        (110.0, -67.0),
        (179.0, -72.0),
        (179.0, -84.0),
        (-179.0, -84.0),
    ],
];

/// Ear-clipping triangulator for simple concave 2D polygons into an `egui::Mesh`.
fn triangulate_simple_polygon(pts: &[Pos2], fill: Color32) -> Option<Mesh> {
    if pts.len() < 3 {
        return None;
    }

    let mut signed_area = 0.0f32;
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        signed_area += a.x * b.y - b.x * a.y;
    }
    if signed_area.abs() < 1e-3 {
        return None;
    }

    let mut indices: Vec<usize> = (0..pts.len()).collect();
    if signed_area < 0.0 {
        indices.reverse();
    }

    let mut mesh = Mesh::default();
    for &p in pts {
        mesh.colored_vertex(p, fill);
    }

    let mut guard = indices.len() * indices.len() + 4;
    while indices.len() > 3 && guard > 0 {
        guard -= 1;
        let mut clipped = false;
        let n = indices.len();
        for i in 0..n {
            let prev = indices[(i + n - 1) % n];
            let curr = indices[i];
            let next = indices[(i + 1) % n];
            let a = pts[prev];
            let b = pts[curr];
            let c = pts[next];

            if cross_2d(a, b, c) <= 0.0 {
                continue;
            }
            let any_inside = indices.iter().any(|&k| {
                k != prev && k != curr && k != next && point_in_triangle(pts[k], a, b, c)
            });
            if !any_inside {
                mesh.indices.push(prev as u32);
                mesh.indices.push(curr as u32);
                mesh.indices.push(next as u32);
                indices.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            break;
        }
    }

    if indices.len() == 3 {
        mesh.indices.push(indices[0] as u32);
        mesh.indices.push(indices[1] as u32);
        mesh.indices.push(indices[2] as u32);
    }

    if mesh.indices.is_empty() {
        None
    } else {
        Some(mesh)
    }
}

#[inline]
fn cross_2d(a: Pos2, b: Pos2, c: Pos2) -> f32 {
    (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
}

#[inline]
fn point_in_triangle(p: Pos2, a: Pos2, b: Pos2, c: Pos2) -> bool {
    let c1 = cross_2d(a, b, p);
    let c2 = cross_2d(b, c, p);
    let c3 = cross_2d(c, a, p);
    c1 >= 0.0 && c2 >= 0.0 && c3 >= 0.0
}

// ══════════════════════════════════════════════════════════════════════════════
// 3. Print Module
// ══════════════════════════════════════════════════════════════════════════════

/// Print sheet arrangement preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PrintLayout {
    SingleImage,
    #[default]
    Contact2x2,
    Contact3x3,
    Contact4x4,
    PicturePackage2Up,
}

impl PrintLayout {
    pub const ALL: [Self; 5] = [
        Self::SingleImage,
        Self::Contact2x2,
        Self::Contact3x3,
        Self::Contact4x4,
        Self::PicturePackage2Up,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::SingleImage => "Single Image",
            Self::Contact2x2 => "Contact Sheet 2x2",
            Self::Contact3x3 => "Contact Sheet 3x3",
            Self::Contact4x4 => "Contact Sheet 4x4",
            Self::PicturePackage2Up => "Picture Package 2-Up",
        }
    }

    pub fn grid_dims(self) -> (usize, usize) {
        match self {
            Self::SingleImage => (1, 1),
            Self::Contact2x2 => (2, 2),
            Self::Contact3x3 => (3, 3),
            Self::Contact4x4 => (4, 4),
            Self::PicturePackage2Up => (2, 1),
        }
    }

    pub fn cells_per_page(self) -> usize {
        let (cols, rows) = self.grid_dims();
        cols * rows
    }
}

/// Standard photographic & office print paper sizes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PaperSize {
    #[default]
    Letter,
    A4,
    Photo4x6,
    Photo8x10,
    SuperB13x19,
    Custom,
}

impl PaperSize {
    pub const ALL: [Self; 6] = [
        Self::Letter,
        Self::A4,
        Self::Photo4x6,
        Self::Photo8x10,
        Self::SuperB13x19,
        Self::Custom,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Letter => "Letter (8.5 x 11\")",
            Self::A4 => "A4 (8.27 x 11.69\")",
            Self::Photo4x6 => "Photo 4 x 6\"",
            Self::Photo8x10 => "Photo 8 x 10\"",
            Self::SuperB13x19 => "Super B (13 x 19\")",
            Self::Custom => "Custom Size",
        }
    }

    /// Physical `(width_in, height_in)` accounting for `landscape` orientation.
    pub fn size_inches(self, landscape: bool) -> (f32, f32) {
        let (w, h) = match self {
            Self::Letter | Self::Custom => (8.5, 11.0),
            Self::A4 => (8.27, 11.69),
            Self::Photo4x6 => (4.0, 6.0),
            Self::Photo8x10 => (8.0, 10.0),
            Self::SuperB13x19 => (13.0, 19.0),
        };
        if landscape { (h, w) } else { (w, h) }
    }
}

/// Decorative border treatment around each printed cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PrintBorder {
    None,
    #[default]
    Hairline,
    WhiteMat,
}

impl PrintBorder {
    pub const ALL: [Self; 3] = [Self::None, Self::Hairline, Self::WhiteMat];

    pub fn label(self) -> &'static str {
        match self {
            Self::None => "None",
            Self::Hairline => "Hairline Keyline",
            Self::WhiteMat => "Gallery White Mat",
        }
    }
}

/// Reusable saved Print job preset capturing paper, layout, crop, and identity plate settings.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PrintTemplate {
    pub name: String,
    pub layout_idx: usize,
    pub paper_idx: usize,
    pub custom_w_in: f32,
    pub custom_h_in: f32,
    pub landscape: bool,
    pub dpi: u32,
    pub margin_inches: f32,
    pub border_idx: usize,
    pub crop_to_fill: bool,
    pub show_filenames: bool,
    pub identity_plate: String,
}

impl PrintTemplate {
    /// Captures a reusable [`PrintTemplate`] snapshot from the current [`PrintViewState`].
    pub fn from_state(name: String, state: &PrintViewState) -> Self {
        let layout_idx = PrintLayout::ALL
            .iter()
            .position(|&l| l == state.layout)
            .unwrap_or(0);
        let paper_idx = PaperSize::ALL
            .iter()
            .position(|&p| p == state.paper)
            .unwrap_or(0);
        let border_idx = PrintBorder::ALL
            .iter()
            .position(|&b| b == state.border)
            .unwrap_or(0);
        Self {
            name,
            layout_idx,
            paper_idx,
            custom_w_in: state.custom_w_in.clamp(2.0, 44.0),
            custom_h_in: state.custom_h_in.clamp(2.0, 44.0),
            landscape: state.landscape,
            dpi: state.dpi.clamp(72, 600),
            margin_inches: state.margin_inches.clamp(0.0, 1.5),
            border_idx,
            crop_to_fill: state.crop_to_fill,
            show_filenames: state.show_filenames,
            identity_plate: state.identity_plate.clone(),
        }
    }

    /// Applies this saved template's settings onto `state`.
    pub fn apply_to(&self, state: &mut PrintViewState) {
        state.layout = PrintLayout::ALL
            .get(self.layout_idx)
            .copied()
            .unwrap_or_default();
        state.paper = PaperSize::ALL
            .get(self.paper_idx)
            .copied()
            .unwrap_or_default();
        state.custom_w_in = self.custom_w_in.clamp(2.0, 44.0);
        state.custom_h_in = self.custom_h_in.clamp(2.0, 44.0);
        state.landscape = self.landscape;
        state.dpi = self.dpi.clamp(72, 600);
        state.margin_inches = self.margin_inches.clamp(0.0, 1.5);
        state.border = PrintBorder::ALL
            .get(self.border_idx)
            .copied()
            .unwrap_or_default();
        state.crop_to_fill = self.crop_to_fill;
        state.show_filenames = self.show_filenames;
        state.identity_plate = self.identity_plate.clone();
    }
}

/// Print layout & export configuration.
#[derive(Debug, Clone)]
pub struct PrintViewState {
    pub layout: PrintLayout,
    pub paper: PaperSize,
    pub custom_w_in: f32,
    pub custom_h_in: f32,
    pub landscape: bool,
    pub dpi: u32,
    pub margin_inches: f32,
    pub border: PrintBorder,
    pub crop_to_fill: bool,
    pub title_text: String,
    pub identity_plate: String,
    pub show_filenames: bool,
    pub printer_icc_path: Option<PathBuf>,
    pub template_name_input: String,
    pub saved_templates: Vec<PrintTemplate>,
}

impl Default for PrintViewState {
    fn default() -> Self {
        Self {
            layout: PrintLayout::Contact2x2,
            paper: PaperSize::Letter,
            custom_w_in: 8.5,
            custom_h_in: 11.0,
            landscape: true,
            dpi: 150,
            margin_inches: 0.4,
            border: PrintBorder::Hairline,
            crop_to_fill: false,
            title_text: String::new(),
            identity_plate: String::new(),
            show_filenames: true,
            printer_icc_path: None,
            template_name_input: String::new(),
            saved_templates: Vec::new(),
        }
    }
}

impl PrintViewState {
    /// Returns effective physical paper `(width_in, height_in)` accounting for
    /// [`PaperSize::Custom`] dimensions (clamped to `2.0..=44.0`) and `landscape` orientation.
    pub fn effective_paper_inches(&self) -> (f32, f32) {
        if self.paper == PaperSize::Custom {
            let w = self.custom_w_in.clamp(2.0, 44.0);
            let h = self.custom_h_in.clamp(2.0, 44.0);
            if self.landscape { (h, w) } else { (w, h) }
        } else {
            self.paper.size_inches(self.landscape)
        }
    }
}

/// Renders the Print module: right layout inspector (`280px`) and centered darkroom paper preview.
pub fn render_print_view(
    ui: &mut Ui,
    state: &mut PrintViewState,
    entries: &[CatalogEntry],
    selected: Option<&Path>,
    thumbs: &mut ThumbnailTextureStore,
    cache: &ThumbnailCache,
) -> ModulesAction {
    let mut action = ModulesAction::default();
    let ctx = ui.ctx().clone();

    let (w_in, h_in) = state.effective_paper_inches();
    let (px_w, px_h) = print_pixel_dimensions(state);
    let cells_per_page = state.layout.cells_per_page();
    let page_count = if entries.is_empty() {
        1
    } else {
        entries.len().div_ceil(cells_per_page)
    };

    // ── Right Inspector (280px) ──────────────────────────────────────────────
    egui::Panel::right("rawr_print_inspector")
        .exact_size(280.0)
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
                        RichText::new(tr("PRINT JOB"))
                            .size(11.5)
                            .strong()
                            .color(Color32::WHITE),
                    );
                    ui.add_space(8.0);

                    ui.label(
                        RichText::new(tr("Layout"))
                            .size(11.0)
                            .color(theme::TEXT_MUTED),
                    );
                    egui::ComboBox::from_id_salt("rawr_print_layout")
                        .width(ui.available_width())
                        .selected_text(tr(state.layout.label()))
                        .show_ui(ui, |ui| {
                            for l in PrintLayout::ALL {
                                ui.selectable_value(&mut state.layout, l, tr(l.label()));
                            }
                        });
                    ui.add_space(8.0);

                    ui.label(
                        RichText::new(tr("Paper Size"))
                            .size(11.0)
                            .color(theme::TEXT_MUTED),
                    );
                    egui::ComboBox::from_id_salt("rawr_print_paper")
                        .width(ui.available_width())
                        .selected_text(tr(state.paper.label()))
                        .show_ui(ui, |ui| {
                            for p in PaperSize::ALL {
                                ui.selectable_value(&mut state.paper, p, tr(p.label()));
                            }
                        });
                    if state.paper == PaperSize::Custom {
                        ui.add_space(6.0);
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(tr("Custom (in)"))
                                    .size(10.5)
                                    .color(theme::TEXT_MUTED),
                            );
                            ui.add(
                                egui::DragValue::new(&mut state.custom_w_in)
                                    .range(2.0..=44.0)
                                    .speed(0.25)
                                    .fixed_decimals(2)
                                    .suffix("\""),
                            );
                            ui.label("x");
                            ui.add(
                                egui::DragValue::new(&mut state.custom_h_in)
                                    .range(2.0..=44.0)
                                    .speed(0.25)
                                    .fixed_decimals(2)
                                    .suffix("\""),
                            );
                        });
                    }
                    ui.add_space(8.0);

                    ui.label(
                        RichText::new(tr("Orientation"))
                            .size(11.0)
                            .color(theme::TEXT_MUTED),
                    );
                    ui.horizontal(|ui| {
                        ui.selectable_value(&mut state.landscape, false, tr("Portrait"));
                        ui.selectable_value(&mut state.landscape, true, tr("Landscape"));
                    });
                    ui.add_space(8.0);

                    ui.label(
                        RichText::new(tr("Resolution (DPI)"))
                            .size(11.0)
                            .color(theme::TEXT_MUTED),
                    );
                    ui.horizontal(|ui| {
                        ui.selectable_value(&mut state.dpi, 150, "150 DPI");
                        ui.selectable_value(&mut state.dpi, 300, "300 DPI");
                    });
                    ui.add_space(8.0);

                    ui.label(
                        RichText::new(tr_format!(
                            "Margins ({0}\")",
                            format_args!("{:.2}", state.margin_inches)
                        ))
                        .size(11.0)
                        .color(theme::TEXT_MUTED),
                    );
                    ui.add(
                        egui::Slider::new(&mut state.margin_inches, 0.0..=1.5)
                            .step_by(0.05)
                            .show_value(false),
                    );
                    ui.add_space(8.0);

                    ui.label(
                        RichText::new(tr("Border"))
                            .size(11.0)
                            .color(theme::TEXT_MUTED),
                    );
                    egui::ComboBox::from_id_salt("rawr_print_border")
                        .width(ui.available_width())
                        .selected_text(tr(state.border.label()))
                        .show_ui(ui, |ui| {
                            for b in PrintBorder::ALL {
                                ui.selectable_value(&mut state.border, b, tr(b.label()));
                            }
                        });
                    ui.add_space(8.0);

                    ui.label(
                        RichText::new(tr("Sheet Header"))
                            .size(11.0)
                            .color(theme::TEXT_MUTED),
                    );
                    ui.add(
                        egui::TextEdit::singleline(&mut state.title_text)
                            .desired_width(ui.available_width())
                            .hint_text(tr("Optional header text...")),
                    );
                    ui.add_space(6.0);

                    ui.label(
                        RichText::new(tr("Identity Plate"))
                            .size(11.0)
                            .color(theme::TEXT_MUTED),
                    );
                    ui.add(
                        egui::TextEdit::singleline(&mut state.identity_plate)
                            .desired_width(ui.available_width())
                            .hint_text(tr("Studio name / watermark...")),
                    );
                    ui.add_space(6.0);

                    ui.checkbox(&mut state.crop_to_fill, tr("Crop to Fill"))
                        .on_hover_text(tr(
                            "Center-crop each image to fill its print cell completely",
                        ));
                    ui.checkbox(&mut state.show_filenames, tr("Show Filenames"));

                    ui.add_space(10.0);
                    ui.separator();
                    ui.add_space(8.0);

                    // ── Print Templates ──────────────────────────────────────
                    ui.label(
                        RichText::new(tr("PRINT TEMPLATES"))
                            .size(10.5)
                            .strong()
                            .color(theme::TEXT_MUTED),
                    );
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        let input_w = (ui.available_width() - 54.0).max(80.0);
                        ui.add(
                            egui::TextEdit::singleline(&mut state.template_name_input)
                                .desired_width(input_w)
                                .hint_text(tr("Template name...")),
                        );
                        let can_save = !state.template_name_input.trim().is_empty();
                        if ui
                            .add_enabled(
                                can_save,
                                egui::Button::new(
                                    RichText::new(tr("Save")).size(10.5).color(Color32::WHITE),
                                )
                                .fill(if can_save {
                                    theme::ACCENT_INDIGO
                                } else {
                                    theme::BG_CONTROL
                                })
                                .small(),
                            )
                            .clicked()
                        {
                            let name = state.template_name_input.trim().to_owned();
                            let tpl = PrintTemplate::from_state(name.clone(), state);
                            if let Some(existing) = state
                                .saved_templates
                                .iter_mut()
                                .find(|t| t.name.eq_ignore_ascii_case(&name))
                            {
                                *existing = tpl;
                            } else {
                                state.saved_templates.push(tpl);
                            }
                            state.template_name_input.clear();
                            action.save_print_templates = true;
                        }
                    });
                    if !state.saved_templates.is_empty() {
                        ui.add_space(4.0);
                        let mut apply_idx: Option<usize> = None;
                        let mut delete_idx: Option<usize> = None;
                        for (idx, tpl) in state.saved_templates.iter().enumerate() {
                            ui.horizontal(|ui| {
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(truncate_label(&tpl.name, 18))
                                            .size(10.5)
                                            .color(theme::TEXT_PRIMARY),
                                    )
                                    .truncate(),
                                )
                                .on_hover_text(&tpl.name);
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new("X")
                                                    .size(10.0)
                                                    .color(Color32::from_rgb(248, 113, 113)),
                                            )
                                            .small(),
                                        )
                                        .on_hover_text(tr("Delete print template"))
                                        .clicked()
                                    {
                                        delete_idx = Some(idx);
                                    }
                                    if ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new(tr("Apply"))
                                                    .size(10.0)
                                                    .color(Color32::WHITE),
                                            )
                                            .fill(theme::BG_CONTROL)
                                            .small(),
                                        )
                                        .clicked()
                                    {
                                        apply_idx = Some(idx);
                                    }
                                });
                            });
                        }
                        if let Some(idx) = apply_idx
                            && let Some(tpl) = state.saved_templates.get(idx).cloned()
                        {
                            tpl.apply_to(state);
                        }
                        if let Some(idx) = delete_idx
                            && idx < state.saved_templates.len()
                        {
                            state.saved_templates.remove(idx);
                            action.save_print_templates = true;
                        }
                    }

                    ui.add_space(10.0);
                    ui.separator();
                    ui.add_space(8.0);

                    // ── Color Management (Printer ICC) ───────────────────────
                    ui.label(
                        RichText::new(tr("COLOR MANAGEMENT (PRINTER ICC)"))
                            .size(10.5)
                            .strong()
                            .color(theme::TEXT_MUTED),
                    );
                    ui.add_space(4.0);
                    let icc_display = state
                        .printer_icc_path
                        .as_deref()
                        .and_then(|p| p.file_name())
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_else(|| tr("System Default (sRGB)").to_owned());
                    let icc_tooltip = state
                        .printer_icc_path
                        .as_deref()
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|| tr("No custom printer ICC profile selected").to_owned());
                    egui::Frame::new()
                        .fill(theme::BG_SURFACE)
                        .corner_radius(CornerRadius::same(5))
                        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                        .inner_margin(Margin::symmetric(8, 5))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.add(
                                egui::Label::new(
                                    RichText::new(&icc_display).monospace().size(10.5).color(
                                        if state.printer_icc_path.is_some() {
                                            theme::TEXT_PRIMARY
                                        } else {
                                            theme::TEXT_MUTED
                                        },
                                    ),
                                )
                                .truncate(),
                            )
                            .on_hover_text(&icc_tooltip);
                        });
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        if ui
                            .button(tr("Load Printer .icc..."))
                            .on_hover_text(tr(
                                "Convert print sheets to a custom printer/paper ICC profile",
                            ))
                            .clicked()
                        {
                            action.pick_print_icc = true;
                        }
                        if ui
                            .add_enabled(
                                state.printer_icc_path.is_some(),
                                egui::Button::new(tr("Clear")),
                            )
                            .on_hover_text(tr("Clear custom printer ICC profile"))
                            .clicked()
                        {
                            action.clear_print_icc = true;
                        }
                    });

                    ui.add_space(10.0);
                    ui.separator();
                    ui.add_space(8.0);

                    egui::Frame::new()
                        .fill(theme::BG_SURFACE)
                        .corner_radius(CornerRadius::same(6))
                        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                        .inner_margin(Margin::same(8))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.label(
                                RichText::new(format!(
                                    "{w_in:.2}\" x {h_in:.2}\"  @  {} DPI",
                                    state.dpi
                                ))
                                .monospace()
                                .size(10.5)
                                .color(theme::TEXT_PRIMARY),
                            );
                            ui.label(
                                RichText::new(tr_format!(
                                    "Output: {0} x {1} px  |  {2} page(s)",
                                    px_w,
                                    px_h,
                                    page_count
                                ))
                                .monospace()
                                .size(10.0)
                                .color(theme::TEXT_MUTED),
                            );
                        });

                    ui.add_space(12.0);
                    let row_gap = 6.0;
                    let half_w = ((ui.available_width() - row_gap) * 0.5).max(80.0);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = row_gap;
                        let os_print_btn = egui::Button::new(
                            RichText::new(tr("Print... (OS Dialog)"))
                                .size(11.0)
                                .strong()
                                .color(Color32::WHITE),
                        )
                        .fill(theme::ACCENT_INDIGO)
                        .stroke(Stroke::new(1.0, theme::ACCENT_INDIGO_HOVER))
                        .min_size(vec2(half_w, 30.0));
                        if ui
                            .add(os_print_btn)
                            .on_hover_text(tr("Open the native OS Print dialog for this sheet"))
                            .clicked()
                        {
                            action.print_via_os_dialog = true;
                        }

                        let direct_print_btn = egui::Button::new(
                            RichText::new(tr("Print Direct"))
                                .size(11.0)
                                .strong()
                                .color(Color32::WHITE),
                        )
                        .fill(theme::BG_CONTROL)
                        .stroke(Stroke::new(1.0, theme::ACCENT_INDIGO))
                        .min_size(vec2(half_w, 30.0));
                        if ui
                            .add(direct_print_btn)
                            .on_hover_text(tr(
                                "Send rendered sheet directly to the default OS printer",
                            ))
                            .clicked()
                        {
                            action.print_direct_to_printer = true;
                        }
                    });

                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = row_gap;
                        let pdf_btn = egui::Button::new(
                            RichText::new(tr("Export Print PDF..."))
                                .size(11.0)
                                .strong()
                                .color(Color32::WHITE),
                        )
                        .fill(theme::BG_CONTROL)
                        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                        .min_size(vec2(half_w, 28.0));
                        if ui.add(pdf_btn).clicked() {
                            action.export_print_pdf = true;
                        }

                        let tiff_btn = egui::Button::new(
                            RichText::new(tr("Export Sheet TIFF..."))
                                .size(11.0)
                                .strong()
                                .color(Color32::WHITE),
                        )
                        .fill(theme::BG_CONTROL)
                        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                        .min_size(vec2(half_w, 28.0));
                        if ui.add(tiff_btn).clicked() {
                            action.export_print_tiff = true;
                        }
                    });
                });
        });

    // ── Center Darkroom Sheet Preview ────────────────────────────────────────
    egui::CentralPanel::default()
        .frame(
            egui::Frame::new()
                .fill(theme::BG_CANVAS)
                .inner_margin(Margin::same(20)),
        )
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(tr("PRINT PREVIEW"))
                        .strong()
                        .size(12.0)
                        .color(Color32::WHITE),
                );
                ui.separator();
                ui.label(
                    RichText::new(tr_format!(
                        "{0} | {1} | {2} photo(s)",
                        tr(state.layout.label()),
                        tr(state.paper.label()),
                        entries.len()
                    ))
                    .size(11.5)
                    .color(theme::TEXT_MUTED),
                );
            });
            ui.add_space(10.0);

            let stage_size = ui.available_size().max(vec2(120.0, 120.0));
            let (stage_rect, _) = ui.allocate_exact_size(stage_size, Sense::hover());
            let painter = ui.painter_at(stage_rect);

            let paper_rect = fit_rect_preserving_aspect(stage_rect.shrink(16.0), vec2(w_in, h_in));

            // Subtle multi-step drop shadow behind the white paper sheet
            for (offset, alpha) in [(vec2(0.0, 8.0), 45u8), (vec2(0.0, 3.0), 90u8)] {
                painter.rect_filled(
                    paper_rect.translate(offset).expand(2.0),
                    CornerRadius::same(2),
                    Color32::from_black_alpha(alpha),
                );
            }
            painter.rect_filled(paper_rect, CornerRadius::same(1), Color32::WHITE);
            painter.rect_stroke(
                paper_rect,
                CornerRadius::same(1),
                Stroke::new(1.0, Color32::from_gray(205)),
                StrokeKind::Inside,
            );

            // Margin guides
            let mx = (state.margin_inches / w_in).clamp(0.0, 0.35) * paper_rect.width();
            let my = (state.margin_inches / h_in).clamp(0.0, 0.35) * paper_rect.height();
            let content_rect = Rect::from_min_max(
                pos2(paper_rect.left() + mx, paper_rect.top() + my),
                pos2(paper_rect.right() - mx, paper_rect.bottom() - my),
            );
            painter.rect_stroke(
                content_rect,
                CornerRadius::ZERO,
                Stroke::new(0.75, Color32::from_rgba_unmultiplied(150, 160, 185, 110)),
                StrokeKind::Inside,
            );

            // Optional sheet header
            let mut grid_rect = content_rect;
            if !state.title_text.trim().is_empty() {
                let header_h = (paper_rect.height() * 0.065).clamp(16.0, 32.0);
                let title_rect = Rect::from_min_max(
                    content_rect.min,
                    pos2(content_rect.right(), content_rect.top() + header_h),
                );
                painter.text(
                    title_rect.center(),
                    Align2::CENTER_CENTER,
                    state.title_text.trim(),
                    FontId::proportional((header_h * 0.52).clamp(10.0, 16.0)),
                    Color32::from_gray(42),
                );
                grid_rect = Rect::from_min_max(
                    pos2(content_rect.left(), title_rect.bottom() + 4.0),
                    content_rect.max,
                );
            }

            // Optional identity plate / watermark in the bottom-right footer
            if !state.identity_plate.trim().is_empty() {
                let footer_h = (paper_rect.height() * 0.045).clamp(13.0, 24.0);
                let footer_top = (content_rect.bottom() - footer_h).max(grid_rect.top() + 8.0);
                let footer_rect =
                    Rect::from_min_max(pos2(content_rect.left(), footer_top), content_rect.max);
                grid_rect = Rect::from_min_max(
                    grid_rect.min,
                    pos2(
                        grid_rect.right(),
                        (footer_rect.top() - 4.0).max(grid_rect.top() + 8.0),
                    ),
                );
                painter.text(
                    pos2(footer_rect.right() - 2.0, footer_rect.center().y),
                    Align2::RIGHT_CENTER,
                    state.identity_plate.trim(),
                    FontId::proportional((footer_h * 0.62).clamp(9.0, 13.0)),
                    Color32::from_gray(88),
                );
            }

            // Determine preview entries for page 1
            let preview_slots = resolve_print_preview_entries(state.layout, entries, selected);
            let (cols, rows) = state.layout.grid_dims();
            let gap = (paper_rect.width().min(paper_rect.height()) * 0.022).clamp(4.0, 16.0);
            let cell_w = ((grid_rect.width() - gap * (cols.saturating_sub(1) as f32))
                / cols as f32)
                .max(8.0);
            let cell_h = ((grid_rect.height() - gap * (rows.saturating_sub(1) as f32))
                / rows as f32)
                .max(8.0);

            for row in 0..rows {
                for col in 0..cols {
                    let slot_idx = row * cols + col;
                    let cell_min = pos2(
                        grid_rect.left() + col as f32 * (cell_w + gap),
                        grid_rect.top() + row as f32 * (cell_h + gap),
                    );
                    let cell_rect = Rect::from_min_size(cell_min, vec2(cell_w, cell_h));

                    let caption_h = if state.show_filenames {
                        (cell_h * 0.12).clamp(11.0, 18.0)
                    } else {
                        0.0
                    };
                    let photo_area = Rect::from_min_max(
                        cell_rect.min,
                        pos2(
                            cell_rect.right(),
                            (cell_rect.bottom() - caption_h).max(cell_rect.top() + 4.0),
                        ),
                    );

                    let Some(entry) = preview_slots.get(slot_idx).copied().flatten() else {
                        painter.rect_stroke(
                            photo_area,
                            CornerRadius::ZERO,
                            Stroke::new(0.75, Color32::from_gray(224)),
                            StrokeKind::Inside,
                        );
                        continue;
                    };

                    let inner_area = match state.border {
                        PrintBorder::WhiteMat => {
                            let mat = (photo_area.width().min(photo_area.height()) * 0.08)
                                .clamp(3.0, 14.0);
                            painter.rect_filled(
                                photo_area,
                                CornerRadius::ZERO,
                                Color32::from_gray(247),
                            );
                            painter.rect_stroke(
                                photo_area,
                                CornerRadius::ZERO,
                                Stroke::new(0.9, Color32::from_gray(195)),
                                StrokeKind::Inside,
                            );
                            photo_area.shrink(mat)
                        }
                        PrintBorder::None | PrintBorder::Hairline => photo_area,
                    };

                    if let Some(tex) = thumbs.get_or_request(&entry.path, cache, &ctx) {
                        let drawn_rect = if state.crop_to_fill {
                            let uv = cover_crop_uv(tex.resolution_vec2(), inner_area.size());
                            painter.image(tex.id(), inner_area, uv, Color32::WHITE);
                            inner_area
                        } else {
                            let fitted =
                                fit_rect_preserving_aspect(inner_area, tex.resolution_vec2());
                            painter.image(tex.id(), fitted, UV_FULL, Color32::WHITE);
                            fitted
                        };
                        match state.border {
                            PrintBorder::Hairline => {
                                painter.rect_stroke(
                                    drawn_rect,
                                    CornerRadius::ZERO,
                                    Stroke::new(1.0, Color32::from_gray(48)),
                                    StrokeKind::Outside,
                                );
                            }
                            PrintBorder::WhiteMat => {
                                painter.rect_stroke(
                                    drawn_rect,
                                    CornerRadius::ZERO,
                                    Stroke::new(0.8, Color32::from_gray(165)),
                                    StrokeKind::Outside,
                                );
                            }
                            PrintBorder::None => {}
                        }
                    } else {
                        painter.rect_filled(
                            inner_area,
                            CornerRadius::ZERO,
                            Color32::from_gray(232),
                        );
                        painter.text(
                            inner_area.center(),
                            Align2::CENTER_CENTER,
                            truncate_label(&entry.file_name, 14),
                            FontId::proportional(9.5),
                            Color32::from_gray(110),
                        );
                    }

                    if state.show_filenames && caption_h > 0.0 {
                        let cap_rect = Rect::from_min_max(
                            pos2(cell_rect.left(), photo_area.bottom()),
                            cell_rect.max,
                        );
                        painter.text(
                            cap_rect.center(),
                            Align2::CENTER_CENTER,
                            truncate_label(&entry.file_name, 22),
                            FontId::proportional((caption_h * 0.68).clamp(8.0, 11.5)),
                            Color32::from_gray(72),
                        );
                    }
                }
            }
        });

    action
}

fn resolve_print_preview_entries<'a>(
    layout: PrintLayout,
    entries: &'a [CatalogEntry],
    selected: Option<&Path>,
) -> Vec<Option<&'a CatalogEntry>> {
    let count = layout.cells_per_page();
    if entries.is_empty() {
        return vec![None; count];
    }
    match layout {
        PrintLayout::SingleImage => {
            let chosen = selected
                .and_then(|s| entries.iter().find(|e| e.path == s))
                .or_else(|| entries.first());
            vec![chosen]
        }
        PrintLayout::PicturePackage2Up => {
            if entries.len() == 1 {
                vec![Some(&entries[0]), Some(&entries[0])]
            } else {
                let first = selected
                    .and_then(|s| entries.iter().find(|e| e.path == s))
                    .unwrap_or(&entries[0]);
                let second = entries
                    .iter()
                    .find(|e| e.path != first.path)
                    .unwrap_or(first);
                vec![Some(first), Some(second)]
            }
        }
        PrintLayout::Contact2x2 | PrintLayout::Contact3x3 | PrintLayout::Contact4x4 => {
            (0..count).map(|i| entries.get(i)).collect()
        }
    }
}

fn print_pixel_dimensions(state: &PrintViewState) -> (u32, u32) {
    let (w_in, h_in) = state.effective_paper_inches();
    let dpi = state.dpi.clamp(72, 600) as f32;
    let raw_w = (w_in * dpi).round().max(64.0);
    let raw_h = (h_in * dpi).round().max(64.0);
    let long_edge = raw_w.max(raw_h);
    if long_edge > MAX_PRINT_EXPORT_LONG_EDGE as f32 {
        let scale = MAX_PRINT_EXPORT_LONG_EDGE as f32 / long_edge;
        (
            (raw_w * scale).round().max(64.0) as u32,
            (raw_h * scale).round().max(64.0) as u32,
        )
    } else {
        (raw_w as u32, raw_h as u32)
    }
}

/// Callback signature for loading or GPU-developing a photo to RGBA8 at `max_edge`.
pub type PhotoRgbaLoader<'a> = &'a mut dyn FnMut(&Path, u32) -> Option<(u32, u32, Vec<u8>)>;

/// Composes a single print sheet into an RGBA8 buffer `(width, height, rgba)` with
/// Lanczos3-fitted photos and optional hairline or gallery white mat borders.
#[cfg(test)]
pub fn compose_print_sheet_rgba(
    state: &PrintViewState,
    entries: &[CatalogEntry],
) -> (u32, u32, Vec<u8>) {
    compose_print_sheet_rgba_with_loader(state, entries, &mut load_photo_rgba8)
}

/// Composes a single print sheet into an RGBA8 buffer `(width, height, rgba)` using a
/// caller-provided photo loader `(path, max_edge) -> Option<(width, height, rgba8)>`
/// (e.g., GPU-developed full-pipeline renders with fallback to thumbnail decoding).
pub fn compose_print_sheet_rgba_with_loader(
    state: &PrintViewState,
    entries: &[CatalogEntry],
    loader: PhotoRgbaLoader<'_>,
) -> (u32, u32, Vec<u8>) {
    let (page_w, page_h) = print_pixel_dimensions(state);
    let (w_in, h_in) = state.effective_paper_inches();
    let mut canvas = vec![255u8; (page_w as usize) * (page_h as usize) * 4];

    let margin_x = ((state.margin_inches / w_in).clamp(0.0, 0.35) * page_w as f32).round() as u32;
    let margin_y = ((state.margin_inches / h_in).clamp(0.0, 0.35) * page_h as f32).round() as u32;
    let header_h = if state.title_text.trim().is_empty() {
        0
    } else {
        ((page_h as f32) * 0.055).round() as u32
    };

    let content_x0 = margin_x.min(page_w / 3);
    let content_y0 = (margin_y + header_h).min(page_h / 2);
    let content_x1 = page_w.saturating_sub(margin_x).max(content_x0 + 16);
    let content_y1 = page_h.saturating_sub(margin_y).max(content_y0 + 16);

    let (cols, rows) = state.layout.grid_dims();
    let gap = ((page_w.min(page_h) as f32) * 0.022).round().max(4.0) as u32;
    let total_gap_x = gap * (cols.saturating_sub(1) as u32);
    let total_gap_y = gap * (rows.saturating_sub(1) as u32);
    let cell_w = content_x1
        .saturating_sub(content_x0)
        .saturating_sub(total_gap_x)
        / (cols as u32).max(1);
    let cell_h = content_y1
        .saturating_sub(content_y0)
        .saturating_sub(total_gap_y)
        / (rows as u32).max(1);

    let slot_paths: Vec<Option<&Path>> =
        if state.layout == PrintLayout::PicturePackage2Up && entries.len() == 1 {
            vec![
                Some(entries[0].path.as_path()),
                Some(entries[0].path.as_path()),
            ]
        } else {
            (0..state.layout.cells_per_page())
                .map(|i| entries.get(i).map(|e| e.path.as_path()))
                .collect()
        };

    for row in 0..rows {
        for col in 0..cols {
            let slot_idx = row * cols + col;
            let Some(Some(path)) = slot_paths.get(slot_idx) else {
                continue;
            };
            let cx = content_x0 + (col as u32) * (cell_w + gap);
            let cy = content_y0 + (row as u32) * (cell_h + gap);
            if cell_w < 8 || cell_h < 8 {
                continue;
            }

            let (inner_x, inner_y, inner_w, inner_h) = match state.border {
                PrintBorder::WhiteMat => {
                    let mat = ((cell_w.min(cell_h) as f32) * 0.08)
                        .round()
                        .clamp(4.0, 48.0) as u32;
                    fill_rect_rgba(
                        &mut canvas,
                        page_w,
                        page_h,
                        cx,
                        cy,
                        cell_w,
                        cell_h,
                        [246, 246, 246, 255],
                    );
                    stroke_rect_rgba(
                        &mut canvas,
                        page_w,
                        page_h,
                        cx,
                        cy,
                        cell_w,
                        cell_h,
                        2,
                        [195, 195, 195, 255],
                    );
                    (
                        cx + mat,
                        cy + mat,
                        cell_w.saturating_sub(mat * 2).max(4),
                        cell_h.saturating_sub(mat * 2).max(4),
                    )
                }
                PrintBorder::None | PrintBorder::Hairline => (cx, cy, cell_w, cell_h),
            };

            let max_edge = inner_w.max(inner_h).clamp(64, MAX_PRINT_EXPORT_LONG_EDGE);
            if let Some((src_w, src_h, src_rgba)) = loader(path, max_edge) {
                let (ox, oy, draw_w, draw_h) = if state.crop_to_fill {
                    let (crop_w, crop_h, cropped) =
                        center_crop_to_aspect_rgba8(&src_rgba, src_w, src_h, inner_w, inner_h);
                    let resized = resize_rgba8_lanczos3(&cropped, crop_w, crop_h, inner_w, inner_h);
                    blit_rgba8(
                        &mut canvas,
                        page_w,
                        page_h,
                        &resized,
                        inner_w,
                        inner_h,
                        inner_x,
                        inner_y,
                    );
                    (inner_x, inner_y, inner_w, inner_h)
                } else {
                    let (fit_w, fit_h) = fit_dims_preserving_aspect(src_w, src_h, inner_w, inner_h);
                    let resized = resize_rgba8_lanczos3(&src_rgba, src_w, src_h, fit_w, fit_h);
                    let ox = inner_x + (inner_w.saturating_sub(fit_w)) / 2;
                    let oy = inner_y + (inner_h.saturating_sub(fit_h)) / 2;
                    blit_rgba8(&mut canvas, page_w, page_h, &resized, fit_w, fit_h, ox, oy);
                    (ox, oy, fit_w, fit_h)
                };
                match state.border {
                    PrintBorder::Hairline => {
                        stroke_rect_rgba(
                            &mut canvas,
                            page_w,
                            page_h,
                            ox,
                            oy,
                            draw_w,
                            draw_h,
                            2,
                            [42, 42, 46, 255],
                        );
                    }
                    PrintBorder::WhiteMat => {
                        stroke_rect_rgba(
                            &mut canvas,
                            page_w,
                            page_h,
                            ox,
                            oy,
                            draw_w,
                            draw_h,
                            1,
                            [165, 165, 170, 255],
                        );
                    }
                    PrintBorder::None => {}
                }
            } else {
                fill_rect_rgba(
                    &mut canvas,
                    page_w,
                    page_h,
                    inner_x,
                    inner_y,
                    inner_w,
                    inner_h,
                    [232, 232, 236, 255],
                );
                stroke_rect_rgba(
                    &mut canvas,
                    page_w,
                    page_h,
                    inner_x,
                    inner_y,
                    inner_w,
                    inner_h,
                    1,
                    [180, 180, 188, 255],
                );
            }
        }
    }

    (page_w, page_h, canvas)
}

/// Renders all print pages for `entries` at `(w_in * dpi, h_in * dpi)` (clamped to `2400px`
/// long edge) with Lanczos3-fitted photos, encodes baseline JPEGs, and writes a valid
/// multi-page PDF via `rawr_export::write_multipage_pdf`.
#[cfg(test)]
pub fn compose_print_pages_pdf(
    state: &PrintViewState,
    entries: &[CatalogEntry],
    output_path: &Path,
) -> Result<usize, String> {
    compose_print_pages_pdf_with_loader(state, entries, output_path, &mut load_photo_rgba8)
}

/// Renders all print pages for `entries` using a custom photo loader callback and writes
/// a multi-page PDF via `rawr_export::write_multipage_pdf`.
pub fn compose_print_pages_pdf_with_loader(
    state: &PrintViewState,
    entries: &[CatalogEntry],
    output_path: &Path,
    loader: PhotoRgbaLoader<'_>,
) -> Result<usize, String> {
    if entries.is_empty() {
        return Err(tr("No photos available to export print PDF").to_owned());
    }
    let (w_in, h_in) = state.effective_paper_inches();
    let width_pt = w_in * 72.0;
    let height_pt = h_in * 72.0;
    let per_page = state.layout.cells_per_page().max(1);

    let mut pdf_pages = Vec::new();
    for page_slice in entries.chunks(per_page) {
        let (img_w, img_h, rgba) = compose_print_sheet_rgba_with_loader(state, page_slice, loader);
        let jpeg_bytes = encode_rgba8_to_jpeg(img_w, img_h, &rgba, 92)?;
        pdf_pages.push(PdfPageImage {
            width_pt,
            height_pt,
            jpeg_bytes,
            img_w,
            img_h,
        });
    }

    let doc_title = if state.title_text.trim().is_empty() {
        "rawr Print Sheet"
    } else {
        state.title_text.trim()
    };
    write_multipage_pdf(&pdf_pages, doc_title, output_path)
        .map_err(|e| tr_format!("Failed to write print PDF: {0}", e))?;
    Ok(pdf_pages.len())
}

/// Exports the first print sheet directly to an 8-bit sRGB TIFF at `output_path`.
#[cfg(test)]
pub fn export_print_sheet_tiff(
    state: &PrintViewState,
    entries: &[CatalogEntry],
    output_path: &Path,
) -> Result<(), String> {
    export_print_sheet_tiff_with_loader(state, entries, output_path, &mut load_photo_rgba8)
}

/// Exports the first print sheet directly to an 8-bit sRGB TIFF at `output_path` using a
/// custom photo loader callback.
pub fn export_print_sheet_tiff_with_loader(
    state: &PrintViewState,
    entries: &[CatalogEntry],
    output_path: &Path,
    loader: PhotoRgbaLoader<'_>,
) -> Result<(), String> {
    if entries.is_empty() {
        return Err(tr("No photos available to export print TIFF").to_owned());
    }
    let (w, h, rgba) = compose_print_sheet_rgba_with_loader(state, entries, loader);
    let rgba16_srgb: Vec<u16> = rgba.iter().map(|&b| u16::from(b) * 257).collect();
    let buf = RenderedImageBuffer {
        width: w,
        height: h,
        rgba16_srgb,
    };
    let parent = output_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let stem = output_path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("print_sheet");
    let settings = ExportSettings {
        format: ExportFormat::Tiff8,
        jpeg_quality: 92,
        color_space: OutputColorSpace::Srgb,
        resize: ResizeMode::Original,
        sharpening: OutputSharpening::MattePaper,
        metadata_policy: MetadataPolicy::StripAll,
        output_dir: parent.to_path_buf(),
        filename_template: stem.to_owned(),
        embed_icc: true,
        watermark: WatermarkSettings::default(),
    };
    let written = export_rendered_image(&buf, stem, 1, &settings)
        .map_err(|e| tr_format!("Failed to export print TIFF: {0}", e))?;
    if written != output_path {
        if output_path.exists() {
            let _ = std::fs::remove_file(output_path);
        }
        std::fs::rename(&written, output_path)
            .map_err(|e| tr_format!("Failed to finalize print TIFF path: {0}", e))?;
    }
    Ok(())
}

// ══════════════════════════════════════════════════════════════════════════════
// 4. Book Module
// ══════════════════════════════════════════════════════════════════════════════

/// Page layout preset for an individual photo book page.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BookPageLayout {
    #[default]
    FullBleedCover,
    SingleWithCaption,
    TwoUpSideBySide,
    FourUpGrid,
}

impl BookPageLayout {
    pub const ALL: [Self; 4] = [
        Self::FullBleedCover,
        Self::SingleWithCaption,
        Self::TwoUpSideBySide,
        Self::FourUpGrid,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::FullBleedCover => "Full-Bleed Cover",
            Self::SingleWithCaption => "Single + Caption",
            Self::TwoUpSideBySide => "Two-Up Side by Side",
            Self::FourUpGrid => "Four-Up Grid",
        }
    }

    pub fn slot_count(self) -> usize {
        match self {
            Self::FullBleedCover | Self::SingleWithCaption => 1,
            Self::TwoUpSideBySide => 2,
            Self::FourUpGrid => 4,
        }
    }
}

/// Paper stock background palette for photo book pages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BookPaperTheme {
    #[default]
    White,
    WarmCream,
    DarkroomCharcoal,
}

impl BookPaperTheme {
    pub const ALL: [Self; 3] = [Self::White, Self::WarmCream, Self::DarkroomCharcoal];

    pub fn label(self) -> &'static str {
        match self {
            Self::White => "Archival White",
            Self::WarmCream => "Warm Cream",
            Self::DarkroomCharcoal => "Darkroom Charcoal",
        }
    }

    pub fn bg_rgb(self) -> [u8; 3] {
        match self {
            Self::White => [252, 252, 252],
            Self::WarmCream => [246, 240, 228],
            Self::DarkroomCharcoal => [24, 24, 28],
        }
    }

    fn text_color(self) -> Color32 {
        match self {
            Self::White | Self::WarmCream => Color32::from_gray(44),
            Self::DarkroomCharcoal => Color32::from_gray(224),
        }
    }

    fn keyline_rgb(self) -> [u8; 4] {
        match self {
            Self::White | Self::WarmCream => [186, 184, 178, 255],
            Self::DarkroomCharcoal => [64, 64, 72, 255],
        }
    }
}

/// Single page inside a `BookViewState`.
#[derive(Debug, Clone)]
pub struct BookPage {
    pub layout: BookPageLayout,
    pub photo_paths: Vec<PathBuf>,
    pub caption: String,
}

/// State for the Photo Book builder module.
#[derive(Debug, Clone)]
pub struct BookViewState {
    pub title: String,
    pub subtitle: String,
    pub paper_theme: BookPaperTheme,
    pub pages: Vec<BookPage>,
    pub active_page: usize,
    pub page_w_in: f32,
    pub page_h_in: f32,
}

impl Default for BookViewState {
    fn default() -> Self {
        Self {
            title: "Photo Book".to_owned(),
            subtitle: String::new(),
            paper_theme: BookPaperTheme::White,
            pages: Vec::new(),
            active_page: 0,
            page_w_in: 10.0,
            page_h_in: 8.0,
        }
    }
}

impl BookViewState {
    /// Automatically populates a cover plus balanced interior pages from `entries` when empty.
    pub fn populate_from_entries_if_empty(&mut self, entries: &[CatalogEntry]) {
        if !self.pages.is_empty() {
            return;
        }
        let photo_entries: Vec<&CatalogEntry> = entries.iter().filter(|e| !e.is_video).collect();
        let source: Vec<&CatalogEntry> = if photo_entries.is_empty() {
            entries.iter().collect()
        } else {
            photo_entries
        };

        if source.is_empty() {
            self.pages.push(BookPage {
                layout: BookPageLayout::FullBleedCover,
                photo_paths: Vec::new(),
                caption: self.title.clone(),
            });
            self.active_page = 0;
            return;
        }

        // Cover page
        self.pages.push(BookPage {
            layout: BookPageLayout::FullBleedCover,
            photo_paths: vec![source[0].path.clone()],
            caption: self.title.clone(),
        });

        // Interior pages
        let mut cursor = 1usize;
        let mut page_idx = 0usize;
        while cursor < source.len() {
            let remaining = source.len() - cursor;
            let (layout, take_n) = if remaining == 1 {
                (BookPageLayout::SingleWithCaption, 1)
            } else if remaining >= 4 && page_idx % 2 == 1 {
                (BookPageLayout::FourUpGrid, 4)
            } else {
                (BookPageLayout::TwoUpSideBySide, 2.min(remaining))
            };
            let slice = &source[cursor..cursor + take_n];
            let caption = slice
                .first()
                .and_then(|e| e.title.clone().or_else(|| e.caption.clone()))
                .unwrap_or_default();
            self.pages.push(BookPage {
                layout,
                photo_paths: slice.iter().map(|e| e.path.clone()).collect(),
                caption,
            });
            cursor += take_n;
            page_idx += 1;
        }
        self.active_page = 0;
    }
}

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

fn book_page_slot_rects(page_rect: Rect, layout: BookPageLayout) -> Vec<Rect> {
    let w = page_rect.width();
    let h = page_rect.height();
    let pad = (w.min(h) * 0.075).clamp(8.0, 42.0);
    let bottom_caption = (h * 0.095).clamp(14.0, 48.0);
    let inner = Rect::from_min_max(
        pos2(page_rect.left() + pad, page_rect.top() + pad),
        pos2(
            page_rect.right() - pad,
            (page_rect.bottom() - bottom_caption).max(page_rect.top() + pad + 8.0),
        ),
    );
    let gap = (w.min(h) * 0.032).clamp(6.0, 20.0);

    match layout {
        BookPageLayout::FullBleedCover => vec![page_rect],
        BookPageLayout::SingleWithCaption => vec![inner],
        BookPageLayout::TwoUpSideBySide => {
            let cw = ((inner.width() - gap) * 0.5).max(8.0);
            vec![
                Rect::from_min_size(inner.min, vec2(cw, inner.height())),
                Rect::from_min_size(
                    pos2(inner.left() + cw + gap, inner.top()),
                    vec2(cw, inner.height()),
                ),
            ]
        }
        BookPageLayout::FourUpGrid => {
            let cw = ((inner.width() - gap) * 0.5).max(8.0);
            let ch = ((inner.height() - gap) * 0.5).max(8.0);
            vec![
                Rect::from_min_size(inner.min, vec2(cw, ch)),
                Rect::from_min_size(pos2(inner.left() + cw + gap, inner.top()), vec2(cw, ch)),
                Rect::from_min_size(pos2(inner.left(), inner.top() + ch + gap), vec2(cw, ch)),
                Rect::from_min_size(
                    pos2(inner.left() + cw + gap, inner.top() + ch + gap),
                    vec2(cw, ch),
                ),
            ]
        }
    }
}

/// Renders all pages of `state` into high-resolution JPEGs and writes a real multi-page
/// PDF document via `rawr_export::write_multipage_pdf`.
#[cfg(test)]
pub fn export_book_to_pdf(state: &BookViewState, output_path: &Path) -> Result<usize, String> {
    export_book_to_pdf_with_loader(state, output_path, &mut load_photo_rgba8)
}

/// Renders all pages of `state` into high-resolution JPEGs using a caller-provided photo
/// loader callback and writes a multi-page PDF via `rawr_export::write_multipage_pdf`.
pub fn export_book_to_pdf_with_loader(
    state: &BookViewState,
    output_path: &Path,
    loader: PhotoRgbaLoader<'_>,
) -> Result<usize, String> {
    if state.pages.is_empty() {
        return Err(tr("Photo book has zero pages to export").to_owned());
    }

    let w_in = state.page_w_in.clamp(2.0, 36.0);
    let h_in = state.page_h_in.clamp(2.0, 36.0);
    let width_pt = w_in * 72.0;
    let height_pt = h_in * 72.0;

    // Render book pages at 200 DPI clamped cleanly to MAX_PRINT_EXPORT_LONG_EDGE
    let raw_w = w_in * 200.0;
    let raw_h = h_in * 200.0;
    let scale = (MAX_PRINT_EXPORT_LONG_EDGE as f32 / raw_w.max(raw_h)).min(1.0);
    let page_w = (raw_w * scale).round().max(128.0) as u32;
    let page_h = (raw_h * scale).round().max(128.0) as u32;

    let [bg_r, bg_g, bg_b] = state.paper_theme.bg_rgb();
    let keyline = state.paper_theme.keyline_rgb();
    let page_rect = Rect::from_min_size(Pos2::ZERO, vec2(page_w as f32, page_h as f32));

    let mut pdf_pages = Vec::with_capacity(state.pages.len());

    for page in &state.pages {
        let mut canvas = Vec::with_capacity((page_w as usize) * (page_h as usize) * 4);
        for _ in 0..(page_w as usize * page_h as usize) {
            canvas.extend_from_slice(&[bg_r, bg_g, bg_b, 255]);
        }

        let slots = book_page_slot_rects(page_rect, page.layout);
        for (slot_idx, slot_rect) in slots.iter().enumerate() {
            let sx = slot_rect.left().round().max(0.0) as u32;
            let sy = slot_rect.top().round().max(0.0) as u32;
            let sw = slot_rect.width().round().max(4.0) as u32;
            let sh = slot_rect.height().round().max(4.0) as u32;

            let Some(path) = page.photo_paths.get(slot_idx) else {
                continue;
            };
            let max_edge = sw.max(sh).clamp(64, MAX_PRINT_EXPORT_LONG_EDGE);
            if let Some((src_w, src_h, src_rgba)) = loader(path, max_edge) {
                if page.layout == BookPageLayout::FullBleedCover {
                    // Center-crop source to fill full bleed cleanly
                    let (crop_w, crop_h, cropped) =
                        center_crop_to_aspect_rgba8(&src_rgba, src_w, src_h, sw, sh);
                    let resized = resize_rgba8_lanczos3(&cropped, crop_w, crop_h, sw, sh);
                    blit_rgba8(&mut canvas, page_w, page_h, &resized, sw, sh, sx, sy);
                } else {
                    let (fit_w, fit_h) = fit_dims_preserving_aspect(src_w, src_h, sw, sh);
                    let resized = resize_rgba8_lanczos3(&src_rgba, src_w, src_h, fit_w, fit_h);
                    let ox = sx + (sw.saturating_sub(fit_w)) / 2;
                    let oy = sy + (sh.saturating_sub(fit_h)) / 2;
                    blit_rgba8(&mut canvas, page_w, page_h, &resized, fit_w, fit_h, ox, oy);
                    stroke_rect_rgba(
                        &mut canvas,
                        page_w,
                        page_h,
                        ox,
                        oy,
                        fit_w,
                        fit_h,
                        1,
                        keyline,
                    );
                }
            } else {
                stroke_rect_rgba(&mut canvas, page_w, page_h, sx, sy, sw, sh, 2, keyline);
            }
        }

        let jpeg_bytes = encode_rgba8_to_jpeg(page_w, page_h, &canvas, 92)?;
        pdf_pages.push(PdfPageImage {
            width_pt,
            height_pt,
            jpeg_bytes,
            img_w: page_w,
            img_h: page_h,
        });
    }

    let doc_title = if state.title.trim().is_empty() {
        "Photo Book"
    } else {
        state.title.trim()
    };
    write_multipage_pdf(&pdf_pages, doc_title, output_path)
        .map_err(|e| tr_format!("Failed to write book PDF: {0}", e))?;
    Ok(pdf_pages.len())
}

// ══════════════════════════════════════════════════════════════════════════════
// 5. Slideshow Module
// ══════════════════════════════════════════════════════════════════════════════

/// Playback state for the full-canvas Slideshow presentation module.
#[derive(Debug, Clone)]
pub struct SlideshowState {
    pub playing: bool,
    pub current_index: usize,
    pub duration_secs: f32,
    pub ken_burns: bool,
    pub show_overlay: bool,
    pub loop_playback: bool,
    pub last_advance_secs: f64,
    pub exporting_mp4: bool,
    /// When `true`, a modal dialog is open and Slideshow hotkeys are suppressed.
    pub modal_open: bool,
}

impl Default for SlideshowState {
    fn default() -> Self {
        Self {
            playing: true,
            current_index: 0,
            duration_secs: 4.0,
            ken_burns: true,
            show_overlay: true,
            loop_playback: true,
            last_advance_secs: 0.0,
            exporting_mp4: false,
            modal_open: false,
        }
    }
}

/// Renders the Slideshow module: pure black canvas, Ken Burns motion + fade-in,
/// metadata overlay, and sleek floating bottom playback HUD.
pub fn render_slideshow_view(
    ui: &mut Ui,
    state: &mut SlideshowState,
    entries: &[CatalogEntry],
    thumbs: &mut ThumbnailTextureStore,
    cache: &ThumbnailCache,
) -> ModulesAction {
    let mut action = ModulesAction::default();
    let ctx = ui.ctx().clone();
    let now = ctx.input(|i| i.time);

    if state.last_advance_secs <= 0.0 || now < state.last_advance_secs {
        state.last_advance_secs = now;
    }

    // Keyboard shortcuts (Escape exit, Space play/pause, Left/Right step),
    // suppressed whenever a modal dialog or text input is active.
    let allow_shortcuts = !state.modal_open && !ctx.egui_wants_keyboard_input();
    if allow_shortcuts && ctx.input(|i| i.key_pressed(Key::Escape)) {
        action.exit_slideshow = true;
    }
    if allow_shortcuts && ctx.input(|i| i.key_pressed(Key::Space)) {
        state.playing = !state.playing;
        state.last_advance_secs = now;
    }
    if !entries.is_empty() {
        state.current_index = state.current_index.min(entries.len() - 1);
        if allow_shortcuts && ctx.input(|i| i.key_pressed(Key::ArrowRight)) {
            advance_slideshow(state, entries.len(), 1, now);
        } else if allow_shortcuts && ctx.input(|i| i.key_pressed(Key::ArrowLeft)) {
            advance_slideshow(state, entries.len(), -1, now);
        }

        if state.playing {
            let dur = f64::from(state.duration_secs.clamp(0.5, 30.0));
            if now - state.last_advance_secs >= dur {
                if state.current_index + 1 < entries.len() {
                    state.current_index += 1;
                    state.last_advance_secs = now;
                } else if state.loop_playback {
                    state.current_index = 0;
                    state.last_advance_secs = now;
                } else {
                    state.playing = false;
                }
            }
            if state.playing {
                let elapsed = (now - state.last_advance_secs).max(0.0);
                if state.ken_burns || elapsed < 0.45 {
                    ctx.request_repaint_after(Duration::from_millis(33));
                } else {
                    let remaining = (dur - elapsed).max(0.05) as f32;
                    ctx.request_repaint_after(Duration::from_secs_f32(remaining));
                }
            }
        }
    }

    // Pure black full-canvas backdrop
    egui::CentralPanel::default()
        .frame(
            egui::Frame::new()
                .fill(Color32::BLACK)
                .inner_margin(Margin::ZERO),
        )
        .show(ui, |ui| {
            let canvas_rect = ui.available_rect_before_wrap();
            let painter = ui.painter_at(canvas_rect);
            painter.rect_filled(canvas_rect, CornerRadius::ZERO, Color32::BLACK);

            if entries.is_empty() {
                painter.text(
                    canvas_rect.center(),
                    Align2::CENTER_CENTER,
                    tr("No photos available for Slideshow"),
                    FontId::proportional(15.0),
                    theme::TEXT_MUTED,
                );
            } else {
                let idx = state.current_index.min(entries.len() - 1);
                let current = &entries[idx];

                // Pre-warm next slide thumbnail
                if entries.len() > 1 {
                    let next_idx = (idx + 1) % entries.len();
                    let _ = thumbs.get_or_request(&entries[next_idx].path, cache, &ctx);
                }

                let elapsed = (now - state.last_advance_secs).max(0.0) as f32;
                let dur = state.duration_secs.clamp(0.5, 30.0);
                let progress = (elapsed / dur).clamp(0.0, 1.0);
                let fade_alpha = (elapsed / 0.45).clamp(0.0, 1.0);
                let tint = Color32::from_rgba_unmultiplied(
                    255,
                    255,
                    255,
                    (fade_alpha * 255.0).round() as u8,
                );

                if let Some(tex) = thumbs.get_or_request(&current.path, cache, &ctx) {
                    let base_rect =
                        fit_rect_preserving_aspect(canvas_rect.shrink(24.0), tex.resolution_vec2());
                    let zoom = if state.ken_burns {
                        1.0 + 0.06 * progress
                    } else {
                        1.0
                    };
                    let zoomed_size = base_rect.size() * zoom;
                    let zoomed_rect = Rect::from_center_size(base_rect.center(), zoomed_size);
                    let clipped = painter.with_clip_rect(canvas_rect);
                    clipped.image(tex.id(), zoomed_rect, UV_FULL, tint);
                } else {
                    painter.text(
                        canvas_rect.center(),
                        Align2::CENTER_CENTER,
                        tr_format!("Loading {0}...", current.file_name),
                        FontId::proportional(13.0),
                        theme::TEXT_MUTED,
                    );
                }

                // Bottom-left metadata & star overlay
                if state.show_overlay {
                    let overlay_rect = Rect::from_min_size(
                        pos2(canvas_rect.left() + 20.0, canvas_rect.bottom() - 122.0),
                        vec2(300.0, 52.0),
                    );
                    painter.rect_filled(
                        overlay_rect,
                        CornerRadius::same(7),
                        Color32::from_rgba_unmultiplied(12, 12, 16, 185),
                    );
                    painter.rect_stroke(
                        overlay_rect,
                        CornerRadius::same(7),
                        Stroke::new(1.0, Color32::from_white_alpha(26)),
                        StrokeKind::Inside,
                    );
                    painter.text(
                        pos2(overlay_rect.left() + 12.0, overlay_rect.top() + 17.0),
                        Align2::LEFT_CENTER,
                        truncate_label(&current.file_name, 34),
                        FontId::proportional(12.5),
                        Color32::WHITE,
                    );
                    let stars = if current.rating > 0 {
                        "*".repeat(current.rating.min(5) as usize)
                    } else {
                        tr("Unrated").to_owned()
                    };
                    let star_col = if current.rating > 0 {
                        COLOR_STAR_ON
                    } else {
                        theme::TEXT_MUTED
                    };
                    painter.text(
                        pos2(overlay_rect.left() + 12.0, overlay_rect.top() + 36.0),
                        Align2::LEFT_CENTER,
                        stars,
                        FontId::monospace(12.0),
                        star_col,
                    );
                    painter.text(
                        pos2(overlay_rect.right() - 12.0, overlay_rect.top() + 36.0),
                        Align2::RIGHT_CENTER,
                        format!("{} / {}", idx + 1, entries.len()),
                        FontId::monospace(11.0),
                        theme::TEXT_MUTED,
                    );
                }
            }

            // Floating bottom HUD bar
            egui::Area::new(Id::unique("rawr_slideshow_hud"))
                .order(egui::Order::Foreground)
                .anchor(Align2::CENTER_BOTTOM, vec2(0.0, -18.0))
                .show(&ctx, |ui| {
                    egui::Frame::new()
                        .fill(Color32::from_rgba_unmultiplied(18, 18, 22, 225))
                        .corner_radius(CornerRadius::same(10))
                        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                        .inner_margin(Margin::symmetric(14, 8))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 6.0;
                                ui.spacing_mut().slider_width = 92.0;

                                if ui.button(tr("< Prev")).clicked() && !entries.is_empty() {
                                    advance_slideshow(state, entries.len(), -1, now);
                                }
                                let play_lbl = if state.playing {
                                    tr("Pause")
                                } else {
                                    tr("Play")
                                };
                                let play_btn = egui::Button::new(
                                    RichText::new(play_lbl).strong().color(Color32::WHITE),
                                )
                                .fill(theme::ACCENT_INDIGO);
                                if ui.add(play_btn).clicked() {
                                    state.playing = !state.playing;
                                    state.last_advance_secs = now;
                                }
                                if ui.button(tr("Next >")).clicked() && !entries.is_empty() {
                                    advance_slideshow(state, entries.len(), 1, now);
                                }

                                ui.separator();
                                ui.label(
                                    RichText::new(tr("Duration"))
                                        .size(11.0)
                                        .color(theme::TEXT_MUTED),
                                );
                                ui.add(
                                    egui::Slider::new(&mut state.duration_secs, 1.0..=15.0)
                                        .step_by(0.5)
                                        .suffix("s")
                                        .max_decimals(1),
                                );

                                ui.separator();
                                ui.checkbox(&mut state.ken_burns, "Ken Burns");
                                ui.checkbox(&mut state.show_overlay, tr("Photo info"));
                                ui.checkbox(&mut state.loop_playback, tr("Loop"));

                                ui.separator();
                                let export_lbl = if state.exporting_mp4 {
                                    tr("Exporting...")
                                } else {
                                    tr("Export MP4...")
                                };
                                let export_btn = egui::Button::new(
                                    RichText::new(export_lbl).size(11.5).color(Color32::WHITE),
                                )
                                .fill(theme::BG_CONTROL)
                                .stroke(Stroke::new(1.0, theme::ACCENT_INDIGO));
                                if ui
                                    .add_enabled(
                                        !state.exporting_mp4 && !entries.is_empty(),
                                        export_btn,
                                    )
                                    .on_hover_text(tr(
                                        "Export slideshow sequence as an H.264 MP4 video",
                                    ))
                                    .clicked()
                                {
                                    action.export_slideshow_mp4 = true;
                                }

                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new(tr("Exit"))
                                                .strong()
                                                .color(Color32::WHITE),
                                        )
                                        .fill(theme::BG_CONTROL),
                                    )
                                    .clicked()
                                {
                                    action.exit_slideshow = true;
                                }
                            });
                        });
                });
        });

    action
}

fn advance_slideshow(state: &mut SlideshowState, len: usize, delta: isize, now: f64) {
    if len == 0 {
        return;
    }
    let next = if delta >= 0 {
        (state.current_index + delta as usize) % len
    } else {
        (state.current_index + len - ((-delta) as usize % len)) % len
    };
    state.current_index = next;
    state.last_advance_secs = now;
}

// ══════════════════════════════════════════════════════════════════════════════
// 6. Video Clip Preview & Trim Panel + Tethered Capture HUD Bar
// ══════════════════════════════════════════════════════════════════════════════

/// Interactive playback, frame scrubbing, still capture, and graded export state
/// for the darkroom Video panel.
pub struct VideoPlayerState {
    pub loaded_path: Option<PathBuf>,
    pub probe: Option<rawr_platform::VideoProbeInfo>,
    pub current_time_sec: f32,
    pub playing: bool,
    pub last_step_time_sec: f64,
    pub frame_texture: Option<egui::TextureHandle>,
    pub exporting: bool,
    pub status_message: Option<String>,
    pub apply_develop_grade_on_export: bool,
}

impl std::fmt::Debug for VideoPlayerState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VideoPlayerState")
            .field("loaded_path", &self.loaded_path)
            .field("probe", &self.probe)
            .field("current_time_sec", &self.current_time_sec)
            .field("playing", &self.playing)
            .field("last_step_time_sec", &self.last_step_time_sec)
            .field("has_frame_texture", &self.frame_texture.is_some())
            .field("exporting", &self.exporting)
            .field("status_message", &self.status_message)
            .field(
                "apply_develop_grade_on_export",
                &self.apply_develop_grade_on_export,
            )
            .finish()
    }
}

impl Default for VideoPlayerState {
    fn default() -> Self {
        Self {
            loaded_path: None,
            probe: None,
            current_time_sec: 0.0,
            playing: false,
            last_step_time_sec: 0.0,
            frame_texture: None,
            exporting: false,
            status_message: None,
            apply_develop_grade_on_export: true,
        }
    }
}

/// Renders a darkroom video player card with decoded frame preview, scrubbing,
/// trim In/Out controls, still PNG capture, and LUT-graded MP4 export.
pub fn render_video_panel(
    ui: &mut Ui,
    entry: &CatalogEntry,
    trim_in: Option<f32>,
    trim_out: Option<f32>,
    video_state: &mut VideoPlayerState,
) -> ModulesAction {
    let mut action = ModulesAction::default();

    let probe_duration = video_state
        .probe
        .as_ref()
        .map(|p| p.duration_sec as f32)
        .filter(|d| d.is_finite() && *d > 0.0)
        .unwrap_or(0.0);
    let duration_max = if probe_duration > 0.0 {
        probe_duration
            .max(trim_out.unwrap_or(0.0))
            .max(trim_in.unwrap_or(0.0))
            .max(1.0)
    } else {
        trim_out
            .unwrap_or(60.0)
            .max(trim_in.unwrap_or(0.0))
            .max(1.0)
    };
    video_state.current_time_sec = video_state.current_time_sec.clamp(0.0, duration_max);

    egui::Frame::new()
        .fill(theme::BG_PANEL)
        .corner_radius(CornerRadius::same(10))
        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
        .inner_margin(Margin::same(16))
        .show(ui, |ui| {
            ui.set_max_width(640.0);

            // Header badge + filename + file size
            ui.horizontal(|ui| {
                egui::Frame::new()
                    .fill(theme::ACCENT_INDIGO)
                    .corner_radius(CornerRadius::same(4))
                    .inner_margin(Margin::symmetric(7, 3))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(tr("VIDEO CLIP"))
                                .size(10.5)
                                .strong()
                                .color(Color32::WHITE),
                        );
                    });
                ui.add_space(6.0);
                ui.add(
                    egui::Label::new(
                        RichText::new(&entry.file_name)
                            .size(13.5)
                            .strong()
                            .color(Color32::WHITE),
                    )
                    .truncate(),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(
                        RichText::new(format_file_size(entry.file_size))
                            .monospace()
                            .size(11.0)
                            .color(theme::TEXT_MUTED),
                    );
                });
            });

            ui.add_space(10.0);

            // 16:9 dark cinema stage with live decoded video frame or vector emblem + playhead bar
            let stage_w = ui.available_width().clamp(240.0, 608.0);
            let stage_h = (stage_w * 9.0 / 16.0).clamp(135.0, 342.0);
            let (stage_rect, stage_resp) =
                ui.allocate_exact_size(vec2(stage_w, stage_h), Sense::click());
            let painter = ui.painter();
            painter.rect_filled(stage_rect, CornerRadius::same(8), theme::BG_CANVAS);

            if let Some(tex) = &video_state.frame_texture {
                let frame_bounds = Rect::from_min_max(
                    pos2(stage_rect.left() + 2.0, stage_rect.top() + 2.0),
                    pos2(stage_rect.right() - 2.0, stage_rect.bottom() - 28.0),
                );
                let fitted = fit_rect_preserving_aspect(frame_bounds, tex.resolution_vec2());
                painter.image(tex.id(), fitted, UV_FULL, Color32::WHITE);

                // Subtle timecode badge in top-right corner
                let tc_text = format!(
                    "{:.1}s / {:.1}s",
                    video_state.current_time_sec, duration_max
                );
                let tc_rect = Rect::from_min_max(
                    pos2(stage_rect.right() - 108.0, stage_rect.top() + 8.0),
                    pos2(stage_rect.right() - 8.0, stage_rect.top() + 26.0),
                );
                painter.rect_filled(
                    tc_rect,
                    CornerRadius::same(4),
                    Color32::from_black_alpha(170),
                );
                painter.text(
                    tc_rect.center(),
                    Align2::CENTER_CENTER,
                    tc_text,
                    FontId::monospace(10.0),
                    Color32::WHITE,
                );
            } else {
                // Center circular play emblem painted cleanly with vector primitives
                let center = stage_rect.center() - vec2(0.0, 18.0);
                painter.circle_filled(
                    center,
                    26.0,
                    Color32::from_rgba_unmultiplied(99, 102, 241, 48),
                );
                painter.circle_stroke(center, 26.0, Stroke::new(1.6, theme::ACCENT_INDIGO_HOVER));
                let tri = vec![
                    pos2(center.x - 7.0, center.y - 10.0),
                    pos2(center.x + 11.0, center.y),
                    pos2(center.x - 7.0, center.y + 10.0),
                ];
                painter.add(Shape::convex_polygon(tri, Color32::WHITE, Stroke::NONE));

                let hint = video_state
                    .status_message
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or(tr("Probing video..."));
                painter.text(
                    center + vec2(0.0, 42.0),
                    Align2::CENTER_CENTER,
                    truncate_label(hint, 64),
                    FontId::proportional(11.5),
                    theme::TEXT_MUTED,
                );
            }

            painter.rect_stroke(
                stage_rect,
                CornerRadius::same(8),
                Stroke::new(1.0, theme::BORDER_HAIRLINE),
                StrokeKind::Inside,
            );

            // Timeline trim range + playhead indicator bar near bottom of stage
            let bar_rect = Rect::from_min_max(
                pos2(stage_rect.left() + 18.0, stage_rect.bottom() - 20.0),
                pos2(stage_rect.right() - 18.0, stage_rect.bottom() - 12.0),
            );
            painter.rect_filled(bar_rect, CornerRadius::same(3), theme::BG_SURFACE);
            let in_s = trim_in.unwrap_or(0.0).max(0.0);
            let out_s = trim_out.unwrap_or(duration_max).max(in_s);
            let t0 = (in_s / duration_max).clamp(0.0, 1.0);
            let t1 = if trim_out.is_some() {
                (out_s / duration_max).clamp(t0, 1.0)
            } else {
                1.0
            };
            let span_rect = Rect::from_min_max(
                pos2(bar_rect.left() + t0 * bar_rect.width(), bar_rect.top()),
                pos2(bar_rect.left() + t1 * bar_rect.width(), bar_rect.bottom()),
            );
            painter.rect_filled(span_rect, CornerRadius::same(3), theme::ACCENT_INDIGO);

            let playhead_frac = (video_state.current_time_sec / duration_max).clamp(0.0, 1.0);
            let playhead_x = bar_rect.left() + playhead_frac * bar_rect.width();
            painter.line_segment(
                [
                    pos2(playhead_x, bar_rect.top() - 3.0),
                    pos2(playhead_x, bar_rect.bottom() + 3.0),
                ],
                Stroke::new(2.0, Color32::WHITE),
            );

            if stage_resp.clicked() {
                video_state.playing = !video_state.playing;
            }

            // Probe metadata line
            if let Some(probe) = &video_state.probe {
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(format!(
                            "{}x{} | {:.2} fps | {} | {:.1}s",
                            probe.width, probe.height, probe.fps, probe.codec, probe.duration_sec
                        ))
                        .monospace()
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                    );
                    if let Some(date) = &entry.capture_date {
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.label(
                                RichText::new(format!("{}  {date}", tr("Captured")))
                                    .size(10.5)
                                    .color(theme::TEXT_MUTED),
                            );
                        });
                    }
                });
            }

            ui.add_space(8.0);

            // Playback & scrubbing controls directly below the stage
            ui.horizontal(|ui| {
                let play_label = if video_state.playing {
                    tr("Pause")
                } else {
                    tr("Play")
                };
                let play_btn = egui::Button::new(
                    RichText::new(play_label)
                        .size(11.5)
                        .strong()
                        .color(Color32::WHITE),
                )
                .fill(theme::ACCENT_INDIGO)
                .stroke(Stroke::new(1.0, theme::ACCENT_INDIGO_HOVER));
                if ui.add(play_btn).clicked() {
                    video_state.playing = !video_state.playing;
                }

                if ui.small_button("-1s").clicked() {
                    video_state.current_time_sec =
                        (video_state.current_time_sec - 1.0).clamp(0.0, duration_max);
                    action.seek_video_time =
                        Some((entry.path.clone(), video_state.current_time_sec));
                }
                if ui.small_button("+1s").clicked() {
                    video_state.current_time_sec =
                        (video_state.current_time_sec + 1.0).clamp(0.0, duration_max);
                    action.seek_video_time =
                        Some((entry.path.clone(), video_state.current_time_sec));
                }

                let prev_slider_w = ui.spacing().slider_width;
                ui.spacing_mut().slider_width = (ui.available_width() - 72.0).clamp(110.0, 360.0);
                let scrub_resp = ui.add(
                    egui::Slider::new(&mut video_state.current_time_sec, 0.0..=duration_max)
                        .suffix(" s")
                        .max_decimals(1),
                );
                ui.spacing_mut().slider_width = prev_slider_w;
                if scrub_resp.changed() {
                    action.seek_video_time =
                        Some((entry.path.clone(), video_state.current_time_sec));
                }
            });

            ui.add_space(8.0);

            // Non-destructive Trim In / Out controls + Set In / Set Out snaps
            let mut in_val = trim_in.unwrap_or(0.0).max(0.0);
            let mut out_val = trim_out.unwrap_or(0.0).max(0.0);
            let mut trim_changed = false;
            let mut next_in = trim_in;
            let mut next_out = trim_out;

            ui.horizontal(|ui| {
                if ui
                    .small_button(tr("Set In"))
                    .on_hover_text(tr("Set Trim In to the current playhead time"))
                    .clicked()
                {
                    let snapped = video_state.current_time_sec.clamp(0.0, duration_max);
                    next_in = Some(snapped);
                    if let Some(o) = next_out
                        && o < snapped
                    {
                        next_out = Some(snapped);
                    }
                    trim_changed = true;
                }
                if ui
                    .small_button(tr("Set Out"))
                    .on_hover_text(tr("Set Trim Out to the current playhead time"))
                    .clicked()
                {
                    let snapped = video_state
                        .current_time_sec
                        .max(next_in.unwrap_or(0.0))
                        .clamp(0.0, duration_max);
                    next_out = Some(snapped);
                    trim_changed = true;
                }

                ui.separator();
                ui.label(
                    RichText::new(tr("Trim In"))
                        .size(11.0)
                        .color(theme::TEXT_MUTED),
                );
                let in_resp = ui.add(
                    egui::DragValue::new(&mut in_val)
                        .range(0.0..=36_000.0)
                        .speed(0.1)
                        .fixed_decimals(1)
                        .suffix(" s"),
                );
                if in_resp.changed() {
                    next_in = Some(in_val);
                    if let Some(o) = next_out
                        && o < in_val
                    {
                        next_out = Some(in_val);
                    }
                    trim_changed = true;
                }

                ui.add_space(8.0);
                ui.label(
                    RichText::new(tr("Trim Out"))
                        .size(11.0)
                        .color(theme::TEXT_MUTED),
                );
                let out_resp = ui.add(
                    egui::DragValue::new(&mut out_val)
                        .range(0.0..=36_000.0)
                        .speed(0.1)
                        .fixed_decimals(1)
                        .suffix(" s"),
                );
                if out_resp.changed() {
                    let clamped_out = out_val.max(next_in.unwrap_or(0.0));
                    next_out = if clamped_out > 0.0 {
                        Some(clamped_out)
                    } else {
                        None
                    };
                    trim_changed = true;
                }

                if (trim_in.is_some() || trim_out.is_some())
                    && ui.small_button(tr("Reset Trim")).clicked()
                {
                    next_in = None;
                    next_out = None;
                    trim_changed = true;
                }
            });

            if trim_changed {
                action.update_video_trim = Some((entry.path.clone(), next_in, next_out));
            }

            ui.add_space(10.0);
            ui.separator();
            ui.add_space(8.0);

            // Action row: Still capture, Graded MP4 export + Apply Look, Open in System Player
            ui.horizontal(|ui| {
                let still_btn = egui::Button::new(
                    RichText::new(tr("Capture Still (PNG)..."))
                        .size(11.5)
                        .strong()
                        .color(Color32::WHITE),
                )
                .fill(theme::BG_CONTROL)
                .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE));
                if ui.add(still_btn).clicked() {
                    action.capture_video_still =
                        Some((entry.path.clone(), video_state.current_time_sec));
                }

                let export_lbl = if video_state.exporting {
                    tr("Exporting MP4...")
                } else {
                    tr("Export Graded MP4...")
                };
                let export_btn = egui::Button::new(
                    RichText::new(export_lbl)
                        .size(11.5)
                        .strong()
                        .color(Color32::WHITE),
                )
                .fill(theme::ACCENT_INDIGO)
                .stroke(Stroke::new(1.0, theme::ACCENT_INDIGO_HOVER));
                if ui.add_enabled(!video_state.exporting, export_btn).clicked() {
                    action.export_graded_video = Some(entry.path.clone());
                }

                ui.checkbox(
                    &mut video_state.apply_develop_grade_on_export,
                    tr("Apply Look"),
                )
                .on_hover_text(tr(
                    "Bake active Develop grade as a 3D LUT during MP4 export",
                ));

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let open_btn = egui::Button::new(
                        RichText::new(tr("Open in System Player"))
                            .size(11.5)
                            .color(theme::TEXT_PRIMARY),
                    )
                    .fill(theme::BG_CONTROL)
                    .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE));
                    if ui.add(open_btn).clicked() {
                        action.open_video_external = Some(entry.path.clone());
                    }
                });
            });

            if let Some(msg) = &video_state.status_message
                && !msg.trim().is_empty()
                && video_state.frame_texture.is_some()
            {
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if video_state.exporting {
                        ui.spinner();
                    }
                    ui.add(
                        egui::Label::new(
                            RichText::new(msg.trim())
                                .size(10.5)
                                .color(theme::ACCENT_INDIGO_HOVER),
                        )
                        .truncate(),
                    )
                    .on_hover_text(msg.trim());
                });
            }
        });

    action
}

/// Active tethered shooting session state displayed in the Tether HUD bar.
#[derive(Debug, Clone, Default)]
pub struct TetherSessionState {
    pub active: bool,
    pub session_name: String,
    pub capture_dir: PathBuf,
    pub trigger_command: String,
    pub auto_develop: bool,
    pub shot_count: usize,
    pub connected_camera: Option<rawr_platform::ConnectedCamera>,
    pub camera_settings: rawr_platform::CameraSettings,
    pub camera_choices: rawr_platform::CameraConfigChoices,
    pub live_view_active: bool,
    pub tether_status: Option<String>,
    pub apply_preset_on_capture: Option<String>,
    pub available_preset_names: Vec<String>,
}

fn format_tether_iso(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.to_ascii_lowercase().starts_with("iso") {
        trimmed.to_owned()
    } else {
        format!("ISO {trimmed}")
    }
}

fn format_tether_aperture(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.starts_with("f/") || trimmed.starts_with("F/") {
        trimmed.to_owned()
    } else {
        format!("f/{trimmed}")
    }
}

fn format_tether_battery(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.ends_with('%') || !trimmed.chars().all(|c| c.is_ascii_digit()) {
        trimmed.to_owned()
    } else {
        format!("{trimmed}%")
    }
}

/// Renders the live Tethered Capture darkroom HUD strip when `state.active` is true.
pub fn render_tether_bar(ui: &mut Ui, state: &mut TetherSessionState) -> ModulesAction {
    let mut action = ModulesAction::default();
    if !state.active {
        return action;
    }

    egui::Panel::top("rawr_tether_bar")
        .frame(
            egui::Frame::new()
                .fill(Color32::from_rgb(20, 24, 22))
                .inner_margin(Margin::symmetric(12, 6))
                .stroke(Stroke::new(1.0, Color32::from_rgb(38, 72, 52))),
        )
        .show(ui, |ui| {
            // Row 1: Session identity, shot count, camera discovery, and primary Capture / Stop actions
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;

                // Live green indicator dot painted via painter.circle_filled
                let (dot_rect, _) = ui.allocate_exact_size(vec2(12.0, 12.0), Sense::hover());
                let painter = ui.painter();
                painter.circle_filled(
                    dot_rect.center(),
                    5.5,
                    Color32::from_rgba_unmultiplied(34, 197, 94, 55),
                );
                painter.circle_filled(dot_rect.center(), 3.2, COLOR_LIVE_GREEN);

                ui.label(
                    RichText::new(tr("TETHER LIVE"))
                        .size(10.5)
                        .strong()
                        .color(COLOR_LIVE_GREEN),
                );
                ui.separator();

                let sess = if state.session_name.trim().is_empty() {
                    tr("Untitled Session")
                } else {
                    state.session_name.trim()
                };
                ui.label(
                    RichText::new(truncate_label(sess, 22))
                        .size(11.5)
                        .strong()
                        .color(Color32::WHITE),
                )
                .on_hover_text(sess);

                let dir_display = state.capture_dir.to_string_lossy();
                if !dir_display.is_empty() {
                    ui.label(RichText::new("|").color(theme::BORDER_HAIRLINE));
                    ui.label(
                        RichText::new(truncate_label(&dir_display, 24))
                            .monospace()
                            .size(10.0)
                            .color(theme::TEXT_MUTED),
                    )
                    .on_hover_text(dir_display.as_ref());
                }

                egui::Frame::new()
                    .fill(theme::BG_SURFACE)
                    .corner_radius(CornerRadius::same(4))
                    .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                    .inner_margin(Margin::symmetric(6, 2))
                    .show(ui, |ui| {
                        let shot_txt = if state.shot_count == 1 {
                            tr("1 shot").to_owned()
                        } else {
                            tr_format!("{0} shots", state.shot_count)
                        };
                        ui.label(
                            RichText::new(shot_txt)
                                .monospace()
                                .size(10.0)
                                .color(theme::TEXT_PRIMARY),
                        );
                    });

                if ui
                    .add(
                        egui::Button::new(
                            RichText::new(tr("Detect Camera"))
                                .size(10.5)
                                .color(Color32::WHITE),
                        )
                        .fill(theme::BG_CONTROL)
                        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                        .small(),
                    )
                    .on_hover_text(tr("Scan for USB / PTP cameras via gphoto2"))
                    .clicked()
                {
                    action.detect_tether_camera = true;
                }

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let stop_btn = egui::Button::new(
                        RichText::new(tr("Stop Tether"))
                            .size(11.0)
                            .strong()
                            .color(Color32::WHITE),
                    )
                    .fill(COLOR_STOP_RED)
                    .stroke(Stroke::new(1.0, Color32::from_rgb(220, 38, 38)));
                    if ui.add(stop_btn).clicked() {
                        action.stop_tether = true;
                    }

                    let has_usb = state.connected_camera.is_some();
                    let has_cmd = !state.trigger_command.trim().is_empty();
                    let can_capture = has_usb || has_cmd;
                    let capture_btn = egui::Button::new(
                        RichText::new(tr("Capture (F12)"))
                            .size(11.0)
                            .strong()
                            .color(Color32::WHITE),
                    )
                    .fill(if can_capture {
                        theme::ACCENT_INDIGO
                    } else {
                        theme::BG_CONTROL
                    })
                    .stroke(Stroke::new(
                        1.0,
                        if can_capture {
                            theme::ACCENT_INDIGO_HOVER
                        } else {
                            theme::BORDER_HAIRLINE
                        },
                    ));
                    let capture_resp =
                        ui.add_enabled(can_capture, capture_btn)
                            .on_hover_text(if has_usb {
                                tr("Trigger USB camera shutter and download capture (F12)")
                            } else if has_cmd {
                                tr("Run configured tether shutter trigger command (F12)")
                            } else {
                                tr("Connect a USB camera or configure a trigger command to capture")
                            });
                    if capture_resp.clicked() {
                        if has_usb {
                            action.tether_capture_usb = true;
                        } else if has_cmd {
                            action.trigger_tether_shutter = true;
                        }
                    }

                    ui.checkbox(&mut state.auto_develop, tr("Auto-open in Develop"));
                });
            });

            // Row 2: Connected camera remote controls / telemetry, Live View EVF toggle, Preset selector, status
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;

                if let Some(cam) = &state.connected_camera {
                    let cam_tooltip =
                        tr_format!("{0} ({1} via {2})", cam.model, cam.port, cam.backend);
                    egui::Frame::new()
                        .fill(COLOR_LIVE_GREEN.gamma_multiply(0.16))
                        .corner_radius(CornerRadius::same(4))
                        .stroke(Stroke::new(1.0, COLOR_LIVE_GREEN.gamma_multiply(0.70)))
                        .inner_margin(Margin::symmetric(6, 1))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(truncate_label(&cam.model, 18))
                                    .size(10.5)
                                    .strong()
                                    .color(COLOR_LIVE_GREEN),
                            )
                            .on_hover_text(&cam_tooltip);
                        });

                    // ISO remote selector or static readout
                    let current_iso = state
                        .camera_settings
                        .iso
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty());
                    if !state.camera_choices.iso.is_empty() {
                        let iso_text = current_iso
                            .map(format_tether_iso)
                            .unwrap_or_else(|| "ISO --".to_owned());
                        egui::ComboBox::from_id_salt("tether_iso")
                            .width(76.0)
                            .selected_text(truncate_label(&iso_text, 10))
                            .show_ui(ui, |ui| {
                                for val in &state.camera_choices.iso {
                                    let is_selected = current_iso == Some(val.trim());
                                    if ui.selectable_label(is_selected, val).clicked()
                                        && !is_selected
                                    {
                                        action.set_tether_config =
                                            Some(("iso".to_owned(), val.clone()));
                                    }
                                }
                            });
                    } else if let Some(iso) = current_iso {
                        ui.label(
                            RichText::new(format_tether_iso(iso))
                                .monospace()
                                .size(10.5)
                                .color(theme::TEXT_PRIMARY),
                        );
                    }

                    // Shutter remote selector or static readout
                    let current_shutter = state
                        .camera_settings
                        .shutter_speed
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty());
                    if !state.camera_choices.shutter.is_empty() {
                        let shutter_text = current_shutter.unwrap_or("--");
                        egui::ComboBox::from_id_salt("tether_shutter")
                            .width(78.0)
                            .selected_text(truncate_label(shutter_text, 10))
                            .show_ui(ui, |ui| {
                                for val in &state.camera_choices.shutter {
                                    let is_selected = current_shutter == Some(val.trim());
                                    if ui.selectable_label(is_selected, val).clicked()
                                        && !is_selected
                                    {
                                        action.set_tether_config =
                                            Some(("shutterspeed".to_owned(), val.clone()));
                                    }
                                }
                            });
                    } else if let Some(shutter) = current_shutter {
                        ui.label(
                            RichText::new(shutter)
                                .monospace()
                                .size(10.5)
                                .color(theme::TEXT_PRIMARY),
                        );
                    }

                    // Aperture remote selector or static readout
                    let current_aperture = state
                        .camera_settings
                        .aperture
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty());
                    if !state.camera_choices.aperture.is_empty() {
                        let ap_text = current_aperture
                            .map(format_tether_aperture)
                            .unwrap_or_else(|| "f/--".to_owned());
                        egui::ComboBox::from_id_salt("tether_aperture")
                            .width(68.0)
                            .selected_text(truncate_label(&ap_text, 8))
                            .show_ui(ui, |ui| {
                                for val in &state.camera_choices.aperture {
                                    let is_selected = current_aperture == Some(val.trim());
                                    if ui.selectable_label(is_selected, val).clicked()
                                        && !is_selected
                                    {
                                        action.set_tether_config =
                                            Some(("aperture".to_owned(), val.clone()));
                                    }
                                }
                            });
                    } else if let Some(ap) = current_aperture {
                        ui.label(
                            RichText::new(format_tether_aperture(ap))
                                .monospace()
                                .size(10.5)
                                .color(theme::TEXT_PRIMARY),
                        );
                    }

                    // Battery readout
                    if let Some(bat) = state
                        .camera_settings
                        .battery
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    {
                        ui.label(
                            RichText::new(format_tether_battery(bat))
                                .monospace()
                                .size(10.5)
                                .color(theme::TEXT_MUTED),
                        );
                    }

                    // Live View EVF toggle
                    let live_view_btn = egui::Button::new(
                        RichText::new(tr("Live View")).size(10.0).strong().color(
                            if state.live_view_active {
                                Color32::WHITE
                            } else {
                                theme::TEXT_PRIMARY
                            },
                        ),
                    )
                    .fill(if state.live_view_active {
                        theme::ACCENT_INDIGO
                    } else {
                        theme::BG_CONTROL
                    })
                    .stroke(Stroke::new(
                        1.0,
                        if state.live_view_active {
                            COLOR_LIVE_GREEN
                        } else {
                            theme::BORDER_HAIRLINE
                        },
                    ))
                    .small();
                    if ui
                        .add(live_view_btn)
                        .on_hover_text(tr("Stream live camera EVF preview into the viewport"))
                        .clicked()
                    {
                        action.toggle_tether_live_view = Some(!state.live_view_active);
                    }

                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new(tr("Refresh"))
                                    .size(10.0)
                                    .color(theme::TEXT_MUTED),
                            )
                            .small(),
                        )
                        .on_hover_text(tr(
                            "Query live ISO, shutter, aperture, and battery from camera",
                        ))
                        .clicked()
                    {
                        action.refresh_tether_settings = true;
                    }
                } else {
                    ui.label(
                        RichText::new(tr("No USB camera"))
                            .size(10.5)
                            .color(theme::TEXT_MUTED),
                    );
                }

                ui.separator();
                ui.label(
                    RichText::new(tr("Preset"))
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                );
                let selected_preset = state
                    .apply_preset_on_capture
                    .as_deref()
                    .unwrap_or(tr("None"));
                egui::ComboBox::from_id_salt("rawr_tether_preset")
                    .width(110.0)
                    .selected_text(truncate_label(selected_preset, 14))
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut state.apply_preset_on_capture, None, tr("None"));
                        for preset_name in &state.available_preset_names {
                            ui.selectable_value(
                                &mut state.apply_preset_on_capture,
                                Some(preset_name.clone()),
                                preset_name,
                            );
                        }
                    });

                if let Some(status) = &state.tether_status
                    && !status.trim().is_empty()
                {
                    ui.separator();
                    ui.add(
                        egui::Label::new(
                            RichText::new(status.trim()).size(10.5).color(COLOR_AMBER),
                        )
                        .truncate(),
                    )
                    .on_hover_text(status.trim());
                }
            });
        });

    action
}

// ══════════════════════════════════════════════════════════════════════════════
// Pure-Rust Image Composition, Lanczos3 Resampling & Geometry Helpers
// ══════════════════════════════════════════════════════════════════════════════

#[cfg(test)]
fn load_photo_rgba8(path: &Path, max_edge: u32) -> Option<(u32, u32, Vec<u8>)> {
    if !path.is_file() {
        return None;
    }
    let cache_dir =
        std::env::temp_dir().join(format!("rawr_modules_render_cache_{}", std::process::id()));
    let cache = ThumbnailCache::new(&cache_dir);
    let thumb = cache.get_or_generate(path, max_edge.clamp(64, MAX_PRINT_EXPORT_LONG_EDGE))?;
    Some((thumb.width, thumb.height, thumb.rgba))
}

fn encode_rgba8_to_jpeg(
    width: u32,
    height: u32,
    rgba8: &[u8],
    quality: u8,
) -> Result<Vec<u8>, String> {
    let mut rgba16_srgb = Vec::with_capacity(rgba8.len());
    for &b in rgba8 {
        rgba16_srgb.push(u16::from(b) * 257);
    }
    let buf = RenderedImageBuffer {
        width,
        height,
        rgba16_srgb,
    };
    let seq = TEMP_EXPORT_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_dir =
        std::env::temp_dir().join(format!("rawr_pdf_page_{}_{}", std::process::id(), seq));
    let settings = ExportSettings {
        format: ExportFormat::Jpeg,
        jpeg_quality: quality.clamp(1, 100),
        color_space: OutputColorSpace::Srgb,
        resize: ResizeMode::Original,
        sharpening: OutputSharpening::None,
        metadata_policy: MetadataPolicy::StripAll,
        output_dir: tmp_dir.clone(),
        filename_template: "page".to_owned(),
        embed_icc: false,
        watermark: WatermarkSettings::default(),
    };
    let res = export_rendered_image(&buf, "page", 1, &settings)
        .map_err(|e| tr_format!("Failed to encode page JPEG: {0}", e))
        .and_then(|written_path| {
            std::fs::read(&written_path)
                .map_err(|e| tr_format!("Failed to read encoded page JPEG: {0}", e))
        });
    let _ = std::fs::remove_dir_all(&tmp_dir);
    res
}

fn lanczos3_weight(x: f32) -> f32 {
    let ax = x.abs();
    if ax < 1e-6 {
        1.0
    } else if ax >= 3.0 {
        0.0
    } else {
        let px = PI * ax;
        let px3 = px / 3.0;
        (px.sin() / px) * (px3.sin() / px3)
    }
}

/// High-quality separable Lanczos3 resampler for RGBA8 images.
fn resize_rgba8_lanczos3(src: &[u8], src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Vec<u8> {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return Vec::new();
    }
    if src_w == dst_w && src_h == dst_h {
        return src.to_vec();
    }

    let sw = src_w as usize;
    let sh = src_h as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;

    // Horizontal pass -> f32 RGBA buffer of size dw * sh
    let scale_x = src_w as f32 / dst_w as f32;
    let support_x = 3.0 * scale_x.max(1.0);
    let inv_scale_x = 1.0 / scale_x.max(1.0);

    let mut horiz = vec![[0.0f32; 4]; dw * sh];
    let mut x_taps: Vec<(usize, Vec<(usize, f32)>)> = Vec::with_capacity(dw);
    for dx in 0..dw {
        let center = (dx as f32 + 0.5) * scale_x - 0.5;
        let left = (center - support_x).floor() as isize;
        let right = (center + support_x).ceil() as isize;
        let mut weights = Vec::with_capacity((right - left + 1).max(1) as usize);
        let mut sum = 0.0f32;
        for sx in left..=right {
            let w = lanczos3_weight((sx as f32 - center) * inv_scale_x);
            if w != 0.0 {
                let clamped = sx.clamp(0, sw as isize - 1) as usize;
                weights.push((clamped, w));
                sum += w;
            }
        }
        if sum.abs() > 1e-6 {
            for (_, w) in &mut weights {
                *w /= sum;
            }
        }
        x_taps.push((dx, weights));
    }

    for y in 0..sh {
        let src_row = y * sw * 4;
        let dst_row = y * dw;
        for (dx, taps) in &x_taps {
            let mut acc = [0.0f32; 4];
            for &(sx, w) in taps {
                let idx = src_row + sx * 4;
                acc[0] += src[idx] as f32 * w;
                acc[1] += src[idx + 1] as f32 * w;
                acc[2] += src[idx + 2] as f32 * w;
                acc[3] += src[idx + 3] as f32 * w;
            }
            horiz[dst_row + *dx] = acc;
        }
    }

    // Vertical pass -> u8 RGBA buffer of size dw * dh * 4
    let scale_y = src_h as f32 / dst_h as f32;
    let support_y = 3.0 * scale_y.max(1.0);
    let inv_scale_y = 1.0 / scale_y.max(1.0);

    let mut out = vec![0u8; dw * dh * 4];
    for dy in 0..dh {
        let center = (dy as f32 + 0.5) * scale_y - 0.5;
        let top = (center - support_y).floor() as isize;
        let bottom = (center + support_y).ceil() as isize;
        let mut taps = Vec::with_capacity((bottom - top + 1).max(1) as usize);
        let mut sum = 0.0f32;
        for sy in top..=bottom {
            let w = lanczos3_weight((sy as f32 - center) * inv_scale_y);
            if w != 0.0 {
                let clamped = sy.clamp(0, sh as isize - 1) as usize;
                taps.push((clamped, w));
                sum += w;
            }
        }
        if sum.abs() > 1e-6 {
            for (_, w) in &mut taps {
                *w /= sum;
            }
        }

        let out_row = dy * dw * 4;
        for dx in 0..dw {
            let mut acc = [0.0f32; 4];
            for &(sy, w) in &taps {
                let p = horiz[sy * dw + dx];
                acc[0] += p[0] * w;
                acc[1] += p[1] * w;
                acc[2] += p[2] * w;
                acc[3] += p[3] * w;
            }
            let o = out_row + dx * 4;
            out[o] = acc[0].round().clamp(0.0, 255.0) as u8;
            out[o + 1] = acc[1].round().clamp(0.0, 255.0) as u8;
            out[o + 2] = acc[2].round().clamp(0.0, 255.0) as u8;
            out[o + 3] = acc[3].round().clamp(0.0, 255.0) as u8;
        }
    }

    out
}

fn center_crop_to_aspect_rgba8(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    target_w: u32,
    target_h: u32,
) -> (u32, u32, Vec<u8>) {
    if src_w == 0 || src_h == 0 || target_w == 0 || target_h == 0 {
        return (src_w, src_h, src.to_vec());
    }
    let src_aspect = src_w as f32 / src_h as f32;
    let dst_aspect = target_w as f32 / target_h as f32;
    let (crop_w, crop_h) = if src_aspect > dst_aspect {
        (
            ((src_h as f32 * dst_aspect).round() as u32).clamp(1, src_w),
            src_h,
        )
    } else {
        (
            src_w,
            ((src_w as f32 / dst_aspect).round() as u32).clamp(1, src_h),
        )
    };
    let x0 = (src_w - crop_w) / 2;
    let y0 = (src_h - crop_h) / 2;
    let mut out = vec![0u8; (crop_w as usize) * (crop_h as usize) * 4];
    for y in 0..crop_h {
        let src_start = (((y0 + y) * src_w + x0) * 4) as usize;
        let dst_start = ((y * crop_w) * 4) as usize;
        let row_bytes = (crop_w * 4) as usize;
        out[dst_start..dst_start + row_bytes]
            .copy_from_slice(&src[src_start..src_start + row_bytes]);
    }
    (crop_w, crop_h, out)
}

#[allow(clippy::too_many_arguments)]
fn blit_rgba8(
    dst: &mut [u8],
    dst_w: u32,
    dst_h: u32,
    src: &[u8],
    src_w: u32,
    src_h: u32,
    ox: u32,
    oy: u32,
) {
    for y in 0..src_h {
        let dy = oy + y;
        if dy >= dst_h {
            break;
        }
        let max_x = src_w.min(dst_w.saturating_sub(ox));
        let src_off = ((y * src_w) * 4) as usize;
        let dst_off = ((dy * dst_w + ox) * 4) as usize;
        let bytes = (max_x * 4) as usize;
        dst[dst_off..dst_off + bytes].copy_from_slice(&src[src_off..src_off + bytes]);
    }
}

#[allow(clippy::too_many_arguments)]
fn fill_rect_rgba(
    buf: &mut [u8],
    buf_w: u32,
    buf_h: u32,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    rgba: [u8; 4],
) {
    let x1 = (x + w).min(buf_w);
    let y1 = (y + h).min(buf_h);
    for py in y.min(buf_h)..y1 {
        let row = (py * buf_w) as usize;
        for px in x.min(buf_w)..x1 {
            let idx = (row + px as usize) * 4;
            buf[idx..idx + 4].copy_from_slice(&rgba);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn stroke_rect_rgba(
    buf: &mut [u8],
    buf_w: u32,
    buf_h: u32,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    thickness: u32,
    rgba: [u8; 4],
) {
    let t = thickness.max(1);
    fill_rect_rgba(buf, buf_w, buf_h, x, y, w, t, rgba);
    fill_rect_rgba(buf, buf_w, buf_h, x, y + h.saturating_sub(t), w, t, rgba);
    fill_rect_rgba(buf, buf_w, buf_h, x, y, t, h, rgba);
    fill_rect_rgba(buf, buf_w, buf_h, x + w.saturating_sub(t), y, t, h, rgba);
}

fn fit_dims_preserving_aspect(src_w: u32, src_h: u32, max_w: u32, max_h: u32) -> (u32, u32) {
    if src_w == 0 || src_h == 0 || max_w == 0 || max_h == 0 {
        return (1, 1);
    }
    let scale = (max_w as f32 / src_w as f32).min(max_h as f32 / src_h as f32);
    let w = ((src_w as f32 * scale).round() as u32).clamp(1, max_w);
    let h = ((src_h as f32 * scale).round() as u32).clamp(1, max_h);
    (w, h)
}

fn fit_rect_preserving_aspect(bounds: Rect, content_size: Vec2) -> Rect {
    if content_size.x <= 0.0
        || content_size.y <= 0.0
        || bounds.width() <= 0.0
        || bounds.height() <= 0.0
    {
        return bounds;
    }
    let scale = (bounds.width() / content_size.x).min(bounds.height() / content_size.y);
    let fitted = content_size * scale;
    Rect::from_center_size(bounds.center(), fitted)
}

fn cover_crop_uv(tex_size: Vec2, target_size: Vec2) -> Rect {
    if tex_size.x <= 0.0 || tex_size.y <= 0.0 || target_size.x <= 0.0 || target_size.y <= 0.0 {
        return UV_FULL;
    }
    let tex_aspect = tex_size.x / tex_size.y;
    let dst_aspect = target_size.x / target_size.y;
    if tex_aspect > dst_aspect {
        let u_span = dst_aspect / tex_aspect;
        let u0 = (1.0 - u_span) * 0.5;
        Rect::from_min_max(pos2(u0, 0.0), pos2(1.0 - u0, 1.0))
    } else {
        let v_span = tex_aspect / dst_aspect;
        let v0 = (1.0 - v_span) * 0.5;
        Rect::from_min_max(pos2(0.0, v0), pos2(1.0, 1.0 - v0))
    }
}

fn truncate_label(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars || max_chars < 4 {
        s.to_owned()
    } else {
        let mut out: String = s.chars().take(max_chars - 3).collect();
        out.push_str("...");
        out
    }
}

fn format_file_size(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = 1024.0 * 1024.0;
    const GB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.2} GB", b / GB)
    } else if b >= MB {
        format!("{:.1} MB", b / MB)
    } else if b >= KB {
        format!("{:.0} KB", b / KB)
    } else {
        format!("{bytes} B")
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// Tests
// ══════════════════════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;
    use rawr_core::{ColorLabel, PickFlag};

    fn make_entry(
        path: PathBuf,
        lat: Option<f64>,
        lon: Option<f64>,
        is_video: bool,
    ) -> CatalogEntry {
        let folder = path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("/shoot"));
        let file_name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "IMG_0001.JPG".to_owned());
        CatalogEntry {
            path,
            folder,
            file_name,
            file_size: 18_400_000,
            mtime_unix: 1_720_000_000,
            rating: 4,
            flag: PickFlag::Picked,
            color_label: ColorLabel::None,
            is_edited: true,
            camera_model: Some("Sony A7 IV".to_owned()),
            lens: Some("FE 35mm F1.4 GM".to_owned()),
            iso: Some(200),
            aperture: Some(2.0),
            focal_mm: Some(35.0),
            shutter: Some("1/500s".to_owned()),
            capture_date: Some("2026-05-01".to_owned()),
            keywords: vec!["travel".to_owned()],
            title: Some("Golden Hour".to_owned()),
            caption: Some("Evening street light".to_owned()),
            creator: None,
            copyright: None,
            in_quick_collection: false,
            stack_id: None,
            stack_rank: 0,
            stack_count: 1,
            gps_lat: lat,
            gps_lon: lon,
            capture_timestamp_unix: Some(1_720_000_000),
            is_video,
            has_smart_preview: false,
        }
    }

    #[test]
    fn all_specialized_modules_render_cleanly_headless() {
        let ctx = egui::Context::default();
        let temp_cache =
            std::env::temp_dir().join(format!("rawr_modview_test_cache_{}", std::process::id()));
        let cache = ThumbnailCache::new(&temp_cache);
        let mut thumbs = ThumbnailTextureStore::new();

        let entries = vec![
            make_entry(
                PathBuf::from("/shoot/IMG_0001.ARW"),
                Some(35.6762),
                Some(139.6503),
                false,
            ),
            make_entry(
                PathBuf::from("/shoot/IMG_0002.ARW"),
                Some(48.8566),
                Some(2.3522),
                false,
            ),
            make_entry(
                PathBuf::from("/shoot/IMG_0003.ARW"),
                Some(35.6800),
                Some(139.6520),
                false,
            ),
            make_entry(PathBuf::from("/shoot/CLIP_0004.MP4"), None, None, true),
        ];
        let people = vec![
            PersonRecord {
                id: 1,
                name: "Alice Lin".to_owned(),
                photo_count: 12,
            },
            PersonRecord {
                id: 2,
                name: "Kenji Sato".to_owned(),
                photo_count: 5,
            },
        ];

        let raw_input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1440.0, 900.0))),
            time: Some(1.25),
            ..Default::default()
        };

        // 1. People Module
        let mut people_state = PeopleViewState {
            clusters: vec![FaceClusterPreview {
                photos: vec![
                    (entries[0].path.clone(), [0.25, 0.15, 0.55, 0.55]),
                    (entries[1].path.clone(), [0.30, 0.20, 0.60, 0.60]),
                ],
                name_input: "New Friend".to_owned(),
            }],
            scanning: false,
            renaming_person: None,
            ..Default::default()
        };
        assert_eq!(people_state.face_engine_label, "Built-in Heuristic");
        let mut out = ctx.run_ui(raw_input.clone(), |ui| {
            let _ = render_people_view(
                ui,
                &mut people_state,
                &people,
                &entries,
                &mut thumbs,
                &cache,
            );
        });
        out.textures_delta.clear();

        // Also test People Module when both ONNX face models are installed
        people_state.yunet_installed = true;
        people_state.sface_installed = true;
        people_state.face_download_status = Some("Downloading SFace (50%)...".to_owned());
        let mut out = ctx.run_ui(raw_input.clone(), |ui| {
            let _ = render_people_view(
                ui,
                &mut people_state,
                &people,
                &entries,
                &mut thumbs,
                &cache,
            );
        });
        out.textures_delta.clear();

        // 2. Map Module (live OSM tiles enabled by default + tile request cap + reverse geocode UI)
        let mut map_state = MapViewState::default();
        assert!(map_state.use_live_osm_tiles);
        let mut map_action = ModulesAction::default();
        let mut out = ctx.run_ui(raw_input.clone(), |ui| {
            map_action = render_map_view(
                ui,
                &mut map_state,
                &entries,
                Some(entries[0].path.as_path()),
                &mut thumbs,
                &cache,
            );
        });
        out.textures_delta.clear();
        assert_eq!(map_state.lat_input, "35.676200");
        assert_eq!(map_state.lon_input, "139.650300");
        assert!(
            !map_action.request_osm_tiles.is_empty(),
            "Map with live OSM tiles enabled should request missing visible tiles"
        );
        assert!(
            map_action.request_osm_tiles.len() <= MAX_OSM_TILE_REQUESTS_PER_FRAME,
            "OSM tile requests per frame must be capped at {MAX_OSM_TILE_REQUESTS_PER_FRAME}"
        );

        // Second frame with a cached OSM tile texture + reverse geocode place name rendered
        let first_tile = map_action.request_osm_tiles[0];
        let tile_tex = ctx.load_texture(
            "test_osm_tile",
            egui::ColorImage::filled([4, 4], Color32::from_rgb(40, 56, 72)),
            egui::TextureOptions::LINEAR,
        );
        map_state.osm_tile_textures.insert(first_tile, tile_tex);
        map_state.last_geocode_place = Some("Tokyo, Japan".to_owned());
        let mut map_action_2 = ModulesAction::default();
        let mut out = ctx.run_ui(raw_input.clone(), |ui| {
            map_action_2 = render_map_view(
                ui,
                &mut map_state,
                &entries,
                Some(entries[0].path.as_path()),
                &mut thumbs,
                &cache,
            );
        });
        out.textures_delta.clear();
        assert!(
            !map_action_2.request_osm_tiles.contains(&first_tile),
            "Cached OSM tile should not be re-requested"
        );

        // 3. Print Module (Custom paper size, Crop to Fill, Identity Plate, Templates, Printer ICC)
        let mut print_state = PrintViewState {
            paper: PaperSize::Custom,
            custom_w_in: 12.0,
            custom_h_in: 18.0,
            crop_to_fill: true,
            title_text: "Tokyo Contact Sheet".to_owned(),
            identity_plate: "Studio Rawr Photography".to_owned(),
            printer_icc_path: Some(PathBuf::from("/profiles/Epson_P900_Baryta.icc")),
            ..Default::default()
        };
        let saved_tpl = PrintTemplate::from_state("Gallery 12x18".to_owned(), &print_state);
        print_state.saved_templates.push(saved_tpl);
        let mut out = ctx.run_ui(raw_input.clone(), |ui| {
            let _ = render_print_view(
                ui,
                &mut print_state,
                &entries,
                Some(entries[0].path.as_path()),
                &mut thumbs,
                &cache,
            );
        });
        out.textures_delta.clear();

        // 4. Book Module (Cover title + subtitle + interior caption + page reorder)
        let mut book_state = BookViewState {
            title: "Kyoto Light".to_owned(),
            subtitle: "Autumn Monograph 2026".to_owned(),
            ..Default::default()
        };
        let mut out = ctx.run_ui(raw_input.clone(), |ui| {
            let _ = render_book_view(ui, &mut book_state, &entries, &mut thumbs, &cache);
        });
        out.textures_delta.clear();
        assert!(book_state.pages.len() >= 2);
        // Switch to page 1 with a custom caption and verify headless render + reorder swap
        book_state.active_page = 1;
        book_state.pages[1].caption = "Evening Alleyway".to_owned();
        let mut out = ctx.run_ui(raw_input.clone(), |ui| {
            let _ = render_book_view(ui, &mut book_state, &entries, &mut thumbs, &cache);
        });
        out.textures_delta.clear();
        let before_first = book_state.pages[0].layout;
        let before_second = book_state.pages[1].layout;
        book_state.pages.swap(0, 1);
        assert_eq!(book_state.pages[0].layout, before_second);
        assert_eq!(book_state.pages[1].layout, before_first);

        // 5. Slideshow Module
        let mut slideshow_state = SlideshowState::default();
        let mut out = ctx.run_ui(raw_input.clone(), |ui| {
            let _ = render_slideshow_view(ui, &mut slideshow_state, &entries, &mut thumbs, &cache);
        });
        out.textures_delta.clear();

        // 6. Video Player Panel + USB Tether HUD Bar (tested at compact 1024px width)
        let mut tether_state = TetherSessionState {
            active: true,
            session_name: "Studio Portrait".to_owned(),
            capture_dir: PathBuf::from("/shoot/tether"),
            trigger_command: "gphoto2 --capture-image-and-download".to_owned(),
            auto_develop: true,
            shot_count: 14,
            connected_camera: Some(rawr_platform::ConnectedCamera {
                model: "Canon EOS R5".to_owned(),
                port: "usb:001,004".to_owned(),
                backend: "gphoto2".to_owned(),
            }),
            camera_settings: rawr_platform::CameraSettings {
                iso: Some("400".to_owned()),
                shutter_speed: Some("1/250".to_owned()),
                aperture: Some("2.8".to_owned()),
                battery: Some("85%".to_owned()),
            },
            camera_choices: rawr_platform::CameraConfigChoices::default(),
            live_view_active: false,
            tether_status: Some(
                "Ready - downloaded IMG_0042.CR3 with preset Cinematic Warm".to_owned(),
            ),
            apply_preset_on_capture: Some("Cinematic Warm".to_owned()),
            available_preset_names: vec!["Cinematic Warm".to_owned(), "Neutral Studio".to_owned()],
        };
        let video_frame_tex = ctx.load_texture(
            "test_video_frame",
            egui::ColorImage::filled([16, 9], Color32::from_rgb(48, 64, 96)),
            egui::TextureOptions::LINEAR,
        );
        let mut video_state = VideoPlayerState {
            loaded_path: Some(entries[3].path.clone()),
            probe: Some(rawr_platform::VideoProbeInfo {
                duration_sec: 42.5,
                width: 3840,
                height: 2160,
                fps: 23.976,
                codec: "hevc".to_owned(),
            }),
            current_time_sec: 8.5,
            frame_texture: Some(video_frame_tex),
            status_message: Some("Frame decoded at 8.5s".to_owned()),
            ..Default::default()
        };
        assert!(video_state.apply_develop_grade_on_export);

        let compact_input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1024.0, 768.0))),
            time: Some(1.5),
            ..Default::default()
        };
        let mut out = ctx.run_ui(compact_input, |ui| {
            let _ = render_tether_bar(ui, &mut tether_state);
            egui::CentralPanel::default().show(ui, |ui| {
                let _ =
                    render_video_panel(ui, &entries[3], Some(2.5), Some(18.0), &mut video_state);
            });
        });
        out.textures_delta.clear();

        let _ = std::fs::remove_dir_all(&temp_cache);
    }

    #[test]
    fn print_and_book_pdf_exports_write_valid_pdf_1_4_files() {
        let root = std::env::temp_dir().join(format!("rawr_mod_pdf_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        let p1 = root.join("photo_01.jpg");
        let p2 = root.join("photo_02.jpg");
        let p3 = root.join("photo_03.jpg");
        image::RgbImage::from_pixel(120, 80, image::Rgb([200, 90, 60]))
            .save(&p1)
            .unwrap();
        image::RgbImage::from_pixel(90, 120, image::Rgb([50, 140, 210]))
            .save(&p2)
            .unwrap();
        image::RgbImage::from_pixel(100, 100, image::Rgb([70, 180, 95]))
            .save(&p3)
            .unwrap();

        let entries = vec![
            make_entry(p1.clone(), None, None, false),
            make_entry(p2.clone(), None, None, false),
            make_entry(p3.clone(), None, None, false),
        ];

        // Print PDF (2x2 contact sheet -> 1 page)
        let print_state = PrintViewState {
            layout: PrintLayout::Contact2x2,
            paper: PaperSize::Letter,
            landscape: true,
            dpi: 150,
            margin_inches: 0.4,
            border: PrintBorder::WhiteMat,
            title_text: "Test Print Sheet".to_owned(),
            show_filenames: true,
            ..Default::default()
        };
        let print_pdf_path = root.join("contact_sheet.pdf");
        let print_pages = compose_print_pages_pdf(&print_state, &entries, &print_pdf_path).unwrap();
        assert_eq!(print_pages, 1);
        let print_bytes = std::fs::read(&print_pdf_path).unwrap();
        assert!(print_bytes.starts_with(b"%PDF-1.4\n"));
        assert!(print_bytes.ends_with(b"%%EOF\n"));
        assert!(String::from_utf8_lossy(&print_bytes).contains("/Count 1"));

        // Book PDF (Cover + interior page -> 2 pages)
        let mut book_state = BookViewState {
            title: "Test Monograph".to_owned(),
            paper_theme: BookPaperTheme::WarmCream,
            ..Default::default()
        };
        book_state.populate_from_entries_if_empty(&entries);
        assert_eq!(book_state.pages.len(), 2);

        let book_pdf_path = root.join("monograph.pdf");
        let book_pages = export_book_to_pdf(&book_state, &book_pdf_path).unwrap();
        assert_eq!(book_pages, 2);
        let book_bytes = std::fs::read(&book_pdf_path).unwrap();
        assert!(book_bytes.starts_with(b"%PDF-1.4\n"));
        assert!(book_bytes.ends_with(b"%%EOF\n"));
        assert!(String::from_utf8_lossy(&book_bytes).contains("/Count 2"));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn print_custom_size_crop_to_fill_and_templates_roundtrip() {
        let root = std::env::temp_dir().join(format!("rawr_mod_print_pro_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        let photo = root.join("wide.jpg");
        image::RgbImage::from_pixel(240, 80, image::Rgb([190, 75, 45]))
            .save(&photo)
            .unwrap();
        let entries = vec![make_entry(photo, None, None, false)];

        let mut state = PrintViewState {
            layout: PrintLayout::SingleImage,
            paper: PaperSize::Custom,
            custom_w_in: 10.0,
            custom_h_in: 14.0,
            landscape: true,
            dpi: 150,
            margin_inches: 0.25,
            border: PrintBorder::Hairline,
            crop_to_fill: true,
            show_filenames: false,
            identity_plate: "Studio Proof".to_owned(),
            ..Default::default()
        };
        assert_eq!(state.effective_paper_inches(), (14.0, 10.0));
        state.landscape = false;
        assert_eq!(state.effective_paper_inches(), (10.0, 14.0));

        // Template capture & apply roundtrip
        let tpl = PrintTemplate::from_state("Fine Art 10x14".to_owned(), &state);
        let mut restored = PrintViewState::default();
        tpl.apply_to(&mut restored);
        assert_eq!(restored.layout, PrintLayout::SingleImage);
        assert_eq!(restored.paper, PaperSize::Custom);
        assert_eq!(restored.custom_w_in, 10.0);
        assert_eq!(restored.custom_h_in, 14.0);
        assert!(!restored.landscape);
        assert_eq!(restored.dpi, 150);
        assert!(restored.crop_to_fill);
        assert!(!restored.show_filenames);
        assert_eq!(restored.identity_plate, "Studio Proof");

        // Composing with Custom paper size + crop_to_fill fills the cell completely
        let (w, h, rgba) = compose_print_sheet_rgba(&restored, &entries);
        assert_eq!(w, 1500);
        assert_eq!(h, 2100);
        assert_eq!(rgba.len(), (w as usize) * (h as usize) * 4);
        // Center pixel should be the reddish photo color (not white paper background)
        let center_idx = (((h / 2) * w + (w / 2)) * 4) as usize;
        assert!(rgba[center_idx] > 150 && rgba[center_idx + 2] < 90);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn modules_action_merge_covers_face_models_osm_print_video_and_tether_fields() {
        let mut base = ModulesAction::default();
        let other = ModulesAction {
            download_face_model: Some(FaceModelId::YuNetDetector),
            delete_face_model: Some(FaceModelId::SFaceRecognizer),
            request_osm_tiles: vec![(3, 4, 2), (3, 5, 2)],
            reverse_geocode_photo: Some((PathBuf::from("/shoot/IMG_1.ARW"), 35.6762, 139.6503)),
            print_via_os_dialog: true,
            print_direct_to_printer: true,
            pick_print_icc: true,
            clear_print_icc: true,
            save_print_templates: true,
            export_slideshow_mp4: true,
            seek_video_time: Some((PathBuf::from("/shoot/CLIP.MP4"), 12.5)),
            capture_video_still: Some((PathBuf::from("/shoot/CLIP.MP4"), 12.5)),
            export_graded_video: Some(PathBuf::from("/shoot/CLIP.MP4")),
            detect_tether_camera: true,
            refresh_tether_settings: true,
            tether_capture_usb: true,
            set_tether_config: Some(("iso".to_owned(), "800".to_owned())),
            toggle_tether_live_view: Some(true),
            ..Default::default()
        };
        base.merge(other);
        assert_eq!(base.download_face_model, Some(FaceModelId::YuNetDetector));
        assert_eq!(base.delete_face_model, Some(FaceModelId::SFaceRecognizer));
        assert_eq!(base.request_osm_tiles, vec![(3, 4, 2), (3, 5, 2)]);
        assert_eq!(
            base.reverse_geocode_photo,
            Some((PathBuf::from("/shoot/IMG_1.ARW"), 35.6762, 139.6503))
        );
        assert!(base.print_via_os_dialog);
        assert!(base.print_direct_to_printer);
        assert!(base.pick_print_icc);
        assert!(base.clear_print_icc);
        assert!(base.save_print_templates);
        assert!(base.export_slideshow_mp4);
        assert_eq!(
            base.seek_video_time,
            Some((PathBuf::from("/shoot/CLIP.MP4"), 12.5))
        );
        assert_eq!(
            base.capture_video_still,
            Some((PathBuf::from("/shoot/CLIP.MP4"), 12.5))
        );
        assert_eq!(
            base.export_graded_video,
            Some(PathBuf::from("/shoot/CLIP.MP4"))
        );
        assert!(base.detect_tether_camera);
        assert!(base.refresh_tether_settings);
        assert!(base.tether_capture_usb);
        assert_eq!(
            base.set_tether_config,
            Some(("iso".to_owned(), "800".to_owned()))
        );
        assert_eq!(base.toggle_tether_live_view, Some(true));
    }

    #[test]
    fn print_and_book_custom_loader_hooks_composite_developed_pixels() {
        let root =
            std::env::temp_dir().join(format!("rawr_mod_loader_hook_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        // Use virtual (non-existent) photo paths to prove the custom loader callback is invoked
        // rather than reading files from disk.
        let p1 = root.join("virtual_developed_01.arw");
        let p2 = root.join("virtual_developed_02.arw");
        let entries = vec![
            make_entry(p1.clone(), None, None, false),
            make_entry(p2.clone(), None, None, false),
        ];

        // 1. compose_print_sheet_rgba_with_loader
        let print_state = PrintViewState {
            layout: PrintLayout::SingleImage,
            paper: PaperSize::Custom,
            custom_w_in: 4.0,
            custom_h_in: 4.0,
            landscape: false,
            dpi: 100,
            margin_inches: 0.25,
            border: PrintBorder::None,
            crop_to_fill: true,
            ..Default::default()
        };
        let mut print_calls: Vec<(PathBuf, u32)> = Vec::new();
        let (w, h, rgba) = compose_print_sheet_rgba_with_loader(
            &print_state,
            &entries[..1],
            &mut |path, max_edge| {
                print_calls.push((path.to_path_buf(), max_edge));
                let mut px = Vec::with_capacity(64 * 64 * 4);
                for _ in 0..(64 * 64) {
                    px.extend_from_slice(&[24, 210, 175, 255]);
                }
                Some((64, 64, px))
            },
        );
        assert_eq!(print_calls.len(), 1);
        assert_eq!(print_calls[0].0, p1);
        assert!(print_calls[0].1 >= 64);
        assert_eq!((w, h), (400, 400));
        let center_idx = (((h / 2) * w + (w / 2)) * 4) as usize;
        assert!(rgba[center_idx] < 60);
        assert!(rgba[center_idx + 1] > 180);
        assert!(rgba[center_idx + 2] > 140);

        // 2. compose_print_pages_pdf_with_loader + export_print_sheet_tiff_with_loader
        let print_pdf_path = root.join("developed_print.pdf");
        let mut pdf_loader_calls = 0usize;
        let pdf_pages = compose_print_pages_pdf_with_loader(
            &print_state,
            &entries[..1],
            &print_pdf_path,
            &mut |_path, _max_edge| {
                pdf_loader_calls += 1;
                let mut px = Vec::with_capacity(32 * 32 * 4);
                for _ in 0..(32 * 32) {
                    px.extend_from_slice(&[200, 60, 180, 255]);
                }
                Some((32, 32, px))
            },
        )
        .unwrap();
        assert_eq!(pdf_pages, 1);
        assert_eq!(pdf_loader_calls, 1);
        let pdf_bytes = std::fs::read(&print_pdf_path).unwrap();
        assert!(pdf_bytes.starts_with(b"%PDF-1.4\n"));
        assert!(pdf_bytes.ends_with(b"%%EOF\n"));

        let tiff_path = root.join("developed_print.tif");
        let mut tiff_loader_calls = 0usize;
        export_print_sheet_tiff_with_loader(
            &print_state,
            &entries[..1],
            &tiff_path,
            &mut |_path, _max_edge| {
                tiff_loader_calls += 1;
                let mut px = Vec::with_capacity(32 * 32 * 4);
                for _ in 0..(32 * 32) {
                    px.extend_from_slice(&[90, 150, 230, 255]);
                }
                Some((32, 32, px))
            },
        )
        .unwrap();
        assert_eq!(tiff_loader_calls, 1);
        assert!(tiff_path.is_file());

        // 3. export_book_to_pdf_with_loader
        let mut book_state = BookViewState {
            title: "Developed Monograph".to_owned(),
            paper_theme: BookPaperTheme::White,
            ..Default::default()
        };
        book_state.populate_from_entries_if_empty(&entries);
        assert_eq!(book_state.pages.len(), 2);

        let book_pdf_path = root.join("developed_book.pdf");
        let mut book_calls: Vec<PathBuf> = Vec::new();
        let book_pages =
            export_book_to_pdf_with_loader(&book_state, &book_pdf_path, &mut |path, _max_edge| {
                book_calls.push(path.to_path_buf());
                let mut px = Vec::with_capacity(48 * 48 * 4);
                for _ in 0..(48 * 48) {
                    px.extend_from_slice(&[240, 140, 40, 255]);
                }
                Some((48, 48, px))
            })
            .unwrap();
        assert_eq!(book_pages, 2);
        assert!(book_calls.contains(&p1));
        assert!(book_calls.contains(&p2));
        let book_bytes = std::fs::read(&book_pdf_path).unwrap();
        assert!(book_bytes.starts_with(b"%PDF-1.4\n"));
        assert!(book_bytes.ends_with(b"%%EOF\n"));
        assert!(String::from_utf8_lossy(&book_bytes).contains("/Count 2"));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn tether_remote_controls_and_slideshow_export_render_cleanly_at_1024x700() {
        let ctx = egui::Context::default();
        let temp_cache =
            std::env::temp_dir().join(format!("rawr_modview_1024_test_{}", std::process::id()));
        let cache = ThumbnailCache::new(&temp_cache);
        let mut thumbs = ThumbnailTextureStore::new();

        let entries = vec![
            make_entry(PathBuf::from("/shoot/IMG_001.ARW"), None, None, false),
            make_entry(PathBuf::from("/shoot/IMG_002.ARW"), None, None, false),
        ];

        let input_1024x700 = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1024.0, 700.0))),
            time: Some(2.0),
            ..Default::default()
        };

        // Slideshow with Export MP4... idle and exporting_mp4 = true
        let mut slideshow_state = SlideshowState::default();
        assert!(!slideshow_state.exporting_mp4);
        let mut out = ctx.run_ui(input_1024x700.clone(), |ui| {
            let _ = render_slideshow_view(ui, &mut slideshow_state, &entries, &mut thumbs, &cache);
        });
        out.textures_delta.clear();

        slideshow_state.exporting_mp4 = true;
        let mut out = ctx.run_ui(input_1024x700.clone(), |ui| {
            let _ = render_slideshow_view(ui, &mut slideshow_state, &entries, &mut thumbs, &cache);
        });
        out.textures_delta.clear();

        // Tether bar with populated ISO / Shutter / Aperture choices + Live View active
        let mut tether_state = TetherSessionState {
            active: true,
            session_name: "Commercial Shoot".to_owned(),
            capture_dir: PathBuf::from("/shoot/tether_live"),
            trigger_command: String::new(),
            auto_develop: true,
            shot_count: 27,
            connected_camera: Some(rawr_platform::ConnectedCamera {
                model: "Sony ILCE-7RM5".to_owned(),
                port: "usb:002,005".to_owned(),
                backend: "gphoto2".to_owned(),
            }),
            camera_settings: rawr_platform::CameraSettings {
                iso: Some("400".to_owned()),
                shutter_speed: Some("1/250".to_owned()),
                aperture: Some("2.8".to_owned()),
                battery: Some("92%".to_owned()),
            },
            camera_choices: rawr_platform::CameraConfigChoices {
                iso: vec![
                    "100".to_owned(),
                    "200".to_owned(),
                    "400".to_owned(),
                    "800".to_owned(),
                ],
                shutter: vec![
                    "1/125".to_owned(),
                    "1/250".to_owned(),
                    "1/500".to_owned(),
                    "1/1000".to_owned(),
                ],
                aperture: vec![
                    "1.4".to_owned(),
                    "2.0".to_owned(),
                    "2.8".to_owned(),
                    "4.0".to_owned(),
                ],
            },
            live_view_active: true,
            tether_status: Some("EVF Live View streaming at 15 fps".to_owned()),
            apply_preset_on_capture: Some("Studio Neutral".to_owned()),
            available_preset_names: vec!["Studio Neutral".to_owned(), "Warm Film".to_owned()],
        };
        let mut out = ctx.run_ui(input_1024x700, |ui| {
            let _ = render_tether_bar(ui, &mut tether_state);
            egui::CentralPanel::default().show(ui, |_ui| {});
        });
        out.textures_delta.clear();

        let _ = std::fs::remove_dir_all(&temp_cache);
    }

    #[test]
    fn slideshow_modal_open_suppresses_hotkeys_and_map_clusters_many_pins() {
        let ctx = egui::Context::default();
        theme::apply_darkroom_theme(&ctx);

        let temp_cache =
            std::env::temp_dir().join(format!("rawr_modules_wave2a_test_{}", std::process::id()));
        let cache = ThumbnailCache::new(&temp_cache);
        let mut thumbs = ThumbnailTextureStore::new();

        // 1. Slideshow modal_open suppresses Escape, Space, ArrowRight
        let entries = vec![
            make_entry(
                PathBuf::from("/shoot/IMG_001.ARW"),
                Some(37.77),
                Some(-122.42),
                false,
            ),
            make_entry(
                PathBuf::from("/shoot/IMG_002.ARW"),
                Some(37.78),
                Some(-122.41),
                false,
            ),
        ];
        let mut slide = SlideshowState {
            playing: false,
            modal_open: true,
            ..Default::default()
        };
        let key_event = |key: Key| egui::Event::Key {
            key,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        };
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1024.0, 700.0))),
            time: Some(1.0),
            events: vec![
                key_event(Key::Escape),
                key_event(Key::Space),
                key_event(Key::ArrowRight),
            ],
            ..Default::default()
        };
        let mut act = ModulesAction::default();
        let mut out = ctx.run_ui(input.clone(), |ui| {
            act = render_slideshow_view(ui, &mut slide, &entries, &mut thumbs, &cache);
        });
        out.textures_delta.clear();
        assert!(!act.exit_slideshow, "modal_open must suppress Escape");
        assert!(!slide.playing, "modal_open must suppress Space");
        assert_eq!(
            slide.current_index, 0,
            "modal_open must suppress ArrowRight"
        );

        // Clearing modal_open restores Slideshow hotkeys.
        slide.modal_open = false;
        let mut out = ctx.run_ui(input, |ui| {
            act = render_slideshow_view(ui, &mut slide, &entries, &mut thumbs, &cache);
        });
        out.textures_delta.clear();
        assert!(act.exit_slideshow);
        assert!(slide.playing);
        assert_eq!(slide.current_index, 1);

        // 2. Map view handles 2,000 geotagged entries cleanly via O(N) grid clustering & virtualized sidebar.
        let many_entries: Vec<CatalogEntry> = (0..2000)
            .map(|i| {
                let lat = -60.0 + ((i % 120) as f64);
                let lon = -150.0 + ((i / 120) as f64) * 15.0 + ((i % 5) as f64) * 0.05;
                make_entry(
                    PathBuf::from(format!("/shoot/GEO_{i:04}.ARW")),
                    Some(lat),
                    Some(lon),
                    false,
                )
            })
            .collect();
        let mut map_state = MapViewState::default();
        let map_input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280.0, 760.0))),
            ..Default::default()
        };
        let mut map_act = ModulesAction::default();
        let mut out = ctx.run_ui(map_input, |ui| {
            map_act = render_map_view(ui, &mut map_state, &many_entries, None, &mut thumbs, &cache);
        });
        out.textures_delta.clear();
        assert!(!map_act.request_osm_tiles.is_empty());

        let _ = std::fs::remove_dir_all(&temp_cache);
    }
}
