//! Modal UI shell, Saved Camera Maps sidebar, Scan Selection tab, and Apply to Photos
//! tab for Intelligent Sensor Dust Removal.
//!
//! Strict View -> Action separation: no filesystem I/O, thread spawning, or `RawrApp`
//! mutations occur inside widget closures.

use super::consensus::ScanDiagnosis;
use super::model::{
    ApplyOptions, PhotoReviewRow, ScanOptions, SensorDefect, SensorDefectMap, SensorFingerprint,
};
use super::store::CorruptMapNotice;
use super::ui_preview::render_review_tab;
use super::worker::{JobProgress, MAX_SCAN_PHOTOS, ScanOutcome};
use crate::i18n::tr;
use crate::theme;
use egui::{Color32, Context, Id, RichText, TextureHandle, Ui, vec2};
use std::path::PathBuf;

const APPLY_ROWS_PER_PAGE: usize = 10;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum UiTab {
    #[default]
    Scan,
    Review,
    Apply,
}

/// UI-local form state owned by `SensorDust`.
pub(super) struct UiDraft {
    pub tab: UiTab,
    pub scan_options: ScanOptions,
    pub apply_options: ApplyOptions,
    pub map_name: String,
    pub map_notes: String,
    pub selected_defect_idx: Option<usize>,
    pub visualize_spots: bool,
    pub apply_page: usize,
    pub confirm_delete_id: Option<String>,
}

impl Default for UiDraft {
    fn default() -> Self {
        Self {
            tab: UiTab::Scan,
            scan_options: ScanOptions::default(),
            apply_options: ApplyOptions::default(),
            map_name: String::new(),
            map_notes: String::new(),
            selected_defect_idx: None,
            visualize_spots: false,
            apply_page: 0,
            confirm_delete_id: None,
        }
    }
}

impl UiDraft {
    pub(super) fn sync_from_map(&mut self, map: &SensorDefectMap) {
        self.map_name = map.name.clone();
        self.map_notes = map.notes.clone();
        self.selected_defect_idx = (!map.defects.is_empty()).then_some(0);
        self.confirm_delete_id = None;
    }
}

pub(super) struct UiView<'a> {
    pub maps: &'a [SensorDefectMap],
    pub selected_map_id: Option<&'a str>,
    pub active_saved_map: Option<&'a SensorDefectMap>,
    pub working_sensor: Option<&'a SensorFingerprint>,
    pub working_defects: &'a mut [SensorDefect],
    pub dirty: bool,
    pub selection_count: usize,
    pub selection_cameras: &'a [String],
    pub scan_progress: Option<&'a JobProgress>,
    pub check_progress: Option<&'a JobProgress>,
    pub applying_progress: Option<(usize, usize, bool)>,
    pub last_scan: Option<&'a ScanOutcome>,
    pub review_rows: &'a [PhotoReviewRow],
    pub full_preview_tex: Option<&'a TextureHandle>,
    pub before_crop_tex: Option<&'a TextureHandle>,
    pub after_crop_tex: Option<&'a TextureHandle>,
    pub preview_source_name: Option<&'a str>,
    pub can_undo_batch: bool,
    pub warnings: &'a [CorruptMapNotice],
    pub error: Option<&'a str>,
    pub status: Option<&'a str>,
}

pub(super) enum UiAction {
    None,
    Close,
    SelectMap(String),
    NewScanTab,
    StartScan,
    CancelScan,
    CheckSelection,
    CancelCheck,
    SelectDefect(usize),
    DefectsModified,
    PreviewModeChanged,
    MapMetadataChanged,
    SaveMap,
    RevertMap,
    DeleteMap(String),
    SwitchToApply,
    TogglePhotoRow(usize, bool),
    SelectAllPhotos(bool),
    ApplyOptionsChanged,
    ApplyToSelection,
    CancelApply,
    UndoBatchApply,
    QuarantineCorrupt(PathBuf),
    DismissError,
    DismissStatus,
}

pub(super) fn show_modal(ctx: &Context, draft: &mut UiDraft, view: &mut UiView<'_>) -> UiAction {
    let mut action = UiAction::None;
    let modal = egui::Modal::new(Id::unique("sensor-dust-removal")).show(ctx, |ui| {
        let avail = ctx.content_rect().size() - vec2(56.0, 72.0);
        let width = avail.x.clamp(560.0, 980.0);
        let body_h = (avail.y - 110.0).clamp(280.0, 580.0);
        ui.set_width(width);

        render_header(ui, view, &mut action);
        ui.separator();
        render_banners(ui, view, &mut action);

        ui.horizontal_top(|ui| {
            let sidebar_w = (width * 0.26).clamp(185.0, 245.0);
            ui.vertical(|ui| {
                ui.set_width(sidebar_w);
                render_maps_sidebar(ui, body_h, view, &mut action);
            });
            ui.separator();
            ui.vertical(|ui| {
                ui.set_width((width - sidebar_w - 24.0).max(320.0));
                render_workspace(ui, body_h, draft, view, &mut action);
            });
        });
    });
    if modal.should_close() {
        UiAction::Close
    } else {
        action
    }
}

fn render_header(ui: &mut Ui, view: &UiView<'_>, action: &mut UiAction) {
    ui.horizontal_wrapped(|ui| {
        ui.heading(tr("Intelligent Sensor Dust Removal"));
        ui.weak(tr("Local · Non-Destructive"));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let close_label = if view.applying_progress.is_some() {
                tr("Stop")
            } else {
                tr("Close")
            };
            if ui.button(close_label).clicked() {
                *action = if view.applying_progress.is_some() {
                    UiAction::CancelApply
                } else {
                    UiAction::Close
                };
            }
            ui.weak(tr_format!("{0} camera maps", view.maps.len()));
        });
    });
}

fn render_banners(ui: &mut Ui, view: &UiView<'_>, action: &mut UiAction) {
    if let Some(err) = view.error {
        ui.horizontal_wrapped(|ui| {
            ui.colored_label(ui.visuals().error_fg_color, err);
            if ui.small_button(tr("Dismiss")).clicked() {
                *action = UiAction::DismissError;
            }
        });
    }
    if let Some(msg) = view.status {
        ui.horizontal_wrapped(|ui| {
            ui.colored_label(Color32::from_rgb(134, 239, 172), msg);
            if ui.small_button(tr("Dismiss")).clicked() {
                *action = UiAction::DismissStatus;
            }
        });
    }
    if !view.warnings.is_empty() {
        egui::Frame::new()
            .fill(theme::BG_SURFACE)
            .inner_margin(6.0)
            .show(ui, |ui| {
                ui.colored_label(
                    Color32::from_rgb(250, 204, 21),
                    tr_format!(
                        "{0} saved camera map file(s) could not be loaded and were left untouched.",
                        view.warnings.len()
                    ),
                );
                for notice in view.warnings.iter().take(3) {
                    ui.horizontal_wrapped(|ui| {
                        ui.small(format!("{} — {}", notice.file_name, notice.reason));
                        if notice.can_quarantine
                            && ui.small_button(tr("Back up & quarantine")).clicked()
                        {
                            *action = UiAction::QuarantineCorrupt(notice.path.clone());
                        }
                    });
                }
            });
        ui.add_space(4.0);
    }
}

fn render_maps_sidebar(ui: &mut Ui, body_h: f32, view: &UiView<'_>, action: &mut UiAction) {
    ui.horizontal(|ui| {
        ui.strong(tr("Camera Maps"));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.small_button(tr("+ Scan")).clicked() {
                *action = UiAction::NewScanTab;
            }
        });
    });
    ui.add_space(4.0);

    egui::ScrollArea::vertical()
        .id_salt("sensor_dust_maps_list")
        .max_height((body_h - 32.0).max(140.0))
        .show(ui, |ui| {
            if view.maps.is_empty() {
                ui.weak(tr(
                    "No saved camera maps yet. Select 2+ diverse photos in Library and scan your sensor.",
                ));
                return;
            }
            for map in view.maps {
                let is_selected = view.selected_map_id == Some(map.id.as_str());
                let title = if is_selected && view.dirty {
                    format!("{} *", map.name)
                } else {
                    map.name.clone()
                };
                let (dust_n, px_n) = map.enabled_counts();
                let cam_matches = !map.sensor.camera_key.is_empty()
                    && view
                        .selection_cameras
                        .iter()
                        .any(|c| c == &map.sensor.camera_key);

                let frame = egui::Frame::new()
                    .inner_margin(6.0)
                    .corner_radius(4.0)
                    .fill(if is_selected {
                        ui.visuals().selection.bg_fill
                    } else {
                        theme::BG_SURFACE
                    });
                let resp = frame
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.label(RichText::new(title).strong());
                        ui.small(map.sensor.summary_label());
                        ui.horizontal_wrapped(|ui| {
                            ui.small(tr_format!("{0} dust · {1} pixels", dust_n, px_n));
                            if cam_matches {
                                ui.colored_label(
                                    Color32::from_rgb(134, 239, 172),
                                    tr("Matches camera"),
                                );
                            }
                        });
                    })
                    .response
                    .interact(egui::Sense::click());
                if resp.clicked() && !is_selected {
                    *action = UiAction::SelectMap(map.id.clone());
                }
                ui.add_space(4.0);
            }
        });
}

fn render_workspace(
    ui: &mut Ui,
    body_h: f32,
    draft: &mut UiDraft,
    view: &mut UiView<'_>,
    action: &mut UiAction,
) {
    ui.horizontal(|ui| {
        ui.selectable_value(&mut draft.tab, UiTab::Scan, tr("1. Scan Selection"));
        ui.add_enabled_ui(view.working_sensor.is_some(), |ui| {
            ui.selectable_value(&mut draft.tab, UiTab::Review, tr("2. Review & Preview"));
            ui.selectable_value(&mut draft.tab, UiTab::Apply, tr("3. Apply to Photos"));
        });
    });
    ui.separator();

    egui::ScrollArea::vertical()
        .id_salt(("sensor_dust_tab_body", draft.tab as u8))
        .max_height((body_h - 38.0).max(180.0))
        .show(ui, |ui| match draft.tab {
            UiTab::Scan => render_scan_tab(ui, draft, view, action),
            UiTab::Review => render_review_tab(ui, draft, view, action),
            UiTab::Apply => render_apply_tab(ui, draft, view, action),
        });
}

fn render_scan_tab(ui: &mut Ui, draft: &mut UiDraft, view: &UiView<'_>, action: &mut UiAction) {
    if let Some(progress) = view.scan_progress {
        let frac = if progress.total > 0 {
            progress.done as f32 / progress.total as f32
        } else {
            0.0
        };
        ui.strong(tr("Scanning Selection for Recurring Sensor Defects…"));
        ui.add(egui::ProgressBar::new(frac).text(tr_format!(
            "Analyzing photo {0} / {1}",
            progress.done,
            progress.total
        )));
        if !progress.current_name.is_empty() {
            ui.small(progress.current_name.as_str());
        }
        ui.add_space(6.0);
        if ui.button(tr("Cancel Scan")).clicked() {
            *action = UiAction::CancelScan;
        }
        return;
    }

    ui.strong(tr("Library Selection"));
    ui.label(tr_format!(
        "{0} photo(s) selected for sensor analysis.",
        view.selection_count
    ));
    if view.selection_count < 2 {
        ui.colored_label(
            Color32::from_rgb(250, 204, 21),
            tr("Select 2 or more diverse photos from the same camera in Library to separate sensor dust from scene details and stars."),
        );
    } else if view.selection_count > MAX_SCAN_PHOTOS {
        ui.small(tr_format!(
            "Large selection: up to {0} evenly spaced photos will be scanned for fast bounded analysis.",
            MAX_SCAN_PHOTOS
        ));
    }

    ui.add_space(6.0);
    ui.strong(tr("Detection Settings"));
    ui.add(
        egui::Slider::new(&mut draft.scan_options.sensitivity, 0.0..=1.0)
            .text(tr("Sensitivity"))
            .custom_formatter(|v, _| {
                if v < 0.33 {
                    format!("{} ({:.0}%)", tr("Conservative"), v * 100.0)
                } else if v > 0.67 {
                    format!("{} ({:.0}%)", tr("Sensitive"), v * 100.0)
                } else {
                    format!("{} ({:.0}%)", tr("Balanced"), v * 100.0)
                }
            }),
    );
    ui.checkbox(
        &mut draft.scan_options.detect_dust,
        tr("Detect recurring sensor dust specks"),
    );
    ui.checkbox(
        &mut draft.scan_options.detect_hot_pixels,
        tr("Detect recurring hot & dead pixels (native sensor resolution)"),
    );
    ui.weak(tr(
        "Requires recurrence across diverse scenes at identical sensor coordinates so stars, foliage, and static tripod details are avoided.",
    ));

    ui.add_space(8.0);
    let can_scan = view.selection_count >= 2
        && (draft.scan_options.detect_dust || draft.scan_options.detect_hot_pixels)
        && view.applying_progress.is_none();
    if ui
        .add_enabled(
            can_scan,
            egui::Button::new(RichText::new(tr("Scan Selected Photos")).strong()),
        )
        .clicked()
    {
        *action = UiAction::StartScan;
    }

    if let Some(scan) = view.last_scan {
        ui.add_space(10.0);
        ui.separator();
        ui.strong(tr("Last Scan Summary"));
        ui.small(scan.sensor.summary_label());
        match scan.consensus.diagnosis {
            ScanDiagnosis::InsufficientPhotos => {
                ui.colored_label(
                    Color32::from_rgb(250, 204, 21),
                    tr("Fewer than 2 compatible photos matched the primary camera/dimension/orientation."),
                );
            }
            ScanDiagnosis::InsufficientSceneDiversity {
                distinct_scenes,
                total_frames,
            } => {
                ui.colored_label(
                    Color32::from_rgb(250, 204, 21),
                    tr_format!(
                        "Selected {0} compatible photos represent only {1} distinct scene (tripod/burst). Include photos from different scenes or angles so stars and scene details are not mistaken for sensor dust.",
                        total_frames,
                        distinct_scenes
                    ),
                );
            }
            ScanDiagnosis::Ok => {
                ui.small(tr_format!(
                    "Analyzed {0} compatible photo(s) across {1} distinct scene(s) · Found {2} recurring defect(s).",
                    scan.analyzed_count,
                    scan.consensus.distinct_scene_count,
                    scan.consensus.defects.len()
                ));
                if scan.consensus.rejected_static_background > 0
                    || scan.consensus.rejected_non_recurring > 0
                {
                    ui.small(
                        RichText::new(tr_format!(
                            "Filtered out {0} non-recurring scene details/stars and {1} static-background matches.",
                            scan.consensus.rejected_non_recurring,
                            scan.consensus.rejected_static_background
                        ))
                        .color(theme::TEXT_MUTED),
                    );
                }
            }
        }
        if scan.skipped_incompatible > 0 || scan.failed_decode > 0 {
            ui.small(tr_format!(
                "Skipped {0} incompatible photo(s) (different camera, dimensions, or orientation) and {1} unreadable file(s).",
                scan.skipped_incompatible,
                scan.failed_decode
            ));
        }
        if let Some((kept, total)) = scan.sampled_from_total {
            ui.small(tr_format!(
                "Bounded scan sampled {0} of {1} unique selected photos.",
                kept,
                total
            ));
        }
    }
}

fn render_apply_tab(ui: &mut Ui, draft: &mut UiDraft, view: &UiView<'_>, action: &mut UiAction) {
    if let Some((done, total, stopping)) = view.applying_progress {
        let frac = if total > 0 {
            done as f32 / total as f32
        } else {
            0.0
        };
        ui.strong(if stopping {
            tr("Stopping Sensor Dust Apply…")
        } else {
            tr("Applying Non-Destructive Heal Spots…")
        });
        ui.add(egui::ProgressBar::new(frac).text(tr_format!("{0} / {1} photos", done, total)));
        if !stopping && ui.button(tr("Stop Applying")).clicked() {
            *action = UiAction::CancelApply;
        }
        return;
    }

    if let Some(progress) = view.check_progress {
        let frac = if progress.total > 0 {
            progress.done as f32 / progress.total as f32
        } else {
            0.0
        };
        ui.strong(tr("Checking Photo Compatibility & Transforms…"));
        ui.add(egui::ProgressBar::new(frac).text(tr_format!(
            "Checked {0} / {1}",
            progress.done,
            progress.total
        )));
        if !progress.current_name.is_empty() {
            ui.small(progress.current_name.as_str());
        }
        if ui.button(tr("Cancel Check")).clicked() {
            *action = UiAction::CancelCheck;
        }
        return;
    }

    if let Some(sensor) = view.working_sensor {
        ui.small(tr_format!("Active map target: {0}", sensor.summary_label()));
    }

    let mut opt_changed = false;
    opt_changed |= ui
        .checkbox(
            &mut draft.apply_options.replace_previous_auto_spots,
            tr("Replace previous sensor-dust spots (manual user spots are always protected)"),
        )
        .changed();
    opt_changed |= ui
        .checkbox(
            &mut draft.apply_options.allow_heavy_transforms,
            tr("Allow mapping onto photos with heavy perspective/warp transforms"),
        )
        .changed();
    if opt_changed {
        *action = UiAction::ApplyOptionsChanged;
    }

    ui.add_space(4.0);
    let ready_count = view
        .review_rows
        .iter()
        .filter(|r| r.selected && r.can_apply())
        .count();
    let eligible_count = view.review_rows.iter().filter(|r| r.can_apply()).count();

    ui.horizontal_wrapped(|ui| {
        if ui
            .add_enabled(
                view.selection_count > 0 && view.working_sensor.is_some(),
                egui::Button::new(tr("Check Selection Compatibility")),
            )
            .clicked()
        {
            *action = UiAction::CheckSelection;
        }
        if eligible_count > 0 {
            if ui.small_button(tr("All")).clicked() {
                *action = UiAction::SelectAllPhotos(true);
            }
            if ui.small_button(tr("None")).clicked() {
                *action = UiAction::SelectAllPhotos(false);
            }
        }
        let apply_btn = ui.add_enabled(
            ready_count > 0,
            egui::Button::new(
                RichText::new(tr_format!("Apply Heal Spots to {0} Photo(s)", ready_count)).strong(),
            ),
        );
        if apply_btn.clicked() {
            *action = UiAction::ApplyToSelection;
        }
        if view.can_undo_batch && ui.button(tr("Undo Last Apply")).clicked() {
            *action = UiAction::UndoBatchApply;
        }
    });

    ui.add_space(6.0);
    if view.review_rows.is_empty() {
        ui.weak(tr(
            "Click Check Selection Compatibility to verify camera, dimensions, orientation, active transforms, and user-spot protection for selected photos.",
        ));
        return;
    }

    let transformed_count = view
        .review_rows
        .iter()
        .filter(|r| r.plan.as_ref().is_some_and(|p| p.has_transforms))
        .count();
    if transformed_count > 0 {
        ui.small(
            RichText::new(tr_format!(
                "{0} photo(s) have active crop/geometry/optics transforms — spots are projected into post-transform coordinates.",
                transformed_count
            ))
            .color(theme::TEXT_MUTED),
        );
    }

    let total_pages = view.review_rows.len().div_ceil(APPLY_ROWS_PER_PAGE).max(1);
    if draft.apply_page >= total_pages {
        draft.apply_page = total_pages - 1;
    }
    if total_pages > 1 {
        ui.horizontal(|ui| {
            if ui
                .add_enabled(draft.apply_page > 0, egui::Button::new(tr("Previous")))
                .clicked()
            {
                draft.apply_page -= 1;
            }
            ui.label(format!("{} / {}", draft.apply_page + 1, total_pages));
            if ui
                .add_enabled(
                    draft.apply_page + 1 < total_pages,
                    egui::Button::new(tr("Next")),
                )
                .clicked()
            {
                draft.apply_page += 1;
            }
        });
    }

    let start = draft.apply_page * APPLY_ROWS_PER_PAGE;
    let end = (start + APPLY_ROWS_PER_PAGE).min(view.review_rows.len());
    for (offset, row) in view.review_rows[start..end].iter().enumerate() {
        let idx = start + offset;
        render_apply_photo_row(ui, idx, row, action);
    }
}

fn render_apply_photo_row(ui: &mut Ui, idx: usize, row: &PhotoReviewRow, action: &mut UiAction) {
    let can = row.can_apply();
    egui::Frame::new()
        .fill(theme::BG_SURFACE)
        .corner_radius(3.0)
        .inner_margin(egui::Margin::symmetric(6, 4))
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                let mut checked = row.selected && can;
                if ui
                    .add_enabled(can, egui::Checkbox::without_text(&mut checked))
                    .changed()
                {
                    *action = UiAction::TogglePhotoRow(idx, checked);
                }
                ui.strong(&row.display_name)
                    .on_hover_text(row.path.display().to_string());
                if let Some(err) = &row.compatibility_error {
                    ui.colored_label(ui.visuals().error_fg_color, err);
                } else if let Some(err) = &row.sidecar_error {
                    ui.colored_label(
                        ui.visuals().error_fg_color,
                        tr_format!("Sidecar error: {0}", err),
                    );
                } else if let Some(plan) = &row.plan {
                    let mut notes = Vec::new();
                    if !plan.added_spots.is_empty() {
                        notes.push(tr_format!("+{0} heal spot(s)", plan.added_spots.len()));
                    } else if plan.replaced_auto_spots > 0 {
                        notes.push(tr_format!(
                            "Remove {0} old sensor spot(s)",
                            plan.replaced_auto_spots
                        ));
                    } else {
                        notes.push(tr("No spot changes").to_owned());
                    }
                    if plan.protected_user_spots > 0 {
                        notes.push(tr_format!(
                            "{0} user spot(s) protected",
                            plan.protected_user_spots
                        ));
                    }
                    if plan.skipped_overlap_user > 0 {
                        notes.push(tr_format!(
                            "{0} skipped (user spot overlap)",
                            plan.skipped_overlap_user
                        ));
                    }
                    if plan.skipped_outside_crop > 0 {
                        notes.push(tr_format!("{0} outside crop", plan.skipped_outside_crop));
                    }
                    if plan.skipped_capacity > 0 {
                        notes.push(tr_format!(
                            "{0} omitted (32 spot limit)",
                            plan.skipped_capacity
                        ));
                    }
                    if plan.skipped_unsafe_transform > 0 {
                        notes.push(tr_format!(
                            "{0} skipped (unsafe transform)",
                            plan.skipped_unsafe_transform
                        ));
                    }
                    ui.small(notes.join(" · "));
                }
            });
            if let Some(tx_note) = &row.transform_summary {
                let color = if row.plan.as_ref().is_some_and(|p| p.heavy_transform_warning) {
                    Color32::from_rgb(250, 204, 21)
                } else {
                    theme::TEXT_MUTED
                };
                ui.small(RichText::new(tr_format!("Transforms: {0}", tx_note)).color(color));
            }
        });
    ui.add_space(3.0);
}
