//! Studio SD Card / Folder Import & Ingest Wizard for `rawr`.
//!
//! Scans a source folder or memory card on a background thread, presents a virtualized
//! 4-column thumbnail picker with duplicate detection, and executes non-blocking
//! copy/move/add-in-place ingest with date-based folder organization, template renaming,
//! and automatic preset / album / keyword / rating / flag application.

use crate::i18n::tr;
use crate::library_view::ThumbnailTextureStore;
use crate::theme;
use crate::widgets::paint_five_point_star;
use egui::{
    Align, Align2, Color32, CornerRadius, FontId, Margin, Pos2, Rect, RichText, ScrollArea, Sense,
    Stroke, StrokeKind, Vec2,
};
use rawr_catalog::{
    Album, FolderOrganization, IngestCandidate, IngestMode, IngestOptions, IngestProgress,
    ThumbnailCache, execute_ingest, format_ingest_filename, scan_ingest_candidates,
};
use rawr_core::{PickFlag, Preset};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::sync::{Arc, Mutex};
use tracing::info;

const COLOR_STAR_ON: Color32 = Color32::from_rgb(234, 179, 8);
const COLOR_STAR_OFF: Color32 = Color32::from_rgb(76, 76, 86);
const COLOR_DUPLICATE_BG: Color32 = Color32::from_rgb(217, 119, 6);
const COLOR_SUCCESS: Color32 = Color32::from_rgb(34, 197, 94);
const COLOR_WARNING: Color32 = Color32::from_rgb(234, 179, 8);
const COLOR_ERROR: Color32 = Color32::from_rgb(248, 113, 113);
const COLOR_PICKED: Color32 = Color32::from_rgb(34, 197, 94);

const UV_FULL: Rect = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
const GRID_COLS: usize = 4;

/// Summary returned once by [`ImportDialogState::poll`] when an ingest run completes.
#[derive(Debug, Clone)]
pub struct ImportCompletion {
    pub imported_paths: Vec<PathBuf>,
    pub dest_dir: PathBuf,
    pub target_album_id: Option<i64>,
    pub skipped_duplicates: usize,
    pub errors: Vec<String>,
}

/// Modal state and asynchronous scan/ingest workers for the Import Photos wizard.
pub struct ImportDialogState {
    pub open: bool,
    pub options: IngestOptions,
    pub candidates: Vec<IngestCandidate>,
    pub keywords_input: String,
    pub rename_enabled: bool,
    pub rename_template: String,
    pub selected_preset_id: Option<String>,
    pub scanning: bool,

    scan_rx: Option<Receiver<Vec<IngestCandidate>>>,
    progress: Arc<Mutex<IngestProgress>>,
    cancel_flag: Arc<AtomicBool>,
    is_running: bool,
    completion_emitted: bool,
    run_dest_dir: PathBuf,
    run_target_album_id: Option<i64>,
}

impl Default for ImportDialogState {
    fn default() -> Self {
        Self::new()
    }
}

impl ImportDialogState {
    pub fn new() -> Self {
        Self {
            open: false,
            options: IngestOptions::default(),
            candidates: Vec::new(),
            keywords_input: String::new(),
            rename_enabled: false,
            rename_template: "{date}_{orig}".to_owned(),
            selected_preset_id: None,
            scanning: false,
            scan_rx: None,
            progress: Arc::new(Mutex::new(IngestProgress::default())),
            cancel_flag: Arc::new(AtomicBool::new(false)),
            is_running: false,
            completion_emitted: true,
            run_dest_dir: PathBuf::new(),
            run_target_album_id: None,
        }
    }

    /// Opens the import modal and pre-populates the destination folder if none is set yet.
    pub fn open_with_defaults(&mut self, default_dest: Option<PathBuf>) {
        self.open = true;
        if let Some(dest) = default_dest
            && self.options.dest_dir.as_os_str().is_empty()
        {
            self.options.dest_dir = dest;
        }
        if !self.is_running()
            && self.completion_emitted
            && let Ok(mut p) = self.progress.lock()
        {
            *p = IngestProgress::default();
        }
    }

    /// Spawns a background scan of `source_dir` for supported photos and duplicate matching.
    pub fn start_scan(&mut self, source_dir: PathBuf, ctx: egui::Context) {
        self.options.source_dir = source_dir.clone();
        self.candidates.clear();
        self.scanning = true;

        let include_subfolders = self.options.include_subfolders;
        let dest_opt = if self.options.mode != IngestMode::AddInPlace
            && !self.options.dest_dir.as_os_str().is_empty()
        {
            Some(self.options.dest_dir.clone())
        } else {
            None
        };

        let (tx, rx) = mpsc::channel();
        self.scan_rx = Some(rx);

        std::thread::spawn(move || {
            let found =
                scan_ingest_candidates(&source_dir, include_subfolders, dest_opt.as_deref());
            let _ = tx.send(found);
            ctx.request_repaint();
        });
    }

    /// Returns `true` while an ingest worker thread is actively running.
    pub fn is_running(&mut self) -> bool {
        let snap = self.progress_snapshot();
        if self.is_running && snap.finished {
            self.is_running = false;
        }
        self.is_running
    }

    /// Drains finished background scan results and returns `Some(ImportCompletion)`
    /// exactly once when an ingest batch finishes.
    pub fn poll(&mut self, ctx: &egui::Context) -> Option<ImportCompletion> {
        if let Some(rx) = &self.scan_rx {
            match rx.try_recv() {
                Ok(found) => {
                    self.candidates = found;
                    self.scanning = false;
                    self.scan_rx = None;
                    ctx.request_repaint();
                }
                Err(TryRecvError::Disconnected) => {
                    self.scanning = false;
                    self.scan_rx = None;
                }
                Err(TryRecvError::Empty) => {}
            }
        }

        if !self.completion_emitted {
            let snap = self.progress_snapshot();
            if snap.finished {
                self.is_running = false;
                self.completion_emitted = true;
                return Some(ImportCompletion {
                    imported_paths: snap.imported_paths,
                    dest_dir: self.run_dest_dir.clone(),
                    target_album_id: self.run_target_album_id,
                    skipped_duplicates: snap.skipped_duplicates,
                    errors: snap.errors,
                });
            }
        }

        None
    }

    fn progress_snapshot(&self) -> IngestProgress {
        self.progress.lock().map(|p| p.clone()).unwrap_or_default()
    }

    fn effective_selected_count(&self) -> usize {
        self.candidates
            .iter()
            .filter(|c| c.selected && !(self.options.skip_duplicates && c.is_duplicate))
            .count()
    }

    fn start_ingest(&mut self, presets: &[Preset], ctx: egui::Context) {
        if self.is_running() {
            return;
        }

        let mut run_options = self.options.clone();
        run_options.rename_template =
            if self.rename_enabled && run_options.mode != IngestMode::AddInPlace {
                let tmpl = self.rename_template.trim();
                if tmpl.is_empty() {
                    None
                } else {
                    Some(tmpl.to_owned())
                }
            } else {
                None
            };
        run_options.apply_preset = self
            .selected_preset_id
            .as_deref()
            .and_then(|id| presets.iter().find(|p| p.id == id))
            .cloned();
        run_options.add_keywords = self
            .keywords_input
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .collect();

        let total = self.effective_selected_count();
        let candidates_snapshot = self.candidates.clone();

        self.cancel_flag.store(false, Ordering::Release);
        if let Ok(mut p) = self.progress.lock() {
            *p = IngestProgress {
                total,
                ..Default::default()
            };
        }
        self.is_running = true;
        self.completion_emitted = false;
        self.run_dest_dir = if run_options.mode == IngestMode::AddInPlace {
            run_options.source_dir.clone()
        } else {
            run_options.dest_dir.clone()
        };
        self.run_target_album_id = run_options.target_album_id;

        let progress = Arc::clone(&self.progress);
        let cancel_flag = Arc::clone(&self.cancel_flag);

        info!(
            count = total,
            mode = ?run_options.mode,
            source = %run_options.source_dir.display(),
            dest = %run_options.dest_dir.display(),
            "starting background photo ingest"
        );

        std::thread::spawn(move || {
            let final_report =
                execute_ingest(&candidates_snapshot, &run_options, &cancel_flag, |p| {
                    if let Ok(mut lock) = progress.lock() {
                        *lock = p.clone();
                    }
                    ctx.request_repaint();
                });
            if let Ok(mut lock) = progress.lock() {
                *lock = final_report;
            }
            ctx.request_repaint();
        });
    }

    /// Renders the centered Import Photos modal window.
    pub fn show(
        &mut self,
        ctx: &egui::Context,
        presets: &[Preset],
        albums: &[Album],
        thumbs: &mut ThumbnailTextureStore,
        cache: &ThumbnailCache,
    ) {
        let running = self.is_running();
        let snap = self.progress_snapshot();

        if !self.open {
            return;
        }

        let mut open = self.open;
        let mut close = false;
        let mut trigger_scan_dir: Option<PathBuf> = None;
        let mut trigger_import = false;

        let window_frame = egui::Frame::window(&ctx.global_style())
            .fill(theme::BG_PANEL)
            .stroke(Stroke::new(1.0, Color32::from_gray(72)));

        let body_max_h = (ctx.content_rect().height() - 175.0).max(340.0);
        let show_progress = running || snap.total > 0 || !snap.errors.is_empty();
        let split_body_h = if show_progress {
            (body_max_h - 118.0).max(240.0)
        } else {
            (body_max_h - 46.0).max(280.0)
        };

        egui::Window::new(tr("Import Photos"))
            .id(egui::Id::unique("rawr_import_modal"))
            .open(&mut open)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .collapsible(false)
            .resizable(false)
            .frame(window_frame)
            .default_width(920.0)
            .show(ctx, |ui| {
                ui.set_min_width(896.0);
                ui.set_max_width(920.0);

                // --- Top Bar: Source Picker, Subfolders, Rescan & Mode Selector ---
                ui.add_enabled_ui(!running, |ui| {
                    egui::Frame::new()
                        .fill(theme::BG_SURFACE)
                        .corner_radius(CornerRadius::same(6))
                        .inner_margin(Margin::symmetric(10, 8))
                        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                if ui.button(tr("Choose Source / SD Card...")).clicked()
                                    && let Some(folder) = rfd::FileDialog::new()
                                        .set_title(tr("Choose Source Folder or SD Card"))
                                        .pick_folder()
                                {
                                    trigger_scan_dir = Some(folder);
                                }

                                let src_display = if self.options.source_dir.as_os_str().is_empty() {
                                    tr("No source selected").to_owned()
                                } else {
                                    self.options.source_dir.display().to_string()
                                };
                                egui::Frame::new()
                                    .fill(theme::BG_CANVAS)
                                    .corner_radius(CornerRadius::same(4))
                                    .inner_margin(Margin::symmetric(8, 4))
                                    .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                                    .show(ui, |ui| {
                                        ui.set_width(220.0);
                                        let color = if self.options.source_dir.as_os_str().is_empty()
                                        {
                                            theme::TEXT_MUTED
                                        } else {
                                            theme::TEXT_PRIMARY
                                        };
                                        ui.add(
                                            egui::Label::new(
                                                RichText::new(&src_display)
                                                    .monospace()
                                                    .size(11.0)
                                                    .color(color),
                                            )
                                            .truncate(),
                                        )
                                        .on_hover_text(&src_display);
                                    });

                                if ui
                                    .checkbox(
                                        &mut self.options.include_subfolders,
                                        tr("Include Subfolders"),
                                    )
                                    .changed()
                                    && !self.options.source_dir.as_os_str().is_empty()
                                {
                                    trigger_scan_dir = Some(self.options.source_dir.clone());
                                }

                                let can_rescan =
                                    !self.options.source_dir.as_os_str().is_empty() && !self.scanning;
                                if ui
                                    .add_enabled(can_rescan, egui::Button::new(tr("Rescan")))
                                    .clicked()
                                {
                                    trigger_scan_dir = Some(self.options.source_dir.clone());
                                }

                                ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                                    for (mode, label) in [
                                        (IngestMode::AddInPlace, tr("Add in Place")),
                                        (IngestMode::Move, tr("Move")),
                                        (IngestMode::Copy, tr("Copy")),
                                    ] {
                                        let selected = self.options.mode == mode;
                                        if ui
                                            .add(egui::Button::selectable(selected, label))
                                            .clicked()
                                            && !selected
                                        {
                                            self.options.mode = mode;
                                        }
                                    }
                                });
                            });
                        });
                });

                ui.add_space(8.0);

                // --- Split 2-Column Body (Left ~62% Candidate Grid | Right ~38% Inspector) ---
                let avail_w = ui.available_width();
                let gap_w = 12.0;
                let left_w = ((avail_w - gap_w) * 0.62).floor().max(420.0);
                let right_w = (avail_w - gap_w - left_w).max(260.0);

                ui.horizontal_top(|ui| {
                    ui.spacing_mut().item_spacing.x = gap_w;

                    // LEFT COLUMN: Candidate Photo Picker Grid
                    ui.vertical(|ui| {
                        ui.set_width(left_w);
                        ui.set_min_height(split_body_h);
                        ui.set_max_height(split_body_h);

                        let total_found = self.candidates.len();
                        let selected_eff = self.effective_selected_count();
                        let dup_count = self.candidates.iter().filter(|c| c.is_duplicate).count();

                        // Grid header toolbar
                        ui.add_enabled_ui(!running && !self.scanning, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing.x = 6.0;
                                if ui
                                    .add_enabled(total_found > 0, egui::Button::new(tr("Check All")).small())
                                    .clicked()
                                {
                                    for c in &mut self.candidates {
                                        c.selected = true;
                                    }
                                }
                                if ui
                                    .add_enabled(
                                        total_found > 0,
                                        egui::Button::new(tr("Uncheck All")).small(),
                                    )
                                    .clicked()
                                {
                                    for c in &mut self.candidates {
                                        c.selected = false;
                                    }
                                }
                                if ui
                                    .add_enabled(total_found > 0, egui::Button::new(tr("New Only")).small())
                                    .on_hover_text(tr("Select only photos not suspected as duplicates"))
                                    .clicked()
                                {
                                    for c in &mut self.candidates {
                                        c.selected = !c.is_duplicate;
                                    }
                                }

                                ui.checkbox(
                                    &mut self.options.skip_duplicates,
                                    tr("Skip Suspected Duplicates"),
                                );

                                ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                                    let badge_text = if dup_count > 0 {
                                        tr_format!("{0} of {1} selected ({2} dup)", selected_eff, total_found, dup_count)
                                    } else {
                                        tr_format!("{0} of {1} selected", selected_eff, total_found)
                                    };
                                    egui::Frame::new()
                                        .fill(theme::BG_CONTROL)
                                        .corner_radius(CornerRadius::same(4))
                                        .inner_margin(Margin::symmetric(7, 2))
                                        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                                        .show(ui, |ui| {
                                            ui.label(
                                                RichText::new(badge_text)
                                                    .monospace()
                                                    .size(10.5)
                                                    .color(theme::TEXT_PRIMARY),
                                            );
                                        });
                                });
                            });
                        });

                        ui.add_space(6.0);

                        let grid_box_h = (split_body_h - 36.0).max(180.0);
                        egui::Frame::new()
                            .fill(theme::BG_CANVAS)
                            .corner_radius(CornerRadius::same(6))
                            .inner_margin(Margin::same(8))
                            .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                            .show(ui, |ui| {
                                ui.set_width((left_w - 18.0).max(380.0));
                                ui.set_min_height((grid_box_h - 18.0).max(160.0));

                                if self.scanning {
                                    ui.allocate_ui_with_layout(
                                        Vec2::new(ui.available_width(), (grid_box_h - 20.0).max(160.0)),
                                        egui::Layout::centered_and_justified(egui::Direction::TopDown),
                                        |ui| {
                                            ui.vertical_centered(|ui| {
                                                ui.spinner();
                                                ui.add_space(8.0);
                                                ui.label(
                                                    RichText::new(tr("Scanning source folder..."))
                                                        .size(12.5)
                                                        .color(theme::TEXT_PRIMARY),
                                                );
                                            });
                                        },
                                    );
                                } else if self.options.source_dir.as_os_str().is_empty() {
                                    ui.allocate_ui_with_layout(
                                        Vec2::new(ui.available_width(), (grid_box_h - 20.0).max(160.0)),
                                        egui::Layout::centered_and_justified(egui::Direction::TopDown),
                                        |ui| {
                                            ui.vertical_centered(|ui| {
                                                ui.label(
                                                    RichText::new(tr("Select an SD card or folder to import"))
                                                        .strong()
                                                        .size(13.5)
                                                        .color(theme::TEXT_PRIMARY),
                                                );
                                                ui.add_space(6.0);
                                                ui.label(
                                                    RichText::new(
                                                        tr("RAW, DNG, JPEG, TIFF, and PNG photos will appear here for visual selection."),
                                                    )
                                                    .size(11.0)
                                                    .color(theme::TEXT_MUTED),
                                                );
                                                ui.add_space(10.0);
                                                if ui
                                                    .add_enabled(
                                                        !running,
                                                        egui::Button::new(tr("  Choose Source / SD Card...  ")),
                                                    )
                                                    .clicked()
                                                    && let Some(folder) = rfd::FileDialog::new()
                                                        .set_title(tr("Choose Source Folder or SD Card"))
                                                        .pick_folder()
                                                {
                                                    trigger_scan_dir = Some(folder);
                                                }
                                            });
                                        },
                                    );
                                } else if self.candidates.is_empty() {
                                    ui.allocate_ui_with_layout(
                                        Vec2::new(ui.available_width(), (grid_box_h - 20.0).max(160.0)),
                                        egui::Layout::centered_and_justified(egui::Direction::TopDown),
                                        |ui| {
                                            ui.vertical_centered(|ui| {
                                                ui.label(
                                                    RichText::new(tr("No supported photos found"))
                                                        .strong()
                                                        .size(13.0)
                                                        .color(theme::TEXT_PRIMARY),
                                                );
                                                ui.add_space(4.0);
                                                ui.label(
                                                    RichText::new(
                                                        tr("Try enabling \"Include Subfolders\" or choosing another source directory."),
                                                    )
                                                    .size(11.0)
                                                    .color(theme::TEXT_MUTED),
                                                );
                                            });
                                        },
                                    );
                                } else {
                                    let gap = 8.0;
                                    let inner_w = (ui.available_width() - 12.0).max(320.0);
                                    let card_w = ((inner_w - gap * (GRID_COLS as f32 - 1.0))
                                        / GRID_COLS as f32)
                                        .max(92.0);
                                    let thumb_h = (card_w * 0.72).round();
                                    let card_h = thumb_h + 44.0;
                                    let num_rows = self.candidates.len().div_ceil(GRID_COLS);
                                    let skip_dups = self.options.skip_duplicates;

                                    ScrollArea::vertical()
                                        .id_salt("rawr_import_candidates_scroll")
                                        .max_height((grid_box_h - 18.0).max(160.0))
                                        .auto_shrink([false, false])
                                        .show_rows(ui, card_h, num_rows, |ui, row_range| {
                                            ui.spacing_mut().item_spacing = Vec2::new(gap, gap);
                                            for row in row_range {
                                                let start = row * GRID_COLS;
                                                let end = (start + GRID_COLS).min(self.candidates.len());
                                                ui.horizontal(|ui| {
                                                    ui.spacing_mut().item_spacing.x = gap;
                                                    for candidate in &mut self.candidates[start..end] {
                                                        let tex = thumbs.get_or_request(
                                                            &candidate.path,
                                                            cache,
                                                            ctx,
                                                        );
                                                        render_candidate_card(
                                                            ui,
                                                            candidate,
                                                            tex,
                                                            skip_dups,
                                                            !running,
                                                            Vec2::new(card_w, card_h),
                                                            thumb_h,
                                                        );
                                                    }
                                                });
                                            }
                                        });
                                }
                            });
                    });

                    // RIGHT COLUMN: Ingest Settings Inspector
                    ui.vertical(|ui| {
                        ui.set_width(right_w);
                        ui.set_min_height(split_body_h);
                        ui.set_max_height(split_body_h);

                        egui::Frame::new()
                            .fill(theme::BG_SURFACE)
                            .corner_radius(CornerRadius::same(6))
                            .inner_margin(Margin::same(10))
                            .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                            .show(ui, |ui| {
                                ScrollArea::vertical()
                                    .id_salt("rawr_import_inspector_scroll")
                                    .max_height((split_body_h - 22.0).max(180.0))
                                    .auto_shrink([false, false])
                                    .show(ui, |ui| {
                                        ui.set_width((right_w - 30.0).max(220.0));
                                        ui.add_enabled_ui(!running, |ui| {
                                            self.render_inspector(
                                                ui,
                                                presets,
                                                albums,
                                                &mut trigger_scan_dir,
                                            );
                                        });
                                    });
                            });
                    });
                });

                // --- Progress Panel (Running or Completed) ---
                if show_progress {
                    ui.add_space(8.0);
                    render_ingest_progress(ui, running, &snap);
                }

                ui.add_space(10.0);
                ui.separator();
                ui.add_space(6.0);

                // --- Pinned Footer ---
                let import_count = self.effective_selected_count();
                let needs_dest = self.options.mode != IngestMode::AddInPlace
                    && self.options.dest_dir.as_os_str().is_empty();
                let can_import = !self.scanning && import_count > 0 && !needs_dest;

                ui.horizontal(|ui| {
                    if !running {
                        if needs_dest {
                            ui.label(
                                RichText::new(tr("Choose a destination folder for Copy / Move."))
                                    .size(11.0)
                                    .color(COLOR_WARNING),
                            );
                        } else if self.scanning {
                            ui.label(
                                RichText::new(tr("Scanning source directory..."))
                                    .size(11.0)
                                    .color(theme::TEXT_MUTED),
                            );
                        } else if import_count == 0 && !self.candidates.is_empty() {
                            ui.label(
                                RichText::new(tr("Select at least one photo to import."))
                                    .size(11.0)
                                    .color(theme::TEXT_MUTED),
                            );
                        }
                    }

                    ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                        if running {
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new(tr("Cancel Import"))
                                            .strong()
                                            .color(Color32::WHITE),
                                    )
                                    .fill(Color32::from_rgb(185, 28, 28)),
                                )
                                .clicked()
                            {
                                self.cancel_flag.store(true, Ordering::Release);
                            }
                        } else {
                            let import_label = if import_count == 1 {
                                tr("  Import 1 Photo  ").to_owned()
                            } else {
                                tr_format!("  Import {0} Photos  ", import_count)
                            };
                            let import_btn = egui::Button::new(
                                RichText::new(import_label).strong().color(Color32::WHITE),
                            )
                            .fill(theme::ACCENT_INDIGO);
                            if ui.add_enabled(can_import, import_btn).clicked() {
                                trigger_import = true;
                            }
                            if ui.button(tr("Close")).clicked() {
                                close = true;
                            }
                        }
                    });
                });
            });

        if !running {
            self.open = open && !close;
        }

        if let Some(dir) = trigger_scan_dir {
            self.start_scan(dir, ctx.clone());
        }
        if trigger_import {
            self.start_ingest(presets, ctx.clone());
        }
    }

    fn render_inspector(
        &mut self,
        ui: &mut egui::Ui,
        presets: &[Preset],
        albums: &[Album],
        trigger_scan_dir: &mut Option<PathBuf>,
    ) {
        let field_w = (ui.available_width() - 4.0).max(180.0);

        // 1. Destination (Copy / Move modes)
        if self.options.mode != IngestMode::AddInPlace {
            section_label(ui, tr("DESTINATION"));
            let dest_display = if self.options.dest_dir.as_os_str().is_empty() {
                tr("Not selected").to_owned()
            } else {
                self.options.dest_dir.display().to_string()
            };
            ui.horizontal(|ui| {
                egui::Frame::new()
                    .fill(theme::BG_CANVAS)
                    .corner_radius(CornerRadius::same(4))
                    .inner_margin(Margin::symmetric(8, 4))
                    .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                    .show(ui, |ui| {
                        ui.set_width((field_w - 118.0).max(96.0));
                        let color = if self.options.dest_dir.as_os_str().is_empty() {
                            theme::TEXT_MUTED
                        } else {
                            theme::TEXT_PRIMARY
                        };
                        ui.add(
                            egui::Label::new(
                                RichText::new(&dest_display)
                                    .monospace()
                                    .size(10.5)
                                    .color(color),
                            )
                            .truncate(),
                        )
                        .on_hover_text(&dest_display);
                    });

                if ui.button(tr("Choose Folder...")).clicked()
                    && let Some(folder) = rfd::FileDialog::new()
                        .set_title(tr("Choose Import Destination Folder"))
                        .pick_folder()
                {
                    self.options.dest_dir = folder;
                    if !self.options.source_dir.as_os_str().is_empty() {
                        *trigger_scan_dir = Some(self.options.source_dir.clone());
                    }
                }
            });

            ui.add_space(6.0);
            ui.label(
                RichText::new(tr("Organize"))
                    .size(11.0)
                    .color(theme::TEXT_MUTED),
            );
            egui::ComboBox::from_id_salt("rawr_import_org_combo")
                .width(field_w)
                .selected_text(folder_org_label(self.options.organization))
                .show_ui(ui, |ui| {
                    for org in FolderOrganization::ALL {
                        ui.selectable_value(
                            &mut self.options.organization,
                            org,
                            folder_org_label(org),
                        );
                    }
                });
            ui.add_space(10.0);
        } else {
            section_label(ui, tr("DESTINATION"));
            ui.label(
                RichText::new(tr("Photos will be indexed in their current location without copying or moving files."))
                    .size(11.0)
                    .color(theme::TEXT_MUTED),
            );
            ui.add_space(10.0);
        }

        // 2. File Renaming
        section_label(ui, tr("FILE RENAMING"));
        let rename_allowed = self.options.mode != IngestMode::AddInPlace;
        ui.add_enabled_ui(rename_allowed, |ui| {
            ui.checkbox(&mut self.rename_enabled, tr("Rename on import"));
            if !rename_allowed {
                ui.label(
                    RichText::new(tr("Available in Copy or Move mode."))
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                );
            } else if self.rename_enabled {
                ui.add_space(4.0);
                ui.add(
                    egui::TextEdit::singleline(&mut self.rename_template)
                        .hint_text("{date}_{orig}")
                        .desired_width(field_w),
                );
                let sample = self.candidates.first();
                let sample_name = sample.map_or("DSC0042.ARW", |c| c.file_name.as_str());
                let sample_date = sample.map_or("2026-12-25", |c| c.capture_date.as_str());
                let sample_cam = sample
                    .and_then(|c| c.camera_model.as_deref())
                    .or(Some("A7RV"));
                let preview = format_ingest_filename(
                    &self.rename_template,
                    sample_name,
                    sample_date,
                    sample_cam,
                    1,
                );
                ui.add_space(2.0);
                ui.add(
                    egui::Label::new(
                        RichText::new(tr_format!("Example: {0}", preview))
                            .monospace()
                            .size(10.5)
                            .color(theme::TEXT_PRIMARY),
                    )
                    .truncate(),
                )
                .on_hover_text(&preview);
                ui.label(
                    RichText::new(tr("Tokens: {orig}  {date}  {camera}  {seq:04}"))
                        .size(10.0)
                        .color(theme::TEXT_MUTED),
                );
            }
        });

        ui.add_space(10.0);

        // 3. Apply During Import
        section_label(ui, tr("APPLY DURING IMPORT"));

        // Develop Preset
        ui.label(
            RichText::new(tr("Develop Preset"))
                .size(11.0)
                .color(theme::TEXT_MUTED),
        );
        let selected_preset_label = self
            .selected_preset_id
            .as_deref()
            .and_then(|id| presets.iter().find(|p| p.id == id))
            .map_or(tr("None").to_owned(), |p| {
                format!("{} ({})", p.name, p.category)
            });
        egui::ComboBox::from_id_salt("rawr_import_preset_combo")
            .width(field_w)
            .selected_text(selected_preset_label)
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut self.selected_preset_id, None, tr("None"));
                for preset in presets {
                    ui.selectable_value(
                        &mut self.selected_preset_id,
                        Some(preset.id.clone()),
                        format!("{} ({})", preset.name, preset.category),
                    );
                }
            });

        ui.add_space(6.0);

        // Add to Album
        ui.label(
            RichText::new(tr("Add to Album"))
                .size(11.0)
                .color(theme::TEXT_MUTED),
        );
        let selected_album_label = self
            .options
            .target_album_id
            .and_then(|id| albums.iter().find(|a| a.id == id))
            .map_or(tr("None").to_owned(), |a| a.name.clone());
        egui::ComboBox::from_id_salt("rawr_import_album_combo")
            .width(field_w)
            .selected_text(selected_album_label)
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut self.options.target_album_id, None, tr("None"));
                for album in albums {
                    ui.selectable_value(
                        &mut self.options.target_album_id,
                        Some(album.id),
                        format!("{} ({})", album.name, album.photo_count),
                    );
                }
            });

        ui.add_space(6.0);

        // Keywords
        ui.label(
            RichText::new(tr("Keywords (comma-separated)"))
                .size(11.0)
                .color(theme::TEXT_MUTED),
        );
        ui.add(
            egui::TextEdit::singleline(&mut self.keywords_input)
                .hint_text(tr("travel, studio, client"))
                .desired_width(field_w),
        );

        ui.add_space(8.0);

        // Initial Rating (0-5 clickable stars)
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(tr("Initial Rating"))
                    .size(11.0)
                    .color(theme::TEXT_MUTED),
            );
            ui.add_space(6.0);
            for star in 1u8..=5 {
                let lit = self.options.initial_rating >= star;
                let (rect, resp) = ui.allocate_exact_size(Vec2::splat(18.0), Sense::click());
                paint_five_point_star(
                    ui.painter(),
                    rect.center(),
                    6.5,
                    if lit { COLOR_STAR_ON } else { COLOR_STAR_OFF },
                    lit,
                );
                if resp
                    .on_hover_text(tr_format!(
                        "Set initial rating to {0} (click active to clear)",
                        star
                    ))
                    .clicked()
                {
                    self.options.initial_rating = if self.options.initial_rating == star {
                        0
                    } else {
                        star
                    };
                }
            }
            if self.options.initial_rating > 0
                && ui
                    .small_button("x")
                    .on_hover_text(tr("Clear initial rating"))
                    .clicked()
            {
                self.options.initial_rating = 0;
            }
        });

        ui.add_space(6.0);

        // Initial Flag (Unflagged | Picked)
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(tr("Initial Flag"))
                    .size(11.0)
                    .color(theme::TEXT_MUTED),
            );
            ui.add_space(8.0);
            let is_unflagged = self.options.initial_flag == PickFlag::Unflagged;
            if ui
                .add(egui::Button::selectable(is_unflagged, tr("Unflagged")))
                .clicked()
            {
                self.options.initial_flag = PickFlag::Unflagged;
            }
            let is_picked = self.options.initial_flag == PickFlag::Picked;
            let picked_text = if is_picked {
                RichText::new(tr("Picked")).strong().color(COLOR_PICKED)
            } else {
                RichText::new(tr("Picked"))
            };
            if ui
                .add(egui::Button::selectable(is_picked, picked_text))
                .clicked()
            {
                self.options.initial_flag = PickFlag::Picked;
            }
        });
    }
}

fn folder_org_label(org: FolderOrganization) -> &'static str {
    match org {
        FolderOrganization::Flat => tr("Flat"),
        FolderOrganization::ByDateYmd => tr("By Date (YYYY/YYYY-MM-DD)"),
        FolderOrganization::ByDateYm => tr("By Date (YYYY/YYYY-MM)"),
    }
}

fn render_candidate_card(
    ui: &mut egui::Ui,
    candidate: &mut IngestCandidate,
    tex: Option<&egui::TextureHandle>,
    skip_duplicates: bool,
    interactive: bool,
    card_size: Vec2,
    thumb_h: f32,
) {
    let sense = if interactive {
        Sense::click()
    } else {
        Sense::hover()
    };
    let (rect, response) = ui.allocate_exact_size(card_size, sense);
    if interactive && response.clicked() {
        candidate.selected = !candidate.selected;
    }

    let skipped_dup = skip_duplicates && candidate.is_duplicate;
    let active_import = candidate.selected && !skipped_dup;
    let painter = ui.painter();

    let bg = if active_import {
        theme::BG_SURFACE
    } else if response.hovered() && interactive {
        theme::BG_CONTROL
    } else {
        theme::BG_PANEL
    };
    let border = if active_import {
        Stroke::new(1.5, theme::ACCENT_INDIGO)
    } else if response.hovered() && interactive {
        Stroke::new(1.0, theme::ACCENT_INDIGO_HOVER.gamma_multiply(0.6))
    } else {
        Stroke::new(1.0, theme::BORDER_HAIRLINE)
    };
    painter.rect(rect, CornerRadius::same(6), bg, border, StrokeKind::Inside);

    // Thumbnail area
    let thumb_rect = Rect::from_min_size(
        Pos2::new(rect.left() + 5.0, rect.top() + 5.0),
        Vec2::new((card_size.x - 10.0).max(16.0), (thumb_h - 4.0).max(16.0)),
    );
    painter.rect_filled(thumb_rect, CornerRadius::same(4), theme::BG_CANVAS);

    let tint = if active_import {
        Color32::WHITE
    } else {
        Color32::from_rgba_unmultiplied(255, 255, 255, 115)
    };
    if let Some(handle) = tex {
        let fit = aspect_fit_rect(thumb_rect.shrink(2.0), handle.resolution_vec2());
        painter.image(handle.id(), fit, UV_FULL, tint);
    } else {
        painter.text(
            thumb_rect.center(),
            Align2::CENTER_CENTER,
            "...",
            FontId::proportional(11.0),
            theme::TEXT_MUTED,
        );
    }

    // Top-left checkbox
    let cb_rect = Rect::from_min_size(
        Pos2::new(thumb_rect.left() + 5.0, thumb_rect.top() + 5.0),
        Vec2::splat(16.0),
    );
    let cb_fill = if candidate.selected {
        theme::ACCENT_INDIGO
    } else {
        Color32::from_rgba_unmultiplied(17, 17, 19, 210)
    };
    let cb_stroke = if candidate.selected {
        Stroke::new(1.0, Color32::WHITE)
    } else {
        Stroke::new(1.0, theme::TEXT_MUTED)
    };
    painter.rect(
        cb_rect,
        CornerRadius::same(3),
        cb_fill,
        cb_stroke,
        StrokeKind::Inside,
    );
    if candidate.selected {
        let p0 = Pos2::new(cb_rect.left() + 3.5, cb_rect.center().y + 0.5);
        let p1 = Pos2::new(cb_rect.center().x - 1.0, cb_rect.bottom() - 4.0);
        let p2 = Pos2::new(cb_rect.right() - 3.5, cb_rect.top() + 4.5);
        painter.line_segment([p0, p1], Stroke::new(1.8, Color32::WHITE));
        painter.line_segment([p1, p2], Stroke::new(1.8, Color32::WHITE));
    }

    // Top-right Amber "Duplicate" badge
    if candidate.is_duplicate {
        let badge_w = 54.0;
        let badge_h = 15.0;
        let badge_rect = Rect::from_min_size(
            Pos2::new(thumb_rect.right() - badge_w - 4.0, thumb_rect.top() + 5.0),
            Vec2::new(badge_w, badge_h),
        );
        painter.rect_filled(badge_rect, CornerRadius::same(3), COLOR_DUPLICATE_BG);
        painter.text(
            badge_rect.center(),
            Align2::CENTER_CENTER,
            tr("Duplicate"),
            FontId::proportional(9.5),
            Color32::WHITE,
        );
    }

    // Footer: Filename, Capture Date & File Size
    let footer_top = thumb_rect.bottom() + 4.0;
    let name_color = if active_import {
        theme::TEXT_PRIMARY
    } else {
        theme::TEXT_MUTED
    };
    let mut name_job = egui::text::LayoutJob::simple_singleline(
        candidate.file_name.clone(),
        FontId::proportional(10.5),
        name_color,
    );
    name_job.wrap = egui::text::TextWrapping::truncate_at_width((card_size.x - 12.0).max(20.0));
    painter.galley(
        Pos2::new(rect.left() + 6.0, footer_top),
        painter.layout_job(name_job),
        name_color,
    );

    let meta_y = footer_top + 16.0;
    painter.text(
        Pos2::new(rect.left() + 6.0, meta_y),
        Align2::LEFT_TOP,
        &candidate.capture_date,
        FontId::monospace(9.0),
        theme::TEXT_MUTED,
    );
    painter.text(
        Pos2::new(rect.right() - 6.0, meta_y),
        Align2::RIGHT_TOP,
        format_file_size(candidate.file_size),
        FontId::monospace(9.0),
        theme::TEXT_MUTED,
    );

    if candidate.is_duplicate && skip_duplicates {
        response.on_hover_text(tr_format!("{0} - suspected duplicate (will be skipped while \"Skip Suspected Duplicates\" is checked)", candidate.file_name));
    } else {
        response.on_hover_text(format!(
            "{}\n{} - {}",
            candidate.file_name,
            candidate.capture_date,
            format_file_size(candidate.file_size)
        ));
    }
}

fn render_ingest_progress(ui: &mut egui::Ui, running: bool, snap: &IngestProgress) {
    egui::Frame::new()
        .fill(theme::BG_CANVAS)
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::same(8))
        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
        .show(ui, |ui| {
            let pct = (snap.fraction() * 100.0).round() as u32;
            ui.add(
                egui::ProgressBar::new(snap.fraction())
                    .text(format!("{} / {} ({pct}%)", snap.completed, snap.total)),
            );
            ui.add_space(4.0);

            if running {
                ui.label(
                    RichText::new(tr_format!("Importing: {0}", snap.current_file))
                        .size(11.0)
                        .color(theme::TEXT_PRIMARY),
                );
            } else if snap.finished {
                let status_color = if snap.errors.is_empty() {
                    COLOR_SUCCESS
                } else {
                    COLOR_WARNING
                };
                ui.label(
                    RichText::new(tr_format!(
                        "Completed: {0} imported | {1} skipped duplicate(s) | {2} error(s)",
                        snap.imported_paths.len(),
                        snap.skipped_duplicates,
                        snap.errors.len()
                    ))
                    .strong()
                    .size(11.0)
                    .color(status_color),
                );
            }

            if !snap.errors.is_empty() {
                ui.add_space(4.0);
                ScrollArea::vertical()
                    .id_salt("rawr_import_errors_scroll")
                    .max_height(52.0)
                    .show(ui, |ui| {
                        for err in &snap.errors {
                            ui.label(
                                RichText::new(format!("- {err}"))
                                    .size(10.0)
                                    .color(COLOR_ERROR),
                            );
                        }
                    });
            }
        });
}

fn section_label(ui: &mut egui::Ui, title: &str) {
    ui.label(
        RichText::new(title)
            .size(10.5)
            .strong()
            .color(theme::TEXT_MUTED),
    );
    ui.add_space(4.0);
}

fn aspect_fit_rect(bounds: Rect, image_size: Vec2) -> Rect {
    if image_size.x <= 0.0 || image_size.y <= 0.0 {
        return bounds;
    }
    let scale = (bounds.width() / image_size.x).min(bounds.height() / image_size.y);
    let fitted = image_size * scale;
    Rect::from_center_size(bounds.center(), fitted)
}

fn format_file_size(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = KB * 1024.0;
    const GB: f64 = MB * 1024.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.1} GB", b / GB)
    } else if b >= MB {
        format!("{:.1} MB", b / MB)
    } else if b >= KB {
        format!("{:.0} KB", b / KB)
    } else {
        format!("{bytes} B")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rawr_core::builtin_presets;

    #[test]
    fn import_dialog_layouts_cleanly_headless() {
        let ctx = egui::Context::default();
        theme::apply_darkroom_theme(&ctx);

        let cache_root =
            std::env::temp_dir().join(format!("rawr_import_ui_test_{}", std::process::id()));
        let cache = ThumbnailCache::new(&cache_root);
        let mut thumbs = ThumbnailTextureStore::new();
        let presets = builtin_presets();
        let albums = vec![Album {
            id: 1,
            name: "Japan Trip".to_owned(),
            photo_count: 12,
        }];

        let mut state = ImportDialogState::new();
        state.open_with_defaults(Some(PathBuf::from("C:/Photos/Library")));
        state.options.source_dir = PathBuf::from("D:/DCIM/100MSDCF");
        state.rename_enabled = true;
        state.candidates = vec![
            IngestCandidate {
                path: PathBuf::from("D:/DCIM/100MSDCF/DSC0001.ARW"),
                file_name: "DSC0001.ARW".to_owned(),
                file_size: 48_500_000,
                capture_date: "2026-12-25".to_owned(),
                camera_model: Some("Sony A7RV".to_owned()),
                is_duplicate: false,
                selected: true,
            },
            IngestCandidate {
                path: PathBuf::from("D:/DCIM/100MSDCF/DSC0002.ARW"),
                file_name: "DSC0002.ARW".to_owned(),
                file_size: 51_200_000,
                capture_date: "2026-12-25".to_owned(),
                camera_model: Some("Sony A7RV".to_owned()),
                is_duplicate: true,
                selected: false,
            },
        ];

        let raw_input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0))),
            ..Default::default()
        };

        let mut output = ctx.run_ui(raw_input, |ui| {
            let ctx = ui.ctx().clone();
            state.show(&ctx, &presets, &albums, &mut thumbs, &cache);
        });
        assert!(!output.shapes.is_empty());
        output.textures_delta.clear();
        assert!(state.poll(&ctx).is_none());

        let _ = std::fs::remove_dir_all(&cache_root);
    }

    #[test]
    fn import_dialog_blocks_close_button_while_ingest_running() {
        let ctx = egui::Context::default();
        theme::apply_darkroom_theme(&ctx);

        let cache_root = std::env::temp_dir().join(format!(
            "rawr_import_running_close_test_{}",
            std::process::id()
        ));
        let cache = ThumbnailCache::new(&cache_root);
        let mut thumbs = ThumbnailTextureStore::new();
        let presets = builtin_presets();
        let albums = Vec::new();

        let mut state = ImportDialogState::new();
        state.open_with_defaults(Some(PathBuf::from("C:/Photos/Library")));
        state.is_running = true;
        state.completion_emitted = false;
        if let Ok(mut p) = state.progress.lock() {
            *p = IngestProgress {
                total: 2,
                completed: 1,
                current_file: "DSC0001.ARW".to_owned(),
                finished: false,
                ..Default::default()
            };
        }

        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0));
        let mut run_frame =
            |state: &mut ImportDialogState, events: Vec<egui::Event>, time: f64| -> Option<Pos2> {
                fn collect_title_and_diagonals(
                    shape: &egui::epaint::Shape,
                    title_rect: &mut Option<Rect>,
                    diagonals: &mut Vec<[Pos2; 2]>,
                ) {
                    match shape {
                        egui::epaint::Shape::Text(t) if t.galley.text() == "Import Photos" => {
                            *title_rect = Some(t.visual_bounding_rect());
                        }
                        egui::epaint::Shape::LineSegment { points, .. }
                            if (points[0].x - points[1].x).abs() > 1.0
                                && (points[0].y - points[1].y).abs() > 1.0 =>
                        {
                            diagonals.push(*points);
                        }
                        egui::epaint::Shape::Vec(children) => {
                            for child in children {
                                collect_title_and_diagonals(child, title_rect, diagonals);
                            }
                        }
                        _ => {}
                    }
                }

                let raw_input = egui::RawInput {
                    screen_rect: Some(screen),
                    time: Some(time),
                    events,
                    ..Default::default()
                };
                let mut out = ctx.run_ui(raw_input, |ui| {
                    let ctx = ui.ctx().clone();
                    state.show(&ctx, &presets, &albums, &mut thumbs, &cache);
                });
                let mut title_rect = None;
                let mut diagonals = Vec::new();
                for clipped in &out.shapes {
                    collect_title_and_diagonals(&clipped.shape, &mut title_rect, &mut diagonals);
                }
                out.textures_delta.clear();

                let title = title_rect?;
                diagonals.into_iter().find_map(|[a, b]| {
                    let mid = Pos2::new((a.x + b.x) * 0.5, (a.y + b.y) * 0.5);
                    if mid.x > title.right() && (mid.y - title.center().y).abs() <= 12.0 {
                        Some(mid)
                    } else {
                        None
                    }
                })
            };

        // Initial frames so egui resolves the centered "Import Photos" window rect.
        let _ = run_frame(&mut state, Vec::new(), 1.0);
        let close_btn_pos = run_frame(&mut state, Vec::new(), 1.1)
            .expect("Import Photos window titlebar close button should be painted");
        assert!(state.open);
        assert!(state.is_running());

        type FrameRunner<'a> =
            &'a mut dyn FnMut(&mut ImportDialogState, Vec<egui::Event>, f64) -> Option<Pos2>;
        let click_at = |state: &mut ImportDialogState, pos: Pos2, t0: f64, run: FrameRunner<'_>| {
            run(
                state,
                vec![
                    egui::Event::PointerMoved(pos),
                    egui::Event::PointerButton {
                        pos,
                        button: egui::PointerButton::Primary,
                        pressed: true,
                        modifiers: egui::Modifiers::NONE,
                    },
                ],
                t0,
            );
            run(
                state,
                vec![
                    egui::Event::PointerMoved(pos),
                    egui::Event::PointerButton {
                        pos,
                        button: egui::PointerButton::Primary,
                        pressed: false,
                        modifiers: egui::Modifiers::NONE,
                    },
                ],
                t0 + 0.05,
            );
        };

        // While running == true, clicking the titlebar X button must NOT close the dialog.
        click_at(&mut state, close_btn_pos, 1.2, &mut run_frame);
        assert!(
            state.open,
            "Import dialog must stay open when titlebar X is clicked during active ingest"
        );
        assert!(state.is_running());

        // Once the ingest finishes (running == false), clicking the same titlebar X closes it.
        if let Ok(mut p) = state.progress.lock() {
            p.completed = 2;
            p.finished = true;
        }
        assert!(!state.is_running());
        click_at(&mut state, close_btn_pos, 1.4, &mut run_frame);
        assert!(
            !state.open,
            "Import dialog should close via titlebar X once ingest is no longer running"
        );

        let _ = std::fs::remove_dir_all(&cache_root);
    }
}
