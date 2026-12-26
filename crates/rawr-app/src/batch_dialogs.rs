//! Batch workflow modal dialogs for `rawr`:
//! - Selective Copy / Paste / Sync Develop Settings (`CopyPasteDialogState`)
//! - Live-Preview Safe Batch Rename (`BatchRenameDialogState`)
//! - Dynamic Smart Collection / Smart Album Editor (`SmartCollectionDialogState`)
//! - Auto-Stack by Capture Time (`AutoStackDialogState`)
//! - AI Focus / Blink & Duplicate Results (`AiCullResultsDialogState`)
//! - Tethered Capture Session Setup (`TetherSetupDialogState`)

use crate::i18n::tr;
use crate::theme;
use crate::widgets::paint_five_point_star;
use egui::{
    Align, Align2, Color32, CornerRadius, Margin, RichText, ScrollArea, Sense, Stroke, Vec2,
};
use rawr_catalog::{
    BatchRenamePreview, CatalogEntry, SmartCollection, SmartCollectionRule, preview_batch_rename,
};
use rawr_core::{ColorLabel, CopySyncMask, PickFlag};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::PathBuf;

const COLOR_STAR_ON: Color32 = Color32::from_rgb(234, 179, 8);
const COLOR_STAR_OFF: Color32 = Color32::from_rgb(76, 76, 86);
const COLOR_PICKED: Color32 = Color32::from_rgb(34, 197, 94);
const COLOR_REJECTED: Color32 = Color32::from_rgb(239, 68, 68);
const COLOR_CONFLICT: Color32 = Color32::from_rgb(248, 113, 113);
const COLOR_CONFLICT_BG: Color32 = Color32::from_rgb(185, 28, 28);
const COLOR_READY: Color32 = Color32::from_rgb(74, 222, 128);
const COLOR_AMBER: Color32 = Color32::from_rgb(245, 158, 11);
const COLOR_AMBER_BG: Color32 = Color32::from_rgb(180, 83, 9);

// ============================================================================
// 1. Copy / Paste / Sync Develop Settings Dialog
// ============================================================================

/// Active invocation mode for [`CopyPasteDialogState`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum CopyPasteMode {
    #[default]
    Copy,
    PasteToCurrent,
    SyncToTarget {
        target_count: usize,
        target_label: String,
    },
}

/// Action emitted when the user confirms [`CopyPasteDialogState::show`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CopyPasteAction {
    Copy(CopySyncMask),
    Paste(CopySyncMask),
    Sync(CopySyncMask),
}

/// Modal state for selective Copy, Paste, and Batch Sync Develop Settings.
pub struct CopyPasteDialogState {
    pub open: bool,
    pub mode: CopyPasteMode,
    pub mask: CopySyncMask,
}

impl Default for CopyPasteDialogState {
    fn default() -> Self {
        Self::new()
    }
}

impl CopyPasteDialogState {
    pub fn new() -> Self {
        Self {
            open: false,
            mode: CopyPasteMode::Copy,
            mask: CopySyncMask::default(),
        }
    }

    pub fn open_copy(&mut self, current_mask: CopySyncMask) {
        self.mode = CopyPasteMode::Copy;
        self.mask = current_mask;
        self.open = true;
    }

    pub fn open_paste(&mut self, current_mask: CopySyncMask) {
        self.mode = CopyPasteMode::PasteToCurrent;
        self.mask = current_mask;
        self.open = true;
    }

    pub fn open_sync(
        &mut self,
        current_mask: CopySyncMask,
        target_count: usize,
        target_label: String,
    ) {
        self.mode = CopyPasteMode::SyncToTarget {
            target_count,
            target_label,
        };
        self.mask = current_mask;
        self.open = true;
    }

    /// Renders the centered Copy/Paste/Sync Develop Settings modal.
    pub fn show(&mut self, ctx: &egui::Context) -> Option<CopyPasteAction> {
        if !self.open {
            return None;
        }

        let mut open = self.open;
        let mut close = false;
        let mut confirmed: Option<CopyPasteAction> = None;

        let title = match &self.mode {
            CopyPasteMode::Copy => tr("Copy Develop Settings"),
            CopyPasteMode::PasteToCurrent => tr("Paste Develop Settings"),
            CopyPasteMode::SyncToTarget { .. } => tr("Sync Develop Settings"),
        };

        let window_frame = egui::Frame::window(&ctx.global_style())
            .fill(theme::BG_PANEL)
            .stroke(Stroke::new(1.0, Color32::from_gray(72)));

        let body_max_h = (ctx.content_rect().height() - 260.0).clamp(220.0, 520.0);

        egui::Window::new(title)
            .id(egui::Id::unique("rawr_copy_paste_sync_modal"))
            .open(&mut open)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .collapsible(false)
            .resizable(false)
            .frame(window_frame)
            .default_width(512.0)
            .default_height(body_max_h + 76.0)
            .show(ctx, |ui| {
                ui.set_min_width(484.0);
                ui.set_max_width(492.0);

                ScrollArea::vertical()
                    .id_salt("rawr_copy_paste_body_scroll")
                    .max_height(body_max_h)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        if let CopyPasteMode::SyncToTarget {
                            target_count,
                            target_label,
                        } = &self.mode
                        {
                            egui::Frame::new()
                                .fill(theme::BG_SURFACE)
                                .corner_radius(CornerRadius::same(5))
                                .inner_margin(Margin::symmetric(10, 7))
                                .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                                .show(ui, |ui| {
                                    ui.label(
                                        RichText::new(tr_format!("Synchronizing selected develop adjustments to {0} photo(s): {1}", target_count, target_label))
                                        .size(11.5)
                                        .color(theme::TEXT_PRIMARY),
                                    );
                                });
                            ui.add_space(8.0);
                        }

                        // Quick preset buttons
                        section_label(ui, tr("QUICK SELECTION"));
                        ui.horizontal(|ui| {
                            if ui.button(tr("Check All")).clicked() {
                                self.mask = CopySyncMask::all_enabled();
                            }
                            if ui.button(tr("Check None")).clicked() {
                                self.mask = CopySyncMask::all_disabled();
                            }
                            if ui
                                .button(tr("Standard Look"))
                                .on_hover_text(
                                    tr("Select all look adjustments (excludes Crop & Geometry and Local/AI Masks)"),
                                )
                                .clicked()
                            {
                                self.mask = CopySyncMask::default();
                            }
                        });

                        ui.add_space(10.0);
                        section_label(ui, tr("ADJUSTMENT GROUPS"));

                        egui::Frame::new()
                            .fill(theme::BG_SURFACE)
                            .corner_radius(CornerRadius::same(6))
                            .inner_margin(Margin::same(10))
                            .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                            .show(ui, |ui| {
                                egui::Grid::new("rawr_copy_sync_mask_grid")
                                    .num_columns(2)
                                    .spacing([18.0, 8.0])
                                    .min_col_width(216.0)
                                    .show(ui, |ui| {
                                        ui.checkbox(
                                            &mut self.mask.profile,
                                            tr("Profile & Tone Mapper"),
                                        );
                                        ui.checkbox(&mut self.mask.white_balance, tr("White Balance"));
                                        ui.end_row();

                                        ui.checkbox(&mut self.mask.light, tr("Light (Exposure/Tone)"));
                                        ui.checkbox(
                                            &mut self.mask.presence,
                                            tr("Presence (Texture/Clarity/Dehaze)"),
                                        );
                                        ui.end_row();

                                        ui.checkbox(&mut self.mask.tone_curve, tr("Tone Curve"));
                                        ui.checkbox(&mut self.mask.hsl, tr("HSL Color Mixer"));
                                        ui.end_row();

                                        ui.checkbox(
                                            &mut self.mask.color_grading,
                                            tr("3-Way Color Grading"),
                                        );
                                        ui.checkbox(&mut self.mask.bw, tr("Black & White"));
                                        ui.end_row();

                                        ui.checkbox(
                                            &mut self.mask.detail,
                                            tr("Detail (Sharpen/Denoise)"),
                                        );
                                        ui.checkbox(&mut self.mask.optics, tr("Lens Optics"));
                                        ui.end_row();

                                        ui.checkbox(&mut self.mask.geometry, tr("Crop & Geometry"));
                                        ui.checkbox(
                                            &mut self.mask.effects,
                                            tr("Effects (Vignette/Grain)"),
                                        );
                                        ui.end_row();

                                        ui.checkbox(
                                            &mut self.mask.calibration,
                                            tr("Camera Calibration"),
                                        );
                                        ui.checkbox(&mut self.mask.masks, tr("Local & AI Masks"));
                                        ui.end_row();
                                    });
                            });
                    });

                ui.add_space(10.0);
                ui.separator();
                ui.add_space(6.0);

                // Pinned footer
                let selected_groups = count_mask_groups(&self.mask);
                let can_submit = match &self.mode {
                    CopyPasteMode::SyncToTarget { target_count, .. } => {
                        selected_groups > 0 && *target_count > 0
                    }
                    _ => selected_groups > 0,
                };
                let primary_label = match &self.mode {
                    CopyPasteMode::Copy => tr("  Copy Settings  ").to_owned(),
                    CopyPasteMode::PasteToCurrent => tr("  Paste Settings  ").to_owned(),
                    CopyPasteMode::SyncToTarget { target_count, .. } => {
                        if *target_count == 1 {
                            tr("  Sync to 1 Photo  ").to_owned()
                        } else {
                            tr_format!("  Sync to {0} Photos  ", target_count)
                        }
                    }
                };

                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(tr_format!("{0} / 14 groups selected", selected_groups))
                            .monospace()
                            .size(11.0)
                            .color(theme::TEXT_MUTED),
                    );
                    ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                        let btn = egui::Button::new(
                            RichText::new(primary_label).strong().color(Color32::WHITE),
                        )
                        .fill(theme::ACCENT_INDIGO);
                        if ui.add_enabled(can_submit, btn).clicked() {
                            confirmed = Some(match &self.mode {
                                CopyPasteMode::Copy => CopyPasteAction::Copy(self.mask),
                                CopyPasteMode::PasteToCurrent => CopyPasteAction::Paste(self.mask),
                                CopyPasteMode::SyncToTarget { .. } => {
                                    CopyPasteAction::Sync(self.mask)
                                }
                            });
                            close = true;
                        }
                        if ui.button(tr("Cancel")).clicked() {
                            close = true;
                        }
                    });
                });
            });

        self.open = open && !close;
        confirmed
    }
}

fn count_mask_groups(mask: &CopySyncMask) -> usize {
    [
        mask.profile,
        mask.white_balance,
        mask.light,
        mask.presence,
        mask.tone_curve,
        mask.hsl,
        mask.color_grading,
        mask.bw,
        mask.detail,
        mask.optics,
        mask.geometry,
        mask.effects,
        mask.calibration,
        mask.masks,
    ]
    .into_iter()
    .filter(|&v| v)
    .count()
}

// ============================================================================
// 2. Batch Rename Dialog
// ============================================================================

/// Modal state for safe live-preview Batch Rename.
pub struct BatchRenameDialogState {
    pub open: bool,
    pub template: String,
    pub start_seq: usize,
    cached_key: Option<(String, usize, u64)>,
    cached_previews: Vec<BatchRenamePreview>,
}

impl Default for BatchRenameDialogState {
    fn default() -> Self {
        Self::new()
    }
}

fn batch_rename_targets_hash(entries: &[CatalogEntry]) -> u64 {
    let mut h = DefaultHasher::new();
    entries.len().hash(&mut h);
    for entry in entries {
        entry.path.hash(&mut h);
        entry.file_name.hash(&mut h);
        entry.capture_date.hash(&mut h);
        entry.camera_model.hash(&mut h);
    }
    h.finish()
}

impl BatchRenameDialogState {
    pub fn new() -> Self {
        Self {
            open: false,
            template: "{date}_{orig}_{seq:04}".to_owned(),
            start_seq: 1,
            cached_key: None,
            cached_previews: Vec::new(),
        }
    }

    pub fn open_dialog(&mut self) {
        self.open = true;
        self.cached_key = None;
    }

    fn refresh_previews_if_needed(&mut self, target_entries: &[CatalogEntry]) {
        let targets_hash = batch_rename_targets_hash(target_entries);
        let cache_hit = self.cached_key.as_ref().is_some_and(|(tpl, seq, h)| {
            *seq == self.start_seq && *h == targets_hash && tpl == &self.template
        });
        if !cache_hit {
            self.cached_previews =
                preview_batch_rename(target_entries, &self.template, self.start_seq);
            self.cached_key = Some((self.template.clone(), self.start_seq, targets_hash));
        }
    }

    /// Renders the Batch Rename modal with live before/after conflict detection.
    /// Returns `Some(previews)` when the user confirms a conflict-free rename batch.
    pub fn show(
        &mut self,
        ctx: &egui::Context,
        target_entries: &[CatalogEntry],
    ) -> Option<Vec<BatchRenamePreview>> {
        if !self.open {
            return None;
        }

        let mut open = self.open;
        let mut close = false;
        let mut confirmed: Option<Vec<BatchRenamePreview>> = None;

        let window_frame = egui::Frame::window(&ctx.global_style())
            .fill(theme::BG_PANEL)
            .stroke(Stroke::new(1.0, Color32::from_gray(72)));

        egui::Window::new(tr("Batch Rename Photos"))
            .id(egui::Id::unique("rawr_batch_rename_modal"))
            .open(&mut open)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .collapsible(false)
            .resizable(false)
            .frame(window_frame)
            .default_width(640.0)
            .show(ctx, |ui| {
                ui.set_min_width(612.0);

                // Template & Sequence controls
                section_label(ui, tr("FILENAME TEMPLATE"));
                ui.horizontal(|ui| {
                    ui.label(RichText::new(tr("Template")).color(theme::TEXT_MUTED));
                    ui.add(
                        egui::TextEdit::singleline(&mut self.template)
                            .hint_text("{date}_{orig}_{seq:04}")
                            .desired_width(360.0),
                    );
                    ui.add_space(6.0);
                    ui.label(RichText::new(tr("Start #")).color(theme::TEXT_MUTED));
                    ui.add(
                        egui::DragValue::new(&mut self.start_seq)
                            .range(0..=999_999)
                            .speed(1.0),
                    );
                });

                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(tr("Insert token:"))
                            .size(11.0)
                            .color(theme::TEXT_MUTED),
                    );
                    for token in ["{orig}", "{date}", "{camera}", "{seq:04}"] {
                        if ui.small_button(token).clicked() {
                            if !self.template.is_empty()
                                && !self.template.ends_with('_')
                                && !self.template.ends_with('-')
                                && !self.template.ends_with(' ')
                            {
                                self.template.push('_');
                            }
                            self.template.push_str(token);
                        }
                    }
                });

                // Recompute preview only when template, start sequence, or target list changed.
                self.refresh_previews_if_needed(target_entries);
                let preview_count = self.cached_previews.len();
                let conflict_count = self.cached_previews.iter().filter(|p| p.conflict).count();

                ui.add_space(10.0);
                section_label(
                    ui,
                    &tr_format!("LIVE PREVIEW ({0} PHOTO(S))", preview_count),
                );

                let table_max_h = (ctx.content_rect().height() - 290.0).max(200.0);
                egui::Frame::new()
                    .fill(theme::BG_CANVAS)
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(Margin::same(8))
                    .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                    .show(ui, |ui| {
                        // Column headers
                        ui.horizontal(|ui| {
                            ui.add_sized(
                                [230.0, 16.0],
                                egui::Label::new(
                                    RichText::new(tr("Original Name"))
                                        .size(10.5)
                                        .strong()
                                        .color(theme::TEXT_MUTED),
                                ),
                            );
                            ui.add_sized(
                                [20.0, 16.0],
                                egui::Label::new(
                                    RichText::new("->").size(10.5).color(theme::TEXT_MUTED),
                                ),
                            );
                            ui.add_sized(
                                [250.0, 16.0],
                                egui::Label::new(
                                    RichText::new(tr("New Name"))
                                        .size(10.5)
                                        .strong()
                                        .color(theme::TEXT_MUTED),
                                ),
                            );
                            ui.label(
                                RichText::new(tr("Status"))
                                    .size(10.5)
                                    .strong()
                                    .color(theme::TEXT_MUTED),
                            );
                        });
                        ui.separator();

                        if self.cached_previews.is_empty() {
                            ui.add_space(16.0);
                            ui.vertical_centered(|ui| {
                                ui.label(
                                    RichText::new(tr("No photos selected for renaming."))
                                        .size(11.5)
                                        .color(theme::TEXT_MUTED),
                                );
                            });
                            ui.add_space(16.0);
                        } else {
                            let row_height = 20.0;
                            ScrollArea::vertical()
                                .id_salt("rawr_batch_rename_preview_scroll")
                                .max_height(table_max_h)
                                .auto_shrink([false, false])
                                .show_rows(ui, row_height, preview_count, |ui, row_range| {
                                    for row in &self.cached_previews[row_range] {
                                        ui.horizontal(|ui| {
                                            ui.add_sized(
                                                [230.0, row_height],
                                                egui::Label::new(
                                                    RichText::new(&row.old_name)
                                                        .monospace()
                                                        .size(11.0)
                                                        .color(theme::TEXT_MUTED),
                                                )
                                                .truncate(),
                                            )
                                            .on_hover_text(&row.old_name);

                                            ui.add_sized(
                                                [20.0, row_height],
                                                egui::Label::new(
                                                    RichText::new("->")
                                                        .size(10.5)
                                                        .color(theme::TEXT_MUTED),
                                                ),
                                            );

                                            let new_color = if row.conflict {
                                                COLOR_CONFLICT
                                            } else {
                                                theme::TEXT_PRIMARY
                                            };
                                            ui.add_sized(
                                                [250.0, row_height],
                                                egui::Label::new(
                                                    RichText::new(&row.new_name)
                                                        .monospace()
                                                        .size(11.0)
                                                        .color(new_color),
                                                )
                                                .truncate(),
                                            )
                                            .on_hover_text(&row.new_name);

                                            if row.conflict {
                                                egui::Frame::new()
                                                    .fill(COLOR_CONFLICT_BG)
                                                    .corner_radius(CornerRadius::same(3))
                                                    .inner_margin(Margin::symmetric(6, 1))
                                                    .show(ui, |ui| {
                                                        ui.label(
                                                            RichText::new(tr("Conflict"))
                                                                .size(10.0)
                                                                .strong()
                                                                .color(Color32::WHITE),
                                                        );
                                                    });
                                            } else if row.old_name == row.new_name {
                                                ui.label(
                                                    RichText::new(tr("Unchanged"))
                                                        .size(10.0)
                                                        .color(theme::TEXT_MUTED),
                                                );
                                            } else {
                                                ui.label(
                                                    RichText::new(tr("Ready"))
                                                        .size(10.0)
                                                        .color(COLOR_READY),
                                                );
                                            }
                                        });
                                    }
                                });
                        }
                    });

                ui.add_space(10.0);
                ui.separator();
                ui.add_space(6.0);

                // Pinned footer
                let can_rename =
                    preview_count > 0 && conflict_count == 0 && !self.template.trim().is_empty();
                ui.horizontal(|ui| {
                    if conflict_count > 0 {
                        ui.label(
                            RichText::new(tr_format!(
                                "{0} filename conflict(s) - add {seq:04} or adjust template.",
                                conflict_count
                            ))
                            .size(11.0)
                            .strong()
                            .color(COLOR_CONFLICT),
                        );
                    } else if self.template.trim().is_empty() {
                        ui.label(
                            RichText::new(tr("Enter a filename template."))
                                .size(11.0)
                                .color(theme::TEXT_MUTED),
                        );
                    } else {
                        ui.label(
                            RichText::new(tr(
                                "Sidecars (.xmp, .rawr.json), albums, and stacks stay synced.",
                            ))
                            .size(10.5)
                            .color(theme::TEXT_MUTED),
                        );
                    }

                    ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                        let rename_label = if preview_count == 1 {
                            tr("  Rename 1 Photo  ").to_owned()
                        } else {
                            tr_format!("  Rename {0} Photos  ", preview_count)
                        };
                        let btn = egui::Button::new(
                            RichText::new(rename_label).strong().color(Color32::WHITE),
                        )
                        .fill(theme::ACCENT_INDIGO);
                        if ui.add_enabled(can_rename, btn).clicked() {
                            confirmed = Some(std::mem::take(&mut self.cached_previews));
                            self.cached_key = None;
                            close = true;
                        }
                        if ui.button(tr("Cancel")).clicked() {
                            close = true;
                        }
                    });
                });
            });

        self.open = open && !close;
        confirmed
    }
}

// ============================================================================
// 3. Smart Collection Editor Dialog
// ============================================================================

/// Action emitted when the user creates or updates a Smart Collection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SmartCollectionDialogAction {
    Create {
        name: String,
        rule: SmartCollectionRule,
    },
    Update {
        id: i64,
        name: String,
        rule: SmartCollectionRule,
    },
}

/// Modal state for creating and editing dynamic rule-based Smart Collections.
pub struct SmartCollectionDialogState {
    pub open: bool,
    pub editing_id: Option<i64>,
    pub name: String,
    pub rule: SmartCollectionRule,
    pub camera_input: String,
    pub lens_input: String,
    pub keyword_input: String,
    pub min_iso_enabled: bool,
    pub min_iso: u32,
    pub max_iso_enabled: bool,
    pub max_iso: u32,
}

impl Default for SmartCollectionDialogState {
    fn default() -> Self {
        Self::new()
    }
}

impl SmartCollectionDialogState {
    pub fn new() -> Self {
        Self {
            open: false,
            editing_id: None,
            name: String::new(),
            rule: SmartCollectionRule::default(),
            camera_input: String::new(),
            lens_input: String::new(),
            keyword_input: String::new(),
            min_iso_enabled: false,
            min_iso: 100,
            max_iso_enabled: false,
            max_iso: 6400,
        }
    }

    pub fn open_new(&mut self) {
        self.editing_id = None;
        self.name.clear();
        self.rule = SmartCollectionRule::default();
        self.camera_input.clear();
        self.lens_input.clear();
        self.keyword_input.clear();
        self.min_iso_enabled = false;
        self.min_iso = 100;
        self.max_iso_enabled = false;
        self.max_iso = 6400;
        self.open = true;
    }

    pub fn open_edit(&mut self, sc: &SmartCollection) {
        self.editing_id = Some(sc.id);
        self.name = sc.name.clone();
        self.rule = sc.rule.clone();
        self.camera_input = sc.rule.camera_contains.clone().unwrap_or_default();
        self.lens_input = sc.rule.lens_contains.clone().unwrap_or_default();
        self.keyword_input = sc.rule.keyword.clone().unwrap_or_default();
        self.min_iso_enabled = sc.rule.min_iso.is_some();
        self.min_iso = sc.rule.min_iso.unwrap_or(100);
        self.max_iso_enabled = sc.rule.max_iso.is_some();
        self.max_iso = sc.rule.max_iso.unwrap_or(6400);
        self.open = true;
    }

    fn build_rule(&self) -> SmartCollectionRule {
        let mut rule = self.rule.clone();
        rule.camera_contains = clean_opt(&self.camera_input);
        rule.lens_contains = clean_opt(&self.lens_input);
        rule.keyword = clean_opt(&self.keyword_input);
        rule.min_iso = self.min_iso_enabled.then_some(self.min_iso);
        rule.max_iso = self.max_iso_enabled.then_some(self.max_iso);
        rule
    }

    /// Renders the Create / Edit Smart Album modal window.
    pub fn show(&mut self, ctx: &egui::Context) -> Option<SmartCollectionDialogAction> {
        if !self.open {
            return None;
        }

        let mut open = self.open;
        let mut close = false;
        let mut action: Option<SmartCollectionDialogAction> = None;

        let title = if self.editing_id.is_some() {
            tr("Edit Smart Album")
        } else {
            tr("New Smart Album")
        };

        let window_frame = egui::Frame::window(&ctx.global_style())
            .fill(theme::BG_PANEL)
            .stroke(Stroke::new(1.0, Color32::from_gray(72)));

        let body_max_h = (ctx.content_rect().height() - 260.0).clamp(220.0, 520.0);

        egui::Window::new(title)
            .id(egui::Id::unique("rawr_smart_collection_modal"))
            .open(&mut open)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .collapsible(false)
            .resizable(false)
            .frame(window_frame)
            .default_width(490.0)
            .default_height(body_max_h + 76.0)
            .show(ctx, |ui| {
                ui.set_min_width(464.0);
                ui.set_max_width(470.0);

                ScrollArea::vertical()
                    .id_salt("rawr_smart_collection_body_scroll")
                    .max_height(body_max_h)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        section_label(ui, tr("COLLECTION DETAILS"));
                        egui::Grid::new("rawr_smart_collection_name_grid")
                            .num_columns(2)
                            .spacing([14.0, 8.0])
                            .min_col_width(120.0)
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new(tr("Collection Name")).color(theme::TEXT_MUTED),
                                );
                                ui.add(
                                    egui::TextEdit::singleline(&mut self.name)
                                        .hint_text(tr("e.g. 5-Star Portraits"))
                                        .desired_width(300.0),
                                );
                                ui.end_row();
                            });

                        ui.add_space(10.0);
                        section_label(ui, tr("CURATION RULES"));
                        egui::Grid::new("rawr_smart_collection_curation_grid")
                            .num_columns(2)
                            .spacing([14.0, 8.0])
                            .min_col_width(120.0)
                            .show(ui, |ui| {
                                // Min Rating (0-5 stars)
                                ui.label(RichText::new(tr("Min Rating")).color(theme::TEXT_MUTED));
                                ui.horizontal(|ui| {
                                    for star in 1u8..=5 {
                                        let lit = self.rule.min_rating >= star;
                                        let (rect, resp) = ui
                                            .allocate_exact_size(Vec2::splat(18.0), Sense::click());
                                        paint_five_point_star(
                                            ui.painter(),
                                            rect.center(),
                                            6.5,
                                            if lit { COLOR_STAR_ON } else { COLOR_STAR_OFF },
                                            lit,
                                        );
                                        if resp
                                            .on_hover_text(tr_format!(
                                                "Minimum {0} star(s) (click active to clear)",
                                                star
                                            ))
                                            .clicked()
                                        {
                                            self.rule.min_rating = if self.rule.min_rating == star {
                                                0
                                            } else {
                                                star
                                            };
                                        }
                                    }
                                    ui.add_space(6.0);
                                    let rating_label = if self.rule.min_rating == 0 {
                                        tr("Any").to_owned()
                                    } else {
                                        format!("{} +", self.rule.min_rating)
                                    };
                                    ui.label(
                                        RichText::new(rating_label)
                                            .monospace()
                                            .size(11.0)
                                            .color(theme::TEXT_MUTED),
                                    );
                                    if self.rule.min_rating > 0
                                        && ui
                                            .small_button("×")
                                            .on_hover_text(tr("Clear minimum rating"))
                                            .clicked()
                                    {
                                        self.rule.min_rating = 0;
                                    }
                                });
                                ui.end_row();

                                // Pick Flag filter
                                ui.label(RichText::new(tr("Pick Flag")).color(theme::TEXT_MUTED));
                                ui.horizontal(|ui| {
                                    for (flag_opt, label, tint) in [
                                        (None, tr("Any"), theme::TEXT_PRIMARY),
                                        (Some(PickFlag::Picked), tr("Picked"), COLOR_PICKED),
                                        (
                                            Some(PickFlag::Unflagged),
                                            tr("Unflagged"),
                                            theme::TEXT_PRIMARY,
                                        ),
                                        (Some(PickFlag::Rejected), tr("Rejected"), COLOR_REJECTED),
                                    ] {
                                        let selected = self.rule.flag == flag_opt;
                                        let text = if selected {
                                            RichText::new(label).strong().color(tint)
                                        } else {
                                            RichText::new(label).color(theme::TEXT_MUTED)
                                        };
                                        if ui
                                            .add(egui::Button::selectable(selected, text))
                                            .clicked()
                                        {
                                            self.rule.flag = flag_opt;
                                        }
                                    }
                                });
                                ui.end_row();

                                // Color Label filter (Any + 5 painted swatches)
                                ui.label(RichText::new(tr("Color Label")).color(theme::TEXT_MUTED));
                                ui.horizontal(|ui| {
                                    let any_selected = self.rule.color_label.is_none();
                                    if ui
                                        .add(egui::Button::selectable(any_selected, tr("Any")))
                                        .clicked()
                                    {
                                        self.rule.color_label = None;
                                    }
                                    for label in [
                                        ColorLabel::Red,
                                        ColorLabel::Yellow,
                                        ColorLabel::Green,
                                        ColorLabel::Blue,
                                        ColorLabel::Purple,
                                    ] {
                                        let selected = self.rule.color_label == Some(label);
                                        let (rect, resp) = ui
                                            .allocate_exact_size(Vec2::splat(20.0), Sense::click());
                                        let [r, g, b] = label.rgb();
                                        ui.painter().circle_filled(
                                            rect.center(),
                                            6.0,
                                            Color32::from_rgb(r, g, b),
                                        );
                                        if selected {
                                            ui.painter().circle_stroke(
                                                rect.center(),
                                                8.2,
                                                Stroke::new(1.6, Color32::WHITE),
                                            );
                                        }
                                        let tip = label.to_xmp_str().map(tr).unwrap_or(tr("Color"));
                                        if resp.on_hover_text(tip).clicked() {
                                            self.rule.color_label =
                                                if selected { None } else { Some(label) };
                                        }
                                    }
                                });
                                ui.end_row();

                                ui.label("");
                                ui.checkbox(
                                    &mut self.rule.edited_only,
                                    tr("Edited Only (has non-neutral adjustments)"),
                                );
                                ui.end_row();
                            });

                        ui.add_space(10.0);
                        section_label(ui, tr("METADATA & EXIF RULES"));
                        egui::Grid::new("rawr_smart_collection_meta_grid")
                            .num_columns(2)
                            .spacing([14.0, 8.0])
                            .min_col_width(120.0)
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new(tr("Camera contains")).color(theme::TEXT_MUTED),
                                );
                                ui.add(
                                    egui::TextEdit::singleline(&mut self.camera_input)
                                        .hint_text(tr("e.g. Sony, A7R, Fuji"))
                                        .desired_width(300.0),
                                );
                                ui.end_row();

                                ui.label(
                                    RichText::new(tr("Lens contains")).color(theme::TEXT_MUTED),
                                );
                                ui.add(
                                    egui::TextEdit::singleline(&mut self.lens_input)
                                        .hint_text(tr("e.g. 35mm, 24-70"))
                                        .desired_width(300.0),
                                );
                                ui.end_row();

                                ui.label(RichText::new(tr("Keyword")).color(theme::TEXT_MUTED));
                                ui.add(
                                    egui::TextEdit::singleline(&mut self.keyword_input)
                                        .hint_text(tr("e.g. portfolio, landscape"))
                                        .desired_width(300.0),
                                );
                                ui.end_row();

                                ui.label(RichText::new(tr("ISO Range")).color(theme::TEXT_MUTED));
                                ui.horizontal(|ui| {
                                    ui.checkbox(&mut self.min_iso_enabled, tr("Min ISO"));
                                    ui.add_enabled(
                                        self.min_iso_enabled,
                                        egui::DragValue::new(&mut self.min_iso)
                                            .range(25..=409_600)
                                            .speed(50.0),
                                    );
                                    ui.add_space(10.0);
                                    ui.checkbox(&mut self.max_iso_enabled, tr("Max ISO"));
                                    ui.add_enabled(
                                        self.max_iso_enabled,
                                        egui::DragValue::new(&mut self.max_iso)
                                            .range(25..=409_600)
                                            .speed(50.0),
                                    );
                                });
                                ui.end_row();
                            });
                    });

                ui.add_space(10.0);
                ui.separator();
                ui.add_space(6.0);

                // Pinned footer
                let trimmed_name = self.name.trim().to_owned();
                let iso_invalid =
                    self.min_iso_enabled && self.max_iso_enabled && self.min_iso > self.max_iso;
                let can_save = !trimmed_name.is_empty() && !iso_invalid;
                let primary_label = if self.editing_id.is_some() {
                    tr("  Save Changes  ")
                } else {
                    tr("  Create Smart Album  ")
                };

                ui.horizontal(|ui| {
                    if iso_invalid {
                        ui.label(
                            RichText::new(tr("Min ISO must be <= Max ISO."))
                                .size(11.0)
                                .color(COLOR_CONFLICT),
                        );
                    } else if trimmed_name.is_empty() {
                        ui.label(
                            RichText::new(tr("Enter a name for this Smart Album."))
                                .size(11.0)
                                .color(theme::TEXT_MUTED),
                        );
                    }

                    ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                        let btn = egui::Button::new(
                            RichText::new(primary_label).strong().color(Color32::WHITE),
                        )
                        .fill(theme::ACCENT_INDIGO);
                        if ui.add_enabled(can_save, btn).clicked() {
                            let built_rule = self.build_rule();
                            self.rule = built_rule.clone();
                            let name = trimmed_name.clone();
                            action = Some(match self.editing_id {
                                Some(id) => SmartCollectionDialogAction::Update {
                                    id,
                                    name,
                                    rule: built_rule,
                                },
                                None => SmartCollectionDialogAction::Create {
                                    name,
                                    rule: built_rule,
                                },
                            });
                            close = true;
                        }
                        if ui.button(tr("Cancel")).clicked() {
                            close = true;
                        }
                    });
                });
            });

        self.open = open && !close;
        action
    }
}

fn clean_opt(input: &str) -> Option<String> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_owned())
    }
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

// ============================================================================
// 4. Auto-Stack by Capture Time Dialog
// ============================================================================

/// Modal state for grouping burst shots into photo stacks by capture time gap.
pub struct AutoStackDialogState {
    pub open: bool,
    pub max_gap_secs: i64,
}

impl Default for AutoStackDialogState {
    fn default() -> Self {
        Self::new()
    }
}

impl AutoStackDialogState {
    pub fn new() -> Self {
        Self {
            open: false,
            max_gap_secs: 5,
        }
    }

    pub fn open_dialog(&mut self) {
        self.open = true;
    }

    /// Renders the centered Auto-Stack modal window.
    /// Returns `Some(max_gap_secs)` when the user clicks `Auto-Stack`.
    pub fn show(&mut self, ctx: &egui::Context, entry_count: usize) -> Option<i64> {
        if !self.open {
            return None;
        }

        let mut open = self.open;
        let mut close = false;
        let mut confirmed: Option<i64> = None;

        let window_frame = egui::Frame::window(&ctx.global_style())
            .fill(theme::BG_PANEL)
            .stroke(Stroke::new(1.0, Color32::from_gray(72)));

        egui::Window::new(tr("Auto-Stack by Capture Time"))
            .id(egui::Id::unique("rawr_auto_stack_modal"))
            .open(&mut open)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .collapsible(false)
            .resizable(false)
            .frame(window_frame)
            .default_width(440.0)
            .show(ctx, |ui| {
                ui.set_min_width(412.0);
                ui.set_max_width(420.0);

                section_label(ui, tr("TIME THRESHOLD"));
                egui::Frame::new()
                    .fill(theme::BG_SURFACE)
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(Margin::same(10))
                    .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.label(
                            RichText::new(tr_format!("Group adjacent photos among {0} visible shot(s) captured within the time gap below:", entry_count))
                            .size(11.5)
                            .color(theme::TEXT_PRIMARY),
                        );
                        ui.add_space(8.0);

                        ui.horizontal(|ui| {
                            ui.label(RichText::new(tr("Max Gap")).color(theme::TEXT_MUTED));
                            ui.add(
                                egui::Slider::new(&mut self.max_gap_secs, 1..=120)
                                    .suffix(" s")
                                    .clamping(egui::SliderClamping::Always),
                            );
                        });

                        ui.add_space(6.0);
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(tr("Presets:"))
                                    .size(11.0)
                                    .color(theme::TEXT_MUTED),
                            );
                            for (label, secs) in
                                [(tr("2s Burst"), 2), (tr("5s Bracket"), 5), (tr("15s Scene"), 15), (tr("60s Set"), 60)]
                            {
                                let active = self.max_gap_secs == secs;
                                if ui.selectable_label(active, label).clicked() {
                                    self.max_gap_secs = secs;
                                }
                            }
                        });
                    });

                ui.add_space(10.0);
                ui.separator();
                ui.add_space(6.0);

                let can_stack = entry_count >= 2;
                ui.horizontal(|ui| {
                    let hint = if can_stack {
                        tr_format!("Scans {0} photos by EXIF capture time.", entry_count)
                    } else {
                        tr("Need at least 2 photos in view to stack.").to_owned()
                    };
                    ui.label(RichText::new(hint).size(11.0).color(theme::TEXT_MUTED));

                    ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                        let btn = egui::Button::new(
                            RichText::new(tr("  Auto-Stack  "))
                                .strong()
                                .color(Color32::WHITE),
                        )
                        .fill(theme::ACCENT_INDIGO);
                        if ui.add_enabled(can_stack, btn).clicked() {
                            confirmed = Some(self.max_gap_secs.clamp(1, 120));
                            close = true;
                        }
                        if ui.button(tr("Cancel")).clicked() {
                            close = true;
                        }
                    });
                });
            });

        self.open = open && !close;
        confirmed
    }
}

// ============================================================================
// 5. AI Focus / Blink & Duplicate Results Dialog
// ============================================================================

/// Per-photo AI sharpness / blink analysis record shown in [`AiCullResultsDialogState`].
#[derive(Debug, Clone)]
pub struct FocusCullEntry {
    pub path: PathBuf,
    pub file_name: String,
    pub focus_score: f32,
    pub is_blurry: bool,
    pub possible_blink: bool,
}

/// Action emitted by [`AiCullResultsDialogState::show`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AiCullDialogAction {
    RejectBlurry(Vec<PathBuf>),
    SelectPaths(Vec<PathBuf>),
}

/// Modal displaying AI Focus/Blink culling scores or perceptual Duplicate groups.
pub struct AiCullResultsDialogState {
    pub open: bool,
    is_duplicate_mode: bool,
    pub focus_entries: Vec<FocusCullEntry>,
    pub duplicate_groups: Vec<Vec<PathBuf>>,
}

impl Default for AiCullResultsDialogState {
    fn default() -> Self {
        Self::new()
    }
}

impl AiCullResultsDialogState {
    pub fn new() -> Self {
        Self {
            open: false,
            is_duplicate_mode: false,
            focus_entries: Vec::new(),
            duplicate_groups: Vec::new(),
        }
    }

    pub fn open_focus_results(&mut self, entries: Vec<FocusCullEntry>) {
        self.is_duplicate_mode = false;
        self.focus_entries = entries;
        self.duplicate_groups.clear();
        self.open = true;
    }

    pub fn open_duplicate_results(&mut self, groups: Vec<Vec<PathBuf>>) {
        self.is_duplicate_mode = true;
        self.duplicate_groups = groups;
        self.focus_entries.clear();
        self.open = true;
    }

    /// Renders the opaque AI Cull / Duplicate Results modal with bounded scroll area
    /// and pinned action footer.
    pub fn show(&mut self, ctx: &egui::Context) -> Option<AiCullDialogAction> {
        if !self.open {
            return None;
        }

        let mut open = self.open;
        let mut close = false;
        let mut action: Option<AiCullDialogAction> = None;

        let window_frame = egui::Frame::window(&ctx.global_style())
            .fill(theme::BG_PANEL)
            .stroke(Stroke::new(1.0, Color32::from_gray(72)));

        let body_max_h = (ctx.content_rect().height() - 250.0).clamp(220.0, 480.0);
        let is_duplicate_mode = self.is_duplicate_mode;
        let title = if is_duplicate_mode {
            tr("Duplicate & Similar Photo Groups")
        } else {
            tr("AI Focus & Blink Analysis")
        };

        egui::Window::new(title)
            .id(egui::Id::unique("rawr_ai_cull_results_modal"))
            .open(&mut open)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .collapsible(false)
            .resizable(false)
            .frame(window_frame)
            .default_width(580.0)
            .default_height(body_max_h + 76.0)
            .show(ctx, |ui| {
                ui.set_min_width(552.0);
                ui.set_max_width(560.0);

                let blurry_paths: Vec<PathBuf> = self
                    .focus_entries
                    .iter()
                    .filter(|e| e.is_blurry)
                    .map(|e| e.path.clone())
                    .collect();
                let blink_count = self
                    .focus_entries
                    .iter()
                    .filter(|e| e.possible_blink)
                    .count();

                ScrollArea::vertical()
                    .id_salt("rawr_ai_cull_results_scroll")
                    .max_height(body_max_h)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        if !is_duplicate_mode {
                            section_label(
                                ui,
                                &tr_format!(
                                    "FOCUS & BLINK REPORT ({0} ANALYZED)",
                                    self.focus_entries.len()
                                ),
                            );
                            if self.focus_entries.is_empty() {
                                ui.label(
                                    RichText::new(tr("No focus analysis entries available."))
                                        .size(11.5)
                                        .color(theme::TEXT_MUTED),
                                );
                            } else {
                                egui::Frame::new()
                                    .fill(theme::BG_CANVAS)
                                    .corner_radius(CornerRadius::same(6))
                                    .inner_margin(Margin::same(8))
                                    .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                                    .show(ui, |ui| {
                                        ui.set_width(ui.available_width());
                                        for entry in &self.focus_entries {
                                            ui.horizontal(|ui| {
                                                ui.add_sized(
                                                    [230.0, 20.0],
                                                    egui::Label::new(
                                                        RichText::new(&entry.file_name)
                                                            .monospace()
                                                            .size(11.0)
                                                            .color(theme::TEXT_PRIMARY),
                                                    )
                                                    .truncate(),
                                                )
                                                .on_hover_text(entry.path.display().to_string());

                                                ui.add_sized(
                                                    [78.0, 20.0],
                                                    egui::Label::new(
                                                        RichText::new(tr_format!(
                                                            "Score {0}",
                                                            format_args!(
                                                                "{:.1}",
                                                                entry.focus_score
                                                            )
                                                        ))
                                                        .monospace()
                                                        .size(10.5)
                                                        .color(theme::TEXT_MUTED),
                                                    ),
                                                );

                                                if entry.is_blurry {
                                                    status_pill(
                                                        ui,
                                                        tr("Blurry"),
                                                        COLOR_CONFLICT_BG,
                                                        Color32::WHITE,
                                                    );
                                                }
                                                if entry.possible_blink {
                                                    status_pill(
                                                        ui,
                                                        tr("Blink?"),
                                                        COLOR_AMBER_BG,
                                                        Color32::WHITE,
                                                    );
                                                }
                                                if !entry.is_blurry && !entry.possible_blink {
                                                    status_pill(
                                                        ui,
                                                        tr("Sharp"),
                                                        theme::BG_SURFACE,
                                                        COLOR_READY,
                                                    );
                                                }

                                                ui.with_layout(
                                                    egui::Layout::right_to_left(Align::Center),
                                                    |ui| {
                                                        if ui.small_button(tr("Select")).clicked() {
                                                            action = Some(
                                                                AiCullDialogAction::SelectPaths(
                                                                    vec![entry.path.clone()],
                                                                ),
                                                            );
                                                            close = true;
                                                        }
                                                    },
                                                );
                                            });
                                        }
                                    });
                            }
                        } else {
                            section_label(
                                ui,
                                &tr_format!(
                                    "SIMILARITY GROUPS ({0} FOUND)",
                                    self.duplicate_groups.len()
                                ),
                            );
                            if self.duplicate_groups.is_empty() {
                                ui.label(
                                    RichText::new(tr(
                                        "No duplicate or burst-similar groups were detected.",
                                    ))
                                    .size(11.5)
                                    .color(theme::TEXT_MUTED),
                                );
                            } else {
                                for (idx, group) in self.duplicate_groups.iter().enumerate() {
                                    egui::Frame::new()
                                        .fill(theme::BG_SURFACE)
                                        .corner_radius(CornerRadius::same(6))
                                        .inner_margin(Margin::same(8))
                                        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                                        .show(ui, |ui| {
                                            ui.set_width(ui.available_width());
                                            ui.horizontal(|ui| {
                                                ui.label(
                                                    RichText::new(tr_format!(
                                                        "Group #{0} ({1} photos)",
                                                        idx + 1,
                                                        group.len()
                                                    ))
                                                    .strong()
                                                    .size(11.5)
                                                    .color(Color32::WHITE),
                                                );
                                                ui.with_layout(
                                                    egui::Layout::right_to_left(Align::Center),
                                                    |ui| {
                                                        let btn = egui::Button::new(
                                                            RichText::new(tr(
                                                                "Select Duplicate Group",
                                                            ))
                                                            .size(10.5)
                                                            .color(Color32::WHITE),
                                                        )
                                                        .small()
                                                        .fill(theme::ACCENT_INDIGO);
                                                        if ui.add(btn).clicked() {
                                                            action = Some(
                                                                AiCullDialogAction::SelectPaths(
                                                                    group.clone(),
                                                                ),
                                                            );
                                                            close = true;
                                                        }
                                                    },
                                                );
                                            });
                                            ui.add_space(4.0);
                                            for path in group {
                                                let name = path
                                                    .file_name()
                                                    .map(|n| n.to_string_lossy().into_owned())
                                                    .unwrap_or_else(|| path.display().to_string());
                                                ui.add(
                                                    egui::Label::new(
                                                        RichText::new(format!("  - {name}"))
                                                            .monospace()
                                                            .size(10.5)
                                                            .color(theme::TEXT_MUTED),
                                                    )
                                                    .truncate(),
                                                )
                                                .on_hover_text(path.display().to_string());
                                            }
                                        });
                                    ui.add_space(6.0);
                                }
                            }
                        }
                    });

                ui.add_space(10.0);
                ui.separator();
                ui.add_space(6.0);

                // Pinned footer
                ui.horizontal(|ui| {
                    if !is_duplicate_mode {
                        ui.label(
                            RichText::new(tr_format!(
                                "{0} blurry  |  {1} possible blink",
                                blurry_paths.len(),
                                blink_count
                            ))
                            .monospace()
                            .size(11.0)
                            .color(if !blurry_paths.is_empty() {
                                COLOR_AMBER
                            } else {
                                theme::TEXT_MUTED
                            }),
                        );
                    } else {
                        let total_dups: usize = self.duplicate_groups.iter().map(Vec::len).sum();
                        ui.label(
                            RichText::new(tr_format!(
                                "{0} group(s)  |  {1} photo(s)",
                                self.duplicate_groups.len(),
                                total_dups
                            ))
                            .monospace()
                            .size(11.0)
                            .color(theme::TEXT_MUTED),
                        );
                    }

                    ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                        if ui.button(tr("Close")).clicked() {
                            close = true;
                        }
                        if !is_duplicate_mode {
                            let reject_btn = egui::Button::new(
                                RichText::new(tr("  Flag Blurry as Rejected (X)  "))
                                    .strong()
                                    .color(Color32::WHITE),
                            )
                            .fill(COLOR_CONFLICT_BG);
                            if ui
                                .add_enabled(!blurry_paths.is_empty(), reject_btn)
                                .clicked()
                            {
                                action = Some(AiCullDialogAction::RejectBlurry(blurry_paths));
                                close = true;
                            }
                        }
                    });
                });
            });

        self.open = open && !close;
        action
    }
}

fn status_pill(ui: &mut egui::Ui, text: &str, fill: Color32, text_color: Color32) {
    egui::Frame::new()
        .fill(fill)
        .corner_radius(CornerRadius::same(4))
        .inner_margin(Margin::symmetric(6, 1))
        .show(ui, |ui| {
            ui.label(RichText::new(text).size(10.0).strong().color(text_color));
        });
}

// ============================================================================
// 6. Tethered Capture Setup Dialog
// ============================================================================

/// Modal state for starting a live tethered shooting session.
pub struct TetherSetupDialogState {
    pub open: bool,
    pub session_name: String,
    pub capture_dir: PathBuf,
    pub trigger_command: String,
    pub auto_develop: bool,
}

impl Default for TetherSetupDialogState {
    fn default() -> Self {
        Self::new()
    }
}

impl TetherSetupDialogState {
    pub fn new() -> Self {
        Self {
            open: false,
            session_name: "Studio Session".to_owned(),
            capture_dir: PathBuf::new(),
            trigger_command: String::new(),
            auto_develop: true,
        }
    }

    pub fn open_with_dir(&mut self, default_dir: Option<PathBuf>) {
        if self.session_name.trim().is_empty() {
            self.session_name = "Studio Session".to_owned();
        }
        if let Some(dir) = default_dir
            && self.capture_dir.as_os_str().is_empty()
        {
            self.capture_dir = dir;
        }
        self.open = true;
    }

    /// Renders the centered Tethered Capture Setup modal.
    /// Returns `Some((session_name, capture_dir, trigger_command, auto_develop))`
    /// when the user clicks `"Start Tether Session"`.
    pub fn show(&mut self, ctx: &egui::Context) -> Option<(String, PathBuf, String, bool)> {
        if !self.open {
            return None;
        }

        let mut open = self.open;
        let mut close = false;
        let mut confirmed: Option<(String, PathBuf, String, bool)> = None;

        let window_frame = egui::Frame::window(&ctx.global_style())
            .fill(theme::BG_PANEL)
            .stroke(Stroke::new(1.0, Color32::from_gray(72)));

        let body_max_h = (ctx.content_rect().height() - 260.0).clamp(200.0, 420.0);

        egui::Window::new(tr("Tethered Capture Setup"))
            .id(egui::Id::unique("rawr_tether_setup_modal"))
            .open(&mut open)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .collapsible(false)
            .resizable(false)
            .frame(window_frame)
            .default_width(528.0)
            .default_height(body_max_h + 76.0)
            .show(ctx, |ui| {
                ui.set_min_width(500.0);
                ui.set_max_width(508.0);

                ScrollArea::vertical()
                    .id_salt("rawr_tether_setup_scroll")
                    .max_height(body_max_h)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        section_label(ui, tr("SESSION CONFIGURATION"));
                        egui::Frame::new()
                            .fill(theme::BG_SURFACE)
                            .corner_radius(CornerRadius::same(6))
                            .inner_margin(Margin::same(10))
                            .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                            .show(ui, |ui| {
                                egui::Grid::new("rawr_tether_setup_grid")
                                    .num_columns(2)
                                    .spacing([12.0, 8.0])
                                    .min_col_width(116.0)
                                    .show(ui, |ui| {
                                        ui.label(
                                            RichText::new(tr("Session Name")).color(theme::TEXT_MUTED),
                                        );
                                        ui.add(
                                            egui::TextEdit::singleline(&mut self.session_name)
                                                .hint_text(tr("Studio Session"))
                                                .desired_width(336.0),
                                        );
                                        ui.end_row();

                                        ui.label(
                                            RichText::new(tr("Capture Folder"))
                                                .color(theme::TEXT_MUTED),
                                        );
                                        ui.horizontal(|ui| {
                                            let mut dir_str =
                                                self.capture_dir.display().to_string();
                                            let resp = ui.add(
                                                egui::TextEdit::singleline(&mut dir_str)
                                                    .hint_text(tr("Choose watched capture directory..."))
                                                    .desired_width(256.0),
                                            );
                                            if resp.changed() {
                                                self.capture_dir = PathBuf::from(dir_str.trim());
                                            }
                                            if ui.button(tr("Browse...")).clicked()
                                                && let Some(folder) = rfd::FileDialog::new()
                                                    .set_title(tr("Choose Tether Capture Folder"))
                                                    .pick_folder()
                                            {
                                                self.capture_dir = folder;
                                            }
                                        });
                                        ui.end_row();

                                        ui.label(
                                            RichText::new(tr("Trigger Command"))
                                                .color(theme::TEXT_MUTED),
                                        );
                                        ui.add(
                                            egui::TextEdit::singleline(&mut self.trigger_command)
                                                .hint_text(
                                                    tr("Optional CLI e.g. gphoto2 --capture-image-and-download"),
                                                )
                                                .desired_width(336.0),
                                        );
                                        ui.end_row();

                                        ui.label("");
                                        ui.checkbox(
                                            &mut self.auto_develop,
                                            tr("Auto-open each incoming capture in Develop"),
                                        );
                                        ui.end_row();
                                    });
                            });
                    });

                ui.add_space(10.0);
                ui.separator();
                ui.add_space(6.0);

                let trimmed_name = self.session_name.trim().to_owned();
                let can_start = !trimmed_name.is_empty() && !self.capture_dir.as_os_str().is_empty();

                ui.horizontal(|ui| {
                    let hint = if trimmed_name.is_empty() {
                        tr("Enter a session name.")
                    } else if self.capture_dir.as_os_str().is_empty() {
                        tr("Choose a capture folder to watch.")
                    } else {
                        tr("Watches capture folder live for incoming RAW/JPEG shots.")
                    };
                    ui.label(RichText::new(hint).size(11.0).color(theme::TEXT_MUTED));

                    ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                        let btn = egui::Button::new(
                            RichText::new(tr("  Start Tether Session  "))
                                .strong()
                                .color(Color32::WHITE),
                        )
                        .fill(theme::ACCENT_INDIGO);
                        if ui.add_enabled(can_start, btn).clicked() {
                            confirmed = Some((
                                trimmed_name,
                                self.capture_dir.clone(),
                                self.trigger_command.trim().to_owned(),
                                self.auto_develop,
                            ));
                            close = true;
                        }
                        if ui.button(tr("Cancel")).clicked() {
                            close = true;
                        }
                    });
                });
            });

        self.open = open && !close;
        confirmed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn sample_entry(name: &str) -> CatalogEntry {
        CatalogEntry {
            path: PathBuf::from(format!("C:/Photos/{name}")),
            folder: PathBuf::from("C:/Photos"),
            file_name: name.to_owned(),
            file_size: 24_000_000,
            mtime_unix: 1_755_172_800,
            rating: 4,
            flag: PickFlag::Picked,
            color_label: ColorLabel::Blue,
            is_edited: true,
            camera_model: Some("Sony A7RV".to_owned()),
            lens: Some("FE 35mm F1.4 GM".to_owned()),
            iso: Some(400),
            aperture: Some(2.0),
            focal_mm: Some(35.0),
            shutter: Some("1/500".to_owned()),
            capture_date: Some("2026-12-25".to_owned()),
            keywords: vec!["street".to_owned()],
            title: None,
            caption: None,
            creator: None,
            copyright: None,
            in_quick_collection: false,
            stack_id: None,
            stack_rank: 0,
            stack_count: 1,
            gps_lat: None,
            gps_lon: None,
            capture_timestamp_unix: None,
            is_video: false,
            has_smart_preview: false,
        }
    }

    #[test]
    fn batch_dialogs_layout_cleanly_headless() {
        let ctx = egui::Context::default();
        theme::apply_darkroom_theme(&ctx);

        let mut copy_dlg = CopyPasteDialogState::new();
        copy_dlg.open_sync(CopySyncMask::default(), 5, "Selected Photos".to_owned());

        let mut rename_dlg = BatchRenameDialogState::new();
        rename_dlg.open_dialog();
        let entries = vec![sample_entry("DSC0001.ARW"), sample_entry("DSC0002.ARW")];

        let mut smart_dlg = SmartCollectionDialogState::new();
        smart_dlg.open_edit(&SmartCollection {
            id: 7,
            name: "High ISO Picks".to_owned(),
            rule: SmartCollectionRule {
                min_rating: 3,
                flag: Some(PickFlag::Picked),
                color_label: Some(ColorLabel::Green),
                edited_only: true,
                camera_contains: Some("Sony".to_owned()),
                lens_contains: Some("35mm".to_owned()),
                keyword: Some("street".to_owned()),
                min_iso: Some(800),
                max_iso: Some(12800),
            },
            photo_count: 4,
        });

        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                Vec2::new(1280.0, 800.0),
            )),
            ..Default::default()
        };

        let mut output = ctx.run_ui(raw_input, |ui| {
            let ctx = ui.ctx().clone();
            assert!(copy_dlg.show(&ctx).is_none());
            assert!(rename_dlg.show(&ctx, &entries).is_none());
            assert!(smart_dlg.show(&ctx).is_none());
        });
        assert!(!output.shapes.is_empty());
        output.textures_delta.clear();
    }

    #[test]
    fn empty_cull_reports_keep_the_requested_mode_in_every_language() {
        let ctx = egui::Context::default();
        crate::i18n::install_fonts(&ctx, "en");
        let mut dialog = AiCullResultsDialogState::new();
        let render = |dialog: &mut AiCullResultsDialogState| {
            let mut output = ctx.run_ui(Default::default(), |ui| {
                dialog.show(ui.ctx());
            });
            output.textures_delta.clear();
            output.shapes
        };
        dialog.open_duplicate_results(Vec::new());
        // Let egui measure the window before checking its visible contents.
        render(&mut dialog);
        for language in &crate::i18n::LANGUAGES {
            crate::i18n::select(Some(language.code));
            for duplicates in [true, false] {
                let (title, empty) = if duplicates {
                    dialog.open_duplicate_results(Vec::new());
                    (
                        "Duplicate & Similar Photo Groups",
                        "No duplicate or burst-similar groups were detected.",
                    )
                } else {
                    dialog.open_focus_results(Vec::new());
                    (
                        "AI Focus & Blink Analysis",
                        "No focus analysis entries available.",
                    )
                };
                let shapes = render(&mut dialog);
                for expected in [tr(title), tr(empty)] {
                    let found = shapes.iter().any(|clipped| {
                        matches!(&clipped.shape, egui::Shape::Text(text) if text.galley.text() == expected)
                    });
                    assert!(found, "{} missing {expected}", language.code);
                }
            }
        }
        crate::i18n::select(Some("en"));
    }

    #[test]
    fn studio_modals_render_cleanly_headless() {
        let ctx = egui::Context::default();
        theme::apply_darkroom_theme(&ctx);

        let mut auto_stack = AutoStackDialogState::new();
        auto_stack.open_dialog();
        assert_eq!(auto_stack.max_gap_secs, 5);

        let mut focus_dlg = AiCullResultsDialogState::new();
        focus_dlg.open_focus_results(vec![
            FocusCullEntry {
                path: PathBuf::from("C:/Photos/DSC0001.ARW"),
                file_name: "DSC0001.ARW".to_owned(),
                focus_score: 92.4,
                is_blurry: false,
                possible_blink: false,
            },
            FocusCullEntry {
                path: PathBuf::from("C:/Photos/DSC0002.ARW"),
                file_name: "DSC0002.ARW".to_owned(),
                focus_score: 18.2,
                is_blurry: true,
                possible_blink: true,
            },
        ]);

        let mut dup_dlg = AiCullResultsDialogState::new();
        dup_dlg.open_duplicate_results(vec![vec![
            PathBuf::from("C:/Photos/DSC0003.ARW"),
            PathBuf::from("C:/Photos/DSC0004.ARW"),
        ]]);

        let mut tether_dlg = TetherSetupDialogState::new();
        tether_dlg.open_with_dir(Some(PathBuf::from("C:/Shoots/Tether")));
        assert_eq!(tether_dlg.session_name, "Studio Session");
        assert!(tether_dlg.auto_develop);

        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                Vec2::new(1280.0, 800.0),
            )),
            ..Default::default()
        };

        let mut out1 = ctx.run_ui(raw_input.clone(), |ui| {
            let ctx = ui.ctx().clone();
            assert!(auto_stack.show(&ctx, 12).is_none());
            assert!(focus_dlg.show(&ctx).is_none());
            assert!(tether_dlg.show(&ctx).is_none());
        });
        assert!(!out1.shapes.is_empty());
        out1.textures_delta.clear();

        // Render duplicate-group mode separately so both AI Cull modes are exercised
        let mut out2 = ctx.run_ui(raw_input, |ui| {
            let ctx = ui.ctx().clone();
            assert!(dup_dlg.show(&ctx).is_none());
        });
        assert!(!out2.shapes.is_empty());
        out2.textures_delta.clear();
    }

    #[test]
    fn batch_rename_caches_preview_until_inputs_change_and_virtualizes_large_list() {
        let mut dlg = BatchRenameDialogState::new();
        dlg.open_dialog();
        let entries: Vec<CatalogEntry> = (0..1200)
            .map(|i| sample_entry(&format!("DSC_{i:04}.ARW")))
            .collect();

        dlg.refresh_previews_if_needed(&entries);
        let first_key = dlg.cached_key.clone().expect("cache populated");
        assert_eq!(dlg.cached_previews.len(), 1200);
        assert!(dlg.cached_previews[0].new_name.contains("0001"));

        // Re-running with identical inputs keeps the exact same cache key.
        dlg.refresh_previews_if_needed(&entries);
        assert_eq!(dlg.cached_key, Some(first_key.clone()));

        // Changing start_seq invalidates the cache and updates sequence numbers.
        dlg.start_seq = 50;
        dlg.refresh_previews_if_needed(&entries);
        assert_ne!(dlg.cached_key, Some(first_key));
        assert!(dlg.cached_previews[0].new_name.contains("0050"));

        // Headless virtualized render of 1,200 rows completes cleanly.
        let ctx = egui::Context::default();
        theme::apply_darkroom_theme(&ctx);
        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                Vec2::new(1280.0, 800.0),
            )),
            ..Default::default()
        };
        let mut out = ctx.run_ui(raw_input, |ui| {
            let ctx = ui.ctx().clone();
            assert!(dlg.show(&ctx, &entries).is_none());
        });
        assert!(!out.shapes.is_empty());
        out.textures_delta.clear();
    }
}
