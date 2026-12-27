use super::{COLOR_CONFLICT_BG, COLOR_READY, section_label};
use crate::i18n::tr;
use crate::theme;
use egui::{Align, Align2, Color32, CornerRadius, Margin, RichText, ScrollArea, Stroke, Vec2};
use std::path::PathBuf;

const COLOR_AMBER: Color32 = Color32::from_rgb(245, 158, 11);
const COLOR_AMBER_BG: Color32 = Color32::from_rgb(180, 83, 9);

// ============================================================================
// Auto-Stack by Capture Time Dialog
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
                            RichText::new(tr_format!(
                                "Group adjacent photos among {0} visible shot(s) captured within the time gap below:",
                                entry_count
                            ))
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
                            for (label, secs) in [
                                (tr("2s Burst"), 2),
                                (tr("5s Bracket"), 5),
                                (tr("15s Scene"), 15),
                                (tr("60s Set"), 60),
                            ] {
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
// AI Focus / Blink & Duplicate Results Dialog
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
