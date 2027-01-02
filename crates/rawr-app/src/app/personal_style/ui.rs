//! Modal UI shell and Apply & Preview tab for Personal Editing Intelligence.
//!
//! Strict View -> Action separation: no filesystem I/O, thread spawning, or `RawrApp`
//! mutations occur inside widget closures.

use super::features::ImageConditions;
use super::model::StylePrediction;
use super::recipe_map::{ApplyMode, ProfileControls, SliderDiff};
use super::store::{CorruptProfileNotice, PersonalStyleProfile, ProfileGenre};
use super::ui_editors::{render_edit_tab, render_learn_tab};
use super::worker::{TrainOutcome, TrainProgress};
use crate::i18n::tr;
use crate::theme;
use egui::{Color32, Context, Id, RichText, Ui, vec2};
use rawr_core::EditRecipe;
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum UiTab {
    #[default]
    Apply,
    Edit,
    Learn,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum TrainingSource {
    #[default]
    Selected,
    EditedInScope,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum TrainModeChoice {
    #[default]
    CreateNew,
    UpdateSelected,
    RetrainSelected,
}

/// UI-local form fields owned by `PersonalStyle`.
pub(super) struct UiDraft {
    pub tab: UiTab,
    pub genre_filter: Option<ProfileGenre>,
    pub new_name: String,
    pub new_genre: ProfileGenre,
    pub new_custom_genre: String,
    pub train_source: TrainingSource,
    pub train_mode: TrainModeChoice,
    pub skip_unedited: bool,
    pub edit_name: String,
    pub edit_genre: ProfileGenre,
    pub edit_custom_genre: String,
    pub edit_notes: String,
    pub confirm_delete_id: Option<String>,
}

impl Default for UiDraft {
    fn default() -> Self {
        Self {
            tab: UiTab::Apply,
            genre_filter: None,
            new_name: String::new(),
            new_genre: ProfileGenre::Portrait,
            new_custom_genre: String::new(),
            train_source: TrainingSource::Selected,
            train_mode: TrainModeChoice::CreateNew,
            skip_unedited: true,
            edit_name: String::new(),
            edit_genre: ProfileGenre::Portrait,
            edit_custom_genre: String::new(),
            edit_notes: String::new(),
            confirm_delete_id: None,
        }
    }
}

impl UiDraft {
    pub(super) fn sync_from_profile(&mut self, profile: &PersonalStyleProfile) {
        self.edit_name = profile.name.clone();
        self.edit_notes = profile.notes.clone();
        match &profile.genre {
            ProfileGenre::Custom(custom) => {
                self.edit_genre = ProfileGenre::Custom(custom.clone());
                self.edit_custom_genre = custom.clone();
            }
            other => {
                self.edit_genre = other.clone();
                self.edit_custom_genre.clear();
            }
        }
        self.confirm_delete_id = None;
    }

    pub(super) fn resolved_new_genre(&self) -> ProfileGenre {
        resolve_genre(&self.new_genre, &self.new_custom_genre)
    }

    pub(super) fn resolved_edit_genre(&self) -> ProfileGenre {
        resolve_genre(&self.edit_genre, &self.edit_custom_genre)
    }
}

fn resolve_genre(selected: &ProfileGenre, custom_text: &str) -> ProfileGenre {
    match selected {
        ProfileGenre::Custom(_) => {
            let trimmed = custom_text.trim();
            if trimmed.is_empty() {
                ProfileGenre::Custom(tr("Custom").to_owned())
            } else {
                ProfileGenre::Custom(trimmed.to_owned())
            }
        }
        other => other.clone(),
    }
}

pub(super) struct UiView<'a> {
    pub profiles: &'a [PersonalStyleProfile],
    pub selected_id: Option<&'a str>,
    pub active_profile: Option<&'a PersonalStyleProfile>,
    pub active_controls: &'a mut ProfileControls,
    pub dirty: bool,
    pub current_photo_label: Option<&'a str>,
    pub current_conditions: Option<&'a ImageConditions>,
    pub analyzing_current: bool,
    pub analyze_error: Option<&'a str>,
    pub prediction: Option<&'a StylePrediction>,
    pub current_recipe: &'a EditRecipe,
    pub proposed_recipe: Option<(&'a EditRecipe, usize)>,
    pub apply_blocked_reason: Option<&'a str>,
    pub can_undo_last_apply: bool,
    pub training_progress: Option<&'a TrainProgress>,
    pub last_train_outcome: Option<&'a TrainOutcome>,
    pub selected_candidate_count: usize,
    pub scope_edited_count: usize,
    pub warnings: &'a [CorruptProfileNotice],
    pub error: Option<&'a str>,
    pub status: Option<&'a str>,
}

pub(super) enum UiAction {
    None,
    Close,
    SelectProfile(String),
    ControlsEdited,
    EditMetadataChanged,
    ApplyToCurrentPhoto,
    UndoLastApply,
    SaveProfile,
    RevertProfile,
    DuplicateProfile,
    DeleteProfile(String),
    StartTraining,
    CancelTraining,
    RetryAnalyzeCurrent,
    QuarantineCorrupt(PathBuf),
    DismissError,
    DismissStatus,
}

pub(super) fn show_modal(ctx: &Context, draft: &mut UiDraft, view: &mut UiView<'_>) -> UiAction {
    let mut action = UiAction::None;
    let modal = egui::Modal::new(Id::unique("personal-editing-intelligence")).show(ctx, |ui| {
        let avail = ctx.content_rect().size() - vec2(56.0, 72.0);
        let width = avail.x.clamp(520.0, 960.0);
        let body_h = (avail.y - 110.0).clamp(260.0, 560.0);
        ui.set_width(width);

        render_header(ui, view, &mut action);
        ui.separator();
        render_banners(ui, view, &mut action);

        ui.horizontal_top(|ui| {
            let sidebar_w = (width * 0.27).clamp(185.0, 250.0);
            ui.vertical(|ui| {
                ui.set_width(sidebar_w);
                render_profile_sidebar(ui, body_h, draft, view, &mut action);
            });
            ui.separator();
            ui.vertical(|ui| {
                ui.set_width((width - sidebar_w - 24.0).max(280.0));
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
        ui.heading(tr("Personal Editing Intelligence"));
        ui.weak(tr("Local · Offline"));
        if let Some(photo) = view.current_photo_label {
            ui.label(
                RichText::new(tr_format!("Photo: {0}", photo))
                    .size(11.5)
                    .color(theme::TEXT_MUTED),
            );
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.button(tr("Close")).clicked() {
                *action = UiAction::Close;
            }
            ui.weak(tr_format!("{0} profiles", view.profiles.len()));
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
                        "{0} saved profile file(s) could not be loaded and were left untouched.",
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

fn render_profile_sidebar(
    ui: &mut Ui,
    body_h: f32,
    draft: &mut UiDraft,
    view: &UiView<'_>,
    action: &mut UiAction,
) {
    ui.horizontal(|ui| {
        ui.strong(tr("Genre Profiles"));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.small_button(tr("+ Learn")).clicked() {
                draft.tab = UiTab::Learn;
                draft.train_mode = TrainModeChoice::CreateNew;
            }
        });
    });

    let filter_label = draft
        .genre_filter
        .as_ref()
        .map(ProfileGenre::label)
        .unwrap_or_else(|| tr("All genres").to_owned());
    egui::ComboBox::from_id_salt("personal_style_genre_filter")
        .width(ui.available_width())
        .selected_text(filter_label)
        .show_ui(ui, |ui| {
            if ui
                .selectable_label(draft.genre_filter.is_none(), tr("All genres"))
                .clicked()
            {
                draft.genre_filter = None;
            }
            let mut genres: Vec<ProfileGenre> = Vec::new();
            for p in view.profiles {
                if !genres.contains(&p.genre) {
                    genres.push(p.genre.clone());
                }
            }
            for g in genres {
                let selected = draft.genre_filter.as_ref() == Some(&g);
                if ui.selectable_label(selected, g.label()).clicked() {
                    draft.genre_filter = Some(g);
                }
            }
        });
    ui.add_space(4.0);

    egui::ScrollArea::vertical()
        .id_salt("personal_style_profile_list")
        .max_height((body_h - 62.0).max(120.0))
        .show(ui, |ui| {
            let visible: Vec<&PersonalStyleProfile> = view
                .profiles
                .iter()
                .filter(|p| {
                    draft
                        .genre_filter
                        .as_ref()
                        .is_none_or(|wanted| &p.genre == wanted)
                })
                .collect();
            if visible.is_empty() {
                ui.weak(tr(
                    "No profiles yet. Select 2+ edited photos and learn your first style.",
                ));
                return;
            }
            for profile in visible {
                let is_selected = view.selected_id == Some(profile.id.as_str());
                let title = if is_selected && view.dirty {
                    format!("{} *", profile.name)
                } else {
                    profile.name.clone()
                };
                let subtitle = tr_format!(
                    "{0} · {1} photos",
                    profile.genre.label(),
                    profile.model.stats.sample_count
                );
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
                        ui.small(subtitle);
                    })
                    .response
                    .interact(egui::Sense::click());
                if resp.clicked() && !is_selected {
                    *action = UiAction::SelectProfile(profile.id.clone());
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
        ui.selectable_value(&mut draft.tab, UiTab::Apply, tr("Apply & Preview"));
        ui.add_enabled_ui(view.active_profile.is_some(), |ui| {
            ui.selectable_value(&mut draft.tab, UiTab::Edit, tr("Edit Profile"));
        });
        ui.selectable_value(&mut draft.tab, UiTab::Learn, tr("Learn / Retrain"));
    });
    ui.separator();

    egui::ScrollArea::vertical()
        .id_salt(("personal_style_tab_body", draft.tab as u8))
        .max_height((body_h - 40.0).max(160.0))
        .show(ui, |ui| match draft.tab {
            UiTab::Apply => render_apply_tab(ui, view, action),
            UiTab::Edit => render_edit_tab(ui, draft, view, action),
            UiTab::Learn => render_learn_tab(ui, draft, view, action),
        });
}

fn render_apply_tab(ui: &mut Ui, view: &mut UiView<'_>, action: &mut UiAction) {
    let Some(profile) = view.active_profile else {
        ui.label(tr(
            "Select a saved profile on the left or learn a new profile from edited photos.",
        ));
        return;
    };

    render_current_photo_conditions(ui, view, action);
    ui.add_space(6.0);
    if let Some(pred) = view.prediction {
        render_prediction_confidence(ui, pred);
        ui.add_space(6.0);
    }

    ui.strong(tr("Adaptive Controls"));
    let controls = &mut *view.active_controls;
    let mut changed = false;
    changed |= ui
        .add(
            egui::Slider::new(&mut controls.strength, 0.0..=1.5)
                .text(tr("Strength"))
                .custom_formatter(|v, _| format!("{:.0}%", v * 100.0)),
        )
        .changed();
    changed |= ui
        .add(
            egui::Slider::new(&mut controls.adaptivity, 0.0..=1.0)
                .text(tr("Scene adaptation"))
                .custom_formatter(|v, _| format!("{:.0}%", v * 100.0)),
        )
        .on_hover_text(tr(
            "0% uses the profile's average edit; 100% adapts sliders to this photo's light, contrast, white balance, and ISO.",
        ))
        .changed();
    ui.horizontal(|ui| {
        ui.label(tr("Apply mode:"));
        changed |= ui
            .selectable_value(
                &mut controls.apply_mode,
                ApplyMode::ReplaceGroups,
                tr("Replace enabled groups"),
            )
            .changed();
        changed |= ui
            .selectable_value(
                &mut controls.apply_mode,
                ApplyMode::BlendWithCurrent,
                tr("Blend with current"),
            )
            .changed();
    });

    let g = &mut controls.groups;
    egui::Grid::new("personal_style_group_toggles")
        .num_columns(3)
        .spacing([12.0, 4.0])
        .show(ui, |ui| {
            changed |= ui.checkbox(&mut g.light, tr("Light / Tone")).changed();
            changed |= ui
                .checkbox(&mut g.white_balance, tr("White Balance"))
                .changed();
            changed |= ui.checkbox(&mut g.presence, tr("Presence")).changed();
            ui.end_row();
            changed |= ui.checkbox(&mut g.tone_curve, tr("Tone Curve")).changed();
            changed |= ui
                .checkbox(&mut g.color, tr("HSL & Color Grading"))
                .changed();
            changed |= ui
                .checkbox(&mut g.finishing, tr("Detail & Effects"))
                .changed();
            ui.end_row();
            changed |= ui
                .checkbox(&mut g.profile_look, tr("Camera Profile / B&W"))
                .changed();
            ui.end_row();
        });
    if changed {
        *action = UiAction::ControlsEdited;
    }

    ui.add_space(6.0);
    if let (Some(pred), Some((proposed, changed_count))) = (view.prediction, view.proposed_recipe) {
        render_slider_preview(
            ui,
            pred,
            view.current_recipe,
            proposed,
            changed_count,
            view.active_controls,
        );
    }

    ui.add_space(8.0);
    ui.horizontal_wrapped(|ui| {
        let can_apply = view.apply_blocked_reason.is_none()
            && view.proposed_recipe.is_some()
            && view.active_controls.groups.any_enabled()
            && !view.analyzing_current;
        let mut apply_btn = ui.add_enabled(
            can_apply,
            egui::Button::new(RichText::new(tr("Apply to Current Photo")).strong()),
        );
        if let Some(reason) = view.apply_blocked_reason {
            apply_btn = apply_btn.on_disabled_hover_text(reason);
        }
        if apply_btn.clicked() {
            *action = UiAction::ApplyToCurrentPhoto;
        }
        if view.can_undo_last_apply && ui.button(tr("Undo Last Apply")).clicked() {
            *action = UiAction::UndoLastApply;
        }
        if view.dirty
            && ui
                .button(tr_format!("Save \"{0}\" defaults", profile.name))
                .clicked()
        {
            *action = UiAction::SaveProfile;
        }
    });
    if let Some(reason) = view.apply_blocked_reason {
        ui.small(RichText::new(reason).color(theme::TEXT_MUTED));
    }
}

fn render_current_photo_conditions(ui: &mut Ui, view: &UiView<'_>, action: &mut UiAction) {
    if view.analyzing_current {
        ui.horizontal(|ui| {
            ui.spinner();
            ui.label(tr("Analyzing current photo lighting and color conditions…"));
        });
        return;
    }
    if let Some(err) = view.analyze_error {
        ui.horizontal_wrapped(|ui| {
            ui.colored_label(ui.visuals().error_fg_color, err);
            if ui.small_button(tr("Retry")).clicked() {
                *action = UiAction::RetryAnalyzeCurrent;
            }
        });
        return;
    }
    let Some(cond) = view.current_conditions else {
        ui.weak(tr(
            "Open a photo to inspect scene conditions and preview adapted sliders.",
        ));
        return;
    };
    ui.horizontal_wrapped(|ui| {
        ui.strong(tr("Scene conditions:"));
        for (k, v) in cond.summary_chips() {
            egui::Frame::new()
                .fill(theme::BG_SURFACE)
                .inner_margin(egui::Margin::symmetric(6, 2))
                .corner_radius(3.0)
                .show(ui, |ui| {
                    ui.small(format!("{k}: {v}"));
                });
        }
    });
}

fn render_prediction_confidence(ui: &mut Ui, pred: &StylePrediction) {
    let pct = (pred.confidence * 100.0).round();
    let label = if pred.out_of_distribution {
        tr_format!("Novel lighting ({0}% match — extrapolation damped)", pct)
    } else if pred.confidence >= 0.70 {
        tr_format!("High match ({0}%)", pct)
    } else {
        tr_format!("Moderate match ({0}%)", pct)
    };
    ui.add(egui::ProgressBar::new(pred.confidence).text(label));
    if !pred.nearest_exemplars.is_empty() {
        let names: Vec<String> = pred
            .nearest_exemplars
            .iter()
            .map(|(n, s)| format!("{n} ({:.0}%)", s * 100.0))
            .collect();
        ui.small(
            RichText::new(tr_format!("Closest training edits: {0}", names.join(", ")))
                .color(theme::TEXT_MUTED),
        );
    }
}

fn render_slider_preview(
    ui: &mut Ui,
    pred: &StylePrediction,
    current: &EditRecipe,
    proposed: &EditRecipe,
    changed_count: usize,
    controls: &ProfileControls,
) {
    ui.strong(tr_format!(
        "Proposed Develop Sliders ({0} changed)",
        changed_count
    ));
    let diffs: Vec<SliderDiff> = pred.slider_diffs(current, proposed);
    if diffs.is_empty() {
        ui.weak(tr(
            "No Basic or Finishing slider changes for current settings.",
        ));
    } else {
        egui::Grid::new("personal_style_slider_diffs")
            .striped(true)
            .num_columns(4)
            .spacing([14.0, 3.0])
            .show(ui, |ui| {
                ui.weak(tr("Slider"));
                ui.weak(tr("Current"));
                ui.weak(tr("Proposed"));
                ui.weak(tr("Scene adapt"));
                ui.end_row();
                for d in &diffs {
                    ui.label(d.label);
                    ui.monospace(format_slider_val(d.current, d.precision));
                    ui.monospace(
                        RichText::new(format_slider_val(d.proposed, d.precision)).strong(),
                    );
                    ui.monospace(
                        RichText::new(format_slider_val(d.adaptive_delta, d.precision))
                            .color(theme::TEXT_MUTED),
                    );
                    ui.end_row();
                }
            });
    }
    for note in pred.extra_notes(current, proposed, controls) {
        ui.small(format!("· {note}"));
    }
}

fn format_slider_val(v: f32, precision: u8) -> String {
    let clean = if v.abs() < 0.004 { 0.0 } else { v };
    if precision == 2 {
        format!("{clean:+.2}")
    } else {
        format!("{clean:+.1}")
    }
}
