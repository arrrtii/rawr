//! Edit Profile and Learn / Retrain tabs for the Personal Editing Intelligence modal.

use super::recipe_map::ProfileBias;
use super::store::ProfileGenre;
use super::ui::{TrainModeChoice, TrainingSource, UiAction, UiDraft, UiView};
use super::worker::MAX_TRAINING_PHOTOS;
use crate::i18n::tr;
use egui::{RichText, Ui};

pub(super) fn render_edit_tab(
    ui: &mut Ui,
    draft: &mut UiDraft,
    view: &mut UiView<'_>,
    action: &mut UiAction,
) {
    let Some(profile) = view.active_profile else {
        ui.weak(tr("Select a profile to edit."));
        return;
    };

    ui.strong(tr("Profile Identity"));
    let mut meta_changed = false;
    egui::Grid::new("personal_style_edit_meta")
        .num_columns(2)
        .spacing([10.0, 6.0])
        .show(ui, |ui| {
            ui.label(tr("Name"));
            meta_changed |= ui
                .add(egui::TextEdit::singleline(&mut draft.edit_name).char_limit(64))
                .changed();
            ui.end_row();

            ui.label(tr("Genre"));
            meta_changed |= genre_selector(
                ui,
                "edit_genre_combo",
                &mut draft.edit_genre,
                &mut draft.edit_custom_genre,
            );
            ui.end_row();

            ui.label(tr("Notes"));
            meta_changed |= ui
                .add(
                    egui::TextEdit::multiline(&mut draft.edit_notes)
                        .desired_rows(2)
                        .char_limit(240),
                )
                .changed();
            ui.end_row();
        });
    if meta_changed {
        *action = UiAction::EditMetadataChanged;
    }

    ui.add_space(6.0);
    ui.horizontal(|ui| {
        ui.strong(tr("Fine-Tune Bias Offsets"));
        if !view.active_controls.bias.is_zero() && ui.small_button(tr("Reset biases")).clicked() {
            view.active_controls.bias = ProfileBias::default();
            *action = UiAction::ControlsEdited;
        }
    });
    let b = &mut view.active_controls.bias;
    let mut bias_changed = false;
    bias_changed |= ui
        .add(egui::Slider::new(&mut b.exposure, -2.0..=2.0).text(tr("Exposure EV")))
        .changed();
    bias_changed |= ui
        .add(egui::Slider::new(&mut b.contrast, -40.0..=40.0).text(tr("Contrast")))
        .changed();
    bias_changed |= ui
        .add(egui::Slider::new(&mut b.temperature, -40.0..=40.0).text(tr("Temperature")))
        .changed();
    bias_changed |= ui
        .add(egui::Slider::new(&mut b.tint, -40.0..=40.0).text(tr("Tint")))
        .changed();
    bias_changed |= ui
        .add(egui::Slider::new(&mut b.highlights, -40.0..=40.0).text(tr("Highlights")))
        .changed();
    bias_changed |= ui
        .add(egui::Slider::new(&mut b.shadows, -40.0..=40.0).text(tr("Shadows")))
        .changed();
    bias_changed |= ui
        .add(egui::Slider::new(&mut b.vibrance, -40.0..=40.0).text(tr("Vibrance")))
        .changed();
    bias_changed |= ui
        .add(egui::Slider::new(&mut b.saturation, -40.0..=40.0).text(tr("Saturation")))
        .changed();
    if bias_changed {
        *action = UiAction::ControlsEdited;
    }

    ui.add_space(6.0);
    let stats = &profile.model.stats;
    ui.strong(tr("Learned Model Summary"));
    ui.small(tr_format!(
        "Trained on {0} photos ({1} active scene features) · Fit error: Exposure ±{2} EV, Temp ±{3}",
        stats.sample_count,
        stats.active_feature_count,
        format_args!("{:.2}", stats.exposure_mae),
        format_args!("{:.1}", stats.temperature_mae),
    ));
    if !stats.camera_models.is_empty() {
        ui.small(tr_format!("Cameras: {0}", stats.camera_models.join(", ")));
    }

    ui.add_space(8.0);
    ui.horizontal_wrapped(|ui| {
        let valid_name = !draft.edit_name.trim().is_empty();
        if ui
            .add_enabled(
                view.dirty && valid_name,
                egui::Button::new(tr("Save Changes")),
            )
            .clicked()
        {
            *action = UiAction::SaveProfile;
        }
        if ui
            .add_enabled(view.dirty, egui::Button::new(tr("Revert")))
            .clicked()
        {
            *action = UiAction::RevertProfile;
        }
        if ui.button(tr("Duplicate")).clicked() {
            *action = UiAction::DuplicateProfile;
        }
        let confirming = draft.confirm_delete_id.as_deref() == Some(profile.id.as_str());
        if confirming {
            if ui
                .button(RichText::new(tr("Confirm Delete")).color(ui.visuals().error_fg_color))
                .clicked()
            {
                *action = UiAction::DeleteProfile(profile.id.clone());
            }
            if ui.button(tr("Cancel")).clicked() {
                draft.confirm_delete_id = None;
            }
        } else if ui.button(tr("Delete")).clicked() {
            draft.confirm_delete_id = Some(profile.id.clone());
        }
    });
}

pub(super) fn render_learn_tab(
    ui: &mut Ui,
    draft: &mut UiDraft,
    view: &UiView<'_>,
    action: &mut UiAction,
) {
    if let Some(progress) = view.training_progress {
        let frac = if progress.total > 0 {
            progress.done as f32 / progress.total as f32
        } else {
            0.0
        };
        ui.strong(tr("Learning Personal Style Locally…"));
        ui.add(egui::ProgressBar::new(frac).text(tr_format!(
            "{0} / {1} analyzed · {2} learned · {3} skipped · {4} failed",
            progress.done,
            progress.total,
            progress.learned,
            progress.skipped_unedited,
            progress.failed
        )));
        if !progress.current_name.is_empty() {
            ui.small(progress.current_name.as_str());
        }
        ui.add_space(6.0);
        if ui.button(tr("Cancel Analysis")).clicked() {
            *action = UiAction::CancelTraining;
        }
        return;
    }

    ui.strong(tr("Training Target"));
    ui.horizontal_wrapped(|ui| {
        ui.selectable_value(
            &mut draft.train_mode,
            TrainModeChoice::CreateNew,
            tr("New profile"),
        );
        ui.add_enabled_ui(view.active_profile.is_some(), |ui| {
            ui.selectable_value(
                &mut draft.train_mode,
                TrainModeChoice::UpdateSelected,
                tr("Add to selected"),
            );
            ui.selectable_value(
                &mut draft.train_mode,
                TrainModeChoice::RetrainSelected,
                tr("Retrain selected"),
            );
        });
    });

    if draft.train_mode == TrainModeChoice::CreateNew {
        egui::Grid::new("personal_style_new_profile")
            .num_columns(2)
            .spacing([10.0, 6.0])
            .show(ui, |ui| {
                ui.label(tr("Profile name"));
                ui.add(
                    egui::TextEdit::singleline(&mut draft.new_name)
                        .hint_text(tr("e.g. Warm Editorial Wedding"))
                        .char_limit(64),
                );
                ui.end_row();
                ui.label(tr("Genre"));
                genre_selector(
                    ui,
                    "new_genre_combo",
                    &mut draft.new_genre,
                    &mut draft.new_custom_genre,
                );
                ui.end_row();
            });
    } else if let Some(p) = view.active_profile {
        ui.small(tr_format!(
            "Target: {0} ({1}, currently {2} photos)",
            p.name,
            p.genre.label(),
            p.model.stats.sample_count
        ));
    }

    ui.add_space(6.0);
    ui.strong(tr("Training Photos"));
    ui.radio_value(
        &mut draft.train_source,
        TrainingSource::Selected,
        tr_format!("Selected photos ({0})", view.selected_candidate_count),
    );
    ui.radio_value(
        &mut draft.train_source,
        TrainingSource::EditedInScope,
        tr_format!(
            "Edited photos in current view ({0})",
            view.scope_edited_count
        ),
    );
    ui.checkbox(
        &mut draft.skip_unedited,
        tr("Skip unedited (neutral) photos"),
    );

    let candidate_count = match draft.train_source {
        TrainingSource::Selected => view.selected_candidate_count,
        TrainingSource::EditedInScope => view.scope_edited_count,
    };
    if candidate_count > MAX_TRAINING_PHOTOS {
        ui.small(tr_format!(
            "Large selection: up to {0} evenly spaced photos will be analyzed locally.",
            MAX_TRAINING_PHOTOS
        ));
    }

    let can_start = candidate_count >= 1
        && (draft.train_mode != TrainModeChoice::CreateNew || !draft.new_name.trim().is_empty())
        && (draft.train_mode == TrainModeChoice::CreateNew || view.active_profile.is_some());
    let btn_label = match draft.train_mode {
        TrainModeChoice::CreateNew => tr("Learn New Profile"),
        TrainModeChoice::UpdateSelected => tr("Add Photos & Refit"),
        TrainModeChoice::RetrainSelected => tr("Retrain Profile"),
    };
    ui.add_space(4.0);
    if ui
        .add_enabled(
            can_start,
            egui::Button::new(RichText::new(btn_label).strong()),
        )
        .clicked()
    {
        *action = UiAction::StartTraining;
    }

    if let Some(outcome) = view.last_train_outcome {
        ui.add_space(8.0);
        ui.separator();
        ui.strong(tr("Last Learning Run"));
        ui.small(tr_format!(
            "Learned from {0} edited photo(s) ({1} total in model · {2} unedited skipped · {3} failed)",
            outcome.learned_this_run,
            outcome.model.stats.sample_count,
            outcome.skipped_unedited,
            outcome.total_failed
        ));
        if outcome.skipped_duplicates > 0 {
            ui.small(tr_format!(
                "Skipped {0} duplicates.",
                outcome.skipped_duplicates
            ));
        }
        if let Some((kept, total)) = outcome.sampled_from_total {
            ui.small(tr_format!(
                "Bounded sample: analyzed {0} of {1} unique photos.",
                kept,
                total
            ));
        }
        for (fname, reason) in &outcome.failed_items {
            ui.colored_label(ui.visuals().error_fg_color, format!("{fname}: {reason}"));
        }
    }
}

fn genre_selector(
    ui: &mut Ui,
    id: &str,
    genre: &mut ProfileGenre,
    custom_text: &mut String,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        let is_custom = matches!(genre, ProfileGenre::Custom(_));
        egui::ComboBox::from_id_salt(id)
            .selected_text(if is_custom {
                tr("Custom").to_owned()
            } else {
                genre.label()
            })
            .show_ui(ui, |ui| {
                for preset in ProfileGenre::PRESETS {
                    if ui
                        .selectable_label(*genre == preset, preset.label())
                        .clicked()
                    {
                        *genre = preset;
                        changed = true;
                    }
                }
                if ui.selectable_label(is_custom, tr("Custom")).clicked() && !is_custom {
                    *genre = ProfileGenre::Custom(custom_text.clone());
                    changed = true;
                }
            });
        if matches!(genre, ProfileGenre::Custom(_))
            && ui
                .add(
                    egui::TextEdit::singleline(custom_text)
                        .hint_text(tr("Genre name"))
                        .desired_width(120.0)
                        .char_limit(32),
                )
                .changed()
        {
            *genre = ProfileGenre::Custom(custom_text.clone());
            changed = true;
        }
    });
    changed
}
