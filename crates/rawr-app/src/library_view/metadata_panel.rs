//! Right-hand Library Inspector: EXIF summary, Metadata Presets, Description, Keywords, and Albums.

use super::quick_develop::render_quick_develop_section;
use super::{LibraryAction, LibraryViewState, format_file_size};
use crate::i18n::tr;
use crate::theme;
use egui::{Align, Color32, CornerRadius, Margin, RichText, ScrollArea, Stroke, Vec2};
use rawr_catalog::{Album, CatalogEntry, builtin_keyword_sets};
use std::path::{Path, PathBuf};

/// Persistent editable buffers for the right-hand Metadata & Keywords inspector.
#[derive(Debug, Default, Clone)]
pub struct MetadataPanelState {
    pub loaded_path: Option<PathBuf>,
    pub title_buf: String,
    pub caption_buf: String,
    pub new_keyword_buf: String,
    pub active_keyword_set_idx: usize,
    pub batch_denoise_status: Option<String>,
}

/// Right-hand Library Inspector featuring studio Quick Develop (presets, Auto Tone, B&W,
/// Reset, and compact Exposure/Temp/Contrast/Vibrance nudges) alongside Metadata, EXIF, Keywords,
/// and Album membership.
#[allow(clippy::too_many_arguments)]
pub fn render_library_right_panel(
    ui: &mut egui::Ui,
    state: &mut MetadataPanelState,
    view_state: &mut LibraryViewState,
    entry: Option<&CatalogEntry>,
    albums: &[Album],
    photo_album_ids: &[i64],
    presets: &[rawr_core::Preset],
    selected_count: usize,
) -> LibraryAction {
    let mut action = LibraryAction::default();

    // Sync editable buffers when the inspected photo changes
    let current_path = entry.map(|e| e.path.as_path());
    if state.loaded_path.as_deref() != current_path {
        state.loaded_path = current_path.map(Path::to_path_buf);
        state.title_buf = entry.and_then(|e| e.title.clone()).unwrap_or_default();
        state.caption_buf = entry.and_then(|e| e.caption.clone()).unwrap_or_default();
        state.new_keyword_buf.clear();
    }

    egui::Panel::right("rawr_library_metadata")
        .default_size(264.0)
        .size_range(220.0..=340.0)
        .resizable(true)
        .frame(
            egui::Frame::new()
                .fill(theme::BG_PANEL)
                .inner_margin(Margin::same(10))
                .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE)),
        )
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(tr("LIBRARY INSPECTOR"))
                        .size(11.0)
                        .strong()
                        .color(theme::TEXT_MUTED),
                );
                ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                    if ui
                        .small_button("x")
                        .on_hover_text(tr("Close Library Inspector panel"))
                        .clicked()
                    {
                        action.toggle_metadata_panel = true;
                    }
                });
            });
            ui.add_space(6.0);
            ui.separator();
            ui.add_space(6.0);

            let Some(e) = entry else {
                ui.centered_and_justified(|ui| {
                    ui.label(
                        RichText::new(tr(
                            "Select a photo for Quick Develop, EXIF, keywords, and albums.",
                        ))
                        .size(11.5)
                        .color(theme::TEXT_MUTED),
                    );
                });
                return;
            };

            let mut keywords = e.keywords.clone();
            let mut commit_metadata = false;

            ScrollArea::vertical()
                .id_salt("rawr_metadata_inspector_scroll")
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    // -- QUICK DEVELOP ----------------------------------------
                    egui::CollapsingHeader::new(
                        RichText::new(tr("QUICK DEVELOP"))
                            .size(10.5)
                            .strong()
                            .color(theme::TEXT_PRIMARY),
                    )
                    .id_salt("rawr_library_quick_develop")
                    .default_open(true)
                    .show_unindented(ui, |ui| {
                        render_quick_develop_section(
                            ui,
                            e,
                            presets,
                            selected_count,
                            state.batch_denoise_status.as_deref(),
                            &mut action,
                        );
                    });

                    ui.add_space(6.0);
                    ui.separator();
                    ui.add_space(6.0);

                    // -- METADATA & KEYWORDS ----------------------------------
                    ui.label(
                        RichText::new(tr("METADATA & KEYWORDS"))
                            .size(10.5)
                            .strong()
                            .color(theme::TEXT_MUTED),
                    );
                    ui.add_space(4.0);

                    // -- FILE & EXIF SUMMARY ----------------------------------
                    egui::Frame::new()
                        .fill(theme::BG_CANVAS)
                        .corner_radius(CornerRadius::same(6))
                        .inner_margin(Margin::same(8))
                        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.add(
                                egui::Label::new(
                                    RichText::new(&e.file_name)
                                        .strong()
                                        .size(12.5)
                                        .color(Color32::WHITE),
                                )
                                .truncate(),
                            )
                            .on_hover_text(&e.file_name);

                            ui.add_space(4.0);
                            meta_kv_row(ui, tr("Size"), &format_file_size(e.file_size));
                            if let Some(date) = e.capture_date.as_deref()
                                && !date.trim().is_empty()
                            {
                                meta_kv_row(ui, tr("Captured"), date);
                            }
                            if let Some(cam) = e.camera_model.as_deref()
                                && !cam.trim().is_empty()
                            {
                                meta_kv_row(ui, tr("Camera"), cam);
                            }
                            if let Some(lens) = e.lens.as_deref()
                                && !lens.trim().is_empty()
                            {
                                meta_kv_row(ui, tr("Lens"), lens);
                            }

                            let mut exposure_parts: Vec<String> = Vec::new();
                            if let Some(iso) = e.iso {
                                exposure_parts.push(format!("ISO {iso}"));
                            }
                            if let Some(ap) = e.aperture {
                                exposure_parts.push(format!("f/{ap:.1}"));
                            }
                            if let Some(shutter) = e.shutter.as_deref()
                                && !shutter.trim().is_empty()
                            {
                                exposure_parts.push(shutter.to_owned());
                            }
                            if let Some(focal) = e.focal_mm {
                                exposure_parts.push(format!("{focal:.0}mm"));
                            }
                            if !exposure_parts.is_empty() {
                                ui.add_space(3.0);
                                ui.label(
                                    RichText::new(exposure_parts.join("  |  "))
                                        .monospace()
                                        .size(10.5)
                                        .color(theme::ACCENT_INDIGO_HOVER),
                                );
                            }
                        });

                    ui.add_space(10.0);

                    // -- METADATA PRESET --------------------------------------
                    ui.label(
                        RichText::new(tr("METADATA PRESET"))
                            .size(10.5)
                            .strong()
                            .color(theme::TEXT_MUTED),
                    );
                    ui.add_space(4.0);

                    let has_meta_presets = !view_state.metadata_presets.is_empty();
                    if has_meta_presets
                        && view_state.selected_metadata_preset_idx
                            >= view_state.metadata_presets.len()
                    {
                        view_state.selected_metadata_preset_idx = 0;
                    }
                    let selected_preset_label = view_state
                        .metadata_presets
                        .get(view_state.selected_metadata_preset_idx)
                        .map(|p| p.name.as_str())
                        .unwrap_or(tr("No presets"));

                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        let combo_w = (ui.available_width() - 56.0).max(90.0);
                        egui::ComboBox::from_id_salt("rawr_metadata_preset_combo")
                            .width(combo_w)
                            .truncate()
                            .selected_text(selected_preset_label)
                            .show_ui(ui, |ui| {
                                for (idx, preset) in view_state.metadata_presets.iter().enumerate()
                                {
                                    ui.selectable_value(
                                        &mut view_state.selected_metadata_preset_idx,
                                        idx,
                                        &preset.name,
                                    );
                                }
                            });
                        if ui
                            .add_enabled(
                                has_meta_presets,
                                egui::Button::new(RichText::new(tr("Apply")).size(11.0)).small(),
                            )
                            .on_hover_text(tr(
                                "Apply selected IPTC/XMP metadata preset to the active selection",
                            ))
                            .clicked()
                        {
                            action.apply_metadata_preset = view_state
                                .metadata_presets
                                .get(view_state.selected_metadata_preset_idx)
                                .cloned();
                        }
                    });

                    if let Some(creator) = e.creator.as_deref().filter(|s| !s.trim().is_empty()) {
                        ui.add_space(3.0);
                        meta_kv_muted_row(ui, tr("Creator"), creator);
                    }
                    if let Some(copyright) = e.copyright.as_deref().filter(|s| !s.trim().is_empty())
                    {
                        ui.add_space(2.0);
                        meta_kv_muted_row(ui, tr("Copyright"), copyright);
                    }

                    ui.add_space(10.0);

                    // -- TITLE & CAPTION --------------------------------------
                    ui.label(
                        RichText::new(tr("DESCRIPTION"))
                            .size(10.5)
                            .strong()
                            .color(theme::TEXT_MUTED),
                    );
                    ui.add_space(4.0);

                    let title_dirty = clean_optional_text(&state.title_buf)
                        != clean_optional_text(e.title.as_deref().unwrap_or(""));
                    let caption_dirty = clean_optional_text(&state.caption_buf)
                        != clean_optional_text(e.caption.as_deref().unwrap_or(""));
                    let text_dirty = title_dirty || caption_dirty;

                    ui.label(
                        RichText::new(tr("Title"))
                            .size(11.0)
                            .color(theme::TEXT_MUTED),
                    );
                    let title_resp = ui.add(
                        egui::TextEdit::singleline(&mut state.title_buf)
                            .hint_text(tr("Add title..."))
                            .desired_width(ui.available_width()),
                    );
                    if title_resp.lost_focus()
                        && (ui.input(|i| i.key_pressed(egui::Key::Enter)) || title_dirty)
                    {
                        commit_metadata = true;
                    }

                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(tr("Caption"))
                            .size(11.0)
                            .color(theme::TEXT_MUTED),
                    );
                    let caption_resp = ui.add(
                        egui::TextEdit::multiline(&mut state.caption_buf)
                            .hint_text(tr("Add caption or notes..."))
                            .desired_rows(3)
                            .desired_width(ui.available_width()),
                    );
                    if caption_resp.lost_focus() && caption_dirty {
                        commit_metadata = true;
                    }

                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        if ui
                            .add_enabled(text_dirty, egui::Button::new(tr("Save Metadata")).small())
                            .clicked()
                        {
                            commit_metadata = true;
                        }
                    });

                    ui.add_space(10.0);
                    ui.separator();
                    ui.add_space(8.0);

                    // -- KEYWORDS ---------------------------------------------
                    ui.label(
                        RichText::new(tr("KEYWORDS"))
                            .size(10.5)
                            .strong()
                            .color(theme::TEXT_MUTED),
                    );
                    ui.add_space(4.0);

                    if keywords.is_empty() {
                        ui.label(
                            RichText::new(tr("No keywords yet"))
                                .size(11.0)
                                .italics()
                                .color(theme::TEXT_MUTED),
                        );
                    } else {
                        let mut remove_idx: Option<usize> = None;
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);
                            for (idx, kw) in keywords.iter().enumerate() {
                                let btn = egui::Button::new(
                                    RichText::new(format!("{kw} x"))
                                        .size(11.0)
                                        .color(theme::TEXT_PRIMARY),
                                )
                                .fill(theme::BG_SURFACE)
                                .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                                .corner_radius(CornerRadius::same(10));
                                if ui
                                    .add(btn)
                                    .on_hover_text(tr("Click to remove keyword"))
                                    .clicked()
                                {
                                    remove_idx = Some(idx);
                                }
                            }
                        });
                        if let Some(idx) = remove_idx {
                            keywords.remove(idx);
                            commit_metadata = true;
                        }
                    }

                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        let kw_w = (ui.available_width() - 32.0).max(80.0);
                        let kw_resp = ui.add(
                            egui::TextEdit::singleline(&mut state.new_keyword_buf)
                                .hint_text(tr("Add keyword..."))
                                .desired_width(kw_w),
                        );
                        let enter =
                            kw_resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                        let add_clicked = ui
                            .small_button("+")
                            .on_hover_text(tr("Add keyword (comma-separated supported)"))
                            .clicked();
                        if enter || add_clicked {
                            let added = append_keywords(&mut keywords, &state.new_keyword_buf);
                            state.new_keyword_buf.clear();
                            if added {
                                commit_metadata = true;
                            }
                            if enter {
                                kw_resp.request_focus();
                            }
                        }
                    });

                    // -- KEYWORD SETS (9-slot quick-tagger) -------------------
                    ui.add_space(10.0);
                    ui.label(
                        RichText::new(tr("KEYWORD SETS"))
                            .size(10.5)
                            .strong()
                            .color(theme::TEXT_MUTED),
                    );
                    ui.add_space(4.0);

                    let keyword_sets = builtin_keyword_sets();
                    if !keyword_sets.is_empty() {
                        if state.active_keyword_set_idx >= keyword_sets.len() {
                            state.active_keyword_set_idx = 0;
                        }
                        let active_set = &keyword_sets[state.active_keyword_set_idx];
                        egui::ComboBox::from_id_salt("rawr_keyword_set_combo")
                            .width(ui.available_width())
                            .truncate()
                            .selected_text(&active_set.name)
                            .show_ui(ui, |ui| {
                                for (idx, set) in keyword_sets.iter().enumerate() {
                                    ui.selectable_value(
                                        &mut state.active_keyword_set_idx,
                                        idx,
                                        &set.name,
                                    );
                                }
                            });

                        ui.add_space(5.0);
                        let active_set = &keyword_sets[state.active_keyword_set_idx];
                        let slot_gap = 4.0;
                        let slot_w = ((ui.available_width() - slot_gap * 2.0) / 3.0).max(56.0);
                        egui::Grid::new("rawr_keyword_set_slots_grid")
                            .num_columns(3)
                            .spacing([slot_gap, 4.0])
                            .show(ui, |ui| {
                                ui.spacing_mut().button_padding = Vec2::new(4.0, 2.0);
                                for (slot_idx, slot) in active_set.slots.iter().enumerate() {
                                    let short_label =
                                        slot.rsplit('>').next().map(str::trim).unwrap_or(slot);
                                    let already_tagged =
                                        keywords.iter().any(|k| k.eq_ignore_ascii_case(slot));
                                    let btn = egui::Button::new(
                                        RichText::new(short_label).size(9.5).color(
                                            if already_tagged {
                                                Color32::WHITE
                                            } else {
                                                theme::TEXT_PRIMARY
                                            },
                                        ),
                                    )
                                    .truncate()
                                    .fill(if already_tagged {
                                        theme::ACCENT_INDIGO.gamma_multiply(0.45)
                                    } else {
                                        theme::BG_SURFACE
                                    })
                                    .stroke(Stroke::new(
                                        1.0,
                                        if already_tagged {
                                            theme::ACCENT_INDIGO
                                        } else {
                                            theme::BORDER_HAIRLINE
                                        },
                                    ));
                                    if ui
                                        .add_sized([slot_w, 22.0], btn)
                                        .on_hover_text(tr_format!(
                                            "Quick-tag: {0} (slot {1})",
                                            slot,
                                            slot_idx + 1
                                        ))
                                        .clicked()
                                    {
                                        action.apply_keyword_slot = Some(slot.clone());
                                    }
                                    if (slot_idx + 1) % 3 == 0 {
                                        ui.end_row();
                                    }
                                }
                            });
                    }

                    ui.add_space(10.0);
                    ui.separator();
                    ui.add_space(8.0);

                    // -- ALBUMS MEMBERSHIP ------------------------------------
                    ui.label(
                        RichText::new(tr("ALBUMS"))
                            .size(10.5)
                            .strong()
                            .color(theme::TEXT_MUTED),
                    );
                    ui.add_space(4.0);

                    if albums.is_empty() {
                        ui.label(
                            RichText::new(tr("No albums created yet"))
                                .size(11.0)
                                .italics()
                                .color(theme::TEXT_MUTED),
                        );
                    } else {
                        for album in albums {
                            let mut is_member = photo_album_ids.contains(&album.id);
                            if ui.checkbox(&mut is_member, &album.name).changed() {
                                if is_member {
                                    action.add_to_album = Some((album.id, vec![e.path.clone()]));
                                } else {
                                    action.remove_from_album =
                                        Some((album.id, vec![e.path.clone()]));
                                }
                            }
                        }
                    }
                });

            if commit_metadata {
                action.update_metadata = Some((
                    e.path.clone(),
                    clean_optional_text(&state.title_buf),
                    clean_optional_text(&state.caption_buf),
                    keywords,
                ));
            }
        });

    action
}

fn meta_kv_row(ui: &mut egui::Ui, label: &str, value: &str) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(label).size(10.5).color(theme::TEXT_MUTED));
        ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
            ui.add(
                egui::Label::new(RichText::new(value).size(10.5).color(theme::TEXT_PRIMARY))
                    .truncate(),
            )
            .on_hover_text(value);
        });
    });
}

fn meta_kv_muted_row(ui: &mut egui::Ui, label: &str, value: &str) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(label).size(10.5).color(theme::TEXT_MUTED));
        ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
            ui.add(
                egui::Label::new(RichText::new(value).size(10.5).color(theme::TEXT_MUTED))
                    .truncate(),
            )
            .on_hover_text(value);
        });
    });
}

fn clean_optional_text(s: &str) -> Option<String> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_owned())
    }
}

pub(super) fn append_keywords(keywords: &mut Vec<String>, raw_input: &str) -> bool {
    let mut added = false;
    for part in raw_input.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let exists = keywords
            .iter()
            .any(|existing| existing.eq_ignore_ascii_case(trimmed));
        if !exists {
            keywords.push(trimmed.to_owned());
            added = true;
        }
    }
    added
}
