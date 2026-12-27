//! Top DAM Library filter, sort, EXIF facet, preview builder, and publish/gallery toolbar.

use super::{COLOR_LOCK_AMBER, LibraryAction, LibraryViewState, PainterMode, rating_button};
use crate::i18n::tr;
use crate::theme;
use egui::{Color32, CornerRadius, Margin, RichText, Sense, Stroke, Vec2};
use rawr_catalog::{CatalogFilter, ExifFacets, SortField};
use rawr_core::{ColorLabel, PickFlag};

pub(super) fn filmstrip_preset(filter: &CatalogFilter) -> &'static str {
    if !filter.search_text.is_empty()
        || filter.camera_model.is_some()
        || filter.lens.is_some()
        || filter.keyword.is_some()
        || filter.capture_date.is_some()
        || filter.color_label.is_some()
    {
        return "Custom Filter";
    }
    match (filter.flag, filter.min_rating, filter.edited_only) {
        (None, 0, false) => "All",
        (Some(PickFlag::Picked), 0, false) => "Picked",
        (None, 1, false) => "Rated",
        (None, 0, true) => "Edited",
        _ => "Custom Filter",
    }
}

pub(super) fn reset_catalog_filters(filter: &mut CatalogFilter) {
    filter.min_rating = 0;
    filter.flag = None;
    filter.color_label = None;
    filter.edited_only = false;
    filter.search_text.clear();
    filter.camera_model = None;
    filter.lens = None;
    filter.keyword = None;
    filter.capture_date = None;
}

/// Rich DAM Library filter bar with text search, flag pills, star rating, color
/// labels, EXIF/Keyword facets, stack collapse toggle, filter lock, painter toggle,
/// background preview builder, sort controls, metadata inspector toggle, and export trigger.
#[allow(clippy::too_many_arguments)]
pub fn render_dam_filter_bar(
    ui: &mut egui::Ui,
    filter: &mut CatalogFilter,
    facets: &ExifFacets,
    view_state: &mut LibraryViewState,
    shown_count: usize,
    selected_count: usize,
    show_metadata_panel: bool,
) -> LibraryAction {
    let mut action = LibraryAction::default();

    egui::Panel::top("rawr_library_filter_bar")
        .min_size(64.0)
        .frame(
            egui::Frame::new()
                .fill(theme::BG_PANEL)
                .inner_margin(Margin::symmetric(12, 6))
                .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE)),
        )
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 5.0;

            // Row 1: Search, Curation Filters, Reset, Sort, Info, Count & Export
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 5.0;
                ui.spacing_mut().button_padding.x = 5.0;

                // Search box
                let search_w = if ui.available_width() < 1120.0 {
                    136.0
                } else {
                    185.0
                };
                let search_resp = ui.add(
                    egui::TextEdit::singleline(&mut filter.search_text)
                        .hint_text(tr("Search name, camera, keyword..."))
                        .desired_width(search_w),
                );
                if search_resp.changed() {
                    action.filter_changed = true;
                }
                if !filter.search_text.is_empty() && ui.small_button("x").clicked() {
                    filter.search_text.clear();
                    action.filter_changed = true;
                }

                ui.separator();

                // Pick/Reject flag pills
                let flag_choices = [
                    (None, tr("All")),
                    (Some(PickFlag::Picked), tr("Picked")),
                    (Some(PickFlag::Unflagged), tr("Unflagged")),
                    (Some(PickFlag::Rejected), tr("Rejected")),
                ];
                for (flag_opt, label) in flag_choices {
                    let selected = filter.flag == flag_opt;
                    let text = if selected {
                        RichText::new(label).size(11.5).strong().color(theme::TEXT_ON_SELECTED)
                    } else {
                        RichText::new(label).size(11.5).color(theme::TEXT_MUTED)
                    };
                    if ui.selectable_label(selected, text).clicked() && !selected {
                        filter.flag = flag_opt;
                        action.filter_changed = true;
                    }
                }

                ui.separator();

                // Minimum 5-star rating filter
                ui.add(
                    egui::Label::new(RichText::new(tr("Rating")).size(11.0).color(theme::TEXT_MUTED))
                        .extend(),
                );
                for star in 1u8..=5 {
                    let active = filter.min_rating >= star;
                    if rating_button(ui, active)
                        .on_hover_text(tr_format!("Filter >= {0} stars (click active to clear)", star))
                        .clicked()
                    {
                        filter.min_rating = if filter.min_rating == star { 0 } else { star };
                        action.filter_changed = true;
                    }
                }

                ui.separator();

                // Color label filter swatches
                for label in ColorLabel::ALL {
                    let selected = filter.color_label == Some(label)
                        || (label == ColorLabel::None && filter.color_label.is_none());
                    let (swatch_rect, resp) =
                        ui.allocate_exact_size(Vec2::splat(16.0), Sense::click());
                    let center = swatch_rect.center();
                    if label == ColorLabel::None {
                        ui.painter().circle_stroke(
                            center,
                            5.5,
                            Stroke::new(
                                if selected { 2.0 } else { 1.0 },
                                if selected {
                                    Color32::WHITE
                                } else {
                                    theme::TEXT_MUTED
                                },
                            ),
                        );
                    } else {
                        let [r, g, b] = label.rgb();
                        ui.painter()
                            .circle_filled(center, 5.5, Color32::from_rgb(r, g, b));
                        if selected {
                            ui.painter().circle_stroke(
                                center,
                                7.5,
                                Stroke::new(1.5, Color32::WHITE),
                            );
                        }
                    }
                    let tip = label.to_xmp_str().map(tr).unwrap_or(tr("All Colors"));
                    if resp.on_hover_text(tip).clicked() {
                        let next = if label == ColorLabel::None || filter.color_label == Some(label)
                        {
                            None
                        } else {
                            Some(label)
                        };
                        if filter.color_label != next {
                            filter.color_label = next;
                            action.filter_changed = true;
                        }
                    }
                }

                ui.separator();

                // Edited-only toggle
                if ui
                    .selectable_label(filter.edited_only, RichText::new(tr("Edited")).size(11.5))
                    .clicked()
                {
                    filter.edited_only = !filter.edited_only;
                    action.filter_changed = true;
                }

                // Reset all active filters (including EXIF/keyword)
                if filmstrip_preset(filter) != "All" && ui.small_button(tr("Reset")).clicked() {
                    reset_catalog_filters(filter);
                    action.filter_changed = true;
                }

                ui.separator();

                // Sort field & Asc/Desc toggle
                egui::ComboBox::from_id_salt("rawr_dam_library_sort")
                    .width(108.0)
                    .selected_text(tr(filter.sort_by.label()))
                    .show_ui(ui, |ui| {
                        for field in SortField::ALL {
                            if ui
                                .selectable_value(&mut filter.sort_by, field, tr(field.label()))
                                .changed()
                            {
                                action.filter_changed = true;
                            }
                        }
                    });

                let dir_label = if filter.sort_desc { tr("Desc") } else { tr("Asc") };
                if ui
                    .small_button(dir_label)
                    .on_hover_text(tr("Toggle sort order (ascending / descending)"))
                    .clicked()
                {
                    filter.sort_desc = !filter.sort_desc;
                    action.filter_changed = true;
                }

                ui.separator();

                // Info inspector toggle, shown count, and Export action
                if ui
                    .selectable_label(
                        show_metadata_panel,
                        RichText::new(tr("Info"))
                            .size(11.5)
                            .color(if show_metadata_panel {
                                theme::TEXT_ON_SELECTED
                            } else {
                                theme::TEXT_MUTED
                            }),
                    )
                    .on_hover_text(tr("Toggle Metadata & Keywords inspector panel"))
                    .clicked()
                {
                    action.toggle_metadata_panel = true;
                }

                let count_text = if selected_count > 1 {
                    tr_format!("{0} shown ({1} sel)", shown_count, selected_count)
                } else {
                    tr_format!("{0} shown", shown_count)
                };
                ui.add(
                    egui::Label::new(
                        RichText::new(count_text)
                            .monospace()
                            .size(11.0)
                            .color(theme::TEXT_MUTED),
                    )
                    .extend(),
                );

                let export_enabled = if selected_count > 1 {
                    true
                } else {
                    shown_count > 0
                };
                let export_tip = if selected_count > 1 {
                    tr("Batch export selected photos")
                } else {
                    tr("Batch export currently filtered photos")
                };
                if ui
                    .add_enabled(export_enabled, egui::Button::new(tr("Export...")).small())
                    .on_hover_text(export_tip)
                    .clicked()
                {
                    if selected_count > 1 {
                        action.batch_export_selected = true;
                    } else {
                        action.batch_export_filtered = true;
                    }
                }
            });

            // Row 2: EXIF & Keyword Facets + Stack collapse control
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                ui.label(
                    RichText::new("EXIF")
                        .size(10.5)
                        .strong()
                        .color(theme::TEXT_MUTED),
                );

                if exif_facet_combo(
                    ui,
                    "rawr_facet_camera",
                    tr("All Cameras"),
                    &mut filter.camera_model,
                    &facets.cameras,
                    128.0,
                ) {
                    action.filter_changed = true;
                }
                if exif_facet_combo(
                    ui,
                    "rawr_facet_lens",
                    tr("All Lenses"),
                    &mut filter.lens,
                    &facets.lenses,
                    128.0,
                ) {
                    action.filter_changed = true;
                }
                if exif_facet_combo(
                    ui,
                    "rawr_facet_keyword",
                    tr("All Keywords"),
                    &mut filter.keyword,
                    &facets.keywords,
                    112.0,
                ) {
                    action.filter_changed = true;
                }
                if exif_facet_combo(
                    ui,
                    "rawr_facet_date",
                    tr("All Dates"),
                    &mut filter.capture_date,
                    &facets.dates,
                    102.0,
                ) {
                    action.filter_changed = true;
                }

                ui.separator();

                let stacks_label = if filter.collapse_stacks {
                    tr("Stacks: Collapsed")
                } else {
                    tr("Stacks: Expanded")
                };
                if ui
                    .selectable_label(
                        !filter.collapse_stacks,
                        RichText::new(stacks_label).size(11.0),
                    )
                    .on_hover_text(tr("Collapse or expand all photo stacks in the grid"))
                    .clicked()
                {
                    filter.collapse_stacks = !filter.collapse_stacks;
                    action.filter_changed = true;
                }

                ui.separator();

                // Filter Lock toggle
                let lock_label = if view_state.filter_locked {
                    tr("Locked")
                } else {
                    tr("Lock")
                };
                let lock_btn = egui::Button::new(
                    RichText::new(lock_label)
                        .size(11.0)
                        .strong()
                        .color(if view_state.filter_locked {
                            Color32::WHITE
                        } else {
                            theme::TEXT_MUTED
                        }),
                )
                .small()
                .fill(if view_state.filter_locked {
                    COLOR_LOCK_AMBER
                } else {
                    theme::BG_SURFACE
                })
                .stroke(Stroke::new(
                    1.0,
                    if view_state.filter_locked {
                        COLOR_LOCK_AMBER
                    } else {
                        theme::BORDER_HAIRLINE
                    },
                ));
                if ui
                    .add(lock_btn)
                    .on_hover_text(tr("Lock filter settings across folder and collection switches"))
                    .clicked()
                {
                    view_state.filter_locked = !view_state.filter_locked;
                }

                // Painter tool toggle
                let painter_active = view_state.painter_mode != PainterMode::Off;
                let painter_btn = egui::Button::new(
                    RichText::new(tr("Painter"))
                        .size(11.0)
                        .strong()
                        .color(if painter_active {
                            Color32::WHITE
                        } else {
                            theme::TEXT_PRIMARY
                        }),
                )
                .small()
                .fill(if painter_active {
                    theme::ACCENT_INDIGO
                } else {
                    theme::BG_SURFACE
                })
                .stroke(Stroke::new(
                    1.0,
                    if painter_active {
                        theme::ACCENT_INDIGO_HOVER
                    } else {
                        theme::BORDER_HAIRLINE
                    },
                ));
                if ui
                    .add(painter_btn)
                    .on_hover_text(
                        tr("Toggle spray-can Painter tool to click-paint ratings, flags, labels, keywords, or presets"),
                    )
                    .clicked()
                {
                    view_state.painter_mode = if painter_active {
                        PainterMode::Off
                    } else {
                        PainterMode::Rating
                    };
                }

                ui.separator();

                // Background 1:1 / Standard Preview Builder
                if let Some((done, total)) = view_state.preview_build_status {
                    egui::Frame::new()
                        .fill(theme::ACCENT_INDIGO.gamma_multiply(0.22))
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(Margin::symmetric(7, 2))
                        .stroke(Stroke::new(1.0, theme::ACCENT_INDIGO.gamma_multiply(0.7)))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(tr_format!("Previews {0}/{1}", done, total))
                                    .monospace()
                                    .size(10.5)
                                    .color(Color32::WHITE),
                            );
                        });
                    if ui
                        .small_button(tr("Cancel"))
                        .on_hover_text(tr("Cancel background preview generation"))
                        .clicked()
                    {
                        action.cancel_build_previews = true;
                    }
                } else if ui
                    .add(
                        egui::Button::new(
                            RichText::new(tr("Build Previews"))
                                .size(11.0)
                                .color(theme::TEXT_PRIMARY),
                        )
                        .small()
                        .fill(theme::BG_SURFACE)
                        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE)),
                    )
                    .on_hover_text(
                        tr("Pre-generate high-res standard previews for visible photos in background"),
                    )
                    .clicked()
                {
                    action.build_previews_requested = true;
                }

                // Active Publish Service action button
                if let Some(svc_id) = view_state.active_publish_service_id {
                    ui.separator();
                    if let Some((done, total)) = view_state.publish_running {
                        ui.add_enabled(
                            false,
                            egui::Button::new(
                                RichText::new(tr_format!("Publishing {0}/{1}", done, total))
                                    .monospace()
                                    .size(10.5)
                                    .color(Color32::WHITE),
                            )
                            .small()
                            .fill(theme::ACCENT_INDIGO.gamma_multiply(0.45))
                            .stroke(Stroke::new(1.0, theme::ACCENT_INDIGO.gamma_multiply(0.7))),
                        );
                    } else {
                        let pending = view_state.active_publish_pending_count;
                        let pub_label = if pending > 0 {
                            tr_format!("Publish ({0})", pending)
                        } else {
                            tr("Publish All").to_owned()
                        };
                        let pub_btn = egui::Button::new(
                            RichText::new(pub_label)
                                .size(11.0)
                                .strong()
                                .color(Color32::WHITE),
                        )
                        .small()
                        .fill(theme::ACCENT_INDIGO)
                        .stroke(Stroke::new(1.0, theme::ACCENT_INDIGO_HOVER));
                        if ui
                            .add(pub_btn)
                            .on_hover_text(
                                tr("Export new and modified photos to this Publish Service folder"),
                            )
                            .clicked()
                        {
                            action.run_publish_service = Some(svc_id);
                        }
                    }
                }

                // Static HTML Web Gallery export entry
                ui.separator();
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new(tr("Web Gallery..."))
                                .size(11.0)
                                .color(theme::TEXT_PRIMARY),
                        )
                        .small()
                        .fill(theme::BG_SURFACE)
                        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE)),
                    )
                    .on_hover_text(tr("Export visible/selected photos as a static HTML Web Gallery"))
                    .clicked()
                {
                    action.open_web_gallery_dialog = true;
                }
            });
        });

    action
}

fn exif_facet_combo(
    ui: &mut egui::Ui,
    id_salt: &str,
    all_label: &str,
    current: &mut Option<String>,
    options: &[String],
    width: f32,
) -> bool {
    let mut changed = false;
    let selected_text = current.as_deref().unwrap_or(all_label);
    egui::ComboBox::from_id_salt(id_salt)
        .width(width)
        .truncate()
        .selected_text(selected_text)
        .show_ui(ui, |ui| {
            if ui.selectable_label(current.is_none(), all_label).clicked() && current.is_some() {
                *current = None;
                changed = true;
            }
            for opt in options {
                let is_selected = current.as_deref() == Some(opt.as_str());
                if ui.selectable_label(is_selected, opt).clicked() && !is_selected {
                    *current = Some(opt.clone());
                    changed = true;
                }
            }
        });
    changed
}
