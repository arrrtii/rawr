//! Studio DAM left sidebar: Catalog scopes, Studio Tools, Summary, and shared sidebar chrome.

use super::chrome::{primary_button, rail_frame, section_card};
use super::quick_develop::render_batch_ai_denoise_controls;
use super::sidebar_collections::{
    render_albums_section, render_keywords_section, render_people_section,
    render_publish_services_section, render_smart_collections_section,
};
use super::sidebar_folders::render_folders_section;
use super::{COLOR_LOCK_AMBER, COLOR_PICKED, COLOR_REJECTED, LibraryAction, LibraryViewState};
use crate::develop_panel::cards;
use crate::i18n::tr;
use crate::theme;
use egui::{
    Align, Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, ScrollArea, Sense, Vec2,
};
use rawr_catalog::{Album, CatalogScope, KeywordNode, PersonRecord, SmartCollection};
use std::path::{Path, PathBuf};

/// Persistent UI state for inline text inputs inside the DAM Library sidebar
/// (creating/renaming albums and subfolders).
#[derive(Debug, Default, Clone)]
pub struct LibrarySidebarState {
    pub creating_album: bool,
    pub new_album_name: String,
    pub focus_new_album: bool,
    pub renaming_album_id: Option<i64>,
    pub rename_album_buf: String,
    pub focus_rename_album: bool,
    pub adding_subfolder: bool,
    pub new_subfolder_name: String,
    pub focus_new_subfolder: bool,
    pub renaming_subfolder: Option<(PathBuf, String)>,
    pub focus_rename_subfolder: bool,
    pub batch_denoise_status: Option<String>,
}

pub(super) fn sidebar_header(
    ui: &mut egui::Ui,
    id: &str,
    title: &str,
    default_open: bool,
    tools: impl FnOnce(&mut egui::Ui) -> bool,
) -> bool {
    let id = ui.make_persistent_id(id);
    let mut state = egui::collapsing_header::CollapsingState::load_with_default_open(
        ui.ctx(),
        id,
        default_open,
    );
    let (_, bar) = ui.allocate_space(Vec2::new(ui.available_width(), 22.0));
    let mut buttons = ui.new_child(
        egui::UiBuilder::new()
            .id_salt(id)
            .max_rect(bar.shrink2(Vec2::new(4.0, 1.0)))
            .layout(egui::Layout::right_to_left(Align::Center)),
    );
    buttons.spacing_mut().item_spacing.x = 4.0;
    buttons.spacing_mut().button_padding = Vec2::new(4.0, 1.0);
    if tools(&mut buttons) {
        state.set_open(true);
    }
    let mut label = bar;
    label.max.x = buttons.min_rect().left() - 3.0;
    if cards::disclosure(ui, id, label, title, state.is_open(), 11.5) {
        state.toggle(ui);
    }
    state.store(ui.ctx());
    if state.is_open() {
        cards::divider(ui, bar);
    }
    state.is_open()
}

/// Extended Studio DAM left sidebar adding disk subfolder creation/rename/sync,
/// People tagging scope, hierarchical Keyword tree filtering, and one-click
/// Studio Tools above the culling Summary.
#[allow(clippy::too_many_arguments)]
pub fn render_studio_sidebar(
    ui: &mut egui::Ui,
    sidebar_state: &mut LibrarySidebarState,
    view_state: &mut LibraryViewState,
    active_scope: &CatalogScope,
    active_folder: Option<&Path>,
    subfolders: &[PathBuf],
    include_subfolders: bool,
    all_indexed_count: usize,
    albums: &[Album],
    smart_collections: &[SmartCollection],
    people: &[PersonRecord],
    keyword_tree: &[KeywordNode],
    total_count: usize,
    picked_count: usize,
    rejected_count: usize,
    selected_count: usize,
) -> LibraryAction {
    let mut action = LibraryAction::default();

    egui::Panel::left("rawr_folder_sidebar")
        .default_size(248.0)
        .size_range(200.0..=360.0)
        .resizable(true)
        .show_separator_line(false)
        .frame(rail_frame())
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 6.0;
            // Top primary actions: Import Photos & Open Folder
            let full_w = ui.available_width();
            if ui
                .add_sized(
                    [full_w, 28.0],
                    primary_button(ui, tr("Import Photos..."), 12.0),
                )
                .on_hover_text(tr(
                    "Copy or move photos from an SD card or folder into your library",
                ))
                .clicked()
            {
                action.open_import_dialog = true;
            }
            if ui
                .add_sized(
                    [full_w, 25.0],
                    egui::Button::new(RichText::new(tr("Open Folder...")).size(12.0)),
                )
                .on_hover_text(tr(
                    "Browse a photo folder directly on disk without importing",
                ))
                .clicked()
            {
                action.open_folder_dialog = true;
            }

            // Keep the tools and export actions reachable even with many collections.
            egui::Panel::bottom("rawr_library_tools")
                .show_separator_line(false)
                .frame(egui::Frame::new())
                .default_size(270.0)
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 6.0;
                    ui.add_space(6.0);
                    section_card(ui, |ui| {
                        render_studio_tools(
                            ui,
                            sidebar_state.batch_denoise_status.as_deref(),
                            selected_count,
                            &mut action,
                        )
                    });
                    section_card(ui, |ui| {
                        render_summary(
                            ui,
                            total_count,
                            picked_count,
                            rejected_count,
                            selected_count,
                            &mut action,
                        )
                    });
                });

            ScrollArea::vertical()
                .id_salt("rawr_dam_sidebar_scroll")
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 6.0;
                    section_card(ui, |ui| {
                        if sidebar_header(ui, "rawr_sidebar_catalog", tr("CATALOG"), true, |_| {
                            false
                        }) {
                            let all_active = matches!(active_scope, CatalogScope::AllPhotos);
                            if sidebar_scope_row(
                                ui,
                                tr("All Photos"),
                                all_indexed_count,
                                all_active,
                            )
                            .clicked()
                            {
                                action.set_scope = Some(CatalogScope::AllPhotos);
                            }

                            ui.add_space(2.0);
                            let qc_active = matches!(active_scope, CatalogScope::QuickCollection);
                            let qc_resp = sidebar_scope_row(
                                ui,
                                tr("Quick Collection (B)"),
                                view_state.quick_collection_count,
                                qc_active,
                            );
                            if qc_resp.clicked() {
                                action.set_scope = Some(CatalogScope::QuickCollection);
                            }
                            qc_resp.context_menu(|ui| {
                                if ui
                                    .add_enabled(
                                        view_state.quick_collection_count > 0,
                                        egui::Button::new(tr("Clear Quick Collection")),
                                    )
                                    .clicked()
                                {
                                    action.clear_quick_collection = true;
                                    ui.close();
                                }
                            });
                            if view_state.quick_collection_count > 0 {
                                ui.horizontal(|ui| {
                                    ui.with_layout(
                                        egui::Layout::right_to_left(Align::Center),
                                        |ui| {
                                            if ui
                                                .add(
                                                    egui::Button::new(
                                                        RichText::new(tr("Clear"))
                                                            .size(10.0)
                                                            .color(theme::TEXT_MUTED),
                                                    )
                                                    .small(),
                                                )
                                                .on_hover_text(tr(
                                                    "Clear all photos from Quick Collection",
                                                ))
                                                .clicked()
                                            {
                                                action.clear_quick_collection = true;
                                            }
                                        },
                                    );
                                });
                            }
                        }
                    });
                    section_card(ui, |ui| {
                        render_folders_section(
                            ui,
                            sidebar_state,
                            active_scope,
                            active_folder,
                            subfolders,
                            include_subfolders,
                            &mut action,
                        )
                    });
                    section_card(ui, |ui| {
                        render_albums_section(ui, sidebar_state, active_scope, albums, &mut action)
                    });
                    section_card(ui, |ui| {
                        render_smart_collections_section(
                            ui,
                            active_scope,
                            smart_collections,
                            &mut action,
                        )
                    });
                    section_card(ui, |ui| {
                        render_people_section(ui, active_scope, people, &mut action)
                    });
                    section_card(ui, |ui| {
                        render_publish_services_section(
                            ui,
                            view_state,
                            active_scope,
                            selected_count,
                            &mut action,
                        )
                    });
                    section_card(ui, |ui| {
                        render_keywords_section(ui, keyword_tree, &mut action)
                    });
                });
        });

    action
}

fn render_studio_tools(
    ui: &mut egui::Ui,
    batch_denoise_status: Option<&str>,
    selected_count: usize,
    action: &mut LibraryAction,
) {
    if !sidebar_header(ui, "rawr_sidebar_tools", tr("STUDIO TOOLS"), true, |_| {
        false
    }) {
        return;
    }
    let tools_gap = 4.0;
    let tool_w = ((ui.available_width() - tools_gap) * 0.5).max(74.0);
    let tool_size = Vec2::new(tool_w, 22.0);
    egui::Grid::new("rawr_studio_tools_grid")
        .num_columns(2)
        .max_col_width(tool_w)
        .spacing([tools_gap, 4.0])
        .show(ui, |ui| {
            if ui
                .add_sized(
                    tool_size,
                    egui::Button::new(RichText::new(tr("Auto-Stack...")).size(10.5)).truncate(),
                )
                .on_hover_text(tr("Automatically group burst shots by capture time gap"))
                .clicked()
            {
                action.open_auto_stack_dialog = true;
            }
            if ui
                .add_sized(
                    tool_size,
                    egui::Button::new(RichText::new(tr("Focus Cull")).size(10.5)).truncate(),
                )
                .on_hover_text(tr(
                    "Analyze sharpness and possible eye blinks across photos",
                ))
                .clicked()
            {
                action.run_ai_focus_cull = true;
            }
            ui.end_row();

            if ui
                .add_sized(
                    tool_size,
                    egui::Button::new(RichText::new(tr("Duplicates")).size(10.5)).truncate(),
                )
                .on_hover_text(tr("Find near-duplicate and burst-similar photos"))
                .clicked()
            {
                action.run_duplicate_finder = true;
            }
            if ui
                .add_sized(
                    tool_size,
                    egui::Button::new(RichText::new(tr("Smart Previews")).size(10.5)).truncate(),
                )
                .on_hover_text(tr(
                    "Build offline 2560px Smart Previews for selected or visible photos",
                ))
                .clicked()
            {
                action.build_smart_previews = Some(Vec::new());
            }
            ui.end_row();

            if ui
                .add_sized(
                    tool_size,
                    egui::Button::new(RichText::new(tr("Tether...")).size(10.5)).truncate(),
                )
                .on_hover_text(tr("Configure live tethered capture session"))
                .clicked()
            {
                action.open_tether_setup = true;
            }
            if ui
                .add_sized(
                    tool_size,
                    egui::Button::new(RichText::new(tr("2nd Monitor")).size(10.5)).truncate(),
                )
                .on_hover_text(tr("Toggle secondary full-screen preview monitor window"))
                .clicked()
            {
                action.toggle_secondary_window = true;
            }
            ui.end_row();
        });

    ui.add_space(4.0);
    render_batch_ai_denoise_controls(ui, selected_count, batch_denoise_status, action);
}

fn render_summary(
    ui: &mut egui::Ui,
    total_count: usize,
    picked_count: usize,
    rejected_count: usize,
    selected_count: usize,
    action: &mut LibraryAction,
) {
    if sidebar_header(ui, "rawr_sidebar_summary", tr("SUMMARY"), true, |_| false) {
        let unflagged = total_count.saturating_sub(picked_count + rejected_count);
        summary_row(ui, tr("Total Photos"), total_count, theme::TEXT_PRIMARY);
        summary_row(ui, tr("Picked"), picked_count, COLOR_PICKED);
        summary_row(ui, tr("Rejected"), rejected_count, COLOR_REJECTED);
        summary_row(ui, tr("Unflagged"), unflagged, theme::TEXT_MUTED);
        ui.add_space(3.0);
    }
    let label = if selected_count > 1 {
        tr_format!("Export Selected ({0})...", selected_count)
    } else {
        tr("Batch Export Filtered...").to_owned()
    };
    let export = ui.add_enabled_ui(selected_count > 1 || total_count > 0, |ui| {
        ui.add_sized([ui.available_width(), 26.0], egui::Button::new(label))
    });
    if export.inner.clicked() {
        if selected_count > 1 {
            action.batch_export_selected = true;
        } else {
            action.batch_export_filtered = true;
        }
    }
}

pub(super) fn sidebar_scope_row(
    ui: &mut egui::Ui,
    label: &str,
    count: usize,
    active: bool,
) -> egui::Response {
    scope_row(ui, label, active, Some(count), 0, None).on_hover_text(format!("{label} ({count})"))
}

/// All catalog scopes share one selection treatment. Reserve the right edge for
/// counts before laying out long folder, collection or publish service names.
pub(super) fn scope_row(
    ui: &mut egui::Ui,
    label: &str,
    active: bool,
    count: Option<usize>,
    pending: usize,
    detail: Option<&str>,
) -> egui::Response {
    let height = if detail.is_some() { 38.0 } else { 24.0 };
    let (rect, response) =
        ui.allocate_exact_size(Vec2::new(ui.available_width(), height), Sense::click());
    if !ui.is_rect_visible(rect) {
        return response;
    }

    let painter = ui.painter();
    if active {
        painter.rect_filled(rect, CornerRadius::same(4), theme::ACCENT_COPPER_SOFT);
        let accent = Rect::from_min_size(
            rect.left_top() + Vec2::new(0.0, 3.0),
            Vec2::new(2.5, rect.height() - 6.0),
        );
        painter.rect_filled(accent, 1, theme::ACCENT_COPPER);
    } else if response.hovered() {
        painter.rect_filled(rect, CornerRadius::same(4), theme::BG_CARD_ELEVATED);
    }

    let ink = if active {
        theme::ACCENT_COPPER_TEXT
    } else {
        theme::TEXT_PRIMARY
    };
    let mut text = rect.shrink2(Vec2::new(8.0, 0.0));
    if let Some(count) = count {
        let mut badge = |value: String, bg, color| {
            let width = (value.len() as f32 * 6.5 + 10.0).max(22.0);
            let pill = Rect::from_center_size(
                Pos2::new(text.right() - width * 0.5, text.center().y),
                Vec2::new(width, 16.0),
            );
            painter.rect_filled(pill, 8, bg);
            painter.text(
                pill.center(),
                Align2::CENTER_CENTER,
                value,
                FontId::monospace(10.0),
                color,
            );
            text.max.x = pill.left() - 5.0;
        };
        badge(
            count.to_string(),
            theme::BG_DEEP,
            if active { ink } else { theme::TEXT_MUTED },
        );
        if pending > 0 {
            badge(
                format!("{pending}!"),
                COLOR_LOCK_AMBER,
                theme::TEXT_ON_COPPER,
            );
        }
    }
    if let Some(detail) = detail {
        let bottom = text.with_min_y(text.center().y - 1.0);
        text.max.y = text.center().y + 1.0;
        crate::widgets::paint_label(
            painter,
            bottom,
            Align2::LEFT_CENTER,
            detail,
            10.0,
            theme::TEXT_MUTED,
        );
    }
    if text.width() > 0.0 {
        crate::widgets::paint_label(painter, text, Align2::LEFT_CENTER, label, 11.8, ink);
    }
    response.on_hover_cursor(egui::CursorIcon::PointingHand)
}

fn summary_row(ui: &mut egui::Ui, label: &str, count: usize, value_color: Color32) {
    let row_size = Vec2::new(ui.available_width(), 16.0);
    ui.allocate_ui_with_layout(row_size, egui::Layout::right_to_left(Align::Center), |ui| {
        ui.label(
            RichText::new(count.to_string())
                .monospace()
                .strong()
                .size(11.5)
                .color(value_color),
        );
        ui.with_layout(egui::Layout::left_to_right(Align::Center), |ui| {
            ui.add(
                egui::Label::new(RichText::new(label).size(11.5).color(theme::TEXT_MUTED))
                    .truncate(),
            );
        });
    });
}
