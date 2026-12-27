//! Studio DAM left sidebar: Catalog scopes, Studio Tools, Summary, and shared sidebar chrome.

use super::quick_develop::render_batch_ai_denoise_controls;
use super::sidebar_collections::{
    render_albums_section, render_keywords_section, render_people_section,
    render_publish_services_section, render_smart_collections_section,
};
use super::sidebar_folders::render_folders_section;
use super::{COLOR_PICKED, COLOR_REJECTED, LibraryAction, LibraryViewState};
use crate::i18n::tr;
use crate::theme;
use egui::{
    Align, Align2, Color32, CornerRadius, FontId, Margin, Pos2, Rect, RichText, ScrollArea, Sense,
    Stroke, StrokeKind, Vec2,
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
    let (bar, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 23.0), Sense::hover());
    ui.painter().rect_filled(bar, 0, theme::BG_SECTION_HEADER);
    ui.painter().hline(
        bar.x_range(),
        bar.bottom() - 0.5,
        Stroke::new(1.0, theme::BORDER_HAIRLINE),
    );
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
    let response = ui.interact(label, id, Sense::click());
    if response.clicked() {
        state.toggle(ui);
    }
    state.store(ui.ctx());
    let ink = if response.hovered() {
        Color32::WHITE
    } else {
        theme::TEXT_PRIMARY
    };
    let painter = ui.painter_at(label);
    crate::widgets::paint_disclosure_triangle(
        &painter,
        label.left_center() + Vec2::new(10.0, 0.0),
        8.0,
        state.is_open(),
        ink,
    );
    painter.text(
        label.left_center() + Vec2::new(21.0, 0.0),
        Align2::LEFT_CENTER,
        title,
        FontId::proportional(10.5),
        ink,
    );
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
        .frame(
            egui::Frame::new()
                .fill(theme::BG_PANEL)
                .inner_margin(Margin::same(10))
                .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE)),
        )
        .show(ui, |ui| {
            // Top primary actions: Import Photos & Open Folder
            let full_w = ui.available_width();
            if ui
                .add(
                    egui::Button::new(
                        RichText::new(tr("Import Photos..."))
                            .strong()
                            .size(12.5)
                            .color(Color32::WHITE),
                    )
                    .fill(theme::ACCENT_INDIGO)
                    .stroke(Stroke::new(1.0, theme::ACCENT_INDIGO_HOVER))
                    .min_size(Vec2::new(full_w, 28.0)),
                )
                .on_hover_text(tr(
                    "Copy or move photos from an SD card or folder into your library",
                ))
                .clicked()
            {
                action.open_import_dialog = true;
            }
            ui.add_space(4.0);
            if ui
                .add(
                    egui::Button::new(RichText::new(tr("Open Folder...")).size(12.0))
                        .min_size(Vec2::new(full_w, 25.0)),
                )
                .on_hover_text(tr(
                    "Browse a photo folder directly on disk without importing",
                ))
                .clicked()
            {
                action.open_folder_dialog = true;
            }

            ui.add_space(8.0);
            ui.separator();
            ui.add_space(6.0);

            // Scrollable navigation sections: Catalog, Folders, Albums, Smart Albums, People, Keywords
            let extra_denoise_h = if sidebar_state.batch_denoise_status.is_some() {
                68.0
            } else {
                32.0
            };
            let scroll_max_h = (ui.available_height() - (278.0 + extra_denoise_h)).max(120.0);
            ScrollArea::vertical()
                .id_salt("rawr_dam_sidebar_scroll")
                .max_height(scroll_max_h)
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    if sidebar_header(ui, "rawr_sidebar_catalog", tr("CATALOG"), true, |_| false) {
                        let all_active = matches!(active_scope, CatalogScope::AllPhotos);
                        if sidebar_scope_row(ui, tr("All Photos"), all_indexed_count, all_active)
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
                                ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                                    if ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new(tr("Clear"))
                                                    .size(10.0)
                                                    .color(theme::TEXT_MUTED),
                                            )
                                            .small(),
                                        )
                                        .on_hover_text(tr("Clear all photos from Quick Collection"))
                                        .clicked()
                                    {
                                        action.clear_quick_collection = true;
                                    }
                                });
                            });
                        }
                    }
                    ui.add_space(3.0);
                    render_folders_section(
                        ui,
                        sidebar_state,
                        active_scope,
                        active_folder,
                        subfolders,
                        include_subfolders,
                        &mut action,
                    );
                    ui.add_space(3.0);
                    render_albums_section(ui, sidebar_state, active_scope, albums, &mut action);
                    ui.add_space(3.0);
                    render_smart_collections_section(
                        ui,
                        active_scope,
                        smart_collections,
                        &mut action,
                    );
                    ui.add_space(3.0);
                    render_people_section(ui, active_scope, people, &mut action);
                    ui.add_space(3.0);
                    render_publish_services_section(
                        ui,
                        view_state,
                        active_scope,
                        selected_count,
                        &mut action,
                    );
                    ui.add_space(3.0);
                    render_keywords_section(ui, keyword_tree, &mut action);
                });

            render_studio_tools_and_summary(
                ui,
                sidebar_state.batch_denoise_status.as_deref(),
                total_count,
                picked_count,
                rejected_count,
                selected_count,
                &mut action,
            );
        });

    action
}

fn render_studio_tools_and_summary(
    ui: &mut egui::Ui,
    batch_denoise_status: Option<&str>,
    total_count: usize,
    picked_count: usize,
    rejected_count: usize,
    selected_count: usize,
    action: &mut LibraryAction,
) {
    // -- STUDIO TOOLS -------------------------------------------------
    ui.add_space(6.0);
    ui.separator();
    ui.add_space(4.0);

    ui.label(
        RichText::new(tr("STUDIO TOOLS"))
            .size(10.5)
            .strong()
            .color(theme::TEXT_MUTED),
    );
    ui.add_space(4.0);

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

    // -- SUMMARY & BATCH EXPORT ---------------------------------------
    ui.add_space(6.0);
    ui.separator();
    ui.add_space(4.0);

    ui.label(
        RichText::new(tr("SUMMARY"))
            .size(10.5)
            .strong()
            .color(theme::TEXT_MUTED),
    );
    ui.add_space(4.0);

    let unflagged = total_count.saturating_sub(picked_count + rejected_count);
    egui::Frame::new()
        .fill(theme::BG_CANVAS)
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::same(8))
        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
        .show(ui, |ui| {
            summary_row(ui, tr("Total Photos"), total_count, theme::TEXT_PRIMARY);
            summary_row(ui, tr("Picked"), picked_count, COLOR_PICKED);
            summary_row(ui, tr("Rejected"), rejected_count, COLOR_REJECTED);
            summary_row(ui, tr("Unflagged"), unflagged, theme::TEXT_MUTED);
        });

    ui.add_space(8.0);
    if selected_count > 1 {
        if ui
            .add(
                egui::Button::new(tr_format!("Export Selected ({0})...", selected_count))
                    .min_size(Vec2::new(ui.available_width(), 28.0)),
            )
            .clicked()
        {
            action.batch_export_selected = true;
        }
    } else if ui
        .add_enabled(
            total_count > 0,
            egui::Button::new(tr("Batch Export Filtered..."))
                .min_size(Vec2::new(ui.available_width(), 28.0)),
        )
        .clicked()
    {
        action.batch_export_filtered = true;
    }
}

pub(super) fn sidebar_scope_row(
    ui: &mut egui::Ui,
    label: &str,
    count: usize,
    active: bool,
) -> egui::Response {
    let desired = Vec2::new(ui.available_width(), 24.0);
    let (rect, response) = ui.allocate_exact_size(desired, Sense::click());

    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        let bg = if active {
            Color32::from_gray(68)
        } else if response.hovered() {
            theme::BG_SURFACE
        } else {
            Color32::TRANSPARENT
        };
        let stroke = if active {
            Stroke::new(1.0, theme::BORDER_SUBTLE)
        } else {
            Stroke::NONE
        };
        if bg != Color32::TRANSPARENT || stroke != Stroke::NONE {
            painter.rect(rect, CornerRadius::same(2), bg, stroke, StrokeKind::Inside);
        }

        // Right-aligned count pill
        let count_str = count.to_string();
        let pill_w = (count_str.len() as f32 * 6.5 + 12.0).max(24.0);
        let pill_rect = Rect::from_min_max(
            Pos2::new(rect.right() - pill_w - 5.0, rect.top() + 4.0),
            Pos2::new(rect.right() - 5.0, rect.bottom() - 4.0),
        );
        painter.rect_filled(
            pill_rect,
            CornerRadius::same(2),
            if active {
                theme::BG_SELECTED_ROW
            } else {
                theme::BG_CONTROL
            },
        );
        painter.text(
            pill_rect.center(),
            Align2::CENTER_CENTER,
            &count_str,
            FontId::monospace(10.0),
            if active {
                theme::TEXT_ON_SELECTED
            } else {
                theme::TEXT_MUTED
            },
        );

        // Truncated left label
        let text_max_w = (pill_rect.left() - rect.left() - 14.0).max(24.0);
        let text_color = if active {
            Color32::WHITE
        } else {
            theme::TEXT_PRIMARY
        };
        let mut job = egui::text::LayoutJob::simple_singleline(
            label.to_owned(),
            FontId::proportional(11.8),
            text_color,
        );
        job.wrap = egui::text::TextWrapping::truncate_at_width(text_max_w);
        let galley = painter.layout_job(job);
        let text_y = rect.center().y - galley.size().y * 0.5;
        painter.galley(Pos2::new(rect.left() + 8.0, text_y), galley, text_color);
    }

    response.on_hover_text(format!("{label} ({count})"))
}

fn summary_row(ui: &mut egui::Ui, label: &str, count: usize, value_color: Color32) {
    let row_size = Vec2::new(ui.available_width(), ui.spacing().interact_size.y);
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
