//! Studio DAM sidebar collection sections: Albums, Smart Collections, People,
//! Publish Services, and Hierarchical Keywords.

use super::sidebar::{scope_row, sidebar_header, sidebar_scope_row};
use super::{COLOR_REJECTED, LibraryAction, LibrarySidebarState, LibraryViewState};
use crate::i18n::tr;
use crate::theme;
use egui::RichText;
use rawr_catalog::{
    Album, CatalogScope, KeywordNode, PersonRecord, PublishServiceRecord, SmartCollection,
};

pub(super) fn render_albums_section(
    ui: &mut egui::Ui,
    sidebar_state: &mut LibrarySidebarState,
    active_scope: &CatalogScope,
    albums: &[Album],
    action: &mut LibraryAction,
) {
    if sidebar_header(ui, "rawr_sidebar_albums", tr("ALBUMS"), true, |ui| {
        let add = ui
            .small_button("+")
            .on_hover_text(tr("Create a new album"))
            .clicked();
        if add {
            sidebar_state.creating_album = !sidebar_state.creating_album;
            if sidebar_state.creating_album {
                sidebar_state.new_album_name.clear();
                sidebar_state.focus_new_album = true;
            }
        }
        add
    }) {
        if sidebar_state.creating_album {
            ui.horizontal(|ui| {
                let input_w = (ui.available_width() - 62.0).max(80.0);
                let resp = ui.add(
                    egui::TextEdit::singleline(&mut sidebar_state.new_album_name)
                        .hint_text(tr("Album name..."))
                        .desired_width(input_w),
                );
                if sidebar_state.focus_new_album {
                    resp.request_focus();
                    sidebar_state.focus_new_album = false;
                }
                let enter = resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                let esc = ui.input(|i| i.key_pressed(egui::Key::Escape));

                let add_clicked = ui.small_button(tr("Add")).clicked();
                let cancel_clicked = ui.small_button("x").clicked();

                if enter || add_clicked {
                    let trimmed = sidebar_state.new_album_name.trim().to_owned();
                    if !trimmed.is_empty() {
                        action.create_album = Some(trimmed);
                        sidebar_state.new_album_name.clear();
                        sidebar_state.creating_album = false;
                    }
                } else if esc || cancel_clicked {
                    sidebar_state.new_album_name.clear();
                    sidebar_state.creating_album = false;
                }
            });
            ui.add_space(3.0);
        }

        if albums.is_empty() && !sidebar_state.creating_album {
            ui.label(
                RichText::new(tr("No albums yet"))
                    .size(11.0)
                    .italics()
                    .color(theme::TEXT_MUTED),
            );
        } else {
            for album in albums {
                if sidebar_state.renaming_album_id == Some(album.id) {
                    ui.horizontal(|ui| {
                        let input_w = (ui.available_width() - 56.0).max(80.0);
                        let resp = ui.add(
                            egui::TextEdit::singleline(&mut sidebar_state.rename_album_buf)
                                .desired_width(input_w),
                        );
                        if sidebar_state.focus_rename_album {
                            resp.request_focus();
                            sidebar_state.focus_rename_album = false;
                        }
                        let enter =
                            resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                        let esc = ui.input(|i| i.key_pressed(egui::Key::Escape));
                        let ok_clicked = ui.small_button("OK").clicked();
                        let cancel_clicked = ui.small_button("x").clicked();

                        if enter || ok_clicked {
                            let trimmed = sidebar_state.rename_album_buf.trim().to_owned();
                            if !trimmed.is_empty() {
                                action.rename_album = Some((album.id, trimmed));
                            }
                            sidebar_state.renaming_album_id = None;
                            sidebar_state.rename_album_buf.clear();
                        } else if esc || cancel_clicked {
                            sidebar_state.renaming_album_id = None;
                            sidebar_state.rename_album_buf.clear();
                        }
                    });
                } else {
                    let is_active = *active_scope == CatalogScope::Album(album.id);
                    let resp = sidebar_scope_row(ui, &album.name, album.photo_count, is_active);
                    if resp.clicked() {
                        action.set_scope = Some(CatalogScope::Album(album.id));
                    }
                    resp.context_menu(|ui| {
                        if ui.button(tr("Rename Album")).clicked() {
                            sidebar_state.renaming_album_id = Some(album.id);
                            sidebar_state.rename_album_buf = album.name.clone();
                            sidebar_state.focus_rename_album = true;
                            ui.close();
                        }
                        if ui
                            .button(RichText::new(tr("Delete Album")).color(COLOR_REJECTED))
                            .clicked()
                        {
                            action.delete_album = Some(album.id);
                            ui.close();
                        }
                    });
                }
            }
        }
    }
}

pub(super) fn render_smart_collections_section(
    ui: &mut egui::Ui,
    active_scope: &CatalogScope,
    smart_collections: &[SmartCollection],
    action: &mut LibraryAction,
) {
    if sidebar_header(
        ui,
        "rawr_sidebar_smart",
        tr("SMART COLLECTIONS"),
        true,
        |ui| {
            action.open_new_smart_collection = ui
                .small_button("+")
                .on_hover_text(tr("Create a new rule-based Smart Album"))
                .clicked();
            action.open_new_smart_collection
        },
    ) {
        if smart_collections.is_empty() {
            ui.label(
                RichText::new(tr("No smart albums"))
                    .size(11.0)
                    .italics()
                    .color(theme::TEXT_MUTED),
            );
        } else {
            for sc in smart_collections {
                let is_active = *active_scope == CatalogScope::SmartCollection(sc.id);
                let resp = sidebar_scope_row(ui, &sc.name, sc.photo_count, is_active);
                if resp.clicked() {
                    action.set_scope = Some(CatalogScope::SmartCollection(sc.id));
                }
                resp.context_menu(|ui| {
                    if ui.button(tr("Edit Rules...")).clicked() {
                        action.open_edit_smart_collection = Some(sc.id);
                        ui.close();
                    }
                    if ui
                        .button(RichText::new(tr("Delete Smart Album")).color(COLOR_REJECTED))
                        .clicked()
                    {
                        action.delete_smart_collection = Some(sc.id);
                        ui.close();
                    }
                });
            }
        }
    }
}

pub(super) fn render_people_section(
    ui: &mut egui::Ui,
    active_scope: &CatalogScope,
    people: &[PersonRecord],
    action: &mut LibraryAction,
) {
    if sidebar_header(
        ui,
        "rawr_sidebar_people",
        &tr_format!("PEOPLE ({0})", people.len()),
        !people.is_empty(),
        |_| false,
    ) {
        if people.is_empty() {
            ui.label(
                RichText::new(tr("No tagged people yet"))
                    .size(11.0)
                    .italics()
                    .color(theme::TEXT_MUTED),
            );
        } else {
            for person in people {
                let is_active = *active_scope == CatalogScope::Person(person.id);
                if sidebar_scope_row(ui, &person.name, person.photo_count, is_active).clicked() {
                    action.set_scope = Some(CatalogScope::Person(person.id));
                }
            }
        }
    }
}

pub(super) fn render_publish_services_section(
    ui: &mut egui::Ui,
    view_state: &mut LibraryViewState,
    active_scope: &CatalogScope,
    selected_count: usize,
    action: &mut LibraryAction,
) {
    if sidebar_header(
        ui,
        "rawr_sidebar_publish_services",
        tr("PUBLISH SERVICES"),
        true,
        |ui| {
            if ui
                .small_button("+")
                .on_hover_text(tr("Create a new Hard Drive Publish Service"))
                .clicked()
            {
                view_state.show_new_publish_form = !view_state.show_new_publish_form;
                if view_state.show_new_publish_form {
                    view_state.new_publish_name.clear();
                }
            }
            view_state.show_new_publish_form
        },
    ) {
        if view_state.show_new_publish_form {
            ui.horizontal(|ui| {
                let input_w = (ui.available_width() - 78.0).max(72.0);
                let resp = ui.add(
                    egui::TextEdit::singleline(&mut view_state.new_publish_name)
                        .hint_text(tr("Hard Drive service name..."))
                        .desired_width(input_w),
                );
                let enter = resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                let esc = ui.input(|i| i.key_pressed(egui::Key::Escape));
                let create_clicked = ui.small_button(tr("Create")).clicked();
                let cancel_clicked = ui.small_button("x").clicked();

                if enter || create_clicked {
                    let trimmed = view_state.new_publish_name.trim().to_owned();
                    if !trimmed.is_empty() {
                        action.create_publish_service = Some(trimmed);
                        view_state.new_publish_name.clear();
                        view_state.show_new_publish_form = false;
                    }
                } else if esc || cancel_clicked {
                    view_state.new_publish_name.clear();
                    view_state.show_new_publish_form = false;
                }
            });
            ui.add_space(3.0);
        }

        if view_state.publish_services.is_empty() && !view_state.show_new_publish_form {
            ui.label(
                RichText::new(tr("No publish services"))
                    .size(11.0)
                    .italics()
                    .color(theme::TEXT_MUTED),
            );
        } else {
            let is_running = view_state.publish_running.is_some();
            for svc in &view_state.publish_services {
                let is_active = *active_scope == CatalogScope::PublishService(svc.id);
                let resp = sidebar_publish_service_row(ui, svc, is_active);
                if resp.clicked() {
                    action.set_scope = Some(CatalogScope::PublishService(svc.id));
                }
                resp.context_menu(|ui| {
                    if ui
                        .add_enabled(!is_running, egui::Button::new(tr("Publish Pending")))
                        .clicked()
                    {
                        action.run_publish_service = Some(svc.id);
                        ui.close();
                    }
                    if ui
                        .add_enabled(selected_count > 0, egui::Button::new(tr("Add Selected")))
                        .clicked()
                    {
                        action.add_to_publish_service = Some((svc.id, Vec::new()));
                        ui.close();
                    }
                    if ui
                        .button(RichText::new(tr("Delete Service")).color(COLOR_REJECTED))
                        .clicked()
                    {
                        action.delete_publish_service = Some(svc.id);
                        ui.close();
                    }
                });
            }
        }
    }
}

pub(super) fn render_keywords_section(
    ui: &mut egui::Ui,
    keyword_tree: &[KeywordNode],
    action: &mut LibraryAction,
) {
    if sidebar_header(
        ui,
        "rawr_sidebar_keyword_hierarchy",
        tr("KEYWORD HIERARCHY"),
        !keyword_tree.is_empty(),
        |_| false,
    ) {
        if keyword_tree.is_empty() {
            ui.label(
                RichText::new(tr("No keywords indexed"))
                    .size(11.0)
                    .italics()
                    .color(theme::TEXT_MUTED),
            );
        } else {
            render_keyword_tree_nodes(ui, keyword_tree, 0, action);
        }
    }
}

fn render_keyword_tree_nodes(
    ui: &mut egui::Ui,
    nodes: &[KeywordNode],
    depth: usize,
    action: &mut LibraryAction,
) {
    for node in nodes {
        if node.children.is_empty() {
            if sidebar_scope_row(ui, &node.name, node.count, false)
                .on_hover_text(tr_format!("Filter by keyword: {0}", node.full_path))
                .clicked()
            {
                action.filter_keyword_path = Some(node.full_path.clone());
            }
        } else {
            let id = ui.make_persistent_id(("rawr_kw_tree_node", &node.full_path));
            let state = egui::collapsing_header::CollapsingState::load_with_default_open(
                ui.ctx(),
                id,
                depth == 0,
            );
            let show_res = state.show_header(ui, |ui| {
                if sidebar_scope_row(ui, &node.name, node.count, false)
                    .on_hover_text(tr_format!("Filter by keyword branch: {0}", node.full_path))
                    .clicked()
                {
                    action.filter_keyword_path = Some(node.full_path.clone());
                }
            });
            show_res.body(|ui| {
                render_keyword_tree_nodes(ui, &node.children, depth + 1, action);
            });
        }
    }
}

fn sidebar_publish_service_row(
    ui: &mut egui::Ui,
    svc: &PublishServiceRecord,
    active: bool,
) -> egui::Response {
    let response = scope_row(
        ui,
        &svc.name,
        active,
        Some(svc.total_count),
        svc.pending_count,
        None,
    );
    response.on_hover_text(tr_format!(
        "{0}\nTarget: {1}\nPending: {2} / Total: {3}",
        svc.name,
        svc.target_dir.display(),
        svc.pending_count,
        svc.total_count
    ))
}
