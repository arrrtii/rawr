//! Studio DAM sidebar collection sections: Albums, Smart Collections, People,
//! Publish Services, and Hierarchical Keywords.

use super::sidebar::{sidebar_header, sidebar_scope_row};
use super::{
    COLOR_LOCK_AMBER, COLOR_REJECTED, LibraryAction, LibrarySidebarState, LibraryViewState,
};
use crate::i18n::tr;
use crate::theme;
use egui::{
    Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, Vec2,
};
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

        // Right-aligned total count pill
        let count_str = svc.total_count.to_string();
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

        let mut text_right = pill_rect.left() - 6.0;

        // Compact amber pending badge ("{pending}!") when pending_count > 0
        if svc.pending_count > 0 {
            let pending_str = format!("{}!", svc.pending_count);
            let pending_w = (pending_str.len() as f32 * 6.2 + 10.0).max(22.0);
            let pending_rect = Rect::from_min_max(
                Pos2::new(text_right - pending_w, rect.top() + 4.0),
                Pos2::new(text_right, rect.bottom() - 4.0),
            );
            painter.rect_filled(pending_rect, CornerRadius::same(2), COLOR_LOCK_AMBER);
            painter.text(
                pending_rect.center(),
                Align2::CENTER_CENTER,
                &pending_str,
                FontId::monospace(9.5),
                Color32::WHITE,
            );
            text_right = pending_rect.left() - 6.0;
        }

        // Truncated left service name
        let text_max_w = (text_right - rect.left() - 8.0).max(24.0);
        let text_color = if active {
            Color32::WHITE
        } else {
            theme::TEXT_PRIMARY
        };
        let mut job = egui::text::LayoutJob::simple_singleline(
            svc.name.clone(),
            FontId::proportional(11.8),
            text_color,
        );
        job.wrap = egui::text::TextWrapping::truncate_at_width(text_max_w);
        let galley = painter.layout_job(job);
        let text_y = rect.center().y - galley.size().y * 0.5;
        painter.galley(Pos2::new(rect.left() + 8.0, text_y), galley, text_color);
    }

    response.on_hover_text(tr_format!(
        "{0}\nTarget: {1}\nPending: {2} / Total: {3}",
        svc.name,
        svc.target_dir.display(),
        svc.pending_count,
        svc.total_count
    ))
}
