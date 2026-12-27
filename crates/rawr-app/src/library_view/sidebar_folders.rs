//! Studio DAM sidebar Folders section: active folder card, recursive toggle, and subfolder CRUD.

use super::sidebar::sidebar_header;
use super::{LibraryAction, LibrarySidebarState};
use crate::i18n::tr;
use crate::theme;
use egui::{Color32, CornerRadius, Margin, RichText, ScrollArea, Sense, Stroke};
use rawr_catalog::CatalogScope;
use std::path::{Path, PathBuf};

pub(super) fn render_folders_section(
    ui: &mut egui::Ui,
    sidebar_state: &mut LibrarySidebarState,
    active_scope: &CatalogScope,
    active_folder: Option<&Path>,
    subfolders: &[PathBuf],
    include_subfolders: bool,
    action: &mut LibraryAction,
) {
    if sidebar_header(ui, "rawr_sidebar_folders", tr("FOLDERS"), true, |ui| {
        if active_folder.is_none() {
            return false;
        }
        let add = ui
            .small_button("+")
            .on_hover_text(tr("Create a new subfolder inside the active folder"))
            .clicked();
        if add {
            sidebar_state.adding_subfolder = !sidebar_state.adding_subfolder;
            if sidebar_state.adding_subfolder {
                sidebar_state.new_subfolder_name.clear();
                sidebar_state.focus_new_subfolder = true;
            }
        }
        if ui
            .small_button(tr("Sync"))
            .on_hover_text(tr(
                "Re-scan active folder on disk to index new or removed files",
            ))
            .clicked()
        {
            action.sync_active_folder = true;
        }
        add
    }) {
        if let Some(folder) = active_folder {
            if sidebar_state.adding_subfolder {
                ui.horizontal(|ui| {
                    let input_w = (ui.available_width() - 62.0).max(80.0);
                    let resp = ui.add(
                        egui::TextEdit::singleline(&mut sidebar_state.new_subfolder_name)
                            .hint_text(tr("Subfolder name..."))
                            .desired_width(input_w),
                    );
                    if sidebar_state.focus_new_subfolder {
                        resp.request_focus();
                        sidebar_state.focus_new_subfolder = false;
                    }
                    let enter = resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                    let esc = ui.input(|i| i.key_pressed(egui::Key::Escape));

                    let add_clicked = ui.small_button(tr("Add")).clicked();
                    let cancel_clicked = ui.small_button("x").clicked();

                    if enter || add_clicked {
                        let trimmed = sidebar_state.new_subfolder_name.trim().to_owned();
                        if !trimmed.is_empty() {
                            action.create_subfolder = Some(trimmed);
                            sidebar_state.new_subfolder_name.clear();
                            sidebar_state.adding_subfolder = false;
                        }
                    } else if esc || cancel_clicked {
                        sidebar_state.new_subfolder_name.clear();
                        sidebar_state.adding_subfolder = false;
                    }
                });
                ui.add_space(4.0);
            }

            let folder_active = matches!(
                active_scope,
                CatalogScope::Folder(p) | CatalogScope::FolderRecursive(p) if p == folder
            );
            let folder_name = folder
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| folder.display().to_string());

            let card_stroke = Stroke::new(1.0, theme::BORDER_HAIRLINE);
            let card_fill = if folder_active {
                Color32::from_gray(68)
            } else {
                theme::BG_CANVAS
            };
            let card_resp = egui::Frame::new()
                .fill(card_fill)
                .corner_radius(2)
                .inner_margin(Margin::symmetric(8, 6))
                .stroke(card_stroke)
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(
                        RichText::new(&folder_name)
                            .strong()
                            .size(12.0)
                            .color(Color32::WHITE),
                    );
                    ui.label(
                        RichText::new(truncate_path(folder, 30))
                            .size(10.0)
                            .monospace()
                            .color(theme::TEXT_MUTED),
                    );
                })
                .response
                .interact(Sense::click())
                .on_hover_text(folder.display().to_string());

            if card_resp.clicked() && !folder_active {
                let scope = if include_subfolders {
                    CatalogScope::FolderRecursive(folder.to_path_buf())
                } else {
                    CatalogScope::Folder(folder.to_path_buf())
                };
                action.set_scope = Some(scope);
            }

            ui.add_space(4.0);
            let mut inc = include_subfolders;
            if ui
                .checkbox(&mut inc, RichText::new(tr("Include Subfolders")).size(11.5))
                .on_hover_text(tr(
                    "Show photos from nested subfolders recursively in the grid",
                ))
                .changed()
            {
                action.toggle_include_subfolders = Some(inc);
            }

            if let Some(parent) = folder.parent()
                && ui
                    .selectable_label(false, RichText::new(tr("..  (Parent Folder)")).size(11.5))
                    .on_hover_text(parent.display().to_string())
                    .clicked()
            {
                action.navigate_folder = Some(parent.to_path_buf());
            }

            if !subfolders.is_empty() {
                ui.add_space(2.0);
                ui.label(
                    RichText::new(tr_format!("Subfolders ({0})", subfolders.len()))
                        .size(10.0)
                        .color(theme::TEXT_MUTED),
                );
                let render_subs = |ui: &mut egui::Ui,
                                   sidebar_state: &mut LibrarySidebarState,
                                   action: &mut LibraryAction| {
                    for sub in subfolders {
                        let name = sub
                            .file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_else(|| sub.display().to_string());

                        let is_renaming = sidebar_state
                            .renaming_subfolder
                            .as_ref()
                            .is_some_and(|(p, _)| p == sub);
                        if is_renaming {
                            let mut clear_rename = false;
                            if let Some((_, ref mut buf)) = sidebar_state.renaming_subfolder {
                                ui.horizontal(|ui| {
                                    let input_w = (ui.available_width() - 56.0).max(80.0);
                                    let resp = ui.add(
                                        egui::TextEdit::singleline(buf).desired_width(input_w),
                                    );
                                    if sidebar_state.focus_rename_subfolder {
                                        resp.request_focus();
                                        sidebar_state.focus_rename_subfolder = false;
                                    }
                                    let enter = resp.lost_focus()
                                        && ui.input(|i| i.key_pressed(egui::Key::Enter));
                                    let esc = ui.input(|i| i.key_pressed(egui::Key::Escape));
                                    let ok_clicked = ui.small_button("OK").clicked();
                                    let cancel_clicked = ui.small_button("x").clicked();

                                    if enter || ok_clicked {
                                        let trimmed = buf.trim().to_owned();
                                        if !trimmed.is_empty() {
                                            action.rename_subfolder = Some((sub.clone(), trimmed));
                                        }
                                        clear_rename = true;
                                    } else if esc || cancel_clicked {
                                        clear_rename = true;
                                    }
                                });
                            }
                            if clear_rename {
                                sidebar_state.renaming_subfolder = None;
                            }
                        } else {
                            let sub_active = matches!(
                                active_scope,
                                CatalogScope::Folder(p) | CatalogScope::FolderRecursive(p) if p == sub
                            );
                            let sub_resp = ui
                                .selectable_label(
                                    sub_active,
                                    RichText::new(format!(">  {name}")).size(11.5).color(
                                        if sub_active {
                                            theme::TEXT_ON_SELECTED
                                        } else {
                                            theme::TEXT_PRIMARY
                                        },
                                    ),
                                )
                                .on_hover_text(sub.display().to_string());
                            if sub_resp.clicked() {
                                action.navigate_folder = Some(sub.clone());
                            }
                            sub_resp.context_menu(|ui| {
                                if ui.button(tr("Rename Subfolder")).clicked() {
                                    sidebar_state.renaming_subfolder =
                                        Some((sub.clone(), name.clone()));
                                    sidebar_state.focus_rename_subfolder = true;
                                    ui.close();
                                }
                            });
                        }
                    }
                };
                if subfolders.len() > 6 {
                    ScrollArea::vertical()
                        .id_salt("rawr_dam_subfolder_list")
                        .max_height(132.0)
                        .auto_shrink([false, true])
                        .show(ui, |ui| render_subs(ui, sidebar_state, action));
                } else {
                    render_subs(ui, sidebar_state, action);
                }
            }
        } else {
            egui::Frame::new()
                .fill(theme::BG_CANVAS)
                .corner_radius(CornerRadius::same(6))
                .inner_margin(Margin::same(8))
                .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(
                        RichText::new(tr("No folder open"))
                            .strong()
                            .size(11.5)
                            .color(theme::TEXT_PRIMARY),
                    );
                    ui.label(
                        RichText::new(tr("Open a folder or import photos to begin."))
                            .size(10.5)
                            .color(theme::TEXT_MUTED),
                    );
                });
        }
    }
}

fn truncate_path(path: &Path, max_chars: usize) -> String {
    let s = path.display().to_string();
    let count = s.chars().count();
    if count <= max_chars || max_chars < 6 {
        return s;
    }
    let tail: String = s.chars().skip(count - (max_chars - 3)).collect();
    format!("...{tail}")
}
