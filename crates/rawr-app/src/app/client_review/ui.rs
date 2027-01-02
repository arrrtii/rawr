//! Modal UI shell, Export Gallery tab, and Collections & Delivery tab for Client Review.
//!
//! Strict View -> Action separation: no filesystem I/O, thread spawning, or catalog writes
//! occur inside egui widget closures.

use super::store::{CollectionSelectionKind, CorruptSessionNotice, ReviewSession};
use super::ui_review::render_review_tab;
use super::worker::ExportProgress;
use crate::i18n::tr;
use crate::theme;
use egui::{
    Align, Color32, Context, CornerRadius, Id, Margin, RichText, Sense, Stroke, TextureHandle, Ui,
    vec2,
};
use rawr_catalog::Album;
use rawr_export::{WebGalleryOptions, WebGalleryTheme};
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum UiTab {
    #[default]
    Export,
    Review,
    Deliver,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum ExportSource {
    #[default]
    Selected,
    CurrentScope,
    SessionRevisions,
    SessionAll,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum ReviewFilter {
    #[default]
    All,
    Approved,
    Favorites,
    RevisionRequested,
    Annotated,
    UnresolvedNotes,
}

/// UI-local form state owned by `ClientReview`.
pub(super) struct UiDraft {
    pub tab: UiTab,
    pub export_source: ExportSource,
    pub gallery_options: WebGalleryOptions,
    pub client_name: String,
    pub instructions: String,
    pub output_dir: Option<PathBuf>,
    pub open_in_browser: bool,
    pub revision_parent_session_id: Option<String>,
    pub revision_round: u32,
    pub review_filter: ReviewFilter,
    pub selected_photo_id: Option<String>,
    pub selected_annotation_id: Option<String>,
    pub show_annotation_overlays: bool,
    pub photographer_note_draft: String,
    pub collection_kind: CollectionSelectionKind,
    pub collection_name: String,
    pub collection_name_edited: bool,
    pub collection_target_album_id: Option<i64>,
    pub open_collection_in_library: bool,
    pub sync_approved_as_picked: bool,
    pub sync_favorites_as_five_star: bool,
    pub confirm_delete_session_id: Option<String>,
}

impl Default for UiDraft {
    fn default() -> Self {
        Self {
            tab: UiTab::Export,
            export_source: ExportSource::Selected,
            gallery_options: WebGalleryOptions {
                title: "Client Review Gallery".to_owned(),
                ..WebGalleryOptions::default()
            },
            client_name: String::new(),
            instructions: "Mark favorites, click or drag on a photo to leave region notes, set Approved or Revision Requested, then click Download Feedback.".to_owned(),
            output_dir: None,
            open_in_browser: true,
            revision_parent_session_id: None,
            revision_round: 1,
            review_filter: ReviewFilter::All,
            selected_photo_id: None,
            selected_annotation_id: None,
            show_annotation_overlays: true,
            photographer_note_draft: String::new(),
            collection_kind: CollectionSelectionKind::ApprovedOnly,
            collection_name: String::new(),
            collection_name_edited: false,
            collection_target_album_id: None,
            open_collection_in_library: true,
            sync_approved_as_picked: true,
            sync_favorites_as_five_star: false,
            confirm_delete_session_id: None,
        }
    }
}

pub(super) struct UiView<'a> {
    pub sessions: &'a [ReviewSession],
    pub selected_session_id: Option<&'a str>,
    pub active_session: Option<&'a ReviewSession>,
    pub albums: &'a [Album],
    pub selected_photo_count: usize,
    pub scope_photo_count: usize,
    pub revision_revisions_count: usize,
    pub revision_all_count: usize,
    pub export_progress: Option<&'a ExportProgress>,
    pub importing_feedback: bool,
    pub preview_texture: Option<&'a TextureHandle>,
    pub preview_loading: bool,
    pub preview_error: Option<&'a str>,
    pub warnings: &'a [CorruptSessionNotice],
    pub error: Option<&'a str>,
    pub status: Option<&'a str>,
}

pub(super) enum UiAction {
    None,
    Close,
    SelectSession(String),
    StartNewGallery,
    ChooseOutputDir,
    StartExport,
    CancelExport,
    PickImportFeedback,
    CancelImport,
    SelectReviewPhoto(String),
    ToggleAnnotationResolved {
        photo_id: String,
        annotation_id: String,
    },
    SavePhotographerNote {
        photo_id: String,
        note: String,
    },
    OpenPhotoInDevelop(PathBuf),
    OpenSessionGalleryInBrowser(String),
    PrepareNextRound {
        session_id: String,
        revisions_only: bool,
    },
    CreateOrUpdateCollection,
    CollectionSelectionChanged,
    OpenExistingAlbumInLibrary(i64),
    SyncClientMarksToCatalog,
    DeleteSession(String),
    QuarantineCorrupt(PathBuf),
    DismissError,
    DismissStatus,
}

pub(super) fn show_modal(ctx: &Context, draft: &mut UiDraft, view: &UiView<'_>) -> UiAction {
    let mut action = UiAction::None;
    let modal = egui::Modal::new(Id::unique("client-review-approval")).show(ctx, |ui| {
        let avail = ctx.content_rect().size() - vec2(48.0, 64.0);
        let width = avail.x.clamp(580.0, 1080.0);
        let body_h = (avail.y - 116.0).clamp(300.0, 620.0);
        ui.set_width(width);

        render_header(ui, view, &mut action);
        ui.separator();
        render_banners(ui, view, &mut action);

        ui.horizontal_top(|ui| {
            let sidebar_w = (width * 0.24).clamp(180.0, 240.0);
            ui.vertical(|ui| {
                ui.set_width(sidebar_w);
                render_sessions_sidebar(ui, body_h, view, &mut action);
            });
            ui.separator();
            ui.vertical(|ui| {
                ui.set_width((width - sidebar_w - 24.0).max(340.0));
                render_workspace(ui, body_h, draft, view, &mut action);
            });
        });
    });

    if modal.should_close() && view.export_progress.is_none() && !view.importing_feedback {
        UiAction::Close
    } else {
        action
    }
}

fn render_header(ui: &mut Ui, view: &UiView<'_>, action: &mut UiAction) {
    ui.horizontal_wrapped(|ui| {
        ui.heading(tr("Client Review & Approval"));
        ui.weak(tr("Offline Proofing · Verified Feedback"));
        ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
            let busy = view.export_progress.is_some() || view.importing_feedback;
            if ui
                .add_enabled(!busy, egui::Button::new(tr("Close")))
                .clicked()
            {
                *action = UiAction::Close;
            }
            if !view.sessions.is_empty() && !busy && ui.button(tr("Import Feedback...")).clicked() {
                *action = UiAction::PickImportFeedback;
            }
            ui.weak(tr_format!("{0} session(s)", view.sessions.len()));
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
                        "{0} review session file(s) could not be loaded and were preserved untouched.",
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

fn render_sessions_sidebar(ui: &mut Ui, body_h: f32, view: &UiView<'_>, action: &mut UiAction) {
    ui.horizontal(|ui| {
        ui.strong(tr("Review Sessions"));
        ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
            if ui.small_button(tr("+ New")).clicked() {
                *action = UiAction::StartNewGallery;
            }
        });
    });
    ui.add_space(4.0);

    egui::ScrollArea::vertical()
        .id_salt("client_review_sessions_list")
        .max_height((body_h - 32.0).max(160.0))
        .show(ui, |ui| {
            if view.sessions.is_empty() {
                ui.weak(tr(
                    "No exported review galleries yet. Export photos to start a client proofing session.",
                ));
                return;
            }
            for session in view.sessions {
                let selected = view.selected_session_id == Some(session.session_id.as_str());
                let counts = session.summary_counts();
                let frame = egui::Frame::new()
                    .inner_margin(6.0)
                    .corner_radius(4.0)
                    .fill(if selected {
                        ui.visuals().selection.bg_fill
                    } else {
                        theme::BG_SURFACE
                    });
                let resp = frame
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.label(RichText::new(&session.gallery_title).strong().size(12.5));
                        let subtitle = if session.client_name.is_empty() {
                            tr_format!("Round {0} · {1} photos", session.round, counts.total)
                        } else {
                            tr_format!(
                                "{0} · R{1} · {2} photos",
                                session.client_name,
                                session.round,
                                counts.total
                            )
                        };
                        ui.small(subtitle);
                        if session.feedback.is_some() {
                            ui.small(
                                RichText::new(tr_format!(
                                    "{0} approved · {1} rev · {2} fav",
                                    counts.approved,
                                    counts.revision_requested,
                                    counts.favorites
                                ))
                                .color(Color32::from_rgb(134, 239, 172)),
                            );
                        } else {
                            ui.small(
                                RichText::new(tr("Awaiting feedback")).color(theme::TEXT_MUTED),
                            );
                        }
                    })
                    .response
                    .interact(Sense::click());
                if resp.clicked() && !selected {
                    *action = UiAction::SelectSession(session.session_id.clone());
                }
                ui.add_space(4.0);
            }
        });
}

fn render_workspace(
    ui: &mut Ui,
    body_h: f32,
    draft: &mut UiDraft,
    view: &UiView<'_>,
    action: &mut UiAction,
) {
    ui.horizontal(|ui| {
        ui.selectable_value(&mut draft.tab, UiTab::Export, tr("Export Review Gallery"));
        ui.selectable_value(&mut draft.tab, UiTab::Review, tr("Review Feedback"));
        ui.add_enabled_ui(view.active_session.is_some(), |ui| {
            ui.selectable_value(&mut draft.tab, UiTab::Deliver, tr("Collections & Delivery"));
        });
    });
    ui.separator();

    match draft.tab {
        UiTab::Export => {
            egui::ScrollArea::vertical()
                .id_salt("client_review_export_scroll")
                .max_height((body_h - 38.0).max(180.0))
                .show(ui, |ui| render_export_tab(ui, draft, view, action));
        }
        UiTab::Review => render_review_tab(ui, body_h, draft, view, action),
        UiTab::Deliver => {
            egui::ScrollArea::vertical()
                .id_salt("client_review_deliver_scroll")
                .max_height((body_h - 38.0).max(180.0))
                .show(ui, |ui| render_deliver_tab(ui, draft, view, action));
        }
    }
}

fn render_export_tab(ui: &mut Ui, draft: &mut UiDraft, view: &UiView<'_>, action: &mut UiAction) {
    if let Some(progress) = view.export_progress {
        let frac = if progress.total > 0 {
            (progress.done as f32 / progress.total as f32).clamp(0.0, 1.0)
        } else {
            0.0
        };
        ui.strong(tr("Exporting Offline Client Review Gallery..."));
        ui.add_space(6.0);
        ui.add(egui::ProgressBar::new(frac).text(&progress.message));
        ui.add_space(8.0);
        if ui.button(tr("Cancel Export")).clicked() {
            *action = UiAction::CancelExport;
        }
        return;
    }

    if let Some(parent_id) = &draft.revision_parent_session_id {
        egui::Frame::new()
            .fill(theme::BG_SURFACE)
            .corner_radius(4.0)
            .inner_margin(6.0)
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.strong(tr_format!(
                        "Revision round {0} from {1}. The previous review stays available.",
                        draft.revision_round,
                        parent_id
                    ));
                    if ui.small_button(tr("Switch to New Gallery")).clicked() {
                        *action = UiAction::StartNewGallery;
                    }
                });
            });
        ui.add_space(6.0);
    }

    ui.strong(tr("Photos to Include"));
    ui.horizontal_wrapped(|ui| {
        if draft.revision_parent_session_id.is_some() {
            ui.radio_value(
                &mut draft.export_source,
                ExportSource::SessionRevisions,
                tr_format!(
                    "Revision-requested photos ({0})",
                    view.revision_revisions_count
                ),
            );
            ui.radio_value(
                &mut draft.export_source,
                ExportSource::SessionAll,
                tr_format!("All photos in session ({0})", view.revision_all_count),
            );
        }
        ui.radio_value(
            &mut draft.export_source,
            ExportSource::Selected,
            tr_format!("Selected photos ({0})", view.selected_photo_count),
        );
        ui.radio_value(
            &mut draft.export_source,
            ExportSource::CurrentScope,
            tr_format!("Current Library view ({0})", view.scope_photo_count),
        );
    });

    let target_count = match draft.export_source {
        ExportSource::Selected => view.selected_photo_count,
        ExportSource::CurrentScope => view.scope_photo_count,
        ExportSource::SessionRevisions => view.revision_revisions_count,
        ExportSource::SessionAll => view.revision_all_count,
    };
    if target_count == 0 {
        ui.weak(tr(
            "Select photos or open a Library folder to export a new review gallery. You can still review existing sessions or import feedback in the Review Feedback tab.",
        ));
    }

    ui.add_space(8.0);
    ui.strong(tr("Gallery Details & Proofing Options"));
    egui::Grid::new("client_review_export_grid")
        .num_columns(2)
        .spacing([12.0, 6.0])
        .min_col_width(140.0)
        .show(ui, |ui| {
            ui.label(tr("Gallery Title"));
            ui.add(
                egui::TextEdit::singleline(&mut draft.gallery_options.title)
                    .hint_text(tr("Client Review Gallery"))
                    .desired_width(340.0)
                    .char_limit(120),
            );
            ui.end_row();

            ui.label(tr("Client Name"));
            ui.add(
                egui::TextEdit::singleline(&mut draft.client_name)
                    .hint_text(tr("Optional client name"))
                    .desired_width(340.0)
                    .char_limit(120),
            );
            ui.end_row();

            ui.label(tr("Subtitle"));
            ui.add(
                egui::TextEdit::singleline(&mut draft.gallery_options.subtitle)
                    .hint_text(tr("Optional subtitle"))
                    .desired_width(340.0)
                    .char_limit(160),
            );
            ui.end_row();

            ui.label(tr("Photographer"));
            ui.add(
                egui::TextEdit::singleline(&mut draft.gallery_options.photographer)
                    .hint_text(tr("Optional photographer credit"))
                    .desired_width(340.0)
                    .char_limit(120),
            );
            ui.end_row();

            ui.label(tr("Client Instructions"));
            ui.add(
                egui::TextEdit::multiline(&mut draft.instructions)
                    .desired_rows(2)
                    .desired_width(340.0)
                    .char_limit(400),
            );
            ui.end_row();

            ui.label(tr("Theme"));
            egui::ComboBox::from_id_salt("client_review_theme_combo")
                .width(240.0)
                .selected_text(tr(draft.gallery_options.theme.label()))
                .show_ui(ui, |ui| {
                    for theme_opt in WebGalleryTheme::ALL {
                        ui.selectable_value(
                            &mut draft.gallery_options.theme,
                            theme_opt,
                            tr(theme_opt.label()),
                        );
                    }
                });
            ui.end_row();

            ui.label(tr("Grid Columns"));
            draft.gallery_options.columns = draft.gallery_options.columns.clamp(2, 6);
            ui.add(egui::Slider::new(&mut draft.gallery_options.columns, 2..=6));
            ui.end_row();

            ui.label(tr("Full Long Edge"));
            draft.gallery_options.full_max_edge =
                draft.gallery_options.full_max_edge.clamp(640, 4096);
            ui.add(
                egui::Slider::new(&mut draft.gallery_options.full_max_edge, 640..=4096)
                    .suffix(" px"),
            );
            ui.end_row();

            ui.label(tr("Thumb Size"));
            draft.gallery_options.thumb_max_edge =
                draft.gallery_options.thumb_max_edge.clamp(200, 1200);
            ui.add(
                egui::Slider::new(&mut draft.gallery_options.thumb_max_edge, 200..=1200)
                    .suffix(" px"),
            );
            ui.end_row();

            ui.label(tr("JPEG Quality"));
            draft.gallery_options.jpeg_quality = draft.gallery_options.jpeg_quality.clamp(50, 100);
            ui.add(
                egui::Slider::new(&mut draft.gallery_options.jpeg_quality, 50..=100).suffix("%"),
            );
            ui.end_row();
        });

    ui.add_space(6.0);
    ui.horizontal_wrapped(|ui| {
        ui.checkbox(&mut draft.gallery_options.show_exif, tr("Show EXIF"));
        ui.checkbox(
            &mut draft.gallery_options.show_captions,
            tr("Show Captions"),
        );
        ui.checkbox(
            &mut draft.gallery_options.allow_download,
            tr("Allow Photo Download"),
        );
        ui.checkbox(&mut draft.open_in_browser, tr("Open in Browser"));
    });

    ui.add_space(8.0);
    ui.strong(tr("Output Folder"));
    ui.horizontal(|ui| {
        let dir_text = draft
            .output_dir
            .as_ref()
            .filter(|p| !p.as_os_str().is_empty())
            .map_or_else(
                || tr("Not selected").to_owned(),
                |p| p.display().to_string(),
            );
        egui::Frame::new()
            .fill(theme::BG_CANVAS)
            .corner_radius(CornerRadius::same(4))
            .inner_margin(Margin::symmetric(8, 4))
            .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
            .show(ui, |ui| {
                ui.set_width((ui.available_width() - 135.0).max(180.0));
                ui.add(
                    egui::Label::new(
                        RichText::new(&dir_text)
                            .monospace()
                            .size(11.0)
                            .color(theme::TEXT_PRIMARY),
                    )
                    .truncate(),
                )
                .on_hover_text(&dir_text);
            });
        if ui.button(tr("Choose Folder...")).clicked() {
            *action = UiAction::ChooseOutputDir;
        }
    });

    ui.add_space(10.0);
    let can_export = target_count > 0
        && draft
            .output_dir
            .as_ref()
            .is_some_and(|p| !p.as_os_str().is_empty());
    let btn = egui::Button::new(
        RichText::new(tr_format!(
            "Export Offline Client Review Gallery ({0} photo(s))",
            target_count
        ))
        .strong()
        .color(theme::TEXT_ON_COPPER),
    )
    .fill(theme::ACCENT_COPPER);
    if ui.add_enabled(can_export, btn).clicked() {
        *action = UiAction::StartExport;
    }
}

fn render_deliver_tab(ui: &mut Ui, draft: &mut UiDraft, view: &UiView<'_>, action: &mut UiAction) {
    let Some(session) = view.active_session else {
        ui.weak(tr("Select a review session on the left."));
        return;
    };

    ui.strong(tr("Create RAWr Collection from Verified Client Feedback"));
    ui.add_space(4.0);
    if session.feedback.is_none() {
        ui.weak(tr(
            "Import a client feedback JSON file first to build an Approved collection.",
        ));
    } else {
        let mut kind_changed = false;
        ui.horizontal_wrapped(|ui| {
            for kind in CollectionSelectionKind::ALL {
                let count = session.verified_matching_bindings(kind).len();
                let label = tr_format!("{0} ({1})", tr(kind.label()), count);
                kind_changed |= ui
                    .selectable_value(&mut draft.collection_kind, kind, label)
                    .changed();
            }
        });
        if kind_changed {
            *action = UiAction::CollectionSelectionChanged;
        }

        let matched = session.verified_matching_bindings(draft.collection_kind);
        ui.add_space(4.0);
        ui.small(tr_format!(
            "{0} verified photo(s) match the selected criteria.",
            matched.len()
        ));

        ui.add_space(6.0);
        egui::Grid::new("client_review_collection_grid")
            .num_columns(2)
            .spacing([10.0, 6.0])
            .show(ui, |ui| {
                ui.label(tr("Destination"));
                let selected_label = match draft.collection_target_album_id {
                    None => tr("Create new collection").to_owned(),
                    Some(id) => view
                        .albums
                        .iter()
                        .find(|a| a.id == id)
                        .map(|a| tr_format!("Add to album: {0}", a.name))
                        .unwrap_or_else(|| tr("Create new collection").to_owned()),
                };
                egui::ComboBox::from_id_salt("client_review_album_target")
                    .width(260.0)
                    .selected_text(selected_label)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(
                            &mut draft.collection_target_album_id,
                            None,
                            tr("Create new collection"),
                        );
                        for album in view.albums {
                            ui.selectable_value(
                                &mut draft.collection_target_album_id,
                                Some(album.id),
                                tr_format!("{0} ({1})", album.name, album.photo_count),
                            );
                        }
                    });
                ui.end_row();

                if draft.collection_target_album_id.is_none() {
                    ui.label(tr("Collection Name"));
                    let resp = ui.add(
                        egui::TextEdit::singleline(&mut draft.collection_name)
                            .desired_width(260.0)
                            .char_limit(120),
                    );
                    if resp.changed() {
                        draft.collection_name_edited = true;
                    }
                    ui.end_row();
                }
            });

        ui.checkbox(
            &mut draft.open_collection_in_library,
            tr("Open collection in Library after creating"),
        );

        ui.add_space(6.0);
        let can_create = !matched.is_empty()
            && (draft.collection_target_album_id.is_some()
                || !draft.collection_name.trim().is_empty());
        let create_btn = egui::Button::new(
            RichText::new(if draft.collection_target_album_id.is_some() {
                tr_format!("Add {0} Photo(s) to Album", matched.len())
            } else {
                tr_format!("Create Collection ({0} Photo(s))", matched.len())
            })
            .strong()
            .color(theme::TEXT_ON_COPPER),
        )
        .fill(theme::ACCENT_COPPER);
        if ui.add_enabled(can_create, create_btn).clicked() {
            *action = UiAction::CreateOrUpdateCollection;
        }

        if let (Some(album_id), Some(name)) =
            (session.created_album_id, &session.created_collection_name)
            && view.albums.iter().any(|a| a.id == album_id)
        {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.small(tr_format!("Last collection: {0}", name));
                if ui.small_button(tr("Open in Library")).clicked() {
                    *action = UiAction::OpenExistingAlbumInLibrary(album_id);
                }
            });
        }

        ui.add_space(10.0);
        ui.separator();
        ui.add_space(6.0);
        ui.strong(tr("Optional Catalog Curation Sync"));
        ui.checkbox(
            &mut draft.sync_approved_as_picked,
            tr("Flag verified Approved photos as Picked"),
        );
        ui.checkbox(
            &mut draft.sync_favorites_as_five_star,
            tr("Rate verified Client Favorites as 5 Stars"),
        );
        if ui
            .add_enabled(
                draft.sync_approved_as_picked || draft.sync_favorites_as_five_star,
                egui::Button::new(tr("Apply Marks to Catalog")),
            )
            .clicked()
        {
            *action = UiAction::SyncClientMarksToCatalog;
        }
    }

    ui.add_space(10.0);
    ui.separator();
    ui.add_space(6.0);
    ui.strong(tr("Revision Rounds & Session Management"));
    ui.small(tr_format!(
        "Exported folder: {0}",
        session.gallery_dir.display()
    ));
    ui.add_space(4.0);
    ui.horizontal_wrapped(|ui| {
        if ui.button(tr("Open Gallery in Browser")).clicked() {
            *action = UiAction::OpenSessionGalleryInBrowser(session.session_id.clone());
        }
        if session.feedback.is_some()
            && ui
                .button(tr("Export Next Round (Revisions Only)"))
                .clicked()
        {
            *action = UiAction::PrepareNextRound {
                session_id: session.session_id.clone(),
                revisions_only: true,
            };
        }
        if ui.button(tr("Export Next Round (All Photos)")).clicked() {
            *action = UiAction::PrepareNextRound {
                session_id: session.session_id.clone(),
                revisions_only: false,
            };
        }
    });

    ui.add_space(8.0);
    let confirming =
        draft.confirm_delete_session_id.as_deref() == Some(session.session_id.as_str());
    ui.horizontal(|ui| {
        if confirming {
            if ui
                .button(
                    RichText::new(tr("Confirm Delete Session Record"))
                        .color(ui.visuals().error_fg_color),
                )
                .clicked()
            {
                *action = UiAction::DeleteSession(session.session_id.clone());
            }
            if ui.button(tr("Cancel")).clicked() {
                draft.confirm_delete_session_id = None;
            }
        } else if ui.button(tr("Delete Session Record")).clicked() {
            draft.confirm_delete_session_id = Some(session.session_id.clone());
        }
    });
}
