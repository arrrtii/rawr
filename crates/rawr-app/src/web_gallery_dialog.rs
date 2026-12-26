//! Static HTML5 Web Gallery export modal dialog for `rawr`.
//!
//! Configures [`rawr_export::WebGalleryOptions`], target folder selection,
//! and post-export browser launch using the neutral darkroom theme.

use crate::i18n::tr;
use crate::theme;
use egui::{Align, Align2, Color32, CornerRadius, Margin, RichText, Stroke, Vec2};
use rawr_export::{WebGalleryOptions, WebGalleryTheme};
use std::path::PathBuf;

/// Modal state for the Static HTML Web Gallery export dialog.
pub struct WebGalleryDialogState {
    pub open: bool,
    pub options: WebGalleryOptions,
    pub output_dir: Option<PathBuf>,
    pub open_in_browser: bool,
    pub exporting: bool,
    pub progress_text: Option<String>,
    pub last_error: Option<String>,
}

impl Default for WebGalleryDialogState {
    fn default() -> Self {
        Self {
            open: false,
            options: WebGalleryOptions::default(),
            output_dir: None,
            open_in_browser: true,
            exporting: false,
            progress_text: None,
            last_error: None,
        }
    }
}

/// User actions emitted on the current UI frame by [`render_web_gallery_dialog`].
#[derive(Debug, Default)]
pub struct WebGalleryDialogAction {
    pub choose_output_dir: bool,
    pub start_export: bool,
}

/// Renders the centered `Export HTML Web Gallery` modal dialog when `state.open` is `true`.
pub fn render_web_gallery_dialog(
    ctx: &egui::Context,
    state: &mut WebGalleryDialogState,
    photo_count: usize,
) -> WebGalleryDialogAction {
    let mut action = WebGalleryDialogAction::default();
    if !state.open {
        return action;
    }

    let mut open = state.open;
    let mut cancel_clicked = false;
    let exporting = state.exporting;

    let window_frame = egui::Frame::window(&ctx.global_style())
        .fill(theme::BG_PANEL)
        .stroke(Stroke::new(1.0, Color32::from_gray(72)));

    egui::Window::new(tr("Export HTML Web Gallery"))
        .id(egui::Id::unique("rawr_web_gallery_modal"))
        .open(&mut open)
        .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
        .collapsible(false)
        .resizable(false)
        .frame(window_frame)
        .default_width(500.0)
        .show(ctx, |ui| {
            ui.set_min_width(476.0);
            ui.set_max_width(476.0);

            // Summary header
            ui.label(
                RichText::new(tr_format!(
                    "Exporting {0} photo(s) into a self-contained static website",
                    photo_count
                ))
                .size(12.0)
                .color(theme::TEXT_MUTED),
            );
            ui.add_space(10.0);

            ui.add_enabled_ui(!exporting, |ui| {
                section_label(ui, tr("GALLERY DETAILS & LAYOUT"));
                egui::Grid::new("rawr_web_gallery_grid")
                    .num_columns(2)
                    .spacing([12.0, 6.0])
                    .min_col_width(140.0)
                    .show(ui, |ui| {
                        ui.label(RichText::new(tr("Title")).color(theme::TEXT_MUTED));
                        ui.add(
                            egui::TextEdit::singleline(&mut state.options.title)
                                .hint_text(tr("Photo Gallery"))
                                .desired_width(300.0),
                        );
                        ui.end_row();

                        ui.label(RichText::new(tr("Subtitle")).color(theme::TEXT_MUTED));
                        ui.add(
                            egui::TextEdit::singleline(&mut state.options.subtitle)
                                .hint_text(tr("Optional gallery subtitle"))
                                .desired_width(300.0),
                        );
                        ui.end_row();

                        ui.label(RichText::new(tr("Photographer")).color(theme::TEXT_MUTED));
                        ui.add(
                            egui::TextEdit::singleline(&mut state.options.photographer)
                                .hint_text(tr("Optional photographer credit"))
                                .desired_width(300.0),
                        );
                        ui.end_row();

                        ui.label(RichText::new(tr("Theme")).color(theme::TEXT_MUTED));
                        egui::ComboBox::from_id_salt("rawr_web_gallery_theme")
                            .width(300.0)
                            .selected_text(tr(state.options.theme.label()))
                            .show_ui(ui, |ui| {
                                for theme_opt in WebGalleryTheme::ALL {
                                    ui.selectable_value(
                                        &mut state.options.theme,
                                        theme_opt,
                                        tr(theme_opt.label()),
                                    );
                                }
                            });
                        ui.end_row();

                        ui.label(RichText::new(tr("Grid Columns")).color(theme::TEXT_MUTED));
                        state.options.columns = state.options.columns.clamp(2, 6);
                        ui.add(egui::Slider::new(&mut state.options.columns, 2..=6));
                        ui.end_row();

                        ui.label(RichText::new(tr("Full Long Edge (px)")).color(theme::TEXT_MUTED));
                        state.options.full_max_edge = state.options.full_max_edge.clamp(640, 4096);
                        ui.add(
                            egui::Slider::new(&mut state.options.full_max_edge, 640..=4096)
                                .suffix(" px"),
                        );
                        ui.end_row();

                        ui.label(RichText::new(tr("Thumb Size (px)")).color(theme::TEXT_MUTED));
                        state.options.thumb_max_edge =
                            state.options.thumb_max_edge.clamp(200, 1200);
                        ui.add(
                            egui::Slider::new(&mut state.options.thumb_max_edge, 200..=1200)
                                .suffix(" px"),
                        );
                        ui.end_row();

                        ui.label(RichText::new(tr("JPEG Quality")).color(theme::TEXT_MUTED));
                        state.options.jpeg_quality = state.options.jpeg_quality.clamp(50, 100);
                        ui.add(
                            egui::Slider::new(&mut state.options.jpeg_quality, 50..=100)
                                .suffix("%"),
                        );
                        ui.end_row();
                    });

                ui.add_space(10.0);
                section_label(ui, tr("DISPLAY & OUTPUT OPTIONS"));

                egui::Grid::new("rawr_web_gallery_checks")
                    .num_columns(2)
                    .spacing([18.0, 5.0])
                    .show(ui, |ui| {
                        ui.checkbox(&mut state.options.show_exif, tr("Show EXIF"));
                        ui.checkbox(&mut state.options.show_captions, tr("Show Captions"));
                        ui.end_row();

                        ui.checkbox(
                            &mut state.options.allow_download,
                            tr("Allow Full-Res Download"),
                        );
                        ui.checkbox(&mut state.open_in_browser, tr("Open index.html in Browser"));
                        ui.end_row();
                    });

                ui.add_space(10.0);
                section_label(ui, tr("OUTPUT FOLDER"));

                ui.horizontal(|ui| {
                    let has_dir = state
                        .output_dir
                        .as_ref()
                        .is_some_and(|p| !p.as_os_str().is_empty());
                    let dir_display = state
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
                            ui.set_width(334.0);
                            ui.add(
                                egui::Label::new(
                                    RichText::new(&dir_display).monospace().size(11.0).color(
                                        if has_dir {
                                            theme::TEXT_PRIMARY
                                        } else {
                                            theme::TEXT_MUTED
                                        },
                                    ),
                                )
                                .truncate(),
                            )
                            .on_hover_text(&dir_display);
                        });

                    if ui.button(tr("Choose Folder...")).clicked() {
                        action.choose_output_dir = true;
                    }
                });
            });

            // Status / error reporting box
            if state.exporting || state.progress_text.is_some() || state.last_error.is_some() {
                ui.add_space(10.0);
                egui::Frame::new()
                    .fill(theme::BG_CANVAS)
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(Margin::same(8))
                    .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                    .show(ui, |ui| {
                        ui.set_width(456.0);
                        if state.exporting {
                            ui.horizontal(|ui| {
                                ui.spinner();
                                let msg = state
                                    .progress_text
                                    .as_deref()
                                    .unwrap_or(tr("Exporting web gallery..."));
                                ui.label(RichText::new(msg).size(11.5).color(theme::TEXT_PRIMARY));
                            });
                        } else if let Some(progress) = &state.progress_text {
                            ui.label(
                                RichText::new(progress)
                                    .size(11.5)
                                    .color(Color32::from_rgb(34, 197, 94)),
                            );
                        }
                        if let Some(err) = &state.last_error {
                            ui.label(
                                RichText::new(err)
                                    .size(11.0)
                                    .color(Color32::from_rgb(248, 113, 113)),
                            );
                        }
                    });
            }

            ui.add_space(10.0);
            ui.separator();
            ui.add_space(6.0);

            // Footer buttons
            ui.horizontal(|ui| {
                ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                    let can_export = !state.exporting
                        && photo_count > 0
                        && state
                            .output_dir
                            .as_ref()
                            .is_some_and(|p| !p.as_os_str().is_empty());

                    let export_btn = egui::Button::new(
                        RichText::new(tr("Export Web Gallery"))
                            .strong()
                            .color(Color32::WHITE),
                    )
                    .fill(theme::ACCENT_INDIGO);

                    if ui.add_enabled(can_export, export_btn).clicked() {
                        action.start_export = true;
                    }

                    if ui
                        .add_enabled(!state.exporting, egui::Button::new(tr("Cancel")))
                        .clicked()
                    {
                        cancel_clicked = true;
                    }
                });
            });
        });

    if !state.exporting {
        state.open = open && !cancel_clicked;
    }

    action
}

fn section_label(ui: &mut egui::Ui, title: &str) {
    ui.label(
        RichText::new(title)
            .size(10.5)
            .strong()
            .color(theme::TEXT_MUTED),
    );
    ui.add_space(4.0);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn collect_rendered_texts(shapes: &[egui::epaint::ClippedShape], out: &mut Vec<String>) {
        fn walk(shape: &egui::epaint::Shape, out: &mut Vec<String>) {
            match shape {
                egui::epaint::Shape::Text(text) => out.push(text.galley.text().to_owned()),
                egui::epaint::Shape::Vec(children) => {
                    for child in children {
                        walk(child, out);
                    }
                }
                _ => {}
            }
        }
        for clipped in shapes {
            walk(&clipped.shape, out);
        }
    }

    #[test]
    fn web_gallery_dialog_renders_headless_ascii_only() {
        let ctx = egui::Context::default();
        theme::apply_darkroom_theme(&ctx);

        let mut state = WebGalleryDialogState {
            open: true,
            progress_text: Some("Ready to export".to_owned()),
            last_error: Some("Sample warning: check output folder".to_owned()),
            ..Default::default()
        };

        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                Vec2::new(1280.0, 800.0),
            )),
            ..Default::default()
        };

        let mut texts = Vec::new();
        for frame in 0..3 {
            let mut input = raw_input.clone();
            input.time = Some(1.0 + frame as f64 * 0.2);
            let mut out = ctx.run_ui(input, |ui| {
                let ctx = ui.ctx().clone();
                let action = render_web_gallery_dialog(&ctx, &mut state, 12);
                assert!(!action.choose_output_dir);
                assert!(!action.start_export);
            });
            out.textures_delta.clear();
            if frame == 2 {
                assert!(!out.shapes.is_empty());
                collect_rendered_texts(&out.shapes, &mut texts);
            }
        }

        assert!(
            texts.iter().any(|t| t.contains("Export HTML Web Gallery")),
            "Dialog title must render"
        );
        assert!(
            texts
                .iter()
                .any(|t| t.contains("Exporting 12 photo(s) into a self-contained static website")),
            "Summary header must render"
        );
        assert!(
            texts.iter().any(|t| t == "Export Web Gallery"),
            "Primary export button must render"
        );
        assert!(
            texts.iter().any(|t| t == "Cancel"),
            "Cancel button must render"
        );
        assert!(
            texts.iter().any(|t| t == "Choose Folder..."),
            "Choose Folder button must render"
        );
        assert!(
            texts.iter().any(|t| t == "Not selected"),
            "Empty output folder placeholder must render"
        );

        for txt in &texts {
            assert!(txt.is_ascii(), "Dialog rendered non-ASCII text: {txt:?}");
        }

        // Also verify rendering while exporting with an output folder selected.
        state.output_dir = Some(PathBuf::from("/tmp/gallery_out"));
        state.exporting = true;
        state.last_error = None;
        state.progress_text = Some("Rendering photo 3 of 12...".to_owned());
        let mut out_exporting = ctx.run_ui(raw_input, |ui| {
            let ctx = ui.ctx().clone();
            let action = render_web_gallery_dialog(&ctx, &mut state, 12);
            assert!(!action.start_export);
        });
        assert!(!out_exporting.shapes.is_empty());
        let mut exporting_texts = Vec::new();
        collect_rendered_texts(&out_exporting.shapes, &mut exporting_texts);
        out_exporting.textures_delta.clear();
        for txt in &exporting_texts {
            assert!(
                txt.is_ascii(),
                "Exporting state rendered non-ASCII text: {txt:?}"
            );
        }
    }
}
