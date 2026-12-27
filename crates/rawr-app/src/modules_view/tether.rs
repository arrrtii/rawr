use super::image_ops::truncate_label;
use super::{COLOR_AMBER, COLOR_LIVE_GREEN, ModulesAction};
use crate::i18n::tr;
use crate::theme;
use egui::{Align, Color32, CornerRadius, Layout, Margin, RichText, Sense, Stroke, Ui, vec2};
use std::path::PathBuf;

const COLOR_STOP_RED: Color32 = Color32::from_rgb(185, 28, 28);

/// Active tethered shooting session state displayed in the Tether HUD bar.
#[derive(Debug, Clone, Default)]
pub struct TetherSessionState {
    pub active: bool,
    pub session_name: String,
    pub capture_dir: PathBuf,
    pub trigger_command: String,
    pub auto_develop: bool,
    pub shot_count: usize,
    pub connected_camera: Option<rawr_platform::ConnectedCamera>,
    pub camera_settings: rawr_platform::CameraSettings,
    pub camera_choices: rawr_platform::CameraConfigChoices,
    pub live_view_active: bool,
    pub tether_status: Option<String>,
    pub apply_preset_on_capture: Option<String>,
    pub available_preset_names: Vec<String>,
}

fn format_tether_iso(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.to_ascii_lowercase().starts_with("iso") {
        trimmed.to_owned()
    } else {
        format!("ISO {trimmed}")
    }
}

fn format_tether_aperture(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.starts_with("f/") || trimmed.starts_with("F/") {
        trimmed.to_owned()
    } else {
        format!("f/{trimmed}")
    }
}

fn format_tether_battery(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.ends_with('%') || !trimmed.chars().all(|c| c.is_ascii_digit()) {
        trimmed.to_owned()
    } else {
        format!("{trimmed}%")
    }
}

/// Renders the live Tethered Capture darkroom HUD strip when `state.active` is true.
pub fn render_tether_bar(ui: &mut Ui, state: &mut TetherSessionState) -> ModulesAction {
    let mut action = ModulesAction::default();
    if !state.active {
        return action;
    }

    egui::Panel::top("rawr_tether_bar")
        .frame(
            egui::Frame::new()
                .fill(Color32::from_rgb(20, 24, 22))
                .inner_margin(Margin::symmetric(12, 6))
                .stroke(Stroke::new(1.0, Color32::from_rgb(38, 72, 52))),
        )
        .show(ui, |ui| {
            // Row 1: Session identity, shot count, camera discovery, and primary Capture / Stop actions
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;

                // Live green indicator dot painted via painter.circle_filled
                let (dot_rect, _) = ui.allocate_exact_size(vec2(12.0, 12.0), Sense::hover());
                let painter = ui.painter();
                painter.circle_filled(
                    dot_rect.center(),
                    5.5,
                    Color32::from_rgba_unmultiplied(34, 197, 94, 55),
                );
                painter.circle_filled(dot_rect.center(), 3.2, COLOR_LIVE_GREEN);

                ui.label(
                    RichText::new(tr("TETHER LIVE"))
                        .size(10.5)
                        .strong()
                        .color(COLOR_LIVE_GREEN),
                );
                ui.separator();

                let sess = if state.session_name.trim().is_empty() {
                    tr("Untitled Session")
                } else {
                    state.session_name.trim()
                };
                ui.label(
                    RichText::new(truncate_label(sess, 22))
                        .size(11.5)
                        .strong()
                        .color(Color32::WHITE),
                )
                .on_hover_text(sess);

                let dir_display = state.capture_dir.to_string_lossy();
                if !dir_display.is_empty() {
                    ui.label(RichText::new("|").color(theme::BORDER_HAIRLINE));
                    ui.label(
                        RichText::new(truncate_label(&dir_display, 24))
                            .monospace()
                            .size(10.0)
                            .color(theme::TEXT_MUTED),
                    )
                    .on_hover_text(dir_display.as_ref());
                }

                egui::Frame::new()
                    .fill(theme::BG_SURFACE)
                    .corner_radius(CornerRadius::same(4))
                    .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                    .inner_margin(Margin::symmetric(6, 2))
                    .show(ui, |ui| {
                        let shot_txt = if state.shot_count == 1 {
                            tr("1 shot").to_owned()
                        } else {
                            tr_format!("{0} shots", state.shot_count)
                        };
                        ui.label(
                            RichText::new(shot_txt)
                                .monospace()
                                .size(10.0)
                                .color(theme::TEXT_PRIMARY),
                        );
                    });

                if ui
                    .add(
                        egui::Button::new(
                            RichText::new(tr("Detect Camera"))
                                .size(10.5)
                                .color(Color32::WHITE),
                        )
                        .fill(theme::BG_CONTROL)
                        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                        .small(),
                    )
                    .on_hover_text(tr("Scan for USB / PTP cameras via gphoto2"))
                    .clicked()
                {
                    action.detect_tether_camera = true;
                }

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let stop_btn = egui::Button::new(
                        RichText::new(tr("Stop Tether"))
                            .size(11.0)
                            .strong()
                            .color(Color32::WHITE),
                    )
                    .fill(COLOR_STOP_RED)
                    .stroke(Stroke::new(1.0, Color32::from_rgb(220, 38, 38)));
                    if ui.add(stop_btn).clicked() {
                        action.stop_tether = true;
                    }

                    let has_usb = state.connected_camera.is_some();
                    let has_cmd = !state.trigger_command.trim().is_empty();
                    let can_capture = has_usb || has_cmd;
                    let capture_btn = egui::Button::new(
                        RichText::new(tr("Capture (F12)"))
                            .size(11.0)
                            .strong()
                            .color(Color32::WHITE),
                    )
                    .fill(if can_capture {
                        theme::ACCENT_INDIGO
                    } else {
                        theme::BG_CONTROL
                    })
                    .stroke(Stroke::new(
                        1.0,
                        if can_capture {
                            theme::ACCENT_INDIGO_HOVER
                        } else {
                            theme::BORDER_HAIRLINE
                        },
                    ));
                    let capture_resp =
                        ui.add_enabled(can_capture, capture_btn)
                            .on_hover_text(if has_usb {
                                tr("Trigger USB camera shutter and download capture (F12)")
                            } else if has_cmd {
                                tr("Run configured tether shutter trigger command (F12)")
                            } else {
                                tr("Connect a USB camera or configure a trigger command to capture")
                            });
                    if capture_resp.clicked() {
                        if has_usb {
                            action.tether_capture_usb = true;
                        } else if has_cmd {
                            action.trigger_tether_shutter = true;
                        }
                    }

                    ui.checkbox(&mut state.auto_develop, tr("Auto-open in Develop"));
                });
            });

            // Row 2: Connected camera remote controls / telemetry, Live View EVF toggle, Preset selector, status
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;

                if let Some(cam) = &state.connected_camera {
                    let cam_tooltip =
                        tr_format!("{0} ({1} via {2})", cam.model, cam.port, cam.backend);
                    egui::Frame::new()
                        .fill(COLOR_LIVE_GREEN.gamma_multiply(0.16))
                        .corner_radius(CornerRadius::same(4))
                        .stroke(Stroke::new(1.0, COLOR_LIVE_GREEN.gamma_multiply(0.70)))
                        .inner_margin(Margin::symmetric(6, 1))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(truncate_label(&cam.model, 18))
                                    .size(10.5)
                                    .strong()
                                    .color(COLOR_LIVE_GREEN),
                            )
                            .on_hover_text(&cam_tooltip);
                        });

                    // ISO remote selector or static readout
                    let current_iso = state
                        .camera_settings
                        .iso
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty());
                    if !state.camera_choices.iso.is_empty() {
                        let iso_text = current_iso
                            .map(format_tether_iso)
                            .unwrap_or_else(|| "ISO --".to_owned());
                        egui::ComboBox::from_id_salt("tether_iso")
                            .width(76.0)
                            .selected_text(truncate_label(&iso_text, 10))
                            .show_ui(ui, |ui| {
                                for val in &state.camera_choices.iso {
                                    let is_selected = current_iso == Some(val.trim());
                                    if ui.selectable_label(is_selected, val).clicked()
                                        && !is_selected
                                    {
                                        action.set_tether_config =
                                            Some(("iso".to_owned(), val.clone()));
                                    }
                                }
                            });
                    } else if let Some(iso) = current_iso {
                        ui.label(
                            RichText::new(format_tether_iso(iso))
                                .monospace()
                                .size(10.5)
                                .color(theme::TEXT_PRIMARY),
                        );
                    }

                    // Shutter remote selector or static readout
                    let current_shutter = state
                        .camera_settings
                        .shutter_speed
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty());
                    if !state.camera_choices.shutter.is_empty() {
                        let shutter_text = current_shutter.unwrap_or("--");
                        egui::ComboBox::from_id_salt("tether_shutter")
                            .width(78.0)
                            .selected_text(truncate_label(shutter_text, 10))
                            .show_ui(ui, |ui| {
                                for val in &state.camera_choices.shutter {
                                    let is_selected = current_shutter == Some(val.trim());
                                    if ui.selectable_label(is_selected, val).clicked()
                                        && !is_selected
                                    {
                                        action.set_tether_config =
                                            Some(("shutterspeed".to_owned(), val.clone()));
                                    }
                                }
                            });
                    } else if let Some(shutter) = current_shutter {
                        ui.label(
                            RichText::new(shutter)
                                .monospace()
                                .size(10.5)
                                .color(theme::TEXT_PRIMARY),
                        );
                    }

                    // Aperture remote selector or static readout
                    let current_aperture = state
                        .camera_settings
                        .aperture
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty());
                    if !state.camera_choices.aperture.is_empty() {
                        let ap_text = current_aperture
                            .map(format_tether_aperture)
                            .unwrap_or_else(|| "f/--".to_owned());
                        egui::ComboBox::from_id_salt("tether_aperture")
                            .width(68.0)
                            .selected_text(truncate_label(&ap_text, 8))
                            .show_ui(ui, |ui| {
                                for val in &state.camera_choices.aperture {
                                    let is_selected = current_aperture == Some(val.trim());
                                    if ui.selectable_label(is_selected, val).clicked()
                                        && !is_selected
                                    {
                                        action.set_tether_config =
                                            Some(("aperture".to_owned(), val.clone()));
                                    }
                                }
                            });
                    } else if let Some(ap) = current_aperture {
                        ui.label(
                            RichText::new(format_tether_aperture(ap))
                                .monospace()
                                .size(10.5)
                                .color(theme::TEXT_PRIMARY),
                        );
                    }

                    // Battery readout
                    if let Some(bat) = state
                        .camera_settings
                        .battery
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    {
                        ui.label(
                            RichText::new(format_tether_battery(bat))
                                .monospace()
                                .size(10.5)
                                .color(theme::TEXT_MUTED),
                        );
                    }

                    // Live View EVF toggle
                    let live_view_btn = egui::Button::new(
                        RichText::new(tr("Live View")).size(10.0).strong().color(
                            if state.live_view_active {
                                Color32::WHITE
                            } else {
                                theme::TEXT_PRIMARY
                            },
                        ),
                    )
                    .fill(if state.live_view_active {
                        theme::ACCENT_INDIGO
                    } else {
                        theme::BG_CONTROL
                    })
                    .stroke(Stroke::new(
                        1.0,
                        if state.live_view_active {
                            COLOR_LIVE_GREEN
                        } else {
                            theme::BORDER_HAIRLINE
                        },
                    ))
                    .small();
                    if ui
                        .add(live_view_btn)
                        .on_hover_text(tr("Stream live camera EVF preview into the viewport"))
                        .clicked()
                    {
                        action.toggle_tether_live_view = Some(!state.live_view_active);
                    }

                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new(tr("Refresh"))
                                    .size(10.0)
                                    .color(theme::TEXT_MUTED),
                            )
                            .small(),
                        )
                        .on_hover_text(tr(
                            "Query live ISO, shutter, aperture, and battery from camera",
                        ))
                        .clicked()
                    {
                        action.refresh_tether_settings = true;
                    }
                } else {
                    ui.label(
                        RichText::new(tr("No USB camera"))
                            .size(10.5)
                            .color(theme::TEXT_MUTED),
                    );
                }

                ui.separator();
                ui.label(
                    RichText::new(tr("Preset"))
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                );
                let selected_preset = state
                    .apply_preset_on_capture
                    .as_deref()
                    .unwrap_or(tr("None"));
                egui::ComboBox::from_id_salt("rawr_tether_preset")
                    .width(110.0)
                    .selected_text(truncate_label(selected_preset, 14))
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut state.apply_preset_on_capture, None, tr("None"));
                        for preset_name in &state.available_preset_names {
                            ui.selectable_value(
                                &mut state.apply_preset_on_capture,
                                Some(preset_name.clone()),
                                preset_name,
                            );
                        }
                    });

                if let Some(status) = &state.tether_status
                    && !status.trim().is_empty()
                {
                    ui.separator();
                    ui.add(
                        egui::Label::new(
                            RichText::new(status.trim()).size(10.5).color(COLOR_AMBER),
                        )
                        .truncate(),
                    )
                    .on_hover_text(status.trim());
                }
            });
        });

    action
}
