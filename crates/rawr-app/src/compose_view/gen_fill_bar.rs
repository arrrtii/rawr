use super::{ComposeGenerativeFillRequest, ComposeViewOutput, ComposeWorkspaceState};
use crate::i18n::tr;
use crate::theme;
use egui::{Align, Color32, Key, Layout, RichText, Ui};
use rawr_ai::{GenerativeFillModelId, HostHardwareSpec};

impl ComposeWorkspaceState {
    /// Applies detected host hardware specs to tune default Generative Fill variations/steps
    /// and populate the auto-selection tooltip.
    pub fn apply_host_hardware_profile(&mut self, spec: &HostHardwareSpec) {
        let profile = spec.generative_fill_profile();
        self.gen_fill_variations = profile.default_variations;
        self.gen_fill_steps = profile.default_steps;
        self.gen_fill_host_recommended = profile.recommended_model;
        self.gen_fill_host_summary = profile.summary;
    }

    fn is_gen_fill_model_installed(&self, id: GenerativeFillModelId) -> bool {
        match id {
            GenerativeFillModelId::OnnxRealisticVisionV51 => self.gen_fill_installed[0],
            GenerativeFillModelId::SdCppFlux1FillQ4 => self.gen_fill_installed[1],
        }
    }

    /// Resolves the effective model for `self.gen_fill_model`:
    /// - Explicit selection returns that model directly.
    /// - `Auto` (`None`) picks the host-recommended model if installed, else whichever pack is
    ///   installed, else defaults to ONNX (Option A) for initial opt-in download.
    fn effective_gen_fill_model(&self) -> GenerativeFillModelId {
        if let Some(explicit) = self.gen_fill_model {
            return explicit;
        }
        if self.is_gen_fill_model_installed(self.gen_fill_host_recommended) {
            return self.gen_fill_host_recommended;
        }
        for id in GenerativeFillModelId::ALL {
            if self.is_gen_fill_model_installed(id) {
                return id;
            }
        }
        GenerativeFillModelId::OnnxRealisticVisionV51
    }

    pub(super) fn render_generative_fill_bar(&mut self, ui: &mut Ui, out: &mut ComposeViewOutput) {
        ui.spacing_mut().item_spacing.x = 5.0;
        ui.horizontal_centered(|ui| {
            ui.label(
                RichText::new(tr("Gen Fill"))
                    .strong()
                    .size(10.5)
                    .color(Color32::WHITE),
            );

            let prompt_w = (ui.available_width() - 485.0).clamp(140.0, 360.0);
            let prompt_resp = ui.add_enabled(
                !self.gen_fill_running,
                egui::TextEdit::singleline(&mut self.gen_fill_prompt)
                    .desired_width(prompt_w)
                    .hint_text(tr("Describe fill (or leave empty to remove)...")),
            );
            let enter_pressed = prompt_resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));

            let effective_model = self.effective_gen_fill_model();
            let sel_label = match self.gen_fill_model {
                None => match effective_model {
                    GenerativeFillModelId::SdCppFlux1FillQ4 => tr("Auto (FLUX HQ)"),
                    GenerativeFillModelId::OnnxRealisticVisionV51 => tr("Auto (ONNX)"),
                },
                Some(GenerativeFillModelId::OnnxRealisticVisionV51) => {
                    if self.gen_fill_installed[0] {
                        tr("ONNX (Ready)")
                    } else {
                        tr("ONNX (Default)")
                    }
                }
                Some(GenerativeFillModelId::SdCppFlux1FillQ4) => {
                    if self.gen_fill_installed[1] {
                        tr("FLUX HQ (Ready)")
                    } else {
                        tr("FLUX HQ (Opt)")
                    }
                }
            };
            ui.add_enabled_ui(!self.gen_fill_running, |ui| {
                let combo = egui::ComboBox::from_id_salt("rawr_compose_genfill_model")
                    .selected_text(sel_label)
                    .width(120.0)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(
                            &mut self.gen_fill_model,
                            None,
                            tr("Auto (Match Host GPU)"),
                        );
                        for id in GenerativeFillModelId::ALL {
                            let inst = self.is_gen_fill_model_installed(id);
                            let status = if inst { "Ready" } else { "Download" };
                            let rec = if id == self.gen_fill_host_recommended {
                                " · Recommended"
                            } else {
                                ""
                            };
                            let text = format!("{} [{}{}]", id.label(), status, rec);
                            ui.selectable_value(&mut self.gen_fill_model, Some(id), text);
                        }
                    });
                if !self.gen_fill_host_summary.is_empty() {
                    combo.response.on_hover_text(&self.gen_fill_host_summary);
                }
            });

            // Variations count (1..=4) & Steps
            ui.add_enabled_ui(!self.gen_fill_running, |ui| {
                ui.label(
                    RichText::new(tr("Vars"))
                        .size(10.0)
                        .color(theme::TEXT_MUTED),
                );
                ui.add(
                    egui::DragValue::new(&mut self.gen_fill_variations)
                        .range(1..=4)
                        .speed(0.1),
                );
                ui.label(
                    RichText::new(tr("Steps"))
                        .size(10.0)
                        .color(theme::TEXT_MUTED),
                );
                ui.add(
                    egui::DragValue::new(&mut self.gen_fill_steps)
                        .range(4..=40)
                        .speed(0.2),
                );
            });

            let selected_installed = self.is_gen_fill_model_installed(effective_model);
            let prompt_empty = self.gen_fill_prompt.trim().is_empty();

            if self.gen_fill_running {
                let prog = self.gen_fill_progress.as_deref().unwrap_or("Generating...");
                ui.label(
                    RichText::new(prog)
                        .size(10.0)
                        .color(Color32::from_rgb(199, 210, 254)),
                );
                if ui.small_button(tr("Cancel")).clicked() {
                    out.cancel_generative_fill = true;
                }
            } else if let Some(dl_text) = &self.gen_fill_downloading {
                ui.label(
                    RichText::new(dl_text)
                        .size(10.0)
                        .color(Color32::from_rgb(134, 239, 172)),
                );
            } else if !selected_installed && !prompt_empty {
                let dl_lbl = match effective_model {
                    GenerativeFillModelId::OnnxRealisticVisionV51 => tr("Download ONNX (~2.2 GB)"),
                    GenerativeFillModelId::SdCppFlux1FillQ4 => tr("Download FLUX HQ (~10 GB)"),
                };
                let dl_btn =
                    egui::Button::new(RichText::new(dl_lbl).size(10.0).color(Color32::WHITE))
                        .fill(theme::ACCENT_INDIGO)
                        .small();
                if ui
                    .add(dl_btn)
                    .on_hover_text(tr(
                        "Download optional local Generative Fill pack into RAWr's AI Models folder",
                    ))
                    .clicked()
                {
                    out.download_generative_fill_model = Some(effective_model);
                }
            } else {
                let gen_btn = egui::Button::new(
                    RichText::new(if prompt_empty {
                        tr("Remove")
                    } else {
                        tr("Generate")
                    })
                    .size(10.0)
                    .color(Color32::WHITE),
                )
                .fill(theme::ACCENT_INDIGO)
                .small();
                if ui.add(gen_btn).clicked() || enter_pressed {
                    out.request_generative_fill = Some(ComposeGenerativeFillRequest {
                        prompt: self.gen_fill_prompt.clone(),
                        negative_prompt: self.gen_fill_negative_prompt.clone(),
                        model_id: effective_model,
                        auto_select_model: self.gen_fill_model.is_none(),
                        num_variations: self.gen_fill_variations.clamp(1, 4),
                        steps: self.gen_fill_steps.clamp(4, 50),
                        guidance_scale: self.gen_fill_guidance,
                        seed: self.gen_fill_seed,
                    });
                }
            }

            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui
                    .add_enabled(!self.gen_fill_running, egui::Button::new("x").small())
                    .on_hover_text(tr("Close Generative Fill bar"))
                    .clicked()
                {
                    self.gen_fill_bar_open = false;
                }
            });
        });
    }
}
