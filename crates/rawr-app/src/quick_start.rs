//! First-launch guide and opt-in setup for the editor's local model catalog.

use crate::app::ModelDownloadTarget as Target;
use crate::develop_panel::DevelopPanelState;
use crate::i18n::tr;
use crate::library_view::WorkspaceMode;
use crate::modules_view::PeopleViewState;
use crate::theme;
use egui::{Align, Button, Color32, Context, Frame, Layout, RichText, Stroke, Ui, vec2};
use rawr_ai::{
    AiModelKind as Kind, DenoiseModelId, FaceModelId, GenerativeFillModelId, ModelManager,
    ModelTier,
};

#[derive(Default)]
pub(crate) struct QuickStartState {
    pub open: bool,
    models: bool,
    icon: Option<egui::TextureHandle>,
    choices: Vec<ModelChoice>,
}

#[derive(Debug, PartialEq)]
pub(crate) enum Action {
    OpenFolder,
    OpenPhoto,
    Import,
    Sample,
    Workspace(WorkspaceMode),
    Export,
    Shortcuts,
    Download(Vec<Target>),
    CancelDownloads,
}

pub(crate) struct Transfer {
    pub label: String,
    pub fraction: Option<f32>,
    pub cancelling: bool,
}

pub(crate) struct Setup<'a> {
    pub language: &'a mut Option<String>,
    pub develop: &'a mut DevelopPanelState,
    pub people: &'a PeopleViewState,
    pub transfer: Option<&'a Transfer>,
    pub error: Option<&'a str>,
    pub can_export: bool,
    pub can_try_sample: bool,
}

struct ModelChoice {
    target: Target,
    feature: &'static str,
    name: String,
    mb: u32,
    selected: bool,
}

impl ModelChoice {
    fn new(target: Target, feature: &'static str) -> Self {
        Self {
            target,
            feature,
            name: target.display_name(),
            mb: target.approx_size_mb(),
            selected: recommended(target),
        }
    }

    fn installed(&self, setup: &Setup<'_>) -> bool {
        match self.target {
            Target::Catalog(kind, tier) => setup.develop.cached_is_installed_for_tier(kind, tier),
            Target::Denoise(id) => setup.develop.cached_is_denoise_installed(id),
            Target::Face(FaceModelId::YuNetDetector) => setup.people.yunet_installed,
            Target::Face(FaceModelId::SFaceRecognizer) => setup.people.sface_installed,
            Target::GenerativeFill(id) => setup.develop.cached_is_gen_fill_installed(id),
        }
    }

    fn is_alternative(&self) -> bool {
        matches!(self.target, Target::Denoise(id) if id != DenoiseModelId::RawForgeTreeNet)
            || matches!(
                self.target,
                Target::GenerativeFill(GenerativeFillModelId::SdCppFlux1FillQ4)
            )
    }

    fn set_tier(&mut self, tier: ModelTier) {
        if let Target::Catalog(kind, old_tier) = self.target
            && old_tier != tier
        {
            let spec = ModelManager::spec_for_tier(kind, tier);
            self.target = Target::Catalog(kind, tier);
            self.name = spec.name;
            self.mb = spec.approx_size_mb;
        }
    }
}

fn recommended(target: Target) -> bool {
    matches!(
        target,
        Target::Denoise(DenoiseModelId::RawForgeTreeNet)
            | Target::Catalog(Kind::SubjectSegmentation | Kind::SkySegmentation, _)
    )
}

fn model_choices(tier: ModelTier) -> Vec<ModelChoice> {
    // The catalog's NeuralDenoise entries are aliases for SCUNet and NAFNet.
    // Offer these once, alongside the other denoisers in Detail.
    let mut choices = vec![ModelChoice::new(
        Target::Denoise(DenoiseModelId::RawForgeTreeNet),
        "RAW denoise",
    )];
    for (kind, feature) in [
        (Kind::SubjectSegmentation, "Subject & background"),
        (Kind::SubjectMatting, "Refine hair and fur"),
        (Kind::SkySegmentation, "Sky & landscape"),
        (Kind::DepthEstimation, "Depth & lens blur"),
        (Kind::ObjectSelect, "Object selection"),
        (Kind::PeopleSegment, "Portrait masks"),
        (Kind::HumanParsing, "Body & clothing masks"),
        (Kind::ObjectRemove, "Object removal"),
        (Kind::SuperResolution, "Super resolution 2x"),
    ] {
        choices.push(ModelChoice::new(Target::Catalog(kind, tier), feature));
    }
    for (id, feature) in [
        (FaceModelId::YuNetDetector, "People - detect faces"),
        (FaceModelId::SFaceRecognizer, "People - group faces"),
    ] {
        choices.push(ModelChoice::new(Target::Face(id), feature));
    }
    choices.push(ModelChoice::new(
        Target::GenerativeFill(GenerativeFillModelId::OnnxRealisticVisionV51),
        "Compose - Generative Fill (ONNX default)",
    ));
    choices.push(ModelChoice::new(
        Target::GenerativeFill(GenerativeFillModelId::SdCppFlux1FillQ4),
        "Compose - Generative Fill HQ (FLUX.1 GGUF)",
    ));
    for id in DenoiseModelId::DOWNLOADABLE {
        if id != DenoiseModelId::RawForgeTreeNet {
            choices.push(ModelChoice::new(Target::Denoise(id), "Denoise"));
        }
    }
    choices
}

fn primary(label: &str) -> Button<'_> {
    Button::new(RichText::new(label).strong().color(theme::TEXT_ON_SELECTED))
        .fill(theme::BG_SELECTED_ROW)
        .min_size(vec2(122.0, 30.0))
}

fn muted(text: &str) -> RichText {
    RichText::new(text)
        .size(12.0)
        .color(Color32::from_gray(178))
}

impl QuickStartState {
    pub fn show_guide(&mut self) {
        self.open = true;
        self.models = false;
    }

    pub fn show_models(&mut self) {
        self.open = true;
        self.models = true;
    }

    pub fn show(&mut self, ctx: &Context, mut setup: Setup<'_>) -> Option<Action> {
        if !self.open {
            return None;
        }
        let screen = ctx.content_rect().size();
        let width = (screen.x - 72.0).clamp(320.0, 636.0);
        let mut action = None;
        let modal = egui::Modal::new(egui::Id::unique("rawr_quick_start"))
            .backdrop_color(Color32::from_black_alpha(155))
            .frame(
                Frame::window(&ctx.global_style())
                    .inner_margin(20)
                    .corner_radius(8)
                    .stroke(Stroke::new(1.0, Color32::from_gray(78))),
            )
            .show(ctx, |ui| {
                ui.set_width(width);
                ui.spacing_mut().item_spacing = vec2(8.0, 6.0);
                ui.spacing_mut().button_padding = vec2(10.0, 6.0);
                self.header(ui, setup.language);
                ui.add_space(6.0);
                if self.models {
                    action = self.models_page(ui, &mut setup, screen.y);
                } else {
                    egui::ScrollArea::vertical()
                        .id_salt("quick_start_guide")
                        .max_height((screen.y - 190.0).max(130.0))
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                            action = self.guide(ui, &setup);
                        });
                }
                ui.separator();
                ui.horizontal(|ui| {
                    if self.models {
                        if ui.button(tr("Back to Quick Start")).clicked() {
                            self.show_guide();
                        }
                    } else if ui.button(tr("Keyboard Shortcuts   ?")).clicked() {
                        action = Some(Action::Shortcuts);
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui.button(tr("Close")).on_hover_text("Esc").clicked() {
                            self.open = false;
                        }
                        if setup.transfer.is_some() {
                            ui.label(muted(tr("Downloads continue while you edit.")));
                        } else {
                            ui.label(muted(if cfg!(target_os = "macos") {
                                tr("Reopen from Help > Quick Start")
                            } else {
                                tr("Reopen from More > Quick Start")
                            }));
                        }
                    });
                });
            });
        if modal.should_close() {
            self.open = false;
        }
        action
    }

    fn header(&mut self, ui: &mut Ui, language: &mut Option<String>) {
        if self.icon.is_none()
            && let Ok(icon) = image::load_from_memory(crate::APP_ICON_PNG)
        {
            let size = (50.0 * ui.ctx().pixels_per_point()).round() as u32;
            let rgba = icon.thumbnail(size, size).into_rgba8();
            let image = egui::ColorImage::from_rgba_unmultiplied([size as usize; 2], &rgba);
            self.icon = Some(
                ui.ctx()
                    .load_texture("quick_start_icon", image, Default::default()),
            );
        }
        let (heading, hint) = if self.models {
            (
                tr("AI Models"),
                tr("Optional downloads from Hugging Face. Your photos stay on this device."),
            )
        } else {
            (
                tr("Welcome to RAWr"),
                tr("Browse photos in place, import from a card, or drop a photo or folder here."),
            )
        };
        ui.horizontal(|ui| {
            if let Some(icon) = &self.icon {
                ui.image((icon.id(), vec2(50.0, 50.0)));
                ui.add_space(4.0);
            }
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 2.0;
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(heading)
                            .size(23.0)
                            .strong()
                            .color(Color32::WHITE),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        crate::i18n::picker(ui, language);
                    });
                });
                ui.label(muted(hint));
            });
        });
    }

    fn guide(&mut self, ui: &mut Ui, setup: &Setup<'_>) -> Option<Action> {
        let mut action = None;
        ui.horizontal_wrapped(|ui| {
            if ui.add(primary(tr("Open Folder..."))).clicked() {
                action = Some(Action::OpenFolder);
            }
            if ui.button(tr("Open Photo...")).clicked() {
                action = Some(Action::OpenPhoto);
            }
            if ui.button(tr("Import Photos...")).clicked() {
                action = Some(Action::Import);
            }
            if setup.can_try_sample
                && ui
                    .button(tr("Try a sample RAW"))
                    .on_hover_text(tr("Generate a test image in Develop"))
                    .clicked()
            {
                action = Some(Action::Sample);
            }
        });
        ui.add_space(10.0);
        ui.label(muted(tr("Choose a workspace along the top of the editor.")));
        let export_key = if cfg!(target_os = "macos") {
            "Cmd+E"
        } else {
            "Ctrl+E"
        };
        for (label, hint, key, destination) in [
            (
                tr("Library"),
                tr("Rate photos with 1-5. Double-click one to edit it."),
                "G",
                Action::Workspace(WorkspaceMode::Library),
            ),
            (
                tr("Develop"),
                tr("Find presets on the left. Adjust exposure and masks on the right."),
                "D",
                Action::Workspace(WorkspaceMode::Develop),
            ),
            (
                tr("Compose"),
                tr("Pick a tool on the left and manage layers on the right."),
                "",
                Action::Workspace(WorkspaceMode::Compose),
            ),
            (
                tr("Astro"),
                tr("Stack exposures, inspect stars and edit the night sky."),
                "",
                Action::Workspace(WorkspaceMode::Astro),
            ),
            (
                tr("Export"),
                tr("Save an edited copy in a new size or format."),
                export_key,
                Action::Export,
            ),
        ] {
            ui.horizontal(|ui| {
                let enabled = destination != Action::Export || setup.can_export;
                if ui
                    .add_enabled(enabled, Button::new(label).min_size(vec2(104.0, 30.0)))
                    .on_disabled_hover_text(tr("Open a photo first"))
                    .clicked()
                {
                    action = Some(destination);
                }
                let hint_width = (ui.available_width() - 64.0).max(100.0);
                ui.allocate_ui_with_layout(
                    vec2(hint_width, 30.0),
                    Layout::left_to_right(Align::Center),
                    |ui| {
                        ui.add(egui::Label::new(hint).wrap());
                    },
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(muted(key).monospace());
                });
            });
        }
        ui.add_space(8.0);
        Frame::new()
            .fill(theme::BG_SURFACE)
            .inner_margin(12)
            .corner_radius(5)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui.button(tr("AI Models...")).clicked() {
                            self.show_models();
                        }
                        ui.with_layout(Layout::top_down(Align::Min), |ui| {
                            ui.label(RichText::new(tr("Local AI tools")).strong().size(14.0));
                            ui.label(muted(if setup.transfer.is_some() {
                                tr("Downloading models in the background.")
                            } else {
                                tr("Choose optional models for denoise, masks and face grouping.")
                            }));
                        });
                    });
                });
            });
        ui.add_space(2.0);
        action
    }

    fn models_page(&mut self, ui: &mut Ui, setup: &mut Setup<'_>, height: f32) -> Option<Action> {
        if !ModelManager::onnx_feature_enabled() {
            ui.label(tr(
                "This build uses built-in processing. ONNX models are unavailable.",
            ));
            return None;
        }
        let busy = setup.transfer.is_some();
        setup.develop.ensure_model_status_cache();
        let tier = &mut setup.develop.model_manager.preferred_tier;
        if self.choices.is_empty() {
            self.choices = model_choices(*tier);
        }
        ui.add_enabled_ui(!busy, |ui| {
            ui.horizontal(|ui| {
                ui.label(tr("Preferred tier"));
                for t in ModelTier::ALL {
                    ui.selectable_value(tier, t, tr(t.short_label()));
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.button(tr("Clear")).clicked() {
                        for item in &mut self.choices {
                            item.selected = false;
                        }
                    }
                    if ui
                        .button(tr("Recommended"))
                        .on_hover_text(tr("RAW denoise, subject and sky masks"))
                        .clicked()
                    {
                        for item in &mut self.choices {
                            item.selected = recommended(item.target);
                        }
                    }
                });
            });
        });
        for item in &mut self.choices {
            item.set_tier(*tier);
        }
        ui.label(muted(tr(
            "Manage models in Develop > Masks > ONNX Models, Develop > Detail, or People.",
        )));
        let additional = self.choices.partition_point(|item| !item.is_alternative());
        // Leave space for errors without hiding the last row at minimum window size.
        let reserved = if setup.error.is_some() { 285.0 } else { 252.0 };
        egui::ScrollArea::vertical()
            .id_salt("quick_start_model_list")
            .auto_shrink([false, true])
            .max_height((height - reserved).clamp(110.0, 370.0))
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 2.0;
                ui.spacing_mut().button_padding.y = 3.0;
                let (main, alternatives) = self.choices.split_at_mut(additional);
                for item in main {
                    model_row(ui, item, setup);
                }
                let extra_count = alternatives
                    .iter()
                    .filter(|item| item.selected && !item.installed(setup))
                    .count();
                let mut title = tr("More denoise models").to_owned();
                if extra_count > 0 {
                    title.push_str(&format!("  (+{extra_count})"));
                }
                egui::CollapsingHeader::new(title)
                    .id_salt("quick_start_denoise")
                    .show_unindented(ui, |ui| {
                        for item in alternatives {
                            model_row(ui, item, setup);
                        }
                    });
            });
        if let Some(transfer) = setup.transfer {
            return transfer.show(ui).then_some(Action::CancelDownloads);
        }
        if let Some(error) = setup.error {
            ui.add(egui::Label::new(RichText::new(error).color(Color32::LIGHT_RED)).truncate())
                .on_hover_text(error);
        }
        let mut targets = Vec::new();
        let mut mb = 0;
        for choice in &self.choices {
            if choice.selected && !choice.installed(setup) {
                targets.push(choice.target);
                mb += choice.mb;
            }
        }
        ui.horizontal(|ui| {
            if targets.is_empty() {
                ui.label(tr("No missing models selected"));
            } else {
                ui.label(tr_format!("{0} selected  /  ~{1} MB", targets.len(), mb));
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let label = if setup.error.is_some() {
                    tr("Retry selected")
                } else {
                    tr("Download selected")
                };
                ui.add_enabled(!targets.is_empty(), primary(label))
                    .clicked()
            })
            .inner
        })
        .inner
        .then_some(Action::Download(targets))
    }
}

fn model_row(ui: &mut Ui, item: &mut ModelChoice, setup: &Setup<'_>) {
    let installed = item.installed(setup);
    ui.horizontal(|ui| {
        ui.set_min_height(20.0);
        ui.scope(|ui| {
            ui.set_width(216.0);
            let mut checked = installed || item.selected;
            ui.add_enabled(
                !installed && setup.transfer.is_none(),
                egui::Checkbox::new(&mut checked, tr(item.feature)),
            );
            if !installed {
                item.selected = checked;
            }
        });
        ui.add(egui::Label::new(muted(&item.name)).truncate())
            .on_hover_text(&item.name);
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if installed {
                ui.colored_label(Color32::from_rgb(150, 218, 180), tr("Installed"));
            } else {
                ui.label(format!("~{} MB", item.mb));
            }
        });
    });
}

impl Transfer {
    pub fn show(&self, ui: &mut Ui) -> bool {
        ui.horizontal(|ui| {
            let button = if self.cancelling {
                tr("Cancelling...")
            } else {
                tr("Cancel")
            };
            let cancel = ui
                .add_enabled(!self.cancelling, Button::new(button))
                .clicked();
            if let Some(fraction) = self.fraction {
                ui.add(
                    egui::ProgressBar::new(fraction)
                        .desired_width(104.0)
                        .show_percentage(),
                );
            } else {
                ui.spinner();
            }
            ui.add(egui::Label::new(&self.label).truncate())
                .on_hover_text(&self.label);
            cancel
        })
        .inner
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Event, Modifiers, PointerButton, Pos2, RawInput, Rect, Shape};

    #[test]
    fn picker_covers_each_download_once_and_preserves_choices_across_tiers() {
        let mut rows = model_choices(ModelTier::Standard);
        assert_eq!(rows.iter().filter(|row| row.selected).count(), 3);
        rows[0].selected = false;
        for tier in ModelTier::ALL {
            for row in &mut rows {
                row.set_tier(tier);
            }
            assert!(!rows[0].selected);
            let mut expected = ModelManager::catalog_for_tier(tier)
                .into_iter()
                .filter(|spec| spec.kind != Kind::NeuralDenoise)
                .map(|spec| Target::Catalog(spec.kind, tier))
                .chain(DenoiseModelId::DOWNLOADABLE.map(Target::Denoise))
                .chain(FaceModelId::ALL.map(Target::Face))
                .chain(GenerativeFillModelId::ALL.map(Target::GenerativeFill))
                .collect::<std::collections::HashSet<_>>();
            for row in &rows {
                assert!(expected.remove(&row.target));
                assert_eq!(row.mb, row.target.approx_size_mb());
                assert_eq!(row.name, row.target.display_name());
            }
            assert!(expected.is_empty());
        }
    }

    #[test]
    fn minimum_window_can_choose_downloads_without_touching_the_network() {
        let ctx = Context::default();
        theme::apply_darkroom_theme(&ctx);
        let mut state = QuickStartState::default();
        state.show_guide();
        let mut develop = DevelopPanelState::default();
        let dir = std::env::temp_dir().join(format!("rawr_quick_start_ui_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        develop.model_manager = ModelManager::new(dir.clone());
        let sky = develop.model_manager.model_path(Kind::SkySegmentation);
        std::fs::write(&sky, [1]).unwrap();
        let screen = Rect::from_min_size(Pos2::ZERO, vec2(860.0, 560.0));
        let mut frame = |events| {
            let mut action = None;
            let input = RawInput {
                screen_rect: Some(screen),
                events,
                ..Default::default()
            };
            let mut output = ctx.run_ui(input, |ui| {
                action = state.show(
                    ui.ctx(),
                    Setup {
                        language: &mut None,
                        develop: &mut develop,
                        people: &PeopleViewState::default(),
                        transfer: None,
                        error: None,
                        can_export: false,
                        can_try_sample: true,
                    },
                );
            });
            output.textures_delta.clear();
            (output.shapes, action)
        };
        let mut click = |label: &str| {
            for _ in 0..2 {
                assert!(frame(vec![]).1.is_none());
            }
            let pos = frame(vec![])
                .0
                .into_iter()
                .find_map(|s| {
                    if let Shape::Text(t) = s.shape
                        && t.galley.text() == label
                    {
                        let rect = t.galley.rect.translate(t.pos.to_vec2());
                        assert!(screen.contains_rect(rect) && s.clip_rect.contains(rect.center()));
                        return Some(rect.center());
                    }
                    None
                })
                .unwrap_or_else(|| panic!("Missing control {label}"));
            let events = |pressed| {
                vec![
                    Event::PointerMoved(pos),
                    Event::PointerButton {
                        pos,
                        button: PointerButton::Primary,
                        pressed,
                        modifiers: Modifiers::NONE,
                    },
                ]
            };
            assert!(frame(events(true)).1.is_none());
            frame(events(false)).1
        };
        assert_eq!(click("Export"), None);
        assert_eq!(click("AI Models..."), None);
        assert_eq!(
            click("Download selected"),
            Some(Action::Download(vec![
                Target::Denoise(DenoiseModelId::RawForgeTreeNet),
                Target::Catalog(Kind::SubjectSegmentation, ModelTier::Standard),
            ]))
        );
        assert_eq!(click("Clear"), None);
        assert_eq!(click("Download selected"), None);
        assert_eq!(click("More denoise models"), None);
        assert_eq!(click("Recommended"), None);
        assert_eq!(click("Back to Quick Start"), None);
        assert_eq!(click("Try a sample RAW"), Some(Action::Sample));
        std::fs::remove_file(sky).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }
}
