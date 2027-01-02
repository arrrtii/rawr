//! Non-destructive Subject and Background refinement in the selected component.
use super::masks_components::render_brush_settings;
use super::state::{ActiveCanvasTool, DevelopPanelOutput, DevelopPanelState};
use crate::i18n::tr;
use crate::theme;
use crate::widgets::{self, TrackStyle};
use egui::{Button, RichText, Ui};
use rawr_ai::{AiModelKind, ModelManager};
use rawr_core::{SubMask, SubjectEdges, SubjectSettings};
use rawr_gpu::OverlayOptions;

pub(super) fn render_subject_controls(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    sub: &mut SubMask,
    (mask, index): (usize, usize),
    tool: &mut ActiveCanvasTool,
    overlays: &mut OverlayOptions,
    out: &mut DevelopPanelOutput,
) {
    let SubMask::Raster { subject_edges, .. } = sub else {
        return;
    };
    let controls = ui.vertical(|ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new(tr("Refine hair and fur")).strong().size(11.));
            if ui
                .add_enabled(subject_edges.is_some(), Button::new(tr("Reset")).small())
                .clicked()
            {
                *subject_edges = None;
                commit(out, tr("Refine hair and fur"));
            }
        });
        render_sliders(ui, subject_edges, out);
        ui.add_space(2.);
        let mut active = state.active_submask == index
            && matches!(*tool, ActiveCanvasTool::RefineEdge {mask_idx, ..} if mask_idx == mask);
        ui.horizontal_wrapped(|ui| {
            if ui
                .selectable_label(active, tr("Refine Edge Brush"))
                .clicked()
            {
                active = !active;
                if active {
                    state.active_submask = index;
                    *tool = brush(state, mask);
                    overlays.selected_mask_overlay = Some(mask);
                    out.overlays_changed = true;
                } else {
                    *tool = ActiveCanvasTool::PanZoom;
                }
            }
            if let Some(edges) = subject_edges
                && !edges.settings.strokes.is_empty()
                && ui.add(Button::new(tr("Clear Strokes")).small()).clicked()
            {
                edges.settings.strokes.clear();
                commit(out, tr("Clear Strokes"));
            }
        });
        if active && render_brush_settings(ui, state) {
            *tool = brush(state, mask);
        }
        ui.separator();
        render_matting(
            ui,
            state,
            (mask, index),
            subject_edges.as_deref_mut(),
            tool,
            overlays,
            out,
        );
    });
    if std::mem::take(&mut state.reveal_subject_controls) {
        ui.scroll_to_rect(controls.response.rect.expand(10.), None);
    }
}

fn brush(state: &DevelopPanelState, mask_idx: usize) -> ActiveCanvasTool {
    ActiveCanvasTool::RefineEdge {
        mask_idx,
        radius: state.brush_radius,
        feather: state.brush_feather,
        flow: state.brush_flow,
    }
}

fn commit(out: &mut DevelopPanelOutput, label: &'static str) {
    out.changed = true;
    out.committed = true;
    out.mask_commit = Some(label);
}

fn render_sliders(ui: &mut Ui, slot: &mut Option<Box<SubjectEdges>>, out: &mut DevelopPanelOutput) {
    // Older masks and explicitly reset masks stay untouched until a control changes.
    // Borrow live settings directly so even long strokes never need cloning per frame.
    let defaults = SubjectSettings::default();
    let mut neutral = SubjectSettings {
        recovery: 0.,
        ..Default::default()
    };
    let settings = slot
        .as_mut()
        .map_or(&mut neutral, |edges| &mut edges.settings);
    let mut changed = false;
    for (label, value, limits, default, precision) in [
        (
            tr("Recover Detail"),
            &mut settings.recovery,
            0.0..=100.0,
            defaults.recovery,
            0,
        ),
        (
            tr("Edge Radius"),
            &mut settings.radius,
            0.1..=8.0,
            defaults.radius,
            1,
        ),
        (
            tr("Contrast"),
            &mut settings.contrast,
            0.0..=100.0,
            defaults.contrast,
            0,
        ),
        (
            tr("Shift Edge"),
            &mut settings.shift,
            -100.0..=100.0,
            defaults.shift,
            0,
        ),
        (
            tr("Decontaminate"),
            &mut settings.decontaminate,
            0.0..=100.0,
            defaults.decontaminate,
            0,
        ),
    ] {
        let mut pct = *value * 100.;
        let response = widgets::darkroom_slider(
            ui,
            label,
            &mut pct,
            limits,
            default * 100.,
            precision,
            "%",
            TrackStyle::WideNeutral,
        );
        if response.changed {
            *value = pct / 100.;
            changed = true;
        }
        if response.committed {
            out.mask_commit = Some(label);
        }
        out.apply_slider(response);
    }
    if changed && slot.is_none() {
        *slot = Some(Box::new(SubjectEdges {
            settings: neutral,
            matte: None,
        }));
    }
}

fn render_matting(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    component: (usize, usize),
    mut edges: Option<&mut SubjectEdges>,
    tool: &mut ActiveCanvasTool,
    overlays: &mut OverlayOptions,
    out: &mut DevelopPanelOutput,
) {
    let kind = AiModelKind::SubjectMatting;
    let tier = state.model_manager.preferred_tier;
    let installed = state.cached_is_installed_for_tier(kind, tier)
        || state.cached_is_installed_for_tier(kind, tier.other());
    if let Some(label) = &state.ai_busy_label {
        ui.horizontal(|ui| {
            ui.spinner();
            if state.ai_can_cancel && ui.small_button(tr("Cancel")).clicked() {
                out.cancel_ai_job = true;
            }
            ui.add(egui::Label::new(RichText::new(label).size(11.)).truncate())
                .on_hover_text(label);
        });
    } else if let Some(dl) = state.active_download.filter(|dl| dl.kind == kind) {
        ui.horizontal_wrapped(|ui| {
            ui.spinner();
            ui.label(
                RichText::new(format!(
                    "ViTMatte  {:.1} MB",
                    dl.bytes_downloaded as f64 / 1e6
                ))
                .size(11.),
            );
            if ui.small_button(tr("Cancel")).clicked() {
                out.cancel_ai_download = true;
            }
        });
    } else {
        if installed && ModelManager::onnx_feature_enabled() {
            background_samples(
                ui,
                state,
                component,
                edges.as_deref_mut(),
                tool,
                overlays,
                out,
            );
        }
        ui.horizontal_wrapped(|ui| {
            if !ModelManager::onnx_feature_enabled() {
                ui.label(
                    RichText::new(tr(
                        "This build uses built-in processing. ONNX models are unavailable.",
                    ))
                    .small(),
                );
            } else if installed {
                if ui.button(tr("AI Matting")).clicked() {
                    out.run_matting = Some(component);
                    if matches!(*tool, ActiveCanvasTool::MatteBackground { mask_idx, .. }
                        if mask_idx == component.0 && state.active_submask == component.1)
                    {
                        *tool = ActiveCanvasTool::PanZoom;
                    }
                }
                ui.label(RichText::new("ViTMatte").size(11.).color(theme::TEXT_MUTED));
            } else {
                ui.label(RichText::new(tr("AI Matting")).size(11.));
                if ui
                    .add_enabled(
                        state.active_download.is_none(),
                        Button::new(tr_format!("Download {0} (~{1} MB)", "ViTMatte", 104)).small(),
                    )
                    .on_hover_text(tr_format!(
                        "Download {0} (~{1} MB) from Hugging Face",
                        "ViTMatte",
                        104
                    ))
                    .clicked()
                {
                    out.download_ai_model = Some((kind, tier));
                }
            }
            if let Some(edges) = edges
                && let Some(matte) = &edges.matte
            {
                let (w, h) = matte.dimensions();
                ui.label(
                    RichText::new(format!("{w} × {h}"))
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                );
                if ui
                    .small_button(tr("Clear"))
                    .on_hover_text(tr("AI Matting"))
                    .clicked()
                {
                    edges.matte = None;
                    commit(out, tr("AI Matting"));
                }
            }
        });
    }
}

fn background_samples(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    (mask_idx, index): (usize, usize),
    edges: Option<&mut SubjectEdges>,
    tool: &mut ActiveCanvasTool,
    overlays: &mut OverlayOptions,
    out: &mut DevelopPanelOutput,
) {
    let mut active = state.active_submask == index
        && matches!(*tool, ActiveCanvasTool::MatteBackground { mask_idx: i, .. } if i == mask_idx);
    ui.horizontal_wrapped(|ui| {
        if ui
            .selectable_label(active, tr("- Exclude"))
            .on_hover_text(tr("Background Color"))
            .clicked()
        {
            active = !active;
            if active {
                state.active_submask = index;
                overlays.selected_mask_overlay = Some(mask_idx);
                out.overlays_changed = true;
            } else {
                *tool = ActiveCanvasTool::PanZoom;
            }
        }
        if let Some(samples) = edges.map(|e| &mut e.settings.background_samples)
            && !samples.is_empty()
        {
            ui.weak(format!(
                "{}/{}",
                samples.len(),
                rawr_core::MAX_MATTE_SAMPLES
            ));
            if ui.small_button(tr("Clear")).clicked() {
                samples.clear();
                commit(out, tr("Background Color"));
            }
        } else {
            ui.weak(tr("Background Color"));
        }
    });
    if active {
        let mut pct = state.matte_sample_radius * 100.;
        if widgets::darkroom_slider(
            ui,
            tr("Brush Radius"),
            &mut pct,
            0.5..=20.,
            4.,
            1,
            "%",
            TrackStyle::Neutral,
        )
        .changed
        {
            state.matte_sample_radius = (pct * 0.01).clamp(0.005, 0.2);
        }
        *tool = ActiveCanvasTool::MatteBackground {
            mask_idx,
            radius: state.matte_sample_radius,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{
        Context, Event, FullOutput, Modifiers, PointerButton, Pos2, RawInput, Rect, pos2, vec2,
    };
    use rawr_ai::DownloadProgress;
    use rawr_core::{AiMaskSource, BrushDab, MaskCombineOp, SubjectMatte};

    #[derive(Default)]
    struct Inspector {
        ctx: Context,
        state: DevelopPanelState,
        tool: ActiveCanvasTool,
        overlays: OverlayOptions,
    }

    fn component() -> SubMask {
        SubMask::Raster {
            source: Some(AiMaskSource::Target {
                target_id: "background".into(),
            }),
            label: "Background".into(),
            width: 2,
            height: 1,
            alpha_r8: vec![0, 255],
            op: MaskCombineOp::Subtract,
            depth_selection: None,
            subject_edges: None,
        }
    }

    fn center(output: &FullOutput, label: &str) -> Pos2 {
        output
            .shapes
            .iter()
            .find_map(|s| match &s.shape {
                egui::Shape::Text(t) if t.galley.text() == label => {
                    Some(t.pos + t.galley.size() * 0.5)
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("missing {label}"))
    }

    impl Inspector {
        fn frame(
            &mut self,
            sub: &mut SubMask,
            click: Option<Pos2>,
        ) -> (FullOutput, DevelopPanelOutput) {
            let mut input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(288., 490.))),
                ..Default::default()
            };
            if let Some(pos) = click {
                input.events.push(Event::PointerMoved(pos));
                for pressed in [true, false] {
                    input.events.push(Event::PointerButton {
                        pos,
                        pressed,
                        button: PointerButton::Primary,
                        modifiers: Modifiers::NONE,
                    });
                }
            }
            let mut out = DevelopPanelOutput::default();
            let mut output = self.ctx.run_ui(input, |ui| {
                render_subject_controls(
                    ui,
                    &mut self.state,
                    sub,
                    (3, 1),
                    &mut self.tool,
                    &mut self.overlays,
                    &mut out,
                );
            });
            output.textures_delta.clear();
            (output, out)
        }

        fn click(&mut self, sub: &mut SubMask, label: &str) -> DevelopPanelOutput {
            let (output, _) = self.frame(sub, None);
            self.frame(sub, Some(center(&output, label))).1
        }
    }

    #[test]
    fn legacy_masks_stay_neutral_until_edited_and_reset_restores_the_original() {
        let mut panel = Inspector::default();
        let mut sub = component();
        let original = sub.clone();
        let (output, edit) = panel.frame(&mut sub, None);
        assert!(!edit.changed && !edit.committed);
        assert_eq!(sub, original);
        for label in [
            tr("Edge Radius"),
            tr("Contrast"),
            tr("Shift Edge"),
            tr("Decontaminate"),
            tr("Recover Detail"),
        ] {
            let pos = pos2(177., center(&output, label).y);
            let (_, edit) = panel.frame(&mut sub, Some(pos));
            assert!(edit.changed && edit.committed, "{label}");
            assert_eq!(edit.mask_commit, Some(label));
            let settings = &sub.subject_edges().unwrap().settings;
            if label != tr("Recover Detail") {
                assert_eq!(settings.recovery, 0.);
            }
            assert!(settings.radius > 0.02 && settings.radius <= 0.08);
        }
        let edit = panel.click(&mut sub, tr("Reset"));
        assert!(edit.changed && edit.committed);
        assert_eq!(edit.mask_commit, Some(tr("Refine hair and fur")));
        assert_eq!(sub, original);
    }

    #[test]
    fn brush_tracks_the_component_and_strokes_and_matte_clear_independently() {
        let mut panel = Inspector::default();
        let mut sub = component();
        let original = sub.clone();
        let edit = panel.click(&mut sub, tr("Refine Edge Brush"));
        assert!(!edit.changed && !edit.committed && edit.overlays_changed);
        assert_eq!(panel.state.active_submask, 1);
        assert_eq!(panel.tool, brush(&panel.state, 3));
        assert_eq!(panel.overlays.selected_mask_overlay, Some(3));
        let (output, _) = panel.frame(&mut sub, None);
        let pos = pos2(190., center(&output, tr("Brush Radius")).y);
        let (_, edit) = panel.frame(&mut sub, Some(pos));
        assert!(!edit.changed && !edit.committed);
        assert!(panel.state.brush_radius > 0.1);
        assert_eq!(panel.tool, brush(&panel.state, 3));
        assert_eq!(sub, original);
        if let SubMask::Raster { subject_edges, .. } = &mut sub {
            let edges = subject_edges.get_or_insert_with(Box::default);
            edges.settings.strokes.push(BrushDab {
                pos: [0.5, 0.5],
                radius: 0.1,
                feather: 0.5,
                flow: 1.,
            });
            edges.matte = SubjectMatte::new(2, 1, vec![28, 211]);
        }
        let edit = panel.click(&mut sub, tr("Clear Strokes"));
        assert_eq!(edit.mask_commit, Some(tr("Clear Strokes")));
        assert!(sub.subject_edges().unwrap().settings.strokes.is_empty());
        assert!(sub.subject_edges().unwrap().matte.is_some());
        let edit = panel.click(&mut sub, tr("Clear"));
        assert_eq!(edit.mask_commit, Some(tr("AI Matting")));
        assert_eq!(sub.subject_edges(), Some(&SubjectEdges::default()));
        panel.click(&mut sub, tr("Refine Edge Brush"));
        assert_eq!(panel.tool, ActiveCanvasTool::PanZoom);
    }

    #[test]
    fn installed_matting_dispatches_the_exact_component_without_mutating_the_recipe() {
        if !ModelManager::onnx_feature_enabled() {
            return;
        }
        let mut panel = Inspector::default();
        let kind = AiModelKind::SubjectMatting;
        let dir = std::env::temp_dir().join(format!(
            "rawr_subject_ui_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
        ));
        std::fs::create_dir(&dir).unwrap();
        panel.state.model_manager = ModelManager::new(dir.clone());
        let file = panel.state.model_manager.model_path(kind);
        std::fs::write(&file, []).unwrap();
        panel.state.ensure_model_status_cache();
        // Rendering needs only the cached status, even if the file disappears.
        std::fs::remove_file(file).unwrap();
        std::fs::remove_dir(dir).unwrap();
        let mut sub = component();
        let action = panel.click(&mut sub, tr("- Exclude"));
        assert!(action.overlays_changed && !action.changed);
        assert_eq!(panel.state.active_submask, 1);
        assert_eq!(panel.overlays.selected_mask_overlay, Some(3));
        assert!(matches!(
            panel.tool,
            ActiveCanvasTool::MatteBackground { mask_idx: 3, .. }
        ));
        let edit = panel.click(&mut sub, tr("AI Matting"));
        assert_eq!(edit.run_matting, Some((3, 1)));
        assert_eq!(panel.tool, ActiveCanvasTool::PanZoom);
        assert_eq!(edit.download_ai_model, None);
        assert!(!edit.changed && !edit.committed);
        assert_eq!(sub, component());
    }

    #[test]
    fn matting_download_and_job_cancellation_are_separate_actions() {
        let mut panel = Inspector::default();
        let mut sub = component();
        let kind = AiModelKind::SubjectMatting;
        let tier = panel.state.model_manager.preferred_tier;
        if ModelManager::onnx_feature_enabled() {
            let edit = panel.click(
                &mut sub,
                &tr_format!("Download {0} (~{1} MB)", "ViTMatte", 104),
            );
            assert_eq!(edit.download_ai_model, Some((kind, tier)));
            assert_eq!(edit.run_matting, None);
        }
        panel.state.active_download = Some(DownloadProgress {
            kind,
            tier,
            denoise_model: None,
            bytes_downloaded: 2000,
            total_bytes: None,
        });
        let edit = panel.click(&mut sub, tr("Cancel"));
        assert!(edit.cancel_ai_download && !edit.cancel_ai_job);
        panel.state.active_download = None;
        panel.state.ai_busy_label = Some("ViTMatte".into());
        panel.state.ai_can_cancel = true;
        let edit = panel.click(&mut sub, tr("Cancel"));
        assert!(!edit.cancel_ai_download && edit.cancel_ai_job);
        assert_eq!(sub, component());
    }
}
