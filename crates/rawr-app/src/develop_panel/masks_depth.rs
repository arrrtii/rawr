//! Depth selection is independent of the mask's spatial feather and expansion.
use super::state::{ActiveCanvasTool, DevelopPanelOutput, DevelopPanelState};
use crate::i18n::tr;
use crate::theme;
use crate::widgets::{self, TrackStyle};
use egui::{Color32, Mesh, Stroke, Ui, pos2, vec2};
use rawr_core::{DepthSelection, SubMask};
use rawr_gpu::OverlayOptions;

pub(super) fn render_depth_controls(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    sub: &mut SubMask,
    (mask, index): (usize, usize),
    tool: &mut ActiveCanvasTool,
    overlays: &mut OverlayOptions,
    out: &mut DevelopPanelOutput,
) {
    let SubMask::Raster {
        width,
        height,
        alpha_r8,
        depth_selection,
        ..
    } = sub
    else {
        return;
    };
    let active = state.active_submask == index && *tool == ActiveCanvasTool::MaskDepth(mask);
    let controls = ui.vertical(|ui| {
        ui.horizontal(|ui| {
            if ui.selectable_label(active, tr("Depth Point")).clicked() {
                if active {
                    *tool = ActiveCanvasTool::PanZoom;
                } else {
                    state.active_submask = index;
                    *tool = ActiveCanvasTool::MaskDepth(mask);
                    overlays.selected_mask_overlay = Some(mask);
                    out.overlays_changed = true;
                }
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .add_enabled(
                        depth_selection.is_some(),
                        egui::Button::new(tr("Reset")).small(),
                    )
                    .clicked()
                {
                    *depth_selection = None;
                    out.changed = true;
                    out.committed = true;
                    out.mask_commit = Some(tr("Depth Point"));
                }
            });
        });
        let (_, strip) = ui.allocate_space(vec2(ui.available_width(), 16.));
        let defaults = DepthSelection::default();
        let enabled = depth_selection.is_some();
        let mut fallback = defaults;
        let selected = depth_selection.as_mut().unwrap_or(&mut fallback);
        ui.add_enabled_ui(enabled, |ui| {
            for (label, value, default) in [
                (tr("Depth Range"), &mut selected.range, defaults.range),
                (tr("Falloff"), &mut selected.falloff, defaults.falloff),
            ] {
                let mut pct = *value * 100.;
                let r = widgets::darkroom_slider(
                    ui,
                    label,
                    &mut pct,
                    0.0..=100.0,
                    default * 100.,
                    1,
                    "%",
                    TrackStyle::Neutral,
                );
                if r.changed {
                    *value = (pct / 100.).clamp(0., 1.);
                }
                if r.committed {
                    out.mask_commit = Some(label);
                }
                out.apply_slider(r);
            }
        });
        if ui.is_rect_visible(strip) {
            if let Some(depth) = *depth_selection
                && let Some(center) = sample_depth(alpha_r8, *width, *height, depth.bounded().point)
            {
                draw_depth_band(ui, strip, depth.bounded(), center);
            } else {
                let hint = if *tool == ActiveCanvasTool::MaskDepth(mask)
                    && state.active_submask == index
                {
                    tr("Click or drag on the photo").to_owned()
                } else {
                    tr_format!(
                        "Semantic raster mask | {0}x{1} (GPU bilinear)",
                        width,
                        height
                    )
                };
                widgets::paint_label(
                    ui.painter(),
                    strip,
                    egui::Align2::LEFT_CENTER,
                    &hint,
                    11.,
                    theme::TEXT_MUTED,
                );
            }
        }
    });
    if std::mem::take(&mut state.reveal_depth_controls) && active {
        ui.scroll_to_rect(controls.response.rect.expand(12.), None);
    }
}

/// The strip only needs four source texels. The rendered mask samples the
/// uploaded texture directly and never waits for a CPU readback.
fn sample_depth(alpha: &[u8], width: u32, height: u32, point: [f32; 2]) -> Option<f32> {
    let (w, h) = (width as usize, height as usize);
    if w == 0 || h == 0 || alpha.len() < w.checked_mul(h)? {
        return None;
    }
    let axis = |uv: f32, size: usize| {
        let p = (uv * size as f32 - 0.5).clamp(0., (size - 1) as f32);
        let a = (p as usize).min(size - 1);
        (a, (a + 1).min(size - 1), p.fract())
    };
    let (x0, x1, fx) = axis(point[0], w);
    let (y0, y1, fy) = axis(point[1], h);
    let row = |y: usize| {
        egui::lerp(
            f32::from(alpha[y * w + x0])..=f32::from(alpha[y * w + x1]),
            fx,
        )
    };
    Some(egui::lerp(row(y0)..=row(y1), fy) / 255.)
}

fn draw_depth_band(ui: &Ui, strip: egui::Rect, depth: DepthSelection, center: f32) {
    let track = strip.shrink2(vec2(2., 4.));
    let x = |v: f32| egui::lerp(track.x_range(), v.clamp(0., 1.));
    let mut mesh = Mesh::default();
    let accent = theme::appearance(ui).accent();
    let lo = center - depth.range;
    let hi = center + depth.range;
    // Keep the linear depth scale visible under the fully selected band and
    // fade its highlight over the two falloff regions.
    for (i, (v, strength)) in [
        (0., 0.),
        (lo - depth.falloff, 0.),
        (lo, 1.),
        (hi, 1.),
        (hi + depth.falloff, 0.),
        (1., 0.),
    ]
    .into_iter()
    .enumerate()
    {
        let v = v.clamp(0., 1.);
        let gray = Color32::from_gray((32. + 200. * v) as u8);
        let color = widgets::lerp_color(gray, accent, strength * 0.80);
        mesh.colored_vertex(pos2(x(v), track.top()), color);
        mesh.colored_vertex(pos2(x(v), track.bottom()), color);
        if i > 0 {
            let n = 2 * i as u32;
            mesh.add_triangle(n - 2, n - 1, n);
            mesh.add_triangle(n, n - 1, n + 1);
        }
    }
    ui.painter().add(egui::Shape::mesh(mesh));
    for (width, color) in [(3.5, Color32::BLACK), (1.5, Color32::WHITE)] {
        ui.painter().vline(
            x(center),
            strip.shrink(1.).y_range(),
            Stroke::new(width, color),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Event, Modifiers, PointerButton, Pos2, RawInput, Rect};
    use rawr_core::{AiMaskSource, MaskCombineOp};

    #[test]
    fn strip_samples_texel_centers_and_clamps_at_edges() {
        let map = [0, 100, 100, 200];
        assert_eq!(sample_depth(&map, 2, 2, [0.0, 0.0]), Some(0.));
        assert_eq!(sample_depth(&map, 2, 2, [0.5, 0.5]), Some(100. / 255.));
        assert_eq!(sample_depth(&map, 2, 2, [1.0, 1.0]), Some(200. / 255.));
        assert_eq!(sample_depth(&map, 3, 2, [0.5, 0.5]), None);
    }

    #[test]
    fn depth_controls_rearm_the_selected_component_and_reset_only_the_band() {
        let ctx = egui::Context::default();
        let mut state = DevelopPanelState::default();
        let mut tool = ActiveCanvasTool::PanZoom;
        let mut overlays = OverlayOptions::default();
        let mut sub = SubMask::Raster {
            label: "Depth".to_owned(),
            source: Some(AiMaskSource::Target {
                target_id: "depth".to_owned(),
            }),
            width: 2,
            height: 1,
            alpha_r8: vec![0, 255],
            op: MaskCombineOp::Subtract,
            subject_edges: None,
            depth_selection: None,
        };
        let original = sub.clone();
        let mut frame = |sub: &mut SubMask, click: Option<Pos2>| {
            let mut input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(312., 250.))),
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
            let mut output = ctx.run_ui(input, |ui| {
                render_depth_controls(
                    ui,
                    &mut state,
                    sub,
                    (3, 1),
                    &mut tool,
                    &mut overlays,
                    &mut out,
                );
            });
            output.textures_delta.clear();
            (
                output,
                out,
                tool,
                state.active_submask,
                overlays.selected_mask_overlay,
            )
        };
        let center = |output: &egui::FullOutput, label: &str| {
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
        };
        let (output, ..) = frame(&mut sub, None);
        let pin = center(&output, tr("Depth Point"));
        let (_, edit, active, index, overlay) = frame(&mut sub, Some(pin));
        assert!(edit.overlays_changed && !edit.changed && !edit.committed);
        assert_eq!(
            (active, index, overlay),
            (ActiveCanvasTool::MaskDepth(3), 1, Some(3))
        );
        assert_eq!(sub, original);
        let point = [0.35, 0.75];
        if let SubMask::Raster {
            depth_selection, ..
        } = &mut sub
        {
            *depth_selection = Some(DepthSelection {
                point,
                ..Default::default()
            });
        }
        let (output, ..) = frame(&mut sub, None);
        for (x, label) in [(150., tr("Depth Range")), (200., tr("Falloff"))] {
            let pos = pos2(x, center(&output, label).y);
            let (_, edit, ..) = frame(&mut sub, Some(pos));
            assert!(edit.changed && edit.committed);
            assert_eq!(edit.mask_commit, Some(label));
        }
        let selected = sub.depth_selection().unwrap();
        assert_eq!(selected.point, point);
        assert!(selected.range > 0.2 && selected.falloff > 0.5);
        let (_, edit, ..) = frame(&mut sub, Some(center(&output, tr("Reset"))));
        assert!(edit.changed && edit.committed);
        assert_eq!(edit.mask_commit, Some(tr("Depth Point")));
        assert_eq!(sub, original);
    }
}
