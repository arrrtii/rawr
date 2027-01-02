use super::{ComposeWorkspaceState, raster_ops::f32_to_u8};
use crate::i18n::tr;
use crate::widgets::eyedropper::{self, Pixels, SampleArea};
use egui::{PointerButton, Popup, Rect, Response, Ui, ecolor::Hsva};

pub(super) fn picker_id() -> egui::Id {
    egui::Id::unique("compose_eyedropper_picker")
}

/// Compose paints normalized sRGB bytes. Keep foreground and background swatches
/// in that same space instead of interpreting them as linear-light floats.
pub(super) fn edit_paint_color(ui: &mut Ui, color: &mut [f32; 4]) -> Response {
    let mut bytes = color.map(f32_to_u8);
    let response = ui.color_edit_button_srgba_unmultiplied(&mut bytes);
    if response.changed() {
        *color = bytes.map(|v| f32::from(v) / 255.);
    }
    response
}

impl ComposeWorkspaceState {
    fn eyedropper_pixels(&self, uv: [f32; 2]) -> Option<Pixels> {
        let (w, h, data) = self.preview_pixels()?;
        let axis = |v: f32, len: usize| -> [usize; 9] {
            let center = ((v * len as f32) as usize).min(len - 1);
            std::array::from_fn(|i| (center + i).saturating_sub(4).min(len - 1))
        };
        let xs = axis(uv[0], w);
        Some(axis(uv[1], h).map(|y| {
            xs.map(|x| {
                let i = (y * w + x) * 4;
                [data[i], data[i + 1], data[i + 2], data[i + 3]]
            })
        }))
    }

    fn set_sampled_color(&mut self, rgba: [u8; 4]) {
        self.fg_color = rgba.map(|v| f32::from(v) / 255.);
        self.status_note = Some(tr_format!(
            "Sampled RGB({0},{1},{2})",
            rgba[0],
            rgba[1],
            rgba[2]
        ));
    }

    pub(super) fn handle_eyedropper(&mut self, response: &Response, image: Rect, canvas: Rect) {
        let ctx = &response.ctx;
        if self.modal_open {
            return;
        }
        let id = picker_id();
        let mut open = None;
        if !Popup::is_any_open(ctx)
            && let Some(pos) = response
                .hover_pos()
                .or_else(|| response.interact_pointer_pos())
            && canvas.contains(pos)
            && image.contains(pos)
            && let Some(pixels) = self.eyedropper_pixels(Self::screen_to_uv(pos, image))
        {
            ctx.set_cursor_icon(egui::CursorIcon::Crosshair);
            let rgba = pixels[4][4];
            if response.secondary_clicked() {
                ctx.data_mut(|d| d.insert_temp(id, Hsva::from_srgba_unmultiplied(rgba)));
                open = Some(egui::SetOpenCommand::Bool(true));
            } else {
                if response.clicked_by(PointerButton::Primary)
                    || response.dragged_by(PointerButton::Primary)
                {
                    self.set_sampled_color(rgba);
                }
                eyedropper::paint(ctx, pos, rgba, Some(&pixels), SampleArea::Pixel);
            }
        }

        // Pin the editor at the sampled position so it stays put as the pointer
        // moves into it. Only Apply commits the draft to the foreground color.
        Popup::from_response(response)
            .id(id)
            .at_pointer_fixed()
            .gap(12.)
            .open_memory(open)
            .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
            .show(|ui| {
                let Some(mut color) = ctx.data(|d| d.get_temp::<Hsva>(id)) else {
                    ui.close();
                    return;
                };
                ui.set_width(256.);
                ui.spacing_mut().slider_width = 256.;
                if egui::color_picker::color_picker_hsva_2d(
                    ui,
                    &mut color,
                    egui::color_picker::Alpha::OnlyBlend,
                ) {
                    ctx.data_mut(|d| d.insert_temp(id, color));
                }
                ui.horizontal(|ui| {
                    let rgba = color.to_srgba_unmultiplied();
                    let hex = eyedropper::hex_color(rgba);
                    if ui
                        .button(egui::RichText::new(&hex).monospace())
                        .on_hover_text(tr("Copy"))
                        .clicked()
                    {
                        ui.copy_text(hex);
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button(tr("Apply")).clicked() {
                            self.set_sampled_color(rgba);
                            ui.close();
                        }
                        if ui.button(tr("Cancel")).clicked() {
                            ui.close();
                        }
                    });
                });
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compose_view::ComposeTool;
    use egui::{Context, Event, Key, Modifiers, Pos2, RawInput, Shape, pos2, vec2};

    #[test]
    fn eyedropper_uses_displayed_raster_including_before_and_edges() {
        let mut state = ComposeWorkspaceState::new();
        state.set_base_rgba8(2, 1, vec![7, 11, 42, 0, 0, 255, 0, 170], None, 1);
        state.last_composite_width = 1;
        state.last_composite_height = 1;
        state.last_composite_rgba8 = vec![255, 0, 0, 255];
        assert_eq!(
            state.eyedropper_pixels([1., 1.]).unwrap(),
            [[[255, 0, 0, 255]; 9]; 9]
        );
        state.show_before_raw = true;
        let pixels = state.eyedropper_pixels([1., 1.]).unwrap();
        assert_eq!(pixels[4][4], [0, 255, 0, 170]);
        assert_eq!(pixels[8][8], pixels[4][4]);
        assert_eq!(pixels[0][3], [7, 11, 42, 0]);
        state.base_rgba8 = Default::default();
        assert!(state.eyedropper_pixels([0., 0.]).is_none());
    }

    #[test]
    fn eyedropper_hover_click_drag_and_pinned_picker_preserve_foreground_until_commit() {
        let ctx = Context::default();
        crate::theme::apply_darkroom_theme(&ctx);
        let mut state = ComposeWorkspaceState::new();
        state.set_base_rgba8(2, 1, vec![42, 86, 124, 255, 4, 17, 200, 128], None, 1);
        state.show_rulers = false;
        state.active_tool = ComposeTool::Eyedropper;
        state.upload_preview_texture(&ctx);
        let copied = std::cell::RefCell::new(None);
        let frame = |state: &mut ComposeWorkspaceState, events| {
            let input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(800., 600.))),
                events,
                ..Default::default()
            };
            let mut out = ctx.run_ui(input, |ui| state.render_center_canvas(&ctx, ui, None));
            out.textures_delta.clear();
            for cmd in out.platform_output.commands {
                if let egui::OutputCommand::CopyText(text) = cmd {
                    *copied.borrow_mut() = Some(text);
                }
            }
            out.shapes
                .into_iter()
                .filter_map(|s| match s.shape {
                    Shape::Text(t) => {
                        Some((t.galley.text().to_owned(), t.pos + t.galley.size() * 0.5))
                    }
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        let button = |pos, button, pressed| Event::PointerButton {
            pos,
            button,
            pressed,
            modifiers: Modifiers::NONE,
        };
        let click = |state: &mut ComposeWorkspaceState, pos, which| {
            frame(
                state,
                vec![Event::PointerMoved(pos), button(pos, which, true)],
            );
            frame(state, vec![button(pos, which, false)]);
        };
        let left = pos2(220., 180.);
        let right = pos2(570., 180.);
        let initial = state.fg_color;
        frame(&mut state, vec![]);
        let hover = frame(&mut state, vec![Event::PointerMoved(left)]);
        assert!(hover.iter().any(|(s, _)| s == "#2A567C"), "{hover:?}");
        assert_eq!(state.fg_color, initial);

        click(&mut state, left, PointerButton::Primary);
        assert_eq!(state.fg_color.map(f32_to_u8), [42, 86, 124, 255]);
        frame(&mut state, vec![button(left, PointerButton::Primary, true)]);
        let drag = frame(&mut state, vec![Event::PointerMoved(right)]);
        assert!(drag.iter().any(|(s, _)| s == "#0411C880"));
        frame(
            &mut state,
            vec![button(right, PointerButton::Primary, false)],
        );
        assert_eq!(state.fg_color.map(f32_to_u8), [4, 17, 200, 128]);

        let saved = state.fg_color;
        let blank = pos2(200., 20.);
        click(&mut state, blank, PointerButton::Primary);
        assert_eq!(state.fg_color, saved);
        click(&mut state, left, PointerButton::Secondary);
        assert!(Popup::is_any_open(&ctx));
        frame(
            &mut state,
            vec![Event::Key {
                key: Key::Escape,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: Modifiers::NONE,
            }],
        );
        assert!(!Popup::is_any_open(&ctx));
        assert_eq!(state.fg_color, saved);

        click(&mut state, left, PointerButton::Secondary);
        let picker = frame(&mut state, vec![Event::PointerMoved(right)]);
        assert!(!picker.iter().any(|(s, _)| s == "#0411C880"));
        let apply = picker.iter().find(|(s, _)| s == tr("Apply")).unwrap().1;
        let copy = picker.iter().find(|(s, _)| s == "#2A567C").unwrap().1;
        assert!(
            (apply.x - copy.x).abs() <= 256.,
            "picker is wider than its controls"
        );
        click(&mut state, copy, PointerButton::Primary);
        assert!(Popup::is_any_open(&ctx));
        assert_eq!(copied.borrow().as_deref(), Some("#2A567C"));
        assert_eq!(state.fg_color, saved);
        click(&mut state, apply, PointerButton::Primary);
        assert!(!Popup::is_any_open(&ctx));
        assert_eq!(state.fg_color.map(f32_to_u8), [42, 86, 124, 255]);
    }
}
