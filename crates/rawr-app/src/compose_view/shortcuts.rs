use super::{ComposeTool, ComposeWorkspaceState};
use crate::i18n::tr;
use egui::{Key, Vec2};
use rawr_core::VectorPath;
use rawr_gpu::SelectionState;

impl ComposeWorkspaceState {
    pub(super) fn handle_keyboard_shortcuts(&mut self, ctx: &egui::Context) {
        if self.modal_open
            || ctx.egui_wants_keyboard_input()
            || egui::Popup::is_id_open(ctx, super::eyedropper::picker_id())
        {
            return;
        }
        let now = ctx.input(|i| i.time);
        if let Some((prior, held, start)) = self.held_tool
            && !ctx.input(|i| i.key_down(held.key()) || i.pointer.any_down())
        {
            if now - start >= 0.28 && self.active_tool == held {
                self.active_tool = prior;
            }
            self.held_tool = None;
        }
        let mut do_undo = false;
        let mut do_redo = false;
        let mut do_deselect = false;
        let mut do_select_all = false;
        let mut do_invert_sel = false;
        let mut do_layer_via_copy = false;
        let mut do_layer_via_cut = false;
        let mut do_stamp_visible = false;
        let mut do_delete_key = false;
        let mut do_backspace_key = false;
        let mut do_enter_key = false;
        let mut do_swap_fg_bg = false;
        let mut do_reset_bw = false;
        let mut next_tool: Option<ComposeTool> = None;
        let mut toggle_before = false;
        let mut fit_view = false;
        let mut one_to_one = false;
        let mut escape_pressed = false;
        let mut radius_delta: f32 = 0.0;

        ctx.input(|i| {
            let cmd = i.modifiers.command || i.modifiers.ctrl;
            let alt = i.modifiers.alt;
            let shift = i.modifiers.shift;

            if cmd && alt && shift && i.key_pressed(Key::E) {
                do_stamp_visible = true;
                return;
            }
            if cmd && i.key_pressed(Key::Z) {
                if shift {
                    do_redo = true;
                } else {
                    do_undo = true;
                }
                return;
            }
            if cmd && i.key_pressed(Key::Y) {
                do_redo = true;
                return;
            }
            if cmd && i.key_pressed(Key::D) {
                do_deselect = true;
                return;
            }
            if cmd && i.key_pressed(Key::A) {
                do_select_all = true;
                return;
            }
            if cmd && shift && i.key_pressed(Key::I) {
                do_invert_sel = true;
                return;
            }
            if cmd && i.key_pressed(Key::J) {
                if shift {
                    do_layer_via_cut = true;
                } else {
                    do_layer_via_copy = true;
                }
                return;
            }
            if i.key_pressed(Key::Escape) {
                escape_pressed = true;
            }
            if i.key_pressed(Key::Delete) {
                do_delete_key = true;
            }
            if i.key_pressed(Key::Backspace) {
                do_backspace_key = true;
            }
            if i.key_pressed(Key::Enter) {
                do_enter_key = true;
            }
            if !cmd && !alt {
                if i.key_pressed(Key::X) {
                    do_swap_fg_bg = true;
                } else if i.key_pressed(Key::D) {
                    do_reset_bw = true;
                } else {
                    for tool in ComposeTool::ALL {
                        if i.key_pressed(tool.key()) && tool != self.active_tool {
                            next_tool = Some(tool);
                            break;
                        }
                    }
                }
                if i.key_pressed(Key::Backslash) {
                    toggle_before = true;
                }
                if i.key_pressed(Key::Num0) {
                    fit_view = true;
                }
                if i.key_pressed(Key::Num1) {
                    one_to_one = true;
                }
                if i.key_pressed(Key::OpenBracket) {
                    radius_delta = -0.01;
                }
                if i.key_pressed(Key::CloseBracket) {
                    radius_delta = 0.01;
                }
            }
        });

        if do_stamp_visible {
            self.stamp_visible();
        }
        if do_undo {
            self.undo();
        }
        if do_redo {
            self.redo();
        }
        if do_deselect {
            self.clear_selection();
        }
        if do_select_all && self.base_width > 0 && self.base_height > 0 {
            let (bw, bh) = self.base_dims();
            self.selection_raw = Some(SelectionState::all(bw, bh));
            self.recompute_refined_selection();
        }
        if do_invert_sel && let Some(raw) = &mut self.selection_raw {
            raw.invert();
            self.recompute_refined_selection();
        }
        if do_layer_via_copy {
            self.layer_via_copy();
        }
        if do_layer_via_cut {
            self.layer_via_cut();
        }
        if do_swap_fg_bg {
            std::mem::swap(&mut self.fg_color, &mut self.bg_color);
        }
        if do_reset_bw {
            self.fg_color = [0.0, 0.0, 0.0, 1.0];
            self.bg_color = [1.0, 1.0, 1.0, 1.0];
        }
        if let Some(tool) = next_tool {
            self.held_tool = Some((self.active_tool, tool, now));
            self.active_tool = tool;
        }
        if toggle_before {
            self.show_before_raw = !self.show_before_raw;
            self.tex_dirty = true;
            self.quick_mask_dirty = true;
        }
        if fit_view {
            self.zoom = 1.0;
            self.pan = Vec2::ZERO;
        }
        if one_to_one {
            self.zoom_to_one_to_one();
        }
        if do_enter_key {
            match self.active_tool {
                ComposeTool::PolyLasso => {
                    if self.active_poly_lasso.len() >= 3 {
                        let (bw, bh) = self.base_dims();
                        let poly = std::mem::take(&mut self.active_poly_lasso);
                        let cand = SelectionState::from_lasso(bw, bh, &poly);
                        self.apply_selection_candidate(cand);
                        self.status_note = Some(tr("Polygonal Lasso selection updated").to_owned());
                    }
                }
                ComposeTool::PenPath => {
                    if self.active_pen_path.anchors.len() >= 3 {
                        self.active_pen_path.closed = true;
                        self.status_note = Some(tr("Closed Pen Bezier path").to_owned());
                    }
                }
                ComposeTool::Crop => {
                    self.apply_crop_draft();
                }
                _ => {}
            }
        }
        if do_backspace_key {
            if self.active_tool == ComposeTool::PolyLasso && !self.active_poly_lasso.is_empty() {
                self.active_poly_lasso.pop();
            } else if self.active_tool == ComposeTool::PenPath
                && !self.active_pen_path.anchors.is_empty()
            {
                if self.active_pen_path.closed {
                    self.active_pen_path.closed = false;
                } else {
                    self.active_pen_path.anchors.pop();
                }
            } else {
                self.clear_selected_layer_or_selection();
            }
        } else if do_delete_key {
            self.clear_selected_layer_or_selection();
        }
        if escape_pressed {
            self.clear_transient_gestures();
            if self.active_tool == ComposeTool::PenPath {
                self.active_pen_path = VectorPath::default();
            }
        }
        if radius_delta.abs() > 0.0 {
            if self.active_tool == ComposeTool::Liquify {
                self.liquify_radius_uv = (self.liquify_radius_uv + radius_delta).clamp(0.01, 0.35);
            } else {
                self.brush_radius_uv = (self.brush_radius_uv + radius_delta).clamp(0.005, 0.25);
            }
        }
    }
}
