//! Entry points shared by the Library, Develop and the platform menus.
use super::RawrApp;
use crate::{i18n::tr, library_view::WorkspaceMode};
use egui::{Button, Context, Ui};

impl RawrApp {
    pub(super) fn workflow_panel_open(&self) -> bool {
        self.time_brush.is_open()
            || self.smart_fusion.is_open()
            || self.portable_shoot.is_open()
            || self.client_review.is_open()
            || self.history_branches.is_open()
            || self.sensor_dust.is_open()
            || self.follow_subject.is_open()
            || self.atmosphere.is_open()
            || self.object_edit.is_open()
    }

    pub(super) fn cancel_workflow_panels(&mut self) {
        if self.time_brush.is_open() {
            self.time_brush.cancel();
        }
        if self.smart_fusion.is_open() {
            self.smart_fusion.cancel();
        }
        if self.portable_shoot.is_open() {
            self.portable_shoot.cancel();
        }
        if self.client_review.is_open() {
            self.client_review.cancel();
        }
        if self.history_branches.is_open() {
            self.history_branches.cancel();
        }
        if self.sensor_dust.is_open() {
            self.sensor_dust.cancel();
        }
        if self.follow_subject.is_open() {
            self.follow_subject.cancel();
        }
        if self.atmosphere.is_open() {
            self.atmosphere.cancel();
        }
        if self.object_edit.is_open() {
            self.object_edit.cancel();
        }
    }

    pub(super) fn show_workflow_panel(&mut self, ctx: &Context) {
        self.poll_branch_save(false);
        if self.time_brush.is_open() {
            self.show_time_brush(ctx);
        } else if self.smart_fusion.is_open() {
            self.show_smart_fusion(ctx);
        } else if self.portable_shoot.is_open() {
            self.show_portable_shoot(ctx);
        } else if self.client_review.is_open() {
            self.show_client_review(ctx);
        } else if self.history_branches.is_open() {
            self.show_history_branches(ctx);
        } else if self.sensor_dust.is_open() {
            self.show_sensor_dust(ctx);
        } else if self.follow_subject.is_open() {
            self.show_follow_subject(ctx);
        } else if self.atmosphere.is_open() {
            self.show_atmosphere(ctx);
        } else if self.object_edit.is_open() {
            self.show_object_edit(ctx);
        }
    }

    pub(super) fn project_tools_menu(&mut self, ui: &mut Ui) {
        if ui.button(tr("Astro workspace…")).clicked() {
            ui.close();
            self.open_astro(ui.ctx());
        }
        if ui.button(tr("Portable Shoot…")).clicked() {
            ui.close();
            self.open_portable_shoot(ui.ctx());
        }
        if ui.button(tr("Client Review…")).clicked() {
            ui.close();
            self.open_client_review(ui.ctx());
        }
    }

    pub(super) fn selection_tools_menu(&mut self, ui: &mut Ui) {
        let n = self.selected_paths.len();
        let selection = n >= 2 && self.selected.is_some();
        ui.separator();
        if ui
            .add_enabled(selection, Button::new(tr("Follow Subject")))
            .on_disabled_hover_text(tr("Select two or more photos to compare."))
            .clicked()
        {
            ui.close();
            self.open_follow_subject(ui.ctx());
        }
        if ui
            .add_enabled(selection && n <= 16, Button::new(tr("Time Brush")))
            .on_disabled_hover_text(tr("Select 2–16 stills from the same burst."))
            .clicked()
        {
            ui.close();
            self.open_time_brush(ui.ctx());
        }
        if ui
            .add_enabled(
                selection && n <= rawr_merge::fusion::MAX_FRAMES,
                Button::new(tr("Smart RAW Fusion")),
            )
            .on_disabled_hover_text(tr("Select 2–32 exposures of the same scene."))
            .clicked()
        {
            ui.close();
            self.open_smart_fusion(ui.ctx());
        }
        if ui
            .add_enabled(
                self.selected.is_some(),
                Button::new(tr("Sensor Dust Removal")),
            )
            .on_disabled_hover_text(tr("Select photos from one camera."))
            .clicked()
        {
            ui.close();
            self.open_sensor_dust(ui.ctx());
        }
    }

    pub(super) fn workflow_view_menu(&mut self, ui: &mut Ui) {
        match self.mode {
            WorkspaceMode::Develop => {
                ui.add_enabled_ui(self.decoded.is_some(), |ui| {
                    if ui
                        .add(Button::new(tr("Edit Object")).shortcut_text("Shift+E"))
                        .clicked()
                    {
                        ui.close();
                        self.open_object_edit(ui.ctx(), false);
                    }
                    if ui.button(tr("Replace Color")).clicked() {
                        ui.close();
                        self.open_object_edit(ui.ctx(), true);
                    }
                    if ui.button(tr("Depth-Aware Atmosphere")).clicked() {
                        ui.close();
                        self.open_atmosphere(ui.ctx());
                    }
                    if ui.button(tr("History Branches")).clicked() {
                        ui.close();
                        self.open_history_branches(ui.ctx());
                    }
                });
                ui.separator();
            }
            WorkspaceMode::Compare | WorkspaceMode::Survey => {
                if ui.button(tr("Follow Subject")).clicked() {
                    ui.close();
                    self.open_follow_subject(ui.ctx());
                }
            }
            _ => {}
        }
    }
}
