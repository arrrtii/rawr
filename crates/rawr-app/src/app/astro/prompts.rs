//! Short, contextual prompts. The editor itself is always a central workspace.
use super::{Astro, Context, Output, PathBuf, RawrApp, Session, View};
use crate::{i18n::tr, library_view::WorkspaceMode};
use egui::{Button, Id, Ui};

pub(super) enum Dialog {
    Clear,
    Load(PathBuf),
    Exit,
    Export,
}

#[derive(Default, PartialEq)]
enum Choice {
    #[default]
    Wait,
    Cancel,
    Confirm,
    Return,
    Save(Output),
}

impl Session {
    pub(super) fn dirty(&self) -> bool {
        self.clean != self.recipe || self.stroke.is_some()
    }

    fn export_options(&self, ui: &mut Ui) -> Choice {
        ui.heading(tr("Export Astro"));
        if self.review.is_none() {
            ui.label(tr(
                "Add your lights and inspect the frames before exporting.",
            ));
            return Choice::Wait;
        }
        let mut choice = Choice::Wait;
        let ready = self.result_ready();
        if self.view != View::Result {
            if ui.button(tr("Switch to Result")).clicked() {
                choice = Choice::Return;
            }
        } else if !ready {
            ui.label(tr(
                "Wait for the result preview and check any failed matches.",
            ));
        }
        ui.small(tr(
            "Outputs are saved as new files beside the reference frame.",
        ));
        ui.separator();
        for (kind, title, help) in [
            (
                Output::Master,
                "Save linear master",
                "32-bit FITS before tone, masks and painted patches.",
            ),
            (
                Output::Fits,
                "Save edited FITS",
                "32-bit FITS with your adjustments.",
            ),
            (
                Output::Dng,
                "Save Linear DNG",
                "16-bit DNG with your adjustments.",
            ),
            (
                Output::Tiff,
                "Save 16-bit TIFF",
                "16-bit sRGB TIFF with your adjustments.",
            ),
            (
                Output::Starless,
                "Save starless FITS",
                "Reconstructed sky and foreground.",
            ),
            (
                Output::Stars,
                "Save stars FITS",
                "Signed layer to add to the starless image.",
            ),
        ] {
            if kind == Output::Master && !self.master_available() {
                continue;
            }
            if ui.add_enabled(ready, Button::new(tr(title))).clicked() {
                choice = Choice::Save(kind);
            }
            ui.small(tr(help));
        }
        ui.separator();
        if ui
            .add_enabled(
                self.saving.is_none()
                    && self.running.is_none()
                    && !self.solving
                    && self.stroke.is_none(),
                Button::new(tr("Save setup")),
            )
            .clicked()
        {
            choice = Choice::Save(Output::Setup);
        }
        ui.small(tr(
            "Keep the editable sequence in a separate .rawrastro file.",
        ));
        choice
    }
}

impl Astro {
    pub(in crate::app) fn confirm_exit(&mut self) -> bool {
        if self
            .session
            .as_ref()
            .is_some_and(|s| s.saving.is_some() || s.dirty())
        {
            self.dialog = Some(Dialog::Exit);
            true
        } else {
            false
        }
    }

    pub(in crate::app) fn dialog_open(&self) -> bool {
        self.dialog.is_some()
    }

    pub(in crate::app) fn dismiss(&mut self) {
        self.dialog = None;
    }
}

fn discard_prompt(ui: &mut Ui, dialog: &Dialog, saving: bool) -> Choice {
    let (heading, confirm) = match dialog {
        Dialog::Clear => ("Clear this Astro sequence?", "Clear list"),
        Dialog::Load(_) => ("Replace the current Astro setup?", "Load setup"),
        Dialog::Exit if saving => ("An Astro save is in progress.", "Stop saving and quit"),
        Dialog::Exit => ("Quit with unsaved Astro changes?", "Discard and quit"),
        Dialog::Export => return Choice::Wait,
    };
    ui.heading(tr(heading));
    ui.label(tr("Unsaved setup changes will be lost. Originals and previously saved files will stay intact."));
    if matches!(dialog, Dialog::Exit) && ui.button(tr("Return to Astro")).clicked() {
        return Choice::Return;
    }
    if ui.button(tr(confirm)).clicked() {
        return Choice::Confirm;
    }
    Choice::Wait
}

impl RawrApp {
    pub(in crate::app) fn astro_dialog(&mut self, ctx: &Context) {
        let Some(dialog) = self.astro.dialog.take() else {
            return;
        };
        let Some(s) = self.astro.session.as_ref() else {
            return;
        };
        let modal = egui::Modal::new(Id::unique("astro-page-action")).show(ctx, |ui| {
            ui.set_width((ctx.content_rect().width() - 60.).clamp(240., 360.));
            egui::ScrollArea::vertical()
                .max_height((ctx.content_rect().height() - 80.).max(100.))
                .show(ui, |ui| {
                    let mut choice = if matches!(dialog, Dialog::Export) {
                        s.export_options(ui)
                    } else {
                        discard_prompt(ui, &dialog, s.saving.is_some())
                    };
                    if ui.button(tr("Cancel")).clicked() {
                        choice = Choice::Cancel;
                    }
                    choice
                })
                .inner
        });
        if modal.should_close() {
            return;
        }
        match modal.inner {
            Choice::Wait => {
                self.astro.dialog = Some(dialog);
                return;
            }
            Choice::Cancel => (),
            Choice::Confirm => match dialog {
                Dialog::Clear => self.astro.session = Some(Box::new(Session::new(self, vec![]))),
                Dialog::Load(path) => {
                    if let Some(mut s) = self.astro.session.take() {
                        s.start(self, ctx, Some(path));
                        self.astro.session = Some(s);
                    }
                }
                Dialog::Exit => {
                    if self.flush_active_photo_edits_before_transition() {
                        self.astro = Default::default();
                        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                    }
                }
                Dialog::Export => (),
            },
            Choice::Return if matches!(dialog, Dialog::Exit) => {
                self.set_mode(WorkspaceMode::Astro, ctx)
            }
            Choice::Return => {
                if let Some(s) = &mut self.astro.session {
                    s.stop_blink();
                    s.pick = None;
                    s.sampling = false;
                    s.view = View::Result;
                }
            }
            Choice::Save(kind) => {
                if let Some(s) = &mut self.astro.session {
                    s.save(kind);
                }
            }
        }
        ctx.request_repaint();
    }
}
