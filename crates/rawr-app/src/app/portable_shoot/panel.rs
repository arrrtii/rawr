use super::review::{Choice, Review, Snapshot, Status};
use super::{PortableShoot, Progress, archive, package};
use crate::i18n::tr;
use egui::{Button, Context, TextureHandle, Ui};
use std::sync::atomic::Ordering;

#[derive(Clone, Copy)]
pub(super) enum Action {
    None,
    Close,
    Pack,
    Extract,
    Open,
    Return,
    Review,
    Compare,
    Apply,
    Send,
}

fn progress(ui: &mut Ui, title: &str, p: &Progress) {
    let n = p.total.load(Ordering::Relaxed);
    let done = p.done.load(Ordering::Relaxed);
    ui.horizontal(|ui| {
        ui.spinner();
        ui.label(title);
        if n > 0 {
            ui.weak(format!("{done} / {n}"));
        }
    });
    if n > 0 {
        ui.add(egui::ProgressBar::new(done as f32 / n as f32));
    }
}

impl PortableShoot {
    pub(super) fn show(&mut self, ctx: &Context) -> Action {
        let modal = egui::Modal::new(egui::Id::unique("portable-shoot")).show(ctx, |ui| {
            let review = self.review.is_some();
            let max = if review { 760. } else { 480. };
            ui.set_width((ctx.content_rect().width() - 60.).clamp(280., max));
            ui.heading(tr("Portable Shoot"));
            ui.separator();
            let busy = self.job.is_some() || self.applying.is_some();
            let mut action = egui::ScrollArea::vertical()
                .max_height((ctx.content_rect().height() - 190.).max(120.))
                .show(ui, |ui| {
                    if let Some(e) = &self.error {
                        ui.colored_label(ui.visuals().error_fg_color, e);
                    }
                    ui.add_enabled_ui(!busy, |ui| self.page(ui)).inner
                })
                .inner;
            if let Some(job) = &self.job {
                progress(ui, &job.title, &job.progress);
            }
            if let Some(p) = &self.applying {
                progress(ui, tr("Applying reviewed changes"), p);
                ui.weak(tr("Stopping keeps changes already saved."));
            }
            ui.separator();
            ui.horizontal(|ui| {
                if ui
                    .button(if busy { tr("Stop") } else { tr("Close") })
                    .clicked()
                {
                    action = Action::Close;
                }
                if !busy
                    && (self.saved.is_some() || self.extracted.is_some() || review)
                    && ui.button(tr("Back")).clicked()
                {
                    self.review = None;
                    self.previews = None;
                    self.saved = None;
                    self.extracted = None;
                    self.error = None;
                    self.sent = false;
                }
            });
            action
        });
        if modal.should_close() {
            Action::Close
        } else {
            modal.inner
        }
    }

    fn page(&mut self, ui: &mut Ui) -> Action {
        if let Some(review) = &mut self.review {
            return review_page(ui, review, &mut self.previews);
        }
        if let Some(saved) = &self.saved {
            ui.strong(tr("Package saved"));
            ui.label(saved.path.display().to_string());
            ui.weak(tr("Move the file to your other computer, or send it directly using Tailscale on both devices."));
            ui.separator();
            ui.label(tr("Tailscale device name"));
            if ui.text_edit_singleline(&mut self.device).changed() {
                self.sent = false;
            }
            if ui
                .add_enabled(
                    package::valid_device(self.device.trim()) && !self.sent,
                    Button::new(tr("Send via Tailscale")),
                )
                .clicked()
            {
                return Action::Send;
            }
            if self.sent {
                ui.label(tr("Sent. Accept the file on the destination device."));
            }
            return Action::None;
        }
        if let Some(folder) = &self.extracted {
            ui.strong(tr("Working folder ready"));
            ui.label(folder.display().to_string());
            ui.label(tr("Edit these previews as usual. Keep their names and sidecars together, then choose Return edits from this folder."));
            ui.weak(tr(
                "Included user presets can be imported from the Presets subfolder.",
            ));
            if ui.button(tr("Open in Library")).clicked() {
                return Action::Open;
            }
            return Action::None;
        }
        let count = self.selection.len();
        ui.strong(tr("Continue on another computer"));
        ui.label(tr("Pack Smart Previews, edits, masks, ratings, metadata and embedded Compose layers. Original photos and AI enhancement caches stay here."));
        ui.checkbox(&mut self.presets, tr("Include my user presets"));
        if ui
            .add_enabled(
                (1..=archive::MAX_PHOTOS).contains(&count),
                Button::new(tr_format!("Pack {0} photos…", count)),
            )
            .clicked()
        {
            return Action::Pack;
        }
        if count == 0 {
            ui.weak(tr("Select photos in the Library to create a package."));
        }
        if count > archive::MAX_PHOTOS {
            ui.weak(tr("Select up to 4096 photos."));
        }
        ui.separator();
        ui.strong(tr("On the other computer"));
        ui.label(tr(
            "Open a trusted package in a new folder, then send back only the edited documents.",
        ));
        let mut action = Action::None;
        ui.horizontal_wrapped(|ui| {
            if ui.button(tr("Open package…")).clicked() {
                action = Action::Extract;
            }
            if ui.button(tr("Return edits…")).clicked() {
                action = Action::Return;
            }
        });
        ui.separator();
        ui.strong(tr("Back with the originals"));
        ui.label(tr("Match the current Library view by photo content, even after a rename. Review conflicts before applying changes."));
        if ui.button(tr("Review returned edits…")).clicked() {
            action = Action::Review;
        }
        action
    }
}

fn status(s: Status) -> &'static str {
    match s {
        Status::Missing => tr("No match"),
        Status::Duplicate => tr("Multiple matches"),
        Status::Unchanged => tr("Unchanged"),
        Status::Conflict => tr("Conflict"),
        Status::Safe => tr("Changed"),
    }
}

fn side(ui: &mut Ui, title: &str, snapshot: Snapshot, preview: Option<&TextureHandle>) {
    ui.strong(title);
    ui.weak(tr_format!(
        "{0}/5 stars · {1} masks · {2} layers",
        snapshot.rating,
        snapshot.masks,
        snapshot.layers
    ));
    if let Some(texture) = preview {
        let size = texture.resolution_vec2();
        let scale = (ui.available_width() / size.x).min(200. / size.y);
        ui.image((texture.id(), size * scale));
    }
}

fn review_page(
    ui: &mut Ui,
    review: &mut Review,
    previews: &mut Option<[TextureHandle; 2]>,
) -> Action {
    let mut action = Action::None;
    ui.label(tr("Only groups changed on the other computer will be replaced. Conflicts default to keeping local edits."));
    let height = ui.spacing().interact_size.y;
    egui::ScrollArea::vertical()
        .id_salt("portable-review")
        .max_height(136.)
        .show_rows(ui, height, review.rows.len(), |ui, range| {
            for i in range {
                let row = &review.rows[i];
                ui.horizontal(|ui| {
                    ui.set_height(height);
                    if ui
                        .selectable_label(
                            review.selected == i,
                            format!(
                                "{} · {}",
                                status(row.status),
                                row.meta.title.chars().take(40).collect::<String>()
                            ),
                        )
                        .clicked()
                        && review.selected != i
                    {
                        review.selected = i;
                        *previews = None;
                    }
                    ui.weak(match row.choice {
                        Choice::Use => tr("Apply"),
                        Choice::Keep => tr("Keep local"),
                        Choice::Copy => tr("Virtual copy"),
                    });
                });
            }
        });
    ui.separator();
    let row = &mut review.rows[review.selected];
    if let (Some(path), Some(here)) = (&row.path, row.here) {
        ui.weak(path.display().to_string());
        ui.columns(2, |cols| {
            side(
                &mut cols[0],
                tr("Local"),
                here,
                previews.as_ref().map(|t| &t[0]),
            );
            side(
                &mut cols[1],
                tr("Returned"),
                row.remote,
                previews.as_ref().map(|t| &t[1]),
            );
        });
        if matches!(row.status, Status::Safe | Status::Conflict) {
            ui.horizontal_wrapped(|ui| {
                if ui.button(tr("Compare previews")).clicked() {
                    action = Action::Compare;
                }
                if row.edits() {
                    ui.label(tr("Develop changes"));
                }
                if row.curation() {
                    ui.label(tr("Metadata changes"));
                }
                if row.compose() {
                    ui.label(tr("Compose changes"));
                }
            });
            ui.horizontal_wrapped(|ui| {
                ui.radio_value(&mut row.choice, Choice::Keep, tr("Keep local"));
                ui.radio_value(&mut row.choice, Choice::Use, tr("Use returned changes"));
                if row.edits() {
                    ui.radio_value(&mut row.choice, Choice::Copy, tr("Add as virtual copy"));
                }
            });
            if row.choice == Choice::Copy {
                ui.weak(tr("Copies only the returned active Develop version and its snapshots. Keeps local ratings and Compose layers."));
            }
        }
    } else {
        ui.weak(tr(
            "Show exactly one matching original in the Library, then review the file again.",
        ));
    }
    let count = review
        .rows
        .iter()
        .filter(|r| r.choice != Choice::Keep)
        .count();
    ui.separator();
    ui.weak(tr(
        "RAWr backs up the previous documents before each change.",
    ));
    if ui
        .add_enabled(
            count > 0,
            Button::new(tr_format!("Apply to {0} photos", count)),
        )
        .clicked()
    {
        action = Action::Apply;
    }
    action
}
