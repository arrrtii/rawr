use super::{Photo, selection, worker};
use crate::i18n::tr;
use egui::{Context, Sense, Ui};
use std::sync::{Arc, mpsc};

#[derive(Default)]
pub(super) struct Reference {
    pending: Option<mpsc::Receiver<Result<Photo, String>>>,
    photo: Option<Photo>,
    error: Option<String>,
}

fn read(ctx: &Context, path: &std::path::Path) -> Result<Photo, String> {
    let reader = image::ImageReader::open(path).map_err(|e| e.to_string())?;
    let mut decoder = reader.into_decoder().map_err(|e| e.to_string())?;
    let orientation = image::ImageDecoder::orientation(&mut decoder).ok();
    let mut image = image::DynamicImage::from_decoder(decoder)
        .map_err(|e| e.to_string())?
        .thumbnail(768, 768);
    if let Some(orientation) = orientation {
        image.apply_orientation(orientation);
    }
    let rgba = image.into_rgba16();
    let frame = Arc::new((rgba.width(), rgba.height(), rgba.into_raw()));
    let texture = worker::texture(ctx, &frame);
    Ok((frame, texture))
}

impl Reference {
    pub fn poll(&mut self, ctx: &Context) {
        let Some(rx) = &self.pending else { return };
        match rx.try_recv() {
            Ok(Ok(photo)) => self.photo = Some(photo),
            Ok(Err(e)) => self.error = Some(e),
            Err(mpsc::TryRecvError::Disconnected) => {
                self.error = Some(tr("Could not read the reference photo.").into())
            }
            Err(mpsc::TryRecvError::Empty) => {
                ctx.request_repaint_after(std::time::Duration::from_millis(200));
                return;
            }
        }
        self.pending = None;
    }

    pub fn show(&mut self, ui: &mut Ui, target: &mut [u8; 3]) {
        if self.pending.is_some() {
            ui.spinner();
        } else if let Some((frame, texture)) = &self.photo {
            let close = ui
                .horizontal(|ui| {
                    ui.weak(tr("Click a reference color"));
                    ui.small_button(tr("Close")).clicked()
                })
                .inner;
            let size = texture.resolution_vec2();
            let scale = (ui.available_width() / size.x).min(145.0 / size.y);
            let r = ui
                .add(
                    egui::Image::new(texture)
                        .fit_to_exact_size(size * scale)
                        .sense(Sense::click()),
                )
                .on_hover_cursor(egui::CursorIcon::Crosshair);
            if r.clicked()
                && let Some(p) = r.interact_pointer_pos()
            {
                *target = selection::sample(frame, ((p - r.rect.min) / r.rect.size()).into());
            }
            if close {
                self.photo = None
            }
        } else if ui.small_button(tr("Sample from another photo…")).clicked()
            && let Some(path) = rfd::FileDialog::new()
                .add_filter(
                    tr("Reference photo"),
                    &["jpg", "jpeg", "png", "tif", "tiff", "webp"],
                )
                .pick_file()
        {
            let (tx, rx) = mpsc::channel();
            let ctx = ui.ctx().clone();
            self.error = None;
            match std::thread::Builder::new()
                .name("object-color-reference".into())
                .spawn(move || {
                    let _ = tx.send(read(&ctx, &path));
                    ctx.request_repaint();
                }) {
                Ok(_) => self.pending = Some(rx),
                Err(e) => self.error = Some(e.to_string()),
            }
        }
        if let Some(e) = &self.error {
            ui.label(e);
        }
    }
}
