use super::{Context, Options, RawrApp, label};
use crate::i18n::tr;
use egui::{Color32, ColorImage, TextureHandle, TextureOptions};
use rawr_catalog::CatalogService;
use rawr_color::{agx_tonemap_rec2020, linear_to_srgb};
use rawr_decode::{DecodeChain, DecodedImage};
use rawr_export::ExportSourceMetadata;
use rawr_merge::fusion::{FusionStack, Outcome};
use rawr_platform::ai_cache::canonicalize_media_identity;
use rayon::prelude::*;
use std::{
    io::{self, Write},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::SystemTime,
};

#[derive(Clone, Copy)]
pub(super) enum Command {
    Detail([f32; 2]),
    Save,
}

pub(super) struct Pair {
    pub before: TextureHandle,
    pub after: TextureHandle,
}
pub(super) struct Saved {
    pub path: PathBuf,
    pub ev: f32,
    pub durability_error: Option<String>,
    pub index_error: Option<String>,
}
pub(super) enum Message {
    Progress(usize, usize, String),
    Report(String, String),
    Ready {
        photo: Pair,
        detail: Pair,
        accepted: usize,
        output: PathBuf,
    },
    Detail(Pair),
    Saved(Saved),
    Failed(String),
}

pub(super) struct Task {
    pub ctx: Context,
    pub stop: Arc<AtomicBool>,
    pub updates: mpsc::Sender<Message>,
    pub rx: mpsc::Receiver<Command>,
    pub cache: PathBuf,
    pub options: Options,
    pub paths: Vec<PathBuf>,
}

#[derive(PartialEq)]
pub(in crate::app) struct Stamp {
    path: PathBuf,
    pub(in crate::app) identity: PathBuf,
    modified: SystemTime,
    length: u64,
}

impl Stamp {
    pub(in crate::app) fn read(path: &Path) -> io::Result<Self> {
        let metadata = path.metadata()?;
        if !metadata.is_file() {
            return Err(io::Error::other(tr("This is not a photo file.")));
        }
        Ok(Self {
            path: path.to_owned(),
            identity: canonicalize_media_identity(path),
            modified: metadata.modified()?,
            length: metadata.len(),
        })
    }

    pub(in crate::app) fn verify(&self) -> io::Result<()> {
        if Self::read(&self.path)? != *self {
            return Err(io::Error::other(tr_format!(
                "Photo changed. Analyze the selection again ({0}).",
                label(&self.path)
            )));
        }
        Ok(())
    }
}

fn describe(outcome: Outcome) -> String {
    match outcome {
        Outcome::SizeMismatch => tr("Skipped · dimensions differ").into(),
        Outcome::AlignmentRejected => tr("Skipped · unreliable alignment").into(),
        Outcome::ExposureRejected => tr("Skipped · inconsistent exposure or motion").into(),
        Outcome::Accepted {
            shift,
            angle_degrees,
            gain,
            confidence,
            coverage,
            recovered_pixels,
        } => {
            let mut text = tr_format!(
                "{0}% match · {1}% used · shift {2} px · rotation {3}° · {4} EV",
                (confidence * 100.).round() as u32,
                (coverage * 100.).round() as u32,
                format!("{:.2}, {:.2}", shift[0], shift[1]),
                format!("{angle_degrees:.2}"),
                format!("{:+.2}", gain.log2())
            );
            if recovered_pixels != 0 {
                text.push_str(&tr_format!(" · {0} highlights recovered", recovered_pixels));
            }
            text
        }
    }
}

fn available(path: &Path) -> io::Result<bool> {
    for p in [
        path.to_owned(),
        path.with_extension("rawr.json"),
        path.with_extension("xmp"),
        path.with_extension("XMP"),
        path.with_extension("dng.rawr.json"),
        path.with_extension("dng.xmp"),
        rawr_core::ComposeDocument::sidecar_path_for(path),
    ] {
        match p.symlink_metadata() {
            Ok(_) => return Ok(false),
            Err(e) if e.kind() == io::ErrorKind::NotFound => (),
            Err(e) => return Err(e),
        }
    }
    Ok(true)
}

fn output_path(base: &Path, stop: &AtomicBool) -> Result<PathBuf, String> {
    let stem = base
        .file_stem()
        .ok_or_else(|| tr("Missing base filename.").to_owned())?;
    for n in 1..=999 {
        check(stop)?;
        let mut name = stem.to_owned();
        if n > 1 {
            name.push(format!("_Fusion_{n}.dng"));
        } else {
            name.push("_Fusion.dng");
        }
        let path = base.with_file_name(name);
        if available(&path).map_err(|e| e.to_string())? {
            return Ok(path);
        }
    }
    Err(tr("Choose a different base name. No free Fusion DNG filename remains.").into())
}

fn check(stop: &AtomicBool) -> Result<(), String> {
    if stop.load(Ordering::Acquire) {
        Err(tr("Cancelled").into())
    } else {
        Ok(())
    }
}

struct Capture {
    stack: FusionStack,
    stamps: Vec<Stamp>,
    meta: ExportSourceMetadata,
    output: PathBuf,
}

impl Task {
    pub fn run(self) {
        if let Err(e) = self.process()
            && !self.stop.load(Ordering::Acquire)
        {
            self.send(Message::Failed(e));
        }
    }
    fn send(&self, msg: Message) {
        if self.updates.send(msg).is_ok() {
            self.ctx.request_repaint();
        } else {
            self.stop.store(true, Ordering::Release);
        }
    }

    fn decode(&self, index: usize) -> Result<(DecodedImage, Stamp), String> {
        check(&self.stop)?;
        let path = &self.paths[index];
        self.send(Message::Progress(index + 1, self.paths.len(), label(path)));
        let stamp = Stamp::read(path)
            .map_err(|e| tr_format!("Cannot inspect {0} ({1}).", label(path), e))?;
        let decoded = DecodeChain::new()
            .decode_path(path)
            .map_err(|e| tr_format!("Cannot decode {0} ({1}).", label(path), e))?;
        stamp.verify().map_err(|e| e.to_string())?;
        check(&self.stop)?;
        Ok((decoded, stamp))
    }

    fn analyze(&self) -> Result<Capture, String> {
        let (base, stamp) = self.decode(0)?;
        let output = output_path(&stamp.path, &self.stop)?;
        let meta = RawrApp::build_export_metadata(
            Some(&stamp.path),
            None,
            &Default::default(),
            Some(&base),
        );
        let orientation = base.metadata.orientation;
        let mut stamps = vec![stamp];
        let mut stack =
            FusionStack::new(base, self.options, &self.stop).map_err(|e| e.to_string())?;
        for i in 1..self.paths.len() {
            let item = label(&self.paths[i]);
            let (img, stamp) = match self.decode(i) {
                Ok(pair) => pair,
                Err(reason) => {
                    check(&self.stop)?;
                    self.send(Message::Report(item, reason));
                    continue;
                }
            };
            if stamps.iter().any(|s| s.identity == stamp.identity) {
                self.send(Message::Report(item, tr("Skipped · duplicate file").into()));
                continue;
            }
            if img.metadata.orientation != orientation {
                self.send(Message::Report(
                    item,
                    tr("Skipped · different orientation").into(),
                ));
                continue;
            }
            let outcome = stack.push(img, &self.stop).map_err(|e| e.to_string())?;
            if matches!(outcome, Outcome::Accepted { .. }) {
                stamps.push(stamp);
            }
            self.send(Message::Report(item, describe(outcome)));
        }
        if stack.accepted() == 0 {
            return Err(tr(
                "No frames matched the base reliably. Choose photos from the same burst.",
            )
            .into());
        }
        Ok(Capture {
            stack,
            stamps,
            meta,
            output,
        })
    }

    fn process(&self) -> Result<(), String> {
        let capture = self.analyze()?;
        let photo = self.preview(&capture.stack, None)?;
        let detail = self.preview(&capture.stack, Some([0.5; 2]))?;
        self.send(Message::Ready {
            photo,
            detail,
            accepted: capture.stack.accepted(),
            output: capture.output.clone(),
        });
        while let Ok(request) = self.rx.recv() {
            check(&self.stop)?;
            match request {
                Command::Detail(center) => {
                    self.send(Message::Detail(self.preview(&capture.stack, Some(center))?))
                }
                Command::Save => {
                    let saved = self.save(capture)?;
                    self.send(Message::Saved(saved));
                    return Ok(());
                }
            }
        }
        Ok(())
    }

    fn save(&self, capture: Capture) -> Result<Saved, String> {
        let Capture {
            stack,
            stamps,
            meta,
            output,
        } = capture;
        let (w, h) = stack.output_dimensions();
        for stamp in &stamps {
            stamp.verify().map_err(|e| e.to_string())?;
        }
        let (rgb, ev) = stack
            .pack_linear_u16(&self.stop)
            .map_err(|e| e.to_string())?;
        check(&self.stop)?;
        let xmp = rawr_export::build_xmp_packet(&meta);
        let bytes = rawr_export::encode_linear_dng_rgb16(w, h, &rgb, Some(&meta), xmp.as_deref())
            .map_err(|e| tr_format!("Cannot encode Linear DNG ({0}).", e))?;
        drop(rgb);
        check(&self.stop)?;
        let write = rawr_platform::atomic_create_new_with_status_mtime(
            &output,
            rawr_platform::Durability::Durable,
            None,
            |file| {
                for chunk in bytes.chunks(1024 * 1024) {
                    if self.stop.load(Ordering::Acquire) {
                        return Err(io::Error::other(tr("Cancelled")));
                    }
                    file.write_all(chunk)?;
                }
                for stamp in &stamps {
                    stamp.verify()?;
                }
                if !available(&output)? {
                    return Err(io::Error::other(tr(
                        "Output name already in use. Start fusion again.",
                    )));
                }
                if self.stop.load(Ordering::Acquire) {
                    return Err(io::Error::other(tr("Cancelled")));
                }
                Ok(())
            },
        );
        drop(bytes);
        let durability_error = match write {
            Ok(()) => None,
            Err(rawr_platform::AtomicWriteError::AfterReplaceDurability(e)) => Some(e.to_string()),
            Err(rawr_platform::AtomicWriteError::BeforeReplace(e)) => {
                return Err(tr_format!("Failed to save {0} ({1}).", output.display(), e));
            }
        };
        check(&self.stop)?;
        let index_error = match CatalogService::new(&self.cache)
            .and_then(|cat| cat.index_paths(std::slice::from_ref(&output)))
        {
            Ok(1) => None,
            Ok(_) => Some(tr("Could not read the saved file.").to_owned()),
            Err(e) => Some(e.to_string()),
        };
        Ok(Saved {
            path: output,
            ev,
            durability_error,
            index_error,
        })
    }

    fn preview(&self, stack: &FusionStack, center: Option<[f32; 2]>) -> Result<Pair, String> {
        let (w, h) = stack.output_dimensions();
        let (w, h) = (w as usize, h as usize);
        let (x0, y0, step, pw, ph) = if let Some(center) = center {
            let edge = 300.min(w).min(h);
            let origin = |size: usize, v: f32| {
                ((size as f32 * v) as usize)
                    .saturating_sub(edge / 2)
                    .min(size - edge)
            };
            (origin(w, center[0]), origin(h, center[1]), 1, edge, edge)
        } else {
            let step = w.max(h).div_ceil(1120);
            (0, 0, step, w.div_ceil(step), h.div_ceil(step))
        };
        let mut before = vec![Color32::BLACK; pw * ph];
        let mut after = vec![Color32::BLACK; pw * ph];
        let stop = self.stop.as_ref();
        before
            .par_chunks_mut(pw)
            .zip(after.par_chunks_mut(pw))
            .enumerate()
            .try_for_each(|(y, (a, b))| {
                check(stop)?;
                for (x, (a, b)) in a.iter_mut().zip(b).enumerate() {
                    let xx = x0 + x * step;
                    let yy = y0 + y * step;
                    let mut reference = [0.; 3];
                    let mut merged = [0.; 3];
                    let mut count = 0.;
                    for sy in yy..h.min(yy + step) {
                        for sx in xx..w.min(xx + step) {
                            let (source, p) = stack
                                .review_pixel(sx, sy)
                                .ok_or_else(|| tr("Preview stopped.").to_owned())?;
                            for c in 0..3 {
                                reference[c] += source[c];
                                merged[c] += p[c];
                            }
                            count += 1.;
                        }
                    }
                    *a = display(reference.map(|v| v / count));
                    *b = display(merged.map(|v| v / count));
                }
                Ok::<_, String>(())
            })?;
        let texture = |pixels| {
            self.ctx.load_texture(
                "fusion",
                ColorImage::new([pw, ph], pixels),
                TextureOptions::LINEAR,
            )
        };
        Ok(Pair {
            before: texture(before),
            after: texture(after),
        })
    }
}
fn display(rgb: [f32; 3]) -> Color32 {
    let [r, g, b] = agx_tonemap_rec2020(rgb).map(|v| (linear_to_srgb(v) * 255.).round() as u8);
    Color32::from_rgb(r, g, b)
}
