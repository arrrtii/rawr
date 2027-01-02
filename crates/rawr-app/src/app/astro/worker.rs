//! A single cancellable session owns the proxy cache and the native render.
//! The UI submits at most one command and coalesces later edits locally.
use super::{
    astrometry::{self, SolutionInfo, SolveRequest},
    check,
    display::Stretch,
    files::{self, Output, Saved},
    groups,
    integrate::{Engine, Fit, Product, Registration},
    label,
    recipe::{Mode, Recipe},
    scan::{Review, Scan},
};
use crate::{
    app::{RawrApp, types::ActiveWorkerGuard},
    i18n::tr,
};
use egui::{Color32, ColorImage, Context, TextureHandle, TextureOptions};
use rawr_color::{REC2020_TO_SRGB, linear_to_srgb};
use rawr_merge::LinearFrame;
use rayon::prelude::*;
use std::{
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum View {
    Result,
    Protection,
    Source,
    Sky,
    Gradient,
    High,
    Low,
    Coverage,
    Mask(usize),
}

#[derive(Clone, Debug)]
pub(super) struct Target {
    pub recipe: Recipe,
    pub view: View,
    pub source: usize,
    pub auto_stretch: bool,
    pub detail: Option<[f32; 2]>,
}

impl PartialEq for Target {
    fn eq(&self, other: &Self) -> bool {
        // The source proxy and original pixel crop belong to the immutable
        // scan. An adjustment must not trigger a new full-resolution decode.
        self.view == other.view
            && self.auto_stretch == other.auto_stretch
            && self.source == other.source
            && self.detail == other.detail
            && if self.view == View::Source {
                super::integrate::same_registration(&self.recipe.stack, &other.recipe.stack)
                    && self.recipe.stack.weighted == other.recipe.stack.weighted
            } else {
                self.recipe == other.recipe
            }
    }
}

pub(super) enum Command {
    Preview(Target),
    Save(Recipe, Output),
    Solve(SolveRequest, Recipe),
}

pub(super) struct Preview {
    pub walking_angle: Option<f32>,
    /// Sampled sRGB counts for edited Result, before any screen-only stretch.
    pub histogram: Option<Box<[[u32; 128]; 3]>>,
    pub texture: TextureHandle,
    pub used: usize,
    pub holes: usize,
    pub rejected: usize,
    pub fits: Vec<Fit>,
    pub weights: Vec<f32>,
    pub detail: Option<TextureHandle>,
}

pub(super) enum Message {
    Progress(String),
    Grouped(Vec<u16>),
    Solved(Box<SolutionInfo>),
    Superseded,
    Ready(Review, Box<(Recipe, Vec<PathBuf>)>),
    Picture(Preview),
    Saved(Saved),
    Error(String),
}

pub(super) struct Job {
    stop: Arc<AtomicBool>,
    detail_stop: Arc<AtomicBool>,
    workers: Arc<std::sync::atomic::AtomicUsize>,
    commands: mpsc::SyncSender<(Command, ActiveWorkerGuard)>,
    pub updates: mpsc::Receiver<Message>,
}
impl Drop for Job {
    fn drop(&mut self) {
        self.detail_stop.store(true, Ordering::Release);
        self.stop.store(true, Ordering::Release)
    }
}

impl Job {
    pub fn spawn(
        app: &RawrApp,
        ctx: &Context,
        paths: Vec<PathBuf>,
        recipe: Recipe,
        setup: Option<PathBuf>,
        grouping: bool,
    ) -> Result<Self, String> {
        let stop = Arc::new(AtomicBool::new(false));
        let (commands, rx) = mpsc::sync_channel(1);
        let (tx, updates) = mpsc::channel();
        let detail_stop = Arc::new(AtomicBool::new(false));
        let task = Task {
            detail_stop: detail_stop.clone(),
            stop: stop.clone(),
            ctx: ctx.clone(),
            tx,
            rx,
            cache: app.catalog.cache_root().to_owned(),
        };
        let guard = ActiveWorkerGuard::acquire(&app.active_photo_workers);
        std::thread::Builder::new()
            .name("rawr-astro".into())
            .spawn(move || {
                if grouping {
                    let result = groups::suggest(&paths, &recipe, &task.stop);
                    task.send(result.map(Message::Grouped).unwrap_or_else(Message::Error));
                } else if let Err(e) = task.run(paths, recipe, setup, guard) {
                    task.send(Message::Error(e));
                }
            })
            .map_err(|e| e.to_string())?;
        Ok(Self {
            workers: app.active_photo_workers.clone(),
            stop,
            commands,
            detail_stop,
            updates,
        })
    }

    pub fn stop_detail(&self) {
        self.detail_stop.store(true, Ordering::Release)
    }
    pub fn submit(&self, cmd: Command) -> Result<(), String> {
        self.detail_stop.store(false, Ordering::Release);
        self.commands
            .try_send((cmd, ActiveWorkerGuard::acquire(&self.workers)))
            .map_err(|_| tr("Astro is unavailable. Inspect again.").to_owned())
    }
    #[cfg(test)]
    pub fn flag(&self) -> Arc<AtomicBool> {
        self.stop.clone()
    }
}

struct Task {
    stop: Arc<AtomicBool>,
    detail_stop: Arc<AtomicBool>,
    ctx: Context,
    tx: mpsc::Sender<Message>,
    rx: mpsc::Receiver<(Command, ActiveWorkerGuard)>,
    cache: PathBuf,
}

impl Task {
    fn send(&self, msg: Message) {
        if self.tx.send(msg).is_err() {
            self.stop.store(true, Ordering::Release)
        } else {
            self.ctx.request_repaint()
        }
    }

    fn progress(&self, path: &Path) {
        self.send(Message::Progress(label(path)))
    }

    fn run(
        &self,
        paths: Vec<PathBuf>,
        recipe: Recipe,
        setup: Option<PathBuf>,
        initial_read: ActiveWorkerGuard,
    ) -> Result<(), String> {
        let (recipe, paths) = match setup {
            Some(path) => files::load_setup(&path, &paths)?,
            None => (recipe, paths),
        };
        let (scan, review) = Scan::read(paths, &recipe, &self.stop, |p| self.progress(p))?;
        // Idle Astro tabs retain proxies, but must not block moves in Library.
        // Each command takes its own guard before it can enter the queue.
        drop(initial_read);
        self.send(Message::Ready(
            review,
            Box::new((recipe, scan.paths.clone())),
        ));
        let mut reg = Registration::default();
        let mut product = None;
        while let Ok((command, _guard)) = self.rx.recv() {
            check(&self.stop)?;
            let result = match command {
                Command::Preview(target) => {
                    let pic = self.preview(&scan, target, &mut reg, &mut product);
                    if self.detail_stop.load(Ordering::Acquire) {
                        Ok(Message::Superseded)
                    } else {
                        pic.map(Message::Picture)
                    }
                }
                Command::Solve(request, recipe) => {
                    astrometry::solve(&scan, &request, &recipe, &self.detail_stop)
                        .map(|s| Message::Solved(Box::new(s)))
                }
                Command::Save(recipe, kind) => self
                    .renderer()
                    .save(&scan, &recipe, kind, &mut reg)
                    .map(Message::Saved),
            };
            self.send(result.unwrap_or_else(Message::Error));
        }
        Ok(())
    }

    fn preview(
        &self,
        scan: &Scan,
        target: Target,
        reg: &mut Registration,
        cache: &mut Option<Product>,
    ) -> Result<Preview, String> {
        let r = &target.recipe;
        r.validate(scan.paths.len())?;
        let stretch = |frame: &LinearFrame| {
            if target.auto_stretch {
                Stretch::auto(frame)
            } else {
                Stretch::default()
            }
        };
        let weights = |reg: &Registration| {
            reg.corrections
                .iter()
                .map(|c| {
                    if (r.stack.robust || r.stack.drizzling())
                        && r.stack.weighted
                        && r.stack.mode != Mode::Trails
                    {
                        c.weight
                    } else {
                        1.
                    }
                })
                .collect()
        };
        if target.view == View::Source {
            reg.solve(scan, &r.stack, &self.stop)?;
            let frame = &scan.light(target.source)?.preview;
            let curve = stretch(frame);
            let detail = if let Some(at) = target.detail {
                Some(self.detail(&scan.original(target.source, &self.detail_stop)?, at, curve)?)
            } else {
                None
            };
            return Ok(Preview {
                walking_angle: None,
                histogram: None,
                detail,
                texture: self.texture(frame, None, curve)?,
                weights: weights(reg),
                used: 0,
                holes: 0,
                rejected: 0,
                fits: reg.fits.clone(),
            });
        }
        let c = &r.stack;
        reg.solve(scan, c, &self.stop)?;
        let engine = Engine {
            scan,
            fits: &reg.fits,
            distortions: &reg.distortions,
            corrections: &reg.corrections,
            native: None,
            stop: &self.stop,
            progress: &|_| {},
        };
        if !cache
            .as_mut()
            .map(|p| p.refresh(r, &self.stop))
            .transpose()?
            .unwrap_or(false)
        {
            *cache = Some(engine.build(r)?);
        }
        let p = cache
            .as_mut()
            .ok_or_else(|| tr("Could not build the preview.").to_owned())?;
        let image = p.edit.original();
        let mut detail = None;
        let mut histogram = None;
        let mut walking_angle = None;
        let texture = match target.view {
            View::Mask(i) => self.texture(image, Some(p.edit.masks()[i]), Stretch::default())?,
            View::Sky if !p.mask.is_empty() => {
                self.texture(image, Some(&p.mask), Stretch::default())?
            }
            View::Gradient => {
                let field = p.edit.gradient_for(r.settings.deep.enabled, &self.stop)?;
                self.texture(&field, None, stretch(&field))?
            }
            View::High | View::Low | View::Coverage => {
                let maps = p.maps.as_ref().ok_or_else(|| {
                    tr("Enable robust integration to view pixel counts.").to_owned()
                })?;
                let data = match target.view {
                    View::High => &maps.high,
                    View::Low => &maps.low,
                    _ => &maps.coverage,
                };
                let max = if target.view == View::Coverage {
                    p.used as u16
                } else {
                    data.iter().copied().max().unwrap_or(1).max(1)
                };
                let gray: Vec<_> = data
                    .iter()
                    .map(|&v| (255. * v as f32 / max as f32).round() as u8)
                    .collect();
                self.texture(image, Some(&gray), Stretch::default())?
            }
            _ => {
                let frame = engine.render(p, r)?;
                if r.settings.deep.enabled && target.view == View::Result {
                    histogram = Some(result_histogram(&frame));
                    if r.settings.deep.walking_noise > 0. && r.settings.deep.walking_angle.is_none()
                    {
                        walking_angle = p.edit.detected_walking_angle();
                    }
                }
                let curve = stretch(&frame);
                if let Some(at) = target.detail {
                    let base = scan.light(c.reference)?;
                    if (base.preview.width, base.preview.height)
                        == (base.report.width, base.report.height)
                    {
                        detail = Some(self.detail(&frame, at, curve)?);
                    } else {
                        scan.verify(&self.detail_stop)?;
                        let (native, native_angle) = self.renderer().native(
                            scan,
                            r,
                            reg,
                            Output::Fits,
                            &self.detail_stop,
                        )?;
                        scan.verify(&self.detail_stop)?;
                        walking_angle = native_angle;
                        detail = Some(self.detail(&native, at, curve)?);
                    }
                }
                if target.view == View::Protection {
                    self.overlay_texture(&frame, None, curve, p.edit.sky_protection())?
                } else {
                    self.texture(&frame, None, curve)?
                }
            }
        };
        Ok(Preview {
            walking_angle,
            histogram,
            detail,
            weights: weights(reg),
            texture,
            used: p.used,
            holes: p.holes,
            rejected: p.rejected,
            fits: reg.fits.clone(),
        })
    }

    fn detail(
        &self,
        frame: &LinearFrame,
        at: [f32; 2],
        curve: Stretch,
    ) -> Result<TextureHandle, String> {
        let w = frame.width as usize;
        let h = frame.height as usize;
        let edge = 256.min(w).min(h);
        let origin = |size: usize, v: f32| {
            ((size as f32 * v) as usize)
                .saturating_sub(edge / 2)
                .min(size - edge)
        };
        let (left, top) = (origin(w, at[0]), origin(h, at[1]));
        let mut tile = LinearFrame::zeros(edge as u32, edge as u32);
        for (y, row) in tile.rgb.chunks_mut(edge).enumerate() {
            let start = (y + top) * w + left;
            row.copy_from_slice(&frame.rgb[start..start + edge]);
        }
        self.texture(&tile, None, curve)
    }

    fn renderer(&self) -> super::export::Renderer<'_> {
        super::export::Renderer {
            cache: Some(&self.cache),
            stop: &self.stop,
            notify: self,
        }
    }

    fn texture(
        &self,
        frame: &LinearFrame,
        mask: Option<&[u8]>,
        curve: Stretch,
    ) -> Result<TextureHandle, String> {
        self.overlay_texture(frame, mask, curve, &[])
    }

    fn overlay_texture(
        &self,
        frame: &LinearFrame,
        mask: Option<&[u8]>,
        curve: Stretch,
        protection: &[u8],
    ) -> Result<TextureHandle, String> {
        let pixels = if let Some(mask) = mask {
            mask.par_iter().map(|&v| Color32::from_gray(v)).collect()
        } else {
            frame
                .rgb
                .par_iter()
                .enumerate()
                .map(|(i, &rgb)| {
                    let [r, g, b] = display_rgb(curve.apply(rgb));
                    if let Some(&v) = protection.get(i) {
                        let alpha = f32::from(v) * (0.44 / 255.);
                        let tint = |c: u8, target: f32| {
                            (c as f32 + alpha * (target - c as f32)).round() as u8
                        };
                        return Color32::from_rgb(tint(r, 255.), tint(g, 50.), tint(b, 72.));
                    }
                    Color32::from_rgb(r, g, b)
                })
                .collect()
        };
        check(&self.stop)?;
        Ok(self.ctx.load_texture(
            "astro-preview",
            ColorImage::new([frame.width as usize, frame.height as usize], pixels),
            TextureOptions::LINEAR,
        ))
    }
}
fn display_rgb(rgb: [f32; 3]) -> [u8; 3] {
    REC2020_TO_SRGB
        .mul_vec(rgb)
        .map(|v| (linear_to_srgb(v.clamp(0., 1.)) * 255.).round() as u8)
}

fn result_histogram(frame: &LinearFrame) -> Box<[[u32; 128]; 3]> {
    const LIMIT: usize = 16_384;
    let mut bins = Box::new([[0; 128]; 3]);
    let count = frame.rgb.len().min(LIMIT);
    for i in 0..count {
        // Even coverage including both axes for images with power-of-two widths.
        let boundary = |n: usize| (n as u64 * frame.rgb.len() as u64 / count as u64) as usize;
        let start = boundary(i);
        let end = boundary(i + 1);
        let index = start + i.wrapping_mul(2654435761) % (end - start);
        for (row, value) in bins.iter_mut().zip(display_rgb(frame.rgb[index])) {
            row[usize::from(value / 2)] += 1;
        }
    }
    bins
}

impl super::export::Progress for Task {
    fn path(&self, path: &Path) {
        self.progress(path)
    }
    fn message(&self, text: &str) {
        self.send(Message::Progress(text.into()))
    }
}
