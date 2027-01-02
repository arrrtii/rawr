use super::{Message, OptionView, Patch, RawrApp, Request, Row, Source, Tool, filename};
use crate::app::color_proof::rgba8_to_rgb8;
use crate::app::decode_gpu::load_active_ai_decoded_for_sidecar_checked;
use crate::i18n::tr;
use egui::{ColorImage, Context, Rect, TextureHandle, pos2};
use image::RgbaImage;
use rawr_ai::{DetectedFace, ModelManager, burst, detect_faces_with_models};
use rawr_core::{ComposeLayer, ComposeLayerKind, SidecarDocument};
use rawr_decode::DecodeChain;
use rawr_gpu::HeadlessGpu;
use rawr_optics::LensDatabase;
use std::{
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::SystemTime,
};

#[derive(Clone, Copy)]
pub(super) enum RenderScale {
    Preview,
    Detail,
    Full,
}

struct Frame {
    path: PathBuf,
    stamp: Option<(SystemTime, u64)>,
    sidecar: Option<SidecarDocument>,
}

fn stamp(path: &Path) -> Result<(SystemTime, u64), String> {
    std::fs::metadata(path)
        .and_then(|m| Ok((m.modified()?, m.len())))
        .map_err(|e| tr_format!("Cannot inspect {0} ({1}).", filename(path), e))
}

impl Frame {
    fn check(&self) -> Result<(), String> {
        if self.stamp != Some(stamp(&self.path)?) {
            return Err(tr_format!(
                "{0} changed. Restart burst analysis.",
                filename(&self.path)
            ));
        }
        Ok(())
    }

    fn load(
        &mut self,
        cache: &Path,
        gpu: &mut HeadlessGpu,
        scale: RenderScale,
    ) -> Result<(u32, u32, Vec<u16>), String> {
        if self.stamp.is_none() {
            self.stamp = Some(stamp(&self.path)?);
        }
        self.check()?;
        if self.sidecar.is_none() {
            let loaded = rawr_catalog::load_sidecar_checked(&self.path);
            if let Some(e) = loaded.rawr_json_error {
                return Err(e.to_string());
            }
            self.sidecar = Some(SidecarDocument {
                master: loaded.doc.active_recipe().clone(),
                ai_enhance: loaded.doc.ai_enhance,
                ..Default::default()
            });
        }
        let doc = self
            .sidecar
            .as_ref()
            .ok_or_else(|| tr("Missing burst recipe.").to_owned())?;
        let decoded = match load_active_ai_decoded_for_sidecar_checked(doc, &self.path, cache)? {
            Some(img) => img,
            None => DecodeChain::new()
                .decode_path(&self.path)
                .map_err(|e| tr_format!("Could not decode {0} ({1}).", filename(&self.path), e))?,
        };
        let result = match scale {
            RenderScale::Full => gpu.pipeline.try_render_decoded_to_rgba16_srgb(
                &gpu.device,
                &gpu.queue,
                &decoded,
                doc.active_recipe(),
            ),
            RenderScale::Detail => gpu.pipeline.try_render_analysis_rgba16_srgb(
                &gpu.device,
                &gpu.queue,
                &decoded,
                doc.active_recipe(),
                3072,
            ),
            RenderScale::Preview => gpu.pipeline.try_render_analysis_rgba16_srgb(
                &gpu.device,
                &gpu.queue,
                &decoded,
                doc.active_recipe(),
                1536,
            ),
        }
        .map_err(|e| tr_format!("Could not render {0} ({1}).", filename(&self.path), e))?;
        self.check()?;
        Ok(result)
    }
}

pub(super) struct Worker {
    frames: Vec<Frame>,
    cache: PathBuf,
    lenses: Arc<LensDatabase>,
    models: ModelManager,
    ctx: Context,
    tx: mpsc::Sender<Message>,
    cancel: Arc<AtomicBool>,
    generated: Option<ComposeLayer>,
    detail_base: Option<RgbaImage>,
}

pub(super) fn rgba8((w, h, pixels): (u32, u32, Vec<u16>)) -> Result<RgbaImage, String> {
    let data = pixels
        .into_iter()
        .map(|p| ((u32::from(p) + 128) / 257) as u8)
        .collect();
    RgbaImage::from_raw(w, h, data)
        .filter(|img| img.width().min(img.height()) > 0)
        .ok_or_else(|| tr("Invalid rendered burst frame.").to_owned())
}

pub(super) fn layer_preview(ctx: &Context, layer: &ComposeLayer) -> Result<TextureHandle, String> {
    let invalid = || tr("Invalid burst layer.").to_owned();
    let ComposeLayerKind::PixelLayer {
        width,
        height,
        rgba8,
    } = &layer.kind
    else {
        return Err(invalid());
    };
    let mask = layer.mask.as_ref().ok_or_else(invalid)?;
    let mut image =
        RgbaImage::from_raw(*width, *height, rgba8.as_ref().clone()).ok_or_else(invalid)?;
    for (p, a) in image.pixels_mut().zip(mask.alpha_r8.iter()) {
        p[3] = p[3].min(*a);
    }
    let edge = (*width).max(*height);
    if edge > 288 {
        let dim = |v: u32| ((u64::from(v) * 288 / u64::from(edge)) as u32).max(1);
        image = image::imageops::thumbnail(&image, dim(*width), dim(*height));
    }
    Ok(texture(ctx, &image))
}

fn texture(ctx: &Context, image: &RgbaImage) -> TextureHandle {
    let size = [image.width() as usize, image.height() as usize];
    ctx.load_texture(
        "burst_patch",
        ColorImage::from_rgba_unmultiplied(size, image.as_raw()),
        Default::default(),
    )
}

fn row(ctx: &Context, base: &RgbaImage, area: [f32; 4], face: bool) -> Result<Row, String> {
    let layer = Patch::from_fill(area)
        .and_then(|p| p.layer(base, String::new()))
        .ok_or_else(invalid_patch)?;
    Ok(Row {
        rect: Rect::from_min_max(pos2(area[0], area[1]), pos2(area[2], area[3])),
        options: vec![OptionView {
            texture: layer_preview(ctx, &layer)?,
            source: Source::Original,
            label: tr("Base photo").to_owned(),
            expression: face.then(|| burst::expression(base, area)).flatten(),
            detail: None,
        }],
        selected: 0,
        recommended: 0,
    })
}

pub(super) fn invalid_patch() -> String {
    tr("Could not build a valid patch. Try a different selection.").to_owned()
}

fn detect(frame: &RgbaImage, models: &ModelManager) -> (Vec<DetectedFace>, &'static str) {
    let (mut faces, engine) =
        detect_faces_with_models(&rgba8_to_rgb8(frame), frame.width(), frame.height(), models);
    faces.retain(|f| {
        let [x, y, u, v] = f.box_uv;
        x >= 0.
            && y >= 0.
            && u <= 1.
            && v <= 1.
            && (u - x) * frame.width() as f32 >= 12.
            && (v - y) * frame.height() as f32 >= 12.
    });
    (faces, engine)
}

impl Worker {
    pub(super) fn new(
        app: &RawrApp,
        paths: Vec<PathBuf>,
        ctx: &Context,
        tx: mpsc::Sender<Message>,
        cancel: Arc<AtomicBool>,
    ) -> Self {
        let mut frames: Vec<_> = paths
            .into_iter()
            .map(|path| Frame {
                path,
                stamp: None,
                sidecar: None,
            })
            .collect();
        frames[0].sidecar = Some(SidecarDocument {
            master: app.recipe.clone(),
            ai_enhance: app.sidecar.ai_enhance.clone(),
            ..Default::default()
        });
        Self {
            frames,
            cache: app.ai_cache_dir.clone(),
            lenses: app.lens_db.clone(),
            models: app.develop_state.model_manager.clone(),
            ctx: ctx.clone(),
            tx,
            cancel,
            generated: None,
            detail_base: None,
        }
    }

    pub(super) fn update(&self, message: Message) {
        if self.tx.send(message).is_ok() {
            self.ctx.request_repaint();
        }
    }

    pub(super) fn ctx(&self) -> &Context {
        &self.ctx
    }

    pub(super) fn frame_count(&self) -> usize {
        self.frames.len()
    }

    pub(super) fn frame_path(&self, index: usize) -> &Path {
        &self.frames[index].path
    }

    pub(super) fn clear_generated(&mut self) {
        self.generated = None;
    }

    pub(super) fn has_detail_base(&self) -> bool {
        self.detail_base.is_some()
    }

    pub(super) fn set_detail_base(&mut self, image: RgbaImage) {
        self.detail_base = Some(image);
    }

    pub(super) fn detail_base_or<'a>(&'a self, fallback: &'a RgbaImage) -> &'a RgbaImage {
        self.detail_base.as_ref().unwrap_or(fallback)
    }

    pub(super) fn load_base(
        &mut self,
        gpu: &mut HeadlessGpu,
        scale: RenderScale,
    ) -> Result<(u32, u32, Vec<u16>), String> {
        self.frames[0].load(&self.cache, gpu, scale)
    }

    fn active(&self) -> Result<(), String> {
        if self.cancel.load(Ordering::Acquire) {
            Err(tr("Cancelled").to_owned())
        } else {
            Ok(())
        }
    }

    pub(super) fn run(mut self, tool: Tool, commands: mpsc::Receiver<Request>) {
        if let Err(e) = self.process(tool, commands)
            && self.active().is_ok()
        {
            self.update(Message::Failed(e));
        }
    }

    fn process(&mut self, tool: Tool, commands: mpsc::Receiver<Request>) -> Result<(), String> {
        self.active()?;
        let mut gpu = HeadlessGpu::with_lens_db(self.lenses.clone()).map_err(|e| e.to_string())?;
        self.active()?;
        let base = rgba8(self.frames[0].load(&self.cache, &mut gpu, RenderScale::Preview)?)?;
        self.update(Message::Base(texture(&self.ctx, &base)));
        if tool == Tool::Group {
            self.group(&base, &mut gpu)?;
        }
        while let Ok(request) = commands.recv() {
            self.active()?;
            self.frames[0].check()?;
            match request {
                Request::Search(area) => match tool {
                    Tool::Detail => self.detail(&base, &mut gpu, area)?,
                    _ => self.background(&base, &mut gpu, area)?,
                },
                Request::Reconstruct(area) => self.reconstruct(&mut gpu, area)?,
                Request::Apply(chosen) => {
                    let layers = self.layers(tool, &mut gpu, chosen)?;
                    self.active()?;
                    self.frames[0].check()?;
                    self.update(Message::Layers(layers));
                    break;
                }
            }
        }
        Ok(())
    }

    pub(super) fn donor(
        &mut self,
        i: usize,
        gpu: &mut HeadlessGpu,
        scale: RenderScale,
    ) -> Result<Option<RgbaImage>, String> {
        self.active()?;
        self.update(Message::Progress(tr_format!(
            "Analyzing frame {0} of {1}…",
            i + 1,
            self.frames.len()
        )));
        match self.frames[i].load(&self.cache, gpu, scale).and_then(rgba8) {
            Ok(frame) => Ok(Some(frame)),
            Err(error) => {
                self.update(Message::Warning(tr_format!(
                    "Skipped {0} ({1}).",
                    filename(&self.frames[i].path),
                    error
                )));
                Ok(None)
            }
        }
    }

    fn group(&mut self, base: &RgbaImage, gpu: &mut HeadlessGpu) -> Result<(), String> {
        let (faces, engine) = detect(base, &self.models);
        if faces.is_empty() {
            self.update(Message::Review(
                Vec::new(),
                tr("No faces found on the base. Try a closer frame or install YuNet in AI Models.")
                    .into(),
            ));
            return Ok(());
        }
        let mut rows = faces
            .iter()
            .map(|face| row(&self.ctx, base, face.box_uv, true))
            .collect::<Result<Vec<_>, _>>()?;
        for i in 1..self.frames.len() {
            let Some(frame) = self.donor(i, gpu, RenderScale::Preview)? else {
                continue;
            };
            let (other, _) = detect(&frame, &self.models);
            for (a, b) in burst::match_faces(&faces, &other) {
                self.active()?;
                let area = other[b].box_uv;
                let Some(patch) = burst::align_face(base, &frame, faces[a].box_uv, area) else {
                    continue;
                };
                let layer = patch
                    .layer(&frame, String::new())
                    .ok_or_else(invalid_patch)?;
                let row = &mut rows[a];
                row.options.push(OptionView {
                    texture: layer_preview(&self.ctx, &layer)?,
                    source: Source::Donor(i, patch),
                    label: filename(&self.frames[i].path),
                    expression: burst::expression(&frame, area),
                    detail: None,
                });
            }
        }
        let mut matched = 0;
        for row in &mut rows {
            if row.options.len() > 1 {
                matched += 1;
            }
            let mut best = row.options[0].expression.unwrap_or_default().score() + 0.025;
            for (i, option) in row.options.iter().enumerate().skip(1) {
                let Source::Donor(_, patch) = option.source else {
                    continue;
                };
                let score =
                    option.expression.unwrap_or_default().score() - 0.10 * (1. - patch.quality);
                if score > best {
                    row.recommended = i;
                    best = score;
                }
            }
            row.selected = row.recommended;
        }
        let message = tr_format!(
            "{0} · Matched {1} of {2} faces",
            tr(engine),
            matched,
            rows.len()
        );
        self.update(Message::Review(rows, message));
        Ok(())
    }

    fn background(
        &mut self,
        base: &RgbaImage,
        gpu: &mut HeadlessGpu,
        area: [f32; 4],
    ) -> Result<(), String> {
        self.generated = None;
        let mut row = row(&self.ctx, base, area, false)?;
        let mut best = 0.;
        for i in 1..self.frames.len() {
            let Some(frame) = self.donor(i, gpu, RenderScale::Preview)? else {
                continue;
            };
            let Some(patch) = burst::align_background(base, &frame, area) else {
                continue;
            };
            let layer = patch
                .layer(&frame, String::new())
                .ok_or_else(invalid_patch)?;
            if patch.quality > best {
                row.recommended = row.options.len();
                best = patch.quality;
            }
            row.options.push(OptionView {
                texture: layer_preview(&self.ctx, &layer)?,
                source: Source::Donor(i, patch),
                label: filename(&self.frames[i].path),
                expression: None,
                detail: None,
            });
        }
        row.selected = row.recommended;
        let message = tr_format!(
            "Aligned backgrounds from {0} photos. Check for remaining objects.",
            row.options.len() - 1
        );
        self.update(Message::Review(vec![row], message));
        Ok(())
    }

    fn reconstruct(&mut self, gpu: &mut HeadlessGpu, area: [f32; 4]) -> Result<(), String> {
        let pixels = self.frames[0].load(&self.cache, gpu, RenderScale::Full)?;
        self.active()?;
        let (layer, engine) =
            super::fill::reconstruct(pixels, area, &self.models, &self.cancel, |p| {
                self.update(Message::Progress(p));
            })?;
        let option = OptionView {
            texture: layer_preview(&self.ctx, &layer)?,
            source: Source::Reconstruction,
            label: tr("Reconstructed").into(),
            expression: None,
            detail: None,
        };
        self.generated = Some(layer);
        self.update(Message::Reconstructed(option, engine));
        Ok(())
    }

    fn layers(
        &mut self,
        tool: Tool,
        gpu: &mut HeadlessGpu,
        chosen: Vec<(usize, Source)>,
    ) -> Result<Vec<ComposeLayer>, String> {
        let full_base = if tool == Tool::Detail {
            self.active()?;
            self.update(Message::Progress(
                tr("Loading full-resolution base…").into(),
            ));
            Some(rgba8(self.frames[0].load(
                &self.cache,
                gpu,
                RenderScale::Full,
            )?)?)
        } else {
            None
        };
        let mut layers = Vec::new();
        // Decode each selected donor once, even when it supplies several faces.
        for i in 1..self.frames.len() {
            let mut pixels = None;
            for &(index, source) in &chosen {
                let Source::Donor(id, patch) = source else {
                    continue;
                };
                if id != i {
                    continue;
                }
                self.active()?;
                let name = filename(&self.frames[i].path);
                let label = match tool {
                    Tool::Group => tr_format!("Person {0} · {1}", index + 1, name),
                    Tool::Remove => tr_format!("Background · {0}", name),
                    Tool::Detail => tr_format!("Detail · {0}", name),
                };
                self.update(Message::Progress(tr_format!("Preparing {0}…", label)));
                let donor = match pixels.as_ref() {
                    Some(img) => img,
                    None => pixels.insert(rgba8(self.frames[i].load(
                        &self.cache,
                        gpu,
                        RenderScale::Full,
                    )?)?),
                };
                let patch = match full_base.as_ref() {
                    Some(base) => burst::refine_detail_patch(base, donor, patch),
                    None => patch,
                };
                layers.push((index, patch.layer(donor, label).ok_or_else(invalid_patch)?));
            }
        }
        if chosen
            .iter()
            .any(|(_, s)| matches!(s, Source::Reconstruction))
        {
            layers.push((0, self.generated.take().ok_or_else(invalid_patch)?));
        }
        if layers.is_empty() || layers.len() != chosen.len() {
            return Err(invalid_patch());
        }
        layers.sort_by_key(|(index, _)| *index);
        Ok(layers.into_iter().map(|(_, layer)| layer).collect())
    }
}
