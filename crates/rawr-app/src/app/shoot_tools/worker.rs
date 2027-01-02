use super::super::{
    batch_history::Change as Undo, decode_gpu::load_active_ai_decoded_for_sidecar_checked,
    types::BulkEditOutcome,
};
use super::{
    Image, MAX_LOCAL_MASKS, Message, Preview, RawrApp, Review, Row, Stage, Tool, delivery, look,
    name, people, timeline,
};
use crate::i18n::tr;
use rawr_ai::{DetectedPerson, ModelManager};
use rawr_catalog::{CatalogService, load_sidecar_checked};
use rawr_core::{ComposeDocument, EditRecipe, LocalMask, SidecarDocument};
use rawr_decode::{DecodeChain, DecodedImage};
use rawr_gpu::HeadlessGpu;
use rawr_platform::ai_cache::canonicalize_media_identity;
use std::{
    hash::{DefaultHasher, Hash, Hasher},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::SystemTime,
};

pub(super) struct Change {
    pub(super) snapshot: Snapshot,
    pub mapping: Vec<Option<usize>>,
    pub tracking: people::Matches,
    faces: Vec<[f32; 4]>,
    // Store only new layers and controls, compressed via the sidecar codec.
    look: Option<Vec<u8>>,
    object: Option<Vec<u8>>,
    pub timeline: Option<timeline::Patch>,
}
impl Change {
    pub fn valid(&self) -> bool {
        self.object.is_some()
            || self.look.is_some()
            || self.timeline.is_some()
            || self.mapping.iter().any(Option::is_some)
    }
}

#[derive(Clone, PartialEq)]
pub(super) struct Snapshot {
    identity: PathBuf,
    len: u64,
    modified: SystemTime,
    edits: u64,
}
impl Snapshot {
    pub(super) fn read(path: &Path, doc: &SidecarDocument) -> Result<Self, String> {
        let metadata = path.metadata().map_err(|e| e.to_string())?;
        let mut hash = DefaultHasher::new();
        serde_json::to_vec(&(&doc.active_copy_id, &doc.ai_enhance, doc.active_recipe()))
            .map_err(|e| e.to_string())?
            .hash(&mut hash);
        Ok(Self {
            identity: canonicalize_media_identity(path),
            len: metadata.len(),
            modified: metadata.modified().map_err(|e| e.to_string())?,
            edits: hash.finish(),
        })
    }
    pub(super) fn checked(&self, path: &Path) -> Result<SidecarDocument, String> {
        let doc = load(path)?;
        if *self != Self::read(path, &doc)? {
            return Err(tr("Source or edits changed after review. Skipped.").into());
        }
        Ok(doc)
    }
}
fn load(path: &Path) -> Result<SidecarDocument, String> {
    let loaded = load_sidecar_checked(path);
    if let Some(e) = loaded.rawr_json_error {
        return Err(e.to_string());
    }
    Ok(loaded.doc)
}
fn face_previews(faces: &[DetectedPerson]) -> Vec<Preview> {
    faces
        .iter()
        .map(|f| {
            egui::ColorImage::from_rgba_unmultiplied(
                [f.thumb_w as usize, f.thumb_h as usize],
                &f.thumb_rgba8,
            )
            .into()
        })
        .collect()
}
struct Engine {
    lenses: Arc<rawr_optics::LensDatabase>,
    models: ModelManager,
    cache: PathBuf,
    cancel: Arc<AtomicBool>,
    gpu: Option<HeadlessGpu>,
}
impl Engine {
    fn new(app: &RawrApp, cancel: Arc<AtomicBool>) -> Self {
        Self {
            lenses: app.lens_db.clone(),
            models: app.develop_state.model_manager.clone(),
            cache: app.ai_cache_dir.clone(),
            cancel,
            gpu: None,
        }
    }
    fn check(&self) -> Result<(), String> {
        if self.cancel.load(Ordering::Acquire) {
            Err(tr("Cancelled").into())
        } else {
            Ok(())
        }
    }
    fn gpu(&mut self) -> Result<&mut HeadlessGpu, String> {
        if self.gpu.is_none() {
            self.gpu =
                Some(HeadlessGpu::with_lens_db(self.lenses.clone()).map_err(|e| e.to_string())?);
        }
        self.gpu
            .as_mut()
            .ok_or_else(|| tr("GPU unavailable").into())
    }
    fn decode(&self, path: &Path, doc: &SidecarDocument) -> Result<DecodedImage, String> {
        self.check()?;
        if let Some(decoded) = load_active_ai_decoded_for_sidecar_checked(doc, path, &self.cache)? {
            return Ok(decoded);
        }
        DecodeChain::new()
            .decode_path(path)
            .map_err(|e| e.to_string())
    }
    fn render(&mut self, photo: &DecodedImage, recipe: &EditRecipe) -> Result<Image, String> {
        self.render_sized(photo, recipe, 1024)
    }
    fn render_sized(
        &mut self,
        photo: &DecodedImage,
        recipe: &EditRecipe,
        max_edge: u32,
    ) -> Result<Image, String> {
        self.check()?;
        let gpu = self.gpu()?;
        let (w, h, pixels) = gpu
            .pipeline
            .try_render_analysis_rgba16_srgb(&gpu.device, &gpu.queue, photo, recipe, max_edge)
            .map_err(|e| e.to_string())?;
        if w == 0 || h == 0 || pixels.len() != w as usize * h as usize * 4 {
            return Err(tr("Empty preview.").into());
        }
        Ok(Image { w, h, pixels })
    }
    // Rebuild any matte on the destination from the transferred background
    // hints and the new semantic seed. Never copy a source alpha map.
    fn refresh_mattes(
        &mut self,
        decoded: &DecodedImage,
        recipe: &mut EditRecipe,
        requests: &[(usize, usize)],
    ) -> Result<(), String> {
        use rawr_core::SubMask;
        let mut masks = std::mem::take(&mut recipe.masks);
        let result = requests.iter().try_for_each(|&(mask, part)| {
            self.check()?;
            let component = &mut masks[mask].sub_masks[part];
            let mut seed = component.clone();
            if let SubMask::Raster { subject_edges, .. } = &mut seed {
                *subject_edges = Some(Box::default());
            }
            recipe.masks = vec![LocalMask {
                sub_masks: vec![seed],
                enabled: false,
                ..Default::default()
            }];
            let gpu = self.gpu()?;
            let (w, h, pixels) = gpu
                .pipeline
                .render_matting_input(&gpu.device, &gpu.queue, decoded, recipe)
                .map_err(|e| e.to_string())?;
            let strands = gpu
                .pipeline
                .readback_matting_strands(&gpu.device, &gpu.queue)
                .map_err(|e| e.to_string())?;
            let matte = rawr_ai::matting::refine_subject_with_strands(
                &pixels,
                (w, h),
                component,
                Some(&strands),
                &self.models,
                &self.cancel,
                |_, _| {},
            )
            .map_err(|e| tr_format!("AI Matting failed. Skipped this photo. {0}", e))?;
            if let SubMask::Raster {
                subject_edges: Some(edges),
                ..
            } = component
            {
                edges.matte = Some(matte);
            }
            Ok(())
        });
        recipe.masks = masks;
        result
    }

    fn inspect(&mut self, recipe: &EditRecipe) -> Result<Vec<String>, String> {
        let mut notes = Vec::new();
        for (i, m) in recipe.masks.iter().enumerate().take(MAX_LOCAL_MASKS) {
            if !m.enabled || m.ai_stale || !m.has_ai_source() {
                continue;
            }
            self.check()?;
            let gpu = self.gpu()?;
            gpu.pipeline.update_develop(
                &gpu.device,
                &gpu.queue,
                recipe,
                rawr_gpu::OverlayOptions::capture(i),
            );
            let (w, h, pixels) = gpu
                .pipeline
                .readback_after_rgba16_srgb(&gpu.device, &gpu.queue)
                .ok_or_else(|| tr("Could not check the mask.").to_owned())?;
            let issues =
                crate::develop_panel::masks_inspector::inspect(m.id.clone(), w, h, &pixels)
                    .issue_count();
            if issues > 0 {
                notes.push(tr_format!(
                    "Check {0} in Mask Inspector ({1} possible edges).",
                    m.name,
                    issues
                ));
            }
        }
        Ok(notes)
    }
}

pub(super) struct Scan {
    tool: Tool,
    paths: Vec<PathBuf>,
    active: Option<(PathBuf, SidecarDocument, Option<String>)>,
    in_memory: Option<Arc<DecodedImage>>,
    seen: std::collections::HashSet<PathBuf>,
    options: look::Options,
    edge: u32,
    compose: bool,
    engine: Engine,
    portraits: Option<people::Portraits>,
    track_brushes: bool,
    brush_source: Option<people::Reference>,
    use_person: Vec<bool>,
    reference: Option<look::Measures>,
    object: Option<LocalMask>,
    quality: delivery::Set,
    timeline_metas: Vec<timeline::FrameMeta>,
}
impl Scan {
    pub fn new(app: &RawrApp, review: &Review) -> Self {
        // Share a ~96 MiB pixel budget across rows. The UI uploads only visible previews.
        let edge = ((12_000_000. / review.paths.len().max(1) as f32).sqrt() as u32).clamp(48, 480);
        let in_memory = app
            .selected
            .is_none()
            .then(|| app.decoded.clone())
            .flatten();
        let active = (review.tool != Tool::Timeline).then(|| {
            // Only the working copy may contain unsaved adjustments. Don't
            // copy unrelated virtual versions or snapshots into the worker.
            let mut doc = SidecarDocument {
                master: app.recipe.clone(),
                active_copy_id: app.sidecar.active_copy_id.clone(),
                ai_enhance: app.sidecar.ai_enhance.clone(),
                ..Default::default()
            };
            doc.curation.flag = app.sidecar.curation.flag;
            (
                app.selected.clone().unwrap_or_default(),
                doc,
                app.sidecar_load_error.clone(),
            )
        });
        let timeline_metas = review
            .timeline
            .as_ref()
            .map(|t| t.initial_metas.clone())
            .unwrap_or_default();
        Self {
            tool: review.tool,
            paths: review.paths.clone(),
            active,
            in_memory,
            seen: Default::default(),
            options: review.options,
            edge,
            compose: review.export.is_none() || app.export.include_compose_layers,
            engine: Engine::new(app, review.cancel.clone()),
            portraits: None,
            track_brushes: review.track_brushes,
            brush_source: None,
            use_person: Vec::new(),
            reference: None,
            object: None,
            quality: Default::default(),
            timeline_metas,
        }
    }
    pub fn run(mut self, send: &impl Fn(Message) -> bool) -> Result<(), String> {
        if self.tool == Tool::Timeline {
            return self.run_timeline(send);
        }
        for (i, path) in std::mem::take(&mut self.paths).into_iter().enumerate() {
            self.engine.check()?;
            let source = i == 0 && self.tool != Tool::Check;
            let row = match self.photo(&path, source, send) {
                Ok(photo) => photo,
                Err(err) if source => return Err(format!("{} — {err}", name(&path))),
                Err(err) => Row {
                    path,
                    notes: vec![err],
                    before: None,
                    after: None,
                    faces: Vec::new(),
                    selected: false,
                    change: None,
                    failed: true,
                },
            };
            if !send(Message::Photo(Box::new(row))) {
                break;
            }
        }
        Ok(())
    }
    fn run_timeline(mut self, send: &impl Fn(Message) -> bool) -> Result<(), String> {
        let mut metas = std::mem::take(&mut self.timeline_metas);
        if metas.is_empty() {
            metas = std::mem::take(&mut self.paths)
                .into_iter()
                .map(|path| timeline::FrameMeta {
                    path,
                    ..Default::default()
                })
                .collect();
        }
        for meta in &mut metas {
            self.engine.check()?;
            meta.enrich_from_disk();
        }
        timeline::sort_chronologically(&mut metas);
        for mut meta in metas {
            self.engine.check()?;
            let (row, frame) = match self.timeline_photo(&mut meta) {
                Ok((row, lighting, original)) => (
                    row,
                    timeline::ScannedFrame {
                        meta,
                        lighting: Some(lighting),
                        original,
                        failed: false,
                    },
                ),
                Err(err) => (
                    Row {
                        path: meta.path.clone(),
                        notes: vec![err],
                        before: None,
                        after: None,
                        faces: Vec::new(),
                        selected: false,
                        change: None,
                        failed: true,
                    },
                    timeline::ScannedFrame {
                        meta,
                        lighting: None,
                        original: Default::default(),
                        failed: true,
                    },
                ),
            };
            if !send(Message::TimelinePhoto(Box::new(row), Box::new(frame))) {
                break;
            }
        }
        Ok(())
    }

    fn timeline_photo(
        &mut self,
        meta: &mut timeline::FrameMeta,
    ) -> Result<(Row, timeline::LightingStats, timeline::Adjustments), String> {
        // The active photo was flushed before opening Timeline. Use the same
        // persisted baseline for scan, preview and guarded application.
        let doc = load(&meta.path)?;
        let snapshot = Snapshot::read(&meta.path, &doc)?;
        if !self.seen.insert(snapshot.identity.clone()) {
            return Err(tr("Duplicate path to an already reviewed photo.").into());
        }
        let decoded = self.engine.decode(&meta.path, &doc)?;
        meta.enrich_from_decoded(&decoded.metadata);
        let recipe = doc.active_recipe();
        let image = self
            .engine
            .render_sized(&decoded, recipe, self.edge.max(320))?;
        let lighting = if recipe.is_neutral() {
            timeline::LightingStats::from(&look::Stats::from_frame(&image))
        } else {
            let neutral = self
                .engine
                .render_sized(&decoded, &EditRecipe::default(), 256)?;
            timeline::LightingStats::from(&look::Stats::from_frame(&neutral))
        };
        let row = Row {
            path: meta.path.clone(),
            before: Some(image.thumb(self.edge).into()),
            after: None,
            faces: Vec::new(),
            notes: Vec::new(),
            selected: false,
            change: Some(Change {
                snapshot,
                mapping: Vec::new(),
                tracking: Default::default(),
                faces: Vec::new(),
                look: None,
                object: None,
                timeline: None,
            }),
            failed: false,
        };
        Ok((row, lighting, timeline::Adjustments::from_recipe(recipe)))
    }
    fn photo(
        &mut self,
        path: &Path,
        source: bool,
        send: &impl Fn(Message) -> bool,
    ) -> Result<Row, String> {
        let doc = match self.active.take_if(|(p, _, _)| p == path) {
            Some((_, _, Some(e))) => return Err(e),
            Some((_, doc, None)) => doc,
            None => load(path)?,
        };
        let recipe = doc.active_recipe();
        let change = if !source && self.tool != Tool::Check {
            Some(Change {
                snapshot: Snapshot::read(path, &doc)?,
                mapping: Vec::new(),
                tracking: Default::default(),
                faces: Vec::new(),
                look: None,
                object: None,
                timeline: None,
            })
        } else {
            None
        };
        if self.tool != Tool::Check {
            let identity = change
                .as_ref()
                .map(|c| c.snapshot.identity.clone())
                .unwrap_or_else(|| canonicalize_media_identity(path));
            if !self.seen.insert(identity) {
                return Err(tr("Duplicate path to an already reviewed photo.").into());
            }
        }
        let decoded = if path.as_os_str().is_empty() {
            self.in_memory
                .clone()
                .ok_or_else(|| tr("No image available.").to_owned())?
        } else {
            Arc::new(self.engine.decode(path, &doc)?)
        };
        let mut image = self.engine.render(&decoded, recipe)?;
        let mut row = Row {
            path: path.to_owned(),
            before: None,
            after: None,
            faces: Vec::new(),
            notes: Vec::new(),
            selected: false,
            change,
            failed: false,
        };
        match self.tool {
            Tool::Object(index) => {
                if source {
                    self.object = Some(
                        recipe
                            .masks
                            .get(index)
                            .ok_or_else(|| tr("The selected mask has changed.").to_owned())?
                            .clone(),
                    );
                } else if let (Some(template), Some(change)) = (&self.object, &mut row.change) {
                    let mask =
                        super::object::rebuild(template, recipe, &image, &self.engine.models)?;
                    self.engine.check()?;
                    change.object = Some(serde_json::to_vec(&mask).map_err(|e| e.to_string())?);
                    let mut new = recipe.clone();
                    new.masks.push(mask);
                    let after = self.engine.render(&decoded, &new)?;
                    row.after = Some(after.thumb(self.edge).into());
                    // A point or person index may describe a different subject on this frame.
                    row.selected = false;
                }
            }
            Tool::People => self.match_faces(&mut row, recipe, &image, send)?,
            Tool::Look => {
                let stats = look::Measures::new(&image, self.options, &self.engine.models);
                if let (Some(reference), Some(change)) = (&self.reference, &mut row.change) {
                    let mut new = recipe.clone();
                    row.notes = stats.fit(reference, self.options, &mut new)?;
                    if new != *recipe {
                        let after = self.engine.render(&decoded, &new)?;
                        row.after = Some(after.thumb(self.edge).into());
                        row.selected = true;
                        let additions = new.masks.split_off(recipe.masks.len());
                        let delta = EditRecipe {
                            exposure: new.exposure,
                            contrast: new.contrast,
                            temperature: new.temperature,
                            tint: new.tint,
                            shadows: new.shadows,
                            saturation: new.saturation,
                            hsl: new.hsl,
                            masks: additions,
                            ..Default::default()
                        };
                        change.look = Some(serde_json::to_vec(&delta).map_err(|e| e.to_string())?);
                    } else {
                        row.notes.push(tr("No adjustments needed.").into());
                    }
                } else {
                    self.reference = Some(stats);
                }
            }
            Tool::Timeline => {}
            Tool::Check => {
                row.notes = self.engine.inspect(recipe)?;
                let mut composed = false;
                let file = ComposeDocument::sidecar_path_for(path);
                if self.compose
                    && !path.as_os_str().is_empty()
                    && file.try_exists().map_err(|e| e.to_string())?
                {
                    let mut project =
                        ComposeDocument::load_from_path(&file).map_err(|e| e.to_string())?;
                    if project.has_non_default_edits() {
                        let gpu = self.engine.gpu()?;
                        gpu.resolve_live_masks(recipe, &mut project)
                            .map_err(|e| e.to_string())?;
                        let (w, h, pixels) =
                            crate::export_dialog::try_composite_rawrcomp_onto_rgba16_srgb(
                                image.w,
                                image.h,
                                image.pixels,
                                &project,
                                Some((&gpu.device, &gpu.queue)),
                            )?;
                        image = Image { w, h, pixels };
                        composed = true;
                    }
                }
                row.notes.extend(self.quality.inspect(
                    &image,
                    &doc,
                    &name(path),
                    &self.engine.models,
                    composed,
                ));
            }
        }
        row.before = Some(image.thumb(self.edge).into());
        Ok(row)
    }
    fn match_faces(
        &mut self,
        row: &mut Row,
        recipe: &EditRecipe,
        image: &Image,
        send: &impl Fn(Message) -> bool,
    ) -> Result<(), String> {
        let portraits = people::Portraits::scan(image, &self.engine.models);
        row.faces = face_previews(&portraits.faces);
        if let (Some(reference), Some(change)) = (&self.portraits, &mut row.change) {
            change.mapping = reference.suggest(&portraits);
            if let Some(source) = &self.brush_source {
                change.tracking = source.track(image, &portraits.faces, &self.engine.cancel)?;
            }
            for (from, (choice, enabled)) in
                change.mapping.iter_mut().zip(&self.use_person).enumerate()
            {
                if !enabled || choice.is_some_and(|to| !change.tracking.permits(from, to)) {
                    *choice = None;
                }
            }
            change.faces = portraits.faces.iter().map(|f| f.face_box_uv).collect();
            row.selected = change.valid();
            if row.faces.is_empty() {
                row.notes.push(tr("No faces found.").into());
            } else if change
                .mapping
                .iter()
                .zip(&self.use_person)
                .any(|(m, enabled)| *enabled && m.is_none())
            {
                row.notes
                    .push(tr("Some faces need review. Unassigned people are skipped.").into());
            }
        } else {
            let mut groups = people::templates(recipe, portraits.faces.len(), self.track_brushes);
            if self.track_brushes {
                self.brush_source = people::Reference::new(image, &portraits.faces, &mut groups)?;
                if self.brush_source.is_none() {
                    return Err(tr("No brush marks could be assigned to one face. Refresh stale masks or try a single-person portrait.").into());
                }
            }
            self.use_person = groups.iter().map(|g| !g.is_empty()).collect();
            if !self.use_person.iter().any(|b| *b) {
                return Err(tr("Use a reference with a detected face and a People or Under Eyes mask for that person. Refresh stale masks first.").into());
            }
            if groups.iter().map(Vec::len).sum::<usize>() != recipe.masks.len() {
                row.notes
                    .push(tr("Unsupported masks stay on the reference.").into());
            }
            self.portraits = Some(portraits);
            send(Message::Reference(groups));
        }
        Ok(())
    }
}

struct Apply {
    engine: Engine,
    groups: Vec<Vec<LocalMask>>,
    progress: Arc<AtomicUsize>,
}
impl Apply {
    fn prepare(
        &mut self,
        path: &Path,
        change: Change,
    ) -> Result<(SidecarDocument, EditRecipe), String> {
        let mut doc = change.snapshot.checked(path)?;
        let before = doc.active_recipe().clone();
        if let Some(data) = change.object {
            let mask = serde_json::from_slice(&data).map_err(|e| e.to_string())?;
            doc.active_recipe_mut().masks.push(mask);
        } else if let Some(patch) = change.timeline {
            patch.apply(doc.active_recipe_mut());
        } else if let Some(data) = change.look {
            let patch: EditRecipe = serde_json::from_slice(&data).map_err(|e| e.to_string())?;
            let r = doc.active_recipe_mut();
            r.exposure = patch.exposure;
            r.temperature = patch.temperature;
            r.tint = patch.tint;
            r.contrast = patch.contrast;
            r.shadows = patch.shadows;
            r.saturation = patch.saturation;
            r.hsl = patch.hsl;
            r.masks.extend(patch.masks);
        } else {
            let decoded = self.engine.decode(path, &doc)?;
            let image = self.engine.render(&decoded, &before)?;
            let mattes = people::rebuild(
                doc.active_recipe_mut(),
                &self.groups,
                &change.mapping,
                &change.faces,
                &image,
                &self.engine.models,
                &change.tracking,
            )?;
            if !mattes.is_empty() {
                self.engine
                    .refresh_mattes(&decoded, doc.active_recipe_mut(), &mattes)?;
            }
        }
        // Re-read after inference. Retain curation and unrelated virtual copies
        // edited while the worker was busy, but never overwrite changed settings.
        let mut latest = change.snapshot.checked(path)?;
        std::mem::swap(latest.active_recipe_mut(), doc.active_recipe_mut());
        self.engine.check()?;
        Ok((latest, before))
    }
    fn run(
        mut self,
        svc: &CatalogService,
        work: Vec<(PathBuf, Change)>,
        undo: mpsc::Sender<(bool, super::super::batch_history::Batch)>,
    ) -> BulkEditOutcome {
        let mut first_error = None;
        let mut modified_paths = Vec::new();
        let mut changes = Vec::new();
        for (i, (path, change)) in work.into_iter().enumerate() {
            if self.engine.check().is_err() {
                break;
            }
            self.progress.store(i, Ordering::Release);
            let mut report = |msg: String| {
                first_error.get_or_insert_with(|| format!("{} — {msg}", name(&path)));
            };
            let (doc, before) = match self.prepare(&path, change) {
                Ok(pair) => pair,
                Err(e) => {
                    if self.engine.check().is_ok() {
                        report(e);
                    }
                    continue;
                }
            };
            if before == *doc.active_recipe() {
                continue;
            }
            let undo_entry = match Undo::reviewed(&before, &doc) {
                Ok(entry) => entry,
                Err(e) => {
                    report(e.to_string());
                    continue;
                }
            };
            if self.engine.check().is_err() {
                break;
            }
            if let Err(e) = svc.persist_sidecar_staged(&path, &doc) {
                report(e.to_string());
                if !e.json_committed() {
                    continue;
                }
            }
            changes.push((path.clone(), undo_entry));
            modified_paths.push(path);
        }
        let _ = undo.send((false, changes));
        let summary = if self.engine.check().is_err() {
            tr_format!(
                "Stopped. Updated {0} photos before cancellation.",
                modified_paths.len()
            )
        } else {
            tr_format!(
                "Updated {0} photos. Use Undo sync to revert.",
                modified_paths.len()
            )
        };
        BulkEditOutcome {
            summary,
            modified_paths,
            first_error,
        }
    }
}
use std::sync::mpsc;
impl Review {
    pub(super) fn apply(&mut self, app: &mut RawrApp) {
        if !app.can_start_bulk_edit() {
            return;
        }
        let targets: Vec<_> = self
            .rows
            .iter()
            .filter(|r| r.selected())
            .map(|r| r.path.clone())
            .collect();
        if targets.is_empty() {
            return;
        }
        let touches_active = targets.iter().any(|p| Some(p) == app.selected.as_ref());
        if touches_active {
            if self.tool != Tool::Timeline {
                return;
            }
            if !app.flush_active_photo_edits_before_transition()
                || app.sidecar_dirty
                || app.sidecar_load_error.is_some()
                || app.sidecar.active_recipe() != &app.recipe
            {
                return;
            }
        }
        if let Some(session) = &mut self.timeline {
            session.preview.stop();
        }
        let work: Vec<_> = self
            .rows
            .iter_mut()
            .filter(|r| r.selected())
            .filter_map(|r| Some((r.path.clone(), r.change.take()?)))
            .collect();
        let undo = app.batch_history.start();
        let progress = Arc::new(AtomicUsize::new(0));
        self.stage = Stage::Applying(progress.clone());
        self.paths = targets;
        let apply = Apply {
            engine: Engine::new(app, self.cancel.clone()),
            groups: std::mem::take(&mut self.groups),
            progress,
        };
        let identities = work
            .iter()
            .map(|(_, change)| change.snapshot.identity.clone())
            .collect();
        app.spawn_prepared_bulk_edit(identities, self.paths.len(), move |svc| {
            apply.run(svc, work, undo)
        });
    }
}
