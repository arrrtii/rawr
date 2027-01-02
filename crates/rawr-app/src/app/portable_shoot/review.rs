//! Match originals by content, then perform a three-way merge by independent
//! document groups. Keep only offsets and fingerprints while showing the list.
use super::super::types::BulkEditOutcome;
use super::archive::{self, Meta, Parts, Reader, Record, bytes, invalid};
use super::{Progress, changed, documents, package};
use crate::i18n::tr;
use hmac_sha256::Hash;
use rawr_catalog::CatalogService;
use rawr_core::{ComposeDocument, SidecarDocument, VirtualCopy};
use std::collections::{HashMap, HashSet};
use std::io;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Choice {
    Keep,
    Use,
    Copy,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Status {
    Missing,
    Duplicate,
    Unchanged,
    Safe,
    Conflict,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Snapshot {
    pub parts: Parts,
    pub rating: u8,
    pub masks: usize,
    pub layers: usize,
}
impl Snapshot {
    fn new(doc: &SidecarDocument, compose: &Option<ComposeDocument>) -> io::Result<Self> {
        Ok(Self {
            parts: documents::parts(doc, compose)?,
            rating: doc.curation.rating,
            masks: doc.active_recipe().masks.len(),
            layers: compose.as_ref().map_or(0, |c| c.layers.len()),
        })
    }
}
#[derive(Clone)]
pub(super) struct Row {
    offset: u64,
    pub meta: Meta,
    pub path: Option<PathBuf>,
    pub target: Option<PathBuf>,
    pub here: Option<Snapshot>,
    pub remote: Snapshot,
    pub status: Status,
    pub choice: Choice,
}
impl Row {
    pub fn edits(&self) -> bool {
        self.here.is_some_and(|s| {
            s.parts.edits != self.remote.parts.edits
                && self.meta.baseline.edits != self.remote.parts.edits
        })
    }
    pub fn curation(&self) -> bool {
        self.here.is_some_and(|s| {
            s.parts.curation != self.remote.parts.curation
                && self.meta.baseline.curation != self.remote.parts.curation
        })
    }
    pub fn compose(&self) -> bool {
        self.here.is_some_and(|s| {
            s.parts.compose != self.remote.parts.compose
                && self.meta.baseline.compose != self.remote.parts.compose
        })
    }
    fn classify(&self) -> Status {
        let Some(local) = self.here else {
            return Status::Missing;
        };
        let b = self.meta.baseline;
        let l = local.parts;
        if self.edits() && b.edits != l.edits
            || self.curation() && b.curation != l.curation
            || self.compose() && b.compose != l.compose
        {
            Status::Conflict
        } else if self.edits() || self.curation() || self.compose() {
            Status::Safe
        } else {
            Status::Unchanged
        }
    }
    fn checked(&self, reader: &mut Reader, p: &Progress) -> io::Result<Record> {
        let path = self.path.as_deref().ok_or_else(invalid)?;
        reader.seek(self.offset)?;
        let record = reader.photo(p)?;
        if record.meta != self.meta
            || Snapshot::new(&record.doc, &record.compose)? != self.remote
            || package::identify(path, p)? != self.meta.id
        {
            return Err(changed());
        }
        Ok(record)
    }
    fn current(&self, path: &Path) -> io::Result<(SidecarDocument, Option<ComposeDocument>)> {
        let doc = documents::local(path)?;
        let compose = documents::local_compose(path)?;
        if Some(Snapshot::new(&doc, &compose)?) != self.here {
            return Err(changed());
        }
        Ok((doc, compose))
    }
}

pub(super) struct Review {
    pub source: PathBuf,
    pub rows: Vec<Row>,
    pub selected: usize,
}

pub(super) fn scan(source: &Path, files: &[PathBuf], p: &Progress) -> io::Result<Review> {
    let mut reader = Reader::open(source, true)?;
    p.start(reader.header.photos * 2 + files.len());
    let mut rows = Vec::with_capacity(reader.header.photos);
    let mut ids = HashMap::new();
    let mut sizes = HashSet::new();
    for i in 0..reader.header.photos {
        let offset = reader.position()?;
        let record = reader.photo(p)?;
        if ids.insert(record.meta.id, i).is_some() {
            return Err(invalid());
        }
        let remote = Snapshot::new(&record.doc, &record.compose)?;
        if record.compose.is_none() && record.meta.baseline.compose != remote.parts.compose {
            return Err(invalid());
        }
        sizes.insert(record.meta.bytes);
        rows.push(Row {
            offset,
            meta: record.meta,
            path: None,
            target: None,
            here: None,
            remote,
            status: Status::Missing,
            choice: Choice::Keep,
        });
        p.step();
    }
    reader.finish()?;
    for path in files {
        p.check()?;
        if let Ok(len) = archive::regular(path, u64::MAX)
            && sizes.contains(&len)
            && let Some(&i) = ids.get(&package::identify(path, p)?)
            && rows[i].meta.bytes == len
        {
            let row = &mut rows[i];
            if row.path.is_some() || row.status == Status::Duplicate {
                row.status = Status::Duplicate;
                row.path = None;
            } else {
                row.path = Some(path.clone());
            }
        }
        p.step();
    }
    for row in &mut rows {
        p.check()?;
        if let Some(path) = &row.path {
            row.target = Some(rawr_platform::ai_cache::canonicalize_media_identity(path));
            row.here = Some(Snapshot::new(
                &documents::local(path)?,
                &documents::local_compose(path)?,
            )?);
            row.status = row.classify();
            if row.status == Status::Safe {
                row.choice = Choice::Use;
            }
        }
        p.step();
    }
    // Keep decisions at the top even for a return with thousands of unchanged photos.
    rows.sort_by_key(|r| match r.status {
        Status::Conflict => 0,
        Status::Safe => 1,
        Status::Duplicate | Status::Missing => 2,
        Status::Unchanged => 3,
    });
    Ok(Review {
        source: source.into(),
        rows,
        selected: 0,
    })
}

fn merge(row: &Row, local: &mut SidecarDocument, incoming: SidecarDocument) {
    if row.choice == Choice::Copy && row.edits() {
        let mut i = local.virtual_copies.len() + 1;
        while local
            .virtual_copies
            .iter()
            .any(|v| v.id == format!("vc_{i}"))
        {
            i += 1;
        }
        local.virtual_copies.push(VirtualCopy {
            id: format!("vc_{i}"),
            name: tr("Returned edits").into(),
            recipe: incoming.active_recipe().clone(),
            snapshots: incoming.active_snapshots().to_vec(),
        });
    } else if row.choice == Choice::Use {
        if row.edits() {
            local.master = incoming.master;
            local.snapshots = incoming.snapshots;
            local.virtual_copies = incoming.virtual_copies;
            local.active_copy_id = incoming.active_copy_id;
        }
        if row.curation() {
            local.curation = incoming.curation
        }
    }
}

fn apply_one(
    row: &Row,
    reader: &mut Reader,
    service: &CatalogService,
    backup: &Path,
    p: &Progress,
    modified: &mut Vec<PathBuf>,
) -> io::Result<()> {
    let path = row.path.as_deref().ok_or_else(invalid)?;
    let incoming = row.checked(reader, p)?;
    let (mut doc, old) = row.current(path)?;
    let save_compose = row.choice == Choice::Use && row.compose();
    let save_doc = row.edits() || row.choice == Choice::Use && row.curation();
    let target = ComposeDocument::sidecar_path_for(path);
    let prior = if save_compose && old.is_some() {
        let data = archive::read_limited(&target, archive::MAX_COMPOSE)?;
        package::create(&backup.with_extension("rawrcomp"), &data)?;
        Some(Hash::hash(&data))
    } else {
        None
    };
    package::create(
        &backup.with_extension("map.json"),
        &bytes(&(path, &row.meta))?,
    )?;
    // Keep a directly usable native sidecar, plus any original XMP metadata the
    // local catalog does not represent in its curation fields.
    package::create(&backup.with_extension("rawr.json"), &bytes(&doc)?)?;
    if save_doc {
        for (ext, sidecar) in [
            ("xmp", rawr_platform::default_sidecar_path(path, "xmp")),
            (
                "full.xmp",
                rawr_platform::full_filename_sidecar_path(path, "xmp"),
            ),
        ] {
            match archive::read_limited(&sidecar, archive::MAX_EDITS) {
                Ok(data) => package::create(&backup.with_extension(ext), &data)?,
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => return Err(e),
            }
        }
    }
    merge(row, &mut doc, incoming.doc);
    let replacement = if save_compose {
        let mut compose = incoming.compose.ok_or_else(invalid)?;
        compose.base_photo_path = Some(path.to_owned());
        Some(bytes(&compose)?)
    } else {
        None
    };
    // Re-check the documents after staging backups, immediately before committing.
    let latest = row.current(path)?.0;
    doc.ai_enhance = latest.ai_enhance;
    doc.last_synced_xmp_hash = latest.last_synced_xmp_hash;
    p.check()?;
    if save_doc {
        if let Err(e) = service.persist_sidecar_staged(path, &doc) {
            if e.json_committed() {
                modified.push(path.to_owned());
            }
            return Err(io::Error::other(e.to_string()));
        }
        modified.push(path.to_owned());
    }
    if let Some(data) = replacement {
        match prior {
            Some(hash) => rawr_platform::replace_matching_file(&target, &data, hash)?,
            None => package::create(&target, &data)?,
        }
        if !save_doc {
            modified.push(path.to_owned())
        }
    }
    Ok(())
}

pub(super) fn apply(
    review: Review,
    service: &CatalogService,
    root: &Path,
    p: &Progress,
) -> BulkEditOutcome {
    let mut modified_paths = Vec::new();
    let mut backup = root.join("Portable Shoot Backups");
    let result = (|| -> io::Result<()> {
        let mut reader = Reader::open(&review.source, true)?;
        std::fs::create_dir_all(&backup)?;
        backup = tempfile::Builder::new()
            .prefix("Merge ")
            .tempdir_in(&backup)?
            .keep();
        for (i, row) in review.rows.iter().enumerate() {
            if row.choice == Choice::Keep {
                continue;
            }
            p.check()?;
            let base = backup.join(format!("{:04}", i + 1));
            apply_one(row, &mut reader, service, &base, p, &mut modified_paths)
                .map_err(|e| io::Error::other(format!("{} - {e}", row.meta.title)))?;
            p.step();
        }
        Ok(())
    })();
    let summary = tr_format!(
        "Updated {0} photos. Backups in {1}",
        modified_paths.len(),
        backup.display()
    );
    let first_error = result.err().map(|e| format!("{e} · {summary}"));
    BulkEditOutcome {
        summary,
        first_error,
        modified_paths,
    }
}

pub(super) fn compare(
    source: &Path,
    row: &Row,
    cache: &Path,
    p: &Progress,
) -> io::Result<[egui::ColorImage; 2]> {
    let path = row.path.as_deref().ok_or_else(invalid)?;
    let mut record = row.checked(&mut Reader::open(source, true)?, p)?;
    let (doc, mut compose) = row.current(path)?;
    p.check()?;
    // Both alternatives retain the original computer's AI enhancement layers.
    // Only the validated local sidecar can nominate a cache file.
    let decoded = match super::super::decode_gpu::load_active_ai_decoded_for_sidecar_checked(
        &doc, path, cache,
    )
    .map_err(io::Error::other)?
    {
        Some(image) => image,
        None => rawr_decode::DecodeChain::new()
            .decode_path(path)
            .map_err(|e| io::Error::other(e.to_string()))?,
    };
    p.check()?;
    let mut gpu = rawr_gpu::HeadlessGpu::new().map_err(|e| io::Error::other(e.to_string()))?;
    let mut render = |doc: &SidecarDocument,
                      compose: Option<&mut ComposeDocument>|
     -> io::Result<egui::ColorImage> {
        p.check()?;
        let (w, h, pixels) = gpu
            .pipeline
            .try_render_analysis_rgba16_srgb(
                &gpu.device,
                &gpu.queue,
                &decoded,
                doc.active_recipe(),
                480,
            )
            .map_err(|e| io::Error::other(e.to_string()))?;
        let (w, h, pixels) = if let Some(c) = compose {
            p.check()?;
            if let Some([cw, ch]) = c.canvas.canvas_size_override {
                let scale = 480.0 / cw.max(ch) as f32;
                c.canvas.canvas_size_override = Some([
                    (cw as f32 * scale).max(1.0) as u32,
                    (ch as f32 * scale).max(1.0) as u32,
                ]);
            }
            crate::export_dialog::try_composite_rawrcomp_onto_rgba16_srgb(w, h, pixels, c, None)
                .map_err(io::Error::other)?
        } else {
            (w, h, pixels)
        };
        if w == 0 || h == 0 || w.max(h) > 2048 || pixels.len() != w as usize * h as usize * 4 {
            return Err(invalid());
        }
        let rgba: Vec<u8> = pixels
            .into_iter()
            .map(|v| ((u32::from(v) + 128) / 257) as u8)
            .collect();
        Ok(egui::ColorImage::from_rgba_unmultiplied(
            [w as usize, h as usize],
            &rgba,
        ))
    };
    let here = render(&doc, compose.as_mut())?;
    let edits = if row.edits() { &record.doc } else { &doc };
    let layers = if row.compose() {
        record.compose.as_mut()
    } else {
        compose.as_mut()
    };
    Ok([here, render(edits, layers)?])
}
