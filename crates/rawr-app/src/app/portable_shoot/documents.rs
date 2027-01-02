//! The package carries native recipes, never the sender's file references.
use super::archive::{self, Parts, bytes, invalid, parse, too_large};
use crate::i18n::tr;
use hmac_sha256::Hash;
use rawr_core::{
    ComposeAdjustment, ComposeDocument, ComposeLayerKind, ComposeLayerMask, EditRecipe,
    LiquifyMesh, Preset, SidecarDocument, SubMask,
};
use std::io::{self, Cursor};
use std::path::Path;

pub(super) fn check_jpeg(data: &[u8]) -> io::Result<()> {
    let (w, h) = image::ImageReader::with_format(Cursor::new(data), image::ImageFormat::Jpeg)
        .into_dimensions()
        .map_err(|_| invalid())?;
    if w == 0 || h == 0 || w.max(h) > 2560 {
        return Err(invalid());
    }
    image::load_from_memory_with_format(data, image::ImageFormat::Jpeg).map_err(|_| invalid())?;
    Ok(())
}

// The core codecs limit each compressed layer separately. Charge all compressed
// strings to a shared budget *before* retaining any decoded layers. Parse escaped
// strings too, so JSON escaping cannot bypass the check. Limit aggregate object
// counts as empty JSON objects can expand to large default recipes.
fn preflight(data: &[u8]) -> io::Result<()> {
    let mut budget = 256 * archive::MIB;
    let mut objects = 0;
    let mut last_key_is_z8_field = false;
    let mut i = 0;
    while i < data.len() {
        let c = data[i];
        i += 1;
        if c == b'{' {
            objects += 1;
            if objects > 100_000 {
                return Err(too_large());
            }
            last_key_is_z8_field = false;
        } else if matches!(c, b',' | b'}' | b']') {
            last_key_is_z8_field = false;
        }
        if c != b'"' {
            continue;
        }
        let start = i - 1;
        let mut escaped = false;
        while i < data.len() && data[i] != b'"' {
            if data[i] == b'\\' {
                escaped = true;
                i += 1;
            }
            i += 1;
        }
        if i >= data.len() {
            return Err(invalid());
        }
        i += 1;
        let token = &data[start..i];
        let mut look = i;
        while look < data.len() && data[look].is_ascii_whitespace() {
            look += 1;
        }
        if look < data.len() && data[look] == b':' {
            last_key_is_z8_field = if escaped {
                matches!(
                    parse::<String>(token)?.as_str(),
                    "alpha_r8" | "rgba8" | "alpha" | "pixels"
                )
            } else {
                matches!(
                    token,
                    b"\"alpha_r8\"" | b"\"rgba8\"" | b"\"alpha\"" | b"\"pixels\""
                )
            };
            continue;
        }
        if last_key_is_z8_field
            && (token.starts_with(b"\"z8:")
                || (escaped && parse::<String>(token)?.starts_with("z8:")))
        {
            // Reuse the native z8 codec, including its per-buffer safety limit.
            let field = [b"{\"alpha_r8\":".as_slice(), token, b"}"].concat();
            let mask: ComposeLayerMask = parse(&field)?;
            budget = budget
                .checked_sub(mask.alpha_r8.len())
                .ok_or_else(too_large)?;
        }
        last_key_is_z8_field = false;
    }
    Ok(())
}

fn file_ref() -> io::Error {
    io::Error::other(tr(
        "This shoot uses linked files. Embed linked images and remove external profiles, LUTs or skies before packing.",
    ))
}
fn area(w: u32, h: u32) -> io::Result<usize> {
    if w == 0 || h == 0 || w.max(h) > 32768 || u64::from(w) * u64::from(h) > 128 * 1024 * 1024 {
        return Err(invalid());
    }
    Ok(w as usize * h as usize)
}
fn recipe(r: &EditRecipe) -> io::Result<()> {
    if r.schema_version > rawr_core::RECIPE_SCHEMA_VERSION {
        return Err(invalid());
    }
    if r.lut_path.is_some() || r.dcp_path.is_some() || r.optics.custom_lcp_path.is_some() {
        return Err(file_ref());
    }
    if r.masks.len() > 64 {
        return Err(too_large());
    }
    for mask in &r.masks {
        if mask.sub_masks.len() > 256 {
            return Err(too_large());
        }
        for sub in &mask.sub_masks {
            if let SubMask::Raster {
                width,
                height,
                alpha_r8,
                subject_edges,
                ..
            } = sub
            {
                if area(*width, *height)? != alpha_r8.len() {
                    return Err(invalid());
                }
                if let Some(edges) = subject_edges
                    && (edges.settings.strokes.len() > 16_384
                        || edges.settings.background_samples.len() > 64)
                {
                    return Err(too_large());
                }
            }
        }
    }
    Ok(())
}

pub(super) fn preset(data: &[u8]) -> io::Result<Preset> {
    preflight(data)?;
    let p: Preset = parse(data)?;
    if p.built_in
        || p.id.is_empty()
        || p.id.len() > 256
        || p.id.contains(['/', '\\', ':'])
        || p.id == ".."
    {
        return Err(invalid());
    }
    recipe(&p.recipe)?;
    Ok(p)
}

fn check_doc(doc: &SidecarDocument) -> io::Result<()> {
    doc.validate_schema_version().map_err(|_| invalid())?;
    if doc.curation.rating > 5
        || doc.ai_enhance != Default::default()
        || doc.last_synced_xmp_hash.is_some()
    {
        return Err(invalid());
    }
    if doc.snapshots.len() > 512 || doc.virtual_copies.len() > 256 {
        return Err(too_large());
    }
    recipe(&doc.master)?;
    for s in &doc.snapshots {
        recipe(&s.recipe)?
    }
    for c in &doc.virtual_copies {
        if c.snapshots.len() > 512 {
            return Err(too_large());
        }
        recipe(&c.recipe)?;
        for s in &c.snapshots {
            recipe(&s.recipe)?
        }
    }
    Ok(())
}
pub(super) fn incoming(data: &[u8]) -> io::Result<SidecarDocument> {
    preflight(data)?;
    let doc: SidecarDocument = parse(data)?;
    check_doc(&doc)?;
    Ok(doc)
}

pub(super) fn local(path: &Path) -> io::Result<SidecarDocument> {
    let loaded = rawr_catalog::load_sidecar_checked(path);
    if let Some(err) = loaded.rawr_json_error {
        return Err(io::Error::other(err.to_string()));
    }
    Ok(loaded.doc)
}
pub(super) fn outgoing(path: &Path) -> io::Result<SidecarDocument> {
    portable(local(path)?)
}

// Working copies always have an authoritative native document. Read exactly
// that bounded file instead of following XMP or alternative sidecar spellings
// in a folder that may have come from a different machine.
pub(super) fn offline(data: &[u8]) -> io::Result<SidecarDocument> {
    preflight(data)?;
    portable(parse(data)?)
}

fn portable(mut doc: SidecarDocument) -> io::Result<SidecarDocument> {
    doc.ai_enhance = Default::default();
    doc.last_synced_xmp_hash = None;
    check_doc(&doc)?;
    Ok(doc)
}

fn mesh(m: &LiquifyMesh) -> io::Result<()> {
    let n = area(m.grid_w, m.grid_h)?;
    if m.grid_w < 2 || m.grid_h < 2 || m.dx.len() != n || m.dy.len() != n || m.freeze.len() != n {
        return Err(invalid());
    }
    Ok(())
}
fn check_compose(doc: &ComposeDocument) -> io::Result<()> {
    if doc.schema_version > rawr_core::COMPOSE_SCHEMA_VERSION
        || doc.base_photo_path.is_some()
        || doc.layers.len() > 512
    {
        return Err(invalid());
    }
    mesh(&doc.liquify)?;
    if let Some([w, h]) = doc.canvas.canvas_size_override {
        area(w, h)?;
    }
    // The renderer descends into group children. Reject ambiguous identities,
    // cycles and excessively deep trees before the document reaches that code.
    let layers: std::collections::HashMap<_, _> =
        doc.layers.iter().map(|l| (l.id.as_str(), l)).collect();
    if layers.len() != doc.layers.len() {
        return Err(invalid());
    }
    for layer in &doc.layers {
        let mut parent = layer.parent_group_id.as_deref();
        let mut depth = 0;
        while let Some(id) = parent {
            let group = layers.get(id).ok_or_else(invalid)?;
            depth += 1;
            if depth > 32 || !matches!(group.kind, ComposeLayerKind::Group { .. }) {
                return Err(invalid());
            }
            parent = group.parent_group_id.as_deref();
        }
        if let Some(mask) = &layer.mask
            && area(mask.width, mask.height)? != mask.alpha_r8.len()
        {
            return Err(invalid());
        }
        if let Some(m) = &layer.liquify {
            mesh(m)?;
        }
        match &layer.kind {
            ComposeLayerKind::ImageFile { .. }
            | ComposeLayerKind::Adjustment(ComposeAdjustment::ColorLookup3D {
                lut_path: Some(_),
                ..
            }) => return Err(file_ref()),
            ComposeLayerKind::SkyReplacement(s) if s.custom_sky_path.is_some() => {
                return Err(file_ref());
            }
            ComposeLayerKind::PixelLayer {
                width,
                height,
                rgba8,
            } => {
                let expected = area(*width, *height)? * 4;
                if rgba8.len() != expected
                    || layer.generative_fill.as_ref().is_some_and(|g| {
                        g.active_variant >= g.variants.len()
                            || g.variants.iter().any(|v| v.rgba8.len() != expected)
                    })
                {
                    return Err(invalid());
                }
            }
            _ => {
                if layer.generative_fill.is_some() {
                    return Err(invalid());
                }
            }
        }
    }
    Ok(())
}
pub(super) fn compose(data: &[u8]) -> io::Result<ComposeDocument> {
    preflight(data)?;
    let doc: ComposeDocument = parse(data)?;
    check_compose(&doc)?;
    Ok(doc)
}

pub(super) fn local_compose(path: &Path) -> io::Result<Option<ComposeDocument>> {
    let data = match archive::read_limited(
        &ComposeDocument::sidecar_path_for(path),
        archive::MAX_COMPOSE,
    ) {
        Ok(data) => data,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    preflight(&data)?;
    let mut doc: ComposeDocument = parse(&data)?;
    doc.base_photo_path = None;
    check_compose(&doc)?;
    Ok(Some(doc))
}

pub(super) fn parts(doc: &SidecarDocument, compose: &Option<ComposeDocument>) -> io::Result<Parts> {
    Ok(Parts {
        edits: Hash::hash(&bytes(&(
            &doc.master,
            &doc.snapshots,
            &doc.virtual_copies,
            &doc.active_copy_id,
        ))?),
        curation: Hash::hash(&bytes(&doc.curation)?),
        compose: Hash::hash(&bytes(compose)?),
    })
}
