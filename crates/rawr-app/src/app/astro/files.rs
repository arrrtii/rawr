//! All outputs are new files. Imported names are only matched to selected files.
mod detail;
#[cfg(test)]
mod tests;
mod tiff;

use super::{check, recipe::Recipe, scan::Scan};
use crate::i18n::tr;
use rawr_catalog::CatalogService;
use rawr_merge::LinearFrame;
use rawr_platform::{AtomicWriteError, Durability, atomic_create_new_with_status_mtime};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    fs,
    io::{self, Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Output {
    Master,
    Starless,
    Stars,
    Mosaic,
    Photometry,
    Fits,
    Dng,
    Tiff,
    /// Full-resolution center in output pixels, independent of the screen stretch.
    Detail([u32; 2]),
    /// A larger 1:1 crop sampled directly from the edited image.
    Crop([u32; 2]),
    Setup,
}

#[derive(Serialize, Deserialize)]
struct Setup {
    version: u32,
    files: Vec<(String, u64)>,
    recipe: Recipe,
}

const LIMIT: u64 = 8 * 1024 * 1024;
fn names(paths: &[PathBuf]) -> Result<Vec<(String, u64)>, String> {
    let mut files = Vec::new();
    for path in paths {
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| tr("Unsupported setup filename.").to_owned())?;
        let size = path.metadata().map_err(|e| e.to_string())?.len();
        let key = (name.to_owned(), size);
        if files.contains(&key) {
            return Err(tr("Two files have the same name and size. Give them distinct names before saving a setup.").into());
        }
        files.push(key);
    }
    Ok(files)
}

pub(super) fn load_setup(
    path: &Path,
    inputs: &[PathBuf],
) -> Result<(Recipe, Vec<PathBuf>), String> {
    if !fs::metadata(path).map_err(|e| e.to_string())?.is_file() {
        return Err(tr("Astro setup must be a regular file.").into());
    }
    let mut buf = Vec::new();
    fs::File::open(path)
        .and_then(|f| f.take(LIMIT + 1).read_to_end(&mut buf))
        .map_err(|e| e.to_string())?;
    if buf.len() as u64 > LIMIT {
        return Err(tr("Astro setup exceeds the size limit.").into());
    }
    let mut setup: Setup = serde_json::from_slice(&buf).map_err(|e| e.to_string())?;
    if setup.version == 1 && setup.recipe.groups.is_empty() {
        setup.recipe.groups = vec![1; inputs.len()];
    }
    if !matches!(setup.version, 1 | 2) {
        return Err(tr("Unsupported Astro setup version.").into());
    }
    let mismatch = || {
        tr("Select the same lights and calibration files, then load the setup again.").to_owned()
    };
    if setup.files.len() != inputs.len() {
        return Err(mismatch());
    }
    setup.recipe.validate(inputs.len())?;
    let mut available: HashMap<_, _> = names(inputs)?
        .into_iter()
        .zip(inputs.iter().cloned())
        .collect();
    let paths = setup
        .files
        .iter()
        .map(|name| available.remove(name).ok_or_else(mismatch))
        .collect::<Result<Vec<_>, _>>()?;
    Ok((setup.recipe, paths))
}

fn free(path: &Path) -> io::Result<bool> {
    let mut suffix = path.as_os_str().to_owned();
    suffix.push(".rawr.json");
    let mut xmp = path.as_os_str().to_owned();
    xmp.push(".xmp");
    for p in [
        path.to_owned(),
        path.with_extension("rawr.json"),
        path.with_extension("xmp"),
        path.with_extension("XMP"),
        PathBuf::from(suffix),
        PathBuf::from(xmp),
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

fn destination(base: &Path, kind: Output, stop: &AtomicBool) -> Result<PathBuf, String> {
    let ext = match kind {
        Output::Master | Output::Fits | Output::Starless | Output::Stars | Output::Mosaic => "fits",
        Output::Photometry => "csv",
        Output::Dng => "dng",
        Output::Tiff => "tif",
        Output::Detail(_) | Output::Crop(_) => "png",
        Output::Setup => "rawrastro",
    };
    for n in 1..=999 {
        check(stop)?;
        let mut stem = base.file_stem().unwrap_or_default().to_owned();
        match kind {
            Output::Master => stem.push("_Master"),
            Output::Starless => stem.push("_Starless"),
            Output::Stars => stem.push("_Stars"),
            Output::Detail(_) => stem.push("_Detail"),
            Output::Crop(_) => stem.push("_Crop"),
            Output::Mosaic => stem.push("_Mosaic"),
            Output::Photometry => stem.push("_Photometry"),
            _ => (),
        }
        if n == 1 {
            stem.push(format!("_Astro.{ext}"))
        } else {
            stem.push(format!("_Astro_{n}.{ext}"))
        }
        let path = base.with_file_name(stem);
        if free(&path).map_err(|e| e.to_string())? {
            return Ok(path);
        }
    }
    Err(tr("No unused Astro filename is available.").into())
}

pub(super) struct Saved {
    pub path: PathBuf,
    pub warning: Option<String>,
    pub headroom: f32,
}

fn pack(frame: &LinearFrame, stop: &AtomicBool) -> Result<(Vec<u8>, f32), String> {
    if frame
        .rgb
        .par_iter()
        .any(|p| !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite())
    {
        return Err(tr("Astro output contains invalid pixel values.").into());
    }
    let white = frame
        .rgb
        .par_iter()
        .map(|p| p[0].max(p[1]).max(p[2]))
        .reduce(|| 1., f32::max);
    check(stop)?;
    let len = frame
        .rgb
        .len()
        .checked_mul(3)
        .ok_or_else(|| tr("Astro image is too large to encode.").to_owned())?;
    let mut pixels = Vec::new();
    pixels
        .try_reserve_exact(len)
        .map_err(|_| tr("Not enough memory to encode Linear DNG.").to_owned())?;
    pixels.resize(len, 0u16);
    pixels
        .par_chunks_exact_mut(3)
        .zip(&frame.rgb)
        .for_each(|(t, p)| {
            for (to, &v) in t.iter_mut().zip(p) {
                *to = (v / white * 65535.).round().clamp(0., 65535.) as u16
            }
        });
    check(stop)?;
    let output =
        rawr_export::encode_linear_dng_rgb16(frame.width, frame.height, &pixels, None, None)
            .map_err(|e| e.to_string())?;
    Ok((output, white.log2()))
}

pub(super) fn save(
    scan: &Scan,
    recipe: &Recipe,
    kind: Output,
    frame: Option<(&LinearFrame, &rawr_decode::FitsOutput)>,
    cache: Option<&Path>,
    stop: &AtomicBool,
) -> Result<Saved, String> {
    scan.verify(stop)?;
    recipe.validate(scan.paths.len())?;
    let output = destination(&scan.paths[recipe.stack.reference], kind, stop)?;
    let mut ev = 0.;
    let mut icc = None;
    let payload = match kind {
        Output::Setup => {
            let data = serde_json::to_vec(&Setup {
                version: 2,
                files: names(&scan.paths)?,
                recipe: recipe.clone(),
            })
            .map_err(|e| e.to_string())?;
            if data.len() as u64 > LIMIT {
                return Err(tr("Astro setup exceeds the size limit.").into());
            }
            Some(data)
        }
        Output::Dng => {
            let (bytes, shift) = pack(
                frame
                    .ok_or_else(|| tr("Missing full resolution result.").to_owned())?
                    .0,
                stop,
            )?;
            ev = shift;
            Some(bytes)
        }
        Output::Tiff => {
            frame.ok_or_else(|| tr("Missing full resolution result.").to_owned())?;
            icc = Some(tiff::encode_srgb_icc()?);
            None
        }
        Output::Detail(center) | Output::Crop(center) => {
            let (image, _) =
                frame.ok_or_else(|| tr("Missing full resolution result.").to_owned())?;
            Some(detail::encode(
                image,
                center,
                matches!(kind, Output::Crop(_)),
                stop,
            )?)
        }
        Output::Photometry => return Err(tr("Missing photometry table.").into()),
        Output::Fits | Output::Master | Output::Starless | Output::Stars | Output::Mosaic => None,
    };
    publish(
        scan,
        kind,
        output,
        Export {
            payload,
            frame,
            icc,
            ev,
        },
        cache,
        stop,
    )
}

struct Export<'a> {
    payload: Option<Vec<u8>>,
    frame: Option<(&'a LinearFrame, &'a rawr_decode::FitsOutput)>,
    icc: Option<Vec<u8>>,
    ev: f32,
}

pub(super) fn table(
    scan: &Scan,
    recipe: &Recipe,
    csv: String,
    cache: Option<&Path>,
    stop: &AtomicBool,
) -> Result<Saved, String> {
    let output = destination(
        &scan.paths[recipe.stack.reference],
        Output::Photometry,
        stop,
    )?;
    publish(
        scan,
        Output::Photometry,
        output,
        Export {
            payload: Some(csv.into_bytes()),
            frame: None,
            icc: None,
            ev: 0.,
        },
        cache,
        stop,
    )
}

fn publish(
    scan: &Scan,
    kind: Output,
    output: PathBuf,
    export: Export<'_>,
    cache: Option<&Path>,
    stop: &AtomicBool,
) -> Result<Saved, String> {
    check(stop)?;
    let Export {
        payload,
        frame,
        icc,
        ev,
    } = export;
    let result = atomic_create_new_with_status_mtime(&output, Durability::Durable, None, |file| {
        if let Some(data) = payload.as_ref() {
            for chunk in data.chunks(1024 * 1024) {
                if stop.load(Ordering::Acquire) {
                    return Err(io::Error::other(tr("Cancelled")));
                }
                file.write_all(chunk)?;
            }
        } else if kind == Output::Tiff {
            let (image, _) =
                frame.ok_or_else(|| io::Error::other(tr("Missing full resolution result.")))?;
            let profile = icc
                .as_deref()
                .ok_or_else(|| io::Error::other(tr("Missing sRGB ICC profile.")))?;
            let mut writer = io::BufWriter::with_capacity(256 * 1024, file);
            tiff::write_srgb16_tiff(&mut writer, image, Some(profile), stop)?;
            writer.flush()?;
        } else {
            let (image, metadata) =
                frame.ok_or_else(|| io::Error::other(tr("Missing full resolution result.")))?;
            let mut writer = io::BufWriter::with_capacity(256 * 1024, file);
            rawr_decode::write_fits_image(
                &mut writer,
                image.width,
                image.height,
                &image.rgb,
                metadata,
                stop,
            )?;
            writer.flush()?;
        }
        scan.verify(stop).map_err(io::Error::other)?;
        if !free(&output)? || stop.load(Ordering::Acquire) {
            return Err(io::Error::other(tr(
                "Save cancelled or destination already exists.",
            )));
        }
        Ok(())
    });
    let mut warnings = Vec::new();
    match result {
        Err(AtomicWriteError::BeforeReplace(e)) => return Err(e.to_string()),
        Err(AtomicWriteError::AfterReplaceDurability(e)) => {
            warnings.push(tr_format!("Directory sync failed ({0}).", e))
        }
        Ok(()) => (),
    }
    if let Some(cache) = cache
        && !matches!(kind, Output::Setup | Output::Photometry)
        && !stop.load(Ordering::Acquire)
    {
        match CatalogService::new(cache)
            .and_then(|cat| cat.index_paths(std::slice::from_ref(&output)))
        {
            Ok(1) => (),
            Ok(_) => warnings.push(tr("Could not index the new photo.").into()),
            Err(e) => warnings.push(e.to_string()),
        }
    }
    Ok(Saved {
        path: output,
        warning: (!warnings.is_empty()).then(|| warnings.join(" ")),
        headroom: ev,
    })
}
