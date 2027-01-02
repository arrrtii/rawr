use super::archive::{self, Header, Id, Index, Meta, Reader, Record, Writer, bytes, invalid};
use super::{Progress, documents};
use crate::i18n::tr;
use hmac_sha256::Hash;
use rawr_core::ComposeDocument;
use rawr_platform::{Durability, atomic_create_new_bytes, atomic_create_new_with};
use std::collections::HashSet;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

#[derive(Clone)]
pub(super) struct Saved {
    pub path: PathBuf,
    id: Id,
}

pub(super) fn identify(path: &Path, p: &Progress) -> io::Result<Id> {
    rawr_platform::file_sha256_cancellable(path, &p.cancel)?.ok_or_else(super::cancelled)
}

struct Digest<'a> {
    to: &'a mut dyn Write,
    hash: &'a mut Hash,
}
impl Write for Digest<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.to.write(buf)?;
        self.hash.update(&buf[..n]);
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.to.flush()
    }
}

fn save(
    dest: &Path,
    h: Header,
    p: &Progress,
    write: impl FnOnce(&mut Writer<'_>) -> io::Result<()>,
) -> io::Result<Saved> {
    p.start(h.photos);
    let mut hash = Hash::new();
    atomic_create_new_with(dest, Durability::Durable, |to| {
        let mut digest = Digest {
            to,
            hash: &mut hash,
        };
        write(&mut Writer::start(&mut digest, &h)?)?;
        p.check()
    })?;
    Ok(Saved {
        path: dest.to_owned(),
        id: hash.finalize(),
    })
}

fn presets(dir: &Path) -> io::Result<Vec<PathBuf>> {
    let entries = match fs::read_dir(dir) {
        Ok(e) => e,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e),
    };
    let mut paths = Vec::new();
    for entry in entries {
        let entry = entry?;
        if entry
            .file_name()
            .to_string_lossy()
            .ends_with(".rawrpreset.json")
        {
            if paths.len() >= archive::MAX_PRESETS {
                return Err(archive::too_large());
            }
            paths.push(entry.path());
        }
    }
    paths.sort_unstable();
    Ok(paths)
}

pub(super) fn pack(
    files: &[PathBuf],
    preset_dir: Option<&Path>,
    dest: &Path,
    p: &Progress,
) -> io::Result<Saved> {
    p.check()?;
    let presets = preset_dir.map(presets).transpose()?.unwrap_or_default();
    let header = Header {
        returning: false,
        photos: files.len(),
        presets: presets.len(),
    };
    save(dest, header, p, |writer| {
        for path in presets {
            p.check()?;
            let data = archive::read_limited(&path, 4 * archive::MIB)?;
            let preset = documents::preset(&data)?;
            writer.preset(&preset)?;
        }
        let mut ids = HashSet::new();
        for path in files {
            p.check()?;
            let len = archive::regular(path, u64::MAX)?;
            let mtime = path.metadata()?.modified()?;
            let id = identify(path, p)?;
            if !ids.insert(id) {
                return Err(io::Error::other(tr(
                    "Select just one copy of each identical original.",
                )));
            }
            let doc = documents::outgoing(path)?;
            let compose = documents::local_compose(path)?;
            let baseline = documents::parts(&doc, &compose)?;
            p.check()?;
            // Keep at most one temporary preview. Never alter the user's preview cache.
            let temp = tempfile::tempdir()?;
            let preview = rawr_catalog::build_smart_preview(temp.path(), path, 2560)
                .map_err(io::Error::other)?;
            let jpeg = archive::read_limited(&preview, archive::MAX_PREVIEW)?;
            if path.metadata()?.modified()? != mtime || archive::regular(path, u64::MAX)? != len {
                return Err(super::changed());
            }
            let title = path
                .file_name()
                .ok_or_else(invalid)?
                .to_string_lossy()
                .into_owned();
            let meta = Meta {
                id,
                bytes: len,
                title,
                preview: Hash::hash(&jpeg),
                baseline,
            };
            p.check()?;
            writer.photo(Record {
                meta,
                doc,
                compose,
                jpeg,
            })?;
            p.step();
        }
        Ok(())
    })
}

pub(super) fn create(path: &Path, data: &[u8]) -> io::Result<()> {
    atomic_create_new_bytes(path, data, Durability::Durable)
}

pub(super) fn extract(source: &Path, parent: &Path, p: &Progress) -> io::Result<PathBuf> {
    let mut reader = Reader::open(source, false)?;
    p.start(reader.header.photos);
    let dir = tempfile::Builder::new()
        .prefix("RAWr Shoot ")
        .tempdir_in(parent)?;
    let folder = dir.path();
    if reader.header.presets > 0 {
        let preset_dir = folder.join("Presets");
        fs::create_dir(&preset_dir)?;
        for i in 0..reader.header.presets {
            p.check()?;
            let preset = reader.preset()?;
            create(
                &preset_dir.join(format!("{:03}.rawrpreset.json", i + 1)),
                &bytes(&preset)?,
            )?;
        }
    }
    let mut photos = Vec::with_capacity(reader.header.photos);
    let mut ids = HashSet::new();
    for i in 0..reader.header.photos {
        let record = reader.photo(p)?;
        if !ids.insert(record.meta.id)
            || record.meta.baseline != documents::parts(&record.doc, &record.compose)?
        {
            return Err(invalid());
        }
        let path = record.meta.path(folder, i);
        create(&path, &record.jpeg)?;
        rawr_catalog::save_sidecar(&path, &record.doc)?;
        if let Some(mut compose) = record.compose {
            compose.base_photo_path = Some(path.clone());
            create(&ComposeDocument::sidecar_path_for(&path), &bytes(&compose)?)?;
        }
        photos.push(record.meta);
        p.step();
    }
    reader.finish()?;
    create(&folder.join(archive::INDEX), &bytes(&Index::new(photos)?)?)?;
    p.check()?;
    Ok(dir.keep())
}

pub(super) fn return_edits(folder: &Path, dest: &Path, p: &Progress) -> io::Result<Saved> {
    let index = Index::read(folder)?;
    let header = Header {
        returning: true,
        photos: index.photos.len(),
        presets: 0,
    };
    save(dest, header, p, |writer| {
        for (i, meta) in index.photos.into_iter().enumerate() {
            p.check()?;
            let path = meta.path(folder, i);
            if identify(&path, p)? != meta.preview {
                return Err(super::changed());
            }
            // A missing working document must never become an instruction to reset edits.
            let json = rawr_platform::default_sidecar_path(&path, "rawr.json");
            let contents = archive::read_limited(&json, archive::MAX_EDITS)?;
            let doc = documents::offline(&contents)?;
            let compose = documents::local_compose(&path)?;
            if compose.is_none() && Hash::hash(b"null") != meta.baseline.compose {
                return Err(super::changed());
            }
            writer.photo(Record {
                meta,
                doc,
                compose,
                jpeg: Vec::new(),
            })?;
            p.step();
        }
        Ok(())
    })
}

pub(super) fn valid_device(name: &str) -> bool {
    name.len() <= 253
        && name.split('.').all(|label| {
            !label.is_empty()
                && label.len() <= 63
                && !label.starts_with('-')
                && !label.ends_with('-')
                && label
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || c == b'-')
        })
}

pub(super) fn send(saved: &Saved, device: &str, p: &Progress) -> io::Result<()> {
    if !valid_device(device) || !saved.path.is_absolute() || identify(&saved.path, p)? != saved.id {
        return Err(super::changed());
    }
    let mut cmd = rawr_platform::silent_command("tailscale");
    cmd.args(["file", "cp", "--"])
        .arg(&saved.path)
        .arg(format!("{device}:"));
    let options = rawr_platform::CommandRunOptions {
        timeout: Duration::from_secs(3600),
        max_stdout_bytes: Some(8192),
        max_stderr_bytes: Some(8192),
    };
    let result = rawr_platform::run_command_cancellable(&mut cmd, options, Some(&p.cancel))?;
    if result.status.success() {
        Ok(())
    } else {
        Err(io::Error::other(format!(
            "{} {}",
            tr("Tailscale could not send the file."),
            String::from_utf8_lossy(&result.stderr)
        )))
    }
}
