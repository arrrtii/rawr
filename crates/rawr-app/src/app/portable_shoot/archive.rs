//! A streaming, versioned package with length-delimited, checksummed records.
//! No archive member paths or filesystem metadata are accepted from the sender.
use super::{Progress, documents};
use crate::i18n::tr;
use hmac_sha256::Hash;
use rawr_core::{ComposeDocument, Preset, SidecarDocument};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::collections::HashSet;
use std::fs::File;
use std::io::{self, Read, Seek, Write};
use std::path::{Path, PathBuf};

const MAGIC: &[u8] = b"RAWr-Shoot-1\n";
pub(super) const MIB: usize = 1 << 20;
const MAX_SHOOT: u64 = 32 * 1024 * MIB as u64;
pub(super) const MAX_PHOTOS: usize = 4096;
pub(super) const MAX_PRESETS: usize = 256;
pub(super) const MAX_PREVIEW: usize = 12 * MIB;
pub(super) const MAX_EDITS: usize = 64 * MIB;
pub(super) const MAX_COMPOSE: usize = 128 * MIB;
pub(super) const INDEX: &str = ".rawr-shoot.json";
pub(super) type Id = [u8; 32];

pub(super) fn invalid() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        tr("Invalid or damaged Portable Shoot data."),
    )
}
pub(super) fn too_large() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        tr("Portable Shoot size limit exceeded. Split the selection into smaller groups."),
    )
}
pub(super) fn bytes<T: Serialize>(value: &T) -> io::Result<Vec<u8>> {
    serde_json::to_vec(value).map_err(io::Error::other)
}
pub(super) fn parse<T: DeserializeOwned>(data: &[u8]) -> io::Result<T> {
    serde_json::from_slice(data).map_err(io::Error::other)
}
pub(super) fn regular(path: &Path, max: u64) -> io::Result<u64> {
    let m = path.symlink_metadata()?;
    if !m.is_file() {
        return Err(invalid());
    }
    if m.len() > max {
        return Err(too_large());
    }
    Ok(m.len())
}
pub(super) fn read_limited(path: &Path, max: usize) -> io::Result<Vec<u8>> {
    let size = regular(path, max as u64)?;
    let mut buffer = Vec::with_capacity(size as usize);
    File::open(path)?
        .take(max as u64 + 1)
        .read_to_end(&mut buffer)?;
    if buffer.len() as u64 != size {
        return Err(invalid());
    }
    Ok(buffer)
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Parts {
    pub edits: Id,
    pub curation: Id,
    pub compose: Id,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(super) struct Meta {
    pub id: Id,
    pub bytes: u64,
    pub preview: Id,
    pub title: String,
    pub baseline: Parts,
}
impl Meta {
    pub fn path(&self, folder: &Path, index: usize) -> PathBuf {
        // Use the display name only after mapping it onto a tiny portable alphabet.
        // The numeric prefix handles duplicate names and Windows reserved basenames.
        let label: String = self
            .title
            .chars()
            .take(55)
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        folder.join(format!("Preview-{:04}-{label}.jpg", index + 1))
    }

    pub fn check(&self) -> io::Result<()> {
        if self.bytes == 0
            || self.title.len() > 1024
            || self
                .title
                .chars()
                .any(|c| c.is_control() || matches!(c, '/' | '\\'))
        {
            return Err(invalid());
        }
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Index {
    version: u32,
    checksum: Id,
    pub photos: Vec<Meta>,
}
impl Index {
    pub fn new(photos: Vec<Meta>) -> io::Result<Self> {
        Ok(Self {
            version: 1,
            checksum: Hash::hash(&bytes(&photos)?),
            photos,
        })
    }

    pub fn read(folder: &Path) -> io::Result<Self> {
        let index: Self = parse(&read_limited(&folder.join(INDEX), 16 * MIB)?)?;
        if index.version != 1
            || !(1..=MAX_PHOTOS).contains(&index.photos.len())
            || index.checksum != Hash::hash(&bytes(&index.photos)?)
        {
            return Err(invalid());
        }
        let mut ids = HashSet::new();
        for m in &index.photos {
            m.check()?;
            if !ids.insert(m.id) {
                return Err(invalid());
            }
        }
        Ok(index)
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Header {
    pub returning: bool,
    pub photos: usize,
    pub presets: usize,
}
impl Header {
    fn check(&self) -> io::Result<()> {
        if !(1..=MAX_PHOTOS).contains(&self.photos)
            || self.presets > MAX_PRESETS
            || (self.returning && self.presets > 0)
        {
            return Err(too_large());
        }
        Ok(())
    }
}

pub(super) struct Record {
    pub meta: Meta,
    pub doc: SidecarDocument,
    pub compose: Option<ComposeDocument>,
    pub jpeg: Vec<u8>,
}

pub(super) struct Writer<'a> {
    to: &'a mut dyn Write,
    size: u64,
}
impl<'a> Writer<'a> {
    pub fn start(to: &'a mut dyn Write, h: &Header) -> io::Result<Self> {
        h.check()?;
        to.write_all(MAGIC)?;
        let mut out = Self {
            to,
            size: MAGIC.len() as u64,
        };
        out.blob(&bytes(h)?, 1024)?;
        Ok(out)
    }
    fn blob(&mut self, data: &[u8], limit: usize) -> io::Result<()> {
        if data.len() > limit {
            return Err(too_large());
        }
        self.size += 36 + data.len() as u64;
        if self.size > MAX_SHOOT {
            return Err(too_large());
        }
        self.to.write_all(&(data.len() as u32).to_le_bytes())?;
        self.to.write_all(&Hash::hash(data))?;
        self.to.write_all(data)
    }
    pub fn preset(&mut self, preset: &Preset) -> io::Result<()> {
        self.blob(&bytes(preset)?, 4 * MIB)
    }
    pub fn photo(&mut self, record: Record) -> io::Result<()> {
        record.meta.check()?;
        self.blob(&bytes(&record.meta)?, 4096)?;
        self.blob(&record.jpeg, MAX_PREVIEW)?;
        self.blob(&bytes(&record.doc)?, MAX_EDITS)?;
        let compose = record
            .compose
            .as_ref()
            .map(bytes)
            .transpose()?
            .unwrap_or_default();
        self.blob(&compose, MAX_COMPOSE)
    }
}

pub(super) struct Reader {
    file: File,
    len: u64,
    pub header: Header,
}
impl Reader {
    pub fn open(path: &Path, returning: bool) -> io::Result<Self> {
        let len = regular(path, MAX_SHOOT)?;
        let mut file = File::open(path)?;
        let mut tag = [0; MAGIC.len()];
        file.read_exact(&mut tag)?;
        if tag != MAGIC {
            return Err(io::Error::other(tr(
                "This is not a supported RAWr shoot file.",
            )));
        }
        let header: Header = parse(&read_blob(&mut file, len, 1024)?)?;
        header.check()?;
        if header.returning != returning {
            return Err(io::Error::other(if returning {
                tr("Select a return file created on the other computer.")
            } else {
                tr("This file contains returned edits. Choose Review returned edits.")
            }));
        }
        Ok(Self { file, len, header })
    }
    pub fn preset(&mut self) -> io::Result<Preset> {
        documents::preset(&read_blob(&mut self.file, self.len, 4 * MIB)?)
    }
    pub fn position(&mut self) -> io::Result<u64> {
        self.file.stream_position()
    }
    pub fn seek(&mut self, offset: u64) -> io::Result<()> {
        self.file.seek(io::SeekFrom::Start(offset)).map(|_| ())
    }
    pub fn photo(&mut self, progress: &Progress) -> io::Result<Record> {
        progress.check()?;
        let meta: Meta = parse(&read_blob(&mut self.file, self.len, 4096)?)?;
        meta.check()?;
        let jpeg = read_blob(&mut self.file, self.len, MAX_PREVIEW)?;
        if self.header.returning {
            if !jpeg.is_empty() {
                return Err(invalid());
            }
        } else {
            if Hash::hash(&jpeg) != meta.preview {
                return Err(invalid());
            }
            documents::check_jpeg(&jpeg)?;
        }
        progress.check()?;
        let doc = documents::incoming(&read_blob(&mut self.file, self.len, MAX_EDITS)?)?;
        progress.check()?;
        let bytes = read_blob(&mut self.file, self.len, MAX_COMPOSE)?;
        let compose = if bytes.is_empty() {
            None
        } else {
            Some(documents::compose(&bytes)?)
        };
        Ok(Record {
            meta,
            doc,
            jpeg,
            compose,
        })
    }
    pub fn finish(mut self) -> io::Result<()> {
        if self.position()? != self.len || self.file.metadata()?.len() != self.len {
            Err(invalid())
        } else {
            Ok(())
        }
    }
}

fn read_blob(file: &mut File, len: u64, limit: usize) -> io::Result<Vec<u8>> {
    let mut size = [0; 4];
    let mut hash = [0; 32];
    file.read_exact(&mut size)?;
    file.read_exact(&mut hash)?;
    let size = u32::from_le_bytes(size) as usize;
    if size > limit || size as u64 > len.saturating_sub(file.stream_position()?) {
        return Err(too_large());
    }
    let mut data = vec![0; size];
    file.read_exact(&mut data)?;
    if hash != Hash::hash(&data) {
        return Err(invalid());
    }
    Ok(data)
}
