//! Side-by-side portable updates. A cancelled download or unpack leaves the
//! running binary, companion libraries and the user's catalog untouched.
use super::{
    Progress,
    release::{self, Package, Platform, Release},
};
use crate::i18n::tr;
use std::{
    fs::File,
    io::{Read, Seek, Write},
    path::{Path, PathBuf},
    sync::atomic::Ordering,
};

const MAX_UNPACKED: u64 = 2 * 1024 * 1024 * 1024;
const MAX_ENTRIES: usize = 128;

#[derive(Debug)]
pub(super) struct Installed {
    pub location: PathBuf,
    pub platform: Platform,
}

pub(super) fn download(
    release: &Release,
    parent: &Path,
    progress: &Progress,
) -> Result<Installed, String> {
    let package = release
        .package
        .as_ref()
        .ok_or_else(|| tr("No verified package available.").to_owned())?;
    progress.check()?;
    let input = release::stream(release, package)?;
    stage(input, parent, package, &release.version, progress)
}

pub(super) fn stage(
    mut input: impl Read,
    parent: &Path,
    package: &Package,
    version: &semver::Version,
    progress: &Progress,
) -> Result<Installed, String> {
    progress.check()?;
    let dir = tempfile::Builder::new()
        .prefix(&format!("RAWr-{version}-"))
        .tempdir_in(parent)
        .map_err(|e| e.to_string())?;
    let mut file = tempfile::NamedTempFile::new_in(dir.path()).map_err(|e| e.to_string())?;
    let mut hash = hmac_sha256::Hash::new();
    let mut buffer = vec![0u8; 128 * 1024];
    let mut total = 0u64;
    loop {
        progress.check()?;
        let n = input.read(&mut buffer).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        total += n as u64;
        if total > package.size {
            return Err(tr("The package exceeds its listed size.").into());
        }
        hash.update(&buffer[..n]);
        file.write_all(&buffer[..n]).map_err(|e| e.to_string())?;
        progress.bytes.store(total, Ordering::Relaxed);
    }
    if total != package.size || !hash.finalize_verify(&package.digest) {
        return Err(tr(
            "Download verification failed. The incomplete or mismatched package was discarded.",
        )
        .into());
    }
    progress.check()?;
    file.as_file().sync_all().map_err(|e| e.to_string())?;
    file.rewind().map_err(|e| e.to_string())?;
    let mut bundle = Bundle {
        root: dir.path(),
        progress,
        remaining: MAX_UNPACKED,
        executable: false,
    };
    match package.platform {
        Platform::Windows => bundle.windows(file.as_file_mut())?,
        Platform::Linux => bundle.linux(file.as_file_mut())?,
        Platform::Mac => {
            let path = dir.path().join(package.platform.asset());
            file.persist_noclobber(&path)
                .map_err(|e| e.error.to_string())?;
            progress.check()?;
            let _installed = dir.keep();
            return Ok(Installed {
                location: path,
                platform: package.platform,
            });
        }
    }
    if !bundle.executable {
        return Err(tr("Missing RAWr executable in the update.").into());
    }
    file.close().map_err(|e| e.to_string())?;
    progress.check()?;
    Ok(Installed {
        location: dir.keep(),
        platform: package.platform,
    })
}

fn invalid() -> String {
    tr("Unexpected file or invalid size in the update package.").into()
}

struct Bundle<'a> {
    root: &'a Path,
    progress: &'a Progress,
    remaining: u64,
    executable: bool,
}

fn allowed(name: &str, platform: Platform) -> bool {
    if matches!(name, "LICENSE" | "README.md" | "NOTICE") {
        return true;
    }
    if platform == Platform::Linux
        && matches!(name, "rawr" | "assets/icon.png" | "org.rawr.rawr.desktop")
    {
        return true;
    }
    if platform == Platform::Windows && name == "rawr.exe" {
        return true;
    }
    if name.len() > 160
        || !name.starts_with(|c: char| c.is_ascii_alphanumeric())
        || name.ends_with('.')
        || !name
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
    {
        return false;
    }
    match platform {
        Platform::Windows => {
            let stem = name
                .split('.')
                .next()
                .unwrap_or_default()
                .to_ascii_uppercase();
            !matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL")
                && !(stem.len() == 4
                    && (stem.starts_with("COM") || stem.starts_with("LPT"))
                    && stem.as_bytes()[3].is_ascii_digit())
                && name.to_ascii_lowercase().ends_with(".dll")
        }
        Platform::Linux => name.ends_with(".so") || name.contains(".so."),
        Platform::Mac => false,
    }
}
impl Bundle<'_> {
    fn write_entry(
        &mut self,
        platform: Platform,
        name: &str,
        size: u64,
        input: &mut impl Read,
    ) -> Result<(), String> {
        if !allowed(name, platform) || size > self.remaining {
            return Err(invalid());
        }
        self.progress.check()?;
        self.remaining -= size;
        if name == "assets/icon.png" {
            std::fs::create_dir_all(self.root.join("assets")).map_err(|e| e.to_string())?;
        }
        let mut file = File::create_new(self.root.join(name)).map_err(|e| e.to_string())?;
        let mut buffer = vec![0u8; 128 * 1024];
        let mut remaining = size;
        loop {
            self.progress.check()?;
            let n = input.read(&mut buffer).map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            remaining = remaining.checked_sub(n as u64).ok_or_else(invalid)?;
            file.write_all(&buffer[..n]).map_err(|e| e.to_string())?;
        }
        if remaining != 0 {
            return Err(invalid());
        }
        if name == "rawr" || name == "rawr.exe" {
            if size == 0 || self.executable {
                return Err(invalid());
            }
            self.executable = true;
            #[cfg(unix)]
            if platform == Platform::Linux {
                use std::os::unix::fs::PermissionsExt;
                file.set_permissions(std::fs::Permissions::from_mode(0o755))
                    .map_err(|e| e.to_string())?;
            }
        }
        file.sync_all().map_err(|e| e.to_string())
    }
    fn windows(&mut self, file: &mut File) -> Result<(), String> {
        let mut archive = zip::ZipArchive::new(file).map_err(|e| e.to_string())?;
        if archive.len() > MAX_ENTRIES {
            return Err(invalid());
        }
        for i in 0..archive.len() {
            let mut item = archive.by_index(i).map_err(|e| e.to_string())?;
            if !item.is_file() || item.is_symlink() {
                return Err(invalid());
            }
            let name = item.name().map_err(|e| e.to_string())?.into_owned();
            self.write_entry(Platform::Windows, &name, item.size(), &mut item)?;
        }
        Ok(())
    }
    fn linux(&mut self, file: &mut File) -> Result<(), String> {
        let decoded = flate2::read::GzDecoder::new(file).take(MAX_UNPACKED + 1024 * 1024);
        let mut archive = tar::Archive::new(decoded);
        for (i, item) in archive.entries().map_err(|e| e.to_string())?.enumerate() {
            if i >= MAX_ENTRIES {
                return Err(invalid());
            }
            let mut item = item.map_err(|e| e.to_string())?;
            let path = item.path_bytes();
            let name = std::str::from_utf8(&path)
                .map_err(|_| invalid())?
                .strip_prefix("rawr-linux-x86_64/")
                .ok_or_else(invalid)?
                .to_owned();
            let kind = item.header().entry_type();
            if kind.is_dir() && matches!(name.as_str(), "" | "assets/" | "assets") {
                continue;
            }
            if !kind.is_file() {
                return Err(invalid());
            }
            self.write_entry(Platform::Linux, &name, item.size(), &mut item)?;
        }
        Ok(())
    }
}
