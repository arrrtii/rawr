//! Opt-in Lensfun XML database downloader/updater & OS system profile path discovery.
//!
//! Fetches the latest community-maintained Lensfun XML database directly from upstream
//! GitHub (`lensfun/lensfun` `data/db/*.xml`) as a gzipped tar archive using pure-Rust
//! `ureq` + `flate2` (zero C dependencies) and extracts it atomically into the user's
//! `profiles/lensfun/` directory.

use flate2::read::GzDecoder;
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;
use tracing::info;

/// Official upstream Lensfun master archive containing the latest `data/db/*.xml` profiles.
pub const LENSFUN_UPSTREAM_TAR_GZ_URL: &str =
    "https://github.com/lensfun/lensfun/archive/refs/heads/master.tar.gz";

/// Maximum decompressed tar archive size permitted during Lensfun database extraction (128 MiB).
pub const MAX_LENSFUN_TAR_BYTES: usize = 128 * 1024 * 1024;

static ATOMIC_XML_SEQ: AtomicU64 = AtomicU64::new(0);

fn atomic_write_xml(target: &Path, data: &[u8]) -> io::Result<()> {
    let pid = std::process::id();
    let seq = ATOMIC_XML_SEQ.fetch_add(1, Ordering::Relaxed);

    let mut tmp_os = target.as_os_str().to_os_string();
    tmp_os.push(format!(".{pid}.{seq}.tmp"));
    let tmp_path = PathBuf::from(tmp_os);

    let write_res = (|| -> io::Result<()> {
        let mut file = fs::File::create(&tmp_path)?;
        file.write_all(data)?;
        file.sync_all()?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    match fs::rename(&tmp_path, target) {
        Ok(()) => Ok(()),
        Err(first_err) => {
            if !target.exists() {
                let _ = fs::remove_file(&tmp_path);
                return Err(first_err);
            }
            let mut bak_os = target.as_os_str().to_os_string();
            bak_os.push(format!(".{pid}.{seq}.bak"));
            let bak_path = PathBuf::from(bak_os);
            if let Err(bak_err) = fs::rename(target, &bak_path) {
                let _ = fs::remove_file(&tmp_path);
                return Err(bak_err);
            }
            match fs::rename(&tmp_path, target) {
                Ok(()) => {
                    let _ = fs::remove_file(&bak_path);
                    Ok(())
                }
                Err(retry_err) => {
                    let _ = fs::rename(&bak_path, target);
                    let _ = fs::remove_file(&tmp_path);
                    Err(retry_err)
                }
            }
        }
    }
}

/// Summary returned after updating the local Lensfun XML database.
#[derive(Debug, Clone)]
pub struct LensfunUpdateSummary {
    pub files_written: usize,
    pub target_dir: PathBuf,
}

/// Returns standard OS directories where system-installed Lensfun XML profiles may live.
pub fn discover_system_lensfun_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(env_dir) = std::env::var_os("RAWR_LENSFUN_DIR") {
        let p = PathBuf::from(env_dir);
        if p.is_dir() {
            dirs.push(p);
        }
    }

    #[cfg(target_os = "linux")]
    {
        for candidate in [
            "/usr/share/lensfun/version_2",
            "/usr/share/lensfun/version_1",
            "/usr/local/share/lensfun/version_2",
            "/var/lib/lensfun-updates/version_2",
        ] {
            let p = PathBuf::from(candidate);
            if p.is_dir() {
                dirs.push(p);
            }
        }
        if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
            for sub in [
                ".local/share/lensfun/updates/version_2",
                ".local/share/lensfun",
            ] {
                let p = home.join(sub);
                if p.is_dir() {
                    dirs.push(p);
                }
            }
        }
    }

    #[cfg(target_os = "macos")]
    {
        for candidate in [
            "/opt/homebrew/share/lensfun/version_2",
            "/usr/local/share/lensfun/version_2",
        ] {
            let p = PathBuf::from(candidate);
            if p.is_dir() {
                dirs.push(p);
            }
        }
    }

    dirs
}

/// Downloads the latest Lensfun `data/db/*.xml` database files from upstream GitHub into `dest_dir`.
pub fn download_lensfun_database(dest_dir: &Path) -> Result<LensfunUpdateSummary, String> {
    fs::create_dir_all(dest_dir)
        .map_err(|e| format!("failed to create {}: {e}", dest_dir.display()))?;

    let config = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(60)))
        .build();
    let agent: ureq::Agent = config.into();
    let mut response = agent
        .get(LENSFUN_UPSTREAM_TAR_GZ_URL)
        .header("User-Agent", "rawr-photo-editor/0.1")
        .call()
        .map_err(|e| format!("HTTP request failed: {e}"))?;

    let mut compressed = Vec::new();
    response
        .body_mut()
        .as_reader()
        .take(64 * 1024 * 1024)
        .read_to_end(&mut compressed)
        .map_err(|e| format!("failed reading Lensfun archive: {e}"))?;

    let files_written = extract_lensfun_xmls_from_tar_gz(&compressed, dest_dir)?;
    if files_written == 0 {
        return Err("downloaded archive contained no data/db/*.xml files".to_owned());
    }

    info!(
        files = files_written,
        dir = %dest_dir.display(),
        "updated local Lensfun XML database"
    );

    Ok(LensfunUpdateSummary {
        files_written,
        target_dir: dest_dir.to_path_buf(),
    })
}

/// Minimal pure-Rust POSIX ustar `.tar.gz` extractor that pulls only `data/db/*.xml` files.
pub fn extract_lensfun_xmls_from_tar_gz(tar_gz: &[u8], dest_dir: &Path) -> Result<usize, String> {
    fs::create_dir_all(dest_dir)
        .map_err(|e| format!("failed to create {}: {e}", dest_dir.display()))?;

    let mut decoder = GzDecoder::new(tar_gz).take((MAX_LENSFUN_TAR_BYTES as u64) + 1);
    let mut tar_bytes = Vec::new();
    decoder
        .read_to_end(&mut tar_bytes)
        .map_err(|e| format!("gzip decompression failed: {e}"))?;
    if tar_bytes.len() > MAX_LENSFUN_TAR_BYTES {
        return Err(format!(
            "decompressed Lensfun archive exceeds safety limit of {MAX_LENSFUN_TAR_BYTES} bytes"
        ));
    }

    let mut offset = 0usize;
    let mut written = 0usize;

    while tar_bytes.len().saturating_sub(offset) >= 512 {
        let header = &tar_bytes[offset..offset + 512];
        if header.iter().all(|&b| b == 0) {
            break;
        }
        offset += 512;

        let name = parse_tar_str(&header[0..100]);
        let prefix = parse_tar_str(&header[345..500]);
        let full_path = if prefix.is_empty() {
            name
        } else {
            format!("{prefix}/{name}")
        };
        let size = parse_tar_octal(&header[124..136]);
        let typeflag = header[156];

        let data_end = offset.saturating_add(size).min(tar_bytes.len());
        let data = &tar_bytes[offset..data_end];
        let Some(padded) = size.checked_next_multiple_of(512) else {
            break;
        };
        let Some(next) = offset.checked_add(padded) else {
            break;
        };
        offset = next;

        // Regular files (`0` or `\0`) under `data/db/*.xml` only (no path traversal).
        let is_regular = typeflag == 0 || typeflag == b'0';
        if is_regular
            && full_path.contains("/data/db/")
            && full_path.ends_with(".xml")
            && let Some(file_name) = Path::new(&full_path).file_name()
        {
            let target = dest_dir.join(file_name);
            atomic_write_xml(&target, data)
                .map_err(|e| format!("failed to write {}: {e}", target.display()))?;
            written += 1;
        }
    }

    Ok(written)
}

fn parse_tar_str(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).trim().to_owned()
}

fn parse_tar_octal(bytes: &[u8]) -> usize {
    let s = parse_tar_str(bytes);
    usize::from_str_radix(s.trim(), 8).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::GzEncoder;

    #[test]
    fn rejects_lensfun_gzip_bomb_exceeding_limit() {
        let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
        let chunk = vec![0u8; 1024 * 1024];
        for _ in 0..128 {
            enc.write_all(&chunk).unwrap();
        }
        enc.write_all(&[0u8; 64]).unwrap();
        let gz = enc.finish().unwrap();

        let dir =
            std::env::temp_dir().join(format!("rawr_optics_updater_bomb_{}", std::process::id()));
        let err = extract_lensfun_xmls_from_tar_gz(&gz, &dir)
            .expect_err("oversized gzip bomb must be rejected");
        let _ = fs::remove_dir_all(&dir);
        assert!(
            err.contains("exceeds safety limit"),
            "unexpected error: {err}"
        );
    }
}
