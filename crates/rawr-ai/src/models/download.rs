//! Streaming HTTP model downloader, local file importer, ONNX protobuf header validator,
//! and atomic file replacement helpers.

use super::{AiError, AiModelKind, DenoiseModelId, DownloadProgress, ModelManager, ModelTier};
use std::fs;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;
use tracing::info;

impl ModelManager {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn download_url_to_path(
        &self,
        display_name: &str,
        download_url: &str,
        final_path: &Path,
        kind: AiModelKind,
        tier: ModelTier,
        denoise_model: Option<DenoiseModelId>,
        cancel: &AtomicBool,
        mut on_progress: impl FnMut(DownloadProgress),
    ) -> Result<PathBuf, AiError> {
        if cancel.load(Ordering::Acquire) {
            return Err(AiError::Cancelled);
        }

        fs::create_dir_all(&self.models_dir)?;

        let part_path = unique_part_path_for(final_path);

        info!("Downloading {} from {}", display_name, download_url);

        let agent = ureq::Agent::new_with_config(
            ureq::config::Config::builder()
                .https_only(true)
                .max_redirects(5)
                .timeout_connect(Some(Duration::from_secs(30)))
                .timeout_recv_response(Some(Duration::from_secs(60)))
                .timeout_per_read(Some(Duration::from_secs(60)))
                .user_agent("rawr-ai/0.1")
                .build(),
        );

        let response = agent
            .get(download_url)
            .call()
            .map_err(|e| AiError::Http(e.to_string()))?;

        if let Some(content_type) = response
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
        {
            validate_download_content_type(content_type, display_name)?;
        }

        let max_bytes: u64 = if kind == AiModelKind::SubjectMatting {
            256 * 1024 * 1024
        } else {
            16 * 1024 * 1024 * 1024
        };
        let total_bytes = response.body().content_length();
        if let Some(expected) = total_bytes
            && expected > max_bytes
        {
            return Err(AiError::InvalidModel(format!(
                "Download for {display_name} exceeds maximum allowed size ({expected} > {max_bytes} bytes)"
            )));
        }
        on_progress(DownloadProgress {
            kind,
            tier,
            denoise_model,
            bytes_downloaded: 0,
            total_bytes,
        });

        let mut reader = response.into_body().into_reader();
        let file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&part_path)?;
        let mut writer = BufWriter::with_capacity(64 * 1024, file);
        let mut buf = vec![0u8; 64 * 1024];
        let mut header_bytes = Vec::with_capacity(64);
        let mut bytes_downloaded: u64 = 0;
        let mut last_reported: u64 = 0;
        const PROGRESS_STEP_BYTES: u64 = 128 * 1024;

        let stream_result: Result<(), AiError> = (|| {
            loop {
                if cancel.load(Ordering::Acquire) {
                    return Err(AiError::Cancelled);
                }

                let n = reader.read(&mut buf)?;
                if n == 0 {
                    break;
                }

                if header_bytes.len() < 64 {
                    let take = (64 - header_bytes.len()).min(n);
                    header_bytes.extend_from_slice(&buf[..take]);
                }

                bytes_downloaded = bytes_downloaded.saturating_add(n as u64);
                if bytes_downloaded > max_bytes {
                    return Err(AiError::InvalidModel(format!(
                        "Download for {display_name} exceeded maximum allowed size ({max_bytes} bytes)"
                    )));
                }
                writer.write_all(&buf[..n])?;

                if bytes_downloaded.saturating_sub(last_reported) >= PROGRESS_STEP_BYTES {
                    last_reported = bytes_downloaded;
                    on_progress(DownloadProgress {
                        kind,
                        tier,
                        denoise_model,
                        bytes_downloaded,
                        total_bytes,
                    });
                }
            }

            if cancel.load(Ordering::Acquire) {
                return Err(AiError::Cancelled);
            }

            writer.flush()?;
            let inner = writer
                .into_inner()
                .map_err(|e| AiError::Io(e.into_error()))?;
            inner.sync_all()?;
            Ok(())
        })();

        if let Err(err) = stream_result {
            let _ = fs::remove_file(&part_path);
            return Err(err);
        }

        if let Some(expected) = total_bytes
            && bytes_downloaded != expected
        {
            let _ = fs::remove_file(&part_path);
            return Err(AiError::InvalidModel(format!(
                "Incomplete download for {}: received {} of {} bytes",
                display_name, bytes_downloaded, expected
            )));
        }

        if bytes_downloaded <= 1024 {
            let _ = fs::remove_file(&part_path);
            return Err(AiError::InvalidModel(format!(
                "Downloaded weights for {} are unexpectedly small ({bytes_downloaded} bytes)",
                display_name
            )));
        }

        if is_onnx_file_path(final_path)
            && let Err(err) = validate_onnx_protobuf_header(&header_bytes, display_name)
        {
            let _ = fs::remove_file(&part_path);
            return Err(err);
        }

        if kind == AiModelKind::SubjectMatting {
            const EXPECTED: [u8; 32] = [
                191, 40, 210, 224, 190, 44, 7, 50, 134, 232, 141, 96, 173, 100, 157, 113, 35, 218,
                39, 73, 162, 217, 145, 51, 253, 16, 152, 213, 136, 126, 2, 37,
            ];
            let result = rawr_platform::file_sha256_cancellable(&part_path, cancel);
            if !matches!(result, Ok(Some(EXPECTED))) {
                let _ = fs::remove_file(&part_path);
                return Err(match result {
                    Err(e) => AiError::Io(e),
                    Ok(None) => AiError::Cancelled,
                    _ => AiError::InvalidModel("ViTMatte download checksum mismatch".into()),
                });
            }
        }

        if bytes_downloaded != last_reported {
            on_progress(DownloadProgress {
                kind,
                tier,
                denoise_model,
                bytes_downloaded,
                total_bytes,
            });
        }

        evict_session_if_enabled(final_path);
        replace_file_atomically(&part_path, final_path)?;

        info!(
            "Installed {} ({} bytes) at {}",
            display_name,
            bytes_downloaded,
            final_path.display()
        );

        Ok(final_path.to_path_buf())
    }

    /// Streams a single URL into a validated sibling `.part` file for `final_path` without
    /// replacing `final_path` yet (allowing callers to promote under a session/load lock).
    pub(super) fn download_raw_url_to_staged_part(
        &self,
        display_name: &str,
        download_url: &str,
        final_path: &Path,
        allow_text_content_type: bool,
        cancel: &AtomicBool,
        mut on_progress: impl FnMut(u64, Option<u64>),
    ) -> Result<(PathBuf, u64), AiError> {
        if cancel.load(Ordering::Acquire) {
            return Err(AiError::Cancelled);
        }
        if let Some(parent) = final_path.parent() {
            fs::create_dir_all(parent)?;
        }

        let part_path = unique_part_path_for(final_path);
        info!("Downloading {} from {}", display_name, download_url);

        let agent = ureq::Agent::new_with_config(
            ureq::config::Config::builder()
                .https_only(true)
                .max_redirects(5)
                .timeout_connect(Some(Duration::from_secs(30)))
                .timeout_recv_response(Some(Duration::from_secs(60)))
                .timeout_per_read(Some(Duration::from_secs(60)))
                .user_agent("rawr-ai/0.1")
                .build(),
        );

        let response = agent
            .get(download_url)
            .call()
            .map_err(|e| AiError::Http(e.to_string()))?;

        if let Some(content_type) = response
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
        {
            if allow_text_content_type {
                let media_type = content_type
                    .split(';')
                    .next()
                    .unwrap_or("")
                    .trim()
                    .to_ascii_lowercase();
                if media_type.starts_with("text/html") {
                    return Err(AiError::InvalidModel(format!(
                        "Rejected HTML HTTP Content-Type '{content_type}' while downloading {display_name}"
                    )));
                }
            } else {
                validate_download_content_type(content_type, display_name)?;
            }
        }

        const MAX_STAGED_DOWNLOAD_BYTES: u64 = 16 * 1024 * 1024 * 1024;
        let total_bytes = response.body().content_length();
        if let Some(expected) = total_bytes
            && expected > MAX_STAGED_DOWNLOAD_BYTES
        {
            return Err(AiError::InvalidModel(format!(
                "Download for {display_name} exceeds maximum allowed size ({expected} > {MAX_STAGED_DOWNLOAD_BYTES} bytes)"
            )));
        }
        on_progress(0, total_bytes);

        let mut reader = response.into_body().into_reader();
        let file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&part_path)?;
        let mut writer = BufWriter::with_capacity(64 * 1024, file);
        let mut buf = vec![0u8; 64 * 1024];
        let mut header_bytes = Vec::with_capacity(64);
        let mut bytes_downloaded: u64 = 0;
        let mut last_reported: u64 = 0;
        const PROGRESS_STEP_BYTES: u64 = 256 * 1024;

        let stream_result: Result<(), AiError> = (|| {
            loop {
                if cancel.load(Ordering::Acquire) {
                    return Err(AiError::Cancelled);
                }
                let n = reader.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                if header_bytes.len() < 64 {
                    let take = (64 - header_bytes.len()).min(n);
                    header_bytes.extend_from_slice(&buf[..take]);
                }
                bytes_downloaded = bytes_downloaded.saturating_add(n as u64);
                if bytes_downloaded > MAX_STAGED_DOWNLOAD_BYTES {
                    return Err(AiError::InvalidModel(format!(
                        "Download for {display_name} exceeded maximum allowed size ({MAX_STAGED_DOWNLOAD_BYTES} bytes)"
                    )));
                }
                writer.write_all(&buf[..n])?;
                if bytes_downloaded.saturating_sub(last_reported) >= PROGRESS_STEP_BYTES {
                    last_reported = bytes_downloaded;
                    on_progress(bytes_downloaded, total_bytes);
                }
            }
            if cancel.load(Ordering::Acquire) {
                return Err(AiError::Cancelled);
            }
            writer.flush()?;
            let inner = writer
                .into_inner()
                .map_err(|e| AiError::Io(e.into_error()))?;
            inner.sync_all()?;
            Ok(())
        })();

        if let Err(err) = stream_result {
            let _ = fs::remove_file(&part_path);
            return Err(err);
        }

        if let Some(expected) = total_bytes
            && bytes_downloaded != expected
        {
            let _ = fs::remove_file(&part_path);
            return Err(AiError::InvalidModel(format!(
                "Incomplete download for {display_name}: received {bytes_downloaded} of {expected} bytes"
            )));
        }
        if bytes_downloaded <= 1024 {
            let _ = fs::remove_file(&part_path);
            return Err(AiError::InvalidModel(format!(
                "Downloaded file for {display_name} is unexpectedly small ({bytes_downloaded} bytes)"
            )));
        }
        if is_onnx_file_path(final_path)
            && let Err(err) = validate_onnx_protobuf_header(&header_bytes, display_name)
        {
            let _ = fs::remove_file(&part_path);
            return Err(err);
        }
        if bytes_downloaded != last_reported {
            on_progress(bytes_downloaded, total_bytes);
        }

        Ok((part_path, bytes_downloaded))
    }

    /// Streams a single URL to `final_path` with optional text content-type allowance (for
    /// tokenizer `.json`/`.txt` assets) and ONNX header validation on `.onnx` files.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn download_raw_url_to_path(
        &self,
        display_name: &str,
        download_url: &str,
        final_path: &Path,
        allow_text_content_type: bool,
        cancel: &AtomicBool,
        on_progress: impl FnMut(u64, Option<u64>),
    ) -> Result<PathBuf, AiError> {
        let (part_path, bytes_downloaded) = self.download_raw_url_to_staged_part(
            display_name,
            download_url,
            final_path,
            allow_text_content_type,
            cancel,
            on_progress,
        )?;
        evict_session_if_enabled(final_path);
        replace_file_atomically(&part_path, final_path)?;
        info!(
            "Installed {} ({} bytes) at {}",
            display_name,
            bytes_downloaded,
            final_path.display()
        );
        Ok(final_path.to_path_buf())
    }

    pub(super) fn import_file_to_path(
        &self,
        label: &str,
        source_path: &Path,
        dest_path: &Path,
    ) -> Result<PathBuf, AiError> {
        let meta = fs::metadata(source_path).map_err(|_| {
            AiError::InvalidModel(format!(
                "Model file does not exist: {}",
                source_path.display()
            ))
        })?;

        if !meta.is_file() {
            return Err(AiError::InvalidModel(format!(
                "Model path is not a regular file: {}",
                source_path.display()
            )));
        }

        if meta.len() == 0 {
            return Err(AiError::InvalidModel(format!(
                "Model file is empty: {}",
                source_path.display()
            )));
        }

        fs::create_dir_all(&self.models_dir)?;

        // Avoid truncating the file when importing a file already sitting at `dest_path`.
        let same_file = match (fs::canonicalize(source_path), fs::canonicalize(dest_path)) {
            (Ok(a), Ok(b)) => a == b,
            _ => source_path == dest_path,
        };

        evict_session_if_enabled(dest_path);

        if !same_file {
            let part_path = unique_part_path_for(dest_path);
            if let Err(err) = fs::copy(source_path, &part_path) {
                let _ = fs::remove_file(&part_path);
                return Err(AiError::Io(err));
            }
            if let Err(err) = replace_file_atomically(&part_path, dest_path) {
                let _ = fs::remove_file(&part_path);
                return Err(err);
            }
        }

        info!(
            "Imported local {} model ({} bytes) to {}",
            label,
            meta.len(),
            dest_path.display()
        );

        Ok(dest_path.to_path_buf())
    }
}

pub(super) static TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

pub(super) fn part_path_for(final_path: &Path) -> PathBuf {
    let mut os = final_path.as_os_str().to_os_string();
    os.push(".part");
    PathBuf::from(os)
}

fn unique_part_path_for(final_path: &Path) -> PathBuf {
    let pid = std::process::id();
    let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut os = final_path.as_os_str().to_os_string();
    os.push(format!(".{pid}.{seq}.part"));
    PathBuf::from(os)
}

fn is_onnx_file_path(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("onnx"))
}

pub(super) fn validate_download_content_type(
    content_type: &str,
    display_name: &str,
) -> Result<(), AiError> {
    let media_type = content_type
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    if media_type.starts_with("text/html") || media_type.starts_with("text/plain") {
        return Err(AiError::InvalidModel(format!(
            "Rejected non-binary HTTP Content-Type '{content_type}' while downloading {display_name}"
        )));
    }
    Ok(())
}

/// Validates that the leading bytes of a downloaded `.onnx` file decode as a valid
/// ONNX `ModelProto` protobuf field tag + varint value/length rather than an HTML/JSON error page.
pub(super) fn validate_onnx_protobuf_header(
    head: &[u8],
    display_name: &str,
) -> Result<(), AiError> {
    if head.len() < 4 {
        return Err(AiError::InvalidModel(format!(
            "Downloaded ONNX file for {display_name} is truncated ({} bytes)",
            head.len()
        )));
    }

    // Reject obvious HTML / XML / JSON / ASCII text responses upfront.
    let first = head[0];
    if matches!(
        first,
        b'<' | b'{' | b'[' | b'"' | b' ' | b'\t' | b'\r' | b'\n'
    ) {
        return Err(AiError::InvalidModel(format!(
            "Downloaded ONNX file for {display_name} does not start with binary protobuf data"
        )));
    }

    let (tag, consumed) = decode_protobuf_varint(head).ok_or_else(|| {
        AiError::InvalidModel(format!(
            "Downloaded ONNX file for {display_name} has an invalid leading protobuf varint tag"
        ))
    })?;
    let field_number = tag >> 3;
    let wire_type = tag & 0x7;

    // Valid top-level ONNX ModelProto fields and their protobuf wire types:
    // 1=ir_version(0), 2=producer_name(2), 3=producer_version(2), 4=domain(2),
    // 5=model_version(0), 6=doc_string(2), 7=graph(2), 8=opset_import(2),
    // 14=metadata_props(2), 20=training_info(2), 25=functions(2), 26=configuration(2).
    let valid_model_proto_field = matches!(
        (field_number, wire_type),
        (1, 0)
            | (2, 2)
            | (3, 2)
            | (4, 2)
            | (5, 0)
            | (6, 2)
            | (7, 2)
            | (8, 2)
            | (14, 2)
            | (20, 2)
            | (25, 2)
            | (26, 2)
    );
    if !valid_model_proto_field {
        return Err(AiError::InvalidModel(format!(
            "Downloaded ONNX file for {display_name} has invalid ModelProto header tag (field={field_number}, wire={wire_type})"
        )));
    }

    // Also verify the immediately following varint (ir_version/model_version value or field length).
    let (next_val, _) = decode_protobuf_varint(&head[consumed..]).ok_or_else(|| {
        AiError::InvalidModel(format!(
            "Downloaded ONNX file for {display_name} has a truncated leading protobuf field"
        ))
    })?;
    if field_number == 1 && (next_val == 0 || next_val > 100) {
        return Err(AiError::InvalidModel(format!(
            "Downloaded ONNX file for {display_name} reports implausible ONNX ir_version={next_val}"
        )));
    }

    Ok(())
}

fn decode_protobuf_varint(bytes: &[u8]) -> Option<(u64, usize)> {
    let mut value = 0u64;
    let mut shift = 0u32;
    for (idx, &b) in bytes.iter().take(10).enumerate() {
        value |= u64::from(b & 0x7f) << shift;
        if (b & 0x80) == 0 {
            return Some((value, idx + 1));
        }
        shift += 7;
        if shift >= 64 {
            return None;
        }
    }
    None
}

pub(super) fn replace_file_atomically(part_path: &Path, final_path: &Path) -> Result<(), AiError> {
    rawr_platform::replace_file_atomically(part_path, final_path).map_err(|err| {
        let _ = fs::remove_file(part_path);
        AiError::Io(err)
    })
}

pub(super) fn evict_session_if_enabled(path: &Path) {
    #[cfg(feature = "onnx")]
    {
        crate::onnx_engine::evict_cached_session(path);
    }
    #[cfg(not(feature = "onnx"))]
    {
        let _ = path;
    }
}

pub(super) fn evict_gen_fill_dir_if_enabled(pack_dir: &Path) {
    #[cfg(feature = "onnx")]
    {
        crate::gen_fill::evict_gen_fill_sessions_for_dir(pack_dir);
    }
    #[cfg(not(feature = "onnx"))]
    {
        let _ = pack_dir;
    }
}

pub(super) fn with_gen_fill_load_lock_if_enabled<T>(f: impl FnOnce() -> T) -> T {
    #[cfg(feature = "onnx")]
    {
        crate::gen_fill::with_gen_fill_load_lock(f)
    }
    #[cfg(not(feature = "onnx"))]
    {
        f()
    }
}
