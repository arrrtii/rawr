use flate2::read::DeflateDecoder;
use std::collections::HashSet;
use std::io::Read;

pub(super) const ZIP_EOCD_SIG: u32 = 0x0605_4b50;
pub(super) const ZIP_CDFH_SIG: u32 = 0x0201_4b50;
pub(super) const ZIP_LFH_SIG: u32 = 0x0403_4b50;
const MAX_ZIP_ENTRY_BYTES: u64 = 32 * 1024 * 1024; // 32 MiB safety cap per entry
const MAX_ZIP_TOTAL_BYTES: u64 = 128 * 1024 * 1024; // 128 MiB cumulative safety cap across all entries

fn read_u16_le(bytes: &[u8], offset: usize) -> Option<u16> {
    let slice = bytes.get(offset..offset.checked_add(2)?)?;
    Some(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
    let slice = bytes.get(offset..offset.checked_add(4)?)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn validate_zip_entry_path(raw_name: &str) -> Result<String, String> {
    let normalized = raw_name.replace('\\', "/");
    if normalized.starts_with('/') || normalized.starts_with("//") {
        return Err(format!(
            "ZIP entry '{raw_name}' contains an unsafe absolute path"
        ));
    }
    let bytes = normalized.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err(format!(
            "ZIP entry '{raw_name}' contains an unsafe drive prefix"
        ));
    }
    for segment in normalized.split('/') {
        if segment == ".." {
            return Err(format!(
                "ZIP entry '{raw_name}' contains unsafe path traversal ('..')"
            ));
        }
    }
    Ok(normalized)
}

/// Pure-Rust ZIP archive reader parsing End-of-Central-Directory, Central Directory,
/// and Local File Headers. Supports Stored (`0`) and Deflate (`8`) compression methods
/// and rejects unsafe path traversal (`..`, absolute paths, drive prefixes).
pub fn extract_zip_entries(bytes: &[u8]) -> Result<Vec<(String, Vec<u8>)>, String> {
    if bytes.len() < 22 {
        return Err("Invalid ZIP archive: file too short".to_owned());
    }

    // Locate End of Central Directory (EOCD) record scanning backwards up to max 64 KiB comment.
    let min_eocd_pos = bytes.len().saturating_sub(22 + 65_535);
    let mut eocd_pos: Option<usize> = None;
    for pos in (min_eocd_pos..=bytes.len() - 22).rev() {
        if read_u32_le(bytes, pos) == Some(ZIP_EOCD_SIG) {
            let comment_len = read_u16_le(bytes, pos + 20).unwrap_or(0) as usize;
            if pos + 22 + comment_len == bytes.len() {
                eocd_pos = Some(pos);
                break;
            }
        }
    }

    let eocd_pos = eocd_pos
        .ok_or_else(|| "Invalid ZIP archive: End of Central Directory not found".to_owned())?;

    let total_entries = read_u16_le(bytes, eocd_pos + 10)
        .ok_or_else(|| "Invalid ZIP archive: truncated EOCD".to_owned())?
        as usize;
    let cd_size = read_u32_le(bytes, eocd_pos + 12)
        .ok_or_else(|| "Invalid ZIP archive: truncated EOCD".to_owned())?
        as usize;
    let cd_offset = read_u32_le(bytes, eocd_pos + 16)
        .ok_or_else(|| "Invalid ZIP archive: truncated EOCD".to_owned())?
        as usize;

    let cd_end = cd_offset
        .checked_add(cd_size)
        .ok_or_else(|| "Invalid ZIP archive: Central Directory offset overflow".to_owned())?;
    if cd_end > eocd_pos {
        return Err("Invalid ZIP archive: Central Directory extends past EOCD".to_owned());
    }

    let mut entries = Vec::with_capacity(total_entries.min(1024));
    let mut seen_local_offsets = HashSet::<u64>::with_capacity(total_entries.min(1024));
    let mut total_uncompressed: u64 = 0;
    let mut cursor = cd_offset;

    for _ in 0..total_entries {
        if cursor >= cd_end {
            break;
        }
        if cursor + 46 > cd_end || read_u32_le(bytes, cursor) != Some(ZIP_CDFH_SIG) {
            return Err(format!(
                "Invalid ZIP archive: bad Central Directory header at offset {cursor}"
            ));
        }

        let compression_method = read_u16_le(bytes, cursor + 10)
            .ok_or_else(|| "Invalid ZIP archive: truncated Central Directory header".to_owned())?;
        let compressed_size = read_u32_le(bytes, cursor + 20)
            .ok_or_else(|| "Invalid ZIP archive: truncated Central Directory header".to_owned())?
            as usize;
        let uncompressed_size = read_u32_le(bytes, cursor + 24)
            .ok_or_else(|| "Invalid ZIP archive: truncated Central Directory header".to_owned())?
            as u64;
        let name_len = read_u16_le(bytes, cursor + 28)
            .ok_or_else(|| "Invalid ZIP archive: truncated Central Directory header".to_owned())?
            as usize;
        let extra_len = read_u16_le(bytes, cursor + 30)
            .ok_or_else(|| "Invalid ZIP archive: truncated Central Directory header".to_owned())?
            as usize;
        let comment_len = read_u16_le(bytes, cursor + 32)
            .ok_or_else(|| "Invalid ZIP archive: truncated Central Directory header".to_owned())?
            as usize;
        let local_header_offset = read_u32_le(bytes, cursor + 42)
            .ok_or_else(|| "Invalid ZIP archive: truncated Central Directory header".to_owned())?
            as usize;

        let name_start = cursor + 46;
        let name_end = name_start
            .checked_add(name_len)
            .filter(|&end| end <= cd_end)
            .ok_or_else(|| {
                "Invalid ZIP archive: Central Directory filename out of bounds".to_owned()
            })?;
        let raw_name = String::from_utf8_lossy(&bytes[name_start..name_end]);
        let name = validate_zip_entry_path(&raw_name)?;

        cursor = name_end
            .checked_add(extra_len)
            .and_then(|v| v.checked_add(comment_len))
            .filter(|&next| next <= cd_end)
            .ok_or_else(|| {
                "Invalid ZIP archive: Central Directory entry out of bounds".to_owned()
            })?;

        if !seen_local_offsets.insert(local_header_offset as u64) {
            return Err(format!(
                "Invalid ZIP archive: duplicate local header offset {local_header_offset} for '{name}'"
            ));
        }

        // Skip directory entries.
        if name.is_empty() || name.ends_with('/') {
            continue;
        }

        if uncompressed_size > MAX_ZIP_ENTRY_BYTES {
            return Err(format!(
                "ZIP entry '{name}' exceeds maximum supported size ({uncompressed_size} bytes)"
            ));
        }

        let remaining_budget = MAX_ZIP_TOTAL_BYTES.saturating_sub(total_uncompressed);
        if uncompressed_size > remaining_budget {
            return Err(format!(
                "ZIP archive exceeds maximum cumulative decompressed size ({MAX_ZIP_TOTAL_BYTES} bytes)"
            ));
        }

        // Parse Local File Header at `local_header_offset`.
        if local_header_offset
            .checked_add(30)
            .is_none_or(|end| end > bytes.len())
            || read_u32_le(bytes, local_header_offset) != Some(ZIP_LFH_SIG)
        {
            return Err(format!(
                "Invalid ZIP archive: bad Local File Header for '{name}' at offset {local_header_offset}"
            ));
        }

        let lfh_name_len = read_u16_le(bytes, local_header_offset + 26).unwrap_or(0) as usize;
        let lfh_extra_len = read_u16_le(bytes, local_header_offset + 28).unwrap_or(0) as usize;
        let data_start = local_header_offset
            .checked_add(30)
            .and_then(|v| v.checked_add(lfh_name_len))
            .and_then(|v| v.checked_add(lfh_extra_len))
            .ok_or_else(|| {
                format!("Invalid ZIP archive: Local File Header overflow for '{name}'")
            })?;
        let data_end = data_start
            .checked_add(compressed_size)
            .filter(|&end| end <= bytes.len())
            .ok_or_else(|| {
                format!("Invalid ZIP archive: compressed payload out of bounds for '{name}'")
            })?;

        let payload = &bytes[data_start..data_end];
        let entry_cap = MAX_ZIP_ENTRY_BYTES.min(remaining_budget);
        let data = match compression_method {
            0 => {
                if payload.len() as u64 > MAX_ZIP_ENTRY_BYTES {
                    return Err(format!("ZIP entry '{name}' exceeds maximum supported size"));
                }
                if payload.len() as u64 > remaining_budget {
                    return Err(format!(
                        "ZIP archive exceeds maximum cumulative decompressed size ({MAX_ZIP_TOTAL_BYTES} bytes)"
                    ));
                }
                payload.to_vec()
            }
            8 => {
                let mut decoder = DeflateDecoder::new(payload).take(entry_cap + 1);
                let mut out = Vec::with_capacity((uncompressed_size as usize).min(1024 * 1024));
                decoder
                    .read_to_end(&mut out)
                    .map_err(|e| format!("Failed to deflate ZIP entry '{name}': {e}"))?;
                if out.len() as u64 > MAX_ZIP_ENTRY_BYTES {
                    return Err(format!(
                        "ZIP entry '{name}' exceeds maximum decompressed size limit"
                    ));
                }
                if out.len() as u64 > remaining_budget {
                    return Err(format!(
                        "ZIP archive exceeds maximum cumulative decompressed size ({MAX_ZIP_TOTAL_BYTES} bytes)"
                    ));
                }
                out
            }
            other => {
                return Err(format!(
                    "Unsupported ZIP compression method {other} for entry '{name}'"
                ));
            }
        };

        total_uncompressed = total_uncompressed.saturating_add(data.len() as u64);
        entries.push((name, data));
    }

    Ok(entries)
}
