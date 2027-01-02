//! Filename template rendering and sanitization for batch export.

use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

/// Renders an export filename stem (without extension) from `template`.
///
/// Supported placeholders:
/// - `{orig}`: file stem of `source_name` (extension stripped, e.g. `"IMG_1234.CR3"` -> `"IMG_1234"`).
/// - `{seq}`: 4-digit zero-padded sequence index (e.g. `1` -> `"0001"`).
/// - `{seq:0N}`: zero-padded sequence index with custom width `N` (e.g. `{seq:04}` -> `"0001"`, `{seq:03}` -> `"001"`).
/// - `{date}`: current UTC date formatted as `YYYY-MM-DD`.
///
/// Any characters invalid in cross-platform filenames are replaced with `'_'`.
pub fn render_filename_template(
    template: &str,
    source_name: &str,
    sequence_index: usize,
) -> String {
    let date_ymd = current_utc_date_ymd();
    render_filename_template_with_date(template, source_name, sequence_index, &date_ymd)
}

/// Deterministic variant of [`render_filename_template`] accepting an explicit `date_ymd` string.
pub fn render_filename_template_with_date(
    template: &str,
    source_name: &str,
    sequence_index: usize,
    date_ymd: &str,
) -> String {
    render_filename_template_internal(template, source_name, sequence_index, date_ymd, None)
}

/// Renders an export filename stem for a Multi-Crop deliverable identified by `crop_tag`
/// (e.g. `"16x9"`, `"4x5"`, `"1x1"`).
///
/// If `template` contains `{crop}` or `{ratio}`, the sanitized `crop_tag` replaces that token;
/// otherwise `_{crop_tag}` is appended automatically so every aspect ratio produces a distinct stem.
pub fn render_multi_crop_filename_template(
    template: &str,
    source_name: &str,
    sequence_index: usize,
    crop_tag: &str,
) -> String {
    let date_ymd = current_utc_date_ymd();
    render_multi_crop_filename_template_with_date(
        template,
        source_name,
        sequence_index,
        crop_tag,
        &date_ymd,
    )
}

/// Deterministic variant of [`render_multi_crop_filename_template`] accepting an explicit `date_ymd`.
pub fn render_multi_crop_filename_template_with_date(
    template: &str,
    source_name: &str,
    sequence_index: usize,
    crop_tag: &str,
    date_ymd: &str,
) -> String {
    let clean_tag = crate::multi_crop::sanitize_crop_tag(crop_tag);
    let effective_tag = if clean_tag.is_empty() {
        "crop"
    } else {
        clean_tag.as_str()
    };
    render_filename_template_internal(
        template,
        source_name,
        sequence_index,
        date_ymd,
        Some(effective_tag),
    )
}

fn render_filename_template_internal(
    template: &str,
    source_name: &str,
    sequence_index: usize,
    date_ymd: &str,
    crop_tag: Option<&str>,
) -> String {
    let orig_stem = extract_source_stem(source_name);
    let effective_template = if template.trim().is_empty() {
        "{orig}"
    } else {
        template
    };

    let mut out = String::with_capacity(effective_template.len() + orig_stem.len() + 24);
    let mut used_crop_token = false;
    let bytes = effective_template.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'{'
            && let Some(rel_end) = effective_template[i + 1..].find('}')
        {
            let token = &effective_template[i + 1..i + 1 + rel_end];
            if let Some(tag) = crop_tag
                && matches!(token, "crop" | "ratio")
            {
                out.push_str(tag);
                used_crop_token = true;
                i += rel_end + 2;
                continue;
            }
            if let Some(replacement) = resolve_token(token, &orig_stem, sequence_index, date_ymd) {
                out.push_str(&replacement);
                i += rel_end + 2;
                continue;
            }
        }
        // Advance by one valid UTF-8 char.
        let Some(ch) = effective_template[i..].chars().next() else {
            break;
        };
        out.push(ch);
        i += ch.len_utf8();
    }

    if let Some(tag) = crop_tag
        && !used_crop_token
    {
        if !out.is_empty() && !out.ends_with('_') && !out.ends_with('-') {
            out.push('_');
        }
        out.push_str(tag);
    }

    let sanitized = sanitize_filename_stem(&out);
    if sanitized.is_empty() {
        match crop_tag {
            Some(tag) => format!("export_{sequence_index:04}_{tag}"),
            None => format!("export_{sequence_index:04}"),
        }
    } else {
        sanitized
    }
}

fn resolve_token(
    token: &str,
    orig_stem: &str,
    sequence_index: usize,
    date_ymd: &str,
) -> Option<String> {
    match token {
        "orig" => Some(orig_stem.to_owned()),
        "date" => Some(date_ymd.to_owned()),
        "seq" => Some(format!("{sequence_index:04}")),
        _ => {
            if let Some(fmt_spec) = token.strip_prefix("seq:") {
                if let Some(width_str) = fmt_spec.strip_prefix('0') {
                    if let Ok(width) = width_str.parse::<usize>() {
                        let width = width.clamp(1, 16);
                        return Some(format!("{sequence_index:0width$}"));
                    }
                } else if let Ok(width) = fmt_spec.parse::<usize>() {
                    let width = width.clamp(1, 16);
                    return Some(format!("{sequence_index:0width$}"));
                }
            }
            None
        }
    }
}

fn extract_source_stem(source_name: &str) -> String {
    let trimmed = source_name.trim();
    if trimmed.is_empty() {
        return "untitled".to_owned();
    }
    Path::new(trimmed)
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(trimmed)
        .to_owned()
}

fn sanitize_filename_stem(raw: &str) -> String {
    let mut cleaned = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if matches!(
            ch,
            '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|' | '\0'
        ) || ch.is_control()
        {
            cleaned.push('_');
        } else {
            cleaned.push(ch);
        }
    }
    cleaned.trim().trim_matches('.').to_owned()
}

/// Computes the current UTC date as `YYYY-MM-DD` using Howard Hinnant's civil-from-days algorithm.
pub(crate) fn current_utc_date_ymd() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let (year, month, day) = civil_from_days(days);
    format!("{year:04}-{month:02}-{day:02}")
}

fn civil_from_days(days_since_epoch: i64) -> (i64, u32, u32) {
    let z = days_since_epoch + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    let year = y + i64::from(m <= 2);
    (year, m as u32, d as u32)
}
