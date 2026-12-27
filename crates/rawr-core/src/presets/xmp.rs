use super::Preset;
use super::crs::{
    CrsParamSource, map_crs_develop_params, normalize_curve_points, parse_curve_pair_str,
};
use super::io::slugify_ascii;
use super::xmp_masks::parse_xmp_mask_group_corrections;
use crate::catalog_types::CopySyncMask;
use crate::recipe::{CameraProfileId, EditRecipe};
use std::borrow::Cow;
use std::fs;
use std::path::Path;

struct XmpParamSource<'a>(&'a str);

impl CrsParamSource for XmpParamSource<'_> {
    fn get_f32(&self, key: &str) -> Option<f32> {
        get_crs_f32(self.0, key)
    }

    fn get_bool(&self, key: &str) -> Option<bool> {
        get_crs_bool(self.0, key)
    }

    fn get_str(&self, key: &str) -> Option<String> {
        get_crs_str(self.0, key)
    }

    fn get_curve(&self, key: &str) -> Option<Vec<[f32; 2]>> {
        let body = extract_crs_element_body(self.0, key)?;
        let raw_pts: Vec<[f32; 2]> = extract_all_rdf_li(body)
            .into_iter()
            .filter_map(|item| parse_curve_pair_str(&unescape_xml(item.trim())))
            .collect();
        normalize_curve_points(raw_pts)
    }
}

/// Parses an XMP develop preset XML string into a [`Preset`].
pub fn parse_xmp_preset(xml: &str, fallback_name: &str) -> Result<Preset, String> {
    let trimmed = xml.trim_start_matches('\u{feff}').trim();
    if trimmed.is_empty()
        || !trimmed.contains('<')
        || !trimmed.contains('>')
        || (!trimmed.contains("crs:") && !trimmed.contains("camera-raw-settings"))
    {
        return Err("Input does not look like an XMP develop preset".to_owned());
    }

    let look_body = extract_crs_element_body(trimmed, "Look");
    let top_level_xml = if look_body.is_some() {
        strip_crs_element(trimmed, "Look")
    } else {
        Cow::Borrowed(trimmed)
    };

    let look_name = look_body
        .and_then(|look| get_crs_str(look, "Name"))
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());

    let name = get_crs_str(&top_level_xml, "Name")
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .or(look_name)
        .or_else(|| {
            let fb = fallback_name.trim();
            if fb.is_empty() {
                None
            } else {
                Some(fb.to_owned())
            }
        })
        .unwrap_or_else(|| "Imported Preset".to_owned());

    let category = get_crs_str(&top_level_xml, "Group")
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Imported XMP".to_owned());

    let id = format!("xmp_{}", slugify_ascii(&name));
    let mask_group_body = extract_crs_element_body(trimmed, "MaskGroupBasedCorrections");
    let top_level_xml = if mask_group_body.is_some() {
        Cow::Owned(strip_crs_element(&top_level_xml, "MaskGroupBasedCorrections").into_owned())
    } else {
        top_level_xml
    };

    let (mut recipe, mut mask) = map_crs_develop_params(&XmpParamSource(&top_level_xml));

    if let Some(body) = mask_group_body {
        let parsed_masks = parse_xmp_mask_group_corrections(body);
        if !parsed_masks.is_empty() {
            recipe.masks = parsed_masks;
            mask.masks = true;
        }
    }

    // Gracefully honor `crs:Look` metadata (e.g. `<rdf:Description crs:Name="..." crs:Amount="..." crs:ConvertToGrayscale="True">`).
    if let Some(look) = look_body {
        let look_amount = get_crs_f32(look, "Amount").unwrap_or(1.0);
        if look_amount > 1e-4
            && get_crs_bool(&top_level_xml, "ConvertToGrayscale").is_none()
            && get_crs_bool(look, "ConvertToGrayscale") == Some(true)
        {
            recipe.bw.enabled = true;
            mask.bw = true;
        }
    }

    Ok(Preset {
        id,
        name,
        category,
        built_in: false,
        recipe,
        mask,
    })
}

/// Removes the first `<crs:<key> ...>...</crs:<key>>` element from `xml` so top-level
/// metadata and Develop attributes are not shadowed by nested blocks such as `<crs:Look>`.
fn strip_crs_element<'a>(xml: &'a str, key: &str) -> Cow<'a, str> {
    let open_prefix = format!("<crs:{key}");
    let close_tag = format!("</crs:{key}>");
    let mut offset = 0;

    while let Some(rel) = xml[offset..].find(&open_prefix) {
        let start = offset + rel;
        let after_name = start + open_prefix.len();
        let Some(next_char) = xml[after_name..].chars().next() else {
            break;
        };
        offset = after_name;

        if next_char != '>' && !next_char.is_ascii_whitespace() && next_char != '/' {
            continue;
        }
        let Some(open_end_rel) = xml[after_name..].find('>') else {
            break;
        };
        let open_tag_slice = &xml[after_name..after_name + open_end_rel];
        if open_tag_slice.trim_end().ends_with('/') {
            let end = after_name + open_end_rel + 1;
            let mut stripped = String::with_capacity(xml.len() - (end - start));
            stripped.push_str(&xml[..start]);
            stripped.push_str(&xml[end..]);
            return Cow::Owned(stripped);
        }

        let body_start = after_name + open_end_rel + 1;
        let Some(body_end_rel) = xml[body_start..].find(&close_tag) else {
            break;
        };
        let end = body_start + body_end_rel + close_tag.len();
        let mut stripped = String::with_capacity(xml.len() - (end - start));
        stripped.push_str(&xml[..start]);
        stripped.push_str(&xml[end..]);
        return Cow::Owned(stripped);
    }

    Cow::Borrowed(xml)
}

/// Parses industry-standard `crs:*` develop settings from a photo `.xmp`
/// sidecar string into an [`EditRecipe`].
///
/// Returns `Some(recipe)` when `crs:HasSettings="True"` or any recognized `crs:*` develop tag
/// (sliders, calibration, profile, HSL, B&W, curves, color grading, or crop) is present;
/// returns `None` for curation-only or non-XMP inputs.
pub fn parse_xmp_develop_recipe(xml: &str) -> Option<EditRecipe> {
    let trimmed = xml.trim_start_matches('\u{feff}').trim();
    if trimmed.is_empty()
        || !trimmed.contains('<')
        || !trimmed.contains('>')
        || (!trimmed.contains("crs:") && !trimmed.contains("camera-raw-settings"))
    {
        return None;
    }

    let look_body = extract_crs_element_body(trimmed, "Look");
    let top_level_xml = if look_body.is_some() {
        strip_crs_element(trimmed, "Look")
    } else {
        Cow::Borrowed(trimmed)
    };

    let mask_group_body = extract_crs_element_body(trimmed, "MaskGroupBasedCorrections");
    let top_level_xml = if mask_group_body.is_some() {
        Cow::Owned(strip_crs_element(&top_level_xml, "MaskGroupBasedCorrections").into_owned())
    } else {
        top_level_xml
    };

    let (mut recipe, mut mask) = map_crs_develop_params(&XmpParamSource(&top_level_xml));

    if let Some(body) = mask_group_body {
        let parsed_masks = parse_xmp_mask_group_corrections(body);
        if !parsed_masks.is_empty() {
            recipe.masks = parsed_masks;
            mask.masks = true;
        }
    }

    if let Some(look) = look_body {
        let look_amount = get_crs_f32(look, "Amount").unwrap_or(1.0);
        if look_amount > 1e-4 {
            if !mask.profile
                && let Some(look_name) = get_crs_str(look, "Name")
                && let Some(profile) = CameraProfileId::from_xmp_name(&look_name)
            {
                recipe.camera_profile = profile;
                mask.profile = true;
            }
            if get_crs_bool(&top_level_xml, "ConvertToGrayscale").is_none()
                && get_crs_bool(look, "ConvertToGrayscale") == Some(true)
            {
                recipe.bw.enabled = true;
                mask.bw = true;
            }
        }
    }

    // Parse crop & straighten geometry from photo XMP sidecars
    let mut has_crop_tag = false;
    let has_crop_flag = get_crs_bool(&top_level_xml, "HasCrop");
    if has_crop_flag == Some(true) {
        has_crop_tag = true;
    }
    if has_crop_flag != Some(false) {
        let left = get_crs_f32(&top_level_xml, "CropLeft");
        let top = get_crs_f32(&top_level_xml, "CropTop");
        let right = get_crs_f32(&top_level_xml, "CropRight");
        let bottom = get_crs_f32(&top_level_xml, "CropBottom");
        if left.is_some() || top.is_some() || right.is_some() || bottom.is_some() {
            let l = left.unwrap_or(0.0).clamp(0.0, 1.0);
            let t = top.unwrap_or(0.0).clamp(0.0, 1.0);
            let r = right.unwrap_or(1.0).clamp(0.0, 1.0);
            let b = bottom.unwrap_or(1.0).clamp(0.0, 1.0);
            if r > l + 1e-4 && b > t + 1e-4 {
                recipe.geometry.crop_rect = [l, t, r, b];
                has_crop_tag = true;
            }
        }
        if let Some(angle) = get_crs_f32(&top_level_xml, "CropAngle") {
            recipe.geometry.straighten_deg = angle.clamp(-45.0, 45.0);
            has_crop_tag = true;
        }
    }

    let has_settings = get_crs_bool(&top_level_xml, "HasSettings") == Some(true);
    let has_any_param = mask != CopySyncMask::all_disabled() || has_crop_tag;
    if !has_settings && !has_any_param {
        return None;
    }

    Some(recipe)
}

/// Reads and parses an XMP develop preset file from disk.
pub fn import_xmp_preset(path: &Path) -> Result<Preset, String> {
    let xml = fs::read_to_string(path)
        .map_err(|e| format!("Failed to read XMP preset '{}': {e}", path.display()))?;
    let fallback_name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Imported Preset");
    parse_xmp_preset(&xml, fallback_name)
}

pub(super) fn get_crs_str(xml: &str, key: &str) -> Option<String> {
    extract_crs_attr(xml, key).or_else(|| extract_crs_element(xml, key))
}

pub(super) fn get_crs_f32(xml: &str, key: &str) -> Option<f32> {
    let raw = get_crs_str(xml, key)?;
    let v = raw.trim().parse::<f32>().ok()?;
    v.is_finite().then_some(v)
}

pub(super) fn get_crs_bool(xml: &str, key: &str) -> Option<bool> {
    let raw = get_crs_str(xml, key)?;
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" => Some(true),
        "false" | "0" | "no" => Some(false),
        _ => None,
    }
}

/// Extracts `crs:<key>="value"` or `crs:<key>='value'` ensuring exact key boundaries.
fn extract_crs_attr(xml: &str, key: &str) -> Option<String> {
    let needle = format!("crs:{key}");
    let bytes = xml.as_bytes();
    let mut offset = 0;

    while let Some(rel) = xml[offset..].find(&needle) {
        let start = offset + rel;
        let before_ok = start == 0 || bytes[start - 1].is_ascii_whitespace();
        let after = start + needle.len();
        offset = after;

        if !before_ok {
            continue;
        }

        let rest = xml[after..].trim_start();
        let Some(after_eq) = rest.strip_prefix('=') else {
            continue;
        };
        let after_eq = after_eq.trim_start();
        let quote = after_eq.chars().next()?;
        if quote != '"' && quote != '\'' {
            continue;
        }
        let value_rest = &after_eq[quote.len_utf8()..];
        let end_q = value_rest.find(quote)?;
        return Some(unescape_xml(&value_rest[..end_q]));
    }

    None
}

/// Extracts the raw inner body of `<crs:<key> ...>body</crs:<key>>`.
fn extract_crs_element_body<'a>(xml: &'a str, key: &str) -> Option<&'a str> {
    let open_prefix = format!("<crs:{key}");
    let close_tag = format!("</crs:{key}>");
    let mut offset = 0;

    while let Some(rel) = xml[offset..].find(&open_prefix) {
        let start = offset + rel;
        let after_name = start + open_prefix.len();
        let next_char = xml[after_name..].chars().next()?;
        offset = after_name;

        if next_char != '>' && !next_char.is_ascii_whitespace() && next_char != '/' {
            continue;
        }

        let open_end_rel = xml[after_name..].find('>')?;
        let open_tag_slice = &xml[after_name..after_name + open_end_rel];
        if open_tag_slice.trim_end().ends_with('/') {
            // Self-closing tag with no body
            continue;
        }

        let body_start = after_name + open_end_rel + 1;
        let body_end_rel = xml[body_start..].find(&close_tag)?;
        return Some(&xml[body_start..body_start + body_end_rel]);
    }

    None
}

/// Extracts `<crs:<key> ...>value</crs:<key>>`, unwrapping `<rdf:Alt><rdf:li ...>value</rdf:li></rdf:Alt>` when present.
fn extract_crs_element(xml: &str, key: &str) -> Option<String> {
    let body = extract_crs_element_body(xml, key)?;

    if let Some(li_text) = extract_first_rdf_li(body) {
        return Some(unescape_xml(li_text.trim()));
    }

    let plain = body.trim();
    if !plain.is_empty() && !plain.contains('<') {
        return Some(unescape_xml(plain));
    }

    None
}

fn extract_first_rdf_li(body: &str) -> Option<&str> {
    extract_all_rdf_li(body).into_iter().next()
}

fn extract_all_rdf_li(body: &str) -> Vec<&str> {
    let mut items = Vec::new();
    let mut offset = 0;
    while let Some(rel) = body[offset..].find("<rdf:li") {
        let start = offset + rel + "<rdf:li".len();
        let Some(next_char) = body[start..].chars().next() else {
            break;
        };
        offset = start;
        if next_char != '>' && !next_char.is_ascii_whitespace() && next_char != '/' {
            continue;
        }
        let Some(open_end) = body[start..].find('>') else {
            break;
        };
        let open_tag_slice = &body[start..start + open_end];
        if open_tag_slice.trim_end().ends_with('/') {
            offset = start + open_end + 1;
            continue;
        }
        let content_start = start + open_end + 1;
        let Some(close) = body[content_start..].find("</rdf:li>") else {
            break;
        };
        items.push(&body[content_start..content_start + close]);
        offset = content_start + close + "</rdf:li>".len();
    }
    items
}

fn unescape_xml(s: &str) -> String {
    if !s.contains('&') {
        return s.to_owned();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp + 1..];
        if let Some(semi) = after.find(';') {
            let entity = &after[..semi];
            let decoded = match entity {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                _ if entity.starts_with("#x") || entity.starts_with("#X") => {
                    u32::from_str_radix(&entity[2..], 16)
                        .ok()
                        .and_then(char::from_u32)
                }
                _ if entity.starts_with('#') => {
                    entity[1..].parse::<u32>().ok().and_then(char::from_u32)
                }
                _ => None,
            };
            if let Some(ch) = decoded {
                out.push(ch);
                rest = &after[semi + 1..];
                continue;
            }
        }
        out.push('&');
        rest = after;
    }
    out.push_str(rest);
    out
}
