//! Standard Adobe XMP RDF sidecar reader & writer.
//!
//! Reads and writes interoperable culling & metadata fields compatible with
//! industry-standard XMP tools, Capture One, FastRawViewer, and Photo Mechanic:
//! - `xmp:Rating` (`0..=5`)
//! - `xmp:Label` (`Red`, `Yellow`, `Green`, `Blue`, `Purple`)
//! - `xmpDM:pick` (`1` = Picked, `0` = Unflagged, `-1` = Rejected)
//! - `dc:subject` (`<rdf:Bag><rdf:li>keyword</rdf:li></rdf:Bag>`)
//! - `dc:title` (`<rdf:Alt><rdf:li xml:lang="x-default">title</rdf:li></rdf:Alt>`)
//! - `dc:description` (`<rdf:Alt><rdf:li xml:lang="x-default">caption</rdf:li></rdf:Alt>`)
//! - `dc:creator` (`<rdf:Seq><rdf:li>creator</rdf:li></rdf:Seq>`)
//! - `dc:rights` (`<rdf:Alt><rdf:li xml:lang="x-default">copyright</rdf:li></rdf:Alt>`)
//! - Industry-standard `crs:*` develop settings (two-way XMP sidecar interoperability)

use quick_xml::Reader;
use quick_xml::events::Event;
use rawr_core::{ColorLabel, EditRecipe, PhotoCuration, PickFlag};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static ATOMIC_WRITE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Parses curation metadata from an XMP XML string.
pub fn parse_xmp_str(xml: &str) -> PhotoCuration {
    let mut out = PhotoCuration::default();
    let mut reader = Reader::from_str(xml);
    reader.config_mut().trim_text(true);

    let mut buf = Vec::new();
    let mut in_subject = false;
    let mut in_subject_li = false;
    let mut in_title = false;
    let mut in_title_li = false;
    let mut title_li_is_default = false;
    let mut in_description = false;
    let mut in_description_li = false;
    let mut description_li_is_default = false;
    let mut in_creator = false;
    let mut in_creator_li = false;
    let mut creators: Vec<String> = Vec::new();
    let mut in_rights = false;
    let mut in_rights_li = false;
    let mut rights_li_is_default = false;
    let mut in_rating_elem = false;
    let mut in_label_elem = false;
    let mut in_pick_elem = false;

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(ref e)) => {
                let name = String::from_utf8_lossy(e.name().as_ref()).to_string();
                let mut is_x_default = false;

                for attr in e.attributes().flatten() {
                    let key = String::from_utf8_lossy(attr.key.as_ref());
                    let val = attr
                        .unescape_value()
                        .map(|v| v.into_owned())
                        .unwrap_or_default();
                    match key.as_ref() {
                        "xmp:Rating" | "Rating" => {
                            if let Ok(r) = val.trim().parse::<i32>() {
                                out.rating = r.clamp(0, 5) as u8;
                            }
                        }
                        "xmp:Label" | "Label" => {
                            out.color_label = ColorLabel::from_xmp_str(&val);
                        }
                        "xmpDM:pick" | "rawr:pick" => {
                            if let Ok(p) = val.trim().parse::<i32>() {
                                out.flag = PickFlag::from_xmp_pick(p);
                            }
                        }
                        "dc:title" => {
                            let t = val.trim();
                            if !t.is_empty() {
                                out.title = Some(t.to_owned());
                            }
                        }
                        "dc:description" => {
                            let d = val.trim();
                            if !d.is_empty() {
                                out.caption = Some(d.to_owned());
                            }
                        }
                        "dc:creator" => {
                            let c = val.trim();
                            if !c.is_empty() {
                                out.creator = Some(c.to_owned());
                            }
                        }
                        "dc:rights" => {
                            let r = val.trim();
                            if !r.is_empty() {
                                out.copyright = Some(r.to_owned());
                            }
                        }
                        "xml:lang" if val.eq_ignore_ascii_case("x-default") => {
                            is_x_default = true;
                        }
                        _ => {}
                    }
                }

                match name.as_str() {
                    "dc:subject" => in_subject = true,
                    "dc:title" => in_title = true,
                    "dc:description" => in_description = true,
                    "dc:creator" => in_creator = true,
                    "dc:rights" => in_rights = true,
                    "rdf:li" if in_subject => in_subject_li = true,
                    "rdf:li" if in_title => {
                        in_title_li = true;
                        title_li_is_default = is_x_default;
                    }
                    "rdf:li" if in_description => {
                        in_description_li = true;
                        description_li_is_default = is_x_default;
                    }
                    "rdf:li" if in_creator => in_creator_li = true,
                    "rdf:li" if in_rights => {
                        in_rights_li = true;
                        rights_li_is_default = is_x_default;
                    }
                    "xmp:Rating" => in_rating_elem = true,
                    "xmp:Label" => in_label_elem = true,
                    "xmpDM:pick" | "rawr:pick" => in_pick_elem = true,
                    _ => {}
                }
            }
            Ok(Event::Empty(ref e)) => {
                // Attributes on self-closing <rdf:Description ... />
                for attr in e.attributes().flatten() {
                    let key = String::from_utf8_lossy(attr.key.as_ref());
                    let val = attr
                        .unescape_value()
                        .map(|v| v.into_owned())
                        .unwrap_or_default();
                    match key.as_ref() {
                        "xmp:Rating" | "Rating" => {
                            if let Ok(r) = val.trim().parse::<i32>() {
                                out.rating = r.clamp(0, 5) as u8;
                            }
                        }
                        "xmp:Label" | "Label" => {
                            out.color_label = ColorLabel::from_xmp_str(&val);
                        }
                        "xmpDM:pick" | "rawr:pick" => {
                            if let Ok(p) = val.trim().parse::<i32>() {
                                out.flag = PickFlag::from_xmp_pick(p);
                            }
                        }
                        "dc:title" => {
                            let t = val.trim();
                            if !t.is_empty() {
                                out.title = Some(t.to_owned());
                            }
                        }
                        "dc:description" => {
                            let d = val.trim();
                            if !d.is_empty() {
                                out.caption = Some(d.to_owned());
                            }
                        }
                        "dc:creator" => {
                            let c = val.trim();
                            if !c.is_empty() {
                                out.creator = Some(c.to_owned());
                            }
                        }
                        "dc:rights" => {
                            let r = val.trim();
                            if !r.is_empty() {
                                out.copyright = Some(r.to_owned());
                            }
                        }
                        _ => {}
                    }
                }
            }
            Ok(Event::Text(e)) => {
                if let Ok(txt) = e.unescape() {
                    let trimmed = txt.trim();
                    if in_subject_li && !trimmed.is_empty() {
                        out.keywords.push(trimmed.to_owned());
                    } else if in_title_li && !trimmed.is_empty() {
                        if out.title.is_none() || title_li_is_default {
                            out.title = Some(trimmed.to_owned());
                        }
                    } else if in_description_li && !trimmed.is_empty() {
                        if out.caption.is_none() || description_li_is_default {
                            out.caption = Some(trimmed.to_owned());
                        }
                    } else if in_creator_li && !trimmed.is_empty() {
                        creators.push(trimmed.to_owned());
                    } else if in_rights_li && !trimmed.is_empty() {
                        if out.copyright.is_none() || rights_li_is_default {
                            out.copyright = Some(trimmed.to_owned());
                        }
                    } else if in_title && !trimmed.is_empty() && out.title.is_none() {
                        out.title = Some(trimmed.to_owned());
                    } else if in_description && !trimmed.is_empty() && out.caption.is_none() {
                        out.caption = Some(trimmed.to_owned());
                    } else if in_creator && !trimmed.is_empty() && out.creator.is_none() {
                        out.creator = Some(trimmed.to_owned());
                    } else if in_rights && !trimmed.is_empty() && out.copyright.is_none() {
                        out.copyright = Some(trimmed.to_owned());
                    } else if in_rating_elem && let Ok(r) = trimmed.parse::<i32>() {
                        out.rating = r.clamp(0, 5) as u8;
                    } else if in_label_elem {
                        out.color_label = ColorLabel::from_xmp_str(trimmed);
                    } else if in_pick_elem && let Ok(p) = trimmed.parse::<i32>() {
                        out.flag = PickFlag::from_xmp_pick(p);
                    }
                }
            }
            Ok(Event::End(ref e)) => {
                let name = String::from_utf8_lossy(e.name().as_ref()).to_string();
                match name.as_str() {
                    "dc:subject" => in_subject = false,
                    "dc:title" => in_title = false,
                    "dc:description" => in_description = false,
                    "dc:creator" => in_creator = false,
                    "dc:rights" => in_rights = false,
                    "rdf:li" => {
                        in_subject_li = false;
                        in_title_li = false;
                        title_li_is_default = false;
                        in_description_li = false;
                        description_li_is_default = false;
                        in_creator_li = false;
                        in_rights_li = false;
                        rights_li_is_default = false;
                    }
                    "xmp:Rating" => in_rating_elem = false,
                    "xmp:Label" => in_label_elem = false,
                    "xmpDM:pick" | "rawr:pick" => in_pick_elem = false,
                    _ => {}
                }
            }
            Ok(Event::Eof) | Err(_) => break,
            _ => {}
        }
        buf.clear();
    }

    if !creators.is_empty() {
        out.creator = Some(creators.join(", "));
    }

    out
}

/// Serializes curation metadata into a clean standards-compliant XMP RDF sidecar.
pub fn format_xmp_str(curation: &PhotoCuration) -> String {
    format_xmp_str_with_recipe(curation, None)
}

/// Serializes curation metadata and optional non-neutral [`EditRecipe`] `crs:*` develop
/// attributes into a standards-compliant XMP RDF sidecar.
pub fn format_xmp_str_with_recipe(curation: &PhotoCuration, recipe: Option<&EditRecipe>) -> String {
    let crs_attrs = recipe
        .filter(|r| !r.is_neutral())
        .map(rawr_core::serialize_recipe_to_crs_attrs)
        .unwrap_or_default();
    let masks_xml = recipe
        .map(|r| rawr_core::serialize_masks_to_xmp_xml(&r.masks))
        .unwrap_or_default();
    let has_crs = !crs_attrs.is_empty() || !masks_xml.is_empty();

    let mut xml = String::with_capacity(if !has_crs {
        512
    } else {
        2048 + masks_xml.len()
    });
    xml.push_str("<?xpacket begin=\"\u{feff}\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>\n");
    xml.push_str("<x:xmpmeta xmlns:x=\"adobe:ns:meta/\" x:xmptk=\"rawr\">\n");
    xml.push_str("  <rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\n");
    xml.push_str(
        "    <rdf:Description rdf:about=\"\"\n      xmlns:xmp=\"http://ns.adobe.com/xap/1.0/\"\n      xmlns:xmpDM=\"http://ns.adobe.com/xmp/1.0/DynamicMedia/\"\n      xmlns:dc=\"http://purl.org/dc/elements/1.1/\"\n",
    );
    if has_crs {
        xml.push_str("      xmlns:crs=\"http://ns.adobe.com/camera-raw-settings/1.0/\"\n");
    }
    if !masks_xml.is_empty() {
        xml.push_str("      xmlns:rawr=\"https://rawr.app/ns/1.0/\"\n");
    }
    xml.push_str(&format!(
        "      xmp:Rating=\"{}\"\n",
        curation.rating.min(5)
    ));
    if let Some(label) = curation.color_label.to_xmp_str() {
        xml.push_str(&format!("      xmp:Label=\"{label}\"\n"));
    }
    if crs_attrs.is_empty() {
        xml.push_str(&format!(
            "      xmpDM:pick=\"{}\">\n",
            curation.flag.to_xmp_pick()
        ));
    } else {
        xml.push_str(&format!(
            "      xmpDM:pick=\"{}\"\n",
            curation.flag.to_xmp_pick()
        ));
        for (idx, (key, val)) in crs_attrs.iter().enumerate() {
            let escaped = escape_xml(val);
            let suffix = if idx + 1 == crs_attrs.len() {
                ">\n"
            } else {
                "\n"
            };
            xml.push_str(&format!("      {key}=\"{escaped}\"{suffix}"));
        }
    }

    if let Some(title) = curation
        .title
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let escaped = escape_xml(title);
        xml.push_str("      <dc:title>\n        <rdf:Alt>\n");
        xml.push_str(&format!(
            "          <rdf:li xml:lang=\"x-default\">{escaped}</rdf:li>\n"
        ));
        xml.push_str("        </rdf:Alt>\n      </dc:title>\n");
    }

    if let Some(caption) = curation
        .caption
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let escaped = escape_xml(caption);
        xml.push_str("      <dc:description>\n        <rdf:Alt>\n");
        xml.push_str(&format!(
            "          <rdf:li xml:lang=\"x-default\">{escaped}</rdf:li>\n"
        ));
        xml.push_str("        </rdf:Alt>\n      </dc:description>\n");
    }

    if let Some(creator) = curation
        .creator
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let escaped = escape_xml(creator);
        xml.push_str("      <dc:creator>\n        <rdf:Seq>\n");
        xml.push_str(&format!("          <rdf:li>{escaped}</rdf:li>\n"));
        xml.push_str("        </rdf:Seq>\n      </dc:creator>\n");
    }

    if let Some(copyright) = curation
        .copyright
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let escaped = escape_xml(copyright);
        xml.push_str("      <dc:rights>\n        <rdf:Alt>\n");
        xml.push_str(&format!(
            "          <rdf:li xml:lang=\"x-default\">{escaped}</rdf:li>\n"
        ));
        xml.push_str("        </rdf:Alt>\n      </dc:rights>\n");
    }

    if !curation.keywords.is_empty() {
        xml.push_str("      <dc:subject>\n        <rdf:Bag>\n");
        for kw in &curation.keywords {
            let escaped = escape_xml(kw);
            xml.push_str(&format!("          <rdf:li>{escaped}</rdf:li>\n"));
        }
        xml.push_str("        </rdf:Bag>\n      </dc:subject>\n");
    }

    if !masks_xml.is_empty() {
        xml.push_str(&masks_xml);
    }

    xml.push_str("    </rdf:Description>\n");
    xml.push_str("  </rdf:RDF>\n");
    xml.push_str("</x:xmpmeta>\n");
    xml.push_str("<?xpacket end=\"w\"?>\n");
    xml
}

pub fn read_xmp_file(path: &Path) -> Option<PhotoCuration> {
    let content = std::fs::read_to_string(path).ok()?;
    Some(parse_xmp_str(&content))
}

/// Reads an `.xmp` sidecar from disk and parses any Adobe Camera Raw `crs:*` develop
/// settings into an [`EditRecipe`].
pub fn read_xmp_recipe(path: &Path) -> Option<EditRecipe> {
    let xml = std::fs::read_to_string(path).ok()?;
    rawr_core::parse_xmp_develop_recipe(&xml)
}

pub fn write_xmp_file(path: &Path, curation: &PhotoCuration) -> std::io::Result<()> {
    write_xmp_file_with_recipe(path, curation, None)
}

/// Writes an `.xmp` sidecar containing curation metadata and, when `recipe` is `Some`
/// and non-neutral, industry-standard `crs:*` develop attributes.
pub fn write_xmp_file_with_recipe(
    path: &Path,
    curation: &PhotoCuration,
    recipe: Option<&EditRecipe>,
) -> std::io::Result<()> {
    let xml = format_xmp_str_with_recipe(curation, recipe);
    atomic_write(path, xml.as_bytes())
}

pub fn atomic_write(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let pid = std::process::id();
    let seq = ATOMIC_WRITE_SEQ.fetch_add(1, Ordering::Relaxed);

    let mut tmp_os = path.as_os_str().to_os_string();
    tmp_os.push(format!(".{pid}.{seq}.rawr_tmp"));
    let tmp = PathBuf::from(tmp_os);

    if let Err(err) = (|| -> std::io::Result<()> {
        let mut file = std::fs::File::create(&tmp)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        Ok(())
    })() {
        let _ = std::fs::remove_file(&tmp);
        return Err(err);
    }

    match std::fs::rename(&tmp, path) {
        Ok(()) => Ok(()),
        Err(rename_err) => {
            // Safe backup-rename fallback (e.g., on filesystems where rename over an
            // existing target fails): move target aside to a unique `.bak`, move `tmp`
            // into place, and restore `.bak` if replacement still fails.
            if path.exists() {
                let mut bak_os = path.as_os_str().to_os_string();
                bak_os.push(format!(".{pid}.{seq}.bak"));
                let bak = PathBuf::from(bak_os);

                if let Err(bak_err) = std::fs::rename(path, &bak) {
                    let _ = std::fs::remove_file(&tmp);
                    return Err(bak_err);
                }
                match std::fs::rename(&tmp, path) {
                    Ok(()) => {
                        let _ = std::fs::remove_file(&bak);
                        Ok(())
                    }
                    Err(replace_err) => {
                        let _ = std::fs::rename(&bak, path);
                        let _ = std::fs::remove_file(&tmp);
                        Err(replace_err)
                    }
                }
            } else {
                let _ = std::fs::remove_file(&tmp);
                Err(rename_err)
            }
        }
    }
}

fn escape_xml(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xmp_roundtrip_preserves_rating_label_flag_keywords_title_caption() {
        let orig = PhotoCuration {
            rating: 5,
            flag: PickFlag::Picked,
            color_label: ColorLabel::Green,
            keywords: vec!["landscape".to_owned(), "sunset & gold".to_owned()],
            title: Some("Alpine Glow & Mist".to_owned()),
            caption: Some("Shot at dawn near <Mt. Hood> \"north ridge\".".to_owned()),
            ..Default::default()
        };
        let xml = format_xmp_str(&orig);
        assert!(xml.contains("<dc:title>"));
        assert!(xml.contains("<dc:description>"));
        assert!(xml.contains("xml:lang=\"x-default\""));

        let parsed = parse_xmp_str(&xml);
        assert_eq!(parsed.rating, 5);
        assert_eq!(parsed.flag, PickFlag::Picked);
        assert_eq!(parsed.color_label, ColorLabel::Green);
        assert_eq!(parsed.keywords, orig.keywords);
        assert_eq!(parsed.title, orig.title);
        assert_eq!(parsed.caption, orig.caption);
    }

    #[test]
    fn xmp_omits_empty_title_and_caption() {
        let orig = PhotoCuration {
            rating: 3,
            flag: PickFlag::Unflagged,
            color_label: ColorLabel::None,
            keywords: vec![],
            title: Some("   ".to_owned()),
            caption: None,
            ..Default::default()
        };
        let xml = format_xmp_str(&orig);
        assert!(!xml.contains("<dc:title>"));
        assert!(!xml.contains("<dc:description>"));
        let parsed = parse_xmp_str(&xml);
        assert_eq!(parsed.title, None);
        assert_eq!(parsed.caption, None);
    }

    #[test]
    fn xmp_with_recipe_roundtrips_curation_and_crs_develop_attrs() {
        let curation = PhotoCuration {
            rating: 4,
            flag: PickFlag::Picked,
            color_label: ColorLabel::Yellow,
            keywords: vec!["street".to_owned()],
            title: Some("Dusk".to_owned()),
            ..Default::default()
        };
        let mut recipe = EditRecipe {
            exposure: -0.65,
            ..Default::default()
        };
        recipe.calibration.shadows_tint = 11.0;

        let xml = format_xmp_str_with_recipe(&curation, Some(&recipe));
        assert!(xml.contains("xmlns:crs=\"http://ns.adobe.com/camera-raw-settings/1.0/\""));
        assert!(xml.contains("crs:Exposure2012=\"-0.65\""));
        assert!(xml.contains("crs:ShadowTint=\"+11\""));

        let parsed_curation = parse_xmp_str(&xml);
        assert_eq!(parsed_curation.rating, 4);
        assert_eq!(parsed_curation.flag, PickFlag::Picked);
        assert_eq!(parsed_curation.color_label, ColorLabel::Yellow);
        assert_eq!(parsed_curation.keywords, vec!["street"]);
        assert_eq!(parsed_curation.title.as_deref(), Some("Dusk"));

        let parsed_recipe = rawr_core::parse_xmp_develop_recipe(&xml).unwrap();
        assert!((parsed_recipe.exposure - (-0.65)).abs() < 1e-3);
        assert!((parsed_recipe.calibration.shadows_tint - 11.0).abs() < 1e-3);

        // Neutral recipe omits `xmlns:crs`
        let neutral_xml = format_xmp_str_with_recipe(&curation, Some(&EditRecipe::default()));
        assert!(!neutral_xml.contains("xmlns:crs="));
        assert!(rawr_core::parse_xmp_develop_recipe(&neutral_xml).is_none());
    }

    #[test]
    fn xmp_roundtrip_dc_creator_and_dc_rights_element_and_attribute_forms() {
        let orig = PhotoCuration {
            rating: 4,
            creator: Some("Jane & John <Studio>".to_owned()),
            copyright: Some("© 2025 \"North Studio\" — All Rights Reserved".to_owned()),
            ..Default::default()
        };
        let xml = format_xmp_str(&orig);
        assert!(xml.contains("<dc:creator>"));
        assert!(xml.contains("<rdf:Seq>"));
        assert!(xml.contains("<dc:rights>"));
        assert!(xml.contains("<rdf:Alt>"));
        assert!(xml.contains("xml:lang=\"x-default\""));

        let parsed = parse_xmp_str(&xml);
        assert_eq!(parsed.creator, orig.creator);
        assert_eq!(parsed.copyright, orig.copyright);

        // Blank creator / copyright are omitted.
        let blank = PhotoCuration {
            creator: Some("   ".to_owned()),
            copyright: Some("".to_owned()),
            ..Default::default()
        };
        let blank_xml = format_xmp_str(&blank);
        assert!(!blank_xml.contains("<dc:creator>"));
        assert!(!blank_xml.contains("<dc:rights>"));

        // Attribute form on self-closing <rdf:Description ... />.
        let attr_xml = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/">
  <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
    <rdf:Description rdf:about=""
      xmlns:dc="http://purl.org/dc/elements/1.1/"
      dc:creator="Henri Cartier-Bresson"
      dc:rights="© Magnum Photos" />
  </rdf:RDF>
</x:xmpmeta>"#;
        let parsed_attr = parse_xmp_str(attr_xml);
        assert_eq!(
            parsed_attr.creator.as_deref(),
            Some("Henri Cartier-Bresson")
        );
        assert_eq!(parsed_attr.copyright.as_deref(), Some("© Magnum Photos"));

        // Attribute form on non-empty <rdf:Description ...>...</rdf:Description>.
        let start_attr_xml = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/">
  <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
    <rdf:Description rdf:about=""
      xmlns:dc="http://purl.org/dc/elements/1.1/"
      dc:creator="Vivian Maier"
      dc:rights="© Maloof Collection">
    </rdf:Description>
  </rdf:RDF>
</x:xmpmeta>"#;
        let parsed_start_attr = parse_xmp_str(start_attr_xml);
        assert_eq!(parsed_start_attr.creator.as_deref(), Some("Vivian Maier"));
        assert_eq!(
            parsed_start_attr.copyright.as_deref(),
            Some("© Maloof Collection")
        );
    }

    #[test]
    fn xmp_roundtrips_mask_group_corrections_with_semantic_ai_source() {
        let curation = PhotoCuration::default();
        let recipe = EditRecipe {
            masks: vec![rawr_core::LocalMask {
                id: "m1".to_owned(),
                name: "Retouch: Face Skin".to_owned(),
                enabled: true,
                inverted: false,
                opacity: 0.85,
                sub_masks: vec![rawr_core::SubMask::Raster {
                    label: "Face Skin".to_owned(),
                    width: 2,
                    height: 2,
                    alpha_r8: vec![255; 4],
                    op: rawr_core::MaskCombineOp::Add,
                    source: Some(rawr_core::AiMaskSource::People {
                        parts: vec![rawr_core::PeopleMaskPart::FaceSkin],
                        person_index: Some(0),
                    }),
                }],
                raster_feather: 0.14,
                auto_group: Some(rawr_core::ADAPTIVE_PORTRAIT_GROUP.to_owned()),
                adjustments: rawr_core::LocalAdjustments {
                    exposure: 0.20,
                    whites: 12.0,
                    blacks: -8.0,
                    dehaze: 10.0,
                    texture: -24.0,
                    skin_smooth: 52.0,
                    ..Default::default()
                },
                ..Default::default()
            }],
            ..Default::default()
        };

        let xml = format_xmp_str_with_recipe(&curation, Some(&recipe));
        assert!(xml.contains("<crs:MaskGroupBasedCorrections>"));
        assert!(xml.contains("rawr:LocalSkinSmooth=\"52.0\""));
        assert!(xml.contains("rawr:AiMaskSource="));

        let parsed = rawr_core::parse_xmp_develop_recipe(&xml).expect("parse xmp with masks");
        assert_eq!(parsed.masks.len(), 1);
        let m = &parsed.masks[0];
        assert_eq!(m.name, "Retouch: Face Skin");
        assert!(
            m.ai_stale,
            "imported XMP semantic masks should be marked stale for recompute"
        );
        assert!((m.opacity - 0.85).abs() < 1e-2);
        assert!((m.adjustments.skin_smooth - 52.0).abs() < 1e-1);
        assert!((m.adjustments.texture - (-24.0)).abs() < 1.0);
        assert!((m.adjustments.whites - 12.0).abs() < 1.0);
        assert!((m.adjustments.blacks - (-8.0)).abs() < 1.0);
        assert!((m.adjustments.dehaze - 10.0).abs() < 1.0);
        assert_eq!(
            m.primary_ai_source(),
            Some(&rawr_core::AiMaskSource::People {
                parts: vec![rawr_core::PeopleMaskPart::FaceSkin],
                person_index: Some(0),
            })
        );
    }

    #[test]
    fn atomic_write_is_concurrent_safe_and_leaves_no_temp_or_bak_files() {
        let dir =
            std::env::temp_dir().join(format!("rawr_atomic_write_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let target = dir.join("DSC0001.xmp");
        atomic_write(&target, b"initial").unwrap();
        assert_eq!(std::fs::read(&target).unwrap(), b"initial");

        // Concurrent threads writing to distinct sibling paths and the same target
        // must never collide on temp filenames or leave stale `.rawr_tmp` / `.bak` files.
        std::thread::scope(|s| {
            for t in 0..8usize {
                let file_path = dir.join(format!("worker_{t}.xmp"));
                s.spawn(move || {
                    for iter in 0..10usize {
                        let payload = format!("worker-{t}-iter-{iter}");
                        atomic_write(&file_path, payload.as_bytes()).unwrap();
                    }
                });
            }
        });

        for t in 0..8usize {
            let file_path = dir.join(format!("worker_{t}.xmp"));
            assert_eq!(
                std::fs::read_to_string(&file_path).unwrap(),
                format!("worker-{t}-iter-9")
            );
        }

        let leftovers: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .filter(|e| {
                let n = e.file_name().to_string_lossy().to_ascii_lowercase();
                n.ends_with(".rawr_tmp") || n.ends_with(".bak")
            })
            .collect();
        assert!(leftovers.is_empty(), "leftover temp files: {leftovers:?}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
