use super::xmp::{get_crs_bool, get_crs_f32, get_crs_str};

/// Serializes local masks into standard CRS/XMP `<crs:MaskGroupBasedCorrections>` XML
/// elements (including standard `crs:Local*` sliders + `rawr:*` extensions for Skin Smooth,
/// GPU Feather/Expand, and semantic [`crate::AiMaskSource`] recipes so imported XMP masks
/// can be automatically recomputed on any photo).
pub fn serialize_masks_to_xmp_xml(masks: &[crate::LocalMask]) -> String {
    if masks.is_empty() {
        return String::new();
    }
    let mut xml = String::with_capacity(masks.len() * 512);
    let linked_stack = masks
        .iter()
        .flat_map(|m| &m.sub_masks)
        .any(|s| matches!(s, crate::SubMask::Linked { .. }));
    xml.push_str("      <crs:MaskGroupBasedCorrections>\n        <rdf:Seq>\n");
    for mask in masks {
        let a = &mask.adjustments;
        let active = if mask.enabled { "true" } else { "false" };
        let inv = if mask.inverted { "true" } else { "false" };
        let name_esc = escape_xmp_attr(&mask.name);
        xml.push_str("          <rdf:li>\n");
        xml.push_str("            <rdf:Description\n");
        xml.push_str("              crs:What=\"Correction\"\n");
        xml.push_str(&format!(
            "              crs:CorrectionActive=\"{active}\"\n"
        ));
        xml.push_str(&format!(
            "              crs:CorrectionName=\"{name_esc}\"\n"
        ));
        xml.push_str(&format!(
            "              crs:CorrectionAmount=\"{:.3}\"\n",
            mask.opacity.clamp(0.0, 1.0)
        ));
        xml.push_str(&format!(
            "              crs:LocalExposure2012=\"{:.3}\"\n",
            (a.exposure / 4.0).clamp(-1.0, 1.0)
        ));
        xml.push_str(&format!(
            "              crs:LocalContrast2012=\"{:.3}\"\n",
            (a.contrast * 0.01).clamp(-1.0, 1.0)
        ));
        xml.push_str(&format!(
            "              crs:LocalHighlights2012=\"{:.3}\"\n",
            (a.highlights * 0.01).clamp(-1.0, 1.0)
        ));
        xml.push_str(&format!(
            "              crs:LocalShadows2012=\"{:.3}\"\n",
            (a.shadows * 0.01).clamp(-1.0, 1.0)
        ));
        xml.push_str(&format!(
            "              crs:LocalWhites2012=\"{:.3}\"\n",
            (a.whites * 0.01).clamp(-1.0, 1.0)
        ));
        xml.push_str(&format!(
            "              crs:LocalBlacks2012=\"{:.3}\"\n",
            (a.blacks * 0.01).clamp(-1.0, 1.0)
        ));
        xml.push_str(&format!(
            "              crs:LocalClarity2012=\"{:.3}\"\n",
            (a.clarity * 0.01).clamp(-1.0, 1.0)
        ));
        xml.push_str(&format!(
            "              crs:LocalTexture=\"{:.3}\"\n",
            (a.texture * 0.01).clamp(-1.0, 1.0)
        ));
        xml.push_str(&format!(
            "              crs:LocalDehaze=\"{:.3}\"\n",
            (a.dehaze * 0.01).clamp(-1.0, 1.0)
        ));
        xml.push_str(&format!(
            "              crs:LocalSaturation=\"{:.3}\"\n",
            (a.saturation * 0.01).clamp(-1.0, 1.0)
        ));
        xml.push_str(&format!(
            "              crs:LocalTemperature=\"{:.3}\"\n",
            (a.temperature * 0.01).clamp(-1.0, 1.0)
        ));
        xml.push_str(&format!(
            "              crs:LocalTint=\"{:.3}\"\n",
            (a.tint * 0.01).clamp(-1.0, 1.0)
        ));
        xml.push_str(&format!(
            "              crs:LocalSharpness=\"{:.3}\"\n",
            (a.sharpness * 0.01).clamp(-1.0, 1.0)
        ));
        xml.push_str(&format!(
            "              crs:LocalLuminanceNoise=\"{:.3}\"\n",
            (a.denoise * 0.01).clamp(0.0, 1.0)
        ));
        xml.push_str(&format!(
            "              rawr:LocalSkinSmooth=\"{:.1}\"\n",
            a.skin_smooth.clamp(0.0, 100.0)
        ));
        xml.push_str(&format!(
            "              rawr:LocalSharpen=\"{:.1}\"\n",
            a.sharpen.clamp(-100.0, 100.0)
        ));
        xml.push_str(&format!(
            "              rawr:LocalHueShift=\"{:.1}\"\n",
            a.hue_shift.clamp(-100.0, 100.0)
        ));
        xml.push_str(&format!(
            "              rawr:LocalCurveMidtone=\"{:.1}\"\n",
            a.curve_midtone.clamp(-100.0, 100.0)
        ));
        xml.push_str(&format!("              rawr:MaskInverted=\"{inv}\"\n"));
        if a.protect_grading {
            xml.push_str("              rawr:ProtectGrading=\"true\"\n");
        }
        if let Some(color) = a.replacement {
            let [r, g, b] = color.source;
            let [x, y, z] = color.target;
            xml.push_str(&format!(
                "              rawr:ReplaceColor=\"[{r},{g},{b},{x},{y},{z},{},{}]\"\n",
                color.amount, color.range
            ));
        }
        // A Compose sidecar can reference even a single, otherwise unlinked mask.
        xml.push_str(&format!(
            "              rawr:MaskId=\"{}\"\n",
            escape_xmp_attr(&mask.id)
        ));
        if linked_stack {
            // XMP stores the semantic source separately and never embeds pixel alpha.
            // Keep all components in order, preserving raster combine op and source.
            let parts: Vec<serde_json::Value> = mask
                .sub_masks
                .iter()
                .filter_map(|s| match s {
                    crate::SubMask::Raster {
                        label, op, source, ..
                    } => Some(serde_json::json!({
                        "kind": "raster_slot",
                        "label": label,
                        "op": op,
                        "source": source,
                    })),
                    _ => serde_json::to_value(s).ok(),
                })
                .collect();
            if let Ok(json) = serde_json::to_string(&(parts, &mask.sub_mask_inverted)) {
                xml.push_str(&format!(
                    "              rawr:LiveGeometry=\"{}\"\n",
                    escape_xmp_attr(&json)
                ));
            }
        }
        xml.push_str(&format!(
            "              rawr:MaskRasterFeather=\"{:.3}\"\n",
            mask.raster_feather.clamp(0.0, 1.0)
        ));
        xml.push_str(&format!(
            "              rawr:MaskRasterExpand=\"{:.3}\"\n",
            mask.raster_expand.clamp(-1.0, 1.0)
        ));
        if let Some(group) = &mask.auto_group {
            xml.push_str(&format!(
                "              rawr:AutoGroup=\"{}\"\n",
                escape_xmp_attr(group)
            ));
        }
        if let Some(selection) = mask
            .sub_masks
            .iter()
            .find(|s| s.ai_source().is_some())
            .and_then(crate::SubMask::depth_selection)
            && let Ok(json) = serde_json::to_string(&selection)
        {
            xml.push_str(&format!(
                "              rawr:DepthSelection=\"{}\"\n",
                escape_xmp_attr(&json)
            ));
        }
        if let Some(edges) = mask
            .sub_masks
            .iter()
            .find(|s| s.ai_source().is_some())
            .and_then(crate::SubMask::subject_edges)
            && let Ok(json) = serde_json::to_string(&edges.settings)
        {
            xml.push_str(&format!(
                "              rawr:SubjectEdges=\"{}\"\n",
                escape_xmp_attr(&json)
            ));
        }
        if let Some(src) = mask.primary_ai_source()
            && let Ok(src_json) = serde_json::to_string(src)
        {
            xml.push_str(&format!(
                "              rawr:AiMaskSource=\"{}\"\n",
                escape_xmp_attr(&src_json)
            ));
        }
        xml.push_str("              />\n");
        xml.push_str("          </rdf:li>\n");
    }
    xml.push_str("        </rdf:Seq>\n      </crs:MaskGroupBasedCorrections>\n");
    xml
}

fn escape_xmp_attr(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

fn unescape_xmp_attr(s: &str) -> String {
    s.replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

fn get_rawr_attr(xml: &str, key: &str) -> Option<String> {
    let needle = format!("rawr:{key}=\"");
    let start = xml.find(&needle)? + needle.len();
    let rest = &xml[start..];
    let end = rest.find('"')?;
    Some(unescape_xmp_attr(&rest[..end]))
}

/// Finds the next balanced `<rdf:li ...>...</rdf:li>` (or self-closing `<rdf:li .../>`)
/// element in `input`, safely handling nested `<rdf:li>` inside `<crs:CorrectionMasks>`.
fn next_balanced_rdf_li(input: &str) -> Option<(&str, &str)> {
    let start = input.find("<rdf:li")?;
    let rest = &input[start..];
    let open_end = rest.find('>')?;
    if rest[..open_end].ends_with('/') {
        let end = open_end + 1;
        return Some((&rest[..end], &rest[end..]));
    }
    let mut depth = 1usize;
    let mut pos = open_end + 1;
    while pos < rest.len() {
        let next_open = rest[pos..].find("<rdf:li");
        let next_close = rest[pos..].find("</rdf:li>");
        match (next_open, next_close) {
            (Some(o), Some(c)) if o < c => {
                let tag_start = pos + o;
                let Some(tag_close) = rest[tag_start..].find('>') else {
                    break;
                };
                if !rest[tag_start..tag_start + tag_close].ends_with('/') {
                    depth += 1;
                }
                pos = tag_start + tag_close + 1;
            }
            (_, Some(c)) => {
                let close_end = pos + c + "</rdf:li>".len();
                depth -= 1;
                if depth == 0 {
                    return Some((&rest[..close_end], &rest[close_end..]));
                }
                pos = close_end;
            }
            _ => break,
        }
    }
    None
}

/// Parses `<crs:MaskGroupBasedCorrections>` items (from external CRS/XMP or RAWr `.xmp` sidecars)
/// into [`crate::LocalMask`] entries. Semantic AI masks are reconstructed with a placeholder
/// `1×1` raster and `ai_stale = true` so RAWr automatically recomputes them on the target photo.
pub(super) fn parse_xmp_mask_group_corrections(body: &str) -> Vec<crate::LocalMask> {
    let mut masks = Vec::new();
    let mut cursor = body;
    let mut idx = 0usize;

    while let Some((item, next_cursor)) = next_balanced_rdf_li(cursor) {
        cursor = next_cursor;

        // Skip nested mask-subitem lists that aren't top-level Corrections.
        if !item.contains("crs:What=\"Correction\"") && !item.contains("crs:CorrectionName=") {
            continue;
        }
        idx += 1;
        let name = get_crs_str(item, "CorrectionName")
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| format!("XMP Mask {idx}"));
        let enabled = get_crs_bool(item, "CorrectionActive").unwrap_or(true);
        let opacity = get_crs_f32(item, "CorrectionAmount")
            .unwrap_or(1.0)
            .clamp(0.0, 1.0);
        let inverted = get_rawr_attr(item, "MaskInverted")
            .map(|v| v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let raster_feather = get_rawr_attr(item, "MaskRasterFeather")
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|x| x.is_finite())
            .unwrap_or(0.0)
            .clamp(0.0, 1.0);
        let raster_expand = get_rawr_attr(item, "MaskRasterExpand")
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|x| x.is_finite())
            .unwrap_or(0.0)
            .clamp(-1.0, 1.0);
        let auto_group = get_rawr_attr(item, "AutoGroup").filter(|s| !s.is_empty());

        let adjustments = crate::LocalAdjustments {
            exposure: (get_crs_f32(item, "LocalExposure2012").unwrap_or(0.0) * 4.0)
                .clamp(-4.0, 4.0),
            contrast: (get_crs_f32(item, "LocalContrast2012").unwrap_or(0.0) * 100.0)
                .clamp(-100.0, 100.0),
            highlights: (get_crs_f32(item, "LocalHighlights2012").unwrap_or(0.0) * 100.0)
                .clamp(-100.0, 100.0),
            shadows: (get_crs_f32(item, "LocalShadows2012").unwrap_or(0.0) * 100.0)
                .clamp(-100.0, 100.0),
            whites: (get_crs_f32(item, "LocalWhites2012").unwrap_or(0.0) * 100.0)
                .clamp(-100.0, 100.0),
            blacks: (get_crs_f32(item, "LocalBlacks2012").unwrap_or(0.0) * 100.0)
                .clamp(-100.0, 100.0),
            clarity: (get_crs_f32(item, "LocalClarity2012").unwrap_or(0.0) * 100.0)
                .clamp(-100.0, 100.0),
            texture: (get_crs_f32(item, "LocalTexture").unwrap_or(0.0) * 100.0)
                .clamp(-100.0, 100.0),
            dehaze: (get_crs_f32(item, "LocalDehaze").unwrap_or(0.0) * 100.0).clamp(-100.0, 100.0),
            saturation: (get_crs_f32(item, "LocalSaturation").unwrap_or(0.0) * 100.0)
                .clamp(-100.0, 100.0),
            temperature: (get_crs_f32(item, "LocalTemperature").unwrap_or(0.0) * 100.0)
                .clamp(-100.0, 100.0),
            tint: (get_crs_f32(item, "LocalTint").unwrap_or(0.0) * 100.0).clamp(-100.0, 100.0),
            sharpness: (get_crs_f32(item, "LocalSharpness").unwrap_or(0.0) * 100.0)
                .clamp(-100.0, 100.0),
            denoise: (get_crs_f32(item, "LocalLuminanceNoise").unwrap_or(0.0) * 100.0)
                .clamp(0.0, 100.0),
            skin_smooth: get_rawr_attr(item, "LocalSkinSmooth")
                .and_then(|v| v.parse::<f32>().ok())
                .filter(|x| x.is_finite())
                .unwrap_or(0.0)
                .clamp(0.0, 100.0),
            sharpen: get_rawr_attr(item, "LocalSharpen")
                .and_then(|v| v.parse::<f32>().ok())
                .filter(|x| x.is_finite())
                .unwrap_or(0.0)
                .clamp(-100.0, 100.0),
            protect_grading: get_rawr_attr(item, "ProtectGrading").is_some_and(|v| v == "true"),
            replacement: get_rawr_attr(item, "ReplaceColor")
                .and_then(|v| serde_json::from_str::<[u8; 8]>(&v).ok())
                .map(
                    |[r, g, b, x, y, z, amount, range]| crate::ColorReplacement {
                        source: [r, g, b],
                        target: [x, y, z],
                        amount: amount.min(100),
                        range: range.min(100),
                    },
                ),
            hue_shift: get_rawr_attr(item, "LocalHueShift")
                .and_then(|v| v.parse::<f32>().ok())
                .filter(|x| x.is_finite())
                .unwrap_or(0.0)
                .clamp(-100.0, 100.0),
            curve_midtone: get_rawr_attr(item, "LocalCurveMidtone")
                .and_then(|v| v.parse::<f32>().ok())
                .filter(|x| x.is_finite())
                .unwrap_or(0.0)
                .clamp(-100.0, 100.0),
        };

        // Reconstruct semantic AI mask source from either RAWr's exact `rawr:AiMaskSource`
        // or standard CRS/XMP `crs:MaskSubType` / `crs:MaskName` hints.
        let ai_source = get_rawr_attr(item, "AiMaskSource")
            .and_then(|s| serde_json::from_str::<crate::AiMaskSource>(&s).ok())
            .or_else(|| {
                if item.contains("rawr:LiveGeometry=") {
                    None
                } else {
                    infer_external_xmp_ai_source(item, &name)
                }
            });

        let (sub_masks, ai_stale) = if let Some(source) = ai_source {
            (
                vec![crate::SubMask::Raster {
                    subject_edges: get_rawr_attr(item, "SubjectEdges")
                        .and_then(|json| serde_json::from_str(&json).ok())
                        .map(|settings| {
                            Box::new(crate::SubjectEdges {
                                settings,
                                matte: None,
                            })
                        }),
                    depth_selection: get_rawr_attr(item, "DepthSelection")
                        .and_then(|json| serde_json::from_str::<crate::DepthSelection>(&json).ok())
                        .map(crate::DepthSelection::bounded),
                    label: name.clone(),
                    width: 1,
                    height: 1,
                    alpha_r8: vec![0],
                    op: crate::MaskCombineOp::Add,
                    source: Some(source),
                }],
                true,
            )
        } else {
            (Vec::new(), false)
        };

        let (sub_masks, sub_mask_inverted) =
            live_geometry(item, &sub_masks).unwrap_or_else(|| (sub_masks, Vec::new()));
        let base_adjustments = auto_group.as_ref().map(|_| adjustments.clone());
        masks.push(crate::LocalMask {
            id: get_rawr_attr(item, "MaskId")
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("mask_xmp_{idx}")),
            name,
            enabled,
            inverted,
            opacity,
            sub_masks,
            sub_mask_inverted,
            raster_feather,
            raster_expand,
            auto_group,
            ai_stale,
            base_adjustments,
            adjustments,
        });
    }
    masks
}

fn live_geometry(
    item: &str,
    semantic: &[crate::SubMask],
) -> Option<(Vec<crate::SubMask>, Vec<bool>)> {
    let json = get_rawr_attr(item, "LiveGeometry")?;
    if json.len() > 4 * 1024 * 1024 {
        return None;
    }
    let (parts, mut inverted): (Vec<Option<serde_json::Value>>, Vec<bool>) =
        serde_json::from_str(&json).ok()?;
    if parts.len() > 4096 {
        return None;
    }
    let mut raster = semantic.first();
    let mut components = Vec::new();
    for part in parts {
        let sub = if let Some(value) = part {
            let kind = value.get("kind")?.as_str()?;
            // Never decode embedded alpha supplied by external XMP metadata.
            if kind == "raster" {
                return None;
            }
            if kind == "raster_slot" {
                let op: crate::MaskCombineOp = value
                    .get("op")
                    .and_then(|v| serde_json::from_value(v.clone()).ok())
                    .unwrap_or(crate::MaskCombineOp::Add);
                let source: Option<crate::AiMaskSource> = value
                    .get("source")
                    .and_then(|v| serde_json::from_value(v.clone()).ok())
                    .flatten();
                let label = value
                    .get("label")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_owned();
                if let Some(mut base) = raster.take().cloned() {
                    if let crate::SubMask::Raster {
                        op: base_op,
                        source: base_source,
                        label: base_label,
                        ..
                    } = &mut base
                    {
                        *base_op = op;
                        if source.is_some() {
                            *base_source = source;
                        }
                        if !label.is_empty() {
                            *base_label = label;
                        }
                    }
                    base
                } else {
                    crate::SubMask::Raster {
                        label,
                        width: 1,
                        height: 1,
                        alpha_r8: vec![0],
                        op,
                        source,
                        depth_selection: None,
                        subject_edges: None,
                    }
                }
            } else {
                serde_json::from_value(value).ok()?
            }
        } else {
            raster.take()?.clone()
        };
        components.push(sub);
    }
    inverted.truncate(components.len());
    Some((components, inverted))
}

/// Maps standard CRS/XMP `crs:MaskName` / `crs:MaskSubCategoryID` portrait/subject hints
/// onto RAWr [`crate::AiMaskSource`] when importing external `.xmp` sidecars and presets.
fn infer_external_xmp_ai_source(item: &str, correction_name: &str) -> Option<crate::AiMaskSource> {
    use crate::PeopleMaskPart;
    let hay = format!("{} {}", correction_name, item).to_ascii_lowercase();
    if hay.contains("face skin") || hay.contains("facial skin") {
        Some(crate::AiMaskSource::People {
            parts: vec![PeopleMaskPart::FaceSkin],
            person_index: None,
        })
    } else if hay.contains("body skin") {
        Some(crate::AiMaskSource::People {
            parts: vec![PeopleMaskPart::BodySkin],
            person_index: None,
        })
    } else if hay.contains("iris") || hay.contains("pupil") {
        Some(crate::AiMaskSource::People {
            parts: vec![PeopleMaskPart::IrisPupil],
            person_index: None,
        })
    } else if hay.contains("sclera") {
        Some(crate::AiMaskSource::People {
            parts: vec![PeopleMaskPart::EyeSclera],
            person_index: None,
        })
    } else if hay.contains("teeth") {
        Some(crate::AiMaskSource::People {
            parts: vec![PeopleMaskPart::Teeth],
            person_index: None,
        })
    } else if hay.contains("eyebrow") {
        Some(crate::AiMaskSource::People {
            parts: vec![PeopleMaskPart::Eyebrows],
            person_index: None,
        })
    } else if hay.contains("lip") {
        Some(crate::AiMaskSource::People {
            parts: vec![PeopleMaskPart::Lips],
            person_index: None,
        })
    } else if hay.contains("facial hair") || hay.contains("beard") {
        Some(crate::AiMaskSource::People {
            parts: vec![PeopleMaskPart::FacialHair],
            person_index: None,
        })
    } else if hay.contains("hair") {
        Some(crate::AiMaskSource::People {
            parts: vec![PeopleMaskPart::Hair],
            person_index: None,
        })
    } else if hay.contains("clothes") || hay.contains("clothing") {
        Some(crate::AiMaskSource::People {
            parts: vec![PeopleMaskPart::Clothes],
            person_index: None,
        })
    } else if hay.contains("under-eye") || hay.contains("under eye") {
        Some(crate::AiMaskSource::UnderEyes { person_index: None })
    } else if hay.contains("select sky") || hay.contains("masktype=\"sky\"") {
        Some(crate::AiMaskSource::Target {
            target_id: "sky".to_owned(),
        })
    } else if hay.contains("select subject") || hay.contains("masktype=\"subject\"") {
        Some(crate::AiMaskSource::Target {
            target_id: "subject".to_owned(),
        })
    } else {
        None
    }
}
