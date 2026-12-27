//! Unified visibility-aware external asset resolution (`Lut3D`, 16-bit `ImageFile`, and
//! 16-bit custom sky photos) shared across strict 16-bit flattened Compose exports and
//! strict multi-layer PSD exports.

use super::adjustments::get_or_load_lut3d;
use crate::GpuError;
use rawr_color::Lut3D;
use rawr_core::{ComposeAdjustment, ComposeDocument, ComposeLayer, ComposeLayerKind};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

pub(super) type ImageLayerMap16 = HashMap<PathBuf, (u32, u32, Vec<u16>)>;

/// Preloaded, visibility-checked external Compose assets validated ONCE before rendering so
/// strict exports never silently drop missing assets or re-read disk mid-render.
pub(super) struct ResolvedComposeAssets {
    pub(super) luts: HashMap<PathBuf, Arc<Lut3D>>,
    pub(super) images16: ImageLayerMap16,
    pub(super) custom_skies16: ImageLayerMap16,
}

pub(super) fn is_effectively_visible(
    layer: &ComposeLayer,
    group_map: &HashMap<&str, &ComposeLayer>,
) -> bool {
    if !layer.visible
        || layer.opacity <= 1e-5
        || (layer.fill_opacity <= 1e-5 && layer.effects.is_empty())
    {
        return false;
    }
    let mut parent_id = layer.parent_group_id.as_deref();
    let mut hops = 0usize;
    while let Some(pid) = parent_id {
        if hops >= 16 {
            break;
        }
        hops += 1;
        let Some(parent) = group_map.get(pid) else {
            break;
        };
        if !parent.visible
            || parent.opacity <= 1e-5
            || (parent.fill_opacity <= 1e-5 && parent.effects.is_empty())
        {
            return false;
        }
        parent_id = parent.parent_group_id.as_deref();
    }
    true
}

pub(super) fn valid_pixel_layer(width: u32, height: u32, len: usize) -> bool {
    width > 0
        && height > 0
        && (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))
            == Some(len)
}

pub(super) fn resolve_compose_assets(
    doc: &ComposeDocument,
    strict: bool,
    include_hidden: bool,
) -> Result<ResolvedComposeAssets, GpuError> {
    let group_map: HashMap<&str, &ComposeLayer> = doc
        .layers
        .iter()
        .filter(|l| matches!(l.kind, ComposeLayerKind::Group { .. }))
        .map(|l| (l.id.as_str(), l))
        .collect();

    let mut luts = HashMap::new();
    let mut images16 = HashMap::new();
    let mut custom_skies16 = HashMap::new();

    for layer in &doc.layers {
        if let ComposeLayerKind::PixelLayer {
            width,
            height,
            rgba8,
        } = &layer.kind
            && strict
            && !valid_pixel_layer(*width, *height, rgba8.len())
        {
            return Err(GpuError::InvalidComposePixels {
                layer: layer.name.clone(),
                width: *width,
                height: *height,
                actual: rgba8.len(),
            });
        }
        let visible = is_effectively_visible(layer, &group_map);
        if !include_hidden && !visible {
            continue;
        }
        match &layer.kind {
            ComposeLayerKind::Adjustment(ComposeAdjustment::ColorLookup3D {
                lut_path: Some(path),
                intensity,
            }) if include_hidden || *intensity > 1e-5 => {
                if !luts.contains_key(path) {
                    match get_or_load_lut3d(path) {
                        Some(lut) => {
                            luts.insert(path.clone(), lut);
                        }
                        None if strict && visible && *intensity > 1e-5 => {
                            return Err(GpuError::ColorTransformLoad {
                                kind: "Compose 3D LUT",
                                path: path.display().to_string(),
                                detail: "file could not be read or parsed as a valid .cube LUT"
                                    .to_owned(),
                            });
                        }
                        None => {}
                    }
                }
            }
            ComposeLayerKind::ImageFile { path } => {
                if !images16.contains_key(path) {
                    match image::open(path) {
                        Ok(img) => {
                            let rgba16 = img.to_rgba16();
                            let (w, h) = rgba16.dimensions();
                            images16.insert(path.clone(), (w, h, rgba16.into_raw()));
                        }
                        Err(err) if strict && visible => {
                            return Err(GpuError::ColorTransformLoad {
                                kind: "Compose image layer",
                                path: path.display().to_string(),
                                detail: err.to_string(),
                            });
                        }
                        Err(_) => {}
                    }
                }
            }
            ComposeLayerKind::SkyReplacement(spec) => {
                if let Some(path) = &spec.custom_sky_path
                    && !custom_skies16.contains_key(path)
                {
                    match image::open(path) {
                        Ok(img) => {
                            let rgba16 = img.to_rgba16();
                            let (w, h) = rgba16.dimensions();
                            custom_skies16.insert(path.clone(), (w, h, rgba16.into_raw()));
                        }
                        Err(err) if strict && visible => {
                            return Err(GpuError::ColorTransformLoad {
                                kind: "Compose custom sky image",
                                path: path.display().to_string(),
                                detail: err.to_string(),
                            });
                        }
                        Err(_) => {}
                    }
                }
            }
            _ => {}
        }
    }

    Ok(ResolvedComposeAssets {
        luts,
        images16,
        custom_skies16,
    })
}
