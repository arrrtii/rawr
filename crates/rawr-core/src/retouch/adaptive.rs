use super::AutoRetouchKind;
use crate::masks::{AiMaskSource, LocalAdjustments, LocalMask};
use serde::{Deserialize, Serialize};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

/// User-saved custom Adaptive Preset storing semantic AI mask recipes + local adjustments
/// so they can be reapplied to any future portrait with one click.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UserAdaptiveLayer {
    pub name: String,
    pub source: AiMaskSource,
    #[serde(default)]
    pub inverted: bool,
    #[serde(default = "default_one")]
    pub opacity: f32,
    #[serde(default)]
    pub raster_feather: f32,
    #[serde(default)]
    pub raster_expand: f32,
    pub adjustments: LocalAdjustments,
}

fn default_one() -> f32 {
    1.0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UserAdaptivePreset {
    pub id: String,
    pub name: String,
    pub category: String,
    #[serde(default = "default_adaptive_kind")]
    pub kind: AutoRetouchKind,
    pub layers: Vec<UserAdaptiveLayer>,
}

fn default_adaptive_kind() -> AutoRetouchKind {
    AutoRetouchKind::AdaptivePortraitSuite
}

impl UserAdaptivePreset {
    /// Captures all semantic AI masks currently on the photo into a reusable Adaptive Preset.
    pub fn from_recipe_masks(name: String, category: String, masks: &[LocalMask]) -> Option<Self> {
        let mut layers = Vec::new();
        for mask in masks {
            if !mask.enabled {
                continue;
            }
            let Some(source) = mask.primary_ai_source().cloned() else {
                continue;
            };
            layers.push(UserAdaptiveLayer {
                name: mask.name.clone(),
                source,
                inverted: mask.inverted,
                opacity: mask.opacity,
                raster_feather: mask.raster_feather,
                raster_expand: mask.raster_expand,
                adjustments: mask.adjustments.clone(),
            });
        }
        if layers.is_empty() {
            return None;
        }
        let slug: String = name
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() {
                    c.to_ascii_lowercase()
                } else {
                    '_'
                }
            })
            .collect();
        let kind = if layers.len() > 1 {
            AutoRetouchKind::AdaptivePortraitSuite
        } else {
            AutoRetouchKind::SingleFeature
        };
        Some(Self {
            id: format!("user_adaptive_{slug}"),
            name,
            category: if category.trim().is_empty() {
                "Adaptive: User".to_owned()
            } else {
                category
            },
            kind,
            layers,
        })
    }
}

pub fn user_adaptive_presets_path(config_dir: &Path) -> PathBuf {
    config_dir.join("adaptive_presets.json")
}

pub fn load_user_adaptive_presets(config_dir: &Path) -> Vec<UserAdaptivePreset> {
    let path = user_adaptive_presets_path(config_dir);
    let Ok(bytes) = fs::read(path) else {
        return Vec::new();
    };
    serde_json::from_slice(&bytes).unwrap_or_default()
}

pub fn save_user_adaptive_presets(
    config_dir: &Path,
    presets: &[UserAdaptivePreset],
) -> io::Result<()> {
    fs::create_dir_all(config_dir)?;
    let path = user_adaptive_presets_path(config_dir);
    let json = serde_json::to_string_pretty(presets).map_err(io::Error::other)?;
    crate::catalog_types::atomic_write_bytes(&path, json.as_bytes())
}
