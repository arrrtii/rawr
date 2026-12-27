//! Professional resolution-independent export watermarks (anti-aliased SDF
//! vector text and Lanczos3-scaled RGBA image/logo compositing) in 16-bit sRGB.

mod glyphs;
mod render;
#[cfg(test)]
mod tests;

use crate::ExportError;
use image::{ImageBuffer, Rgba};
use render::{apply_image_watermark, apply_text_watermark};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Watermark rendering mode applied during export.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum WatermarkMode {
    #[default]
    None,
    Text,
    Image,
}

impl WatermarkMode {
    pub const ALL: [Self; 3] = [Self::None, Self::Text, Self::Image];

    pub fn label(self) -> &'static str {
        match self {
            Self::None => "None",
            Self::Text => "Text Watermark",
            Self::Image => "Image / Logo",
        }
    }
}

/// Nine-point anchor placement for export watermarks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum WatermarkPosition {
    TopLeft,
    TopCenter,
    TopRight,
    MiddleLeft,
    Center,
    MiddleRight,
    BottomLeft,
    BottomCenter,
    #[default]
    BottomRight,
}

impl WatermarkPosition {
    pub const ALL: [Self; 9] = [
        Self::TopLeft,
        Self::TopCenter,
        Self::TopRight,
        Self::MiddleLeft,
        Self::Center,
        Self::MiddleRight,
        Self::BottomLeft,
        Self::BottomCenter,
        Self::BottomRight,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::TopLeft => "Top Left",
            Self::TopCenter => "Top Center",
            Self::TopRight => "Top Right",
            Self::MiddleLeft => "Middle Left",
            Self::Center => "Center",
            Self::MiddleRight => "Middle Right",
            Self::BottomLeft => "Bottom Left",
            Self::BottomCenter => "Bottom Center",
            Self::BottomRight => "Bottom Right",
        }
    }

    fn horizontal_align(self) -> HorizontalAlign {
        match self {
            Self::TopLeft | Self::MiddleLeft | Self::BottomLeft => HorizontalAlign::Left,
            Self::TopCenter | Self::Center | Self::BottomCenter => HorizontalAlign::Center,
            Self::TopRight | Self::MiddleRight | Self::BottomRight => HorizontalAlign::Right,
        }
    }

    fn vertical_align(self) -> VerticalAlign {
        match self {
            Self::TopLeft | Self::TopCenter | Self::TopRight => VerticalAlign::Top,
            Self::MiddleLeft | Self::Center | Self::MiddleRight => VerticalAlign::Middle,
            Self::BottomLeft | Self::BottomCenter | Self::BottomRight => VerticalAlign::Bottom,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HorizontalAlign {
    Left,
    Center,
    Right,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VerticalAlign {
    Top,
    Middle,
    Bottom,
}

/// Serializable configuration for export watermarks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WatermarkSettings {
    pub mode: WatermarkMode,
    /// Watermark text rendered in [`WatermarkMode::Text`] (default `"© rawr"`).
    pub text: String,
    /// Path to a PNG/WebP/image logo used in [`WatermarkMode::Image`].
    pub image_path: Option<PathBuf>,
    pub position: WatermarkPosition,
    /// Overall watermark opacity in `0.05..=1.0` (default `0.65`).
    pub opacity: f32,
    /// Size percentage in `1.0..=25.0`:
    /// - Text mode: glyph cap height as a percentage of the image short edge.
    /// - Image mode: logo width as a percentage of the image long edge.
    pub scale_percent: f32,
    /// Inset from image edges as a percentage of the image short edge (`0.0..=15.0`, default `2.5`).
    pub margin_percent: f32,
    /// `true` = crisp white (`#FAFAFA`) text with dark drop shadow;
    /// `false` = charcoal (`#141418`) text with subtle light shadow.
    pub light_text: bool,
    /// Whether to render a soft offset drop shadow behind text strokes (default `true`).
    pub drop_shadow: bool,
}

impl Default for WatermarkSettings {
    fn default() -> Self {
        Self {
            mode: WatermarkMode::None,
            text: "© rawr".to_owned(),
            image_path: None,
            position: WatermarkPosition::BottomRight,
            opacity: 0.65,
            scale_percent: 3.5,
            margin_percent: 2.5,
            light_text: true,
            drop_shadow: true,
        }
    }
}

/// Applies the configured watermark directly onto a 16-bit sRGB RGBA image buffer.
pub fn apply_watermark_rgba16(
    img: &mut ImageBuffer<Rgba<u16>, Vec<u16>>,
    settings: &WatermarkSettings,
) -> Result<(), ExportError> {
    if img.width() == 0 || img.height() == 0 {
        return Ok(());
    }
    match settings.mode {
        WatermarkMode::None => Ok(()),
        WatermarkMode::Text => {
            apply_text_watermark(img, settings);
            Ok(())
        }
        WatermarkMode::Image => apply_image_watermark(img, settings),
    }
}
