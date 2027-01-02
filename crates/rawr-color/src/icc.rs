//! Pure-Rust ICC Color Management powered by `moxcms`.
//!
//! Provides:
//! - Standard output ICC profiles (`sRGB`, `Display P3`, `Adobe RGB`, `Rec.2020`, `ProPhoto RGB`)
//! - Accurate 8-bit and 16-bit ICC pixel transforms for Export
//! - 33x33x33 GPU display ICC 3D LUT generation from any monitor ICC profile
//! - GPU Soft Proofing (`sRGB -> target -> sRGB`) and Out-of-Gamut warning 3D LUTs

use crate::lut::Lut3D;
use moxcms::{ColorProfile, DataColorSpace, Layout, RenderingIntent, TransformOptions};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum IccError {
    #[error("ICC CMS error: {0}")]
    Cms(String),
}

/// Supported standard export / display color spaces.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum OutputColorSpace {
    #[default]
    Srgb,
    DisplayP3,
    AdobeRgb,
    Rec2020,
    ProPhotoRgb,
}

impl OutputColorSpace {
    pub const ALL: [Self; 5] = [
        Self::Srgb,
        Self::DisplayP3,
        Self::AdobeRgb,
        Self::Rec2020,
        Self::ProPhotoRgb,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Srgb => "sRGB (Web / Standard)",
            Self::DisplayP3 => "Display P3 (Wide Gamut)",
            Self::AdobeRgb => "Adobe RGB (1998)",
            Self::Rec2020 => "Rec.2020",
            Self::ProPhotoRgb => "ProPhoto RGB (Archival)",
        }
    }

    pub fn to_moxcms_profile(self) -> ColorProfile {
        match self {
            Self::Srgb => ColorProfile::new_srgb(),
            Self::DisplayP3 => ColorProfile::new_display_p3(),
            Self::AdobeRgb => ColorProfile::new_adobe_rgb(),
            Self::Rec2020 => ColorProfile::new_bt2020(),
            Self::ProPhotoRgb => ColorProfile::new_pro_photo_rgb(),
        }
    }

    /// Encodes a valid binary ICC v4 profile payload for embedding in JPEG/PNG/TIFF/WebP exports.
    pub fn encode_icc_bytes(self) -> Result<Vec<u8>, IccError> {
        let mut profile = self.to_moxcms_profile();
        if self == Self::Srgb {
            // Strict readers check the ICC PCS illuminant verbatim. moxcms
            // derives a slightly different D50 from a color temperature.
            profile.white_point = moxcms::Xyzd {
                x: 0.9642,
                y: 1.0,
                z: 0.8249,
            };
            // moxcms 0.8 stores the UTF-16 mluc records consecutively. Even
            // lengths keep the following tag and the profile 4-byte aligned.
            profile.description = Some(moxcms::ProfileText::PlainString(
                "sRGB IEC 61966-2.1".into(),
            ));
            profile.copyright = Some(moxcms::ProfileText::PlainString("Public Domain.".into()));
        }
        profile
            .encode()
            .map_err(|e| IccError::Cms(format!("{e:?}")))
    }
}

/// Transforms an RGB `u8` buffer from sRGB to `dst_space` using `moxcms`,
/// borrowing `src_rgb` with zero allocation when `dst_space == OutputColorSpace::Srgb`.
pub fn transform_srgb_u8_to_space_cow(
    src_rgb: &[u8],
    dst_space: OutputColorSpace,
) -> Result<Cow<'_, [u8]>, IccError> {
    if dst_space == OutputColorSpace::Srgb {
        return Ok(Cow::Borrowed(src_rgb));
    }
    transform_srgb_u8_to_space(src_rgb, dst_space).map(Cow::Owned)
}

/// Transforms an RGB `u8` buffer from sRGB to `dst_space` using `moxcms`.
pub fn transform_srgb_u8_to_space(
    src_rgb: &[u8],
    dst_space: OutputColorSpace,
) -> Result<Vec<u8>, IccError> {
    if dst_space == OutputColorSpace::Srgb {
        return Ok(src_rgb.to_vec());
    }
    let src_profile = ColorProfile::new_srgb();
    let dst_profile = dst_space.to_moxcms_profile();
    let opts = TransformOptions {
        rendering_intent: RenderingIntent::Perceptual,
        ..Default::default()
    };
    let transform = src_profile
        .create_transform_8bit(Layout::Rgb, &dst_profile, Layout::Rgb, opts)
        .map_err(|e| IccError::Cms(format!("{e:?}")))?;
    let mut dst = vec![0u8; src_rgb.len()];
    transform
        .transform(src_rgb, &mut dst)
        .map_err(|e| IccError::Cms(format!("{e:?}")))?;
    Ok(dst)
}

/// Transforms an RGB `u16` buffer from sRGB to `dst_space` using `moxcms`,
/// borrowing `src_rgb` with zero allocation when `dst_space == OutputColorSpace::Srgb`.
pub fn transform_srgb_u16_to_space_cow(
    src_rgb: &[u16],
    dst_space: OutputColorSpace,
) -> Result<Cow<'_, [u16]>, IccError> {
    if dst_space == OutputColorSpace::Srgb {
        return Ok(Cow::Borrowed(src_rgb));
    }
    transform_srgb_u16_to_space(src_rgb, dst_space).map(Cow::Owned)
}

/// Transforms an RGB `u16` buffer from sRGB to `dst_space` using `moxcms` (16-bit TIFF export).
pub fn transform_srgb_u16_to_space(
    src_rgb: &[u16],
    dst_space: OutputColorSpace,
) -> Result<Vec<u16>, IccError> {
    if dst_space == OutputColorSpace::Srgb {
        return Ok(src_rgb.to_vec());
    }
    let src_profile = ColorProfile::new_srgb();
    let dst_profile = dst_space.to_moxcms_profile();
    let opts = TransformOptions {
        rendering_intent: RenderingIntent::Perceptual,
        ..Default::default()
    };
    let transform = src_profile
        .create_transform_16bit(Layout::Rgb, &dst_profile, Layout::Rgb, opts)
        .map_err(|e| IccError::Cms(format!("{e:?}")))?;
    let mut dst = vec![0u16; src_rgb.len()];
    transform
        .transform(src_rgb, &mut dst)
        .map_err(|e| IccError::Cms(format!("{e:?}")))?;
    Ok(dst)
}

/// Bakes a `size^3` GPU 3D LUT transforming from sRGB working display space into
/// a custom display ICC profile (loaded from OS ColorSync/WCS/Wayland or a user `.icc` file).
pub fn build_display_lut_from_icc(icc_bytes: &[u8], size: u32) -> Result<Lut3D, IccError> {
    let size = size.clamp(9, 33);
    let src_profile = ColorProfile::new_srgb();
    let dst_profile =
        ColorProfile::new_from_slice(icc_bytes).map_err(|e| IccError::Cms(format!("{e:?}")))?;
    let opts = TransformOptions {
        rendering_intent: RenderingIntent::Perceptual,
        ..Default::default()
    };
    let transform = src_profile
        .create_transform_f32(Layout::Rgb, &dst_profile, Layout::Rgb, opts)
        .map_err(|e| IccError::Cms(format!("{e:?}")))?;

    let count = (size * size * size) as usize;
    let mut src_grid = Vec::with_capacity(count * 3);
    let denom = (size - 1) as f32;
    for b in 0..size {
        for g in 0..size {
            for r in 0..size {
                src_grid.push(r as f32 / denom);
                src_grid.push(g as f32 / denom);
                src_grid.push(b as f32 / denom);
            }
        }
    }

    let mut dst_grid = vec![0.0f32; count * 3];
    transform
        .transform(&src_grid, &mut dst_grid)
        .map_err(|e| IccError::Cms(format!("{e:?}")))?;

    let mut data = Vec::with_capacity(count);
    let (chunks, _) = dst_grid.as_chunks::<3>();
    for &[r, g, b] in chunks {
        data.push([r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0)]);
    }

    Ok(Lut3D {
        title: "Monitor ICC LUT".to_owned(),
        size,
        domain_min: [0.0; 3],
        domain_max: [1.0; 3],
        data,
    })
}

/// Configuration options for real-time GPU Soft Proofing LUT generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SoftProofOptions {
    /// Models realistic matte fine-art paper white & ink black floor on `proof_lut`
    /// while leaving `gamut_lut` computed from the pure ICC round-trip delta.
    pub simulate_paper_ink: bool,
}

/// Pair of GPU 3D LUTs for real-time Soft Proofing & Out-of-Gamut warning.
#[derive(Debug, Clone)]
pub struct SoftProofLut {
    /// Round-trip `sRGB -> target_profile -> sRGB` simulation LUT.
    pub proof_lut: Lut3D,
    /// Out-of-gamut severity `[0.0, 1.0]` stored in RGB channels (`delta > 0.035` -> `> 0.35`).
    pub gamut_lut: Lut3D,
}

/// Builds a [`SoftProofLut`] from any `moxcms::ColorProfile` (RGB, CMYK, or Gray).
///
/// Evaluates a `size^3` grid (`size` clamped to `9..=33`) through `sRGB -> target -> sRGB`
/// (clamping intermediate device channels to `[0.0, 1.0]` to model physical gamut limits),
/// recording both the simulated proof output and the Euclidean RGB gamut clipping delta.
pub fn build_soft_proof_lut(
    target_profile: &ColorProfile,
    size: u32,
) -> Result<SoftProofLut, IccError> {
    build_soft_proof_lut_with_options(target_profile, size, SoftProofOptions::default())
}

/// Builds a [`SoftProofLut`] from any `moxcms::ColorProfile` with configurable [`SoftProofOptions`].
///
/// When `options.simulate_paper_ink` is `true`, `gamut_lut` is still computed from the pure
/// ICC round-trip delta while `proof_lut` models a matte fine-art paper white and ink black floor.
pub fn build_soft_proof_lut_with_options(
    target_profile: &ColorProfile,
    size: u32,
    options: SoftProofOptions,
) -> Result<SoftProofLut, IccError> {
    let size = size.clamp(9, 33);
    let srgb_profile = ColorProfile::new_srgb();
    let (target_layout, target_channels) = match target_profile.color_space {
        DataColorSpace::Cmyk => (Layout::Rgba, 4usize),
        DataColorSpace::Gray => (Layout::Gray, 1usize),
        _ => (Layout::Rgb, 3usize),
    };

    let opts = TransformOptions {
        rendering_intent: RenderingIntent::RelativeColorimetric,
        ..Default::default()
    };

    let fwd = srgb_profile
        .create_transform_f32(Layout::Rgb, target_profile, target_layout, opts)
        .map_err(|e| IccError::Cms(format!("{e:?}")))?;
    let rev = target_profile
        .create_transform_f32(target_layout, &srgb_profile, Layout::Rgb, opts)
        .map_err(|e| IccError::Cms(format!("{e:?}")))?;

    let count = (size * size * size) as usize;
    let mut src_grid = Vec::with_capacity(count * 3);
    let denom = (size - 1) as f32;
    for b in 0..size {
        for g in 0..size {
            for r in 0..size {
                src_grid.push(r as f32 / denom);
                src_grid.push(g as f32 / denom);
                src_grid.push(b as f32 / denom);
            }
        }
    }

    let mut target_grid = vec![0.0f32; count * target_channels];
    fwd.transform(&src_grid, &mut target_grid)
        .map_err(|e| IccError::Cms(format!("{e:?}")))?;

    // Clamp intermediate device coordinates to [0, 1] to model real device/printer gamut bounds.
    for v in &mut target_grid {
        *v = if v.is_finite() {
            v.clamp(0.0, 1.0)
        } else {
            0.0
        };
    }

    let mut roundtrip_grid = vec![0.0f32; count * 3];
    rev.transform(&target_grid, &mut roundtrip_grid)
        .map_err(|e| IccError::Cms(format!("{e:?}")))?;

    let mut proof_data = Vec::with_capacity(count);
    let mut gamut_data = Vec::with_capacity(count);

    const BLACK_FLOOR: [f32; 3] = [0.032, 0.031, 0.030];
    const PAPER_WHITE: [f32; 3] = [0.974, 0.966, 0.948];

    let (src_chunks, _) = src_grid.as_chunks::<3>();
    let (rt_chunks, _) = roundtrip_grid.as_chunks::<3>();
    for (&orig, &rt_raw) in src_chunks.iter().zip(rt_chunks.iter()) {
        let rt = [
            rt_raw[0].clamp(0.0, 1.0),
            rt_raw[1].clamp(0.0, 1.0),
            rt_raw[2].clamp(0.0, 1.0),
        ];

        // Compute gamut clipping delta from the pure ICC round-trip before paper/ink simulation.
        let dr = rt[0] - orig[0];
        let dg = rt[1] - orig[1];
        let db = rt[2] - orig[2];
        let delta = (dr * dr + dg * dg + db * db).sqrt();
        // Scales Euclidean RGB delta so `delta > 0.035` maps to `severity > 0.35`.
        let severity = (delta * 10.0).clamp(0.0, 1.0);
        gamut_data.push([severity, severity, severity]);

        let proof_out = if options.simulate_paper_ink {
            [
                (BLACK_FLOOR[0] + rt[0] * (PAPER_WHITE[0] - BLACK_FLOOR[0])).clamp(0.0, 1.0),
                (BLACK_FLOOR[1] + rt[1] * (PAPER_WHITE[1] - BLACK_FLOOR[1])).clamp(0.0, 1.0),
                (BLACK_FLOOR[2] + rt[2] * (PAPER_WHITE[2] - BLACK_FLOOR[2])).clamp(0.0, 1.0),
            ]
        } else {
            rt
        };
        proof_data.push(proof_out);
    }

    Ok(SoftProofLut {
        proof_lut: Lut3D {
            title: "Soft Proof LUT".to_owned(),
            size,
            domain_min: [0.0; 3],
            domain_max: [1.0; 3],
            data: proof_data,
        },
        gamut_lut: Lut3D {
            title: "Out-of-Gamut LUT".to_owned(),
            size,
            domain_min: [0.0; 3],
            domain_max: [1.0; 3],
            data: gamut_data,
        },
    })
}

/// Builds a [`SoftProofLut`] simulating a standard [`OutputColorSpace`].
pub fn build_soft_proof_for_space(
    space: OutputColorSpace,
    size: u32,
) -> Result<SoftProofLut, IccError> {
    build_soft_proof_for_space_with_options(space, size, SoftProofOptions::default())
}

/// Builds a [`SoftProofLut`] simulating a standard [`OutputColorSpace`] with configurable [`SoftProofOptions`].
pub fn build_soft_proof_for_space_with_options(
    space: OutputColorSpace,
    size: u32,
    options: SoftProofOptions,
) -> Result<SoftProofLut, IccError> {
    let profile = space.to_moxcms_profile();
    let mut proof = build_soft_proof_lut_with_options(&profile, size, options)?;
    proof.proof_lut.title = format!("Soft Proof ({})", space.label());
    Ok(proof)
}

/// Builds a [`SoftProofLut`] from raw binary ICC profile bytes (printer, paper, or display).
pub fn build_soft_proof_from_icc(icc_bytes: &[u8], size: u32) -> Result<SoftProofLut, IccError> {
    build_soft_proof_from_icc_with_options(icc_bytes, size, SoftProofOptions::default())
}

/// Builds a [`SoftProofLut`] from raw binary ICC profile bytes with configurable [`SoftProofOptions`].
pub fn build_soft_proof_from_icc_with_options(
    icc_bytes: &[u8],
    size: u32,
    options: SoftProofOptions,
) -> Result<SoftProofLut, IccError> {
    let profile =
        ColorProfile::new_from_slice(icc_bytes).map_err(|e| IccError::Cms(format!("{e:?}")))?;
    build_soft_proof_lut_with_options(&profile, size, options)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cow_transforms_borrow_srgb_without_cloning() {
        let rgb8 = [128u8, 64, 255, 10, 20, 30];
        let borrowed8 = transform_srgb_u8_to_space_cow(&rgb8, OutputColorSpace::Srgb).unwrap();
        assert!(matches!(borrowed8, Cow::Borrowed(_)));
        assert_eq!(&*borrowed8, &rgb8);

        let owned8 = transform_srgb_u8_to_space_cow(&rgb8, OutputColorSpace::DisplayP3).unwrap();
        assert!(matches!(owned8, Cow::Owned(_)));
        assert_eq!(owned8.len(), rgb8.len());

        let rgb16 = [32768u16, 16384, 65535];
        let borrowed16 = transform_srgb_u16_to_space_cow(&rgb16, OutputColorSpace::Srgb).unwrap();
        assert!(matches!(borrowed16, Cow::Borrowed(_)));
        assert_eq!(&*borrowed16, &rgb16);

        let owned16 = transform_srgb_u16_to_space_cow(&rgb16, OutputColorSpace::DisplayP3).unwrap();
        assert!(matches!(owned16, Cow::Owned(_)));
        assert_eq!(owned16.len(), rgb16.len());
    }
}
