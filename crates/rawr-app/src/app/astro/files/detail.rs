//! A 1:1 crop of the same pixels as Save 16-bit TIFF, or a smaller
//! detail magnified after all native processing.
use super::{check, tiff};
use crate::i18n::tr;
use image::{ImageBuffer, ImageEncoder, Rgb, codecs::png::PngEncoder, imageops};
use rawr_merge::LinearFrame;
use std::sync::atomic::AtomicBool;

pub(super) fn encode(
    frame: &LinearFrame,
    [x, y]: [u32; 2],
    native: bool,
    stop: &AtomicBool,
) -> Result<Vec<u8>, String> {
    check(stop)?;
    if x >= frame.width
        || y >= frame.height
        || u64::from(frame.width) * u64::from(frame.height) != frame.rgb.len() as u64
    {
        return Err(tr("The detail center is outside the full-resolution image.").into());
    }
    let edge = if native { 1280 } else { 320 };
    let width = frame.width.min(edge);
    let height = frame.height.min(edge);
    let left = x.saturating_sub(width / 2).min(frame.width - width);
    let top = y.saturating_sub(height / 2).min(frame.height - height);
    let mut tile = ImageBuffer::new(width, height);
    for (dy, row) in tile.rows_mut().enumerate() {
        check(stop)?;
        let offset = (top as usize + dy) * frame.width as usize + left as usize;
        for (dst, &src) in row.zip(&frame.rgb[offset..offset + width as usize]) {
            *dst = Rgb(tiff::rec2020_to_srgb_u16(src).map_err(|e| e.to_string())?);
        }
    }
    let proof = if native {
        tile
    } else {
        imageops::resize(&tile, width * 2, height * 2, imageops::FilterType::Lanczos3)
    };
    check(stop)?;
    let mut bytes = Vec::new();
    let mut encoder = PngEncoder::new(&mut bytes);
    encoder
        .set_icc_profile(tiff::encode_srgb_icc()?)
        .map_err(|e| e.to_string())?;
    let proof = image::DynamicImage::ImageRgb16(proof);
    encoder
        .write_image(
            proof.as_bytes(),
            proof.width(),
            proof.height(),
            image::ExtendedColorType::Rgb16,
        )
        .map_err(|e| e.to_string())?;
    check(stop)?;
    Ok(bytes)
}
