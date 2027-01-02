//! Streaming floating-point mono and RGB FITS writer. The caller owns staging, atomic
//! publication and flush. No filesystem paths are taken from the image metadata.
use super::{BLOCK, CARD, FitsObservation, count};
use std::io::{self, Write};
use std::sync::atomic::{AtomicBool, Ordering};

fn check(cancel: &AtomicBool) -> io::Result<()> {
    if cancel.load(Ordering::Acquire) {
        return Err(io::Error::other("FITS export cancelled"));
    }
    Ok(())
}

/// Write the primary image in three uncompressed, big-endian float planes.
/// Pixels are top-down scene-linear Rec.2020. Negative values and highlights
/// above 1.0 are preserved. Discard the destination on error or cancellation.
pub fn write_fits_linear(
    out: &mut impl Write,
    width: u32,
    height: u32,
    rgb: &[[f32; 3]],
    cancel: &AtomicBool,
) -> io::Result<()> {
    write_fits_image(out, width, height, rgb, &FitsOutput::default(), cancel)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FitsProduct {
    #[default]
    Linear,
    Master,
    Edited,
}

#[derive(Default)]
pub struct FitsOutput {
    pub product: FitsProduct,
    pub observation: FitsObservation,
    pub lights: usize,
    /// Printable processing history. Each entry is one 72-byte HISTORY payload.
    pub history: Vec<String>,
    /// Valid for the output pixel grid only. Values are one-based CRPIX,
    /// CRVAL in degrees, and row-major CD in degrees per pixel.
    pub tan: Option<[f64; 8]>,
}

fn append_wcs(cards: &mut Vec<String>, coeff: [f64; 8], mono: bool) -> io::Result<()> {
    let det = coeff[4] * coeff[7] - coeff[5] * coeff[6];
    if !coeff.iter().all(|v| v.is_finite())
        || !det.is_finite()
        || det.abs() < 1e-22
        || !(0.0..360.0).contains(&coeff[2])
        || !(-90.0..=90.0).contains(&coeff[3])
    {
        return Err(invalid());
    }
    cards.extend(
        [
            "CTYPE1  = 'RA---TAN'",
            "CTYPE2  = 'DEC--TAN'",
            "CUNIT1  = 'deg     '",
            "CUNIT2  = 'deg     '",
            "RADESYS = 'ICRS    '",
        ]
        .map(String::from),
    );
    for (key, value) in [
        "CRPIX1", "CRPIX2", "CRVAL1", "CRVAL2", "CD1_1", "CD1_2", "CD2_1", "CD2_2",
    ]
    .into_iter()
    .zip(coeff)
    {
        cards.push(format!("{key:<8}= {value:>22.15E}"));
    }
    if !mono {
        cards.push(format!("CD3_3   = {:>20}", 1));
    }
    Ok(())
}

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, "Invalid FITS metadata")
}

pub fn write_fits_image(
    out: &mut impl Write,
    width: u32,
    height: u32,
    rgb: &[[f32; 3]],
    info: &FitsOutput,
    cancel: &AtomicBool,
) -> io::Result<()> {
    check(cancel)?;
    if count(width as usize, height as usize).ok() != Some(rgb.len()) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid FITS image dimensions or buffer length",
        ));
    }
    if info.history.len() > 256
        || info.product == FitsProduct::Master && info.observation.is_edited()
    {
        return Err(invalid());
    }
    // An edited product can add color to a monochrome observation. Never
    // discard two channels to force that result into the source layout.
    let mut mono = info.observation.is_mono();
    if mono && info.product == FitsProduct::Edited {
        for chunk in rgb.chunks(32_768) {
            check(cancel)?;
            if chunk.iter().any(|p| p[0] != p[1] || p[0] != p[2]) {
                mono = false;
                break;
            }
        }
    }
    let planes = if mono { 1 } else { 3 };
    let kind = match info.product {
        FitsProduct::Linear => "LINEAR",
        FitsProduct::Master => "MASTER",
        FitsProduct::Edited => "EDITED",
    };
    let mut cards = vec![
        format!("SIMPLE  = {:>20}", "T"),
        format!("BITPIX  = {:>20}", -32),
        format!("NAXIS   = {:>20}", if mono { 2 } else { 3 }),
        format!("NAXIS1  = {width:>20}"),
        format!("NAXIS2  = {height:>20}"),
    ];
    if mono {
        cards.push("COLORSPC= 'MONO    '".to_owned());
    } else {
        cards.extend([
            format!("NAXIS3  = {:>20}", 3),
            "CTYPE3  = 'RGB     '".to_owned(),
            "COLORSPC= 'Rec.2020'".to_owned(),
        ]);
    }
    cards.push("ROWORDER= 'TOP-DOWN'".into());
    cards.push(format!("RAWRKIND= '{kind:<8}'"));
    if info.lights > 0 {
        cards.push(format!("NCOMBINE= {:>20}", info.lights));
    }
    cards.extend(info.observation.cards.values().cloned());
    if let Some(tan) = info.tan {
        append_wcs(&mut cards, tan, mono)?
    }
    cards.extend(info.history.iter().map(|line| format!("HISTORY {line}")));
    cards.push("END".into());
    let mut block = vec![b' '; (cards.len() * CARD).div_ceil(BLOCK) * BLOCK];
    for (card, text) in block.as_chunks_mut::<CARD>().0.iter_mut().zip(cards) {
        if text.len() > CARD || !text.bytes().all(|c| (32..=126).contains(&c)) {
            return Err(invalid());
        }
        card[..text.len()].copy_from_slice(text.as_bytes());
    }
    out.write_all(&block)?;
    let mut bytes = vec![0; 128 * 1024];
    for c in 0..planes {
        for chunk in rgb.chunks(bytes.len() / 4) {
            check(cancel)?;
            let target = &mut bytes[..chunk.len() * 4];
            for (p, dst) in chunk.iter().zip(target.as_chunks_mut::<4>().0) {
                if !p[c].is_finite() || mono && (p[0] != p[1] || p[0] != p[2]) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "non-finite pixel or non-mono sample in a mono FITS product",
                    ));
                }
                dst.copy_from_slice(&p[c].to_be_bytes());
            }
            out.write_all(target)?;
        }
    }
    let pad = (BLOCK - rgb.len() * planes * 4 % BLOCK) % BLOCK;
    out.write_all(&[0; BLOCK][..pad])?;
    check(cancel)
}
