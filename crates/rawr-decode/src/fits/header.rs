//! Parse complete 2880-byte blocks before allocating the data array. Only retain
//! known cards, since HISTORY and COMMENT can consume a large part of a header.
use super::{BLOCK, CARD, FitsError, FitsObservation, check, count};
use crate::{QuickExif, normalize_exif_date, parse_exif_datetime_to_unix};
use rawr_core::CfaPattern;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::atomic::AtomicBool;

const KEYS: &[&str] = &[
    "SIMPLE", "BITPIX", "NAXIS", "NAXIS1", "NAXIS2", "NAXIS3", "BSCALE", "BZERO", "BLANK",
    "GROUPS", "PCOUNT", "GCOUNT", "ZIMAGE", "ROWORDER", "BAYERPAT", "XBAYROFF", "YBAYROFF",
    "COLORSPC", "CTYPE3", "INSTRUME", "TELESCOP", "FOCALLEN", "FOCRATIO", "ISOSPEED", "DATE-OBS",
    "EXPTIME", "EXPOSURE",
];

pub(super) struct Header {
    pub width: usize,
    pub height: usize,
    pub planes: usize,
    pub bitpix: i8,
    pub scale: f64,
    pub zero: f64,
    pub blank: Option<f64>,
    pub bottom_up: bool,
    pub bayer: Option<CfaPattern>,
    pub rec2020: bool,
    pub meta: QuickExif,
    pub observation: FitsObservation,
}

impl Header {
    pub fn open(path: &Path, cancel: &AtomicBool) -> Result<(File, Self), FitsError> {
        check(cancel)?;
        let mut file = File::open(path)?;
        let meta = file.metadata()?;
        if !meta.is_file() {
            return Err(FitsError::Layout("expected a regular file"));
        }
        let mut cards = Cards::default();
        let mut sky = Cards::default();
        let mut plain_tan = true;
        let mut observation = FitsObservation::default();
        for n in 1..=1024 * 1024 / BLOCK {
            check(cancel)?;
            let mut block = [0; BLOCK];
            file.read_exact(&mut block)?;
            for (i, card) in block.as_chunks::<CARD>().0.iter().enumerate() {
                if card.iter().any(|b| !(32..=126).contains(b)) {
                    return Err(FitsError::Layout("invalid header character"));
                }
                let line = std::str::from_utf8(card)
                    .map_err(|_| FitsError::Layout("invalid header text"))?;
                let key = line[..8].trim_end();
                if n == 1 && i == 0 && key != "SIMPLE" {
                    return Err(FitsError::Keyword("SIMPLE"));
                }
                if key == "END" {
                    if !line[8..].trim().is_empty() {
                        return Err(FitsError::Keyword("END"));
                    }
                    let mut header = Self::from_cards(&cards)?;
                    observation.mono = header.planes == 1 && header.bayer.is_none();
                    if plain_tan {
                        observation.tan = sky.tan(&header);
                    }
                    header.observation = observation;
                    let pixels = count(header.width, header.height)?;
                    let need = (n * BLOCK) as u64
                        + pixels as u64
                            * header.planes as u64
                            * u64::from(header.bitpix.unsigned_abs() / 8);
                    if meta.len() < need {
                        return Err(FitsError::Truncated);
                    }
                    return Ok((file, header));
                }
                if line[8..].starts_with("= ") {
                    if key == "RAWRKIND" {
                        observation.edited |= value(&line[10..]).as_deref() == Some("EDITED");
                    } else if let Some(&allowed) = FitsObservation::KEYS.iter().find(|&&k| k == key)
                        && value(&line[10..]).is_some_and(|s| !s.is_empty())
                    {
                        observation
                            .cards
                            .insert(allowed, line.trim_end().to_owned());
                    }
                }
                if key.starts_with("PV1_")
                    || key.starts_with("PV2_")
                    || key.starts_with("CPDIS")
                    || key.starts_with("D2IM")
                {
                    plain_tan = false;
                }
                if let Some(&known) = TAN_KEYS.iter().find(|&&k| k == key) {
                    if !line[8..].starts_with("= ") || sky.0.contains_key(known) {
                        plain_tan = false;
                    } else if let Some(v) = value(&line[10..]) {
                        sky.0.insert(known, v);
                    } else {
                        plain_tan = false;
                    }
                }
                if let Some(&known) = KEYS.iter().find(|&&k| k == key) {
                    if !line[8..].starts_with("= ") || cards.0.contains_key(known) {
                        return Err(FitsError::Keyword(known));
                    }
                    cards
                        .0
                        .insert(known, value(&line[10..]).ok_or(FitsError::Keyword(known))?);
                }
            }
        }
        Err(FitsError::HeaderTooLong)
    }

    fn from_cards(cards: &Cards) -> Result<Self, FitsError> {
        if cards.get("SIMPLE") != Some("T") {
            return Err(FitsError::Keyword("SIMPLE"));
        }
        if cards.get("GROUPS").unwrap_or("F") != "F"
            || cards.get("ZIMAGE").unwrap_or("F") != "F"
            || cards.integer("PCOUNT")?.unwrap_or(0) != 0
            || cards.integer("GCOUNT")?.unwrap_or(1) != 1
        {
            return Err(FitsError::Layout(
                "compressed images and random groups are unsupported",
            ));
        }
        let bitpix = match cards.integer("BITPIX")? {
            Some(n @ (8 | 16 | 32 | -32 | -64)) => n as i8,
            _ => return Err(FitsError::Layout("BITPIX must be 8, 16, 32, -32 or -64")),
        };
        let planes = match (cards.integer("NAXIS")?, cards.integer("NAXIS3")?) {
            (Some(2), None) | (Some(3), Some(1)) => 1,
            (Some(3), Some(3))
                if cards
                    .get("CTYPE3")
                    .is_none_or(|v| v.eq_ignore_ascii_case("RGB")) =>
            {
                3
            }
            _ => {
                return Err(FitsError::Layout(
                    "expected a primary mono or three-plane RGB image",
                ));
            }
        };
        let width = cards.dimension("NAXIS1")?;
        let height = cards.dimension("NAXIS2")?;
        count(width, height)?;
        let bayer = cards.bayer()?;
        if bayer.is_some() && (planes != 1 || width < 2 || height < 2) {
            return Err(FitsError::Layout(
                "Bayer needs one plane at least 2 × 2 pixels",
            ));
        }
        // Legacy one-shot color files can have BAYERPAT but no ROWORDER.
        // Treat their first row as the start of the sensor pattern, as in
        // ASTAP's untagged Bayer test image. Scientific images default to
        // the usual FITS lower-left origin.
        let bottom_up = match cards
            .get("ROWORDER")
            .unwrap_or(if bayer.is_some() {
                "TOP-DOWN"
            } else {
                "BOTTOM-UP"
            })
            .to_ascii_uppercase()
            .as_str()
        {
            "BOTTOM-UP" => true,
            "TOP-DOWN" => false,
            _ => return Err(FitsError::Keyword("ROWORDER")),
        };
        let rec2020 = match cards
            .get("COLORSPC")
            .unwrap_or("RGB")
            .to_ascii_uppercase()
            .as_str()
        {
            "REC.2020" | "REC2020" | "BT.2020" => true,
            "RGB" | "SRGB" | "LINEAR" | "LINEAR RGB" | "MONO" | "GRAY" | "GREY" | "BAYER" => false,
            _ => return Err(FitsError::Keyword("COLORSPC")),
        };
        let scale = cards.number("BSCALE")?.unwrap_or(1.);
        if scale == 0. {
            return Err(FitsError::Keyword("BSCALE"));
        }
        let zero = cards.number("BZERO")?.unwrap_or(0.);
        let blank = cards.integer("BLANK")?.map(|v| v as f64);
        if bitpix < 0 && blank.is_some() {
            return Err(FitsError::Keyword("BLANK"));
        }
        Ok(Self {
            width,
            height,
            planes,
            bitpix,
            scale,
            zero,
            blank,
            bottom_up,
            bayer,
            rec2020,
            meta: cards.metadata(),
            observation: FitsObservation::default(),
        })
    }
}

// A slash begins a comment only outside a quoted FITS string. Quotes
// inside a string are represented by two consecutive single quotes.
pub(super) fn value(text: &str) -> Option<String> {
    let s = text.trim_start();
    let Some(quoted) = s.strip_prefix('\'') else {
        return Some(s.split('/').next()?.trim().to_owned());
    };
    let mut chars = quoted.chars().peekable();
    let mut result = String::new();
    while let Some(c) = chars.next() {
        if c != '\'' {
            result.push(c);
        } else if chars.next_if_eq(&'\'').is_some() {
            result.push('\'');
        } else {
            return Some(result.trim().to_owned());
        }
    }
    None
}

const TAN_KEYS: &[&str] = &[
    "CTYPE1", "CTYPE2", "CUNIT1", "CUNIT2", "RADESYS", "CRPIX1", "CRPIX2", "CRVAL1", "CRVAL2",
    "CD1_1", "CD1_2", "CD2_1", "CD2_2", "LONPOLE", "CD1_3", "CD2_3", "EQUINOX",
];

#[derive(Default)]
struct Cards(BTreeMap<&'static str, String>);

impl Cards {
    fn tan(&self, header: &Header) -> Option<[f64; 8]> {
        if self.get("CTYPE1")? != "RA---TAN"
            || self.get("CTYPE2")? != "DEC--TAN"
            || self.get("RADESYS").unwrap_or("ICRS") != "ICRS"
            || self.get("RADESYS").is_none() && self.get("EQUINOX").is_some()
            || ["CUNIT1", "CUNIT2"]
                .iter()
                .any(|k| !self.get(k).unwrap_or("deg").eq_ignore_ascii_case("deg"))
            || self.number("LONPOLE").ok()?.unwrap_or(180.) != 180.
            || self.number("CD1_3").ok()?.unwrap_or(0.) != 0.
            || self.number("CD2_3").ok()?.unwrap_or(0.) != 0.
        {
            return None;
        }
        let get = |key| self.number(key).ok().flatten();
        let mut c = [
            get("CRPIX1")?,
            get("CRPIX2")?,
            get("CRVAL1")?,
            get("CRVAL2")?,
            get("CD1_1")?,
            get("CD1_2")?,
            get("CD2_1")?,
            get("CD2_2")?,
        ];
        let det = c[4] * c[7] - c[5] * c[6];
        if !(0.0..360.).contains(&c[2])
            || !(-90.0..=90.).contains(&c[3])
            || !det.is_finite()
            || det.abs() < 1e-22
        {
            return None;
        }
        if header.bottom_up {
            c[1] = header.height as f64 + 1. - c[1];
            c[5] = -c[5];
            c[7] = -c[7];
        }
        Some(c)
    }

    fn get(&self, key: &str) -> Option<&str> {
        self.0.get(key).map(String::as_str)
    }

    fn integer(&self, key: &'static str) -> Result<Option<i64>, FitsError> {
        self.get(key)
            .map(|s| s.parse().map_err(|_| FitsError::Keyword(key)))
            .transpose()
    }

    fn number(&self, key: &'static str) -> Result<Option<f64>, FitsError> {
        self.get(key)
            .map(|s| {
                s.replace(['d', 'D'], "E")
                    .parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite())
                    .ok_or(FitsError::Keyword(key))
            })
            .transpose()
    }

    fn dimension(&self, key: &'static str) -> Result<usize, FitsError> {
        self.integer(key)?
            .and_then(|n| usize::try_from(n).ok())
            .ok_or(FitsError::Dimensions)
    }

    fn bayer(&self) -> Result<Option<CfaPattern>, FitsError> {
        let Some(pattern) = self.get("BAYERPAT") else {
            return Ok(None);
        };
        let pattern = match pattern.to_ascii_uppercase().as_str() {
            "RGGB" => CfaPattern::RGGB,
            "BGGR" => CfaPattern::BGGR,
            "GBRG" => CfaPattern::GBRG,
            "GRBG" => CfaPattern::GRBG,
            "" | "NONE" | "MONO" => return Ok(None),
            _ => return Err(FitsError::Keyword("BAYERPAT")),
        };
        let x = self.integer("XBAYROFF")?.unwrap_or(0).rem_euclid(2) as usize;
        let y = self.integer("YBAYROFF")?.unwrap_or(0).rem_euclid(2) as usize;
        Ok(Some(CfaPattern::Bayer2x2(std::array::from_fn(|i| {
            pattern.color_at((i % 2) + x, i / 2 + y)
        }))))
    }

    fn metadata(&self) -> QuickExif {
        let date = self.get("DATE-OBS");
        let positive = |k| {
            self.number(k)
                .ok()
                .flatten()
                .map(|n| n as f32)
                .filter(|&n| n.is_finite() && n > 0.)
        };
        QuickExif {
            camera_model: self.get("INSTRUME").map(str::to_owned),
            lens: self.get("TELESCOP").map(str::to_owned),
            iso: self
                .integer("ISOSPEED")
                .ok()
                .flatten()
                .and_then(|n| u32::try_from(n).ok())
                .filter(|&n| n > 0),
            aperture: positive("FOCRATIO"),
            focal_mm: positive("FOCALLEN"),
            shutter: positive("EXPTIME")
                .or_else(|| positive("EXPOSURE"))
                .map(|v| format!("{v} s")),
            capture_date: date.and_then(normalize_exif_date),
            capture_timestamp_unix: date.and_then(parse_exif_datetime_to_unix),
            ..Default::default()
        }
    }
}
