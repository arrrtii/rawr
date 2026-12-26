//! Clean-room parser for user-supplied DNG Camera Profile (`.dcp`) files.
//!
//! `.dcp` files use a standard TIFF container header (magic `0x4352` "CR" instead of `42`)
//! storing DNG tags such as `ColorMatrix1` (50721), `ColorMatrix2` (50722),
//! `ForwardMatrix1` (50964), `ForwardMatrix2` (50965), `ProfileName` (50936),
//! `UniqueCameraModel` (50708), and `ProfileToneCurve` (50940).
//!
//! `rawr` never bundles proprietary Adobe `.dcp` files, but users can legally load
//! any `.dcp` file from their local disk (e.g., custom X-Rite/Calibrite profiles or
//! locally installed DNG Converter profiles).

use crate::{Mat3, camera_to_rec2020_from_xyz_d50};
use std::path::Path;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum DcpError {
    #[error("I/O error reading DCP: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid DCP header or structure: {0}")]
    Invalid(String),
}

/// Parsed camera color profile extracted from a `.dcp` file.
#[derive(Debug, Clone)]
pub struct DcpProfile {
    pub profile_name: String,
    pub camera_model: String,
    pub color_matrix_1: Option<[[f32; 3]; 3]>,
    pub color_matrix_2: Option<[[f32; 3]; 3]>,
    pub forward_matrix_1: Option<[[f32; 3]; 3]>,
    pub forward_matrix_2: Option<[[f32; 3]; 3]>,
    pub tone_curve: Vec<[f32; 2]>,
}

/// Maximum permitted `.dcp` file size read from disk (64 MiB).
const MAX_DCP_FILE_BYTES: u64 = 64 * 1024 * 1024;

impl DcpProfile {
    pub fn from_file(path: &Path) -> Result<Self, DcpError> {
        use std::io::Read;

        let file = std::fs::File::open(path)?;
        let meta = file.metadata()?;
        if meta.len() > MAX_DCP_FILE_BYTES {
            return Err(DcpError::Invalid(format!(
                "DCP file size ({} bytes) exceeds maximum supported {MAX_DCP_FILE_BYTES} bytes",
                meta.len()
            )));
        }
        let mut bytes = Vec::with_capacity((meta.len() as usize).min(256 * 1024));
        file.take(MAX_DCP_FILE_BYTES + 1).read_to_end(&mut bytes)?;
        if bytes.len() as u64 > MAX_DCP_FILE_BYTES {
            return Err(DcpError::Invalid(format!(
                "DCP file exceeds maximum supported {MAX_DCP_FILE_BYTES} bytes"
            )));
        }
        Self::parse(&bytes)
    }

    pub fn parse(bytes: &[u8]) -> Result<Self, DcpError> {
        if bytes.len() < 10 {
            return Err(DcpError::Invalid("file too short".to_owned()));
        }
        let little_endian = match &bytes[0..2] {
            b"II" => true,
            b"MM" => false,
            _ => {
                return Err(DcpError::Invalid(
                    "missing II/MM TIFF byte-order mark".to_owned(),
                ));
            }
        };
        let magic = read_u16(bytes, 2, little_endian)?;
        if magic != 0x4352 && magic != 42 {
            return Err(DcpError::Invalid(format!(
                "unexpected DCP magic 0x{magic:04x}"
            )));
        }
        let ifd_offset = read_u32(bytes, 4, little_endian)? as usize;
        let entry_count = read_u16(bytes, ifd_offset, little_endian)? as usize;

        let mut profile = Self {
            profile_name: String::new(),
            camera_model: String::new(),
            color_matrix_1: None,
            color_matrix_2: None,
            forward_matrix_1: None,
            forward_matrix_2: None,
            tone_curve: Vec::new(),
        };

        for i in 0..entry_count {
            let Some(base) = i
                .checked_mul(12)
                .and_then(|off| ifd_offset.checked_add(2)?.checked_add(off))
            else {
                break;
            };
            let Some(entry_end) = base.checked_add(12) else {
                break;
            };
            if entry_end > bytes.len() {
                break;
            }
            let tag = read_u16(bytes, base, little_endian)?;
            let typ = read_u16(bytes, base + 2, little_endian)?;
            let count = read_u32(bytes, base + 4, little_endian)? as usize;
            let val_offset = read_u32(bytes, base + 8, little_endian)? as usize;

            match tag {
                50708 => {
                    // UniqueCameraModel (ASCII)
                    if let Some(s) = read_ascii(bytes, base + 8, val_offset, count) {
                        profile.camera_model = s;
                    }
                }
                50936 => {
                    // ProfileName (ASCII)
                    if let Some(s) = read_ascii(bytes, base + 8, val_offset, count) {
                        profile.profile_name = s;
                    }
                }
                50721 => {
                    // ColorMatrix1 (9 SRATIONAL)
                    profile.color_matrix_1 =
                        read_mat3_srational(bytes, val_offset, count, typ, little_endian);
                }
                50722 => {
                    // ColorMatrix2 (9 SRATIONAL)
                    profile.color_matrix_2 =
                        read_mat3_srational(bytes, val_offset, count, typ, little_endian);
                }
                50964 => {
                    // ForwardMatrix1 (9 SRATIONAL)
                    profile.forward_matrix_1 =
                        read_mat3_srational(bytes, val_offset, count, typ, little_endian);
                }
                50965 => {
                    // ForwardMatrix2 (9 SRATIONAL)
                    profile.forward_matrix_2 =
                        read_mat3_srational(bytes, val_offset, count, typ, little_endian);
                }
                50940 => {
                    // ProfileToneCurve (pairs of f32)
                    if typ == 11
                        && count >= 4
                        && count.is_multiple_of(2)
                        && let Some(byte_len) = count.checked_mul(4)
                        && let Some(end) = val_offset.checked_add(byte_len)
                        && end <= bytes.len()
                    {
                        let pair_count = count / 2;
                        let mut pts = Vec::with_capacity(pair_count);
                        for pair in 0..pair_count {
                            let Some(pair_off) =
                                pair.checked_mul(8).and_then(|o| val_offset.checked_add(o))
                            else {
                                break;
                            };
                            let Some(y_off) = pair_off.checked_add(4) else {
                                break;
                            };
                            let x = read_f32(bytes, pair_off, little_endian).unwrap_or(0.0);
                            let y = read_f32(bytes, y_off, little_endian).unwrap_or(0.0);
                            pts.push([x.clamp(0.0, 1.0), y.clamp(0.0, 1.0)]);
                        }
                        profile.tone_curve = pts;
                    }
                }
                _ => {}
            }
        }

        Ok(profile)
    }

    /// Computes the preferred `Camera RGB -> Linear Rec.2020 (D65)` matrix from this DCP.
    /// Prefers D65 (`ColorMatrix2`) when present, falling back to `ColorMatrix1`.
    pub fn camera_to_rec2020(&self) -> Option<Mat3> {
        let cm = self.color_matrix_2.or(self.color_matrix_1)?;
        Some(camera_to_rec2020_from_xyz_d50(cm))
    }
}

fn read_bytes<const N: usize>(b: &[u8], off: usize) -> Result<[u8; N], DcpError> {
    let end = off
        .checked_add(N)
        .ok_or_else(|| DcpError::Invalid("unexpected EOF".to_owned()))?;
    b.get(off..end)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| DcpError::Invalid("unexpected EOF".to_owned()))
}

fn read_u16(b: &[u8], off: usize, le: bool) -> Result<u16, DcpError> {
    let slice = read_bytes::<2>(b, off)?;
    Ok(if le {
        u16::from_le_bytes(slice)
    } else {
        u16::from_be_bytes(slice)
    })
}

fn read_u32(b: &[u8], off: usize, le: bool) -> Result<u32, DcpError> {
    let slice = read_bytes::<4>(b, off)?;
    Ok(if le {
        u32::from_le_bytes(slice)
    } else {
        u32::from_be_bytes(slice)
    })
}

fn read_i32(b: &[u8], off: usize, le: bool) -> Result<i32, DcpError> {
    let slice = read_bytes::<4>(b, off)?;
    Ok(if le {
        i32::from_le_bytes(slice)
    } else {
        i32::from_be_bytes(slice)
    })
}

fn read_f32(b: &[u8], off: usize, le: bool) -> Result<f32, DcpError> {
    Ok(f32::from_bits(read_u32(b, off, le)?))
}

fn read_ascii(b: &[u8], inline_off: usize, val_off: usize, count: usize) -> Option<String> {
    let start = if count <= 4 { inline_off } else { val_off };
    let end = start.checked_add(count)?;
    let slice = b.get(start..end)?;
    let trimmed = slice.split(|&c| c == 0).next().unwrap_or(slice);
    Some(String::from_utf8_lossy(trimmed).trim().to_owned())
}

fn read_mat3_srational(
    b: &[u8],
    val_off: usize,
    count: usize,
    typ: u16,
    le: bool,
) -> Option<[[f32; 3]; 3]> {
    if typ != 10 || count < 9 {
        return None;
    }
    let mut vals = [0.0f32; 9];
    for (i, out) in vals.iter_mut().enumerate() {
        let num_off = i.checked_mul(8).and_then(|o| val_off.checked_add(o))?;
        let den_off = num_off.checked_add(4)?;
        let num = read_i32(b, num_off, le).ok()? as f32;
        let den = read_i32(b, den_off, le).ok()? as f32;
        *out = if den.abs() > 1e-6 { num / den } else { 0.0 };
    }
    Some([
        [vals[0], vals[1], vals[2]],
        [vals[3], vals[4], vals[5]],
        [vals[6], vals[7], vals[8]],
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dcp_parser_handles_extreme_offsets_and_counts_without_overflow() {
        // Craft a minimal little-endian DCP with 3 entries using u32::MAX offsets/counts.
        let mut dcp = Vec::new();
        dcp.extend_from_slice(b"II");
        dcp.extend_from_slice(&0x4352u16.to_le_bytes()); // CR magic
        dcp.extend_from_slice(&8u32.to_le_bytes()); // IFD offset
        dcp.extend_from_slice(&3u16.to_le_bytes()); // 3 entries

        // 1. UniqueCameraModel (50708) with count = u32::MAX, offset = u32::MAX
        dcp.extend_from_slice(&50708u16.to_le_bytes());
        dcp.extend_from_slice(&2u16.to_le_bytes());
        dcp.extend_from_slice(&u32::MAX.to_le_bytes());
        dcp.extend_from_slice(&u32::MAX.to_le_bytes());

        // 2. ColorMatrix1 (50721) with offset = u32::MAX
        dcp.extend_from_slice(&50721u16.to_le_bytes());
        dcp.extend_from_slice(&10u16.to_le_bytes());
        dcp.extend_from_slice(&9u32.to_le_bytes());
        dcp.extend_from_slice(&u32::MAX.to_le_bytes());

        // 3. ProfileToneCurve (50940) with count = u32::MAX - 1 (even), offset = u32::MAX
        dcp.extend_from_slice(&50940u16.to_le_bytes());
        dcp.extend_from_slice(&11u16.to_le_bytes());
        dcp.extend_from_slice(&(u32::MAX - 1).to_le_bytes());
        dcp.extend_from_slice(&u32::MAX.to_le_bytes());

        let parsed = DcpProfile::parse(&dcp).expect("extreme offsets must not panic");
        assert!(parsed.camera_model.is_empty());
        assert!(parsed.color_matrix_1.is_none());
        assert!(parsed.tone_curve.is_empty());
    }

    #[test]
    fn dcp_from_file_rejects_oversized_files() {
        let tmp = std::env::temp_dir().join(format!(
            "rawr_dcp_oversized_test_{}.dcp",
            std::process::id()
        ));
        let f = std::fs::File::create(&tmp).unwrap();
        f.set_len(MAX_DCP_FILE_BYTES + 1).unwrap();
        drop(f);

        let res = DcpProfile::from_file(&tmp);
        let _ = std::fs::remove_file(&tmp);
        assert!(matches!(res, Err(DcpError::Invalid(_))));
    }
}
