//! Container EXIF extraction for JPEG, PNG, and WebP source files.

use super::{MAX_EXIF_EXTRACT_BYTES, detect_valid_tiff};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

/// Extracts raw TIFF/EXIF bytes from a JPEG, PNG, or WebP source file by walking
/// container segments/chunks with a strict 8 MiB payload cap, without decoding or
/// reading the entire image file into memory.
///
/// Returns `None` gracefully for RAW files, unsupported formats, missing files,
/// oversized EXIF blocks, or containers without an EXIF segment/chunk.
pub fn extract_source_exif_bytes(path: &Path) -> Option<Vec<u8>> {
    let file = File::open(path).ok()?;
    let mut reader = BufReader::new(file);
    let mut header = [0u8; 12];
    let n = read_prefix(&mut reader, &mut header).ok()?;
    let hdr = &header[..n];

    if hdr.len() >= 2 && hdr[0] == 0xFF && hdr[1] == 0xD8 {
        extract_jpeg_exif(&mut reader)
    } else if hdr.len() >= 8 && hdr[..8] == [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A] {
        extract_png_exif(&mut reader)
    } else if hdr.len() >= 12 && &hdr[..4] == b"RIFF" && &hdr[8..12] == b"WEBP" {
        extract_webp_exif(&mut reader)
    } else {
        None
    }
}

fn read_prefix<R: Read>(reader: &mut R, buf: &mut [u8]) -> std::io::Result<usize> {
    let mut total = 0usize;
    while total < buf.len() {
        match reader.read(&mut buf[total..])? {
            0 => break,
            k => total += k,
        }
    }
    Ok(total)
}

fn extract_jpeg_exif<R: Read + Seek>(reader: &mut R) -> Option<Vec<u8>> {
    const MAX_SEGMENTS: usize = 1024;
    reader.seek(SeekFrom::Start(2)).ok()?;

    let mut byte = [0u8; 1];
    for _ in 0..MAX_SEGMENTS {
        // Every JPEG segment must begin with a 0xFF marker prefix.
        reader.read_exact(&mut byte).ok()?;
        if byte[0] != 0xFF {
            return None;
        }
        // Skip any consecutive 0xFF fill bytes before the marker byte.
        let marker = loop {
            reader.read_exact(&mut byte).ok()?;
            if byte[0] != 0xFF {
                break byte[0];
            }
        };

        // SOS (0xDA), EOI (0xD9), or stuffed zero byte: stop before compressed image scan.
        if matches!(marker, 0x00 | 0xD9 | 0xDA) {
            return None;
        }
        // Standalone markers without a length field (TEM, RST0..RST7, SOI).
        if matches!(marker, 0x01 | 0xD0..=0xD8) {
            continue;
        }

        let mut len_buf = [0u8; 2];
        reader.read_exact(&mut len_buf).ok()?;
        let seg_len = u16::from_be_bytes(len_buf) as usize;
        if seg_len < 2 {
            return None;
        }
        let payload_len = seg_len - 2;

        if marker == 0xE1 && payload_len > 6 {
            let mut prefix = [0u8; 6];
            reader.read_exact(&mut prefix).ok()?;
            let remaining = payload_len - 6;
            if &prefix == b"Exif\0\0" {
                if remaining > MAX_EXIF_EXTRACT_BYTES {
                    return None;
                }
                let mut exif = vec![0u8; remaining];
                reader.read_exact(&mut exif).ok()?;
                return Some(exif);
            }
            reader.seek(SeekFrom::Current(remaining as i64)).ok()?;
        } else {
            reader.seek(SeekFrom::Current(payload_len as i64)).ok()?;
        }
    }
    None
}

fn extract_png_exif<R: Read + Seek>(reader: &mut R) -> Option<Vec<u8>> {
    const MAX_CHUNKS: usize = 8192;
    reader.seek(SeekFrom::Start(8)).ok()?;

    let mut hdr = [0u8; 8];
    for _ in 0..MAX_CHUNKS {
        reader.read_exact(&mut hdr).ok()?;
        let len = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
        let chunk_type = &hdr[4..8];

        if chunk_type == b"eXIf" {
            let len_usize = len as usize;
            if len_usize == 0 || len_usize > MAX_EXIF_EXTRACT_BYTES {
                return None;
            }
            let mut exif = vec![0u8; len_usize];
            reader.read_exact(&mut exif).ok()?;
            return Some(exif);
        }
        if chunk_type == b"IEND" {
            return None;
        }

        let skip = i64::from(len) + 4; // chunk data + CRC32
        reader.seek(SeekFrom::Current(skip)).ok()?;
    }
    None
}

fn extract_webp_exif<R: Read + Seek>(reader: &mut R) -> Option<Vec<u8>> {
    const MAX_CHUNKS: usize = 1024;
    reader.seek(SeekFrom::Start(12)).ok()?;

    let mut hdr = [0u8; 8];
    for _ in 0..MAX_CHUNKS {
        reader.read_exact(&mut hdr).ok()?;
        let fourcc = &hdr[0..4];
        let size = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);

        if fourcc == b"EXIF" {
            let size_usize = size as usize;
            if size_usize == 0 || size_usize > MAX_EXIF_EXTRACT_BYTES {
                return None;
            }
            let mut exif = vec![0u8; size_usize];
            reader.read_exact(&mut exif).ok()?;
            if exif.len() > 6
                && &exif[..6] == b"Exif\0\0"
                && detect_valid_tiff(&exif[6..]).is_some()
            {
                return Some(exif[6..].to_vec());
            }
            return Some(exif);
        }

        let padded = i64::from(size) + i64::from(size & 1);
        reader.seek(SeekFrom::Current(padded)).ok()?;
    }
    None
}
