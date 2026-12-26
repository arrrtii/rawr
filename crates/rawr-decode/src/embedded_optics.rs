//! Lightweight, panic-free extractors for manufacturer-embedded RAW lens correction metadata.
//!
//! Extracts:
//! - **DNG**: `OpcodeList2` (`GainMap`) and `OpcodeList3` (`WarpRectilinear`,
//!   `WarpRectilinear2`, `WarpFisheye`, `FixVignetteRadial`) via `rawler`'s `VirtualDngRawTags`.
//! - **Sony `.ARW`**: SubIFD tags `0x7031–0x7037` (16-knot Vignetting, CA, Distortion tables).
//! - **Fujifilm `.RAF`**: `FujiIFD` (`0xf000`) tags `0xf00b`, `0xf00f`, `0xf010` (radial knots).
//! - **Panasonic `.RW2`**: Header IFD tag `0x0119` (`DistortionInfo` polynomial).
//! - **Olympus / OM System `.ORF`**: MakerNote/ImageProcessing distortion & CA tags.

use rawler::decoders::{Decoder, FormatHint, WellKnownIFD};
use rawler::formats::tiff::reader::TiffReader;
use rawler::formats::tiff::{Entry, GenericTiffReader, IFD, Value};
use rawler::rawsource::RawSource;
use rawler::tags::DngTag;
use rawr_core::{
    DngFixVignetteRadial, DngGainMap, DngWarpFisheye, DngWarpRectilinear, DngWarpRectilinearPlane,
    EmbeddedOpticsData, FujiEmbeddedOptics, OlympusEmbeddedOptics, PanasonicEmbeddedOptics,
    SonyEmbeddedOptics,
};
use std::io::{Read, Seek, SeekFrom};

/// Extracts embedded manufacturer optical correction metadata from a RAW container when present.
pub fn extract_embedded_optics(
    decoder: &dyn Decoder,
    raw_source: &RawSource,
    width: u32,
    height: u32,
) -> Option<EmbeddedOpticsData> {
    let out = match decoder.format_hint() {
        FormatHint::DNG => extract_dng_opcodes(decoder, width, height),
        FormatHint::ARW => extract_sony_arw(raw_source),
        FormatHint::RAF => extract_fuji_raf(raw_source),
        FormatHint::RW2 => extract_panasonic_rw2(raw_source),
        FormatHint::ORF => extract_olympus_orf(raw_source),
        _ => None,
    }?;

    (!out.is_empty()).then_some(out)
}

// ============================================================================
// 1. Adobe DNG OpcodeList2 & OpcodeList3
// ============================================================================

fn extract_dng_opcodes(
    decoder: &dyn Decoder,
    width: u32,
    height: u32,
) -> Option<EmbeddedOpticsData> {
    let ifd = decoder
        .ifd(WellKnownIFD::VirtualDngRawTags)
        .ok()
        .flatten()?;
    let list2 = ifd.get_entry(DngTag::OpcodeList2).and_then(entry_as_bytes);
    let list3 = ifd.get_entry(DngTag::OpcodeList3).and_then(entry_as_bytes);
    parse_dng_opcodes(list2, list3, width, height)
}

/// Parses binary Big-Endian DNG `OpcodeList2` (GainMap) and `OpcodeList3` (Warp/Vignette).
pub fn parse_dng_opcodes(
    opcode_list2: Option<&[u8]>,
    opcode_list3: Option<&[u8]>,
    width: u32,
    height: u32,
) -> Option<EmbeddedOpticsData> {
    let mut out = EmbeddedOpticsData {
        label: "DNG OpcodeList".to_owned(),
        ..Default::default()
    };

    let mut gain_maps: Vec<DngGainMap> = Vec::new();
    if let Some(bytes) = opcode_list2 {
        walk_opcode_list(bytes, |id, payload| {
            if id == 9
                && let Some(gm) = parse_dng_gain_map(payload, width, height)
            {
                gain_maps.push(gm);
            }
        });
    }
    if !gain_maps.is_empty() {
        out.dng_gain_map = merge_gain_maps(&gain_maps);
    }

    if let Some(bytes) = opcode_list3 {
        walk_opcode_list(bytes, |id, payload| match id {
            1 => {
                if let Some(w) = parse_dng_warp_rectilinear(payload) {
                    out.dng_warp_rectilinear = Some(w);
                }
            }
            14 => {
                if let Some(w) = parse_dng_warp_rectilinear2(payload) {
                    out.dng_warp_rectilinear = Some(w);
                }
            }
            2 => {
                if let Some(f) = parse_dng_warp_fisheye(payload) {
                    out.dng_warp_fisheye = Some(f);
                }
            }
            3 => {
                if let Some(v) = parse_dng_fix_vignette_radial(payload) {
                    out.dng_vignette_radial = Some(v);
                }
            }
            9 => {
                if let Some(gm) = parse_dng_gain_map(payload, width, height) {
                    gain_maps.push(gm);
                }
            }
            _ => {}
        });
        if out.dng_gain_map.is_none() && !gain_maps.is_empty() {
            out.dng_gain_map = merge_gain_maps(&gain_maps);
        }
    }

    (!out.is_empty()).then_some(out)
}

fn walk_opcode_list(bytes: &[u8], mut f: impl FnMut(u32, &[u8])) {
    let mut cur = BeSlice::new(bytes);
    let Some(count) = cur.read_u32() else { return };
    for _ in 0..count.min(256) {
        let Some(id) = cur.read_u32() else { break };
        let Some(_version) = cur.read_u32() else {
            break;
        };
        let Some(_flags) = cur.read_u32() else { break };
        let Some(len) = cur.read_u32() else { break };
        let Some(payload) = cur.read_bytes(len as usize) else {
            break;
        };
        f(id, payload);
    }
}

fn parse_dng_warp_rectilinear(payload: &[u8]) -> Option<DngWarpRectilinear> {
    let mut c = BeSlice::new(payload);
    let num_planes = c.read_u32()? as usize;
    if num_planes == 0 || num_planes > 4 {
        return None;
    }
    let mut planes = Vec::with_capacity(num_planes);
    for _ in 0..num_planes {
        let kr0 = c.read_f64()?;
        let kr1 = c.read_f64()?;
        let kr2 = c.read_f64()?;
        let kr3 = c.read_f64()?;
        let kt0 = c.read_f64()?;
        let kt1 = c.read_f64()?;
        planes.push(DngWarpRectilinearPlane {
            kr: [kr0, kr1, kr2, kr3, 0.0, 0.0],
            kr_all: None,
            kt: [kt0, kt1],
        });
    }
    let cx = c.read_f64().unwrap_or(0.5);
    let cy = c.read_f64().unwrap_or(0.5);
    Some(DngWarpRectilinear {
        planes,
        center: [cx, cy],
        reciprocal: false,
    })
}

fn parse_dng_warp_rectilinear2(payload: &[u8]) -> Option<DngWarpRectilinear> {
    let mut c = BeSlice::new(payload);
    let num_planes = c.read_u32()? as usize;
    if num_planes == 0 || num_planes > 4 {
        return None;
    }
    let mut planes = Vec::with_capacity(num_planes);
    for _ in 0..num_planes {
        let mut kr_all = [0.0_f64; 15];
        for slot in &mut kr_all {
            *slot = c.read_f64()?;
        }
        let kt0 = c.read_f64()?;
        let kt1 = c.read_f64()?;
        planes.push(DngWarpRectilinearPlane {
            kr: [
                kr_all[0], kr_all[2], kr_all[4], kr_all[6], kr_all[8], kr_all[10],
            ],
            kr_all: Some(kr_all),
            kt: [kt0, kt1],
        });
    }
    let _min_valid_radius = c.read_f64()?;
    let _max_valid_radius = c.read_f64()?;
    let cx = c.read_f64().unwrap_or(0.5);
    let cy = c.read_f64().unwrap_or(0.5);
    let reciprocal = c.read_u32().unwrap_or(0) != 0;
    Some(DngWarpRectilinear {
        planes,
        center: [cx, cy],
        reciprocal,
    })
}

fn parse_dng_warp_fisheye(payload: &[u8]) -> Option<DngWarpFisheye> {
    let mut c = BeSlice::new(payload);
    let num_planes = c.read_u32()? as usize;
    if num_planes == 0 || num_planes > 4 {
        return None;
    }
    let mut planes = Vec::with_capacity(num_planes);
    for _ in 0..num_planes {
        planes.push([c.read_f64()?, c.read_f64()?, c.read_f64()?, c.read_f64()?]);
    }
    let cx = c.read_f64().unwrap_or(0.5);
    let cy = c.read_f64().unwrap_or(0.5);
    Some(DngWarpFisheye {
        planes,
        center: [cx, cy],
    })
}

fn parse_dng_fix_vignette_radial(payload: &[u8]) -> Option<DngFixVignetteRadial> {
    let mut c = BeSlice::new(payload);
    let k = [
        c.read_f64()?,
        c.read_f64()?,
        c.read_f64()?,
        c.read_f64()?,
        c.read_f64()?,
    ];
    let cx = c.read_f64().unwrap_or(0.5);
    let cy = c.read_f64().unwrap_or(0.5);
    Some(DngFixVignetteRadial {
        k,
        center: [cx, cy],
    })
}

fn parse_dng_gain_map(payload: &[u8], width: u32, height: u32) -> Option<DngGainMap> {
    let mut c = BeSlice::new(payload);
    let top = c.read_u32()?;
    let left = c.read_u32()?;
    let bottom = c.read_u32()?;
    let right = c.read_u32()?;
    let _plane = c.read_u32()?;
    let _planes = c.read_u32()?;
    let _row_pitch = c.read_u32()?;
    let _col_pitch = c.read_u32()?;
    let map_points_v = c.read_u32()?;
    let map_points_h = c.read_u32()?;
    let _map_spacing_v = c.read_f64()?;
    let _map_spacing_h = c.read_f64()?;
    let _map_origin_v = c.read_f64()?;
    let _map_origin_h = c.read_f64()?;
    let map_planes = c.read_u32()?;

    if map_points_v == 0
        || map_points_h == 0
        || map_planes == 0
        || map_points_v > 512
        || map_points_h > 512
        || map_planes > 4
    {
        return None;
    }

    let count = (map_points_v as usize) * (map_points_h as usize);
    let mut gains = Vec::with_capacity(count);
    for _ in 0..count {
        let mut sum = 0.0_f32;
        for _ in 0..map_planes {
            let g = c.read_f32()?;
            sum += if g.is_finite() { g } else { 1.0 };
        }
        gains.push((sum / map_planes as f32).clamp(0.25, 4.0));
    }

    let wf = width.max(1) as f32;
    let hf = height.max(1) as f32;
    let region = if right > left && bottom > top {
        [
            (top as f32 / hf).clamp(0.0, 1.0),
            (left as f32 / wf).clamp(0.0, 1.0),
            (bottom as f32 / hf).clamp(0.0, 1.0),
            (right as f32 / wf).clamp(0.0, 1.0),
        ]
    } else {
        [0.0, 0.0, 1.0, 1.0]
    };

    Some(DngGainMap {
        cols: map_points_h,
        rows: map_points_v,
        region,
        gains,
    })
}

fn merge_gain_maps(maps: &[DngGainMap]) -> Option<DngGainMap> {
    let first = maps.first()?;
    if maps.len() == 1 {
        return Some(first.clone());
    }
    let mut acc = vec![0.0_f32; first.gains.len()];
    let mut n = 0.0_f32;
    for gm in maps {
        if gm.cols == first.cols && gm.rows == first.rows && gm.gains.len() == acc.len() {
            for (dst, &src) in acc.iter_mut().zip(&gm.gains) {
                *dst += src;
            }
            n += 1.0;
        }
    }
    if n <= 0.0 {
        return Some(first.clone());
    }
    for v in &mut acc {
        *v /= n;
    }
    Some(DngGainMap {
        cols: first.cols,
        rows: first.rows,
        region: first.region,
        gains: acc,
    })
}

// ============================================================================
// 2. Sony .ARW Embedded SubIFD Correction Tables (0x7031–0x7037)
// ============================================================================

fn extract_sony_arw(raw_source: &RawSource) -> Option<EmbeddedOpticsData> {
    let mut reader = raw_source.reader();
    let tiff = GenericTiffReader::new(&mut reader, 0, 0, Some(8), &[0x014a, 0x8769]).ok()?;

    let mut distortion_knots: Option<Vec<f32>> = None;
    let mut vignette_knots: Option<Vec<f32>> = None;
    let mut ca_red_knots: Option<Vec<f32>> = None;
    let mut ca_blue_knots: Option<Vec<f32>> = None;

    for ifd in collect_all_ifds(tiff.root_ifd()) {
        // Distortion: 0x7036 (flag) & 0x7037 (16 signed knots, sometimes prefixed by count=16)
        if distortion_knots.is_none()
            && let Some(vals) = entry_as_signed_f32s(ifd, 0x7037)
            && let Some(knots) = normalize_sony_16_knots(&vals)
            && knots.iter().any(|v| v.abs() > 0.5)
        {
            distortion_knots = Some(knots);
        }

        // Vignetting: 0x7031 (flag) & 0x7032 (16 signed knots)
        if vignette_knots.is_none()
            && let Some(vals) = entry_as_signed_f32s(ifd, 0x7032)
            && let Some(knots) = normalize_sony_16_knots(&vals)
            && knots.iter().any(|v| v.abs() > 0.5)
        {
            vignette_knots = Some(knots);
        }

        // Lateral CA: 0x7034 (flag) & 0x7035 (32 signed knots = 16 Red + 16 Blue)
        if ca_red_knots.is_none()
            && let Some(vals) = entry_as_signed_f32s(ifd, 0x7035)
        {
            let slice = if vals.len() == 33 && (vals[0] - 32.0).abs() < 0.5 {
                &vals[1..]
            } else {
                vals.as_slice()
            };
            if slice.len() >= 32 {
                let r = slice[0..16].to_vec();
                let b = slice[16..32].to_vec();
                if r.iter().any(|v| v.abs() > 0.5) || b.iter().any(|v| v.abs() > 0.5) {
                    ca_red_knots = Some(r);
                    ca_blue_knots = Some(b);
                }
            }
        }
    }

    if distortion_knots.is_none() && vignette_knots.is_none() && ca_red_knots.is_none() {
        return None;
    }

    Some(EmbeddedOpticsData {
        label: "Sony ARW Embedded".to_owned(),
        sony: Some(SonyEmbeddedOptics {
            distortion_knots,
            vignette_knots,
            ca_red_knots,
            ca_blue_knots,
        }),
        ..Default::default()
    })
}

fn normalize_sony_16_knots(vals: &[f32]) -> Option<Vec<f32>> {
    if vals.len() == 17 && (vals[0] - 16.0).abs() < 0.5 {
        Some(vals[1..17].to_vec())
    } else if vals.len() >= 16 {
        Some(vals[0..16].to_vec())
    } else {
        None
    }
}

// ============================================================================
// 3. Fujifilm .RAF FujiIFD Embedded Knots (0xf00b, 0xf00f, 0xf010)
// ============================================================================

fn extract_fuji_raf(raw_source: &RawSource) -> Option<EmbeddedOpticsData> {
    let header = raw_source.subview(0, 108).ok()?;
    if &header[0..8] != b"FUJIFILM" {
        return None;
    }
    let ioffset = u32::from_be_bytes([header[100], header[101], header[102], header[103]]);
    if ioffset == 0 {
        return None;
    }

    let mut stream = raw_source.reader();
    let root = IFD::new_root_with_correction(&mut stream, 0, ioffset, 0, 6, &[0xf000]).ok()?;

    let mut distortion_knots: Option<Vec<[f32; 2]>> = None;
    let mut ca_knots: Option<Vec<[f32; 3]>> = None;
    let mut vignette_knots: Option<Vec<[f32; 2]>> = None;

    for ifd in collect_all_ifds(&root) {
        if distortion_knots.is_none()
            && let Some(vals) = entry_as_rationals(ifd, 0xf00b)
            && vals.len() >= 5
            && vals.len() % 2 == 1
        {
            let n = (vals.len() - 1) / 2;
            let mut knots = Vec::with_capacity(n);
            for i in 0..n {
                let r = vals[1 + i];
                let d = vals[1 + n + i];
                if r.is_finite() && d.is_finite() && r >= 0.0 {
                    knots.push([r, d]);
                }
            }
            if knots.len() >= 2 && knots.iter().any(|k| k[1].abs() > 1e-4) {
                distortion_knots = Some(knots);
            }
        }

        if ca_knots.is_none()
            && let Some(vals) = entry_as_rationals(ifd, 0xf00f)
            && vals.len() >= 7
            && (vals.len() - 1) % 3 == 0
        {
            let n = (vals.len() - 1) / 3;
            let mut knots = Vec::with_capacity(n);
            for i in 0..n {
                let r = vals[1 + i];
                let cr = vals[1 + n + i];
                let cb = vals[1 + 2 * n + i];
                if r.is_finite() && cr.is_finite() && cb.is_finite() && r >= 0.0 {
                    knots.push([r, cr, cb]);
                }
            }
            if knots.len() >= 2 && knots.iter().any(|k| k[1].abs() > 1e-6 || k[2].abs() > 1e-6) {
                ca_knots = Some(knots);
            }
        }

        if vignette_knots.is_none()
            && let Some(vals) = entry_as_rationals(ifd, 0xf010)
            && vals.len() >= 5
            && vals.len() % 2 == 1
        {
            let n = (vals.len() - 1) / 2;
            let mut knots = Vec::with_capacity(n);
            for i in 0..n {
                let r = vals[1 + i];
                let pct = vals[1 + n + i];
                if r.is_finite() && pct.is_finite() && r >= 0.0 && pct > 10.0 {
                    knots.push([r, pct]);
                }
            }
            if knots.len() >= 2 && knots.iter().any(|k| (k[1] - 100.0).abs() > 0.25) {
                vignette_knots = Some(knots);
            }
        }
    }

    if distortion_knots.is_none() && ca_knots.is_none() && vignette_knots.is_none() {
        return None;
    }

    Some(EmbeddedOpticsData {
        label: "Fujifilm RAF Embedded".to_owned(),
        fuji: Some(FujiEmbeddedOptics {
            distortion_knots,
            ca_knots,
            vignette_knots,
        }),
        ..Default::default()
    })
}

// ============================================================================
// 4. Panasonic .RW2 Embedded DistortionInfo (Tag 0x0119)
// ============================================================================

fn extract_panasonic_rw2(raw_source: &RawSource) -> Option<EmbeddedOpticsData> {
    // Panasonic RW2 uses a TIFF-like header with magic 0x0055 (little-endian `"II\x55\x00"`).
    let mut reader = raw_source.reader();
    let mut hdr = [0u8; 8];
    reader.read_exact(&mut hdr).ok()?;
    let le = match &hdr[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    let read_u16 = |b: &[u8]| {
        if le {
            u16::from_le_bytes([b[0], b[1]])
        } else {
            u16::from_be_bytes([b[0], b[1]])
        }
    };
    let read_u32 = |b: &[u8]| {
        if le {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        } else {
            u32::from_be_bytes([b[0], b[1], b[2], b[3]])
        }
    };

    let magic = read_u16(&hdr[2..4]);
    if magic != 0x0055 && magic != 42 {
        return None;
    }
    let ifd0_offset = read_u32(&hdr[4..8]) as u64;
    reader.seek(SeekFrom::Start(ifd0_offset)).ok()?;

    let mut count_buf = [0u8; 2];
    reader.read_exact(&mut count_buf).ok()?;
    let count = read_u16(&count_buf).min(512);

    for _ in 0..count {
        let mut entry = [0u8; 12];
        reader.read_exact(&mut entry).ok()?;
        let next_entry_off = reader.stream_position().ok()?;
        let tag = read_u16(&entry[0..2]);
        let typ = read_u16(&entry[2..4]);
        let cnt = read_u32(&entry[4..8]) as usize;
        let val_off = read_u32(&entry[8..12]) as u64;

        if tag == 0x0119 && cnt >= 16 {
            let Some(byte_len) = (match typ {
                1 | 7 => Some(cnt),          // BYTE / UNDEFINED (32 bytes = 16 i16 words)
                3 | 8 => cnt.checked_mul(2), // SHORT / SSHORT
                _ => None,
            }) else {
                continue;
            };
            if !(32..=256).contains(&byte_len) {
                continue;
            }
            if reader.seek(SeekFrom::Start(val_off)).is_ok() {
                let mut raw = vec![0u8; byte_len];
                if reader.read_exact(&mut raw).is_ok() {
                    let words: Vec<i16> = raw
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .take(16)
                        .map(|c| {
                            if le {
                                i16::from_le_bytes([c[0], c[1]])
                            } else {
                                i16::from_be_bytes([c[0], c[1]])
                            }
                        })
                        .collect();
                    if let Some(pana) = parse_panasonic_0119_words(&words) {
                        return Some(EmbeddedOpticsData {
                            label: "Panasonic RW2 Embedded".to_owned(),
                            panasonic: Some(pana),
                            ..Default::default()
                        });
                    }
                }
            }
            reader.seek(SeekFrom::Start(next_entry_off)).ok()?;
        }
    }

    None
}

/// Decodes Panasonic RW2 `0x0119` (`DistortionInfo`) 16 signed 16-bit words.
pub fn parse_panasonic_0119_words(words: &[i16]) -> Option<PanasonicEmbeddedOptics> {
    if words.len() < 12 {
        return None;
    }
    // Word 7 low nibble indicates active distortion correction.
    if (words[7] & 0x0f) == 0 {
        return None;
    }
    let scale = 1.0 + words[5] as f32 / 32768.0;
    let a = words[8] as f32 / 32768.0;
    let b = words[4] as f32 / 32768.0;
    let c = words[11] as f32 / 32768.0;
    if (a.abs() + b.abs() + c.abs()) < 1e-5 && (scale - 1.0).abs() < 1e-5 {
        return None;
    }
    Some(PanasonicEmbeddedOptics { scale, a, b, c })
}

// ============================================================================
// 5. Olympus / OM System .ORF Embedded ImageProcessing Distortion
// ============================================================================

fn extract_olympus_orf(raw_source: &RawSource) -> Option<EmbeddedOpticsData> {
    // Attempt generic TIFF / SubIFD inspection for standard Olympus Distortion tag 0x150a / 0x0305.
    let mut reader = raw_source.reader();
    let tiff =
        GenericTiffReader::new(&mut reader, 0, 0, Some(8), &[0x014a, 0x8769, 0x2040]).ok()?;
    for ifd in collect_all_ifds(tiff.root_ifd()) {
        if let Some(vals) = entry_as_rationals(ifd, 0x150a)
            && vals.len() >= 3
            && vals[0..3].iter().all(|v| v.is_finite())
            && vals[0..3].iter().any(|v| v.abs() > 1e-5)
        {
            return Some(EmbeddedOpticsData {
                label: "Olympus ORF Embedded".to_owned(),
                olympus: Some(OlympusEmbeddedOptics {
                    distortion: Some([vals[0], vals[1], vals[2]]),
                    ca_red: None,
                    ca_blue: None,
                }),
                ..Default::default()
            });
        }
    }
    None
}

// ============================================================================
// Helpers
// ============================================================================

fn collect_all_ifds(root: &IFD) -> Vec<&IFD> {
    let mut out = Vec::new();
    let mut stack = vec![root];
    while let Some(ifd) = stack.pop() {
        out.push(ifd);
        for chained in &ifd.chain {
            stack.push(chained);
        }
        for list in ifd.sub.values() {
            for sub in list {
                stack.push(sub);
            }
        }
    }
    out
}

fn entry_as_bytes(entry: &Entry) -> Option<&[u8]> {
    match &entry.value {
        Value::Undefined(b) | Value::Byte(b) => Some(b.as_slice()),
        _ => None,
    }
}

fn entry_as_signed_f32s(ifd: &IFD, tag: u16) -> Option<Vec<f32>> {
    let entry = ifd.entries.get(&tag)?;
    match &entry.value {
        Value::SShort(v) => Some(v.iter().map(|&x| x as f32).collect()),
        Value::Short(v) => Some(v.iter().map(|&x| (x as i16) as f32).collect()),
        Value::SLong(v) => Some(v.iter().map(|&x| x as f32).collect()),
        Value::Long(v) => Some(v.iter().map(|&x| (x as i32) as f32).collect()),
        _ => None,
    }
}

fn entry_as_rationals(ifd: &IFD, tag: u16) -> Option<Vec<f32>> {
    let entry = ifd.entries.get(&tag)?;
    match &entry.value {
        Value::SRational(v) => Some(
            v.iter()
                .map(|r| {
                    if r.d != 0 {
                        r.n as f32 / r.d as f32
                    } else {
                        0.0
                    }
                })
                .collect(),
        ),
        Value::Rational(v) => Some(
            v.iter()
                .map(|r| {
                    if r.d != 0 {
                        r.n as f32 / r.d as f32
                    } else {
                        0.0
                    }
                })
                .collect(),
        ),
        _ => None,
    }
}

struct BeSlice<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BeSlice<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_bytes(&mut self, len: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(len)?;
        if end > self.data.len() {
            return None;
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Some(slice)
    }

    fn read_u32(&mut self) -> Option<u32> {
        let b = self.read_bytes(4)?;
        Some(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f32(&mut self) -> Option<f32> {
        let b = self.read_bytes(4)?;
        Some(f32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f64(&mut self) -> Option<f64> {
        let b = self.read_bytes(8)?;
        Some(f64::from_be_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_dng_warp_rectilinear_and_fix_vignette_radial_opcodes() {
        // Build a synthetic Big-Endian OpcodeList3 with 2 opcodes:
        // 1) Opcode 1 (WarpRectilinear, 1 plane)
        // 2) Opcode 3 (FixVignetteRadial)
        let mut warp_payload = Vec::new();
        warp_payload.extend_from_slice(&1u32.to_be_bytes()); // 1 plane
        for v in [1.0_f64, -0.05, 0.01, 0.0, 0.0, 0.0, 0.5, 0.5] {
            warp_payload.extend_from_slice(&v.to_be_bytes());
        }

        let mut vig_payload = Vec::new();
        for v in [0.42_f64, 0.12, 0.0, 0.0, 0.0, 0.5, 0.5] {
            vig_payload.extend_from_slice(&v.to_be_bytes());
        }

        let mut list3 = Vec::new();
        list3.extend_from_slice(&2u32.to_be_bytes()); // 2 opcodes
        for (id, payload) in [(1u32, &warp_payload), (3u32, &vig_payload)] {
            list3.extend_from_slice(&id.to_be_bytes());
            list3.extend_from_slice(&0x01030000u32.to_be_bytes());
            list3.extend_from_slice(&0u32.to_be_bytes());
            list3.extend_from_slice(&(payload.len() as u32).to_be_bytes());
            list3.extend_from_slice(payload);
        }

        let parsed = parse_dng_opcodes(None, Some(&list3), 4000, 3000).expect("should parse");
        assert!(parsed.has_distortion());
        assert!(parsed.has_vignette());
        let w = parsed.dng_warp_rectilinear.unwrap();
        assert_eq!(w.planes.len(), 1);
        assert!((w.planes[0].kr[1] + 0.05).abs() < 1e-9);
        let v = parsed.dng_vignette_radial.unwrap();
        assert!((v.k[0] - 0.42).abs() < 1e-9);
    }

    #[test]
    fn parses_panasonic_0119_distortion_words() {
        let mut words = [0i16; 16];
        words[4] = 328; // b ≈ +0.01
        words[5] = 655; // scale ≈ 1.02
        words[7] = 1; // enabled
        words[8] = -1638; // a ≈ -0.05
        let parsed = parse_panasonic_0119_words(&words).expect("should parse RW2 words");
        assert!((parsed.scale - 1.02).abs() < 0.002);
        assert!((parsed.a + 0.05).abs() < 0.002);
        assert!((parsed.b - 0.01).abs() < 0.002);

        words[7] = 0; // disabled
        assert!(parse_panasonic_0119_words(&words).is_none());
    }

    #[test]
    fn extract_panasonic_rw2_restores_ifd_cursor_after_disabled_0119_tag() {
        // Build a synthetic RW2 ("II\x55\x00") whose IFD0 has two 0x0119 tags:
        // entry 0 points to disabled DistortionInfo words (word[7] == 0);
        // entry 1 points to active DistortionInfo words.
        // Without restoring the IFD stream position after seeking to entry 0's payload,
        // entry 1 would never be read.
        let mut buf = vec![0u8; 256];
        buf[0..2].copy_from_slice(b"II");
        buf[2..4].copy_from_slice(&0x0055u16.to_le_bytes());
        buf[4..8].copy_from_slice(&8u32.to_le_bytes()); // IFD0 offset = 8
        buf[8..10].copy_from_slice(&2u16.to_le_bytes()); // 2 IFD entries

        let payload0_off = 64u32;
        let payload1_off = 128u32;

        // Entry 0 (offset 10..22): tag 0x0119, type UNDEFINED (7), count 32, offset 64
        buf[10..12].copy_from_slice(&0x0119u16.to_le_bytes());
        buf[12..14].copy_from_slice(&7u16.to_le_bytes());
        buf[14..18].copy_from_slice(&32u32.to_le_bytes());
        buf[18..22].copy_from_slice(&payload0_off.to_le_bytes());

        // Entry 1 (offset 22..34): tag 0x0119, type UNDEFINED (7), count 32, offset 128
        buf[22..24].copy_from_slice(&0x0119u16.to_le_bytes());
        buf[24..26].copy_from_slice(&7u16.to_le_bytes());
        buf[26..30].copy_from_slice(&32u32.to_le_bytes());
        buf[30..34].copy_from_slice(&payload1_off.to_le_bytes());

        // Payload 0 at offset 64: disabled (words[7] == 0)
        // (already zero-initialized)

        // Payload 1 at offset 128: active distortion
        let mut active_words = [0i16; 16];
        active_words[4] = 328; // b ≈ +0.01
        active_words[5] = 655; // scale ≈ 1.02
        active_words[7] = 1; // enabled
        active_words[8] = -1638; // a ≈ -0.05
        for (i, w) in active_words.iter().enumerate() {
            let pos = payload1_off as usize + i * 2;
            buf[pos..pos + 2].copy_from_slice(&w.to_le_bytes());
        }

        let tmp = std::env::temp_dir().join(format!(
            "rawr_rw2_ifd_seek_restore_{}.rw2",
            std::process::id()
        ));
        std::fs::write(&tmp, &buf).unwrap();
        let raw_source = RawSource::new(&tmp).unwrap();
        let parsed = extract_panasonic_rw2(&raw_source);
        let _ = std::fs::remove_file(&tmp);

        let optics = parsed.expect("must restore IFD cursor and parse second 0x0119 entry");
        let pana = optics.panasonic.expect("panasonic optics payload");
        assert!((pana.scale - 1.02).abs() < 0.002);
        assert!((pana.a + 0.05).abs() < 0.002);
        assert!((pana.b - 0.01).abs() < 0.002);
    }
}
