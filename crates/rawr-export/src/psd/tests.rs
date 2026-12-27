use super::encode::truncate_utf8_max_bytes;
use super::layers::{decode_single_channel_plane, parse_layer_extra_data};
use super::packbits::decode_packbits_row;
use super::*;
use crate::ExportError;
use rawr_color::OutputColorSpace;
use std::fs;
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

#[test]
fn psd16_header_8bim_icc_xmp_and_planar_payload_are_exact() {
    let (w, h) = (5u32, 3u32);
    let mut rgb16 = Vec::with_capacity((w * h * 3) as usize);
    for i in 0..(w * h) {
        rgb16.push((i * 1000 + 1) as u16); // R
        rgb16.push((i * 1000 + 2) as u16); // G
        rgb16.push((i * 1000 + 3) as u16); // B
    }

    let icc = OutputColorSpace::ProPhotoRgb.encode_icc_bytes().unwrap();
    // Deliberately use an odd-length XMP payload to test word-alignment padding!
    let xmp = b"<?xpacket begin=\"\"?>abc".to_vec();
    assert_eq!(xmp.len() % 2, 1);

    let psd = encode_psd_rgb16(w, h, &rgb16, Some(&icc), Some(&xmp))
        .expect("PSD16 encoding should succeed");

    // Verify 26-byte header.
    assert_eq!(&psd[0..4], b"8BPS");
    assert_eq!(u16::from_be_bytes(psd[4..6].try_into().unwrap()), 1);
    assert_eq!(&psd[6..12], &[0u8; 6]);
    assert_eq!(u16::from_be_bytes(psd[12..14].try_into().unwrap()), 3);
    assert_eq!(u32::from_be_bytes(psd[14..18].try_into().unwrap()), h);
    assert_eq!(u32::from_be_bytes(psd[18..22].try_into().unwrap()), w);
    assert_eq!(u16::from_be_bytes(psd[22..24].try_into().unwrap()), 16);
    assert_eq!(u16::from_be_bytes(psd[24..26].try_into().unwrap()), 3);

    // Color Mode Data length = 0.
    assert_eq!(u32::from_be_bytes(psd[26..30].try_into().unwrap()), 0);

    // Image Resources Section.
    let res_len = u32::from_be_bytes(psd[30..34].try_into().unwrap()) as usize;
    let res_start = 34usize;
    let res_end = res_start + res_len;
    let mut cursor = res_start;
    let mut parsed_icc = None;
    let mut parsed_xmp = None;

    while cursor < res_end {
        assert_eq!(&psd[cursor..cursor + 4], b"8BIM");
        let id = u16::from_be_bytes(psd[cursor + 4..cursor + 6].try_into().unwrap());
        assert_eq!(&psd[cursor + 6..cursor + 8], &[0, 0]);
        let data_len =
            u32::from_be_bytes(psd[cursor + 8..cursor + 12].try_into().unwrap()) as usize;
        let data = &psd[cursor + 12..cursor + 12 + data_len];
        match id {
            PSD_RESOURCE_ICC_PROFILE => parsed_icc = Some(data.to_vec()),
            PSD_RESOURCE_XMP_METADATA => parsed_xmp = Some(data.to_vec()),
            other => panic!("unexpected resource id 0x{other:04X}"),
        }
        let padded_len = data_len + (data_len % 2);
        cursor += 12 + padded_len;
    }
    assert_eq!(cursor, res_end);
    assert_eq!(parsed_icc.as_deref(), Some(icc.as_slice()));
    assert_eq!(parsed_xmp.as_deref(), Some(xmp.as_slice()));

    // Layer and Mask Information Section length = 0.
    assert_eq!(
        u32::from_be_bytes(psd[res_end..res_end + 4].try_into().unwrap()),
        0
    );

    // Image Data Section: compression = 0 (Raw), then planar R, G, B in u16 BE.
    let img_start = res_end + 4;
    assert_eq!(
        u16::from_be_bytes(psd[img_start..img_start + 2].try_into().unwrap()),
        0
    );
    let payload = &psd[img_start + 2..];
    let pixel_count = (w * h) as usize;
    assert_eq!(payload.len(), pixel_count * 3 * 2);

    for ch in 0..3usize {
        for i in 0..pixel_count {
            let off = (ch * pixel_count + i) * 2;
            let sample = u16::from_be_bytes([payload[off], payload[off + 1]]);
            assert_eq!(sample, rgb16[i * 3 + ch]);
        }
    }
}

#[test]
fn psd16_rejects_invalid_buffer_and_oversized_dimensions() {
    assert!(matches!(
        encode_psd_rgb16(4, 4, &[0u16; 10], None, None),
        Err(ExportError::InvalidBuffer { .. })
    ));
    assert!(matches!(
        encode_psd_rgb16(0, 4, &[], None, None),
        Err(ExportError::InvalidBuffer { .. })
    ));
}

#[test]
fn encode_psd_multilayer_writes_valid_8bps_layers_masks_and_merged_preview() {
    // Odd pixel count (5x3 = 15) + 1 masked layer forces Layer Info payload to be odd
    // before even-byte rounding, exercising the PSD spec's 2-byte Layer Info padding.
    let (w, h) = (5u32, 3u32);
    let pixel_count = (w * h) as usize;

    let make_rgba = |seed: u8| -> Vec<u8> {
        let mut buf = Vec::with_capacity(pixel_count * 4);
        for i in 0..pixel_count {
            let idx = i as u8;
            buf.push(seed.wrapping_add(idx.wrapping_mul(3)));
            buf.push(seed.wrapping_add(idx.wrapping_mul(5)).wrapping_add(1));
            buf.push(seed.wrapping_add(idx.wrapping_mul(7)).wrapping_add(2));
            buf.push(200u8.wrapping_add(idx));
        }
        buf
    };

    let mask_bytes: Vec<u8> = (0..pixel_count)
        .map(|i| (i as u8).wrapping_mul(17).wrapping_add(9))
        .collect();

    // Non-ASCII + >255-byte name to verify both Pascal truncation/4-byte padding and
    // lossless UTF-16BE `luni` round-trip.
    let long_unicode_name = format!("Éclairage ☀️ — {}", "日本語レイヤー_".repeat(14));
    assert!(long_unicode_name.len() > 255);

    let layers = vec![
        PsdLayerInput {
            name: "Base".to_owned(),
            visible: true,
            opacity: 255,
            fill_opacity: 255,
            clipping: false,
            blend_mode_key: *b"norm",
            rgba8: make_rgba(10),
            mask_r8: None,
            mask_inverted: false,
        },
        PsdLayerInput {
            name: "Shadow Multiply".to_owned(),
            visible: false,
            opacity: 180,
            fill_opacity: 255,
            clipping: false,
            blend_mode_key: *b"mul ",
            rgba8: make_rgba(70),
            mask_r8: Some(mask_bytes.clone()),
            mask_inverted: true,
        },
        PsdLayerInput {
            name: long_unicode_name.clone(),
            visible: true,
            opacity: 215,
            fill_opacity: 255,
            clipping: false,
            blend_mode_key: *b"scrn",
            rgba8: make_rgba(140),
            mask_r8: None,
            mask_inverted: false,
        },
    ];

    let mut merged_rgb8 = Vec::with_capacity(pixel_count * 3);
    for i in 0..pixel_count {
        let idx = i as u8;
        merged_rgb8.push(idx.wrapping_mul(11).wrapping_add(1));
        merged_rgb8.push(idx.wrapping_mul(13).wrapping_add(2));
        merged_rgb8.push(idx.wrapping_mul(19).wrapping_add(3));
    }

    let icc = OutputColorSpace::Srgb.encode_icc_bytes().unwrap();
    let psd = encode_psd_multilayer_rgba8(w, h, &layers, &merged_rgb8, Some(&icc), None)
        .expect("multi-layer PSD encoding should succeed");

    let read_u16 = |data: &[u8], off: &mut usize| -> u16 {
        let v = u16::from_be_bytes(data[*off..*off + 2].try_into().unwrap());
        *off += 2;
        v
    };
    let read_i16 = |data: &[u8], off: &mut usize| -> i16 {
        let v = i16::from_be_bytes(data[*off..*off + 2].try_into().unwrap());
        *off += 2;
        v
    };
    let read_u32 = |data: &[u8], off: &mut usize| -> u32 {
        let v = u32::from_be_bytes(data[*off..*off + 4].try_into().unwrap());
        *off += 4;
        v
    };
    let read_i32 = |data: &[u8], off: &mut usize| -> i32 {
        let v = i32::from_be_bytes(data[*off..*off + 4].try_into().unwrap());
        *off += 4;
        v
    };

    // 1. Verify 26-byte File Header.
    let mut cursor = 0usize;
    assert_eq!(&psd[cursor..cursor + 4], b"8BPS");
    cursor += 4;
    assert_eq!(read_u16(&psd, &mut cursor), 1); // Version 1
    assert_eq!(&psd[cursor..cursor + 6], &[0u8; 6]); // Reserved
    cursor += 6;
    assert_eq!(read_u16(&psd, &mut cursor), 3); // Channels: RGB
    assert_eq!(read_u32(&psd, &mut cursor), h); // Height
    assert_eq!(read_u32(&psd, &mut cursor), w); // Width
    assert_eq!(read_u16(&psd, &mut cursor), 8); // Depth: 8-bit
    assert_eq!(read_u16(&psd, &mut cursor), 3); // Color mode: RGB
    assert_eq!(cursor, 26);

    // 2. Color Mode Data Section (length = 0).
    assert_eq!(read_u32(&psd, &mut cursor), 0);

    // 3. Image Resources Section (verify ICC profile 0x040F).
    let res_len = read_u32(&psd, &mut cursor) as usize;
    let res_end = cursor + res_len;
    let mut parsed_icc = None;
    while cursor < res_end {
        assert_eq!(&psd[cursor..cursor + 4], b"8BIM");
        cursor += 4;
        let id = read_u16(&psd, &mut cursor);
        assert_eq!(&psd[cursor..cursor + 2], &[0u8, 0u8]);
        cursor += 2;
        let data_len = read_u32(&psd, &mut cursor) as usize;
        let data = &psd[cursor..cursor + data_len];
        if id == PSD_RESOURCE_ICC_PROFILE {
            parsed_icc = Some(data.to_vec());
        } else {
            panic!("unexpected resource id 0x{id:04X}");
        }
        cursor += data_len + (data_len % 2);
    }
    assert_eq!(cursor, res_end);
    assert_eq!(parsed_icc.as_deref(), Some(icc.as_slice()));

    // 4. Layer and Mask Information Section.
    let lam_len = read_u32(&psd, &mut cursor) as usize;
    let lam_end = cursor + lam_len;

    let layer_info_len = read_u32(&psd, &mut cursor) as usize;
    assert_eq!(layer_info_len % 2, 0, "Layer Info length must be even");
    let layer_info_end = cursor + layer_info_len;

    let layer_count = read_i16(&psd, &mut cursor);
    assert_eq!(layer_count, 3);

    let mut parsed_layer_channels: Vec<Vec<(i16, usize)>> = Vec::with_capacity(3);
    for (idx, expected) in layers.iter().enumerate() {
        // Rect: top=0, left=0, bottom=h, right=w.
        assert_eq!(read_i32(&psd, &mut cursor), 0);
        assert_eq!(read_i32(&psd, &mut cursor), 0);
        assert_eq!(read_i32(&psd, &mut cursor), h as i32);
        assert_eq!(read_i32(&psd, &mut cursor), w as i32);

        let ch_count = read_u16(&psd, &mut cursor) as usize;
        let expected_ch_ids: Vec<i16> = if expected.mask_r8.is_some() {
            vec![-1, 0, 1, 2, -2]
        } else {
            vec![-1, 0, 1, 2]
        };
        assert_eq!(ch_count, expected_ch_ids.len());

        let mut ch_meta = Vec::with_capacity(ch_count);
        for expected_id in expected_ch_ids {
            let ch_id = read_i16(&psd, &mut cursor);
            let ch_len = read_u32(&psd, &mut cursor) as usize;
            assert_eq!(ch_id, expected_id);
            assert_eq!(ch_len, 2 + pixel_count);
            ch_meta.push((ch_id, ch_len));
        }
        parsed_layer_channels.push(ch_meta);

        // Blend mode signature + key.
        assert_eq!(&psd[cursor..cursor + 4], b"8BIM");
        cursor += 4;
        assert_eq!(&psd[cursor..cursor + 4], &expected.blend_mode_key);
        cursor += 4;

        // Opacity, clipping, flags, filler.
        let opacity = psd[cursor];
        let clipping = psd[cursor + 1];
        let flags = psd[cursor + 2];
        let filler = psd[cursor + 3];
        cursor += 4;
        assert_eq!(opacity, expected.opacity);
        assert_eq!(clipping, 0);
        let expected_flags = if expected.visible { 0x00 } else { 0x02 };
        assert_eq!(flags, expected_flags);
        assert_eq!(filler, 0);

        // Extra data field.
        let extra_len = read_u32(&psd, &mut cursor) as usize;
        let extra_end = cursor + extra_len;

        // Layer mask data.
        let mask_record_len = read_u32(&psd, &mut cursor);
        if expected.mask_r8.is_some() {
            assert_eq!(
                mask_record_len, 20,
                "layer {idx} mask record must be 20 bytes"
            );
            assert_eq!(read_i32(&psd, &mut cursor), 0);
            assert_eq!(read_i32(&psd, &mut cursor), 0);
            assert_eq!(read_i32(&psd, &mut cursor), h as i32);
            assert_eq!(read_i32(&psd, &mut cursor), w as i32);
            let default_color = psd[cursor];
            let mask_flags = psd[cursor + 1];
            cursor += 2;
            assert!(default_color == 0 || default_color == 255);
            assert_eq!(mask_flags, if expected.mask_inverted { 0x04 } else { 0x00 });
            assert_eq!(read_u16(&psd, &mut cursor), 0);
        } else {
            assert_eq!(mask_record_len, 0);
        }

        // Layer blending ranges data = 0.
        assert_eq!(read_u32(&psd, &mut cursor), 0);

        // Pascal layer name (padded to multiple of 4 bytes including length byte).
        let pascal_start = cursor;
        let pascal_len = psd[cursor] as usize;
        cursor += 1;
        let pascal_bytes = &psd[cursor..cursor + pascal_len];
        let expected_pascal = truncate_utf8_max_bytes(&expected.name, 255);
        assert_eq!(pascal_bytes, expected_pascal);
        cursor += pascal_len;
        let pascal_pad = (4 - ((1 + pascal_len) % 4)) % 4;
        assert_eq!(
            &psd[cursor..cursor + pascal_pad],
            vec![0u8; pascal_pad].as_slice()
        );
        cursor += pascal_pad;
        assert_eq!((cursor - pascal_start) % 4, 0);

        // `8BIM` + `luni` Unicode layer name block.
        assert_eq!(&psd[cursor..cursor + 4], b"8BIM");
        cursor += 4;
        assert_eq!(&psd[cursor..cursor + 4], b"luni");
        cursor += 4;
        let luni_len = read_u32(&psd, &mut cursor) as usize;
        assert_eq!(luni_len % 2, 0);
        let luni_end = cursor + luni_len;
        let utf16_chars = read_u32(&psd, &mut cursor) as usize;
        let mut utf16 = Vec::with_capacity(utf16_chars);
        for _ in 0..utf16_chars {
            utf16.push(read_u16(&psd, &mut cursor));
        }
        let decoded_name = String::from_utf16(&utf16).expect("valid UTF-16BE `luni` name");
        assert_eq!(decoded_name, expected.name);
        assert_eq!(cursor, luni_end);
        assert_eq!(cursor, extra_end);
    }

    // Verify Channel Image Data for every layer and every channel in exact order.
    for (layer, channels) in layers.iter().zip(parsed_layer_channels.iter()) {
        for &(ch_id, ch_len) in channels {
            assert_eq!(ch_len, 2 + pixel_count);
            assert_eq!(read_u16(&psd, &mut cursor), 0); // Raw compression
            let plane = &psd[cursor..cursor + pixel_count];
            cursor += pixel_count;

            let expected_plane: Vec<u8> = match ch_id {
                -1 => layer
                    .rgba8
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|p| p[3])
                    .collect(),
                0 => layer
                    .rgba8
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|p| p[0])
                    .collect(),
                1 => layer
                    .rgba8
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|p| p[1])
                    .collect(),
                2 => layer
                    .rgba8
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|p| p[2])
                    .collect(),
                -2 => layer.mask_r8.clone().unwrap(),
                other => panic!("unexpected channel id {other}"),
            };
            assert_eq!(plane, expected_plane.as_slice());
        }
    }

    // Verify optional 1-byte even-alignment padding at end of Layer Info section.
    let layer_info_pad = layer_info_end - cursor;
    assert_eq!(
        layer_info_pad, 1,
        "odd pixel count with 1 masked layer should require 1 byte of Layer Info padding"
    );
    assert_eq!(psd[cursor], 0);
    cursor = layer_info_end;

    // Global Layer Mask Info = 0.
    assert_eq!(read_u32(&psd, &mut cursor), 0);
    assert_eq!(cursor, lam_end);

    // 5. Merged Image Data Section: compression = 0, then planar R, G, B (8-bit).
    assert_eq!(read_u16(&psd, &mut cursor), 0);
    let merged_payload = &psd[cursor..];
    assert_eq!(merged_payload.len(), pixel_count * 3);
    for ch in 0..3usize {
        for i in 0..pixel_count {
            assert_eq!(
                merged_payload[ch * pixel_count + i],
                merged_rgb8[i * 3 + ch]
            );
        }
    }
}

#[test]
fn encode_psd_multilayer_rejects_empty_layers_and_mismatched_buffers() {
    let valid_layer = PsdLayerInput {
        name: "Layer 1".to_owned(),
        visible: true,
        opacity: 255,
        fill_opacity: 255,
        clipping: false,
        blend_mode_key: *b"norm",
        rgba8: vec![0u8; 4 * 4 * 4],
        mask_r8: None,
        mask_inverted: false,
    };
    let valid_merged = vec![0u8; 4 * 4 * 3];

    // Empty layer list.
    assert!(matches!(
        encode_psd_multilayer_rgba8(4, 4, &[], &valid_merged, None, None),
        Err(ExportError::Container(_))
    ));

    // Zero width / height.
    assert!(matches!(
        encode_psd_multilayer_rgba8(0, 4, std::slice::from_ref(&valid_layer), &[], None, None),
        Err(ExportError::InvalidBuffer { .. })
    ));
    assert!(matches!(
        encode_psd_multilayer_rgba8(4, 0, std::slice::from_ref(&valid_layer), &[], None, None),
        Err(ExportError::InvalidBuffer { .. })
    ));

    // Oversized dimensions (> 30,000px PSD v1 limit).
    assert!(matches!(
        encode_psd_multilayer_rgba8(
            30_001,
            1,
            std::slice::from_ref(&valid_layer),
            &valid_merged,
            None,
            None,
        ),
        Err(ExportError::Container(_))
    ));

    // Mismatched merged_rgb8 length.
    assert!(matches!(
        encode_psd_multilayer_rgba8(
            4,
            4,
            std::slice::from_ref(&valid_layer),
            &[0u8; 10],
            None,
            None,
        ),
        Err(ExportError::InvalidBuffer { .. })
    ));

    // Mismatched layer rgba8 length.
    let mut bad_rgba_layer = valid_layer.clone();
    bad_rgba_layer.rgba8 = vec![0u8; 12];
    assert!(matches!(
        encode_psd_multilayer_rgba8(4, 4, &[bad_rgba_layer], &valid_merged, None, None),
        Err(ExportError::InvalidBuffer { .. })
    ));

    // Mismatched layer mask_r8 length.
    let mut bad_mask_layer = valid_layer;
    bad_mask_layer.mask_r8 = Some(vec![255u8; 5]);
    assert!(matches!(
        encode_psd_multilayer_rgba8(4, 4, &[bad_mask_layer], &valid_merged, None, None),
        Err(ExportError::InvalidBuffer { .. })
    ));
}

#[test]
fn decode_psd_multilayer_roundtrips_encoded_layers_masks_and_unicode_names() {
    let (w, h) = (7u32, 5u32);
    let pixel_count = (w * h) as usize;

    let make_rgba = |seed: u8| -> Vec<u8> {
        let mut out = Vec::with_capacity(pixel_count * 4);
        for i in 0..pixel_count {
            let idx = i as u8;
            out.push(seed.wrapping_add(idx.wrapping_mul(5)));
            out.push(seed.wrapping_add(idx.wrapping_mul(11)).wrapping_add(3));
            out.push(seed.wrapping_add(idx.wrapping_mul(17)).wrapping_add(7));
            out.push(180u8.wrapping_add(idx.wrapping_mul(3)));
        }
        out
    };

    let mask_a: Vec<u8> = (0..pixel_count)
        .map(|i| (i as u8).wrapping_mul(13).wrapping_add(5))
        .collect();
    let mask_b: Vec<u8> = (0..pixel_count)
        .map(|i| 255u8.wrapping_sub((i as u8).wrapping_mul(7)))
        .collect();

    let long_unicode_name = format!("Lumière ✨ — {}", "高解像度レイヤー_".repeat(12));
    assert!(long_unicode_name.len() > 255);

    let layers = vec![
        PsdLayerInput {
            name: "Base Photo".to_owned(),
            visible: true,
            opacity: 255,
            fill_opacity: 255,
            clipping: false,
            blend_mode_key: *b"norm",
            rgba8: make_rgba(12),
            mask_r8: None,
            mask_inverted: false,
        },
        PsdLayerInput {
            name: "Ombre 🎨".to_owned(),
            visible: false,
            opacity: 173,
            fill_opacity: 192,
            clipping: true,
            blend_mode_key: *b"mul ",
            rgba8: make_rgba(88),
            mask_r8: Some(mask_a),
            mask_inverted: true,
        },
        PsdLayerInput {
            name: long_unicode_name,
            visible: true,
            opacity: 210,
            fill_opacity: 255,
            clipping: false,
            blend_mode_key: *b"scrn",
            rgba8: make_rgba(165),
            mask_r8: Some(mask_b),
            mask_inverted: false,
        },
    ];

    let mut merged_rgb8 = Vec::with_capacity(pixel_count * 3);
    for i in 0..pixel_count {
        let idx = i as u8;
        merged_rgb8.push(idx.wrapping_mul(9).wrapping_add(2));
        merged_rgb8.push(idx.wrapping_mul(15).wrapping_add(4));
        merged_rgb8.push(idx.wrapping_mul(21).wrapping_add(6));
    }

    let icc = OutputColorSpace::DisplayP3.encode_icc_bytes().unwrap();
    let xmp = b"<?xpacket begin=\"\"?>roundtrip".to_vec();
    let encoded = encode_psd_multilayer_rgba8(w, h, &layers, &merged_rgb8, Some(&icc), Some(&xmp))
        .expect("multi-layer PSD encoding should succeed");

    let decoded =
        decode_psd_multilayer_rgba8(&encoded).expect("multi-layer PSD decoding should succeed");
    assert_eq!(decoded.width, w);
    assert_eq!(decoded.height, h);
    assert_eq!(decoded.merged_rgb8, merged_rgb8);
    assert_eq!(decoded.layers, layers);

    // Also exercise disk write + read round-trip via `read_psd_multilayer_rgba8`.
    let temp_path =
        std::env::temp_dir().join(format!("rawr_psd_roundtrip_{}.psd", std::process::id()));
    write_psd_multilayer_rgba8(
        &temp_path,
        w,
        h,
        &layers,
        &merged_rgb8,
        Some(&icc),
        Some(&xmp),
    )
    .expect("PSD disk write should succeed");
    let from_disk = read_psd_multilayer_rgba8(&temp_path).expect("PSD disk read should succeed");
    let _ = fs::remove_file(&temp_path);

    assert_eq!(from_disk.width, w);
    assert_eq!(from_disk.height, h);
    assert_eq!(from_disk.merged_rgb8, merged_rgb8);
    assert_eq!(from_disk.layers, layers);
}

fn encode_packbits_row_for_test(row: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < row.len() {
        // Look for runs of >= 3 identical bytes to exercise repeat packets.
        let mut run = 1usize;
        while i + run < row.len() && run < 128 && row[i + run] == row[i] {
            run += 1;
        }
        if run >= 3 {
            out.push(((1isize - run as isize) as i8) as u8);
            out.push(row[i]);
            i += run;
        } else {
            let start = i;
            while i < row.len() && (i - start) < 128 {
                let mut next_run = 1usize;
                while i + next_run < row.len() && next_run < 3 && row[i + next_run] == row[i] {
                    next_run += 1;
                }
                if next_run >= 3 {
                    break;
                }
                i += 1;
            }
            let lit_len = i - start;
            out.push((lit_len - 1) as u8);
            out.extend_from_slice(&row[start..i]);
        }
    }
    // Append a PackBits no-op byte (0x80 == -128) to confirm the decoder skips it cleanly.
    out.push(0x80);
    out
}

fn encode_rle_channel_for_test(plane: &[u8], width: usize, height: usize) -> Vec<u8> {
    assert_eq!(plane.len(), width * height);
    let mut rows = Vec::with_capacity(height);
    for y in 0..height {
        rows.push(encode_packbits_row_for_test(
            &plane[y * width..(y + 1) * width],
        ));
    }
    let mut out = Vec::new();
    out.extend_from_slice(&PSD_COMPRESSION_RLE.to_be_bytes());
    for row in &rows {
        out.extend_from_slice(&(row.len() as u16).to_be_bytes());
    }
    for row in rows {
        out.extend_from_slice(&row);
    }
    out
}

#[test]
fn decode_psd_multilayer_handles_packbits_rle_and_flat_16bit_psd() {
    // Part A: Synthetic PackBits RLE 8-bit PSD with:
    // - 4 header channels (RGB + extra alpha in merged image data)
    // - negative layer_count (-2)
    // - Layer 0: full-canvas RGB-only (no -1 alpha channel -> opaque alpha = 255)
    // - Layer 1: smaller offset rect [top=1, left=2, bottom=3, right=5] with RGBA + offset
    //   inverted user mask [top=1, left=2, bottom=3, right=4] and default_color = 42
    let (w, h) = (6u32, 4u32);
    let (w_u, h_u) = (w as usize, h as usize);
    let canvas_pixels = w_u * h_u;

    // Layer 0 planes (full 6x4, repeating bytes to exercise PackBits repeat + literal runs).
    let l0_r: Vec<u8> = vec![
        10, 10, 10, 10, 20, 30, // row 0
        40, 41, 42, 42, 42, 42, // row 1
        50, 50, 50, 51, 52, 53, // row 2
        60, 61, 62, 63, 64, 65, // row 3
    ];
    let l0_g: Vec<u8> = (0..canvas_pixels).map(|i| 100 + (i as u8) * 2).collect();
    let l0_b: Vec<u8> = vec![77u8; canvas_pixels];
    let l0_r_rle = encode_rle_channel_for_test(&l0_r, w_u, h_u);
    let l0_g_rle = encode_rle_channel_for_test(&l0_g, w_u, h_u);
    let l0_b_rle = encode_rle_channel_for_test(&l0_b, w_u, h_u);

    // Layer 1 planes: offset 3x2 rect at (top=1, left=2, bottom=3, right=5).
    let (l1_w, l1_h) = (3usize, 2usize);
    let l1_a = vec![200, 200, 200, 128, 192, 255];
    let l1_r = vec![250, 240, 230, 220, 220, 220];
    let l1_g = vec![15, 25, 35, 45, 55, 65];
    let l1_b = vec![90, 90, 90, 90, 91, 92];
    // Mask rect: 2x2 at (top=1, left=2, bottom=3, right=4), default_color=42, inverted=true.
    let l1_mask = vec![11, 22, 33, 44];
    let l1_a_rle = encode_rle_channel_for_test(&l1_a, l1_w, l1_h);
    let l1_r_rle = encode_rle_channel_for_test(&l1_r, l1_w, l1_h);
    let l1_g_rle = encode_rle_channel_for_test(&l1_g, l1_w, l1_h);
    let l1_b_rle = encode_rle_channel_for_test(&l1_b, l1_w, l1_h);
    let l1_m_rle = encode_rle_channel_for_test(&l1_mask, 2, 2);

    let mut layer_info = Vec::new();
    layer_info.extend_from_slice(&(-2i16).to_be_bytes()); // Negative layer count -> 2 layers

    // Record 0: full canvas, 3 channels (0, 1, 2), no mask, Pascal name "Base RLE".
    layer_info.extend_from_slice(&0i32.to_be_bytes());
    layer_info.extend_from_slice(&0i32.to_be_bytes());
    layer_info.extend_from_slice(&(h as i32).to_be_bytes());
    layer_info.extend_from_slice(&(w as i32).to_be_bytes());
    layer_info.extend_from_slice(&3u16.to_be_bytes());
    for &(ch_id, len) in &[
        (0i16, l0_r_rle.len()),
        (1i16, l0_g_rle.len()),
        (2i16, l0_b_rle.len()),
    ] {
        layer_info.extend_from_slice(&ch_id.to_be_bytes());
        layer_info.extend_from_slice(&(len as u32).to_be_bytes());
    }
    layer_info.extend_from_slice(b"8BIMnorm");
    layer_info.extend_from_slice(&[255, 0, 0x00, 0]);
    let mut extra0 = Vec::new();
    extra0.extend_from_slice(&0u32.to_be_bytes()); // mask len = 0
    extra0.extend_from_slice(&0u32.to_be_bytes()); // blending ranges len = 0
    let name0 = b"Base RLE";
    extra0.push(name0.len() as u8);
    extra0.extend_from_slice(name0);
    extra0.resize(extra0.len() + ((4 - ((1 + name0.len()) % 4)) % 4), 0);
    layer_info.extend_from_slice(&(extra0.len() as u32).to_be_bytes());
    layer_info.extend_from_slice(&extra0);

    // Record 1: offset 3x2 layer with mask + `luni` Unicode name "Offset ✦".
    layer_info.extend_from_slice(&1i32.to_be_bytes()); // top
    layer_info.extend_from_slice(&2i32.to_be_bytes()); // left
    layer_info.extend_from_slice(&3i32.to_be_bytes()); // bottom
    layer_info.extend_from_slice(&5i32.to_be_bytes()); // right
    layer_info.extend_from_slice(&5u16.to_be_bytes());
    for &(ch_id, len) in &[
        (-1i16, l1_a_rle.len()),
        (0i16, l1_r_rle.len()),
        (1i16, l1_g_rle.len()),
        (2i16, l1_b_rle.len()),
        (-2i16, l1_m_rle.len()),
    ] {
        layer_info.extend_from_slice(&ch_id.to_be_bytes());
        layer_info.extend_from_slice(&(len as u32).to_be_bytes());
    }
    layer_info.extend_from_slice(b"8BIMover");
    layer_info.extend_from_slice(&[190, 0, 0x02, 0]); // hidden (flags bit 1)
    let mut extra1 = Vec::new();
    // 20-byte mask record: rect (1, 2, 3, 4), default_color=42, flags=0x04 (inverted).
    extra1.extend_from_slice(&20u32.to_be_bytes());
    extra1.extend_from_slice(&1i32.to_be_bytes());
    extra1.extend_from_slice(&2i32.to_be_bytes());
    extra1.extend_from_slice(&3i32.to_be_bytes());
    extra1.extend_from_slice(&4i32.to_be_bytes());
    extra1.push(42u8);
    extra1.push(0x04u8);
    extra1.extend_from_slice(&0u16.to_be_bytes());
    extra1.extend_from_slice(&0u32.to_be_bytes()); // blending ranges len = 0
    let pascal1 = b"Fallback";
    extra1.push(pascal1.len() as u8);
    extra1.extend_from_slice(pascal1);
    extra1.resize(extra1.len() + ((4 - ((1 + pascal1.len()) % 4)) % 4), 0);
    // `8BIM` + `luni` block with UTF-16BE "Offset ✦".
    let uni_name = "Offset ✦";
    let utf16: Vec<u16> = uni_name.encode_utf16().collect();
    let luni_len = (4 + utf16.len() * 2) as u32;
    extra1.extend_from_slice(b"8BIMluni");
    extra1.extend_from_slice(&luni_len.to_be_bytes());
    extra1.extend_from_slice(&(utf16.len() as u32).to_be_bytes());
    for u in utf16 {
        extra1.extend_from_slice(&u.to_be_bytes());
    }
    layer_info.extend_from_slice(&(extra1.len() as u32).to_be_bytes());
    layer_info.extend_from_slice(&extra1);

    // Append Channel Image Data in exact layer/channel order.
    layer_info.extend_from_slice(&l0_r_rle);
    layer_info.extend_from_slice(&l0_g_rle);
    layer_info.extend_from_slice(&l0_b_rle);
    layer_info.extend_from_slice(&l1_a_rle);
    layer_info.extend_from_slice(&l1_r_rle);
    layer_info.extend_from_slice(&l1_g_rle);
    layer_info.extend_from_slice(&l1_b_rle);
    layer_info.extend_from_slice(&l1_m_rle);
    if !layer_info.len().is_multiple_of(2) {
        layer_info.push(0);
    }

    // Merged Image Data: 4 channels (R, G, B, extra A), PackBits RLE.
    let merged_planes: [Vec<u8>; 4] = [
        (0..canvas_pixels).map(|i| 10 + i as u8).collect(),
        vec![123u8; canvas_pixels],
        (0..canvas_pixels).map(|i| 240 - i as u8).collect(),
        vec![255u8; canvas_pixels],
    ];
    let mut merged_rle_rows: Vec<Vec<u8>> = Vec::with_capacity(4 * h_u);
    for plane in &merged_planes {
        for y in 0..h_u {
            merged_rle_rows.push(encode_packbits_row_for_test(&plane[y * w_u..(y + 1) * w_u]));
        }
    }

    // Assemble full PSD byte stream.
    let mut rle_psd = Vec::new();
    rle_psd.extend_from_slice(b"8BPS");
    rle_psd.extend_from_slice(&1u16.to_be_bytes());
    rle_psd.extend_from_slice(&[0u8; 6]);
    rle_psd.extend_from_slice(&4u16.to_be_bytes()); // 4 channels in merged data
    rle_psd.extend_from_slice(&h.to_be_bytes());
    rle_psd.extend_from_slice(&w.to_be_bytes());
    rle_psd.extend_from_slice(&8u16.to_be_bytes());
    rle_psd.extend_from_slice(&PSD_COLOR_MODE_RGB.to_be_bytes());
    // Color Mode Data (empty) + dummy Image Resources (4 bytes)
    rle_psd.extend_from_slice(&0u32.to_be_bytes());
    rle_psd.extend_from_slice(&4u32.to_be_bytes());
    rle_psd.extend_from_slice(&[0u8; 4]);
    // Layer and Mask Information Section
    let lam_len = (4 + layer_info.len() + 4) as u32;
    rle_psd.extend_from_slice(&lam_len.to_be_bytes());
    rle_psd.extend_from_slice(&(layer_info.len() as u32).to_be_bytes());
    rle_psd.extend_from_slice(&layer_info);
    rle_psd.extend_from_slice(&0u32.to_be_bytes()); // Global Layer Mask Info
    // Merged Image Data Section (PackBits RLE)
    rle_psd.extend_from_slice(&PSD_COMPRESSION_RLE.to_be_bytes());
    for row in &merged_rle_rows {
        rle_psd.extend_from_slice(&(row.len() as u16).to_be_bytes());
    }
    for row in merged_rle_rows {
        rle_psd.extend_from_slice(&row);
    }

    let doc = decode_psd_multilayer_rgba8(&rle_psd)
        .expect("PackBits RLE multi-layer PSD decoding should succeed");
    assert_eq!(doc.width, w);
    assert_eq!(doc.height, h);
    assert_eq!(doc.layers.len(), 2);

    // Verify Layer 0 (full-canvas RGB-only -> alpha == 255).
    let d0 = &doc.layers[0];
    assert_eq!(d0.name, "Base RLE");
    assert!(d0.visible);
    assert_eq!(d0.opacity, 255);
    assert_eq!(d0.fill_opacity, 255);
    assert!(!d0.clipping);
    assert_eq!(d0.blend_mode_key, *b"norm");
    assert!(d0.mask_r8.is_none());
    for i in 0..canvas_pixels {
        assert_eq!(
            &d0.rgba8[i * 4..(i + 1) * 4],
            &[l0_r[i], l0_g[i], l0_b[i], 255]
        );
    }

    // Verify Layer 1 (offset 3x2 inside 6x4 + offset 2x2 mask with default_color = 42).
    let d1 = &doc.layers[1];
    assert_eq!(d1.name, "Offset ✦");
    assert!(!d1.visible);
    assert_eq!(d1.opacity, 190);
    assert_eq!(d1.blend_mode_key, *b"over");
    assert!(d1.mask_inverted);
    let d1_mask = d1.mask_r8.as_ref().expect("Layer 1 should have mask_r8");
    assert_eq!(d1_mask.len(), canvas_pixels);
    for y in 0..h_u {
        for x in 0..w_u {
            let dst_px = y * w_u + x;
            let got_rgba = &d1.rgba8[dst_px * 4..(dst_px + 1) * 4];
            if (1..3).contains(&y) && (2..5).contains(&x) {
                let src_idx = (y - 1) * l1_w + (x - 2);
                assert_eq!(
                    got_rgba,
                    &[l1_r[src_idx], l1_g[src_idx], l1_b[src_idx], l1_a[src_idx]]
                );
            } else {
                assert_eq!(got_rgba, &[0, 0, 0, 0]);
            }
            if (1..3).contains(&y) && (2..4).contains(&x) {
                let m_idx = (y - 1) * 2 + (x - 2);
                assert_eq!(d1_mask[dst_px], l1_mask[m_idx]);
            } else {
                assert_eq!(d1_mask[dst_px], 42);
            }
        }
    }

    // Verify merged RLE RGB8 (first 3 planes of the 4-channel merged image).
    for i in 0..canvas_pixels {
        assert_eq!(
            &doc.merged_rgb8[i * 3..(i + 1) * 3],
            &[
                merged_planes[0][i],
                merged_planes[1][i],
                merged_planes[2][i]
            ]
        );
    }

    // Part B: Flat 16-bit PSD encoded by `encode_psd_rgb16`.
    let (fw, fh) = (5u32, 3u32);
    let flat_pixels = (fw * fh) as usize;
    let mut rgb16 = Vec::with_capacity(flat_pixels * 3);
    for i in 0..flat_pixels {
        let base = (i as u16) * 4000;
        rgb16.push(base.wrapping_add(0x0512));
        rgb16.push(base.wrapping_add(0x2345));
        rgb16.push(base.wrapping_add(0xABCD));
    }
    let icc = OutputColorSpace::ProPhotoRgb.encode_icc_bytes().unwrap();
    let flat_psd = encode_psd_rgb16(fw, fh, &rgb16, Some(&icc), Some(b"<xmp/>"))
        .expect("flat 16-bit PSD encoding should succeed");

    let flat_doc =
        decode_psd_multilayer_rgba8(&flat_psd).expect("flat 16-bit PSD decoding should succeed");
    assert_eq!(flat_doc.width, fw);
    assert_eq!(flat_doc.height, fh);
    assert_eq!(flat_doc.layers.len(), 1);

    let bg = &flat_doc.layers[0];
    assert_eq!(bg.name, "Background");
    assert!(bg.visible);
    assert_eq!(bg.opacity, 255);
    assert_eq!(bg.fill_opacity, 255);
    assert!(!bg.clipping);
    assert_eq!(bg.blend_mode_key, *b"norm");
    assert!(bg.mask_r8.is_none());
    assert!(!bg.mask_inverted);

    for i in 0..flat_pixels {
        let er = (rgb16[i * 3] >> 8) as u8;
        let eg = (rgb16[i * 3 + 1] >> 8) as u8;
        let eb = (rgb16[i * 3 + 2] >> 8) as u8;
        assert_eq!(&flat_doc.merged_rgb8[i * 3..(i + 1) * 3], &[er, eg, eb]);
        assert_eq!(&bg.rgba8[i * 4..(i + 1) * 4], &[er, eg, eb, 255]);
    }
}

#[test]
fn decode_psd_multilayer_rejects_malformed_and_truncated_inputs() {
    // Empty and truncated headers must never panic.
    assert!(matches!(
        decode_psd_multilayer_rgba8(&[]),
        Err(ExportError::Container(_))
    ));
    assert!(matches!(
        decode_psd_multilayer_rgba8(b"8BPS\x00\x01"),
        Err(ExportError::Container(_))
    ));
    // Wrong signature.
    let mut bad_sig = [0u8; 32];
    bad_sig[0..4].copy_from_slice(b"NOPE");
    assert!(matches!(
        decode_psd_multilayer_rgba8(&bad_sig),
        Err(ExportError::Container(_))
    ));
    // Unsupported version 2 (PSB).
    let mut psb = encode_psd_rgb16(2, 2, &[0u16; 12], None, None).unwrap();
    psb[4..6].copy_from_slice(&2u16.to_be_bytes());
    assert!(matches!(
        decode_psd_multilayer_rgba8(&psb),
        Err(ExportError::Container(_))
    ));
    // Unsupported color mode (CMYK = 4).
    let mut cmyk = encode_psd_rgb16(2, 2, &[0u16; 12], None, None).unwrap();
    cmyk[24..26].copy_from_slice(&4u16.to_be_bytes());
    assert!(matches!(
        decode_psd_multilayer_rgba8(&cmyk),
        Err(ExportError::Container(_))
    ));
    // Truncated valid PSD at every byte offset returns Err without panicking.
    let valid = encode_psd_rgb16(2, 2, &[0x1234u16; 12], None, None).unwrap();
    for cut in 0..valid.len() {
        assert!(
            matches!(
                decode_psd_multilayer_rgba8(&valid[..cut]),
                Err(ExportError::Container(_))
            ),
            "truncated PSD of length {cut} should fail cleanly"
        );
    }
}

#[test]
fn encode_and_decode_psd_preserves_clipping_fill_opacity_and_rle_compression() {
    // 1. Unit-test PackBits RLE row encoding/decoding across tricky boundary lengths.
    let row_cases: Vec<Vec<u8>> = vec![
        vec![],
        vec![42],
        vec![7, 7],
        vec![9; 128],
        vec![9; 129],
        vec![11; 300],
        (0u8..=135).collect(),
        vec![1, 2, 3, 5, 5, 6, 7, 8, 8, 8, 8, 9, 10, 10],
        {
            let mut v: Vec<u8> = (0u8..127).collect();
            v.extend_from_slice(&[200, 200, 201]);
            v
        },
    ];
    let mut decoded_row = Vec::new();
    for row in &row_cases {
        let encoded = encode_packbits_row(row);
        decode_packbits_row(&encoded, row.len(), &mut decoded_row)
            .expect("PackBits row should decode cleanly");
        assert_eq!(&decoded_row, row);
    }

    // 2. Verify smart RLE-or-Raw channel encoder shrinks uniform planes dramatically
    //    and falls back to Raw when data is uncompressible.
    let (w, h) = (128u32, 64u32);
    let (w_u, h_u) = (w as usize, h as usize);
    let pixel_count = w_u * h_u;

    let uniform_plane = vec![177u8; pixel_count];
    let encoded_uniform = encode_psd_channel_rle(&uniform_plane, w_u, h_u);
    assert_eq!(
        u16::from_be_bytes([encoded_uniform[0], encoded_uniform[1]]),
        PSD_COMPRESSION_RLE
    );
    assert!(
        encoded_uniform.len() * 20 < pixel_count,
        "uniform channel RLE ({} B) should achieve >20x compression vs raw ({} B)",
        encoded_uniform.len(),
        pixel_count
    );
    let decoded_uniform =
        decode_single_channel_plane(&encoded_uniform, w_u, h_u, 8).expect("decode uniform");
    assert_eq!(decoded_uniform, uniform_plane);

    let noisy_plane: Vec<u8> = (0..pixel_count)
        .map(|i| ((i.wrapping_mul(1103515245).wrapping_add(12345)) >> 16) as u8)
        .collect();
    let encoded_noisy = encode_psd_channel_rle(&noisy_plane, w_u, h_u);
    assert_eq!(
        u16::from_be_bytes([encoded_noisy[0], encoded_noisy[1]]),
        PSD_COMPRESSION_RAW
    );
    assert_eq!(encoded_noisy.len(), 2 + pixel_count);
    let decoded_noisy =
        decode_single_channel_plane(&encoded_noisy, w_u, h_u, 8).expect("decode noisy");
    assert_eq!(decoded_noisy, noisy_plane);

    // 3. End-to-end multi-layer PSD round-trip with clipping, partial fill_opacity,
    //    mask, and RLE compression.
    let mut base_rgba = Vec::with_capacity(pixel_count * 4);
    for _ in 0..pixel_count {
        base_rgba.extend_from_slice(&[32, 64, 96, 255]);
    }

    let mut clipped_rgba = Vec::with_capacity(pixel_count * 4);
    let mut mask_r8 = Vec::with_capacity(pixel_count);
    for y in 0..h_u {
        for x in 0..w_u {
            if x < w_u / 2 {
                clipped_rgba.extend_from_slice(&[240, 120, 40, 255]);
            } else {
                clipped_rgba.extend_from_slice(&[20, 180, 220, 200]);
            }
            mask_r8.push(if y < h_u / 2 { 255 } else { 0 });
        }
    }

    let mut merged_rgb8 = Vec::with_capacity(pixel_count * 3);
    for y in 0..h_u {
        for _ in 0..w_u {
            let g = if y < h_u / 2 { 110 } else { 64 };
            merged_rgb8.extend_from_slice(&[80, g, 96]);
        }
    }

    let layers = vec![
        PsdLayerInput {
            name: "Base Solid".to_owned(),
            visible: true,
            opacity: 255,
            fill_opacity: 255,
            clipping: false,
            blend_mode_key: *b"norm",
            rgba8: base_rgba,
            mask_r8: None,
            mask_inverted: false,
        },
        PsdLayerInput {
            name: "Clipped Grade".to_owned(),
            visible: true,
            opacity: 220,
            fill_opacity: 128,
            clipping: true,
            blend_mode_key: *b"over",
            rgba8: clipped_rgba,
            mask_r8: Some(mask_r8),
            mask_inverted: false,
        },
    ];

    let psd = encode_psd_multilayer_rgba8(w, h, &layers, &merged_rgb8, None, None)
        .expect("multi-layer RLE PSD encoding should succeed");

    // Total raw pixel bytes across 4 + 5 layer channels + 3 merged channels = 12 * w * h.
    let raw_pixel_bytes = 12 * pixel_count;
    assert!(
        psd.len() * 10 < raw_pixel_bytes,
        "RLE multi-layer PSD ({} B) should be >10x smaller than raw pixel payload ({} B)",
        psd.len(),
        raw_pixel_bytes
    );

    let decoded =
        decode_psd_multilayer_rgba8(&psd).expect("multi-layer RLE PSD decoding should succeed");
    assert_eq!(decoded.width, w);
    assert_eq!(decoded.height, h);
    assert_eq!(decoded.merged_rgb8, merged_rgb8);
    assert_eq!(decoded.layers, layers);
    assert!(!decoded.layers[0].clipping);
    assert_eq!(decoded.layers[0].fill_opacity, 255);
    assert!(decoded.layers[1].clipping);
    assert_eq!(decoded.layers[1].fill_opacity, 128);

    // 4. Verify `parse_layer_extra_data` accepts both length-1 (even/4-byte padded) and
    //    length-4 `iOpa` tagged blocks from third-party PSD writers.
    for &(block_len, payload) in &[
        (1u32, &[77u8, 0u8][..]),
        (1u32, &[91u8, 0u8, 0u8, 0u8][..]),
        (4u32, &[144u8, 0u8, 0u8, 0u8][..]),
    ] {
        let mut extra = Vec::new();
        extra.extend_from_slice(&0u32.to_be_bytes()); // mask data len = 0
        extra.extend_from_slice(&0u32.to_be_bytes()); // blending ranges len = 0
        extra.extend_from_slice(&[4u8, b'T', b'e', b's', b't', 0, 0, 0]); // Pascal name (8 B)
        extra.extend_from_slice(b"8BIMiOpa");
        extra.extend_from_slice(&block_len.to_be_bytes());
        extra.extend_from_slice(payload);
        // Append a trailing `luni` block to ensure padding skip aligns cleanly on `8BIM`.
        extra.extend_from_slice(b"8BIMluni");
        extra.extend_from_slice(&8u32.to_be_bytes());
        extra.extend_from_slice(&2u32.to_be_bytes());
        extra.extend_from_slice(&('O' as u16).to_be_bytes());
        extra.extend_from_slice(&('K' as u16).to_be_bytes());

        let (name, mask, fill_op) =
            parse_layer_extra_data(&extra).expect("iOpa extra data should parse");
        assert_eq!(name, "OK");
        assert!(mask.is_none());
        assert_eq!(fill_op, payload[0]);
    }
}

#[test]
fn write_psd_multilayer_streams_bit_identical_bytes_to_encode() {
    let icc = OutputColorSpace::DisplayP3.encode_icc_bytes().unwrap();
    let xmp = b"<?xpacket begin=\"\"?>streaming-psd-bit-identical".to_vec();

    // Exercise both:
    // Case A: Mixed RLE-compressible + noisy Raw-fallback channels, odd pixel count
    //         (triggering 1-byte Layer Info even-alignment padding), clipping, partial
    //         fill_opacity, inverted & normal masks, and long UTF-16BE `luni` name,
    //         with Raw-fallback merged preview.
    // Case B: Highly compressible layers + RLE-compressed merged preview, overwriting
    //         the same destination path atomically.
    let test_dir = std::env::temp_dir().join(format!(
        "rawr_psd_stream_identical_{}_{}",
        std::process::id(),
        TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&test_dir).expect("create temp test dir");
    let out_path = test_dir.join("streamed_multilayer.psd");

    // --- Case A: odd canvas (37x23 = 851 pixels), mixed RLE + Raw channels, Raw merged ---
    {
        let (w, h) = (37u32, 23u32);
        let pixel_count = (w * h) as usize;

        // Layer 0: uncompressible pseudo-random RGBA (forces Raw fallback on all 4 channels).
        let mut noisy_rgba = Vec::with_capacity(pixel_count * 4);
        let mut state = 0x1234_5678u32;
        let mut next_u8 = || -> u8 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8
        };
        for _ in 0..pixel_count {
            noisy_rgba.extend_from_slice(&[next_u8(), next_u8(), next_u8(), next_u8()]);
        }
        let noisy_mask: Vec<u8> = (0..pixel_count).map(|_| next_u8()).collect();

        // Layer 1: flat/banded RGBA + uniform mask (forces RLE compression on all 5 channels).
        let mut flat_rgba = Vec::with_capacity(pixel_count * 4);
        for y in 0..h {
            for _ in 0..w {
                flat_rgba.extend_from_slice(&[20, (y * 10) as u8, 200, 255]);
            }
        }
        let flat_mask = vec![128u8; pixel_count];

        // Noisy merged preview (forces Raw fallback for merged section).
        let merged_rgb8: Vec<u8> = (0..pixel_count * 3).map(|_| next_u8()).collect();

        let long_unicode = format!("Streaming ✨ — {}", "レイヤーテスト_".repeat(14));
        assert!(long_unicode.len() > 255);

        let layers = vec![
            PsdLayerInput {
                name: "Noisy Raw Base".to_owned(),
                visible: true,
                opacity: 255,
                fill_opacity: 255,
                clipping: false,
                blend_mode_key: *b"norm",
                rgba8: noisy_rgba,
                mask_r8: Some(noisy_mask),
                mask_inverted: true,
            },
            PsdLayerInput {
                name: long_unicode,
                visible: false,
                opacity: 185,
                fill_opacity: 140,
                clipping: true,
                blend_mode_key: *b"mul ",
                rgba8: flat_rgba,
                mask_r8: Some(flat_mask),
                mask_inverted: false,
            },
        ];

        let expected =
            encode_psd_multilayer_rgba8(w, h, &layers, &merged_rgb8, Some(&icc), Some(&xmp))
                .expect("in-memory encode should succeed");

        write_psd_multilayer_rgba8(
            &out_path,
            w,
            h,
            &layers,
            &merged_rgb8,
            Some(&icc),
            Some(&xmp),
        )
        .expect("streaming disk write should succeed");

        let on_disk = fs::read(&out_path).expect("read streamed PSD");
        assert_eq!(
            on_disk, expected,
            "streamed PSD (mixed RLE/Raw + odd pad + Raw merged) must be bit-identical"
        );

        // Round-trip decode sanity check.
        let decoded = decode_psd_multilayer_rgba8(&on_disk).expect("decode streamed PSD");
        assert_eq!(decoded.width, w);
        assert_eq!(decoded.height, h);
        assert_eq!(decoded.merged_rgb8, merged_rgb8);
        assert_eq!(decoded.layers, layers);
    }

    // --- Case B: RLE-compressed merged preview, overwriting `out_path` atomically ---
    {
        let (w, h) = (64u32, 32u32);
        let pixel_count = (w * h) as usize;
        let mut layer_rgba = Vec::with_capacity(pixel_count * 4);
        let mut merged_rgb8 = Vec::with_capacity(pixel_count * 3);
        for y in 0..h {
            let band = if y < h / 2 { 40u8 } else { 210u8 };
            for _ in 0..w {
                layer_rgba.extend_from_slice(&[band, 120, 255 - band, 255]);
                merged_rgb8.extend_from_slice(&[band, 120, 255 - band]);
            }
        }
        let layers = vec![PsdLayerInput {
            name: "RLE Overwrite".to_owned(),
            visible: true,
            opacity: 240,
            fill_opacity: 200,
            clipping: false,
            blend_mode_key: *b"scrn",
            rgba8: layer_rgba,
            mask_r8: None,
            mask_inverted: false,
        }];

        let expected = encode_psd_multilayer_rgba8(w, h, &layers, &merged_rgb8, None, None)
            .expect("in-memory RLE encode should succeed");

        write_psd_multilayer_rgba8(&out_path, w, h, &layers, &merged_rgb8, None, None)
            .expect("atomic overwrite streaming write should succeed");

        let on_disk = fs::read(&out_path).expect("read overwritten streamed PSD");
        assert_eq!(
            on_disk, expected,
            "streamed PSD (RLE merged + atomic overwrite) must be bit-identical"
        );
    }

    // Verify no leftover temporary files remain in `test_dir`.
    let remaining: Vec<_> = fs::read_dir(&test_dir)
        .expect("list temp test dir")
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(remaining, vec!["streamed_multilayer.psd"]);

    let _ = fs::remove_dir_all(&test_dir);
}

/// Helper that builds a tiny synthetic PSD declaring `width x height` and `layer_count`
/// minimal layers with bounding rectangle `(top, left, bottom, right)`.
fn build_crafted_psd_bomb(
    width: u32,
    height: u32,
    layer_count: i16,
    layer_rect: (i32, i32, i32, i32),
) -> Vec<u8> {
    let count_abs = layer_count.unsigned_abs() as usize;
    let mut layer_info = Vec::new();
    layer_info.extend_from_slice(&layer_count.to_be_bytes());
    for _ in 0..count_abs {
        layer_info.extend_from_slice(&layer_rect.0.to_be_bytes()); // top
        layer_info.extend_from_slice(&layer_rect.1.to_be_bytes()); // left
        layer_info.extend_from_slice(&layer_rect.2.to_be_bytes()); // bottom
        layer_info.extend_from_slice(&layer_rect.3.to_be_bytes()); // right
        layer_info.extend_from_slice(&1u16.to_be_bytes()); // 1 channel
        layer_info.extend_from_slice(&0i16.to_be_bytes()); // Red channel
        layer_info.extend_from_slice(&2u32.to_be_bytes()); // 2 bytes (compression header only)
        layer_info.extend_from_slice(b"8BIMnorm");
        layer_info.extend_from_slice(&[255, 0, 0, 0]);
        // Minimal extra data: mask=0 (4B), blending=0 (4B), empty Pascal name padded to 4B (4B).
        layer_info.extend_from_slice(&12u32.to_be_bytes());
        layer_info.extend_from_slice(&0u32.to_be_bytes());
        layer_info.extend_from_slice(&0u32.to_be_bytes());
        layer_info.extend_from_slice(&[0u8; 4]);
    }
    // Minimal 2-byte Raw compression headers for each layer's single channel.
    for _ in 0..count_abs {
        layer_info.extend_from_slice(&PSD_COMPRESSION_RAW.to_be_bytes());
    }
    if !layer_info.len().is_multiple_of(2) {
        layer_info.push(0);
    }

    let mut psd = Vec::new();
    psd.extend_from_slice(b"8BPS");
    psd.extend_from_slice(&1u16.to_be_bytes());
    psd.extend_from_slice(&[0u8; 6]);
    psd.extend_from_slice(&3u16.to_be_bytes());
    psd.extend_from_slice(&height.to_be_bytes());
    psd.extend_from_slice(&width.to_be_bytes());
    psd.extend_from_slice(&8u16.to_be_bytes());
    psd.extend_from_slice(&PSD_COLOR_MODE_RGB.to_be_bytes());
    psd.extend_from_slice(&0u32.to_be_bytes()); // Color Mode Data
    psd.extend_from_slice(&0u32.to_be_bytes()); // Image Resources
    let lam_len = (4 + layer_info.len() + 4) as u32;
    psd.extend_from_slice(&lam_len.to_be_bytes());
    psd.extend_from_slice(&(layer_info.len() as u32).to_be_bytes());
    psd.extend_from_slice(&layer_info);
    psd.extend_from_slice(&0u32.to_be_bytes()); // Global Layer Mask Info
    psd.extend_from_slice(&PSD_COMPRESSION_RAW.to_be_bytes());
    psd
}

#[test]
fn decode_psd_rejects_oom_layer_bomb_without_allocating() {
    // 1. Crafted < 2 KB PSD declaring 30,000x30,000 canvas with 10 layers (~38 GiB).
    let bomb_30k = build_crafted_psd_bomb(30_000, 30_000, 10, (0, 0, 30_000, 30_000));
    assert!(
        bomb_30k.len() < 2048,
        "crafted 30k OOM bomb should be < 2 KB, got {} bytes",
        bomb_30k.len()
    );
    assert!(matches!(
        decode_psd_multilayer_rgba8(&bomb_30k),
        Err(ExportError::Container(_))
    ));

    // 2. Crafted PSD declaring > MAX_PSD_LAYERS (513 layers) on a tiny canvas.
    let bomb_many_layers =
        build_crafted_psd_bomb(16, 16, (MAX_PSD_LAYERS + 1) as i16, (0, 0, 16, 16));
    assert!(matches!(
        decode_psd_multilayer_rgba8(&bomb_many_layers),
        Err(ExportError::Container(_))
    ));

    // 3. Crafted 4096x4096 PSD with 20 layers (merged is 48 MiB, but total > 1 GiB).
    let bomb_budget = build_crafted_psd_bomb(4096, 4096, 20, (0, 0, 4096, 4096));
    assert!(bomb_budget.len() < 2048);
    assert!(matches!(
        decode_psd_multilayer_rgba8(&bomb_budget),
        Err(ExportError::Container(_))
    ));

    // 4. Crafted 16x16 PSD with a giant 20,000x20,000 layer rectangle (400M pixels).
    let bomb_giant_rect = build_crafted_psd_bomb(16, 16, 1, (0, 0, 20_000, 20_000));
    assert!(matches!(
        decode_psd_multilayer_rgba8(&bomb_giant_rect),
        Err(ExportError::Container(_))
    ));

    // 5. PackBits RLE row containing trailing packets exceeding expected row width.
    let mut decoded_row = Vec::new();
    // Two 2-byte literal runs = 4 bytes decoded, when row width is only 2.
    let overflow_rle = [1u8, 0x11, 0x22, 1u8, 0x33, 0x44];
    assert!(matches!(
        decode_packbits_row(&overflow_rle, 2, &mut decoded_row),
        Err(ExportError::Container(_))
    ));
}
