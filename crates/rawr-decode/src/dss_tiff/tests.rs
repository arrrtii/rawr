use super::header::*;
use super::pixels::linear_srgb_u16_to_rec2020;
use super::*;
use crate::{DecodeChain, DecodedPixels, RawDecoder, StandardImageBackend};
use half::f16;
use rawr_color::{SRGB_TO_REC2020, srgb_to_linear};
use std::fs;
use std::sync::atomic::AtomicU64;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "rawr_dss_tiff_{label}_{}_{}",
            std::process::id(),
            id
        ));
        fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }

    fn join(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[derive(Clone)]
enum TagPayload {
    Short(Vec<u16>),
    Long(Vec<u32>),
    Ascii(Vec<u8>),
}

struct TiffFixture {
    endian: Endian,
    magic: u16,
    tags: Vec<(u16, TagPayload)>,
    strips: Vec<Vec<u8>>,
}

impl TiffFixture {
    fn dss_embedded_rgb16(width: u32, height: u32, rgb16: &[[u16; 3]]) -> Self {
        assert_eq!(rgb16.len(), (width * height) as usize);
        let mut strip = Vec::with_capacity(rgb16.len() * 6);
        for &[r, g, b] in rgb16 {
            strip.extend_from_slice(&r.to_le_bytes());
            strip.extend_from_slice(&g.to_le_bytes());
            strip.extend_from_slice(&b.to_le_bytes());
        }
        Self {
            endian: Endian::Little,
            magic: 42,
            tags: vec![
                (TAG_IMAGE_WIDTH, TagPayload::Long(vec![width])),
                (TAG_IMAGE_LENGTH, TagPayload::Long(vec![height])),
                (TAG_BITS_PER_SAMPLE, TagPayload::Short(vec![16, 16, 16])),
                (TAG_COMPRESSION, TagPayload::Short(vec![1])),
                (TAG_PHOTOMETRIC, TagPayload::Short(vec![2])),
                (
                    TAG_IMAGE_DESCRIPTION,
                    TagPayload::Ascii(b"Picture saved with settings embedded.\0".to_vec()),
                ),
                (TAG_ORIENTATION, TagPayload::Short(vec![1])),
                (TAG_SAMPLES_PER_PIXEL, TagPayload::Short(vec![3])),
                (TAG_ROWS_PER_STRIP, TagPayload::Long(vec![height])),
                (TAG_PLANAR_CONFIG, TagPayload::Short(vec![1])),
                (
                    TAG_SOFTWARE,
                    TagPayload::Ascii(b"DeepSkyStacker 5.1.10\0".to_vec()),
                ),
                (TAG_DSS_SETTINGS_APPLIED, TagPayload::Long(vec![0])),
            ],
            strips: vec![strip],
        }
    }

    fn set_tag(&mut self, tag: u16, payload: TagPayload) {
        if let Some((_, existing)) = self.tags.iter_mut().find(|(t, _)| *t == tag) {
            *existing = payload;
        } else {
            self.tags.push((tag, payload));
        }
    }

    fn remove_tag(&mut self, tag: u16) {
        self.tags.retain(|(t, _)| *t != tag);
    }

    fn encode(&self) -> Vec<u8> {
        let mut all_tags = self.tags.clone();
        let has_strip_offsets = all_tags.iter().any(|(t, _)| *t == TAG_STRIP_OFFSETS);
        let has_strip_counts = all_tags.iter().any(|(t, _)| *t == TAG_STRIP_BYTE_COUNTS);
        if !has_strip_offsets {
            all_tags.push((
                TAG_STRIP_OFFSETS,
                TagPayload::Long(vec![0; self.strips.len()]),
            ));
        }
        if !has_strip_counts {
            let counts = self.strips.iter().map(|s| s.len() as u32).collect();
            all_tags.push((TAG_STRIP_BYTE_COUNTS, TagPayload::Long(counts)));
        }
        all_tags.sort_by_key(|(t, _)| *t);

        let entry_count = all_tags.len() as u16;
        let ifd_offset = 8u32;
        let ifd_size = 2 + (entry_count as usize) * 12 + 4;
        let mut out = Vec::new();

        match self.endian {
            Endian::Little => {
                out.extend_from_slice(b"II");
                out.extend_from_slice(&self.magic.to_le_bytes());
                out.extend_from_slice(&ifd_offset.to_le_bytes());
                out.extend_from_slice(&entry_count.to_le_bytes());
            }
            Endian::Big => {
                out.extend_from_slice(b"MM");
                out.extend_from_slice(&self.magic.to_be_bytes());
                out.extend_from_slice(&ifd_offset.to_be_bytes());
                out.extend_from_slice(&entry_count.to_be_bytes());
            }
        }

        // Reserve IFD table + next-IFD pointer.
        let table_start = out.len();
        out.resize(table_start + ifd_size - 2, 0);

        // Write strip pixel payloads first so we know exact strip offsets.
        let mut strip_offsets = Vec::with_capacity(self.strips.len());
        for strip in &self.strips {
            if out.len() % 2 == 1 {
                out.push(0);
            }
            strip_offsets.push(out.len() as u32);
            out.extend_from_slice(strip);
        }

        // Patch StripOffsets payload if we generated it.
        if !has_strip_offsets
            && let Some((_, payload)) = all_tags.iter_mut().find(|(t, _)| *t == TAG_STRIP_OFFSETS)
        {
            *payload = TagPayload::Long(strip_offsets);
        }

        // Write IFD entries and any out-of-line tag payloads.
        for (idx, (tag, payload)) in all_tags.iter().enumerate() {
            let (ty, count, raw_bytes) = self.serialize_payload(payload);
            let mut val_field = [0u8; 4];
            if raw_bytes.len() <= 4 {
                val_field[..raw_bytes.len()].copy_from_slice(&raw_bytes);
            } else {
                if out.len() % 2 == 1 {
                    out.push(0);
                }
                let off = out.len() as u32;
                out.extend_from_slice(&raw_bytes);
                val_field = self.u32_bytes(off);
            }
            let pos = table_start + idx * 12;
            out[pos..pos + 2].copy_from_slice(&self.u16_bytes(*tag));
            out[pos + 2..pos + 4].copy_from_slice(&self.u16_bytes(ty));
            out[pos + 4..pos + 8].copy_from_slice(&self.u32_bytes(count));
            out[pos + 8..pos + 12].copy_from_slice(&val_field);
        }

        out
    }

    fn u16_bytes(&self, v: u16) -> [u8; 2] {
        match self.endian {
            Endian::Little => v.to_le_bytes(),
            Endian::Big => v.to_be_bytes(),
        }
    }

    fn u32_bytes(&self, v: u32) -> [u8; 4] {
        match self.endian {
            Endian::Little => v.to_le_bytes(),
            Endian::Big => v.to_be_bytes(),
        }
    }

    fn serialize_payload(&self, payload: &TagPayload) -> (u16, u32, Vec<u8>) {
        match payload {
            TagPayload::Short(vals) => {
                let mut bytes = Vec::with_capacity(vals.len() * 2);
                for &v in vals {
                    bytes.extend_from_slice(&self.u16_bytes(v));
                }
                (TYPE_SHORT, vals.len() as u32, bytes)
            }
            TagPayload::Long(vals) => {
                let mut bytes = Vec::with_capacity(vals.len() * 4);
                for &v in vals {
                    bytes.extend_from_slice(&self.u32_bytes(v));
                }
                (TYPE_LONG, vals.len() as u32, bytes)
            }
            TagPayload::Ascii(bytes) => (TYPE_ASCII, bytes.len() as u32, bytes.clone()),
        }
    }
}

fn packbits_literal(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    for chunk in data.chunks(128) {
        out.push((chunk.len() - 1) as u8);
        out.extend_from_slice(chunk);
    }
    out
}

#[test]
fn decodes_dss_5_1_10_embedded_rgb16_linearly_without_transfer_or_f16_quantization() {
    let dir = TempDir::new("exact_linear");
    let path = dir.join("dss_embedded.tif");
    let samples = vec![
        [0, 0, 0],
        [1, 0, 0],
        [2, 0, 0],
        [10, 20, 30],
        [128, 256, 512],
        [2048, 4096, 8192],
        [32768, 16384, 49152],
        [65535, 65535, 65535],
    ];
    let fixture = TiffFixture::dss_embedded_rgb16(4, 2, &samples);
    fs::write(&path, fixture.encode()).unwrap();

    let cancel = AtomicBool::new(false);
    let reader = DssLinearTiffReader::open_if_embedded(&path, &cancel)
        .unwrap()
        .expect("DSS embedded 16-bit RGB TIFF must match");
    assert_eq!(reader.dimensions(), (4, 2));
    assert_eq!(reader.orientation(), Orientation::Normal);
    assert_eq!(reader.software(), "DeepSkyStacker 5.1.10");
    assert_eq!(reader.camera_make(), None);
    assert_eq!(reader.camera_model(), None);

    let (w, h, rgb) = reader.decode(&cancel).unwrap();
    assert_eq!((w, h), (4, 2));
    assert_eq!(rgb.len(), samples.len());

    for (idx, (&[r, g, b], &actual)) in samples.iter().zip(rgb.iter()).enumerate() {
        let expected = SRGB_TO_REC2020.mul_vec([
            f32::from(r) / 65_535.0,
            f32::from(g) / 65_535.0,
            f32::from(b) / 65_535.0,
        ]);
        for c in 0..3 {
            assert!(
                (actual[c] - expected[c]).abs() < 1e-7,
                "pixel {idx} ch {c}: got {} expected {}",
                actual[c],
                expected[c]
            );
        }
    }

    // Confirm dark linear sample [128, 256, 512] was NOT inverse-gamma'd by sRGB (~12.92x dimmer).
    let wrong_srgb = SRGB_TO_REC2020.mul_vec([
        srgb_to_linear(128.0 / 65_535.0),
        srgb_to_linear(256.0 / 65_535.0),
        srgb_to_linear(512.0 / 65_535.0),
    ]);
    assert!(rgb[4][0] > wrong_srgb[0] * 10.0);

    // Exact Software + ImageDescription without private tag 50003 still matches conservatively.
    let mut no_50003 = TiffFixture::dss_embedded_rgb16(4, 2, &samples);
    no_50003.remove_tag(TAG_DSS_SETTINGS_APPLIED);
    let no_50003_path = dir.join("dss_embedded_no_50003.tif");
    fs::write(&no_50003_path, no_50003.encode()).unwrap();
    let (_, _, rgb_no_50003) = decode_dss_embedded_tiff_linear(&no_50003_path, &cancel)
        .unwrap()
        .expect("exact Software + ImageDescription without tag 50003 should match");
    assert_eq!(rgb_no_50003, rgb);
}

#[test]
fn preserves_all_65536_distinct_16bit_codes_while_standard_backend_stays_unchanged() {
    let dir = TempDir::new("distinct_codes");
    let path = dir.join("all_codes.tiff");
    let mut neutral = Vec::with_capacity(65_536);
    for code in 0u16..=u16::MAX {
        neutral.push([code, code, code]);
    }
    let fixture = TiffFixture::dss_embedded_rgb16(256, 256, &neutral);
    fs::write(&path, fixture.encode()).unwrap();

    let cancel = AtomicBool::new(false);
    let (w, h, rgb) = decode_dss_embedded_tiff_linear(&path, &cancel)
        .unwrap()
        .expect("should match DSS embedded TIFF");
    assert_eq!((w, h), (256, 256));
    assert_eq!(rgb.len(), 65_536);

    for k in 1..65_536usize {
        for c in 0..3 {
            assert!(
                rgb[k][c] > rgb[k - 1][c],
                "code collapse at {k} ch {c}: {} <= {}",
                rgb[k][c],
                rgb[k - 1][c]
            );
        }
    }
    assert_eq!(rgb[0], [0.0, 0.0, 0.0]);
    for &ch in &rgb[65_535] {
        assert!((ch - 1.0).abs() < 1e-6);
    }

    // Also verify single-channel ramps preserve all 65,536 distinct codes in f32.
    for ch in 0..3 {
        let mut prev = -1.0f32;
        for code in 0u16..=u16::MAX {
            let mut s = [0u16; 3];
            s[ch] = code;
            let rec = linear_srgb_u16_to_rec2020(s[0], s[1], s[2]);
            assert!(rec[ch] > prev, "single-channel {ch} collapsed at {code}");
            prev = rec[ch];
        }
    }

    // Standard Library/Develop path (DecodeChain / StandardImageBackend) remains unaffected:
    // it still outputs LinearRec2020F16 with sRGB inverse gamma.
    let standard = DecodeChain::new().decode_path(&path).unwrap();
    let DecodedPixels::LinearRec2020F16 { rgba_f16 } = standard.pixels else {
        panic!("expected standard Library/Develop path to stay LinearRec2020F16");
    };
    let mid_idx = 32_768 * 4;
    let std_mid = f16::from_bits(rgba_f16[mid_idx]).to_f32();
    let dss_mid = rgb[32_768][0];
    assert!(
        (dss_mid - 0.5).abs() < 1e-4,
        "DSS linear mid-code should be ~0.5, got {dss_mid}"
    );
    assert!(
        (std_mid - srgb_to_linear(32_768.0 / 65_535.0)).abs() < 1e-3,
        "Standard backend should still apply sRGB transfer, got {std_mid}"
    );
}

#[test]
fn decodes_multistrip_little_and_big_endian_and_packbits_compressed_dss_tiffs() {
    let dir = TempDir::new("layouts");
    let cancel = AtomicBool::new(false);
    let (w, h) = (3u32, 5u32);
    let samples: Vec<[u16; 3]> = (0..(w * h) as u16)
        .map(|i| [i * 1000 + 7, i * 2000 + 13, i * 3000 + 29])
        .collect();

    // 1. Multi-strip (RowsPerStrip = 2 -> 2, 2, 1 rows) in both Little-Endian and Big-Endian.
    for (label, endian) in [("le", Endian::Little), ("be", Endian::Big)] {
        let mut strips = Vec::new();
        for row_chunk in samples.chunks((w * 2) as usize) {
            let mut strip = Vec::with_capacity(row_chunk.len() * 6);
            for &[r, g, b] in row_chunk {
                for v in [r, g, b] {
                    let bytes = match endian {
                        Endian::Little => v.to_le_bytes(),
                        Endian::Big => v.to_be_bytes(),
                    };
                    strip.extend_from_slice(&bytes);
                }
            }
            strips.push(strip);
        }

        let mut fixture = TiffFixture::dss_embedded_rgb16(w, h, &samples);
        fixture.endian = endian;
        fixture.strips = strips;
        fixture.set_tag(TAG_ROWS_PER_STRIP, TagPayload::Short(vec![2]));
        fixture.set_tag(TAG_SAMPLE_FORMAT, TagPayload::Short(vec![1, 1, 1]));
        fixture.set_tag(TAG_MAKE, TagPayload::Ascii(b"Nikon\0".to_vec()));
        fixture.set_tag(TAG_MODEL, TagPayload::Ascii(b"Z 6II\0".to_vec()));
        fixture.set_tag(TAG_ORIENTATION, TagPayload::Short(vec![6]));

        let path = dir.join(&format!("multi_{label}.tif"));
        fs::write(&path, fixture.encode()).unwrap();

        let reader = DssLinearTiffReader::open_if_embedded(&path, &cancel)
            .unwrap()
            .expect("multi-strip DSS TIFF should match");
        assert_eq!(reader.orientation(), Orientation::Rotate90Cw);
        assert_eq!(reader.camera_make(), Some("Nikon"));
        assert_eq!(reader.camera_model(), Some("Z 6II"));

        let (dw, dh, rgb) = reader.decode(&cancel).unwrap();
        assert_eq!((dw, dh), (w, h));
        for (&[r, g, b], &actual) in samples.iter().zip(rgb.iter()) {
            let expected = linear_srgb_u16_to_rec2020(r, g, b);
            for c in 0..3 {
                assert!((actual[c] - expected[c]).abs() < 1e-7);
            }
        }
    }

    // 2. PackBits-compressed DSS 16-bit RGB TIFF exercises the image-rs TiffDecoder fallback.
    let mut raw_le = Vec::with_capacity(samples.len() * 6);
    for &[r, g, b] in &samples {
        raw_le.extend_from_slice(&r.to_le_bytes());
        raw_le.extend_from_slice(&g.to_le_bytes());
        raw_le.extend_from_slice(&b.to_le_bytes());
    }
    let mut packed = TiffFixture::dss_embedded_rgb16(w, h, &samples);
    packed.set_tag(TAG_COMPRESSION, TagPayload::Short(vec![32773]));
    packed.strips = vec![packbits_literal(&raw_le)];
    let packed_path = dir.join("packbits_dss.tif");
    fs::write(&packed_path, packed.encode()).unwrap();

    let (dw, dh, rgb) = decode_dss_embedded_tiff_linear(&packed_path, &cancel)
        .unwrap()
        .expect("PackBits DSS TIFF should match");
    assert_eq!((dw, dh), (w, h));
    for (&[r, g, b], &actual) in samples.iter().zip(rgb.iter()) {
        let expected = linear_srgb_u16_to_rec2020(r, g, b);
        for c in 0..3 {
            assert!((actual[c] - expected[c]).abs() < 1e-7);
        }
    }
}

#[test]
fn conservative_detection_rejects_applied_ordinary_non_rgb16_and_malformed_tiffs() {
    let dir = TempDir::new("rejections");
    let cancel = AtomicBool::new(false);
    let base_pixels = vec![[1000, 2000, 3000]; 4];

    let check_none = |name: &str, bytes: Vec<u8>| {
        let p = dir.join(name);
        fs::write(&p, bytes).unwrap();
        let res = DssLinearTiffReader::open_if_embedded(&p, &cancel).unwrap();
        assert!(res.is_none(), "expected Ok(None) for {name}");
    };

    // 1. DSS with settings applied (standard applied description + 50003=1).
    let mut applied = TiffFixture::dss_embedded_rgb16(2, 2, &base_pixels);
    applied.set_tag(
        TAG_IMAGE_DESCRIPTION,
        TagPayload::Ascii(b"Picture saved with settings applied.\0".to_vec()),
    );
    applied.set_tag(TAG_DSS_SETTINGS_APPLIED, TagPayload::Long(vec![1]));
    check_none("dss_applied.tif", applied.encode());

    // 2. Contradictory tag 50003=1 even if description says embedded.
    let mut contradicting = TiffFixture::dss_embedded_rgb16(2, 2, &base_pixels);
    contradicting.set_tag(TAG_DSS_SETTINGS_APPLIED, TagPayload::Long(vec![1]));
    check_none("dss_tag50003_nonzero.tif", contradicting.encode());

    // 3. Malformed tag 50003 (wrong type / count).
    let mut bad_50003 = TiffFixture::dss_embedded_rgb16(2, 2, &base_pixels);
    bad_50003.set_tag(TAG_DSS_SETTINGS_APPLIED, TagPayload::Long(vec![0, 0]));
    check_none("dss_tag50003_bad_count.tif", bad_50003.encode());

    // 4. Ordinary 16-bit TIFF without Software / Description.
    let mut ordinary = TiffFixture::dss_embedded_rgb16(2, 2, &base_pixels);
    ordinary.remove_tag(TAG_SOFTWARE);
    ordinary.remove_tag(TAG_IMAGE_DESCRIPTION);
    ordinary.remove_tag(TAG_DSS_SETTINGS_APPLIED);
    check_none("ordinary.tif", ordinary.encode());

    // 5. Wrong Software strings.
    for (idx, sw) in [
        "Adobe Photoshop 25.0",
        "Siril 1.2.4",
        "DeepSkyStackerLive 5.1.10",
        "DeepSkyStacker 5.1.10 edited",
        "deepskystacker 5.1.10",
        "Modified with DeepSkyStacker 5.1.10",
    ]
    .iter()
    .enumerate()
    {
        let mut f = TiffFixture::dss_embedded_rgb16(2, 2, &base_pixels);
        let mut b = sw.as_bytes().to_vec();
        b.push(0);
        f.set_tag(TAG_SOFTWARE, TagPayload::Ascii(b));
        check_none(&format!("bad_sw_{idx}.tif"), f.encode());
    }

    // 6. Wrong ImageDescription strings.
    for (idx, desc) in [
        "Picture saved with settings embedded",
        "picture saved with settings embedded.",
        " Picture saved with settings embedded.",
        "Picture saved with settings embedded. ",
        "",
    ]
    .iter()
    .enumerate()
    {
        let mut f = TiffFixture::dss_embedded_rgb16(2, 2, &base_pixels);
        let mut b = desc.as_bytes().to_vec();
        b.push(0);
        f.set_tag(TAG_IMAGE_DESCRIPTION, TagPayload::Ascii(b));
        check_none(&format!("bad_desc_{idx}.tif"), f.encode());
    }

    // 7. 8-bit RGB TIFF with DSS tags.
    let mut rgb8 = TiffFixture::dss_embedded_rgb16(2, 2, &base_pixels);
    rgb8.set_tag(TAG_BITS_PER_SAMPLE, TagPayload::Short(vec![8, 8, 8]));
    check_none("dss_rgb8.tif", rgb8.encode());

    // 8. 16-bit signed integer or IEEE float SampleFormat.
    for (idx, sf) in [2u16, 3u16].iter().enumerate() {
        let mut f = TiffFixture::dss_embedded_rgb16(2, 2, &base_pixels);
        f.set_tag(TAG_SAMPLE_FORMAT, TagPayload::Short(vec![*sf, *sf, *sf]));
        check_none(&format!("bad_sf_{idx}.tif"), f.encode());
    }

    // 9. Grayscale / CFA (SamplesPerPixel=1, Photometric=1) and ExtraSamples (RGBA).
    let mut mono = TiffFixture::dss_embedded_rgb16(2, 2, &base_pixels);
    mono.set_tag(TAG_SAMPLES_PER_PIXEL, TagPayload::Short(vec![1]));
    mono.set_tag(TAG_PHOTOMETRIC, TagPayload::Short(vec![1]));
    mono.set_tag(TAG_BITS_PER_SAMPLE, TagPayload::Short(vec![16]));
    check_none("dss_mono.tif", mono.encode());

    let mut rgba = TiffFixture::dss_embedded_rgb16(2, 2, &base_pixels);
    rgba.set_tag(TAG_EXTRA_SAMPLES, TagPayload::Short(vec![1]));
    check_none("dss_extra_samples.tif", rgba.encode());

    // 10. BigTIFF magic (43).
    let mut bigtiff = TiffFixture::dss_embedded_rgb16(2, 2, &base_pixels);
    bigtiff.magic = 43;
    check_none("bigtiff.tif", bigtiff.encode());

    // 11. Non-TIFF / empty / bogus IFD offset / excessive IFD entry count.
    check_none("empty.tif", Vec::new());
    check_none("png_header.tif", b"\x89PNG\r\n\x1a\n1234".to_vec());
    check_none("bad_ifd_offset.tif", b"II\x2a\x00\xff\xff\xff\x7f".to_vec());
    let mut huge_ifd = b"II\x2a\x00\x08\x00\x00\x00".to_vec();
    huge_ifd.extend_from_slice(&2000u16.to_le_bytes()); // > MAX_IFD_ENTRIES
    check_none("huge_ifd_count.tif", huge_ifd);
}

#[test]
fn enforces_pixel_limits_truncation_checks_and_cancellation_before_allocation() {
    let dir = TempDir::new("bounds");
    let cancel = AtomicBool::new(false);

    // 1. Oversized header (20,000 x 20,000 = 400 MP) with zero pixel payload:
    //    header probes cleanly without allocating pixels, decode fails with Dimensions.
    let mut oversized = TiffFixture::dss_embedded_rgb16(1, 1, &[[0, 0, 0]]);
    oversized.set_tag(TAG_IMAGE_WIDTH, TagPayload::Long(vec![20_000]));
    oversized.set_tag(TAG_IMAGE_LENGTH, TagPayload::Long(vec![20_000]));
    oversized.set_tag(TAG_ROWS_PER_STRIP, TagPayload::Long(vec![20_000]));
    let oversized_path = dir.join("oversized.tif");
    fs::write(&oversized_path, oversized.encode()).unwrap();

    let reader = DssLinearTiffReader::open_if_embedded(&oversized_path, &cancel)
        .unwrap()
        .expect("header probe should succeed so caller can inspect dimensions");
    assert_eq!(reader.dimensions(), (20_000, 20_000));
    let err = reader.decode(&cancel).unwrap_err();
    assert!(
        matches!(
            err,
            DecodeError::DssTiff {
                source: DssTiffError::Dimensions { .. },
                ..
            }
        ),
        "expected Dimensions error, got {err:?}"
    );

    // 2. Truncated pixel strip fails with Truncated before allocating output buffer.
    let mut truncated = TiffFixture::dss_embedded_rgb16(4, 4, &[[10, 20, 30]; 16]);
    truncated.strips = vec![vec![0u8; 12]]; // needs 4 * 4 * 6 = 96 bytes
    let trunc_path = dir.join("truncated.tif");
    fs::write(&trunc_path, truncated.encode()).unwrap();
    let err = decode_dss_embedded_tiff_linear(&trunc_path, &cancel).unwrap_err();
    assert!(
        matches!(
            err,
            DecodeError::DssTiff {
                source: DssTiffError::Truncated,
                ..
            }
        ),
        "expected Truncated error, got {err:?}"
    );

    // 3. Invalid RowsPerStrip = 0 returns typed Layout error.
    let mut bad_rps = TiffFixture::dss_embedded_rgb16(2, 2, &[[1, 2, 3]; 4]);
    bad_rps.set_tag(TAG_ROWS_PER_STRIP, TagPayload::Long(vec![0]));
    let bad_rps_path = dir.join("zero_rps.tif");
    fs::write(&bad_rps_path, bad_rps.encode()).unwrap();
    let err = decode_dss_embedded_tiff_linear(&bad_rps_path, &cancel).unwrap_err();
    assert!(
        matches!(
            err,
            DecodeError::DssTiff {
                source: DssTiffError::Layout(_),
                ..
            }
        ),
        "expected Layout error, got {err:?}"
    );

    // 4. Cancellation aborts both open and decode promptly.
    let valid_path = dir.join("valid.tif");
    fs::write(
        &valid_path,
        TiffFixture::dss_embedded_rgb16(2, 2, &[[100, 200, 300]; 4]).encode(),
    )
    .unwrap();
    let stopped = AtomicBool::new(true);
    assert!(matches!(
        DssLinearTiffReader::open_if_embedded(&valid_path, &stopped),
        Err(DecodeError::DssTiff {
            source: DssTiffError::Cancelled,
            ..
        })
    ));
    let reader = DssLinearTiffReader::open_if_embedded(&valid_path, &cancel)
        .unwrap()
        .unwrap();
    assert!(matches!(
        reader.decode(&stopped),
        Err(DecodeError::DssTiff {
            source: DssTiffError::Cancelled,
            ..
        })
    ));

    // 5. Missing file returns typed Io error.
    let missing = dir.join("missing.tif");
    assert!(matches!(
        DssLinearTiffReader::open_if_embedded(&missing, &cancel),
        Err(DecodeError::DssTiff {
            source: DssTiffError::Io(_),
            ..
        })
    ));

    // 6. StandardImageBackend still decodes ordinary applied DSS TIFF normally.
    let mut applied = TiffFixture::dss_embedded_rgb16(2, 2, &[[32768; 3]; 4]);
    applied.set_tag(
        TAG_IMAGE_DESCRIPTION,
        TagPayload::Ascii(b"Picture saved with settings applied.\0".to_vec()),
    );
    applied.set_tag(TAG_DSS_SETTINGS_APPLIED, TagPayload::Long(vec![1]));
    let applied_path = dir.join("applied_std.tif");
    fs::write(&applied_path, applied.encode()).unwrap();
    assert!(
        DssLinearTiffReader::open_if_embedded(&applied_path, &cancel)
            .unwrap()
            .is_none()
    );
    let std_img = StandardImageBackend.decode(&applied_path).unwrap();
    assert_eq!((std_img.width, std_img.height), (2, 2));
}

#[test]
fn dss_software_matcher_is_conservative_and_exact() {
    assert!(is_dss_software("DeepSkyStacker"));
    assert!(is_dss_software("DeepSkyStacker 5.1.10"));
    assert!(is_dss_software("DeepSkyStacker 4.2.6"));
    assert!(is_dss_software("DeepSkyStacker 6.1.0.1"));
    assert!(is_dss_software("DeepSkyStacker 5.1.8 Beta 1"));
    assert!(is_dss_software("DeepSkyStacker 5.1.8 RC 2"));

    assert!(!is_dss_software("DeepSkyStacker "));
    assert!(!is_dss_software("DeepSkyStacker 5"));
    assert!(!is_dss_software("DeepSkyStacker 5.1.10 Beta"));
    assert!(!is_dss_software("DeepSkyStacker 5.1.10 edited"));
    assert!(!is_dss_software("DeepSkyStackerLive 5.1.10"));
    assert!(!is_dss_software("deepskystacker 5.1.10"));
    assert!(!is_dss_software("Adobe Photoshop"));
    assert!(!is_dss_software(""));
}
