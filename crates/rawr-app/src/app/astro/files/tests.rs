use super::{
    super::{
        Action, Output, RawrApp, Saved, Session, View,
        prompts::Dialog,
        recipe::{Mode, Recipe},
        run_batch,
    },
    tiff,
};
use crate::{app::tests::test_app, i18n::tr, theme};
use egui::{Context, Event, Modifiers, PointerButton, Pos2, RawInput, Rect, Shape, vec2};
use image::{DynamicImage, ImageDecoder};
use rawr_color::{OutputColorSpace, SRGB_TO_REC2020, srgb_to_linear};
use rawr_merge::LinearFrame;
use std::{
    fs,
    io::{self, Cursor, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

const W: u32 = 128;
const H: u32 = 96;

fn synthetic_lights(dir: &Path) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    for frame in 0..3 {
        let path = dir.join(format!("sky{frame}.fits"));
        let mut pixels = vec![[0.012, 0.010, 0.015]; (W * H) as usize];
        // Smooth linear gradient across the frame to exercise subtle 16-bit steps.
        for y in 0..H as usize {
            for x in 0..W as usize {
                let ramp = (x as f32 / W as f32) * 0.25 + (y as f32 / H as f32) * 0.15;
                pixels[y * W as usize + x] =
                    [0.01 + ramp * 0.9, 0.01 + ramp * 0.7, 0.015 + ramp * 1.1];
            }
        }
        // Synthetic bright HDR stars (> 1.0) and warm/cool stars.
        for (cx, cy, color) in [
            (30usize, 24usize, [2.4f32, 1.8, 1.1]),
            (72, 40, [0.35, 0.55, 1.4]),
            (96, 62, [0.85, 0.12, 0.04]),
        ] {
            for yy in cy.saturating_sub(4)..=(cy + 4).min(H as usize - 1) {
                for xx in cx.saturating_sub(4)..=(cx + 4).min(W as usize - 1) {
                    let d2 = (xx.abs_diff(cx).pow(2) + yy.abs_diff(cy).pow(2)) as f32;
                    let w = (-d2 / 2.5).exp();
                    let px = &mut pixels[yy * W as usize + xx];
                    for c in 0..3 {
                        px[c] += color[c] * w;
                    }
                }
            }
        }
        let mut file = fs::File::create(&path).unwrap();
        rawr_decode::write_fits_linear(&mut file, W, H, &pixels, &AtomicBool::new(false)).unwrap();
        paths.push(path);
    }
    paths
}

fn wait(s: &mut Session, ctx: &Context) -> Option<Saved> {
    let until = Instant::now() + Duration::from_secs(60);
    loop {
        let saved = s.poll();
        s.pump(ctx);
        if saved.is_some() || s.error.is_some() || (s.saving.is_none() && !s.solving && s.current())
        {
            return saved;
        }
        assert!(Instant::now() < until, "Astro job timed out");
        std::thread::sleep(Duration::from_millis(8));
    }
}

fn save(s: &mut Session, ctx: &Context, kind: Output) -> PathBuf {
    s.save(kind);
    assert_eq!(s.saving, Some(kind));
    let saved = wait(s, ctx).unwrap_or_else(|| panic!("{:?}", s.error));
    assert!(saved.warning.is_none(), "{:?}", saved.warning);
    assert_eq!(saved.headroom, 0.);
    saved.path
}

fn decode_rgb16_tiff(bytes: &[u8]) -> (u32, u32, Vec<u16>, Option<Vec<u8>>) {
    let mut decoder = image::codecs::tiff::TiffDecoder::new(Cursor::new(bytes)).unwrap();
    let (w, h) = decoder.dimensions();
    assert_eq!(decoder.color_type(), image::ColorType::Rgb16);
    let icc = decoder.icc_profile().unwrap();
    let rgb16 = DynamicImage::from_decoder(decoder)
        .unwrap()
        .into_rgb16()
        .into_raw();
    (w, h, rgb16, icc)
}

fn assert_srgb_profile(actual: &[u8]) {
    let expected = OutputColorSpace::Srgb.encode_icc_bytes().unwrap();
    // Independent moxcms encodes include the creation time at bytes 24..36.
    // Compare every other byte, including the complete tag directory and data.
    assert_eq!(&actual[..24], &expected[..24]);
    assert_eq!(&actual[36..], &expected[36..]);
}

fn assert_ascending_ifd_tags(bytes: &[u8], expect_icc: bool) {
    assert_eq!(&bytes[0..4], b"II\x2A\x00");
    let ifd0_off = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    let count = u16::from_le_bytes(bytes[ifd0_off..ifd0_off + 2].try_into().unwrap()) as usize;
    let mut prev = 0u16;
    let mut saw_icc = false;
    let mut saw_sample_format = false;
    for i in 0..count {
        let pos = ifd0_off + 2 + i * 12;
        let tag = u16::from_le_bytes(bytes[pos..pos + 2].try_into().unwrap());
        assert!(tag > prev, "TIFF IFD tags must be strictly ascending");
        prev = tag;
        match tag {
            339 => saw_sample_format = true,
            34_675 => saw_icc = true,
            _ => {}
        }
    }
    assert!(saw_sample_format);
    assert_eq!(saw_icc, expect_icc);
}

#[test]
fn srgb16_tiff_round_trip_preserves_16bit_precision_icc_and_color_math() {
    let stop = AtomicBool::new(false);
    let icc = tiff::encode_srgb_icc().unwrap();
    assert_srgb_profile(&icc);

    // Single-strip synthetic frame with edge cases and sub-8-bit 16-bit ramp steps.
    let mut pixels = vec![
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        [-0.25, -0.05, 0.0],
        [3.5, 2.0, 1.2],
        [f32::MAX, 0.0, 0.0],
        [0.85, 0.05, 0.02], // saturated Rec.2020 color outside sRGB gamut
    ];
    // 10 consecutive sRGB steps spaced by 4 u16 counts (~1/64 of an 8-bit step).
    for step in 0..10u16 {
        let target_srgb = f32::from(20_000 + step * 4) / 65_535.0;
        let lin_srgb = [srgb_to_linear(target_srgb); 3];
        pixels.push(SRGB_TO_REC2020.mul_vec(lin_srgb));
    }
    let frame = LinearFrame {
        width: 4,
        height: 4,
        rgb: pixels,
    };

    let mut bytes = Vec::new();
    tiff::write_srgb16_tiff(&mut bytes, &frame, Some(&icc), &stop).unwrap();
    assert_ascending_ifd_tags(&bytes, true);

    let (w, h, rgb16, embedded_icc) = decode_rgb16_tiff(&bytes);
    assert_eq!((w, h), (4, 4));
    assert_eq!(embedded_icc.as_deref(), Some(icc.as_slice()));

    for (idx, (&src, dst)) in frame
        .rgb
        .iter()
        .zip(rgb16.as_chunks::<3>().0.iter())
        .enumerate()
    {
        let expected = tiff::rec2020_to_srgb_u16(src).unwrap();
        assert_eq!(dst, &expected, "pixel {idx} mismatch");
    }
    // Verify clamping & finite extremes.
    assert_eq!(&rgb16[0..3], &[0, 0, 0]);
    assert_eq!(&rgb16[3..6], &[65_535, 65_535, 65_535]);
    // Clip only after conversion. The negative red and green components in
    // Rec.2020 still produce a small positive blue component in sRGB.
    assert_eq!(&rgb16[6..8], &[0, 0]);
    assert!(rgb16[8].abs_diff(6358) <= 1);
    assert_eq!(&rgb16[9..12], &[65_535, 65_535, 65_535]);
    assert_eq!(&rgb16[12..15], &[65_535, 0, 0]);

    // Verify no 8-bit round-trip: every 4-count step in the 16-bit ramp stays strictly distinct.
    let ramp: Vec<u16> = rgb16[18..]
        .as_chunks::<3>()
        .0
        .iter()
        .map(|p| p[0])
        .collect();
    assert_eq!(ramp.len(), 10);
    for (step, &val) in ramp.iter().enumerate() {
        let expected = 20_000 + step as u16 * 4;
        assert!(
            val.abs_diff(expected) <= 1,
            "16-bit ramp lost precision at step {step}: got {val}, expected {expected}"
        );
    }
    assert!(
        ramp.windows(2).all(|w| w[1] > w[0]),
        "16-bit ramp collapsed into duplicate 8-bit buckets: {ramp:?}"
    );

    // Multi-strip synthetic frame (> 256 KiB payload) exercises out-of-line strip tables.
    let multi = LinearFrame {
        width: 320,
        height: 200,
        rgb: (0..(320 * 200))
            .map(|i| {
                let t = (i % 1024) as f32 / 1023.0;
                [t * 0.5, t * 0.3, t * 0.7]
            })
            .collect(),
    };
    let mut multi_bytes = Vec::new();
    tiff::write_srgb16_tiff(&mut multi_bytes, &multi, Some(&icc), &stop).unwrap();
    assert_ascending_ifd_tags(&multi_bytes, true);
    let (mw, mh, mrgb16, micc) = decode_rgb16_tiff(&multi_bytes);
    assert_eq!((mw, mh), (320, 200));
    assert_eq!(micc.as_deref(), Some(icc.as_slice()));
    for idx in [0usize, 1023, 320 * 100 + 17, 320 * 200 - 1] {
        let expected = tiff::rec2020_to_srgb_u16(multi.rgb[idx]).unwrap();
        assert_eq!(&mrgb16[idx * 3..idx * 3 + 3], &expected);
    }
}

struct FailingWriter {
    fail_after: usize,
    written: usize,
}

impl Write for FailingWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.written >= self.fail_after {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "simulated disk error",
            ));
        }
        let allow = buf.len().min(self.fail_after - self.written);
        self.written += allow;
        Ok(allow)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct CancelOnWrite<'a> {
    stop: &'a AtomicBool,
    trigger_after: usize,
    written: usize,
}

impl Write for CancelOnWrite<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.written += buf.len();
        if self.written >= self.trigger_after {
            self.stop.store(true, Ordering::Release);
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn tiff_writer_fails_closed_on_invalid_inputs_non_finite_overflow_cancel_and_io_error() {
    let stop = AtomicBool::new(false);
    let mut out = Vec::new();

    // Zero dimensions.
    let zero = LinearFrame::zeros(0, 4);
    assert_eq!(
        tiff::write_srgb16_tiff(&mut out, &zero, None, &stop)
            .unwrap_err()
            .kind(),
        io::ErrorKind::InvalidInput
    );
    assert!(out.is_empty());

    // Mismatched buffer length.
    let bad_len = LinearFrame {
        width: 4,
        height: 4,
        rgb: vec![[0.1; 3]; 12],
    };
    assert_eq!(
        tiff::write_srgb16_tiff(&mut out, &bad_len, None, &stop)
            .unwrap_err()
            .kind(),
        io::ErrorKind::InvalidInput
    );
    assert!(out.is_empty());

    // Non-finite pixels (NaN, +Inf, -Inf) fail closed.
    for bad in [
        [f32::NAN, 0.2, 0.3],
        [0.2, f32::INFINITY, 0.3],
        [0.2, 0.3, f32::NEG_INFINITY],
    ] {
        let frame = LinearFrame {
            width: 2,
            height: 1,
            rgb: vec![[0.2, 0.2, 0.2], bad],
        };
        out.clear();
        let err = tiff::write_srgb16_tiff(&mut out, &frame, None, &stop).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    // Classic 4 GiB TIFF size limit rejected up front with zero huge allocation.
    assert_eq!(
        tiff::build_header(30_000, 30_000, None).unwrap_err().kind(),
        io::ErrorKind::InvalidInput
    );
    assert_eq!(
        tiff::build_header(u32::MAX, 2, None).unwrap_err().kind(),
        io::ErrorKind::InvalidInput
    );

    // Pre-cancelled write produces zero bytes.
    let cancelled = AtomicBool::new(true);
    let small = LinearFrame {
        width: 4,
        height: 4,
        rgb: vec![[0.1; 3]; 16],
    };
    out.clear();
    assert!(tiff::write_srgb16_tiff(&mut out, &small, None, &cancelled).is_err());
    assert!(out.is_empty());

    // Mid-stream cancellation stops between chunks (> 65,536 pixels).
    let multi_chunk = LinearFrame {
        width: 300,
        height: 250,
        rgb: vec![[0.15, 0.2, 0.25]; 300 * 250],
    };
    let mid_stop = AtomicBool::new(false);
    let mut cancel_writer = CancelOnWrite {
        stop: &mid_stop,
        trigger_after: 1024,
        written: 0,
    };
    assert!(tiff::write_srgb16_tiff(&mut cancel_writer, &multi_chunk, None, &mid_stop).is_err());
    assert!(cancel_writer.written < multi_chunk.rgb.len() * 6);

    // Underlying I/O error propagates cleanly.
    let mut fail_writer = FailingWriter {
        fail_after: 32,
        written: 0,
    };
    let io_err = tiff::write_srgb16_tiff(&mut fail_writer, &small, None, &stop).unwrap_err();
    assert_eq!(io_err.kind(), io::ErrorKind::PermissionDenied);
}

#[test]
fn deep_stretch_histogram_setup_master_and_detail_match_cli() {
    test_app("astro_stretch_proof", |app, root| {
        let ctx = Context::default();
        let paths = synthetic_lights(root);
        let mut s = Session::new(app, vec![paths[0].clone()]);
        s.start(app, &ctx, None);
        wait(&mut s, &ctx);
        let before = save(&mut s, &ctx, Output::Master);
        s.recipe.settings.deep.enabled = true;
        s.recipe.settings.deep.tint = -0.15;
        s.recipe.settings.deep.smoothing = 0.62;
        s.recipe.settings.deep.structure = 0.75;
        s.recipe.settings.deep.walking_noise = 0.64;
        s.recipe.settings.deep.walking_angle = Some(-25.);
        s.recipe.settings.deep.sky_denoise = 0.78;
        s.recipe.settings.deep.fine_detail = 0.72;
        wait(&mut s, &ctx);
        let h = s.preview.as_ref().unwrap().histogram.as_ref().unwrap();
        assert!(h.iter().all(|row| row.iter().sum::<u32>() == W * H));
        let after = save(&mut s, &ctx, Output::Master);
        assert_eq!(fs::read(before).unwrap(), fs::read(after).unwrap());
        let edited = save(&mut s, &ctx, Output::Fits);
        let bytes = fs::read(&edited).unwrap();
        let history = String::from_utf8_lossy(&bytes[..2880]);
        assert!(history.contains("Deep sky stretch") && !history.contains("Asinh stretch"));
        assert!(history.contains("Walking noise requested 0.6400, direction -25.00 deg CW"));
        assert!(history.contains("Sky denoise 0.7800"));
        assert!(history.contains("Fine detail 0.7200"));
        let project = save(&mut s, &ctx, Output::Setup);
        let proof = save(&mut s, &ctx, Output::Detail([30, 42]));
        let rgb = image::open(&proof).unwrap();
        assert_eq!((rgb.width(), rgb.height()), (2 * W, 2 * H));
        assert!(rgb.as_rgb16().is_some());
        let replay = |mode: &str, x: &str| {
            run_batch(
                [
                    mode.into(),
                    x.into(),
                    "42".into(),
                    project.clone().into_os_string(),
                    paths[0].clone().into_os_string(),
                ]
                .into_iter(),
            )
        };
        assert!(replay("detail", "NaN").is_err());
        assert!(replay("detail", "128").is_err());
        assert_eq!(image::open(replay("detail", "30").unwrap()).unwrap(), rgb);
        assert!(replay("crop", "128").is_err());
        let native = image::open(replay("crop", "30").unwrap()).unwrap();
        let tiff = image::open(save(&mut s, &ctx, Output::Tiff)).unwrap();
        assert_eq!(native.as_rgb16().unwrap().dimensions(), (W, H));
        assert_eq!(native, tiff);
    });
}

#[test]
fn astro_tiff_export_matches_edited_pixels_excludes_screen_stretch_and_cli_replays() {
    test_app("astro_tiff_roundtrip", |app, folder| {
        let ctx = Context::default();
        let paths = synthetic_lights(folder);
        let original = fs::read(&paths[0]).unwrap();

        let mut s = Session::new(app, paths.clone());
        s.recipe.stack.mode = Mode::Deep;
        s.recipe.stack.align = false;
        s.start(app, &ctx, None);
        wait(&mut s, &ctx);
        assert!(s.current(), "{:?}", s.error);

        // Apply edits and enable screen-only auto-stretch.
        s.recipe.settings.stretch = 0.35;
        s.recipe.sky_ev = 0.4;
        s.auto_stretch = true;
        wait(&mut s, &ctx);
        assert!(s.current(), "{:?}", s.error);

        let edited_fits = save(&mut s, &ctx, Output::Fits);
        let tiff_with_screen_stretch = save(&mut s, &ctx, Output::Tiff);
        assert!(tiff_with_screen_stretch.ends_with("sky0_Astro.tif"));

        // Turning screen-only auto-stretch off must produce identical TIFF samples,
        // and must allocate a fresh filename without overwriting sky0_Astro.tif.
        s.auto_stretch = false;
        wait(&mut s, &ctx);
        let tiff_without_screen_stretch = save(&mut s, &ctx, Output::Tiff);
        assert!(tiff_without_screen_stretch.ends_with("sky0_Astro_2.tif"));

        let first_bytes = fs::read(&tiff_with_screen_stretch).unwrap();
        let second_bytes = fs::read(&tiff_without_screen_stretch).unwrap();

        // Verify 16-bit TIFF pixels match edited full-resolution FITS pixels through
        // REC2020_TO_SRGB + linear_to_srgb, and verify embedded sRGB ICC profile.
        let (fw, fh, fits_pixels) =
            rawr_decode::decode_fits_linear(&edited_fits, &AtomicBool::new(false)).unwrap();
        let (tw, th, tiff_rgb16, embedded_icc) = decode_rgb16_tiff(&first_bytes);
        assert_eq!((tw, th), (fw, fh));
        assert_srgb_profile(embedded_icc.as_deref().unwrap());
        let assert_same_render = |bytes: &[u8]| {
            let (width, height, samples, profile) = decode_rgb16_tiff(bytes);
            assert_eq!((width, height), (tw, th));
            assert_eq!(samples, tiff_rgb16);
            assert_srgb_profile(profile.as_deref().unwrap());
        };
        assert_same_render(&second_bytes);
        for (idx, (&linear_px, srgb16_px)) in fits_pixels
            .iter()
            .zip(tiff_rgb16.as_chunks::<3>().0.iter())
            .enumerate()
        {
            let expected = tiff::rec2020_to_srgb_u16(linear_px).unwrap();
            assert_eq!(srgb16_px, &expected, "mismatch at pixel {idx}");
        }

        // Verify RAWr's standard decode chain decodes the saved TIFF cleanly.
        let decoded = rawr_decode::DecodeChain::new()
            .decode_path(&tiff_with_screen_stretch)
            .unwrap();
        assert_eq!((decoded.width, decoded.height), (W, H));

        // Verify --astro-batch tiff replays identically and --help advertises tiff.
        let help = run_batch(["--help".into()].into_iter()).unwrap();
        assert!(help.contains("tiff"));
        let setup = save(&mut s, &ctx, Output::Setup);
        let args = vec![
            "tiff".into(),
            setup.into_os_string(),
            paths[2].clone().into_os_string(),
            paths[1].clone().into_os_string(),
            paths[0].clone().into_os_string(),
        ];
        assert!(run_batch(args[..4].iter().cloned()).is_err());
        let batch_path = PathBuf::from(run_batch(args.into_iter()).unwrap());
        assert!(batch_path.ends_with("sky0_Astro_3.tif"));
        assert_same_render(&fs::read(&batch_path).unwrap());

        // Existing sidecar collision skips slot _4 without overwriting it.
        let blocked_sidecar = folder.join("sky0_Astro_4.rawr.json");
        fs::write(&blocked_sidecar, b"{}").unwrap();
        let skipped = save(&mut s, &ctx, Output::Tiff);
        assert!(skipped.ends_with("sky0_Astro_5.tif"));
        assert_eq!(fs::read(&blocked_sidecar).unwrap(), b"{}");

        // Source modified after inspection fails closed without creating a new TIFF.
        fs::write(&paths[1], b"tampered").unwrap();
        s.save(Output::Tiff);
        assert!(wait(&mut s, &ctx).is_none());
        assert!(s.error.is_some());
        assert!(!folder.join("sky0_Astro_6.tif").exists());

        // Reference original stayed intact throughout.
        assert_eq!(fs::read(&paths[0]).unwrap(), original);
    });
}

#[test]
fn tiff_save_fails_closed_on_missing_frame_and_pre_cancellation() {
    test_app("astro_tiff_save_guards", |_app, folder| {
        let paths = synthetic_lights(folder);
        let recipe = Recipe::new(paths.len(), 0);
        let stop = AtomicBool::new(false);
        let (scan, _) = super::super::scan::Scan::read(paths, &recipe, &stop, |_| {}).unwrap();

        // Missing full-resolution frame fails cleanly without creating any output file.
        assert!(super::save(&scan, &recipe, Output::Tiff, None, None, &stop).is_err());
        assert!(!folder.join("sky0_Astro.tif").exists());

        // Pre-set cancellation flag aborts cleanly before creating any output file.
        let cancelled = AtomicBool::new(true);
        let frame = LinearFrame::zeros(4, 4);
        let info = rawr_decode::FitsOutput::default();
        assert!(
            super::save(
                &scan,
                &recipe,
                Output::Tiff,
                Some((&frame, &info)),
                None,
                &cancelled,
            )
            .is_err()
        );
        assert!(!folder.join("sky0_Astro.tif").exists());
    });
}

fn locate(output: &egui::FullOutput, title: &str) -> Option<Pos2> {
    output.shapes.iter().rev().find_map(|s| {
        let Shape::Text(t) = &s.shape else {
            return None;
        };
        let p = t.galley.rect.center() + t.pos.to_vec2();
        (t.galley.text() == tr(title) && s.clip_rect.contains(p)).then_some(p)
    })
}

fn click_panel(ctx: &Context, s: &mut Session, label: &str) -> Action {
    let size = vec2(1400., 800.);
    let mut run = |events| {
        let mut action = Action::Idle;
        let mut output = ctx.run_ui(
            RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)),
                events,
                ..Default::default()
            },
            |ui| {
                action = s.panel(ui);
            },
        );
        output.textures_delta.clear();
        (action, output)
    };
    run(vec![]);
    let (_, out) = run(vec![]);
    let pos = locate(&out, label).unwrap_or_else(|| panic!("missing panel button {label}"));
    let btn = |pressed| Event::PointerButton {
        pos,
        button: PointerButton::Primary,
        pressed,
        modifiers: Modifiers::NONE,
    };
    run(vec![Event::PointerMoved(pos), btn(true)]);
    run(vec![btn(false)]).0
}

fn click_dialog(app: &mut RawrApp, ctx: &Context, label: &str) {
    let size = vec2(1400., 800.);
    let run = |app: &mut RawrApp, events| {
        let mut output = ctx.run_ui(
            RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)),
                events,
                ..Default::default()
            },
            |ui| app.astro_dialog(ui.ctx()),
        );
        output.textures_delta.clear();
        output
    };
    run(app, vec![]);
    let out = run(app, vec![]);
    let pos = locate(&out, label).unwrap_or_else(|| panic!("missing dialog button {label}"));
    let btn = |pressed| Event::PointerButton {
        pos,
        button: PointerButton::Primary,
        pressed,
        modifiers: Modifiers::NONE,
    };
    run(app, vec![Event::PointerMoved(pos), btn(true)]);
    run(app, vec![btn(false)]);
}

#[test]
fn output_actions_and_export_prompt_route_save_16bit_tiff() {
    test_app("astro_tiff_ui", |app, folder| {
        let ctx = Context::default();
        theme::apply_darkroom_theme(&ctx);
        let paths = synthetic_lights(folder);
        let mut s = Session::new(app, paths);
        s.recipe = Recipe::new(3, 0);
        s.recipe.stack.mode = Mode::Deep;
        s.recipe.stack.align = false;
        s.start(app, &ctx, None);
        wait(&mut s, &ctx);
        assert!(s.current(), "{:?}", s.error);

        // Toolbar action routes to Output::Tiff when Result is ready.
        assert!(matches!(
            click_panel(&ctx, &mut s, "Save 16-bit TIFF"),
            Action::Save(Output::Tiff)
        ));

        // Switching away from Result disables saving Output::Tiff.
        s.view = View::Source;
        wait(&mut s, &ctx);
        assert!(!s.result_ready());
        s.save(Output::Tiff);
        assert!(s.saving.is_none());

        // Export prompt routes "Save 16-bit TIFF" to Session::save(Output::Tiff).
        s.view = View::Result;
        wait(&mut s, &ctx);
        assert!(s.result_ready());
        app.astro.session = Some(Box::new(s));
        app.astro.dialog = Some(Dialog::Export);
        click_dialog(app, &ctx, "Save 16-bit TIFF");
        assert!(!app.astro.dialog_open());
        let session = app.astro.session.as_mut().unwrap();
        assert_eq!(session.saving, Some(Output::Tiff));
        let path = wait(session, &ctx).unwrap().path;
        assert!(path.ends_with("sky0_Astro.tif"));
    });
}
