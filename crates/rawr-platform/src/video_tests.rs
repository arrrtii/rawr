use super::*;
use std::path::PathBuf;

#[test]
fn parses_4k_hevc_ffprobe_json() {
    let json = r#"{
        "streams": [
            {
                "index": 0,
                "codec_name": "hevc",
                "codec_type": "video",
                "width": 3840,
                "height": 2160,
                "r_frame_rate": "24000/1001",
                "avg_frame_rate": "24000/1001",
                "duration": "125.417000"
            },
            {
                "index": 1,
                "codec_name": "aac",
                "codec_type": "audio"
            }
        ],
        "format": {
            "filename": "A001_C001.MOV",
            "duration": "125.417000"
        }
    }"#;

    let info = parse_ffprobe_json(json).expect("should parse valid ffprobe JSON");
    assert_eq!(info.width, 3840);
    assert_eq!(info.height, 2160);
    assert_eq!(info.codec, "hevc");
    assert!((info.duration_sec - 125.417).abs() < 1e-6);
    assert!((info.fps - (24000.0_f32 / 1001.0_f32)).abs() < 1e-4);
}

#[test]
fn ffprobe_json_falls_back_to_r_frame_rate_and_rejects_invalid_inputs() {
    let fallback_json = r#"{
        "streams": [
            {
                "codec_type": "video",
                "codec_name": "h264",
                "width": 1920,
                "height": 1080,
                "avg_frame_rate": "0/0",
                "r_frame_rate": "60000/1001",
                "duration": "10.5"
            }
        ]
    }"#;
    let info = parse_ffprobe_json(fallback_json).expect("should fall back to r_frame_rate");
    assert!((info.fps - (60000.0_f32 / 1001.0_f32)).abs() < 1e-3);
    assert!((info.duration_sec - 10.5).abs() < 1e-6);

    assert!(parse_ffprobe_json("{ not json").is_err());
    assert!(parse_ffprobe_json(r#"{"format": {"duration": "10.0"}}"#).is_err());
    assert!(
        parse_ffprobe_json(r#"{"streams": [{"codec_type": "audio", "codec_name": "aac"}]}"#)
            .is_err()
    );
    assert!(
        parse_ffprobe_json(r#"{"streams": [{"codec_type": "video", "width": 0, "height": 1080}]}"#)
            .is_err()
    );
}

#[test]
fn escapes_ffmpeg_filter_path_for_windows_colons_spaces_and_quotes() {
    let win_path = Path::new(r"C:\Users\O'Brien\My LUTs\Kodak 2383:v2.cube");
    let escaped = escape_ffmpeg_filter_path(win_path);
    assert_eq!(
        escaped,
        r"C\:\\Users\\O'\\\''Brien\\My LUTs\\Kodak 2383\:v2.cube"
    );

    let unix_path = Path::new("/Volumes/Edit Drive/LUTs/film_grade.cube");
    assert_eq!(
        escape_ffmpeg_filter_path(unix_path),
        "/Volumes/Edit Drive/LUTs/film_grade.cube"
    );
}

#[test]
fn computes_scaled_even_dimensions_preserving_aspect_ratio() {
    assert_eq!(
        compute_scaled_even_dimensions(3840, 2160, 1280),
        (1280, 720)
    );
    assert_eq!(compute_scaled_even_dimensions(1080, 1920, 640), (360, 640));
    // Enforces minimum max_dim of 64 and even dimensions.
    let (w, h) = compute_scaled_even_dimensions(1920, 1080, 16);
    assert_eq!((w, h), (64, 36));
    assert_eq!(w % 2, 0);
    assert_eq!(h % 2, 0);
    // Does not upscale small sources, but still snaps odd dimensions to even.
    assert_eq!(compute_scaled_even_dimensions(641, 481, 1920), (640, 480));
}

#[test]
fn video_operations_return_not_found_for_missing_files() {
    let missing = std::env::temp_dir().join(format!(
        "rawr_platform_missing_video_{}.mp4",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&missing);

    match probe_video(&missing) {
        Err(PlatformError::Io(err)) => assert_eq!(err.kind(), std::io::ErrorKind::NotFound),
        other => panic!("expected Io(NotFound) from probe_video, got {other:?}"),
    }

    match extract_video_frame_rgba(&missing, 1.5, 640) {
        Err(PlatformError::Io(err)) => assert_eq!(err.kind(), std::io::ErrorKind::NotFound),
        other => panic!("expected Io(NotFound) from extract_video_frame_rgba, got {other:?}"),
    }

    let out_still = std::env::temp_dir().join("rawr_unused_still.png");
    match capture_video_still(&missing, 1.5, &out_still) {
        Err(PlatformError::Io(err)) => assert_eq!(err.kind(), std::io::ErrorKind::NotFound),
        other => panic!("expected Io(NotFound) from capture_video_still, got {other:?}"),
    }

    let out_mp4 = std::env::temp_dir().join("rawr_unused_export.mp4");
    match export_trimmed_graded_video(&missing, 0.0, Some(5.0), None, &out_mp4) {
        Err(PlatformError::Io(err)) => assert_eq!(err.kind(), std::io::ErrorKind::NotFound),
        other => {
            panic!("expected Io(NotFound) from export_trimmed_graded_video, got {other:?}")
        }
    }
}

#[test]
fn builds_expected_export_args_with_trim_and_lut() {
    let input = PathBuf::from(r"C:\Clips\input.mov");
    let lut = PathBuf::from(r"C:\LUTs\cine look.cube");
    let out = PathBuf::from(r"C:\Exports\graded.mp4");

    let args = build_export_video_args(&input, 2.5, Some(10.0), Some(&lut), &out)
        .expect("should build export args");
    let strings: Vec<String> = args
        .iter()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();

    assert!(strings.contains(&"-ss".to_owned()));
    assert!(strings.contains(&"2.500000".to_owned()));
    assert!(strings.contains(&"-t".to_owned()));
    assert!(strings.contains(&"7.500000".to_owned()));
    assert!(strings.contains(&r"lut3d=file='C\:\\LUTs\\cine look.cube'".to_owned()));
    assert!(strings.contains(&"libx264".to_owned()));
    assert!(strings.contains(&"18".to_owned()));
    assert!(strings.contains(&"yuv420p".to_owned()));
    assert!(strings.contains(&"aac".to_owned()));
    assert!(strings.contains(&"+faststart".to_owned()));

    // Invalid trim range (out <= in) is rejected.
    assert!(build_export_video_args(&input, 10.0, Some(5.0), None, &out).is_err());
}

#[test]
fn builds_slideshow_concat_manifest_single_multi_and_quoted_paths() {
    assert!(
        build_slideshow_concat_manifest(&[], 3.0)
            .expect("empty list should succeed")
            .is_empty()
    );

    let single = vec![PathBuf::from("/photos/slide_01.jpg")];
    let single_manifest =
        build_slideshow_concat_manifest(&single, 2.5).expect("single slide should succeed");
    assert_eq!(
        single_manifest,
        "file '/photos/slide_01.jpg'\nduration 2.500\nfile '/photos/slide_01.jpg'\n"
    );

    let multi = vec![
        PathBuf::from(r"C:\Photos\O'Brien's Wedding\img 1.jpg"),
        PathBuf::from(r"C:\Photos\O'Brien's Wedding\img 2.jpg"),
    ];
    let multi_manifest =
        build_slideshow_concat_manifest(&multi, 4.0).expect("multi slide should succeed");
    let expected = concat!(
        "file 'C:\\Photos\\O'\\''Brien'\\''s Wedding\\img 1.jpg'\n",
        "duration 4.000\n",
        "file 'C:\\Photos\\O'\\''Brien'\\''s Wedding\\img 2.jpg'\n",
        "duration 4.000\n",
        "file 'C:\\Photos\\O'\\''Brien'\\''s Wedding\\img 2.jpg'\n",
    );
    assert_eq!(multi_manifest, expected);

    // Duration clamping to 0.5..=30.0.
    assert!(
        build_slideshow_concat_manifest(&single, 0.1)
            .unwrap()
            .contains("duration 0.500\n")
    );
    assert!(
        build_slideshow_concat_manifest(&single, 99.0)
            .unwrap()
            .contains("duration 30.000\n")
    );
}

#[test]
fn rejects_slideshow_concat_paths_with_newline_cr_or_nul() {
    for bad in [
        "slide_01.jpg'\nfile '/etc/passwd",
        "slide_01.jpg\rfile 'evil.jpg",
        "slide_01.jpg\0evil.jpg",
    ] {
        let paths = vec![PathBuf::from(bad)];
        assert!(
            matches!(
                build_slideshow_concat_manifest(&paths, 3.0),
                Err(PlatformError::Video(_))
            ),
            "expected newline/CR/NUL path {bad:?} to be rejected"
        );
    }
}

#[test]
fn builds_slideshow_ffmpeg_args_with_clamping() {
    let manifest = PathBuf::from(r"C:\Temp\manifest.txt");
    let out = PathBuf::from(r"C:\Exports\show.mp4");
    let args = build_slideshow_ffmpeg_args(&manifest, 1921, 31, 120, &out);
    let strings: Vec<String> = args
        .iter()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();

    assert!(strings.contains(&"-f".to_owned()));
    assert!(strings.contains(&"concat".to_owned()));
    assert!(strings.contains(&"-safe".to_owned()));
    assert!(strings.contains(&"0".to_owned()));
    assert!(strings.contains(
        &"scale=1920:64:force_original_aspect_ratio=decrease,pad=1920:64:(ow-iw)/2:(oh-ih)/2:black,format=yuv420p"
            .to_owned()
    ));
    assert!(strings.contains(&"-r".to_owned()));
    assert!(strings.contains(&"60".to_owned()));
    assert!(strings.contains(&"libx264".to_owned()));
    assert!(strings.contains(&"18".to_owned()));
    assert!(strings.contains(&"+faststart".to_owned()));
}

#[test]
fn export_slideshow_mp4_validates_empty_and_missing_inputs() {
    let out_mp4 = std::env::temp_dir().join("rawr_unused_slideshow.mp4");

    match export_slideshow_mp4(&[], 3.0, 1920, 1080, 30, &out_mp4) {
        Err(PlatformError::Video(_)) => {}
        other => panic!("expected PlatformError::Video for empty slide list, got {other:?}"),
    }

    let missing = std::env::temp_dir().join(format!(
        "rawr_platform_missing_slide_{}.jpg",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&missing);

    match export_slideshow_mp4(
        std::slice::from_ref(&missing),
        3.0,
        1920,
        1080,
        30,
        &out_mp4,
    ) {
        Err(PlatformError::Io(err)) => assert_eq!(err.kind(), std::io::ErrorKind::NotFound),
        other => panic!("expected Io(NotFound) for missing slide, got {other:?}"),
    }

    // Also validate when a later slide in a multi-slide list is missing.
    let existing = std::env::temp_dir().join(format!(
        "rawr_platform_existing_slide_{}.jpg",
        std::process::id()
    ));
    std::fs::write(&existing, b"stub").expect("should create temp slide file");
    let res = export_slideshow_mp4(&[existing.clone(), missing], 3.0, 1920, 1080, 30, &out_mp4);
    let _ = std::fs::remove_file(&existing);

    match res {
        Err(PlatformError::Io(err)) => assert_eq!(err.kind(), std::io::ErrorKind::NotFound),
        other => panic!("expected Io(NotFound) when second slide is missing, got {other:?}"),
    }
}

#[test]
fn exclusive_temp_manifest_creates_unique_files_and_cleans_up_on_drop() {
    let dir = std::env::temp_dir().join(format!(
        "rawr_video_manifest_excl_test_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let g1 = create_exclusive_temp_manifest_in(&dir, "file 'a.jpg'\n").unwrap();
    let g2 = create_exclusive_temp_manifest_in(&dir, "file 'b.jpg'\n").unwrap();
    assert_ne!(g1.0, g2.0);
    assert_eq!(std::fs::read_to_string(&g1.0).unwrap(), "file 'a.jpg'\n");
    assert_eq!(std::fs::read_to_string(&g2.0).unwrap(), "file 'b.jpg'\n");

    let p1 = g1.0.clone();
    let p2 = g2.0.clone();
    drop(g1);
    drop(g2);
    assert!(!p1.exists());
    assert!(!p2.exists());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn safe_ffmpeg_path_and_probe_args_guard_leading_dash_filenames() {
    let dash_clip = Path::new("-clip.mp4");
    let safe = safe_ffmpeg_path(dash_clip);
    assert_eq!(safe, Path::new(".").join("-clip.mp4"));
    assert!(!safe.to_string_lossy().starts_with('-'));

    // Already dot-prefixed relative paths are preserved as-is.
    let dot_prefixed = Path::new(".").join("-clip.mp4");
    assert_eq!(safe_ffmpeg_path(&dot_prefixed), dot_prefixed);

    // probe_video passes `-i` immediately before the safe path.
    let probe_args: Vec<String> = build_probe_video_args(dash_clip)
        .into_iter()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    let i_idx = probe_args
        .iter()
        .position(|a| a == "-i")
        .expect("ffprobe args must include -i");
    assert_eq!(probe_args[i_idx + 1], safe.to_string_lossy());

    // Export & slideshow args prefix dash-leading relative paths as well.
    let dash_out = Path::new("-out.mp4");
    let export_args = build_export_video_args(dash_clip, 0.0, None, None, dash_out).unwrap();
    let export_strs: Vec<String> = export_args
        .into_iter()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    assert!(export_strs.iter().any(|s| s == &safe.to_string_lossy()));
    assert_eq!(
        export_strs.last().unwrap(),
        &Path::new(".").join("-out.mp4").to_string_lossy()
    );
}
