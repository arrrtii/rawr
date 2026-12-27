use super::*;
use rawr_core::builtin_presets;

#[test]
fn unix_secs_to_ymd_handles_epoch_and_leap_days() {
    assert_eq!(unix_secs_to_ymd(0), "1970-01-01");
    // 2024-02-29 00:00:00 UTC
    assert_eq!(unix_secs_to_ymd(1_709_164_800), "2024-02-29");
    // 2025-08-14 12:00:00 UTC
    assert_eq!(unix_secs_to_ymd(1_755_172_800), "2025-08-14");
}

#[test]
fn format_ingest_filename_replaces_all_tokens_and_preserves_ext() {
    let name = format_ingest_filename(
        "{date}_{camera}_{orig}_{seq:04}",
        "DSC0042.ARW",
        "2025-08-14",
        Some("Sony ILCE-7RM5 / Pro"),
        7,
    );
    assert_eq!(name, "2025-08-14_Sony_ILCE-7RM5_Pro_DSC0042_0007.ARW");

    let unpadded = format_ingest_filename("shoot_{seq}", "IMG_1.jpg", "2025-08-14", None, 12);
    assert_eq!(unpadded, "shoot_12.jpg");
}

#[test]
fn scan_and_execute_ingest_copy_by_date_skip_duplicates_and_apply_preset() {
    let root = std::env::temp_dir().join(format!("rawr_ingest_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let src = root.join("sd_card");
    let sub = src.join("DCIM");
    let dst = root.join("library");
    std::fs::create_dir_all(&sub).unwrap();
    std::fs::create_dir_all(&dst).unwrap();

    let p1 = sub.join("IMG_001.jpg");
    let p2 = sub.join("IMG_002.jpg");
    image::RgbImage::from_pixel(32, 32, image::Rgb([100, 120, 140]))
        .save(&p1)
        .unwrap();
    image::RgbImage::from_pixel(40, 30, image::Rgb([200, 180, 160]))
        .save(&p2)
        .unwrap();

    // Pre-populate destination with a duplicate of IMG_002.jpg (same filename + size).
    let existing_dup_dir = dst.join("existing");
    std::fs::create_dir_all(&existing_dup_dir).unwrap();
    std::fs::copy(&p2, existing_dup_dir.join("IMG_002.jpg")).unwrap();

    let candidates = scan_ingest_candidates(&src, true, Some(&dst));
    assert_eq!(candidates.len(), 2);
    let c1 = candidates
        .iter()
        .find(|c| c.file_name == "IMG_001.jpg")
        .unwrap();
    let c2 = candidates
        .iter()
        .find(|c| c.file_name == "IMG_002.jpg")
        .unwrap();
    assert!(!c1.is_duplicate && c1.selected);
    assert!(c2.is_duplicate && !c2.selected);

    let preset = builtin_presets().into_iter().next().unwrap();
    let options = IngestOptions {
        source_dir: src.clone(),
        dest_dir: dst.clone(),
        mode: IngestMode::Copy,
        organization: FolderOrganization::ByDateYmd,
        include_subfolders: true,
        skip_duplicates: true,
        rename_template: Some("{date}_{orig}_{seq:03}".to_owned()),
        apply_preset: Some(preset.clone()),
        add_keywords: vec!["travel".to_owned(), "Travel".to_owned(), "japan".to_owned()],
        initial_rating: 4,
        initial_flag: PickFlag::Picked,
        target_album_id: None,
        ai_cache_dir: None,
    };

    let cancel = AtomicBool::new(false);
    let mut callback_calls = 0usize;
    let service = crate::CatalogService::new(&root.join("cache")).unwrap();
    let report = execute_ingest(&service, &candidates, &options, &cancel, |_| {
        callback_calls += 1;
    });

    assert!(report.finished);
    assert_eq!(report.total, 1);
    assert_eq!(report.completed, 1);
    assert_eq!(report.skipped_duplicates, 1);
    assert!(report.errors.is_empty(), "errors: {:?}", report.errors);
    assert_eq!(report.imported_paths.len(), 1);
    assert!((report.fraction() - 1.0).abs() < 1e-5);
    assert!(callback_calls >= 2);

    let imported = &report.imported_paths[0];
    assert!(imported.is_file());
    // Verify YYYY/YYYY-MM-DD nesting.
    let date_dir = imported.parent().unwrap();
    let year_dir = date_dir.parent().unwrap();
    assert_eq!(
        date_dir.file_name().unwrap().to_string_lossy(),
        c1.capture_date
    );
    assert_eq!(
        year_dir.file_name().unwrap().to_string_lossy(),
        &c1.capture_date[..4]
    );

    // Verify preset, deduplicated keywords, rating, and flag were persisted to sidecar.
    let sidecar = load_sidecar(imported);
    assert_eq!(sidecar.curation.rating, 4);
    assert_eq!(sidecar.curation.flag, PickFlag::Picked);
    assert_eq!(sidecar.curation.keywords, vec!["travel", "japan"]);
    assert_eq!(sidecar.master.contrast, preset.recipe.contrast);

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn ingest_copy_and_move_migrate_rawrcomp_sidecar() {
    let root = std::env::temp_dir().join(format!("rawr_ingest_comp_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let src = root.join("src");
    let dst_copy = root.join("dst_copy");
    let dst_move = root.join("dst_move");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::create_dir_all(&dst_copy).unwrap();
    std::fs::create_dir_all(&dst_move).unwrap();

    let p = src.join("COMP.jpg");
    image::RgbImage::from_pixel(16, 16, image::Rgb([10, 20, 30]))
        .save(&p)
        .unwrap();
    let src_comp = rawr_core::ComposeDocument::sidecar_path_for(&p);
    std::fs::write(&src_comp, r#"{"compose":true}"#).unwrap();

    let dst1 = dst_copy.join("COMP_COPIED.jpg");
    copy_media_and_sidecars(&p, &dst1, None).unwrap();
    let copied_comp = rawr_core::ComposeDocument::sidecar_path_for(&dst1);
    assert!(src_comp.is_file());
    assert!(copied_comp.is_file());
    assert_eq!(
        std::fs::read_to_string(&copied_comp).unwrap(),
        r#"{"compose":true}"#
    );

    let dst2 = dst_move.join("COMP_MOVED.jpg");
    crate::CatalogService::new(&root.join("cache"))
        .unwrap()
        .move_photo_pairs(&[(p.clone(), dst2.clone())], None)
        .unwrap();
    let moved_comp = rawr_core::ComposeDocument::sidecar_path_for(&dst2);
    assert!(!src_comp.exists());
    assert!(moved_comp.is_file());
    assert_eq!(
        std::fs::read_to_string(&moved_comp).unwrap(),
        r#"{"compose":true}"#
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn recursive_scan_skips_symlinked_directories() {
    let root = std::env::temp_dir().join(format!(
        "rawr_ingest_symlink_dir_test_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    let src = root.join("src");
    let external = root.join("external_archive");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::create_dir_all(&external).unwrap();

    let local_jpg = src.join("LOCAL.jpg");
    let ext_jpg = external.join("OUTSIDE.jpg");
    image::RgbImage::from_pixel(8, 8, image::Rgb([10, 20, 30]))
        .save(&local_jpg)
        .unwrap();
    image::RgbImage::from_pixel(8, 8, image::Rgb([40, 50, 60]))
        .save(&ext_jpg)
        .unwrap();

    let link_dir = src.join("archive_link");
    #[cfg(unix)]
    let linked = std::os::unix::fs::symlink(&external, &link_dir).is_ok();
    #[cfg(windows)]
    let linked = std::os::windows::fs::symlink_dir(&external, &link_dir).is_ok();
    #[cfg(not(any(unix, windows)))]
    let linked = false;

    if linked {
        let candidates = scan_ingest_candidates(&src, true, None);
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].file_name, "LOCAL.jpg");
    }

    let _ = std::fs::remove_dir_all(&root);
}
