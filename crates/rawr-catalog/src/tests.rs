use crate::scanner::{handle_fs_event, is_fs_change_event, read_dir_entries_strict};
use crate::{
    CatalogFilter, CatalogScope, CatalogService, DbError, PublishItemStatus,
    compute_publish_render_hash, load_sidecar, save_sidecar,
};
use notify::Event;
use rawr_core::{ColorLabel, PickFlag, SidecarDocument};
use std::sync::Arc;
use std::sync::atomic::Ordering;

#[test]
fn folder_scan_and_sidecar_roundtrip() {
    let root = std::env::temp_dir().join(format!("rawr_cat_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let photos = root.join("shoot");
    let nested = photos.join("day2");
    let cache = root.join("cache");
    std::fs::create_dir_all(&nested).unwrap();

    let img_path = photos.join("IMG_001.jpg");
    let nested_img = nested.join("IMG_002.jpg");
    image::RgbImage::from_pixel(64, 48, image::Rgb([120, 140, 160]))
        .save(&img_path)
        .unwrap();
    image::RgbImage::from_pixel(64, 48, image::Rgb([80, 100, 120]))
        .save(&nested_img)
        .unwrap();

    let mut svc = CatalogService::new(&cache).unwrap();
    // Default smart collections seeded on startup.
    assert_eq!(svc.list_smart_collections().unwrap().len(), 3);

    let count = svc.open_folder(photos.clone()).unwrap();
    assert_eq!(count, 1);

    svc.update_curation_quick(&img_path, |c| {
        c.rating = 4;
        c.flag = PickFlag::Picked;
        c.color_label = ColorLabel::Purple;
        c.keywords = vec!["studio".to_owned(), "portrait".to_owned()];
        c.title = Some("Window Light".to_owned());
        c.caption = Some("Natural soft light".to_owned());
        c.creator = Some("Maya Lin".to_owned());
        c.copyright = Some("© 2025 Maya Lin".to_owned());
        c.in_quick_collection = true;
    })
    .unwrap();

    let entries = svc.query_active(&CatalogFilter::default()).unwrap();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].rating, 4);
    assert_eq!(entries[0].flag, PickFlag::Picked);
    assert_eq!(entries[0].color_label, ColorLabel::Purple);
    assert_eq!(entries[0].keywords, vec!["studio", "portrait"]);
    assert_eq!(entries[0].title.as_deref(), Some("Window Light"));
    assert_eq!(entries[0].caption.as_deref(), Some("Natural soft light"));
    assert_eq!(entries[0].creator.as_deref(), Some("Maya Lin"));
    assert_eq!(entries[0].copyright.as_deref(), Some("© 2025 Maya Lin"));
    assert!(entries[0].in_quick_collection);
    assert_eq!(svc.quick_collection_count().unwrap(), 1);

    // Re-scan from disk (`build_entry_from_disk`) preserves IPTC & Quick Collection.
    assert_eq!(svc.scan_folder(&photos).unwrap(), 1);
    let qc_entries = svc
        .query_scope(&CatalogScope::QuickCollection, &CatalogFilter::default())
        .unwrap();
    assert_eq!(qc_entries.len(), 1);
    assert_eq!(qc_entries[0].creator.as_deref(), Some("Maya Lin"));
    assert_eq!(qc_entries[0].copyright.as_deref(), Some("© 2025 Maya Lin"));
    assert!(qc_entries[0].in_quick_collection);

    // Recursive scan indexes nested directory too.
    let total = svc.scan_folder_recursive(&photos).unwrap();
    assert_eq!(total, 2);
    assert_eq!(svc.count_all_photos().unwrap(), 2);

    // Verify thumbnail generation & cache hit.
    let thumb = svc
        .thumbnail_cache()
        .get_or_generate(&img_path, 384)
        .unwrap();
    assert_eq!(thumb.width, 64);
    assert_eq!(thumb.height, 48);

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn auto_stack_by_capture_time_groups_adjacent_bursts() {
    let root = std::env::temp_dir().join(format!("rawr_autostack_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let photos = root.join("burst");
    let cache = root.join("cache");
    std::fs::create_dir_all(&photos).unwrap();

    let names = ["B1.jpg", "B2.jpg", "B3.jpg", "SOLO.jpg", "B4.jpg", "B5.jpg"];
    let times = [1000i64, 1002, 1005, 1100, 1500, 1504];
    for n in names {
        image::RgbImage::from_pixel(16, 16, image::Rgb([50, 60, 70]))
            .save(photos.join(n))
            .unwrap();
    }

    let mut svc = CatalogService::new(&cache).unwrap();
    svc.open_folder(photos.clone()).unwrap();

    let mut entries = svc.query_active(&CatalogFilter::default()).unwrap();
    // Assign synthetic capture timestamps (reverse order to verify sorting).
    for (entry, &ts) in entries.iter_mut().zip(times.iter()) {
        entry.capture_timestamp_unix = Some(ts);
    }
    entries.reverse();

    let created = svc.auto_stack_by_capture_time(&entries, 5).unwrap();
    assert_eq!(created, 2);

    // Collapsed query: 1 cover for B1..B3, 1 SOLO, 1 cover for B4..B5 => 3 rows.
    let collapsed = svc.query_active(&CatalogFilter::default()).unwrap();
    assert_eq!(collapsed.len(), 3);
    let mut counts: Vec<usize> = collapsed.iter().map(|e| e.stack_count).collect();
    counts.sort();
    assert_eq!(counts, vec![1, 2, 3]);

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn disk_file_management_create_rename_move_sync_and_smart_preview_service() {
    let root = std::env::temp_dir().join(format!("rawr_diskmgmt_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let photos = root.join("library");
    let cache = root.join("cache");
    std::fs::create_dir_all(&photos).unwrap();

    // Reject invalid folder names (path traversal / slashes / empty).
    assert!(CatalogService::create_subfolder(&photos, "").is_err());
    assert!(CatalogService::create_subfolder(&photos, "..").is_err());
    assert!(CatalogService::create_subfolder(&photos, "a/b").is_err());
    assert!(CatalogService::create_subfolder(&photos, "a\\b").is_err());

    let sub_a = CatalogService::create_subfolder(&photos, "day_one").unwrap();
    let sub_b = CatalogService::create_subfolder(&photos, "selects").unwrap();
    assert!(sub_a.is_dir());
    assert!(sub_b.is_dir());

    let p1 = sub_a.join("SHOT_01.jpg");
    let p2 = sub_a.join("SHOT_02.jpg");
    let vid = sub_a.join("CLIP_01.mp4");
    image::RgbImage::from_pixel(64, 48, image::Rgb([110, 120, 130]))
        .save(&p1)
        .unwrap();
    image::RgbImage::from_pixel(64, 48, image::Rgb([140, 150, 160]))
        .save(&p2)
        .unwrap();
    std::fs::write(&vid, b"dummy mp4").unwrap();

    let svc = CatalogService::new(&cache).unwrap();
    let count = svc.scan_folder(&sub_a).unwrap();
    assert_eq!(count, 3);

    // Video file is indexed with is_video = true.
    let scanned = svc
        .query_scope(
            &CatalogScope::Folder(sub_a.clone()),
            &CatalogFilter::default(),
        )
        .unwrap();
    assert!(
        scanned
            .iter()
            .any(|e| e.file_name == "CLIP_01.mp4" && e.is_video)
    );

    // Add curation sidecars, album, person, stack, and Smart Preview on SHOT_01.jpg.
    svc.update_curation_quick(&p1, |c| {
        c.rating = 5;
        c.title = Some("Cover".to_owned());
    })
    .unwrap();
    let album_id = svc.create_album("Best Of").unwrap();
    svc.add_photos_to_album(album_id, std::slice::from_ref(&p1))
        .unwrap();
    let person_id = svc.create_or_get_person("Maya").unwrap();
    svc.tag_person_on_photos(person_id, std::slice::from_ref(&p1))
        .unwrap();
    svc.build_smart_preview_for(&p1).unwrap();
    assert!(svc.has_smart_preview(&p1));

    // Move SHOT_01.jpg to selects/: sidecars (including .rawrcomp), album, person, and Smart Preview follow!
    let p1_comp = rawr_core::ComposeDocument::sidecar_path_for(&p1);
    std::fs::write(&p1_comp, r#"{"layers":["base"]}"#).unwrap();
    let moved = svc
        .move_photos_to_folder(std::slice::from_ref(&p1), &sub_b)
        .unwrap();
    assert_eq!(moved.moved_pairs.len(), 1);
    assert!(moved.warnings.is_empty());
    let moved_p1 = sub_b.join("SHOT_01.jpg");
    let moved_comp = rawr_core::ComposeDocument::sidecar_path_for(&moved_p1);
    assert!(moved_p1.is_file());
    assert!(!p1.exists());
    assert!(!p1_comp.exists());
    assert!(moved_comp.is_file());
    assert_eq!(
        std::fs::read_to_string(&moved_comp).unwrap(),
        r#"{"layers":["base"]}"#
    );
    assert_eq!(load_sidecar(&moved_p1).curation.rating, 5);
    assert_eq!(
        load_sidecar(&moved_p1).curation.title.as_deref(),
        Some("Cover")
    );
    assert!(svc.has_smart_preview(&moved_p1));
    assert_eq!(svc.albums_for_photo(&moved_p1).unwrap(), vec![album_id]);
    assert_eq!(svc.people_for_photo(&moved_p1).unwrap(), vec![person_id]);

    // Rename subfolder `selects` -> `finals`: SQLite paths, album, person & Smart Preview update!
    let renamed = svc.rename_subfolder(&sub_b, "finals").unwrap();
    assert!(renamed.warnings.is_empty());
    let renamed_dir = renamed.new_dir;
    assert!(renamed_dir.is_dir());
    let final_p1 = renamed_dir.join("SHOT_01.jpg");
    assert!(final_p1.is_file());
    assert!(svc.has_smart_preview(&final_p1));

    let in_album = svc
        .query_scope(&CatalogScope::Album(album_id), &CatalogFilter::default())
        .unwrap();
    assert_eq!(in_album.len(), 1);
    assert_eq!(in_album[0].path, final_p1);
    assert!(in_album[0].has_smart_preview);

    let for_person = svc
        .query_scope(&CatalogScope::Person(person_id), &CatalogFilter::default())
        .unwrap();
    assert_eq!(for_person.len(), 1);
    assert_eq!(for_person[0].path, final_p1);

    // Test offline Smart Preview fallback via CatalogService when master is deleted.
    std::fs::remove_file(&final_p1).unwrap();
    let (resolved, is_proxy) = svc.resolve_editable_path(&final_p1).unwrap();
    assert!(is_proxy);
    assert!(resolved.is_file());

    // Test sync_folder detecting additions and removals on disk.
    let p3 = sub_a.join("SHOT_03.jpg");
    image::RgbImage::from_pixel(32, 32, image::Rgb([10, 20, 30]))
        .save(&p3)
        .unwrap();
    std::fs::remove_file(&p2).unwrap();

    let report = svc.sync_folder(&sub_a).unwrap();
    assert_eq!(report.added, 1);
    assert_eq!(report.removed, 1);
    assert_eq!(report.total, 2); // CLIP_01.mp4 + SHOT_03.jpg

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn publish_service_end_to_end_dirty_tracking_with_sidecars() {
    let root = std::env::temp_dir().join(format!("rawr_pub_svc_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let photos = root.join("shoot");
    let export_dir = root.join("published_web");
    let cache = root.join("cache");
    std::fs::create_dir_all(&photos).unwrap();
    std::fs::create_dir_all(&export_dir).unwrap();

    let p1 = photos.join("IMG_A.jpg");
    let p2 = photos.join("IMG_B.jpg");
    image::RgbImage::from_pixel(32, 24, image::Rgb([100, 110, 120]))
        .save(&p1)
        .unwrap();
    image::RgbImage::from_pixel(32, 24, image::Rgb([130, 140, 150]))
        .save(&p2)
        .unwrap();

    let mut svc = CatalogService::new(&cache).unwrap();
    assert_eq!(svc.open_folder(photos.clone()).unwrap(), 2);

    let service_id = svc
        .create_publish_service("Web Portfolio", &export_dir, r#"{"max_edge":2048}"#)
        .unwrap();
    assert_eq!(
        svc.add_photos_to_publish_service(service_id, &[p1.clone(), p2.clone()])
            .unwrap(),
        2
    );

    // Both photos start as NewToPublish.
    let statuses = svc.publish_service_statuses(service_id).unwrap();
    assert_eq!(statuses.len(), 2);
    assert!(
        statuses
            .iter()
            .all(|(_, st)| *st == PublishItemStatus::NewToPublish)
    );
    assert_eq!(
        svc.count_publish_service_pending_with_sidecars(service_id)
            .unwrap(),
        2
    );

    // Publish IMG_A.jpg with real output file on disk -> UpToDate.
    let out_p1 = export_dir.join("IMG_A.jpg");
    std::fs::write(&out_p1, b"exported-jpeg").unwrap();
    let settings_json = r#"{"max_edge":2048}"#;
    let initial_hash = compute_publish_render_hash(&load_sidecar(&p1), &export_dir, settings_json);
    svc.mark_publish_item_published(
        service_id,
        &p1,
        &initial_hash,
        &rawr_platform::PublishedFile::from_bytes(&out_p1, b"exported-jpeg"),
        1_750_000_001,
    )
    .unwrap();

    let statuses = svc.publish_service_statuses(service_id).unwrap();
    let st_p1 = statuses
        .iter()
        .find(|(item, _)| item.photo_path == p1)
        .unwrap()
        .1;
    let st_p2 = statuses
        .iter()
        .find(|(item, _)| item.photo_path == p2)
        .unwrap()
        .1;
    assert_eq!(st_p1, PublishItemStatus::UpToDate);
    assert_eq!(st_p2, PublishItemStatus::NewToPublish);
    assert_eq!(
        svc.count_publish_service_pending_with_sidecars(service_id)
            .unwrap(),
        1
    );

    // Modify IMG_A's .rawr.json recipe -> automatically becomes ModifiedToRepublish!
    let mut doc = load_sidecar(&p1);
    doc.active_recipe_mut().exposure = 0.85;
    doc.active_recipe_mut().contrast = 12.0;
    svc.persist_sidecar(&p1, &doc).unwrap();

    let statuses = svc.publish_service_statuses(service_id).unwrap();
    let st_p1_dirty = statuses
        .iter()
        .find(|(item, _)| item.photo_path == p1)
        .unwrap()
        .1;
    assert_eq!(st_p1_dirty, PublishItemStatus::ModifiedToRepublish);
    assert_eq!(
        svc.count_publish_service_pending_with_sidecars(service_id)
            .unwrap(),
        2
    );

    // Republish with updated recipe hash -> back to UpToDate.
    let updated_hash = compute_publish_render_hash(&load_sidecar(&p1), &export_dir, settings_json);
    assert_ne!(initial_hash, updated_hash);
    svc.mark_publish_item_published(
        service_id,
        &p1,
        &updated_hash,
        &rawr_platform::PublishedFile::from_bytes(&out_p1, b"exported-jpeg"),
        1_750_000_002,
    )
    .unwrap();
    let statuses = svc.publish_service_statuses(service_id).unwrap();
    let st_p1_clean = statuses
        .iter()
        .find(|(item, _)| item.photo_path == p1)
        .unwrap()
        .1;
    assert_eq!(st_p1_clean, PublishItemStatus::UpToDate);

    // CatalogScope::PublishService query returns both photos.
    let scoped = svc
        .query_scope(
            &CatalogScope::PublishService(service_id),
            &CatalogFilter::default(),
        )
        .unwrap();
    assert_eq!(scoped.len(), 2);

    // Removing IMG_B from catalog index removes it from publish service cleanly.
    svc.remove_indexed(&p2);
    let remaining_scoped = svc
        .query_scope(
            &CatalogScope::PublishService(service_id),
            &CatalogFilter::default(),
        )
        .unwrap();
    assert_eq!(remaining_scoped.len(), 1);
    assert_eq!(remaining_scoped[0].path, p1);
    assert_eq!(
        svc.count_publish_service_pending_with_sidecars(service_id)
            .unwrap(),
        0
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn fs_wake_callback_fires_only_on_relevant_media_changes() {
    use notify::event::{AccessKind, CreateKind, ModifyKind, RemoveKind};
    use std::sync::atomic::AtomicUsize;

    let root = std::env::temp_dir().join(format!("rawr_fswake_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let cache = root.join("cache");
    std::fs::create_dir_all(&cache).unwrap();

    let svc = CatalogService::new(&cache).unwrap();
    let wake_count = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&wake_count);
    svc.set_fs_wake_callback(Some(Arc::new(move || {
        counter.fetch_add(1, Ordering::SeqCst);
    })));

    // Non-media file create should NOT mark dirty or wake.
    let txt_ev = Event {
        kind: notify::EventKind::Create(CreateKind::File),
        paths: vec![root.join("notes.txt")],
        attrs: Default::default(),
    };
    handle_fs_event(&txt_ev, &svc.fs_dirty, &svc.fs_wake);
    assert!(!svc.take_fs_dirty());
    assert_eq!(wake_count.load(Ordering::SeqCst), 0);

    // Read/access event on a RAW file should NOT mark dirty or wake.
    let access_ev = Event {
        kind: notify::EventKind::Access(AccessKind::Open(notify::event::AccessMode::Read)),
        paths: vec![root.join("DSC0001.ARW")],
        attrs: Default::default(),
    };
    handle_fs_event(&access_ev, &svc.fs_dirty, &svc.fs_wake);
    assert!(!svc.take_fs_dirty());
    assert_eq!(wake_count.load(Ordering::SeqCst), 0);

    // Create, modify, and remove events on supported media MUST mark dirty and wake.
    for kind in [
        notify::EventKind::Create(CreateKind::File),
        notify::EventKind::Modify(ModifyKind::Any),
        notify::EventKind::Remove(RemoveKind::File),
    ] {
        let ev = Event {
            kind,
            paths: vec![root.join("DSC0001.ARW")],
            attrs: Default::default(),
        };
        handle_fs_event(&ev, &svc.fs_dirty, &svc.fs_wake);
        assert!(svc.take_fs_dirty());
        assert!(!svc.take_fs_dirty());
    }
    assert_eq!(wake_count.load(Ordering::SeqCst), 3);

    // Clearing the wake callback stops invocations while still setting fs_dirty.
    svc.set_fs_wake_callback(None);
    let ev = Event {
        kind: notify::EventKind::Create(CreateKind::File),
        paths: vec![root.join("IMG_0002.CR3")],
        attrs: Default::default(),
    };
    handle_fs_event(&ev, &svc.fs_dirty, &svc.fs_wake);
    assert!(svc.take_fs_dirty());
    assert_eq!(wake_count.load(Ordering::SeqCst), 3);

    // External sidecar edits (.xmp, .rawr.json, .rawrcomp) MUST trigger is_fs_change_event.
    for sidecar_name in ["DSC0001.xmp", "DSC0001.rawr.json", "DSC0001.ARW.rawrcomp"] {
        let ev = Event {
            kind: notify::EventKind::Modify(ModifyKind::Any),
            paths: vec![root.join(sidecar_name)],
            attrs: Default::default(),
        };
        assert!(
            is_fs_change_event(&ev),
            "{sidecar_name} should trigger fs change event"
        );
    }

    // Atomic write temp/backup files MUST be ignored by is_fs_change_event.
    for temp_name in [
        "DSC0001.xmp.1234.0.rawr_tmp",
        "DSC0001.xmp.rawr_tmp",
        ".rawr_ren_1234_0_0_DSC0001.tmp",
        "DSC0001.xmp.1234.0.bak",
    ] {
        let ev = Event {
            kind: notify::EventKind::Create(CreateKind::File),
            paths: vec![root.join(temp_name)],
            attrs: Default::default(),
        };
        assert!(
            !is_fs_change_event(&ev),
            "{temp_name} must be ignored by fs watcher"
        );
    }

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn incremental_scan_reuses_cached_exif_while_picking_up_sidecar_changes() {
    let root = std::env::temp_dir().join(format!("rawr_inc_scan_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let photos = root.join("shoot");
    let cache = root.join("cache");
    std::fs::create_dir_all(&photos).unwrap();

    let img = photos.join("FRAME_01.jpg");
    image::RgbImage::from_pixel(32, 24, image::Rgb([80, 100, 120]))
        .save(&img)
        .unwrap();

    let svc = CatalogService::new(&cache).unwrap();
    assert_eq!(svc.scan_folder(&photos).unwrap(), 1);

    // Seed synthetic cached EXIF directly in SQLite for the unchanged (file_size, mtime_unix).
    let mut entry = svc
        .query_scope(
            &CatalogScope::Folder(photos.clone()),
            &CatalogFilter::default(),
        )
        .unwrap()
        .pop()
        .unwrap();
    entry.camera_model = Some("Cached Camera X100".to_owned());
    entry.iso = Some(800);
    svc.db().upsert_entry(&entry).unwrap();

    // Write an external sidecar rating update without touching the photo's size/mtime.
    let mut sc = SidecarDocument::default();
    sc.curation.rating = 5;
    save_sidecar(&img, &sc).unwrap();

    // Rescan must reuse cached EXIF while still reflecting the new sidecar rating!
    assert_eq!(svc.scan_folder(&photos).unwrap(), 1);
    let rescanned = svc
        .query_scope(
            &CatalogScope::Folder(photos.clone()),
            &CatalogFilter::default(),
        )
        .unwrap();
    assert_eq!(rescanned.len(), 1);
    assert_eq!(
        rescanned[0].camera_model.as_deref(),
        Some("Cached Camera X100")
    );
    assert_eq!(rescanned[0].iso, Some(800));
    assert_eq!(rescanned[0].rating, 5);

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn scan_folder_recursive_prunes_deleted_subdirectories() {
    let root =
        std::env::temp_dir().join(format!("rawr_rec_prune_subdir_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let photos = root.join("shoot");
    let sub = photos.join("deleted_sub");
    let cache = root.join("cache");
    std::fs::create_dir_all(&sub).unwrap();

    let p_root = photos.join("ROOT.jpg");
    let p_sub = sub.join("SUB.jpg");
    image::RgbImage::from_pixel(16, 16, image::Rgb([100, 110, 120]))
        .save(&p_root)
        .unwrap();
    image::RgbImage::from_pixel(16, 16, image::Rgb([130, 140, 150]))
        .save(&p_sub)
        .unwrap();

    let svc = CatalogService::new(&cache).unwrap();
    assert_eq!(svc.scan_folder_recursive(&photos).unwrap(), 2);
    assert_eq!(svc.count_all_photos().unwrap(), 2);

    // Delete the entire subdirectory on disk and re-scan recursively.
    std::fs::remove_dir_all(&sub).unwrap();
    assert_eq!(svc.scan_folder_recursive(&photos).unwrap(), 1);
    assert_eq!(svc.count_all_photos().unwrap(), 1);

    let remaining = svc
        .query_scope(
            &CatalogScope::FolderRecursive(photos.clone()),
            &CatalogFilter::default(),
        )
        .unwrap();
    assert_eq!(remaining.len(), 1);
    assert_eq!(remaining[0].file_name, "ROOT.jpg");

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn incomplete_recursive_scan_preserves_photos_and_permanent_associations() {
    let root = std::env::temp_dir().join(format!(
        "rawr_incomplete_scan_preserve_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    let photos = root.join("shoot");
    let sub = photos.join("day_2");
    let cache = root.join("cache");
    std::fs::create_dir_all(&sub).unwrap();

    let p_root = photos.join("ROOT.jpg");
    let p_sub = sub.join("DAY2.jpg");
    image::RgbImage::from_pixel(16, 16, image::Rgb([100, 110, 120]))
        .save(&p_root)
        .unwrap();
    image::RgbImage::from_pixel(16, 16, image::Rgb([130, 140, 150]))
        .save(&p_sub)
        .unwrap();

    let svc = CatalogService::new(&cache).unwrap();
    assert_eq!(svc.scan_folder_recursive(&photos).unwrap(), 2);

    // Attach durable catalog associations to DAY2.jpg: Album, Person, Publish Service.
    let album_id = svc.create_album("Favorites").unwrap();
    svc.add_photos_to_album(album_id, std::slice::from_ref(&p_sub))
        .unwrap();
    let person_id = svc.create_or_get_person("Alice").unwrap();
    svc.tag_person_on_photos(person_id, std::slice::from_ref(&p_sub))
        .unwrap();
    let pub_id = svc
        .create_publish_service("Client", &root.join("out"), "{}")
        .unwrap();
    svc.add_photos_to_publish_service(pub_id, std::slice::from_ref(&p_sub))
        .unwrap();

    // Simulate a transient PermissionDenied error when enumerating `day_2`.
    let sub_fail = sub.clone();
    let err = svc
        .scan_folder_recursive_with(&photos, |dir| {
            if dir == sub_fail {
                return Err(DbError::Io {
                    path: dir.to_path_buf(),
                    source: std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        "simulated unreadable subdirectory",
                    ),
                });
            }
            read_dir_entries_strict(dir)
        })
        .expect_err("incomplete scan must return an I/O error instead of pruning");
    assert!(matches!(err, DbError::Io { .. }));

    // Both photos and ALL durable associations MUST survive untouched.
    assert_eq!(svc.count_all_photos().unwrap(), 2);
    assert_eq!(svc.albums_for_photo(&p_sub).unwrap(), vec![album_id]);
    assert_eq!(
        svc.query_scope(&CatalogScope::Person(person_id), &CatalogFilter::default())
            .unwrap()
            .len(),
        1
    );
    assert_eq!(svc.list_publish_items(pub_id).unwrap().len(), 1);

    // Once the subdirectory is readable again and DAY2.jpg is genuinely deleted, a
    // complete scan prunes it cleanly.
    std::fs::remove_file(&p_sub).unwrap();
    assert_eq!(svc.scan_folder_recursive(&photos).unwrap(), 1);
    assert_eq!(svc.count_all_photos().unwrap(), 1);

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn recursive_scan_preserves_excluded_hidden_and_symlinked_subtrees_and_concurrent_imports() {
    use crate::scanner::{ScannedDirEntry, ScannedEntryKind};

    let root = std::env::temp_dir().join(format!(
        "rawr_scan_excluded_and_gen_test_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    let photos = root.join("shoot");
    let hidden_dir = photos.join(".archive");
    let linked_dir = photos.join("linked_sub");
    let cache = root.join("cache");
    std::fs::create_dir_all(&hidden_dir).unwrap();
    std::fs::create_dir_all(&linked_dir).unwrap();

    let p_root = photos.join("ROOT.jpg");
    let p_hidden = hidden_dir.join("HIDDEN.jpg");
    let p_linked = linked_dir.join("LINKED.jpg");
    let p_imported = photos.join("CONCURRENT_IMPORT.jpg");
    for p in [&p_root, &p_hidden, &p_linked, &p_imported] {
        image::RgbImage::from_pixel(16, 16, image::Rgb([90, 110, 130]))
            .save(p)
            .unwrap();
    }

    let svc = CatalogService::new(&cache).unwrap();
    // Explicitly index photos in `.archive` and `linked_sub` and attach durable album links.
    assert_eq!(
        svc.index_paths(&[p_root.clone(), p_hidden.clone(), p_linked.clone()])
            .unwrap(),
        3
    );
    let album_id = svc.create_album("Protected").unwrap();
    svc.add_photos_to_album(album_id, &[p_hidden.clone(), p_linked.clone()])
        .unwrap();

    // 1. Recursive scan sees `.archive` as hidden Directory and `linked_sub` as ExcludedDirectory
    //    (symlinked dir). Neither subtree may be pruned!
    let photos_c = photos.clone();
    let hidden_c = hidden_dir.clone();
    let linked_c = linked_dir.clone();
    let root_img_c = p_root.clone();
    svc.scan_folder_recursive_with(&photos, move |dir| {
        if dir == photos_c {
            Ok(vec![
                ScannedDirEntry {
                    path: root_img_c.clone(),
                    kind: ScannedEntryKind::File,
                },
                ScannedDirEntry {
                    path: hidden_c.clone(),
                    kind: ScannedEntryKind::Directory,
                },
                ScannedDirEntry {
                    path: linked_c.clone(),
                    kind: ScannedEntryKind::ExcludedDirectory,
                },
            ])
        } else {
            Ok(Vec::new())
        }
    })
    .unwrap();

    assert_eq!(svc.count_all_photos().unwrap(), 3);
    assert_eq!(svc.albums_for_photo(&p_hidden).unwrap(), vec![album_id]);
    assert_eq!(svc.albums_for_photo(&p_linked).unwrap(), vec![album_id]);

    // 2. Concurrent import occurs mid-scan (bumping SQLite `photos_write_gen`): the older
    //    scan snapshot (which did NOT observe `CONCURRENT_IMPORT.jpg`) must NOT prune it!
    let svc_import = CatalogService::new(&cache).unwrap();
    let import_path = p_imported.clone();
    let photos_c2 = photos.clone();
    let root_img_c2 = p_root.clone();
    let stale_res = svc.scan_folder_recursive_with(&photos, move |dir| {
        if dir == photos_c2 {
            // Simulate concurrent import committing while scan is enumerating disk.
            svc_import
                .index_paths(std::slice::from_ref(&import_path))
                .unwrap();
            Ok(vec![ScannedDirEntry {
                path: root_img_c2.clone(),
                kind: ScannedEntryKind::File,
            }])
        } else {
            Ok(Vec::new())
        }
    });
    assert!(
        matches!(stale_res, Err(crate::DbError::StaleScan)),
        "stale scan rejected by concurrent generation bump must return DbError::StaleScan, got {stale_res:?}"
    );

    let all_paths: std::collections::HashSet<std::path::PathBuf> = svc
        .query_scope(&CatalogScope::AllPhotos, &CatalogFilter::default())
        .unwrap()
        .into_iter()
        .map(|e| e.path)
        .collect();
    assert!(
        all_paths.contains(&p_imported),
        "concurrently imported photo must never be pruned by a stale scan snapshot"
    );

    // 4. Overlapping curation edit or photo removal must ALSO bump write generation so a
    //    stale scan cannot overwrite fresh curation or resurrect a removed row.
    let svc_curate = CatalogService::new(&cache).unwrap();
    let p_curate = p_root.clone();
    let photos_c3 = photos.clone();
    let root_img_c3 = p_root.clone();
    let stale_curation = svc.scan_folder_recursive_with(&photos, move |dir| {
        if dir == photos_c3 {
            svc_curate
                .update_curation_quick(&p_curate, |c| c.rating = 5)
                .unwrap();
            Ok(vec![ScannedDirEntry {
                path: root_img_c3.clone(),
                kind: ScannedEntryKind::File,
            }])
        } else {
            Ok(Vec::new())
        }
    });
    assert!(matches!(stale_curation, Err(crate::DbError::StaleScan)));
    let rated = svc
        .query_scope(&CatalogScope::AllPhotos, &CatalogFilter::default())
        .unwrap()
        .into_iter()
        .find(|e| e.path == p_root)
        .unwrap();
    assert_eq!(rated.rating, 5);

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn publish_item_generation_rejects_stale_completion_after_remove_and_readd() {
    let root = std::env::temp_dir().join(format!(
        "rawr_publish_gen_stale_test_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();

    let photo = root.join("SHOT_01.jpg");
    let out_file = root.join("out").join("SHOT_01.jpg");
    std::fs::create_dir_all(out_file.parent().unwrap()).unwrap();
    std::fs::write(&photo, b"raw").unwrap();
    std::fs::write(&out_file, b"exported").unwrap();

    let svc = CatalogService::new(&root.join("cache")).unwrap();
    let pub_id = svc
        .create_publish_service("Web", &root.join("out"), "{}")
        .unwrap();
    svc.add_photos_to_publish_service(pub_id, std::slice::from_ref(&photo))
        .unwrap();
    let gen1 = svc.list_publish_items(pub_id).unwrap()[0].item_generation;

    // Remove and re-add the same photo while a publish worker for gen1 is in flight.
    svc.remove_photos_from_publish_service(pub_id, std::slice::from_ref(&photo))
        .unwrap();
    svc.add_photos_to_publish_service(pub_id, std::slice::from_ref(&photo))
        .unwrap();
    let gen2 = svc.list_publish_items(pub_id).unwrap()[0].item_generation;
    assert!(
        gen2 > gen1,
        "re-added membership must receive a newer generation"
    );

    let receipt = rawr_platform::PublishedFile::from_bytes(&out_file, b"exported");
    // Stale completion for gen1 must NOT stamp gen2 as published.
    let updated_stale = svc
        .mark_publish_item_published_for_generation(pub_id, &photo, gen1, "hash1", &receipt, 100)
        .unwrap();
    assert!(!updated_stale);
    assert!(
        svc.list_publish_items(pub_id).unwrap()[0]
            .published_recipe_hash
            .is_empty()
    );

    // Current completion for gen2 succeeds cleanly.
    let updated_fresh = svc
        .mark_publish_item_published_for_generation(pub_id, &photo, gen2, "hash2", &receipt, 200)
        .unwrap();
    assert!(updated_fresh);
    assert_eq!(
        svc.list_publish_items(pub_id).unwrap()[0].published_recipe_hash,
        "hash2"
    );

    // Updating the publish service (e.g., changing target_dir or settings) must bump
    // item_generation AND change the render hash so stale completions are rejected and
    // existing items transition to ModifiedToRepublish.
    let new_out = root.join("out_v2");
    std::fs::create_dir_all(&new_out).unwrap();
    let hash_v1 = compute_publish_render_hash(&load_sidecar(&photo), &root.join("out"), "{}");
    let hash_v2 = compute_publish_render_hash(&load_sidecar(&photo), &new_out, "{}");
    assert_ne!(
        hash_v1, hash_v2,
        "changing target_dir must invalidate publish render hash"
    );

    svc.update_publish_service(pub_id, "Web", &new_out, "{}")
        .unwrap();
    let gen3 = svc.list_publish_items(pub_id).unwrap()[0].item_generation;
    assert!(
        gen3 > gen2,
        "update_publish_service must bump item_generation"
    );
    assert!(
        !svc.mark_publish_item_published_for_generation(
            pub_id, &photo, gen2, &hash_v1, &receipt, 300
        )
        .unwrap(),
        "stale gen2 completion must be rejected after update_publish_service"
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn move_and_cyclic_batch_rename_migrate_owned_ai_caches_and_preflight_sidecars() {
    use rawr_platform::ai_cache::{
        cache_filename_for_media_generation, resolve_owned_ai_cache_path,
    };

    let root =
        std::env::temp_dir().join(format!("rawr_move_rename_ai_cache_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let src_dir = root.join("src");
    let dst_dir = root.join("dst");
    let cache_root = root.join("cache");
    let ai_cache_dir = root.join("ai_enhance");
    std::fs::create_dir_all(&src_dir).unwrap();
    std::fs::create_dir_all(&dst_dir).unwrap();
    std::fs::create_dir_all(&ai_cache_dir).unwrap();

    let p_a = src_dir.join("A.jpg");
    let p_b = src_dir.join("B.jpg");
    std::fs::write(&p_a, b"photo-a").unwrap();
    std::fs::write(&p_b, b"photo-b").unwrap();

    let fname_a = cache_filename_for_media_generation(&p_a, "denoise");
    let fname_b = cache_filename_for_media_generation(&p_b, "denoise");
    std::fs::write(ai_cache_dir.join(&fname_a), valid_cache(1)).unwrap();
    std::fs::write(ai_cache_dir.join(&fname_b), valid_cache(2)).unwrap();

    let mut sc_a = SidecarDocument::default();
    sc_a.ai_enhance.denoise_cache_file = Some(fname_a.clone());
    sc_a.ai_enhance.denoise_enabled = true;
    save_sidecar(&p_a, &sc_a).unwrap();

    let mut sc_b = SidecarDocument::default();
    sc_b.ai_enhance.denoise_cache_file = Some(fname_b.clone());
    sc_b.ai_enhance.denoise_enabled = true;
    save_sidecar(&p_b, &sc_b).unwrap();

    let mut svc = CatalogService::new(&cache_root).unwrap();
    svc.set_ai_cache_dir(ai_cache_dir.clone());
    svc.open_folder(src_dir.clone()).unwrap();

    // 1. Cyclic rename swap A.jpg <-> B.jpg must preserve each photo's AI cache ownership & payload.
    let swap_previews = vec![
        crate::BatchRenamePreview {
            old_path: p_a.clone(),
            new_path: p_b.clone(),
            old_name: "A.jpg".to_owned(),
            new_name: "B.jpg".to_owned(),
            conflict: false,
        },
        crate::BatchRenamePreview {
            old_path: p_b.clone(),
            new_path: p_a.clone(),
            old_name: "B.jpg".to_owned(),
            new_name: "A.jpg".to_owned(),
            conflict: false,
        },
    ];
    crate::execute_batch_rename(&svc, &swap_previews).unwrap();

    // Old A (now at B.jpg) must own a valid AI cache containing the first payload!
    let sc_now_b = load_sidecar(&p_b);
    let new_fname_at_b = sc_now_b
        .ai_enhance
        .denoise_cache_file
        .as_deref()
        .expect("migrated denoise filename at B.jpg");
    let resolved_b =
        resolve_owned_ai_cache_path(&ai_cache_dir, &p_b, "denoise", new_fname_at_b).unwrap();
    assert_eq!(std::fs::read(&resolved_b).unwrap(), valid_cache(1));

    let sc_now_a = load_sidecar(&p_a);
    let new_fname_at_a = sc_now_a
        .ai_enhance
        .denoise_cache_file
        .as_deref()
        .expect("migrated denoise filename at A.jpg");
    let resolved_a =
        resolve_owned_ai_cache_path(&ai_cache_dir, &p_a, "denoise", new_fname_at_a).unwrap();
    assert_eq!(std::fs::read(&resolved_a).unwrap(), valid_cache(2));

    // 2. Folder move must reject pre-existing destination sidecar collision before moving media.
    let colliding_sc = dst_dir.join("B.rawr.json");
    std::fs::write(&colliding_sc, b"existing-unrelated-sidecar").unwrap();
    assert!(
        svc.move_photos_to_folder(std::slice::from_ref(&p_b), &dst_dir)
            .is_err()
    );
    assert!(
        p_b.is_file(),
        "media must remain unmoved on sidecar collision"
    );
    assert_eq!(
        std::fs::read(&colliding_sc).unwrap(),
        b"existing-unrelated-sidecar"
    );
    std::fs::remove_file(&colliding_sc).unwrap();

    // 3. Folder move must ALSO reject an unrelated destination `.xmp` even if the source
    //    photo has no `.xmp`.
    let _ = std::fs::remove_file(src_dir.join("B.xmp"));
    let unrelated_xmp = dst_dir.join("B.xmp");
    std::fs::write(&unrelated_xmp, b"unrelated-xmp").unwrap();
    assert!(
        svc.move_photos_to_folder(std::slice::from_ref(&p_b), &dst_dir)
            .is_err(),
        "folder move must reserve destination .xmp even when source has none"
    );
    assert!(p_b.is_file());
    assert_eq!(std::fs::read(&unrelated_xmp).unwrap(), b"unrelated-xmp");
    std::fs::remove_file(&unrelated_xmp).unwrap();

    // 4. Clean folder move migrates owned AI cache to dst_dir/B.jpg and prunes old generation.
    let moved = svc
        .move_photos_to_folder(std::slice::from_ref(&p_b), &dst_dir)
        .unwrap();
    assert!(moved.warnings.is_empty());
    let dst_b = &moved.moved_pairs[0].1;
    let sc_moved = load_sidecar(dst_b);
    let moved_fname = sc_moved
        .ai_enhance
        .denoise_cache_file
        .as_deref()
        .expect("migrated denoise filename after folder move");
    let resolved_moved =
        resolve_owned_ai_cache_path(&ai_cache_dir, dst_b, "denoise", moved_fname).unwrap();
    assert_eq!(std::fs::read(&resolved_moved).unwrap(), valid_cache(1));
    assert!(
        !resolved_b.exists(),
        "superseded old cache generation should be pruned"
    );

    // 5. Subfolder rename must ALSO migrate AI cache ownership for photos inside the folder.
    let renamed_outcome = svc.rename_subfolder(&dst_dir, "dst_renamed").unwrap();
    assert!(renamed_outcome.warnings.is_empty());
    let renamed_dir = renamed_outcome.new_dir;
    let renamed_b = renamed_dir.join("B.jpg");
    let sc_sub = load_sidecar(&renamed_b);
    let sub_fname = sc_sub
        .ai_enhance
        .denoise_cache_file
        .as_deref()
        .expect("migrated denoise filename after subfolder rename");
    let resolved_sub =
        resolve_owned_ai_cache_path(&ai_cache_dir, &renamed_b, "denoise", sub_fname).unwrap();
    assert_eq!(std::fs::read(&resolved_sub).unwrap(), valid_cache(1));
    assert!(!resolved_moved.exists());

    // 6. Batch rename with a stale `conflict: false` preview must revalidate live disk state
    //    and refuse to overwrite an unrelated file created after preview generation.
    let racer = renamed_dir.join("RACER.jpg");
    std::fs::write(&racer, b"UNRELATED-ORIGINAL").unwrap();
    let stale_preview = vec![crate::BatchRenamePreview {
        old_path: renamed_b.clone(),
        new_path: racer.clone(),
        old_name: "B.jpg".to_owned(),
        new_name: "RACER.jpg".to_owned(),
        conflict: false,
    }];
    assert!(
        crate::execute_batch_rename(&svc, &stale_preview).is_err(),
        "execute_batch_rename must revalidate live disk conflicts instead of trusting cached preview"
    );
    assert_eq!(std::fs::read(&racer).unwrap(), b"UNRELATED-ORIGINAL");
    assert!(renamed_b.is_file());

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn relocation_lock_blocks_concurrent_scan_and_strict_staging_fails_closed() {
    use rawr_platform::ai_cache::cache_filename_for_media_generation;

    let root = std::env::temp_dir().join(format!(
        "rawr_reloc_lock_strict_stage_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    let src_dir = root.join("src");
    let dst_dir = root.join("dst");
    let cache_root = root.join("cache");
    let ai_cache_dir = root.join("ai_enhance");
    std::fs::create_dir_all(&src_dir).unwrap();
    std::fs::create_dir_all(&dst_dir).unwrap();
    std::fs::create_dir_all(&ai_cache_dir).unwrap();

    let photo = src_dir.join("SHOT.jpg");
    image::RgbImage::from_pixel(16, 16, image::Rgb([80, 90, 100]))
        .save(&photo)
        .unwrap();

    let mut svc = CatalogService::new(&cache_root).unwrap();
    svc.set_ai_cache_dir(ai_cache_dir.clone());
    svc.open_folder(src_dir.clone()).unwrap();

    // 1. While relocation lock is held exclusively, a second connection's scan MUST fail with
    //    DbError::StaleScan instead of enumerating a half-moved folder and pruning rows.
    let svc2 = CatalogService::new(&cache_root).unwrap();
    let reloc_guard = svc.lock_relocation_exclusive().unwrap();
    let scan_err = svc2
        .scan_folder(&src_dir)
        .expect_err("scan must yield StaleScan while relocation lock is held");
    assert!(matches!(scan_err, DbError::StaleScan));
    drop(reloc_guard);
    assert_eq!(svc2.scan_folder(&src_dir).unwrap(), 1);

    // 2. Dual sidecars on destination (`SHOT.jpg.xmp` alongside empty `SHOT.xmp`) must block move.
    let full_name_xmp = dst_dir.join("SHOT.jpg.xmp");
    std::fs::write(&full_name_xmp, b"<x:xmpmeta/>").unwrap();
    assert!(
        svc.move_photos_to_folder(std::slice::from_ref(&photo), &dst_dir)
            .is_err(),
        "move must reject pre-existing full-filename destination sidecar"
    );
    assert!(photo.is_file());
    std::fs::remove_file(&full_name_xmp).unwrap();

    // 3. Missing owned AI cache referenced by `.rawr.json` must fail closed before moving media.
    let missing_fname = cache_filename_for_media_generation(&photo, "denoise");
    let mut sc = SidecarDocument::default();
    sc.ai_enhance.denoise_enabled = true;
    sc.ai_enhance.denoise_cache_file = Some(missing_fname);
    save_sidecar(&photo, &sc).unwrap();
    assert!(
        svc.move_photos_to_folder(std::slice::from_ref(&photo), &dst_dir)
            .is_err(),
        "move must fail closed when referenced AI cache file is missing on disk"
    );
    assert!(photo.is_file());

    let _ = std::fs::remove_dir_all(&root);
}

pub(crate) fn valid_cache(sample: u8) -> Vec<u8> {
    let metadata = serde_json::to_vec(&rawr_core::PhotoMetadata::default()).unwrap();
    let mut data = b"RAWRAI01".to_vec();
    for n in [1u32, 1, metadata.len() as u32] {
        data.extend(n.to_le_bytes());
    }
    data.extend(metadata);
    data.extend(4u64.to_le_bytes());
    data.extend([sample; 8]);
    data
}
