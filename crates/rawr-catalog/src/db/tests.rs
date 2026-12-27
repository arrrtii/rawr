use super::queries::escape_sql_glob;
#[cfg(any(target_os = "windows", target_os = "macos"))]
use super::queries::replace_path_prefix;
use super::{
    CatalogDb, CatalogEntry, CatalogFilter, CatalogScope, PublishItemStatus, SmartCollectionRule,
    SortField, compute_recipe_hash, evaluate_publish_item_status,
};
use rawr_core::{ColorLabel, EditRecipe, PhotoCuration, PickFlag};
use rusqlite::{Connection, params};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

fn sample_entry(folder: &Path, name: &str) -> CatalogEntry {
    CatalogEntry {
        path: folder.join(name),
        folder: folder.to_path_buf(),
        file_name: name.to_owned(),
        file_size: 42_000_000,
        mtime_unix: 1_700_000_000,
        rating: 0,
        flag: PickFlag::Unflagged,
        color_label: ColorLabel::None,
        is_edited: false,
        camera_model: Some("Sony A7RV".to_owned()),
        lens: Some("FE 50mm F1.4 GM".to_owned()),
        iso: Some(400),
        aperture: Some(2.8),
        focal_mm: Some(50.0),
        shutter: Some("1/500s".to_owned()),
        capture_date: Some("2025-08-14".to_owned()),
        keywords: vec![],
        title: None,
        caption: None,
        creator: None,
        copyright: None,
        in_quick_collection: false,
        stack_id: None,
        stack_rank: 0,
        stack_count: 1,
        gps_lat: None,
        gps_lon: None,
        capture_timestamp_unix: None,
        is_video: false,
        has_smart_preview: false,
    }
}

#[test]
fn sqlite_index_filters_and_sorts() {
    let db = CatalogDb::open_in_memory().unwrap();
    let folder = PathBuf::from("/shoots/tokyo");
    for (idx, (rating, flag, date)) in [
        (5, PickFlag::Picked, "2025-08-16"),
        (2, PickFlag::Unflagged, "2025-08-14"),
        (0, PickFlag::Rejected, "2025-08-15"),
    ]
    .into_iter()
    .enumerate()
    {
        let mut e = sample_entry(&folder, &format!("DSC000{idx}.ARW"));
        e.mtime_unix = 1_700_000_000 + idx as i64;
        e.rating = rating;
        e.flag = flag;
        e.is_edited = idx == 0;
        e.capture_date = Some(date.to_owned());
        db.upsert_entry(&e).unwrap();
    }

    let picked = db
        .query_folder(
            &folder,
            &CatalogFilter {
                flag: Some(PickFlag::Picked),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(picked.len(), 1);
    assert_eq!(picked[0].rating, 5);

    let rated = db
        .query_folder(
            &folder,
            &CatalogFilter {
                min_rating: 2,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(rated.len(), 2);

    let by_date = db
        .query_folder(
            &folder,
            &CatalogFilter {
                sort_by: SortField::CaptureDate,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(by_date[0].capture_date.as_deref(), Some("2025-08-14"));
    assert_eq!(by_date[1].capture_date.as_deref(), Some("2025-08-15"));
    assert_eq!(by_date[2].capture_date.as_deref(), Some("2025-08-16"));
}

#[test]
fn migrates_legacy_photos_schema_cleanly() {
    let dir = std::env::temp_dir().join(format!("rawr_migrate_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let db_path = dir.join("legacy.sqlite");

    // Create legacy DB without new columns.
    {
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "CREATE TABLE photos (
                path TEXT PRIMARY KEY,
                folder TEXT NOT NULL,
                file_name TEXT NOT NULL,
                file_size INTEGER NOT NULL,
                mtime_unix INTEGER NOT NULL,
                rating INTEGER NOT NULL DEFAULT 0,
                flag INTEGER NOT NULL DEFAULT 0,
                color_label INTEGER NOT NULL DEFAULT 0,
                is_edited INTEGER NOT NULL DEFAULT 0,
                camera_model TEXT,
                lens TEXT,
                iso INTEGER,
                aperture REAL,
                focal_mm REAL,
                shutter TEXT
            );",
        )
        .unwrap();
        conn.execute(
            "INSERT INTO photos (path, folder, file_name, file_size, mtime_unix, rating)
             VALUES ('/old/IMG_1.ARW', '/old', 'IMG_1.ARW', 1000, 100, 4)",
            [],
        )
        .unwrap();
    }

    let db = CatalogDb::open(&db_path).unwrap();
    let entries = db
        .query_scope(&CatalogScope::AllPhotos, &CatalogFilter::default())
        .unwrap();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].rating, 4);
    assert_eq!(entries[0].stack_count, 1);
    assert_eq!(entries[0].creator, None);
    assert_eq!(entries[0].copyright, None);
    assert!(!entries[0].in_quick_collection);

    // Migrated DB supports Quick Collection operations immediately.
    assert_eq!(db.quick_collection_count().unwrap(), 0);
    db.set_quick_collection(Path::new("/old/IMG_1.ARW"), true)
        .unwrap();
    assert_eq!(db.quick_collection_count().unwrap(), 1);
    let qc = db
        .query_scope(&CatalogScope::QuickCollection, &CatalogFilter::default())
        .unwrap();
    assert_eq!(qc.len(), 1);
    assert!(qc[0].in_quick_collection);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn quick_collection_scope_helpers_and_iptc_fields() {
    let db = CatalogDb::open_in_memory().unwrap();
    let folder = PathBuf::from("/shoots/editorial");

    let mut e1 = sample_entry(&folder, "ED_01.ARW");
    e1.camera_model = Some("Leica Q3".to_owned());
    e1.creator = Some("  Ansel Adams  ".to_owned());
    e1.copyright = Some("© 2025 Ansel Adams".to_owned());
    e1.in_quick_collection = true;

    let mut e2 = sample_entry(&folder, "ED_02.ARW");
    e2.camera_model = Some("Sony A7RV".to_owned());
    e2.creator = Some("   ".to_owned());
    e2.copyright = None;
    e2.in_quick_collection = false;

    let mut e3 = sample_entry(&folder, "ED_03.ARW");
    e3.camera_model = Some("Fujifilm GFX100 II".to_owned());
    e3.in_quick_collection = false;

    for e in [&e1, &e2, &e3] {
        db.upsert_entry(e).unwrap();
    }

    assert_eq!(db.quick_collection_count().unwrap(), 1);
    let qc = db
        .query_scope(&CatalogScope::QuickCollection, &CatalogFilter::default())
        .unwrap();
    assert_eq!(qc.len(), 1);
    assert_eq!(qc[0].file_name, "ED_01.ARW");
    assert_eq!(qc[0].creator.as_deref(), Some("Ansel Adams"));
    assert_eq!(qc[0].copyright.as_deref(), Some("© 2025 Ansel Adams"));
    assert!(qc[0].in_quick_collection);

    // Blank creator normalized to None.
    let all = db
        .query_scope(&CatalogScope::AllPhotos, &CatalogFilter::default())
        .unwrap();
    let ed2 = all.iter().find(|e| e.file_name == "ED_02.ARW").unwrap();
    assert_eq!(ed2.creator, None);
    assert!(!ed2.in_quick_collection);

    // Add ED_02 via set_quick_collection and verify facets & count.
    db.set_quick_collection(&e2.path, true).unwrap();
    assert_eq!(db.quick_collection_count().unwrap(), 2);

    let qc_facets = db.query_facets(&CatalogScope::QuickCollection).unwrap();
    assert_eq!(qc_facets.cameras, vec!["Leica Q3", "Sony A7RV"]);

    // Search text matches creator and copyright.
    let by_creator = db
        .query_scope(
            &CatalogScope::QuickCollection,
            &CatalogFilter {
                search_text: "Ansel".to_owned(),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(by_creator.len(), 1);
    assert_eq!(by_creator[0].file_name, "ED_01.ARW");

    // update_curation_and_edit_state updates creator, copyright, and in_quick_collection.
    let curation = PhotoCuration {
        creator: Some("Dorothea Lange".to_owned()),
        copyright: Some("© 2025 Studio Archive".to_owned()),
        in_quick_collection: true,
        ..Default::default()
    };
    db.update_curation_and_edit_state(&e3.path, &curation, true)
        .unwrap();
    assert_eq!(db.quick_collection_count().unwrap(), 3);

    let qc_three = db
        .query_scope(&CatalogScope::QuickCollection, &CatalogFilter::default())
        .unwrap();
    let ed3 = qc_three
        .iter()
        .find(|e| e.file_name == "ED_03.ARW")
        .unwrap();
    assert_eq!(ed3.creator.as_deref(), Some("Dorothea Lange"));
    assert_eq!(ed3.copyright.as_deref(), Some("© 2025 Studio Archive"));
    assert!(ed3.in_quick_collection);

    // Remove single entry, then clear all.
    db.set_quick_collection(&e2.path, false).unwrap();
    assert_eq!(db.quick_collection_count().unwrap(), 2);

    db.clear_quick_collection().unwrap();
    assert_eq!(db.quick_collection_count().unwrap(), 0);
    assert!(
        db.query_scope(&CatalogScope::QuickCollection, &CatalogFilter::default())
            .unwrap()
            .is_empty()
    );
}

#[test]
fn albums_crud_and_membership() {
    let db = CatalogDb::open_in_memory().unwrap();
    let folder = PathBuf::from("/shoots/kyoto");
    let e1 = sample_entry(&folder, "A.ARW");
    let e2 = sample_entry(&folder, "B.ARW");
    db.upsert_entry(&e1).unwrap();
    db.upsert_entry(&e2).unwrap();

    let album_id = db.create_album("Favorites").unwrap();
    db.rename_album(album_id, "Kyoto Selects").unwrap();
    let added = db
        .add_photos_to_album(album_id, &[e1.path.clone(), e2.path.clone()])
        .unwrap();
    assert_eq!(added, 2);

    let albums = db.list_albums().unwrap();
    assert_eq!(albums.len(), 1);
    assert_eq!(albums[0].name, "Kyoto Selects");
    assert_eq!(albums[0].photo_count, 2);
    assert_eq!(db.albums_for_photo(&e1.path).unwrap(), vec![album_id]);

    let in_album = db
        .query_scope(&CatalogScope::Album(album_id), &CatalogFilter::default())
        .unwrap();
    assert_eq!(in_album.len(), 2);

    let removed = db
        .remove_photos_from_album(album_id, std::slice::from_ref(&e2.path))
        .unwrap();
    assert_eq!(removed, 1);
    assert_eq!(db.list_albums().unwrap()[0].photo_count, 1);

    db.delete_album(album_id).unwrap();
    assert!(db.list_albums().unwrap().is_empty());
}

#[test]
fn smart_collections_rules_and_live_counts() {
    let db = CatalogDb::open_in_memory().unwrap();
    db.ensure_default_smart_collections().unwrap();
    // Calling twice must be idempotent.
    db.ensure_default_smart_collections().unwrap();
    assert_eq!(db.list_smart_collections().unwrap().len(), 3);

    let folder = PathBuf::from("/shoots/night");
    let mut e1 = sample_entry(&folder, "NIGHT_01.ARW");
    e1.rating = 5;
    e1.flag = PickFlag::Picked;
    e1.is_edited = true;
    e1.iso = Some(3200);
    e1.keywords = vec!["street".to_owned(), "neon".to_owned()];

    let mut e2 = sample_entry(&folder, "DAY_01.ARW");
    e2.rating = 3;
    e2.iso = Some(100);
    e2.camera_model = Some("Canon EOS R5".to_owned());
    e2.lens = Some("RF 28-70mm F2".to_owned());
    e2.keywords = vec!["portrait".to_owned()];

    db.upsert_entry(&e1).unwrap();
    db.upsert_entry(&e2).unwrap();

    let defaults = db.list_smart_collections().unwrap();
    assert_eq!(defaults[0].name, "5-Star Picks");
    assert_eq!(defaults[0].photo_count, 1);
    assert_eq!(defaults[1].name, "Edited Photos");
    assert_eq!(defaults[1].photo_count, 1);
    assert_eq!(defaults[2].name, "High ISO (1600+)");
    assert_eq!(defaults[2].photo_count, 1);

    let custom_id = db
        .create_smart_collection(
            "Canon Portraits",
            &SmartCollectionRule {
                camera_contains: Some("canon".to_owned()),
                lens_contains: Some("28-70".to_owned()),
                keyword: Some("portrait".to_owned()),
                max_iso: Some(400),
                ..Default::default()
            },
        )
        .unwrap();
    let sc = db.get_smart_collection(custom_id).unwrap().unwrap();
    assert_eq!(sc.photo_count, 1);

    let matched = db
        .query_scope(
            &CatalogScope::SmartCollection(custom_id),
            &CatalogFilter::default(),
        )
        .unwrap();
    assert_eq!(matched.len(), 1);
    assert_eq!(matched[0].file_name, "DAY_01.ARW");

    db.update_smart_collection(
        custom_id,
        "Sony Neon",
        &SmartCollectionRule {
            camera_contains: Some("sony".to_owned()),
            keyword: Some("neon".to_owned()),
            ..Default::default()
        },
    )
    .unwrap();
    let updated = db.get_smart_collection(custom_id).unwrap().unwrap();
    assert_eq!(updated.name, "Sony Neon");
    assert_eq!(updated.photo_count, 1);

    db.delete_smart_collection(custom_id).unwrap();
    assert!(db.get_smart_collection(custom_id).unwrap().is_none());
}

#[test]
fn stacks_collapse_expand_promote_and_unstack() {
    let db = CatalogDb::open_in_memory().unwrap();
    let folder = PathBuf::from("/shoots/bracket");
    let e1 = sample_entry(&folder, "BRK_01.ARW");
    let e2 = sample_entry(&folder, "BRK_02.ARW");
    let e3 = sample_entry(&folder, "BRK_03.ARW");
    let solo = sample_entry(&folder, "SOLO.ARW");
    for e in [&e1, &e2, &e3, &solo] {
        db.upsert_entry(e).unwrap();
    }

    // Stacking fewer than 2 photos errors.
    assert!(db.stack_photos(std::slice::from_ref(&e1.path)).is_err());

    let sid = db
        .stack_photos(&[e1.path.clone(), e2.path.clone(), e3.path.clone()])
        .unwrap();

    // Default filter collapses stack to rank 0 cover photo + solo photo.
    let collapsed = db.query_folder(&folder, &CatalogFilter::default()).unwrap();
    assert_eq!(collapsed.len(), 2);
    let cover = collapsed.iter().find(|e| e.stack_id == Some(sid)).unwrap();
    assert_eq!(cover.file_name, "BRK_01.ARW");
    assert_eq!(cover.stack_rank, 0);
    assert_eq!(cover.stack_count, 3);

    // Expand stack via expanded_stacks.
    let expanded = db
        .query_folder(
            &folder,
            &CatalogFilter {
                expanded_stacks: vec![sid],
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(expanded.len(), 4);

    // Promote BRK_03 to top of stack.
    db.promote_to_stack_top(&e3.path).unwrap();
    let after_promote = db.query_folder(&folder, &CatalogFilter::default()).unwrap();
    let new_cover = after_promote
        .iter()
        .find(|e| e.stack_id == Some(sid))
        .unwrap();
    assert_eq!(new_cover.file_name, "BRK_03.ARW");
    assert_eq!(new_cover.stack_rank, 0);
    assert_eq!(new_cover.stack_count, 3);

    // Unstacking using just the cover path dissolves the whole stack.
    db.unstack_photos(std::slice::from_ref(&e3.path)).unwrap();
    let after_unstack = db.query_folder(&folder, &CatalogFilter::default()).unwrap();
    assert_eq!(after_unstack.len(), 4);
    assert!(
        after_unstack
            .iter()
            .all(|e| e.stack_id.is_none() && e.stack_count == 1)
    );
}

#[test]
fn scope_recursive_search_and_facets() {
    let db = CatalogDb::open_in_memory().unwrap();
    let root = PathBuf::from("/library/2025");
    let sub = root.join("august");
    let sibling = PathBuf::from("/library/2025_archive");

    let mut a = sample_entry(&root, "A.ARW");
    a.camera_model = Some("Sony A7RV".to_owned());
    a.lens = Some("FE 35mm F1.4 GM".to_owned());
    a.keywords = vec!["travel".to_owned(), "city".to_owned()];
    a.title = Some("Shibuya Dusk".to_owned());
    a.capture_date = Some("2025-08-10".to_owned());

    let mut b = sample_entry(&sub, "B.ARW");
    b.camera_model = Some("Fujifilm X-T5".to_owned());
    b.lens = Some("XF 23mm F1.4".to_owned());
    b.keywords = vec!["travel".to_owned(), "food".to_owned()];
    b.caption = Some("Ramen shop alley".to_owned());
    b.capture_date = Some("2025-08-12".to_owned());

    let mut c = sample_entry(&sibling, "C.ARW");
    c.camera_model = Some("Nikon Z8".to_owned());
    c.capture_date = Some("2025-01-01".to_owned());

    for e in [&a, &b, &c] {
        db.upsert_entry(e).unwrap();
    }

    assert_eq!(db.count_all_photos().unwrap(), 3);

    let rec = db
        .query_scope(
            &CatalogScope::FolderRecursive(root.clone()),
            &CatalogFilter::default(),
        )
        .unwrap();
    assert_eq!(rec.len(), 2);

    let facets = db
        .query_facets(&CatalogScope::FolderRecursive(root.clone()))
        .unwrap();
    assert_eq!(facets.cameras, vec!["Fujifilm X-T5", "Sony A7RV"]);
    assert_eq!(facets.lenses, vec!["FE 35mm F1.4 GM", "XF 23mm F1.4"]);
    assert_eq!(facets.keywords, vec!["city", "food", "travel"]);
    assert_eq!(facets.dates, vec!["2025-08-10", "2025-08-12"]);

    // Search across title, caption, keyword, and EXIF facet filter.
    let by_caption = db
        .query_scope(
            &CatalogScope::AllPhotos,
            &CatalogFilter {
                search_text: "ramen".to_owned(),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(by_caption.len(), 1);
    assert_eq!(by_caption[0].file_name, "B.ARW");

    let by_date = db
        .query_scope(
            &CatalogScope::AllPhotos,
            &CatalogFilter {
                capture_date: Some("2025-08".to_owned()),
                keyword: Some("city".to_owned()),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(by_date.len(), 1);
    assert_eq!(by_date[0].file_name, "A.ARW");
}

#[test]
fn people_crud_and_person_scope() {
    let db = CatalogDb::open_in_memory().unwrap();
    let folder = PathBuf::from("/shoots/wedding");
    let e1 = sample_entry(&folder, "P1.ARW");
    let e2 = sample_entry(&folder, "P2.ARW");
    let e3 = sample_entry(&folder, "P3.ARW");
    for e in [&e1, &e2, &e3] {
        db.upsert_entry(e).unwrap();
    }

    let alice_id = db.create_or_get_person("Alice").unwrap();
    // Case-insensitive idempotent lookup returns same ID.
    assert_eq!(db.create_or_get_person("alice").unwrap(), alice_id);
    let bob_id = db.create_or_get_person("Bob").unwrap();
    assert_ne!(alice_id, bob_id);

    assert_eq!(
        db.tag_person_on_photos(alice_id, &[e1.path.clone(), e2.path.clone()])
            .unwrap(),
        2
    );
    assert_eq!(
        db.tag_person_on_photos(bob_id, std::slice::from_ref(&e2.path))
            .unwrap(),
        1
    );

    let people = db.list_people().unwrap();
    assert_eq!(people.len(), 2);
    assert_eq!(people[0].name, "Alice");
    assert_eq!(people[0].photo_count, 2);
    assert_eq!(people[1].name, "Bob");
    assert_eq!(people[1].photo_count, 1);

    let alice_photos = db
        .query_scope(&CatalogScope::Person(alice_id), &CatalogFilter::default())
        .unwrap();
    assert_eq!(alice_photos.len(), 2);
    assert_eq!(
        db.people_for_photo(&e2.path).unwrap(),
        vec![alice_id, bob_id]
    );

    db.rename_person(alice_id, "Alice Smith").unwrap();
    assert_eq!(db.list_people().unwrap()[0].name, "Alice Smith");

    assert_eq!(
        db.untag_person_from_photos(alice_id, std::slice::from_ref(&e1.path))
            .unwrap(),
        1
    );
    assert_eq!(db.list_people().unwrap()[0].photo_count, 1);

    db.delete_person(bob_id).unwrap();
    assert_eq!(db.list_people().unwrap().len(), 1);
    assert!(
        db.query_scope(&CatalogScope::Person(bob_id), &CatalogFilter::default())
            .unwrap()
            .is_empty()
    );
}

#[test]
fn hierarchical_keyword_query_matches_ancestors_without_false_positives() {
    let db = CatalogDb::open_in_memory().unwrap();
    let folder = PathBuf::from("/shoots/alps");

    let mut e1 = sample_entry(&folder, "EXACT.ARW");
    e1.keywords = vec!["Europe".to_owned()];

    let mut e2 = sample_entry(&folder, "CHILD_GT.ARW");
    e2.keywords = vec!["Europe > Alps > Matterhorn".to_owned()];

    let mut e3 = sample_entry(&folder, "CHILD_SLASH.ARW");
    e3.keywords = vec!["Europe/Alps/Eiger".to_owned()];

    let mut e4 = sample_entry(&folder, "UNRELATED.ARW");
    e4.keywords = vec!["European".to_owned()];

    for e in [&e1, &e2, &e3, &e4] {
        db.upsert_entry(e).unwrap();
    }

    let europe = db
        .query_scope(
            &CatalogScope::AllPhotos,
            &CatalogFilter {
                keyword: Some("Europe".to_owned()),
                ..Default::default()
            },
        )
        .unwrap();
    let names: Vec<&str> = europe.iter().map(|e| e.file_name.as_str()).collect();
    assert_eq!(names, vec!["CHILD_GT.ARW", "CHILD_SLASH.ARW", "EXACT.ARW"]);

    let alps = db
        .query_scope(
            &CatalogScope::AllPhotos,
            &CatalogFilter {
                keyword: Some("Europe > Alps".to_owned()),
                ..Default::default()
            },
        )
        .unwrap();
    let alps_names: Vec<&str> = alps.iter().map(|e| e.file_name.as_str()).collect();
    assert_eq!(alps_names, vec!["CHILD_GT.ARW", "CHILD_SLASH.ARW"]);

    let matterhorn = db
        .query_scope(
            &CatalogScope::AllPhotos,
            &CatalogFilter {
                keyword: Some("Europe / Alps / Matterhorn".to_owned()),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(matterhorn.len(), 1);
    assert_eq!(matterhorn[0].file_name, "CHILD_GT.ARW");
}

#[test]
fn publish_services_crud_hashing_and_status_evaluation() {
    let db = CatalogDb::open_in_memory().unwrap();
    let root = std::env::temp_dir().join(format!("rawr_pub_db_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let export_dir = root.join("client_delivery");
    let export_dir_v2 = root.join("client_delivery_final");
    std::fs::create_dir_all(&export_dir).unwrap();

    // Validation rejects empty names or target directories.
    assert!(db.create_publish_service("   ", &export_dir, "{}").is_err());
    assert!(
        db.create_publish_service("Portfolio", Path::new(""), "{}")
            .is_err()
    );

    let svc_id = db
        .create_publish_service("Client Delivery", &export_dir, r#"{"quality":92}"#)
        .unwrap();
    let listed = db.list_publish_services().unwrap();
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].id, svc_id);
    assert_eq!(listed[0].name, "Client Delivery");
    assert_eq!(listed[0].target_dir, export_dir);
    assert_eq!(listed[0].export_settings_json, r#"{"quality":92}"#);
    assert_eq!(listed[0].total_count, 0);
    assert_eq!(listed[0].pending_count, 0);

    // Update name, target_dir, and export settings.
    db.update_publish_service(svc_id, "Web Portfolio", &export_dir_v2, "")
        .unwrap();
    let fetched = db.get_publish_service(svc_id).unwrap().unwrap();
    assert_eq!(fetched.name, "Web Portfolio");
    assert_eq!(fetched.target_dir, export_dir_v2);
    assert_eq!(fetched.export_settings_json, "{}");

    // Add photos (INSERT OR IGNORE is idempotent).
    let folder = PathBuf::from("/shoots/publish");
    let e1 = sample_entry(&folder, "PUB_01.ARW");
    let e2 = sample_entry(&folder, "PUB_02.ARW");
    db.upsert_entry(&e1).unwrap();
    db.upsert_entry(&e2).unwrap();

    assert_eq!(
        db.add_photos_to_publish_service(svc_id, &[e1.path.clone(), e2.path.clone()])
            .unwrap(),
        2
    );
    assert_eq!(
        db.add_photos_to_publish_service(svc_id, std::slice::from_ref(&e1.path))
            .unwrap(),
        0
    );
    assert_eq!(
        db.publish_services_for_photo(&e1.path).unwrap(),
        vec![svc_id]
    );

    let rec = db.get_publish_service(svc_id).unwrap().unwrap();
    assert_eq!(rec.total_count, 2);
    assert_eq!(rec.pending_count, 2);

    // Recipe hashing is deterministic, 16-char lowercase hex, and changes on edit.
    let base_recipe = EditRecipe::default();
    let hash_a = compute_recipe_hash(&base_recipe);
    let hash_b = compute_recipe_hash(&base_recipe);
    assert_eq!(hash_a, hash_b);
    assert_eq!(hash_a.len(), 16);
    assert!(
        hash_a
            .chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
    );

    let mut edited_recipe = base_recipe.clone();
    edited_recipe.exposure = 1.25;
    let edited_hash = compute_recipe_hash(&edited_recipe);
    assert_ne!(hash_a, edited_hash);

    // Never published -> NewToPublish.
    let items = db.list_publish_items(svc_id).unwrap();
    assert_eq!(items.len(), 2);
    assert_eq!(
        evaluate_publish_item_status(&items[0], &hash_a),
        PublishItemStatus::NewToPublish
    );

    // Mark PUB_01 published with a real output file on disk -> UpToDate.
    let out_file = export_dir.join("PUB_01.jpg");
    std::fs::write(&out_file, b"jpeg-bytes").unwrap();
    db.mark_publish_item_published(
        svc_id,
        &e1.path,
        &hash_a,
        &rawr_platform::PublishedFile::from_bytes(&out_file, b"jpeg-bytes"),
        1_750_000_000,
    )
    .unwrap();

    let rec_after = db.get_publish_service(svc_id).unwrap().unwrap();
    assert_eq!(rec_after.total_count, 2);
    assert_eq!(rec_after.pending_count, 1);

    let items_after = db.list_publish_items(svc_id).unwrap();
    let item1 = items_after
        .iter()
        .find(|i| i.photo_path == e1.path)
        .unwrap();
    assert_eq!(item1.published_mtime, 1_750_000_000);
    assert_eq!(
        item1.published_output_path.as_deref(),
        Some(out_file.as_path())
    );
    assert_eq!(
        evaluate_publish_item_status(item1, &hash_a),
        PublishItemStatus::UpToDate
    );

    // Current recipe differs -> ModifiedToRepublish.
    assert_eq!(
        evaluate_publish_item_status(item1, &edited_hash),
        PublishItemStatus::ModifiedToRepublish
    );

    // Output file removed from disk -> NewToPublish.
    std::fs::remove_file(&out_file).unwrap();
    assert_eq!(
        evaluate_publish_item_status(item1, &hash_a),
        PublishItemStatus::NewToPublish
    );

    // Remove one photo from service, then delete service.
    assert_eq!(
        db.remove_photos_from_publish_service(svc_id, std::slice::from_ref(&e2.path))
            .unwrap(),
        1
    );
    assert_eq!(db.list_publish_items(svc_id).unwrap().len(), 1);

    db.delete_publish_service(svc_id).unwrap();
    assert!(db.list_publish_services().unwrap().is_empty());
    assert!(db.list_publish_items(svc_id).unwrap().is_empty());

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn publish_service_scope_and_photo_lifecycle_sync() {
    let db = CatalogDb::open_in_memory().unwrap();
    let folder = PathBuf::from("/shoots/gallery");
    let mut e1 = sample_entry(&folder, "G1.ARW");
    e1.camera_model = Some("Leica M11".to_owned());
    let mut e2 = sample_entry(&folder, "G2.ARW");
    e2.camera_model = Some("Sony A7RV".to_owned());
    let e3 = sample_entry(&folder, "G3.ARW");
    for e in [&e1, &e2, &e3] {
        db.upsert_entry(e).unwrap();
    }

    let svc_id = db
        .create_publish_service("Gallery", Path::new("/exports/gallery"), "{}")
        .unwrap();
    db.add_photos_to_publish_service(svc_id, &[e1.path.clone(), e2.path.clone()])
        .unwrap();
    db.mark_publish_item_published(
        svc_id,
        &e1.path,
        "0123456789abcdef",
        &rawr_platform::PublishedFile::from_bytes(Path::new("/exports/gallery/G1.jpg"), b"first"),
        1_700_000_123,
    )
    .unwrap();

    // Scope query & facets return only photos belonging to the publish service.
    let scoped = db
        .query_scope(
            &CatalogScope::PublishService(svc_id),
            &CatalogFilter::default(),
        )
        .unwrap();
    assert_eq!(scoped.len(), 2);
    let facets = db
        .query_facets(&CatalogScope::PublishService(svc_id))
        .unwrap();
    assert_eq!(facets.cameras, vec!["Leica M11", "Sony A7RV"]);

    // rename_photo_path updates publish_items and preserves publish metadata.
    let renamed_g1 = folder.join("G1_renamed.ARW");
    db.rename_photo_path(&e1.path, &renamed_g1).unwrap();
    let items = db.list_publish_items(svc_id).unwrap();
    let tracked = items
        .iter()
        .find(|i| i.photo_path == renamed_g1)
        .expect("renamed photo should remain tracked in publish_items");
    assert_eq!(tracked.published_recipe_hash, "0123456789abcdef");
    assert_eq!(
        tracked.published_output_path.as_deref(),
        Some(Path::new("/exports/gallery/G1.jpg"))
    );

    // rename_folder_prefix rewrites publish_items paths cleanly.
    let new_folder = PathBuf::from("/shoots/gallery_2026");
    db.rename_folder_prefix(&folder, &new_folder).unwrap();
    let moved_g1 = new_folder.join("G1_renamed.ARW");
    let moved_g2 = new_folder.join("G2.ARW");
    let scoped_after_dir_rename = db
        .query_scope(
            &CatalogScope::PublishService(svc_id),
            &CatalogFilter::default(),
        )
        .unwrap();
    let paths: Vec<PathBuf> = scoped_after_dir_rename
        .into_iter()
        .map(|e| e.path)
        .collect();
    assert_eq!(paths, vec![moved_g1.clone(), moved_g2.clone()]);

    // remove_photo cleans up publish_items.
    db.remove_photo(&moved_g1).unwrap();
    let remaining = db.list_publish_items(svc_id).unwrap();
    assert_eq!(remaining.len(), 1);
    assert_eq!(remaining[0].photo_path, moved_g2);

    // prune_folder_except cleans up pruned photos from publish_items.
    db.prune_folder_except(&new_folder, &[]).unwrap();
    assert!(db.list_publish_items(svc_id).unwrap().is_empty());
    assert!(
        db.query_scope(
            &CatalogScope::PublishService(svc_id),
            &CatalogFilter::default(),
        )
        .unwrap()
        .is_empty()
    );
}

#[test]
fn upsert_entries_batch_inserts_and_updates_in_single_transaction() {
    let db = CatalogDb::open_in_memory().unwrap();
    let folder = PathBuf::from("/shoots/batch");

    // Empty batch is a clean no-op.
    db.upsert_entries_batch(&[]).unwrap();
    assert_eq!(db.count_all_photos().unwrap(), 0);

    let entries: Vec<CatalogEntry> = (0..25)
        .map(|i| {
            let mut e = sample_entry(&folder, &format!("BATCH_{i:03}.ARW"));
            e.rating = (i % 6) as u8;
            e.iso = Some(100 * (i as u32 + 1));
            e
        })
        .collect();

    db.upsert_entries_batch(&entries).unwrap();
    assert_eq!(db.count_all_photos().unwrap(), 25);

    // Second batch updates existing rows in place without duplicating.
    let mut updated = entries[0].clone();
    updated.rating = 5;
    updated.is_edited = true;
    db.upsert_entries_batch(&[updated]).unwrap();
    assert_eq!(db.count_all_photos().unwrap(), 25);

    let queried = db.query_folder(&folder, &CatalogFilter::default()).unwrap();
    let first = queried
        .iter()
        .find(|e| e.file_name == "BATCH_000.ARW")
        .unwrap();
    assert_eq!(first.rating, 5);
    assert!(first.is_edited);
}

#[test]
fn query_facets_handles_utf8_multibyte_capture_date_without_panic() {
    let db = CatalogDb::open_in_memory().unwrap();
    let folder = PathBuf::from("/shoots/utf8");

    // Byte index 10 falls right inside a multi-byte UTF-8 character (`月` = 3 bytes at 9..12).
    let mut e1 = sample_entry(&folder, "UTF8_1.ARW");
    e1.capture_date = Some("2025年08月14日 10:30:00".to_owned());

    let mut e2 = sample_entry(&folder, "UTF8_2.ARW");
    e2.capture_date = Some("2025-08-14T12:00:00Z".to_owned());

    db.upsert_entries_batch(&[e1, e2]).unwrap();

    let facets = db.query_facets(&CatalogScope::Folder(folder)).unwrap();
    assert_eq!(facets.dates, vec!["2025-08-14", "2025年08月14"]);
}

#[cfg(any(target_os = "windows", target_os = "macos"))]
#[test]
fn case_normalized_prune_and_replace_path_prefix() {
    let db = CatalogDb::open_in_memory().unwrap();
    let (
        folder,
        lower_existing_path,
        src_path,
        old_prefix,
        new_prefix,
        expected_replaced,
        trailing_folder,
    ) = if cfg!(target_os = "windows") {
        (
            PathBuf::from(r"C:\Shoots\CaseTest"),
            PathBuf::from("c:/shoots/casetest/img_001.arw"),
            r"C:\Shoots\CaseTest\Sub\IMG_001.ARW",
            Path::new("c:/shoots/casetest"),
            Path::new(r"D:\Archive\CaseTest"),
            PathBuf::from(r"D:\Archive\CaseTest\Sub\IMG_001.ARW"),
            Path::new("c:/shoots/casetest/"),
        )
    } else {
        (
            PathBuf::from("/Shoots/CaseTest"),
            PathBuf::from("/shoots/casetest/img_001.arw"),
            "/Shoots/CaseTest/Sub/IMG_001.ARW",
            Path::new("/shoots/casetest"),
            Path::new("/Archive/CaseTest"),
            PathBuf::from("/Archive/CaseTest/Sub/IMG_001.ARW"),
            Path::new("/shoots/casetest/"),
        )
    };

    let e1 = sample_entry(&folder, "IMG_001.ARW");
    db.upsert_entry(&e1).unwrap();

    // Different folder/drive casing must NOT accidentally prune the photo.
    let lower_existing = vec![lower_existing_path];
    db.prune_folder_except(&folder, &lower_existing).unwrap();
    assert_eq!(db.count_all_photos().unwrap(), 1);

    // Case-insensitive prefix replacement works across casing (and Windows separator) differences.
    let replaced = replace_path_prefix(src_path, old_prefix, new_prefix).unwrap();
    assert_eq!(replaced, expected_replaced);

    // Trailing separator + case/separator differences match consistently in Folder queries,
    // list_folder_paths, load_folder_exif_cache, and prune_folder_except.
    let queried = db
        .query_folder(trailing_folder, &CatalogFilter::default())
        .unwrap();
    assert_eq!(queried.len(), 1);
    assert_eq!(db.list_folder_paths(trailing_folder).unwrap().len(), 1);
    assert_eq!(
        db.load_folder_exif_cache(trailing_folder, false)
            .unwrap()
            .len(),
        1
    );
}

#[test]
fn escape_sql_glob_and_case_sensitive_glob_matching() {
    assert_eq!(escape_sql_glob("/photos/trip"), "/photos/trip");
    assert_eq!(
        escape_sql_glob("/photos/shoot[1]?*"),
        "/photos/shoot[[]1][?][*]"
    );

    let db = CatalogDb::open_in_memory().unwrap();
    let lower_sub = PathBuf::from("/photos/trip/day1");
    let upper_sub = PathBuf::from("/photos/Trip/day1");
    let glob_sub = PathBuf::from("/photos/shoot[1]?*/sub");
    db.upsert_entry(&sample_entry(&lower_sub, "A.ARW")).unwrap();
    db.upsert_entry(&sample_entry(&upper_sub, "B.ARW")).unwrap();
    db.upsert_entry(&sample_entry(&glob_sub, "C.ARW")).unwrap();

    // Direct SQLite GLOB check verifying case sensitivity and metacharacter escaping.
    let pat_lower = format!("{}/*", escape_sql_glob("/photos/trip"));
    let matched_lower: Vec<String> = db
        .conn
        .prepare("SELECT file_name FROM photos WHERE folder GLOB ?1")
        .unwrap()
        .query_map(params![pat_lower], |r| r.get(0))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(matched_lower, vec!["A.ARW"]);

    let pat_meta = format!("{}/*", escape_sql_glob("/photos/shoot[1]?*"));
    let matched_meta: Vec<String> = db
        .conn
        .prepare("SELECT file_name FROM photos WHERE folder GLOB ?1")
        .unwrap()
        .query_map(params![pat_meta], |r| r.get(0))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(matched_meta, vec!["C.ARW"]);

    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        let res = db
            .query_scope(
                &CatalogScope::FolderRecursive(PathBuf::from("/photos/trip/")),
                &CatalogFilter::default(),
            )
            .unwrap();
        assert_eq!(res.len(), 1);
        assert_eq!(res[0].file_name, "A.ARW");
    }
}

#[test]
fn prune_folder_recursive_except_removes_deleted_subdirectories_in_one_tx() {
    let db = CatalogDb::open_in_memory().unwrap();
    let root = PathBuf::from("/shoots/festival");
    let day1 = root.join("day1");
    let deleted_sub = root.join("deleted_day2");
    let unrelated = PathBuf::from("/shoots/festival_other");

    let e_root = sample_entry(&root, "ROOT.ARW");
    let e_day1 = sample_entry(&day1, "D1.ARW");
    let e_del = sample_entry(&deleted_sub, "GHOST.ARW");
    let e_other = sample_entry(&unrelated, "OTHER.ARW");
    for e in [&e_root, &e_day1, &e_del, &e_other] {
        db.upsert_entry(e).unwrap();
    }
    let album = db.create_album("Festival").unwrap();
    db.add_photos_to_album(album, &[e_day1.path.clone(), e_del.path.clone()])
        .unwrap();

    let keep: HashSet<PathBuf> = [e_root.path.clone(), e_day1.path.clone()]
        .into_iter()
        .collect();
    let removed = db.prune_folder_recursive_except(&root, &keep).unwrap();
    assert_eq!(removed, 1);

    // Deleted subdir ghost row removed from both photos and collection_items,
    // while surviving subdir and sibling prefix `/shoots/festival_other` remain intact.
    assert_eq!(db.count_all_photos().unwrap(), 3);
    let in_album = db
        .query_scope(&CatalogScope::Album(album), &CatalogFilter::default())
        .unwrap();
    assert_eq!(in_album.len(), 1);
    assert_eq!(in_album[0].file_name, "D1.ARW");
}

#[test]
fn rename_paths_batch_supports_cyclic_two_phase_swap_in_single_transaction() {
    let db = CatalogDb::open_in_memory().unwrap();
    let folder = PathBuf::from("/shoots/swap");
    let mut e1 = sample_entry(&folder, "A.ARW");
    e1.rating = 5;
    let mut e2 = sample_entry(&folder, "B.ARW");
    e2.rating = 2;
    db.upsert_entries_batch(&[e1.clone(), e2.clone()]).unwrap();

    let album = db.create_album("SwapAlbum").unwrap();
    db.add_photos_to_album(album, &[e1.path.clone()]).unwrap();

    let pairs = vec![
        (e1.path.clone(), e2.path.clone()),
        (e2.path.clone(), e1.path.clone()),
    ];
    db.rename_paths_batch(&pairs, true).unwrap();

    let entries = db.query_folder(&folder, &CatalogFilter::default()).unwrap();
    assert_eq!(entries.len(), 2);
    let a_now = entries.iter().find(|e| e.file_name == "A.ARW").unwrap();
    let b_now = entries.iter().find(|e| e.file_name == "B.ARW").unwrap();
    assert_eq!(a_now.rating, 2);
    assert_eq!(b_now.rating, 5);
    assert_eq!(db.albums_for_photo(&e2.path).unwrap(), vec![album]);
    assert!(db.albums_for_photo(&e1.path).unwrap().is_empty());
}

#[test]
fn late_publish_completion_does_not_resurrect_removed_item_or_deleted_service() {
    let db = CatalogDb::open_in_memory().unwrap();
    let folder = PathBuf::from("/shoots/publish_race");
    let e1 = sample_entry(&folder, "R1.ARW");
    let e2 = sample_entry(&folder, "R2.ARW");
    db.upsert_entries_batch(&[e1.clone(), e2.clone()]).unwrap();

    let svc_id = db
        .create_publish_service("Client Delivery", Path::new("/exports/client"), "{}")
        .unwrap();
    db.add_photos_to_publish_service(svc_id, &[e1.path.clone(), e2.path.clone()])
        .unwrap();

    // Remove R1 while a background publish is in flight.
    db.remove_photos_from_publish_service(svc_id, std::slice::from_ref(&e1.path))
        .unwrap();
    let updated_removed = db
        .mark_publish_item_published(
            svc_id,
            &e1.path,
            "aaaaaaaaaaaaaaaa",
            &rawr_platform::PublishedFile::from_bytes(
                Path::new("/exports/client/R1.jpg"),
                b"first",
            ),
            1_750_000_001,
        )
        .unwrap();
    assert!(!updated_removed, "removed item must not be resurrected");
    let items = db.list_publish_items(svc_id).unwrap();
    assert_eq!(items.len(), 1);
    assert_eq!(items[0].photo_path, e2.path);

    // Delete the entire publish service while R2 finishes publishing.
    db.delete_publish_service(svc_id).unwrap();
    let updated_deleted = db
        .mark_publish_item_published(
            svc_id,
            &e2.path,
            "bbbbbbbbbbbbbbbb",
            &rawr_platform::PublishedFile::from_bytes(
                Path::new("/exports/client/R2.jpg"),
                b"second",
            ),
            1_750_000_002,
        )
        .unwrap();
    assert!(
        !updated_deleted,
        "deleted publish service must not regain orphaned publish_items"
    );
    assert!(db.list_publish_items(svc_id).unwrap().is_empty());
}

#[test]
fn legacy_publish_rows_never_claim_replaced_files_and_receipts_survive_reopen() {
    let root = std::env::temp_dir().join(format!("rawr-legacy-publish-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let db_path = root.join("catalog.sqlite");
    let photo = root.join("source.jpg");
    let out = root.join("output.jpg");
    std::fs::write(&out, b"published").unwrap();
    let conn = Connection::open(&db_path).unwrap();
    conn.execute_batch("CREATE TABLE publish_items(service_id INTEGER NOT NULL, photo_path TEXT NOT NULL, published_mtime INTEGER NOT NULL DEFAULT 0,published_recipe_hash TEXT NOT NULL DEFAULT '', published_output_path TEXT, PRIMARY KEY(service_id,photo_path));").unwrap();
    conn.execute("INSERT INTO publish_items(service_id,photo_path,published_recipe_hash,published_output_path) VALUES(1,?1,'recipe',?2)",params![photo.to_string_lossy(),out.to_string_lossy()]).unwrap();
    drop(conn);
    let db = CatalogDb::open(&db_path).unwrap();
    let service = db.create_publish_service("Gallery", &root, "{}").unwrap();
    assert_eq!(service, 1);
    let old = db.list_publish_items(service).unwrap().remove(0);
    assert_eq!(old.output_sha256, None);
    assert_eq!(
        evaluate_publish_item_status(&old, "recipe"),
        PublishItemStatus::NewToPublish
    );
    let receipt = rawr_platform::PublishedFile::from_bytes(&out, b"published");
    // A replacement even before the UI stamps the result must never acquire ownership.
    std::fs::remove_file(&out).unwrap();
    std::fs::write(&out, b"unrelated").unwrap();
    assert!(
        db.mark_publish_item_published_for_generation(
            service,
            &photo,
            old.item_generation,
            "recipe",
            &receipt,
            42
        )
        .unwrap()
    );
    drop(db);
    let db = CatalogDb::open(&db_path).unwrap();
    let item = db.list_publish_items(service).unwrap().remove(0);
    assert_eq!(item.output_sha256, Some(receipt.sha256));
    assert_eq!(
        evaluate_publish_item_status(&item, "recipe"),
        PublishItemStatus::NewToPublish
    );
    std::fs::write(&out, b"published").unwrap();
    assert_eq!(
        evaluate_publish_item_status(&item, "recipe"),
        PublishItemStatus::UpToDate
    );
    drop(db);
    std::fs::remove_dir_all(root).unwrap();
}
