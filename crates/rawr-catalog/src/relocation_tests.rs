use crate::{
    CatalogService, FolderOrganization, IngestMode, IngestOptions, RelocationError, execute_ingest,
    scan_ingest_candidates, smart_preview_path, tests::valid_cache,
};
use rawr_core::SidecarDocument;
use rawr_platform::ai_cache::cache_filename_for_media_generation;
use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
};

fn fixture(name: &str, run: impl FnOnce(&CatalogService, &Path, &Path)) {
    let root = std::env::temp_dir().join(format!("rawr-relocation-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let src = root.join("src");
    let dst = root.join("dst");
    fs::create_dir_all(&src).unwrap();
    fs::create_dir_all(&dst).unwrap();
    let service = CatalogService::new(&root.join("cache")).unwrap();
    fs::create_dir_all(service.ai_cache_dir()).unwrap();
    run(&service, &src, &dst);
    drop(service);
    fs::remove_dir_all(root).unwrap();
}

fn photo(dir: &Path, name: &str) -> PathBuf {
    fs::create_dir_all(dir).unwrap();
    let path = dir.join(name);
    image::RgbImage::from_pixel(8, 8, image::Rgb([120, 85, 220]))
        .save(&path)
        .unwrap();
    path
}

fn write_ai(service: &CatalogService, path: &Path, json: &Path) -> String {
    let name = cache_filename_for_media_generation(path, "denoise");
    fs::write(service.ai_cache_dir().join(&name), valid_cache(9)).unwrap();
    let mut doc = SidecarDocument::default();
    doc.ai_enhance.denoise_cache_file = Some(name.clone());
    doc.ai_enhance.denoise_enabled = true;
    doc.last_synced_xmp_hash = Some(789);
    fs::write(json, doc.to_json_pretty().unwrap()).unwrap();
    name
}

#[test]
fn reserves_every_stem_and_full_sidecar_even_for_sources_without_sidecars() {
    fixture("reserve", |service, src, dst| {
        let a = photo(&src.join("one"), "A.jpg");
        let b = photo(&src.join("two"), "A.jpg.png");
        let sc = b.with_extension("rawr.json");
        fs::write(&sc, b"{}").unwrap();
        for paths in [[a.clone(), b.clone()], [b.clone(), a.clone()]] {
            assert!(matches!(
                service.move_photos_to_folder(&paths, dst),
                Err(RelocationError::Preflight(_))
            ));
            assert!(a.exists() && b.exists() && sc.exists());
            assert_eq!(fs::read_dir(dst).unwrap().count(), 0);
        }
        let opts = IngestOptions {
            dest_dir: dst.to_owned(),
            organization: FolderOrganization::Flat,
            ..Default::default()
        };
        let result = execute_ingest(
            service,
            &scan_ingest_candidates(src, true, None),
            &opts,
            &AtomicBool::new(false),
            |_| {},
        );
        assert!(result.errors.is_empty(), "{:?}", result.errors);
        assert_eq!(result.imported_paths.len(), 2);
        let names: Vec<String> = result
            .imported_paths
            .iter()
            .map(|p| {
                p.file_name()
                    .unwrap()
                    .to_string_lossy()
                    .to_ascii_lowercase()
            })
            .collect();
        // Cross-filename alias `A.jpg` + `A.jpg.png` must never coexist under aliasing names!
        assert!(
            !(names.iter().any(|n| n == "a.jpg") && names.iter().any(|n| n == "a.jpg.png")),
            "expected non-aliasing ingest names, got {names:?}"
        );
    });
}

#[test]
fn folder_and_batch_rename_reserve_future_sidecars_even_without_existing_edits() {
    fixture("future-sidecars", |service, src, dst| {
        let a = photo(src, "A.jpg");
        let b = photo(src, "A.jpg.png");
        let preview = |old: &Path, new: &Path| crate::BatchRenamePreview {
            old_path: old.to_owned(),
            new_path: new.to_owned(),
            old_name: old.file_name().unwrap().to_string_lossy().into_owned(),
            new_name: new.file_name().unwrap().to_string_lossy().into_owned(),
            conflict: false,
        };
        for previews in [
            [preview(&a, &a), preview(&b, &b)],
            [preview(&a, &a), preview(&b, &src.join("a.JPG.tif"))],
            [
                preview(&a, &dst.join("B.jpg")),
                preview(&b, &dst.join("B.jpg.png")),
            ],
        ] {
            assert!(matches!(
                crate::execute_batch_rename(service, &previews),
                Err(RelocationError::Preflight(_))
            ));
        }
        assert!(matches!(
            service.rename_subfolder(src, "renamed"),
            Err(RelocationError::Preflight(_))
        ));
        assert!(a.is_file() && b.is_file());
        assert_eq!(fs::read_dir(dst).unwrap().count(), 0);
        assert!(!src.with_file_name("renamed").exists());
    });
}

#[test]
fn ambiguous_documents_block_moves_and_cache_migration_preserves_exact_json_and_xmp() {
    fixture("ambiguous", |service, src, dst| {
        let p = photo(src, "A.jpg");
        let full = src.join("A.jpg.rawr.json");
        let old = write_ai(service, &p, &full);
        for (one, two) in [
            ("A.RAWR.JSON", "A.jpg.rawr.json"),
            ("A.RAWRCOMP", "A.jpg.rawrcomp"),
        ] {
            let first = src.join(one);
            let second = src.join(two);
            if !second.exists() {
                fs::write(&second, b"{}").unwrap();
            }
            let original = fs::read(&second).unwrap();
            fs::write(&first, b"{}").unwrap();
            assert!(
                service
                    .move_photos_to_folder(std::slice::from_ref(&p), dst)
                    .is_err()
            );
            assert_eq!(fs::read(&second).unwrap(), original);
            assert!(p.exists() && service.ai_cache_dir().join(&old).exists());
            fs::remove_file(first).unwrap();
            if second != full {
                fs::remove_file(second).unwrap();
            }
        }
        let external = br#"<x:xmpmeta xmlns:vendor="urn:vendor"><vendor:Original>data</vendor:Original></x:xmpmeta>"#;
        fs::write(src.join("A.XMP"), external).unwrap();
        let result = service.move_photos_to_folder(&[p], dst).unwrap();
        assert!(result.warnings.is_empty(), "{:?}", result.warnings);
        assert_eq!(fs::read(dst.join("A.xmp")).unwrap(), external);
        assert!(!dst.join("A.rawr.json").exists());
        let doc =
            SidecarDocument::from_json(&fs::read_to_string(dst.join("A.jpg.rawr.json")).unwrap())
                .unwrap();
        assert_eq!(doc.last_synced_xmp_hash, Some(789));
        assert_ne!(doc.ai_enhance.denoise_cache_file.as_ref(), Some(&old));
        fs::remove_file(dst.join("A.xmp")).unwrap();
        let upper = dst.join("A.jpg.RAWR.JSON");
        fs::rename(dst.join("A.jpg.rawr.json"), &upper).unwrap();
        let result = service.rename_subfolder(dst, "changed").unwrap();
        assert!(result.warnings.is_empty());
        assert!(result.new_dir.join("A.jpg.RAWR.JSON").is_file());
        assert_eq!(
            fs::read_dir(&result.new_dir).unwrap().count(),
            2,
            "must never create XMP"
        );
        let moved = crate::load_sidecar(&result.new_dir.join("A.jpg"));
        assert_ne!(
            doc.ai_enhance.denoise_cache_file,
            moved.ai_enhance.denoise_cache_file
        );
    });
}

#[test]
fn relocated_json_does_not_follow_late_lookup_precedence_changes() {
    fixture("exact", |service, src, dst| {
        let p = photo(src, "A.jpg");
        let moved = dst.join("B.jpg");
        let src_json = src.join("A.jpg.rawr.json");
        let dst_json = dst.join("B.jpg.rawr.json");
        let old = write_ai(service, &p, &src_json);
        let migration = crate::folder_ops::stage_ai_caches_for_relocation(
            Some(service.ai_cache_dir()),
            &p,
            &p,
            &moved,
            std::iter::once((&src_json, &dst_json)),
        )
        .unwrap()
        .unwrap();
        fs::rename(&src_json, &dst_json).unwrap();
        fs::rename(&p, &moved).unwrap();
        let late = dst.join("B.rawr.json");
        fs::write(&late, b"{}").unwrap();
        assert!(
            crate::folder_ops::commit_staged_ai_migrations(
                service.ai_cache_dir(),
                vec![migration],
                true
            )
            .is_empty()
        );
        assert_eq!(fs::read(&late).unwrap(), b"{}");
        let updated = SidecarDocument::from_json(&fs::read_to_string(dst_json).unwrap()).unwrap();
        assert_ne!(updated.ai_enhance.denoise_cache_file, Some(old));
        assert!(!dst.join("B.xmp").exists());
    });
}

#[test]
fn invalid_ai_containers_missing_filenames_and_absent_ingest_cache_root_fail_closed() {
    fixture("strict", |service, src, dst| {
        let p = photo(src, "A.jpg");
        let json = src.join("A.rawr.json");
        for i in 0..3 {
            let mut doc = SidecarDocument::default();
            doc.ai_enhance.denoise_enabled = i == 0;
            doc.ai_enhance.remove_enabled = i == 1;
            doc.ai_enhance.super_res_enabled = i == 2;
            fs::write(&json, doc.to_json_pretty().unwrap()).unwrap();
            assert!(
                service
                    .move_photos_to_folder(std::slice::from_ref(&p), dst)
                    .is_err()
            );
        }
        let name = write_ai(service, &p, &json);
        for mode in [IngestMode::Copy, IngestMode::Move] {
            let opts = IngestOptions {
                mode,
                dest_dir: dst.to_owned(),
                organization: FolderOrganization::Flat,
                ..Default::default()
            };
            let result = execute_ingest(
                service,
                &scan_ingest_candidates(src, false, None),
                &opts,
                &AtomicBool::new(false),
                |_| {},
            );
            assert_eq!(result.errors.len(), 1);
            assert!(result.imported_paths.is_empty() && p.exists());
        }
        let good = valid_cache(9);
        let mut cases = vec![b"bogus".to_vec(), good[..good.len() - 1].to_vec()];
        for bad_index in [0, 7, 8, 12, 16, 20, good.len() - 16] {
            let mut corrupt = good.clone();
            corrupt[bad_index] = 0;
            cases.push(corrupt);
        }
        for bytes in cases {
            fs::write(service.ai_cache_dir().join(&name), bytes).unwrap();
            assert!(
                service
                    .move_photos_to_folder(std::slice::from_ref(&p), dst)
                    .is_err()
            );
            assert!(p.is_file() && json.is_file());
            assert_eq!(fs::read_dir(dst).unwrap().count(), 0);
            assert_eq!(fs::read_dir(service.ai_cache_dir()).unwrap().count(), 1);
        }
    });
}

#[test]
fn post_move_sync_errors_are_journaled_and_rollback_restores_both_phases() {
    use crate::folder_ops::{record_move_result, rollback_moves_checked};
    use rawr_platform::MoveNoClobberError;
    fixture("journal", |_, src, dst| {
        let p = src.join("source");
        fs::write(&p, b"precious").unwrap();
        let temp = src.join("temp");
        let target = dst.join("final");
        let mut log = Vec::new();
        assert!(
            record_move_result(
                &p,
                &temp,
                &mut log,
                Err(MoveNoClobberError::BeforeMove(std::io::Error::other(
                    "before"
                )))
            )
            .is_err()
        );
        assert!(log.is_empty());
        for (a, b) in [(&p, &temp), (&temp, &target)] {
            fs::rename(a, b).unwrap();
            assert!(
                record_move_result(
                    a,
                    b,
                    &mut log,
                    Err(MoveNoClobberError::AfterMoveDurability(
                        std::io::Error::other("sync")
                    ))
                )
                .is_err()
            );
        }
        assert_eq!(log.len(), 2);
        rollback_moves_checked(&log).unwrap();
        assert_eq!(fs::read(p).unwrap(), b"precious");
        assert!(!temp.exists() && !target.exists());
    });
}

#[test]
fn indexed_move_import_retains_catalog_relationships_previews_and_ai_after_rescan() {
    fixture("indexed", |service, src, dst| {
        let p = photo(src, "A.jpg");
        let old = write_ai(service, &p, &src.join("A.rawr.json"));
        let proxy = smart_preview_path(service.cache_root(), &p);
        fs::create_dir_all(proxy.parent().unwrap()).unwrap();
        fs::write(&proxy, b"preview").unwrap();
        service.scan_folder(src).unwrap();
        let album = service.create_album("A").unwrap();
        let person = service.create_or_get_person("P").unwrap();
        let publish = service
            .create_publish_service("Gallery", dst, "{}")
            .unwrap();
        let paths = std::slice::from_ref(&p);
        service.add_photos_to_album(album, paths).unwrap();
        service.tag_person_on_photos(person, paths).unwrap();
        service
            .add_photos_to_publish_service(publish, paths)
            .unwrap();
        let opts = IngestOptions {
            mode: IngestMode::Move,
            ai_cache_dir: Some(service.ai_cache_dir().to_owned()),
            dest_dir: dst.to_owned(),
            rename_template: Some("NEW_{orig}".to_owned()),
            organization: FolderOrganization::Flat,
            ..Default::default()
        };
        let report = execute_ingest(
            service,
            &scan_ingest_candidates(src, false, None),
            &opts,
            &AtomicBool::new(false),
            |_| {},
        );
        assert!(report.errors.is_empty(), "{:?}", report.errors);
        let new = dst.join("NEW_A.jpg");
        assert_eq!(report.moved_pairs, [(p.clone(), new.clone())]);
        service.index_paths(&report.imported_paths).unwrap();
        service.scan_folder(src).unwrap();
        assert_eq!(service.albums_for_photo(&new).unwrap(), [album]);
        assert_eq!(service.people_for_photo(&new).unwrap(), [person]);
        assert_eq!(service.publish_services_for_photo(&new).unwrap(), [publish]);
        assert_eq!(
            fs::read(smart_preview_path(service.cache_root(), &new)).unwrap(),
            b"preview"
        );
        assert!(!p.exists() && !proxy.exists() && !service.ai_cache_dir().join(old).exists());
        let migrated = crate::load_sidecar(&new)
            .ai_enhance
            .denoise_cache_file
            .unwrap();
        assert_eq!(
            fs::read(service.ai_cache_dir().join(migrated)).unwrap(),
            valid_cache(9)
        );
    });
}

#[test]
fn raw_jpeg_pairs_relocate_rename_and_ingest_cleanly_with_disambiguated_sidecars() {
    fixture("raw-jpeg-pairs", |service, src, dst| {
        let cr3 = src.join("IMG_001.CR3");
        let jpg = photo(src, "IMG_001.JPG");
        fs::write(&cr3, b"raw-payload").unwrap();

        // 1. Move RAW+JPEG pair without sidecars -> succeeds cleanly.
        let moved = service
            .move_photos_to_folder(&[cr3.clone(), jpg.clone()], dst)
            .expect("RAW+JPEG pair without sidecars must move cleanly");
        assert_eq!(moved.moved_pairs.len(), 2);
        let dst_cr3 = dst.join("IMG_001.CR3");
        let dst_jpg = dst.join("IMG_001.JPG");
        assert!(dst_cr3.is_file() && dst_jpg.is_file());

        // 2. Saving independent edits on coexisting siblings auto-disambiguates to full-filename
        //    sidecars (`IMG_001.CR3.rawr.json`, `IMG_001.JPG.rawr.json`).
        let mut sc_cr3 = SidecarDocument::default();
        sc_cr3.curation.rating = 5;
        crate::save_sidecar(&dst_cr3, &sc_cr3).unwrap();
        let mut sc_jpg = SidecarDocument::default();
        sc_jpg.curation.rating = 2;
        crate::save_sidecar(&dst_jpg, &sc_jpg).unwrap();
        assert!(dst.join("IMG_001.CR3.rawr.json").is_file());
        assert!(dst.join("IMG_001.JPG.rawr.json").is_file());
        assert!(!dst.join("IMG_001.rawr.json").exists());

        // 3. Batch rename & subfolder rename keep independent full-filename sidecars cleanly.
        let renamed_sub = service.rename_subfolder(dst, "pair_renamed").unwrap();
        let sub_dir = renamed_sub.new_dir;
        let sub_cr3 = sub_dir.join("IMG_001.CR3");
        let sub_jpg = sub_dir.join("IMG_001.JPG");
        assert_eq!(crate::load_sidecar(&sub_cr3).curation.rating, 5);
        assert_eq!(crate::load_sidecar(&sub_jpg).curation.rating, 2);

        let previews = vec![
            crate::BatchRenamePreview {
                old_path: sub_cr3.clone(),
                new_path: sub_dir.join("TRIP_001.CR3"),
                old_name: "IMG_001.CR3".to_owned(),
                new_name: "TRIP_001.CR3".to_owned(),
                conflict: false,
            },
            crate::BatchRenamePreview {
                old_path: sub_jpg.clone(),
                new_path: sub_dir.join("TRIP_001.JPG"),
                old_name: "IMG_001.JPG".to_owned(),
                new_name: "TRIP_001.JPG".to_owned(),
                conflict: false,
            },
        ];
        crate::execute_batch_rename(service, &previews).unwrap();
        let trip_cr3 = sub_dir.join("TRIP_001.CR3");
        let trip_jpg = sub_dir.join("TRIP_001.JPG");
        assert_eq!(crate::load_sidecar(&trip_cr3).curation.rating, 5);
        assert_eq!(crate::load_sidecar(&trip_jpg).curation.rating, 2);

        // 4. Copy ingest of a fresh RAW+JPEG pair with metadata preset enabled succeeds and
        //    writes disambiguated full-filename sidecars without spurious suffix renaming.
        let ingest_src = src.join("card");
        let ingest_dst = src.join("imported");
        fs::create_dir_all(&ingest_src).unwrap();
        fs::create_dir_all(&ingest_dst).unwrap();
        fs::write(ingest_src.join("PAIR.CR3"), b"raw").unwrap();
        photo(&ingest_src, "PAIR.JPG");
        let opts = IngestOptions {
            mode: IngestMode::Copy,
            dest_dir: ingest_dst.clone(),
            organization: FolderOrganization::Flat,
            initial_rating: 4,
            ..Default::default()
        };
        let report = execute_ingest(
            service,
            &scan_ingest_candidates(&ingest_src, false, None),
            &opts,
            &AtomicBool::new(false),
            |_| {},
        );
        assert!(report.errors.is_empty(), "{:?}", report.errors);
        assert!(ingest_dst.join("PAIR.CR3").is_file());
        assert!(ingest_dst.join("PAIR.JPG").is_file());
        assert!(ingest_dst.join("PAIR.CR3.rawr.json").is_file());
        assert!(ingest_dst.join("PAIR.JPG.rawr.json").is_file());
        assert_eq!(
            crate::load_sidecar(&ingest_dst.join("PAIR.CR3"))
                .curation
                .rating,
            4
        );
        assert_eq!(
            crate::load_sidecar(&ingest_dst.join("PAIR.JPG"))
                .curation
                .rating,
            4
        );
    });
}

#[test]
fn sidecar_ownership_blocks_neighbor_stealing_and_unselected_sibling_separation() {
    fixture("neighbors", |service, src, dst| {
        // Case A: Moving `A.jpg` + stem-only `A.rawr.json` into directory containing `A.NEF`.
        let a_jpg = photo(src, "A.jpg");
        let a_json = src.join("A.rawr.json");
        fs::write(
            &a_json,
            SidecarDocument::default().to_json_pretty().unwrap(),
        )
        .unwrap();
        let neighbor_nef = dst.join("A.NEF");
        fs::write(&neighbor_nef, b"raw-neighbor").unwrap();

        assert!(
            matches!(
                service.move_photos_to_folder(std::slice::from_ref(&a_jpg), dst),
                Err(RelocationError::Preflight(_))
            ),
            "must refuse moving stem-only A.rawr.json alongside existing neighbor A.NEF"
        );
        assert!(a_jpg.is_file() && a_json.is_file());
        assert!(!dst.join("A.jpg").exists() && !dst.join("A.rawr.json").exists());

        // Case B: Moving `B.jpg` (no sidecars) into directory containing `B.NEF` + `B.xmp`.
        let b_jpg = photo(src, "B.jpg");
        let b_nef = dst.join("B.NEF");
        let b_xmp = dst.join("B.xmp");
        fs::write(&b_nef, b"raw-b").unwrap();
        fs::write(&b_xmp, b"<x:xmpmeta/>").unwrap();
        assert!(
            matches!(
                service.move_photos_to_folder(std::slice::from_ref(&b_jpg), dst),
                Err(RelocationError::Preflight(_))
            ),
            "must refuse moving B.jpg where existing neighbor B.NEF owns stem-only B.xmp"
        );
        assert!(b_jpg.is_file());

        // Case C: Moving `C.jpg` alone when unselected source sibling `C.NEF` shares `C.rawr.json`.
        let c_jpg = photo(src, "C.jpg");
        let c_nef = src.join("C.NEF");
        let c_json = src.join("C.rawr.json");
        fs::write(&c_nef, b"raw-c").unwrap();
        fs::write(
            &c_json,
            SidecarDocument::default().to_json_pretty().unwrap(),
        )
        .unwrap();
        let empty_dst = dst.join("empty_c");
        fs::create_dir_all(&empty_dst).unwrap();
        assert!(
            matches!(
                service.move_photos_to_folder(std::slice::from_ref(&c_jpg), &empty_dst),
                Err(RelocationError::Preflight(_))
            ),
            "must refuse moving C.jpg when unselected sibling C.NEF shares stem-only C.rawr.json"
        );
        assert!(c_jpg.is_file() && c_json.is_file());

        // Case D: Cross-filename aliasing (`D.jpg` incoming vs existing `D.jpg.png` in dst).
        let d_jpg = photo(src, "D.jpg");
        let d_neighbor = photo(dst, "D.jpg.png");
        assert!(d_neighbor.is_file());
        assert!(
            matches!(
                service.move_photos_to_folder(std::slice::from_ref(&d_jpg), dst),
                Err(RelocationError::Preflight(_))
            ),
            "must refuse cross-filename sidecar alias against existing neighbor D.jpg.png"
        );
    });
}

#[test]
fn relocation_and_copy_ingest_preserve_external_xmp_precedence_on_reload() {
    use std::time::{Duration, SystemTime};

    fixture("xmp-precedence", |service, src, dst| {
        let base_time = SystemTime::now() - Duration::from_secs(120);
        let newer_xmp_time = base_time + Duration::from_secs(60);
        let set_mtime = |path: &Path, t: SystemTime| {
            fs::OpenOptions::new()
                .write(true)
                .open(path)
                .unwrap()
                .set_modified(t)
                .unwrap();
        };

        // 1. Newer external XMP (rating = 5) over older JSON (rating = 3, lut_path, AI cache).
        let p = photo(src, "EXT.jpg");
        let p_json = src.join("EXT.rawr.json");
        let p_xmp = src.join("EXT.xmp");
        let old_cache = write_ai(service, &p, &p_json);
        let mut sc = SidecarDocument::from_json(&fs::read_to_string(&p_json).unwrap()).unwrap();
        sc.curation.rating = 3;
        sc.active_recipe_mut().lut_path = Some("film_look.cube".to_owned());
        fs::write(&p_json, sc.to_json_pretty().unwrap()).unwrap();
        let xmp_rating_5 = br#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:Rating="5"/></rdf:RDF></x:xmpmeta>"#;
        fs::write(&p_xmp, xmp_rating_5).unwrap();
        set_mtime(&p_json, base_time);
        set_mtime(&p_xmp, newer_xmp_time);
        assert_eq!(crate::load_sidecar(&p).curation.rating, 5);

        // Copy ingest first: verify copy also preserves XMP > JSON precedence on reload.
        let copy_dst = dst.join("copied");
        fs::create_dir_all(&copy_dst).unwrap();
        let opts = IngestOptions {
            mode: IngestMode::Copy,
            dest_dir: copy_dst.clone(),
            organization: FolderOrganization::Flat,
            ai_cache_dir: Some(service.ai_cache_dir().to_owned()),
            ..Default::default()
        };
        let copy_report = execute_ingest(
            service,
            &scan_ingest_candidates(src, false, None),
            &opts,
            &AtomicBool::new(false),
            |_| {},
        );
        assert!(copy_report.errors.is_empty(), "{:?}", copy_report.errors);
        let copied_p = copy_dst.join("EXT.jpg");
        let copied_loaded = crate::load_sidecar(&copied_p);
        assert_eq!(
            copied_loaded.curation.rating, 5,
            "Copy ingest must preserve newer external XMP precedence on reload"
        );
        assert_eq!(
            copied_loaded.active_recipe().lut_path.as_deref(),
            Some("film_look.cube")
        );
        assert_eq!(fs::read(copy_dst.join("EXT.xmp")).unwrap(), xmp_rating_5);

        // Move relocation with AI cache rewrite: JSON mtime must stay <= XMP mtime!
        let move_dst = dst.join("moved");
        fs::create_dir_all(&move_dst).unwrap();
        service
            .move_photos_to_folder(std::slice::from_ref(&p), &move_dst)
            .unwrap();
        let moved_p = move_dst.join("EXT.jpg");
        let moved_loaded = crate::load_sidecar(&moved_p);
        assert_eq!(
            moved_loaded.curation.rating, 5,
            "AI cache migration must not advance JSON mtime past a newer external XMP"
        );
        assert_eq!(
            moved_loaded.active_recipe().lut_path.as_deref(),
            Some("film_look.cube")
        );
        assert_ne!(
            moved_loaded.ai_enhance.denoise_cache_file.as_deref(),
            Some(old_cache.as_str())
        );
        assert_eq!(fs::read(move_dst.join("EXT.xmp")).unwrap(), xmp_rating_5);

        // 2. Older external XMP (rating = 1) under newer JSON (rating = 4): JSON stays authoritative.
        let p2 = photo(src, "JSON_WINS.jpg");
        let p2_json = src.join("JSON_WINS.rawr.json");
        let p2_xmp = src.join("JSON_WINS.xmp");
        write_ai(service, &p2, &p2_json);
        let mut sc2 = SidecarDocument::from_json(&fs::read_to_string(&p2_json).unwrap()).unwrap();
        sc2.curation.rating = 4;
        fs::write(&p2_json, sc2.to_json_pretty().unwrap()).unwrap();
        let xmp_rating_1 = br#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:Rating="1"/></rdf:RDF></x:xmpmeta>"#;
        fs::write(&p2_xmp, xmp_rating_1).unwrap();
        set_mtime(&p2_xmp, base_time);
        set_mtime(&p2_json, newer_xmp_time);
        service
            .move_photos_to_folder(std::slice::from_ref(&p2), &move_dst)
            .unwrap();
        assert_eq!(
            crate::load_sidecar(&move_dst.join("JSON_WINS.jpg"))
                .curation
                .rating,
            4
        );
    });
}

#[test]
fn relocation_preserves_catalog_relationships_through_path_aliases_and_rejects_duplicate_aliases() {
    fixture("aliases", |service, src, dst| {
        let p = photo(src, "AliasPhoto.jpg");
        service.scan_folder(src).unwrap();
        let album = service.create_album("AliasAlbum").unwrap();
        let person = service.create_or_get_person("AliasPerson").unwrap();
        let publish = service
            .create_publish_service("AliasPub", dst, "{}")
            .unwrap();
        service
            .add_photos_to_album(album, std::slice::from_ref(&p))
            .unwrap();
        service
            .tag_person_on_photos(person, std::slice::from_ref(&p))
            .unwrap();
        service
            .add_photos_to_publish_service(publish, std::slice::from_ref(&p))
            .unwrap();

        // Construct an aliased path spelling pointing to the exact same indexed file
        // with a different SQLite TEXT spelling (`..` segment).
        let alias = src.join("..").join("src").join("AliasPhoto.jpg");
        assert_ne!(alias.as_os_str(), p.as_os_str());
        let move_res = service
            .move_photos_to_folder(std::slice::from_ref(&alias), dst)
            .expect("aliased indexed photo move should resolve exact catalog key");
        assert_eq!(move_res.moved_pairs.len(), 1);
        let moved = dst.join("AliasPhoto.jpg");
        service.scan_folder(src).unwrap();
        assert_eq!(service.albums_for_photo(&moved).unwrap(), [album]);
        assert_eq!(service.people_for_photo(&moved).unwrap(), [person]);
        assert_eq!(
            service.publish_services_for_photo(&moved).unwrap(),
            [publish]
        );

        // Duplicate catalog rows aliasing the same physical file must fail closed!
        let dup_alias = dst.join("..").join("dst").join("AliasPhoto.jpg");
        assert_ne!(dup_alias.as_os_str(), moved.as_os_str());
        service
            .index_paths(std::slice::from_ref(&dup_alias))
            .unwrap();
        let err = service
            .move_photos_to_folder(std::slice::from_ref(&moved), src)
            .expect_err("duplicate catalog aliases for one physical file must be rejected");
        assert!(
            matches!(
                err,
                RelocationError::Catalog(crate::DbError::InvalidArgument(_))
            ),
            "expected InvalidArgument duplicate-alias rejection, got {err:?}"
        );
        assert!(moved.is_file());
    });
}

#[test]
fn smart_preview_move_is_transactional_and_rejects_unowned_destination_preview() {
    fixture("smart-previews", |service, src, dst| {
        let a = photo(src, "A.jpg");
        let b_dst = src.join("B.jpg");
        service.scan_folder(src).unwrap();

        // 1. Even when source `A.jpg` has NO Smart Preview, an existing unowned Smart Preview
        //    at destination `B.jpg`'s hash slot must fail batch rename preflight!
        let unowned_b_sp = smart_preview_path(service.cache_root(), &b_dst);
        fs::create_dir_all(unowned_b_sp.parent().unwrap()).unwrap();
        fs::write(&unowned_b_sp, b"unowned-preview-data").unwrap();
        let preview = vec![crate::BatchRenamePreview {
            old_path: a.clone(),
            new_path: b_dst.clone(),
            old_name: "A.jpg".to_owned(),
            new_name: "B.jpg".to_owned(),
            conflict: false,
        }];
        assert!(
            crate::execute_batch_rename(service, &preview).is_err(),
            "batch rename must refuse clobbering an unowned destination Smart Preview"
        );
        assert!(a.is_file() && !b_dst.exists());
        assert_eq!(fs::read(&unowned_b_sp).unwrap(), b"unowned-preview-data");
        fs::remove_file(&unowned_b_sp).unwrap();

        // 2. When source `A.jpg` owns a Smart Preview, batch rename moves it cleanly.
        let a_sp = smart_preview_path(service.cache_root(), &a);
        fs::write(&a_sp, b"owned-a-preview").unwrap();
        crate::execute_batch_rename(service, &preview).unwrap();
        assert!(!a.exists() && b_dst.is_file());
        assert!(!a_sp.exists());
        assert_eq!(fs::read(&unowned_b_sp).unwrap(), b"owned-a-preview");

        // 3. Subfolder rename also rejects unowned destination Smart Previews without moving.
        let planned_folder = dst.parent().unwrap().join("renamed_src_sp");
        let planned_sp = smart_preview_path(service.cache_root(), &planned_folder.join("B.jpg"));
        fs::write(&planned_sp, b"collision-preview").unwrap();
        assert!(
            service.rename_subfolder(src, "renamed_src_sp").is_err(),
            "subfolder rename must refuse overwriting an unowned destination Smart Preview"
        );
        assert!(b_dst.is_file() && unowned_b_sp.is_file());
        assert_eq!(fs::read(&planned_sp).unwrap(), b"collision-preview");
    });
}

#[test]
fn symlinked_media_and_orphaned_copy_errors_and_cancellable_publish_behave_strictly() {
    use crate::folder_ops::record_move_result;
    use rawr_platform::MoveNoClobberError;

    fixture("symlinks-and-misc", |service, src, dst| {
        // 1. Validate `AfterCopyOrphanedDest` is classified distinctly with `orphaned_dest = true`.
        let mut log = Vec::new();
        let orphan_dst = dst.join("y");
        let rec = record_move_result(
            &src.join("x"),
            &orphan_dst,
            &mut log,
            Err(MoveNoClobberError::AfterCopyOrphanedDest {
                source: std::io::Error::other("copy sync fail"),
                cleanup: std::io::Error::other("remove fail"),
            }),
        )
        .expect_err("orphaned dest must error");
        assert_eq!(rec.orphaned_dest.as_deref(), Some(orphan_dst.as_path()));
        assert!(log.is_empty());

        // 2. Cancellable publish evaluation returns Ok(None) immediately when cancelled.
        let p = photo(src, "PUB.jpg");
        service.scan_folder(src).unwrap();
        let svc_id = service
            .create_publish_service("CancelPub", dst, "{}")
            .unwrap();
        service
            .add_photos_to_publish_service(svc_id, std::slice::from_ref(&p))
            .unwrap();
        let cancel = AtomicBool::new(true);
        assert!(
            service
                .publish_service_statuses_cancellable(svc_id, &cancel)
                .unwrap()
                .is_none()
        );
        assert!(
            service
                .count_publish_service_pending_cancellable(svc_id, &cancel)
                .unwrap()
                .is_none()
        );

        // 3. Symlinked media rejection (when OS permits creating file symlinks).
        let target = photo(dst, "TARGET.jpg");
        let link_path = src.join("LINK.jpg");
        #[cfg(unix)]
        let symlink_created = std::os::unix::fs::symlink(&target, &link_path).is_ok();
        #[cfg(windows)]
        let symlink_created = std::os::windows::fs::symlink_file(&target, &link_path).is_ok();
        #[cfg(not(any(unix, windows)))]
        let symlink_created = false;

        if symlink_created {
            let move_dst = dst.join("sym_dst");
            fs::create_dir_all(&move_dst).unwrap();
            assert!(
                matches!(
                    service.move_photos_to_folder(std::slice::from_ref(&link_path), &move_dst),
                    Err(RelocationError::Preflight(_))
                ),
                "move_photos_to_folder must reject symlinked media"
            );
            let ren = vec![crate::BatchRenamePreview {
                old_path: link_path.clone(),
                new_path: src.join("LINK_REN.jpg"),
                old_name: "LINK.jpg".to_owned(),
                new_name: "LINK_REN.jpg".to_owned(),
                conflict: false,
            }];
            assert!(
                matches!(
                    crate::execute_batch_rename(service, &ren),
                    Err(RelocationError::Preflight(_))
                ),
                "execute_batch_rename must reject symlinked media"
            );
            assert!(
                matches!(
                    service.rename_subfolder(src, "sym_renamed"),
                    Err(RelocationError::Preflight(_))
                ),
                "rename_subfolder must reject folders containing symlinked media"
            );
        }
    });
}

#[test]
fn case_distinct_sibling_media_rejects_shared_sidecar_adoption_and_relocation() {
    use crate::sidecar_ownership::{
        DirectorySnapshot, SidecarResolution, collect_owned_source_sidecars_strict,
        normalized_move_key, resolve_sidecar_in_snapshot,
    };
    use std::collections::HashSet;

    let dir = PathBuf::from("/virtual_linux_dir");
    let dst = PathBuf::from("/virtual_dst");
    let upper = dir.join("A.jpg");
    let lower = dir.join("a.JPG");
    let sc_json = dir.join("A.jpg.rawr.json");
    let sc_xmp = dir.join("A.jpg.xmp");

    // 1. Directory containing both `A.jpg` and `a.JPG` with `A.jpg.rawr.json` / `A.jpg.xmp`:
    //    neither sibling may adopt or relocate sidecars across the shared case-folded namespace.
    let snap_with_sc = DirectorySnapshot {
        media_files: vec![upper.clone(), lower.clone()],
        sidecar_files: vec![sc_json.clone(), sc_xmp.clone()],
    };
    assert!(matches!(
        resolve_sidecar_in_snapshot(&lower, "rawr.json", &snap_with_sc),
        SidecarResolution::Ambiguous(_)
    ));
    assert!(matches!(
        resolve_sidecar_in_snapshot(&upper, "rawr.json", &snap_with_sc),
        SidecarResolution::Ambiguous(_)
    ));
    assert!(matches!(
        resolve_sidecar_in_snapshot(&lower, "xmp", &snap_with_sc),
        SidecarResolution::Ambiguous(_)
    ));

    let mut reloc = HashSet::new();
    reloc.insert(normalized_move_key(&lower));
    assert!(
        collect_owned_source_sidecars_strict(
            &lower,
            &dst.join("a.JPG"),
            &snap_with_sc,
            &reloc,
            false
        )
        .is_err(),
        "moving a.JPG must refuse stealing A.jpg.rawr.json/A.jpg.xmp"
    );

    // 2. Even without existing sidecars, creating a new sidecar while both coexist is ambiguous,
    //    while moving a sidecar-less colliding photo out remains permitted to resolve the clash.
    let snap_no_sc = DirectorySnapshot {
        media_files: vec![upper.clone(), lower.clone()],
        sidecar_files: Vec::new(),
    };
    assert!(matches!(
        resolve_sidecar_in_snapshot(&lower, "rawr.json", &snap_no_sc),
        SidecarResolution::Ambiguous(_)
    ));
    assert!(
        collect_owned_source_sidecars_strict(
            &lower,
            &dst.join("a.JPG"),
            &snap_no_sc,
            &reloc,
            false
        )
        .unwrap()
        .is_empty()
    );

    // 3. On Windows/macOS, querying a single on-disk file through a differently cased alias
    //    must still resolve cleanly to its existing sidecar; on Linux, a distinct exact spelling
    //    against an existing case-folded sibling is treated as ambiguous.
    let single_snap = DirectorySnapshot {
        media_files: vec![upper.clone()],
        sidecar_files: vec![sc_json.clone()],
    };
    #[cfg(any(target_os = "windows", target_os = "macos"))]
    assert_eq!(
        resolve_sidecar_in_snapshot(&lower, "rawr.json", &single_snap),
        SidecarResolution::Existing(sc_json)
    );
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    assert!(matches!(
        resolve_sidecar_in_snapshot(&lower, "rawr.json", &single_snap),
        SidecarResolution::Ambiguous(_)
    ));
}

#[test]
fn offline_indexed_destination_rows_block_relocations_and_autosuffix_ingest() {
    fixture("offline-row-guard", |service, src, dst| {
        // Index `dst/OFFLINE.jpg` with album, person, and publish associations, then remove
        // the file from disk so it becomes an offline catalog row.
        let offline_dst = photo(dst, "OFFLINE.jpg");
        service.scan_folder(dst).unwrap();
        let album = service.create_album("OfflineAlbum").unwrap();
        let person = service.create_or_get_person("OfflinePerson").unwrap();
        let pub_svc = service
            .create_publish_service("OfflinePub", src, "{}")
            .unwrap();
        service
            .add_photos_to_album(album, std::slice::from_ref(&offline_dst))
            .unwrap();
        service
            .tag_person_on_photos(person, std::slice::from_ref(&offline_dst))
            .unwrap();
        service
            .add_photos_to_publish_service(pub_svc, std::slice::from_ref(&offline_dst))
            .unwrap();
        fs::remove_file(&offline_dst).unwrap();
        assert!(!offline_dst.exists());

        // 1. Moving an unindexed `src/OFFLINE.jpg` into `dst` must fail preflight.
        let incoming = photo(src, "OFFLINE.jpg");
        assert!(
            matches!(
                service.move_photos_to_folder(std::slice::from_ref(&incoming), dst),
                Err(RelocationError::Preflight(_))
            ),
            "move_photos_to_folder must reject colliding with an offline indexed row"
        );
        assert!(incoming.is_file() && !offline_dst.exists());

        // 2. Batch-renaming another file onto `dst/OFFLINE.jpg` must fail preflight.
        let other = photo(dst, "OTHER.jpg");
        let ren = vec![crate::BatchRenamePreview {
            old_path: other.clone(),
            new_path: offline_dst.clone(),
            old_name: "OTHER.jpg".to_owned(),
            new_name: "OFFLINE.jpg".to_owned(),
            conflict: false,
        }];
        assert!(
            matches!(
                crate::execute_batch_rename(service, &ren),
                Err(RelocationError::Preflight(_))
            ),
            "execute_batch_rename must reject colliding with an offline indexed row"
        );
        assert!(other.is_file() && !offline_dst.exists());

        // 3. Subfolder rename into a folder path that still holds offline indexed rows must fail.
        let parent = dst.parent().unwrap();
        let offline_folder = parent.join("offline_sub");
        fs::create_dir_all(&offline_folder).unwrap();
        let sub_photo = photo(&offline_folder, "SUB.jpg");
        service.scan_folder(&offline_folder).unwrap();
        fs::remove_dir_all(&offline_folder).unwrap();
        let live_sub = parent.join("live_sub");
        fs::create_dir_all(&live_sub).unwrap();
        let live_photo = photo(&live_sub, "LIVE.jpg");
        assert!(
            matches!(
                service.rename_subfolder(&live_sub, "offline_sub"),
                Err(RelocationError::Preflight(_))
            ),
            "rename_subfolder must reject renaming onto a directory with offline catalog rows"
        );
        assert!(live_photo.is_file() && !sub_photo.exists());

        // 4. Ingest Copy & Move auto-suffix around offline indexed rows instead of hijacking them.
        let copy_opts = IngestOptions {
            mode: IngestMode::Copy,
            dest_dir: dst.to_path_buf(),
            organization: FolderOrganization::Flat,
            skip_duplicates: false,
            ..Default::default()
        };
        let copy_rep = execute_ingest(
            service,
            &scan_ingest_candidates(src, false, None),
            &copy_opts,
            &AtomicBool::new(false),
            |_| {},
        );
        assert!(copy_rep.errors.is_empty(), "{:?}", copy_rep.errors);
        assert_eq!(copy_rep.imported_paths, vec![dst.join("OFFLINE_1.jpg")]);
        assert!(!offline_dst.exists());

        let move_opts = IngestOptions {
            mode: IngestMode::Move,
            dest_dir: dst.to_path_buf(),
            organization: FolderOrganization::Flat,
            skip_duplicates: false,
            ..Default::default()
        };
        let move_rep = execute_ingest(
            service,
            &scan_ingest_candidates(src, false, None),
            &move_opts,
            &AtomicBool::new(false),
            |_| {},
        );
        assert!(move_rep.errors.is_empty(), "{:?}", move_rep.errors);
        assert_eq!(move_rep.imported_paths, vec![dst.join("OFFLINE_2.jpg")]);
        assert!(!offline_dst.exists());

        // Offline row's relationships remain strictly attached to `offline_dst` only.
        assert_eq!(service.albums_for_photo(&offline_dst).unwrap(), [album]);
        assert_eq!(service.people_for_photo(&offline_dst).unwrap(), [person]);
        assert_eq!(
            service.publish_services_for_photo(&offline_dst).unwrap(),
            [pub_svc]
        );
        assert!(
            service
                .albums_for_photo(&dst.join("OFFLINE_1.jpg"))
                .unwrap()
                .is_empty()
        );
    });
}

#[test]
fn non_ai_xmp_mtime_precedence_repairs_coarse_ties_and_survives_moves_and_copies() {
    use crate::sidecar::verify_or_repair_xmp_mtime_precedence;
    use std::time::{Duration, SystemTime};

    fixture("non-ai-xmp-coarse", |service, src, dst| {
        let base = SystemTime::now() - Duration::from_secs(120);
        let set_mtime = |path: &Path, t: SystemTime| {
            fs::OpenOptions::new()
                .write(true)
                .open(path)
                .unwrap()
                .set_modified(t)
                .unwrap();
        };
        let xmp_5 = br#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:Rating="5"/></rdf:RDF></x:xmpmeta>"#;

        // 1. Direct coarse-timestamp tie repair: equal mtimes lose XMP precedence until repaired.
        let tie_p = photo(src, "TIE.jpg");
        let tie_json = src.join("TIE.rawr.json");
        let tie_xmp = src.join("TIE.xmp");
        let mut sc = SidecarDocument::default();
        sc.curation.rating = 3;
        fs::write(&tie_json, sc.to_json_pretty().unwrap()).unwrap();
        fs::write(&tie_xmp, xmp_5).unwrap();
        set_mtime(&tie_json, base);
        set_mtime(&tie_xmp, base);
        let orig_xmp_mtime = fs::metadata(&tie_xmp).unwrap().modified().unwrap();
        assert_eq!(crate::load_sidecar(&tie_p).curation.rating, 3);

        verify_or_repair_xmp_mtime_precedence(&tie_json, &tie_xmp, true).unwrap();
        assert_eq!(
            fs::metadata(&tie_xmp).unwrap().modified().unwrap(),
            orig_xmp_mtime,
            "repair must step JSON back rather than mutating external XMP timestamp"
        );
        assert_eq!(fs::read(&tie_xmp).unwrap(), xmp_5);
        assert_eq!(crate::load_sidecar(&tie_p).curation.rating, 5);

        // Inverse: when JSON must remain authoritative (`expected_xmp_newer = false`),
        // repair restores `xmp_mtime <= json_mtime`.
        verify_or_repair_xmp_mtime_precedence(&tie_json, &tie_xmp, false).unwrap();
        assert_eq!(crate::load_sidecar(&tie_p).curation.rating, 3);

        // 2. End-to-end non-AI Copy ingest, Move, and Batch Rename preserve newer XMP rating.
        set_mtime(&tie_json, base);
        set_mtime(&tie_xmp, base + Duration::from_secs(10));
        assert_eq!(crate::load_sidecar(&tie_p).curation.rating, 5);

        let copy_dir = dst.join("copied_non_ai");
        fs::create_dir_all(&copy_dir).unwrap();
        let copy_opts = IngestOptions {
            mode: IngestMode::Copy,
            dest_dir: copy_dir.clone(),
            organization: FolderOrganization::Flat,
            ..Default::default()
        };
        let rep = execute_ingest(
            service,
            &scan_ingest_candidates(src, false, None),
            &copy_opts,
            &AtomicBool::new(false),
            |_| {},
        );
        assert!(rep.errors.is_empty(), "{:?}", rep.errors);
        assert_eq!(
            crate::load_sidecar(&copy_dir.join("TIE.jpg"))
                .curation
                .rating,
            5
        );

        let move_dir = dst.join("moved_non_ai");
        fs::create_dir_all(&move_dir).unwrap();
        let moved_out = service
            .move_photos_to_folder(std::slice::from_ref(&tie_p), &move_dir)
            .unwrap();
        assert!(moved_out.warnings.is_empty(), "{:?}", moved_out.warnings);
        let moved_p = move_dir.join("TIE.jpg");
        assert_eq!(crate::load_sidecar(&moved_p).curation.rating, 5);

        let renamed_p = move_dir.join("TIE_RENAMED.jpg");
        let ren_out = crate::execute_batch_rename(
            service,
            &[crate::BatchRenamePreview {
                old_path: moved_p,
                new_path: renamed_p.clone(),
                old_name: "TIE.jpg".to_owned(),
                new_name: "TIE_RENAMED.jpg".to_owned(),
                conflict: false,
            }],
        )
        .unwrap();
        assert!(ren_out.warnings.is_empty(), "{:?}", ren_out.warnings);
        assert_eq!(crate::load_sidecar(&renamed_p).curation.rating, 5);
    });
}
