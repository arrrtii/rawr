use super::super::tests::test_app;
use super::store::{
    CollectionSelectionKind, FileAssociationStatus, ImportedReviewState, ReviewSession,
    ReviewedPhotoRecord, SESSION_EXTENSION, SESSION_SCHEMA_VERSION, SessionPhotoBinding,
    delete_session, generate_unique_session_id, load_all, now_unix_secs, quarantine_corrupt_file,
    save_session,
};
use super::ui::{ExportSource, UiTab};
use super::worker::{
    ExportJobMsg, ExportJobOutcome, ExportProgress, FeedbackImportOutcome, ImportJobMsg,
    PendingExportJob, PendingImportJob, verify_feedback_file,
};
use egui::{Context, RawInput};
use rawr_catalog::{CatalogFilter, CatalogScope};
use rawr_core::PickFlag;
use rawr_export::web_gallery::{
    AnnotationCategory, AnnotationKind, CLIENT_REVIEW_FEEDBACK_FORMAT, ClientReviewOptions,
    ClientReviewPhoto, RegionAnnotation, ReviewDecision, compute_stable_photo_id,
    export_client_review_gallery_checked,
};
use rawr_export::{WebGalleryOptions, WebGalleryPhoto, WebGalleryTheme};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

fn make_sample_rgba(width: u32, height: u32, rgb: [u8; 3]) -> Vec<u8> {
    let mut out = Vec::with_capacity((width * height * 4) as usize);
    for _ in 0..(width * height) {
        out.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
    }
    out
}

fn export_fixture_session(
    root: &Path,
    session_id: &str,
    sources: &[PathBuf],
) -> (ReviewSession, PathBuf) {
    let gallery_dir = root.join(format!("gallery_{session_id}"));
    let photos: Vec<ClientReviewPhoto> = sources
        .iter()
        .enumerate()
        .map(|(i, p)| ClientReviewPhoto {
            photo_id: compute_stable_photo_id(p),
            photo: WebGalleryPhoto {
                file_name: p
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned(),
                title: Some(format!("Shot {}", i + 1)),
                caption: None,
                exif_summary: None,
                width: 64,
                height: 48,
                rgba8: make_sample_rgba(64, 48, [40 + (i as u8 * 40), 110, 180]),
            },
        })
        .collect();
    let options = ClientReviewOptions {
        gallery: WebGalleryOptions {
            title: "Spring Editorial".to_owned(),
            theme: WebGalleryTheme::Darkroom,
            ..WebGalleryOptions::default()
        },
        session_id: session_id.to_owned(),
        round: 1,
        client_name: "Jordan Client".to_owned(),
        instructions: "Mark approved shots and retouch notes.".to_owned(),
        created_unix_secs: 1_735_500_000,
    };
    let cancel = AtomicBool::new(false);
    let exported =
        export_client_review_gallery_checked(&options, &photos, &gallery_dir, sources, &cancel)
            .expect("fixture client review export should succeed");

    let bindings = exported
        .manifest
        .items
        .iter()
        .zip(sources.iter())
        .map(|(rec, src)| SessionPhotoBinding {
            photo_id: rec.photo_id.clone(),
            index: rec.index,
            source_path: src.clone(),
            file_name: rec.display_name.clone(),
            image_rel_path: rec.image_rel_path.clone(),
            thumb_rel_path: rec.thumb_rel_path.clone(),
            image_sha256: rec.image_sha256.clone(),
            thumb_sha256: rec.thumb_sha256.clone(),
            width: rec.width,
            height: rec.height,
        })
        .collect();

    let session = ReviewSession {
        schema_version: SESSION_SCHEMA_VERSION,
        session_id: session_id.to_owned(),
        round: 1,
        gallery_title: "Spring Editorial".to_owned(),
        client_name: "Jordan Client".to_owned(),
        photographer: "Studio".to_owned(),
        instructions: options.instructions,
        gallery_dir: gallery_dir.clone(),
        created_unix_secs: 1_735_500_000,
        updated_unix_secs: 1_735_500_000,
        photos: bindings,
        feedback: None,
        created_album_id: None,
        created_collection_name: None,
    };
    (session, gallery_dir)
}

#[test]
fn store_persists_loads_preserves_corrupt_and_quarantines() {
    test_app("client_review_store", |_app, folder| {
        let store_dir = folder.join("client_reviews");
        let p1 = folder.join("IMG_001.png");
        fs::write(&p1, b"orig-1").unwrap();
        let (session, _gallery_dir) = export_fixture_session(folder, "session_alpha", &[p1]);

        let blocked = HashSet::new();
        let saved_path = save_session(&store_dir, &session, &blocked).unwrap();
        assert!(saved_path.is_file());

        // Write a corrupt session file and a future-version session file.
        let corrupt_path = store_dir.join(format!("broken_one{SESSION_EXTENSION}"));
        fs::write(&corrupt_path, b"{ not valid json").unwrap();
        let future_path = store_dir.join(format!("future_one{SESSION_EXTENSION}"));
        fs::write(
            &future_path,
            br#"{"schema_version": 99, "session_id": "future_one"}"#,
        )
        .unwrap();

        let report = load_all(&store_dir);
        assert_eq!(report.sessions.len(), 1);
        assert_eq!(report.sessions[0].session_id, "session_alpha");
        assert_eq!(report.warnings.len(), 2);
        assert!(report.blocked_ids.contains("broken_one"));
        assert!(report.blocked_ids.contains("future_one"));

        // Corrupt & future files must remain completely untouched on disk.
        assert_eq!(fs::read(&corrupt_path).unwrap(), b"{ not valid json");
        assert!(future_path.is_file());

        // Refuses to overwrite a blocked ID.
        let mut colliding = session.clone();
        colliding.session_id = "broken_one".to_owned();
        assert!(save_session(&store_dir, &colliding, &report.blocked_ids).is_err());

        // Quarantine rejects path traversal and non-session files.
        assert!(quarantine_corrupt_file(&store_dir, &folder.join("IMG_001.png")).is_err());
        assert!(
            quarantine_corrupt_file(&store_dir, &store_dir.join("../outside.rawrreview.json"))
                .is_err()
        );

        // Quarantine backs up the corrupt file before removing it.
        let backup = quarantine_corrupt_file(&store_dir, &corrupt_path)
            .unwrap()
            .expect("backup path expected");
        assert!(backup.is_file());
        assert_eq!(fs::read(&backup).unwrap(), b"{ not valid json");
        assert!(!corrupt_path.exists());

        // Deleting valid session removes only the session record.
        assert!(delete_session(&store_dir, "session_alpha").unwrap());
        assert!(!saved_path.exists());

        let unique_id = generate_unique_session_id("Client Shoot", &[], &report.blocked_ids);
        assert!(!unique_id.is_empty());
    });
}

#[test]
fn verify_feedback_checks_exported_hashes_rejects_tampering_and_honors_cancel() {
    test_app("client_review_verify", |_app, folder| {
        let p1 = folder.join("A.png");
        let p2 = folder.join("B.png");
        fs::write(&p1, b"photo-a").unwrap();
        fs::write(&p2, b"photo-b").unwrap();

        let (session, gallery_dir) =
            export_fixture_session(folder, "verify_shoot", &[p1.clone(), p2.clone()]);
        let b1 = &session.photos[0];
        let b2 = &session.photos[1];

        // 1. Clean verified feedback file.
        let fb_clean = folder.join("clean_feedback.json");
        let clean_json = serde_json::json!({
            "format": CLIENT_REVIEW_FEEDBACK_FORMAT,
            "schema_version": 1,
            "session_id": "verify_shoot",
            "round": 1,
            "gallery_title": "Spring Editorial",
            "reviewer_name": "Jordan Client",
            "submitted_unix_secs": 1_735_584_000u64,
            "general_notes": "Looks great!",
            "photos": [
                {
                    "photo_id": b1.photo_id,
                    "image_rel_path": b1.image_rel_path,
                    "image_sha256": b1.image_sha256,
                    "display_name": "A.png",
                    "favorite": true,
                    "decision": "approved",
                    "comment": "Hero cover",
                    "annotations": []
                },
                {
                    "photo_id": b2.photo_id,
                    "image_rel_path": b2.image_rel_path,
                    "image_sha256": b2.image_sha256,
                    "display_name": "B.png",
                    "favorite": false,
                    "decision": "revision_requested",
                    "comment": "Lift shadows",
                    "annotations": [
                        {
                            "id": "ann_1",
                            "kind": "rect",
                            "x": 0.2,
                            "y": 0.3,
                            "w": 0.25,
                            "h": 0.2,
                            "category": "retouch",
                            "comment": "Clean dust spot"
                        }
                    ]
                }
            ]
        });
        fs::write(&fb_clean, serde_json::to_vec_pretty(&clean_json).unwrap()).unwrap();

        let cancel = AtomicBool::new(false);
        let mut later_round = session.clone();
        later_round.round = 2;
        assert!(verify_feedback_file(&fb_clean, &[later_round], &cancel).is_err());
        let outcome = verify_feedback_file(&fb_clean, std::slice::from_ref(&session), &cancel)
            .unwrap()
            .expect("clean import should not cancel");
        assert_eq!(outcome.imported.verified_on_disk_count, 2);
        assert_eq!(outcome.imported.rejected_mismatch_count, 0);
        assert_eq!(outcome.imported.unmatched_photo_ids.len(), 0);
        assert_eq!(
            outcome.imported.photos[0].association,
            FileAssociationStatus::VerifiedOnDisk
        );
        assert_eq!(
            outcome.imported.photos[0].decision,
            ReviewDecision::Approved
        );

        // 2. Tampered SHA-256 & unknown photo ID must be rejected and excluded from approvals.
        let fb_tampered = folder.join("tampered_feedback.json");
        let tampered_json = serde_json::json!({
            "format": CLIENT_REVIEW_FEEDBACK_FORMAT,
            "schema_version": 1,
            "session_id": "verify_shoot",
            "round": 1,
            "photos": [
                {
                    "photo_id": b1.photo_id,
                    "image_rel_path": b1.image_rel_path,
                    "image_sha256": "0".repeat(64),
                    "favorite": true,
                    "decision": "approved",
                    "comment": "Spoofed hash",
                    "annotations": []
                },
                {
                    "photo_id": "ph_ffffffffffffffffffffffff",
                    "image_rel_path": "images/photo_0099.jpg",
                    "image_sha256": "1".repeat(64),
                    "favorite": true,
                    "decision": "approved",
                    "comment": "Injected unknown photo",
                    "annotations": []
                }
            ]
        });
        fs::write(
            &fb_tampered,
            serde_json::to_vec_pretty(&tampered_json).unwrap(),
        )
        .unwrap();
        let tampered_out =
            verify_feedback_file(&fb_tampered, std::slice::from_ref(&session), &cancel)
                .unwrap()
                .unwrap();
        assert_eq!(tampered_out.imported.rejected_mismatch_count, 1);
        assert_eq!(tampered_out.imported.unmatched_photo_ids.len(), 1);
        assert_eq!(
            tampered_out.imported.photos[0].association,
            FileAssociationStatus::RejectedMismatch
        );
        assert_eq!(
            tampered_out.imported.photos[0].decision,
            ReviewDecision::Pending
        );
        assert!(!tampered_out.imported.photos[0].favorite);

        let mut session_with_tampered = session.clone();
        session_with_tampered.feedback = Some(tampered_out.imported);
        assert!(
            session_with_tampered
                .verified_matching_bindings(CollectionSelectionKind::ApprovedOnly)
                .is_empty()
        );

        // 3. Modifying exported JPEG on disk after export flags ExportedFileModifiedOnDisk.
        let exported_jpg_1 = gallery_dir.join("images").join("photo_0001.jpg");
        fs::write(&exported_jpg_1, b"replaced-jpeg-bytes").unwrap();
        let modified_out = verify_feedback_file(&fb_clean, std::slice::from_ref(&session), &cancel)
            .unwrap()
            .unwrap();
        assert_eq!(modified_out.imported.modified_on_disk_count, 1);
        assert_eq!(modified_out.imported.verified_on_disk_count, 1);
        assert_eq!(
            modified_out.imported.photos[0].association,
            FileAssociationStatus::ExportedFileModifiedOnDisk
        );

        // 4. Removing exported gallery folder falls back to verified session manifest digest.
        fs::remove_dir_all(&gallery_dir).unwrap();
        let offline_out = verify_feedback_file(&fb_clean, std::slice::from_ref(&session), &cancel)
            .unwrap()
            .unwrap();
        assert_eq!(offline_out.imported.offline_manifest_count, 2);
        assert_eq!(
            offline_out.imported.photos[0].association,
            FileAssociationStatus::VerifiedManifestGalleryOffline
        );

        // 5. Unknown session_id must fail cleanly (never accept arbitrary paths).
        let fb_unknown = folder.join("unknown_session.json");
        let unknown_json = serde_json::to_string(&clean_json)
            .unwrap()
            .replace("verify_shoot", "other_unknown_session");
        fs::write(&fb_unknown, unknown_json).unwrap();
        assert!(
            verify_feedback_file(&fb_unknown, std::slice::from_ref(&session), &cancel).is_err()
        );

        // 6. Pre-cancelled verification returns Ok(None).
        let cancelled = AtomicBool::new(true);
        assert!(
            verify_feedback_file(&fb_clean, std::slice::from_ref(&session), &cancelled)
                .unwrap()
                .is_none()
        );
    });
}

#[test]
fn end_to_end_export_import_resolve_collection_and_without_selection() {
    test_app("client_review_e2e", |app, folder| {
        let ctx = Context::default();
        let p1 = folder.join("HERO_01.png");
        let p2 = folder.join("RETOUCH_02.png");
        let p3 = folder.join("EXTRA_03.png");
        image::RgbImage::from_pixel(24, 16, image::Rgb([200, 120, 80]))
            .save(&p1)
            .unwrap();
        image::RgbImage::from_pixel(24, 16, image::Rgb([80, 140, 200]))
            .save(&p2)
            .unwrap();
        image::RgbImage::from_pixel(24, 16, image::Rgb([110, 180, 100]))
            .save(&p3)
            .unwrap();
        let orig_bytes_1 = fs::read(&p1).unwrap();
        let orig_bytes_2 = fs::read(&p2).unwrap();
        let orig_bytes_3 = fs::read(&p3).unwrap();

        // Works even when NO folder or photo is selected.
        app.open_client_review(&ctx);
        assert!(app.client_review.is_open());
        app.client_review.cancel();
        assert!(!app.client_review.is_open());

        // Open folder and clear selection: still opens cleanly and targets current scope.
        app.open(folder.to_owned(), &ctx);
        app.selected = None;
        app.selected_paths.clear();
        app.open_client_review(&ctx);
        assert!(app.client_review.is_open());
        assert_eq!(
            app.client_review.draft.export_source,
            ExportSource::CurrentScope
        );

        let gallery_out = folder.join("exported_review");
        app.client_review.draft.gallery_options.title = "Client Lookbook".to_owned();
        app.client_review.draft.client_name = "Taylor".to_owned();
        app.client_review.draft.output_dir = Some(gallery_out.clone());
        app.client_review.draft.open_in_browser = false;
        app.start_client_review_export(&ctx);
        assert!(
            app.client_review.export_job.is_some(),
            "export job should start: {:?}",
            app.client_review.error
        );

        let deadline = Instant::now() + Duration::from_secs(60);
        while app.client_review.export_job.is_some() && Instant::now() < deadline {
            app.poll_client_review_jobs(&ctx);
            std::thread::sleep(Duration::from_millis(15));
        }
        assert!(
            app.client_review.export_job.is_none(),
            "client review export timed out"
        );
        assert!(
            app.client_review.error.is_none(),
            "client review export failed: {:?}",
            app.client_review.error
        );
        assert!(gallery_out.join("index.html").is_file());
        assert!(gallery_out.join("review_manifest.json").is_file());
        assert_eq!(app.client_review.sessions.len(), 1);

        let session = app.client_review.sessions[0].clone();
        assert_eq!(session.photos.len(), 3);
        let b_hero = session
            .photos
            .iter()
            .find(|b| b.file_name == "HERO_01.png")
            .unwrap();
        let b_retouch = session
            .photos
            .iter()
            .find(|b| b.file_name == "RETOUCH_02.png")
            .unwrap();
        let b_extra = session
            .photos
            .iter()
            .find(|b| b.file_name == "EXTRA_03.png")
            .unwrap();

        // Simulate client downloading feedback JSON offline from the gallery.
        let fb_path = folder.join("taylor_feedback.json");
        let fb_doc = serde_json::json!({
            "format": CLIENT_REVIEW_FEEDBACK_FORMAT,
            "schema_version": 1,
            "session_id": session.session_id,
            "round": 1,
            "gallery_title": "Client Lookbook",
            "reviewer_name": "Taylor",
            "submitted_unix_secs": now_unix_secs(),
            "general_notes": "Hero 01 is approved; please retouch Retouch 02.",
            "photos": [
                {
                    "photo_id": b_hero.photo_id,
                    "image_rel_path": b_hero.image_rel_path,
                    "image_sha256": b_hero.image_sha256,
                    "display_name": "HERO_01.png",
                    "favorite": true,
                    "decision": "approved",
                    "comment": "Final pick!",
                    "annotations": []
                },
                {
                    "photo_id": b_retouch.photo_id,
                    "image_rel_path": b_retouch.image_rel_path,
                    "image_sha256": b_retouch.image_sha256,
                    "display_name": "RETOUCH_02.png",
                    "favorite": false,
                    "decision": "revision_requested",
                    "comment": "Soften highlight",
                    "annotations": [
                        {
                            "id": "ann_r1",
                            "kind": "rect",
                            "x": 0.15,
                            "y": 0.20,
                            "w": 0.30,
                            "h": 0.25,
                            "category": "retouch",
                            "comment": "Fix glare in corner"
                        },
                        {
                            "id": "ann_p2",
                            "kind": "pin",
                            "x": 0.65,
                            "y": 0.50,
                            "category": "color_tone",
                            "comment": "Warm skin tone"
                        }
                    ]
                },
                {
                    "photo_id": b_extra.photo_id,
                    "image_rel_path": b_extra.image_rel_path,
                    "image_sha256": b_extra.image_sha256,
                    "display_name": "EXTRA_03.png",
                    "favorite": false,
                    "decision": "pending",
                    "comment": "",
                    "annotations": []
                }
            ]
        });
        fs::write(&fb_path, serde_json::to_vec_pretty(&fb_doc).unwrap()).unwrap();

        // Import feedback asynchronously and poll to completion.
        app.start_client_review_import(fb_path, &ctx);
        assert!(app.client_review.import_job.is_some());
        let deadline = Instant::now() + Duration::from_secs(30);
        while app.client_review.import_job.is_some() && Instant::now() < deadline {
            app.poll_client_review_jobs(&ctx);
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(app.client_review.import_job.is_none());
        assert!(app.client_review.error.is_none());

        let counts = app.client_review.sessions[0].summary_counts();
        assert_eq!(counts.approved, 1);
        assert_eq!(counts.favorites, 1);
        assert_eq!(counts.revision_requested, 1);
        assert_eq!(counts.total_annotations, 2);
        assert_eq!(counts.unresolved_annotations, 2);

        // Resolve one annotation & persist photographer note.
        app.toggle_review_annotation_resolved(&b_retouch.photo_id, "ann_r1");
        app.save_review_photographer_note(
            &b_retouch.photo_id,
            "Glare removed in Develop".to_owned(),
        );
        let reloaded = load_all(&app.client_review_dir());
        assert_eq!(reloaded.sessions.len(), 1);
        let reloaded_rec = reloaded.sessions[0]
            .reviewed_for(&b_retouch.photo_id)
            .unwrap();
        assert!(reloaded_rec.resolved_annotations.contains("ann_r1"));
        assert_eq!(reloaded_rec.unresolved_annotation_count(), 1);
        assert_eq!(reloaded_rec.photographer_note, "Glare removed in Develop");

        // Create collection of Approved photos in RAWr catalog.
        app.client_review.draft.collection_kind = CollectionSelectionKind::ApprovedOnly;
        app.client_review.draft.collection_name = "Taylor Approved Finals".to_owned();
        app.client_review.draft.open_collection_in_library = false;
        app.create_collection_from_client_review(&ctx);
        assert!(app.client_review.error.is_none());

        let album = app
            .albums
            .iter()
            .find(|a| a.name == "Taylor Approved Finals")
            .expect("approved collection should exist in catalog");
        assert_eq!(album.photo_count, 1);
        let album_id = album.id;
        let album_entries = app
            .catalog
            .query_scope(&CatalogScope::Album(album.id), &CatalogFilter::default())
            .unwrap();
        assert_eq!(album_entries.len(), 1);
        assert_eq!(album_entries[0].file_name, "HERO_01.png");

        // Optional catalog curation sync flags approved photo as Picked.
        app.client_review.draft.sync_approved_as_picked = true;
        app.client_review.draft.sync_favorites_as_five_star = true;
        app.sync_client_marks_to_catalog();
        assert!(app.client_review.error.is_none());
        let hero_entry = app
            .all
            .iter()
            .find(|e| e.file_name == "HERO_01.png")
            .unwrap();
        assert_eq!(hero_entry.flag, PickFlag::Picked);
        assert_eq!(hero_entry.rating, 5);

        // Next revision round (Revisions Only) targets ONLY RETOUCH_02.png.
        app.prepare_next_revision_round(&session.session_id, true);
        assert_eq!(app.client_review.draft.revision_round, 2);
        assert_eq!(
            app.client_review.draft.export_source,
            ExportSource::SessionRevisions
        );
        let (rev_count, all_count) = app.revision_parent_photo_counts();
        assert_eq!(rev_count, 1);
        assert_eq!(all_count, 3);

        // A revision is an independent gallery. Never replace the first round's
        // bindings, notes or approved collection with the subset being revised.
        app.start_client_review_export(&ctx);
        let deadline = Instant::now() + Duration::from_secs(60);
        while app.client_review.export_job.is_some() && Instant::now() < deadline {
            app.poll_client_review_jobs(&ctx);
            std::thread::sleep(Duration::from_millis(15));
        }
        assert!(app.client_review.export_job.is_none());
        assert!(
            app.client_review.error.is_none(),
            "{:?}",
            app.client_review.error
        );
        let sessions = load_all(&app.client_review_dir()).sessions;
        assert_eq!(sessions.len(), 2);
        let first = sessions.iter().find(|s| s.round == 1).unwrap();
        let second = sessions.iter().find(|s| s.round == 2).unwrap();
        assert_eq!(first.session_id, session.session_id);
        assert_eq!(first.created_album_id, Some(album_id));
        assert_eq!(first.summary_counts().approved, 1);
        assert_ne!(second.session_id, first.session_id);
        assert_eq!(second.photos.len(), 1);
        assert!(second.feedback.is_none());

        // Originals must remain completely unmodified.
        assert_eq!(fs::read(&p1).unwrap(), orig_bytes_1);
        assert_eq!(fs::read(&p2).unwrap(), orig_bytes_2);
        assert_eq!(fs::read(&p3).unwrap(), orig_bytes_3);
    });
}

#[test]
fn stale_job_results_are_discarded() {
    test_app("client_review_stale", |app, folder| {
        let ctx = Context::default();
        let p1 = folder.join("S.png");
        fs::write(&p1, b"s").unwrap();
        let (session, _) = export_fixture_session(folder, "stale_check", &[p1]);

        let (tx_exp, rx_exp) = mpsc::channel();
        app.client_review.export_job = Some(PendingExportJob {
            job_id: 42,
            cancel: Arc::new(AtomicBool::new(false)),
            rx: rx_exp,
            progress: ExportProgress {
                done: 0,
                total: 1,
                message: "Exporting".to_owned(),
            },
        });
        tx_exp
            .send(ExportJobMsg::Done {
                job_id: 7,
                result: Ok(Box::new(ExportJobOutcome {
                    session: session.clone(),
                    index_html_path: folder.join("index.html"),
                    open_in_browser: false,
                })),
            })
            .unwrap();
        app.poll_client_review_jobs(&ctx);
        assert!(app.client_review.sessions.is_empty());
        assert!(app.client_review.export_job.is_some());
        // Keep the active exporter alive while testing an unrelated stale import.

        let (tx_imp, rx_imp) = mpsc::channel();
        app.client_review.import_job = Some(PendingImportJob {
            job_id: 99,
            cancel: Arc::new(AtomicBool::new(false)),
            rx: rx_imp,
        });
        tx_imp
            .send(ImportJobMsg::Done {
                job_id: 3,
                result: Ok(Box::new(FeedbackImportOutcome {
                    session_id: session.session_id,
                    imported: ImportedReviewState {
                        imported_unix_secs: 1,
                        feedback_round: 1,
                        reviewer_name: "Stale".to_owned(),
                        submitted_unix_secs: 1,
                        general_notes: String::new(),
                        source_file_name: "stale.json".to_owned(),
                        photos: Vec::new(),
                        unmatched_photo_ids: Vec::new(),
                        verified_on_disk_count: 0,
                        offline_manifest_count: 0,
                        modified_on_disk_count: 0,
                        rejected_mismatch_count: 0,
                    },
                })),
            })
            .unwrap();
        app.poll_client_review_jobs(&ctx);
        assert!(app.client_review.error.is_none());
        assert!(app.client_review.import_job.is_some());
        drop(tx_exp);
        app.poll_client_review_jobs(&ctx);
        assert!(app.client_review.error.is_some());
        assert!(app.client_review.export_job.is_none());
        drop(tx_imp);
    });
}

#[test]
fn headless_modal_renders_all_tabs() {
    test_app("client_review_ui", |app, folder| {
        let ctx = Context::default();
        crate::theme::apply_darkroom_theme(&ctx);
        let p1 = folder.join("UI_01.png");
        fs::write(&p1, b"ui").unwrap();
        let (mut session, _) = export_fixture_session(folder, "ui_session", &[p1]);
        let pid = session.photos[0].photo_id.clone();
        session.feedback = Some(ImportedReviewState {
            imported_unix_secs: 1_735_584_000,
            feedback_round: 1,
            reviewer_name: "Morgan".to_owned(),
            submitted_unix_secs: 1_735_584_000,
            general_notes: "Nice lighting.".to_owned(),
            source_file_name: "feedback.json".to_owned(),
            photos: vec![ReviewedPhotoRecord {
                photo_id: pid.clone(),
                favorite: true,
                decision: ReviewDecision::RevisionRequested,
                comment: "Adjust crop".to_owned(),
                annotations: vec![
                    RegionAnnotation {
                        id: "ann_1".to_owned(),
                        kind: AnnotationKind::Pin,
                        x: 0.35,
                        y: 0.45,
                        w: 0.0,
                        h: 0.0,
                        category: AnnotationCategory::Retouch,
                        comment: "Soften blemish".to_owned(),
                    },
                    RegionAnnotation {
                        id: "ann_2".to_owned(),
                        kind: AnnotationKind::Rect,
                        x: 0.5,
                        y: 0.2,
                        w: 0.3,
                        h: 0.25,
                        category: AnnotationCategory::CropFraming,
                        comment: "Trim edge".to_owned(),
                    },
                ],
                association: FileAssociationStatus::VerifiedOnDisk,
                association_note: None,
                resolved_annotations: HashSet::new(),
                photographer_note: String::new(),
            }],
            unmatched_photo_ids: Vec::new(),
            verified_on_disk_count: 1,
            offline_manifest_count: 0,
            modified_on_disk_count: 0,
            rejected_mismatch_count: 0,
        });

        app.client_review.open = true;
        app.client_review.loaded_dir = Some(app.client_review_dir());
        app.client_review.sessions = vec![session];
        app.client_review
            .select_session_internal(Some("ui_session".to_owned()));

        let raw_input = RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1280.0, 820.0),
            )),
            ..Default::default()
        };

        for tab in [UiTab::Export, UiTab::Review, UiTab::Deliver] {
            app.client_review.draft.tab = tab;
            let mut out = ctx.run_ui(raw_input.clone(), |ui| {
                let c = ui.ctx().clone();
                app.show_client_review(&c);
            });
            assert!(!out.shapes.is_empty(), "tab {tab:?} should render UI");
            out.textures_delta.clear();
            if tab == UiTab::Review {
                let deadline = Instant::now() + Duration::from_secs(15);
                while app.client_review.preview_job.is_some() && Instant::now() < deadline {
                    app.poll_client_review_jobs(&ctx);
                    std::thread::sleep(Duration::from_millis(10));
                }
                assert!(
                    app.client_review.preview_texture.is_some(),
                    "verified exported JPEG preview should load for annotated review: {:?}",
                    app.client_review.preview_error
                );
                let mut out_loaded = ctx.run_ui(raw_input.clone(), |ui| {
                    let c = ui.ctx().clone();
                    app.show_client_review(&c);
                });
                assert!(!out_loaded.shapes.is_empty());
                out_loaded.textures_delta.clear();
            }
        }
        app.client_review.cancel();
    });
}
