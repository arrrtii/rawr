use super::archive::{Index, bytes};
use super::review::{Choice, Status};
use super::{Progress, archive, documents, package, review};
use rawr_catalog::{CatalogService, save_sidecar};
use rawr_core::{ComposeDocument, ComposeLayerKind, LocalMask, Preset, SidecarDocument, SubMask};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

fn source(root: &Path) -> PathBuf {
    let path = root.join("Sunset.png");
    image::RgbImage::from_pixel(32, 24, image::Rgb([17, 120, 207]))
        .save(&path)
        .unwrap();
    let mut doc = SidecarDocument::default();
    doc.master.masks.push(LocalMask {
        sub_masks: vec![SubMask::Raster {
            label: "Hair".into(),
            width: 2,
            height: 2,
            alpha_r8: vec![0, 192, 128, 255],
            op: Default::default(),
            source: None,
            depth_selection: None,
            subject_edges: None,
        }],
        ..Default::default()
    });
    doc.curation.rating = 3;
    doc.ai_enhance.denoise_cache_file = Some("machine-specific.cache".into());
    save_sidecar(&path, &doc).unwrap();
    let mut compose = ComposeDocument {
        base_photo_path: Some(path.clone()),
        ..Default::default()
    };
    compose.layers[0].opacity = 0.8;
    compose
        .save_to_path(&ComposeDocument::sidecar_path_for(&path))
        .unwrap();
    path
}

fn start(root: &Path, path: &Path) -> (PathBuf, PathBuf) {
    let preset = Preset {
        id: "warm".into(),
        name: "Warm".into(),
        category: "User".into(),
        built_in: false,
        recipe: Default::default(),
        mask: Default::default(),
    };
    rawr_core::save_user_preset(root, &preset).unwrap();
    let dest = root.join("one.rawrshoot");
    package::pack(&[path.into()], Some(root), &dest, &Progress::default()).unwrap();
    let folder = package::extract(&dest, root, &Progress::default()).unwrap();
    let proxy = Index::read(&folder).unwrap().photos[0].path(&folder, 0);
    (folder, proxy)
}

fn returned(root: &Path, path: &Path) -> PathBuf {
    let (folder, proxy) = start(root, path);
    let mut doc = documents::local(&proxy).unwrap();
    doc.master.exposure = 1.25;
    save_sidecar(&proxy, &doc).unwrap();
    let sidecar = ComposeDocument::sidecar_path_for(&proxy);
    let mut compose = ComposeDocument::load_from_path(&sidecar).unwrap();
    compose.layers[0].opacity = 0.7;
    compose.save_to_path(&sidecar).unwrap();
    let output = root.join("return.rawrshoot");
    package::return_edits(&folder, &output, &Progress::default()).unwrap();
    output
}

#[test]
fn round_trip_native_masks_presets_compose_and_clean_return() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let path = source(root);
    let (folder, proxy) = start(root, &path);
    let doc = documents::local(&proxy).unwrap();
    assert_eq!(doc.master, documents::local(&path).unwrap().master);
    assert_eq!(doc.curation.rating, 3);
    assert_eq!(doc.ai_enhance, Default::default());
    let compose =
        ComposeDocument::load_from_path(&ComposeDocument::sidecar_path_for(&proxy)).unwrap();
    assert_eq!(compose.base_photo_path.as_ref(), Some(&proxy));
    assert!(folder.join("Presets/001.rawrpreset.json").is_file());
    let output = root.join("return.rawrshoot");
    package::return_edits(&folder, &output, &Progress::default()).unwrap();
    let review = review::scan(&output, &[path], &Progress::default()).unwrap();
    assert!(review.rows[0].status == Status::Unchanged);
    assert!(review.rows[0].choice == Choice::Keep);
    fs::remove_file(rawr_platform::default_sidecar_path(&proxy, "rawr.json")).unwrap();
    assert!(package::return_edits(&folder, &root.join("missing"), &Progress::default()).is_err());
    assert!(!root.join("missing").exists());
}

#[test]
fn renamed_original_matches_and_independent_local_rating_and_cache_survive() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let path = source(root);
    let output = returned(root, &path);
    let original = fs::read(&path).unwrap();
    let renamed = root.join("renamed.png");
    fs::rename(&path, &renamed).unwrap();
    let mut doc = documents::local(&path).unwrap();
    doc.curation.rating = 5;
    save_sidecar(&renamed, &doc).unwrap();
    fs::rename(
        ComposeDocument::sidecar_path_for(&path),
        ComposeDocument::sidecar_path_for(&renamed),
    )
    .unwrap();
    let review = review::scan(
        &output,
        std::slice::from_ref(&renamed),
        &Progress::default(),
    )
    .unwrap();
    assert!(review.rows[0].status == Status::Safe);
    let service = CatalogService::new(root).unwrap();
    let outcome = review::apply(review, &service, root, &Progress::default());
    assert!(outcome.first_error.is_none(), "{:?}", outcome.first_error);
    assert_eq!(outcome.modified_paths, vec![renamed.clone()]);
    assert_eq!(original, fs::read(&renamed).unwrap());
    let merged = documents::local(&renamed).unwrap();
    assert_eq!(merged.curation.rating, 5);
    assert_eq!(merged.ai_enhance, doc.ai_enhance);
    assert_eq!(merged.master.exposure, 1.25);
    let compose =
        ComposeDocument::load_from_path(&ComposeDocument::sidecar_path_for(&renamed)).unwrap();
    assert_eq!(compose.layers[0].opacity, 0.7);
    assert_eq!(compose.base_photo_path, Some(renamed));
    assert!(root.join("Portable Shoot Backups").is_dir());
}

#[test]
fn conflicting_return_can_be_kept_as_a_virtual_copy_and_stale_review_refuses_writes() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let path = source(root);
    let output = returned(root, &path);
    let mut doc = documents::local(&path).unwrap();
    doc.master.exposure = -1.;
    save_sidecar(&path, &doc).unwrap();
    let scan = || review::scan(&output, std::slice::from_ref(&path), &Progress::default()).unwrap();
    let mut review = scan();
    assert!(review.rows[0].status == Status::Conflict);
    assert!(review.rows[0].choice == Choice::Keep);
    review.rows[0].choice = Choice::Use;
    doc.master.exposure = -2.;
    save_sidecar(&path, &doc).unwrap();
    let service = CatalogService::new(root).unwrap();
    let stale = review::apply(review, &service, root, &Progress::default());
    assert!(stale.first_error.is_some());
    assert!(stale.modified_paths.is_empty());
    let mut review = scan();
    review.rows[0].choice = Choice::Copy;
    let outcome = review::apply(review, &service, root, &Progress::default());
    assert!(outcome.first_error.is_none(), "{:?}", outcome.first_error);
    let merged = documents::local(&path).unwrap();
    assert_eq!(merged.active_recipe().exposure, -2.);
    assert_eq!(merged.virtual_copies[0].recipe.exposure, 1.25);
    assert_eq!(
        documents::local_compose(&path).unwrap().unwrap().layers[0].opacity,
        0.8
    );
}

#[test]
fn corruption_cancellation_and_existing_packages_never_publish_partial_results() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let path = source(root);
    let dest = root.join("test.rawrshoot");
    let pack = |p: &Progress| package::pack(std::slice::from_ref(&path), None, &dest, p);
    let p = Progress::default();
    p.cancel.store(true, Ordering::Release);
    assert!(pack(&p).is_err());
    assert!(!dest.exists());
    pack(&Progress::default()).unwrap();
    let mut data = fs::read(&dest).unwrap();
    assert!(pack(&Progress::default()).is_err());
    assert_eq!(data, fs::read(&dest).unwrap());
    assert!(archive::Reader::open(&dest, true).is_err());
    *data.last_mut().unwrap() ^= 1;
    fs::write(&dest, data).unwrap();
    let count = fs::read_dir(root).unwrap().count();
    assert!(package::extract(&dest, root, &Progress::default()).is_err());
    assert_eq!(fs::read_dir(root).unwrap().count(), count);
}

#[test]
fn imported_references_and_device_arguments_are_never_trusted() {
    let mut doc = SidecarDocument::default();
    doc.ai_enhance.remove_cache_file = Some("../secret".into());
    assert!(documents::incoming(&bytes(&doc).unwrap()).is_err());
    doc.ai_enhance = Default::default();
    doc.add_snapshot("local", 0);
    doc.snapshots[0].recipe.lut_path = Some("/profiles/a.cube".into());
    assert!(documents::incoming(&bytes(&doc).unwrap()).is_err());
    doc.snapshots.clear();
    doc.schema_version = u32::MAX;
    assert!(documents::incoming(&bytes(&doc).unwrap()).is_err());
    let mut compose = ComposeDocument::default();
    compose.layers[0].kind = ComposeLayerKind::ImageFile {
        path: PathBuf::from("../portrait.png"),
    };
    assert!(documents::compose(&bytes(&compose).unwrap()).is_err());
    compose.layers[0].kind = ComposeLayerKind::Group {
        pass_through: true,
        expanded: true,
    };
    compose.layers[0].parent_group_id = Some(compose.layers[0].id.clone());
    assert!(documents::compose(&bytes(&compose).unwrap()).is_err());
    assert!(package::valid_device("my-laptop.tailnet"));
    for bad in ["-v", "host:22", "foo/bar", "local;send", "..", ""] {
        assert!(!package::valid_device(bad));
    }
}

#[test]
fn mismatched_duplicate_and_corrupt_index_do_not_select_any_target() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let path = source(root);
    let output = returned(root, &path);
    let duplicate = root.join("duplicate.png");
    fs::copy(&path, &duplicate).unwrap();
    let review = review::scan(&output, &[duplicate, path], &Progress::default()).unwrap();
    assert!(review.rows[0].status == Status::Duplicate);
    assert!(review.rows[0].choice == Choice::Keep);
    assert!(review.rows[0].path.is_none());
    let mut index = Index::new(vec![review.rows[0].meta.clone()]).unwrap();
    index.photos[0].id[0] ^= 1;
    fs::write(root.join(archive::INDEX), bytes(&index).unwrap()).unwrap();
    assert!(Index::read(root).is_err());
}

#[test]
fn modal_works_without_a_selection_and_discards_stale_results() {
    super::super::tests::test_app("portable_shoot", |app, _| {
        let ctx = egui::Context::default();
        app.open_portable_shoot(&ctx);
        assert!(app.portable_shoot.is_open());
        // This headless frame has no renderer to consume the font atlas update.
        ctx.run_ui(Default::default(), |ui| app.show_portable_shoot(ui.ctx()))
            .textures_delta
            .clear();
        assert!(app.portable_shoot.is_open());
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        let progress = std::sync::Arc::new(Progress::default());
        app.portable_shoot.job = Some(super::Job {
            rx,
            progress: progress.clone(),
            title: "Opening".into(),
        });
        tx.send(Ok(super::Finished::Extracted(PathBuf::from("stale"))))
            .unwrap();
        app.scope_session_id = app.scope_session_id.wrapping_add(1);
        app.show_portable_shoot(&ctx);
        assert!(progress.cancel.load(Ordering::Acquire));
        assert!(!app.portable_shoot.is_open());
        assert!(app.portable_shoot.extracted.is_none());
    });
}
