use super::*;
use rawr_core::{CameraProfileId, ColorLabel, PickFlag};
use rawr_platform::default_sidecar_path;

#[test]
fn two_way_xmp_develop_sidecar_roundtrip() {
    let dir =
        std::env::temp_dir().join(format!("rawr_xmp_develop_roundtrip_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let media_path = dir.join("DSC04200.ARW");
    std::fs::write(&media_path, b"dummy raw").unwrap();

    let mut doc = SidecarDocument::default();
    doc.curation.rating = 5;
    doc.curation.flag = PickFlag::Picked;
    doc.curation.color_label = ColorLabel::Blue;
    doc.curation.keywords = vec!["mountain".to_owned(), "film".to_owned()];

    let recipe = doc.active_recipe_mut();
    recipe.exposure = 1.25;
    recipe.contrast = 18.0;
    recipe.highlights = -32.0;
    recipe.shadows = 24.0;
    recipe.calibration.shadows_tint = -14.0;
    recipe.camera_profile = CameraProfileId::AdobeLandscape;
    recipe.hsl.hue[0] = 12.0;
    recipe.hsl.saturation[3] = -25.0;
    recipe.hsl.luminance[5] = 16.0;
    recipe.geometry.crop_rect = [0.1, 0.15, 0.9, 0.85];
    recipe.geometry.straighten_deg = -2.25;

    save_sidecar(&media_path, &doc).unwrap();

    let rawr_json_path = default_sidecar_path(&media_path, "rawr.json");
    let xmp_path = default_sidecar_path(&media_path, "xmp");
    assert!(rawr_json_path.exists());
    assert!(xmp_path.exists());

    let xmp_text = std::fs::read_to_string(&xmp_path).unwrap();
    assert!(xmp_text.contains("xmlns:crs=\"http://ns.adobe.com/camera-raw-settings/1.0/\""));
    assert!(xmp_text.contains("crs:Exposure2012=\"+1.25\""));
    assert!(xmp_text.contains("crs:ShadowTint=\"-14\""));
    assert!(xmp_text.contains("crs:CameraProfile=\"Adobe Landscape\""));

    // Delete `.rawr.json` and verify `load_sidecar` reconstructs develop settings from `.xmp`.
    std::fs::remove_file(&rawr_json_path).unwrap();
    assert!(!rawr_json_path.exists());

    let loaded = load_sidecar(&media_path);
    assert_eq!(loaded.curation.rating, 5);
    assert_eq!(loaded.curation.flag, PickFlag::Picked);
    assert_eq!(loaded.curation.color_label, ColorLabel::Blue);
    assert_eq!(loaded.curation.keywords, vec!["mountain", "film"]);

    let loaded_recipe = loaded.active_recipe();
    assert!((loaded_recipe.exposure - 1.25).abs() < 1e-3);
    assert!((loaded_recipe.contrast - 18.0).abs() < 1e-3);
    assert!((loaded_recipe.highlights - (-32.0)).abs() < 1e-3);
    assert!((loaded_recipe.shadows - 24.0).abs() < 1e-3);
    assert!((loaded_recipe.calibration.shadows_tint - (-14.0)).abs() < 1e-3);
    assert_eq!(
        loaded_recipe.camera_profile,
        CameraProfileId::AdobeLandscape
    );
    assert!((loaded_recipe.hsl.hue[0] - 12.0).abs() < 1e-3);
    assert!((loaded_recipe.hsl.saturation[3] - (-25.0)).abs() < 1e-3);
    assert!((loaded_recipe.hsl.luminance[5] - 16.0).abs() < 1e-3);
    assert!((loaded_recipe.geometry.crop_rect[0] - 0.1).abs() < 1e-4);
    assert!((loaded_recipe.geometry.crop_rect[1] - 0.15).abs() < 1e-4);
    assert!((loaded_recipe.geometry.crop_rect[2] - 0.9).abs() < 1e-4);
    assert!((loaded_recipe.geometry.crop_rect[3] - 0.85).abs() < 1e-4);
    assert!((loaded_recipe.geometry.straighten_deg - (-2.25)).abs() < 1e-3);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn neutral_recipe_omits_crs_namespace_from_xmp() {
    let dir = std::env::temp_dir().join(format!("rawr_xmp_neutral_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let media_path = dir.join("NEUTRAL.RAF");
    std::fs::write(&media_path, b"dummy").unwrap();

    let mut doc = SidecarDocument::default();
    doc.curation.rating = 3;
    save_sidecar(&media_path, &doc).unwrap();

    let xmp_path = default_sidecar_path(&media_path, "xmp");
    let xml = std::fs::read_to_string(&xmp_path).unwrap();
    assert!(!xml.contains("xmlns:crs="));
    assert!(read_xmp_recipe(&xmp_path).is_none());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn newer_xmp_preserves_quick_collection_and_fallback_iptc() {
    use std::time::{Duration, SystemTime};

    let dir = std::env::temp_dir().join(format!("rawr_xmp_qc_preserve_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let media_path = dir.join("DSC09999.ARW");
    std::fs::write(&media_path, b"dummy raw").unwrap();

    let mut doc = SidecarDocument::default();
    doc.curation.rating = 3;
    doc.curation.creator = Some("Original Photographer".to_owned());
    doc.curation.copyright = Some("© 2025 Original Studio".to_owned());
    doc.curation.in_quick_collection = true;
    save_sidecar(&media_path, &doc).unwrap();

    let xmp_path = default_sidecar_path(&media_path, "xmp");
    let rawr_json_path = default_sidecar_path(&media_path, "rawr.json");

    // Verify initial XMP contains dc:creator and dc:rights.
    let initial_xmp = std::fs::read_to_string(&xmp_path).unwrap();
    assert!(initial_xmp.contains("<dc:creator>"));
    assert!(initial_xmp.contains("<dc:rights>"));

    // Case 1: External tool writes newer XMP with updated rating but NO creator/copyright.
    let ext_xmp_no_iptc = r#"<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
  <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
    <rdf:Description rdf:about=""
      xmlns:xmp="http://ns.adobe.com/xap/1.0/"
      xmp:Rating="5" />
  </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>"#;
    std::fs::write(&xmp_path, ext_xmp_no_iptc).unwrap();
    let rawr_mtime = std::fs::metadata(&rawr_json_path)
        .unwrap()
        .modified()
        .unwrap_or_else(|_| SystemTime::now());
    std::fs::OpenOptions::new()
        .write(true)
        .open(&xmp_path)
        .unwrap()
        .set_modified(rawr_mtime + Duration::from_secs(10))
        .unwrap();

    let loaded = load_sidecar(&media_path);
    assert_eq!(loaded.curation.rating, 5);
    assert!(loaded.curation.in_quick_collection);
    assert_eq!(
        loaded.curation.creator.as_deref(),
        Some("Original Photographer")
    );
    assert_eq!(
        loaded.curation.copyright.as_deref(),
        Some("© 2025 Original Studio")
    );

    // Case 2: External tool writes newer XMP with new dc:creator and dc:rights.
    let ext_xmp_with_iptc = r#"<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
  <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
    <rdf:Description rdf:about=""
      xmlns:xmp="http://ns.adobe.com/xap/1.0/"
      xmlns:dc="http://purl.org/dc/elements/1.1/"
      xmp:Rating="4">
      <dc:creator><rdf:Seq><rdf:li>Updated Photographer</rdf:li></rdf:Seq></dc:creator>
      <dc:rights><rdf:Alt><rdf:li xml:lang="x-default">© 2026 Updated Agency</rdf:li></rdf:Alt></dc:rights>
    </rdf:Description>
  </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>"#;
    std::fs::write(&xmp_path, ext_xmp_with_iptc).unwrap();
    std::fs::OpenOptions::new()
        .write(true)
        .open(&xmp_path)
        .unwrap()
        .set_modified(rawr_mtime + Duration::from_secs(20))
        .unwrap();

    let loaded2 = load_sidecar(&media_path);
    assert_eq!(loaded2.curation.rating, 4);
    assert!(loaded2.curation.in_quick_collection);
    assert_eq!(
        loaded2.curation.creator.as_deref(),
        Some("Updated Photographer")
    );
    assert_eq!(
        loaded2.curation.copyright.as_deref(),
        Some("© 2026 Updated Agency")
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn damaged_invalid_utf8_and_future_version_sidecars_refuse_auto_overwrite_and_backup_on_recovery() {
    let dir = std::env::temp_dir().join(format!(
        "rawr_corrupt_sidecar_preserve_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let media_path = dir.join("DSC01234.ARW");
    std::fs::write(&media_path, b"dummy raw").unwrap();
    let rawr_json = default_sidecar_path(&media_path, "rawr.json");

    // 1. Malformed JSON: load_checked reports Parse; automatic save_sidecar refuses overwrite;
    //    save_sidecar_with_recovery backs up exact bytes before writing.
    let corrupt_bytes = br#"{ "master": { "exposure": "NOT_A_NUMBER" "#;
    std::fs::write(&rawr_json, corrupt_bytes).unwrap();
    assert!(matches!(
        load_sidecar_checked(&media_path).rawr_json_error,
        Some(SidecarLoadError::Parse { .. })
    ));

    let mut fresh = SidecarDocument::default();
    fresh.active_recipe_mut().exposure = 0.5;
    assert!(
        save_sidecar(&media_path, &fresh).is_err(),
        "automatic save_sidecar must refuse to overwrite malformed .rawr.json"
    );
    assert_eq!(std::fs::read(&rawr_json).unwrap(), corrupt_bytes);

    save_sidecar_with_recovery(&media_path, &fresh).unwrap();
    let backups = |d: &Path| -> Vec<PathBuf> {
        std::fs::read_dir(d)
            .unwrap()
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.contains(".corrupt.") && n.ends_with(".bak"))
            })
            .collect()
    };
    let b1 = backups(&dir);
    assert_eq!(b1.len(), 1);
    assert_eq!(std::fs::read(&b1[0]).unwrap(), corrupt_bytes);

    // 2. Invalid UTF-8 bytes: load_checked reports Io; auto save refuses; recovery backs up verbatim.
    let bad_utf8 = b"\xFF\xFE\x00invalid-utf8-sidecar";
    std::fs::write(&rawr_json, bad_utf8).unwrap();
    assert!(matches!(
        load_sidecar_checked(&media_path).rawr_json_error,
        Some(SidecarLoadError::Io { .. })
    ));
    assert!(save_sidecar(&media_path, &fresh).is_err());
    save_sidecar_with_recovery(&media_path, &fresh).unwrap();
    let b2 = backups(&dir);
    assert_eq!(b2.len(), 2);
    assert!(
        b2.iter()
            .any(|p| std::fs::read(p).ok().as_deref() == Some(bad_utf8.as_slice()))
    );

    // 3. Unsupported future schema_version: load_checked reports UnsupportedVersion; auto save refuses.
    let future_doc = br#"{ "schema_version": 99, "master": { "exposure": 1.0 } }"#;
    std::fs::write(&rawr_json, future_doc).unwrap();
    assert!(matches!(
        load_sidecar_checked(&media_path).rawr_json_error,
        Some(SidecarLoadError::UnsupportedVersion { found: 99, .. })
    ));
    assert!(save_sidecar(&media_path, &fresh).is_err());
    assert_eq!(std::fs::read(&rawr_json).unwrap(), future_doc);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn failed_json_save_never_writes_xmp_and_own_synced_xmp_never_clobbers_json_state() {
    use std::time::{Duration, SystemTime};

    let dir = std::env::temp_dir().join(format!("rawr_json_first_ordering_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. JSON write fails (directory blocking .rawr.json): .xmp MUST NOT be created or modified.
    let blocked_media = dir.join("BLOCKED.ARW");
    std::fs::write(&blocked_media, b"raw").unwrap();
    let blocked_json = default_sidecar_path(&blocked_media, "rawr.json");
    let blocked_xmp = default_sidecar_path(&blocked_media, "xmp");
    std::fs::create_dir_all(&blocked_json).unwrap();

    let mut edited = SidecarDocument::default();
    edited.active_recipe_mut().exposure = 2.0;
    assert!(save_sidecar(&blocked_media, &edited).is_err());
    assert!(
        !blocked_xmp.exists(),
        "failed JSON write must never create/update .xmp first"
    );

    // 2. Successful save writes JSON first then XMP second; even when XMP has a strictly
    //    newer mtime than JSON, JSON-only state (e.g., lut_path / virtual copies) survives reload.
    let ok_media = dir.join("OK.ARW");
    std::fs::write(&ok_media, b"raw").unwrap();
    let mut rich = SidecarDocument::default();
    rich.active_recipe_mut().exposure = 0.75;
    rich.active_recipe_mut().lut_path = Some("custom_film.cube".to_owned());
    save_sidecar(&ok_media, &rich).unwrap();

    let ok_json = default_sidecar_path(&ok_media, "rawr.json");
    let ok_xmp = default_sidecar_path(&ok_media, "xmp");
    let json_mtime = std::fs::metadata(&ok_json)
        .unwrap()
        .modified()
        .unwrap_or_else(|_| SystemTime::now());
    std::fs::OpenOptions::new()
        .write(true)
        .open(&ok_xmp)
        .unwrap()
        .set_modified(json_mtime + Duration::from_secs(5))
        .unwrap();

    let reloaded = load_sidecar_checked(&ok_media);
    assert!(reloaded.rawr_json_error.is_none());
    assert_eq!(
        reloaded.doc.active_recipe().lut_path.as_deref(),
        Some("custom_film.cube"),
        "RAWr's own newer XMP must not overwrite JSON-only recipe fields"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ambiguous_stem_only_sidecar_fails_closed_on_load_and_save_while_new_saves_disambiguate() {
    let dir = std::env::temp_dir().join(format!("rawr_ambiguous_ownership_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let raw_path = dir.join("SHOT_01.CR3");
    let jpg_path = dir.join("SHOT_01.JPG");
    std::fs::write(&raw_path, b"raw").unwrap();
    std::fs::write(&jpg_path, b"jpg").unwrap();

    // 1. With no existing sidecars, saving on coexisting siblings writes full-filename sidecars.
    let mut raw_doc = SidecarDocument::default();
    raw_doc.curation.rating = 5;
    save_sidecar(&raw_path, &raw_doc).unwrap();
    assert!(dir.join("SHOT_01.CR3.rawr.json").is_file());
    assert!(dir.join("SHOT_01.CR3.xmp").is_file());
    assert!(!dir.join("SHOT_01.rawr.json").exists());

    // 2. When an ambiguous stem-only `SHOT_01.rawr.json` exists alongside both siblings,
    //    both `load_sidecar_checked` and `save_sidecar` must fail closed with `AmbiguousOwnership`.
    std::fs::remove_file(dir.join("SHOT_01.CR3.rawr.json")).unwrap();
    std::fs::remove_file(dir.join("SHOT_01.CR3.xmp")).unwrap();
    let stem_json = dir.join("SHOT_01.rawr.json");
    let stem_bytes = raw_doc.to_json_pretty().unwrap();
    std::fs::write(&stem_json, &stem_bytes).unwrap();

    let loaded = load_sidecar_checked(&raw_path);
    assert!(matches!(
        loaded.rawr_json_error,
        Some(SidecarLoadError::AmbiguousOwnership { .. })
    ));
    assert!(
        save_sidecar(&raw_path, &raw_doc).is_err(),
        "save_sidecar must refuse writing when stem-only sidecar ownership is ambiguous"
    );
    assert_eq!(std::fs::read(&stem_json).unwrap(), stem_bytes.as_bytes());

    let _ = std::fs::remove_dir_all(&dir);
}
