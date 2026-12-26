//! Unified `.rawr.json` + `.xmp` sidecar persistence with cross-platform case awareness.

use crate::xmp::{atomic_write, read_xmp_file, read_xmp_recipe, write_xmp_file_with_recipe};
use rawr_core::SidecarDocument;
use rawr_platform::{default_sidecar_path, find_sidecar_case_aware};
use std::path::Path;
use tracing::warn;

/// Loads the non-destructive sidecar document for `media_path`, merging any external
/// `.xmp` curation & CRS `crs:*` develop changes (e.g., edits or ratings assigned
/// in FastRawViewer or other XMP-compatible RAW workflows).
pub fn load_sidecar(media_path: &Path) -> SidecarDocument {
    let rawr_path = find_sidecar_case_aware(media_path, "rawr.json");
    let xmp_path = find_sidecar_case_aware(media_path, "xmp");

    let mut doc = rawr_path
        .as_deref()
        .and_then(|p| std::fs::read_to_string(p).ok())
        .and_then(|txt| SidecarDocument::from_json(&txt).ok())
        .unwrap_or_default();

    // If `.xmp` exists and either `.rawr.json` is absent or `.xmp` was modified more recently,
    // adopt curation metadata and any CRS `crs:*` develop recipe from `.xmp`.
    if let Some(xp) = xmp_path {
        let xmp_is_newer = match (&rawr_path, std::fs::metadata(&xp)) {
            (None, Ok(_)) => true,
            (Some(rp), Ok(xm)) => std::fs::metadata(rp)
                .ok()
                .and_then(|rm| Some(xm.modified().ok()? > rm.modified().ok()?))
                .unwrap_or(false),
            _ => false,
        };
        if xmp_is_newer {
            if let Some(mut xmp_curation) = read_xmp_file(&xp) {
                if xmp_curation.creator.is_none() {
                    xmp_curation.creator = doc.curation.creator;
                }
                if xmp_curation.copyright.is_none() {
                    xmp_curation.copyright = doc.curation.copyright;
                }
                xmp_curation.in_quick_collection = doc.curation.in_quick_collection;
                if xmp_curation.gps_lat.is_none() {
                    xmp_curation.gps_lat = doc.curation.gps_lat;
                }
                if xmp_curation.gps_lon.is_none() {
                    xmp_curation.gps_lon = doc.curation.gps_lon;
                }
                if xmp_curation.video_trim_in_sec.is_none() {
                    xmp_curation.video_trim_in_sec = doc.curation.video_trim_in_sec;
                }
                if xmp_curation.video_trim_out_sec.is_none() {
                    xmp_curation.video_trim_out_sec = doc.curation.video_trim_out_sec;
                }
                doc.curation = xmp_curation;
            }
            if let Some(xmp_recipe) = read_xmp_recipe(&xp) {
                *doc.active_recipe_mut() = xmp_recipe;
            }
        }
    }

    doc
}

/// Persists both standard `.xmp` (interoperable ratings, flags, color labels, keywords,
/// and standard `crs:*` develop attributes) and `.rawr.json` (complete edit recipe,
/// masks, snapshots, virtual copies).
pub fn save_sidecar(media_path: &Path, doc: &SidecarDocument) -> std::io::Result<()> {
    // Write `.xmp` before `.rawr.json` so `rawr`'s own save never leaves `.xmp` with a
    // strictly newer mtime than `.rawr.json`.
    let xmp_path = find_sidecar_case_aware(media_path, "xmp")
        .unwrap_or_else(|| default_sidecar_path(media_path, "xmp"));
    if let Err(err) =
        write_xmp_file_with_recipe(&xmp_path, &doc.curation, Some(doc.active_recipe()))
    {
        warn!("Failed to sync XMP sidecar {:?}: {err}", xmp_path);
    }

    let rawr_path = find_sidecar_case_aware(media_path, "rawr.json")
        .unwrap_or_else(|| default_sidecar_path(media_path, "rawr.json"));
    let json = doc
        .to_json_pretty()
        .map_err(|e| std::io::Error::other(e.to_string()))?;
    atomic_write(&rawr_path, json.as_bytes())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rawr_core::{CameraProfileId, ColorLabel, PickFlag};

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
}
