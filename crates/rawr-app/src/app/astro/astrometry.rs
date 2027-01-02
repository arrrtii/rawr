//! A solve belongs to one verified reference image. The catalog is opened only
//! from an explicit file choice and no paths are embedded in setup files.
use super::{Recipe, groups::Calibration, scan::Scan};
use crate::i18n::tr;
use rawr_merge::astro::catalog::{self, PixelScale, SkyCoord, SolveSeed};
use std::{path::PathBuf, sync::atomic::AtomicBool};

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub(super) struct SolutionInfo {
    size: [u32; 2],
    anchors: Vec<([f32; 2], [f64; 2])>,
    pub reference: usize,
    pub tan: [f64; 8],
    pub matches: usize,
    pub rms: f64,
    pub labels: Vec<(f32, f32, String)>,
    pub gains: Option<[f32; 3]>,
}

impl SolutionInfo {
    /// File names and byte counts cannot establish a sky solution. Require
    /// the saved catalog positions to agree with the re-detected stars.
    pub fn verify(&self, scan: &Scan) -> Result<(), String> {
        let report = &scan.light(self.reference)?.report;
        let [x, y, ra, dec, a, b, c, d] = self.tan;
        let wcs = catalog::TanWcs::new(
            report.width,
            report.height,
            [x, y],
            [ra, dec],
            [[a, b], [c, d]],
        )
        .map_err(|e| e.to_string())?;
        if self.size != [report.width, report.height]
            || !(6..=24).contains(&self.anchors.len())
            || !(self.anchors.len()..=1024).contains(&self.matches)
            || !(0.0..=2.).contains(&self.rms)
            || self.labels.len() > 128
            || self.labels.iter().any(|(x, y, t)| {
                t.len() > 256 || !(0.0..=1.).contains(x) || !(0.0..=1.).contains(y)
            })
            || self
                .gains
                .is_some_and(|g| g.iter().any(|v| !(0.01..=100.0).contains(v)))
        {
            return Err(tr("Invalid saved plate solution.").into());
        }
        let count = self
            .anchors
            .iter()
            .filter(|&&([x, y], [ra, dec])| {
                wcs.sky_to_pixel(ra, dec)
                    .is_some_and(|[u, v]| (u - x as f64).hypot(v - y as f64) <= 3.)
                    && report.stars.iter().any(|s| (s.x - x).hypot(s.y - y) < 0.5)
            })
            .count();
        if count < 6 || count * 4 < self.anchors.len() * 3 {
            return Err(
                tr("The saved stars do not match these lights. Check the original files.").into(),
            );
        }
        Ok(())
    }
}

pub(super) struct SolveRequest {
    pub path: PathBuf,
    pub reference: usize,
    pub ra: f64,
    pub dec: f64,
    pub scale: f64,
}

pub(super) fn solve(
    scan: &Scan,
    request: &SolveRequest,
    recipe: &Recipe,
    stop: &AtomicBool,
) -> Result<SolutionInfo, String> {
    recipe.validate(scan.paths.len())?;
    if request.reference != recipe.stack.reference
        || !(0.0..360.).contains(&request.ra)
        || !(0.01..=200.).contains(&request.scale)
    {
        return Err(tr("Check the reference, field center and pixel scale.").into());
    }
    scan.verify(stop)?;
    let index = request.reference;
    let light = scan.light(index)?;
    let report = &light.report;
    let seed = SolveSeed {
        center: SkyCoord::new(request.ra, request.dec).map_err(|e| e.to_string())?,
        scale: PixelScale::from_arcsec_per_pixel(request.scale).map_err(|e| e.to_string())?,
    };
    let catalog = catalog::load_csv_file(&request.path, &Default::default(), None, stop)
        .map_err(|e| e.to_string())?;
    let solution = catalog::solve_astrometry(report, &catalog, &seed, &Default::default(), stop)
        .map_err(|e| e.to_string())?;
    let geometry = &solution.wcs;
    let [x, y] = geometry.crpix;
    let [ra, dec] = geometry.crval;
    let [[a, b], [c, d]] = geometry.cd;
    let labels = solution
        .matched_labels
        .iter()
        .take(128)
        .map(|star| {
            let [u, v] = star.pixel;
            (
                (u as f32 + 0.5) / report.width as f32,
                (v as f32 + 0.5) / report.height as f32,
                star.label.clone(),
            )
        })
        .collect();
    // Astrometry still succeeds if photometry lacks enough useful colors.
    let gains = if scan.metadata[index].observation.is_mono()
        || !solution
            .matches
            .iter()
            .any(|m| m.bp_rp.is_some() || m.reference_rgb.is_some())
    {
        None
    } else {
        let masters = Calibration::new(recipe);
        let (image, orientation) = masters.load(&scan.paths, index, stop, |_| {})?;
        if orientation != light.orientation
            || (image.width, image.height) != (report.width, report.height)
        {
            return Err(tr("The source changed. Inspect the selection again.").into());
        }
        match catalog::calibrate_color(&image, report, &solution, &Default::default(), stop) {
            Ok(color) => {
                Some(color.rgb_gains).filter(|rgb| rgb.iter().all(|v| (0.01..=100.0).contains(v)))
            }
            Err(
                catalog::CatalogError::InsufficientStars { .. }
                | catalog::CatalogError::ColorCalibrationFailed { .. },
            ) => None,
            Err(e) => return Err(e.to_string()),
        }
    };
    scan.verify(stop)?;
    Ok(SolutionInfo {
        size: [report.width, report.height],
        anchors: solution
            .matches
            .iter()
            .take(24)
            .map(|m| (m.pixel.map(|v| v as f32), [m.sky.ra_deg, m.sky.dec_deg]))
            .collect(),
        reference: index,
        tan: [x, y, ra.rem_euclid(360.), dec, a, b, c, d],
        matches: solution.matched_count,
        rms: solution.rms_px,
        labels,
        gains,
    })
}
