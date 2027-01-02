//! FITS standard TAN (gnomonic) World Coordinate System transforms and sky geometry.
//!
//! Implements Greisen & Calabretta (2002) Paper I and Calabretta & Greisen (2002)
//! Paper II for `CTYPE1 = 'RA---TAN'`, `CTYPE2 = 'DEC--TAN'`, `CUNIT = 'deg'`,
//! `RADESYS = 'ICRS'`, `LONPOLE = 180.0` in RAWr's top-down pixel-center grid
//! (`ROWORDER = 'TOP-DOWN'`).

use super::CatalogError;
use serde::{Deserialize, Serialize};

/// Minimum supported pixel scale in degrees/pixel (~0.0036 arcsec/px).
pub const MIN_SCALE_DEG_PER_PX: f64 = 1.0e-6;
/// Maximum supported pixel scale in degrees/pixel (2.0 deg/px = 7200 arcsec/px).
pub const MAX_SCALE_DEG_PER_PX: f64 = 2.0;
/// Minimum non-singular CD determinant magnitude (deg^2 / px^2).
const MIN_CD_DET: f64 = 1.0e-24;
/// Minimum tangent-plane hemisphere cosine to avoid horizon blowup (~89.94 deg).
const MIN_HEMISPHERE_COS: f64 = 1.0e-3;

/// Celestial ICRS coordinate in degrees.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SkyCoord {
    /// Right Ascension in degrees, normalized to `[0.0, 360.0)`.
    pub ra_deg: f64,
    /// Declination in degrees, in `[-90.0, 90.0]`.
    pub dec_deg: f64,
}

impl SkyCoord {
    /// Creates a validated sky coordinate, wrapping finite RA into `[0.0, 360.0)`.
    pub fn new(ra_deg: f64, dec_deg: f64) -> Result<Self, CatalogError> {
        if !ra_deg.is_finite() {
            return Err(CatalogError::InvalidInput {
                field: "ra_deg",
                reason: "right ascension must be finite".to_owned(),
            });
        }
        if !dec_deg.is_finite() || !(-90.0..=90.0).contains(&dec_deg) {
            return Err(CatalogError::InvalidInput {
                field: "dec_deg",
                reason: format!("declination {dec_deg} must be finite and in [-90, 90] degrees"),
            });
        }
        Ok(Self {
            ra_deg: normalize_ra_deg(ra_deg),
            dec_deg,
        })
    }

    pub(crate) fn validate(self, field: &'static str) -> Result<(), CatalogError> {
        if !self.ra_deg.is_finite() || !(0.0..=360.0).contains(&self.ra_deg) {
            return Err(CatalogError::InvalidInput {
                field,
                reason: format!("RA {} must be finite and in [0, 360] degrees", self.ra_deg),
            });
        }
        if !self.dec_deg.is_finite() || !(-90.0..=90.0).contains(&self.dec_deg) {
            return Err(CatalogError::InvalidInput {
                field,
                reason: format!(
                    "Dec {} must be finite and in [-90, 90] degrees",
                    self.dec_deg
                ),
            });
        }
        Ok(())
    }

    /// Converts `(ra_deg, dec_deg)` to an ICRS Cartesian unit vector.
    #[inline]
    pub fn unit_vector(self) -> [f64; 3] {
        let (sin_ra, cos_ra) = self.ra_deg.to_radians().sin_cos();
        let (sin_dec, cos_dec) = self.dec_deg.to_radians().sin_cos();
        [cos_dec * cos_ra, cos_dec * sin_ra, sin_dec]
    }

    /// Converts an arbitrary non-zero 3D vector to a normalized [`SkyCoord`].
    #[inline]
    pub fn from_unit_vector(v: [f64; 3]) -> Option<Self> {
        if !v.iter().all(|c| c.is_finite()) {
            return None;
        }
        let xy = v[0].hypot(v[1]);
        let norm = xy.hypot(v[2]);
        if norm <= 1.0e-15 {
            return None;
        }
        let ra_deg = normalize_ra_deg(v[1].atan2(v[0]).to_degrees());
        let dec_deg = v[2].atan2(xy).to_degrees().clamp(-90.0, 90.0);
        Some(Self { ra_deg, dec_deg })
    }

    /// Exact spherical angular separation in degrees using `atan2(|u x v|, u . v)`.
    ///
    /// Numerically accurate from sub-milliarcseconds to 180 degrees, across the
    /// `0 / 360` RA seam, and at both celestial poles.
    #[inline]
    pub fn angular_separation_deg(self, other: Self) -> f64 {
        let a = self.unit_vector();
        let b = other.unit_vector();
        let dot = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]).clamp(-1.0, 1.0);
        let cx = a[1] * b[2] - a[2] * b[1];
        let cy = a[2] * b[0] - a[0] * b[2];
        let cz = a[0] * b[1] - a[1] * b[0];
        let cross = (cx * cx + cy * cy + cz * cz).sqrt();
        cross.atan2(dot).to_degrees()
    }
}

/// Normalizes an angle in degrees into `[0.0, 360.0)`.
#[inline]
pub(crate) fn normalize_ra_deg(ra_deg: f64) -> f64 {
    let wrapped = ra_deg.rem_euclid(360.0);
    if wrapped >= 360.0 || wrapped == 0.0 {
        0.0
    } else {
        wrapped
    }
}

/// Image pixel scale with explicit units (`arcsec/pixel` or `deg/pixel`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PixelScale {
    deg_per_px: f64,
}

impl PixelScale {
    /// Constructs a pixel scale from arcseconds per pixel.
    pub fn from_arcsec_per_pixel(arcsec_per_px: f64) -> Result<Self, CatalogError> {
        if !arcsec_per_px.is_finite() {
            return Err(CatalogError::InvalidInput {
                field: "scale",
                reason: "arcsec/pixel scale must be finite".to_owned(),
            });
        }
        Self::from_deg_per_pixel(arcsec_per_px / 3600.0)
    }

    /// Constructs a pixel scale from degrees per pixel.
    pub fn from_deg_per_pixel(deg_per_px: f64) -> Result<Self, CatalogError> {
        if !deg_per_px.is_finite()
            || !(MIN_SCALE_DEG_PER_PX..=MAX_SCALE_DEG_PER_PX).contains(&deg_per_px)
        {
            return Err(CatalogError::InvalidInput {
                field: "scale",
                reason: format!(
                    "scale {deg_per_px} deg/px must be finite and in [{MIN_SCALE_DEG_PER_PX}, {MAX_SCALE_DEG_PER_PX}]"
                ),
            });
        }
        Ok(Self { deg_per_px })
    }

    /// Returns the scale in degrees per pixel.
    #[inline]
    pub fn deg_per_pixel(self) -> f64 {
        self.deg_per_px
    }

    /// Returns the scale in arcseconds per pixel.
    #[inline]
    pub fn arcsec_per_pixel(self) -> f64 {
        self.deg_per_px * 3600.0
    }
}

/// Orthonormal local tangent basis `(e_east, e_north, r0)` at a fiducial sky point.
///
/// Matches FITS WCS TAN (Calabretta & Greisen 2002 Paper II, `LONPOLE = 180.0`):
/// `+xi` points East (increasing RA) and `+eta` points North (increasing Dec),
/// both measured in degrees (`(180 / pi) * tan(theta)`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct TangentFrame {
    pub r0: [f64; 3],
    pub e_east: [f64; 3],
    pub e_north: [f64; 3],
}

impl TangentFrame {
    pub fn new(center: SkyCoord) -> Self {
        let (sin_ra, cos_ra) = center.ra_deg.to_radians().sin_cos();
        let (sin_dec, cos_dec) = center.dec_deg.to_radians().sin_cos();
        Self {
            r0: [cos_dec * cos_ra, cos_dec * sin_ra, sin_dec],
            e_east: [-sin_ra, cos_ra, 0.0],
            e_north: [-sin_dec * cos_ra, -sin_dec * sin_ra, cos_dec],
        }
    }

    /// Gnomonic projection `(ra, dec) -> [xi_deg, eta_deg]`.
    /// Returns `None` for points on or behind the tangent hemisphere.
    #[inline]
    pub fn project(&self, coord: SkyCoord) -> Option<[f64; 2]> {
        let v = coord.unit_vector();
        let denom = dot3(v, self.r0);
        if denom <= MIN_HEMISPHERE_COS {
            return None;
        }
        let xi_deg = (dot3(v, self.e_east) / denom).to_degrees();
        let eta_deg = (dot3(v, self.e_north) / denom).to_degrees();
        Some([xi_deg, eta_deg])
    }

    /// Inverse gnomonic projection `[xi_deg, eta_deg] -> (ra, dec)`.
    #[inline]
    pub fn deproject(&self, xi_deg: f64, eta_deg: f64) -> Option<SkyCoord> {
        if !xi_deg.is_finite() || !eta_deg.is_finite() {
            return None;
        }
        let xi = xi_deg.to_radians();
        let eta = eta_deg.to_radians();
        let r = [
            self.r0[0] + xi * self.e_east[0] + eta * self.e_north[0],
            self.r0[1] + xi * self.e_east[1] + eta * self.e_north[1],
            self.r0[2] + xi * self.e_east[2] + eta * self.e_north[2],
        ];
        SkyCoord::from_unit_vector(r)
    }

    /// Exact 2x2 local tangent-plane Jacobian `d(xi_new, eta_new) / d(xi_old, eta_old)`
    /// evaluated at `(c0_deg, d0_deg)` when moving the tangent point from `self` to `next`.
    pub fn transport_jacobian(&self, next: &Self, c0_deg: f64, d0_deg: f64) -> [[f64; 2]; 2] {
        let c0 = c0_deg.to_radians();
        let d0 = d0_deg.to_radians();
        let inv_norm = (1.0 + c0 * c0 + d0 * d0).sqrt().recip();
        [
            [
                dot3(next.e_east, self.e_east) * inv_norm,
                dot3(next.e_east, self.e_north) * inv_norm,
            ],
            [
                dot3(next.e_north, self.e_east) * inv_norm,
                dot3(next.e_north, self.e_north) * inv_norm,
            ],
        ]
    }
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// FITS standard gnomonic (`RA---TAN` / `DEC--TAN`) World Coordinate System
/// in RAWr's top-down pixel convention (`ROWORDER = 'TOP-DOWN'`).
///
/// For any 0-based top-down sensor pixel center `(x, y)`:
/// - FITS 1-based pixel coordinates are `p1 = x + 1.0`, `p2 = y + 1.0`.
/// - Intermediate world coordinates in degrees are:
///   `xi = cd[0][0] * (p1 - crpix[0]) + cd[0][1] * (p2 - crpix[1])`
///   `eta = cd[1][0] * (p1 - crpix[0]) + cd[1][1] * (p2 - crpix[1])`
/// - Unmirrored sky images in top-down convention have `cd_determinant() > 0.0`
///   (e.g., North-up, East-left yields `cd = [[-s, 0], [0, -s]]`).
/// - Mirrored optical trains (odd number of reflections) have `cd_determinant() < 0.0`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TanWcs {
    pub width: u32,
    pub height: u32,
    /// FITS 1-based reference pixel `[CRPIX1, CRPIX2]` in top-down pixel coordinates.
    pub crpix: [f64; 2],
    /// FITS reference celestial coordinates `[CRVAL1, CRVAL2]` = `[RA, Dec]` in degrees.
    pub crval: [f64; 2],
    /// FITS transformation matrix `[[CD1_1, CD1_2], [CD2_1, CD2_2]]` in degrees per pixel.
    pub cd: [[f64; 2]; 2],
}

impl TanWcs {
    /// Constructs and validates a [`TanWcs`], normalizing `crval[0]` into `[0.0, 360.0)`.
    pub fn new(
        width: u32,
        height: u32,
        crpix: [f64; 2],
        crval: [f64; 2],
        cd: [[f64; 2]; 2],
    ) -> Result<Self, CatalogError> {
        if width == 0 || height == 0 {
            return Err(CatalogError::InvalidInput {
                field: "dimensions",
                reason: format!("image dimensions {width}x{height} must be non-zero"),
            });
        }
        if !crpix.iter().all(|v| v.is_finite()) {
            return Err(CatalogError::InvalidInput {
                field: "crpix",
                reason: "CRPIX coordinates must be finite".to_owned(),
            });
        }
        let sky = SkyCoord::new(crval[0], crval[1])?;
        if !cd.iter().flatten().all(|v| v.is_finite()) {
            return Err(CatalogError::InvalidInput {
                field: "cd",
                reason: "CD matrix entries must be finite".to_owned(),
            });
        }
        let det = cd[0][0] * cd[1][1] - cd[0][1] * cd[1][0];
        if !det.is_finite() || det.abs() <= MIN_CD_DET {
            return Err(CatalogError::DegenerateSolution {
                reason: "CD matrix is singular or near-singular".to_owned(),
            });
        }
        Ok(Self {
            width,
            height,
            crpix,
            crval: [sky.ra_deg, sky.dec_deg],
            cd,
        })
    }

    /// Maps a 0-based top-down sensor pixel center `(x, y)` to ICRS `(ra_deg, dec_deg)`.
    pub fn pixel_to_sky(&self, x: f64, y: f64) -> Option<SkyCoord> {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        self.fits_pixel_to_sky(x + 1.0, y + 1.0)
    }

    /// Maps a 1-based FITS top-down pixel center `(p1, p2)` to ICRS `(ra_deg, dec_deg)`.
    pub fn fits_pixel_to_sky(&self, p1: f64, p2: f64) -> Option<SkyCoord> {
        if !p1.is_finite() || !p2.is_finite() {
            return None;
        }
        let center = SkyCoord::new(self.crval[0], self.crval[1]).ok()?;
        let dx = p1 - self.crpix[0];
        let dy = p2 - self.crpix[1];
        let xi_deg = self.cd[0][0] * dx + self.cd[0][1] * dy;
        let eta_deg = self.cd[1][0] * dx + self.cd[1][1] * dy;
        TangentFrame::new(center).deproject(xi_deg, eta_deg)
    }

    /// Maps ICRS `(ra_deg, dec_deg)` to a 0-based top-down sensor pixel center `[x, y]`.
    /// Returns `None` if the sky position is behind the tangent hemisphere or `cd` is singular.
    pub fn sky_to_pixel(&self, ra_deg: f64, dec_deg: f64) -> Option<[f64; 2]> {
        let [p1, p2] = self.sky_to_fits_pixel(ra_deg, dec_deg)?;
        Some([p1 - 1.0, p2 - 1.0])
    }

    /// Maps ICRS `(ra_deg, dec_deg)` to a 1-based FITS top-down pixel center `[p1, p2]`.
    pub fn sky_to_fits_pixel(&self, ra_deg: f64, dec_deg: f64) -> Option<[f64; 2]> {
        let target = SkyCoord::new(ra_deg, dec_deg).ok()?;
        let center = SkyCoord::new(self.crval[0], self.crval[1]).ok()?;
        let [xi_deg, eta_deg] = TangentFrame::new(center).project(target)?;
        let det = self.cd_determinant();
        if !det.is_finite() || det.abs() <= MIN_CD_DET {
            return None;
        }
        let dx = (self.cd[1][1] * xi_deg - self.cd[0][1] * eta_deg) / det;
        let dy = (-self.cd[1][0] * xi_deg + self.cd[0][0] * eta_deg) / det;
        let p1 = self.crpix[0] + dx;
        let p2 = self.crpix[1] + dy;
        if p1.is_finite() && p2.is_finite() {
            Some([p1, p2])
        } else {
            None
        }
    }

    /// Determinant `CD1_1 * CD2_2 - CD1_2 * CD2_1` in `deg^2 / pixel^2`.
    #[inline]
    pub fn cd_determinant(&self) -> f64 {
        self.cd[0][0] * self.cd[1][1] - self.cd[0][1] * self.cd[1][0]
    }

    /// Geometric mean pixel scale `sqrt(|det(CD)|)` in degrees per pixel.
    #[inline]
    pub fn pixel_scale_deg(&self) -> f64 {
        self.cd_determinant().abs().sqrt()
    }

    /// Geometric mean pixel scale in arcseconds per pixel.
    #[inline]
    pub fn pixel_scale_arcsec(&self) -> f64 {
        self.pixel_scale_deg() * 3600.0
    }

    /// Individual X and Y axis pixel scales in degrees per pixel.
    #[inline]
    pub fn axis_scales_deg(&self) -> [f64; 2] {
        [
            self.cd[0][0].hypot(self.cd[1][0]),
            self.cd[0][1].hypot(self.cd[1][1]),
        ]
    }

    /// Ratio `max(scale_x, scale_y) / min(scale_x, scale_y)` (`1.0` for square pixels).
    pub fn aspect_ratio(&self) -> f64 {
        let [sx, sy] = self.axis_scales_deg();
        let lo = sx.min(sy);
        if lo <= 1.0e-15 {
            f64::INFINITY
        } else {
            sx.max(sy) / lo
        }
    }

    /// Deviation from axis orthogonality on the sky in degrees (`0.0` for orthogonal axes).
    pub fn skew_deg(&self) -> f64 {
        let [sx, sy] = self.axis_scales_deg();
        if sx <= 1.0e-15 || sy <= 1.0e-15 {
            return 90.0;
        }
        let cos_angle = ((self.cd[0][0] * self.cd[0][1] + self.cd[1][0] * self.cd[1][1])
            / (sx * sy))
            .clamp(-1.0, 1.0);
        (cos_angle.acos().to_degrees() - 90.0).abs()
    }

    /// Returns `true` when the top-down image has reflected (mirrored) sky parity.
    ///
    /// In top-down pixel coordinates (`ROWORDER = 'TOP-DOWN'`), a normal unmirrored
    /// sky view (any rotation of North-up, East-left) has `det(CD) > 0`, whereas an
    /// odd-mirror reflection (e.g., star diagonal) has `det(CD) < 0`.
    #[inline]
    pub fn is_mirrored(&self) -> bool {
        self.cd_determinant() < 0.0
    }

    /// Position angle in degrees East of North of the image-up direction (`dy = -1`),
    /// normalized to `[0.0, 360.0)`. `0.0` means North is up.
    pub fn position_angle_deg(&self) -> f64 {
        let up_east = -self.cd[0][1];
        let up_north = -self.cd[1][1];
        normalize_ra_deg(up_east.atan2(up_north).to_degrees())
    }

    /// Approximate `[width_deg, height_deg]` field of view in degrees.
    pub fn fov_deg(&self) -> [f64; 2] {
        let [sx, sy] = self.axis_scales_deg();
        [f64::from(self.width) * sx, f64::from(self.height) * sy]
    }

    /// Sky coordinate at the geometric center of the image.
    pub fn center_sky(&self) -> Option<SkyCoord> {
        let cx = (f64::from(self.width) - 1.0) * 0.5;
        let cy = (f64::from(self.height) - 1.0) * 0.5;
        self.pixel_to_sky(cx, cy)
    }

    /// Converts this top-down TAN WCS (`ROWORDER = 'TOP-DOWN'`) into classic
    /// bottom-up FITS convention (`ROWORDER = 'BOTTOM-UP'`) by reflecting axis 2.
    pub fn to_bottom_up(&self) -> Self {
        Self {
            width: self.width,
            height: self.height,
            crpix: [self.crpix[0], f64::from(self.height) + 1.0 - self.crpix[1]],
            crval: self.crval,
            cd: [
                [self.cd[0][0], -self.cd[0][1]],
                [self.cd[1][0], -self.cd[1][1]],
            ],
        }
    }
}
