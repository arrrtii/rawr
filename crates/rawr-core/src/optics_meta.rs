//! Embedded in-RAW manufacturer optical correction metadata descriptors.
//!
//! Extracted by `rawr-decode` (from DNG `OpcodeList2/3` and vendor MakerNotes /
//! SubIFDs for Sony ARW, Fujifilm RAF, Panasonic RW2, and Olympus/OM ORF) and
//! evaluated into unified GPU warp/vignetting fields by `rawr-optics`.

use serde::{Deserialize, Serialize};

/// Per-plane radial + tangential warp parameters from DNG `WarpRectilinear` / `WarpRectilinear2`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DngWarpRectilinearPlane {
    /// Radial distortion coefficients `kr0..kr5` (even powers for `WarpRectilinear` Opcode 1):
    /// `r_d = r * (kr0 + kr1*r^2 + kr2*r^4 + kr3*r^6 + kr4*r^8 + kr5*r^10)`.
    pub kr: [f64; 6],
    /// Optional full 15-term polynomial (`r^0..r^14`) from DNG 1.6 `WarpRectilinear2` (Opcode 14).
    #[serde(default)]
    pub kr_all: Option<[f64; 15]>,
    /// Tangential distortion coefficients `[kt0, kt1]`.
    pub kt: [f64; 2],
}

/// DNG `OpcodeList3` Opcode 1 (`WarpRectilinear`) or Opcode 14 (`WarpRectilinear2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DngWarpRectilinear {
    /// 1 plane (shared across RGB) or 3 planes (`[R, G, B]`, encoding both distortion and TCA).
    pub planes: Vec<DngWarpRectilinearPlane>,
    /// Normalized optical center `[cx, cy]` in `[0, 1]` (default `[0.5, 0.5]`).
    pub center: [f64; 2],
    /// When `true` (`WarpRectilinear2` reciprocal mode), divides by the radial polynomial instead of multiplying.
    #[serde(default)]
    pub reciprocal: bool,
}

/// DNG `OpcodeList3` Opcode 2 (`WarpFisheye`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DngWarpFisheye {
    /// Per-plane radial polynomial `[k0, k1, k2, k3]`.
    pub planes: Vec<[f64; 4]>,
    /// Normalized optical center `[cx, cy]` in `[0, 1]`.
    pub center: [f64; 2],
}

/// DNG `OpcodeList3` Opcode 3 (`FixVignetteRadial`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DngFixVignetteRadial {
    /// Radial gain polynomial `[k0, k1, k2, k3, k4]`:
    /// `gain = 1 + k0*r^2 + k1*r^4 + k2*r^6 + k3*r^8 + k4*r^10`.
    pub k: [f64; 5],
    /// Normalized optical center `[cx, cy]` in `[0, 1]`.
    pub center: [f64; 2],
}

/// DNG `OpcodeList2` Opcode 9 (`GainMap`) condensed to a luminance/averaged 2D shading grid.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DngGainMap {
    pub cols: u32,
    pub rows: u32,
    /// Normalized active region `[top, left, bottom, right]` in `[0, 1]`.
    pub region: [f32; 4],
    /// Row-major `cols * rows` linear shading gain multipliers (`1.0` = neutral).
    pub gains: Vec<f32>,
}

/// Sony `.ARW` embedded lens correction 16-knot radial LUTs (`0x7031–0x7037`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SonyEmbeddedOptics {
    /// 16 radial distortion knots (Sony `0x7037` `DistortionCorrParams`, raw signed values).
    pub distortion_knots: Option<Vec<f32>>,
    /// 16 radial vignetting knots (Sony `0x7032` `VignettingCorrParams`, raw signed values).
    pub vignette_knots: Option<Vec<f32>>,
    /// 16 red-channel CA knots (Sony `0x7035` `ChromaticAberrationCorrParams` low half).
    pub ca_red_knots: Option<Vec<f32>>,
    /// 16 blue-channel CA knots (Sony `0x7035` `ChromaticAberrationCorrParams` high half).
    pub ca_blue_knots: Option<Vec<f32>>,
}

/// Fujifilm `.RAF` `FujiIFD` embedded radial spline knots (`0xf00b`, `0xf00f`, `0xf010`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FujiEmbeddedOptics {
    /// Pairs `[r_norm, distortion_percent]` where `r_norm` is in `[0, 1]` half-diagonal.
    pub distortion_knots: Option<Vec<[f32; 2]>>,
    /// Triples `[r_norm, ca_red_shift, ca_blue_shift]`.
    pub ca_knots: Option<Vec<[f32; 3]>>,
    /// Pairs `[r_norm, vignette_percent]` (`100.0` = no darkening, `<100` = darkened corner).
    pub vignette_knots: Option<Vec<[f32; 2]>>,
}

/// Panasonic `.RW2` embedded distortion correction (`0x0119` / `DistortionInfo`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PanasonicEmbeddedOptics {
    pub scale: f32,
    pub a: f32,
    pub b: f32,
    pub c: f32,
}

/// Olympus / OM System `.ORF` embedded distortion & CA parameters (`ImageProcessing` IFD).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OlympusEmbeddedOptics {
    /// Radial distortion coefficients `[a, b, c]`.
    pub distortion: Option<[f32; 3]>,
    /// Red lateral CA radial coefficients `[c0, c1]`.
    pub ca_red: Option<[f32; 2]>,
    /// Blue lateral CA radial coefficients `[c0, c1]`.
    pub ca_blue: Option<[f32; 2]>,
}

/// Unified container for embedded manufacturer lens correction metadata parsed from a RAW file.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EmbeddedOpticsData {
    /// Human-readable description of the embedded metadata source (e.g., `"DNG OpcodeList3"`).
    pub label: String,
    pub dng_warp_rectilinear: Option<DngWarpRectilinear>,
    pub dng_warp_fisheye: Option<DngWarpFisheye>,
    pub dng_vignette_radial: Option<DngFixVignetteRadial>,
    pub dng_gain_map: Option<DngGainMap>,
    pub sony: Option<SonyEmbeddedOptics>,
    pub fuji: Option<FujiEmbeddedOptics>,
    pub panasonic: Option<PanasonicEmbeddedOptics>,
    pub olympus: Option<OlympusEmbeddedOptics>,
}

impl EmbeddedOpticsData {
    pub fn has_distortion(&self) -> bool {
        self.dng_warp_rectilinear.is_some()
            || self.dng_warp_fisheye.is_some()
            || self
                .sony
                .as_ref()
                .is_some_and(|s| s.distortion_knots.as_ref().is_some_and(|k| !k.is_empty()))
            || self
                .fuji
                .as_ref()
                .is_some_and(|f| f.distortion_knots.as_ref().is_some_and(|k| !k.is_empty()))
            || self.panasonic.is_some()
            || self
                .olympus
                .as_ref()
                .is_some_and(|o| o.distortion.is_some())
    }

    pub fn has_tca(&self) -> bool {
        self.dng_warp_rectilinear
            .as_ref()
            .is_some_and(|w| w.planes.len() >= 3)
            || self
                .dng_warp_fisheye
                .as_ref()
                .is_some_and(|w| w.planes.len() >= 3)
            || self.sony.as_ref().is_some_and(|s| {
                s.ca_red_knots.as_ref().is_some_and(|k| !k.is_empty())
                    || s.ca_blue_knots.as_ref().is_some_and(|k| !k.is_empty())
            })
            || self
                .fuji
                .as_ref()
                .is_some_and(|f| f.ca_knots.as_ref().is_some_and(|k| !k.is_empty()))
            || self
                .olympus
                .as_ref()
                .is_some_and(|o| o.ca_red.is_some() || o.ca_blue.is_some())
    }

    pub fn has_vignette(&self) -> bool {
        self.dng_vignette_radial.is_some()
            || self.dng_gain_map.is_some()
            || self
                .sony
                .as_ref()
                .is_some_and(|s| s.vignette_knots.as_ref().is_some_and(|k| !k.is_empty()))
            || self
                .fuji
                .as_ref()
                .is_some_and(|f| f.vignette_knots.as_ref().is_some_and(|k| !k.is_empty()))
    }

    pub fn is_empty(&self) -> bool {
        !self.has_distortion() && !self.has_tca() && !self.has_vignette()
    }
}
