//! Pure-Rust Adobe Lens Correction Profile (`.lcp`) XML parser & evaluator.
//!
//! Parses standard XMP/RDF `.lcp` files (`stCamera:CameraProfiles`) supplied by users
//! (for lenses not yet present in Lensfun, such as brand-new Canon RF or Nikon Z optics),
//! interpolates across focal length, aperture, and focus distance, scales cleanly for
//! cross-sensor crop factors, and bakes directly into the unified 2D GPU [`OpticsField`].
//!
//! Note: `rawr` does NOT redistribute Adobe's proprietary `.lcp` files — this module only
//! loads user-provided `.lcp` profiles from disk.

use crate::field::{OpticsField, compute_auto_scale};
use quick_xml::Reader;
use quick_xml::events::Event;
use rawr_core::OpticsSettings;
use std::path::{Path, PathBuf};

/// Parsed Adobe Camera Model distortion & chromatic sub-model.
#[derive(Debug, Clone, Default)]
pub struct LcpPerspectiveModel {
    pub focal_length_x: f64,
    pub focal_length_y: f64,
    pub image_x_center: f64,
    pub image_y_center: f64,
    pub k1: f64,
    pub k2: f64,
    pub k3: f64,
    pub k4: f64, // TangentialDistortParam1
    pub k5: f64, // TangentialDistortParam2
    pub scale_factor: f64,
}

impl LcpPerspectiveModel {
    fn neutral() -> Self {
        Self {
            focal_length_x: 1.0,
            focal_length_y: 1.0,
            image_x_center: 0.5,
            image_y_center: 0.5,
            k1: 0.0,
            k2: 0.0,
            k3: 0.0,
            k4: 0.0,
            k5: 0.0,
            scale_factor: 1.0,
        }
    }

    fn lerp(&self, other: &Self, t: f64) -> Self {
        let mix = |a: f64, b: f64| a + (b - a) * t;
        Self {
            focal_length_x: mix(self.focal_length_x, other.focal_length_x),
            focal_length_y: mix(self.focal_length_y, other.focal_length_y),
            image_x_center: mix(self.image_x_center, other.image_x_center),
            image_y_center: mix(self.image_y_center, other.image_y_center),
            k1: mix(self.k1, other.k1),
            k2: mix(self.k2, other.k2),
            k3: mix(self.k3, other.k3),
            k4: mix(self.k4, other.k4),
            k5: mix(self.k5, other.k5),
            scale_factor: mix(self.scale_factor, other.scale_factor),
        }
    }
}

/// Parsed Adobe VignetteModel (`1 + k1*r^2 + k2*r^4 + k3*r^6`).
#[derive(Debug, Clone, Default)]
pub struct LcpVignetteModel {
    pub focal_length_x: f64,
    pub focal_length_y: f64,
    pub image_x_center: f64,
    pub image_y_center: f64,
    pub k1: f64,
    pub k2: f64,
    pub k3: f64,
}

impl LcpVignetteModel {
    fn neutral() -> Self {
        Self {
            focal_length_x: 1.0,
            focal_length_y: 1.0,
            image_x_center: 0.5,
            image_y_center: 0.5,
            k1: 0.0,
            k2: 0.0,
            k3: 0.0,
        }
    }
}

/// Single focal/aperture/distance measurement inside an `.lcp` file.
#[derive(Debug, Clone)]
pub struct LcpEntry {
    pub make: String,
    pub model: String,
    pub lens: String,
    pub lens_pretty_name: String,
    pub camera_raw_profile: bool,
    pub is_fisheye: bool,
    pub focal_length: f32,
    pub aperture: f32,
    pub focus_distance: f32,
    pub sensor_format_factor: f32,
    pub perspective: Option<LcpPerspectiveModel>,
    pub ca_red_green: Option<LcpPerspectiveModel>,
    pub ca_blue_green: Option<LcpPerspectiveModel>,
    pub vignette: Option<LcpVignetteModel>,
}

impl Default for LcpEntry {
    fn default() -> Self {
        Self {
            make: String::new(),
            model: String::new(),
            lens: String::new(),
            lens_pretty_name: String::new(),
            camera_raw_profile: true,
            is_fisheye: false,
            focal_length: 50.0,
            aperture: 4.0,
            focus_distance: 10.0,
            sensor_format_factor: 1.0,
            perspective: None,
            ca_red_green: None,
            ca_blue_green: None,
            vignette: None,
        }
    }
}

/// A parsed Adobe `.lcp` file containing one or more calibration entries.
#[derive(Debug, Clone)]
pub struct LcpProfile {
    pub source_path: Option<PathBuf>,
    pub make: String,
    pub model: String,
    pub lens_name: String,
    pub entries: Vec<LcpEntry>,
}

impl LcpProfile {
    /// Loads and parses an `.lcp` file from disk.
    pub fn load_file(path: &Path) -> Result<Self, String> {
        let xml = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read LCP file {}: {e}", path.display()))?;
        let mut prof = Self::parse_xml(&xml)?;
        prof.source_path = Some(path.to_path_buf());
        if prof.lens_name.is_empty()
            && let Some(stem) = path.file_stem()
        {
            prof.lens_name = stem.to_string_lossy().into_owned();
        }
        Ok(prof)
    }

    /// Parses an Adobe `.lcp` XMP/RDF XML string.
    pub fn parse_xml(xml: &str) -> Result<Self, String> {
        let mut reader = Reader::from_str(xml);
        reader.config_mut().trim_text(true);

        let mut buf = Vec::new();
        let mut entries: Vec<LcpEntry> = Vec::new();
        let mut in_profiles_seq = false;
        let mut current: Option<LcpEntry> = None;
        let mut active_submodel: Option<SubModelKind> = None;
        let mut tag_stack: Vec<String> = Vec::new();

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum SubModelKind {
            Perspective,
            Fisheye,
            CaRedGreen,
            CaBlueGreen,
            Vignette,
        }

        let apply_attr = |key: &str, val: &str, entry: &mut LcpEntry, sub: Option<SubModelKind>| {
            let local = strip_ns(key);
            let parse_f64 = || val.trim().parse::<f64>().ok();
            let parse_f32 = || val.trim().parse::<f32>().ok();

            match sub {
                Some(SubModelKind::Perspective | SubModelKind::Fisheye) => {
                    let m = entry
                        .perspective
                        .get_or_insert_with(LcpPerspectiveModel::neutral);
                    apply_perspective_field(local, val, m);
                }
                Some(SubModelKind::CaRedGreen) => {
                    let m = entry
                        .ca_red_green
                        .get_or_insert_with(LcpPerspectiveModel::neutral);
                    apply_perspective_field(local, val, m);
                }
                Some(SubModelKind::CaBlueGreen) => {
                    let m = entry
                        .ca_blue_green
                        .get_or_insert_with(LcpPerspectiveModel::neutral);
                    apply_perspective_field(local, val, m);
                }
                Some(SubModelKind::Vignette) => {
                    let m = entry.vignette.get_or_insert_with(LcpVignetteModel::neutral);
                    if let Some(v) = parse_f64() {
                        match local {
                            "FocalLengthX" => m.focal_length_x = v,
                            "FocalLengthY" => m.focal_length_y = v,
                            "ImageXCenter" => m.image_x_center = v,
                            "ImageYCenter" => m.image_y_center = v,
                            "VignetteModelParam1" => m.k1 = v,
                            "VignetteModelParam2" => m.k2 = v,
                            "VignetteModelParam3" => m.k3 = v,
                            _ => {}
                        }
                    }
                }
                None => match local {
                    "Make" => entry.make = val.trim().to_owned(),
                    "Model" => entry.model = val.trim().to_owned(),
                    "Lens" => entry.lens = val.trim().to_owned(),
                    "LensPrettyName" => entry.lens_pretty_name = val.trim().to_owned(),
                    "CameraRawProfile" => {
                        entry.camera_raw_profile = val.trim().eq_ignore_ascii_case("true");
                    }
                    "FocalLength" => {
                        if let Some(v) = parse_f32() {
                            entry.focal_length = v;
                        }
                    }
                    "ApertureValue" => {
                        // Adobe stores APEX Av = 2 * log2(f_number)
                        if let Some(av) = parse_f32() {
                            entry.aperture = 2.0_f32.powf(av * 0.5);
                        }
                    }
                    "FNumber" => {
                        if let Some(f) = parse_f32() {
                            entry.aperture = f;
                        }
                    }
                    "FocusDistance" => {
                        if let Some(d) = parse_f32()
                            && d.is_finite()
                            && d > 0.0
                        {
                            entry.focus_distance = d;
                        }
                    }
                    "SensorFormatFactor" => {
                        if let Some(cf) = parse_f32()
                            && cf > 0.1
                        {
                            entry.sensor_format_factor = cf;
                        }
                    }
                    _ => {}
                },
            }
        };

        loop {
            match reader.read_event_into(&mut buf) {
                Ok(Event::Start(ref e)) => {
                    let full_name = String::from_utf8_lossy(e.name().as_ref()).to_string();
                    let local = strip_ns(&full_name).to_owned();

                    if local == "CameraProfiles" {
                        in_profiles_seq = true;
                    } else if in_profiles_seq && local == "li" && current.is_none() {
                        current = Some(LcpEntry::default());
                    } else if let Some(entry) = current.as_mut() {
                        match local.as_str() {
                            "PerspectiveModel" => {
                                active_submodel = Some(SubModelKind::Perspective);
                                entry
                                    .perspective
                                    .get_or_insert_with(LcpPerspectiveModel::neutral);
                            }
                            "FisheyeModel" => {
                                entry.is_fisheye = true;
                                active_submodel = Some(SubModelKind::Fisheye);
                                entry
                                    .perspective
                                    .get_or_insert_with(LcpPerspectiveModel::neutral);
                            }
                            "ChromaticRedGreenModel" => {
                                active_submodel = Some(SubModelKind::CaRedGreen);
                                entry
                                    .ca_red_green
                                    .get_or_insert_with(LcpPerspectiveModel::neutral);
                            }
                            "ChromaticBlueGreenModel" => {
                                active_submodel = Some(SubModelKind::CaBlueGreen);
                                entry
                                    .ca_blue_green
                                    .get_or_insert_with(LcpPerspectiveModel::neutral);
                            }
                            "VignetteModel" => {
                                active_submodel = Some(SubModelKind::Vignette);
                                entry.vignette.get_or_insert_with(LcpVignetteModel::neutral);
                            }
                            _ => {}
                        }
                    }

                    if let Some(entry) = current.as_mut() {
                        for attr in e.attributes().flatten() {
                            let k = String::from_utf8_lossy(attr.key.as_ref()).to_string();
                            if let Ok(v) = attr.unescape_value() {
                                apply_attr(&k, v.as_ref(), entry, active_submodel);
                            }
                        }
                    }

                    tag_stack.push(local);
                }
                Ok(Event::Empty(ref e)) => {
                    let full_name = String::from_utf8_lossy(e.name().as_ref()).to_string();
                    let local = strip_ns(&full_name).to_owned();

                    let temp_sub = match local.as_str() {
                        "PerspectiveModel" => Some(SubModelKind::Perspective),
                        "FisheyeModel" => Some(SubModelKind::Fisheye),
                        "ChromaticRedGreenModel" => Some(SubModelKind::CaRedGreen),
                        "ChromaticBlueGreenModel" => Some(SubModelKind::CaBlueGreen),
                        "VignetteModel" => Some(SubModelKind::Vignette),
                        _ => active_submodel,
                    };

                    if in_profiles_seq && local == "li" && current.is_none() {
                        let mut entry = LcpEntry::default();
                        for attr in e.attributes().flatten() {
                            let k = String::from_utf8_lossy(attr.key.as_ref()).to_string();
                            if let Ok(v) = attr.unescape_value() {
                                apply_attr(&k, v.as_ref(), &mut entry, None);
                            }
                        }
                        if has_usable_model(&entry) {
                            entries.push(entry);
                        }
                    } else if let Some(entry) = current.as_mut() {
                        if temp_sub == Some(SubModelKind::Fisheye) {
                            entry.is_fisheye = true;
                        }
                        for attr in e.attributes().flatten() {
                            let k = String::from_utf8_lossy(attr.key.as_ref()).to_string();
                            if let Ok(v) = attr.unescape_value() {
                                apply_attr(&k, v.as_ref(), entry, temp_sub);
                            }
                        }
                    }
                }
                Ok(Event::Text(e)) => {
                    if let (Some(entry), Some(tag), Ok(txt)) =
                        (current.as_mut(), tag_stack.last(), e.unescape())
                    {
                        let s = txt.trim();
                        if !s.is_empty() {
                            apply_attr(tag, s, entry, active_submodel);
                        }
                    }
                }
                Ok(Event::End(ref e)) => {
                    let full_name = String::from_utf8_lossy(e.name().as_ref()).to_string();
                    let local = strip_ns(&full_name);
                    tag_stack.pop();

                    match local {
                        "PerspectiveModel"
                        | "FisheyeModel"
                        | "ChromaticRedGreenModel"
                        | "ChromaticBlueGreenModel"
                        | "VignetteModel" => {
                            active_submodel = None;
                        }
                        "li" if in_profiles_seq && current.is_some() => {
                            if let Some(entry) = current.take()
                                && has_usable_model(&entry)
                            {
                                entries.push(entry);
                            }
                            active_submodel = None;
                        }
                        "CameraProfiles" => {
                            in_profiles_seq = false;
                        }
                        _ => {}
                    }
                }
                Ok(Event::Eof) => break,
                Err(err) => return Err(format!("LCP XML parse error: {err}")),
                _ => {}
            }
            buf.clear();
        }

        if entries.is_empty() {
            return Err("no valid stCamera:CameraProfiles entries found in LCP file".to_owned());
        }

        let first = &entries[0];
        let lens_name = if !first.lens_pretty_name.is_empty() {
            first.lens_pretty_name.clone()
        } else {
            first.lens.clone()
        };

        Ok(Self {
            source_path: None,
            make: first.make.clone(),
            model: first.model.clone(),
            lens_name,
            entries,
        })
    }

    /// Evaluates this `.lcp` profile at `(focal_mm, aperture, distance_m, effective_crop)`
    /// and bakes a unified `128 × 128` GPU [`OpticsField`].
    #[allow(clippy::too_many_arguments)]
    pub fn bake_field(
        &self,
        focal_mm: f32,
        aperture: f32,
        distance_m: f32,
        effective_crop: f32,
        width: u32,
        height: u32,
        settings: &OpticsSettings,
    ) -> OpticsField {
        if self.entries.is_empty() || width == 0 || height == 0 {
            return OpticsField::identity();
        }

        let persp = if settings.correct_distortion {
            self.interpolate_perspective(focal_mm, distance_m, |e| e.perspective.as_ref())
        } else {
            None
        };
        let ca_rg = if settings.correct_tca {
            self.interpolate_perspective(focal_mm, distance_m, |e| e.ca_red_green.as_ref())
        } else {
            None
        };
        let ca_bg = if settings.correct_tca {
            self.interpolate_perspective(focal_mm, distance_m, |e| e.ca_blue_green.as_ref())
        } else {
            None
        };
        let vig = if settings.correct_vignette {
            self.interpolate_vignette(focal_mm, aperture, distance_m)
        } else {
            None
        };

        if persp.is_none() && ca_rg.is_none() && ca_bg.is_none() && vig.is_none() {
            return OpticsField::identity();
        }

        let profile_crop = self
            .entries
            .first()
            .map(|e| e.sensor_format_factor)
            .filter(|&c| c > 0.1)
            .unwrap_or(1.0);
        let crop_ratio = (profile_crop / effective_crop.max(0.25)) as f64;
        let is_fisheye = self.entries.iter().any(|e| e.is_fisheye);

        let w = width as f64;
        let h = height as f64;
        let long_edge = w.max(h);

        let warp_green = |u: f64, v: f64| -> [f64; 2] {
            if let Some(m) = &persp {
                eval_lcp_perspective(u, v, w, h, long_edge, crop_ratio, m, is_fisheye)
            } else {
                [u, v]
            }
        };

        let auto_scale = if settings.auto_scale && persp.is_some() {
            compute_auto_scale(warp_green)
        } else {
            1.0
        };
        let inv_scale = 1.0 / auto_scale;

        OpticsField::bake(|u, v| {
            let su = 0.5 + (u - 0.5) * inv_scale;
            let sv = 0.5 + (v - 0.5) * inv_scale;

            let g_uv = warp_green(su, sv);
            let r_uv = if let Some(m) = &ca_rg {
                eval_lcp_perspective(g_uv[0], g_uv[1], w, h, long_edge, crop_ratio, m, false)
            } else {
                g_uv
            };
            let b_uv = if let Some(m) = &ca_bg {
                eval_lcp_perspective(g_uv[0], g_uv[1], w, h, long_edge, crop_ratio, m, false)
            } else {
                g_uv
            };

            let vig_gain = if let Some(vm) = &vig {
                eval_lcp_vignette(g_uv[0], g_uv[1], w, h, long_edge, crop_ratio, vm)
            } else {
                1.0
            };

            (r_uv, g_uv, b_uv, vig_gain)
        })
    }

    fn interpolate_perspective<'a>(
        &'a self,
        focal: f32,
        distance: f32,
        get: impl Fn(&'a LcpEntry) -> Option<&'a LcpPerspectiveModel>,
    ) -> Option<LcpPerspectiveModel> {
        let mut items: Vec<(f32, f32, &LcpPerspectiveModel)> = self
            .entries
            .iter()
            .filter_map(|e| Some((e.focal_length, e.focus_distance, get(e)?)))
            .collect();
        if items.is_empty() {
            return None;
        }
        items.sort_by(|a, b| a.0.total_cmp(&b.0));

        // Prefer entries closest in focus distance for each focal bracket.
        let mut lo: Option<(f32, &LcpPerspectiveModel)> = None;
        let mut hi: Option<(f32, &LcpPerspectiveModel)> = None;
        for (f, d, m) in items {
            let dist_penalty = (d.ln() - distance.max(0.1).ln()).abs();
            if f <= focal {
                let better = match lo {
                    None => true,
                    Some((lf, _)) => (f - lf).abs() > 1e-3 || dist_penalty < 0.5,
                };
                if better {
                    lo = Some((f, m));
                }
            }
            if f >= focal && hi.is_none() {
                hi = Some((f, m));
            }
        }

        match (lo, hi) {
            (Some((f0, m0)), Some((f1, m1))) if (f1 - f0).abs() > 1e-3 => {
                let t = ((focal - f0) / (f1 - f0)).clamp(0.0, 1.0) as f64;
                Some(m0.lerp(m1, t))
            }
            (Some((_, m)), _) | (_, Some((_, m))) => Some(m.clone()),
            (None, None) => None,
        }
    }

    fn interpolate_vignette(
        &self,
        focal: f32,
        aperture: f32,
        distance: f32,
    ) -> Option<LcpVignetteModel> {
        let items: Vec<&LcpEntry> = self
            .entries
            .iter()
            .filter(|e| e.vignette.is_some())
            .collect();
        if items.is_empty() {
            return None;
        }

        // Inverse-distance weighting over (log(focal), log2(aperture), log(distance))
        let lf = focal.max(1.0).ln();
        let la = aperture.max(0.7).log2();
        let ld = distance.max(0.1).ln();

        let mut w_sum = 0.0_f64;
        let mut acc = LcpVignetteModel::default();

        for e in items {
            let Some(vm) = &e.vignette else { continue };
            let df = (e.focal_length.max(1.0).ln() - lf) * 4.0;
            let da = (e.aperture.max(0.7).log2() - la) * 2.5;
            let dd = (e.focus_distance.max(0.1).ln() - ld) * 0.5;
            let dist2 = (df * df + da * da + dd * dd) as f64;
            if dist2 < 1e-6 {
                return Some(vm.clone());
            }
            let w = 1.0 / (dist2 + 1e-5);
            w_sum += w;
            acc.focal_length_x += vm.focal_length_x * w;
            acc.focal_length_y += vm.focal_length_y * w;
            acc.image_x_center += vm.image_x_center * w;
            acc.image_y_center += vm.image_y_center * w;
            acc.k1 += vm.k1 * w;
            acc.k2 += vm.k2 * w;
            acc.k3 += vm.k3 * w;
        }

        if w_sum > 0.0 {
            let inv = 1.0 / w_sum;
            acc.focal_length_x *= inv;
            acc.focal_length_y *= inv;
            acc.image_x_center *= inv;
            acc.image_y_center *= inv;
            acc.k1 *= inv;
            acc.k2 *= inv;
            acc.k3 *= inv;
            Some(acc)
        } else {
            None
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_lcp_perspective(
    u: f64,
    v: f64,
    w: f64,
    h: f64,
    long_edge: f64,
    crop_ratio: f64,
    m: &LcpPerspectiveModel,
    is_fisheye: bool,
) -> [f64; 2] {
    let fx = (m.focal_length_x * long_edge).max(1.0);
    let fy = (m.focal_length_y * long_edge).max(1.0);
    let cx = m.image_x_center * w;
    let cy = m.image_y_center * h;

    let x = ((u * w - cx) / fx) * crop_ratio;
    let y = ((v * h - cy) / fy) * crop_ratio;

    let (xd, yd) = if is_fisheye {
        let r = x.hypot(y);
        if r < 1e-9 {
            (x, y)
        } else {
            let theta = r.atan();
            let t2 = theta * theta;
            let theta_d = theta * (1.0 + m.k1 * t2 + m.k2 * t2 * t2);
            let s = theta_d / r;
            (x * s, y * s)
        }
    } else {
        let r2 = x * x + y * y;
        let r4 = r2 * r2;
        let r6 = r4 * r2;
        let rad = 1.0 + m.k1 * r2 + m.k2 * r4 + m.k3 * r6;
        let dx_t = 2.0 * m.k4 * x * y + m.k5 * (r2 + 2.0 * x * x);
        let dy_t = m.k4 * (r2 + 2.0 * y * y) + 2.0 * m.k5 * x * y;
        let sf = if m.scale_factor > 0.1 {
            m.scale_factor
        } else {
            1.0
        };
        ((x * rad + dx_t) * sf, (y * rad + dy_t) * sf)
    };

    let inv_crop = 1.0 / crop_ratio.max(0.1);
    [(cx + xd * inv_crop * fx) / w, (cy + yd * inv_crop * fy) / h]
}

fn eval_lcp_vignette(
    u: f64,
    v: f64,
    w: f64,
    h: f64,
    long_edge: f64,
    crop_ratio: f64,
    m: &LcpVignetteModel,
) -> f64 {
    let fx = (m.focal_length_x * long_edge).max(1.0);
    let fy = (m.focal_length_y * long_edge).max(1.0);
    let cx = m.image_x_center * w;
    let cy = m.image_y_center * h;

    let x = ((u * w - cx) / fx) * crop_ratio;
    let y = ((v * h - cy) / fy) * crop_ratio;
    let r2 = x * x + y * y;
    let r4 = r2 * r2;
    let r6 = r4 * r2;

    // Adobe LCP VignetteModel: attenuation `a = 1 + k1*r^2 + k2*r^4 + k3*r^6`; correction multiplies by `1/a`.
    let atten = (1.0 + m.k1 * r2 + m.k2 * r4 + m.k3 * r6).clamp(0.2, 4.0);
    1.0 / atten
}

fn apply_perspective_field(local: &str, val: &str, m: &mut LcpPerspectiveModel) {
    let Ok(v) = val.trim().parse::<f64>() else {
        return;
    };
    match local {
        "FocalLengthX" => m.focal_length_x = v,
        "FocalLengthY" => m.focal_length_y = v,
        "ImageXCenter" => m.image_x_center = v,
        "ImageYCenter" => m.image_y_center = v,
        "RadialDistortParam1" => m.k1 = v,
        "RadialDistortParam2" => m.k2 = v,
        "RadialDistortParam3" => m.k3 = v,
        "TangentialDistortParam1" => m.k4 = v,
        "TangentialDistortParam2" => m.k5 = v,
        "ScaleFactor" => m.scale_factor = v,
        _ => {}
    }
}

fn has_usable_model(e: &LcpEntry) -> bool {
    e.perspective.is_some()
        || e.ca_red_green.is_some()
        || e.ca_blue_green.is_some()
        || e.vignette.is_some()
}

fn strip_ns(name: &str) -> &str {
    name.rsplit_once(':')
        .map(|(_, local)| local)
        .unwrap_or(name)
}
