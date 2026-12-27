use super::{DiagGaussian, skin_likelihood};
use crate::masks::{box_blur, guided_filter, smoothstep};
use rawr_core::PeopleMaskPart;

/// Shared offline portrait analysis context so multi-part batch retouching computes
/// skin likelihoods, face ellipse estimation, border background statistics, and local
/// luma contrast only once across all 10 [`PeopleMaskPart`] targets.
pub(super) struct OfflinePortraitContext<'a> {
    rgb: &'a [[f32; 3]],
    luma: &'a [f32],
    w: usize,
    h: usize,
    skin_raw: Vec<f32>,
    fx: f32,
    fy: f32,
    rx: f32,
    ry: f32,
    bg_model: DiagGaussian,
    blur_luma: Vec<f32>,
}

impl<'a> OfflinePortraitContext<'a> {
    pub(super) fn new(
        rgb: &'a [[f32; 3]],
        luma: &'a [f32],
        w: usize,
        h: usize,
        person_box_uv: Option<[f32; 4]>,
    ) -> Self {
        let n = w * h;
        let wf = w.max(1) as f32;
        let hf = h.max(1) as f32;

        let skin_raw: Vec<f32> = rgb.iter().map(|&c| skin_likelihood(c)).collect();

        let (fx, fy, rx, ry) = if let Some(b) = person_box_uv {
            let cx = 0.5 * (b[0] + b[2]);
            let cy = 0.5 * (b[1] + b[3]);
            let sx = ((b[2] - b[0]) * 0.58).clamp(0.05, 0.30);
            let sy = ((b[3] - b[1]) * 0.58).clamp(0.06, 0.34);
            (cx, cy, sx, sy)
        } else {
            let mut sum_w = 0.0f32;
            let mut sum_x = 0.0f32;
            let mut sum_y = 0.0f32;

            for y in 0..h {
                let v = (y as f32 + 0.5) / hf;
                if !(0.05..=0.68).contains(&v) {
                    continue;
                }
                for x in 0..w {
                    let u = (x as f32 + 0.5) / wf;
                    if !(0.15..=0.85).contains(&u) {
                        continue;
                    }
                    let sp = skin_raw[y * w + x];
                    if sp > 0.35 {
                        let wt = sp * sp;
                        sum_w += wt;
                        sum_x += u * wt;
                        sum_y += v * wt;
                    }
                }
            }

            if sum_w > (n as f32 * 0.008) {
                let cx = sum_x / sum_w;
                let cy = sum_y / sum_w;
                let mut var_x = 0.0f32;
                let mut var_y = 0.0f32;
                for y in 0..h {
                    let v = (y as f32 + 0.5) / hf;
                    if !(0.05..=0.68).contains(&v) {
                        continue;
                    }
                    for x in 0..w {
                        let u = (x as f32 + 0.5) / wf;
                        if !(0.15..=0.85).contains(&u) {
                            continue;
                        }
                        let sp = skin_raw[y * w + x];
                        if sp > 0.35 {
                            let wt = sp * sp;
                            var_x += wt * (u - cx) * (u - cx);
                            var_y += wt * (v - cy) * (v - cy);
                        }
                    }
                }
                let sx = ((var_x / sum_w).sqrt() * 1.9).clamp(0.10, 0.28);
                let sy = ((var_y / sum_w).sqrt() * 1.9).clamp(0.12, 0.32);
                (cx, cy, sx, sy)
            } else {
                (0.50, 0.34, 0.18, 0.22)
            }
        };

        // Estimate average border background color to separate hair/clothes from backdrop.
        let mut border_samples = Vec::with_capacity(2 * (w + h));
        for x in 0..w {
            border_samples.push(rgb[x]);
            border_samples.push(rgb[(h - 1) * w + x]);
        }
        for y in 0..h {
            border_samples.push(rgb[y * w]);
            border_samples.push(rgb[y * w + (w - 1)]);
        }
        let bg_model = DiagGaussian::from_samples(&border_samples, 0.005);

        // Local luma contrast map for eyes, brows & hair texture cues.
        let blur_luma = box_blur(luma, w, h, (w.min(h) / 36).clamp(1, 4));

        Self {
            rgb,
            luma,
            w,
            h,
            skin_raw,
            fx,
            fy,
            rx,
            ry,
            bg_model,
            blur_luma,
        }
    }

    pub(super) fn compute_part(&self, part: PeopleMaskPart) -> Vec<f32> {
        let w = self.w;
        let h = self.h;
        let n = w * h;
        let wf = w.max(1) as f32;
        let hf = h.max(1) as f32;
        let (fx, fy, rx, ry) = (self.fx, self.fy, self.rx, self.ry);
        let mut raw_mask = vec![0.0f32; n];

        match part {
            PeopleMaskPart::EntirePerson => {
                let torso_rx = (rx * 2.4).clamp(0.22, 0.48);
                for y in 0..h {
                    let v = (y as f32 + 0.5) / hf;
                    let dy_head = (v - (fy - ry * 0.10)) / (ry * 1.45);
                    let below_head = smoothstep(fy + ry * 0.35, fy + ry * 0.95, v);
                    for x in 0..w {
                        let u = (x as f32 + 0.5) / wf;
                        let dx_head = (u - fx) / (rx * 1.45);
                        let head_p =
                            smoothstep(1.25, 0.60, (dx_head * dx_head + dy_head * dy_head).sqrt());
                        let torso_p = below_head
                            * smoothstep(torso_rx * 1.25, torso_rx * 0.55, (u - fx).abs());
                        let i = y * w + x;
                        let bg_contrast = 1.0 - (-self.bg_model.dist(self.rgb[i]) * 0.65).exp();
                        let fg_cue = self.skin_raw[i].max(bg_contrast);
                        raw_mask[i] =
                            (head_p.max(torso_p) * (0.25 + 0.75 * fg_cue)).clamp(0.0, 1.0);
                    }
                }
            }
            PeopleMaskPart::FaceSkin => {
                for y in 0..h {
                    let v = (y as f32 + 0.5) / hf;
                    let dy = (v - fy) / (ry * 1.35);
                    for x in 0..w {
                        let u = (x as f32 + 0.5) / wf;
                        let dx = (u - fx) / (rx * 1.35);
                        let dist = (dx * dx + dy * dy).sqrt();
                        let face_prior = smoothstep(1.35, 0.65, dist);
                        let i = y * w + x;
                        raw_mask[i] = (self.skin_raw[i] * face_prior).clamp(0.0, 1.0);
                    }
                }
            }
            PeopleMaskPart::BodySkin => {
                for y in 0..h {
                    let v = (y as f32 + 0.5) / hf;
                    let dy = (v - fy) / (ry * 1.15);
                    let below_chin = smoothstep(fy + ry * 0.55, fy + ry * 1.05, v);
                    for x in 0..w {
                        let u = (x as f32 + 0.5) / wf;
                        let dx = (u - fx) / (rx * 1.15);
                        let outside_face = smoothstep(0.95, 1.30, (dx * dx + dy * dy).sqrt());
                        let i = y * w + x;
                        raw_mask[i] = (self.skin_raw[i] * below_chin.max(outside_face * 0.85))
                            .clamp(0.0, 1.0);
                    }
                }
            }
            PeopleMaskPart::Eyebrows => {
                let brow_y = fy - ry * 0.36;
                let brow_lx = fx - rx * 0.36;
                let brow_rx = fx + rx * 0.36;
                let brow_rad_x = (rx * 0.34).max(0.032);
                let brow_rad_y = (ry * 0.12).max(0.018);

                for y in 0..h {
                    let v = (y as f32 + 0.5) / hf;
                    let dy = (v - brow_y) / brow_rad_y;
                    for x in 0..w {
                        let u = (x as f32 + 0.5) / wf;
                        let dxl = (u - brow_lx) / brow_rad_x;
                        let dxr = (u - brow_rx) / brow_rad_x;
                        let lobe_l = (-0.5 * (dxl * dxl + dy * dy)).exp();
                        let lobe_r = (-0.5 * (dxr * dxr + dy * dy)).exp();
                        let brow_prior = lobe_l.max(lobe_r);

                        let i = y * w + x;
                        let dark_hair = smoothstep(0.58, 0.18, self.luma[i]);
                        let local_dark = smoothstep(0.02, 0.16, self.blur_luma[i] - self.luma[i]);
                        let non_skin = 1.0 - 0.70 * self.skin_raw[i];
                        let brow_cue = (0.45 * dark_hair + 0.35 * local_dark + 0.20 * non_skin)
                            .clamp(0.0, 1.0);
                        raw_mask[i] = (brow_prior * (0.20 + 0.80 * brow_cue)).clamp(0.0, 1.0);
                    }
                }
            }
            PeopleMaskPart::Eyes | PeopleMaskPart::EyeSclera | PeopleMaskPart::IrisPupil => {
                let eye_y = fy - ry * 0.16;
                let eye_lx = fx - rx * 0.36;
                let eye_rx = fx + rx * 0.36;
                let eye_rad_x = (rx * 0.30).max(0.03);
                let eye_rad_y = (ry * 0.18).max(0.025);

                for y in 0..h {
                    let v = (y as f32 + 0.5) / hf;
                    let dy = (v - eye_y) / eye_rad_y;
                    for x in 0..w {
                        let u = (x as f32 + 0.5) / wf;
                        let dxl = (u - eye_lx) / eye_rad_x;
                        let dxr = (u - eye_rx) / eye_rad_x;
                        let lobe_l = (-0.5 * (dxl * dxl + dy * dy)).exp();
                        let lobe_r = (-0.5 * (dxr * dxr + dy * dy)).exp();
                        let eye_prior = lobe_l.max(lobe_r);

                        let i = y * w + x;
                        let [r, g, b] = self.rgb[i];
                        let chroma = r.max(g).max(b) - r.min(g).min(b);
                        let contrast =
                            ((self.luma[i] - self.blur_luma[i]).abs() * 6.0).clamp(0.0, 1.0);
                        let dark_iris = smoothstep(0.48, 0.14, self.luma[i]);
                        let bright_sclera = smoothstep(0.62, 0.88, self.luma[i])
                            * (1.0 - smoothstep(0.10, 0.26, chroma));
                        let non_skin = 1.0 - 0.65 * self.skin_raw[i];

                        raw_mask[i] = match part {
                            PeopleMaskPart::Eyes => {
                                let eye_cue =
                                    (0.45 * contrast + 0.35 * dark_iris + 0.20 * bright_sclera)
                                        .max(0.25 * non_skin);
                                (eye_prior * (0.35 + 0.65 * eye_cue)).clamp(0.0, 1.0)
                            }
                            PeopleMaskPart::EyeSclera => {
                                (eye_prior * bright_sclera * (0.35 + 0.65 * non_skin))
                                    .clamp(0.0, 1.0)
                            }
                            PeopleMaskPart::IrisPupil => {
                                let iris_cue = (0.60 * dark_iris + 0.40 * contrast)
                                    * (1.0 - 0.85 * bright_sclera);
                                (eye_prior * non_skin.max(0.35) * (0.20 + 0.80 * iris_cue))
                                    .clamp(0.0, 1.0)
                            }
                            _ => 0.0,
                        };
                    }
                }
            }
            PeopleMaskPart::Lips => {
                let lip_y = fy + ry * 0.42;
                let lip_rad_x = (rx * 0.42).max(0.035);
                let lip_rad_y = (ry * 0.18).max(0.025);

                for y in 0..h {
                    let v = (y as f32 + 0.5) / hf;
                    let dy = (v - lip_y) / lip_rad_y;
                    for x in 0..w {
                        let u = (x as f32 + 0.5) / wf;
                        let dx = (u - fx) / lip_rad_x;
                        let lip_prior = (-0.5 * (dx * dx + dy * dy)).exp();

                        let i = y * w + x;
                        let [r, g, b] = self.rgb[i];
                        let chroma = r.max(g).max(b) - r.min(g).min(b);
                        let teeth_like = smoothstep(0.55, 0.78, self.luma[i])
                            * (1.0 - smoothstep(0.08, 0.20, r - g))
                            * (1.0 - smoothstep(0.22, 0.40, chroma));
                        // Elevated red-magenta chroma relative to green/blue, excluding teeth.
                        let redness = smoothstep(0.04, 0.24, r - 0.5 * (g + b))
                            * smoothstep(0.02, 0.18, r - g);
                        raw_mask[i] =
                            (lip_prior * (0.25 + 0.75 * redness) * (1.0 - 0.90 * teeth_like))
                                .clamp(0.0, 1.0);
                    }
                }
            }
            PeopleMaskPart::Teeth => {
                let mouth_y = fy + ry * 0.42;
                let mouth_rad_x = (rx * 0.38).max(0.032);
                let mouth_rad_y = (ry * 0.18).max(0.025);

                for y in 0..h {
                    let v = (y as f32 + 0.5) / hf;
                    let dy = (v - mouth_y) / mouth_rad_y;
                    for x in 0..w {
                        let u = (x as f32 + 0.5) / wf;
                        let dx = (u - fx) / mouth_rad_x;
                        let mouth_prior = (-0.5 * (dx * dx + dy * dy)).exp();

                        let i = y * w + x;
                        let [r, g, b] = self.rgb[i];
                        let chroma = r.max(g).max(b) - r.min(g).min(b);
                        // Teeth are bright & neutral-to-ivory (low r - g and low chroma),
                        // strictly excluding both red lips and warm skin (high r - g).
                        let bright_enamel = smoothstep(0.56, 0.80, self.luma[i]);
                        let not_red_or_skin = 1.0 - smoothstep(0.06, 0.16, r - g);
                        let low_chroma = 1.0 - smoothstep(0.18, 0.34, chroma);
                        raw_mask[i] = (mouth_prior * bright_enamel * not_red_or_skin * low_chroma)
                            .clamp(0.0, 1.0);
                    }
                }
            }
            PeopleMaskPart::Hair => {
                let crown_y = (fy - ry * 0.32).max(0.05);
                for y in 0..h {
                    let v = (y as f32 + 0.5) / hf;
                    let dy_crown = (v - crown_y) / (ry * 1.35);
                    let dy_face = (v - fy) / (ry * 0.92);
                    let upper_band = smoothstep(fy + ry * 0.85, fy - ry * 0.15, v);
                    for x in 0..w {
                        let u = (x as f32 + 0.5) / wf;
                        let dx_crown = (u - fx) / (rx * 1.55);
                        let dx_face = (u - fx) / (rx * 0.88);
                        let in_head_halo = smoothstep(
                            1.30,
                            0.55,
                            (dx_crown * dx_crown + dy_crown * dy_crown).sqrt(),
                        );
                        let out_face_core =
                            smoothstep(0.70, 1.10, (dx_face * dx_face + dy_face * dy_face).sqrt());

                        let i = y * w + x;
                        let non_skin = 1.0 - smoothstep(0.35, 0.75, self.skin_raw[i]);
                        let bg_contrast = 1.0 - (-self.bg_model.dist(self.rgb[i]) * 0.55).exp();
                        let dark_or_textured = smoothstep(0.55, 0.15, self.luma[i])
                            .max(((self.luma[i] - self.blur_luma[i]).abs() * 5.0).clamp(0.0, 1.0));
                        let hair_cue =
                            (0.55 * bg_contrast + 0.45 * dark_or_textured).clamp(0.0, 1.0);
                        raw_mask[i] = (in_head_halo
                            * out_face_core
                            * upper_band
                            * non_skin
                            * (0.35 + 0.65 * hair_cue))
                            .clamp(0.0, 1.0);
                    }
                }
            }
            PeopleMaskPart::FacialHair => {
                let chin_y = fy + ry * 0.60;
                let lip_y = fy + ry * 0.42;
                let beard_rx = (rx * 0.95).max(0.05);
                let beard_ry = (ry * 0.48).max(0.04);
                let lip_rx = (rx * 0.42).max(0.032);
                let lip_ry = (ry * 0.16).max(0.02);

                for y in 0..h {
                    let v = (y as f32 + 0.5) / hf;
                    let dy = (v - chin_y) / beard_ry;
                    let dy_lip = (v - lip_y) / lip_ry;
                    let below_nose = smoothstep(fy + ry * 0.12, fy + ry * 0.28, v);
                    for x in 0..w {
                        let u = (x as f32 + 0.5) / wf;
                        let dx = (u - fx) / beard_rx;
                        let dx_lip = (u - fx) / lip_rx;
                        let chin_prior = (-0.5 * (dx * dx + dy * dy)).exp() * below_nose;
                        let not_lip_zone = 1.0 - (-0.5 * (dx_lip * dx_lip + dy_lip * dy_lip)).exp();
                        let i = y * w + x;
                        let [r, g, _b] = self.rgb[i];
                        let dark_hair = smoothstep(0.55, 0.16, self.luma[i]);
                        let tex = ((self.luma[i] - self.blur_luma[i]).abs() * 7.0).clamp(0.0, 1.0);
                        let non_skin = 1.0 - 0.65 * self.skin_raw[i];
                        let not_red_lip = 1.0 - smoothstep(0.14, 0.28, r - g);
                        let cue = (0.48 * dark_hair + 0.30 * non_skin + 0.22 * tex).clamp(0.0, 1.0);
                        raw_mask[i] = (chin_prior * not_lip_zone.max(0.15) * not_red_lip * cue)
                            .clamp(0.0, 1.0);
                    }
                }
            }
            PeopleMaskPart::Clothes => {
                let torso_top = (fy + ry * 0.80).clamp(0.25, 0.85);
                let torso_rx = (rx * 2.4).clamp(0.24, 0.48);
                for y in 0..h {
                    let v = (y as f32 + 0.5) / hf;
                    let lower_prior = smoothstep(torso_top - 0.06, torso_top + 0.12, v);
                    for x in 0..w {
                        let u = (x as f32 + 0.5) / wf;
                        let horiz_prior =
                            smoothstep(torso_rx * 1.25, torso_rx * 0.55, (u - fx).abs());
                        let i = y * w + x;
                        let non_skin = 1.0 - smoothstep(0.35, 0.75, self.skin_raw[i]);
                        let bg_contrast = 1.0 - (-self.bg_model.dist(self.rgb[i]) * 0.55).exp();
                        raw_mask[i] =
                            (lower_prior * horiz_prior * non_skin * (0.30 + 0.70 * bg_contrast))
                                .clamp(0.0, 1.0);
                    }
                }
            }
        }

        let radius = match part {
            PeopleMaskPart::EyeSclera | PeopleMaskPart::IrisPupil | PeopleMaskPart::Teeth => {
                (w.min(h) / 112).clamp(1, 2)
            }
            PeopleMaskPart::Eyes | PeopleMaskPart::Eyebrows | PeopleMaskPart::Lips => {
                (w.min(h) / 64).clamp(1, 3)
            }
            _ => (w.min(h) / 42).clamp(2, 5),
        };
        guided_filter(self.luma, &raw_mask, w, h, radius, 0.0025)
    }
}
