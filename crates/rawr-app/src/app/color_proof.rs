use super::RawrApp;
use super::types::{DisplayIccState, SoftProofTarget};
use crate::i18n::tr;
use crate::macos_edr::{self, NativeEdrWindow};
use rawr_color::{
    DcpProfile, Mat3, OutputColorSpace, REC2020_TO_SRGB, SRGB_TO_REC2020, SoftProofOptions,
    build_display_lut_from_icc, build_soft_proof_for_space_with_options,
    build_soft_proof_from_icc_with_options, linear_to_srgb, srgb_to_linear,
};
use rawr_decode::{DecodedImage, DecodedPixels};
use rawr_gpu::RawrGpuPipeline;
use rawr_platform::discover_system_display_icc;
use std::path::Path;

impl RawrApp {
    pub(super) fn sync_edr_state(&mut self) {
        self.develop_state.edr_info_label = self.edr_info.display_label.clone();
        self.develop_state.edr_supported = self.edr_info.supports_edr;
        self.develop_state.edr_window_open = self.edr_window.is_some();
    }

    pub(super) fn toggle_edr_window(&mut self) {
        if let Some(mut win) = self.edr_window.take() {
            win.close();
            self.develop_state.edr_window_open = false;
            self.status_banner = Some(tr("Closed 10-bit XDR/HDR preview window.").to_owned());
            return;
        }
        self.edr_info = macos_edr::query_display_edr_info();
        self.sync_edr_state();
        let Some(rs) = &self.render_state else {
            self.error = Some(
                tr("GPU render state is unavailable for the 10-bit XDR/HDR preview window.")
                    .to_owned(),
            );
            return;
        };
        match NativeEdrWindow::open(
            &rs.instance,
            &rs.adapter,
            &rs.device,
            tr("RAWr - 10-bit XDR / HDR Preview"),
            1280,
            820,
        ) {
            Ok(win) => {
                self.edr_window = Some(win);
                self.develop_state.edr_window_open = true;
                self.error = None;
                self.status_banner = Some(tr("Opened 10-bit XDR/HDR preview window").to_owned());
            }
            Err(err) => {
                self.develop_state.edr_window_open = false;
                self.error = Some(err);
            }
        }
    }

    pub(super) fn update_edr_window(&mut self) {
        let Some(rs) = &self.render_state else {
            return;
        };
        let Some(win) = self.edr_window.as_mut() else {
            return;
        };
        if !win.is_visible() {
            win.close();
            self.edr_window = None;
            self.develop_state.edr_window_open = false;
            return;
        }
        let mut renderer = rs.renderer.write();
        if let Some(pipeline) = renderer.callback_resources.get_mut::<RawrGpuPipeline>()
            && let Err(err) = win.render_frame(
                pipeline,
                &rs.device,
                &rs.queue,
                self.canvas.zoom(),
                self.canvas.pan().into(),
                self.canvas.compare,
                self.canvas.split(),
                self.edr_info.current_headroom.max(2.0),
            )
        {
            tracing::warn!("10-bit XDR/HDR preview render skipped: {err}");
        }
    }

    fn soft_proof_options(&self) -> SoftProofOptions {
        SoftProofOptions {
            simulate_paper_ink: self.soft_proof_simulate_paper_ink,
        }
    }

    pub(super) fn set_soft_proof_space(&mut self, space: Option<OutputColorSpace>) {
        match space {
            None => {
                self.soft_proof_target = SoftProofTarget::Off;
                self.gamut_warning = false;
                if let Some(rs) = &self.render_state
                    && let Some(p) = rs
                        .renderer
                        .write()
                        .callback_resources
                        .get_mut::<RawrGpuPipeline>()
                {
                    p.set_soft_proof(&rs.device, &rs.queue, None, false);
                }
            }
            Some(sp) => {
                match build_soft_proof_for_space_with_options(sp, 33, self.soft_proof_options()) {
                    Ok(proof) => {
                        self.last_soft_proof_space = sp;
                        self.soft_proof_custom_icc_bytes = None;
                        self.soft_proof_target = SoftProofTarget::Space(sp);
                        if let Some(rs) = &self.render_state
                            && let Some(p) = rs
                                .renderer
                                .write()
                                .callback_resources
                                .get_mut::<RawrGpuPipeline>()
                        {
                            p.set_soft_proof(
                                &rs.device,
                                &rs.queue,
                                Some(&proof),
                                self.gamut_warning,
                            );
                        }
                    }
                    Err(e) => self.error = Some(tr_format!("Soft proof LUT error: {0}", e)),
                }
            }
        }
    }

    pub(super) fn set_soft_proof_custom_icc(&mut self, path: &Path) {
        let bytes = match std::fs::read(path) {
            Ok(b) => b,
            Err(e) => {
                self.error = Some(tr_format!("Could not read ICC profile: {0}", e));
                return;
            }
        };
        match build_soft_proof_from_icc_with_options(&bytes, 33, self.soft_proof_options()) {
            Ok(proof) => {
                let name = path
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| tr("Custom ICC").to_owned());
                self.soft_proof_custom_icc_bytes = Some(bytes);
                self.soft_proof_target = SoftProofTarget::CustomIcc(name);
                if let Some(rs) = &self.render_state
                    && let Some(p) = rs
                        .renderer
                        .write()
                        .callback_resources
                        .get_mut::<RawrGpuPipeline>()
                {
                    p.set_soft_proof(&rs.device, &rs.queue, Some(&proof), self.gamut_warning);
                }
            }
            Err(e) => self.error = Some(tr_format!("Invalid printer ICC profile: {0}", e)),
        }
    }

    pub(super) fn rebuild_active_soft_proof(&mut self) {
        match self.soft_proof_target.clone() {
            SoftProofTarget::Off => (),
            SoftProofTarget::Space(sp) => self.set_soft_proof_space(Some(sp)),
            SoftProofTarget::CustomIcc(_) => {
                if let Some(bytes) = self.soft_proof_custom_icc_bytes.clone() {
                    match build_soft_proof_from_icc_with_options(
                        &bytes,
                        33,
                        self.soft_proof_options(),
                    ) {
                        Ok(proof) => {
                            if let Some(rs) = &self.render_state
                                && let Some(p) = rs
                                    .renderer
                                    .write()
                                    .callback_resources
                                    .get_mut::<RawrGpuPipeline>()
                            {
                                p.set_soft_proof(
                                    &rs.device,
                                    &rs.queue,
                                    Some(&proof),
                                    self.gamut_warning,
                                );
                            }
                        }
                        Err(e) => self.error = Some(tr_format!("Soft proof LUT error: {0}", e)),
                    }
                }
            }
        }
    }

    pub(super) fn toggle_soft_proof(&mut self) {
        if self.soft_proof_target.is_active() {
            self.set_soft_proof_space(None);
        } else {
            self.set_soft_proof_space(Some(self.last_soft_proof_space));
        }
    }

    pub(super) fn create_proof_copy(&mut self) {
        if !self.soft_proof_target.is_active()
            || (self.selected.is_none() && self.decoded.is_none())
        {
            return;
        }
        if self.persist_sidecar_if_dirty().is_err() {
            return;
        }
        let label = self
            .soft_proof_target
            .short_label()
            .unwrap_or_else(|| tr("Soft Proof").to_owned());
        self.sidecar
            .create_virtual_copy(tr_format!("Proof Copy ({0})", label));
        self.reset_version();
        self.persist();
        self.status_banner = Some(tr("Created Proof Copy").to_owned());
    }

    pub(super) fn set_gamut_warning(&mut self, enabled: bool) {
        if enabled && !self.soft_proof_target.is_active() {
            self.gamut_warning = true;
            self.set_soft_proof_space(Some(OutputColorSpace::Srgb));
            return;
        }
        self.gamut_warning = enabled;
        if let Some(rs) = &self.render_state
            && let Some(p) = rs
                .renderer
                .write()
                .callback_resources
                .get_mut::<RawrGpuPipeline>()
        {
            p.set_gamut_warning(enabled);
        }
    }

    pub(super) fn set_display_icc_auto(&mut self) {
        let Some(profile) = discover_system_display_icc() else {
            self.display_icc = DisplayIccState::StandardSrgb;
            self.error =
                Some(tr("No calibrated OS display ICC profile found; using standard sRGB.").into());
            return;
        };
        match build_display_lut_from_icc(&profile.icc_bytes, 33) {
            Ok(lut) => {
                self.display_icc = DisplayIccState::AutoSystem(profile.name);
                if let Some(rs) = &self.render_state
                    && let Some(p) = rs
                        .renderer
                        .write()
                        .callback_resources
                        .get_mut::<RawrGpuPipeline>()
                {
                    p.set_display_icc_lut(&rs.device, &rs.queue, Some(&lut));
                }
            }
            Err(e) => {
                self.error = Some(tr_format!("Failed to build system monitor ICC LUT: {0}", e))
            }
        }
    }

    pub(super) fn set_display_icc_custom(&mut self, path: &Path) {
        let bytes = match std::fs::read(path) {
            Ok(b) => b,
            Err(e) => {
                self.error = Some(tr_format!("Could not read monitor ICC file: {0}", e));
                return;
            }
        };
        match build_display_lut_from_icc(&bytes, 33) {
            Ok(lut) => {
                let name = path
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| tr("Custom Monitor ICC").to_owned());
                self.display_icc = DisplayIccState::CustomIcc(name);
                if let Some(rs) = &self.render_state
                    && let Some(p) = rs
                        .renderer
                        .write()
                        .callback_resources
                        .get_mut::<RawrGpuPipeline>()
                {
                    p.set_display_icc_lut(&rs.device, &rs.queue, Some(&lut));
                }
            }
            Err(e) => self.error = Some(tr_format!("Invalid monitor ICC profile: {0}", e)),
        }
    }

    pub(super) fn clear_display_icc(&mut self) {
        self.display_icc = DisplayIccState::StandardSrgb;
        if let Some(rs) = &self.render_state
            && let Some(p) = rs
                .renderer
                .write()
                .callback_resources
                .get_mut::<RawrGpuPipeline>()
        {
            p.set_display_icc_lut(&rs.device, &rs.queue, None);
        }
    }

    pub(super) fn proof_badge_text(&self) -> Option<String> {
        let paper_suffix =
            if self.soft_proof_simulate_paper_ink && self.soft_proof_target.is_active() {
                tr("  |  PAPER & INK")
            } else {
                ""
            };
        let proof = self
            .soft_proof_target
            .short_label()
            .map(|label| tr_format!("SOFT PROOF: {0}{1}", label, paper_suffix));
        match (proof, self.gamut_warning) {
            (Some(proof), true) => Some(format!("{proof}  ·  {}", tr("GAMUT WARNING"))),
            (None, true) => Some(tr("GAMUT WARNING").to_owned()),
            (proof, false) => proof,
        }
    }
}

pub(super) fn rgba16_to_rgba8_downscaled(
    width: u32,
    height: u32,
    rgba16: &[u16],
    max_edge: u32,
) -> (u32, u32, Vec<u8>) {
    let mut rgba8 = Vec::with_capacity(rgba16.len());
    for &v in rgba16 {
        rgba8.push(((u32::from(v) * 255 + 32768) / 65535) as u8);
    }
    let longest = width.max(height);
    if longest <= max_edge || width == 0 || height == 0 {
        return (width, height, rgba8);
    }
    let scale = max_edge as f64 / longest as f64;
    let dst_w = ((width as f64 * scale).round() as u32).max(1);
    let dst_h = ((height as f64 * scale).round() as u32).max(1);
    if let Some(src) = image::RgbaImage::from_raw(width, height, rgba8) {
        let resized =
            image::imageops::resize(&src, dst_w, dst_h, image::imageops::FilterType::Triangle);
        return (dst_w, dst_h, resized.into_raw());
    }
    (width, height, Vec::new())
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    half::f16::from_bits(bits).to_f32()
}

pub(super) fn f32_to_f16_bits(val: f32) -> u16 {
    half::f16::from_f32(val).to_bits()
}

pub(super) fn decoded_image_to_rgba16_srgb(img: &DecodedImage) -> Option<(u32, u32, Vec<u16>)> {
    let w = img.width as usize;
    let h = img.height as usize;
    if w == 0 || h == 0 {
        return None;
    }
    let mut out = vec![0u16; w * h * 4];
    match &img.pixels {
        DecodedPixels::LinearRec2020F16 { rgba_f16 } => {
            if rgba_f16.len() < w * h * 4 {
                return None;
            }
            for i in 0..(w * h) {
                let b = i * 4;
                let lin_rec2020 = [
                    f16_bits_to_f32(rgba_f16[b]).max(0.0),
                    f16_bits_to_f32(rgba_f16[b + 1]).max(0.0),
                    f16_bits_to_f32(rgba_f16[b + 2]).max(0.0),
                ];
                let lin_srgb = REC2020_TO_SRGB.mul_vec(lin_rec2020);
                out[b] = (linear_to_srgb(lin_srgb[0]).clamp(0.0, 1.0) * 65535.0).round() as u16;
                out[b + 1] = (linear_to_srgb(lin_srgb[1]).clamp(0.0, 1.0) * 65535.0).round() as u16;
                out[b + 2] = (linear_to_srgb(lin_srgb[2]).clamp(0.0, 1.0) * 65535.0).round() as u16;
                out[b + 3] = 65535;
            }
        }
        DecodedPixels::RawMosaic {
            samples,
            cfa,
            black_level,
            white_level,
            wb_coeffs,
            cam_to_rec2020,
        } => {
            if samples.len() < w * h {
                return None;
            }
            for y in 0..h {
                for x in 0..w {
                    let mut sum = [0.0f32; 3];
                    let mut cnt = [0u32; 3];
                    for dy in -1i32..=1 {
                        let py = (y as i32 + dy).clamp(0, h as i32 - 1) as usize;
                        for dx in -1i32..=1 {
                            let px = (x as i32 + dx).clamp(0, w as i32 - 1) as usize;
                            let ch = usize::from(cfa.color_at(px, py).min(2));
                            let bl = black_level[ch];
                            let wl = white_level[ch].max(bl + 1.0);
                            let norm =
                                ((f32::from(samples[py * w + px]) - bl) / (wl - bl)).max(0.0);
                            sum[ch] += norm * wb_coeffs[ch];
                            cnt[ch] += 1;
                        }
                    }
                    let cam = [
                        if cnt[0] > 0 {
                            sum[0] / cnt[0] as f32
                        } else {
                            0.0
                        },
                        if cnt[1] > 0 {
                            sum[1] / cnt[1] as f32
                        } else {
                            0.0
                        },
                        if cnt[2] > 0 {
                            sum[2] / cnt[2] as f32
                        } else {
                            0.0
                        },
                    ];
                    let lin_srgb = REC2020_TO_SRGB.mul_vec(cam_to_rec2020.mul_vec(cam));
                    let b = (y * w + x) * 4;
                    out[b] = (linear_to_srgb(lin_srgb[0]).clamp(0.0, 1.0) * 65535.0).round() as u16;
                    out[b + 1] =
                        (linear_to_srgb(lin_srgb[1]).clamp(0.0, 1.0) * 65535.0).round() as u16;
                    out[b + 2] =
                        (linear_to_srgb(lin_srgb[2]).clamp(0.0, 1.0) * 65535.0).round() as u16;
                    out[b + 3] = 65535;
                }
            }
        }
    }
    Some((img.width, img.height, out))
}

/// Merges a pre-Develop inpainting output (`inpainted.rgba16_srgb`) back into the
/// full-resolution scene-linear Rec.2020 `source` image, validating exact output dimensions
/// and buffer lengths and preserving every untouched pixel verbatim in Linear Rec.2020 f16
/// (no HDR highlight clipping or gamut narrowing outside the inpainted mask).
pub(super) fn merge_inpainted_srgb_into_pre_develop_decoded(
    source: &DecodedImage,
    source_srgb: &[u16],
    inpainted: &rawr_ai::InpaintResult,
) -> Result<DecodedImage, String> {
    let w = source.width as usize;
    let h = source.height as usize;
    let expected = w
        .checked_mul(h)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| "AI removal image dimensions overflow".to_owned())?;
    if w == 0 || h == 0 {
        return Err("AI removal received empty image dimensions".to_owned());
    }
    if inpainted.width != source.width
        || inpainted.height != source.height
        || inpainted.rgba16_srgb.len() != expected
        || source_srgb.len() != expected
    {
        return Err(format!(
            "AI removal output mismatch: expected {}x{} ({expected} samples), got {}x{} ({} samples)",
            source.width,
            source.height,
            inpainted.width,
            inpainted.height,
            inpainted.rgba16_srgb.len()
        ));
    }

    let converted_source;
    let src_f16: &[u16] = match &source.pixels {
        DecodedPixels::LinearRec2020F16 { rgba_f16 } if rgba_f16.len() >= expected => {
            &rgba_f16[..expected]
        }
        _ => {
            converted_source = rawr_ai::denoise_decoded_image(source, 0.0);
            match &converted_source.pixels {
                DecodedPixels::LinearRec2020F16 { rgba_f16 } if rgba_f16.len() >= expected => {
                    &rgba_f16[..expected]
                }
                _ => {
                    return Err(
                        "Failed to prepare scene-linear Rec.2020 base for AI removal".to_owned(),
                    );
                }
            }
        }
    };

    let mut out_f16 = src_f16.to_vec();
    let one_f16 = f32_to_f16_bits(1.0);
    for i in 0..(w * h) {
        let b = i * 4;
        if inpainted.rgba16_srgb[b] == source_srgb[b]
            && inpainted.rgba16_srgb[b + 1] == source_srgb[b + 1]
            && inpainted.rgba16_srgb[b + 2] == source_srgb[b + 2]
        {
            continue;
        }
        let srgb = [
            f32::from(inpainted.rgba16_srgb[b]) / 65535.0,
            f32::from(inpainted.rgba16_srgb[b + 1]) / 65535.0,
            f32::from(inpainted.rgba16_srgb[b + 2]) / 65535.0,
        ];
        let lin_srgb = [
            srgb_to_linear(srgb[0]),
            srgb_to_linear(srgb[1]),
            srgb_to_linear(srgb[2]),
        ];
        let rec2020 = SRGB_TO_REC2020.mul_vec(lin_srgb);
        out_f16[b] = f32_to_f16_bits(rec2020[0].max(0.0));
        out_f16[b + 1] = f32_to_f16_bits(rec2020[1].max(0.0));
        out_f16[b + 2] = f32_to_f16_bits(rec2020[2].max(0.0));
        out_f16[b + 3] = one_f16;
    }

    let mut metadata = source.metadata.clone();
    metadata.width = source.width;
    metadata.height = source.height;
    metadata.cfa_label = rawr_core::CfaPattern::LinearRgb.label().to_owned();
    metadata.decoder_backend = inpainted.engine_label.clone();
    Ok(DecodedImage {
        width: source.width,
        height: source.height,
        pixels: DecodedPixels::LinearRec2020F16 { rgba_f16: out_f16 },
        metadata,
    })
}

pub(super) fn rasterize_remove_strokes_r8(
    strokes: &[[f32; 3]],
    mask_w: u32,
    mask_h: u32,
    img_w: u32,
    img_h: u32,
) -> Vec<u8> {
    let mw = mask_w as usize;
    let mh = mask_h as usize;
    let mut mask = vec![0u8; mw * mh];
    let aspect = (img_w.max(1) as f32) / (img_h.max(1) as f32);

    for &[su, sv, radius] in strokes {
        let r = radius.clamp(0.005, 0.35);
        let r_sq = r * r;
        let ru = r / aspect.max(0.25);
        let x0 = ((su - ru) * mw as f32).floor().clamp(0.0, (mw - 1) as f32) as usize;
        let x1 = ((su + ru) * mw as f32).ceil().clamp(0.0, (mw - 1) as f32) as usize;
        let y0 = ((sv - r) * mh as f32).floor().clamp(0.0, (mh - 1) as f32) as usize;
        let y1 = ((sv + r) * mh as f32).ceil().clamp(0.0, (mh - 1) as f32) as usize;
        for y in y0..=y1 {
            let v = (y as f32 + 0.5) / mh as f32;
            let dv = v - sv;
            for x in x0..=x1 {
                let u = (x as f32 + 0.5) / mw as f32;
                let du = (u - su) * aspect;
                if du * du + dv * dv <= r_sq {
                    mask[y * mw + x] = 255;
                }
            }
        }
    }
    mask
}

/// Rasterizes canvas display-space removal strokes into pre-Develop source-image coordinates
/// by inverting the exact Develop geometry homography (`crop_rect`, `rotate_90`, `flip_h`,
/// `flip_v`, `straighten_deg`, `perspective_*`) used by `optics_denoise.wgsl`.
pub(super) fn rasterize_remove_strokes_in_source_space_r8(
    strokes: &[[f32; 3]],
    mask_w: u32,
    mask_h: u32,
    src_w: u32,
    src_h: u32,
    geometry: &rawr_core::GeometrySettings,
) -> Vec<u8> {
    if geometry == &rawr_core::GeometrySettings::default() {
        return rasterize_remove_strokes_r8(strokes, mask_w, mask_h, src_w, src_h);
    }
    let src_aspect = (src_w.max(1) as f32) / (src_h.max(1) as f32);
    let left = geometry.crop_rect[0].clamp(0.0, 0.95);
    let top = geometry.crop_rect[1].clamp(0.0, 0.95);
    let right = geometry.crop_rect[2].clamp(left + 0.05, 1.0);
    let bottom = geometry.crop_rect[3].clamp(top + 0.05, 1.0);
    let crop_w = right - left;
    let crop_h = bottom - top;
    let disp_aspect = if geometry.rotate_90 % 2 == 1 {
        (src_h.max(1) as f32 * crop_h) / (src_w.max(1) as f32 * crop_w).max(1e-4)
    } else {
        (src_w.max(1) as f32 * crop_w) / (src_h.max(1) as f32 * crop_h).max(1e-4)
    };
    let disp_w = (1000.0 * disp_aspect).round().max(1.0) as u32;
    let disp_mask = rasterize_remove_strokes_r8(strokes, mask_w, mask_h, disp_w, 1000);

    // `inv_h` maps displayed out_uv -> source src_uv; invert it to map src_uv -> out_uv.
    let inv_h = rawr_optics::geometry_inverse_homography(geometry, src_aspect);
    let m = [
        [inv_h[0][0], inv_h[0][1], inv_h[0][2]],
        [inv_h[1][0], inv_h[1][1], inv_h[1][2]],
        [inv_h[2][0], inv_h[2][1], inv_h[2][2]],
    ];
    let Some(fwd) = invert_3x3(m) else {
        return disp_mask;
    };

    let mw = mask_w as usize;
    let mh = mask_h as usize;
    let mut src_mask = vec![0u8; mw * mh];
    for sy in 0..mh {
        let sv = (sy as f32 + 0.5) / mh as f32;
        for sx in 0..mw {
            let su = (sx as f32 + 0.5) / mw as f32;
            let hx = fwd[0][0] * su + fwd[0][1] * sv + fwd[0][2];
            let hy = fwd[1][0] * su + fwd[1][1] * sv + fwd[1][2];
            let hz = fwd[2][0] * su + fwd[2][1] * sv + fwd[2][2];
            if hz.abs() < 1e-6 {
                continue;
            }
            let out_u = hx / hz;
            let out_v = hy / hz;
            if !(0.0..=1.0).contains(&out_u) || !(0.0..=1.0).contains(&out_v) {
                continue;
            }
            let fx = (out_u * mw as f32 - 0.5).clamp(0.0, (mw - 1) as f32);
            let fy = (out_v * mh as f32 - 0.5).clamp(0.0, (mh - 1) as f32);
            let x0 = fx.floor() as usize;
            let y0 = fy.floor() as usize;
            let x1 = (x0 + 1).min(mw - 1);
            let y1 = (y0 + 1).min(mh - 1);
            let wx = fx - x0 as f32;
            let wy = fy - y0 as f32;
            let top_v = f32::from(disp_mask[y0 * mw + x0]) * (1.0 - wx)
                + f32::from(disp_mask[y0 * mw + x1]) * wx;
            let bot_v = f32::from(disp_mask[y1 * mw + x0]) * (1.0 - wx)
                + f32::from(disp_mask[y1 * mw + x1]) * wx;
            src_mask[sy * mw + sx] =
                (top_v * (1.0 - wy) + bot_v * wy).round().clamp(0.0, 255.0) as u8;
        }
    }
    src_mask
}

fn invert_3x3(m: [[f32; 3]; 3]) -> Option<[[f32; 3]; 3]> {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if !det.is_finite() || det.abs() < 1e-8 {
        return None;
    }
    let inv_det = 1.0 / det;
    let c10 = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]);
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]);
    let c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    let c21 = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]);
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    Some([
        [c00 * inv_det, c10 * inv_det, c20 * inv_det],
        [c01 * inv_det, c11 * inv_det, c21 * inv_det],
        [c02 * inv_det, c12 * inv_det, c22 * inv_det],
    ])
}

pub(super) fn rgba8_to_rgb8(rgba: &[u8]) -> Vec<u8> {
    let mut rgb = Vec::with_capacity((rgba.len() / 4) * 3);
    for &[r, g, b, _] in rgba.as_chunks::<4>().0 {
        rgb.extend_from_slice(&[r, g, b]);
    }
    rgb
}

pub(super) fn sample_decoded_image_rgb_at_uv(img: &DecodedImage, uv: [f32; 2]) -> Option<[f32; 3]> {
    let w = img.width as usize;
    let h = img.height as usize;
    if w == 0 || h == 0 {
        return None;
    }
    let cx = (uv[0].clamp(0.0, 1.0) * (w - 1) as f32).round() as i32;
    let cy = (uv[1].clamp(0.0, 1.0) * (h - 1) as f32).round() as i32;

    let rec2020_lin = match &img.pixels {
        DecodedPixels::LinearRec2020F16 { rgba_f16 } => {
            if rgba_f16.len() < w * h * 4 {
                return None;
            }
            let mut sum = [0.0f64; 3];
            let mut count = 0u32;
            for dy in -2..=2 {
                let py = (cy + dy).clamp(0, h as i32 - 1) as usize;
                for dx in -2..=2 {
                    let px = (cx + dx).clamp(0, w as i32 - 1) as usize;
                    let base = (py * w + px) * 4;
                    sum[0] += f64::from(f16_bits_to_f32(rgba_f16[base]).max(0.0));
                    sum[1] += f64::from(f16_bits_to_f32(rgba_f16[base + 1]).max(0.0));
                    sum[2] += f64::from(f16_bits_to_f32(rgba_f16[base + 2]).max(0.0));
                    count += 1;
                }
            }
            if count == 0 {
                return None;
            }
            let inv = 1.0 / f64::from(count);
            [
                (sum[0] * inv) as f32,
                (sum[1] * inv) as f32,
                (sum[2] * inv) as f32,
            ]
        }
        DecodedPixels::RawMosaic {
            samples,
            cfa,
            black_level,
            white_level,
            wb_coeffs,
            cam_to_rec2020,
        } => {
            if samples.len() < w * h {
                return None;
            }
            let mut ch_sum = [0.0f64; 3];
            let mut ch_cnt = [0u32; 3];
            for dy in -2..=2 {
                let py = (cy + dy).clamp(0, h as i32 - 1) as usize;
                for dx in -2..=2 {
                    let px = (cx + dx).clamp(0, w as i32 - 1) as usize;
                    let ch = usize::from(cfa.color_at(px, py).min(2));
                    let bl = black_level[ch];
                    let wl = white_level[ch].max(bl + 1.0);
                    let norm = ((f32::from(samples[py * w + px]) - bl) / (wl - bl)).max(0.0);
                    ch_sum[ch] += f64::from(norm * wb_coeffs[ch]);
                    ch_cnt[ch] += 1;
                }
            }
            let cam_rgb = [
                if ch_cnt[0] > 0 {
                    (ch_sum[0] / f64::from(ch_cnt[0])) as f32
                } else {
                    0.0
                },
                if ch_cnt[1] > 0 {
                    (ch_sum[1] / f64::from(ch_cnt[1])) as f32
                } else {
                    0.0
                },
                if ch_cnt[2] > 0 {
                    (ch_sum[2] / f64::from(ch_cnt[2])) as f32
                } else {
                    0.0
                },
            ];
            cam_to_rec2020.mul_vec(cam_rgb)
        }
    };

    let srgb_lin = REC2020_TO_SRGB.mul_vec(rec2020_lin);
    Some([
        linear_to_srgb(srgb_lin[0]),
        linear_to_srgb(srgb_lin[1]),
        linear_to_srgb(srgb_lin[2]),
    ])
}

pub(super) fn load_matrix(path: &Path) -> Result<Mat3, String> {
    DcpProfile::from_file(path)
        .map_err(|e| e.to_string())?
        .camera_to_rec2020()
        .ok_or_else(|| tr("No usable DCP color matrix").to_owned())
}
