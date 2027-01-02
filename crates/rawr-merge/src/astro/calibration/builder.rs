//! Streaming calibration master builder keeping peak residency bounded to at most
//! two full-frame buffers across bias, flat-dark, flat, and dark accumulation.

use super::cosmetic::{LinearCosmeticMap, PlaneCosmeticMap};
use super::linear::{LinearAccumulator, finalize_linear_flat};
use super::loader::{FrameDomain, FrameSignature, LoadedFrame};
use super::mosaic::{
    RawAccumulator, RawMetadata, check_raw_compatibility, finalize_fits_plane_flat,
    finalize_raw_flat,
};
use super::{CalibrationError, FrameRole, MasterPayload, MastersState};
use rawr_core::CfaPattern;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

pub(crate) struct MasterBuilder {
    signature: Option<FrameSignature>,
    flat_pedestal_raw_meta: Option<RawMetadata>,
    light_pedestal_raw_meta: Option<RawMetadata>,
    flat_raw_meta: Option<RawMetadata>,
    plane_flat_dark: Option<RawAccumulator>,
    plane_bias: Option<RawAccumulator>,
    plane_flat: Option<RawAccumulator>,
    plane_dark: Option<RawAccumulator>,
    lin_flat_dark: Option<LinearAccumulator>,
    lin_bias: Option<LinearAccumulator>,
    lin_flat: Option<LinearAccumulator>,
    lin_dark: Option<LinearAccumulator>,
    final_plane_flat: Option<Vec<f32>>,
    final_lin_flat: Option<Vec<[f32; 3]>>,
}

impl MasterBuilder {
    pub(crate) fn new() -> Self {
        Self {
            signature: None,
            flat_pedestal_raw_meta: None,
            light_pedestal_raw_meta: None,
            flat_raw_meta: None,
            plane_flat_dark: None,
            plane_bias: None,
            plane_flat: None,
            plane_dark: None,
            lin_flat_dark: None,
            lin_bias: None,
            lin_flat: None,
            lin_dark: None,
            final_plane_flat: None,
            final_lin_flat: None,
        }
    }

    fn ensure_signature(
        &mut self,
        incoming: &FrameSignature,
        role: FrameRole,
        path: &Path,
        require_pedestal_match: bool,
    ) -> Result<(), CalibrationError> {
        if let Some(existing) = &self.signature {
            existing.check_compatible(incoming, role, path, require_pedestal_match)?;
        } else {
            self.signature = Some(incoming.clone());
        }
        Ok(())
    }

    fn has_flat_pedestal(&self) -> bool {
        self.plane_flat_dark.is_some()
            || self.lin_flat_dark.is_some()
            || self.plane_bias.is_some()
            || self.lin_bias.is_some()
    }

    pub(crate) fn push_flat_dark(
        &mut self,
        frame: LoadedFrame,
        path: &Path,
        cancel: &AtomicBool,
    ) -> Result<(), CalibrationError> {
        self.ensure_signature(frame.signature(), FrameRole::FlatDark, path, false)?;
        if let Some(raw_meta) = frame.signature().raw() {
            if let Some(ref_meta) = &self.flat_pedestal_raw_meta {
                check_raw_compatibility(ref_meta, raw_meta, FrameRole::FlatDark, path, true)?;
            } else {
                self.flat_pedestal_raw_meta = Some(raw_meta.clone());
            }
        }
        push_loaded_into(
            frame,
            &mut self.plane_flat_dark,
            &mut self.lin_flat_dark,
            cancel,
        )
    }

    pub(crate) fn push_bias(
        &mut self,
        frame: LoadedFrame,
        path: &Path,
        keep_pixels: bool,
        used_for_flats: bool,
        cancel: &AtomicBool,
    ) -> Result<(), CalibrationError> {
        self.ensure_signature(frame.signature(), FrameRole::Bias, path, false)?;
        if let Some(raw_meta) = frame.signature().raw() {
            if let Some(ref_meta) = &self.light_pedestal_raw_meta {
                check_raw_compatibility(ref_meta, raw_meta, FrameRole::Bias, path, true)?;
            } else {
                self.light_pedestal_raw_meta = Some(raw_meta.clone());
                if used_for_flats {
                    self.flat_pedestal_raw_meta = Some(raw_meta.clone());
                }
                if let Some(sig) = &mut self.signature {
                    sig.domain = FrameDomain::RawMosaic(raw_meta.clone());
                }
            }
        }
        if !keep_pixels {
            return Ok(());
        }
        push_loaded_into(frame, &mut self.plane_bias, &mut self.lin_bias, cancel)
    }

    pub(crate) fn push_flat(
        &mut self,
        frame: LoadedFrame,
        path: &Path,
        cancel: &AtomicBool,
    ) -> Result<(), CalibrationError> {
        let has_pedestal = self.has_flat_pedestal();
        self.ensure_signature(frame.signature(), FrameRole::Flat, path, false)?;
        if let Some(raw_meta) = frame.signature().raw() {
            if let Some(ref_flat) = &self.flat_raw_meta {
                check_raw_compatibility(ref_flat, raw_meta, FrameRole::Flat, path, true)?;
            } else {
                self.flat_raw_meta = Some(raw_meta.clone());
            }
            if has_pedestal && let Some(ped_meta) = &self.flat_pedestal_raw_meta {
                check_raw_compatibility(ped_meta, raw_meta, FrameRole::Flat, path, true)?;
            }
        }

        match frame {
            LoadedFrame::RawMosaic { frame, .. } => {
                let acc = match &mut self.plane_flat {
                    Some(a) => a,
                    None => self
                        .plane_flat
                        .insert(RawAccumulator::new(frame.width, frame.height)?),
                };
                if has_pedestal {
                    acc.push_raw_adu(&frame.samples, cancel)
                } else {
                    acc.push_black_subtracted(&frame, cancel)
                }
            }
            LoadedFrame::FitsBayer { frame, .. } => {
                let acc = match &mut self.plane_flat {
                    Some(a) => a,
                    None => self
                        .plane_flat
                        .insert(RawAccumulator::new(frame.width, frame.height)?),
                };
                acc.push_plane_f32(&frame.samples, cancel)
            }
            LoadedFrame::FitsMono { frame, .. } => {
                let acc = match &mut self.plane_flat {
                    Some(a) => a,
                    None => self
                        .plane_flat
                        .insert(RawAccumulator::new(frame.width, frame.height)?),
                };
                acc.push_plane_f32(&frame.samples, cancel)
            }
            LoadedFrame::LinearRgb { frame, .. } => {
                let acc = match &mut self.lin_flat {
                    Some(a) => a,
                    None => self
                        .lin_flat
                        .insert(LinearAccumulator::new(frame.width, frame.height)?),
                };
                acc.push(&frame.rgb, cancel)
            }
        }
    }

    pub(crate) fn finalize_flat(&mut self, cancel: &AtomicBool) -> Result<(), CalibrationError> {
        if let Some(acc) = self.plane_flat.take() {
            let mut flat = acc.into_vec();
            let sig = self
                .signature
                .as_ref()
                .ok_or(CalibrationError::InvalidFlat {
                    channel: "all",
                    reason: "missing flat signature".to_owned(),
                })?;
            let dims = (sig.width as usize, sig.height as usize);
            let pedestal = self
                .plane_flat_dark
                .as_ref()
                .or(self.plane_bias.as_ref())
                .map(RawAccumulator::as_slice);
            match &sig.domain {
                FrameDomain::RawMosaic(sig_meta) => {
                    let meta = self.flat_raw_meta.as_ref().unwrap_or(sig_meta);
                    let spans: [f32; 4] = std::array::from_fn(|c| {
                        (meta.white_level[c] - meta.black_level[c]).max(1.0)
                    });
                    finalize_raw_flat(&mut flat, dims, &meta.cfa, spans, pedestal, cancel)?;
                }
                FrameDomain::FitsBayer(cfa) => {
                    finalize_fits_plane_flat(&mut flat, dims, cfa, false, pedestal, cancel)?;
                }
                FrameDomain::FitsMono => {
                    finalize_fits_plane_flat(
                        &mut flat,
                        dims,
                        &CfaPattern::LinearRgb,
                        true,
                        pedestal,
                        cancel,
                    )?;
                }
                FrameDomain::LinearRgb => {
                    return Err(CalibrationError::InvalidFlat {
                        channel: "all",
                        reason: "internal flat domain mismatch".to_owned(),
                    });
                }
            }
            self.final_plane_flat = Some(flat);
            self.plane_flat_dark = None;
        } else if let Some(acc) = self.lin_flat.take() {
            let mut flat = acc.into_vec();
            let pedestal = self
                .lin_flat_dark
                .as_ref()
                .or(self.lin_bias.as_ref())
                .map(LinearAccumulator::as_slice);
            finalize_linear_flat(&mut flat, pedestal, cancel)?;
            self.final_lin_flat = Some(flat);
            self.lin_flat_dark = None;
        }
        Ok(())
    }

    pub(crate) fn drop_bias_pixels(&mut self) {
        self.plane_bias = None;
        self.lin_bias = None;
    }

    pub(crate) fn push_dark(
        &mut self,
        frame: LoadedFrame,
        path: &Path,
        cancel: &AtomicBool,
    ) -> Result<(), CalibrationError> {
        self.ensure_signature(frame.signature(), FrameRole::Dark, path, false)?;
        if let Some(raw_meta) = frame.signature().raw() {
            if let Some(ref_ped) = &self.light_pedestal_raw_meta {
                check_raw_compatibility(ref_ped, raw_meta, FrameRole::Dark, path, true)?;
            } else {
                self.light_pedestal_raw_meta = Some(raw_meta.clone());
                if let Some(sig) = &mut self.signature {
                    sig.domain = FrameDomain::RawMosaic(raw_meta.clone());
                }
            }
        }
        push_loaded_into(frame, &mut self.plane_dark, &mut self.lin_dark, cancel)
    }

    pub(crate) fn finish(
        self,
        cosmetic: bool,
        cancel: &AtomicBool,
    ) -> Result<MastersState, CalibrationError> {
        let signature = self
            .signature
            .ok_or_else(|| CalibrationError::InvalidPixelData {
                role: FrameRole::Light,
                path: PathBuf::new(),
                reason: "no calibration frames were processed".to_owned(),
            })?;
        let dims = (signature.width as usize, signature.height as usize);
        let payload = match &signature.domain {
            FrameDomain::RawMosaic(meta) => {
                let dark = self.plane_dark.map(RawAccumulator::into_vec);
                let cosmetic_map = if cosmetic && let Some(dark_buf) = dark.as_deref() {
                    let min_sigma: [f32; 3] = std::array::from_fn(|c| {
                        let span = (meta.white_level[c] - meta.black_level[c]).max(1.0);
                        (span * 1e-4).max(1.0)
                    });
                    let map = PlaneCosmeticMap::detect(
                        dark_buf,
                        dims,
                        &meta.cfa,
                        Some(min_sigma),
                        cancel,
                    )?;
                    (!map.is_empty()).then_some(map)
                } else {
                    None
                };
                let pedestal = dark.or_else(|| self.plane_bias.map(RawAccumulator::into_vec));
                MasterPayload::RawMosaic {
                    pedestal,
                    flat_inv_gain: self.final_plane_flat,
                    cosmetic: cosmetic_map,
                }
            }
            FrameDomain::FitsBayer(cfa) => {
                let dark = self.plane_dark.map(RawAccumulator::into_vec);
                let cosmetic_map = if cosmetic && let Some(dark_buf) = dark.as_deref() {
                    let map = PlaneCosmeticMap::detect(dark_buf, dims, cfa, None, cancel)?;
                    (!map.is_empty()).then_some(map)
                } else {
                    None
                };
                let pedestal = dark.or_else(|| self.plane_bias.map(RawAccumulator::into_vec));
                MasterPayload::FitsBayer {
                    pedestal,
                    flat_inv_gain: self.final_plane_flat,
                    cosmetic: cosmetic_map,
                }
            }
            FrameDomain::FitsMono => {
                let dark = self.plane_dark.map(RawAccumulator::into_vec);
                let cosmetic_map = if cosmetic && let Some(dark_buf) = dark.as_deref() {
                    let map = PlaneCosmeticMap::detect(
                        dark_buf,
                        dims,
                        &CfaPattern::LinearRgb,
                        None,
                        cancel,
                    )?;
                    (!map.is_empty()).then_some(map)
                } else {
                    None
                };
                let pedestal = dark.or_else(|| self.plane_bias.map(RawAccumulator::into_vec));
                MasterPayload::FitsMono {
                    pedestal,
                    flat_inv_gain: self.final_plane_flat,
                    cosmetic: cosmetic_map,
                }
            }
            FrameDomain::LinearRgb => {
                let dark = self.lin_dark.map(LinearAccumulator::into_vec);
                let cosmetic_map = if cosmetic && let Some(dark_buf) = dark.as_deref() {
                    let map = LinearCosmeticMap::detect(dark_buf, dims, cancel)?;
                    (!map.is_empty()).then_some(map)
                } else {
                    None
                };
                let pedestal = dark.or_else(|| self.lin_bias.map(LinearAccumulator::into_vec));
                MasterPayload::LinearRgb {
                    pedestal,
                    flat_inv_gain: self.final_lin_flat,
                    cosmetic: cosmetic_map,
                }
            }
        };
        Ok(MastersState { signature, payload })
    }
}

fn push_loaded_into(
    frame: LoadedFrame,
    plane_acc: &mut Option<RawAccumulator>,
    lin_acc: &mut Option<LinearAccumulator>,
    cancel: &AtomicBool,
) -> Result<(), CalibrationError> {
    match frame {
        LoadedFrame::RawMosaic { frame, .. } => {
            let acc = match plane_acc {
                Some(a) => a,
                None => plane_acc.insert(RawAccumulator::new(frame.width, frame.height)?),
            };
            acc.push_raw_adu(&frame.samples, cancel)
        }
        LoadedFrame::FitsBayer { frame, .. } => {
            let acc = match plane_acc {
                Some(a) => a,
                None => plane_acc.insert(RawAccumulator::new(frame.width, frame.height)?),
            };
            acc.push_plane_f32(&frame.samples, cancel)
        }
        LoadedFrame::FitsMono { frame, .. } => {
            let acc = match plane_acc {
                Some(a) => a,
                None => plane_acc.insert(RawAccumulator::new(frame.width, frame.height)?),
            };
            acc.push_plane_f32(&frame.samples, cancel)
        }
        LoadedFrame::LinearRgb { frame, .. } => {
            let acc = match lin_acc {
                Some(a) => a,
                None => lin_acc.insert(LinearAccumulator::new(frame.width, frame.height)?),
            };
            acc.push(&frame.rgb, cancel)
        }
    }
}
