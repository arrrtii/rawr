//! Data-dependent local model for Personal Editing Intelligence.
//!
//! Learns how a photographer's Develop slider edits adapt to pre-edit image conditions
//! using standardized L2-regularized Ridge Regression (solved via Cholesky factorization)
//! combined with Gaussian RBF local residual smoothing over stored training exemplars.

use super::features::{FEATURE_DIM, ImageConditions};
use super::recipe_map::{
    ProfileControls, SliderDiff, T_BLACKS, T_CONTRAST, T_EXPOSURE, T_TEMPERATURE, TARGET_DIM,
    apply_targets_to_recipe, build_extra_notes, build_slider_diffs, finite_or, target_bounds,
    target_envelope_pad, target_neutral,
};
use crate::i18n::tr;
use rawr_core::{CameraProfileId, EditRecipe, ToneMapper};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

pub(super) const MIN_TRAINING_SAMPLES: usize = 2;
pub(super) const MAX_EXEMPLARS: usize = 128;

/// Single learned training example linking pre-edit image conditions to edited Develop sliders.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct TrainingExemplar {
    pub source_name: String,
    pub source_hash: u64,
    pub features: [f32; FEATURE_DIM],
    pub targets: Vec<f32>,
    #[serde(default)]
    pub residuals: Vec<f32>,
    #[serde(default)]
    pub camera_model: Option<String>,
    #[serde(default)]
    pub camera_profile: CameraProfileId,
    #[serde(default)]
    pub tone_mapper: ToneMapper,
    #[serde(default)]
    pub bw_enabled: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub(super) struct TrainingStats {
    pub sample_count: usize,
    pub active_feature_count: usize,
    pub camera_models: Vec<String>,
    pub exposure_mae: f32,
    pub temperature_mae: f32,
    pub tone_mae: f32,
}

/// Learned condition-adaptive Ridge + RBF local residual model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct StyleModel {
    pub feature_mean: [f32; FEATURE_DIM],
    /// `0.0` marks a feature that was constant during training (ignored in standardization/distance).
    pub feature_std: [f32; FEATURE_DIM],
    pub target_mean: Vec<f32>,
    pub target_min: Vec<f32>,
    pub target_max: Vec<f32>,
    pub ridge_weights: Vec<[f32; FEATURE_DIM]>,
    pub bandwidth: f32,
    pub exemplars: Vec<TrainingExemplar>,
    pub learned_camera_profile: Option<CameraProfileId>,
    pub learned_tone_mapper: Option<ToneMapper>,
    pub learned_bw_enabled: bool,
    pub stats: TrainingStats,
}

pub(super) struct StylePrediction {
    pub targets: [f32; TARGET_DIM],
    pub baseline: [f32; TARGET_DIM],
    pub confidence: f32,
    pub nearest_exemplars: Vec<(String, f32)>,
    pub out_of_distribution: bool,
    pub camera_profile: Option<CameraProfileId>,
    pub tone_mapper: Option<ToneMapper>,
    pub bw_enabled: Option<bool>,
}

impl StyleModel {
    pub(super) fn fit(mut exemplars: Vec<TrainingExemplar>) -> Result<Self, String> {
        if exemplars.len() < MIN_TRAINING_SAMPLES {
            return Err(tr_format!(
                "Need at least {0} edited photos to learn an adaptive style profile (found {1}).",
                MIN_TRAINING_SAMPLES,
                exemplars.len()
            ));
        }
        if exemplars.len() > MAX_EXEMPLARS {
            let drop_n = exemplars.len() - MAX_EXEMPLARS;
            exemplars.drain(0..drop_n);
        }
        for ex in &exemplars {
            if ex.targets.len() != TARGET_DIM
                || !ex.features.iter().all(|v| v.is_finite())
                || !ex.targets.iter().all(|v| v.is_finite())
            {
                return Err(tr("Training data contains invalid or non-finite values.").to_owned());
            }
        }

        let n = exemplars.len();
        let n_f = n as f64;
        let (feature_mean, feature_std, active_dims) = compute_feature_stats(&exemplars);
        let z_rows: Vec<[f64; FEATURE_DIM]> = exemplars
            .iter()
            .map(|ex| standardize_f64(&ex.features, &feature_mean, &feature_std))
            .collect();
        let (target_mean, target_min, target_max) = compute_target_stats(&exemplars);
        let (ridge_weights, leverages) = solve_ridge_regression(
            &exemplars,
            &z_rows,
            &active_dims,
            &target_mean,
            &target_min,
            &target_max,
        );

        let (exposure_mae, temperature_mae, tone_mae) = compute_residuals_and_loocv(
            &mut exemplars,
            &z_rows,
            &target_mean,
            &ridge_weights,
            &leverages,
        );
        let bandwidth = estimate_bandwidth(&z_rows, &active_dims);
        let (learned_camera_profile, learned_tone_mapper, learned_bw_enabled) =
            learn_discrete_traits(&exemplars);

        let camera_models: Vec<String> = exemplars
            .iter()
            .filter_map(|e| e.camera_model.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();

        let stats = TrainingStats {
            sample_count: n,
            active_feature_count: active_dims.len(),
            camera_models,
            exposure_mae: (exposure_mae / n_f) as f32,
            temperature_mae: (temperature_mae / n_f) as f32,
            tone_mae: (tone_mae / (n_f * 5.0)) as f32,
        };

        Ok(Self {
            feature_mean: feature_mean.map(|v| v as f32),
            feature_std: feature_std.map(|v| v as f32),
            target_mean: target_mean.into_iter().map(|v| v as f32).collect(),
            target_min,
            target_max,
            ridge_weights,
            bandwidth,
            exemplars,
            learned_camera_profile,
            learned_tone_mapper,
            learned_bw_enabled,
            stats,
        })
    }

    pub(super) fn validate(&self) -> Result<(), String> {
        if self.target_mean.len() != TARGET_DIM
            || self.target_min.len() != TARGET_DIM
            || self.target_max.len() != TARGET_DIM
            || self.ridge_weights.len() != TARGET_DIM
        {
            return Err(tr("Profile model dimensions do not match this RAWr version.").to_owned());
        }
        if self.exemplars.len() < MIN_TRAINING_SAMPLES || self.exemplars.len() > MAX_EXEMPLARS {
            return Err(tr("Profile exemplar count is out of valid bounds.").to_owned());
        }
        if !self.bandwidth.is_finite() || self.bandwidth <= 0.0 {
            return Err(tr("Profile kernel bandwidth is invalid.").to_owned());
        }
        let all_finite = self.feature_mean.iter().all(|v| v.is_finite())
            && self.feature_std.iter().all(|&v| v.is_finite() && v >= 0.0)
            && self.target_mean.iter().all(|v| v.is_finite())
            && self.target_min.iter().all(|v| v.is_finite())
            && self.target_max.iter().all(|v| v.is_finite())
            && self
                .ridge_weights
                .iter()
                .all(|row| row.iter().all(|v| v.is_finite()));
        if !all_finite {
            return Err(tr("Profile model contains non-finite numeric weights.").to_owned());
        }
        for ex in &self.exemplars {
            if ex.targets.len() != TARGET_DIM
                || ex.residuals.len() != TARGET_DIM
                || !ex.features.iter().all(|v| v.is_finite())
                || !ex.targets.iter().all(|v| v.is_finite())
                || !ex.residuals.iter().all(|v| v.is_finite())
            {
                return Err(tr("Profile training exemplar data is corrupted.").to_owned());
            }
        }
        Ok(())
    }

    pub(super) fn predict(
        &self,
        cond: &ImageConditions,
        controls: &ProfileControls,
    ) -> StylePrediction {
        let mut z_safe = [0.0f64; FEATURE_DIM];
        let mut active_count = 0usize;
        for d in 0..FEATURE_DIM {
            let sd = f64::from(self.feature_std[d]);
            if sd > 1e-5 {
                let raw_z = (f64::from(cond.values[d]) - f64::from(self.feature_mean[d])) / sd;
                z_safe[d] = 3.0 * (raw_z / 3.0).tanh();
                active_count += 1;
            }
        }

        let inv_2h2 = 1.0 / (2.0 * f64::from(self.bandwidth.max(0.25)).powi(2));
        let mut weights = Vec::with_capacity(self.exemplars.len());
        let mut weight_sum = 0.0f64;
        let mut max_sim = 0.0f64;
        let mut ranked: Vec<(String, f32)> = Vec::with_capacity(self.exemplars.len());

        for ex in &self.exemplars {
            let sim = if active_count == 0 {
                1.0
            } else {
                let mut dist2 = 0.0f64;
                for d in 0..FEATURE_DIM {
                    let sd = f64::from(self.feature_std[d]);
                    if sd > 1e-5 {
                        let ex_z =
                            (f64::from(ex.features[d]) - f64::from(self.feature_mean[d])) / sd;
                        let diff = z_safe[d] - ex_z;
                        dist2 += diff * diff;
                    }
                }
                (-(dist2 / active_count as f64) * inv_2h2).exp()
            };
            weights.push(sim);
            weight_sum += sim;
            max_sim = max_sim.max(sim);
            ranked.push((ex.source_name.clone(), sim as f32));
        }
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        ranked.truncate(3);

        let adaptivity = finite_or(controls.adaptivity, 1.0).clamp(0.0, 1.0);
        let strength = finite_or(controls.strength, 1.0).clamp(0.0, 1.5);
        let mut baseline = [0.0f32; TARGET_DIM];
        let mut targets = [0.0f32; TARGET_DIM];

        for t in 0..TARGET_DIM {
            let neutral = target_neutral(t);
            let mean = self.target_mean[t];
            let min_obs = self.target_min[t];
            let max_obs = self.target_max[t];
            let (dom_lo, dom_hi) = target_bounds(t);

            let touched = (max_obs - min_obs).abs() > 1e-4 || (mean - neutral).abs() > 1e-4;
            let raw_adaptive = if !touched {
                neutral
            } else {
                let mut linear = f64::from(mean);
                for (d, &w) in self.ridge_weights[t].iter().enumerate() {
                    linear += f64::from(w) * z_safe[d];
                }
                let local_num: f64 = self
                    .exemplars
                    .iter()
                    .zip(&weights)
                    .map(|(ex, &k)| k * f64::from(ex.residuals[t]))
                    .sum();
                let combined = (linear + local_num / (0.6 + weight_sum)) as f32;
                let span = (max_obs - min_obs).max(0.0);
                let pad = 0.35 * span + target_envelope_pad(t);
                let env_lo = (min_obs - pad).max(dom_lo);
                let env_hi = (max_obs + pad).min(dom_hi);
                finite_or(combined, mean).clamp(env_lo, env_hi)
            };

            let blended_adapt = mean + adaptivity * (raw_adaptive - mean);
            let bias = controls.bias.offset_for(t);
            baseline[t] = finite_or(
                (neutral + (mean - neutral) * strength + bias).clamp(dom_lo, dom_hi),
                neutral,
            );
            targets[t] = finite_or(
                (neutral + (blended_adapt - neutral) * strength + bias).clamp(dom_lo, dom_hi),
                neutral,
            );
        }

        let n_f = self.exemplars.len() as f32;
        let maturity = n_f / (n_f + 4.0);
        let confidence = ((max_sim as f32) * (0.45 + 0.55 * maturity)).clamp(0.0, 1.0);

        StylePrediction {
            targets,
            baseline,
            confidence,
            nearest_exemplars: ranked,
            out_of_distribution: active_count > 0 && max_sim < 0.25,
            camera_profile: self.learned_camera_profile,
            tone_mapper: self.learned_tone_mapper,
            bw_enabled: self.learned_bw_enabled.then_some(true),
        }
    }
}

impl StylePrediction {
    /// Only global values are displayed. Avoid copying potentially large mask and depth
    /// buffers on each UI frame. Apply still starts with the complete original recipe.
    pub(super) fn slider_preview(
        &self,
        base: &EditRecipe,
        controls: &ProfileControls,
    ) -> (EditRecipe, usize) {
        let globals = EditRecipe {
            camera_profile: base.camera_profile,
            tone_mapper: base.tone_mapper,
            temperature: base.temperature,
            tint: base.tint,
            exposure: base.exposure,
            contrast: base.contrast,
            highlights: base.highlights,
            shadows: base.shadows,
            whites: base.whites,
            blacks: base.blacks,
            clarity: base.clarity,
            texture: base.texture,
            dehaze: base.dehaze,
            vibrance: base.vibrance,
            saturation: base.saturation,
            tone_curve: base.tone_curve.clone(),
            hsl: base.hsl.clone(),
            color_grading: base.color_grading.clone(),
            bw: base.bw.clone(),
            detail: base.detail.clone(),
            effects: base.effects.clone(),
            ..Default::default()
        };
        self.apply_to_recipe(&globals, controls)
    }

    pub(super) fn apply_to_recipe(
        &self,
        base: &EditRecipe,
        controls: &ProfileControls,
    ) -> (EditRecipe, usize) {
        apply_targets_to_recipe(
            base,
            &self.targets,
            (self.camera_profile, self.tone_mapper, self.bw_enabled),
            controls,
        )
    }

    pub(super) fn slider_diffs(
        &self,
        current: &EditRecipe,
        proposed: &EditRecipe,
    ) -> Vec<SliderDiff> {
        build_slider_diffs(&self.targets, &self.baseline, current, proposed)
    }

    pub(super) fn extra_notes(
        &self,
        current: &EditRecipe,
        proposed: &EditRecipe,
        controls: &ProfileControls,
    ) -> Vec<String> {
        build_extra_notes(current, proposed, controls)
    }
}

fn compute_feature_stats(
    exemplars: &[TrainingExemplar],
) -> ([f64; FEATURE_DIM], [f64; FEATURE_DIM], Vec<usize>) {
    let n_f = exemplars.len() as f64;
    let mut mean = [0.0f64; FEATURE_DIM];
    for ex in exemplars {
        for (d, &v) in ex.features.iter().enumerate() {
            mean[d] += f64::from(v);
        }
    }
    for m in &mut mean {
        *m /= n_f;
    }
    let mut std = [0.0f64; FEATURE_DIM];
    for ex in exemplars {
        for (d, &v) in ex.features.iter().enumerate() {
            let diff = f64::from(v) - mean[d];
            std[d] += diff * diff;
        }
    }
    let mut active_dims = Vec::with_capacity(FEATURE_DIM);
    for (d, s) in std.iter_mut().enumerate() {
        let sd = (*s / n_f).sqrt();
        if sd > 1e-4 {
            *s = sd;
            active_dims.push(d);
        } else {
            *s = 0.0;
        }
    }
    (mean, std, active_dims)
}

fn compute_target_stats(exemplars: &[TrainingExemplar]) -> (Vec<f64>, Vec<f32>, Vec<f32>) {
    let n_f = exemplars.len() as f64;
    let mut mean = vec![0.0f64; TARGET_DIM];
    let mut min_v = vec![f32::INFINITY; TARGET_DIM];
    let mut max_v = vec![f32::NEG_INFINITY; TARGET_DIM];
    for ex in exemplars {
        for (t, &y) in ex.targets.iter().enumerate() {
            mean[t] += f64::from(y);
            min_v[t] = min_v[t].min(y);
            max_v[t] = max_v[t].max(y);
        }
    }
    for m in &mut mean {
        *m /= n_f;
    }
    (mean, min_v, max_v)
}

fn solve_ridge_regression(
    exemplars: &[TrainingExemplar],
    z_rows: &[[f64; FEATURE_DIM]],
    active_dims: &[usize],
    target_mean: &[f64],
    target_min: &[f32],
    target_max: &[f32],
) -> (Vec<[f32; FEATURE_DIM]>, Vec<f64>) {
    let n = exemplars.len();
    let mut weights = vec![[0.0f32; FEATURE_DIM]; TARGET_DIM];
    let mut leverages = vec![0.0f64; n];
    if active_dims.is_empty() {
        return (weights, leverages);
    }

    let k = active_dims.len();
    let lambda = 0.35 * (n as f64).powf(0.35);
    let mut xtx = vec![0.0f64; k * k];
    for z in z_rows {
        for (a, &da) in active_dims.iter().enumerate() {
            let za = z[da];
            for (b, &db) in active_dims.iter().enumerate() {
                xtx[a * k + b] += za * z[db];
            }
        }
    }
    for a in 0..k {
        xtx[a * k + a] += lambda;
    }
    let Some(chol) = cholesky_decompose(&xtx, k) else {
        return (weights, leverages);
    };

    let mut rhs = vec![0.0f64; k];
    for (t, w_row) in weights.iter_mut().enumerate() {
        if (target_max[t] - target_min[t]).abs() < 1e-5 {
            continue;
        }
        rhs.fill(0.0);
        let mean_t = target_mean[t];
        for (i, ex) in exemplars.iter().enumerate() {
            let yc = f64::from(ex.targets[t]) - mean_t;
            for (a, &da) in active_dims.iter().enumerate() {
                rhs[a] += z_rows[i][da] * yc;
            }
        }
        let sol = cholesky_solve(&chol, k, &rhs);
        for (a, &da) in active_dims.iter().enumerate() {
            w_row[da] = finite_or(sol[a] as f32, 0.0);
        }
    }
    for (i, z) in z_rows.iter().enumerate() {
        for (a, &da) in active_dims.iter().enumerate() {
            rhs[a] = z[da];
        }
        let v = cholesky_solve(&chol, k, &rhs);
        let h_ii: f64 = active_dims
            .iter()
            .enumerate()
            .map(|(a, &da)| z[da] * v[a])
            .sum();
        leverages[i] = h_ii.clamp(0.0, 0.95);
    }
    (weights, leverages)
}

fn compute_residuals_and_loocv(
    exemplars: &mut [TrainingExemplar],
    z_rows: &[[f64; FEATURE_DIM]],
    target_mean: &[f64],
    ridge_weights: &[[f32; FEATURE_DIM]],
    leverages: &[f64],
) -> (f64, f64, f64) {
    let n_f = exemplars.len() as f64;
    let mut exp_err = 0.0f64;
    let mut temp_err = 0.0f64;
    let mut tone_err = 0.0f64;
    for (i, ex) in exemplars.iter_mut().enumerate() {
        let z = &z_rows[i];
        let mut resid = vec![0.0f32; TARGET_DIM];
        let loo_denom = (1.0 - leverages[i] - 1.0 / n_f).max(0.20);
        for (t, r_slot) in resid.iter_mut().enumerate() {
            let mut pred = target_mean[t];
            for (d, &w) in ridge_weights[t].iter().enumerate() {
                pred += f64::from(w) * z[d];
            }
            let diff = f64::from(ex.targets[t]) - pred;
            *r_slot = finite_or(diff as f32, 0.0);
            let loo = (diff / loo_denom).abs();
            if t == T_EXPOSURE {
                exp_err += loo;
            } else if t == T_TEMPERATURE {
                temp_err += loo;
            } else if (T_CONTRAST..=T_BLACKS).contains(&t) {
                tone_err += loo;
            }
        }
        ex.residuals = resid;
    }
    (exp_err, temp_err, tone_err)
}

fn standardize_f64(
    x: &[f32; FEATURE_DIM],
    mean: &[f64; FEATURE_DIM],
    std: &[f64; FEATURE_DIM],
) -> [f64; FEATURE_DIM] {
    let mut out = [0.0f64; FEATURE_DIM];
    for d in 0..FEATURE_DIM {
        if std[d] > 1e-5 {
            out[d] = (f64::from(x[d]) - mean[d]) / std[d];
        }
    }
    out
}

fn cholesky_decompose(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-12 {
                    return None;
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    Some(l)
}

fn cholesky_solve(l: &[f64], n: usize, b: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0f64; n];
    for i in 0..n {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[i * n + k] * y[k];
        }
        y[i] = sum / l[i * n + i];
    }
    let mut x = vec![0.0f64; n];
    for i in (0..n).rev() {
        let mut sum = y[i];
        for k in (i + 1)..n {
            sum -= l[k * n + i] * x[k];
        }
        x[i] = sum / l[i * n + i];
    }
    x
}

fn estimate_bandwidth(z_rows: &[[f64; FEATURE_DIM]], active_dims: &[usize]) -> f32 {
    if active_dims.is_empty() || z_rows.len() < 2 {
        return 1.25;
    }
    let inv_k = 1.0 / active_dims.len() as f64;
    let mut dists = Vec::with_capacity(z_rows.len() * z_rows.len() / 2);
    for i in 0..z_rows.len() {
        for j in (i + 1)..z_rows.len() {
            let d2: f64 = active_dims
                .iter()
                .map(|&d| {
                    let diff = z_rows[i][d] - z_rows[j][d];
                    diff * diff
                })
                .sum::<f64>()
                * inv_k;
            if d2 > 1e-6 {
                dists.push(d2);
            }
        }
    }
    if dists.is_empty() {
        return 1.25;
    }
    dists.sort_by(f64::total_cmp);
    (dists[dists.len() / 2].sqrt() as f32).clamp(0.65, 2.5)
}

fn learn_discrete_traits(
    exemplars: &[TrainingExemplar],
) -> (Option<CameraProfileId>, Option<ToneMapper>, bool) {
    let n = exemplars.len();
    let bw_enabled = exemplars.iter().filter(|e| e.bw_enabled).count() * 5 >= n * 4;
    let mut cp_counts: Vec<(CameraProfileId, usize)> = Vec::new();
    let mut tm_counts: Vec<(ToneMapper, usize)> = Vec::new();
    for ex in exemplars {
        if let Some((_, c)) = cp_counts
            .iter_mut()
            .find(|(id, _)| *id == ex.camera_profile)
        {
            *c += 1;
        } else {
            cp_counts.push((ex.camera_profile, 1));
        }
        if let Some((_, c)) = tm_counts.iter_mut().find(|(id, _)| *id == ex.tone_mapper) {
            *c += 1;
        } else {
            tm_counts.push((ex.tone_mapper, 1));
        }
    }
    let camera_profile = cp_counts
        .into_iter()
        .max_by_key(|(_, c)| *c)
        .filter(|(id, c)| *id != CameraProfileId::default() && *c * 5 >= n * 3)
        .map(|(id, _)| id);
    let tone_mapper = tm_counts
        .into_iter()
        .max_by_key(|(_, c)| *c)
        .filter(|(id, c)| *id != ToneMapper::default() && *c * 5 >= n * 3)
        .map(|(id, _)| id);
    (camera_profile, tone_mapper, bw_enabled)
}
