//! DPM++ 2M Karras diffusion scheduler and deterministic Box-Muller latent noise sampler.

/// 2nd-order DPM++ 2M Karras scheduler (`algorithm_type = "dpmsolver++"`, `use_karras_sigmas = true`)
/// matching Stable Diffusion 1.5 / Realistic Vision V5.1 (`beta_start = 0.00085`, `beta_end = 0.012`,
/// `scaled_linear`, `num_train_timesteps = 1000`, `prediction_type = epsilon`).
///
/// Produces noticeably crisper textures and finer detail than DDIM at the same step count.
#[derive(Debug, Clone)]
pub(crate) struct DpmPlusPlus2MKarrasScheduler {
    timesteps: Vec<f32>,
    alphas: Vec<f32>,
    sigmas: Vec<f32>,
    lambdas: Vec<f32>,
    prev_model_output: Option<Vec<f32>>,
    prev_h: f32,
}

impl DpmPlusPlus2MKarrasScheduler {
    pub(crate) fn new(num_inference_steps: u32) -> Self {
        const TRAIN_STEPS: usize = 1000;
        let beta_start = 0.00085f64.sqrt();
        let beta_end = 0.012f64.sqrt();
        let mut train_sigmas = Vec::with_capacity(TRAIN_STEPS);
        let mut acc = 1.0f64;
        for i in 0..TRAIN_STEPS {
            let frac = i as f64 / (TRAIN_STEPS - 1) as f64;
            let beta = (beta_start + frac * (beta_end - beta_start)).powi(2);
            acc *= 1.0 - beta;
            let sigma = ((1.0 - acc) / acc).sqrt();
            train_sigmas.push(sigma);
        }

        let steps = (num_inference_steps as usize).clamp(1, TRAIN_STEPS);
        let sigma_min = train_sigmas[0];
        let sigma_max = train_sigmas[TRAIN_STEPS - 1];
        let rho = 7.0f64;
        let inv_rho = 1.0 / rho;
        let min_inv = sigma_min.powf(inv_rho);
        let max_inv = sigma_max.powf(inv_rho);

        let mut karras_sigmas = Vec::with_capacity(steps + 1);
        for i in 0..steps {
            let ramp = if steps == 1 {
                0.0
            } else {
                i as f64 / (steps - 1) as f64
            };
            let s = (max_inv + ramp * (min_inv - max_inv)).powf(rho);
            karras_sigmas.push(s);
        }
        karras_sigmas.push(0.0);

        // Map each Karras sigma back to its exact continuous training timestep via log-sigma search.
        let mut timesteps = Vec::with_capacity(steps);
        for &s in &karras_sigmas[..steps] {
            let t = sigma_to_timestep(s, &train_sigmas);
            timesteps.push(t as f32);
        }

        // Convert Karras noise levels s = sigma_vp / alpha_vp into Variance-Preserving
        // (alpha, sigma) with alpha^2 + sigma^2 = 1 and half-log-SNR lambda = -ln(s).
        let mut alphas = Vec::with_capacity(steps + 1);
        let mut sigmas = Vec::with_capacity(steps + 1);
        let mut lambdas = Vec::with_capacity(steps + 1);
        for &s in &karras_sigmas {
            if s <= 0.0 {
                alphas.push(1.0);
                sigmas.push(0.0);
                lambdas.push(f32::INFINITY);
            } else {
                let denom = (s * s + 1.0).sqrt();
                let a = (1.0 / denom) as f32;
                let sig = (s / denom) as f32;
                alphas.push(a);
                sigmas.push(sig);
                lambdas.push((-s.ln()) as f32);
            }
        }

        Self {
            timesteps,
            alphas,
            sigmas,
            lambdas,
            prev_model_output: None,
            prev_h: 0.0,
        }
    }

    #[cfg(feature = "onnx")]
    pub(crate) fn reset(&mut self) {
        self.prev_model_output = None;
        self.prev_h = 0.0;
    }

    pub(crate) fn timesteps(&self) -> &[f32] {
        &self.timesteps
    }

    /// Performs one DPM++ 2M step (1st-order on step 0, 2nd-order multistep thereafter, exact
    /// clean-data projection on the final step where `sigma_next == 0`).
    pub(crate) fn step(&mut self, sample: &mut [f32], noise_pred: &[f32], step_index: usize) {
        let alpha_t = self.alphas[step_index];
        let sigma_t = self.sigmas[step_index];
        let alpha_next = self.alphas[step_index + 1];
        let sigma_next = self.sigmas[step_index + 1];

        // Predicted clean latent x0 = (x - sigma_t * eps) / alpha_t
        let inv_alpha_t = 1.0 / alpha_t.max(1e-6);
        let x0_pred: Vec<f32> = sample
            .iter()
            .zip(noise_pred.iter())
            .map(|(&x, &eps)| (x - sigma_t * eps) * inv_alpha_t)
            .collect();

        if sigma_next <= 1e-7 || step_index + 1 >= self.timesteps.len() {
            sample.copy_from_slice(&x0_pred);
            self.prev_model_output = Some(x0_pred);
            return;
        }

        let h = self.lambdas[step_index + 1] - self.lambdas[step_index];
        let sigma_ratio = sigma_next / sigma_t.max(1e-6);
        let exp_neg_h_minus_1 = (-h).exp() - 1.0;

        if let Some(prev_d) = &self.prev_model_output
            && self.prev_h > 1e-6
        {
            let r = self.prev_h / h.max(1e-6);
            let c1 = 1.0 + 0.5 / r;
            let c2 = 0.5 / r;
            for ((x, &d_cur), &d_prev) in sample.iter_mut().zip(x0_pred.iter()).zip(prev_d.iter()) {
                let d_bar = c1 * d_cur - c2 * d_prev;
                *x = sigma_ratio * (*x) - alpha_next * exp_neg_h_minus_1 * d_bar;
            }
        } else {
            for (x, &d_cur) in sample.iter_mut().zip(x0_pred.iter()) {
                *x = sigma_ratio * (*x) - alpha_next * exp_neg_h_minus_1 * d_cur;
            }
        }

        self.prev_model_output = Some(x0_pred);
        self.prev_h = h;
    }
}

fn sigma_to_timestep(sigma: f64, train_sigmas: &[f64]) -> f64 {
    let log_s = sigma.max(1e-8).ln();
    let idx = train_sigmas.partition_point(|&v| v < sigma);
    if idx == 0 {
        return 0.0;
    }
    if idx >= train_sigmas.len() {
        return (train_sigmas.len() - 1) as f64;
    }
    let lo = train_sigmas[idx - 1].max(1e-8).ln();
    let hi = train_sigmas[idx].max(1e-8).ln();
    let w = ((log_s - lo) / (hi - lo).max(1e-8)).clamp(0.0, 1.0);
    (idx - 1) as f64 + w
}

/// Deterministic SplitMix64 + Box-Muller standard normal `N(0, 1)` latent sampler.
pub(super) fn sample_standard_normal(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut next_u64 = || -> u64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut next_unit = || -> f64 {
        // Uniform in (1e-12, 1.0)
        let bits = next_u64() >> 11;
        ((bits as f64) / ((1u64 << 53) as f64)).max(1e-12)
    };

    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        let u1 = next_unit();
        let u2 = next_unit();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f64::consts::TAU * u2;
        out.push((r * theta.cos()) as f32);
        if out.len() < len {
            out.push((r * theta.sin()) as f32);
        }
    }
    out
}
