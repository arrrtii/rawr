//! Compact per-pixel sorted luminance cluster sketch for one-pass robust
//! high/low rejection. Memory is fixed at 100 bytes per pixel (`BINS = 5`),
//! independent of sequence length up to 1024 frames.

use rawr_color::REC2020_TO_XYZ_D65;

/// Fixed cluster count per pixel: enough to keep low outliers, high outliers,
/// and core distribution bins separated across the clipping boundaries.
pub(super) const BINS: usize = 5;

const MAX_BINS_PUSH: usize = BINS + 1;
const MAX_EXPANDED: usize = MAX_BINS_PUSH * 2;
const REC2020_Y: [f32; 3] = REC2020_TO_XYZ_D65.0[1];
const MAD_TO_SIGMA: f64 = 1.4826;
const WINSOR_SIGMA_SCALE: f64 = 1.134;
const NORMAL_QUARTILE: f64 = 0.674_489_75;
const UNIFORM_QUARTILE: f64 = 0.866_025_4;
const MIN_SAFE_WEIGHT: f32 = 1e-30;
const MAX_FINITE_M2_U16: u32 = 0xFEFF;
const CROSS_ZONE_PENALTY: f64 = 1e9;
const MAX_CLIP_ITERS: usize = 5;
const WINSOR_ITERS: usize = 3;

#[inline]
pub(super) fn signed_luminance_f64(rgb: [f32; 3]) -> f64 {
    f64::from(REC2020_Y[0]) * f64::from(rgb[0])
        + f64::from(REC2020_Y[1]) * f64::from(rgb[1])
        + f64::from(REC2020_Y[2]) * f64::from(rgb[2])
}

/// Encodes a non-negative variance sum (`m2 >= 0`) as the rounded top 16 bits
/// of an IEEE-754 `f32` (8-bit exponent + 8-bit mantissa across `1e-38..3e38`).
#[inline]
pub(super) fn encode_m2(value: f64) -> u16 {
    if !value.is_finite() || value <= 0.0 {
        return 0;
    }
    let clamped = value.min(f64::from(f32::MAX)) as f32;
    let bits = clamped.to_bits();
    (bits.saturating_add(0x4000) >> 15).min(MAX_FINITE_M2_U16) as u16
}

/// Decodes a `u16` variance sum produced by [`encode_m2`].
#[inline]
pub(super) fn decode_m2(encoded: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(encoded) << 15))
}

#[derive(Clone, Copy, Default)]
struct Bin {
    rgb_wsum: [f32; 3],
    w_sum: f32,
    m2: f64,
    count: u16,
}

impl Bin {
    #[inline]
    fn lum(&self) -> f64 {
        let w = f64::from(self.w_sum);
        if w > 0.0 {
            signed_luminance_f64(self.rgb_wsum) / w
        } else {
            0.0
        }
    }
}

/// Per-pixel result of robust integration.
#[derive(Clone, Copy)]
pub(super) struct PixelOutcome {
    pub rgb: [f32; 3],
    pub high: u16,
    pub low: u16,
    pub coverage: u16,
}

/// Compact 100-byte per-pixel state holding up to [`BINS`] luminance-sorted
/// weighted RGB clusters (`count[i] == 0` marks unused trailing slots).
#[derive(Clone, Copy, Default)]
pub(super) struct RobustPixel {
    rgb_wsum: [[f32; 3]; BINS],
    w_sum: [f32; BINS],
    m2: [u16; BINS],
    count: [u16; BINS],
}

const _: () = assert!(std::mem::size_of::<RobustPixel>() == 100);

impl RobustPixel {
    #[inline]
    fn len(&self) -> usize {
        let mut n = 0;
        while n < BINS && self.count[n] > 0 {
            n += 1;
        }
        n
    }

    #[inline]
    fn load_bin(&self, idx: usize) -> Bin {
        Bin {
            rgb_wsum: self.rgb_wsum[idx],
            w_sum: self.w_sum[idx],
            m2: decode_m2(self.m2[idx]),
            count: self.count[idx],
        }
    }

    #[inline]
    fn store_bin(&mut self, idx: usize, bin: Bin) {
        self.rgb_wsum[idx] = bin.rgb_wsum;
        self.w_sum[idx] = bin.w_sum;
        self.m2[idx] = encode_m2(bin.m2);
        self.count[idx] = bin.count;
    }

    #[inline]
    fn swap_bins(&mut self, a: usize, b: usize) {
        self.rgb_wsum.swap(a, b);
        self.w_sum.swap(a, b);
        self.m2.swap(a, b);
        self.count.swap(a, b);
    }

    #[inline]
    fn lum_at(&self, idx: usize) -> f64 {
        signed_luminance_f64(self.rgb_wsum[idx]) / f64::from(self.w_sum[idx])
    }

    /// Rescales all accumulated weights in this pixel while preserving exact
    /// per-bin RGB means and ensuring non-empty bins never underflow to zero.
    pub(super) fn rescale_weights(&mut self, factor: f64) {
        let k = self.len();
        for i in 0..k {
            let old_w = f64::from(self.w_sum[i]);
            let scaled_w = old_w * factor;
            if scaled_w >= f64::from(MIN_SAFE_WEIGHT) && scaled_w.is_finite() {
                let rgb = self.rgb_wsum[i].map(|c| (f64::from(c) * factor) as f32);
                if rgb.iter().all(|v| v.is_finite()) {
                    self.rgb_wsum[i] = rgb;
                    self.w_sum[i] = scaled_w as f32;
                    continue;
                }
            }
            if old_w > 0.0 {
                let ratio = f64::from(MIN_SAFE_WEIGHT) / old_w;
                self.rgb_wsum[i] = self.rgb_wsum[i].map(|c| (f64::from(c) * ratio) as f32);
                self.w_sum[i] = MIN_SAFE_WEIGHT;
            }
        }
    }

    /// Inserts one normalized RGB sample with positive weight `w`.
    pub(super) fn push(&mut self, rgb: [f32; 3], w: f32, noise: f64, sigma: f64) {
        let w_rgb = [rgb[0] * w, rgb[1] * w, rgb[2] * w];
        let y_new = signed_luminance_f64(rgb);
        if !w_rgb.iter().all(|v| v.is_finite()) || !y_new.is_finite() {
            return;
        }
        let k = self.len();

        if k == BINS && self.try_merge_exact(w_rgb, w, y_new) {
            return;
        }
        let new_bin = Bin {
            rgb_wsum: w_rgb,
            w_sum: w,
            m2: 0.0,
            count: 1,
        };
        if k < BINS {
            self.insert_under_capacity(k, new_bin, y_new);
            return;
        }
        self.insert_and_compress(new_bin, y_new, noise, sigma);
    }

    fn try_merge_exact(&mut self, w_rgb: [f32; 3], w: f32, y_new: f64) -> bool {
        for i in 0..BINS {
            if self.lum_at(i) == y_new {
                let new_w = self.w_sum[i] + w;
                let new_rgb = std::array::from_fn(|c| self.rgb_wsum[i][c] + w_rgb[c]);
                if new_w.is_finite() && new_rgb.iter().all(|v| v.is_finite()) {
                    self.rgb_wsum[i] = new_rgb;
                    self.w_sum[i] = new_w;
                    self.count[i] = self.count[i].saturating_add(1);
                    self.fix_order(i, BINS);
                }
                return true;
            }
        }
        false
    }

    fn insert_under_capacity(&mut self, k: usize, new_bin: Bin, y_new: f64) {
        let mut pos = k;
        for i in 0..k {
            if y_new < self.lum_at(i) {
                pos = i;
                break;
            }
        }
        for i in (pos..k).rev() {
            self.rgb_wsum[i + 1] = self.rgb_wsum[i];
            self.w_sum[i + 1] = self.w_sum[i];
            self.m2[i + 1] = self.m2[i];
            self.count[i + 1] = self.count[i];
        }
        self.store_bin(pos, new_bin);
    }

    fn insert_and_compress(&mut self, new_bin: Bin, y_new: f64, noise: f64, sigma: f64) {
        let mut work = [Bin::default(); MAX_BINS_PUSH];
        let mut ys = [0.0f64; MAX_BINS_PUSH];
        let mut inserted = false;
        let mut out = 0;
        for i in 0..BINS {
            let bin = self.load_bin(i);
            let yi = bin.lum();
            if !inserted && y_new < yi {
                work[out] = new_bin;
                ys[out] = y_new;
                out += 1;
                inserted = true;
            }
            work[out] = bin;
            ys[out] = yi;
            out += 1;
        }
        if !inserted {
            work[out] = new_bin;
            ys[out] = y_new;
        }

        let merge_idx = select_merge_pair(&work, &ys, noise, sigma);
        let merged = merge_bins(
            work[merge_idx],
            ys[merge_idx],
            work[merge_idx + 1],
            ys[merge_idx + 1],
        );

        let mut dst = 0;
        for (src, &bin) in work.iter().enumerate() {
            if src == merge_idx {
                self.store_bin(dst, merged);
                dst += 1;
            } else if src != merge_idx + 1 {
                self.store_bin(dst, bin);
                dst += 1;
            }
        }
        self.fix_order(merge_idx, BINS);
    }

    #[inline]
    fn fix_order(&mut self, mut idx: usize, len: usize) {
        while idx > 0 && self.lum_at(idx) < self.lum_at(idx - 1) {
            self.swap_bins(idx, idx - 1);
            idx -= 1;
        }
        while idx + 1 < len && self.lum_at(idx) > self.lum_at(idx + 1) {
            self.swap_bins(idx, idx + 1);
            idx += 1;
        }
    }

    /// Runs iterative Winsorized sigma clipping on the pixel's sorted clusters
    /// and returns the weighted mean of accepted samples plus rejection maps.
    pub(super) fn finish(self, base: [f32; 3], noise: f64, sigma: f64) -> PixelOutcome {
        let k = self.len();
        if k == 0 {
            return PixelOutcome {
                rgb: base,
                high: 0,
                low: 0,
                coverage: 0,
            };
        }

        let mut bins = [Bin::default(); BINS];
        let mut ys = [0.0f64; BINS];
        let mut total = 0u32;
        for i in 0..k {
            bins[i] = self.load_bin(i);
            ys[i] = bins[i].lum();
            total += u32::from(bins[i].count);
        }

        if total < 3 {
            return accept_all(&bins[..k], base, total as u16);
        }

        let mut active = [false; BINS];
        active[..k].fill(true);

        let mut lo = f64::NEG_INFINITY;
        let mut hi = f64::INFINITY;
        let mut have_bounds = false;

        for _ in 0..MAX_CLIP_ITERS {
            let mut active_bins = [Bin::default(); BINS];
            let mut active_ys = [0.0f64; BINS];
            let mut active_len = 0;
            let mut active_total = 0u32;
            for i in 0..k {
                if active[i] {
                    active_bins[active_len] = bins[i];
                    active_ys[active_len] = ys[i];
                    active_len += 1;
                    active_total += u32::from(bins[i].count);
                }
            }
            if active_total < 3 {
                break;
            }

            let (med, scale) = median_and_scale(
                &active_bins[..active_len],
                &active_ys[..active_len],
                noise,
                true,
            );
            lo = med - sigma * scale;
            hi = med + sigma * scale;
            have_bounds = true;

            let mut next_active = [false; BINS];
            let mut next_total = 0u32;
            for i in 0..k {
                if ys[i] >= lo && ys[i] <= hi {
                    next_active[i] = true;
                    next_total += u32::from(bins[i].count);
                }
            }
            if next_total == 0 || next_active == active {
                break;
            }
            active = next_active;
        }

        if !have_bounds {
            return accept_all(&bins[..k], base, total as u16);
        }

        let mut high = 0u16;
        let mut low = 0u16;
        let mut coverage = 0u16;
        let mut rgb_wsum = [0.0f64; 3];
        let mut w_sum = 0.0f64;

        for i in 0..k {
            if ys[i] > hi {
                high = high.saturating_add(bins[i].count);
            } else if ys[i] < lo {
                low = low.saturating_add(bins[i].count);
            } else {
                coverage = coverage.saturating_add(bins[i].count);
                rgb_wsum[0] += f64::from(bins[i].rgb_wsum[0]);
                rgb_wsum[1] += f64::from(bins[i].rgb_wsum[1]);
                rgb_wsum[2] += f64::from(bins[i].rgb_wsum[2]);
                w_sum += f64::from(bins[i].w_sum);
            }
        }

        if coverage == 0 || !(w_sum > 0.0 && w_sum.is_finite()) {
            return accept_all(&bins[..k], base, total as u16);
        }

        PixelOutcome {
            rgb: [
                (rgb_wsum[0] / w_sum) as f32,
                (rgb_wsum[1] / w_sum) as f32,
                (rgb_wsum[2] / w_sum) as f32,
            ],
            high,
            low,
            coverage,
        }
    }
}

fn accept_all(bins: &[Bin], base: [f32; 3], total: u16) -> PixelOutcome {
    let mut rgb_wsum = [0.0f64; 3];
    let mut w_sum = 0.0f64;
    for bin in bins {
        rgb_wsum[0] += f64::from(bin.rgb_wsum[0]);
        rgb_wsum[1] += f64::from(bin.rgb_wsum[1]);
        rgb_wsum[2] += f64::from(bin.rgb_wsum[2]);
        w_sum += f64::from(bin.w_sum);
    }
    let rgb = if w_sum > 0.0 && w_sum.is_finite() {
        [
            (rgb_wsum[0] / w_sum) as f32,
            (rgb_wsum[1] / w_sum) as f32,
            (rgb_wsum[2] / w_sum) as f32,
        ]
    } else {
        base
    };
    PixelOutcome {
        rgb,
        high: 0,
        low: 0,
        coverage: total,
    }
}

#[inline]
fn split_factor(n: u32, total: u32) -> f64 {
    if n == 2 {
        1.0
    } else if n * 2 > total {
        NORMAL_QUARTILE
    } else {
        UNIFORM_QUARTILE
    }
}

fn weighted_median(total: u32, items: impl Iterator<Item = (f64, u32)>) -> f64 {
    let lo_rank = (total - 1) / 2;
    let hi_rank = total / 2;
    let mut acc = 0u32;
    let mut v_lo = 0.0;
    let mut v_hi = 0.0;
    for (v, cnt) in items {
        let nxt = acc + cnt;
        if acc <= lo_rank && lo_rank < nxt {
            v_lo = v;
        }
        if acc <= hi_rank && hi_rank < nxt {
            v_hi = v;
        }
        acc = nxt;
    }
    0.5 * (v_lo + v_hi)
}

/// Estimates robust location and dispersion from sorted bins, accounting for
/// within-bin variance via symmetric quartile expansion and optional Huber
/// Winsorized standard deviation refinement.
fn median_and_scale(bins: &[Bin], ys: &[f64], noise: f64, winsorize: bool) -> (f64, f64) {
    let total: u32 = bins.iter().map(|b| u32::from(b.count)).sum();
    if total == 0 {
        return (0.0, noise.max(1e-10));
    }

    let mut pts = [(0.0f64, 0u32, 0.0f64); MAX_EXPANDED];
    let mut len = 0usize;
    for (bin, &y) in bins.iter().zip(ys.iter()) {
        let n = u32::from(bin.count);
        if n >= 2 && bin.m2 > 0.0 {
            let std = (bin.m2 / f64::from(n)).sqrt();
            let c = split_factor(n, total);
            let res_var = (1.0 - c * c).max(0.0) * bin.m2;
            let half_n = n / 2;
            pts[len] = (y - c * std, half_n, 0.5 * res_var);
            pts[len + 1] = (y + c * std, n - half_n, 0.5 * res_var);
            len += 2;
        } else {
            pts[len] = (y, n, 0.0);
            len += 1;
        }
    }

    let pts = &mut pts[..len];
    pts.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let med = weighted_median(total, pts.iter().map(|&(y, cnt, _)| (y, cnt)));

    let mut devs = [(0.0f64, 0u32); MAX_EXPANDED];
    for (dst, &(y, cnt, _)) in devs[..len].iter_mut().zip(pts.iter()) {
        *dst = ((y - med).abs(), cnt);
    }
    let devs = &mut devs[..len];
    devs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mad = weighted_median(total, devs.iter().copied());
    let mut s = MAD_TO_SIGMA * mad;

    if winsorize && s > 0.0 && total >= 4 {
        let total_f = f64::from(total);
        let denom = f64::from(total - 1);
        for _ in 0..WINSOR_ITERS {
            let (lo_w, hi_w) = (med - 1.5 * s, med + 1.5 * s);
            let wmean = pts
                .iter()
                .map(|&(y, cnt, _)| y.clamp(lo_w, hi_w) * f64::from(cnt))
                .sum::<f64>()
                / total_f;
            let var_sum = pts
                .iter()
                .map(|&(y, cnt, rv)| {
                    let d = y.clamp(lo_w, hi_w) - wmean;
                    let extra = if y > lo_w && y < hi_w { rv } else { 0.0 };
                    f64::from(cnt) * d * d + extra
                })
                .sum::<f64>();
            let s_new = WINSOR_SIGMA_SCALE * (var_sum / denom).max(0.0).sqrt();
            if s_new <= 0.0 {
                break;
            }
            s = s_new;
        }
    }

    let eps = 1e-6 * med.abs() + 1e-10;
    (med, s.max(noise).max(eps))
}

fn select_merge_pair(
    bins: &[Bin; MAX_BINS_PUSH],
    ys: &[f64; MAX_BINS_PUSH],
    noise: f64,
    sigma: f64,
) -> usize {
    let (med, scale) = median_and_scale(bins, ys, noise, false);
    let lo_cut = med - sigma * scale;
    let hi_cut = med + sigma * scale;
    let k_tail = 2.0 * sigma;

    let mut zones = [0i8; MAX_BINS_PUSH];
    let mut phis = [0.0f64; MAX_BINS_PUSH];
    let mut stds = [0.0f64; MAX_BINS_PUSH];
    for i in 0..MAX_BINS_PUSH {
        zones[i] = if ys[i] < lo_cut {
            -1
        } else if ys[i] > hi_cut {
            1
        } else {
            0
        };
        let z = (ys[i] - med) / scale;
        phis[i] = z / (1.0 + z.abs() / k_tail);
        if bins[i].count >= 2 && bins[i].m2 > 0.0 {
            stds[i] = (bins[i].m2 / f64::from(bins[i].count)).sqrt();
        }
    }

    let mut best_i = 0;
    let mut best_cost = f64::INFINITY;
    for i in 0..BINS {
        let d_phi = (phis[i + 1] - phis[i]).abs();
        let cost = if zones[i] == zones[i + 1] {
            if zones[i] == 0 {
                let na = f64::from(bins[i].count);
                let nb = f64::from(bins[i + 1].count);
                let dy = (ys[i + 1] - ys[i]).abs();
                let mid_eps = 1e-6 * (0.5 * (ys[i] + ys[i + 1])).abs() + 1e-10;
                let local = stds[i].max(stds[i + 1]).max(noise).max(mid_eps);
                let d_local = (dy / local).min(1e4);
                let h_cnt = (na * nb) / (na + nb);
                d_phi * (1.0 + 0.15 * na.min(nb).ln_1p()) * (1.0 + 0.05 * h_cnt.sqrt() * d_local)
            } else {
                d_phi
            }
        } else {
            CROSS_ZONE_PENALTY + d_phi
        };
        if cost < best_cost {
            best_cost = cost;
            best_i = i;
        }
    }
    best_i
}

fn merge_bins(a: Bin, ya: f64, b: Bin, yb: f64) -> Bin {
    let na = f64::from(a.count);
    let nb = f64::from(b.count);
    let diff = yb - ya;
    Bin {
        rgb_wsum: std::array::from_fn(|c| {
            (f64::from(a.rgb_wsum[c]) + f64::from(b.rgb_wsum[c])) as f32
        }),
        w_sum: (f64::from(a.w_sum) + f64::from(b.w_sum)) as f32,
        m2: a.m2 + b.m2 + (na * nb / (na + nb)) * (diff * diff),
        count: a.count.saturating_add(b.count),
    }
}
