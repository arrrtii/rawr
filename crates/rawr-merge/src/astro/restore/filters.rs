//! Separable DC-centered 2D spatial filters for restoration and wavelets.

/// Separable DC-centered Gaussian convolution (`sum(k) == 1` exact on flat fields).
pub(super) fn convolve_gaussian_2d(
    src: &[f32],
    tmp: &mut [f32],
    dst: &mut [f32],
    w: usize,
    h: usize,
    half_kernel: &[f32],
) {
    let r = half_kernel.len().saturating_sub(1);
    let tails = &half_kernel[1..];
    for y in 0..h {
        let s = &src[y * w..(y + 1) * w];
        let t = &mut tmp[y * w..(y + 1) * w];
        convolve_gaussian_row(s, t, r, tails);
    }

    for y in 0..h {
        let d_row = &mut dst[y * w..(y + 1) * w];
        let c_row = &tmp[y * w..(y + 1) * w];
        d_row.copy_from_slice(c_row);
        for (k, &wk) in tails.iter().enumerate() {
            let m = k + 1;
            let up = &tmp[y.saturating_sub(m) * w..(y.saturating_sub(m) + 1) * w];
            let dn = &tmp[(y + m).min(h - 1) * w..((y + m).min(h - 1) + 1) * w];
            for (((d, &c), &u), &v) in d_row.iter_mut().zip(c_row).zip(up).zip(dn) {
                *d += wk * ((u - c) + (v - c));
            }
        }
    }
}

fn convolve_gaussian_row(s: &[f32], t: &mut [f32], r: usize, tails: &[f32]) {
    let w = s.len();
    let eval_clamped = |x: usize| {
        let c = s[x];
        let mut acc = 0.0f32;
        for (k, &wk) in tails.iter().enumerate() {
            let m = k + 1;
            acc += wk * ((s[x.saturating_sub(m)] - c) + (s[(x + m).min(w - 1)] - c));
        }
        c + acc
    };
    if w > 2 * r {
        for (x, dst) in t.iter_mut().enumerate().take(r) {
            *dst = eval_clamped(x);
        }
        for x in r..(w - r) {
            let c = s[x];
            let mut acc = 0.0f32;
            for (k, &wk) in tails.iter().enumerate() {
                let m = k + 1;
                acc += wk * ((s[x - m] - c) + (s[x + m] - c));
            }
            t[x] = c + acc;
        }
        for (x, dst) in t.iter_mut().enumerate().skip(w - r) {
            *dst = eval_clamped(x);
        }
    } else {
        for (x, dst) in t.iter_mut().enumerate() {
            *dst = eval_clamped(x);
        }
    }
}

/// Separable DC-centered dilated `B_3`-spline (`[1, 4, 6, 4, 1] / 16`) convolution.
pub(super) fn b3_convolve_2d(
    src: &[f32],
    tmp: &mut [f32],
    dst: &mut [f32],
    w: usize,
    h: usize,
    step: usize,
) {
    let s1 = step;
    let s2 = 2 * step;
    for y in 0..h {
        let s = &src[y * w..(y + 1) * w];
        let t = &mut tmp[y * w..(y + 1) * w];
        b3_convolve_row(s, t, s1, s2);
    }

    for y in 0..h {
        let rm2 = &tmp[y.saturating_sub(s2) * w..(y.saturating_sub(s2) + 1) * w];
        let rm1 = &tmp[y.saturating_sub(s1) * w..(y.saturating_sub(s1) + 1) * w];
        let r0 = &tmp[y * w..(y + 1) * w];
        let rp1 = &tmp[(y + s1).min(h - 1) * w..((y + s1).min(h - 1) + 1) * w];
        let rp2 = &tmp[(y + s2).min(h - 1) * w..((y + s2).min(h - 1) + 1) * w];
        let d_row = &mut dst[y * w..(y + 1) * w];
        for (((((d, &c), &m2), &m1), &p1), &p2) in
            d_row.iter_mut().zip(r0).zip(rm2).zip(rm1).zip(rp1).zip(rp2)
        {
            *d = c + 0.0625 * (((m2 - c) + (p2 - c)) + 4.0 * ((m1 - c) + (p1 - c)));
        }
    }
}

fn b3_convolve_row(s: &[f32], t: &mut [f32], s1: usize, s2: usize) {
    let w = s.len();
    let eval_clamped = |x: usize| {
        let c = s[x];
        let d1 = (s[x.saturating_sub(s1)] - c) + (s[(x + s1).min(w - 1)] - c);
        let d2 = (s[x.saturating_sub(s2)] - c) + (s[(x + s2).min(w - 1)] - c);
        c + 0.0625 * (d2 + 4.0 * d1)
    };
    if w > 2 * s2 {
        for (x, dst) in t.iter_mut().enumerate().take(s2) {
            *dst = eval_clamped(x);
        }
        for x in s2..(w - s2) {
            let c = s[x];
            let d1 = (s[x - s1] - c) + (s[x + s1] - c);
            let d2 = (s[x - s2] - c) + (s[x + s2] - c);
            t[x] = c + 0.0625 * (d2 + 4.0 * d1);
        }
        for (x, dst) in t.iter_mut().enumerate().skip(w - s2) {
            *dst = eval_clamped(x);
        }
    } else {
        for (x, dst) in t.iter_mut().enumerate() {
            *dst = eval_clamped(x);
        }
    }
}

/// Separable 2D box minimum filter used for local-support deringing.
pub(super) fn min_filter_2d(
    src: &[f32],
    tmp: &mut [f32],
    dst: &mut [f32],
    w: usize,
    h: usize,
    r: usize,
) {
    for y in 0..h {
        let s = &src[y * w..(y + 1) * w];
        let t = &mut tmp[y * w..(y + 1) * w];
        for (x, out_px) in t.iter_mut().enumerate() {
            let lo = x.saturating_sub(r);
            let hi = (x + r).min(w - 1);
            let mut m = s[lo];
            for &v in &s[(lo + 1)..=hi] {
                if v < m {
                    m = v;
                }
            }
            *out_px = m;
        }
    }
    for y in 0..h {
        let lo = y.saturating_sub(r);
        let hi = (y + r).min(h - 1);
        let d_row = &mut dst[y * w..(y + 1) * w];
        d_row.copy_from_slice(&tmp[lo * w..(lo + 1) * w]);
        for sy in (lo + 1)..=hi {
            let s_row = &tmp[sy * w..(sy + 1) * w];
            for (d, &s) in d_row.iter_mut().zip(s_row) {
                if s < *d {
                    *d = s;
                }
            }
        }
    }
}
