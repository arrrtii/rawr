//! Stack-allocated exact polygon clipping and index-range helpers for square-drop
//! footprint intersection with unit output pixels.

const MAX_POLY_VERTS: usize = 12;

pub(super) type Poly = ([[f64; 2]; MAX_POLY_VERTS], usize);

#[inline]
pub(super) fn quad_bounds(quad: &[[f64; 2]; 4]) -> Option<(f64, f64, f64, f64)> {
    let (mut x_min, mut x_max) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut y_min, mut y_max) = (f64::INFINITY, f64::NEG_INFINITY);
    for &[x, y] in quad {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        x_min = x_min.min(x);
        x_max = x_max.max(x);
        y_min = y_min.min(y);
        y_max = y_max.max(y);
    }
    Some((x_min, x_max, y_min, y_max))
}

#[inline]
fn points_close(a: [f64; 2], b: [f64; 2]) -> bool {
    (a[0] - b[0]).abs() <= 1e-12 && (a[1] - b[1]).abs() <= 1e-12
}

#[inline]
fn clip_half_plane(pts: &[[f64; 2]], axis: usize, bound: f64, keep_ge: bool) -> Poly {
    let mut out = [[0.0f64; 2]; MAX_POLY_VERTS];
    if pts.len() < 3 {
        return (out, 0);
    }
    let mut out_len = 0usize;
    let mut push = |p: [f64; 2]| {
        if out_len < MAX_POLY_VERTS && (out_len == 0 || !points_close(out[out_len - 1], p)) {
            out[out_len] = p;
            out_len += 1;
        }
    };
    let mut prev = pts[pts.len() - 1];
    let mut prev_in = if keep_ge {
        prev[axis] >= bound
    } else {
        prev[axis] <= bound
    };
    for &curr in pts {
        let curr_in = if keep_ge {
            curr[axis] >= bound
        } else {
            curr[axis] <= bound
        };
        if curr_in != prev_in {
            let denom = curr[axis] - prev[axis];
            let t = if denom != 0.0 {
                ((bound - prev[axis]) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut inter = [
                prev[0] + t * (curr[0] - prev[0]),
                prev[1] + t * (curr[1] - prev[1]),
            ];
            inter[axis] = bound;
            push(inter);
        }
        if curr_in {
            push(curr);
        }
        prev = curr;
        prev_in = curr_in;
    }
    if out_len > 1 && points_close(out[out_len - 1], out[0]) {
        out_len -= 1;
    }
    (out, out_len)
}

#[inline]
pub(super) fn clip_axis_range(pts: &[[f64; 2]], axis: usize, min_v: f64, max_v: f64) -> Poly {
    let (a_pts, a_len) = clip_half_plane(pts, axis, min_v, true);
    clip_half_plane(&a_pts[..a_len], axis, max_v, false)
}

#[inline]
pub(super) fn polygon_area(pts: &[[f64; 2]]) -> f64 {
    if pts.len() < 3 {
        return 0.0;
    }
    let [x0, y0] = pts[0];
    let mut sum = 0.0f64;
    for i in 1..(pts.len() - 1) {
        sum += (pts[i][0] - x0) * (pts[i + 1][1] - y0) - (pts[i][1] - y0) * (pts[i + 1][0] - x0);
    }
    0.5 * sum.abs()
}

#[inline]
pub(super) fn clip_index_range(
    min_v: f64,
    max_v: f64,
    lo: usize,
    hi_excl: usize,
) -> Option<(usize, usize)> {
    if !min_v.is_finite() || !max_v.is_finite() || hi_excl <= lo {
        return None;
    }
    let (lo_f, hi_f) = (lo as f64, hi_excl as f64);
    if max_v <= lo_f || min_v >= hi_f {
        return None;
    }
    let start = min_v.floor().max(lo_f) as usize;
    let end_excl = max_v.ceil().min(hi_f) as usize;
    (start < end_excl).then_some((start, end_excl))
}

#[inline]
pub(super) fn donor_index_range(
    min_c: f64,
    max_c: f64,
    pad: f64,
    limit: usize,
) -> Option<(usize, usize)> {
    if !min_c.is_finite() || !max_c.is_finite() || limit == 0 {
        return None;
    }
    let (lo, hi, max_idx) = (
        (min_c - pad).floor(),
        (max_c + pad).ceil(),
        (limit - 1) as f64,
    );
    if hi < 0.0 || lo > max_idx {
        return None;
    }
    let (start, end_incl) = (lo.max(0.0) as usize, hi.min(max_idx) as usize);
    (start <= end_incl).then_some((start, end_incl + 1))
}
