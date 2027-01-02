//! Parallel tiles with a halo support local sky subtraction at tile boundaries.
//! A bright peak must have a resolved core plus a compact second moment.
use super::{MAX_STARS, Star, check, median, streaks};
use crate::{LinearFrame, rec2020_luminance};
use rayon::prelude::*;
use std::sync::atomic::AtomicBool;

pub(super) const TILE: usize = 160;
const PAD: usize = 10;
const STRIDE: usize = TILE + 2 * PAD;
const MAX_PEAKS: usize = 384;

pub(super) struct Catalog {
    pub stars: Vec<Star>,
    pub ridges: Vec<streaks::Ridge>,
    pub background: f32,
    pub noise: f32,
}

pub(super) fn catalog(frame: &LinearFrame, cancel: &AtomicBool) -> Result<Catalog, String> {
    let w = frame.width as usize;
    let h = frame.height as usize;
    let stride = w.max(h).div_ceil(512);
    let columns = w.div_ceil(TILE);
    let count = columns * h.div_ceil(TILE);
    let tiles = (0..count)
        .into_par_iter()
        .map(|j| {
            check(cancel)?;
            let tile = Tile::read(frame, (j % columns) * TILE, (j / columns) * TILE)?;
            let (sky, noise) = tile.stats();
            let stars = tile.stars(sky, noise);
            let ridges = streaks::sample(&tile, stride, noise);
            Ok::<_, String>(Catalog {
                stars,
                ridges,
                background: sky,
                noise,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    check(cancel)?;
    let mut temp = tiles.iter().map(|t| t.background).collect::<Vec<_>>();
    let background = median(&mut temp);
    temp.clear();
    temp.extend(tiles.iter().map(|t| t.noise));
    let noise = median(&mut temp);
    let mut stars = Vec::new();
    let mut ridges = Vec::new();
    for tile in tiles {
        stars.extend(tile.stars);
        ridges.extend(tile.ridges);
    }
    let by_flux = |a: &Star, b: &Star| {
        b.flux
            .total_cmp(&a.flux)
            .then_with(|| a.x.total_cmp(&b.x))
            .then_with(|| a.y.total_cmp(&b.y))
    };
    if stars.len() > 2 * MAX_STARS {
        stars.select_nth_unstable_by(2 * MAX_STARS, by_flux);
        stars.truncate(2 * MAX_STARS);
    }
    stars.sort_unstable_by(by_flux);
    // Consolidate multiple maxima within a single blurred PSF. Keep the
    // brightest first, and never reserve a slot for a duplicate.
    let mut kept: Vec<Star> = Vec::new();
    for s in stars {
        if kept.len() == MAX_STARS {
            break;
        }
        if !kept.iter().any(|q| {
            let r = (0.8 * s.fwhm.min(q.fwhm)).max(1.7);
            (q.x - s.x).abs() < r && (q.x - s.x).powi(2) + (q.y - s.y).powi(2) < r * r
        }) {
            kept.push(s);
        }
    }
    Ok(Catalog {
        stars: kept,
        ridges,
        background,
        noise,
    })
}

pub(super) struct Tile {
    pixels: Vec<f32>,
    pub x0: usize,
    pub y0: usize,
    pub width: usize,
    pub height: usize,
    pub bounds: [usize; 2],
}

impl Tile {
    fn read(frame: &LinearFrame, x0: usize, y0: usize) -> Result<Self, String> {
        let [w, h] = [frame.width as usize, frame.height as usize];
        let width = (w - x0).min(TILE);
        let height = (h - y0).min(TILE);
        let mut pixels = vec![0.; STRIDE * (height + 2 * PAD)];
        for (dy, row) in pixels.as_chunks_mut::<STRIDE>().0.iter_mut().enumerate() {
            let y = (y0 + dy).saturating_sub(PAD).min(h - 1);
            let source = &frame.rgb[y * w..(y + 1) * w];
            for (dx, v) in row[..width + 2 * PAD].iter_mut().enumerate() {
                let rgb = source[(x0 + dx).saturating_sub(PAD).min(w - 1)];
                if !rgb.iter().all(|v| v.is_finite() && v.abs() < 1e20) {
                    return Err("Invalid luminance in Astro input".into());
                }
                *v = rec2020_luminance(rgb);
            }
        }
        Ok(Self {
            pixels,
            x0,
            y0,
            width,
            height,
            bounds: [w, h],
        })
    }

    #[inline]
    pub fn at(&self, x: usize, y: usize) -> f32 {
        self.pixels[(y + PAD) * STRIDE + x + PAD]
    }
    #[inline]
    pub fn offset(&self, x: usize, y: usize, dx: isize, dy: isize) -> f32 {
        self.pixels[(y + PAD).wrapping_add_signed(dy) * STRIDE + (x + PAD).wrapping_add_signed(dx)]
    }

    fn stats(&self) -> (f32, f32) {
        let mut sample = Vec::with_capacity(1024);
        let mut differences = Vec::with_capacity(2048);
        for y in (0..self.height).step_by(5) {
            for x in (0..self.width).step_by(5) {
                let v = self.at(x, y);
                sample.push(v);
                // Reject linear gradients by measuring the central second
                // difference. Independent noise gives sigma * sqrt(6).
                differences
                    .push((self.offset(x, y, -1, 0) + self.offset(x, y, 1, 0) - 2. * v).abs());
                differences
                    .push((self.offset(x, y, 0, -1) + self.offset(x, y, 0, 1) - 2. * v).abs());
            }
        }
        (median(&mut sample), median(&mut differences) / 1.65215)
    }

    fn stars(&self, sky: f32, noise: f32) -> Vec<Star> {
        let threshold = (sky * 0.30 + 3.8 * noise).max(1e-12);
        let mut peaks = Vec::new();
        // Keep a small, bounded list in heavily textured or terrestrial tiles.
        for y in 0..self.height {
            for x in 0..self.width {
                let peak = self.at(x, y);
                if peak <= threshold {
                    continue;
                }
                let i = (y + PAD) * STRIDE + x + PAD;
                let p = &self.pixels;
                if peak <= p[i - 1]
                    || peak < p[i + 1]
                    || peak <= p[i - STRIDE]
                    || peak < p[i + STRIDE]
                    || peak <= p[i - STRIDE - 1]
                    || peak <= p[i - STRIDE + 1]
                    || peak < p[i + STRIDE - 1]
                    || peak < p[i + STRIDE + 1]
                {
                    continue;
                }
                let gx = self.x0 + x;
                let gy = self.y0 + y;
                if gx < 3 || gy < 3 || gx + 3 >= self.bounds[0] || gy + 3 >= self.bounds[1] {
                    continue;
                }
                peaks.push((peak, x, y));
            }
        }
        if peaks.len() > MAX_PEAKS {
            peaks.select_nth_unstable_by(MAX_PEAKS, |a, b| b.0.total_cmp(&a.0));
            peaks.truncate(MAX_PEAKS);
        }
        let mut stars = peaks
            .into_iter()
            .filter_map(|(peak, x, y)| self.measure(x, y, peak, noise))
            .collect::<Vec<_>>();
        let cap = 96;
        if stars.len() > cap {
            stars.select_nth_unstable_by(cap, |a, b| b.flux.total_cmp(&a.flux));
            stars.truncate(cap);
        }
        stars
    }

    fn measure(&self, x: usize, y: usize, peak: f32, noise: f32) -> Option<Star> {
        // Four independent edge medians fit a tilted sky across the aperture.
        // Clipping the core relative to this plane resists nearby faint stars.
        let side = |dx: isize, dy: isize| {
            let mut s = [0.; 13];
            for (k, v) in s.iter_mut().enumerate() {
                let off = k as isize - 6;
                *v = self.offset(x, y, dx * 9 + dy * off, dy * 9 + dx * off);
            }
            median(&mut s)
        };
        let (left, right, top, bottom) = (side(-1, 0), side(1, 0), side(0, -1), side(0, 1));
        let base = (left + right + top + bottom) * 0.25;
        let signal = peak - base;
        if signal <= (5.2 * noise).max(1e-12)
            || signal < 0.7 * (left - right).abs().max((top - bottom).abs())
        {
            return None;
        }
        let dx = (right - left) / 18.;
        let dy = (bottom - top) / 18.;
        let core = (signal * 0.064).max(1.8 * noise);
        let neighbors = [
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1),
            (-1, -1),
            (-1, 1),
            (1, -1),
            (1, 1),
        ]
        .iter()
        .filter(|&&(u, v)| self.offset(x, y, u, v) - base > core)
        .count();
        if neighbors < 3 {
            return None;
        }
        let floor = (signal * 0.025).max(noise * 2.7);
        let mut moments = Moments::default();
        for v in -8isize..=8 {
            for u in -8isize..=8 {
                let r2 = u * u + v * v;
                if r2 > 64 {
                    continue;
                }
                let z = self.offset(x, y, u, v) - base - dx * u as f32 - dy * v as f32;
                if z > floor {
                    // A nearby hot pixel or isolated read-noise excursion must
                    // not veto the whole star or pull its centroid off center.
                    if r2 > 4 {
                        let min_neighbor = (z * 0.06).max(floor);
                        let connected =
                            [(-1, 0), (1, 0), (0, -1), (0, 1)].iter().any(|&(du, dv)| {
                                self.offset(x, y, u + du, v + dv)
                                    - base
                                    - dx * (u + du) as f32
                                    - dy * (v + dv) as f32
                                    > min_neighbor
                            });
                        if !connected {
                            continue;
                        }
                    }
                    if r2 > 9 && z > signal * 1.10 {
                        return None;
                    }
                    moments.add(u as f32, v as f32, z);
                }
            }
        }
        moments.star((self.x0 + x) as f32, (self.y0 + y) as f32)
    }
}

#[derive(Default)]
struct Moments {
    flux: f32,
    x: f32,
    y: f32,
    xx: f32,
    xy: f32,
    yy: f32,
}

impl Moments {
    fn add(&mut self, x: f32, y: f32, z: f32) {
        self.flux += z;
        self.x += z * x;
        self.y += z * y;
        self.xx += z * x * x;
        self.xy += z * x * y;
        self.yy += z * y * y;
    }

    fn star(self, x: f32, y: f32) -> Option<Star> {
        if self.flux <= 0. {
            return None;
        }
        let u = self.x / self.flux;
        let v = self.y / self.flux;
        let xx = self.xx / self.flux - u * u;
        let yy = self.yy / self.flux - v * v;
        let xy = self.xy / self.flux - u * v;
        let diff = ((xx - yy).powi(2) + 4. * xy * xy).sqrt();
        let minor = (xx + yy - diff) * 0.5;
        let major = (xx + yy + diff) * 0.5;
        // Reject unresolved bad pixels, edges and very broad nonstellar light.
        if minor < 0.10 || major > 16. || major > 36. * minor || u * u + v * v > 4.0 {
            return None;
        }
        let fwhm = 2.473 * (minor * major).sqrt().sqrt();
        Some(Star {
            x: x + u,
            y: y + v,
            flux: self.flux,
            fwhm,
            elongation: (major / minor).sqrt(),
        })
    }
}
