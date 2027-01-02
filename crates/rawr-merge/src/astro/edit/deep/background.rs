//! Median sky mesh on top of the existing gradient. The sample footprint
//! is proportional to the image, so a proxy and its master measure similar
//! noise levels. No additional full-size buffers are retained.
use super::super::gradient::median;
use super::{EditError, Prepared, Rgb, check, light};
use std::sync::{OnceLock, atomic::AtomicBool};

const COLS: usize = 15;
const ROWS: usize = 11;
const SIDE: usize = 13;

#[derive(Debug)]
pub(in super::super) struct Background {
    pub(super) walking: super::walking::Analysis,
    automatic: bool,
    masked: bool,
    profile: OnceLock<Profile>,
}

#[derive(Debug)]
pub(in super::super) struct Profile {
    pub(super) center: Rgb,
    pub(super) sigma: f32,
    mesh: Vec<Rgb>,
    scale: [f32; 2],
}

impl Background {
    pub(in super::super) fn new(coverage: &[u8], points: &[[f32; 2]]) -> Self {
        Self {
            walking: Default::default(),
            automatic: coverage.is_empty() && points.len() < 3,
            masked: !coverage.is_empty(),
            profile: OnceLock::new(),
        }
    }

    pub(in super::super) fn profile(
        &self,
        image: &Prepared,
        cancel: &AtomicBool,
    ) -> Result<&Profile, EditError> {
        if let Some(p) = self.profile.get() {
            return Ok(p);
        }
        let profile = self.measure(image, cancel)?;
        Ok(self.profile.get_or_init(|| profile))
    }

    fn measure(&self, image: &Prepared, cancel: &AtomicBool) -> Result<Profile, EditError> {
        let w = image.frame.width as usize;
        let h = image.frame.height as usize;
        let mut profile = Profile {
            center: image.sky.at(image.sky.row(h / 2), w / 2),
            sigma: image.sky.noise,
            mesh: Vec::new(),
            scale: [COLS as f32 / w as f32, ROWS as f32 / h as f32],
        };
        // Foreground exclusion and explicit user samples always take precedence.
        if self.masked {
            return Ok(profile);
        }
        let grid = self.automatic && w >= COLS * 4 && h >= ROWS * 4;
        let side = ((w.max(h) as f32 / 1120.).round() as usize)
            .clamp(1, 7)
            .min(w.min(h));
        let mut samples = Vec::with_capacity(COLS * ROWS * SIDE * SIDE);
        let mut cells = Vec::with_capacity(COLS * ROWS);
        for j in 0..ROWS {
            check(cancel)?;
            for i in 0..COLS {
                let mut values = [[0.; SIDE * SIDE]; 3];
                for b in 0..SIDE {
                    let y = sample_at(j * SIDE + b, ROWS * SIDE, h);
                    let row = image.sky.row(y);
                    for a in 0..SIDE {
                        let x = sample_at(i * SIDE + a, COLS * SIDE, w);
                        let rgb = aperture(image, x, y, side);
                        let sky = image.sky.at(row, x);
                        for c in 0..3 {
                            values[c][b * SIDE + a] = rgb[c] - sky[c];
                        }
                        samples.push((x, y, light(rgb) - light(sky)));
                    }
                }
                cells.push(values.map(|mut channel| median(&mut channel)));
            }
        }
        if grid {
            profile.mesh = reject_sources(&cells);
        }
        let mut errors = Vec::with_capacity(samples.len());
        for (x, y, delta) in samples {
            errors.push(delta - light(profile.offset(x, y)));
        }
        let middle = median(&mut errors);
        errors.iter_mut().for_each(|v| *v = (*v - middle).abs());
        profile.center = profile.field(profile.center, w / 2, h / 2);
        // Keep quantized or flat stacks stable, including in the absence of stars.
        profile.sigma = (1.4826 * median(&mut errors))
            .max(0.0007 * light(profile.center).abs())
            .max(1e-10);
        check(cancel)?;
        Ok(profile)
    }
}

fn sample_at(index: usize, total: usize, size: usize) -> usize {
    (2 * index + 1) * size / (2 * total)
}

fn aperture(image: &Prepared, x: usize, y: usize, side: usize) -> Rgb {
    let w = image.frame.width as usize;
    if side == 1 {
        return image.frame.rgb[y * w + x];
    }
    let left = x.saturating_sub(side / 2).min(w - side);
    let top = y
        .saturating_sub(side / 2)
        .min(image.frame.height as usize - side);
    let mut total = [0.; 3];
    for j in top..top + side {
        let start = j * w + left;
        for rgb in &image.frame.rgb[start..start + side] {
            for c in 0..3 {
                total[c] += rgb[c];
            }
        }
    }
    total.map(|v| v / (side * side) as f32)
}

// Compare each interior tile with opposing pairs. A smooth slope passes
// through, a compact galaxy or bad patch in a single tile does not.
fn reject_sources(values: &[Rgb]) -> Vec<Rgb> {
    let mut cells = values.to_vec();
    for y in 1..ROWS - 1 {
        for x in 1..COLS - 1 {
            let i = y * COLS + x;
            for c in 0..3 {
                let mut predictions = [1, COLS, COLS + 1, COLS - 1]
                    .map(|d| 0.5 * (values[i - d][c] + values[i + d][c]));
                predictions.sort_unstable_by(f32::total_cmp);
                let center = 0.5 * (predictions[1] + predictions[2]);
                let spread = predictions[2] - predictions[1];
                cells[i][c] = values[i][c].clamp(center - spread, center + spread);
            }
        }
    }
    cells
}

impl Profile {
    #[inline]
    fn offset(&self, x: usize, y: usize) -> Rgb {
        if self.mesh.is_empty() {
            return [0.; 3];
        }
        // Extrapolate by at most half a tile at the image boundary.
        let u = (x as f32 + 0.5) * self.scale[0] - 0.5;
        let v = (y as f32 + 0.5) * self.scale[1] - 0.5;
        let i = (u as usize).min(COLS - 2);
        let j = (v as usize).min(ROWS - 2);
        let (du, dv) = (u - i as f32, v - j as f32);
        let index = j * COLS + i;
        let (a, b) = (self.mesh[index], self.mesh[index + 1]);
        let (d, e) = (self.mesh[index + COLS], self.mesh[index + COLS + 1]);
        std::array::from_fn(|c| {
            let top = a[c] + du * (b[c] - a[c]);
            let bottom = d[c] + du * (e[c] - d[c]);
            top + dv * (bottom - top)
        })
    }

    #[inline]
    pub(in super::super) fn field(&self, base: Rgb, x: usize, y: usize) -> Rgb {
        let delta = self.offset(x, y);
        std::array::from_fn(|c| base[c] + delta[c])
    }
}
