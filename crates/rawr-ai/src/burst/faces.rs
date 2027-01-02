use crate::DetectedFace;
use image::RgbaImage;

/// Relative visual cues for a single face. All values are normalized estimates,
/// not classifier probabilities. Compare crops of the same person in a burst.
#[derive(Clone, Copy, Debug, Default)]
pub struct Expression {
    pub eyes: f32,
    pub smile: f32,
    pub sharpness: f32,
}

impl Expression {
    pub fn score(self) -> f32 {
        0.45 * self.eyes + 0.35 * self.sharpness + 0.2 * self.smile
    }
}

const EDGE: usize = 64;
type Crop = [[f32; EDGE]; EDGE];

/// Measure vertical extent of the iris / lid shadow. Prefer the weaker eye so
/// a wink doesn't receive the same score as two open eyes.
fn aperture(crop: &Crop, center: usize) -> f32 {
    let rows: Vec<_> = crop[21..34]
        .iter()
        .map(|row| row[center - 6..center + 6].iter().sum::<f32>() / 12.)
        .collect();
    let bright = rows.iter().copied().fold(0., f32::max);
    let dark = rows.iter().copied().fold(255., f32::min);
    let contrast = bright - dark;
    let mut longest = 0;
    let mut depth = 0;
    for row in rows {
        if row < dark + 0.45 * contrast {
            depth += 1;
            longest = longest.max(depth);
        } else {
            depth = 0;
        }
    }
    ((longest as f32 - 1.) / 4.).clamp(0., 1.) * (contrast / 28.).min(1.)
}

fn lip_line(crop: &Crop, x: usize) -> (f32, f32) {
    let mut darkest = 255.;
    let mut brightest = 0f32;
    let mut line = 0.;
    for (dy, row) in crop[42..56].iter().enumerate() {
        let value = row[x - 2..x + 3].iter().sum::<f32>() / 5.;
        brightest = brightest.max(value);
        if value < darkest {
            darkest = value;
            line = dy as f32;
        }
    }
    (line, ((brightest - darkest) / 32.).min(1.))
}

pub fn expression(frame: &RgbaImage, region: [f32; 4]) -> Option<Expression> {
    if !super::valid(region) || frame.width().min(frame.height()) == 0 {
        return None;
    }
    let [x0, y0, x1, y1] = region;
    let mut crop = [[0.; EDGE]; EDGE];
    for (y, row) in crop.iter_mut().enumerate() {
        for (x, pixel) in row.iter_mut().enumerate() {
            let u = x0 + (x1 - x0) * (x as f32 + 0.5) / EDGE as f32;
            let v = y0 + (y1 - y0) * (y as f32 + 0.5) / EDGE as f32;
            *pixel = super::luma(super::sample(frame, [u, v]));
        }
    }
    let (left, l) = lip_line(&crop, 21);
    let (right, r) = lip_line(&crop, 43);
    let (middle, m) = lip_line(&crop, 32);
    let lift = middle - 0.5 * (left + right);
    let smile = (lift / 4.).clamp(0., 1.) * l.min(r).min(m);
    let mut energy = 0.;
    for y in 12..55 {
        for x in 10..54 {
            let lap =
                4. * crop[y][x] - crop[y - 1][x] - crop[y + 1][x] - crop[y][x - 1] - crop[y][x + 1];
            energy += lap * lap;
        }
    }
    let rms = (energy / (43. * 44.)).sqrt();
    Some(Expression {
        eyes: aperture(&crop, 19).min(aperture(&crop, 45)),
        smile,
        sharpness: rms / (rms + 16.),
    })
}

fn cosine(a: &[f32], b: &[f32]) -> Option<f32> {
    if a.len() != b.len() || a.is_empty() {
        return None;
    }
    let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f32>();
    let similarity = dot(a, b) / (dot(a, a) * dot(b, b)).sqrt();
    similarity.is_finite().then_some(similarity.clamp(-1., 1.))
}

fn identity(a: &DetectedFace, b: &DetectedFace) -> Option<f32> {
    let [x, y, w, h] = super::geometry(a.box_uv);
    let [u, v, s, t] = super::geometry(b.box_uv);
    let distance = ((x - u).hypot(y - v) - 0.025).max(0.) / w.max(h);
    let scale = ((s / w).ln().abs() + (t / h).ln().abs()) * 0.5;
    if scale > 0.42 || distance > 1.8 {
        return None;
    }
    match (&a.neural_embedding, &b.neural_embedding) {
        (Some(a), Some(b)) => {
            let similarity = cosine(a, b)?;
            (similarity >= 0.40).then_some(similarity - 0.10 * distance - 0.18 * scale)
        }
        _ => {
            let similarity = cosine(&a.embedding, &b.embedding)?;
            // The built-in 16-D descriptor is much less discriminative than
            // SFace. Require a nearby face at nearly the same scale.
            (similarity >= 0.83 && distance <= 0.60 && scale <= 0.28)
                .then_some(similarity - 0.42 * distance - 0.30 * scale)
        }
    }
}

/// Assign the best confident match at most once in each frame. Ambiguous
/// alternatives are omitted rather than risking a different person's face.
pub fn match_faces(base: &[DetectedFace], source: &[DetectedFace]) -> Vec<(usize, usize)> {
    let mut pairs = Vec::new();
    for (i, a) in base
        .iter()
        .enumerate()
        .filter(|(_, f)| super::valid(f.box_uv))
    {
        for (j, b) in source
            .iter()
            .enumerate()
            .filter(|(_, f)| super::valid(f.box_uv))
        {
            if let Some(score) = identity(a, b) {
                pairs.push((i, j, score));
            }
        }
    }
    pairs
        .iter()
        .filter_map(|&(i, j, score)| {
            let ambiguous = pairs.iter().any(|&(a, b, other)| {
                (i == a || j == b) && (i, j) != (a, b) && other + 0.035 >= score
            });
            (!ambiguous).then_some((i, j))
        })
        .collect()
}
