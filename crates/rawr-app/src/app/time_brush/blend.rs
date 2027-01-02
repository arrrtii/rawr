//! Identical blending for the preview and the cropped, native pixel layers.
//! Only the final Compose colors are display-encoded. The shutter average is
//! evaluated in linear light and trails keep the brightest sample's true hue.
use super::{
    MAX_FRAMES,
    mask::{Path as PaintPath, Size},
};
use crate::i18n::tr;
use rawr_core::{
    ComposeLayer, ComposeLayerKind, ComposeLayerMask, LayerTransform,
    MAX_COMPOSE_DECOMPRESSED_BYTES,
};
use rayon::prelude::*;
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom, Write},
    sync::{
        Arc, LazyLock,
        atomic::{AtomicBool, Ordering},
    },
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    Smooth,
    Trails,
    Clean,
    Freeze,
}
impl Mode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Smooth => tr("Smooth motion"),
            Self::Trails => tr("Light trails"),
            Self::Clean => tr("Remove motion"),
            Self::Freeze => tr("Freeze frame"),
        }
    }
    pub fn minimum(self) -> usize {
        match self {
            Self::Clean => 3,
            Self::Freeze => 1,
            _ => 2,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Effect {
    pub mode: Mode,
    pub first: usize,
    pub count: usize,
}
impl Effect {
    pub fn all(count: usize) -> Self {
        Self {
            mode: Mode::Smooth,
            first: 0,
            count,
        }
    }
    pub fn clamp(&mut self, total: usize) {
        let min = self.mode.minimum();
        self.first = self.first.min(total.saturating_sub(min));
        self.count = if self.mode == Mode::Freeze {
            1
        } else {
            self.count.max(min).min(total - self.first)
        };
    }
    pub fn range(self) -> std::ops::Range<usize> {
        self.first..self.first + self.count
    }
    pub fn name(self) -> String {
        if self.mode == Mode::Freeze {
            tr_format!("Time Brush · {0} · {1}", self.mode.label(), self.first + 1)
        } else {
            tr_format!(
                "Time Brush · {0} · {1}-{2}",
                self.mode.label(),
                self.first + 1,
                self.first + self.count
            )
        }
    }
}

pub(super) struct Plan {
    pub effect: Effect,
    pub strokes: PaintPath,
    pub strength: u8,
}

static LINEAR: LazyLock<[u32; 256]> = LazyLock::new(|| {
    std::array::from_fn(|i| {
        let encoded = i as f32 / 255.;
        let value = if encoded <= 0.04045 {
            encoded / 12.92
        } else {
            ((encoded + 0.055) / 1.055).powf(2.4)
        };
        (value * 65535.).round() as u32
    })
});
static ENCODE: LazyLock<Vec<u8>> = LazyLock::new(|| {
    (0..65536)
        .map(|i| {
            let value = i as f32 / 65535.;
            let encoded = if value <= 0.0031308 {
                12.92 * value
            } else {
                1.055 * value.powf(1. / 2.4) - 0.055
            };
            (encoded * 255.).round() as u8
        })
        .collect()
});

type Rgba = [u8; 4];
fn pixel(frames: &[&[Rgba]], i: usize, mode: Mode) -> Rgba {
    let valid = frames.iter().map(|pixels| pixels[i]).filter(|p| p[3] != 0);
    match mode {
        Mode::Smooth => {
            let mut sum = [0_u32; 3];
            let mut n = 0;
            let lut = &*LINEAR;
            for p in valid {
                n += 1;
                for k in 0..3 {
                    sum[k] += lut[p[k] as usize];
                }
            }
            if n < 2 {
                return [0; 4];
            }
            let [r, g, b] = sum.map(|s| ENCODE[((s + n / 2) / n) as usize]);
            [r, g, b, 255]
        }
        Mode::Trails => {
            let mut brightest = [0; 4];
            let mut best = 0;
            let mut n = 0;
            for p in valid {
                let score = 54 * p[0] as u32 + 183 * p[1] as u32 + 19 * p[2] as u32;
                if score > best || n == 0 {
                    best = score;
                    brightest = p;
                }
                n += 1;
            }
            if n < 2 { [0; 4] } else { brightest }
        }
        Mode::Clean => {
            let mut colors = [[0u8; MAX_FRAMES]; 3];
            let mut n = 0;
            for p in valid {
                for k in 0..3 {
                    colors[k][n] = p[k];
                }
                n += 1;
            }
            if n < 3 {
                return [0; 4];
            }
            let [r, g, b] = colors.map(|mut channel| {
                let upper = n / 2;
                let (low, mid, _) = channel[..n].select_nth_unstable(upper);
                if n % 2 == 1 {
                    *mid
                } else {
                    let below = low.iter().max().copied().unwrap_or(*mid);
                    (u16::from(below) + u16::from(*mid)).div_ceil(2) as u8
                }
            });
            [r, g, b, 255]
        }
        Mode::Freeze => frames[0][i],
    }
}

/// Process packed RGBA rows in independent slices. No per-pixel allocation.
pub(super) fn mix(frames: &[&[Rgba]], mode: Mode, out: &mut [u8], stop: &AtomicBool) -> Option<()> {
    if frames.len() < mode.minimum()
        || frames.len() > MAX_FRAMES
        || frames.iter().any(|f| f.len() * 4 != out.len())
    {
        return None;
    }
    out.par_chunks_mut(4096 * 4)
        .enumerate()
        .try_for_each(|(chunk, part)| {
            if stop.load(Ordering::Relaxed) {
                return None;
            }
            for (i, p) in part.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                *p = pixel(frames, chunk * 4096 + i, mode);
            }
            Some(())
        })
}

fn scratch_error(err: std::io::Error) -> String {
    tr_format!(
        "Cannot cache Time Brush frames ({0}). Check free disk space.",
        err
    )
}

/// For large bursts, aligned full-size frames are private temporary files,
/// unlinked on drop, read in bounded slabs. Small bursts stay in memory.
pub(super) enum Backing {
    Memory(Vec<u8>),
    Scratch(File),
}
impl Backing {
    pub(super) fn store(bytes: Vec<u8>, spill: bool) -> Result<Self, String> {
        if !spill {
            return Ok(Self::Memory(bytes));
        }
        let mut file = tempfile::tempfile().map_err(scratch_error)?;
        file.write_all(&bytes).map_err(scratch_error)?;
        Ok(Self::Scratch(file))
    }
    fn block(&mut self, start: usize, buffer: &mut [u8]) -> Result<(), String> {
        match self {
            Self::Memory(bytes) => {
                buffer.copy_from_slice(&bytes[start..start + buffer.len()]);
                Ok(())
            }
            Self::Scratch(file) => {
                file.seek(SeekFrom::Start(start as u64))
                    .map_err(scratch_error)?;
                file.read_exact(buffer).map_err(scratch_error)
            }
        }
    }
}

pub(super) fn layer(
    sources: &mut [Option<Backing>],
    [w, h]: Size,
    plan: Plan,
    budget: &mut usize,
    stop: &AtomicBool,
) -> Result<ComposeLayer, String> {
    let cancelled = || tr("Cancelled").to_owned();
    let empty = || tr("The painted area has no usable overlapping frames.").to_owned();
    let coverage = plan.strokes.raster([w, h], stop).ok_or_else(cancelled)?;
    if coverage.empty() {
        return Err(empty());
    }
    // Crop only empty borders of the new layer. A margin leaves room for
    // adjusting the mask later in Compose without allocating an entire RAW.
    let mut left = w;
    let mut right = 0;
    let mut top = h;
    let mut bottom = 0;
    for (y, row) in coverage.alpha.chunks_exact(w).enumerate() {
        if let Some(first) = row.iter().position(|v| *v != 0) {
            left = left.min(first);
            right = right.max(row.iter().rposition(|v| *v != 0).unwrap_or(first) + 1);
            top = top.min(y);
            bottom = y + 1;
        }
    }
    let margin = (w.max(h) / 40).max(8);
    left = left.saturating_sub(margin);
    right = (right + margin).min(w);
    top = top.saturating_sub(margin);
    bottom = (bottom + margin).min(h);
    let (width, height) = (right - left, bottom - top);
    let count = width * height;
    if count > MAX_COMPOSE_DECOMPRESSED_BYTES / 4 || count > *budget / 5 {
        return Err(tr("Paint a smaller region or apply fewer Time Brush layers at once.").into());
    }
    *budget -= count * 5;
    let mut rgba = vec![0; count * 4];
    let mut mask = Vec::with_capacity(count);
    let selected = sources.get_mut(plan.effect.range()).ok_or_else(empty)?;
    let rows = (262144 / w).max(1).min(height);
    let mut buffers = vec![vec![0u8; w * rows * 4]; selected.len()];
    let mut strip = vec![0u8; w * rows * 4];
    let mut visible = false;
    for y in (top..bottom).step_by(rows) {
        if stop.load(Ordering::Acquire) {
            return Err(cancelled());
        }
        let n = rows.min(bottom - y);
        let len = n * w * 4;
        for (frame, buffer) in selected.iter_mut().zip(&mut buffers) {
            frame
                .as_mut()
                .ok_or_else(empty)?
                .block(y * w * 4, &mut buffer[..len])?;
        }
        let refs = buffers
            .iter()
            .map(|src| src[..len].as_chunks::<4>().0)
            .collect::<Vec<_>>();
        mix(&refs, plan.effect.mode, &mut strip[..len], stop).ok_or_else(cancelled)?;
        for j in 0..n {
            let from = (j * w + left) * 4;
            let to = ((y + j - top) * width) * 4;
            let colors = &strip[from..from + width * 4];
            rgba[to..to + colors.len()].copy_from_slice(colors);
            let start = (y + j) * w + left;
            let area = &coverage.alpha[start..start + width];
            visible |= area
                .iter()
                .zip(colors.as_chunks::<4>().0)
                .any(|(a, p)| *a > 0 && p[3] > 0);
            mask.extend_from_slice(area);
        }
    }
    if !visible {
        return Err(empty());
    }
    let scale = [width as f32 / w as f32, height as f32 / h as f32];
    Ok(ComposeLayer {
        id: String::new(),
        name: plan.effect.name(),
        opacity: plan.strength as f32 / 100.,
        kind: ComposeLayerKind::PixelLayer {
            width: width as u32,
            height: height as u32,
            rgba8: Arc::new(rgba),
        },
        mask: Some(ComposeLayerMask::new(width as u32, height as u32, mask)),
        transform: LayerTransform {
            offset_uv: [
                left as f32 / w as f32 + 0.5 * scale[0] - 0.5,
                top as f32 / h as f32 + 0.5 * scale[1] - 0.5,
            ],
            scale,
            ..Default::default()
        },
        ..Default::default()
    })
}
