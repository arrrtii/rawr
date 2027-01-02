//! Sequential row reader. RGB planes are interleaved into the final buffer
//! directly. Bayer interpolation needs only three input scanlines.
use super::{FitsError, FitsLinear, Header, check, count};
use rawr_color::SRGB_TO_REC2020;
use rawr_core::CfaPattern;
use rayon::prelude::*;
use std::fs::File;
use std::io::{Read, Seek};
use std::sync::atomic::AtomicBool;

struct Rows<'a> {
    file: &'a mut File,
    header: &'a Header,
    bytes: Vec<u8>,
    divisor: f64,
    next: usize,
}

impl<'a> Rows<'a> {
    fn new(file: &'a mut File, header: &'a Header) -> Self {
        let divisor = match header.bitpix {
            8 => u8::MAX as f64,
            16 => u16::MAX as f64,
            32 => u32::MAX as f64,
            _ => 1.,
        };
        Self {
            file,
            header,
            divisor,
            next: 0,
            bytes: vec![0; header.width * usize::from(header.bitpix.unsigned_abs() / 8)],
        }
    }

    fn read(&mut self, line: usize, values: &mut [f32]) -> Result<(), FitsError> {
        if line != self.next {
            let skip = (line as i64 - self.next as i64) * self.bytes.len() as i64;
            self.file.seek_relative(skip)?;
        }
        self.file.read_exact(&mut self.bytes)?;
        self.next = line + 1;
        let h = self.header;
        let convert = |sample: f64| {
            if Some(sample) == h.blank {
                return Err(FitsError::InvalidPixel);
            }
            let v = ((sample * h.scale + h.zero) / self.divisor) as f32;
            v.is_finite().then_some(v).ok_or(FitsError::InvalidPixel)
        };
        macro_rules! read_row {
            ($type:ty) => {{
                let (samples, _) = self.bytes.as_chunks::<{ std::mem::size_of::<$type>() }>();
                for (&bytes, value) in samples.iter().zip(values.iter_mut()) {
                    *value = convert(f64::from(<$type>::from_be_bytes(bytes)))?;
                }
            }};
        }
        match h.bitpix {
            8 => read_row!(u8),
            16 => read_row!(i16),
            32 => read_row!(i32),
            -32 => read_row!(f32),
            -64 => read_row!(f64),
            _ => return Err(FitsError::Keyword("BITPIX")),
        }
        Ok(())
    }
}

struct Grid {
    x: Vec<usize>,
    y: Vec<usize>,
}

impl Grid {
    fn new(h: &Header, edge: usize) -> Self {
        let source_edge = h.width.max(h.height);
        let sample = |len: usize| {
            let n = if source_edge <= edge {
                len
            } else {
                ((len as u64 * edge as u64 + (source_edge / 2) as u64) / source_edge as u64).max(1)
                    as usize
            };
            (0..n)
                .map(|p| (((2 * p + 1) as u64 * len as u64) / (2 * n) as u64) as usize)
                .collect()
        };
        Self {
            x: sample(h.width),
            y: sample(h.height),
        }
    }

    fn row<'a>(&self, image: &'a mut [[f32; 3]], bottom_up: bool, i: usize) -> &'a mut [[f32; 3]] {
        let y = if bottom_up { self.y.len() - 1 - i } else { i };
        let w = self.x.len();
        &mut image[y * w..(y + 1) * w]
    }
}

pub(super) fn read(
    file: &mut File,
    h: &Header,
    max_edge: usize,
    cancel: &AtomicBool,
) -> Result<FitsLinear, FitsError> {
    check(cancel)?;
    let grid = Grid::new(h, max_edge);
    let (w, height) = (grid.x.len(), grid.y.len());
    let n = count(w, height)?;
    let mut image = Vec::new();
    image
        .try_reserve_exact(n)
        .map_err(|_| FitsError::Allocation)?;
    image.resize(n, [0.; 3]);
    let mut input = Rows::new(file, h);
    if let Some(cfa) = &h.bayer {
        bayer(&mut input, cfa, &grid, &mut image, cancel)?;
    } else {
        let mut line = vec![0.; h.width];
        for channel in 0..h.planes {
            for (i, &y) in grid.y.iter().enumerate() {
                check(cancel)?;
                input.read(channel * h.height + y, &mut line)?;
                let dest = grid.row(&mut image, h.bottom_up, i);
                if h.planes == 1 {
                    for (dst, &x) in dest.iter_mut().zip(&grid.x) {
                        *dst = [line[x]; 3];
                    }
                } else {
                    for (dst, &x) in dest.iter_mut().zip(&grid.x) {
                        dst[channel] = line[x];
                    }
                }
            }
        }
    }
    if !h.rec2020 && (h.planes == 3 || h.bayer.is_some()) {
        image.par_chunks_mut(8192).try_for_each(|chunk| {
            check(cancel)?;
            for p in chunk {
                *p = SRGB_TO_REC2020.mul_vec(*p);
                if !p.iter().all(|v| v.is_finite()) {
                    return Err(FitsError::InvalidPixel);
                }
            }
            Ok(())
        })?;
    }
    check(cancel)?;
    Ok((w as u32, height as u32, image))
}

/// Sequentially reads a single-plane FITS image into canonical top-down `f32`
/// sensor samples, applying FITS scaling, `BLANK`/finiteness checks, and
/// `ROWORDER` vertical flipping without demosaicing or color conversion.
pub(super) fn read_plane(
    file: &mut File,
    h: &Header,
    cancel: &AtomicBool,
) -> Result<(u32, u32, Vec<f32>), FitsError> {
    check(cancel)?;
    if h.planes != 1 {
        return Err(FitsError::Layout(
            "expected a single-plane FITS image for sensor-plane decode",
        ));
    }
    let n = count(h.width, h.height)?;
    let mut plane = Vec::new();
    plane
        .try_reserve_exact(n)
        .map_err(|_| FitsError::Allocation)?;
    plane.resize(n, 0.0);
    let mut input = Rows::new(file, h);
    for file_y in 0..h.height {
        check(cancel)?;
        let out_y = if h.bottom_up {
            h.height - 1 - file_y
        } else {
            file_y
        };
        let row_start = out_y * h.width;
        input.read(file_y, &mut plane[row_start..row_start + h.width])?;
    }
    check(cancel)?;
    Ok((h.width as u32, h.height as u32, plane))
}

fn bayer(
    input: &mut Rows<'_>,
    cfa: &CfaPattern,
    grid: &Grid,
    image: &mut [[f32; 3]],
    cancel: &AtomicBool,
) -> Result<(), FitsError> {
    let h = input.header;
    let mut window = [vec![0.; h.width], vec![0.; h.width], vec![0.; h.width]];
    // Mirror border samples without changing CFA parity.
    let neighbors = |p: usize, n: usize| {
        (
            if p == 0 { 1 } else { p - 1 },
            if p + 1 == n { p - 1 } else { p + 1 },
        )
    };
    for (i, &y) in grid.y.iter().enumerate() {
        check(cancel)?;
        let (up, down) = neighbors(y, h.height);
        for line in y.saturating_sub(1).max(input.next)..=(y + 1).min(h.height - 1) {
            input.read(line, &mut window[line % 3])?;
        }
        let (prev, cur, next) = (&window[up % 3], &window[y % 3], &window[down % 3]);
        let dest = grid.row(image, h.bottom_up, i);
        let sensor_y = if h.bottom_up { h.height - 1 - y } else { y };
        for (dst, &x) in dest.iter_mut().zip(&grid.x) {
            let (left, right) = neighbors(x, h.width);
            let channel = cfa.color_at(x, sensor_y) as usize;
            dst[channel] = cur[x];
            let across = cur[left] * 0.5 + cur[right] * 0.5;
            let vertical = prev[x] * 0.5 + next[x] * 0.5;
            if channel == 1 {
                let other = cfa.color_at(left, sensor_y) as usize;
                dst[other] = across;
                dst[2 - other] = vertical;
            } else {
                dst[1] = across * 0.5 + vertical * 0.5;
                dst[2 - channel] =
                    prev[left] * 0.25 + prev[right] * 0.25 + next[left] * 0.25 + next[right] * 0.25;
            }
        }
    }
    Ok(())
}
