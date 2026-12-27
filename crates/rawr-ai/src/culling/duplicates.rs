use std::path::PathBuf;

/// Computes a 64-bit perceptual difference hash (`dHash`) by area-averaging the image
/// to a `9x8` grayscale grid and comparing adjacent horizontal pixels.
pub fn compute_dhash64(rgb8: &[u8], width: u32, height: u32) -> u64 {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || rgb8.len() < w.saturating_mul(h).saturating_mul(3) {
        return 0;
    }

    const GW: usize = 9;
    const GH: usize = 8;
    let mut grid = [0.0f32; GW * GH];

    for gy in 0..GH {
        let y0 = (gy * h) / GH;
        let y1 = (((gy + 1) * h) / GH).max(y0 + 1).min(h);
        for gx in 0..GW {
            let x0 = (gx * w) / GW;
            let x1 = (((gx + 1) * w) / GW).max(x0 + 1).min(w);

            let mut sum = 0.0f32;
            let mut cnt = 0.0f32;
            for y in y0..y1 {
                let row = y * w;
                for x in x0..x1 {
                    let idx = (row + x) * 3;
                    let luma = 0.299 * rgb8[idx] as f32
                        + 0.587 * rgb8[idx + 1] as f32
                        + 0.114 * rgb8[idx + 2] as f32;
                    sum += luma;
                    cnt += 1.0;
                }
            }
            grid[gy * GW + gx] = sum / cnt.max(1.0);
        }
    }

    let mut hash = 0u64;
    let mut bit = 0u32;
    for gy in 0..GH {
        let row = gy * GW;
        for gx in 0..8 {
            if grid[row + gx] > grid[row + gx + 1] {
                hash |= 1u64 << bit;
            }
            bit += 1;
        }
    }
    hash
}

/// Computes the Hamming distance (`0..=64`) between two 64-bit perceptual hashes.
#[inline]
pub fn hamming_distance(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}

/// Groups visually similar photos whose dHash Hamming distance is `<= max_hamming`
/// via connected components, returning only groups containing at least 2 photos.
pub fn group_visual_duplicates(items: &[(PathBuf, u64)], max_hamming: u32) -> Vec<Vec<PathBuf>> {
    let n = items.len();
    if n < 2 {
        return Vec::new();
    }

    let mut parent: Vec<usize> = (0..n).collect();
    fn find(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    fn union(parent: &mut [usize], a: usize, b: usize) {
        let ra = find(parent, a);
        let rb = find(parent, b);
        if ra != rb {
            if ra < rb {
                parent[rb] = ra;
            } else {
                parent[ra] = rb;
            }
        }
    }

    for (i, (_, hi)) in items.iter().enumerate() {
        for (j, (_, hj)) in items.iter().enumerate().skip(i + 1) {
            if hamming_distance(*hi, *hj) <= max_hamming {
                union(&mut parent, i, j);
            }
        }
    }

    let mut buckets: Vec<Vec<PathBuf>> = vec![Vec::new(); n];
    for (i, (path, _)) in items.iter().enumerate() {
        let root = find(&mut parent, i);
        buckets[root].push(path.clone());
    }

    buckets.into_iter().filter(|g| g.len() >= 2).collect()
}
