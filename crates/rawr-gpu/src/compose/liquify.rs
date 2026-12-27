use super::cpu_blend::{f32_to_u8, f32_to_u16, sample_bilinear_rgba8, sample_bilinear_rgba16};
use rawr_core::LiquifyMesh;
use rayon::prelude::*;

// ============================================================================
// Liquify Displacement Renderer
// ============================================================================

/// Warps `src_rgba8` using a non-destructive [`LiquifyMesh`] via parallel bilinear resampling.
///
/// Returns a fast copy when `mesh.is_identity()` is `true`.
pub fn apply_liquify_mesh(
    src_rgba8: &[u8],
    width: u32,
    height: u32,
    mesh: &LiquifyMesh,
) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || src_rgba8.len() != w * h * 4 || mesh.is_identity() {
        return src_rgba8.to_vec();
    }

    let mut out = vec![0u8; w * h * 4];
    out.par_chunks_exact_mut(w * 4)
        .enumerate()
        .for_each(|(y, out_row)| {
            let v = (y as f32 + 0.5) / height as f32;
            for x in 0..w {
                let u = (x as f32 + 0.5) / width as f32;
                let [dx, dy] = mesh.sample_displacement(u, v);
                let su = (u - dx).clamp(0.0, 1.0);
                let sv = (v - dy).clamp(0.0, 1.0);
                let px_val = sample_bilinear_rgba8(src_rgba8, width, height, su, sv);
                let px = x * 4;
                out_row[px] = f32_to_u8(px_val[0]);
                out_row[px + 1] = f32_to_u8(px_val[1]);
                out_row[px + 2] = f32_to_u8(px_val[2]);
                out_row[px + 3] = f32_to_u8(px_val[3]);
            }
        });
    out
}

/// Native 16-bit displacement warp using [`LiquifyMesh`] via parallel bilinear resampling.
pub(super) fn apply_liquify_mesh_rgba16(
    src_rgba16: &[u16],
    width: u32,
    height: u32,
    mesh: &LiquifyMesh,
) -> Vec<u16> {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || src_rgba16.len() != w * h * 4 || mesh.is_identity() {
        return src_rgba16.to_vec();
    }

    let mut out = vec![0u16; w * h * 4];
    out.par_chunks_exact_mut(w * 4)
        .enumerate()
        .for_each(|(y, out_row)| {
            let v = (y as f32 + 0.5) / height as f32;
            for x in 0..w {
                let u = (x as f32 + 0.5) / width as f32;
                let [dx, dy] = mesh.sample_displacement(u, v);
                let su = (u - dx).clamp(0.0, 1.0);
                let sv = (v - dy).clamp(0.0, 1.0);
                let px_val = sample_bilinear_rgba16(src_rgba16, width, height, su, sv);
                let px = x * 4;
                out_row[px] = f32_to_u16(px_val[0]);
                out_row[px + 1] = f32_to_u16(px_val[1]);
                out_row[px + 2] = f32_to_u16(px_val[2]);
                out_row[px + 3] = f32_to_u16(px_val[3]);
            }
        });
    out
}
