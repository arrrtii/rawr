// Stage A5: Cached Optics (Unified 2D Profile Field + Analytical Manual Overrides),
// Perspective/Crop Geometry, Catmull-Rom Bicubic Resampling, Non-Destructive Spot
// Healing, and Edge-Preserving OKLab Chroma/Luminance Denoising.
//
// Operates in Linear Rec.2020 and caches its output in VRAM so downstream lighting
// and color grading sliders never pay optics or denoising cost.

struct SpotGpu {
    target_source: vec4<f32>, // xy = target UV, zw = source UV
    params: vec4<f32>,        // x = radius, y = feather, z = opacity, w = is_heal (>0.5)
};

struct OpticsDenoiseParams {
    width: u32,
    height: u32,
    spot_count: u32,
    // bit 0: use_optics_field, bit 1: field_has_tca, bit 2: field_has_vignette, bit 3: use_bicubic
    flags: u32,
    // Manual radial distortion [a, b, c, d] in Hugin coords (r = 1 at min(W, H) / 2)
    distortion_abcd: vec4<f32>,
    // Manual radial vignetting [k1, k2, k3, 0] in half-diagonal coords (r = 1 at corners)
    vignette_k123: vec4<f32>,
    // [manual_tca_red_scale, manual_tca_blue_scale, defringe_purple, defringe_green]
    tca_defringe: vec4<f32>,
    // [denoise_luma, denoise_chroma, field_w, field_h]
    denoise: vec4<f32>,
    // 3x3 inverse geometry homography (output UV -> source UV)
    geom_r0: vec4<f32>,
    geom_r1: vec4<f32>,
    geom_r2: vec4<f32>,
};

@group(0) @binding(0) var base_tex: texture_2d<f32>;
@group(0) @binding(1) var linear_sampler: sampler;
@group(0) @binding(2) var<uniform> params: OpticsDenoiseParams;
@group(0) @binding(3) var<storage, read> spots: array<SpotGpu>;
@group(0) @binding(4) var out_tex: texture_storage_2d<rgba16float, write>;
// Baked 128x128 Rgba32Float profile displacement/vignette field (non-filterable, manual bilinear).
// field_a: (du_g, dv_g, du_r, dv_r), field_b: (du_b, dv_b, vig_gain, 0.0)
@group(0) @binding(5) var optics_field_a: texture_2d<f32>;
@group(0) @binding(6) var optics_field_b: texture_2d<f32>;

fn luma2020(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2627, 0.6780, 0.0593));
}

fn in_unit_bounds(uv: vec2<f32>) -> bool {
    return uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0;
}

// Manual 4-tap bilinear lookup on non-filterable Rgba32Float textures (100% portable across
// DX12, Metal, Vulkan, and OpenGL with full 32-bit float coordinate precision).
fn bilerp_field(tex: texture_2d<f32>, uv: vec2<f32>) -> vec4<f32> {
    let fw = max(params.denoise.z, 2.0);
    let fh = max(params.denoise.w, 2.0);
    let max_x = i32(fw) - 1;
    let max_y = i32(fh) - 1;

    let fx = clamp(uv.x, 0.0, 1.0) * (fw - 1.0);
    let fy = clamp(uv.y, 0.0, 1.0) * (fh - 1.0);
    let x0 = clamp(i32(floor(fx)), 0, max_x);
    let y0 = clamp(i32(floor(fy)), 0, max_y);
    let x1 = min(x0 + 1, max_x);
    let y1 = min(y0 + 1, max_y);
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);

    let c00 = textureLoad(tex, vec2<i32>(x0, y0), 0);
    let c10 = textureLoad(tex, vec2<i32>(x1, y0), 0);
    let c01 = textureLoad(tex, vec2<i32>(x0, y1), 0);
    let c11 = textureLoad(tex, vec2<i32>(x1, y1), 0);

    let top = mix(c00, c10, tx);
    let bot = mix(c01, c11, tx);
    return mix(top, bot, ty);
}

// Fast 5-tap Catmull-Rom bicubic resampling using hardware bilinear taps.
// Preserves crisp corner detail when unwarping heavy wide-angle distortion or perspective.
fn sample_base_catmull_rom(uv: vec2<f32>) -> vec3<f32> {
    let tex_size = vec2<f32>(f32(params.width), f32(params.height));
    let inv_size = vec2<f32>(1.0) / max(tex_size, vec2<f32>(1.0));
    let sample_pos = uv * tex_size;
    let tex_pos1 = floor(sample_pos - vec2<f32>(0.5)) + vec2<f32>(0.5);
    let f = sample_pos - tex_pos1;

    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);

    let w12 = w1 + w2;
    let offset12 = w2 / max(w12, vec2<f32>(1e-5));

    let p0 = (tex_pos1 - vec2<f32>(1.0)) * inv_size;
    let p3 = (tex_pos1 + vec2<f32>(2.0)) * inv_size;
    let p12 = (tex_pos1 + offset12) * inv_size;

    let s_top = textureSampleLevel(base_tex, linear_sampler, vec2<f32>(p12.x, p0.y), 0.0).rgb;
    let s_left = textureSampleLevel(base_tex, linear_sampler, vec2<f32>(p0.x, p12.y), 0.0).rgb;
    let s_mid = textureSampleLevel(base_tex, linear_sampler, vec2<f32>(p12.x, p12.y), 0.0).rgb;
    let s_right = textureSampleLevel(base_tex, linear_sampler, vec2<f32>(p3.x, p12.y), 0.0).rgb;
    let s_bot = textureSampleLevel(base_tex, linear_sampler, vec2<f32>(p12.x, p3.y), 0.0).rgb;

    let wt = w12.x * w0.y;
    let wl = w0.x * w12.y;
    let wm = w12.x * w12.y;
    let wr = w3.x * w12.y;
    let wb = w12.x * w3.y;
    let w_sum = max(wt + wl + wm + wr + wb, 1e-5);

    let result = (s_top * wt + s_left * wl + s_mid * wm + s_right * wr + s_bot * wb) / w_sum;
    return max(result, vec3<f32>(0.0));
}

fn sample_base_rgb(uv: vec2<f32>, use_bicubic: bool) -> vec3<f32> {
    if (!in_unit_bounds(uv)) {
        return vec3<f32>(0.0);
    }
    if (use_bicubic) {
        return sample_base_catmull_rom(uv);
    }
    return textureSampleLevel(base_tex, linear_sampler, uv, 0.0).rgb;
}

// Applies manual radial distortion in proper Hugin coordinates (r = 1.0 at min(W, H) / 2,
// invariant between landscape and portrait images).
fn apply_manual_distortion(uv: vec2<f32>, abcd: vec4<f32>) -> vec2<f32> {
    let dims = vec2<f32>(f32(params.width), f32(params.height));
    let min_dim = max(min(dims.x, dims.y), 1.0);
    let scale_xy = dims / min_dim;
    let centered = (uv - vec2<f32>(0.5)) * 2.0 * scale_xy;
    let r = length(centered);
    let r2 = r * r;
    let dist_scale = abcd.x * r2 * r + abcd.y * r2 + abcd.z * r + abcd.w;
    return vec2<f32>(0.5) + (centered * dist_scale) / (2.0 * scale_xy);
}

// Applies inverse crop/straighten/perspective homography + 2D profile optics field
// (Lensfun / Embedded RAW / Adobe LCP) + analytical manual distortion/TCA/vignette/defringe.
fn sample_optics_rgb(out_uv: vec2<f32>) -> vec3<f32> {
    let h = vec3<f32>(
        dot(params.geom_r0.xyz, vec3<f32>(out_uv, 1.0)),
        dot(params.geom_r1.xyz, vec3<f32>(out_uv, 1.0)),
        dot(params.geom_r2.xyz, vec3<f32>(out_uv, 1.0)),
    );
    let denom = select(-max(abs(h.z), 1e-4), max(abs(h.z), 1e-4), h.z >= 0.0);
    let src_uv = h.xy / denom;

    if (!in_unit_bounds(src_uv)) {
        return vec3<f32>(0.0);
    }

    var g_uv = src_uv;
    var r_uv = src_uv;
    var b_uv = src_uv;
    var profile_vig: f32 = 1.0;

    let use_field = (params.flags & 1u) != 0u;
    let field_has_tca = (params.flags & 2u) != 0u;
    let field_has_vig = (params.flags & 4u) != 0u;
    let use_bicubic = (params.flags & 8u) != 0u;

    if (use_field) {
        let fa = bilerp_field(optics_field_a, src_uv);
        let fb = bilerp_field(optics_field_b, src_uv);
        g_uv = src_uv + fa.xy;
        r_uv = select(g_uv, src_uv + fa.zw, field_has_tca);
        b_uv = select(g_uv, src_uv + fb.xy, field_has_tca);
        profile_vig = select(1.0, fb.z, field_has_vig);
    }

    // Layer analytical manual radial distortion slider cleanly on top of any profile field.
    let abcd = params.distortion_abcd;
    let has_manual_dist = abs(abcd.x) > 1e-6 || abs(abcd.y) > 1e-6 || abs(abcd.z) > 1e-6 || abs(abcd.w - 1.0) > 1e-6;
    if (has_manual_dist) {
        let g_warped = apply_manual_distortion(g_uv, abcd);
        let delta = g_warped - g_uv;
        g_uv = g_warped;
        r_uv += delta;
        b_uv += delta;
    }

    // Layer analytical manual TCA sliders cleanly on top.
    let kr = params.tca_defringe.x;
    let kb = params.tca_defringe.y;
    let has_manual_tca = abs(kr - 1.0) > 1e-5 || abs(kb - 1.0) > 1e-5;
    if (has_manual_tca) {
        r_uv = vec2<f32>(0.5) + (r_uv - vec2<f32>(0.5)) * kr;
        b_uv = vec2<f32>(0.5) + (b_uv - vec2<f32>(0.5)) * kb;
    }

    let do_split_tca = field_has_tca || has_manual_tca;
    let sharp_resample = use_bicubic || has_manual_dist || do_split_tca;

    var rgb: vec3<f32>;
    if (do_split_tca) {
        let r_ch = sample_base_rgb(r_uv, sharp_resample).r;
        let g_ch = sample_base_rgb(g_uv, sharp_resample).g;
        let b_ch = sample_base_rgb(b_uv, sharp_resample).b;
        rgb = vec3<f32>(r_ch, g_ch, b_ch);
    } else {
        rgb = sample_base_rgb(g_uv, sharp_resample);
    }

    // Apply baked profile vignetting gain (already evaluated in sensor coordinates).
    if (field_has_vig) {
        rgb *= profile_vig;
    }

    // Layer manual radial vignetting recovery using half-diagonal sensor radius (r = 1 at corners).
    let vk = params.vignette_k123;
    if (abs(vk.x) > 1e-4 || abs(vk.y) > 1e-4 || abs(vk.z) > 1e-4) {
        let dims = vec2<f32>(f32(params.width), f32(params.height));
        let half_diag2 = max(dot(dims * 0.5, dims * 0.5), 1.0);
        let d_px = (g_uv - vec2<f32>(0.5)) * dims;
        let r2 = dot(d_px, d_px) / half_diag2;
        let r4 = r2 * r2;
        let r6 = r4 * r2;
        let vig = clamp(1.0 + vk.x * r2 + vk.y * r4 + vk.z * r6, 0.25, 3.0);
        rgb /= vig;
    }

    // Axial purple / green fringe suppression
    let dp = params.tca_defringe.z;
    let dg = params.tca_defringe.w;
    if (dp > 1e-3 || dg > 1e-3) {
        let y = luma2020(rgb);
        let purple = max(min(rgb.r, rgb.b) - rgb.g, 0.0);
        if (dp > 1e-3 && purple > 0.01) {
            let amt = clamp(purple * 6.0 * dp, 0.0, 0.85);
            rgb = mix(rgb, vec3<f32>(y), amt);
        }
        let green = max(rgb.g - max(rgb.r, rgb.b), 0.0);
        if (dg > 1e-3 && green > 0.01) {
            let amt = clamp(green * 5.0 * dg, 0.0, 0.85);
            rgb = mix(rgb, vec3<f32>(y), amt);
        }
    }

    return max(rgb, vec3<f32>(0.0));
}

// Non-destructive Spot Removal / Healing Patches (Phase 4)
fn apply_spots(uv: vec2<f32>, base_col: vec3<f32>) -> vec3<f32> {
    if (params.spot_count == 0u) {
        return base_col;
    }
    let aspect = f32(params.width) / max(f32(params.height), 1.0);
    var col = base_col;
    let count = min(params.spot_count, arrayLength(&spots));

    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let sp = spots[i];
        let tgt = sp.target_source.xy;
        let source = sp.target_source.zw;
        let radius = max(sp.params.x, 1e-4);
        let feather = clamp(sp.params.y, 0.05, 1.0);
        let opacity = clamp(sp.params.z, 0.0, 1.0);
        let is_heal = sp.params.w > 0.5;

        let d = length((uv - tgt) * vec2<f32>(aspect, 1.0));
        if (d < radius) {
            let inner = radius * (1.0 - feather);
            let w = (1.0 - smoothstep(inner, radius, d)) * opacity;
            let src_uv = uv - tgt + source;
            let src_col = sample_optics_rgb(src_uv);

            var patch_col = src_col;
            if (is_heal) {
                // Seamless illumination-matched healing: match average ring color around target vs source
                let ring_off = radius * 1.15;
                let ring_offsets = array<vec2<f32>, 4>(
                    vec2<f32>(ring_off / aspect, 0.0),
                    vec2<f32>(-ring_off / aspect, 0.0),
                    vec2<f32>(0.0, ring_off),
                    vec2<f32>(0.0, -ring_off),
                );
                var tgt_ring = vec3<f32>(0.0);
                var src_ring = vec3<f32>(0.0);
                for (var k: u32 = 0u; k < 8u; k = k + 1u) {
                    let off = ring_offsets[k & 3u];
                    let sample_uv = select(source + off, tgt + off, k < 4u);
                    let ring_col = sample_optics_rgb(sample_uv);
                    if (k < 4u) {
                        tgt_ring += ring_col;
                    } else {
                        src_ring += ring_col;
                    }
                }
                tgt_ring *= 0.25;
                src_ring *= 0.25;
                let ratio = clamp((tgt_ring + vec3<f32>(0.01)) / (src_ring + vec3<f32>(0.01)), vec3<f32>(0.35), vec3<f32>(2.8));
                patch_col = src_col * ratio;
            }
            col = mix(col, patch_col, w);
        }
    }
    return max(col, vec3<f32>(0.0));
}

// Shared 20x20 workgroup tile (16x16 interior + 2px halo) caching post-spot optics RGB
// so the 5x5 bilateral denoise reads healed neighbors and avoids 25x redundant texture gathers.
var<workgroup> tile: array<vec4<f32>, 400>;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(local_invocation_index) local_idx: u32,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let w = i32(params.width);
    let h = i32(params.height);
    let inv_size = vec2<f32>(1.0 / max(f32(params.width), 1.0), 1.0 / max(f32(params.height), 1.0));

    // Edge-preserving joint bilateral Luma + Chroma denoise in Linear Rec.2020
    let dn_luma = params.denoise.x * 0.01;
    let dn_chroma = params.denoise.y * 0.01;
    let do_denoise = (dn_luma > 0.005 || dn_chroma > 0.005);

    if (do_denoise) {
        let wg_origin = vec2<i32>(i32(wg_id.x) * 16, i32(wg_id.y) * 16);
        let max_x = max(w - 1, 0);
        let max_y = max(h - 1, 0);

        for (var idx: u32 = local_idx; idx < 400u; idx = idx + 256u) {
            let tx = i32(idx % 20u);
            let ty = i32(idx / 20u);
            let gx = clamp(wg_origin.x + tx - 2, 0, max_x);
            let gy = clamp(wg_origin.y + ty - 2, 0, max_y);
            let tuv = (vec2<f32>(f32(gx), f32(gy)) + vec2<f32>(0.5)) * inv_size;
            tile[idx] = vec4<f32>(apply_spots(tuv, sample_optics_rgb(tuv)), 0.0);
        }
    }

    // Keep workgroupBarrier() in unconditional top-level control flow: Windows DX12 WARP
    // (d3d10warp.dll) crashes with STATUS_ACCESS_VIOLATION when GroupMemoryBarrierWithGroupSync
    // is emitted inside a conditional branch.
    workgroupBarrier();

    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    if (do_denoise) {
        let lx = i32(lid.x) + 2;
        let ly = i32(lid.y) + 2;
        var center = tile[ly * 20 + lx].rgb;

        let center_y = luma2020(center);
        let sigma_l = max(0.015 + dn_luma * 0.14 * max(center_y, 0.05), 0.005);
        let sigma_c = max(0.03 + dn_chroma * 0.28 * max(center_y, 0.05), 0.01);

        var sum_y: f32 = 0.0;
        var w_y: f32 = 0.0;
        var sum_c = vec3<f32>(0.0);
        var w_c: f32 = 0.0;

        for (var dy: i32 = -2; dy <= 2; dy = dy + 1) {
            let row_off = (ly + dy) * 20;
            for (var dx: i32 = -2; dx <= 2; dx = dx + 1) {
                let d2 = f32(dx * dx + dy * dy);
                let sp_w = exp(-d2 * 0.18);
                let sample_c = tile[row_off + (lx + dx)].rgb;
                let ny = luma2020(sample_c);
                let diff_y = abs(ny - center_y);

                let wl = sp_w * exp(-(diff_y * diff_y) / (2.0 * sigma_l * sigma_l));
                sum_y += ny * wl;
                w_y += wl;

                let wc = sp_w * exp(-(diff_y * diff_y) / (2.0 * sigma_c * sigma_c));
                let chroma_ratio = sample_c / max(ny, 1e-4);
                sum_c += chroma_ratio * wc;
                w_c += wc;
            }
        }

        let filtered_y = mix(center_y, sum_y / max(w_y, 1e-5), clamp(dn_luma, 0.0, 1.0));
        let avg_chroma = sum_c / max(w_c, 1e-5);
        let orig_chroma = center / max(center_y, 1e-4);
        let final_chroma = mix(orig_chroma, avg_chroma, clamp(dn_chroma, 0.0, 1.0));
        center = max(final_chroma * filtered_y, vec3<f32>(0.0));

        textureStore(out_tex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(center, 1.0));
        return;
    }

    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5)) * inv_size;
    let center = apply_spots(uv, sample_optics_rgb(uv));
    textureStore(out_tex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(center, 1.0));
}
