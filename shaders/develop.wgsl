// Full Scene-Referred Interactive Develop Compute Shader (Phases 2, 3 & 4).
//
// Features:
// - Camera Calibration (RGB primary shifts)
// - Luminance-preserving White Balance + Linear Exposure + Dark-Channel Dehaze
// - Multi-Scale Edge-Aware Halo-Free Shadows/Highlights/Whites/Blacks/Contrast/Clarity/Texture
// - Unified Local Mask Stack (Linear Gradient, Radial Gradient, Brush Dabs, Luma/Color Range)
// - Perceptual OKLab/OKLCH Vibrance, Saturation, 8-Band HSL, 3-Way Color Grading, 8-Band B&W
// - AgX / Sigmoid / Neutral Display Transform + Tone Curve 1D LUTs + Optional .cube 3D LUT
// - Edge-Masked Sharpening + Highlight-Preserving Vignette + Organic Film Grain
// - Clipping Blinkies, Focus Peaking, Visualize Sensor Spots, and Mask Overlay

struct SubMaskGpu {
    // kind: 0=LinearGrad, 1=RadialGrad, 2=BrushDab, 3=LumaRange, 4=ColorRange, 5=RasterAiMask
    // op:   0=Add, 1=Subtract, 2=Intersect
    header: vec4<u32>, // x = kind, y = op, z = mask_index, w = flags (bit0: invert_inner/auto_mask, bit1: submask_inverted, bits8..11: raster layer 0..15)
    p0: vec4<f32>,     // Linear: start.xy, end.xy | Radial: center.xy, radius.xy | Brush: pos.xy, r, feather | Range: min, max, feather, 0 | Color: L,a,b, tol | Raster: 0, 0, expand, feather
    p1: vec4<f32>,     // Radial: angle, feather, 0, 0 | Brush: flow, 0, 0, 0 | Color: feather, 0, 0, 0
};

struct MaskAdjustGpu {
    header: vec4<u32>, // x = enabled, y = inverted, z = sub_offset, w = sub_count
    adj0: vec4<f32>,   // x = opacity, y = exposure_ev, z = contrast, w = highlights
    adj1: vec4<f32>,   // x = shadows, y = temp, z = tint, w = saturation
    adj2: vec4<f32>,   // x = clarity, y = sharpness, z = texture, w = skin_smooth
    adj3: vec4<f32>,   // x = sharpen, y = denoise, z = curve_midtone, w = hue_shift
    adj4: vec4<f32>,   // x = whites, y = blacks, z = dehaze, w = 0
};

struct DevelopParams {
    dims: vec4<u32>,      // x=width, y=height, z=tone_mapper, w=flags (bit0=clip, bit1=focus_peak, bit2=vis_spots, bit3=bw_enabled, bit4=has_dcp, bit5=show_hdr_viz, bits8..15=camera_profile_id)
    mask_meta: vec4<u32>, // x=mask_count, y=submask_count, z=selected_mask_overlay (99=off), w=has_lut3d
    light0: vec4<f32>,    // x=exposure_mult, y=contrast, z=highlights, w=shadows
    light1: vec4<f32>,    // x=whites, y=blacks, z=temp_shift, w=tint_shift
    presence: vec4<f32>,  // x=texture, y=clarity, z=dehaze, w=vibrance
    color0: vec4<f32>,    // x=saturation, y=lut_strength, z=sharpen_amount, w=sharpen_masking
    effects: vec4<f32>,   // x=vignette_amount, y=vignette_mid, z=vignette_feather, w=grain_amount
    effects1: vec4<f32>,  // x=grain_size, y=grade_blending, z=grade_balance, w=0

    // 8-band HSL (packed into pairs of vec4)
    hsl_h0: vec4<f32>,
    hsl_h1: vec4<f32>,
    hsl_s0: vec4<f32>,
    hsl_s1: vec4<f32>,
    hsl_l0: vec4<f32>,
    hsl_l1: vec4<f32>,

    // 8-band B&W mix
    bw_m0: vec4<f32>,
    bw_m1: vec4<f32>,

    // 3-way Color Grading (x=hue_rad, y=sat_norm, z=luma, w=0)
    grade_shadows: vec4<f32>,
    grade_midtones: vec4<f32>,
    grade_highlights: vec4<f32>,

    // Camera calibration (r_hue, r_sat, g_hue, g_sat), (b_hue, b_sat, shadows_tint, 0)
    calib0: vec4<f32>,
    calib1: vec4<f32>,

    // Extra feature metadata & parameters
    extra_meta: vec4<u32>,          // x=point_color_count (0..8), y=point_color_viz_idx (99=off), z=red_eye_count (0..16), w=hdr_edit_flag
    lens_blur0: vec4<f32>,          // x=enabled, y=blur_amount_01, z=focal_depth, w=focal_range
    lens_blur1: vec4<f32>,          // x=bokeh_boost_01, y=blade_count, z=visualize_depth, w=has_depth_map
    pc_src: array<vec4<f32>, 8>,    // x=src_hue_rad, y=src_sat, z=src_luma, w=range_01
    pc_shift: array<vec4<f32>, 8>,  // x=hue_shift_rad, y=sat_shift_01, z=luma_shift_01, w=enabled
    red_eyes: array<vec4<f32>, 16>, // x=cx, y=cy, z=radius, w=pupil_darken_01
};

@group(0) @binding(0) var pre_tex: texture_2d<f32>;
@group(0) @binding(1) var detail_tex: texture_2d<f32>;
@group(0) @binding(2) var curve_lut_tex: texture_2d<f32>;
@group(0) @binding(3) var lut3d_tex: texture_3d<f32>;
@group(0) @binding(4) var linear_sampler: sampler;
@group(0) @binding(5) var<uniform> params: DevelopParams;
@group(0) @binding(6) var<storage, read> mask_adjs: array<MaskAdjustGpu>;
@group(0) @binding(7) var<storage, read> sub_masks: array<SubMaskGpu>;
@group(0) @binding(8) var out_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(9) var ai_masks_tex: texture_2d_array<f32>;
@group(0) @binding(10) var lens_blur_depth_tex: texture_2d<f32>;

const PI: f32 = 3.14159265;
const TAU: f32 = 6.28318530;

fn luma2020(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2627, 0.6780, 0.0593));
}

fn rec2020_to_linear_srgb(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        dot(vec3<f32>( 1.6604910, -0.5876411, -0.0728499), c),
        dot(vec3<f32>(-0.1245505,  1.1328999, -0.0083494), c),
        dot(vec3<f32>(-0.0181508, -0.1005789,  1.1187297), c),
    );
}

fn linear_to_srgb_ch(v: f32) -> f32 {
    let c = clamp(v, 0.0, 1.0);
    if (c <= 0.0031308) { return c * 12.92; }
    return 1.055 * pow(c, 1.0 / 2.4) - 0.055;
}

fn linear_to_srgb(v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(linear_to_srgb_ch(v.x), linear_to_srgb_ch(v.y), linear_to_srgb_ch(v.z));
}

fn cbrt_signed(x: f32) -> f32 {
    let ax = abs(x);
    if (ax <= 1e-12) {
        return 0.0;
    }
    return sign(x) * pow(ax, 1.0 / 3.0);
}

fn rec2020_to_oklab(c: vec3<f32>) -> vec3<f32> {
    let l = dot(vec3<f32>(0.6167597, 0.3601880, 0.0230523), c);
    let m = dot(vec3<f32>(0.2651316, 0.6358516, 0.0990168), c);
    let s = dot(vec3<f32>(0.1001279, 0.2038784, 0.6959937), c);
    let l_ = cbrt_signed(l);
    let m_ = cbrt_signed(m);
    let s_ = cbrt_signed(s);
    return vec3<f32>(
        0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
    );
}

fn oklab_to_rec2020(lab: vec3<f32>) -> vec3<f32> {
    let l_ = lab.x + 0.3963377774 * lab.y + 0.2158037573 * lab.z;
    let m_ = lab.x - 0.1055613458 * lab.y - 0.0638541728 * lab.z;
    let s_ = lab.x - 0.0894841775 * lab.y - 1.2914855480 * lab.z;
    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;
    return vec3<f32>(
        dot(vec3<f32>( 2.0942748, -1.1636892,  0.0694144), vec3<f32>(l, m, s)),
        dot(vec3<f32>(-0.8559862,  2.1046738, -0.2486876), vec3<f32>(l, m, s)),
        dot(vec3<f32>(-0.0507731, -0.4494391,  1.5002122), vec3<f32>(l, m, s)),
    );
}

fn apply_wb_shift(c: vec3<f32>, temp: f32, tint: f32) -> vec3<f32> {
    if (abs(temp) < 1e-4 && abs(tint) < 1e-4) { return c; }
    let t = temp * 0.0065;
    let g = tint * 0.0055;
    let mult = vec3<f32>(exp2(t + g * 0.45), exp2(-g * 0.55), exp2(-t + g * 0.45));
    let norm = luma2020(mult);
    return c * (mult / max(norm, 1e-4));
}

fn apply_calibration(c: vec3<f32>) -> vec3<f32> {
    let rh = params.calib0.x * 0.0025;
    let rs = 1.0 + params.calib0.y * 0.005;
    let gh = params.calib0.z * 0.0025;
    let gs = 1.0 + params.calib0.w * 0.005;
    let bh = params.calib1.x * 0.0025;
    let bs = 1.0 + params.calib1.y * 0.005;
    let st = params.calib1.z;
    let has_primaries = abs(rh) + abs(gh) + abs(bh) + abs(rs - 1.0) + abs(gs - 1.0) + abs(bs - 1.0) >= 1e-4;
    let has_shadow_tint = abs(st) >= 1e-4;
    if (!has_primaries && !has_shadow_tint) {
        return c;
    }

    var out_c = c;
    if (has_primaries) {
        let r_col = vec3<f32>(1.0, max(rh, 0.0), max(-rh, 0.0));
        let g_col = vec3<f32>(max(-gh, 0.0), 1.0, max(gh, 0.0));
        let b_col = vec3<f32>(max(bh, 0.0), max(-bh, 0.0), 1.0);
        // Neutralize white balance preservation
        let m0 = vec3<f32>(r_col.x, g_col.x, b_col.x);
        let m1 = vec3<f32>(r_col.y, g_col.y, b_col.y);
        let m2 = vec3<f32>(r_col.z, g_col.z, b_col.z);
        let shifted = vec3<f32>(
            dot(m0 / max(m0.x + m0.y + m0.z, 1e-4), out_c),
            dot(m1 / max(m1.x + m1.y + m1.z, 1e-4), out_c),
            dot(m2 / max(m2.x + m2.y + m2.z, 1e-4), out_c),
        );
        let y = luma2020(shifted);
        let sat_vec = vec3<f32>(rs, gs, bs);
        out_c = max(vec3<f32>(y) + (shifted - vec3<f32>(y)) * sat_vec, vec3<f32>(0.0));
    }

    // Smooth shadow-weighted Green (-100) <-> Magenta (+100) tint (Calibration -> Shadows)
    if (has_shadow_tint) {
        let y_sh = max(luma2020(out_c), 1e-6);
        let sh_ev = log2(y_sh / 0.18);
        let shadow_w = 1.0 - smoothstep(-3.2, 0.4, sh_ev);
        let g_shift = st * 0.0055 * shadow_w;
        let tint_mult = vec3<f32>(exp2(g_shift * 0.48), exp2(-g_shift * 0.56), exp2(g_shift * 0.48));
        let norm = max(luma2020(tint_mult), 1e-4);
        out_c = max(out_c * (tint_mult / norm), vec3<f32>(0.0));
    }

    return out_c;
}

// Halo-free multi-scale Shadows/Highlights/Whites/Blacks/Contrast/Clarity/Texture/Dehaze
fn apply_multiscale_tone(c_in: vec3<f32>, feat: vec4<f32>, detail_atten: f32) -> vec3<f32> {
    var c = c_in;
    // 1. Dark-Channel Dehaze in Linear Rec.2020
    let dehaze = params.presence.z * 0.01;
    if (abs(dehaze) > 1e-4) {
        let dark_veil = clamp(feat.w * params.light0.x, 0.0, 0.85);
        let t = clamp(1.0 - dehaze * 0.72 * dark_veil, 0.25, 1.85);
        let atmo = vec3<f32>(0.92);
        if (dehaze > 0.0) {
            c = max((c - atmo * (1.0 - t)) / t, vec3<f32>(0.0));
        } else {
            c = mix(c, atmo * 0.65, clamp(-dehaze * 0.45, 0.0, 0.65));
        }
    }

    let y = max(luma2020(c), 1e-6);
    let log_y = log2(y);
    let exp_offset = log2(max(params.light0.x, 1e-5));
    let fine_base = feat.x + exp_offset;
    let mid_base = feat.y + exp_offset;
    let coarse_base = feat.z + exp_offset;

    // Evaluate shadow/highlight zone weights on the edge-aware COARSE base luminance -> halo-free!
    let coarse_ev = coarse_base - log2(0.18);
    let shadow_w = 1.0 - smoothstep(-3.8, 0.6, coarse_ev);
    let highlight_w = smoothstep(-0.4, 3.2, coarse_ev);
    let black_w = 1.0 - smoothstep(-5.5, -1.2, coarse_ev);
    let white_w = smoothstep(0.7, 3.8, coarse_ev);

    let delta_tone_ev =
        (params.light0.w * 0.020) * shadow_w +
        (params.light0.z * 0.018) * highlight_w +
        (params.light1.y * 0.015) * black_w +
        (params.light1.x * 0.014) * white_w;

    // Multi-scale local contrast (Clarity = mid detail, Texture = fine detail)
    let fine_detail = clamp(log_y - fine_base, -2.0, 2.0) * detail_atten;
    let mid_detail = clamp(fine_base - mid_base, -2.5, 2.5) * detail_atten;
    let midtone_mask = smoothstep(-5.0, -1.5, coarse_ev) * (1.0 - smoothstep(1.8, 4.2, coarse_ev));
    let delta_detail_ev =
        (params.presence.x * 0.011) * fine_detail +
        (params.presence.y * 0.012) * mid_detail * midtone_mask;

    var y_out = y * exp2(delta_tone_ev + delta_detail_ev);

    // Midtone contrast pivoted around 18% middle gray
    let contrast_exp = pow(2.0, params.light0.y * 0.009);
    y_out = 0.18 * pow(max(y_out / 0.18, 1e-6), contrast_exp);

    let ratio = clamp(y_out / y, 0.0, 16.0);
    return max(c * ratio, vec3<f32>(0.0));
}

fn eval_submask(sm: SubMaskGpu, uv: vec2<f32>, aspect: f32, cur_lab: vec3<f32>) -> f32 {
    let kind = sm.header.x;
    var val: f32 = 0.0;
    switch kind {
        case 0u: {
            // Linear Gradient: start -> end
            let a = sm.p0.xy;
            let b = sm.p0.zw;
            let ab = b - a;
            let len2 = max(dot(ab, ab), 1e-6);
            let t = clamp(dot(uv - a, ab) / len2, 0.0, 1.0);
            val = 1.0 - smoothstep(0.0, 1.0, t);
        }
        case 1u: {
            // Radial Gradient (rotated ellipse; bit 0 = invert_inner)
            let center = sm.p0.xy;
            let rad = max(sm.p0.zw, vec2<f32>(1e-4));
            let ang = sm.p1.x;
            let feather = clamp(sm.p1.y, 0.01, 1.0);
            let d = (uv - center) * vec2<f32>(aspect, 1.0);
            let ca = cos(-ang);
            let sa = sin(-ang);
            let rot = vec2<f32>(d.x * ca - d.y * sa, d.x * sa + d.y * ca);
            let ell = length(rot / vec2<f32>(rad.x * aspect, rad.y));
            let inner = max(1.0 - feather, 0.0);
            let m = 1.0 - smoothstep(inner, 1.0, ell);
            val = select(m, 1.0 - m, (sm.header.w & 1u) != 0u);
        }
        case 2u: {
            // Brush Dab (bit 0 = GPU edge-aware Auto-Mask)
            let pos = sm.p0.xy;
            let rad = max(sm.p0.z, 1e-4);
            let feather = clamp(sm.p0.w, 0.05, 1.0);
            let flow = clamp(sm.p1.x, 0.0, 1.0);
            let dist = length((uv - pos) * vec2<f32>(aspect, 1.0));
            var cov = (1.0 - smoothstep(rad * (1.0 - feather), rad, dist)) * flow;
            if (cov > 1e-4 && (sm.header.w & 1u) != 0u) {
                let dab_uv = clamp(pos, vec2<f32>(0.0), vec2<f32>(1.0));
                let e = max(params.light0.x, 1e-4);
                let dab_c = max(textureSampleLevel(pre_tex, linear_sampler, dab_uv, 0.0).rgb, vec3<f32>(0.0)) * e;
                let px_c = max(textureSampleLevel(pre_tex, linear_sampler, uv, 0.0).rgb, vec3<f32>(0.0)) * e;
                // Soft monotonic perceptual tone compression before OKLab distance
                let dab_lab = rec2020_to_oklab(dab_c / (dab_c + vec3<f32>(0.25)));
                let px_lab = rec2020_to_oklab(px_c / (px_c + vec3<f32>(0.25)));
                let d_l = px_lab.x - dab_lab.x;
                let d_a = px_lab.y - dab_lab.y;
                let d_b = px_lab.z - dab_lab.z;
                let dist_sq = d_l * d_l + (d_a * d_a + d_b * d_b) * 2.2;
                let edge_sharpness: f32 = 36.0;
                cov *= exp(-dist_sq * edge_sharpness);
            }
            val = cov;
        }
        case 3u: {
            // Luminance Range
            let lo = sm.p0.x;
            let hi = sm.p0.y;
            let f = max(sm.p0.z, 0.01);
            let l = clamp(cur_lab.x, 0.0, 1.0);
            let low_e = smoothstep(lo - f, lo, l);
            let hi_e = 1.0 - smoothstep(hi, hi + f, l);
            val = low_e * hi_e;
        }
        case 4u: {
            // Color Range in OKLab
            let tgt = sm.p0.xyz;
            let tol = max(sm.p0.w, 0.01);
            let f = max(sm.p1.x, 0.01);
            let dist = length((cur_lab - tgt) * vec3<f32>(0.5, 1.4, 1.4));
            val = 1.0 - smoothstep(tol, tol + f, dist);
        }
        default: {
            // Semantic / AI Raster Alpha Mask (kind == 5u, bits 8..11 = layer index 0..15)
            // p0.z = raster_expand (-1..1), p0.w = raster_feather (0..1)
            let layer = i32(min((sm.header.w >> 8u) & 15u, 15u));
            let expand = clamp(sm.p0.z, -1.0, 1.0);
            let feather = clamp(sm.p0.w, 0.0, 1.0);
            if (feather <= 0.005 && abs(expand) <= 0.005) {
                val = textureSampleLevel(ai_masks_tex, linear_sampler, uv, layer, 0.0).r;
            } else {
                let rad = max(feather, abs(expand)) * 0.025;
                let dx = vec2<f32>(rad / aspect, 0.0);
                let dy = vec2<f32>(0.0, rad);
                let uv_c = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0));
                let s_cc = textureSampleLevel(ai_masks_tex, linear_sampler, uv_c, layer, 0.0).r;
                let s_l = textureSampleLevel(ai_masks_tex, linear_sampler, clamp(uv - dx, vec2<f32>(0.0), vec2<f32>(1.0)), layer, 0.0).r;
                let s_r = textureSampleLevel(ai_masks_tex, linear_sampler, clamp(uv + dx, vec2<f32>(0.0), vec2<f32>(1.0)), layer, 0.0).r;
                let s_u = textureSampleLevel(ai_masks_tex, linear_sampler, clamp(uv - dy, vec2<f32>(0.0), vec2<f32>(1.0)), layer, 0.0).r;
                let s_b = textureSampleLevel(ai_masks_tex, linear_sampler, clamp(uv + dy, vec2<f32>(0.0), vec2<f32>(1.0)), layer, 0.0).r;
                let s_ul = textureSampleLevel(ai_masks_tex, linear_sampler, clamp(uv - dx - dy, vec2<f32>(0.0), vec2<f32>(1.0)), layer, 0.0).r;
                let s_ur = textureSampleLevel(ai_masks_tex, linear_sampler, clamp(uv + dx - dy, vec2<f32>(0.0), vec2<f32>(1.0)), layer, 0.0).r;
                let s_bl = textureSampleLevel(ai_masks_tex, linear_sampler, clamp(uv - dx + dy, vec2<f32>(0.0), vec2<f32>(1.0)), layer, 0.0).r;
                let s_br = textureSampleLevel(ai_masks_tex, linear_sampler, clamp(uv + dx + dy, vec2<f32>(0.0), vec2<f32>(1.0)), layer, 0.0).r;

                let g_val = clamp(
                    (s_cc * 4.0 + (s_l + s_r + s_u + s_b) * 2.0 + (s_ul + s_ur + s_bl + s_br)) * 0.0625,
                    0.0,
                    1.0
                );
                if (abs(expand) > 0.005) {
                    let morph = select(
                        min(s_cc, min(min(s_l, s_r), min(min(s_u, s_b), min(min(s_ul, s_ur), min(s_bl, s_br))))),
                        max(s_cc, max(max(s_l, s_r), max(max(s_u, s_b), max(max(s_ul, s_ur), max(s_bl, s_br))))),
                        expand > 0.0
                    );
                    var soft_shifted: f32 = 0.0;
                    if (g_val > 1e-6) {
                        soft_shifted = pow(max(g_val, 1e-6), exp2(-expand * 2.2));
                    }
                    val = mix(morph, soft_shifted, smoothstep(0.0, 0.25, feather));
                } else {
                    val = g_val;
                }
            }
        }
    }

    if ((sm.header.w & 2u) != 0u) {
        val = 1.0 - clamp(val, 0.0, 1.0);
    }
    return val;
}

// Fast 8-tap dual-ring edge-stopping bilateral RGB gather in Linear Rec.2020
// used by Frequency-Separated Skin Smoothing to even out redness blotches & blemishes
// without bleeding across sharp facial boundaries (eyes, eyebrows, lips, nostrils, hair).
fn bilateral_skin_rgb(uv: vec2<f32>, skin_s: f32) -> vec3<f32> {
    let px = vec2<f32>(1.0 / max(f32(params.dims.x), 1.0), 1.0 / max(f32(params.dims.y), 1.0));
    let p0 = max(textureSampleLevel(pre_tex, linear_sampler, uv, 0.0).rgb, vec3<f32>(0.0));
    let y0 = max(luma2020(p0), 1e-5);
    let log_y0 = log2(y0);
    let c0 = p0 / y0;

    let res_scale = clamp(f32(max(params.dims.x, params.dims.y)) / 1600.0, 1.0, 5.0);
    let r1 = (2.5 + 3.5 * skin_s) * res_scale;
    let r2 = (5.0 + 7.5 * skin_s) * res_scale;
    var offsets = array<vec2<f32>, 8>(
        vec2<f32>( r1, 0.0),
        vec2<f32>(-r1, 0.0),
        vec2<f32>(0.0,  r1),
        vec2<f32>(0.0, -r1),
        vec2<f32>( r2 * 0.7071,  r2 * 0.7071),
        vec2<f32>(-r2 * 0.7071,  r2 * 0.7071),
        vec2<f32>( r2 * 0.7071, -r2 * 0.7071),
        vec2<f32>(-r2 * 0.7071, -r2 * 0.7071),
    );

    var acc = p0;
    var w_sum: f32 = 1.0;
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        let suv = clamp(uv + offsets[i] * px, vec2<f32>(0.0), vec2<f32>(1.0));
        let ps = max(textureSampleLevel(pre_tex, linear_sampler, suv, 0.0).rgb, vec3<f32>(0.0));
        let ys = max(luma2020(ps), 1e-5);
        let dl = log2(ys) - log_y0;
        let dc = ps / ys - c0;
        let chroma_d2 = dot(dc, dc);
        let spatial_w = select(0.55, 0.85, i < 4u);
        let range_w = exp(-(dl * dl) / 0.22 - chroma_d2 / 0.14);
        let w = spatial_w * range_w;
        acc += ps * w;
        w_sum += w;
    }
    return acc / max(w_sum, 1e-4);
}

// Evaluates the unified Mask Stack and returns (modified_linear_rec2020, overlay_alpha)
fn apply_local_masks(c_in: vec3<f32>, uv: vec2<f32>, feat: vec4<f32>) -> vec4<f32> {
    let m_count = min(params.mask_meta.x, 16u);
    if (m_count == 0u) {
        return vec4<f32>(c_in, 0.0);
    }
    let sm_count = min(params.mask_meta.y, arrayLength(&sub_masks));
    let aspect = f32(params.dims.x) / max(f32(params.dims.y), 1.0);
    let sel_overlay = params.mask_meta.z;

    var c = c_in;
    var overlay_w: f32 = 0.0;

    let scale_lab = max(1.0, max(c.x, max(c.y, c.z)));
    let cur_lab = rec2020_to_oklab(c / scale_lab);

    for (var m: u32 = 0u; m < m_count; m = m + 1u) {
        let adj = mask_adjs[m];
        if (adj.header.x == 0u) { continue; }

        let sub_start = min(adj.header.z, sm_count);
        let sub_end = min(sub_start + adj.header.w, sm_count);
        if (sub_start >= sub_end) { continue; }

        var acc: f32 = 0.0;
        var has_any = false;
        for (var s: u32 = sub_start; s < sub_end; s = s + 1u) {
            let sm = sub_masks[s];
            let val = eval_submask(sm, uv, aspect, cur_lab);
            let op = sm.header.y;
            if (!has_any) {
                acc = select(val, 0.0, op == 1u);
                has_any = true;
            } else if (op == 0u) {
                acc = clamp(acc + val - acc * val, 0.0, 1.0); // smooth Add
            } else if (op == 1u) {
                acc = clamp(acc * (1.0 - val), 0.0, 1.0); // Subtract
            } else {
                acc = clamp(acc * val, 0.0, 1.0); // Intersect
            }
        }

        if (!has_any) { continue; }
        if (adj.header.y != 0u) { acc = 1.0 - acc; }
        let alpha = clamp(acc * adj.adj0.x, 0.0, 1.0);

        if (m == sel_overlay) {
            overlay_w = max(overlay_w, alpha);
        }
        if (alpha <= 1e-4) { continue; }

        // Apply local adjustments to a branch copy and mix by mask alpha
        var local = apply_wb_shift(c, adj.adj1.y, adj.adj1.z);
        local *= exp2(adj.adj0.y);

        // Local Dark-Channel Dehaze (adj4.z)
        let local_dehaze = adj.adj4.z * 0.01;
        if (abs(local_dehaze) > 1e-4) {
            let dark_veil = clamp(feat.w * params.light0.x * exp2(adj.adj0.y), 0.0, 0.85);
            let t = clamp(1.0 - local_dehaze * 0.72 * dark_veil, 0.25, 1.85);
            let atmo = vec3<f32>(0.92);
            if (local_dehaze > 0.0) {
                local = max((local - atmo * (1.0 - t)) / t, vec3<f32>(0.0));
            } else {
                local = mix(local, atmo * 0.65, clamp(-local_dehaze * 0.45, 0.0, 0.65));
            }
        }

        let ly = max(luma2020(local), 1e-6);
        let ev = log2(ly / 0.18);
        let sh_w = 1.0 - smoothstep(-3.5, 0.5, ev);
        let hi_w = smoothstep(-0.5, 3.0, ev);
        let blk_w = 1.0 - smoothstep(-5.2, -1.0, ev);
        let wht_w = smoothstep(0.6, 3.6, ev);
        let local_exp_offset = log2(max(params.light0.x, 1e-5)) + adj.adj0.y;
        let local_detail = clamp(log2(ly) - (feat.y + local_exp_offset), -2.0, 2.0);
        let fine_hp = clamp(log2(ly) - (feat.x + local_exp_offset), -1.8, 1.8);
        let mid_hp = clamp(feat.x - feat.y, -2.2, 2.2);
        let local_sharp = adj.adj3.x + adj.adj2.y;

        // Local Texture (adj2.z): positive boosts fine micro-texture;
        // negative applies edge-protected fine/mid softening without inverting contrast.
        let local_tex = adj.adj2.z;
        let edge_mag = abs(fine_hp) + 0.65 * abs(mid_hp);
        let edge_protect = 1.0 - smoothstep(0.45, 1.30, edge_mag);
        var tex_delta_ev: f32 = 0.0;
        if (local_tex < -1e-3) {
            let t_neg = clamp(-local_tex * 0.01, 0.0, 1.0) * edge_protect;
            tex_delta_ev = -(fine_hp * (0.76 * t_neg) + mid_hp * (0.36 * t_neg));
        } else if (local_tex > 1e-3) {
            tex_delta_ev = (local_tex * 0.011) * fine_hp;
        }

        // Frequency-Separated Skin Smoothing luminance pass (adj2.w):
        // Smooths medium-frequency blemishes/creases & harsh pores while preserving micro-grain
        // and sharp anatomical edges, plus subtle specular shine control.
        let skin_s = clamp(adj.adj2.w * 0.01, 0.0, 1.0);
        var skin_luma_ev: f32 = 0.0;
        if (skin_s > 1e-3) {
            let fs_edge = 1.0 - smoothstep(0.50, 1.35, abs(fine_hp) + 0.70 * abs(mid_hp));
            let shine_w = smoothstep(0.8, 2.2, ev);
            skin_luma_ev = -(mid_hp * (0.72 * skin_s) + fine_hp * (0.50 * skin_s)) * fs_edge
                - 0.16 * skin_s * shine_w;
        }

        var ly_out = ly * exp2(
            (adj.adj1.x * 0.018) * sh_w +
            (adj.adj0.w * 0.016) * hi_w +
            (adj.adj4.x * 0.014) * wht_w +
            (adj.adj4.y * 0.015) * blk_w +
            (adj.adj2.x * 0.011) * local_detail +
            (local_sharp * 0.012) * fine_hp +
            tex_delta_ev +
            skin_luma_ev
        );
        ly_out = 0.18 * pow(max(ly_out / 0.18, 1e-6), pow(2.0, adj.adj0.z * 0.009));

        // Mask-local midtone curve lift/cut (adj3.z)
        if (abs(adj.adj3.z) > 1e-3) {
            let mid_t = clamp(ly_out / (ly_out + 0.18), 0.0, 1.0);
            let mid_bell = 4.0 * mid_t * (1.0 - mid_t);
            ly_out *= exp2((adj.adj3.z * 0.015) * mid_bell);
        }

        // Mask-local denoise (adj3.y): blend toward edge-preserving fine base luminance
        let local_dn = clamp(adj.adj3.y * 0.01, 0.0, 1.0);
        if (local_dn > 1e-3) {
            let base_luma = max(exp2(feat.x + local_exp_offset), 1e-6);
            ly_out = mix(ly_out, base_luma, local_dn * 0.65);
        }

        local *= clamp(ly_out / ly, 0.0, 16.0);

        if (abs(adj.adj1.w) > 1e-3 || abs(adj.adj3.w) > 1e-3 || local_dn > 1e-3 || skin_s > 1e-3) {
            let sc = max(1.0, max(local.x, max(local.y, local.z)));
            var llab = rec2020_to_oklab(local / sc);

            // Frequency-Separated Skin Smoothing chrominance pass:
            // Exposure/WB-invariant OKLab bilateral chrominance evening neutralizes redness
            // blotches & blemish discoloration without shifting clean skin tone or bleeding edges.
            if (skin_s > 1e-3) {
                let p0 = max(textureSampleLevel(pre_tex, linear_sampler, uv, 0.0).rgb, vec3<f32>(0.0));
                let p_avg = bilateral_skin_rgb(uv, skin_s);
                let luma_loc = max(luma2020(local), 1e-5);
                let y_p0 = max(luma2020(p0), 1e-5);
                let y_pa = max(luma2020(p_avg), 1e-5);
                let lab_p0 = rec2020_to_oklab((p0 * (luma_loc / y_p0)) / sc);
                let lab_pa = rec2020_to_oklab((p_avg * (luma_loc / y_pa)) / sc);
                let delta_ab = lab_pa.yz - lab_p0.yz;
                let fs_edge = 1.0 - smoothstep(0.50, 1.35, abs(fine_hp) + 0.70 * abs(mid_hp));
                let chroma_blend = skin_s * 0.65 * fs_edge;
                llab.y += delta_ab.x * chroma_blend;
                llab.z += delta_ab.y * chroma_blend;
            }

            let smult = max(0.0, 1.0 + adj.adj1.w * 0.01) * (1.0 - local_dn * 0.18);
            llab.y *= smult;
            llab.z *= smult;
            // Mask-local OKLab hue shift (adj3.w)
            if (abs(adj.adj3.w) > 1e-3) {
                let h_ang = adj.adj3.w * 0.01 * PI;
                let ch = cos(h_ang);
                let sh = sin(h_ang);
                let na = llab.y * ch - llab.z * sh;
                let nb = llab.y * sh + llab.z * ch;
                llab.y = na;
                llab.z = nb;
            }
            local = max(oklab_to_rec2020(llab) * sc, vec3<f32>(0.0));
        }

        c = mix(c, max(local, vec3<f32>(0.0)), alpha);
    }

    return vec4<f32>(c, overlay_w);
}

// Depth-aware Optical Lens Blur helpers (24-tap Vogel-disk spiral bokeh gather on pre_tex)
fn sample_lens_blur_depth(uv: vec2<f32>) -> f32 {
    if (params.lens_blur1.w > 0.5) {
        return textureSampleLevel(lens_blur_depth_tex, linear_sampler, uv, 0.0).r;
    }
    return clamp(uv.y * 0.7 + 0.15, 0.0, 1.0);
}

fn lens_blur_coc(d: f32) -> f32 {
    let blur_amount = params.lens_blur0.y;
    let focal_depth = params.lens_blur0.z;
    let focal_range = params.lens_blur0.w;
    return clamp((abs(d - focal_depth) - focal_range * 0.5) / max(0.05, 1.0 - focal_range), 0.0, 1.0) * blur_amount;
}

fn apply_lens_blur(c_center: vec3<f32>, uv: vec2<f32>, d_center: f32) -> vec3<f32> {
    let coc = lens_blur_coc(d_center);
    if (coc <= 0.004) {
        return c_center;
    }

    let aspect = f32(params.dims.x) / max(f32(params.dims.y), 1.0);
    let bokeh_boost = params.lens_blur1.x;
    let blades = clamp(params.lens_blur1.y, 5.0, 9.0);
    let sector = TAU / blades;
    let half_sec = sector * 0.5;
    let cos_half = cos(half_sec);

    let center_hl = 1.0 + bokeh_boost * max(0.0, luma2020(c_center) - 0.55) * 3.0;
    var accum = c_center * center_hl;
    var w_sum = center_hl;

    // 24-tap Vogel-disk golden-angle spiral with polygonal iris & depth-leak weighting
    let golden_angle: f32 = 2.39996323;
    for (var i: u32 = 0u; i < 24u; i = i + 1u) {
        let t_r = sqrt((f32(i) + 0.5) / 24.0);
        let theta = f32(i) * golden_angle;
        let a_mod = theta - floor(theta / sector) * sector - half_sec;
        let poly_r = mix(1.0, cos_half / max(cos(a_mod), 0.5), 0.55);
        let r_uv = coc * 0.048 * t_r * poly_r;
        let offset = vec2<f32>(cos(theta) / aspect, sin(theta)) * r_uv;
        let suv = clamp(uv + offset, vec2<f32>(0.0), vec2<f32>(1.0));

        let s = textureSampleLevel(pre_tex, linear_sampler, suv, 0.0).rgb;
        let sd = sample_lens_blur_depth(suv);
        let s_coc = lens_blur_coc(sd);

        // Prevent sharp closer subject (sd > d_center) from leaking onto blurry background
        let depth_w = select(
            smoothstep(0.0, max(coc * 0.6, 0.01), s_coc),
            1.0,
            sd <= d_center + 0.03
        );
        let hl_w = 1.0 + bokeh_boost * max(0.0, luma2020(s) - 0.55) * 3.0;
        let w = depth_w * hl_w;
        accum += s * w;
        w_sum += w;
    }

    return accum / max(w_sum, 1e-4);
}

// Non-destructive feathered circular Red-Eye removal
fn apply_red_eye_removal(c_in: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let count = min(params.extra_meta.z, 16u);
    if (count == 0u) {
        return c_in;
    }
    let aspect = f32(params.dims.x) / max(f32(params.dims.y), 1.0);
    var c = c_in;
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let re_patch = params.red_eyes[i];
        let rad = max(re_patch.z, 1e-4);
        let d = length((uv - re_patch.xy) * vec2<f32>(aspect, 1.0));
        if (d >= rad) {
            continue;
        }
        let mask = 1.0 - smoothstep(rad * 0.55, rad, d);
        let gb_max = max(c.g, c.b);
        if (c.r > 1.28 * gb_max && c.r > 0.06) {
            let red_ratio = c.r / max(gb_max, 0.01);
            let red_w = smoothstep(1.28, 1.95, red_ratio);
            let w = mask * red_w;
            let neutral_luma = (c.g + c.b) * 0.5;
            let darken = clamp(1.0 - re_patch.w * 0.78, 0.08, 1.0);
            let pupil = vec3<f32>(neutral_luma * darken);
            c = mix(c, pupil, w);
        }
    }
    return c;
}

fn eval_point_color_weight(px_hue: f32, px_sat: f32, px_luma: f32, px_chroma: f32, src: vec4<f32>) -> f32 {
    let range = clamp(src.w, 0.05, 1.0);
    let dh = circular_dist(px_hue, src.x) / (0.18 + range * 0.72);
    let ds = (px_sat - src.y) / (0.28 + range * 0.78);
    let dl = (px_luma - src.z) / (0.38 + range * 0.88);
    let d2 = dh * dh + 0.32 * ds * ds + 0.22 * dl * dl;
    let c_gate = smoothstep(0.008, 0.04, px_chroma);
    return exp(-d2 * 1.8) * c_gate;
}

// 8-band HSL center angles in OKLab radians:
// Red(0.45), Orange(0.92), Yellow(1.75), Green(2.45), Aqua(3.35), Blue(4.40), Purple(5.25), Magenta(5.95)
fn hsl_band_angle(i: u32) -> f32 {
    switch i {
        case 0u: { return 0.48; }
        case 1u: { return 0.96; }
        case 2u: { return 1.78; }
        case 3u: { return 2.48; }
        case 4u: { return 3.38; }
        case 5u: { return 4.42; }
        case 6u: { return 5.25; }
        default: { return 5.98; }
    }
}

fn get_band_val(v0: vec4<f32>, v1: vec4<f32>, i: u32) -> f32 {
    switch i {
        case 0u: { return v0.x; }
        case 1u: { return v0.y; }
        case 2u: { return v0.z; }
        case 3u: { return v0.w; }
        case 4u: { return v1.x; }
        case 5u: { return v1.y; }
        case 6u: { return v1.z; }
        default: { return v1.w; }
    }
}

fn circular_dist(a: f32, b: f32) -> f32 {
    var d = abs(a - b);
    if (d > PI) { d = TAU - d; }
    return d;
}

// Guarded OKLab hue calculation preventing atan2(0.0, 0.0) NaN on pure black/neutral pixels.
// Uses an explicit branch (never `select`, which evaluates both arguments).
fn safe_oklab_hue(ab: vec2<f32>) -> f32 {
    if (dot(ab, ab) <= 1e-12) {
        return 0.0;
    }
    var h = atan2(ab.y, ab.x);
    if (h < 0.0) {
        h += TAU;
    }
    return h;
}

fn grade_tint_vec(wheel: vec4<f32>) -> vec2<f32> {
    let amt = wheel.y * 0.0014;
    return vec2<f32>(cos(wheel.x) * amt, sin(wheel.x) * amt);
}

fn profile_tone_curve(y: f32, contrast: f32, shadow_lift_ev: f32, black_floor: f32) -> f32 {
    let safe_y = max(y, 1e-6);
    let ev = log2(safe_y / 0.18);
    let sh_w = 1.0 - smoothstep(-4.0, 0.2, ev);
    let lifted = safe_y * exp2(shadow_lift_ev * sh_w);
    let contrasted = 0.18 * pow(max(lifted / 0.18, 1e-6), contrast);
    return max(contrasted + black_floor * (1.0 - smoothstep(0.0, 0.35, contrasted)), 0.0);
}

fn sq_f32(v: f32) -> f32 {
    return v * v;
}

// Built-in Camera-Matching & Film Look Profiles (CRS CameraProfile)
// Applied before user OKLab color adjustments when no custom .dcp is overriding.
fn apply_camera_profile(c_in: vec3<f32>, profile_id: u32) -> vec3<f32> {
    if (profile_id == 0u) {
        // 0 = Adobe Color (reference balanced default)
        return c_in;
    }

    let y_in = max(luma2020(c_in), 1e-6);
    let scale = max(1.0, max(c_in.x, max(c_in.y, c_in.z)));
    var lab = rec2020_to_oklab(c_in / scale);
    let chroma = length(lab.yz);
    let hue = safe_oklab_hue(lab.yz);

    // Monochrome camera profiles (6 = Adobe Monochrome, 9 = Film: Acros B&W)
    if (profile_id == 6u || profile_id == 9u) {
        let w_red = exp(-sq_f32(circular_dist(hue, 0.55)) / 0.35);
        let w_orange = exp(-sq_f32(circular_dist(hue, 1.00)) / 0.32);
        let w_green = exp(-sq_f32(circular_dist(hue, 2.48)) / 0.38);
        let w_blue = exp(-sq_f32(circular_dist(hue, 4.45)) / 0.42);
        let c_gate = smoothstep(0.01, 0.10, chroma);

        var filter_ev: f32 = 0.0;
        var contrast: f32 = 1.12;
        var shadow_lift: f32 = -0.04;
        if (profile_id == 6u) {
            // Adobe Monochrome: balanced panchromatic B&W
            filter_ev = (0.14 * w_red + 0.12 * w_orange + 0.04 * w_green - 0.18 * w_blue) * c_gate;
            contrast = 1.12;
            shadow_lift = -0.04;
        } else {
            // Fuji Acros B&W: dramatic ortho-panchromatic contrast, rich blacks, crisp sky separation
            filter_ev = (0.28 * w_red + 0.22 * w_orange + 0.08 * w_green - 0.48 * w_blue) * c_gate;
            contrast = 1.24;
            shadow_lift = -0.14;
        }

        let y_filt = y_in * exp2(filter_ev);
        let y_out = profile_tone_curve(y_filt, contrast, shadow_lift, 0.0);
        return vec3<f32>(y_out);
    }

    // Color camera-matching profiles
    var contrast: f32 = 1.0;
    var shadow_lift: f32 = 0.0;
    var black_floor: f32 = 0.0;
    var sat_mult: f32 = 1.0;
    var dh: f32 = 0.0;
    var ds: f32 = 1.0;
    var dl: f32 = 0.0;
    var sh_tint = vec2<f32>(0.0, 0.0);
    var hi_tint = vec2<f32>(0.0, 0.0);

    let w_skin = exp(-sq_f32(circular_dist(hue, 0.72)) / 0.28);
    let w_red = exp(-sq_f32(circular_dist(hue, 0.48)) / 0.22);
    let w_green = exp(-sq_f32(circular_dist(hue, 2.48)) / 0.34);
    let w_blue = exp(-sq_f32(circular_dist(hue, 4.42)) / 0.38);
    let w_mag = exp(-sq_f32(circular_dist(hue, 5.85)) / 0.32);
    let c_gate = smoothstep(0.008, 0.05, chroma);

    switch profile_id {
        case 1u: {
            // Adobe Standard: gentler classic baseline
            contrast = 0.93;
            shadow_lift = 0.05;
            sat_mult = 0.91;
            dh = 0.03 * w_red * c_gate;
        }
        case 2u: {
            // Adobe Portrait: lifted shadows, flattering warm skin tones, gentle contrast
            contrast = 0.89;
            shadow_lift = 0.14;
            sat_mult = 0.92;
            dh = (0.06 * w_red + 0.03 * w_skin) * c_gate;
            ds = 1.0 - 0.12 * w_skin * c_gate;
            dl = 0.025 * w_skin * c_gate;
        }
        case 3u: {
            // Adobe Landscape: punchy skies & foliage
            contrast = 1.10;
            shadow_lift = -0.04;
            sat_mult = 1.15;
            ds = 1.0 + (0.16 * w_green + 0.18 * w_blue) * c_gate;
            dl = (-0.035 * w_blue - 0.015 * w_green) * c_gate;
        }
        case 4u: {
            // Adobe Vivid: bold contrast & saturation with skin protection
            contrast = 1.16;
            shadow_lift = -0.08;
            sat_mult = 1.26;
            ds = mix(1.06, 0.86, w_skin) * c_gate + (1.0 - c_gate);
        }
        case 5u: {
            // Adobe Neutral: flat mastering base with high shadow latitude
            contrast = 0.82;
            shadow_lift = 0.22;
            sat_mult = 0.84;
        }
        case 7u: {
            // Film: Fuji Classic Chrome — documentary contrast, muted greens, cyan-shifted skies
            contrast = 1.15;
            shadow_lift = -0.10;
            sat_mult = 0.78;
            dh = (-0.18 * w_blue - 0.10 * w_green + 0.05 * w_red) * c_gate;
            ds = 1.0 + (-0.26 * w_green - 0.14 * w_blue - 0.08 * w_red) * c_gate;
            dl = (-0.03 * w_blue - 0.025 * w_green) * c_gate;
            sh_tint = vec2<f32>(-0.008, -0.010);
            hi_tint = vec2<f32>(0.004, 0.009);
        }
        case 8u: {
            // Film: Fuji Velvia Vivid — iconic high-contrast ultra-vivid slide film
            contrast = 1.24;
            shadow_lift = -0.15;
            sat_mult = 1.40;
            dh = (0.04 * w_blue - 0.05 * w_red) * c_gate;
            ds = 1.0 + (0.22 * w_green + 0.20 * w_blue + 0.18 * w_mag) * c_gate;
            dl = (-0.045 * w_blue - 0.02 * w_green) * c_gate;
            sh_tint = vec2<f32>(0.006, -0.008);
        }
        case 10u: {
            // Camera: Canon Faithful — neutral studio accuracy & smooth rolloff
            contrast = 0.95;
            shadow_lift = 0.06;
            sat_mult = 0.94;
            dh = -0.04 * w_red * c_gate;
        }
        case 11u: {
            // Camera: Sony Creative Look FL — moody filmic matte contrast & muted slate tones
            contrast = 1.12;
            shadow_lift = -0.05;
            black_floor = 0.007;
            sat_mult = 0.80;
            dh = (-0.12 * w_blue - 0.08 * w_green + 0.04 * w_skin) * c_gate;
            ds = 1.0 + (-0.16 * w_green - 0.10 * w_blue) * c_gate;
            sh_tint = vec2<f32>(-0.006, -0.009);
            hi_tint = vec2<f32>(0.005, 0.011);
        }
        default: {
            return c_in;
        }
    }

    let new_hue = hue + dh;
    let new_chroma = chroma * max(0.0, sat_mult * ds);
    lab.y = cos(new_hue) * new_chroma;
    lab.z = sin(new_hue) * new_chroma;
    lab.x = clamp(lab.x + dl, 0.0, 1.25);

    let l_norm = clamp(lab.x, 0.0, 1.0);
    let sh_w = 1.0 - smoothstep(0.15, 0.55, l_norm);
    let hi_w = smoothstep(0.45, 0.88, l_norm);
    lab.y += sh_tint.x * sh_w + hi_tint.x * hi_w;
    lab.z += sh_tint.y * sh_w + hi_tint.y * hi_w;

    let graded = max(oklab_to_rec2020(lab) * scale, vec3<f32>(0.0));
    let y_g = max(luma2020(graded), 1e-6);
    let y_out = profile_tone_curve(y_g, contrast, shadow_lift, black_floor);
    let ratio = clamp(y_out / y_g, 0.0, 16.0);
    return max(graded * ratio, vec3<f32>(0.0));
}

// Perceptual OKLab Vibrance, Saturation, 8-Band HSL, 3-Way Color Grading, and B&W Mixer
fn apply_perceptual_color(c: vec3<f32>) -> vec3<f32> {
    let scale = max(1.0, max(c.x, max(c.y, c.z)));
    var lab = rec2020_to_oklab(c / scale);
    let chroma = length(lab.yz);
    let hue = safe_oklab_hue(lab.yz);

    // 1. 8-Band OKLCH HSL Mixer
    let chroma_gate = smoothstep(0.008, 0.045, chroma);
    if (chroma_gate > 1e-4) {
        var dh: f32 = 0.0;
        var ds: f32 = 0.0;
        var dl: f32 = 0.0;
        var w_sum: f32 = 0.0;
        for (var i: u32 = 0u; i < 8u; i = i + 1u) {
            let d = circular_dist(hue, hsl_band_angle(i));
            let w = exp(-(d * d) / 0.16);
            w_sum += w;
            dh += get_band_val(params.hsl_h0, params.hsl_h1, i) * w;
            ds += get_band_val(params.hsl_s0, params.hsl_s1, i) * w;
            dl += get_band_val(params.hsl_l0, params.hsl_l1, i) * w;
        }
        let inv_w = 1.0 / max(w_sum, 1e-4);
        let hue_shift = (dh * inv_w) * 0.0052 * chroma_gate;
        let new_hue = hue + hue_shift;
        let sat_mult = max(0.0, 1.0 + (ds * inv_w) * 0.01 * chroma_gate);
        let new_chroma = chroma * sat_mult;
        lab.y = cos(new_hue) * new_chroma;
        lab.z = sin(new_hue) * new_chroma;
        lab.x = clamp(lab.x + (dl * inv_w) * 0.0022 * chroma_gate, 0.0, 1.2);
    }

    // 1b. Point Color (up to 8 targeted OKLCH swatches + optional range visualizer)
    let pc_count = min(params.extra_meta.x, 8u);
    let pc_viz_idx = params.extra_meta.y;
    var pc_viz_keep: f32 = 1.0;
    if (pc_count > 0u) {
        let base_chroma = length(lab.yz);
        let base_hue = safe_oklab_hue(lab.yz);
        let base_sat = clamp(base_chroma / 0.25, 0.0, 1.0);
        let base_luma = clamp(lab.x, 0.0, 1.0);

        var dh_acc: f32 = 0.0;
        var ds_acc: f32 = 0.0;
        var dl_acc: f32 = 0.0;
        for (var i: u32 = 0u; i < pc_count; i = i + 1u) {
            let sh = params.pc_shift[i];
            if (sh.w <= 0.5) { continue; }
            let w = eval_point_color_weight(base_hue, base_sat, base_luma, base_chroma, params.pc_src[i]);
            if (w > 1e-4) {
                dh_acc += sh.x * w;
                ds_acc += sh.y * w;
                dl_acc += sh.z * w;
            }
            if (i == pc_viz_idx) {
                pc_viz_keep = smoothstep(0.05, 0.55, w);
            }
        }
        if (abs(dh_acc) > 1e-4 || abs(ds_acc) > 1e-4 || abs(dl_acc) > 1e-4) {
            let pc_new_hue = base_hue + dh_acc;
            let pc_new_chroma = base_chroma * max(0.0, 1.0 + ds_acc);
            lab.y = cos(pc_new_hue) * pc_new_chroma;
            lab.z = sin(pc_new_hue) * pc_new_chroma;
            lab.x = clamp(lab.x + dl_acc * 0.28, 0.0, 1.25);
        }
        if (pc_viz_idx < 8u && pc_viz_idx >= pc_count) {
            pc_viz_keep = 1.0;
        }
    }

    // 2. Global Vibrance (skin-protected) & Saturation
    let cur_chroma = length(lab.yz);
    let cur_hue = safe_oklab_hue(lab.yz);
    let skin_dist = circular_dist(cur_hue, 0.65);
    let skin_protect = mix(0.45, 1.0, smoothstep(0.0, 0.7, skin_dist));
    let low_sat_w = 1.0 - smoothstep(0.04, 0.26, cur_chroma);
    let vib_mult = max(0.0, 1.0 + (params.presence.w * 0.01) * low_sat_w * skin_protect);
    let sat_mult = max(0.0, 1.0 + params.color0.x * 0.01);
    lab.y *= vib_mult * sat_mult;
    lab.z *= vib_mult * sat_mult;

    // 3. Dedicated 8-Hue Perceptual B&W Conversion
    let bw_enabled = (params.dims.w & 8u) != 0u;
    if (bw_enabled) {
        var bw_shift: f32 = 0.0;
        var w_sum: f32 = 0.0;
        for (var i: u32 = 0u; i < 8u; i = i + 1u) {
            let d = circular_dist(hue, hsl_band_angle(i));
            let w = exp(-(d * d) / 0.18);
            w_sum += w;
            bw_shift += get_band_val(params.bw_m0, params.bw_m1, i) * w;
        }
        let delta_l = (bw_shift / max(w_sum, 1e-4)) * 0.0032 * smoothstep(0.01, 0.08, cur_chroma);
        lab.x = clamp(lab.x + delta_l, 0.0, 1.2);
        lab.y = 0.0;
        lab.z = 0.0;
    }

    // 4. 3-Way Color Grading Wheels (Shadows / Midtones / Highlights)
    let blend = clamp(params.effects1.y * 0.01, 0.05, 1.0);
    let bal = params.effects1.z * 0.0035;
    let pivot = clamp(0.5 + bal, 0.15, 0.85);
    let l_norm = clamp(lab.x, 0.0, 1.0);

    let sh_w = 1.0 - smoothstep(pivot - 0.45 * blend, pivot + 0.15 * blend, l_norm);
    let hi_w = smoothstep(pivot - 0.15 * blend, pivot + 0.45 * blend, l_norm);
    let mid_w = clamp(1.0 - sh_w - hi_w, 0.0, 1.0);

    let grade_ab =
        grade_tint_vec(params.grade_shadows) * sh_w +
        grade_tint_vec(params.grade_midtones) * mid_w +
        grade_tint_vec(params.grade_highlights) * hi_w;
    let grade_l = (
        params.grade_shadows.z * sh_w +
        params.grade_midtones.z * mid_w +
        params.grade_highlights.z * hi_w
    ) * 0.0012;

    lab.y += grade_ab.x;
    lab.z += grade_ab.y;
    lab.x = clamp(lab.x + grade_l, 0.0, 1.25);

    // Point Color range visualizer: keep selected swatch vivid, desaturate non-matching pixels
    if (pc_viz_idx < 8u && pc_viz_idx < pc_count) {
        lab.y *= pc_viz_keep;
        lab.z *= pc_viz_keep;
    }

    return max(oklab_to_rec2020(lab) * scale, vec3<f32>(0.0));
}

fn apply_hdr_headroom(sdr_out: vec3<f32>, srgb_lin: vec3<f32>) -> vec3<f32> {
    let excess = max(srgb_lin - vec3<f32>(1.0), vec3<f32>(0.0));
    // Smoothly preserve up to 4 stops of HDR headroom above SDR 1.0 (asymptotic ceiling ~16.0).
    let headroom = (excess / (excess + vec3<f32>(15.0))) * 15.0;
    let hi_gate = smoothstep(vec3<f32>(0.68), vec3<f32>(0.92), sdr_out);
    return sdr_out + headroom * hi_gate;
}

fn tonemap_agx_srgb(rec2020: vec3<f32>, hdr_mode: bool) -> vec3<f32> {
    let srgb_lin = max(rec2020_to_linear_srgb(rec2020), vec3<f32>(0.0));
    let v = vec3<f32>(
        dot(vec3<f32>(0.84247905, 0.07843360, 0.07922375), srgb_lin),
        dot(vec3<f32>(0.04232824, 0.87846863, 0.07916613), srgb_lin),
        dot(vec3<f32>(0.04237565, 0.07843360, 0.87914300), srgb_lin),
    );
    let min_ev = -12.47393;
    let max_ev = select(4.026069, 5.25, hdr_mode);
    let log_v = clamp(log2(max(v, vec3<f32>(1e-10))), vec3<f32>(min_ev), vec3<f32>(max_ev));
    let x = (log_v - vec3<f32>(min_ev)) / (max_ev - min_ev);
    let x2 = x * x;
    let x4 = x2 * x2;
    let curved = 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
    let out = vec3<f32>(
        dot(vec3<f32>( 1.19687900, -0.09802088, -0.09902974), curved),
        dot(vec3<f32>(-0.05289685,  1.15190310, -0.09896118), curved),
        dot(vec3<f32>(-0.05297163, -0.09804345,  1.15107370), curved),
    );
    let sdr = clamp(out, vec3<f32>(0.0), vec3<f32>(1.0));
    if (hdr_mode) {
        return apply_hdr_headroom(sdr, srgb_lin);
    }
    return sdr;
}

fn tonemap_sigmoid_srgb(rec2020: vec3<f32>, hdr_mode: bool) -> vec3<f32> {
    let srgb_lin = max(rec2020_to_linear_srgb(rec2020), vec3<f32>(0.0));
    let k = 1.65;
    let pivot = 0.18;
    let srgb_pow = pow(max(srgb_lin, vec3<f32>(1e-6)), vec3<f32>(k));
    let mapped_pos = srgb_pow / (srgb_pow + vec3<f32>(pow(pivot * 2.1, k)));
    let mapped = select(vec3<f32>(0.0), mapped_pos, srgb_lin > vec3<f32>(1e-6));
    let sdr = linear_to_srgb(clamp(mapped * 1.04, vec3<f32>(0.0), vec3<f32>(1.0)));
    if (hdr_mode) {
        return apply_hdr_headroom(sdr, srgb_lin);
    }
    return sdr;
}

fn tonemap_neutral_srgb(rec2020: vec3<f32>, hdr_mode: bool) -> vec3<f32> {
    let srgb_lin = max(rec2020_to_linear_srgb(rec2020), vec3<f32>(0.0));
    let knee = vec3<f32>(0.80);
    let over = max(srgb_lin - knee, vec3<f32>(0.0));
    let compressed = knee + (over / (over + vec3<f32>(0.20))) * 0.20;
    let sdr = linear_to_srgb(clamp(select(srgb_lin, compressed, srgb_lin > knee), vec3<f32>(0.0), vec3<f32>(1.0)));
    if (hdr_mode) {
        return apply_hdr_headroom(sdr, srgb_lin);
    }
    return sdr;
}

fn sample_curve_lut(v: f32) -> vec4<f32> {
    let idx = clamp(v, 0.0, 1.0) * 255.0;
    let i0 = i32(floor(idx));
    let i1 = min(i0 + 1, 255);
    let f = fract(idx);
    let a = textureLoad(curve_lut_tex, vec2<i32>(i0, 0), 0);
    let b = textureLoad(curve_lut_tex, vec2<i32>(i1, 0), 0);
    return mix(a, b, f);
}

fn hash_grain(p: vec2<f32>) -> f32 {
    let h = dot(p, vec2<f32>(127.1, 311.7));
    return fract(sin(h) * 43758.5453123);
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.dims.x || gid.y >= params.dims.y) {
        return;
    }

    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5)) / vec2<f32>(f32(params.dims.x), f32(params.dims.y));

    var c = textureLoad(pre_tex, coord, 0).rgb;
    let feat = textureLoad(detail_tex, coord, 0);

    // 0. Depth-Aware Optical Lens Blur (24-tap Vogel-disk spiral bokeh gather on pre_tex)
    var lb_depth: f32 = 0.5;
    var lb_detail_atten: f32 = 1.0;
    if (params.lens_blur0.x > 0.5) {
        lb_depth = sample_lens_blur_depth(uv);
        lb_detail_atten = 1.0 - smoothstep(0.0, 0.15, lens_blur_coc(lb_depth));
        if (params.lens_blur1.z <= 0.5) {
            c = apply_lens_blur(c, uv, lb_depth);
        }
    }

    // 1. Calibration + WB + Exposure
    c = apply_calibration(c);
    c = apply_wb_shift(c, params.light1.z, params.light1.w);
    c = max(c * params.light0.x, vec3<f32>(0.0));

    // 2. Halo-Free Multi-Scale Tone & Presence (Shadows/Highlights/Clarity/Texture/Dehaze)
    c = apply_multiscale_tone(c, feat, lb_detail_atten);

    // 3. Unified Local Mask Stack (Phase 4)
    let masked = apply_local_masks(c, uv, feat);
    c = masked.rgb;
    let mask_overlay_alpha = masked.a;

    // 3b. Red-Eye Removal (feathered circular pupil desaturation & darkening)
    c = apply_red_eye_removal(c, uv);

    // 3c. Built-in Camera-Matching Look Profile (skipped when custom .dcp is overriding)
    let has_custom_dcp = (params.dims.w & 16u) != 0u;
    let camera_profile_id = (params.dims.w >> 8u) & 255u;
    if (!has_custom_dcp && camera_profile_id != 0u) {
        c = apply_camera_profile(c, camera_profile_id);
    }

    // 4. Perceptual OKLab Color Grading, 8-Band HSL, Point Color, 3-Way Wheels & B&W
    c = apply_perceptual_color(c);

    // 5. Display Transform -> sRGB [0, 1] (with up to 4 stops HDR headroom when hdr_edit == 1)
    let hdr_mode = params.extra_meta.w != 0u;
    let max_ceil = select(1.0, 16.0, hdr_mode);
    var display_srgb: vec3<f32>;
    switch params.dims.z {
        case 1u: { display_srgb = tonemap_sigmoid_srgb(c, hdr_mode); }
        case 2u: { display_srgb = tonemap_neutral_srgb(c, hdr_mode); }
        default: { display_srgb = tonemap_agx_srgb(c, hdr_mode); }
    }

    // 6. Tone Curve LUT (Master + RGB channels), preserving HDR specular excess above 1.0
    let curve_hdr_extra = max(display_srgb - vec3<f32>(1.0), vec3<f32>(0.0));
    let mr = sample_curve_lut(display_srgb.r).r;
    let mg = sample_curve_lut(display_srgb.g).r;
    let mb = sample_curve_lut(display_srgb.b).r;
    display_srgb = vec3<f32>(
        sample_curve_lut(mr).g,
        sample_curve_lut(mg).b,
        sample_curve_lut(mb).a,
    ) + curve_hdr_extra * sample_curve_lut(1.0).r;

    // 7. Optional Creative .cube 3D LUT
    if (params.mask_meta.w != 0u && params.color0.y > 1e-3) {
        let lut_hdr_extra = max(display_srgb - vec3<f32>(1.0), vec3<f32>(0.0));
        let lut_dim = vec3<f32>(textureDimensions(lut3d_tex));
        let lut_uv = clamp(display_srgb, vec3<f32>(0.0), vec3<f32>(1.0)) * ((lut_dim - vec3<f32>(1.0)) / lut_dim) + vec3<f32>(0.5) / lut_dim;
        let lut_col = textureSampleLevel(lut3d_tex, linear_sampler, lut_uv, 0.0).rgb + lut_hdr_extra;
        display_srgb = mix(display_srgb, lut_col, clamp(params.color0.y, 0.0, 1.0));
    }

    // 8. Edge-Masked Sharpening (using pre-computed fine detail band)
    let sharp = params.color0.z * 0.01 * lb_detail_atten;
    if (sharp > 1e-3) {
        let cur_log = log2(max(luma2020(textureLoad(pre_tex, coord, 0).rgb), 1e-5));
        let hp = cur_log - feat.x;
        let edge_mag = abs(hp);
        let mask_th = params.color0.w * 0.004;
        let edge_mask = smoothstep(mask_th, mask_th + 0.08, edge_mag);
        let boost = clamp(hp * sharp * 0.85 * edge_mask, -0.35, 0.35);
        display_srgb = clamp(display_srgb + vec3<f32>(boost), vec3<f32>(0.0), vec3<f32>(max_ceil));
    }

    // 9. Post-Crop Highlight-Preserving Vignette
    let vig_amt = params.effects.x * 0.01;
    if (abs(vig_amt) > 1e-3) {
        let mid = clamp(params.effects.y * 0.01, 0.05, 0.95);
        let feath = max(params.effects.z * 0.01, 0.08);
        let d = length((uv - vec2<f32>(0.5)) * 1.4142135);
        let vig_mask = smoothstep(mid - feath * 0.4, mid + feath * 0.75, d);
        let luma_s = dot(display_srgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        let hi_protect = 1.0 - smoothstep(0.7, 1.0, luma_s) * 0.55;
        let factor = exp2(vig_amt * 2.2 * vig_mask * hi_protect);
        display_srgb = clamp(display_srgb * factor, vec3<f32>(0.0), vec3<f32>(max_ceil));
    }

    // 10. Organic Film Grain
    let grain = params.effects.w * 0.01;
    if (grain > 1e-3) {
        let cell = max(1.0, 1.0 + params.effects1.x * 0.035);
        let gp = floor(vec2<f32>(f32(gid.x), f32(gid.y)) / cell);
        let n = (hash_grain(gp) + hash_grain(gp + vec2<f32>(19.3, 47.7)) - 1.0);
        // Film grain peaks in midtones and tapers gently in deep blacks/highlights
        let y_g = clamp(dot(display_srgb, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0, 1.0);
        let mid_env = 4.0 * y_g * (1.0 - y_g);
        display_srgb = clamp(display_srgb + vec3<f32>(n * grain * 0.14 * (0.35 + 0.65 * mid_env)), vec3<f32>(0.0), vec3<f32>(max_ceil));
    }

    // 10b. Lens Blur Depth Heatmap Visualizer (warm-near / cool-far + crisp white focal plane band)
    if (params.lens_blur0.x > 0.5 && params.lens_blur1.z > 0.5) {
        let far_col = vec3<f32>(0.09, 0.20, 0.62);
        let mid_col = vec3<f32>(0.42, 0.24, 0.58);
        let near_col = vec3<f32>(0.98, 0.56, 0.14);
        var heat = mix(far_col, mid_col, smoothstep(0.0, 0.5, lb_depth));
        heat = mix(heat, near_col, smoothstep(0.5, 1.0, lb_depth));
        let dist_f = abs(lb_depth - params.lens_blur0.z);
        let half_range = params.lens_blur0.w * 0.5;
        if (dist_f < half_range) {
            let band = 1.0 - smoothstep(half_range * 0.65, half_range, dist_f);
            heat = mix(heat, vec3<f32>(0.98, 0.99, 1.0), 0.72 + 0.28 * band);
        }
        display_srgb = heat;
    }

    // 11. Interactive Diagnostic & Mask Overlays
    let flags = params.dims.w;
    if ((flags & 4u) != 0u) {
        // Visualize Sensor Spots (high-contrast edge/dust detector, shortcut A)
        let cur_log = log2(max(luma2020(textureLoad(pre_tex, coord, 0).rgb), 1e-5));
        let spot_dev = abs(cur_log - feat.y) * 9.0;
        display_srgb = vec3<f32>(clamp(spot_dev, 0.0, 1.0));
    } else if ((flags & 2u) != 0u) {
        // Focus Peaking overlay (Sobel sharp-edge detector for fast culling, Shift+P)
        let l_c = log2(max(luma2020(textureLoad(pre_tex, coord, 0).rgb), 1e-5));
        let l_r = log2(max(luma2020(textureLoad(pre_tex, vec2<i32>(min(coord.x + 1, i32(params.dims.x) - 1), coord.y), 0).rgb), 1e-5));
        let l_d = log2(max(luma2020(textureLoad(pre_tex, vec2<i32>(coord.x, min(coord.y + 1, i32(params.dims.y) - 1)), 0).rgb), 1e-5));
        let grad = length(vec2<f32>(l_r - l_c, l_d - l_c));
        if (grad > 0.24) {
            display_srgb = mix(display_srgb, vec3<f32>(0.15, 0.98, 0.45), clamp((grad - 0.24) * 3.0, 0.4, 0.95));
        }
    }

    // Selected local mask ruby overlay (O)
    if (mask_overlay_alpha > 1e-3) {
        display_srgb = mix(display_srgb, vec3<f32>(0.95, 0.18, 0.28), mask_overlay_alpha * 0.55);
    }

    // HDR Headroom Visualization overlay (4-stop false color above SDR 1.0)
    if (hdr_mode && (flags & 32u) != 0u) {
        let hdr_peak = max(display_srgb.x, max(display_srgb.y, display_srgb.z));
        if (hdr_peak > 1.0) {
            let stops = log2(hdr_peak);
            var hdr_color: vec3<f32>;
            if (stops < 1.0) {
                hdr_color = vec3<f32>(0.0, 0.82, 0.95);
            } else if (stops < 2.0) {
                hdr_color = vec3<f32>(0.18, 0.86, 0.36);
            } else if (stops < 3.0) {
                hdr_color = vec3<f32>(0.98, 0.84, 0.12);
            } else {
                hdr_color = vec3<f32>(0.96, 0.22, 0.18);
            }
            display_srgb = mix(clamp(display_srgb, vec3<f32>(0.0), vec3<f32>(1.0)), hdr_color, 0.72);
        }
    }

    // Highlight / shadow clipping blinkies (J)
    if ((flags & 1u) != 0u) {
        let hi_th = select(0.992, 15.8, hdr_mode);
        let hi_clip = (display_srgb.x >= hi_th) || (display_srgb.y >= hi_th) || (display_srgb.z >= hi_th);
        let lo_clip = (display_srgb.x <= 0.004) && (display_srgb.y <= 0.004) && (display_srgb.z <= 0.004);
        if (hi_clip) {
            display_srgb = vec3<f32>(0.98, 0.22, 0.18);
        } else if (lo_clip) {
            display_srgb = vec3<f32>(0.15, 0.42, 0.98);
        }
    }

    textureStore(out_tex, coord, vec4<f32>(display_srgb, 1.0));
}
