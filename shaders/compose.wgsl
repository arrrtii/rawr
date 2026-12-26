// GPU Layer Compositor Compute Shader for RAWr Compose
//
// Blends a layer texture (`src_tex`) over an accumulator (`dst_tex`) into `out_tex`
// with all 16 W3C/PDF blend modes (including exact non-separable HSL helpers
// `set_lum` / `set_sat`), per-layer opacity, fill_opacity, clip_to_below,
// optional R8Unorm layer mask (with inversion and mask_linked transform linking),
// tonal Blend-If split ramps (Gray/Red/Green/Blue for this & underlying layers),
// and full analytical inverse LayerTransform UV mapping (offset, scale, skew,
// rotation, flip_h, flip_v).

struct ComposeParams {
    width: u32,
    height: u32,
    src_width: u32,
    src_height: u32,

    mask_width: u32,
    mask_height: u32,
    blend_mode: u32, // 0..=15 matching rawr_core::BlendMode::as_u32
    flags: u32,      // bit 0: has_mask, bit 1: mask_inverted, bit 2: clip_to_below, bit 3: flip_h, bit 4: flip_v, bit 5: mask_linked, bit 6: has_blend_if

    opacity: f32,
    fill_opacity: f32,
    offset_x: f32,
    offset_y: f32,

    scale_x: f32,
    scale_y: f32,
    rotation_rad: f32,
    skew_x: f32,

    skew_y: f32,
    blend_if_channel: u32, // 0: Gray, 1: Red, 2: Green, 3: Blue
    _pad0: f32,
    _pad1: f32,

    this_black: vec2<f32>,
    this_white: vec2<f32>,

    under_black: vec2<f32>,
    under_white: vec2<f32>,
};

@group(0) @binding(0) var dst_tex: texture_2d<f32>;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var mask_tex: texture_2d<f32>;
@group(0) @binding(3) var<uniform> params: ComposeParams;
@group(0) @binding(4) var out_tex: texture_storage_2d<rgba8unorm, write>;

const FLAG_HAS_MASK: u32 = 1u;
const FLAG_MASK_INVERTED: u32 = 2u;
const FLAG_CLIP_TO_BELOW: u32 = 4u;
const FLAG_FLIP_H: u32 = 8u;
const FLAG_FLIP_V: u32 = 16u;
const FLAG_MASK_LINKED: u32 = 32u;
const FLAG_HAS_BLEND_IF: u32 = 64u;

fn inverse_map_uv(dst_uv: vec2<f32>) -> vec2<f32> {
    // 1. Undo translation around pivot [0.5, 0.5]
    let dx = dst_uv.x - 0.5 - params.offset_x;
    let dy = dst_uv.y - 0.5 - params.offset_y;

    // 2. Undo clockwise rotation in screen UV space (+x right, +y down)
    let cos_r = cos(params.rotation_rad);
    let sin_r = sin(params.rotation_rad);
    let rx = dx * cos_r + dy * sin_r;
    let ry = -dx * sin_r + dy * cos_r;

    // 3. Undo skew matrix [[1, kx], [ky, 1]]
    let kx = params.skew_x;
    let ky = params.skew_y;
    let det = 1.0 - kx * ky;
    var ux = rx;
    var uy = ry;
    if (abs(det) > 1e-6) {
        ux = (rx - kx * ry) / det;
        uy = (-ky * rx + ry) / det;
    }

    // 4. Undo scale (guarded against degenerate zero scale)
    let sx = select(select(1e-6, -1e-6, params.scale_x < 0.0), params.scale_x, abs(params.scale_x) > 1e-6);
    let sy = select(select(1e-6, -1e-6, params.scale_y < 0.0), params.scale_y, abs(params.scale_y) > 1e-6);
    var lx = ux / sx;
    var ly = uy / sy;

    // 5. Undo mirror flips
    if ((params.flags & FLAG_FLIP_H) != 0u) {
        lx = -lx;
    }
    if ((params.flags & FLAG_FLIP_V) != 0u) {
        ly = -ly;
    }

    return vec2<f32>(lx + 0.5, ly + 0.5);
}

fn sample_bilinear_rgba(tex: texture_2d<f32>, tex_w: u32, tex_h: u32, uv: vec2<f32>) -> vec4<f32> {
    let w = i32(tex_w);
    let h = i32(tex_h);
    let fx = uv.x * f32(tex_w) - 0.5;
    let fy = uv.y * f32(tex_h) - 0.5;
    let x0 = i32(floor(fx));
    let y0 = i32(floor(fy));
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);

    let cx0 = clamp(x0, 0, w - 1);
    let cx1 = clamp(x0 + 1, 0, w - 1);
    let cy0 = clamp(y0, 0, h - 1);
    let cy1 = clamp(y0 + 1, 0, h - 1);

    let c00 = textureLoad(tex, vec2<i32>(cx0, cy0), 0);
    let c10 = textureLoad(tex, vec2<i32>(cx1, cy0), 0);
    let c01 = textureLoad(tex, vec2<i32>(cx0, cy1), 0);
    let c11 = textureLoad(tex, vec2<i32>(cx1, cy1), 0);

    let top = mix(c00, c10, tx);
    let bot = mix(c01, c11, tx);
    return mix(top, bot, ty);
}

fn sample_bilinear_r(tex: texture_2d<f32>, tex_w: u32, tex_h: u32, uv: vec2<f32>) -> f32 {
    return sample_bilinear_rgba(tex, tex_w, tex_h, uv).r;
}

// --- Blend-If Split Ramp Helpers (matches rawr_core::BlendIfSettings::evaluate) ---

fn blend_if_channel_sample(rgb: vec3<f32>, channel: u32) -> f32 {
    switch (channel) {
        case 1u: {
            return clamp(rgb.r, 0.0, 1.0);
        }
        case 2u: {
            return clamp(rgb.g, 0.0, 1.0);
        }
        case 3u: {
            return clamp(rgb.b, 0.0, 1.0);
        }
        default: {
            return clamp(0.2126 * rgb.r + 0.7152 * rgb.g + 0.0722 * rgb.b, 0.0, 1.0);
        }
    }
}

fn blend_if_black_ramp(value: f32, range: vec2<f32>) -> f32 {
    let lo = clamp(min(range.x, range.y), 0.0, 1.0);
    let hi = clamp(max(range.x, range.y), 0.0, 1.0);
    if (hi <= 1e-6) {
        return 1.0;
    }
    if (value < lo) {
        return 0.0;
    }
    if (value >= hi) {
        return 1.0;
    }
    let span = hi - lo;
    if (span <= 1e-6) {
        return 1.0;
    }
    return clamp((value - lo) / span, 0.0, 1.0);
}

fn blend_if_white_ramp(value: f32, range: vec2<f32>) -> f32 {
    let lo = clamp(min(range.x, range.y), 0.0, 1.0);
    let hi = clamp(max(range.x, range.y), 0.0, 1.0);
    if (lo >= 1.0 - 1e-6) {
        return 1.0;
    }
    if (value <= lo) {
        return 1.0;
    }
    if (value > hi) {
        return 0.0;
    }
    let span = hi - lo;
    if (span <= 1e-6) {
        return 0.0;
    }
    return clamp((hi - value) / span, 0.0, 1.0);
}

// --- W3C / PDF Separable Blend Mode Channel Helpers ---

fn blend_hard_light_ch(b: f32, s: f32) -> f32 {
    if (s <= 0.5) {
        return 2.0 * b * s;
    }
    return 1.0 - 2.0 * (1.0 - b) * (1.0 - s);
}

fn blend_soft_light_ch(b: f32, s: f32) -> f32 {
    if (s <= 0.5) {
        return b - (1.0 - 2.0 * s) * b * (1.0 - b);
    }
    var d: f32;
    if (b <= 0.25) {
        d = ((16.0 * b - 12.0) * b + 4.0) * b;
    } else {
        d = sqrt(max(b, 0.0));
    }
    return b + (2.0 * s - 1.0) * (d - b);
}

fn blend_color_dodge_ch(b: f32, s: f32) -> f32 {
    if (b <= 0.0) {
        return 0.0;
    }
    if (s >= 1.0) {
        return 1.0;
    }
    return min(1.0, b / max(1.0 - s, 1e-6));
}

fn blend_color_burn_ch(b: f32, s: f32) -> f32 {
    if (b >= 1.0) {
        return 1.0;
    }
    if (s <= 0.0) {
        return 0.0;
    }
    return 1.0 - min(1.0, (1.0 - b) / max(s, 1e-6));
}

fn blend_linear_light_ch(b: f32, s: f32) -> f32 {
    return clamp(b + 2.0 * s - 1.0, 0.0, 1.0);
}

// --- Exact W3C / PDF Non-Separable HSL Helpers ---

fn lum(c: vec3<f32>) -> f32 {
    return 0.3 * c.r + 0.59 * c.g + 0.11 * c.b;
}

fn clip_color(c_in: vec3<f32>) -> vec3<f32> {
    var c = c_in;
    let l = lum(c);
    let n = min(c.r, min(c.g, c.b));
    let x = max(c.r, max(c.g, c.b));
    if (n < 0.0) {
        c = vec3<f32>(l) + ((c - vec3<f32>(l)) * l) / max(l - n, 1e-6);
    }
    if (x > 1.0) {
        c = vec3<f32>(l) + ((c - vec3<f32>(l)) * (1.0 - l)) / max(x - l, 1e-6);
    }
    return clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn set_lum(c: vec3<f32>, l: f32) -> vec3<f32> {
    let d = l - lum(c);
    return clip_color(c + vec3<f32>(d));
}

fn sat(c: vec3<f32>) -> f32 {
    return max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b));
}

fn set_sat(c_in: vec3<f32>, s: f32) -> vec3<f32> {
    let c_min = min(c_in.r, min(c_in.g, c_in.b));
    let c_max = max(c_in.r, max(c_in.g, c_in.b));
    let span = c_max - c_min;
    if (span <= 1e-6) {
        return vec3<f32>(0.0);
    }
    return ((c_in - vec3<f32>(c_min)) * s) / span;
}

fn blend_rgb(cb: vec3<f32>, cs: vec3<f32>, mode: u32) -> vec3<f32> {
    switch (mode) {
        case 0u: { // Normal
            return cs;
        }
        case 1u: { // Multiply
            return cb * cs;
        }
        case 2u: { // Screen
            return cb + cs - cb * cs;
        }
        case 3u: { // Overlay
            return vec3<f32>(
                blend_hard_light_ch(cs.r, cb.r),
                blend_hard_light_ch(cs.g, cb.g),
                blend_hard_light_ch(cs.b, cb.b),
            );
        }
        case 4u: { // SoftLight
            return vec3<f32>(
                blend_soft_light_ch(cb.r, cs.r),
                blend_soft_light_ch(cb.g, cs.g),
                blend_soft_light_ch(cb.b, cs.b),
            );
        }
        case 5u: { // HardLight
            return vec3<f32>(
                blend_hard_light_ch(cb.r, cs.r),
                blend_hard_light_ch(cb.g, cs.g),
                blend_hard_light_ch(cb.b, cs.b),
            );
        }
        case 6u: { // ColorDodge
            return vec3<f32>(
                blend_color_dodge_ch(cb.r, cs.r),
                blend_color_dodge_ch(cb.g, cs.g),
                blend_color_dodge_ch(cb.b, cs.b),
            );
        }
        case 7u: { // ColorBurn
            return vec3<f32>(
                blend_color_burn_ch(cb.r, cs.r),
                blend_color_burn_ch(cb.g, cs.g),
                blend_color_burn_ch(cb.b, cs.b),
            );
        }
        case 8u: { // LinearLight
            return vec3<f32>(
                blend_linear_light_ch(cb.r, cs.r),
                blend_linear_light_ch(cb.g, cs.g),
                blend_linear_light_ch(cb.b, cs.b),
            );
        }
        case 9u: { // Darken
            return min(cb, cs);
        }
        case 10u: { // Lighten
            return max(cb, cs);
        }
        case 11u: { // Difference
            return abs(cb - cs);
        }
        case 12u: { // Hue
            return set_lum(set_sat(cs, sat(cb)), lum(cb));
        }
        case 13u: { // Saturation
            return set_lum(set_sat(cb, sat(cs)), lum(cb));
        }
        case 14u: { // Color
            return set_lum(cs, lum(cb));
        }
        case 15u: { // Luminosity
            return set_lum(cb, lum(cs));
        }
        default: {
            return cs;
        }
    }
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let dst = textureLoad(dst_tex, coord, 0);
    let dst_uv = vec2<f32>(
        (f32(gid.x) + 0.5) / f32(params.width),
        (f32(gid.y) + 0.5) / f32(params.height),
    );

    let src_uv = inverse_map_uv(dst_uv);
    let src_in_bounds = src_uv.x >= 0.0 && src_uv.x <= 1.0 && src_uv.y >= 0.0 && src_uv.y <= 1.0;
    var src = vec4<f32>(0.0);
    if (src_in_bounds) {
        src = sample_bilinear_rgba(src_tex, params.src_width, params.src_height, src_uv);
    }

    var mask_val = 1.0;
    if ((params.flags & FLAG_HAS_MASK) != 0u) {
        let mask_uv = select(dst_uv, src_uv, (params.flags & FLAG_MASK_LINKED) != 0u);
        if (mask_uv.x >= 0.0 && mask_uv.x <= 1.0 && mask_uv.y >= 0.0 && mask_uv.y <= 1.0) {
            mask_val = sample_bilinear_r(mask_tex, params.mask_width, params.mask_height, mask_uv);
        } else {
            mask_val = 0.0;
        }
        if ((params.flags & FLAG_MASK_INVERTED) != 0u) {
            mask_val = 1.0 - mask_val;
        }
    }

    let cb = clamp(dst.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let cs = clamp(src.rgb, vec3<f32>(0.0), vec3<f32>(1.0));

    var blend_if_val = 1.0;
    if ((params.flags & FLAG_HAS_BLEND_IF) != 0u) {
        let src_v = blend_if_channel_sample(cs, params.blend_if_channel);
        let dst_v = blend_if_channel_sample(cb, params.blend_if_channel);
        blend_if_val = clamp(
            blend_if_black_ramp(src_v, params.this_black)
                * blend_if_white_ramp(src_v, params.this_white)
                * blend_if_black_ramp(dst_v, params.under_black)
                * blend_if_white_ramp(dst_v, params.under_white),
            0.0,
            1.0,
        );
    }

    let eff_alpha = clamp(
        src.a * mask_val * blend_if_val * params.opacity * params.fill_opacity,
        0.0,
        1.0,
    );
    if (eff_alpha <= 1e-6) {
        textureStore(out_tex, coord, dst);
        return;
    }

    let ab = clamp(dst.a, 0.0, 1.0);
    let blended = clamp(blend_rgb(cb, cs, params.blend_mode), vec3<f32>(0.0), vec3<f32>(1.0));

    var out_rgb: vec3<f32>;
    var out_a: f32;

    if ((params.flags & FLAG_CLIP_TO_BELOW) != 0u) {
        // Clipped to the opacity of the underlying composite (source-atop).
        out_a = ab;
        if (ab > 1e-6) {
            out_rgb = mix(cb, blended, eff_alpha);
        } else {
            out_rgb = vec3<f32>(0.0);
        }
    } else {
        // W3C Compositing Level 1 Source-Over with Blending
        out_a = eff_alpha + ab * (1.0 - eff_alpha);
        if (out_a > 1e-6) {
            out_rgb = ((1.0 - ab) * eff_alpha * cs
                + (1.0 - eff_alpha) * ab * cb
                + eff_alpha * ab * blended) / out_a;
        } else {
            out_rgb = vec3<f32>(0.0);
        }
    }

    textureStore(
        out_tex,
        coord,
        vec4<f32>(clamp(out_rgb, vec3<f32>(0.0), vec3<f32>(1.0)), clamp(out_a, 0.0, 1.0)),
    );
}
