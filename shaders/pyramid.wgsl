// Multi-Scale Edge-Aware Bilateral Decomposition (Phase 2)
//
// Two separable passes (Horizontal -> Vertical) decompose the scene-referred
// Linear Rec.2020 luminance into:
//   R = fine_log_luma   (for Texture micro-contrast)
//   G = mid_log_luma    (for Halo-Free Clarity)
//   B = coarse_log_luma (for Halo-Free Shadows & Highlights recovery)
//   A = dark_channel    (for Atmospheric Dehaze transmission)

struct PyramidParams {
    width: u32,
    height: u32,
    pass_dir: u32, // 0 = horizontal from Linear Rec.2020, 1 = vertical from intermediate
    _pad0: u32,
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var<uniform> params: PyramidParams;
@group(0) @binding(2) var out_tex: texture_storage_2d<rgba16float, write>;

fn luma2020(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2627, 0.6780, 0.0593));
}

fn load_feature(x: i32, y: i32) -> vec4<f32> {
    let cx = clamp(x, 0, i32(params.width) - 1);
    let cy = clamp(y, 0, i32(params.height) - 1);
    let v = textureLoad(src_tex, vec2<i32>(cx, cy), 0);
    if (params.pass_dir == 0u) {
        let log_y = log2(max(luma2020(v.rgb), 1e-5));
        let dark_ch = min(v.r, min(v.g, v.b));
        return vec4<f32>(log_y, log_y, log_y, dark_ch);
    }
    return v;
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let step_vec = select(vec2<i32>(0, 1), vec2<i32>(1, 0), params.pass_dir == 0u);
    // Scale bilateral filter taps proportionally above 1600px so 24-60MP full-res exports
    // match interactive viewport skin smoothing & clarity 1:1.
    let res_scale = clamp(f32(max(params.width, params.height)) / 1600.0, 1.0, 4.0);

    let center = load_feature(x, y);

    // 1. Fine scale (radius 2px @ 1600px, edge-aware sigma = 0.55 EV) -> Texture base
    var fine_sum: f32 = center.x;
    var fine_w: f32 = 1.0;
    for (var i: i32 = 1; i <= 2; i = i + 1) {
        let sp = exp(-f32(i * i) * 0.35);
        let scaled_off = max(1, i32(round(f32(i) * res_scale)));
        for (var s: i32 = -1; s <= 1; s = s + 2) {
            let p = vec2<i32>(x, y) + step_vec * (scaled_off * s);
            let nb = load_feature(p.x, p.y);
            let d = nb.x - center.x;
            let w = sp * exp(-(d * d) / 0.60);
            fine_sum += nb.x * w;
            fine_w += w;
        }
    }

    // 2. Mid scale (radius 10px @ 1600px, edge-aware sigma = 0.90 EV) -> Clarity & Skin Smooth base
    var mid_sum: f32 = center.y;
    var mid_w: f32 = 1.0;
    var mid_offsets = array<i32, 5>(2, 4, 6, 8, 11);
    for (var k: i32 = 0; k < 5; k = k + 1) {
        let off = mid_offsets[k];
        let sp = exp(-f32(off * off) / 90.0);
        let scaled_off = max(1, i32(round(f32(off) * res_scale)));
        for (var s: i32 = -1; s <= 1; s = s + 2) {
            let p = vec2<i32>(x, y) + step_vec * (scaled_off * s);
            let nb = load_feature(p.x, p.y);
            let d = nb.y - center.y;
            let w = sp * exp(-(d * d) / 1.65);
            mid_sum += nb.y * w;
            mid_w += w;
        }
    }

    // 3. Coarse scale (radius 32px @ 1600px, edge-aware sigma = 1.25 EV) -> Halo-Free Shadows/Highlights + Dehaze veil
    var coarse_sum: f32 = center.z;
    var coarse_w: f32 = 1.0;
    var dark_min: f32 = center.w;
    var coarse_offsets = array<i32, 6>(4, 9, 15, 22, 30, 40);
    for (var k: i32 = 0; k < 6; k = k + 1) {
        let off = coarse_offsets[k];
        let sp = exp(-f32(off * off) / 900.0);
        let scaled_off = max(1, i32(round(f32(off) * res_scale)));
        for (var s: i32 = -1; s <= 1; s = s + 2) {
            let p = vec2<i32>(x, y) + step_vec * (scaled_off * s);
            let nb = load_feature(p.x, p.y);
            let d = nb.z - center.z;
            let w = sp * exp(-(d * d) / 3.1);
            coarse_sum += nb.z * w;
            coarse_w += w;
            dark_min = min(dark_min, nb.w);
        }
    }

    let out_val = vec4<f32>(
        fine_sum / fine_w,
        mid_sum / mid_w,
        coarse_sum / coarse_w,
        mix(dark_min, center.w, 0.25),
    );
    textureStore(out_tex, vec2<i32>(x, y), out_val);
}
