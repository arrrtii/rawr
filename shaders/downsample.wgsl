// High-quality area/box-averaged linear HDR downsampler for Adaptive Viewport Proxy.
// Preserves unbounded linear Rec.2020 values (> 1.0) with exact fractional pixel overlap.

struct DownsampleParams {
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var<uniform> params: DownsampleParams;
@group(0) @binding(2) var dst_tex: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.dst_w || gid.y >= params.dst_h) {
        return;
    }
    let scale_x = f32(params.src_w) / f32(params.dst_w);
    let scale_y = f32(params.src_h) / f32(params.dst_h);
    let sx0 = f32(gid.x) * scale_x;
    let sx1 = f32(gid.x + 1u) * scale_x;
    let sy0 = f32(gid.y) * scale_y;
    let sy1 = f32(gid.y + 1u) * scale_y;

    let ix0 = clamp(i32(floor(sx0)), 0, i32(params.src_w) - 1);
    let ix1 = clamp(max(i32(ceil(sx1)) - 1, ix0), 0, i32(params.src_w) - 1);
    let iy0 = clamp(i32(floor(sy0)), 0, i32(params.src_h) - 1);
    let iy1 = clamp(max(i32(ceil(sy1)) - 1, iy0), 0, i32(params.src_h) - 1);

    var acc = vec4<f32>(0.0);
    var w_sum = 0.0;
    for (var iy = iy0; iy <= iy1; iy = iy + 1) {
        let wy = max(min(f32(iy + 1), sy1) - max(f32(iy), sy0), 0.0);
        for (var ix = ix0; ix <= ix1; ix = ix + 1) {
            let wx = max(min(f32(ix + 1), sx1) - max(f32(ix), sx0), 0.0);
            let w = wx * wy;
            acc += textureLoad(src_tex, vec2<i32>(ix, iy), 0) * w;
            w_sum += w;
        }
    }
    let out_val = acc / max(w_sum, 1e-6);
    textureStore(dst_tex, vec2<i32>(i32(gid.x), i32(gid.y)), out_val);
}
