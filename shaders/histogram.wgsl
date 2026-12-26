// GPU-resident 256-bin RGB + Luminance + 64-bin HDR headroom histogram compute shader.
// Uses workgroup-local shared atomics to eliminate global atomic contention
// and avoids any CPU image pixel readback.

struct HistParams {
    width: u32,
    height: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var<uniform> params: HistParams;
// Layout: [0..256) = R, [256..512) = G, [512..768) = B, [768..1024) = Luma, [1024..1088) = HDR headroom (0..4 stops)
@group(0) @binding(2) var<storage, read_write> bins: array<atomic<u32>, 1088>;

var<workgroup> local_r: array<atomic<u32>, 256>;
var<workgroup> local_g: array<atomic<u32>, 256>;
var<workgroup> local_b: array<atomic<u32>, 256>;
var<workgroup> local_l: array<atomic<u32>, 256>;
var<workgroup> local_hdr: array<atomic<u32>, 64>;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    // 16x16 == 256 invocations per workgroup: each clears 1 local SDR bin (and first 64 clear HDR bins).
    atomicStore(&local_r[lid], 0u);
    atomicStore(&local_g[lid], 0u);
    atomicStore(&local_b[lid], 0u);
    atomicStore(&local_l[lid], 0u);
    if (lid < 64u) {
        atomicStore(&local_hdr[lid], 0u);
    }
    workgroupBarrier();

    if (gid.x < params.width && gid.y < params.height) {
        let raw_c = textureLoad(src_tex, vec2<i32>(i32(gid.x), i32(gid.y)), 0).rgb;
        let peak = max(raw_c.x, max(raw_c.y, raw_c.z));
        if (peak > 1.001) {
            let stops = clamp(log2(peak) / 4.0, 0.0, 1.0);
            let hi = min(u32(stops * 63.0 + 0.5), 63u);
            atomicAdd(&local_hdr[hi], 1u);
        }

        let c = clamp(raw_c, vec3<f32>(0.0), vec3<f32>(1.0));
        let luma = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));

        let ri = min(u32(c.x * 255.0 + 0.5), 255u);
        let gi = min(u32(c.y * 255.0 + 0.5), 255u);
        let bi = min(u32(c.z * 255.0 + 0.5), 255u);
        let li = min(u32(luma * 255.0 + 0.5), 255u);

        atomicAdd(&local_r[ri], 1u);
        atomicAdd(&local_g[gi], 1u);
        atomicAdd(&local_b[bi], 1u);
        atomicAdd(&local_l[li], 1u);
    }

    workgroupBarrier();

    let vr = atomicLoad(&local_r[lid]);
    let vg = atomicLoad(&local_g[lid]);
    let vb = atomicLoad(&local_b[lid]);
    let vl = atomicLoad(&local_l[lid]);

    if (vr > 0u) { atomicAdd(&bins[lid], vr); }
    if (vg > 0u) { atomicAdd(&bins[256u + lid], vg); }
    if (vb > 0u) { atomicAdd(&bins[512u + lid], vb); }
    if (vl > 0u) { atomicAdd(&bins[768u + lid], vl); }
    if (lid < 64u) {
        let vh = atomicLoad(&local_hdr[lid]);
        if (vh > 0u) { atomicAdd(&bins[1024u + lid], vh); }
    }
}
