// One cached coverage layer for each active subject or background component.
// params.xy = working dimensions, z = packed mask size, w = mask flags and layer.
@group(0) @binding(0) var pre_tex: texture_2d<f32>;
@group(0) @binding(1) var ai_masks_tex: texture_2d_array<f32>;
@group(0) @binding(2) var linear_sampler: sampler;
@group(0) @binding(3) var<uniform> params: vec4<u32>;

@vertex
fn vs_main(@builtin(vertex_index) id: u32) -> @builtin(position) vec4<f32> {
    let pos = vec2<f32>(f32((id << 1u) & 2u), f32(id & 2u));
    return vec4<f32>(pos * 2.0 - 1.0, 0.0, 1.0);
}

fn mask_sample(uv: vec2<f32>) -> f32 {
    let size = vec2<f32>(f32(params.z & 65535u), f32(params.z >> 16u));
    let coord = clamp(uv * size, vec2<f32>(0.5), size - 0.5);
    let st = coord / vec2<f32>(textureDimensions(ai_masks_tex, 0));
    return textureSampleLevel(ai_masks_tex, linear_sampler, st, i32((params.w >> 8u) & 15u), 0.0).r;
}

fn luma2020(rgb: vec3<f32>) -> f32 {
    return dot(rgb, vec3<f32>(0.2627, 0.6780, 0.0593));
}

// Test for a narrow bright or dark line, with comparable colour on both
// sides. Measure in approximately perceptual space so dark hairs also count.
fn strand_light(uv: vec2<f32>) -> f32 {
    // Integrate within each working pixel so individual sensor samples do
    // not repeatedly break a trace when the image is viewed at 1:1.
    let delta = 0.32 / vec2<f32>(params.xy);
    var rgb = vec3<f32>(0.0);
    for (var k = 0u; k < 4u; k++) {
        let q = vec2<f32>(select(-1.0, 1.0, (k & 1u) != 0u), select(-1.0, 1.0, k > 1u));
        rgb += textureSampleLevel(pre_tex, linear_sampler, uv + q * delta, 0.0).rgb;
    }
    return sqrt(max(0.0, luma2020(0.25 * rgb)));
}

fn strand_peak(center: f32, one: f32, two: f32) -> f32 {
    return (center - 0.5 * (one + two)) / max(0.16, center + 0.5 * (one + two))
        * (1.0 - smoothstep(0.45, 1.4, abs(one - two) / max(0.001, abs(center - 0.5 * (one + two)))));
}

// Do not use a previously recovered one-pixel hair as an anchor. Look for
// support on both sides, a short distance farther into the silhouette.
fn attached(pos: vec2<f32>, advance: vec2<f32>, across: vec2<f32>, bg: bool) -> bool {
    let v = mask_sample(pos);
    if (select(v, 1.0-v, bg) <= 0.27) { return false; }
    let left = mask_sample(pos + 2.0 * advance - 4.0 * across);
    let right = mask_sample(pos + 2.0 * advance + 4.0 * across);
    return select(min(left, right), 1.0 - max(left, right), bg) > 0.27;
}

// Outside the normal edge radius, accept only coherent ridges pointing back
// to the subject. Look along the ridge in both directions. The normal search
// can move a pixel either way each step as the strand bends.
fn strand_coverage(uv: vec2<f32>, bg: bool) -> f32 {
    let px = 1.0 / vec2<f32>(params.xy);
    let center = strand_light(uv);
    let dx = vec2<f32>(px.x * 4.0, 0.0);
    let dy = vec2<f32>(0.0, px.y * 4.0);
    let x = strand_peak(center, strand_light(uv-dx), strand_light(uv+dx));
    let y = strand_peak(center, strand_light(uv-dy), strand_light(uv+dy));
    let vertical = abs(x) > abs(y);
    let peak = select(y, x, vertical);
    if (abs(peak) < 0.028) { return 0.0; }
    let along = select(vec2<f32>(px.x, 0.0), vec2<f32>(0.0, px.y), vertical);
    let across = select(vec2<f32>(0.0, px.y), vec2<f32>(px.x, 0.0), vertical);
    let polarity = sign(peak);
    var slope = 0.0;
    var best = -2.0;
    // Find the tangent that is supported on *both* sides of this point.
    for (var k = -4; k <= 4; k++) {
        let v = 4.0 * along + f32(k) * across;
        let signal = min(polarity * strand_light(uv - v), polarity * strand_light(uv + v));
        if (signal > best) { best = signal; slope = f32(k); }
    }
    if (best < polarity * center - max(0.008, center * abs(peak) * 1.55)) { return 0.0; }
    let reach = 0.19 * f32(params.y);
    let steps = min(160u, u32(reach * 0.25));
    for (var side = -1; side <= 1; side += 2) {
        let advance = along * (4.0 * f32(side));
        var drift = slope * f32(side);
        var point = uv;
        var misses = 0;
        var length = 0u;
        for (var i = 0u; i < steps; i++) {
            let at = point + advance + across * drift;
            if (any(at < vec2<f32>(0.0)) || any(at > vec2<f32>(1.0))) { break; }
            if (attached(at, advance, across, bg)) {
                if (length >= min(i, 3u)) { return smoothstep(0.023, 0.096, abs(peak)); }
                break;
            }
            let l = polarity * strand_light(at - across);
            let m = polarity * strand_light(at);
            let r = polarity * strand_light(at + across);
            let shift = select(0.0, select(-1.0, 1.0, r > l), max(l,r) > m);
            let sample_pos = at + shift * across;
            let response = polarity * strand_peak(polarity * max(m, max(l,r)),
                strand_light(sample_pos - across * 4.0), strand_light(sample_pos + across * 4.0));
            if (response > 0.018) {
                point = sample_pos;
                drift = clamp(drift + 0.55 * shift, -5.0, 5.0);
                misses = max(0, misses-1);
                length += 1u;
            } else {
                point = at;
                misses += 2;
                if (misses > 3) {
                    // The silhouette can be recessed a few pixels where
                    // the hair meets fur of similar brightness.
                    if (length >= 4u) {
                        let root = at + (advance + across * drift) * min(0.003 * f32(params.y), f32(steps - i));
                        if (attached(root, advance, across, bg)) {
                            return smoothstep(0.023, 0.096, abs(peak));
                        }
                    }
                    break;
                }
            }
        }
    }
    return 0.0;
}

@fragment
fn fs_main(@builtin(position) position: vec4<f32>) -> @location(0) f32 {
    let uv = position.xy / vec2<f32>(params.xy);
    let bg = (params.w & 32u) != 0u;
    let a = mask_sample(uv);
    if (select(a, 1.0-a, bg) >= 0.25) { return 0.0; }
    return strand_coverage(uv, bg);
}
