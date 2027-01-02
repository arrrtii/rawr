// Zero-copy viewport shader rendering the GPU-resident developed texture
// directly inside egui's wgpu render pass with pan/zoom and Before/After split.

struct ViewportParams {
    canvas_size: vec2<f32>,
    image_size: vec2<f32>,
    pan_offset: vec2<f32>,
    zoom: f32,
    split_x: f32,
    compare_mode: u32,    // 0 = After, 1 = Full Before, 2 = Split Curtain
    surface_mode: u32,    // 0 = SDR non-sRGB, 1 = hardware sRGB, 2 = Extended Linear HDR/EDR (Rgba16Float)
    color_flags: u32,     // bit0=apply_display_lut, bit1=apply_soft_proof, bit2=show_gamut_warning
    edr_max_linear: f32,  // > 1.0 softly caps extended linear output; <= 1.0 allows unclamped up to 16.0
};

struct VertexOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@group(0) @binding(0) var after_tex: texture_2d<f32>;
@group(0) @binding(1) var before_tex: texture_2d<f32>;
@group(0) @binding(2) var linear_sampler: sampler;
@group(0) @binding(3) var nearest_sampler: sampler;
@group(0) @binding(4) var<uniform> vp: ViewportParams;
@group(0) @binding(5) var display_lut_tex: texture_3d<f32>;
@group(0) @binding(6) var proof_lut_tex: texture_3d<f32>;
@group(0) @binding(7) var gamut_lut_tex: texture_3d<f32>;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VertexOut {
    // Fullscreen triangle covering NDC [-1, 1]
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    var out: VertexOut;
    out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

fn srgb_to_linear_ch(v: f32) -> f32 {
    let c = clamp(v, 0.0, 1.0);
    if (c <= 0.04045) {
        return c / 12.92;
    }
    return pow((c + 0.055) / 1.055, 2.4);
}

fn srgb_to_linear_extended_ch(v: f32) -> f32 {
    let s = select(1.0, -1.0, v < 0.0);
    let a = abs(v);
    if (a <= 0.04045) {
        return s * (a / 12.92);
    }
    return s * pow((a + 0.055) / 1.055, 2.4);
}

fn encode_for_surface(srgb_val: vec3<f32>) -> vec3<f32> {
    if (vp.surface_mode == 2u) {
        var lin = vec3<f32>(
            srgb_to_linear_extended_ch(srgb_val.x),
            srgb_to_linear_extended_ch(srgb_val.y),
            srgb_to_linear_extended_ch(srgb_val.z),
        );
        if (vp.edr_max_linear > 1.0) {
            let cap = min(vp.edr_max_linear, 16.0);
            let knee = max(1.0, cap * 0.85);
            let peak = max(lin.x, max(lin.y, lin.z));
            if (peak > knee) {
                let headroom = max(cap - knee, 1e-4);
                let excess = peak - knee;
                let compressed = knee + headroom * (excess / (excess + headroom));
                lin = lin * (compressed / peak);
            }
            lin = clamp(lin, vec3<f32>(-16.0), vec3<f32>(cap));
        } else {
            lin = clamp(lin, vec3<f32>(-16.0), vec3<f32>(16.0));
        }
        return lin;
    }
    if (vp.surface_mode == 1u) {
        return vec3<f32>(
            srgb_to_linear_ch(srgb_val.x),
            srgb_to_linear_ch(srgb_val.y),
            srgb_to_linear_ch(srgb_val.z),
        );
    }
    return clamp(srgb_val, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn sample_lut3d(lut: texture_3d<f32>, rgb: vec3<f32>) -> vec3<f32> {
    let dim = vec3<f32>(textureDimensions(lut));
    let uv = clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)) * ((dim - vec3<f32>(1.0)) / dim) + vec3<f32>(0.5) / dim;
    return textureSampleLevel(lut, linear_sampler, uv, 0.0).rgb;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    // Convert canvas UV [0, 1] -> canvas pixel coordinate -> image UV [0, 1]
    let canvas_px = in.uv * vp.canvas_size;
    let center = vp.canvas_size * 0.5 + vp.pan_offset;
    let display_size = vp.image_size * vp.zoom;
    let top_left = center - display_size * 0.5;
    let img_uv = (canvas_px - top_left) / max(display_size, vec2<f32>(1.0));

    // Match theme::BG_CANVAS (#272727) when the viewport covers the egui canvas.
    let bg = vec3<f32>(39.0 / 255.0);

    if (img_uv.x < 0.0 || img_uv.x > 1.0 || img_uv.y < 0.0 || img_uv.y > 1.0) {
        // Subtle 1px darkroom border right around the photo edge
        let d_px = max(
            max(top_left - canvas_px, canvas_px - (top_left + display_size)),
            vec2<f32>(0.0)
        );
        let border = max(d_px.x, d_px.y);
        if (border <= 1.0) {
            return vec4<f32>(encode_for_surface(vec3<f32>(0.10, 0.10, 0.10)), 1.0);
        }
        return vec4<f32>(encode_for_surface(bg), 1.0);
    }

    let use_before =
        (vp.compare_mode == 1u) ||
        (vp.compare_mode == 2u && in.uv.x < vp.split_x);

    // Switch to crisp nearest-neighbor pixel grid when zoomed in >= 300%
    var col: vec3<f32>;
    if (vp.zoom >= 3.0) {
        if (use_before) {
            col = textureSampleLevel(before_tex, nearest_sampler, img_uv, 0.0).rgb;
        } else {
            col = textureSampleLevel(after_tex, nearest_sampler, img_uv, 0.0).rgb;
        }
    } else {
        if (use_before) {
            col = textureSampleLevel(before_tex, linear_sampler, img_uv, 0.0).rgb;
        } else {
            col = textureSampleLevel(after_tex, linear_sampler, img_uv, 0.0).rgb;
        }
    }

    // Soft Proofing, Out-of-Gamut Warning, and Calibrated Monitor ICC 3D LUT.
    // Skipped in Extended Linear HDR/EDR mode (surface_mode == 2u) so >1.0 HDR values are never clamped.
    if (vp.surface_mode != 2u) {
        let apply_display_lut = (vp.color_flags & 1u) != 0u;
        let apply_soft_proof = (vp.color_flags & 2u) != 0u;
        let show_gamut_warning = (vp.color_flags & 4u) != 0u;
        let src_srgb = col;
        if (apply_soft_proof) {
            col = sample_lut3d(proof_lut_tex, src_srgb);
        }
        if (show_gamut_warning) {
            let gamut_sev = sample_lut3d(gamut_lut_tex, src_srgb).r;
            if (gamut_sev > 0.35) {
                let tint_w = clamp((gamut_sev - 0.35) * 2.2, 0.45, 0.88);
                col = mix(col, vec3<f32>(0.05, 0.88, 0.96), tint_w);
            }
        }
        if (apply_display_lut) {
            col = sample_lut3d(display_lut_tex, col);
        }
    }

    // Crisp luminous divider line in Split Curtain mode
    if (vp.compare_mode == 2u) {
        let split_px = vp.split_x * vp.canvas_size.x;
        let dist = abs(canvas_px.x - split_px);
        if (dist < 1.25) {
            col = vec3<f32>(0.96, 0.96, 0.98);
        } else if (dist < 2.25) {
            col = mix(col, vec3<f32>(0.08, 0.08, 0.10), 0.7);
        }
    }

    return vec4<f32>(encode_for_surface(col), 1.0);
}
