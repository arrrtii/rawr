//! A single fixed-size GPU scratch buffer holds the input controls, the sample
//! means and 25 pairs of source/developed pixels per anchor. No image download.
use crate::wgpu;
use rawr_color::Mat3;
use rawr_core::{ColorAnchor, EditRecipe, GeometrySettings, MAX_COLOR_ANCHORS};

const INPUT_ROWS: usize = 3;
const SAMPLE_ROWS: usize = 2;
const PATCH: usize = 25;

pub(super) fn scratch(device: &wgpu::Device) -> wgpu::Buffer {
    let rows = MAX_COLOR_ANCHORS * (INPUT_ROWS + SAMPLE_ROWS * (PATCH + 1));
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("rawr_color_anchor_scratch"),
        size: (rows * size_of::<[f32; 4]>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn homography(geometry: &GeometrySettings, aspect: f32) -> Mat3 {
    Mat3(rawr_optics::geometry_inverse_homography(geometry, aspect).map(|[a, b, c, _]| [a, b, c]))
}

fn project(matrix: Mat3, uv: [f32; 2]) -> Option<[f32; 2]> {
    let [x, y, w] = matrix.mul_vec([uv[0], uv[1], 1.]);
    let out = [x / w, y / w];
    (w > 1e-6 && out.iter().all(|v| v.is_finite())).then_some(out)
}

/// Save in the photo's coordinate system, independent of subsequent cropping.
pub fn anchor_source_uv(
    geometry: &GeometrySettings,
    aspect: f32,
    uv: [f32; 2],
) -> Option<[f32; 2]> {
    project(homography(geometry, aspect), uv)
}

/// Locate an anchor on a cropped or straightened preview. Samples outside the
/// active image pause until they are inside the frame again.
pub fn anchor_preview_uv(
    geometry: &GeometrySettings,
    aspect: f32,
    source_uv: [f32; 2],
) -> Option<[f32; 2]> {
    visible_uv(homography(geometry, aspect).inverse()?, source_uv)
}

fn visible_uv(to_output: Mat3, source_uv: [f32; 2]) -> Option<[f32; 2]> {
    let point = project(to_output, source_uv)?;
    point
        .iter()
        .all(|v| (-1e-5..=1.00001).contains(v))
        .then(|| point.map(|v| v.clamp(0., 1.)))
}

fn rows(anchor: &ColorAnchor, to_output: Mat3) -> Option<[[f32; 4]; INPUT_ROWS]> {
    if !anchor.enabled || anchor.strength == 0. || !anchor.is_valid() {
        return None;
    }
    // Never use a clamped, unrelated edge pixel as the reference if a crop
    // excludes the original sample. Restoring the crop reactivates the anchor.
    let [x, y] = visible_uv(to_output, anchor.source_uv)?;
    let [r, g, b] = anchor.target_rgb;
    Some([
        [x, y, 0.02 + anchor.range * 0.002, anchor.radius * 0.01],
        [r, g, b, anchor.strength * 0.01],
        [anchor.tone * 0.01, 0., 0., 0.],
    ])
}

pub(super) fn upload(
    queue: &wgpu::Queue,
    scratch: &wgpu::Buffer,
    recipe: &EditRecipe,
    aspect: f32,
) -> u32 {
    if recipe.color_anchors.is_empty()
        || recipe
            .point_colors
            .iter()
            .any(|sw| sw.enabled && sw.visualize_range)
    {
        return 0;
    }
    let Some(to_output) = homography(&recipe.geometry, aspect).inverse() else {
        return 0;
    };
    let mut input = [[[0.; 4]; INPUT_ROWS]; MAX_COLOR_ANCHORS];
    let mut count = 0;
    for anchor in recipe.color_anchors.iter().take(MAX_COLOR_ANCHORS) {
        if let Some(data) = rows(anchor, to_output) {
            input[count] = data;
            count += 1;
        }
    }
    if count > 0 {
        queue.write_buffer(scratch, 0, bytemuck::cast_slice(&input[..count]));
    }
    count as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anchor_tracks_geometry_and_turns_off_when_out_of_frame() {
        let geometry = GeometrySettings {
            crop_rect: [0.2, 0.2, 0.7, 0.9],
            straighten_deg: 15.,
            flip_h: true,
            perspective_h: 5.,
            ..Default::default()
        };
        let source = anchor_source_uv(&geometry, 1.5, [0.4, 0.8]).unwrap();
        let anchor = ColorAnchor::new(source, [0.25; 3]);
        let current = homography(&geometry, 1.5).inverse().unwrap();
        let packed = rows(&anchor, current).unwrap();
        assert!((packed[0][0] - 0.4).abs() < 1e-5);
        assert!((packed[0][1] - 0.8).abs() < 1e-5);
        let outside = ColorAnchor::new([0.01, 0.03], [0.25; 3]);
        assert!(rows(&outside, current).is_none());
        assert!(rows(&outside, Mat3::IDENTITY).is_some());
        assert!(
            rows(
                &ColorAnchor {
                    enabled: false,
                    ..anchor
                },
                current
            )
            .is_none()
        );
        assert!(
            rows(
                &ColorAnchor {
                    range: f32::NAN,
                    ..anchor
                },
                current
            )
            .is_none()
        );
    }
}
