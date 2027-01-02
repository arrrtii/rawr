//! Scene-referred color science, `.cube` 3D LUTs, `.dcp` camera profiles, and
//! pure-Rust `moxcms` ICC color management for `rawr`.

pub mod dcp;
pub mod icc;
pub mod lut;

pub use dcp::{DcpError, DcpProfile};
pub use icc::{
    IccError, OutputColorSpace, SoftProofLut, SoftProofOptions, build_display_lut_from_icc,
    build_soft_proof_for_space, build_soft_proof_for_space_with_options, build_soft_proof_from_icc,
    build_soft_proof_from_icc_with_options, build_soft_proof_lut,
    build_soft_proof_lut_with_options, transform_srgb_u8_to_space, transform_srgb_u16_to_space,
};
pub use lut::{Lut3D, LutError};

/// Row-major 3x3 matrix.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mat3(pub [[f32; 3]; 3]);

impl Mat3 {
    pub const IDENTITY: Self = Self([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);

    #[inline]
    pub fn mul_vec(&self, v: [f32; 3]) -> [f32; 3] {
        let m = &self.0;
        [
            m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
        ]
    }

    #[inline]
    pub fn mul_mat(&self, rhs: &Self) -> Self {
        let a = &self.0;
        let b = &rhs.0;
        let mut out = [[0.0f32; 3]; 3];
        for r in 0..3 {
            for c in 0..3 {
                out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
            }
        }
        Self(out)
    }

    #[inline]
    pub fn determinant(&self) -> f32 {
        let m = &self.0;
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    }

    pub fn inverse(&self) -> Option<Self> {
        let det = self.determinant();
        if det.abs() < 1e-10 || !det.is_finite() {
            return None;
        }
        let inv_det = 1.0 / det;
        let m = &self.0;
        Some(Self([
            [
                (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * inv_det,
                (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * inv_det,
                (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv_det,
            ],
            [
                (m[1][2] * m[2][0] - m[1][0] * m[2][2]) * inv_det,
                (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv_det,
                (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * inv_det,
            ],
            [
                (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * inv_det,
                (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * inv_det,
                (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv_det,
            ],
        ]))
    }

    pub fn normalize_rows(&self) -> Self {
        let mut out = self.0;
        for row in &mut out {
            let sum = row[0] + row[1] + row[2];
            if sum.abs() > 1e-6 {
                row[0] /= sum;
                row[1] /= sum;
                row[2] /= sum;
            }
        }
        Self(out)
    }

    pub fn to_wgsl_rows(&self) -> [[f32; 4]; 3] {
        [
            [self.0[0][0], self.0[0][1], self.0[0][2], 0.0],
            [self.0[1][0], self.0[1][1], self.0[1][2], 0.0],
            [self.0[2][0], self.0[2][1], self.0[2][2], 0.0],
        ]
    }
}

pub const XYZ_D65_TO_REC2020: Mat3 = Mat3([
    [1.716_651_2, -0.355_670_8, -0.253_366_3],
    [-0.666_684_4, 1.616_481_2, 0.015_768_5],
    [0.017_639_9, -0.042_770_6, 0.942_103_1],
]);

pub const REC2020_TO_XYZ_D65: Mat3 = Mat3([
    [0.636_958, 0.144_616_9, 0.168_881],
    [0.262_700_2, 0.677_998_1, 0.059_301_7],
    [0.000_000_0, 0.028_072_7, 1.060_985_1],
]);

pub const BRADFORD_D50_TO_D65: Mat3 = Mat3([
    [0.955_576_6, -0.023_039_3, 0.063_163_6],
    [-0.028_289_5, 1.009_941_6, 0.021_007_7],
    [0.012_298_2, -0.020_483_0, 1.329_909_8],
]);

pub const SRGB_TO_REC2020: Mat3 = Mat3([
    [0.627_403_9, 0.329_283, 0.043_313_1],
    [0.069_097_3, 0.919_540_4, 0.011_362_3],
    [0.016_391_4, 0.088_013_3, 0.895_595_3],
]);

pub const REC2020_TO_SRGB: Mat3 = Mat3([
    [1.660_491, -0.587_641_1, -0.072_849_9],
    [-0.124_550_5, 1.132_899_9, -0.008_349_4],
    [-0.018_150_8, -0.100_578_9, 1.118_729_7],
]);

pub fn camera_to_rec2020_from_xyz_d50(xyz_d50_to_cam: [[f32; 3]; 3]) -> Mat3 {
    let m = Mat3(xyz_d50_to_cam);
    let Some(cam_to_xyz_d50) = m.inverse() else {
        return SRGB_TO_REC2020;
    };
    let cam_to_xyz_d65 = BRADFORD_D50_TO_D65.mul_mat(&cam_to_xyz_d50);
    let cam_to_rec2020 = XYZ_D65_TO_REC2020.mul_mat(&cam_to_xyz_d65);
    cam_to_rec2020.normalize_rows()
}

#[inline]
pub fn srgb_to_linear(v: f32) -> f32 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
pub fn linear_to_srgb(v: f32) -> f32 {
    let c = v.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

pub fn agx_tonemap_rec2020(rec2020: [f32; 3]) -> [f32; 3] {
    let srgb_lin = REC2020_TO_SRGB.mul_vec(rec2020);
    let c = [
        srgb_lin[0].max(0.0),
        srgb_lin[1].max(0.0),
        srgb_lin[2].max(0.0),
    ];

    const AGX_INSET: Mat3 = Mat3([
        [0.842_479_05, 0.078_433_6, 0.079_223_75],
        [0.042_328_24, 0.878_468_63, 0.079_166_13],
        [0.042_375_65, 0.078_433_6, 0.879_143],
    ]);
    const AGX_OUTSET: Mat3 = Mat3([
        [1.196_879, -0.098_020_88, -0.099_029_74],
        [-0.052_896_85, 1.151_903_1, -0.098_961_18],
        [-0.052_971_63, -0.098_043_45, 1.151_073_7],
    ]);

    let mut v = AGX_INSET.mul_vec(c);

    const MIN_EV: f32 = -12.473_93;
    const MAX_EV: f32 = 4.026_069;
    for ch in &mut v {
        let log_v = ch.max(1e-10).log2().clamp(MIN_EV, MAX_EV);
        let x = (log_v - MIN_EV) / (MAX_EV - MIN_EV);
        let x2 = x * x;
        let x4 = x2 * x2;
        *ch = 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x
            + 0.4298 * x2
            + 0.1191 * x
            - 0.00232;
    }

    let out = AGX_OUTSET.mul_vec(v);
    [
        out[0].clamp(0.0, 1.0).powf(2.2),
        out[1].clamp(0.0, 1.0).powf(2.2),
        out[2].clamp(0.0, 1.0).powf(2.2),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rec2020_srgb_roundtrip() {
        let sample = [0.25, 0.5, 0.75];
        let r = SRGB_TO_REC2020.mul_vec(sample);
        let back = REC2020_TO_SRGB.mul_vec(r);
        for i in 0..3 {
            assert!((back[i] - sample[i]).abs() < 1e-4, "channel {i} mismatch");
        }
    }

    #[test]
    fn camera_matrix_preserves_neutral_gray() {
        let xyz_to_cam = [
            [0.6722, -0.0635, -0.0963],
            [-0.4287, 1.2460, 0.2028],
            [-0.0908, 0.2162, 0.5668],
        ];
        let mat = camera_to_rec2020_from_xyz_d50(xyz_to_cam);
        let gray = mat.mul_vec([0.5, 0.5, 0.5]);
        for ch in gray {
            assert!((ch - 0.5).abs() < 1e-4, "neutral gray shifted: {gray:?}");
        }
    }

    #[test]
    fn agx_is_monotonic_and_bounded() {
        let mut prev = -1.0f32;
        for step in 0..=40 {
            let v = (step as f32) * 0.25;
            let out = agx_tonemap_rec2020([v, v, v]);
            assert!(out[0] >= prev - 1e-4);
            assert!((0.0..=1.0).contains(&out[0]));
            prev = out[0];
        }
    }

    #[test]
    fn cube_lut_parse_and_sample_identity() {
        let cube = "\
TITLE \"Test Identity\"
LUT_3D_SIZE 2
0.0 0.0 0.0
1.0 0.0 0.0
0.0 1.0 0.0
1.0 1.0 0.0
0.0 0.0 1.0
1.0 0.0 1.0
0.0 1.0 1.0
1.0 1.0 1.0
";
        let lut = Lut3D::parse_cube(cube).unwrap();
        assert_eq!(lut.title, "Test Identity");
        let s = lut.sample([0.25, 0.5, 0.75]);
        assert!((s[0] - 0.25).abs() < 1e-5);
        assert!((s[1] - 0.5).abs() < 1e-5);
        assert!((s[2] - 0.75).abs() < 1e-5);
    }

    #[test]
    fn srgb_export_profile_has_icc_d50_and_aligned_tags() {
        let bytes = OutputColorSpace::Srgb.encode_icc_bytes().unwrap();
        let word = |at: usize| u32::from_be_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
        assert_eq!([word(68), word(72), word(76)], [0xf6d6, 0x10000, 0xd32d]);
        assert_eq!(word(0), bytes.len());
        assert_eq!(bytes.len() % 4, 0);
        for i in 0..word(128) {
            let offset = word(136 + i * 12);
            assert_eq!(offset % 4, 0, "unaligned tag {i}");
            assert!(offset + word(140 + i * 12) <= bytes.len());
        }
        assert!(moxcms::ColorProfile::new_from_slice(&bytes).is_ok());
    }

    #[test]
    fn moxcms_encodes_icc_and_builds_display_lut() {
        let p3_bytes = OutputColorSpace::DisplayP3.encode_icc_bytes().unwrap();
        assert!(p3_bytes.len() > 200);
        let lut = build_display_lut_from_icc(&p3_bytes, 17).unwrap();
        assert_eq!(lut.size, 17);
        assert_eq!(lut.data.len(), 17 * 17 * 17);
        // White maps to white across Display P3 ICC transform
        let w = lut.sample([1.0, 1.0, 1.0]);
        assert!(
            (w[0] - 1.0).abs() < 0.02 && (w[1] - 1.0).abs() < 0.02 && (w[2] - 1.0).abs() < 0.02
        );
    }

    #[test]
    fn soft_proof_roundtrip_and_gamut_detection() {
        // sRGB -> sRGB roundtrip should have near-zero out-of-gamut severity everywhere
        let srgb_proof = build_soft_proof_for_space(OutputColorSpace::Srgb, 17).unwrap();
        assert_eq!(srgb_proof.proof_lut.size, 17);
        assert_eq!(srgb_proof.gamut_lut.size, 17);
        let mid_proof = srgb_proof.proof_lut.sample([0.25, 0.5, 0.75]);
        let mid_gamut = srgb_proof.gamut_lut.sample([0.25, 0.5, 0.75]);
        assert!((mid_proof[0] - 0.25).abs() < 0.02);
        assert!((mid_proof[1] - 0.5).abs() < 0.02);
        assert!((mid_proof[2] - 0.75).abs() < 0.02);
        assert!(
            mid_gamut[0] < 0.05,
            "sRGB in sRGB must be in-gamut: {mid_gamut:?}"
        );

        // Building from encoded ICC bytes should succeed cleanly
        let adobe_bytes = OutputColorSpace::AdobeRgb.encode_icc_bytes().unwrap();
        let adobe_proof = build_soft_proof_from_icc(&adobe_bytes, 17).unwrap();
        let gray = adobe_proof.proof_lut.sample([0.5, 0.5, 0.5]);
        assert!(
            (gray[0] - 0.5).abs() < 0.02
                && (gray[1] - 0.5).abs() < 0.02
                && (gray[2] - 0.5).abs() < 0.02
        );

        // Grayscale target profile flags saturated colors as strongly out-of-gamut
        let gray_profile = moxcms::ColorProfile::new_gray_with_gamma(2.2);
        let gray_proof = build_soft_proof_lut(&gray_profile, 17).unwrap();
        let red_gamut = gray_proof.gamut_lut.sample([1.0, 0.0, 0.0]);
        let neutral_gamut = gray_proof.gamut_lut.sample([0.5, 0.5, 0.5]);
        assert!(
            red_gamut[0] > 0.35,
            "pure red must exceed gamut warning threshold on grayscale target: {red_gamut:?}"
        );
        assert!(
            neutral_gamut[0] < 0.2,
            "neutral gray should remain in-gamut on grayscale target: {neutral_gamut:?}"
        );
    }

    #[test]
    fn soft_proof_simulate_paper_ink_lifts_black_and_warms_white() {
        let plain = build_soft_proof_for_space_with_options(
            OutputColorSpace::Srgb,
            17,
            SoftProofOptions {
                simulate_paper_ink: false,
            },
        )
        .unwrap();
        let paper = build_soft_proof_for_space_with_options(
            OutputColorSpace::Srgb,
            17,
            SoftProofOptions {
                simulate_paper_ink: true,
            },
        )
        .unwrap();

        let plain_black = plain.proof_lut.sample([0.0, 0.0, 0.0]);
        let paper_black = paper.proof_lut.sample([0.0, 0.0, 0.0]);
        let paper_white = paper.proof_lut.sample([1.0, 1.0, 1.0]);

        assert!(
            plain_black[0] <= 1e-4 && plain_black[1] <= 1e-4 && plain_black[2] <= 1e-4,
            "simulate_paper_ink=false must leave black at 0.0: {plain_black:?}"
        );
        assert!(
            paper_black[0] > 0.025 && paper_black[1] > 0.025 && paper_black[2] > 0.025,
            "simulate_paper_ink=true must lift black above 0.025: {paper_black:?}"
        );
        assert!(
            paper_white[0] < 0.99
                && paper_white[0] > paper_white[1]
                && paper_white[1] > paper_white[2]
                && paper_white[2] > 0.93,
            "simulate_paper_ink=true must soften white slightly warm: {paper_white:?}"
        );

        // Gamut LUT must remain unchanged (computed from pure ICC roundtrip delta)
        assert_eq!(plain.gamut_lut.data, paper.gamut_lut.data);

        // Also works through ICC bytes helper
        let p3_bytes = OutputColorSpace::DisplayP3.encode_icc_bytes().unwrap();
        let p3_paper = build_soft_proof_from_icc_with_options(
            &p3_bytes,
            17,
            SoftProofOptions {
                simulate_paper_ink: true,
            },
        )
        .unwrap();
        let p3_black = p3_paper.proof_lut.sample([0.0, 0.0, 0.0]);
        assert!(p3_black[0] > 0.025);
    }
}
