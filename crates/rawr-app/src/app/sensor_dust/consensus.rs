//! Cross-frame sensor defect consensus, inter-frame scene diversity clustering,
//! and local static-background / star-field rejection.

use super::detect::{FrameAnalysis, FrameCandidate, SceneThumb};
use super::model::{DefectKind, MAX_DEFECTS_PER_MAP, ScanOptions, SensorDefect};
use super::transforms::aspect_dist;
use std::collections::HashSet;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ScanDiagnosis {
    Ok,
    InsufficientPhotos,
    InsufficientSceneDiversity {
        distinct_scenes: usize,
        total_frames: usize,
    },
}

#[derive(Debug, Clone)]
pub(super) struct ConsensusResult {
    pub defects: Vec<SensorDefect>,
    pub distinct_scene_count: usize,
    pub rejected_static_background: usize,
    pub rejected_non_recurring: usize,
    pub diagnosis: ScanDiagnosis,
}

/// Aggregates per-frame detections across compatible frames from the same camera sensor,
/// rejecting stars, moving objects, single-frame artifacts, and static tripod scene details.
pub(super) fn aggregate_sensor_defects(
    frames: &[FrameAnalysis],
    options: ScanOptions,
) -> ConsensusResult {
    if frames.len() < 2 {
        return ConsensusResult {
            defects: Vec::new(),
            distinct_scene_count: frames.len(),
            rejected_static_background: 0,
            rejected_non_recurring: 0,
            diagnosis: ScanDiagnosis::InsufficientPhotos,
        };
    }

    let (scene_ids, distinct_scene_count) = cluster_scene_diversity(frames);
    if distinct_scene_count < 2 {
        return ConsensusResult {
            defects: Vec::new(),
            distinct_scene_count,
            rejected_static_background: 0,
            rejected_non_recurring: 0,
            diagnosis: ScanDiagnosis::InsufficientSceneDiversity {
                distinct_scenes: distinct_scene_count,
                total_frames: frames.len(),
            },
        };
    }

    let sensor_w = frames[0].sensor_width.max(1);
    let sensor_h = frames[0].sensor_height.max(1);
    let aspect = sensor_w as f32 / sensor_h as f32;

    let mut defects = Vec::new();
    let mut rejected_static_background = 0usize;
    let mut rejected_non_recurring = 0usize;

    if options.detect_dust {
        let dust_out = aggregate_dust_clusters(frames, &scene_ids, aspect, options);
        defects.extend(dust_out.defects);
        rejected_static_background += dust_out.rejected_static;
        rejected_non_recurring += dust_out.rejected_non_recurring;
    }

    if options.detect_hot_pixels {
        for kind in [DefectKind::HotPixel, DefectKind::DeadPixel] {
            let px_out =
                aggregate_impulse_clusters(frames, &scene_ids, kind, sensor_w, sensor_h, options);
            defects.extend(px_out.defects);
            rejected_static_background += px_out.rejected_static;
            rejected_non_recurring += px_out.rejected_non_recurring;
        }
    }

    // Deduplicate across classes if a tiny dust speck also triggered a dead-pixel cluster.
    defects.sort_by(|a, b| {
        b.confidence
            .total_cmp(&a.confidence)
            .then_with(|| b.contrast.total_cmp(&a.contrast))
    });
    let mut deduped: Vec<SensorDefect> = Vec::with_capacity(defects.len().min(MAX_DEFECTS_PER_MAP));
    for defect in defects {
        if deduped.len() >= MAX_DEFECTS_PER_MAP {
            break;
        }
        let overlaps = deduped.iter().any(|existing| {
            let d = aspect_dist(existing.sensor_uv, defect.sensor_uv, aspect);
            d < existing.radius.max(defect.radius) * 0.85
        });
        if !overlaps {
            deduped.push(defect);
        }
    }

    // Assign stable deterministic sequential IDs sorted by confidence.
    for (idx, defect) in deduped.iter_mut().enumerate() {
        defect.id = format!("{}_{}", defect.kind.short_tag(), idx + 1);
        defect.sanitize();
    }

    ConsensusResult {
        defects: deduped,
        distinct_scene_count,
        rejected_static_background,
        rejected_non_recurring,
        diagnosis: ScanDiagnosis::Ok,
    }
}

struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            self.parent[rb] = ra;
        }
    }

    fn labels_and_count(&mut self) -> (Vec<usize>, usize) {
        let n = self.parent.len();
        let mut root_to_id: Vec<Option<usize>> = vec![None; n];
        let mut next_id = 0usize;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let r = self.find(i);
            let id = match root_to_id[r] {
                Some(id) => id,
                None => {
                    let id = next_id;
                    next_id += 1;
                    root_to_id[r] = Some(id);
                    id
                }
            };
            out.push(id);
        }
        (out, next_id)
    }
}

/// Clusters frames into distinct visual scenes so locked-off tripod bursts or star stacks
/// count as a single scene rather than independent confirmations of sensor defects.
fn cluster_scene_diversity(frames: &[FrameAnalysis]) -> (Vec<usize>, usize) {
    let n = frames.len();
    let mut uf = UnionFind::new(n);
    let aspect = (frames[0].sensor_width.max(1) as f32) / (frames[0].sensor_height.max(1) as f32);

    for i in 0..n {
        for j in (i + 1)..n {
            if are_same_scene(&frames[i], &frames[j], aspect) {
                uf.union(i, j);
            }
        }
    }
    uf.labels_and_count()
}

fn are_same_scene(a: &FrameAnalysis, b: &FrameAnalysis, aspect: f32) -> bool {
    let (mad, corr) = thumb_similarity(&a.thumb, &b.thumb);
    if mad < 0.012 {
        return true;
    }
    let min_std = a.thumb.std_dev.min(b.thumb.std_dev);
    if mad < 0.055 && corr > 0.90 && min_std > 0.025 {
        return true;
    }
    // Locked-off night-sky tripod stack guard: pinpoint stars get diluted in the 32x24
    // thumbnail, so also check whether two dark frames share a matching star constellation.
    if a.thumb.mean < 0.16 && b.thumb.mean < 0.16 && mad < 0.045 {
        let hot_a: Vec<[f32; 2]> = a
            .candidates
            .iter()
            .filter(|c| c.kind == DefectKind::HotPixel)
            .map(|c| c.sensor_uv)
            .collect();
        let hot_b: Vec<[f32; 2]> = b
            .candidates
            .iter()
            .filter(|c| c.kind == DefectKind::HotPixel)
            .map(|c| c.sensor_uv)
            .collect();
        let min_cnt = hot_a.len().min(hot_b.len());
        if min_cnt >= 4 {
            let tol = (4.0 / a.sensor_width.max(a.sensor_height).max(1) as f32).max(0.005);
            let aligned = hot_a
                .iter()
                .filter(|&&pa| hot_b.iter().any(|&pb| aspect_dist(pa, pb, aspect) <= tol))
                .count();
            if aligned >= 4 && (aligned as f32 / min_cnt as f32) >= 0.50 {
                return true;
            }
        }
    }
    false
}

fn thumb_similarity(a: &SceneThumb, b: &SceneThumb) -> (f32, f32) {
    let n = a.luma.len().max(1);
    let mut abs_diff = 0.0f64;
    let mut cov = 0.0f64;
    for k in 0..n {
        let av = f64::from(a.luma[k]);
        let bv = f64::from(b.luma[k]);
        abs_diff += (av - bv).abs();
        cov += (av - f64::from(a.mean)) * (bv - f64::from(b.mean));
    }
    let inv = 1.0 / n as f64;
    let mad = (abs_diff * inv) as f32;
    let denom = f64::from(a.std_dev) * f64::from(b.std_dev);
    let corr = if denom > 1e-6 {
        ((cov * inv) / denom).clamp(-1.0, 1.0) as f32
    } else {
        0.0
    };
    (mad, corr)
}

struct ClassAggregate {
    defects: Vec<SensorDefect>,
    rejected_static: usize,
    rejected_non_recurring: usize,
}

struct ClusterMember {
    frame_idx: usize,
    cand: FrameCandidate,
}

struct SpatialCluster {
    members: Vec<ClusterMember>,
    uv: [f32; 2],
    radius: f32,
}

fn build_spatial_clusters(
    frames: &[FrameAnalysis],
    kind: DefectKind,
    aspect: f32,
    base_tol: f32,
    radius_mult: f32,
) -> Vec<SpatialCluster> {
    let mut clusters: Vec<SpatialCluster> = Vec::new();
    for (frame_idx, frame) in frames.iter().enumerate() {
        for &cand in &frame.candidates {
            if cand.kind != kind {
                continue;
            }
            let mut best_cluster: Option<(usize, f32)> = None;
            for (ci, cluster) in clusters.iter().enumerate() {
                // One frame contributes at most one member to a single defect cluster.
                if cluster.members.iter().any(|m| m.frame_idx == frame_idx) {
                    continue;
                }
                let tol = base_tol.max(cluster.radius.max(cand.radius) * radius_mult);
                let dist = aspect_dist(cluster.uv, cand.sensor_uv, aspect);
                if dist <= tol && best_cluster.is_none_or(|(_, best_d)| dist < best_d) {
                    best_cluster = Some((ci, dist));
                }
            }
            if let Some((ci, _)) = best_cluster {
                let cluster = &mut clusters[ci];
                cluster.members.push(ClusterMember { frame_idx, cand });
                recompute_cluster_center(cluster);
            } else {
                clusters.push(SpatialCluster {
                    members: vec![ClusterMember { frame_idx, cand }],
                    uv: cand.sensor_uv,
                    radius: cand.radius,
                });
            }
        }
    }
    clusters
}

fn recompute_cluster_center(cluster: &mut SpatialCluster) {
    let mut w_sum = 0.0f32;
    let mut u_sum = 0.0f32;
    let mut v_sum = 0.0f32;
    let mut radii: Vec<f32> = Vec::with_capacity(cluster.members.len());
    for m in &cluster.members {
        let wt = (m.cand.contrast * m.cand.snr.min(10.0)).max(0.01);
        u_sum += m.cand.sensor_uv[0] * wt;
        v_sum += m.cand.sensor_uv[1] * wt;
        w_sum += wt;
        radii.push(m.cand.radius);
    }
    if w_sum > 0.0 {
        cluster.uv = [u_sum / w_sum, v_sum / w_sum];
    }
    radii.sort_by(f32::total_cmp);
    cluster.radius = radii[radii.len() / 2];
}

fn aggregate_dust_clusters(
    frames: &[FrameAnalysis],
    scene_ids: &[usize],
    aspect: f32,
    options: ScanOptions,
) -> ClassAggregate {
    let clusters = build_spatial_clusters(frames, DefectKind::Dust, aspect, 0.009, 0.85);
    let s = options.sensitivity.clamp(0.0, 1.0);
    let min_ratio = 0.60 - 0.15 * s;
    let probe_abs = (0.022 - 0.010 * s) * 0.65;
    let probe_rel = (0.065 - 0.035 * s) * 0.65;
    let probe_snr = (3.2 - 1.0 * s) * 0.72;
    let max_ring_std = (0.065 + 0.025 * s) * 1.25;

    let mut defects = Vec::new();
    let mut rejected_static = 0usize;
    let mut rejected_non_recurring = 0usize;

    for cluster in clusters {
        // Direct cross-frame probe across every frame's analysis grid so smooth frames
        // with weaker contrast still corroborate dust and busy foliage doesn't penalize it.
        let mut eligible_frames = 0usize;
        let mut corroborated_frames: Vec<usize> = Vec::new();
        let mut contrast_sum = 0.0f32;
        let mut snr_sum = 0.0f32;

        for (fi, frame) in frames.iter().enumerate() {
            let member_hit = cluster.members.iter().find(|m| m.frame_idx == fi);
            let probe = probe_dust_on_frame(frame, cluster.uv, cluster.radius, max_ring_std);
            if probe.eligible || member_hit.is_some() {
                eligible_frames += 1;
            }
            if let Some(m) = member_hit {
                corroborated_frames.push(fi);
                contrast_sum += m.cand.contrast;
                snr_sum += m.cand.snr;
            } else if probe.eligible
                && probe.drop >= probe_abs
                && probe.rel_drop >= probe_rel
                && probe.snr >= probe_snr
                && probe.enclosed >= 6
            {
                corroborated_frames.push(fi);
                contrast_sum += probe.rel_drop;
                snr_sum += probe.snr;
            }
        }

        let distinct_global: HashSet<usize> = corroborated_frames
            .iter()
            .map(|&fi| scene_ids[fi])
            .collect();
        let seen = corroborated_frames.len();
        let ratio = seen as f32 / eligible_frames.max(1) as f32;
        if seen < 2 || distinct_global.len() < 2 || ratio < min_ratio {
            rejected_non_recurring += 1;
            continue;
        }

        // Local annular static-background guard: rejects an unmoved background detail
        // (e.g. nail on a wall or fixed star constellation) even when foreground moved.
        let independent_scenes = count_independent_local_scenes(
            frames,
            scene_ids,
            &corroborated_frames,
            cluster.uv,
            cluster.radius,
            aspect,
        );
        if independent_scenes < 2 {
            rejected_static += 1;
            continue;
        }

        let jitter = position_jitter(&cluster.members, cluster.uv, aspect);
        if jitter > 0.012 {
            rejected_non_recurring += 1;
            continue;
        }

        let mean_contrast = contrast_sum / seen as f32;
        let mean_snr = snr_sum / seen as f32;
        let mean_sym = cluster.members.iter().map(|m| m.cand.symmetry).sum::<f32>()
            / cluster.members.len().max(1) as f32;
        let stability = (1.0 - jitter / 0.012).clamp(0.0, 1.0);
        let scene_factor = (independent_scenes as f32 / 3.0).clamp(0.5, 1.0);
        let snr_factor = (mean_snr / 7.0).clamp(0.3, 1.0);
        let confidence = (0.40 * ratio
            + 0.25 * scene_factor
            + 0.15 * stability
            + 0.12 * snr_factor
            + 0.08 * mean_sym)
            .clamp(0.15, 0.99);

        defects.push(SensorDefect {
            id: String::new(),
            kind: DefectKind::Dust,
            sensor_uv: cluster.uv,
            radius: cluster.radius.clamp(0.005, 0.065),
            feather: 0.55,
            opacity: 1.0,
            confidence,
            contrast: mean_contrast,
            seen_frames: seen,
            eligible_frames,
            distinct_scenes: independent_scenes,
            enabled: true,
        });
    }

    ClassAggregate {
        defects,
        rejected_static,
        rejected_non_recurring,
    }
}

fn aggregate_impulse_clusters(
    frames: &[FrameAnalysis],
    scene_ids: &[usize],
    kind: DefectKind,
    sensor_w: u32,
    sensor_h: u32,
    options: ScanOptions,
) -> ClassAggregate {
    let aspect = sensor_w as f32 / sensor_h as f32;
    let tight_tol = (3.0 / sensor_w.max(sensor_h) as f32).max(0.0035);
    let clusters = build_spatial_clusters(frames, kind, aspect, tight_tol, 0.0);
    let s = options.sensitivity.clamp(0.0, 1.0);
    let min_ratio = 0.62 - 0.15 * s;

    let mut defects = Vec::new();
    let mut rejected_static = 0usize;
    let mut rejected_non_recurring = 0usize;

    for cluster in clusters {
        let seen_indices: Vec<usize> = cluster.members.iter().map(|m| m.frame_idx).collect();
        let distinct_global: HashSet<usize> =
            seen_indices.iter().map(|&fi| scene_ids[fi]).collect();
        if seen_indices.len() < 2 || distinct_global.len() < 2 {
            rejected_non_recurring += 1;
            continue;
        }

        // Count frames whose exposure at (u, v) would allow observing this hot/dead pixel.
        let mut eligible_frames = 0usize;
        for (fi, frame) in frames.iter().enumerate() {
            if seen_indices.contains(&fi) {
                eligible_frames += 1;
                continue;
            }
            let local_bg = sample_frame_u8(frame, cluster.uv[0], cluster.uv[1]);
            let eligible = match kind {
                DefectKind::HotPixel => local_bg < 0.85,
                DefectKind::DeadPixel => local_bg > 0.15,
                DefectKind::Dust => true,
            };
            if eligible {
                eligible_frames += 1;
            }
        }

        let seen = seen_indices.len();
        let ratio = seen as f32 / eligible_frames.max(1) as f32;
        if ratio < min_ratio {
            rejected_non_recurring += 1;
            continue;
        }

        let independent_scenes = count_independent_local_scenes(
            frames,
            scene_ids,
            &seen_indices,
            cluster.uv,
            cluster.radius,
            aspect,
        );
        if independent_scenes < 2 {
            rejected_static += 1;
            continue;
        }

        let jitter = position_jitter(&cluster.members, cluster.uv, aspect);
        if jitter > tight_tol {
            rejected_non_recurring += 1;
            continue;
        }

        let mean_contrast =
            cluster.members.iter().map(|m| m.cand.contrast).sum::<f32>() / seen as f32;
        let mean_snr = cluster.members.iter().map(|m| m.cand.snr).sum::<f32>() / seen as f32;
        let stability = (1.0 - jitter / tight_tol.max(1e-4)).clamp(0.0, 1.0);
        let scene_factor = (independent_scenes as f32 / 3.0).clamp(0.55, 1.0);
        let snr_factor = (mean_snr / 10.0).clamp(0.4, 1.0);
        let confidence =
            (0.42 * ratio + 0.25 * scene_factor + 0.20 * stability + 0.13 * snr_factor)
                .clamp(0.20, 0.99);

        defects.push(SensorDefect {
            id: String::new(),
            kind,
            sensor_uv: cluster.uv,
            radius: cluster.radius.clamp(0.0045, 0.014),
            feather: 0.28,
            opacity: 1.0,
            confidence,
            contrast: mean_contrast,
            seen_frames: seen,
            eligible_frames,
            distinct_scenes: independent_scenes,
            enabled: true,
        });
    }

    ClassAggregate {
        defects,
        rejected_static,
        rejected_non_recurring,
    }
}

struct DustProbe {
    eligible: bool,
    drop: f32,
    rel_drop: f32,
    snr: f32,
    enclosed: usize,
}

fn probe_dust_on_frame(
    frame: &FrameAnalysis,
    uv: [f32; 2],
    radius: f32,
    max_ring_std: f32,
) -> DustProbe {
    let aspect = (frame.grid_w.max(1) as f32) / (frame.grid_h.max(1) as f32);
    let inner_r = radius * 0.35;
    let ring_r = (radius * 1.45).max(0.008);

    let mut core_sum = sample_frame_u8(frame, uv[0], uv[1]);
    for k in 0..4 {
        let a = (k as f32) * std::f32::consts::FRAC_PI_2;
        core_sum += sample_frame_u8(
            frame,
            uv[0] + a.cos() * inner_r / aspect,
            uv[1] + a.sin() * inner_r,
        );
    }
    let core_mean = core_sum / 5.0;

    let mut ring = [0.0f32; 8];
    for (k, slot) in ring.iter_mut().enumerate() {
        let a = (k as f32) * (std::f32::consts::TAU / 8.0);
        *slot = sample_frame_u8(
            frame,
            uv[0] + a.cos() * ring_r / aspect,
            uv[1] + a.sin() * ring_r,
        );
    }
    let ring_mean = ring.iter().sum::<f32>() / 8.0;
    let ring_var = ring.iter().map(|&v| (v - ring_mean).powi(2)).sum::<f32>() / 8.0;
    let ring_std = ring_var.sqrt();

    let eligible = (0.10..=0.985).contains(&ring_mean) && ring_std <= max_ring_std;
    let drop = ring_mean - core_mean;
    let rel_drop = drop / ring_mean.max(0.10);
    let snr = drop / ring_std.max(0.006);
    let enclosed_thresh = core_mean + drop * 0.30;
    let enclosed = ring.iter().filter(|&&v| v >= enclosed_thresh).count();

    DustProbe {
        eligible,
        drop,
        rel_drop,
        snr,
        enclosed,
    }
}

struct AnnularPatch {
    samples: [f32; 16],
    mean: f32,
    std_dev: f32,
}

fn sample_annular_patch(
    frame: &FrameAnalysis,
    uv: [f32; 2],
    radius: f32,
    aspect: f32,
) -> AnnularPatch {
    let r1 = (radius * 1.8).max(0.016);
    let r2 = (radius * 2.9).max(0.030);
    let mut samples = [0.0f32; 16];
    let mut sum = 0.0f32;
    for k in 0..8 {
        let a = (k as f32) * (std::f32::consts::TAU / 8.0);
        let c = a.cos() / aspect;
        let s = a.sin();
        let v1 = sample_frame_u8(frame, uv[0] + c * r1, uv[1] + s * r1);
        let v2 = sample_frame_u8(frame, uv[0] + c * r2, uv[1] + s * r2);
        samples[k] = v1;
        samples[k + 8] = v2;
        sum += v1 + v2;
    }
    let mean = sum / 16.0;
    let var = samples.iter().map(|&v| (v - mean).powi(2)).sum::<f32>() / 16.0;
    AnnularPatch {
        samples,
        mean,
        std_dev: var.sqrt(),
    }
}

fn count_independent_local_scenes(
    frames: &[FrameAnalysis],
    scene_ids: &[usize],
    corroborated: &[usize],
    uv: [f32; 2],
    radius: f32,
    aspect: f32,
) -> usize {
    let m = corroborated.len();
    if m < 2 {
        return m;
    }
    let patches: Vec<AnnularPatch> = corroborated
        .iter()
        .map(|&fi| sample_annular_patch(&frames[fi], uv, radius, aspect))
        .collect();
    let mut uf = UnionFind::new(m);
    for i in 0..m {
        for j in (i + 1)..m {
            if scene_ids[corroborated[i]] == scene_ids[corroborated[j]] {
                uf.union(i, j);
                continue;
            }
            let a = &patches[i];
            let b = &patches[j];
            // A moving object outside a stationary textured area can dominate
            // the average difference. Require local change around the spot.
            if a.std_dev.max(b.std_dev) > 0.015
                && a.samples
                    .iter()
                    .zip(b.samples)
                    .filter(|(x, y)| (**x - *y).abs() <= 2.0 / 255.0)
                    .count()
                    >= 12
            {
                uf.union(i, j);
                continue;
            }
            if a.std_dev > 0.025 && b.std_dev > 0.025 {
                let mut abs_diff = 0.0f32;
                let mut cov = 0.0f32;
                for k in 0..16 {
                    abs_diff += (a.samples[k] - b.samples[k]).abs();
                    cov += (a.samples[k] - a.mean) * (b.samples[k] - b.mean);
                }
                let mad = abs_diff / 16.0;
                let corr = (cov / 16.0) / (a.std_dev * b.std_dev).max(1e-6);
                if mad < 0.028 && corr > 0.90 {
                    uf.union(i, j);
                }
            }
        }
    }
    uf.labels_and_count().1
}

fn position_jitter(members: &[ClusterMember], center: [f32; 2], aspect: f32) -> f32 {
    if members.len() < 2 {
        return 0.0;
    }
    let sum_sq: f32 = members
        .iter()
        .map(|m| aspect_dist(m.cand.sensor_uv, center, aspect).powi(2))
        .sum();
    (sum_sq / members.len() as f32).sqrt()
}

fn sample_frame_u8(frame: &FrameAnalysis, u: f32, v: f32) -> f32 {
    let w = frame.grid_w as usize;
    let h = frame.grid_h as usize;
    if w == 0 || h == 0 || frame.luma_u8.len() < w * h {
        return 0.0;
    }
    let fx = (u.clamp(0.0, 1.0) * (w as f32) - 0.5).clamp(0.0, (w - 1) as f32);
    let fy = (v.clamp(0.0, 1.0) * (h as f32) - 0.5).clamp(0.0, (h - 1) as f32);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let wx = fx - x0 as f32;
    let wy = fy - y0 as f32;
    let inv = 1.0 / 255.0;
    let c00 = f32::from(frame.luma_u8[y0 * w + x0]) * inv;
    let c10 = f32::from(frame.luma_u8[y0 * w + x1]) * inv;
    let c01 = f32::from(frame.luma_u8[y1 * w + x0]) * inv;
    let c11 = f32::from(frame.luma_u8[y1 * w + x1]) * inv;
    let top = c00 + (c10 - c00) * wx;
    let bot = c01 + (c11 - c01) * wx;
    top + (bot - top) * wy
}
