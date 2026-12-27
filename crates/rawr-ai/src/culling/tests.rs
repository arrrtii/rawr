use super::faces::l2_norm_slice;
use super::*;
use std::path::PathBuf;
use std::time::Instant;

#[test]
fn cluster_faces_handles_large_catalog_quickly() {
    // 400 faces spanning 8 distinct synthetic identities (50 faces each) + verify < 100ms.
    let mut faces = Vec::with_capacity(400);
    for person in 0..8usize {
        let mut base = [0.0f32; 16];
        base[person * 2] = 1.0;
        base[person * 2 + 1] = 0.25;
        let norm = l2_norm_slice(&base);
        for v in &mut base {
            *v /= norm;
        }
        for sample in 0..50usize {
            let mut emb = base;
            let jitter = ((sample as f32) - 25.0) * 0.002;
            emb[(person * 2 + 1) % 16] += jitter;
            let n = l2_norm_slice(&emb);
            for v in &mut emb {
                *v /= n;
            }
            faces.push((
                PathBuf::from(format!("img_{person}_{sample}.raw")),
                DetectedFace {
                    box_uv: [0.2, 0.2, 0.4, 0.4],
                    embedding: emb,
                    neural_embedding: None,
                },
            ));
        }
    }

    let start = Instant::now();
    let clusters = cluster_faces(&faces, 0.85);
    let elapsed = start.elapsed();

    assert_eq!(clusters.len(), 8, "expected 8 distinct person clusters");
    assert!(
        clusters.iter().all(|c| c.len() == 50),
        "expected 50 faces per cluster"
    );
    assert!(
        elapsed.as_millis() < 100,
        "400-face clustering took {} ms (budget < 100 ms)",
        elapsed.as_millis()
    );

    // Also smoke-test the >500 greedy centroid path (1,200 faces -> 12 identities).
    let mut large_faces = Vec::with_capacity(1200);
    for person in 0..12usize {
        let mut base = [0.0f32; 16];
        base[person] = 1.0;
        base[(person + 4) % 16] = 0.15;
        let norm = l2_norm_slice(&base);
        for v in &mut base {
            *v /= norm;
        }
        for sample in 0..100usize {
            large_faces.push((
                PathBuf::from(format!("big_{person}_{sample}.raw")),
                DetectedFace {
                    box_uv: [0.1, 0.1, 0.3, 0.3],
                    embedding: base,
                    neural_embedding: None,
                },
            ));
        }
    }
    let start_big = Instant::now();
    let big_clusters = cluster_faces(&large_faces, 0.85);
    assert_eq!(big_clusters.len(), 12);
    assert!(big_clusters.iter().all(|c| c.len() == 100));
    assert!(
        start_big.elapsed().as_millis() < 100,
        "1200-face clustering took {} ms",
        start_big.elapsed().as_millis()
    );
}
