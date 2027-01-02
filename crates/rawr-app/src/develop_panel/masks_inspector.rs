//! Candidate edge defects are hints. Only an explicit brush stroke alters coverage.
use super::{ActiveCanvasTool, DevelopPanelOutput, DevelopPanelState};
use crate::i18n::tr;
use egui::{Button, Ui};
use rawr_core::{LocalMask, MaskCombineOp, SubMask};
use rawr_gpu::OverlayOptions;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    FineDetail,
    Leak,
    Halo,
    Spill,
}

impl Kind {
    fn suggestion(self) -> &'static str {
        match self {
            Self::FineDetail => {
                tr("Possible missed hair or fur. Try Refine Edge or paint in the strand.")
            }
            Self::Leak => tr("Possible background leak. Paint out the stray selection."),
            Self::Halo => tr("Possible halo. Paint out the rim with low flow or refine the edge."),
            Self::Spill => {
                tr("Possible color contamination. Refine the edge and adjust Decontaminate.")
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Issue {
    kind: Kind,
    uv: [f32; 2],
    score: i32,
}

#[derive(Clone, Debug)]
pub(crate) struct Inspection {
    mask_id: String,
    issues: Vec<Issue>,
    cursor: usize,
    pub(crate) stale: bool,
}
impl Inspection {
    pub(crate) fn issue_count(&self) -> usize {
        self.issues.len()
    }
}

// Compare each edge pixel with confident nearby foreground/background samples.
// Retain at most one candidate of each type per tile, then suppress neighbors
// so a long straight edge cannot displace all other suggestions.
pub(crate) fn inspect(mask_id: String, width: u32, height: u32, pixels: &[u16]) -> Inspection {
    let mut report = Inspection {
        mask_id,
        issues: vec![],
        cursor: 0,
        stale: false,
    };
    let (w, h) = (width as usize, height as usize);
    if w.min(h) < 11 || w.checked_mul(h).and_then(|n| n.checked_mul(4)) != Some(pixels.len()) {
        return report;
    }
    let pixels = pixels.as_chunks::<4>().0;
    let peak = pixels.iter().map(|p| p[3]).max().unwrap_or_default();
    if peak < 256 {
        return report;
    }
    let at = |i: usize| {
        let mut p = pixels[i].map(|v| i32::from(v >> 8));
        p[3] = i32::from(pixels[i][3]) * 255 / i32::from(peak);
        p
    };
    let mut tiles = vec![None; w.div_ceil(48) * h.div_ceil(48) * 4];
    let row = w.div_ceil(48);
    for y in 5..h - 5 {
        for x in 5..w - 5 {
            let i = y * w + x;
            // Exclude the center itself from both color references. An erroneously
            // opaque / transparent pixel would otherwise always match itself.
            let mut fg = i - 2;
            let mut bg = i - 2;
            for step in [2, 5, w * 2, w * 5] {
                for q in [i - step, i + step] {
                    if pixels[q][3] > pixels[fg][3] {
                        fg = q;
                    }
                    if pixels[q][3] < pixels[bg][3] {
                        bg = q;
                    }
                }
            }
            if u32::from(pixels[fg][3]) * 255 < u32::from(peak) * 184
                || u32::from(pixels[bg][3]) * 255 > u32::from(peak) * 65
            {
                continue;
            }
            let Some((kind, score)) = classify(at(i), at(fg), at(bg)) else {
                continue;
            };
            let tile: &mut Option<Issue> =
                &mut tiles[((y / 48) * row + x / 48) * 4 + kind as usize];
            if tile.is_none_or(|issue| issue.score < score) {
                *tile = Some(Issue {
                    kind,
                    score,
                    uv: [(x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32],
                });
            }
        }
    }
    let mut candidates: Vec<_> = tiles.into_iter().flatten().collect();
    candidates.sort_unstable_by_key(|issue| -issue.score);
    let mut counts = [0; 4];
    for issue in candidates {
        if counts[issue.kind as usize] == 6
            || report.issues.iter().any(|other| {
                let dx = (issue.uv[0] - other.uv[0]) * w as f32;
                let dy = (issue.uv[1] - other.uv[1]) * h as f32;
                dx * dx + dy * dy < 36. * 36.
            })
        {
            continue;
        }
        report.issues.push(issue);
        counts[issue.kind as usize] += 1;
    }
    report
}

fn classify(p: [i32; 4], fg: [i32; 4], bg: [i32; 4]) -> Option<(Kind, i32)> {
    let dist =
        |a: [i32; 4], b: [i32; 4]| (a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs();
    let contrast = dist(fg, bg);
    let df = dist(p, fg);
    let db = dist(p, bg);
    if contrast > 100 && p[3] < 64 && df * 2 < db {
        return Some((Kind::FineDetail, db - df));
    }
    if contrast > 100 && p[3] > 191 && db * 2 < df {
        return Some((Kind::Leak, df - db));
    }
    if (22..=233).contains(&p[3]) {
        let luminance = |a: [i32; 4]| (a[0] * 2 + a[1] * 5 + a[2]) / 8;
        let y = luminance(p);
        let rim = (y - luminance(fg).max(luminance(bg))).max(luminance(fg).min(luminance(bg)) - y);
        if rim > 16 {
            return Some((Kind::Halo, rim * 3));
        }
        let chroma = |a: [i32; 4]| [a[0] - a[1], a[2] - a[1], 0, 0];
        let spill = dist(chroma(p), chroma(fg)) - dist(chroma(p), chroma(bg));
        if p[3] > 100 && spill > 40 {
            return Some((Kind::Spill, spill));
        }
    }
    None
}

pub(super) fn show(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    mask: &mut LocalMask,
    idx: usize,
    tool: &mut ActiveCanvasTool,
    overlays: &mut OverlayOptions,
    out: &mut DevelopPanelOutput,
) {
    ui.separator();
    ui.horizontal_wrapped(|ui| {
        ui.strong(tr("AI Mask Inspector"));
        if ui
            .add_enabled(
                mask.enabled && state.ai_busy_label.is_none(),
                Button::new(tr("Check edges")).small(),
            )
            .on_hover_text(tr(
                "Find potential defects in the current preview without regenerating the mask.",
            ))
            .clicked()
        {
            out.inspect_mask = Some(idx);
        }
    });
    backgrounds(ui, idx, overlays, out);
    let Some(report) = state.inspection.as_mut().filter(|r| r.mask_id == mask.id) else {
        return;
    };
    if report.stale {
        ui.small(tr("Previous scan. Check edges again after edits."));
    }
    if report.issues.is_empty() {
        ui.small(tr(
            "No obvious issues in this preview. Check fine edges at full zoom.",
        ));
        return;
    }
    ui.horizontal_wrapped(|ui| {
        let n = report.issue_count();
        if ui.small_button(tr("Previous")).clicked() {
            report.cursor = (report.cursor + n - 1) % n;
            out.focus_issue = Some(report.issues[report.cursor].uv);
        }
        if ui
            .small_button(tr_format!("Zoom {0}/{1}", report.cursor + 1, n))
            .clicked()
        {
            out.focus_issue = Some(report.issues[report.cursor].uv);
        }
        if ui.small_button(tr("Next")).clicked() {
            report.cursor = (report.cursor + 1) % n;
            out.focus_issue = Some(report.issues[report.cursor].uv);
        }
    });
    let issue = report.issues[report.cursor];
    ui.small(issue.kind.suggestion());
    ui.horizontal_wrapped(|ui| {
        if let Some(sub) = mask.sub_masks.iter().position(SubMask::supports_subject_edges)
            && ui.small_button(tr("Refine Edge")).clicked() {
            state.active_submask = sub;
            *tool = ActiveCanvasTool::RefineEdge {mask_idx: idx, radius:state.brush_radius, feather:state.brush_feather, flow:state.brush_flow};
            out.focus_issue = Some(issue.uv);
        }
        for (add,label) in [(true,tr("Paint in")),(false,tr("Paint out"))] {
            if ui.small_button(label).clicked() {
                let op = if add != mask.inverted { MaskCombineOp::Add } else { MaskCombineOp::Subtract };
                if !matches!(mask.sub_masks.last(),Some(SubMask::Brush {op: last, ..}) if *last == op && !mask.is_submask_inverted(mask.sub_masks.len()-1)) {
                    mask.sub_masks.push(SubMask::Brush {dabs:vec![],auto_mask:false,op});
                    out.changed = true;
                    out.committed = true;
                    out.mask_commit = Some(tr("Add repair brush"));
                }
                state.active_submask = mask.sub_masks.len()-1;
                *tool = ActiveCanvasTool::MaskBrush {mask_idx:idx, radius:state.brush_radius, feather:state.brush_feather, flow:state.brush_flow};
                out.focus_issue = Some(issue.uv);
            }
        }
    });
}

fn backgrounds(
    ui: &mut Ui,
    idx: usize,
    overlays: &mut OverlayOptions,
    out: &mut DevelopPanelOutput,
) {
    ui.horizontal_wrapped(|ui| {
        let mut color = overlays.mask_backdrop.unwrap_or([128; 3]);
        for (label, bg) in [
            (tr("Photo"), None),
            (tr("Black"), Some([0; 3])),
            (tr("Gray"), Some([128; 3])),
            (tr("White"), Some([255; 3])),
        ] {
            let active = if bg.is_none() {
                overlays.selected_mask_overlay.is_none()
            } else {
                overlays.selected_mask_overlay == Some(idx) && overlays.mask_backdrop == bg
            };
            if ui.selectable_label(active, label).clicked() {
                overlays.selected_mask_overlay = bg.map(|_| idx);
                overlays.mask_backdrop = bg;
                out.overlays_changed = true;
            }
        }
        if ui
            .color_edit_button_srgb(&mut color)
            .on_hover_text(tr("Custom backdrop"))
            .changed()
        {
            overlays.mask_backdrop = Some(color);
            overlays.selected_mask_overlay = Some(idx);
            out.overlays_changed = true;
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn scan_locates_fully_missed_strands_even_with_partial_mask_opacity() {
        let mut rgba = vec![0; 4 * 96 * 64];
        for (i, p) in rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            *p = if i % 96 < 48 {
                [60000, 60000, 60000, 32000]
            } else {
                [1000, 1000, 1000, 0]
            };
        }
        assert_eq!(inspect("mask".into(), 96, 64, &rgba).issue_count(), 0);
        rgba.as_chunks_mut::<4>().0[32 * 96 + 49] = [59000, 59000, 59000, 0];
        let report = inspect("mask".into(), 96, 64, &rgba);
        assert_eq!(report.issue_count(), 1);
        assert_eq!(report.issues[0].kind, Kind::FineDetail);
        assert_eq!(report.issues[0].uv, [49.5 / 96., 32.5 / 64.]);
        assert_eq!(
            inspect("mask".into(), u32::MAX, u32::MAX, &rgba).issue_count(),
            0
        );
    }

    #[test]
    fn distinguishes_edge_candidates_and_ignores_clean_transitions() {
        let fg = [180, 180, 180, 255];
        let bg = [10, 200, 10, 0];
        for (p, expected) in [
            ([175, 175, 175, 20], Some(Kind::FineDetail)),
            ([12, 185, 12, 215], Some(Kind::Leak)),
            ([242, 242, 242, 160], Some(Kind::Halo)),
            ([48, 186, 48, 161], Some(Kind::Spill)),
            ([180, 180, 180, 255], None),
        ] {
            assert_eq!(classify(p, fg, bg).map(|p| p.0), expected);
        }
    }
}
