use super::{RawrApp, types::ActiveWorkerGuard};
use crate::i18n::tr;
use egui::{Color32, Context, Id, Pos2, Rect, Stroke, TextureHandle, vec2};
use rawr_core::PickFlag;
use std::{
    collections::{HashMap, HashSet},
    path::PathBuf,
    sync::mpsc,
};

struct Shot {
    path: PathBuf,
    time: Option<i64>,
    stack: Option<i64>,
    picked: bool,
    hash: Option<u64>,
    score: Option<f32>,
    blink: bool,
}

fn similar(a: &Shot, b: &Shot) -> bool {
    if a.stack.is_some() && a.stack == b.stack {
        return true;
    }
    if a.path.parent() != b.path.parent() {
        return false;
    }
    let close = a.time.zip(b.time).map(|(x, y)| x.abs_diff(y) <= 3);
    let visual = a.hash.zip(b.hash).map(|(x, y)| (x ^ y).count_ones());
    match close {
        Some(true) => visual.is_none_or(|d| d <= 22),
        Some(false) => false,
        None => visual.is_some_and(|d| d <= 9),
    }
}

fn group(mut shots: Vec<Shot>, manual: bool) -> Vec<Vec<Shot>> {
    shots.sort_by(|a, b| (a.stack, a.time, &a.path).cmp(&(b.stack, b.time, &b.path)));
    let mut groups: Vec<Vec<Shot>> = Vec::new();
    for shot in shots {
        if let Some(last) = groups.last_mut()
            && (manual || last.last().is_some_and(|p| similar(p, &shot)))
        {
            last.push(shot);
        } else {
            groups.push(vec![shot]);
        }
    }
    groups.retain(|group| group.len() > 1);
    groups
}

#[derive(Default)]
pub(super) struct Bursts {
    pub open: bool,
    session: u64,
    cancel: Option<std::sync::Arc<()>>,
    pending: Option<mpsc::Receiver<Vec<Vec<Shot>>>>,
    groups: Vec<Vec<Shot>>,
    round: usize,
    candidate: usize,
    chosen: HashMap<usize, usize>,
    restored: HashSet<PathBuf>,
    review: bool,
    detail: bool,
    sharp: bool,
    point: Pos2,
    previews: HashMap<PathBuf, Option<TextureHandle>>,
    loading: Option<mpsc::Receiver<(PathBuf, egui::ColorImage)>>,
}

impl Bursts {
    #[cfg(test)]
    pub(super) fn ready(&self) -> bool {
        !self.groups.is_empty() && self.loading.is_none() && !self.previews.is_empty()
    }
    fn alternatives(&self) -> Vec<&Shot> {
        self.groups
            .iter()
            .enumerate()
            .flat_map(|(i, g)| {
                let chosen = self.chosen.get(&i);
                g.iter().enumerate().filter_map(move |(j, frame)| {
                    (chosen.is_some_and(|&n| n != j) && !frame.picked).then_some(frame)
                })
            })
            .collect()
    }
    fn step(&mut self, step: isize) {
        let next = self.round.saturating_add_signed(step);
        if next >= self.groups.len() {
            self.review = true;
            return;
        }
        self.round = next;
        self.candidate = *self.chosen.get(&next).unwrap_or(&0);
    }
}

impl RawrApp {
    pub(super) fn start_bursts(&mut self, ctx: &Context) {
        if self.any_modal_open() {
            return;
        }
        let manual = self.selected_paths.len() > 1;
        let mut filter = self.filter.clone();
        filter.collapse_stacks = false;
        let entries = match self.catalog.query_scope(&self.scope, &filter) {
            Ok(entries) => entries,
            Err(e) => {
                self.error = Some(e.to_string());
                return;
            }
        };
        let shots: Vec<_> = entries
            .into_iter()
            .filter(|e| !e.is_video && (!manual || self.selected_paths.contains(&e.path)))
            .map(|e| Shot {
                path: e.path,
                time: e.capture_timestamp_unix,
                stack: e.stack_id,
                picked: e.flag == PickFlag::Picked,
                hash: None,
                score: None,
                blink: false,
            })
            .collect();
        let cache = self.catalog.thumbnail_cache().clone();
        let (tx, rx) = mpsc::channel();
        self.bursts = Bursts {
            open: true,
            session: self.scope_session_id,
            detail: true,
            sharp: true,
            point: egui::pos2(0.5, 0.5),
            pending: Some(rx),
            ..Default::default()
        };
        let ctx = ctx.clone();
        let guard = ActiveWorkerGuard::acquire(&self.active_photo_workers);
        let cancel = std::sync::Arc::new(());
        self.bursts.cancel = Some(cancel.clone());
        let _ = std::thread::Builder::new()
            .name("rawr-burst-group".into())
            .spawn(move || {
                let _guard = guard;
                let mut list = shots;
                for shot in &mut list {
                    if std::sync::Arc::strong_count(&cancel) == 1 {
                        return;
                    }
                    if let Some(t) = cache.get_or_generate(&shot.path, 384) {
                        let pixels: Vec<_> = t
                            .rgba
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .flat_map(|p| [p[0], p[1], p[2]])
                            .collect();
                        let q = rawr_ai::evaluate_photo_quality(&pixels, t.width, t.height);
                        shot.hash = Some(rawr_ai::compute_dhash64(&pixels, t.width, t.height));
                        shot.score = Some(q.focus_score);
                        shot.blink = q.possible_blink;
                    }
                }
                let _ = tx.send(group(list, manual));
                ctx.request_repaint();
            });
    }

    fn burst_previews(&mut self, ctx: &Context) {
        let b = &mut self.bursts;
        if let Some(rx) = &b.loading {
            loop {
                match rx.try_recv() {
                    Ok((path, image)) => {
                        if let Some(slot) = b.previews.get_mut(&path) {
                            *slot = Some(ctx.load_texture("burst", image, Default::default()));
                        }
                    }
                    Err(mpsc::TryRecvError::Disconnected) => {
                        b.loading = None;
                        break;
                    }
                    Err(mpsc::TryRecvError::Empty) => {
                        ctx.request_repaint_after(std::time::Duration::from_millis(100));
                        return;
                    }
                }
            }
        }
        let Some(shots) = b.groups.get(b.round) else {
            return;
        };
        if b.review {
            return;
        }
        let paths: Vec<_> = shots
            .iter()
            .skip(b.candidate / 3 * 3)
            .take(3)
            .map(|s| s.path.clone())
            .collect();
        b.previews.retain(|p, _| paths.contains(p));
        let missing: Vec<_> = paths
            .into_iter()
            .filter(|p| !b.previews.contains_key(p))
            .collect();
        if missing.is_empty() {
            return;
        }
        for p in &missing {
            b.previews.insert(p.clone(), None);
        }
        let (tx, rx) = mpsc::channel();
        b.loading = Some(rx);
        let guard = ActiveWorkerGuard::acquire(&self.active_photo_workers);
        let cache = self.catalog.thumbnail_cache().clone();
        let ctx = ctx.clone();
        let cancel = b.cancel.clone();
        let _ = std::thread::Builder::new()
            .name("rawr-burst-preview".into())
            .spawn(move || {
                let _guard = guard;
                for p in missing {
                    if cancel
                        .as_ref()
                        .is_some_and(|c| std::sync::Arc::strong_count(c) == 1)
                    {
                        break;
                    }
                    if let Some(t) = cache.get_or_generate(&p, 1536) {
                        let image = egui::ColorImage::from_rgba_unmultiplied(
                            [t.width as usize, t.height as usize],
                            &t.rgba,
                        );
                        if tx.send((p, image)).is_err() {
                            break;
                        }
                        ctx.request_repaint();
                    }
                }
                ctx.request_repaint();
            });
    }

    pub(super) fn show_bursts(&mut self, ctx: &Context) {
        if !self.bursts.open || self.bursts.session != self.scope_session_id {
            self.bursts = Default::default();
            return;
        }
        self.burst_previews(ctx);
        let b = &mut self.bursts;
        if let Some(rx) = &b.pending {
            match rx.try_recv() {
                Ok(groups) => {
                    b.groups = groups;
                    b.pending = None;
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    b.pending = None;
                    self.error = Some(tr("Focus analysis failed").to_owned());
                }
                Err(mpsc::TryRecvError::Empty) => {}
            }
        }
        let mut promote = None;
        let mut apply = false;
        let modal = egui::Modal::new(Id::unique("bursts")).show(ctx, |ui| {
            let size = ctx.content_rect().size() - vec2(60., 80.);
            ui.set_width(size.x.clamp(320., 1280.));
            ui.horizontal_wrapped(|ui| {
                ui.heading(tr("Burst review"));
                if !b.groups.is_empty() {
                    ui.label(format!("{} / {}", b.round + 1, b.groups.len()));
                    ui.checkbox(&mut b.detail, tr("Detail"));
                    ui.checkbox(&mut b.sharp, tr("Sharpness"));
                    if ui
                        .button(if b.review {
                            tr("Back to bursts")
                        } else {
                            tr("Review rejects")
                        })
                        .clicked()
                    {
                        b.review = !b.review;
                    }
                }
                if ui.button(tr("Close")).clicked() {
                    b.open = false;
                }
            });
            ui.separator();
            if b.pending.is_some() {
                ui.spinner();
                ui.label(tr("Checking capture times, similarity and focus…"));
                return;
            }
            if b.groups.is_empty() {
                ui.label(tr(
                    "No bursts found. Select two or more photos to compare them manually.",
                ));
                return;
            }
            if b.review {
                let alternatives: Vec<_> =
                    b.alternatives().iter().map(|s| s.path.clone()).collect();
                let count = alternatives
                    .iter()
                    .filter(|p| !b.restored.contains(*p))
                    .count();
                ui.label(tr_format!(
                    "{0} proposed rejects. Existing picks are protected. No files will be deleted.",
                    count
                ));
                let cols = (ui.available_width() / 170.).floor().max(1.) as usize;
                egui::ScrollArea::vertical()
                    .max_height((size.y - 135.).max(90.))
                    .show_rows(ui, 166., alternatives.len().div_ceil(cols), |ui, range| {
                        for row in range {
                            ui.horizontal(|ui| {
                                for path in alternatives.iter().skip(row * cols).take(cols) {
                                    ui.vertical(|ui| {
                                        ui.set_width(158.);
                                        let tex = self.thumbs.get_or_request(
                                            path,
                                            self.catalog.thumbnail_cache(),
                                            ctx,
                                        );
                                        if let Some(t) = tex {
                                            ui.add(
                                                egui::Image::new(t)
                                                    .fit_to_exact_size(vec2(154., 108.))
                                                    .maintain_aspect_ratio(true),
                                            );
                                        } else {
                                            ui.allocate_space(vec2(154., 108.));
                                        }
                                        ui.add(
                                            egui::Label::new(
                                                path.file_name()
                                                    .unwrap_or_default()
                                                    .to_string_lossy(),
                                            )
                                            .truncate(),
                                        );
                                        let kept = b.restored.contains(path);
                                        if ui
                                            .selectable_label(
                                                kept,
                                                if kept { tr("Restored") } else { tr("Restore") },
                                            )
                                            .clicked()
                                            && !b.restored.remove(path)
                                        {
                                            b.restored.insert(path.clone());
                                        }
                                    });
                                }
                            });
                        }
                    });
                apply = ui
                    .add_enabled(count > 0, egui::Button::new(tr("Apply reject flags")))
                    .clicked();
                return;
            }
            let len = b.groups[b.round].len();
            if ctx.input(|i| i.key_pressed(egui::Key::ArrowRight)) {
                b.candidate = (b.candidate + 1) % len;
            }
            if ctx.input(|i| i.key_pressed(egui::Key::ArrowLeft)) {
                b.candidate = b.candidate.checked_sub(1).unwrap_or(len - 1);
            }
            let start = b.candidate / 3 * 3;
            let cols = (len - start).min(3);
            let mut point = b.point;
            let mut candidate = b.candidate;
            let height = (size.y - 202.).clamp(145., 700.);
            ui.columns(cols, |columns| {
                for (offset, ui) in columns.iter_mut().enumerate() {
                    let index = start + offset;
                    let shot = &b.groups[b.round][index];
                    let label = format!(
                        "{}   {}",
                        index + 1,
                        shot.path.file_name().unwrap_or_default().to_string_lossy()
                    );
                    if ui.selectable_label(index == b.candidate, label).clicked() {
                        candidate = index;
                    }
                    let tex = b
                        .previews
                        .get(&shot.path)
                        .and_then(Option::as_ref)
                        .or_else(|| {
                            self.thumbs.get_or_request(
                                &shot.path,
                                self.catalog.thumbnail_cache(),
                                ctx,
                            )
                        });
                    let (box_rect, r) = ui.allocate_exact_size(
                        vec2(
                            ui.available_width(),
                            height * if b.detail { 0.6 } else { 1. },
                        ),
                        egui::Sense::click_and_drag(),
                    );
                    if let Some(tex) = tex {
                        let sz = tex.resolution_vec2();
                        let rect = Rect::from_center_size(
                            box_rect.center(),
                            sz * (box_rect.size() / sz).min_elem(),
                        );
                        ui.painter().image(
                            tex.id(),
                            rect,
                            Rect::from_min_max(Pos2::ZERO, egui::pos2(1., 1.)),
                            Color32::WHITE,
                        );
                        if (r.clicked() || r.dragged())
                            && let Some(p) = r.interact_pointer_pos()
                        {
                            candidate = index;
                            point = ((rect.clamp(p) - rect.min) / rect.size()).to_pos2();
                        }
                        if b.detail {
                            let (detail, _) = ui.allocate_exact_size(
                                vec2(ui.available_width(), height * 0.4),
                                egui::Sense::hover(),
                            );
                            let extent =
                                detail.size() / sz * (1. / (detail.size() / sz).max_elem()).min(1.);
                            let uv = Rect::from_center_size(
                                b.point
                                    .to_vec2()
                                    .clamp(extent * 0.5, egui::Vec2::splat(1.) - extent * 0.5)
                                    .to_pos2(),
                                extent,
                            );
                            ui.painter().rect_stroke(
                                Rect::from_min_size(
                                    rect.min + rect.size() * uv.min.to_vec2(),
                                    rect.size() * extent,
                                ),
                                0,
                                Stroke::new(1.5, Color32::WHITE),
                                egui::StrokeKind::Inside,
                            );
                            ui.painter().image(tex.id(), detail, uv, Color32::WHITE);
                        }
                    } else {
                        ui.spinner();
                    }
                    if b.sharp
                        && let Some(score) = shot.score
                    {
                        ui.add(egui::ProgressBar::new(score / 100.).text(format!(
                            "{} {:.0}  {}",
                            tr("Sharpness"),
                            score,
                            if shot.blink { tr("Possible blink") } else { "" }
                        )));
                    }
                    if ui
                        .button(if shot.picked {
                            tr("Picked")
                        } else {
                            tr("Pick")
                        })
                        .clicked()
                    {
                        promote = Some(index);
                    }
                }
            });
            b.point = point;
            b.candidate = candidate;
            ui.separator();
            ui.horizontal_wrapped(|ui| {
                if ui.button(tr("Previous")).clicked() {
                    b.step(-1);
                }
                if ui.button(tr("Pick & advance  P")).clicked()
                    || ctx.input(|i| i.key_pressed(egui::Key::P))
                {
                    promote = Some(b.candidate);
                }
                if ui.button(tr("Skip")).clicked() {
                    b.step(1);
                }
                ui.label(tr_format!(
                    "{0} of {1} reviewed",
                    b.chosen.len(),
                    b.groups.len()
                ));
                ui.label(tr(
                    "Use arrow keys to change frames. Drag on any photo to compare detail.",
                ));
            });
            egui::ScrollArea::horizontal().show(ui, |ui| {
                ui.horizontal(|ui| {
                    for i in 0..b.groups.len() {
                        let label = format!(
                            "{}  ×{} {}",
                            i + 1,
                            b.groups[i].len(),
                            if b.chosen.contains_key(&i) {
                                tr("Picked")
                            } else {
                                ""
                            }
                        );
                        if ui.selectable_label(b.round == i, label).clicked() {
                            b.round = i;
                            b.step(0);
                        }
                    }
                });
            });
        });
        if modal.should_close() {
            b.open = false;
        }
        if let Some(index) = promote {
            let round = b.round;
            let path = b.groups[round][index].path.clone();
            if self
                .curate(Some(&path), |c| c.flag = PickFlag::Picked)
                .is_ok()
            {
                self.bursts.groups[round][index].picked = true;
                self.bursts.chosen.insert(round, index);
                self.bursts.step(1);
            }
        }
        if apply && self.can_start_bulk_edit() {
            let paths = self
                .bursts
                .alternatives()
                .into_iter()
                .filter(|s| !self.bursts.restored.contains(&s.path))
                .map(|s| s.path.clone())
                .collect();
            self.curate_targets(paths, |c| {
                if c.flag != PickFlag::Picked {
                    c.flag = PickFlag::Rejected;
                }
            });
            self.bursts = Default::default();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn frame(n: u64, seconds: i64, hash: u64, picked: bool) -> Shot {
        Shot {
            path: PathBuf::from(format!("{n}.jpg")),
            time: Some(seconds),
            hash: Some(hash),
            stack: None,
            score: None,
            picked,
            blink: false,
        }
    }
    #[test]
    fn studio_detects_bursts_without_rejecting_prior_picks() {
        let shots = vec![
            frame(1, 1, 1, false),
            frame(2, 2, 2, true),
            frame(3, 3, 3, false),
            frame(4, 4, u64::MAX, false),
            frame(5, 20, 2, false),
        ];
        let groups = group(shots, false);
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].len(), 3);
        let mut b = Bursts {
            groups,
            ..Default::default()
        };
        assert!(b.alternatives().is_empty());
        b.chosen.insert(0, 0);
        assert_eq!(b.alternatives().len(), 1);
        assert_eq!(b.alternatives()[0].path, PathBuf::from("3.jpg"));
    }
}
