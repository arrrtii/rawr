//! Chronological Shoot Timeline domain model: metadata ordering, lighting/camera
//! change stop detection, segment partitioning, keyframe editing, and bounded
//! interpolation of editable Develop adjustments.

mod adjustments;
use super::{Row, look, timeline_preview::PreviewPool};
use crate::i18n::tr;
pub(super) use adjustments::{Adjustments, Options, Patch};
use rawr_catalog::CatalogEntry;
use rawr_core::PhotoMetadata;
use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
    time::UNIX_EPOCH,
};

const EV100_JUMP_THRESHOLD: f32 = 2.0;
const ISO_JUMP_STOPS_THRESHOLD: f32 = 2.0;
const BRIGHTNESS_EV_JUMP_THRESHOLD: f32 = 1.25;
const WB_DRIFT_THRESHOLD: f32 = 0.42;

#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct FrameMeta {
    pub path: PathBuf,
    pub capture_timestamp_unix: Option<i64>,
    pub mtime_unix: Option<i64>,
    pub camera_model: Option<String>,
    pub lens: Option<String>,
    pub iso: Option<u32>,
    pub aperture: Option<f32>,
    pub shutter: Option<String>,
}

impl FrameMeta {
    pub(super) fn from_catalog(path: PathBuf, entry: Option<&CatalogEntry>) -> Self {
        match entry {
            Some(e) => Self {
                path,
                capture_timestamp_unix: e.capture_timestamp_unix,
                mtime_unix: Some(e.mtime_unix),
                camera_model: e.camera_model.clone(),
                lens: e.lens.clone(),
                iso: e.iso,
                aperture: e.aperture,
                shutter: e.shutter.clone(),
            },
            None => Self {
                path,
                ..Default::default()
            },
        }
    }

    pub(super) fn enrich_from_disk(&mut self) {
        if self.mtime_unix.is_none()
            && let Ok(meta) = self.path.metadata()
            && let Ok(modified) = meta.modified()
            && let Ok(dur) = modified.duration_since(UNIX_EPOCH)
        {
            self.mtime_unix = Some(dur.as_secs() as i64);
        }
        if self.capture_timestamp_unix.is_none()
            || self.camera_model.is_none()
            || self.iso.is_none()
            || self.aperture.is_none()
            || self.shutter.is_none()
        {
            let quick = rawr_decode::extract_quick_exif(&self.path);
            if self.capture_timestamp_unix.is_none() {
                self.capture_timestamp_unix = quick.capture_timestamp_unix;
            }
            if self.camera_model.is_none() {
                self.camera_model = quick.camera_model;
            }
            if self.lens.is_none() {
                self.lens = quick.lens;
            }
            if self.iso.is_none() {
                self.iso = quick.iso;
            }
            if self.aperture.is_none() {
                self.aperture = quick.aperture;
            }
            if self.shutter.is_none() {
                self.shutter = quick.shutter;
            }
        }
    }

    pub(super) fn enrich_from_decoded(&mut self, meta: &PhotoMetadata) {
        if self.capture_timestamp_unix.is_none() {
            self.capture_timestamp_unix = meta.capture_timestamp_unix;
        }
        if self.camera_model.is_none() {
            let make = meta.make.trim();
            let model = meta.model.trim();
            self.camera_model = match (make.is_empty(), model.is_empty()) {
                (true, true) => None,
                (true, false) => Some(model.to_owned()),
                (false, true) => Some(make.to_owned()),
                (false, false) => {
                    if model
                        .to_ascii_lowercase()
                        .starts_with(&make.to_ascii_lowercase())
                    {
                        Some(model.to_owned())
                    } else {
                        Some(format!("{make} {model}"))
                    }
                }
            };
        }
        if self.lens.is_none() {
            self.lens.clone_from(&meta.lens);
        }
        if self.iso.is_none() {
            self.iso = meta.iso;
        }
        if self.aperture.is_none() {
            self.aperture = meta.aperture;
        }
        if self.shutter.is_none() {
            self.shutter.clone_from(&meta.shutter_speed);
        }
    }

    pub(super) fn time_label(&self) -> Option<String> {
        let ts = self.capture_timestamp_unix?;
        let secs = ts.rem_euclid(86_400);
        let h = secs / 3_600;
        let m = (secs % 3_600) / 60;
        let s = secs % 60;
        Some(format!("{h:02}:{m:02}:{s:02}"))
    }

    pub(super) fn exif_summary(&self) -> String {
        let mut items = Vec::new();
        if let Some(cam) = &self.camera_model {
            items.push(cam.clone());
        }
        if let Some(iso) = self.iso {
            items.push(format!("ISO {iso}"));
        }
        if let Some(ap) = self.aperture {
            items.push(format!("f/{ap:.1}"));
        }
        if let Some(sh) = &self.shutter {
            items.push(sh.clone());
        }
        items.join(" · ")
    }
}

pub(super) fn collect_metas(
    paths: &[PathBuf],
    entries: &[CatalogEntry],
    all: &[CatalogEntry],
) -> Vec<FrameMeta> {
    // Keep the UI-side lookup proportional to the selection, even if the
    // catalog contains hundreds of thousands of unrelated photos.
    let mut by_path: HashMap<&Path, Option<&CatalogEntry>> =
        paths.iter().map(|p| (p.as_path(), None)).collect();
    let mut missing = by_path.len();
    for entry in entries.iter().rev().chain(all.iter().rev()) {
        if missing == 0 {
            break;
        }
        if let Some(slot) = by_path.get_mut(entry.path.as_path())
            && slot.is_none()
        {
            *slot = Some(entry);
            missing -= 1;
        }
    }
    paths
        .iter()
        .map(|p| FrameMeta::from_catalog(p.clone(), by_path.get(p.as_path()).copied().flatten()))
        .collect()
}

pub(super) fn sort_chronologically(metas: &mut [FrameMeta]) {
    metas.sort_by(|a, b| {
        let ta = a
            .capture_timestamp_unix
            .or(a.mtime_unix)
            .unwrap_or(i64::MAX);
        let tb = b
            .capture_timestamp_unix
            .or(b.mtime_unix)
            .unwrap_or(i64::MAX);
        ta.cmp(&tb)
            .then_with(|| a.path.file_name().cmp(&b.path.file_name()))
            .then_with(|| a.path.cmp(&b.path))
    });
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct LightingStats {
    pub mid: f32,
    pub warmth: f32,
    pub tint: f32,
    pub cast_light: f32,
}

impl From<&look::Stats> for LightingStats {
    fn from(s: &look::Stats) -> Self {
        Self {
            mid: s.mid,
            warmth: s.cast.warmth,
            tint: s.cast.tint,
            cast_light: s.cast.light,
        }
    }
}

pub(super) struct ScannedFrame {
    pub meta: FrameMeta,
    pub lighting: Option<LightingStats>,
    pub original: Adjustments,
    pub failed: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) enum BreakReason {
    CameraChanged { from: String, to: String },
    CameraExposureJump { delta_ev: f32 },
    LightingBrightness { delta_ev: f32 },
    LightingColor { drift: f32 },
}

impl BreakReason {
    pub(super) fn short_label(&self) -> &'static str {
        match self {
            Self::CameraChanged { .. } => tr("Camera"),
            Self::CameraExposureJump { .. } => tr("Exposure"),
            Self::LightingBrightness { .. } => tr("Lighting"),
            Self::LightingColor { .. } => tr("WB shift"),
        }
    }

    pub(super) fn detail(&self) -> String {
        match self {
            Self::CameraChanged { from, to } => {
                tr_format!("Camera changed: {0} → {1}", from, to)
            }
            Self::CameraExposureJump { delta_ev } => {
                tr_format!(
                    "Camera exposure shifted {0} EV",
                    format_args!("{delta_ev:+.1}")
                )
            }
            Self::LightingBrightness { delta_ev } => {
                tr_format!(
                    "Scene lighting shifted {0} EV",
                    format_args!("{delta_ev:+.1}")
                )
            }
            Self::LightingColor { drift } => {
                tr_format!("Lighting color shifted ({0})", format_args!("{drift:.2}"))
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Stop {
    pub detected: Option<BreakReason>,
    pub active: bool,
}

impl Stop {
    pub(super) fn short_label(&self) -> &'static str {
        match &self.detected {
            Some(reason) => reason.short_label(),
            None => tr("Manual"),
        }
    }

    pub(super) fn detail(&self) -> String {
        match &self.detected {
            Some(reason) => reason.detail(),
            None => tr("Manual stop").into(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Role {
    Keyframe {
        edited: bool,
    },
    Interpolated {
        left: usize,
        right: usize,
        weight: f32,
    },
    Held {
        source: usize,
    },
    Unchanged,
    Unavailable,
}

pub(super) struct Frame {
    pub meta: FrameMeta,
    pub lighting: Option<LightingStats>,
    pub original: Adjustments,
    pub keyframe: bool,
    pub key_values: Adjustments,
    pub proposed: Adjustments,
    pub role: Role,
    pub segment: usize,
    pub has_existing_edits: bool,
    pub failed: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Tab {
    #[default]
    Editor,
    Review,
}

pub(super) struct State {
    pub frames: Vec<Frame>,
    pub stops: Vec<Stop>,
    pub options: Options,
    pub selected: usize,
    pub tab: Tab,
    pub show_unchanged_in_review: bool,
    pub user_excluded: HashSet<usize>,
    pub revision: u64,
    pub preview_revision: Vec<u64>,
}

impl Default for State {
    fn default() -> Self {
        Self {
            frames: Vec::new(),
            stops: Vec::new(),
            options: Options::default(),
            selected: 0,
            tab: Tab::Editor,
            show_unchanged_in_review: false,
            user_excluded: HashSet::new(),
            revision: 1,
            preview_revision: Vec::new(),
        }
    }
}

impl State {
    pub(super) fn push_scanned(&mut self, scanned: ScannedFrame) {
        let original = scanned.original;
        let has_existing_edits = !scanned.failed && !original.is_neutral();
        self.frames.push(Frame {
            meta: scanned.meta,
            lighting: scanned.lighting,
            original,
            keyframe: false,
            key_values: original,
            proposed: original,
            role: if scanned.failed {
                Role::Unavailable
            } else {
                Role::Unchanged
            },
            segment: 0,
            has_existing_edits,
            failed: scanned.failed,
        });
        self.preview_revision.push(0);
    }

    pub(super) fn finalize_scan(&mut self) {
        self.stops.clear();
        let mut prev_valid: Option<usize> = None;
        for i in 0..self.frames.len() {
            if i > 0 {
                let detected = if self.frames[i].failed {
                    None
                } else {
                    prev_valid.and_then(|p| detect_break(&self.frames[p], &self.frames[i]))
                };
                self.stops.push(Stop {
                    active: detected.is_some(),
                    detected,
                });
            }
            if !self.frames[i].failed {
                prev_valid = Some(i);
            }
        }

        // Auto-mark already-edited frames as keyframes. If no frame across the
        // selection has timeline edits yet, seed start & end keyframes per
        // multi-frame segment (neutral values => 0 proposed changes until edited).
        let any_edited = self
            .frames
            .iter()
            .any(|f| !f.failed && f.has_existing_edits);
        if any_edited {
            for frame in &mut self.frames {
                if !frame.failed && frame.has_existing_edits {
                    frame.keyframe = true;
                    frame.key_values = frame.original;
                }
            }
        } else {
            for (start, end) in self.segments() {
                let valid: Vec<usize> = (start..=end).filter(|&i| !self.frames[i].failed).collect();
                if let Some(&first) = valid.first() {
                    self.frames[first].keyframe = true;
                    self.frames[first].key_values = self.frames[first].original;
                }
                if valid.len() > 1
                    && let Some(&last) = valid.last()
                {
                    self.frames[last].keyframe = true;
                    self.frames[last].key_values = self.frames[last].original;
                }
            }
        }

        self.selected = self
            .frames
            .iter()
            .position(|f| f.keyframe && !f.failed)
            .or_else(|| self.frames.iter().position(|f| !f.failed))
            .unwrap_or(0);
        self.user_excluded.clear();
        self.recompute();
    }

    pub(super) fn segments(&self) -> Vec<(usize, usize)> {
        if self.frames.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut start = 0;
        for (i, stop) in self.stops.iter().enumerate() {
            if stop.active {
                out.push((start, i));
                start = i + 1;
            }
        }
        out.push((start, self.frames.len() - 1));
        out
    }

    pub(super) fn has_custom_stops(&self) -> bool {
        self.stops.iter().any(|s| s.active != s.detected.is_some())
    }

    pub(super) fn reset_auto_stops(&mut self) {
        for stop in &mut self.stops {
            stop.active = stop.detected.is_some();
        }
        self.recompute();
    }

    pub(super) fn toggle_stop(&mut self, boundary: usize) {
        if let Some(stop) = self.stops.get_mut(boundary) {
            stop.active = !stop.active;
            self.recompute();
        }
    }

    pub(super) fn toggle_keyframe(&mut self, index: usize) {
        let Some(frame) = self.frames.get_mut(index) else {
            return;
        };
        if frame.failed {
            return;
        }
        // Explicitly marking a photo pins the actual edit on that photo.
        // Otherwise held values from the nearest keyframe would erase a
        // neutral endpoint. Slider changes still start from the proposal.
        frame.keyframe = !frame.keyframe;
        frame.key_values = frame.original;
        self.recompute();
    }

    pub(super) fn set_keyframe_values(&mut self, index: usize, values: Adjustments) {
        let Some(frame) = self.frames.get_mut(index) else {
            return;
        };
        if frame.failed {
            return;
        }
        frame.keyframe = true;
        frame.key_values = values;
        self.recompute();
    }

    pub(super) fn reset_keyframe(&mut self, index: usize) {
        let Some(frame) = self.frames.get_mut(index) else {
            return;
        };
        if frame.failed {
            return;
        }
        frame.key_values = frame.original;
        self.recompute();
    }

    pub(super) fn recompute(&mut self) {
        self.revision = self.revision.wrapping_add(1).max(1);
        let times = monotonic_capture_times(&self.frames);
        let segments = self.segments();
        let opts = self.options;

        // Walk each segment and its keyframes together. Reuse the key buffer
        // across stops so scrubbing remains linear in the number of photos.
        let mut keys = Vec::new();
        for (seg_id, (start, end)) in segments.into_iter().enumerate() {
            let segment = &mut self.frames[start..=end];
            keys.clear();
            for (offset, frame) in segment.iter().enumerate() {
                if frame.keyframe && !frame.failed {
                    keys.push((start + offset, frame.key_values));
                }
            }

            let mut next = keys.iter().copied();
            let mut before = None;
            let mut after = next.next();
            for (offset, frame) in segment.iter_mut().enumerate() {
                frame.segment = seg_id;
                frame.proposed = frame.original;
                frame.role = if frame.failed {
                    Role::Unavailable
                } else if frame.keyframe {
                    before = after;
                    after = next.next();
                    frame
                        .key_values
                        .apply_to_adjustments(&mut frame.proposed, opts);
                    Role::Keyframe {
                        edited: frame.proposed.differs_from(&frame.original, opts),
                    }
                } else if let (Some((left, a)), Some((right, b))) = (before, after) {
                    let weight = interpolation_weight(&times, left, start + offset, right);
                    Adjustments::lerp(a, b, weight).apply_to_adjustments(&mut frame.proposed, opts);
                    Role::Interpolated {
                        left,
                        right,
                        weight,
                    }
                } else if opts.hold_edges
                    && let Some((source, values)) = before.or(after)
                {
                    values.apply_to_adjustments(&mut frame.proposed, opts);
                    Role::Held { source }
                } else {
                    Role::Unchanged
                };
            }
        }
    }

    pub(super) fn frame_has_change(&self, index: usize) -> bool {
        self.frames.get(index).is_some_and(|f| {
            !f.failed
                && self.options.any_group_enabled()
                && f.proposed.differs_from(&f.original, self.options)
        })
    }

    pub(super) fn counts(&self) -> (usize, usize, usize, usize) {
        let keyframes = self
            .frames
            .iter()
            .filter(|f| !f.failed && f.keyframe)
            .count();
        let active_stops = self.stops.iter().filter(|s| s.active).count();
        let segments = if self.frames.is_empty() {
            0
        } else {
            active_stops + 1
        };
        let changed = (0..self.frames.len())
            .filter(|&i| self.frame_has_change(i))
            .count();
        (keyframes, segments, active_stops, changed)
    }

    pub(super) fn sync_rows(&mut self, rows: &mut [Row]) {
        let opts = self.options;
        for (i, (frame, row)) in self.frames.iter().zip(rows.iter_mut()).enumerate() {
            if frame.failed {
                row.selected = false;
                row.after = None;
                continue;
            }
            let changed =
                opts.any_group_enabled() && frame.proposed.differs_from(&frame.original, opts);
            let patch = changed.then_some(Patch {
                values: frame.proposed,
                options: opts,
            });
            if let Some(change) = row.change.as_mut() {
                if change.timeline != patch || !changed {
                    row.after = None;
                    self.preview_revision[i] = 0;
                } else if row.after.is_some() {
                    // This frame's proposal did not change across a stop.
                    self.preview_revision[i] = self.revision;
                }
                change.timeline = patch;
            }
            row.selected = changed && !self.user_excluded.contains(&i);
            row.notes.clear();
        }
    }

    // Generate text only for the visible review page and selected photo.
    // Updating one slider must not format hundreds of invisible deltas.
    pub(super) fn ensure_notes(&self, index: usize, row: &mut Row) {
        if row.notes.is_empty()
            && let Some(frame) = self.frames.get(index)
        {
            row.notes = build_row_notes(frame, self.options, self.frame_has_change(index));
        }
    }

    pub(super) fn set_all_selected(&mut self, rows: &mut [Row], value: bool) {
        self.user_excluded.clear();
        if !value {
            for i in 0..self.frames.len() {
                if self.frame_has_change(i) {
                    self.user_excluded.insert(i);
                }
            }
        }
        self.sync_rows(rows);
    }

    pub(super) fn role_label(&self, index: usize) -> String {
        let Some(frame) = self.frames.get(index) else {
            return String::new();
        };
        match frame.role {
            Role::Keyframe { edited: true } => tr("Keyframe (edited)").into(),
            Role::Keyframe { edited: false } => tr("Keyframe").into(),
            Role::Interpolated { weight, .. } => {
                tr_format!("Interpolated ({0}%)", (weight * 100.0).round() as i32)
            }
            Role::Held { source } => tr_format!("Held from #{0}", source + 1),
            Role::Unchanged => tr("Unchanged").into(),
            Role::Unavailable => tr("Unavailable").into(),
        }
    }
}

fn build_row_notes(frame: &Frame, opts: Options, changed: bool) -> Vec<String> {
    let mut notes = Vec::new();
    let role_line = match frame.role {
        Role::Keyframe { edited: true } => {
            tr_format!("Segment {0} · Keyframe (edited)", frame.segment + 1)
        }
        Role::Keyframe { edited: false } => {
            tr_format!("Segment {0} · Keyframe", frame.segment + 1)
        }
        Role::Interpolated {
            left,
            right,
            weight,
        } => tr_format!(
            "Segment {0} · Interpolated {1}% (#{2} → #{3})",
            frame.segment + 1,
            (weight * 100.0).round() as i32,
            left + 1,
            right + 1
        ),
        Role::Held { source } => tr_format!(
            "Segment {0} · Held from keyframe #{1}",
            frame.segment + 1,
            source + 1
        ),
        Role::Unchanged => tr_format!("Segment {0} · No changes", frame.segment + 1),
        Role::Unavailable => tr("Unavailable").into(),
    };
    notes.push(role_line);
    if changed {
        let deltas = frame.proposed.summary_deltas(&frame.original, opts);
        if !deltas.is_empty() {
            notes.push(deltas.join("   "));
        }
        if frame.has_existing_edits && !frame.keyframe {
            notes.push(tr("Updates existing adjustments in selected groups.").into());
        }
    }
    notes
}

fn monotonic_capture_times(frames: &[Frame]) -> Vec<Option<f64>> {
    let mut out = vec![None; frames.len()];
    let mut i = 0;
    while i < frames.len() {
        let Some(sec) = frames[i].meta.capture_timestamp_unix else {
            i += 1;
            continue;
        };
        let mut end = i + 1;
        while end < frames.len() && frames[end].meta.capture_timestamp_unix == Some(sec) {
            end += 1;
        }
        let count = end - i;
        for (offset, slot) in out[i..end].iter_mut().enumerate() {
            *slot = Some(sec as f64 + (offset as f64) / (count as f64));
        }
        i = end;
    }
    out
}

fn interpolation_weight(times: &[Option<f64>], left: usize, idx: usize, right: usize) -> f32 {
    if right <= left {
        return 0.0;
    }
    if let (Some(tl), Some(ti), Some(tr)) = (times[left], times[idx], times[right])
        && tr > tl
        && ti >= tl
        && ti <= tr
        && (tr - tl) > 1e-6
    {
        return ((ti - tl) / (tr - tl)).clamp(0.0, 1.0) as f32;
    }
    ((idx - left) as f32 / (right - left) as f32).clamp(0.0, 1.0)
}

fn parse_shutter_seconds(raw: &str) -> Option<f32> {
    let trimmed = raw.trim().trim_end_matches(['s', 'S', '"']).trim();
    if let Some((num, den)) = trimmed.split_once('/') {
        let n: f32 = num.trim().parse().ok()?;
        let d: f32 = den.trim().parse().ok()?;
        if n > 0.0 && d > 0.0 && n.is_finite() && d.is_finite() {
            return Some(n / d);
        }
        return None;
    }
    let secs: f32 = trimmed.parse().ok()?;
    (secs > 0.0 && secs.is_finite()).then_some(secs)
}

fn ev100(meta: &FrameMeta) -> Option<f32> {
    let f = meta.aperture.filter(|&a| a > 0.0 && a.is_finite())?;
    let t = meta.shutter.as_deref().and_then(parse_shutter_seconds)?;
    let iso = meta.iso.filter(|&i| i > 0)? as f32;
    Some(((f * f) / t).log2() - (iso / 100.0).log2())
}

pub(super) fn detect_break(prev: &Frame, curr: &Frame) -> Option<BreakReason> {
    if let (Some(a), Some(b)) = (&prev.meta.camera_model, &curr.meta.camera_model) {
        let a_norm = a.trim();
        let b_norm = b.trim();
        if !a_norm.is_empty() && !b_norm.is_empty() && !a_norm.eq_ignore_ascii_case(b_norm) {
            return Some(BreakReason::CameraChanged {
                from: a_norm.to_owned(),
                to: b_norm.to_owned(),
            });
        }
    }

    if let (Some(ea), Some(eb)) = (ev100(&prev.meta), ev100(&curr.meta)) {
        let delta = eb - ea;
        if delta.abs() >= EV100_JUMP_THRESHOLD {
            return Some(BreakReason::CameraExposureJump { delta_ev: delta });
        }
    } else if let (Some(ia), Some(ib)) = (prev.meta.iso, curr.meta.iso)
        && ia > 0
        && ib > 0
    {
        let delta_stops = (ib as f32 / ia as f32).log2();
        if delta_stops.abs() >= ISO_JUMP_STOPS_THRESHOLD {
            return Some(BreakReason::CameraExposureJump {
                delta_ev: delta_stops,
            });
        }
    }

    if let (Some(a), Some(b)) = (prev.lighting, curr.lighting) {
        let delta_ev = 2.1 * ((b.mid + 0.035) / (a.mid + 0.035)).log2();
        if delta_ev.abs() >= BRIGHTNESS_EV_JUMP_THRESHOLD {
            return Some(BreakReason::LightingBrightness { delta_ev });
        }
        if a.cast_light > 0.0 && b.cast_light > 0.0 {
            let drift = (a.warmth - b.warmth).hypot(a.tint - b.tint);
            if drift >= WB_DRIFT_THRESHOLD {
                return Some(BreakReason::LightingColor { drift });
            }
        }
    }

    None
}

pub(super) struct Session {
    pub initial_metas: Vec<FrameMeta>,
    pub state: State,
    pub preview: PreviewPool,
}

impl Session {
    pub(super) fn new(
        initial_metas: Vec<FrameMeta>,
        lenses: std::sync::Arc<rawr_optics::LensDatabase>,
        cache: PathBuf,
        workers: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        edge: u32,
    ) -> Self {
        Self {
            initial_metas,
            state: State::default(),
            preview: PreviewPool::new(lenses, cache, workers, edge),
        }
    }

    pub(super) fn reset_for_scan(&mut self) {
        self.state = State::default();
        self.preview.stop();
    }
}
