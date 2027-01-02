//! The only controls Shoot Timeline can change. Kept separate from full recipes
//! so neither frame state nor queued preview jobs can retain raster masks.
use crate::i18n::tr;
use rawr_core::EditRecipe;

const EXPOSURE_EPS: f32 = 1e-3;
const SLIDER_EPS: f32 = 0.05;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Options {
    pub exposure: bool,
    pub wb: bool,
    pub tone: bool,
    pub presence: bool,
    pub hold_edges: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            exposure: true,
            wb: true,
            tone: true,
            presence: true,
            hold_edges: true,
        }
    }
}

impl Options {
    pub(crate) fn any_group_enabled(self) -> bool {
        self.exposure || self.wb || self.tone || self.presence
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Adjustments {
    pub exposure: f32,
    pub temperature: f32,
    pub tint: f32,
    pub contrast: f32,
    pub highlights: f32,
    pub shadows: f32,
    pub whites: f32,
    pub blacks: f32,
    pub texture: f32,
    pub clarity: f32,
    pub dehaze: f32,
    pub vibrance: f32,
    pub saturation: f32,
}

impl Adjustments {
    pub(crate) fn from_recipe(r: &EditRecipe) -> Self {
        Self {
            exposure: r.exposure,
            temperature: r.temperature,
            tint: r.tint,
            contrast: r.contrast,
            highlights: r.highlights,
            shadows: r.shadows,
            whites: r.whites,
            blacks: r.blacks,
            texture: r.texture,
            clarity: r.clarity,
            dehaze: r.dehaze,
            vibrance: r.vibrance,
            saturation: r.saturation,
        }
    }

    pub(crate) fn apply_to_recipe(&self, r: &mut EditRecipe, opts: Options) {
        if opts.exposure {
            r.exposure = self.exposure.clamp(-5.0, 5.0);
        }
        if opts.wb {
            r.temperature = self.temperature.clamp(-100.0, 100.0);
            r.tint = self.tint.clamp(-100.0, 100.0);
        }
        if opts.tone {
            r.contrast = self.contrast.clamp(-100.0, 100.0);
            r.highlights = self.highlights.clamp(-100.0, 100.0);
            r.shadows = self.shadows.clamp(-100.0, 100.0);
            r.whites = self.whites.clamp(-100.0, 100.0);
            r.blacks = self.blacks.clamp(-100.0, 100.0);
        }
        if opts.presence {
            r.texture = self.texture.clamp(-100.0, 100.0);
            r.clarity = self.clarity.clamp(-100.0, 100.0);
            r.dehaze = self.dehaze.clamp(-100.0, 100.0);
            r.vibrance = self.vibrance.clamp(-100.0, 100.0);
            r.saturation = self.saturation.clamp(-100.0, 100.0);
        }
    }

    pub(crate) fn apply_to_adjustments(&self, dst: &mut Self, opts: Options) {
        if opts.exposure {
            dst.exposure = self.exposure.clamp(-5.0, 5.0);
        }
        if opts.wb {
            dst.temperature = self.temperature.clamp(-100.0, 100.0);
            dst.tint = self.tint.clamp(-100.0, 100.0);
        }
        if opts.tone {
            dst.contrast = self.contrast.clamp(-100.0, 100.0);
            dst.highlights = self.highlights.clamp(-100.0, 100.0);
            dst.shadows = self.shadows.clamp(-100.0, 100.0);
            dst.whites = self.whites.clamp(-100.0, 100.0);
            dst.blacks = self.blacks.clamp(-100.0, 100.0);
        }
        if opts.presence {
            dst.texture = self.texture.clamp(-100.0, 100.0);
            dst.clarity = self.clarity.clamp(-100.0, 100.0);
            dst.dehaze = self.dehaze.clamp(-100.0, 100.0);
            dst.vibrance = self.vibrance.clamp(-100.0, 100.0);
            dst.saturation = self.saturation.clamp(-100.0, 100.0);
        }
    }

    pub(crate) fn lerp(a: Self, b: Self, weight: f32) -> Self {
        let t = weight.clamp(0.0, 1.0);
        let mix = |x: f32, y: f32| x + (y - x) * t;
        Self {
            exposure: mix(a.exposure, b.exposure),
            temperature: mix(a.temperature, b.temperature),
            tint: mix(a.tint, b.tint),
            contrast: mix(a.contrast, b.contrast),
            highlights: mix(a.highlights, b.highlights),
            shadows: mix(a.shadows, b.shadows),
            whites: mix(a.whites, b.whites),
            blacks: mix(a.blacks, b.blacks),
            texture: mix(a.texture, b.texture),
            clarity: mix(a.clarity, b.clarity),
            dehaze: mix(a.dehaze, b.dehaze),
            vibrance: mix(a.vibrance, b.vibrance),
            saturation: mix(a.saturation, b.saturation),
        }
    }

    pub(crate) fn is_neutral(&self) -> bool {
        !self.differs_from(&Self::default(), Options::default())
    }

    pub(crate) fn differs_from(&self, other: &Self, opts: Options) -> bool {
        (opts.exposure && (self.exposure - other.exposure).abs() > EXPOSURE_EPS)
            || (opts.wb
                && ((self.temperature - other.temperature).abs() > SLIDER_EPS
                    || (self.tint - other.tint).abs() > SLIDER_EPS))
            || (opts.tone
                && ((self.contrast - other.contrast).abs() > SLIDER_EPS
                    || (self.highlights - other.highlights).abs() > SLIDER_EPS
                    || (self.shadows - other.shadows).abs() > SLIDER_EPS
                    || (self.whites - other.whites).abs() > SLIDER_EPS
                    || (self.blacks - other.blacks).abs() > SLIDER_EPS))
            || (opts.presence
                && ((self.texture - other.texture).abs() > SLIDER_EPS
                    || (self.clarity - other.clarity).abs() > SLIDER_EPS
                    || (self.dehaze - other.dehaze).abs() > SLIDER_EPS
                    || (self.vibrance - other.vibrance).abs() > SLIDER_EPS
                    || (self.saturation - other.saturation).abs() > SLIDER_EPS))
    }

    pub(crate) fn summary_deltas(&self, base: &Self, opts: Options) -> Vec<String> {
        let mut parts = Vec::new();
        if opts.exposure && (self.exposure - base.exposure).abs() > EXPOSURE_EPS {
            parts.push(format!(
                "{} {:+.2} EV",
                tr("Exposure"),
                self.exposure - base.exposure
            ));
        }
        if opts.wb
            && ((self.temperature - base.temperature).abs() > SLIDER_EPS
                || (self.tint - base.tint).abs() > SLIDER_EPS)
        {
            parts.push(format!(
                "{} {:+.0} / {:+.0}",
                tr("WB"),
                self.temperature - base.temperature,
                self.tint - base.tint
            ));
        }
        if opts.tone {
            for (label, delta) in [
                (tr("Contrast"), self.contrast - base.contrast),
                (tr("Highlights"), self.highlights - base.highlights),
                (tr("Shadows"), self.shadows - base.shadows),
                (tr("Whites"), self.whites - base.whites),
                (tr("Blacks"), self.blacks - base.blacks),
            ] {
                if delta.abs() > SLIDER_EPS {
                    parts.push(format!("{label} {delta:+.0}"));
                }
            }
        }
        if opts.presence {
            for (label, delta) in [
                (tr("Texture"), self.texture - base.texture),
                (tr("Clarity"), self.clarity - base.clarity),
                (tr("Dehaze"), self.dehaze - base.dehaze),
                (tr("Vibrance"), self.vibrance - base.vibrance),
                (tr("Saturation"), self.saturation - base.saturation),
            ] {
                if delta.abs() > SLIDER_EPS {
                    parts.push(format!("{label} {delta:+.0}"));
                }
            }
        }
        parts
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Patch {
    pub values: Adjustments,
    pub options: Options,
}

impl Patch {
    pub(crate) fn apply(&self, recipe: &mut EditRecipe) {
        self.values.apply_to_recipe(recipe, self.options);
    }
}
