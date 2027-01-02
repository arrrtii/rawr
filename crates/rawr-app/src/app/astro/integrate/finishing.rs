//! Edits applied after integration. The linear master never enters this path.
use super::{Engine, Output, Product, Recipe, check};
use crate::i18n::tr;
use rawr_merge::{
    LinearFrame,
    astro::{edit::Prepared, layers, restore},
};
use rayon::prelude::*;
use std::sync::atomic::AtomicBool;

pub(super) fn prepare(
    mut frame: LinearFrame,
    recipe: &Recipe,
    mask: &[u8],
    measured: f32,
    native_width: u32,
    stop: &AtomicBool,
) -> Result<Prepared, String> {
    if let Some(gains) = recipe.star_color {
        frame.rgb.par_chunks_mut(8192).try_for_each(|chunk| {
            check(stop)?;
            for px in chunk {
                for (v, g) in px.iter_mut().zip(gains) {
                    *v *= g;
                }
            }
            Ok::<_, String>(())
        })?;
    }
    let opts = recipe.restoration;
    if opts.iterations > 0 || opts.denoise > 0. {
        let fwhm = if opts.fwhm > 0. { opts.fwhm } else { measured };
        if opts.iterations > 0 && (!fwhm.is_finite() || fwhm <= 0.) {
            return Err(
                tr("No stellar width was measured. Set the FWHM manually to deconvolve.").into(),
            );
        }
        let scaled = (fwhm * frame.width as f32 / native_width as f32).clamp(0.5, 12.);
        restore::apply(&mut frame, scaled, opts.iterations, opts.denoise, stop)
            .map_err(|e| e.to_string())?;
    }
    Prepared::with_samples(
        frame,
        recipe.settings.sensitivity,
        mask,
        &recipe.samples,
        stop,
    )
    .map_err(Into::into)
}

impl Engine<'_> {
    pub(in crate::app::astro) fn render_output(
        &self,
        product: &Product,
        recipe: &Recipe,
        kind: Output,
    ) -> Result<LinearFrame, String> {
        let mut result = product.edit.render(recipe.settings, self.stop)?;
        let mut ground = recipe.ground_ev.exp2();
        if recipe.star_mix != 1. || matches!(kind, Output::Starless | Output::Stars) {
            let clean = layers::starless(&result, product.edit.masks()[0], self.stop)
                .map_err(|e| e.to_string())?;
            match kind {
                Output::Stars => {
                    result =
                        layers::residual(&result, &clean, self.stop).map_err(|e| e.to_string())?;
                    // The starless layer owns the entire stationary foreground.
                    ground = 0.;
                }
                Output::Starless => result = clean,
                _ => layers::mix(&mut result, &clean, recipe.star_mix, self.stop)
                    .map_err(|e| e.to_string())?,
            }
        }
        self.blend(
            result,
            &product.mask,
            recipe.stack.reference,
            recipe.sky_ev.exp2(),
            ground,
        )
    }
}
