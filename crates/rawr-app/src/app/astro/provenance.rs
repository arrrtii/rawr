//! FITS products describe the operations that produced their pixels.
//! Keep only common acquisition cards. Patches contribute color and
//! provenance to edited images but never count as additional exposures.
use super::{
    files::Output,
    integrate::Fit,
    recipe::{Mode, Recipe, Role, Tool},
    scan::Scan,
};
use crate::i18n::tr;
use rawr_decode::{FitsOutput, FitsProduct};
use std::collections::BTreeSet;

pub(super) fn describe(
    scan: &Scan,
    r: &Recipe,
    fits: &[Fit],
    kind: Output,
) -> Result<FitsOutput, String> {
    let c = &r.stack;
    let master = kind == Output::Master;
    let mut included = BTreeSet::new();
    let mut skipped = 0;
    if let Some(channels) = c.channels.as_ref().filter(|_| c.composing()) {
        if master {
            return Err(tr("Use edited export for a channel mix.").into());
        }
        included.extend(channels.inputs());
    } else {
        for (i, f) in fits.iter().enumerate() {
            if c.active(i) {
                match f {
                    Fit::Off => (),
                    Fit::Failed(_) => skipped += 1,
                    _ => {
                        included.insert(i);
                    }
                }
            }
        }
    }
    let lights = included.len();
    if lights < 2 && skipped > 0 && c.mode != Mode::Trails {
        return Err(tr("No other lights aligned. Change the reference or deselect rejected frames to export one light.").into());
    }
    if master && c.mode == Mode::Trails {
        return Err(tr("Use edited export for star trails.").into());
    }
    included.insert(c.reference);
    if !master {
        included.extend(
            c.strokes
                .iter()
                .filter(|s| s.tool == Tool::Patch)
                .map(|s| s.source),
        );
    }
    let mut observation = scan.metadata[c.reference].observation.clone();
    for &i in &included {
        observation.intersect(&scan.metadata[i].observation);
    }
    if master && observation.is_edited() {
        return Err(tr(
            "An input is an edited FITS. Use the original exposures for a linear master.",
        )
        .into());
    }
    let mut history = vec![format!(
        "RAWr Astro {:?}. {lights} lights, {skipped} unmatched.",
        c.mode
    )];
    let count = |role| r.roles.iter().filter(|&&t| t == role).count();
    let groups = included
        .iter()
        .map(|&i| r.groups[i])
        .collect::<BTreeSet<_>>();
    history.push(format!(
        "Setup: {} groups, {} dark, {} flat, {} bias, {} flat dark.",
        groups.len(),
        count(Role::Dark),
        count(Role::Flat),
        count(Role::Bias),
        count(Role::FlatDark)
    ));
    if r.cosmetic {
        history.push("Cosmetic correction requested.".into())
    }
    if let Some(mix) = c.channels.as_ref().filter(|_| c.composing()) {
        let [red, green, blue] = mix.sources.map(|i| i + 1);
        history.push(format!(
            "Mono input slots {red}, {green}, {blue}. Align {}.",
            c.align
        ));
        for (i, [a, b, d]) in mix.weights.iter().enumerate() {
            history.push(format!(
                "Channel {} coefficients {a:.6}, {b:.6}, {d:.6}.",
                i + 1
            ));
        }
        if let Some(l) = mix.luminance {
            history.push(format!(
                "Luminance slot {} strength {:.6}.",
                l + 1,
                mix.amount
            ));
        }
    } else if c.drizzling() {
        history.push(format!(
            "2x drizzle drop {:.4}. Reference fills holes. Clipping off.",
            c.pixfrac
        ));
        history.push(format!(
            "Aligned, normalize {}, weighted {}.",
            c.normalize, c.weighted
        ));
    } else if c.mode == Mode::Trails {
        history.push(format!(
            "Trail fade {:.4}, gap {:.4}.",
            c.trails.fade, c.trails.gap
        ));
    } else {
        if let Some(track) = c.comet.filter(|_| c.tracking()) {
            history.push(format!(
                "Comet registration between frames {} and {}.",
                track.frames[0] + 1,
                track.frames[1] + 1
            ));
        } else {
            history.push(format!(
                "Align {}, normalize {}, weighted {}.",
                c.align,
                c.robust && c.normalize,
                c.robust && c.weighted
            ));
        }
        history.push(if !c.reject || lights < 3 {
            "Rejection off or fewer than three lights.".into()
        } else if c.robust {
            format!("Robust rejection, sigma {:.3}.", c.sigma)
        } else {
            "Single bright peak rejection.".into()
        });
    }
    if c.mode != Mode::Deep {
        history.push(format!(
            "Sky boundary {:?}. Stationary reference foreground.",
            c.boundary
        ));
    }
    if master {
        history.push("Calibrated integration before frame patches, tone and sky edits.".into());
    } else {
        let s = r.settings;
        if s.deep.enabled {
            let d = s.deep;
            history.extend([
                format!(
                    "Deep sky stretch. Gradient {:.4}, shadow floor {:.4} sigma.",
                    d.flatten, d.black
                ),
                format!(
                    "Sky target sRGB {:.4}, contrast {:.4}.",
                    d.background, d.contrast
                ),
                format!(
                    "Saturation {:.4}, chroma noise reduction {:.4}.",
                    d.saturation, d.chroma
                ),
                format!(
                    "Structure {:.4}, luma denoise {:.4}.",
                    d.structure, d.smoothing
                ),
                format!("Warmth {:.4}, tint {:.4}.", d.warmth, d.tint),
            ]);
            if d.fine_detail > 0. {
                history.push(format!("Fine detail {:.4}.", d.fine_detail));
            }
            if d.sky_denoise > 0. {
                let protected = c.strokes.iter().filter(|s| s.tool == Tool::Protect).count();
                history.push(format!(
                    "Sky denoise {:.4}, {protected} protection strokes.",
                    d.sky_denoise
                ));
            }
            if d.walking_noise > 0. {
                let direction = d
                    .walking_angle
                    .map_or_else(|| "auto".to_owned(), |angle| format!("{angle:.2} deg CW"));
                history.push(format!(
                    "Walking noise requested {:.4}, direction {direction}.",
                    d.walking_noise
                ));
            }
        } else {
            history.push(format!(
                "Asinh stretch {:.6}, gradient strength {:.6}.",
                s.stretch, s.pollution
            ));
        }
        history.extend([
            format!(
                "EV stars {:.4}, nebula {:.4}, background {:.4}.",
                s.stars_ev, s.nebula_ev, s.background_ev
            ),
            format!(
                "EV sky {:.4}, ground {:.4}. {} brush strokes.",
                r.sky_ev,
                if c.mode == Mode::Deep {
                    0.
                } else {
                    r.ground_ev
                },
                c.strokes.len()
            ),
        ]);
    }
    if !master {
        let opts = r.restoration;
        if opts.iterations > 0 || opts.denoise > 0. {
            let fwhm = if opts.fwhm > 0. {
                opts.fwhm
            } else {
                scan.light(c.reference)?.report.fwhm
            };
            history.push(format!(
                "Denoise {:.4}, PSF {:.3} native px, {} iterations.",
                opts.denoise, fwhm, opts.iterations
            ));
        }
        match kind {
            Output::Stars => {
                history.push("Stars layer. Add to starless layer to restore edited image.".into())
            }
            Output::Starless => {
                history.push("Starless layer with reconstructed sky and foreground.".into())
            }
            _ if r.star_mix != 1. => history.push(format!(
                "Reconstructed star layer strength {:.4}.",
                r.star_mix
            )),
            _ => (),
        }
        if let Some([a, b, c]) = r.star_color {
            history.push(format!("Catalog RGB gains {a:.6}, {b:.6}, {c:.6}."));
        }
        history.push(format!("Gradient sample points: {}.", r.samples.len()));
    }
    Ok(FitsOutput {
        observation,
        lights,
        history,
        tan: None,
        product: if master {
            FitsProduct::Master
        } else {
            FitsProduct::Edited
        },
    })
}
