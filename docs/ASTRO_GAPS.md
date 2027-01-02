# RAWr Astro compared with Siril and PixInsight

**31 December 2026** · [RAWr Astro workspace](ASTRO.md) · [Siril 1.4.6][sver] · [PixInsight 1.9.6, build 1727][pver]

**Recommendation.** Keep the short path from a tripod sequence to a finished nightscape. For deep sky, make the stack trustworthy and easy to pass to another editor first. A photographer should be able to inspect a very faint object, see what the stack rejected, and hand off a clearly identified linear master without resetting edits.

This review records the baseline before the Astro changes below. It compares two synthetic checks against published workflows. It uses Siril’s stable manual, PixInsight’s release notes and linked practitioner guides. Some PixInsight process manuals were inaccessible. The review excludes paid third-party plug-ins and makes no ranking of image quality or speed across the three applications.

## Implementation since the comparison

The findings and tables below retain the original behavior for comparison. See the [current Astro guide](ASTRO.md) for controls, input conventions and limits.

| Priority | Workflow in RAWr | Remaining limits |
| --- | --- | --- |
| P0 | Separate linear masters and edited exports, screen stretch, blink, native result inspection, frame weighting, normalization and high, low and coverage maps | The robust estimator stores five clusters. Rejection maps describe reduced previews. Large images require multiple passes. |
| P1 | Sensor-space calibration, flat darks, night and filter groups, dark-derived cosmetic correction, seeded TAN astrometry, stellar color, editable sky samples and relative distortion | Supply a local Gaia extract and approximate pointing. Broadband color lacks spectral response modeling. Distortion improves relative registration. The output WCS is a tangent plane. |
| P2 | 2× drizzle, monochrome channel mixing, starless and stars layers, stellar deconvolution and multiscale denoising | Drizzle operates on decoded pixels up to 16 MP per input. Local star reconstruction can leave residuals. The PSF is global. |
| P3 | Solved-panel mosaics, two-point comet tracking, differential photometry CSV and command-line setup replay | Panels need overlapping TAN solutions. Motion is linear in camera coordinates. Photometry uses one comparison star. Each command replays one setup. |

Real telescope sequences, long-session timing and side-by-side image comparisons remain necessary before making parity claims.

### Verification on Windows

The workspace passed formatting, warnings-denied Clippy and the serial test run (1,059 passed, 27 ignored). The [independent FITS check](../tools/astro_interop.py) ran the optimized executable with Astropy 8.0.3. To repeat it, run `python tools/astro_interop.py target/release/rawr.exe` with NumPy and Astropy installed. It creates its own inputs in a temporary directory.

| Check | Observed result |
| --- | --- |
| 12 lights with repeated bright hits and a dark outlier | Robust integration returned 0.010000 at both sites. It preserved a signed sample of −0.003 and a highlight of 1.4. |
| Asinh at 0 and 0.5 | Both master files were byte-identical. The edited sample changed to 0.073954165. Adding stars and starless layers reproduced the edited pixels exactly on this fixture. |
| Two simulated nights with different dust shadows, darks and flat darks | Maximum absolute error was below 0.000000036. A mismatched filter and a missing input each stopped export without modifying existing files. |
| Coordinates and measurements | Master and edited sky coordinates agreed with the input within 0.0000001 pixel. Two panels spanning RA 0° produced a 152 × 96 mosaic with the peak at the predicted pixel. A 1:2 flux ratio yielded 0.75257501 mag in three frames. |
| M13 survey image included in Astropy | The 16-bit image matched the expected scale and row order within 0.000000002. With four artificially shifted copies, 99% of absolute errors in the central 280 × 280 pixels were below 0.000025. This tests registration on one field. |

Three release runs on this Windows machine used synthetic 1024 × 684 previews. Median cached tone edits took 2.30–2.84 ms per render and cached star amount changes took 0.78–1.14 ms. Robust integration of 12 lights took 201–230 ms. These are processing times only. They exclude file decoding, display updates and full-resolution export. To repeat the measurements, run `cargo test --release -p rawr-merge --lib astro:: -- --test-threads=1 --ignored --nocapture`.

## Two findings from the original RAWr release libraries

**1. The FITS header can give the wrong impression about linearity.** With all other controls neutral, I ran a constant 0.01 sample through the Astro renderer and 32-bit FITS writer. Asinh stretch at 0 wrote 0.01000000. At 0.5 it wrote 0.07395416. Both headers were identical and described scene-linear data with no display stretch applied. The nonlinear edit is in the pixels. A downstream editor cannot tell the processing state from this header. A display-only stretch would let users inspect faint signal safely. Add separate **Save linear master** and **Save edited image** actions, with accurate processing history.

The [save path](../crates/rawr-app/src/app/astro/worker.rs) sends the [rendered result](../crates/rawr-merge/src/astro/edit/mod.rs) to a [writer with fixed history](../crates/rawr-decode/src/fits/writer.rs). The probe exercised those library stages directly. It did not automate the UI.

**2. A second hit can defeat bright-transient rejection.** I used 12 aligned, constant RGB exposures of 128 × 96 pixels. The baseline was 0.01, the noise estimate was 0.0002, and rejection was enabled. Each column below represents a different pixel in the same stack.

| Input at one location | Clean | One 0.90 sample | Two 0.90 samples | One zero sample |
| --- | ---: | ---: | ---: | ---: |
| Output | 0.010000 | 0.010000 | **0.158333** | 0.009167 |

[RAWr’s stacker](../crates/rawr-merge/src/astro/stack.rs) holds out one peak while estimating the mean and variance of the rest. The second high sample can skew both. The low sample is outside the current rejection rule. Retain the fast mode for short bursts and offer robust high and low rejection with a map of affected pixels. Validate against real stars and meteor trails before making it the default.

## Capture, calibration and integration

**Partial** means RAWr performs a useful subset of the task. **Missing** means there is no dedicated path in Astro. A specialized tool elsewhere in RAWr only counts when it operates on the required data. Each peer column describes the documented workflow, including any external dependency.

| Task | RAWr today | Siril | PixInsight |
| --- | --- | --- | --- |
| Inspect the sequence | **Partial** · 1:1 original crop, star counts, widths, elongation, streaks, alignment error and flags. No synchronized blink or trend graph. | [Plots][splot] for comparing frame measurements and selecting frames. | [Blink][ppi] with graphs, auto stretch and stabilization, plus [subframe weighting][pwbpp]. |
| Calibrate a color sensor | **Partial** · Camera RAW is calibrated before demosaicing. Bayer FITS is decoded to RGB first. No Astro bad-pixel map or separate flat-dark role. | [Calibration][scal] with master selection, dark optimization and cosmetic correction. | [Calibration before debayering][pcal] and [batch calibration groups][pwbpp]. |
| Combine nights and filters | **Partial** · One set of darks, flats and bias per setup. No per-night master assignment or filter grouping. | [Calibrate sessions separately][sfaq] and register together. Sirilic is an optional helper. | [WeightedBatchPreprocessing (WBPP)][pwbpp] groups by session and filter and can reuse masters. |
| Correct optical distortion during alignment | **Missing** · The existing alignment handles translation, rotation and uniform scale. It requires matching dimensions and orientation. | [Affine, homography and undistortion options][sreg]. | [StarAlignment with distortion models][pcal]. |
| Normalize and weight lights | **Missing** · Frame scores inform selection. Accepted pixel samples get equal weight. No exposure or background matching across lights. | [Normalization and weights][sstack] based on noise, star counts or star width. | [Local normalization and point-spread-function weights][ppre]. |
| Reject artifacts | **Partial** · One bright candidate per pixel. No low-side rejection, rejected-pixel view or coverage map. | [Multiple clipping methods and rejection maps][sstack]. | [Configurable rejection and high/low maps][pclip]. |
| Reconstruct dithered detail | **Missing** · Registered images use bilinear sampling. | [Drizzle including color filter arrays][sdrizzle]. | [DrizzleIntegration including CFA drizzle][pdriz]. |

## Editing and interchange

| Task | RAWr today | Siril | PixInsight |
| --- | --- | --- | --- |
| Inspect faint data without altering it | **Missing** · The Astro asinh control is an edit. No independent automatic screen stretch. | [Auto-stretch display][sfaq], separate [asinh and generalized hyperbolic edits][sstretch]. | [ScreenTransferFunction][pstf] for display and [multiscale adaptive stretching][pindex] for editing. |
| Preserve data on handoff | **Partial** · Uncompressed primary mono, Bayer or RGB FITS input. Output is RGB float FITS or 16-bit Linear DNG. No XISF, mono FITS master output or celestial coordinate metadata. | [Compressed FITS][sfit], [header editing][sheader] and [read-only XISF][sxisf]. | [Native XISF][pindex], [FITS calibration][pcal] and [astrometric solution tools][ppi]. |
| Identify objects and calibrate star color | **Missing** · Relative star matching has no sky coordinates or catalog reference. | [Plate solving][splate], [annotations][sann] and [Gaia spectrophotometric color calibration][sspcc]. | [ImageSolver, AnnotateImage and spectrophotometric color calibration][ppi]. |
| Remove changing sky glow | **Partial** · One automatic per-channel model on the combined image. No editable background sample points or per-exposure correction. | [Polynomial and radial basis models][sbg], including [sequence processing][sfaq]. | [Multiscale gradient correction of normalization references][ppi]. |
| Separate stars from extended objects | **Partial** · Three paintable masks change exposure. They cannot reconstruct a starless image or export the removed stars. | [External StarNet integration][sstar] with [built-in recomposition][sback]. | [Built-in MLStarExtraction][ppi] can also output the removed stars. Its model is distributed separately. |
| Combine mono and narrowband filters | **Missing** · No luminance or filter roles, cross-channel matching, or HOO/SHO palettes. | [RGB composition, luminance and linear matching][scolor] plus [Pixel Math][spixel]. | [Channel processing and PixelMath combinations][pcolor]. |
| Restore optical detail | **Missing in Astro** · RAWr has general photo denoising. Astro lacks stellar point-spread-function estimation for deconvolution. | [PSF estimation and deconvolution][sdeconv] and [noise reduction][sdenoise]. | [PSF-based deconvolution][pdeconv] and [MLDenoise][ppi]. |

## Specialist workflows

| Task | RAWr today | Siril | PixInsight |
| --- | --- | --- | --- |
| Join deep-sky panels | **Missing** · The general panorama tool does not project images onto common celestial coordinates. | [Astrometric mosaics and overlap normalization][smosaic]. | [Astrometric registration and planning][ppi] plus [mosaic merging][pmosaic]. |
| Follow a comet | **Missing** · A painted patch restores a feature from one exposure. It cannot track a moving nucleus across a sequence. | [Comet registration][sreg]. | [Comet alignment and stacking][pcomet]. |
| Measure brightness over time | **Missing** · Quality scores help choose frames. There is no calibrated time series. | [Differential photometry and light curves][sphoto]. | [Aperture photometry and analysis][ppi]. |
| Repeat or automate processing | **Partial** · A saved setup restores order, roles, exclusions, edits and strokes after matching the same files by name and size. No unattended Astro batch pipeline. | [Scripts and Python automation][s14]. | [Reusable process libraries][pver] and [JavaScript tooling][ppi]. |

### What to protect in RAWr

A photographer can choose a foreground reference, correct the sky boundary around trees, adjust the ground separately and paint a meteor back from a source frame. Trails support a range, directional fade and gap reduction. [Siril also makes trails with maximum stacking][sstack]. RAWr’s opportunity is to keep this sequence of decisions in one place. A useful next improvement would be a **1:1 result crop** beside the original, centered on the same star or skyline detail. Today the loupe shows only the original.

### Suggested build order

1. **Protect the master.** Separate display stretch, calibrated integration and edited output. Preserve valid acquisition metadata and record real processing steps. Keep mono data mono. Offer a signed working path because [linear calibration](../crates/rawr-merge/src/astro/calibration/linear.rs) currently floors negative results at zero. Verify that changing the screen stretch leaves master pixels unchanged. Never copy a sky coordinate solution through a geometric change without updating or validating it.
2. **Improve stack quality.** Add normalization, transparent frame weights, high and low clipping, rejection maps and coverage. Include an equal-weight comparison, a blink viewer and the native result crop. Test the 12-frame case, variable haze, dim stars, clipped cores and a meteor a user wants to keep. Process in tiles with cancellation and a memory budget.
3. **Support telescope sessions.** Preserve Bayer FITS samples through calibration. Group by night, sensor settings, exposure and filter, with editable assignments for reusable masters and flat darks. Add bad-pixel correction. Test two nights with different dust patterns and detect a swapped flat. Cache calibrated data so changing an exposure slider never reruns calibration.
4. **Give the image sky coordinates and color.** Solve once, retain a valid World Coordinate System (WCS) solution, then offer object labels and catalog-based color calibration. Add editable gradient samples. Use distortion residuals across the field to guide advanced alignment and mosaics.
5. **Expand selectively.** For color-camera users, prioritize distortion correction, drizzle and optional starless layers. For monochrome rigs, prioritize aligned luminance, RGB and narrowband masters and channel mixing. Comet tracking, scientific photometry and scripting can follow when those workflows have users to test them.

Current practical limits are 512 input files, 64 MP per Astro image and a shared 180 MiB light-preview budget. These limits reinforce the case for tiled processing before large mosaics or enlarged drizzle outputs. Verify changes with the same real datasets across all three tools before making performance or quality claims.

### RAWr implementation references

See the [session limits and roles](../crates/rawr-app/src/app/astro/recipe.rs), [inspection and proxy budget](../crates/rawr-app/src/app/astro/scan.rs), [Bayer FITS decoder](../crates/rawr-decode/src/fits/pixels.rs), [calibration input path](../crates/rawr-merge/src/astro/calibration/loader.rs), [registration and integration](../crates/rawr-app/src/app/astro/integrate.rs), [gradient model](../crates/rawr-merge/src/astro/edit/gradient.rs), [setup and export logic](../crates/rawr-app/src/app/astro/files.rs) and [workflow tests](../crates/rawr-app/src/app/astro/tests.rs).

[sver]: https://siril.org/download/2026-12-17-siril-1-4-6/
[s14]: https://siril.org/download/2025-12-05-siril-1-4-0/
[sfaq]: https://siril.org/faq/
[sstack]: https://siril.readthedocs.io/en/stable/preprocessing/stacking.html
[sreg]: https://siril.readthedocs.io/en/stable/preprocessing/registration.html
[sdrizzle]: https://siril.readthedocs.io/en/stable/preprocessing/drizzle.html
[scal]: https://siril.readthedocs.io/en/stable/preprocessing/calibration.html
[splot]: https://siril.readthedocs.io/en/stable/Plot.html
[sfit]: https://siril.readthedocs.io/en/stable/file-formats/FITS.html
[sxisf]: https://siril.readthedocs.io/en/stable/file-formats/XISF.html
[sheader]: https://siril.readthedocs.io/en/stable/FITS-header.html
[splate]: https://siril.readthedocs.io/en/stable/astrometry/platesolving.html
[sann]: https://siril.readthedocs.io/en/stable/astrometry/annotations.html
[sspcc]: https://siril.readthedocs.io/en/stable/processing/color-calibration/spcc.html
[sbg]: https://siril.readthedocs.io/en/stable/processing/background.html
[scolor]: https://siril.readthedocs.io/en/stable/processing/rgbcomp.html
[spixel]: https://siril.readthedocs.io/en/stable/processing/pixelmath.html
[sstar]: https://siril.readthedocs.io/en/stable/processing/stars/starnet.html
[sback]: https://siril.readthedocs.io/en/stable/processing/stars/star-recomp.html
[sstretch]: https://siril.readthedocs.io/en/stable/processing/stretching.html
[sdenoise]: https://siril.readthedocs.io/en/stable/processing/denoising.html
[sdeconv]: https://siril.readthedocs.io/en/stable/processing/deconvolution.html
[sphoto]: https://siril.readthedocs.io/en/stable/photometry/lightcurves.html
[smosaic]: https://siril.org/tutorials/mosaics/
[pver]: https://pixinsight.net/dev/index.php?articles/pixinsight-1-9-6-build-1727-released.38/
[ppi]: https://pixinsight.net/dev/index.php?articles/pixinsight-1-9-6-build-1723-released.35/
[pindex]: https://pixinsight.net/dev/
[ppre]: https://sh-cosmiccanvas.s3.us-west-2.amazonaws.com/Resources/20231210_PreprocessingOfRawImageDataWithPixInsight.pdf#page=30
[pcal]: https://sh-cosmiccanvas.s3.us-west-2.amazonaws.com/Resources/20231210_PreprocessingOfRawImageDataWithPixInsight.pdf#page=28
[pwbpp]: https://deepskyastro.com/en/articles/stacking-with-pixinsight/
[pstf]: https://pixinsight.com.ar/en/articles/starting-with-pixinsight-18.html
[pclip]: https://www.astroimagetw.com/en/tutorials/rejection/
[pdriz]: https://mypetstars.com/tutorials/pixinsight/processes/drizzleintegration
[pcolor]: https://jonrista.com/the-astrophotographers-guide/pixinsights/narrow-band-combinations-with-pixelmath-hoo/
[pdeconv]: https://chaoticnebula.com/pixinsight-deconvolution/
[pmosaic]: https://feistyphoton.org/astro/downloads/CreatingMosaicsWithPixInsight.pdf#page=1
[pcomet]: https://us.seestar.com/blogs/tutorial/beginner-friendly-comet-stacking-color-calibration-workflow-pixinsight
