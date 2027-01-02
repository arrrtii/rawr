# Astro workspace

Select your exposures in **Library**, then click **Astro** next to **Compose** at the top of the editor. If the bar is hidden, press **F5**. The first time you enter Astro, it brings in your selected still images. You can also start from **Quick Start → Astro**, **Photo tools → Astro workspace…** or **File → Astro workspace…**. Astro reads the originals before Develop or Compose edits.

## Find your tools

1. In the file list, choose **Milky Way**, **Deep Sky** or **Star Trails**. Drop files here or choose **Add lights…**. Add any calibration frames, then click **Inspect frames**.
2. The left panel shows the frames, star quality and alignment. The central canvas switches between **Result**, **Source**, masks and diagnostics. The right panel contains the processing controls. On a smaller display use **Frames** and **Adjust** to switch panels. Very narrow views also have a **Canvas** tab.
3. Use the filters above the adjustments. **Stack** has alignment, drizzle, channel mixing, rejection and weighting. **Edit** has sky adjustments, detail restoration, separation and star layers. **Tools** has plate solving and catalog color. Choose **Deep Sky** and the regular **Stack** method for comet tracking, aperture photometry and WCS mosaics. **All** shows the full list.
4. Choose **Result** to save an image. The top **Export** button opens Astro output choices. Save a separate **setup** to keep your work after quitting.

Switching workspaces keeps your current sequence in memory. Selecting other photos in Library leaves that sequence alone. To append them, return to **Astro → Change files → Add from Library**, then inspect again. To start over, use **Clear list**. Moving or renaming an input in RAWr updates its path and requires a fresh inspection.

| Shortcut in Astro | Action |
| --- | --- |
| Left / right arrow | Inspect the preceding or following light |
| Ctrl/Cmd+Z / Ctrl/Cmd+Shift+Z | Undo or redo a brush stroke |
| Ctrl/Cmd+S | Save the setup after inspection |
| Ctrl/Cmd+E | Open Astro export options |
| Esc | Cancel a point pick, leave a brush or close a 1:1 inspection |
| G / D | Go to Library / Develop |

## Choose a stack

| Mode | Good starting point | What to check |
| --- | --- | --- |
| **Milky Way** | A sequence taken from a fixed tripod with the landscape in view. Pick the best foreground as the reference. | Leave **Align stars** on. Open **Sky** and check the skyline before adjusting **Sky EV** and **Foreground EV** separately. |
| **Deep Sky** | A star field, galaxy or nebula. Start with a sharp light as the reference. A single image also works for separation and stretching. | Check the matched stars under **Frames**. Use **Align stars** on drifting exposures. Turn it off for images already registered to the same pixels. |
| **Star Trails** | At least two fixed-tripod exposures in capture order. The stars move between frames. | Check the order shown. Use **Start frame** and **End frame** to set length, **Fade** to taper either end and **Close gaps** to reduce short breaks. |

Use **Light** for exposures that contain your scene. Set any unrelated files to **Ignore**. Frame numbers refer to the displayed file list. The reference stays in Milky Way and Deep Sky stacks even outside the chosen range. In Star Trails it supplies the foreground, and its stars only contribute inside the range.

## Add calibration frames if you have them

Add **Darks…**, **Flats…**, **Bias…** or **Flat darks…** and check the roles in the file list. Match the camera, sensor mode, dimensions and gain. Match dark exposure to the lights and flat-dark exposure to the flats. Check temperature and optical setup yourself. RAWr does not scale darks to other exposure times.

For multiple nights, choose **Group by metadata** and review the numbers before inspecting. Lights are grouped by capture night (noon to noon), camera, binning, gain, exposure and filter when known. Assign a positive group number to each light. Group **0** shares calibration files across groups. A local set overrides shared files of the same role. Unknown metadata cannot prove a match. If the assignment is ambiguous, set it manually. Calibration groups do not split the final stack by filter. Save separate masters for filters you want to mix later.

RAWr subtracts a dark containing bias, or bias alone when there is no dark. A flat dark takes priority over bias for correcting flats. Camera RAW and Bayer FITS calibration takes place before demosaicing. **Correct bad pixels** uses the dark frames to identify sensor defects. Signed residuals are kept in the linear data.

## Inspect and correct

1. Choose **Inspect frames**. RAWr builds previews in the background. **Stop** returns to the file list.
2. Open **Frames** and choose a light. Click a detail in **Source** to see a 1:1 crop of the original before calibration. Use **Blink** to cycle the included sources. Compare the quality plot, star widths (FWHM), elongation, detected streaks and alignment errors. Click **Result** at the same position for a 1:1 check. A reduced preview requires a fresh native render for this crop. A warning about cloud, focus or streaks is an estimate. A streak can be a meteor.
3. Uncheck poor frames individually or use **Skip flagged**. **Include all** restores them. **Use as reference** changes the frame used for alignment. Review any skipped matches before saving.
4. For a landscape, open **Sky**. White receives the sky treatment and black keeps the reference foreground. Check tree branches, snow and reflections. Correct the automatic boundary with the **Sky** and **Ground** brushes, set a **Manual** horizon with feathering, or choose **All sky**.
5. For Milky Way or Deep Sky, **Reject bright transients** can discard a single unusually bright sample at a pixel with at least three contributing exposures. To recover a meteor, choose its frame under **Frames**, select **Paint from here** and brush over the streak. To remove an aircraft trail, paint from a clean frame instead. The brush copies the same image coordinates, so check nearby stars for doubles.

## Choose how lights are combined

**Fast** keeps the original single-peak rejection and is the default. Choose **Robust** for repeated bright transients and dark outliers. Lower **Sigma** to reject more samples. Robust clipping approximates the distribution with five clusters per pixel. It can remove real stars when alignment or focus changes. In the preview, **High rejection** and **Low rejection** mark the affected areas. **Coverage** shows how many accepted samples support each pixel. These maps describe the preview grid. Turn clipping off to compare the same weighted mean.

- **Normalize lights** estimates transparency from matching stars and adjusts each channel’s sky level. Use similar exposures of the same field.
- **Quality** weights account for noise, focus, elongation, star counts and registration. Check the relative weights in **Frames** with the reference at 1.00. Switch to **Equal** to compare.
- **Correct optical distortion** refines relative alignment when enough well-distributed stars support a better fit. Frames without sufficient evidence use the original similarity transform.

## Adjust the sky

Enable **Auto stretch · screen only** to see faint signal in Result or Source. The same display curve is used for the corresponding 1:1 crop. Neither the screen stretch nor labels are saved into the image.

**Light pollution** reduces the estimated background gradient. To inspect the fit, open **Gradient**. Turn on **Edit samples** in Result or Gradient and click clear sky in several parts of the frame. Use at least three widely separated points away from stars and nebulosity. Right-click a marker to remove it. **Clear samples** restores the automatic model. If the points are unusable or collinear, RAWr uses the automatic fit. Increase it gradually and check faint nebulosity. **Asinh stretch** brings out faint signal. Use **Sensitivity** and the **Stars**, **Nebula** and **Background** views to inspect the three masks. Higher sensitivity includes fainter structures. Refine them with the matching brushes and adjust the three EV sliders. Hold **Alt** to reverse a mask brush. **Undo stroke** and **Redo** work across brush types.

**Detail restoration** offers multiscale denoising and iterative deconvolution. Start with one or two iterations. Use the measured stellar width or enter an FWHM in original pixels. Check for halos at 1:1. **Star amount** blends between a reconstructed starless sky at 0, the edited result at 1 and stronger stars above 1. This is a local reconstruction. Large stars, halos and dense fields can leave artifacts. **Save star layers** exports separate floating-point FITS files. Add the signed stars layer to the starless layer to recover the edited image at amount 1. Keep all other settings unchanged between saves.

## Solve a field and adjust star color

Under **Plate solving**, enter the approximate center in degrees and the original image scale in arcseconds per pixel. Choose **Solve with Gaia CSV…** and supply a local extract covering the field. The required columns are `source_id,ra,dec,phot_g_mean_mag`. Add `name` for labels and `phot_bp_mean_mag,phot_rp_mean_mag` for broadband color, or supply `ref_r,ref_g,ref_b` together for explicit reference colors. Use a focused extract under 32 MiB with at most 65,536 stars. No catalog is downloaded.

Check the matched count, residual and label positions. **Apply catalog color** is available when enough unsaturated RGB stars can be measured. BP−RP gives an approximate broadband correction. This does not model detector or filter response curves. A solved TAN coordinate system is written to the current reference grid on FITS export, with pixel scale adjusted for drizzle. A setup keeps the solution and checks the matched stars when reopened. Changing the reference clears the solve. Star trails and comet tracking omit the solution.

## Finish a faint stack

1. Choose **Astro → Deep Sky**. Add the stack as one light and click **Inspect frames**. For classic 16-bit RGB TIFFs marked by DeepSkyStacker with the English description “Picture saved with settings embedded.”, Astro reads the linear samples directly. It assumes linear sRGB primaries and leaves the embedded adjustment recipe unused. TIFFs with adjustments already applied follow the ordinary photo path.
2. In **Edit**, enable **Deep sky stretch**. This switches to **Result** and turns off screen stretch. The new controls take the place of **Light pollution** and **Asinh stretch**. Turning the option off restores those settings. Keep the screen stretch off to judge the export.
3. Use **Gradient** to inspect the fitted sky. The automatic mesh works well for compact galaxies. If extended nebulosity appears in the model, reduce **Gradient removal** or mark clear sky with **Edit samples**. Use at least three widely separated points forming a triangle. The stretch neutralizes the background even at zero gradient removal.
4. Set **Sky brightness** and increase **Shadow depth** if the darkest lanes turn black. **Faint contrast** changes the slope around the sky brightness. The RGB histogram samples the edited preview before screen stretch and plots counts on a log scale.
5. Inspect a star and a dust lane at **1:1**. Use **Structure** for intermediate-scale contrast. Increase **Fine detail** gradually for smaller knots and dust lanes. It also retains more local contrast in faint sky when **Sky denoise** is active. Check for gritty texture and dark edges around stars at native size. Adjust **Luminance denoise** for grain and **Color denoise** for color speckles. **Warmth**, **Tint** and **Saturation** change the color above the sky background. These controls are for presentation. Use the linear master for measurement.
6. Save a **setup** to retain the edit. Choose **Save 16-bit TIFF** for a full-resolution sRGB image. For a close-up, click a point in **Result** with **Inspect**. Choose **Save 1:1 PNG** to export up to 1280 × 1280 native pixels around the point. **Save detail PNG** samples a smaller area of up to 320 × 320 pixels and enlarges it 2×. Both use the full-resolution edit with screen stretch off.

### Reduce walking noise

If faint streaks run in the same direction across the sky, raise **Walking noise** under **Edit → Deep sky stretch**. Start around 0.5. RAWr estimates the directional pattern in faint sky before stretching and reduces the correction around bright detail. Zero disables it. The linear master stays unchanged.

**Auto direction** looks for a consistent direction across the image. **No clear direction** means RAWr skipped the correction. Click **Result** with the inspection tool to check the full-resolution estimate at **1:1**. The smaller preview can give a different angle. To lock the displayed angle or set it yourself, turn off **Auto direction**. Follow the streaks with **Angle**. Zero is horizontal, positive angles slope down to the right, and negative angles slope up to the right.

Compare a clear patch of sky and a faint arm or filament at 1:1. Reduce the amount if the filament loses contrast. On future captures, random dithering between exposures can prevent a repeating sensor pattern from lining up into streaks during stacking.

### Smooth the background while preserving a galaxy

Raise **Sky denoise** to reduce grain left between stars. It works independently of **Walking noise**. Start around 0.5 and compare at 1:1. The filter reduces its strength around bright stars and diffuse light. Very faint structure can still be mistaken for sky.

Select **Protect detail** in the brush bar and paint over faint outer arms or dust. The **Protected** view shows the painted area in red. Full coverage excludes the pixels from Sky denoise, and the soft edge fades the effect gradually. Hold **Alt** to erase. Choose **Inspect** to hide the overlay and check the result at 1:1. Save a setup to keep the strokes.

Protection applies only to **Sky denoise**. It leaves the star, nebula and background masks alone. Keep **Luminance denoise**, **Walking noise** and **Structure** at their previous values when comparing the effect.

## Deep Sky options

- **2× Drizzle** doubles each dimension using the footprints of aligned, dithered lights. Input must be at most 16 MP and 32,767 pixels per side. Smaller drops can leave gaps. Check the preview’s count of uncovered pixels filled from the reference. This mode supports weighting and normalization with clipping off. Color-camera inputs are already demosaiced.
- **Channel mix** combines selected monochrome FITS masters on the reference grid. Assign RGB or use SHO (S II, Hα, O III) or HOO (Hα, O III, O III). Adjust the channel coefficients and optional luminance. The selected slots determine the inputs independently of the stack range. Use edited export.
- **Comet tracking** uses two clicks on the first and last included lights. Mark the nucleus on each, then enable **Track comet**. The path is straight in sensor coordinates. Strictly ordered timestamps determine intermediate positions when available, otherwise spacing follows light order. Use a short sequence with regular movement. Stars will trail.
- **Aperture photometry** measures a target and comparison star marked on the reference. Set the native aperture radius and linear saturation threshold. **Save photometry CSV** writes differential magnitudes, background-noise uncertainty and status per included light in file order. Timestamps are blank when missing. Check invalid rows and alignments. The uncertainty omits shot noise. Use a stable comparison star in the same filter.
- **Save mosaic FITS** combines overlapping panels with compatible ICRS TAN coordinates and CD matrices. Solve each panel, export it as FITS and reopen those files together. Every included panel needs a solution. The reference sets the output scale and orientation. The mosaic uses the input pixels with overlap matching and feathering. Uncovered pixels are zero. Current stack adjustments are excluded.

## Save and reopen

- **Save setup** writes a separate `.rawrastro` file with the sequence order, roles, reference, exclusions, settings and strokes. Save it before closing if you want to resume. To reopen, select the same input files, including calibration and ignored entries, and choose **Load setup…**. RAWr matches filenames and byte sizes, then restores the saved order.
- Switch to **Result** and wait for the latest preview. **Save linear master** writes a signed 32-bit floating-point FITS after calibration, alignment and integration. It excludes painted frame patches, star color, restoration, mask edits, sky adjustments and asinh stretch. The Milky Way master retains the stationary foreground blend. Use original lights. RAWr rejects known edited FITS as master sources, but cannot detect every previously stretched third-party file.
- **Save edited FITS** includes the appearance edits and painted patches. **Save Linear DNG** encodes the edited result in 16 bits, clips negatives at zero and reports any highlight scaling in EV. Prefer FITS when retaining negative values matters.
- The FITS header distinguishes MASTER and EDITED in `RAWRKIND`. Shared acquisition metadata, contributing light count and processing history are included. A mono result from mono sources stays mono unless edits introduce color. Image exports do not contain the editable setup.
- Every save creates a new file beside the reference. If inputs change after inspection, inspect again before saving.

### Replay a setup from a script

Run the executable with a product, setup file and every original input, including calibration and ignored entries. The order can differ. The setup cannot supply paths. The command writes a unique sibling of the reference and prints its path without updating the Library catalog.

```powershell
.\rawr.exe --astro-batch master .\field_Astro.rawrastro .\light1.fits .\light2.fits .\dark.fits
```

Available products are `master`, `edited`, `dng`, `tiff`, `crop X Y`, `detail X Y`, `stars`, `starless`, `photometry` and `mosaic`. For either PNG, supply the zero-based center in full-resolution output pixels, measured from the top left. The following commands use the same edit for the whole field, a native crop and a magnified view.

```powershell
.\rawr.exe --astro-batch tiff .\field.rawrastro .\stack.tif
.\rawr.exe --astro-batch crop 1024 768 .\field.rawrastro .\stack.tif
.\rawr.exe --astro-batch detail 1024 768 .\field.rawrastro .\stack.tif
```

Each invocation processes one setup. Check the exit status before the next step. A durability warning after publication reports the saved path and a nonzero exit status.

## Limits

Astro accepts up to 512 files including calibration frames, with up to 64 megapixels per image. The preview cache shares a 180 MiB budget across lights, so long sequences have smaller previews. Large robust integrations process horizontal bands with at most 768 MiB of accumulator state per band. Source images, output, masks and calibration data use additional memory. Extra bands reread inputs. Export rereads the originals and recalculates masks at full resolution. Fine edges and faint stars can look different in the saved result.

FITS support covers uncompressed primary images in `.fit`, `.fits` and `.fts` files, including monochrome, recognized Bayer patterns and three-plane RGB. Compressed FITS images and spectral cubes are unsupported.

For quantitative work, check the input scale. RAWr applies `BSCALE` and `BZERO` on read. It then divides integer FITS samples by 255, 65,535 or 4,294,967,295 for 8, 16 or 32 bits respectively. Floating-point samples keep their scale. Use consistent units throughout a stack and set photometry saturation in those working units. Output FITS rows run from top to bottom. RAWr imports compatible ICRS TAN coordinates with a CD matrix. For other coordinate descriptions, solve the field again before exporting it for a mosaic.
