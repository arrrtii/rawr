# Changelog

All notable changes to **RAWr** will be documented in this file.

## [0.3.0] - 2027-01-02

RAWr gains a dedicated astrophotography workspace, creative relighting tools, more precise masking and new ways to manage a shoot from the first selection to client approval.

### Develop & Masking

- **Edit Object** — Press `Shift+E` to select an object and adjust it directly. Replace its color using a swatch, another area of the photo or a reference image.
- **Finer hair and fur selections** — Recover delicate strands and whiskers, brush over troublesome edges, reduce color spill and remove unwanted background between hairs.
- **Depth selections** — Click an area to select everything at a similar distance. Drag the selection through the scene and adjust how softly it fades.
- **Linked masks** — Reuse a selection with different adjustments, combine existing masks and protect selected areas from color grading.
- **AI Mask Inspector** — Check selections against different backgrounds, step through suggested problem areas and brush in corrections.
- **Color Anchors** — Protect important colors, such as skin tones or product colors, while adjusting the rest of the photo.
- **History Branches** — Try different looks from any earlier editing step, compare versions, copy selected adjustments between them and preview selective undo.
- **Personal editing profiles** — Let RAWr learn from your previous edits and suggest adjustments for new photos. Preview the results and choose how strongly to apply them.

### Relighting & Atmosphere

- **3D Relighting** — Place up to six lights directly on a photo. Start with Window, Softbox, Rim or Golden Hour, then adjust direction, distance, softness, warmth and intensity.
- **Map existing light** — Sample areas lit by different sources and create editable masks to balance mixed lighting or adjust shadows.
- **Depth-Aware Atmosphere** — Add morning fog, sunset glow or rays of light at different distances in the scene. Fine-tune the result with editable masks.

### Photo Tools & Bursts

- **Cull Bursts** — Compare similar frames, inspect details together and pick your favorites. Review suggested rejects before applying flags. No photos are deleted.
- **Follow Subject** — Keep a face, eye or chosen detail aligned across photos and compare focus at 100%.
- **Smart RAW Fusion** — Combine up to 32 exposures of the same scene into a cleaner image and save it as a new Linear DNG.
- **Time Brush** — Paint smooth motion, light trails, a frozen moment or a clearer background using different frames from a burst. Continue editing the results in Compose.
- **Perfect Group Photo** — Compare expressions and choose the best face for each person across a burst.
- **Recover Detail from Nearby Frames** — Borrow a sharper detail from another shot and add it as an editable layer.
- **Remove from Other Frames** — Replace an unwanted distraction with a clear view of the background from another photo.
- **Sensor Dust Removal** — Find recurring dust spots and hot pixels across different scenes, review suggested corrections and save a dust map for the camera.
- **Person Sync** — Carry portrait adjustments and painted corrections across photos of the same person. Review face matches before applying.
- **Match Look** — Bring a selection of photos closer to a reference image in brightness, color and tone.
- **Shoot Timeline** — Set key photos throughout a shoot and gradually blend adjustments between them as the lighting changes.

### Astro Workspace

- **Milky Way, Deep Sky and Star Trails** — Open Astro beside Compose to process nightscapes, galaxies, nebulae and star trails.
- Inspect individual exposures, compare star quality, exclude unsuitable frames and align the remaining shots.
- Combine a sharp, stationary foreground with an aligned night sky and adjust their exposure separately.
- Edit stars, nebulae and background independently. Reduce light pollution, reveal faint detail and smooth distracting noise.
- Paint over delicate galaxy arms and dust lanes to protect them while cleaning up the surrounding sky.
- Track a comet across exposures, combine overlapping sky images into a mosaic or measure changes in a star’s brightness.
- Save your setup to resume later, keep a separate master image and export finished photos or close-up details.

### Library & Studio Workspaces

- **Quick previews** — Hold `Space` over a thumbnail for a larger view, then release to return to your selection.
- **Easier navigation** — Go back and forward between folders, collections and filters without losing your place in the grid.
- **Saved filters** — Reuse favorite searches across folders and remove individual filters with a click.
- **Custom workspaces** — Choose Culling, Editing, Retouching or Presentation, or arrange the panels yourself and save a named layout.
- **Appearance controls** — Customize the canvas shade, selection color and spacing. Resize panels, float the inspector and restore your preferred workspace at startup.
- **Portable Shoot** — Take Smart Previews, edits, masks, ratings and embedded Compose layers to another computer. Review returned edits and resolve conflicting changes before applying them.
- **Sync Edits** — Compare existing edits with proposed changes before applying them across a selection. Undo the latest sync while preserving subsequent edits.

### Compose

- **Live Develop masks** — Link a layer mask to a Develop selection so it follows subsequent changes, or detach it to keep its current appearance.
- **Magnifying Eyedropper** — Press `I` to inspect and sample colors precisely, copy color codes or open the color picker beside the sample.
- **Customizable toolbar** — Reorder tools, show or hide their names and hold a shortcut to switch tools temporarily.
- **Layer controls** — Switch directly between Layer, Layer Mask and Quick Mask. Scroll through layers and their properties independently.

### Export & Client Review

- **Intelligent Multi-Crop** — Export landscape, portrait, square and custom aspect ratios in one batch. Move a shared focal point or adjust individual crops separately.
- **Client Review** — Share an offline proofing gallery where clients can choose favorites, mark specific areas, request changes and approve photos.
- Import feedback into RAWr, create a collection of approved photos and send another review round containing only the images that need revisions.
- **Delivery Check** — Review possible focus issues, blinks, clipped highlights, inconsistent colors, duplicates and unfinished edits before export.

### Updates & Polish

- **In-app updates** — Check for new releases, read what’s changed and choose whether to install now, wait or skip a version. Automatic daily checks can be disabled.
- **Pixel Inspector** — Select a pixel in Develop or Compose to see which adjustments or layers affect its appearance most.
- **Adaptive Before / After** — Compare individual adjustment groups with a movable divider and magnified detail view.
- **Natural Retouching Guard** — Review areas that may have lost too much texture or where eyes and teeth appear unusually bright.
- **More flexible Develop controls** — Pin favorite adjustments, show only modified settings, drag slider labels to change values and temporarily preview an adjustment group without its edits.
- **Batch undo** — Undo recent rating and flag changes directly from the Library.

## [0.1.0] - 2026-12-26

Initial public release of **RAWr** for Windows (`x86_64`), macOS (`arm64`), and Linux (`x86_64`).

### Highlights
- **Folder-First Photo Library**: Instant folder browsing, SQLite-backed indexing, ratings/flags/color labels, Albums, Smart Collections, Quick Collection, Stacks, Auto-Stack, Hierarchical Keywords, Metadata Presets, Painter tool, Batch Rename, Smart Previews, SD-Card Import Wizard, Compare, Survey, and People face clustering.
- **Non-Destructive RAW Develop Engine**: 29 camera RAW formats, Tone & Color controls, interactive 5-zone Histogram & click-to-type numeric entry, Tone Curves, 8-band HSL, Point Color, 3-Way Color Grading, Camera Calibration, `.dcp` profiles & `.cube` 3D LUTs, Lens Corrections & Upright perspective, Lens Blur, Snapshots, Virtual Copies, HDR Merge, Panorama Stitch, and Focus Stacking.
- **Compose Pixel & Layer Studio**: Multi-layer compositing with 16 blend modes, Layer Groups, Layer Styles, Blend-If, 15 Adjustment Layers, Smart Filters, Frequency Separation, 19 retouching/selection/vector/type tools, AI Sky Replacement, Content-Aware Fill, and multi-layer PSD round-trip support.
- **100% Local Offline AI**: RAW-native AI Denoise, 2x Super Resolution, semantic AI Masking (Subject, Sky, Background, Depth, interactive Object refinement, Landscape categories, 12 People parts with per-person selection), Adaptive Portrait suites, Skin Smoothing, Auto Blemishes, Reflection Removal, Background People Removal, and local face clustering.
- **HDR, Color Management & Studio Modules**: HDR Edit Mode, native macOS XDR/EDR reference display, Display ICC & Soft Proofing with Out-of-Gamut Warning, Map with GPS/GPX geotagging, Print & Book PDF layouts, Slideshow, Video grading (`ffmpeg`), USB Camera Tethering (`gphoto2`), Publish Folders, Static HTML Web Galleries, and background Export Queue (`JPEG`, `UltraHDR JPEG`, `PNG`, `TIFF`, `10-bit AVIF`, `WebP`, `Linear DNG`, `PSD`).
