<h1 align="center">
  <img src="assets/icon.png" width="88" height="88" alt=""><br>
  RAWr
</h1>

<p align="center">
  <strong>A free, open-source RAW photo editor for Windows, macOS, and Linux.</strong><br>
  Open a folder, develop your photos, and retouch in layers. No subscription or cloud upload required.
</p>

<p align="center">
  <a href="#download"><strong>Download RAWr</strong></a> ·
  <a href="#quick-tour">Quick tour</a> ·
  <a href="#formats-and-shortcuts">Formats and shortcuts</a> ·
  <a href="CONTRIBUTING.md#building-from-source">Build from source</a>
</p>

![RAWr Develop showing autumn aspens below Mount Moran, with edit history, a color histogram, tone controls, and a filmstrip](assets/screenshots/develop.jpg)

## Download

| Platform | Latest release | Installation |
| --- | --- | --- |
| Windows (x86-64) | [Windows ZIP](https://github.com/arrrtii/rawr/releases/latest/download/rawr-windows-x86_64.zip) | Extract the entire archive and run `rawr.exe`. |
| macOS (Apple Silicon) | [Mac DMG](https://github.com/arrrtii/rawr/releases/latest/download/rawr-macos-arm64.dmg) · [Mac ZIP](https://github.com/arrrtii/rawr/releases/latest/download/rawr-macos-arm64.zip) | Open the disk image or extract the ZIP, then drag **RAWr** to **Applications**. |
| Linux (x86-64) | [Linux tar.gz](https://github.com/arrrtii/rawr/releases/latest/download/rawr-linux-x86_64.tar.gz) | Extract the archive and run `./rawr` inside the extracted folder. |

[All releases](https://github.com/arrrtii/rawr/releases) · [SHA-256 checksums](https://github.com/arrrtii/rawr/releases/latest/download/SHA256SUMS.txt) · [Changelog](CHANGELOG.md)

If you see display glitches, launch RAWr with `--safe-mode`.

### Updates

RAWr checks the public GitHub release feed in the background once a day. It sends no photos, catalog contents or face data. Use **File → Settings → Check for updates** on Windows and Linux or **Help → Check for Updates** on macOS to check manually or turn automatic checks off. A manual check also shows a release you previously skipped.

When a newer stable release is available, review its notes and choose **Later**, **Skip this version** or **Install update**. RAWr checks the package size and SHA-256 digest against GitHub's release metadata before installing. On Windows and Linux, choose a parent folder for a new portable copy. Open the new folder, close the previous copy, launch RAWr there and update any shortcuts. On macOS, open the verified disk image and drag the app to Applications.

## Quick tour

RAWr follows your system language and falls back to English. To change it, click the language code in **Quick Start** or open **File → Settings → Language**. Choose from **50 locales**, including Russian, Ukrainian, Japanese, Korean, and both Simplified and Traditional Chinese. RAWr remembers your choice and switches immediately. Choose **System default** to follow your device again.

On your first launch, **Quick Start** lets you open a photo or folder, import from a card, or try a sample RAW. Press `Esc` to skip it. Reopen it from **More → Quick Start** on Windows and Linux or **Help → Quick Start** on macOS.

Choose **AI Models** to review optional downloads and their estimated sizes. The recommended selection covers RAW denoise, subject masks, and sky masks. Change the selection and click **Download selected** to start. You can close Quick Start and keep editing while the files download. Installed models are skipped on retry.

### Pick your favorites in Library

Select several portraits and open **Photo tools → Follow Subject** beside **Cull bursts**. Choose an eye to compare focus at 100% as the subject moves. The [studio workflow guide](docs/STUDIO_WORKFLOWS.md) also covers Person Sync, Match Look, Perfect Group Photo, Remove from Other Frames and Delivery Check.

Choose **File → Open Folder** to browse a shoot without importing it into a catalog. Press `P` to flag a pick or `1`–`5` to rate a photo. When several frames look alike, use **Compare** (`C`) for two shots or **Survey** (`N`) for a group.

![Library with 12 Grand Teton thumbnails, star ratings, pick flags, two photo stacks, and the metadata inspector](assets/screenshots/library.jpg)

### Compare edits in Develop

Select a photo and press `D`. To try the black-and-white edit below, press `V` and adjust **Contrast** and **Highlights**. Press `Y` and drag the divider across the peaks to compare the edit with the original.

![Develop split view comparing pink sunrise light on the Teton Range with a black-and-white edit](assets/screenshots/before-after.jpg)

Save a snapshot to revisit this version, or press `Ctrl+E` (`Cmd+E` on macOS) to export a copy.

### Refine hair and fur in Develop

Choose **Masks → AI Subject** or **AI Background**. New masks recover edge detail automatically. RAWr follows light and dark strands back to the subject, including whiskers beyond the usual edge radius. To refine a previously saved mask, select it and raise **Recover Detail** under **Components**. Adjust **Edge Radius** to include more of the boundary. Use **Contrast** for a firmer edge, **Shift Edge** to move the boundary, and **Decontaminate** to reduce color spill.

For stray hairs or whiskers, select **Refine Edge Brush** and paint loosely across the strands. **Clear Strokes** removes those brush hints. **Reset** in this component restores the original mask.

For complex edges, choose **AI Matting**. Download ViTMatte Small when prompted (about 104 MB). The model runs locally on overlapping tiles up to a combined 4,096 pixels on the long side. You can pan and zoom during processing. Changing the edit discards the pending result. RAWr saves the matte in its native sidecar. XMP carries the controls and brush hints. Run matting again after recomputing the subject on a different photo.

If the mask covers a gap between hairs, choose **− Exclude** above **AI Matting**. Set **Brush Radius** to cover the gap and click on the visible background between strands. Add a second point for a different shade or click a point again to remove it. Choose **AI Matting** to apply. The circle limits the search for matching background pixels. Hair inside it can retain partial coverage.

With an existing matte, these corrections stay local. Use **Clear** beside the point count and run **AI Matting** again to recompute the full image without those points. Refine Edge Brush strokes also request a full pass.

### Select a distance in Develop

Choose **Masks → AI Depth** and click a peak to select areas at a similar distance. Drag the pin toward the foreground to see the selection move. **Depth Range** widens or narrows the selection around the sampled depth. **Falloff** softens the transition. Press `O` to hide the overlay while you adjust the image.

To move the pin later, select the mask and choose **Depth Point** under **Components**. **Reset** in that component restores the original depth gradient and keeps the local adjustments.

### Build a title card in Compose

In **Compose**, choose **+ Add → Text** once for the title and again for the subtitle. Press `T` and click on the photo to position the selected text layer. Choose **Export PSD** to keep the layers or **Export Flat** for a JPEG, PNG, or TIFF.

![Compose showing a Grand Teton National Park title over reflected peaks, with two text layers above Color Balance, Vibrance, and Curves](assets/screenshots/compose.jpg)

**Your originals stay intact.** RAWr saves Develop edits beside each photo in `.rawr.json` and writes compatible settings to `.xmp`. Compose saves layers in `.rawrcomp`. Keep these sidecar files with your photos when moving or backing up a shoot.

## More tools

| Task | What you can do |
| --- | --- |
| Organize a shoot | Import from a memory card, stack bursts by capture time, and build Smart Collections from ratings and keywords. Group faces in **People** or sync a GPX track in **Map**. |
| Refine light and color | Shape contrast with tone curves, isolate a hue with Point Color, or grade shadows, midtones, and highlights separately. Save alternate edits as virtual copies. |
| Try a different look | Press `Shift+E` in Develop to select an object and replace its color. Use Depth-Aware Atmosphere to place fog behind it. Compare versions in History Branches. |
| Correct lens and perspective issues | Apply lens profiles to correct distortion and vignetting. Use Guided Upright to straighten converging lines. |
| Use local AI | Select a subject or sky, retouch a portrait, denoise a RAW file, or double the resolution. Processing runs on your computer. You can download optional models on demand. |
| Combine photos | Merge bracketed exposures for HDR, stitch a panorama, or use focus stacking to keep a close-up sharp from front to back. |
| Work with a burst | In **Photo tools**, choose Smart RAW Fusion to save a cleaner 16-bit Linear DNG, or Time Brush to paint motion into part of a photo. |
| Process a night sky | Select exposures in Library, then click [**Astro**](docs/ASTRO.md) beside **Compose** to stack nightscapes and deep-sky exposures, build star trails, and edit stars and background separately. |
| Correct sensor dust | Select different scenes from the same camera. Review recurring spots in Sensor Dust Removal before applying corrections. |
| Retouch in layers | Use healing and clone brushes, frequency separation, blend modes, adjustment layers, and content-aware fill. |
| Prepare for delivery | Soft proof with ICC profiles, check for out-of-gamut colors, and queue exports while you keep editing. Create prints, PDF photo books, slideshows, and web galleries. |
| Work across computers | Choose **File → Portable Shoot** to take Smart Previews with you and review returned edits against the originals. |
| Collect approvals | Choose **File → Client Review** to export an offline gallery. Import the client's feedback file and make a collection of approved photos. |

Install `ffmpeg` and `ffprobe` to play and grade video or export slideshows as MP4. USB camera tethering uses `gphoto2`.

## Formats and shortcuts

| File type | Supported formats |
| --- | --- |
| Camera RAW | DNG, Canon CR2/CR3/CRW, Nikon NEF/NRW, Sony ARW, Fujifilm RAF, Olympus ORF, Panasonic RW2, Pentax PEF, Leica RWL, Hasselblad 3FR/FFF, Phase One IIQ, Samsung SRW, Sigma X3F. [All recognized RAW extensions](crates/rawr-decode/src/lib.rs#L33-L37) |
| Standard photos | JPEG, PNG, TIFF, WebP |
| Export | JPEG, Ultra HDR JPEG, PNG, WebP, 8-bit and 16-bit TIFF, HDR TIFF, AVIF, 10-bit HDR AVIF, linear DNG, 16-bit PSD, layered PSD |
| Presets and profiles | `.xmp`, `.lrtemplate`, `.zip` preset packs, `.dcp` camera profiles, `.lcp` lens profiles, `.cube` LUTs |

<details>
<summary><strong>Keyboard shortcuts</strong></summary>

Press `?` in RAWr for the full list. Use `Cmd` in place of `Ctrl` on macOS.

| Shortcut | Action |
| --- | --- |
| `Ctrl+O` / `Ctrl+Shift+O` | Open a photo / folder |
| `G` / `D` / `C` / `N` | Library grid / Develop / Compare / Survey |
| `1`–`5` / `0` | Rate a photo / clear its rating |
| `P` / `X` / `U` | Pick / reject / clear flag |
| `B` | Add to or remove from Quick Collection |
| `R` / `Q` / `W` | Crop and straighten / heal and clone / white balance eyedropper |
| `K` / `M` / `Shift+M` | Brush / linear gradient / radial gradient mask |
| `Shift+E` | Edit Object in Develop |
| `V` / `Y` / `\` | Toggle black and white / split comparison / full before and after |
| `S` / `Shift+S` | Toggle soft proofing / gamut warning |
| `I` / `J` / `O` | Toggle photo info / clipping warnings / mask overlay |
| `F5`–`F8` | Toggle the top bar, filmstrip, left panel, or right panel |
| `Tab` / `Shift+Tab` | Toggle side panels / all panels |
| `L` | Cycle through Lights Out modes |
| `Ctrl+E` | Export from Library or Develop |

</details>

## Contributing

See the [contributing guide](CONTRIBUTING.md) for build instructions, the Rust workspace layout, and tests. The [translation guide](crates/rawr-app/locales/README.md) explains how to improve a translation or add a language. [Report a bug](https://github.com/arrrtii/rawr/issues) or [report a security issue privately](SECURITY.md).

## License and credits

Copyright © 2026 Artur (@arrrtii). RAWr is licensed under the [GNU GPL v3.0 or later](LICENSE). Keep the [copyright and attribution notice](NOTICE) when redistributing RAWr and distribute derivative works under the same license.

Camera and lens calibration data © Lensfun contributors (CC BY-SA 3.0). The photographs in the screenshots come from the [National Park Service’s Grand Teton collection](https://www.nps.gov/grte/learn/photosmultimedia/photogallery.htm).
