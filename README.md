<h1 align="center">
  <img src="assets/icon.png" width="88" height="88" alt=""><br>
  RAWr
</h1>

<p align="center">
  <strong>A free, open-source RAW photo editor for Windows, macOS, and Linux.</strong><br>
  Organize a shoot, develop RAW photos, sculpt light and atmosphere, stack night skies, and retouch in layers—with no subscription or cloud upload required.
</p>

<p align="center">
  <a href="#download"><strong>Download RAWr</strong></a> ·
  <a href="#quick-tour">Quick tour</a> ·
  <a href="#formats-and-shortcuts">Formats and shortcuts</a> ·
  <a href="CONTRIBUTING.md#building-from-source">Build from source</a>
</p>

![RAWr Develop showing golden autumn aspens below the Teton Range, with Presets, Snapshots, History, a live RGB Histogram, Basic controls, and the bottom filmstrip](assets/screenshots/develop.jpg)

## Download

| Platform | Latest release | Installation |
| --- | --- | --- |
| Windows (x86-64) | [Windows ZIP](https://github.com/arrrtii/rawr/releases/latest/download/rawr-windows-x86_64.zip) | Extract the entire archive and run `rawr.exe`. |
| macOS (Apple Silicon) | [Mac DMG](https://github.com/arrrtii/rawr/releases/latest/download/rawr-macos-arm64.dmg) · [Mac ZIP](https://github.com/arrrtii/rawr/releases/latest/download/rawr-macos-arm64.zip) | Signed and Apple notarized. Open the disk image or extract the ZIP, then drag **RAWr** to **Applications**. |
| Linux (x86-64) | [Linux tar.gz](https://github.com/arrrtii/rawr/releases/latest/download/rawr-linux-x86_64.tar.gz) | Extract the archive and run `./rawr` inside the extracted folder. |

[All releases](https://github.com/arrrtii/rawr/releases) · [SHA-256 checksums](https://github.com/arrrtii/rawr/releases/latest/download/SHA256SUMS.txt) · [Changelog](CHANGELOG.md)

If you ever see display glitches, launch RAWr with `--safe-mode`.

### Updates

RAWr can check GitHub once a day for new stable releases without sending any photos or personal data. Open **File → Settings → Check for updates** on Windows and Linux or **Help → Check for Updates** on macOS to check manually or turn automatic checks off. When an update is ready, read what changed right inside RAWr and choose **Later**, **Skip this version**, or **Install update**.

## Quick tour

RAWr follows your system language and includes **50 languages**, including German, French, Spanish, Polish, Ukrainian, Russian, Japanese, Korean, and Simplified and Traditional Chinese. Switch anytime from **Quick Start** or **File → Settings → Language**.

On your first launch, **Quick Start** lets you open a photo or folder, import from a memory card, try a sample RAW, or download optional on-device AI models for RAW denoising, subject and sky masks, portrait retouching, and depth selection. You can close Quick Start and keep editing while models download in the background.

### Organize shoots and cull bursts in Library

Open any folder directly with **File → Open Folder**—no catalog import required. Hold `Space` over any thumbnail for an instant preview, press `P` to pick or `1`–`5` to rate, and undo recent rating or flag changes right from the toolbar. Save favorite search combinations as **Saved filters**, jump back and forward without losing your scroll position, and customize panel layouts with saved workspaces.

When you have a burst of similar shots, open **Cull bursts** to compare frames together and review suggested rejects (nothing is ever deleted). Open **Photo tools** for **Follow Subject** (track an eye or face at 100% across frames), **Perfect Group Photo** (pick the best expression for each person), **Smart RAW Fusion** (merge up to 32 exposures into a cleaner photo), **Time Brush** (paint smooth motion or a clearer background from nearby frames), **Sensor Dust Removal**, **Person Sync**, **Match Look**, and **Shoot Timeline**. See the [studio workflow guide](docs/STUDIO_WORKFLOWS.md) for walkthroughs.

![RAWr Library showing a Grand Teton shoot with photo stacks, star ratings, pick flags, Saved filters, Cull bursts, Photo tools, and the Quick Develop and Metadata inspector](assets/screenshots/library.jpg)

### Develop with Before / After and History Branches

Press `D` to open a photo in **Develop**. Shape exposure, tone curves, color grading, and black-and-white mixes in real time, then press `Y` and drag the divider to compare your edit against the original.

Pin your favorite adjustment groups, filter to modified controls only, or preview any section without its edits. Open **History Branches** to explore different looks from any earlier editing step, compare branches side-by-side, copy selected adjustments between them, and preview selective undo before applying. You can also inspect which edits influence any pixel with **Pixel Inspector**, check over-smoothed skin or bright eyes with **Natural Retouching Guard**, or let **Personal Editing Profiles** learn from your past edits to suggest a starting point for new shots.

![RAWr Develop split comparison showing pink sunrise light on the Grand Teton on the left and a high-contrast black-and-white edit on the right](assets/screenshots/before-after.jpg)

### Sculpt light and atmosphere in 3D

**3D Relighting** lets you place up to six virtual lights directly on a photo—starting from **Window**, **Softbox**, **Rim**, or **Golden Hour**—and drag their position and direction handles while adjusting intensity, warmth, distance, and softness. Use **Map existing light** to sample areas lit by different light sources and balance mixed lighting with editable masks.

![RAWr 3D Relighting showing two interactive virtual lights placed over a snow-capped mountain peak in twilight clouds, with live light controls on the right](assets/screenshots/relight.jpg)

**Depth-Aware Atmosphere** adds morning fog, atmospheric perspective, sunset glow, soft light diffusion, or volumetric light rays at the exact distance you choose—keeping foreground subjects crisp and creating editable Develop masks you can refine further.

![RAWr Depth-Aware Atmosphere adding warm golden mist and light rays behind foreground pine trees along Cottonwood Creek, with interactive Fog Start and Sun handles](assets/screenshots/atmosphere.jpg)

### Select hair, depth, and objects with precision

- **Hair, fur, and delicate edges** — AI Subject and AI Background masks recover fine strands and whiskers automatically. Brush across tricky edges with **Refine Edge Brush**, reduce color spill, and mark small gaps between hairs to reveal the background cleanly.
- **Depth selections** — Choose **Masks → AI Depth** and click anywhere to select everything at a similar distance. Drag the pin forward or back through the scene and adjust the depth range and falloff.
- **Edit Object (`Shift+E`)** — Click an object to select and adjust it directly, or replace its color using a swatch, another part of the photo, or a reference image.
- **Linked masks, Color Anchors, and AI Mask Inspector** — Reuse one selection across multiple adjustment layers, protect important colors such as skin tones or product colors while grading, and inspect masks against different backgrounds to fix trouble spots quickly.

### Process night skies in the Astro workspace

Select your night-sky exposures and click [**Astro**](docs/ASTRO.md) beside **Compose** to process **Milky Way** nightscapes, **Deep Sky** nebulae and galaxies, or **Star Trails**. Review individual frames, exclude soft or cloudy shots, align stars, and blend a sharp stationary foreground with an aligned night sky.

Edit stars, nebulae, and sky background independently, reduce light pollution, paint over delicate galaxy arms and dust lanes to protect them while smoothing the background, track comets, assemble sky mosaics, or measure star brightness—then save your setup to pick up later or export a linear master or finished image.

![RAWr Astro workspace showing a Deep Sky stack of the Orion Nebula with frame inspection scores on the left and Stacking, Sky, and Star Separation controls on the right](assets/screenshots/astro.jpg)

### Retouch and design in Compose

Switch to **Compose** for full non-destructive layer editing. Stack adjustment layers, text, shapes, healing and clone brushes, frequency separation, and blend modes—or link a layer mask directly to a Develop selection so it updates automatically when you refine the mask. Press `I` for the **Magnifying Eyedropper**, arrange the toolbar in your preferred order, and export either a flat image or a layered PSD.

![RAWr Compose showing a Grand Teton National Park title over reflected mountain peaks at sunset, with text and adjustment layers in the right inspector](assets/screenshots/compose.jpg)

### Deliver faster with Multi-Crop, Client Review, and Portable Shoot

- **Intelligent Multi-Crop** — Export landscape, portrait, square, and custom aspect ratios in a single batch. RAWr frames your subject automatically, and you can move a shared focal point or fine-tune individual crops right inside the Export dialog.
- **Delivery Check** — Review potential soft focus, closed eyes, clipped highlights, color drift, duplicates, and unfinished edits before exporting a shoot.
- **Client Review** — Export an offline proofing gallery where clients can favorite images, leave pinpoint comments, request changes, and approve finals—then import their feedback back into RAWr and send focused revision rounds.
- **Portable Shoot** — Take Smart Previews, edits, masks, ratings, and Compose layers to another computer, then review and merge returned edits back onto your originals.

![RAWr Export dialog with Intelligent Multi-Crop active, displaying linked 16:9, 4:5, 1:1, and 9:16 crop frames around the Teton peaks](assets/screenshots/multi-crop.jpg)

**Your originals stay untouched.** RAWr saves Develop edits beside each photo in `.rawr.json` (plus compatible `.xmp` settings) and Compose layers in `.rawrcomp`. Keep these sidecar files alongside your photos when moving or backing up a shoot.

## More tools

| Task | What you can do |
| --- | --- |
| Organize a large archive | Import from memory cards, auto-stack bursts by capture time, build Smart Collections, group faces in **People**, and sync GPS tracks in **Map**. |
| Correct lens and perspective issues | Apply camera and lens profiles for distortion and vignetting, or straighten converging architectural lines with Guided Upright. |
| Combine exposures | Merge bracketed shots for HDR, stitch panoramas, or use focus stacking for front-to-back sharpness. |
| Work with local AI | Denoise RAW files, double image resolution, retouch portraits, or fill distractions—everything runs locally on your computer with optional on-demand downloads. |
| Proof, print, and present | Soft proof with ICC profiles, highlight out-of-gamut colors, queue exports in the background, and create prints, PDF photo books, slideshows, and web galleries. |
| Sync edits cleanly | Compare existing edits with proposed changes before syncing across a selection, and undo the latest sync without losing newer adjustments. |

Install `ffmpeg` and `ffprobe` to play and color-grade video or export MP4 slideshows. USB camera tethering uses `gphoto2`.

## Formats and shortcuts

| File type | Supported formats |
| --- | --- |
| Camera RAW | DNG, Canon CR2/CR3/CRW, Nikon NEF/NRW, Sony ARW, Fujifilm RAF, Olympus ORF, Panasonic RW2, Pentax PEF, Leica RWL, Hasselblad 3FR/FFF, Phase One IIQ, Samsung SRW, Sigma X3F. [All recognized RAW extensions](crates/rawr-decode/src/lib.rs#L52-L56) |
| Standard & astro photos | JPEG, PNG, TIFF, WebP, FITS |
| Export | JPEG, Ultra HDR JPEG, PNG, WebP, 8-bit and 16-bit TIFF, HDR TIFF, AVIF, 10-bit HDR AVIF, Linear DNG, FITS, 16-bit PSD, layered PSD |
| Presets and profiles | `.xmp`, `.lrtemplate`, `.zip` preset packs, `.dcp` camera profiles, `.lcp` lens profiles, `.cube` LUTs |

<details>
<summary><strong>Keyboard shortcuts</strong></summary>

Press `?` in RAWr for the full list. Use `Cmd` in place of `Ctrl` on macOS.

| Shortcut | Action |
| --- | --- |
| `Ctrl+O` / `Ctrl+Shift+O` | Open a photo / folder |
| `G` / `D` / `C` / `N` | Library grid / Develop / Compare / Survey |
| `Space` (hold in Library) | Quick preview over any thumbnail |
| `Alt+Left` / `Alt+Right` | Navigate back / forward in Library |
| `1`–`5` / `0` | Rate a photo / clear its rating |
| `P` / `X` / `U` | Pick / reject / clear flag |
| `B` | Add to or remove from Quick Collection |
| `R` / `Q` / `W` | Crop and straighten / heal and clone / white balance eyedropper |
| `K` / `M` / `Shift+M` | Brush / linear gradient / radial gradient mask |
| `Shift+E` | Edit Object in Develop |
| `I` | Toggle photo info (Develop) / Magnifying Eyedropper (Compose) |
| `V` / `Y` / `\` | Toggle black and white / split comparison / full before and after |
| `S` / `Shift+S` | Toggle soft proofing / gamut warning |
| `J` / `O` | Toggle clipping warnings / mask overlay |
| `F5`–`F8` | Toggle the top bar, filmstrip, left panel, or right panel |
| `Tab` / `Shift+Tab` | Toggle side panels / all panels |
| `L` | Cycle through Lights Out modes |
| `Ctrl+E` | Export from Library, Develop, or Astro |

</details>

## Contributing

See the [contributing guide](CONTRIBUTING.md) for build instructions, the Rust workspace layout, and tests. The [translation guide](crates/rawr-app/locales/README.md) explains how to improve a translation or add a language. [Report a bug](https://github.com/arrrtii/rawr/issues) or [report a security issue privately](SECURITY.md).

## License and credits

Copyright © 2026 Artur (@arrrtii). RAWr is licensed under the [GNU GPL v3.0 or later](LICENSE). Keep the [copyright and attribution notice](NOTICE) when redistributing RAWr and distribute derivative works under the same license.

Camera and lens calibration data © Lensfun contributors (CC BY-SA 3.0). Landscape photographs in the screenshots are public-domain images from the [National Park Service’s Grand Teton collection](https://www.nps.gov/grte/learn/photosmultimedia/photogallery.htm); the Orion Nebula photograph in the Astro screenshot is a public-domain mosaic from the [NASA/ESA Hubble Space Telescope](https://science.nasa.gov/mission/hubble/).
