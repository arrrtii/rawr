# RAWr interface translations

RAWr embeds the catalogs at build time and parses each one on first use. Open
**File → Settings → Language** (or click the language code in **Quick Start**)
to pick from a list of languages in their own scripts.
**System default** follows the operating system's preferred languages. English is
the fallback for unsupported languages and missing messages.

## Editing the interface

- Use `tr("Import Photos...")` for text and `tr_format!("History ({0}/{1})", current, total)` for messages with values. Format precision and units in Rust where needed. Translate whole sentences so each language can put its arguments in the right order.
- Add the exact English message to `en.json` and a translation under that key in every other catalog. Preserve numbered arguments, keyboard shortcuts, file extensions and literal filename tokens such as `{seq:04}`. Choose wording that works for all counts when a message has a variable quantity.
- Translate built-in descriptions, effect labels and processing details. Keep technical names such as ONNX, MobileSAM, Lanczos3 and sRGB in their original spelling. Use `engine_label` when displaying processing metadata so the stored backend stays unchanged.
- Keep widget identifiers, serialized values, filenames, user-entered names and shortcut bindings stable. Translate their display labels at the point of use.
- To add a locale, add a UTF-8 JSON object named after its language tag, register its native name in `../src/i18n.rs` and update the registry length. Check regional and script matching in `lookup`.
- Run `cargo test --locked -p rawr-app -p rawr-platform`. The tests cover catalog keys, placeholders, bundled glyphs, language selection, persistence, and workspace navigation. Review the translation in the editor, including narrow windows, before release.

## Updating fonts

The app builds and runs offline with the subsets in `assets/fonts`. If new text
needs additional glyphs, use Python with fontTools (tested with 4.69.1) to
regenerate the subsets. The originals are variable TTFs from the
[Google Fonts repository](https://github.com/google/fonts/tree/main/ofl).

| Source under `ofl/` | Local input filename |
| --- | --- |
| `notosans/NotoSans[wdth,wght].ttf` | `NotoSans.ttf` |
| `notosansarmenian/NotoSansArmenian[wdth,wght].ttf` | `NotoSansArmenian.ttf` |
| `notosansgeorgian/NotoSansGeorgian[wdth,wght].ttf` | `NotoSansGeorgian.ttf` |
| `notosansjp/NotoSansJP[wght].ttf` | `NotoSansJP.ttf` |
| `notosanssc/NotoSansSC[wght].ttf` | `NotoSansSC.ttf` |
| `notosanstc/NotoSansTC[wght].ttf` | `NotoSansTC.ttf` |
| `notosanskr/NotoSansKR[wght].ttf` | `NotoSansKR.ttf` |

From the repository root, run `python crates/rawr-app/locales/subset_fonts.py <input-directory>`.
The script also builds `TopBarBold.ttc` from the RAWr wordmark and the translated
top bar and Library action labels. Rebuild it when a label adds a new character.
The localized layout test checks that the bold faces cover every translation.
Keep the copyright and license notices in `assets/fonts/OFL.txt` and `NOTICE`
in sync with the sources. Rerun the catalog tests after regeneration.
