"""Rebuild RAWr's bundled font subsets from local Google Fonts variable TTFs."""

import json
import re
import sys
from pathlib import Path

from fontTools import subset
from fontTools.ttLib import TTCollection, TTFont
from fontTools.varLib.instancer import instantiateVariableFont

LOCALES = Path(__file__).resolve().parent
DESTINATION = LOCALES.parents[2] / "assets" / "fonts"


def subset_font(directory, suffix, codepoints, weight):
    name = "NotoSans" + suffix
    font = TTFont(directory / f"{name}.ttf", recalcTimestamp=False)
    options = subset.Options()
    options.hinting = False
    options.name_IDs += [13, 14]  # Retain license records.
    options.layout_features = []
    subsetter = subset.Subsetter(options=options)
    subsetter.populate(unicodes=codepoints)
    subsetter.subset(font)
    axes = {"wght": weight}
    if suffix in ("", "Armenian", "Georgian"):
        axes["wdth"] = 100
    instantiateVariableFont(font, axes, inplace=True)
    return font


def build(directory, suffix, codepoints):
    font = subset_font(directory, suffix, codepoints, 400)
    font.save(DESTINATION / f"NotoSans{suffix}.ttf")


def build_top_bar(directory):
    # Keep the face order in sync with install_fonts in i18n.rs.
    faces = ["", "Armenian", "Georgian", "JP", "SC", "TC", "KR"]
    scripts = {"hy": "Armenian", "ka": "Georgian", "ja": "JP",
               "zh-Hans": "SC", "zh-Hant": "TC", "ko": "KR"}
    chars = {suffix: set() for suffix in faces}
    labels = [
        "Export", "Export...", "Import Photos...", "  Import Photos...  ", "Auto Tone",
        "Batch AI Denoise ({0})", "Publish ({0})", "Publish All", "{0} selected",
    ]
    chars[""].update("RAWr 0123456789…")
    for path in LOCALES.glob("*.json"):
        messages = json.loads(path.read_text(encoding="utf-8"))
        for key in labels:
            label = key if path.stem == "en" else messages[key]
            chars[scripts.get(path.stem, "")].update(label.replace("{0}", ""))
    collection = TTCollection()
    collection.fonts = [
        subset_font(directory, suffix, set(map(ord, chars[suffix])), 700)
        for suffix in faces
    ]
    collection.save(DESTINATION / "TopBarBold.ttc")


def main(directory):
    registry = (LOCALES.parent / "src" / "i18n.rs").read_text(encoding="utf-8")
    names = "".join(re.findall(r'language!\("[^"]+", "([^"]+)"\)', registry))
    for code, suffix in [("zh-Hans", "SC"), ("zh-Hant", "TC"), ("ko", "KR"), ("ja", "JP")]:
        messages = json.loads((LOCALES / f"{code}.json").read_text(encoding="utf-8"))
        chars = names + "".join(messages.values())
        # egui's built-in fonts omit several symbols used in labels and shortcuts.
        symbols = "↑→↓↔↕⋯▶▼★"
        build(directory, suffix, {ord(c) for c in chars if ord(c) >= 0x2E80} | set(map(ord, symbols)))
    build(directory, "Armenian", range(0x530, 0x590))
    build(directory, "Georgian", [*range(0x10A0, 0x1100), *range(0x1C90, 0x1CC0)])
    build(directory, "", [*range(0xA0, 0x530), *range(0x1E00, 0x2300)])
    build_top_bar(directory)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
