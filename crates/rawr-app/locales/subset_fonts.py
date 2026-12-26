"""Rebuild RAWr's bundled font subsets from local Google Fonts variable TTFs."""

import json
import re
import sys
from pathlib import Path

from fontTools import subset
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

LOCALES = Path(__file__).resolve().parent
DESTINATION = LOCALES.parents[2] / "assets" / "fonts"


def build(directory, suffix, codepoints):
    name = "NotoSans" + suffix
    font = TTFont(directory / f"{name}.ttf", recalcTimestamp=False)
    options = subset.Options()
    options.hinting = False
    options.name_IDs += [13, 14]  # Retain license records.
    options.layout_features = []
    subsetter = subset.Subsetter(options=options)
    subsetter.populate(unicodes=codepoints)
    subsetter.subset(font)
    axes = {"wght": 400}
    if suffix in ("", "Armenian", "Georgian"):
        axes["wdth"] = 100
    instantiateVariableFont(font, axes, inplace=True)
    font.save(DESTINATION / f"{name}.ttf")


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


if __name__ == "__main__":
    main(Path(sys.argv[1]))
