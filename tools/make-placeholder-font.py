"""Generate the blank placeholder font the text stack shapes inline icons with.

Sixteen empty glyphs in the Unicode Private Use Area (U+E000..U+E00F). Each glyph
is 1 em wide with no outline, so a span sized to the icon reserves exactly the
icon's width and height while the text engine treats it as an ordinary character.
`crates/colina-text/src/faces.rs` compiles the output in; the file is not rebuilt
at build time.

Usage: uv run --no-project --with fonttools python tools/make-placeholder-font.py assets/fonts/colina-placeholder.ttf
fonttools is a maintainers' tool only; it never enters artifacts.

The output is byte-reproducible for one fonttools version; regenerate only when
the glyph set changes, and commit the result with the change.
"""

import sys

from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen

UNITS_PER_EM = 1000
# The box spans exactly 1 em: 0.8 em above the baseline, 0.2 em below it.
ASCENT = 800
DESCENT = 200
FIRST_CODE = 0xE000
COUNT = 16
FAMILY = "colina-placeholder"


# Seconds from 1904-01-01 to 2026-01-01: a fixed, recent `head` timestamp keeps
# regeneration byte-reproducible and stops loaders warning about the epoch default.
FIXED_TIMESTAMP = 3850070400


def main(out_path):
    # Glyph 0 is the missing-glyph slot by convention, so it must be `.notdef`: a
    # placeholder on glyph 0 reads as "no glyph" and makes the shaper fall back.
    placeholders = ["placeholder{:02d}".format(index) for index in range(COUNT)]
    names = [".notdef"] + placeholders
    codes = [FIRST_CODE + index for index in range(COUNT)]

    builder = FontBuilder(UNITS_PER_EM, isTTF=True)
    builder.setupGlyphOrder(names)
    builder.setupCharacterMap({code: name for code, name in zip(codes, placeholders)})
    pen = TTGlyphPen(None)
    empty = pen.glyph()
    builder.setupGlyf({name: empty for name in names})
    builder.setupHorizontalMetrics({name: (UNITS_PER_EM, 0) for name in names})
    builder.setupHorizontalHeader(ascent=ASCENT, descent=-DESCENT)
    builder.setupHead()
    builder.font["head"].created = FIXED_TIMESTAMP
    builder.font["head"].modified = FIXED_TIMESTAMP
    builder.setupNameTable(
        {
            "familyName": FAMILY,
            "styleName": "Regular",
            "uniqueFontIdentifier": FAMILY + " Regular",
            "fullName": FAMILY + " Regular",
            "psName": FAMILY + "-Regular",
        }
    )
    builder.setupOS2(
        sTypoAscender=ASCENT,
        sTypoDescender=-DESCENT,
        sTypoLineGap=0,
        usWinAscent=ASCENT,
        usWinDescent=DESCENT,
    )
    builder.setupPost()
    builder.save(out_path)
    print("wrote", out_path, "with", COUNT, "blank glyphs at U+{:04X}..U+{:04X}".format(codes[0], codes[-1]))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: make-placeholder-font.py <output.ttf>")
    main(sys.argv[1])
