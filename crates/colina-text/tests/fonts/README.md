# Text fixture font

`Latin-subset.ttf` is a Roboto Medium subset, checked in only so the text
tests shape and rasterize real glyphs. Production hosts load fonts as project
data; nothing here is compiled into the engine.

| File | Source | License | Subset |
|---|---|---|---|
| `Latin-subset.ttf` | Roboto Medium | Apache-2.0 (`LICENSE-Apache-2.0.txt`) | `U+0020-007E`, `U+00A0-00FF`, `U+2013-2014`, `U+2018-2019`, `U+201C-201D`, `U+2026`, `U+2030`, layout features kept |

Generated with `fonttools`' `pyftsubset` from the upstream font; the subset
stays sfnt (TTF), which is what `fontdb` reads. Tests take the bytes with
`include_bytes!`, never a path.
