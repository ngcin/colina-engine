#!/usr/bin/env python3
"""Generate the tilemap rendering fixtures under the engine test fixtures.

Writes five files beside each other: the scene `tiles.scene` with hand-written
RLE cells, a procedural 4 x 4 tile sheet `tiles.png` with its sidecar
`tiles.png.meta`, and the `tiles.tileset` binding that sheet with its sidecar
`tiles.tileset.meta`. GUIDs are fixed UUID v7 strings. The PNG uses filter 0 on
every row and an uncompressed zlib stream, so its bytes do not depend on the
local zlib build. The scene's cells are authored as explicit row bands and
placements and encoded to the canonical RLE form.

Run from anywhere:

    python3 tools/make-tile-fixtures.py
    python3 tools/make-tile-fixtures.py --check

`--check` compares every generated file with its bytes on disk and exits 0
only when all five match; a missing or differing file is listed on stderr and
exits 1.
"""

import json
import struct
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "crates" / "colina-engine" / "tests" / "fixtures"

TEXTURE_GUID = "0193c0de-0000-7000-8000-00000000a101"
TILESET_GUID = "0193c0de-0000-7000-8000-00000000a102"

TILE = 16
COLUMNS = 4
ROWS = 4
MAP_WIDTH = 32
MAP_HEIGHT = 16

# One tile key per map row: 1 + (row << 8 | col) over the 4 x 4 sheet, so every
# authored cell resolves to a real atlas region.
GROUND_KEYS = [
    1, 2, 3, 4,
    257, 258, 259, 260,
    513, 514, 515, 516,
    769, 770, 771, 772,
]

# Sparse Decor cells: (col, row, tile key), covering both 16-cell chunks.
DECOR_PLACEMENTS = [
    (0, 0, 260),
    (5, 2, 516),
    (12, 5, 772),
    (15, 15, 4),
    (16, 0, 258),
    (21, 4, 514),
    (27, 9, 770),
    (31, 15, 2),
]


def encode_rle(values):
    runs = []
    index = 0
    while index < len(values):
        value = values[index]
        count = 1
        while index + count < len(values) and values[index + count] == value:
            count += 1
        runs.append(str(value) if count == 1 else f"{count}x{value}")
        index += count
    return ";".join(runs)


def ground_cells():
    cells = []
    for row in range(MAP_HEIGHT):
        cells.extend([GROUND_KEYS[row]] * MAP_WIDTH)
    return cells


def decor_cells():
    cells = [0] * (MAP_WIDTH * MAP_HEIGHT)
    for col, row, key in DECOR_PLACEMENTS:
        cells[row * MAP_WIDTH + col] = key
    return cells


def scene_text():
    nodes = [
        {
            "id": 1,
            "parent": None,
            "order": 0,
            "name": "Map",
            "components": {
                "Transform": {"translation": [0, 0]},
                "Tilemap": {
                    "width": MAP_WIDTH,
                    "height": MAP_HEIGHT,
                    "tile_size": TILE,
                },
            },
        },
        {
            "id": 2,
            "parent": 1,
            "order": 0,
            "name": "Ground",
            "cells": encode_rle(ground_cells()),
            "components": {
                "Transform": {"translation": [0, 0]},
                "RenderOrder": {"layer": 0, "z": 0, "y_sort": False},
                "TileLayer": {"tileset": TILESET_GUID, "collision": True},
            },
        },
        {
            "id": 3,
            "parent": 1,
            "order": 1,
            "name": "Decor",
            "cells": encode_rle(decor_cells()),
            "components": {
                "Transform": {"translation": [0, 0]},
                "RenderOrder": {"layer": 0, "z": 1, "y_sort": False},
                "TileLayer": {"tileset": TILESET_GUID, "collision": False},
            },
        },
    ]
    document = {
        "format": "colina",
        "version": 1,
        "kind": "scene",
        "next_local_id": 4,
        "nodes": nodes,
    }
    return json.dumps(document, indent=2) + "\n"


def texture_meta_text():
    document = {
        "format": "colina",
        "version": 1,
        "guid": TEXTURE_GUID,
        "kind": "texture",
        "import": {
            "filter": "nearest",
            "atlas": {"columns": COLUMNS, "rows": ROWS},
        },
    }
    return json.dumps(document, indent=2) + "\n"


def tileset_text():
    document = {
        "format": "colina",
        "version": 1,
        "kind": "tileset",
        "tile_size": [TILE, TILE],
        "sources": [{"texture": TEXTURE_GUID, "solid": [[3, 0], [0, 3]]}],
        "terrains": [],
    }
    return json.dumps(document, indent=2) + "\n"


def tileset_meta_text():
    document = {
        "format": "colina",
        "version": 1,
        "guid": TILESET_GUID,
        "kind": "tileset",
    }
    return json.dumps(document, indent=2) + "\n"


def tile_pixel(index, local_x, local_y):
    """One opaque pixel of tile `index`: a border two pixels wide around a
    shade derived from the tile's row and column."""
    shade = (index * 37 + 40) % 256
    green = (index * 73 + 60) % 256
    blue = (index * 109 + 80) % 256
    if local_x < 2 or local_y < 2 or local_x >= TILE - 2 or local_y >= TILE - 2:
        return (shade // 2, green // 2, blue // 2, 0xFF)
    if (local_x + local_y) % 4 == 0:
        return (
            min(255, shade + 40),
            min(255, green + 40),
            min(255, blue + 40),
            0xFF,
        )
    return (shade, green, blue, 0xFF)


def png_chunk(kind, data):
    body = kind + data
    return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))


def png_bytes():
    width = COLUMNS * TILE
    height = ROWS * TILE
    raw = bytearray()
    for y in range(height):
        raw.append(0)
        for x in range(width):
            index = (y // TILE) * COLUMNS + (x // TILE)
            raw.extend(tile_pixel(index, x % TILE, y % TILE))
    header = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", header)
        + png_chunk(b"IDAT", zlib.compress(bytes(raw), 0))
        + png_chunk(b"IEND", b"")
    )


def generated_files():
    return {
        "tiles.scene": scene_text().encode("utf-8"),
        "tiles.png": png_bytes(),
        "tiles.png.meta": texture_meta_text().encode("utf-8"),
        "tiles.tileset": tileset_text().encode("utf-8"),
        "tiles.tileset.meta": tileset_meta_text().encode("utf-8"),
    }


def main(argv):
    unknown = [arg for arg in argv if arg != "--check"]
    if unknown:
        print("usage: make-tile-fixtures.py [--check]", file=sys.stderr)
        return 2
    check = "--check" in argv
    files = generated_files()
    if check:
        problems = []
        for name, expected in files.items():
            path = FIXTURES / name
            if not path.exists():
                problems.append(f"missing {name}")
            elif path.read_bytes() != expected:
                problems.append(f"differs {name}")
        if problems:
            for problem in problems:
                print(f"tile fixtures: {problem}", file=sys.stderr)
            print(
                f"FAILED: tile fixtures --check ({len(problems)} of {len(files)} files)",
                file=sys.stderr,
            )
            return 1
        print(f"PASS: tile fixtures up to date ({len(files)} files)")
        return 0
    FIXTURES.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        path = FIXTURES / name
        path.write_bytes(data)
        print(f"wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
