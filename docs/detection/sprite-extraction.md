# Sprite extraction

The synthetic training data is built from the game's own sprites. `packages/detection/src/extraction/` decodes Age of Empires II: DE `.sld` files into transparent PNGs, one set per detector class, and the generators in `packages/detection/src/training/` paste those PNGs onto backgrounds.

## In short

- Sprites give labeled images of units and buildings that rarely or never appear in the real screenshots.
- One command [extracts a whole set](#extracting-a-sprite-set) from the game's graphics folder, with file-name patterns mapping game files to detector classes.
- Pass `--directions 16`: otherwise every extracted unit [faces the same way](#frames-and-facing-directions).
- The decoder reads only the [main graphics layer](#sld-layout-as-the-decoder-reads-it) of each frame and skips shadows and masks.

## Modules

| Module | Does |
|---|---|
| `extract_sprites.py` | Maps game file names to detector classes and extracts a sprite set |
| `sld_extractor.py` | Parses one `.sld` file and decodes its main graphics layer |
| `capture_replay.py` | Saves screenshots of a running game every few seconds, for backgrounds or labelling |

## Extracting a sprite set

You need the game's graphics folder; no game files or sprites are in this repository. From the repository root:

```bash
uv run --package detection python -m detection.extraction.extract_sprites \
  --game-dir /path/to/graphics --output "$PWD/tmp/sprites" \
  --multi-frame --player-colors --directions 16
```

Use absolute paths. Relative ones resolve against `packages/detection/src`, not the directory you run from. `--classes` limits the run to named classes, and `--show-config` prints the class table.

`SPRITE_CONFIG` lists the file patterns and the maximum number of variants for each class. It covers every class in the [taxonomy](detector.md#class-taxonomy) except `farm`, plus the fine labels `ibex` and `elephant`. Two rules shape the result:

- Building patterns skip destruction, rubble, shadow, construction, foundation and snow files (`EXCLUDE_SUBSTRINGS`).
- When more files match than the limit, the list is shuffled with a fixed seed before it is cut. This keeps a mix of architecture styles instead of the first ones in the alphabet.

The run reports found, extracted and failed counts per class. All PNGs land in one flat directory.

### Frames and facing directions

| Mode | Frames taken | File name |
|---|---|---|
| default | frame 0 | `<class>_<NN>.png` |
| `--multi-frame` | `--frames`, default 0, 4, 8, 12 | `<class>_<NN>_f<frame>.png` |
| `--multi-frame --directions N` | two frames from each of N facing directions | `<class>_<NN>_f<frame>.png` |

Unit and animal files store each of 16 directions as a contiguous block of frames, so 0, 4, 8 and 12 all face the same way. `--directions` takes the first and middle frame of each block, and falls back to `--frames` for files that are too short.

## Player colour

Extracted units keep the blue base colour of their sprites. With `--player-colors`, `apply_player_color` recolours blue pixels to one of eight player colours, chosen at random per PNG and scaled by each pixel's brightness. Only units, siege, ships and owned livestock are recoloured.

## How the generators use the sprites

| Generator | Sprite directory | Which files it loads |
|---|---|---|
| `generate_training_data.py` (synthetic scenes) | `--sprites`, default `tmp/sprites_v6` at the repository root | `<class>_*.png` for class IDs 0 to 59 except `farm` |
| `generate_composites.py` (sprites on real frames) | `--sprites`, required | Only `<class>_<NN>_f<frame>.png`, so the set needs `--multi-frame` |

How these images feed a training run is in [training](training.md#data-flow).

## SLD layout as the decoder reads it

The rest of this page is for changing the decoder. `packages/detection/src/docs/SLD_FORMAT.md` has the format notes behind it. All fields are little-endian.

| Part | Size | Fields |
|---|---|---|
| File header | 16 bytes | `SLDX` signature, version, frame count, three unknown fields |
| Frame header | 12 bytes | Canvas width and height, hotspot x and y, frame-type flags, unknown byte, frame index |
| Main layer | variable | Content length (u32), bounds x1, y1, x2, y2 (u16), 2 flag bytes, command count (u16), command pairs, DXT1 blocks |

The frame-type byte says which layers follow, in this order: `0x01` main graphics, `0x02` shadow, `0x04` unknown, `0x08` damage mask, `0x10` player colour mask.

**Main layer.** It covers only its bounds, not the canvas, so the PNG is `x2 - x1` by `y2 - y1` pixels. The pixels form a row-major grid of 4x4 blocks. Each command pair is `(skip, draw)`: leave `skip` blocks transparent, then decode `draw` blocks of 8 bytes each. After the layer, the parser moves to the next 4-byte boundary using the size it computed itself, not the stored content length.

**Skipped layers.** The parser aligns to 4 bytes and jumps by `content_length - 4`, since the length counts itself. The unknown, damage and player layers may start with an extra `0x0000` marker, which is accepted only when the following length is plausible (under 1,000,000).

**Errors.** `SLDExtractor.extract_all` stops at the first frame it cannot parse and keeps the frames before it.

## DXT1 decompression

`decode_dxt1_block` turns 8 bytes into 16 RGBA pixels:

1. Bytes 0 to 3 hold two RGB565 colours, widened to 8 bits per channel.
2. If `color0 > color1`, the palette has four opaque colours: the two stored ones and two interpolated at one and two thirds. Otherwise it has three, the stored two and their midpoint, plus transparent.
3. Bytes 4 to 7 hold sixteen 2-bit palette indices.
