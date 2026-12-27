#!/usr/bin/env python3
"""Generate the FDTD Simulator app icon artwork.

The icon is an acoustic pulse travelling over layered media: a bright
1.5-period sine wave crossing a dark rounded tile above two faint strata
lines. Everything is drawn at 4x and downsampled, so the geometry below is
expressed in pixels of the final 1024x1024 canvas.

Requires Pillow, which is not a project dependency:

    uv run --no-project --with pillow python generate-icon-source.py

writes icon-source.png next to this script. Regenerate the platform icons
from it (from strata-app/):

    pnpm tauri icon src-tauri/icons/icon-source.png

and refresh the contact sheet used in the README and pull requests:

    uv run --no-project --with pillow python generate-icon-source.py --preview
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, ImageOps

HERE = Path(__file__).resolve().parent

SIZE = 1024
SUPERSAMPLE = 4

TILE_MARGIN = 100
TILE_RADIUS = 185
TILE_TOP = "#1f3a7b"
TILE_BOTTOM = "#071027"

STRATA_EDGES = (0.80, 0.91)
STRATA_TINT = 0.04
STRATA_LINE_ALPHA = 0.16
STRATA_LINE_WIDTH = 3

RIM_ALPHA = 0.08
RIM_TOP_ALPHA = 0.16
RIM_TOP_FADE = 0.40
RIM_WIDTH = 6

WAVE_PERIODS = 1.5
WAVE_AMPLITUDE = 0.20
WAVE_STROKE = 0.095
WAVE_PADDING = 0.10
WAVE_START = "#22d3ee"
WAVE_END = "#34d399"
GLOW_RADIUS = 0.07
GLOW_ALPHA = 0.35

PREVIEW_SIZES = (16, 32, 128, 512)
PREVIEW_FILES = {16: "icon.ico", 32: "32x32.png", 128: "128x128.png", 512: "icon.png"}
PREVIEW_BACKGROUNDS = (("#020817", "#cbd5e1"), ("#f8fafc", "#334155"))


def px(value: float) -> int:
    return round(value * SUPERSAMPLE)


def body() -> float:
    return SIZE - 2 * TILE_MARGIN


def ramp(size: tuple[int, int], horizontal: bool = False) -> Image.Image:
    gradient = Image.linear_gradient("L")
    if horizontal:
        gradient = gradient.transpose(Image.Transpose.TRANSPOSE)
    return gradient.resize(size, Image.BILINEAR)


def tile_mask() -> Image.Image:
    mask = Image.new("L", (px(SIZE), px(SIZE)), 0)
    lo, hi = px(TILE_MARGIN), px(SIZE - TILE_MARGIN) - 1
    ImageDraw.Draw(mask).rounded_rectangle((lo, lo, hi, hi), radius=px(TILE_RADIUS), fill=255)
    return mask


def rim_mask(inset: float) -> Image.Image:
    mask = Image.new("L", (px(SIZE), px(SIZE)), 0)
    lo, hi = px(TILE_MARGIN + inset), px(SIZE - TILE_MARGIN - inset) - 1
    radius = px(TILE_RADIUS - inset)
    ImageDraw.Draw(mask).rounded_rectangle(
        (lo, lo, hi, hi), radius=radius, outline=255, width=px(RIM_WIDTH)
    )
    return mask


def top_fade() -> Image.Image:
    height = px(RIM_TOP_FADE * body())
    fade = ImageOps.invert(ramp((px(SIZE), height)))
    full = Image.new("L", (px(SIZE), px(SIZE)), 0)
    full.paste(fade, (0, px(TILE_MARGIN)))
    return full


def background() -> Image.Image:
    image = ImageOps.colorize(
        ramp((px(SIZE), px(SIZE))), black=TILE_TOP, white=TILE_BOTTOM
    ).convert("RGBA")
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for index, fraction in enumerate(STRATA_EDGES, start=1):
        top = px(TILE_MARGIN + fraction * body())
        tint = round(255 * STRATA_TINT * index)
        line = round(255 * STRATA_LINE_ALPHA)
        draw.rectangle((0, top, image.width, image.height), fill=(255, 255, 255, tint))
        draw.rectangle(
            (0, top, image.width, top + px(STRATA_LINE_WIDTH)), fill=(255, 255, 255, line)
        )
    image = Image.alpha_composite(image, overlay)

    outline = rim_mask(RIM_WIDTH / 2)
    rim = ImageChops.lighter(
        outline.point(lambda v: round(v * RIM_ALPHA)),
        ImageChops.multiply(outline, top_fade()).point(lambda v: round(v * RIM_TOP_ALPHA)),
    )
    highlight = Image.new("RGBA", image.size, (255, 255, 255, 0))
    highlight.putalpha(rim)
    return Image.alpha_composite(image, highlight)


def wave_geometry() -> tuple[float, float, float, float]:
    span = body()
    return (
        TILE_MARGIN + WAVE_PADDING * span,
        SIZE - TILE_MARGIN - WAVE_PADDING * span,
        WAVE_AMPLITUDE * span,
        WAVE_STROKE * span,
    )


def wave_mask() -> Image.Image:
    start, end, amplitude, stroke = wave_geometry()
    mask = Image.new("L", (px(SIZE), px(SIZE)), 0)
    draw = ImageDraw.Draw(mask)
    radius = px(stroke / 2)
    steps = 1500
    for index in range(steps + 1):
        t = index / steps
        x = px(start + (end - start) * t)
        y = px(SIZE / 2 - amplitude * math.sin(2 * math.pi * WAVE_PERIODS * t))
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=255)
    return mask


def glow_layer(mask: Image.Image, clip: Image.Image) -> Image.Image:
    blur = mask.filter(ImageFilter.GaussianBlur(px(GLOW_RADIUS * body())))
    layer = Image.new("RGBA", mask.size, WAVE_START)
    layer.putalpha(ImageChops.multiply(blur.point(lambda v: round(v * GLOW_ALPHA)), clip))
    return layer


def wave_layer(mask: Image.Image, clip: Image.Image) -> Image.Image:
    start, end, _, stroke = wave_geometry()
    radius = px(stroke / 2)
    left = px(start) - radius
    width = px(end - start) + 2 * radius
    color = ImageOps.colorize(
        ramp((width, px(SIZE)), horizontal=True), black=WAVE_START, white=WAVE_END
    )
    rgb = Image.new("RGB", mask.size, WAVE_START)
    rgb.paste(color, (left, 0))
    layer = rgb.convert("RGBA")
    layer.putalpha(ImageChops.multiply(mask, clip))
    return layer


def render_source() -> Image.Image:
    clip = tile_mask()
    base = background()
    mask = wave_mask()

    masked = base.copy()
    masked.putalpha(clip)
    masked = Image.alpha_composite(masked, glow_layer(mask, clip))
    masked = Image.alpha_composite(masked, wave_layer(mask, clip))

    rgb = Image.composite(masked.convert("RGB"), base.convert("RGB"), clip)
    rgb.putalpha(clip)

    image = rgb.resize((SIZE, SIZE), Image.BOX)
    alpha = image.getchannel("A")
    under = ImageOps.colorize(ramp((SIZE, SIZE)), black=TILE_TOP, white=TILE_BOTTOM)
    solid = alpha.point(lambda v: 255 if v else 0)
    image = Image.composite(image.convert("RGB"), under, solid).convert("RGBA")
    image.putalpha(alpha)
    return image


def render_preview() -> Image.Image:
    margin, gap, label_height = 48, 32, 48
    cells = [max(size, 96) for size in PREVIEW_SIZES]
    width = 2 * margin + sum(cells) + gap * (len(cells) - 1)
    row_height = 2 * margin + max(PREVIEW_SIZES) + label_height
    sheet = Image.new("RGBA", (width, row_height * len(PREVIEW_BACKGROUNDS)), (0, 0, 0, 0))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=20)

    positions = []
    for row, (background_color, text_color) in enumerate(PREVIEW_BACKGROUNDS):
        top = row * row_height
        draw.rectangle((0, top, width, top + row_height), fill=background_color)
        x = margin
        for size, cell in zip(PREVIEW_SIZES, cells, strict=True):
            y = top + margin + max(PREVIEW_SIZES) - size
            positions.append((PREVIEW_FILES[size], size, x + (cell - size) // 2, y))
            draw.text(
                (x + cell / 2, y + size + 12),
                f"{size}x{size}",
                fill=text_color,
                font=font,
                anchor="mt",
            )
            x += cell + gap

    for name, size, x, y in positions:
        if name == "icon.ico":
            with Image.open(HERE / name) as ico:
                icon = ico.ico.getimage((size, size)).convert("RGBA")
        else:
            with Image.open(HERE / name) as image:
                icon = image.convert("RGBA")
        sheet.alpha_composite(icon, (x, y))
    return sheet


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--preview", action="store_true", help="render icon-preview.png from the shipped icons"
    )
    args = parser.parse_args()

    if args.preview:
        render_preview().save(HERE / "icon-preview.png", optimize=True)
    else:
        render_source().save(HERE / "icon-source.png", optimize=True)


if __name__ == "__main__":
    main()
