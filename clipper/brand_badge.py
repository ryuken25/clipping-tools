"""Top-left channel badge ("") for Clipping Tools overlays.

Why the old badge looked poor: it scaled the whole 907x1096 mark file (huge transparent margin) to 52x66 px, so the
real glyph was ~25 px; the label was 24 px Segoe UI; and the box was only ~72% opaque, so it turned muddy on busy
backgrounds.  Here: the mark is cropped to its alpha bbox, the label uses Bahnschrift (the same family as the
captions) in a semi-bold semi-condensed cut with tracking, the shapes are supersampled with a soft shadow, and the
box is near-solid.

    render_badge(style="pill"|"tag"|"minimal", scale=1.0, width=1080, height=1920) -> RGBA full-frame canvas
Styles:
    pill     warm-black near-solid pill, cream text, amber divider
    tag      cream tag with amber end cap, ink text and ink bracket mark     (highest contrast)
    minimal  no box; text + mark with a soft shadow and an amber underline   (default, the owner's pick)
"""
from __future__ import annotations

import os
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
MARK_PATH = HERE / "assets" / "brand" / "brand-mark.png"
TEXT = "CLIPS"
CREAM = (246, 241, 229)
AMBER = (224, 163, 74)
INK = (27, 22, 16)
WARM_BLACK = (21, 18, 14)
OUTLINE = (10, 8, 6)
POS_X, POS_Y = 48, 48        # top-left, inside the left safe margin, below the phone status bar


def _font(size: int):
    win = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    p = win / "bahnschrift.ttf"
    try:
        if p.is_file():
            f = ImageFont.truetype(str(p), size)
            try:
                f.set_variation_by_axes([640, 88])        # weight 640 (semi-bold+), width 88 (semi-condensed)
            except Exception:  # noqa: BLE001 - FreeType without variation support: keep the default cut
                pass
            return f
    except OSError:
        pass
    for n in ("segoeuib.ttf", "arialbd.ttf"):
        q = win / n
        try:
            if q.is_file():
                return ImageFont.truetype(str(q), size)
        except OSError:
            continue
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _mark(height: int, ink_frame: bool = False, path=None) -> Image.Image | None:
    mp = Path(path) if path else MARK_PATH
    if not mp.is_file():
        return None
    with Image.open(mp) as src:
        im = src.convert("RGBA")
    bbox = im.getchannel("A").point(lambda v: 255 if v > 24 else 0).getbbox()
    if bbox:
        im = im.crop(bbox)
    w = max(1, round(im.width * height / im.height))
    im = im.resize((w, height), Image.Resampling.LANCZOS)
    if ink_frame:                                         # cream bracket -> ink so it reads on the cream tag; amber slip stays
        px = im.load()
        for y in range(im.height):
            for x in range(im.width):
                r, g, b, a = px[x, y]
                if a and r > 200 and g > 190 and b > 160 and (r - b) < 60:
                    px[x, y] = (*INK, a)
    return im


def _text_w(text: str, font, tracking: float) -> float:
    d = ImageDraw.Draw(Image.new("L", (4, 4)))
    return sum(d.textlength(ch, font=font) + tracking for ch in text) - tracking


def _draw_tracked(draw, xy, text, font, fill, tracking, **kw) -> None:
    x, y = xy
    for ch in text:
        draw.text((x, y), ch, font=font, fill=fill, **kw)
        x += draw.textlength(ch, font=font) + tracking


def _shadow(alpha: Image.Image, radius: int, opacity: int, offset=(0, 6)) -> Image.Image:
    a = alpha.filter(ImageFilter.GaussianBlur(radius)).point(lambda v: v * opacity // 255)
    out = Image.new("RGBA", alpha.size, (0, 0, 0, 0))
    out.putalpha(ImageChops.offset(a, offset[0], offset[1]))
    return out


def render_badge(style: str = "minimal", scale: float = 1.0, width: int = 1080, height: int = 1920,
                 text: str | None = None, mark_path=None) -> Image.Image:
    """text / mark_path let a template use its own label and logo (e.g. )."""
    s = max(0.6, min(1.6, float(scale)))
    label = (text or TEXT).strip() or TEXT
    SS = 3
    style = style if style in ("pill", "tag", "minimal") else "minimal"
    font = _font(round(40 * s) * SS)
    tracking = 3.4 * s * SS
    tw = _text_w(label, font, tracking)
    box_h = round(92 * s) * SS
    pad = round(28 * s) * SS
    mark = _mark(round(66 * s) * SS, ink_frame=(style == "tag"), path=mark_path)
    gap = round(18 * s) * SS
    divider = round(2.5 * s * SS) if style == "pill" else 0
    div_gap = round(18 * s) * SS if style == "pill" else 0
    cap_w = round(20 * s) * SS if style == "tag" else 0
    box_w = int(pad + (mark.width + gap if mark else 0) + (divider + div_gap if divider else 0) + tw + pad + cap_w)
    M = 60 * SS
    layer = Image.new("RGBA", (box_w + 2 * M, box_h + 2 * M), (0, 0, 0, 0))
    ox = oy = M
    d = ImageDraw.Draw(layer)
    rad = box_h // 2 if style == "pill" else box_h // 3
    if style in ("pill", "tag"):
        shape = Image.new("L", layer.size, 0)
        ImageDraw.Draw(shape).rounded_rectangle((ox, oy, ox + box_w, oy + box_h), radius=rad, fill=255)
        layer.alpha_composite(_shadow(shape, 8 * SS, 150 if style == "pill" else 130))
    if style == "pill":
        d.rounded_rectangle((ox, oy, ox + box_w, oy + box_h), radius=rad, fill=(*WARM_BLACK, 240), outline=(*CREAM, 90), width=SS)
        txt_fill, txt_kw = (*CREAM, 255), {}
    elif style == "tag":
        d.rounded_rectangle((ox, oy, ox + box_w, oy + box_h), radius=rad, fill=(*CREAM, 250))
        # amber end cap = the tag's own rounded shape clipped to its right end, so the right corners stay rounded
        cap_x = ox + box_w - cap_w - 2 * SS
        shape_m = Image.new("L", layer.size, 0)
        ImageDraw.Draw(shape_m).rounded_rectangle((ox, oy, ox + box_w, oy + box_h), radius=rad, fill=255)
        rect_m = Image.new("L", layer.size, 0)
        ImageDraw.Draw(rect_m).rectangle((cap_x, oy, ox + box_w, oy + box_h), fill=255)
        layer.paste(Image.new("RGBA", layer.size, (*AMBER, 255)), (0, 0), ImageChops.multiply(shape_m, rect_m))
        txt_fill, txt_kw = (*INK, 255), {}
    else:
        txt_fill, txt_kw = (*CREAM, 255), {}
    x = ox + pad
    if mark:
        if style == "minimal":
            ma = Image.new("L", layer.size, 0)
            ma.paste(mark.getchannel("A"), (x, oy + (box_h - mark.height) // 2))
            layer.alpha_composite(_shadow(ma, 11 * SS, 120, (0, 5 * SS)))        # wide soft halo
            layer.alpha_composite(_shadow(ma, 4 * SS, 240, (0, 3 * SS)))         # tight contact shadow
            # dark outline under the glyph so the cream bracket survives bright backgrounds (white neon, sky)
            layer.paste(Image.new("RGBA", layer.size, (*OUTLINE, 235)), (0, 0), ma.filter(ImageFilter.MaxFilter(2 * round(1.6 * SS) + 1)))
        layer.alpha_composite(mark, (x, oy + (box_h - mark.height) // 2))
        x += mark.width + gap
    if divider:
        d.rounded_rectangle((x, oy + box_h // 2 - round(20 * s) * SS, x + divider, oy + box_h // 2 + round(20 * s) * SS), radius=divider // 2, fill=(*AMBER, 255))
        x += divider + div_gap
    ascent, descent = font.getmetrics()
    ty = oy + (box_h - (ascent + descent)) // 2 - round(2 * s) * SS
    if style == "minimal":
        tl = Image.new("L", layer.size, 0)
        _draw_tracked(ImageDraw.Draw(tl), (x, ty), label, font, 255, tracking, stroke_width=round(2.6 * SS), stroke_fill=255)
        layer.alpha_composite(_shadow(tl, 11 * SS, 120, (0, 5 * SS)))            # wide soft halo
        layer.alpha_composite(_shadow(tl, 4 * SS, 240, (0, 3 * SS)))             # tight contact shadow
        # dark outline under the cream letters (readable on white neon / bright sky)
        _draw_tracked(d, (x, ty), label, font, (*OUTLINE, 235), tracking, stroke_width=round(2.6 * SS), stroke_fill=(*OUTLINE, 235))
    _draw_tracked(d, (x, ty), label, font, txt_fill, tracking, **txt_kw)
    if style == "minimal":
        uy = oy + box_h // 2 + (ascent + descent) // 2 + 2 * SS
        ul = round(5 * s) * SS
        d.rounded_rectangle((x - 2 * SS, uy - 2 * SS, x + int(tw * 0.34) + 2 * SS, uy + ul + 2 * SS), radius=4 * SS, fill=(*OUTLINE, 235))
        d.rounded_rectangle((x, uy, x + int(tw * 0.34), uy + ul), radius=3 * SS, fill=(*AMBER, 255))
    layer = layer.resize((layer.width // SS, layer.height // SS), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    canvas.alpha_composite(layer, (POS_X - M // SS, POS_Y - M // SS))
    return canvas


if __name__ == "__main__":
    import sys
    st = sys.argv[1] if len(sys.argv) > 1 else "pill"
    out = Path(sys.argv[2] if len(sys.argv) > 2 else f"badge_{st}.png")
    render_badge(st).save(out)
    print("saved", out)
