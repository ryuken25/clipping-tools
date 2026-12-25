"""Picture-side building blocks of the Clipping Tools templates (PIL only, no ffmpeg): footer, ticker strip, number-led title card,
chart card, cutaway card (+ comic burst), end card, finance badge mark, and the ffmpeg colour-grade filter.

Everything returns/saves full-frame 1080x1920 RGBA PNGs (overlays) or a card PNG (cutaways) so the pipeline just composites them.
"""
from __future__ import annotations

import math
import os
import re
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

import templates as T

W, H = 1080, 1920
WIN = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"


def _hex(c: str, a: int = 255):
    c = c.lstrip("#")
    return (int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16), a)


def _font(size: int, family: str = "bahnschrift", axes=(700, 100)):
    names = {"bahnschrift": "bahnschrift.ttf", "comic": "comicbd.ttf", "impact": "impact.ttf", "arial": "arialbd.ttf"}
    for n in (names.get(family, family), "arialbd.ttf"):
        p = WIN / n
        if p.is_file():
            f = ImageFont.truetype(str(p), int(size))
            if axes and n == "bahnschrift.ttf":
                try:
                    f.set_variation_by_axes(list(axes))
                except Exception:  # noqa: BLE001
                    pass
            return f
    return ImageFont.load_default()


def _tw(draw, text, font, tracking=0.0):
    return sum(draw.textlength(ch, font=font) + tracking for ch in text) - tracking if tracking else draw.textlength(text, font=font)


def _text(draw, xy, text, font, fill, tracking=0.0, stroke=0, stroke_fill=None):
    x, y = xy
    if not tracking:
        draw.text((x, y), text, font=font, fill=fill, stroke_width=stroke, stroke_fill=stroke_fill)
        return
    for ch in text:
        draw.text((x, y), ch, font=font, fill=fill, stroke_width=stroke, stroke_fill=stroke_fill)
        x += draw.textlength(ch, font=font) + tracking


def _shadow(shape: Image.Image, blur: int, alpha: int, off=(0, 6)):
    sh = Image.new("RGBA", shape.size, (0, 0, 0, 0))
    mask = shape.filter(ImageFilter.GaussianBlur(blur)).point(lambda v: int(v * alpha / 255))
    sh.putalpha(ImageChops.offset(mask, off[0], off[1]))
    return sh


# ------------------------------------------------------------------------------------------------------------- finance footer / ticker
def footer_png(tpl: dict, dest: Path, language: str | None = None) -> dict:
    f = tpl["footer"]
    text = (f["text_en"] if (language or f["language"]) == "en" else f["text_id"]).upper()
    size = int(f["size"])
    font = _font(size)
    d0 = ImageDraw.Draw(Image.new("L", (4, 4)))
    tracking = size * 0.09
    tw = _tw(d0, text, font, tracking)
    pw, ph = int(tw + 54), int(size * 1.0 + 26)
    cx, cy = W // 2, int(H * f["y_frac"])
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    box = (cx - pw // 2, cy - ph // 2, cx + pw // 2, cy + ph // 2)
    d = ImageDraw.Draw(layer)
    d.rounded_rectangle(box, radius=ph // 2, fill=_hex(f["bg"], 190), outline=_hex(f["color"], 70), width=1)
    _text(d, (cx - tw / 2, cy - size * 0.62), text, font, _hex(f["color"], 235), tracking)
    layer.save(dest, optimize=True)
    return {"box": box, "text": text}


def ticker_png(tpl: dict, topic: str, direction: int, dest: Path) -> dict:
    """Lower-third strip: direction cell (green up / red down / neutral) + topic keyword.  No figures: only spoken words."""
    lt = tpl["lower_third"]
    topic = (lt["text"] or topic or "").upper().strip()[:22]
    if not topic:
        return {}
    SS = 2
    h = 84 * SS
    font = _font(46 * SS)
    small = _font(20 * SS)
    d0 = ImageDraw.Draw(Image.new("L", (4, 4)))
    tw = _tw(d0, topic, font, 3.0 * SS)
    cell = h
    w = int(cell + 34 * SS + tw + 34 * SS)
    x0, y0 = 70 * SS, int(H * lt["y_frac"]) * SS - h // 2
    layer = Image.new("RGBA", (W * SS, H * SS), (0, 0, 0, 0))
    shape = Image.new("L", layer.size, 0)
    ImageDraw.Draw(shape).rounded_rectangle((x0, y0, x0 + w, y0 + h), radius=14 * SS, fill=255)
    layer.alpha_composite(_shadow(shape, 10 * SS, 150, (0, 6 * SS)))
    d = ImageDraw.Draw(layer)
    acc = _hex(tpl["captions"]["pos_color"]) if direction > 0 else (_hex(tpl["captions"]["neg_color"]) if direction < 0 else _hex(lt["accent"]))
    d.rounded_rectangle((x0, y0, x0 + w, y0 + h), radius=14 * SS, fill=_hex(lt["bg"], 238))
    # accent cell (left), clipped to the rounded shape
    cellm = Image.new("L", layer.size, 0)
    ImageDraw.Draw(cellm).rectangle((x0, y0, x0 + cell, y0 + h), fill=255)
    layer.paste(Image.new("RGBA", layer.size, acc), (0, 0), ImageChops.multiply(shape, cellm))
    d = ImageDraw.Draw(layer)
    cx, cy = x0 + cell // 2, y0 + h // 2
    if lt["show_direction"] and direction:
        s = 17 * SS
        tri = [(cx, cy - s), (cx + s * 1.1, cy + s * 0.8), (cx - s * 1.1, cy + s * 0.8)] if direction > 0 else \
              [(cx, cy + s), (cx + s * 1.1, cy - s * 0.8), (cx - s * 1.1, cy - s * 0.8)]
        d.polygon(tri, fill=(255, 255, 255, 255))
    else:
        d.ellipse((cx - 9 * SS, cy - 9 * SS, cx + 9 * SS, cy + 9 * SS), fill=(255, 255, 255, 255))
    d.rectangle((x0 + cell, y0 + h - 4 * SS, x0 + w - 14 * SS, y0 + h), fill=acc)
    _text(d, (x0 + cell + 34 * SS, y0 + h / 2 - 31 * SS), topic, font, _hex("#F3F6FA"), 3.0 * SS)
    layer = layer.resize((W, H), Image.Resampling.LANCZOS)
    layer.save(dest, optimize=True)
    return {"box": (x0 // SS, y0 // SS, (x0 + w) // SS, (y0 + h) // SS), "topic": topic, "direction": direction}


# ------------------------------------------------------------------------------------------------------------- number-led title card
_NUM = re.compile(r"[+\-]?(?:rp\.?\s?|us\$|\$)?\d[\d.,]*\s?(?:%|persen|juta|miliar|milyar|triliun|ribu|rb|jt|x|kali|tahun|bulan|hari)?", re.I)


def split_number(text: str) -> tuple[str, str]:
    """('48%', 'NILAI ...')  - the first number token (with its unit) and the rest of the title."""
    m = _NUM.search(text or "")
    if not m:
        return "", (text or "").strip()
    num = m.group(0).strip().upper()
    rest = (text[:m.start()] + " " + text[m.end():]).strip(" :-–—")
    return num, " ".join(rest.split()).upper()


def number_card_png(tpl: dict, hook: str, direction: int, dest: Path, top: int = 165, bottom: int | None = None) -> dict:
    """Title card: big coloured number + short title.  Block is shrunk until it fits above `bottom` (head top) -> returns {top,bottom,size}."""
    accent = tpl["hook"]["accent"]
    col = _hex(tpl["captions"]["pos_color"]) if direction > 0 else (_hex(tpl["captions"]["neg_color"]) if direction < 0 else _hex(accent))
    num, rest = split_number(hook)
    d0 = ImageDraw.Draw(Image.new("L", (4, 4)))
    pad = 34
    inner_w = 940 - 2 * pad - 18
    scale = 1.0
    layout = None
    while scale > 0.55:
        nf = _font(int(150 * scale)) if num else None
        rf = _font(int(60 * scale))
        lines: list[str] = []
        cur = ""
        for w_ in rest.split():
            trial = f"{cur} {w_}".strip()
            if cur and _tw(d0, trial, rf) > inner_w:
                lines.append(cur)
                cur = w_
            else:
                cur = trial
        if cur:
            lines.append(cur)
        nh = int(150 * scale * 0.95) if num else 0
        rh = int(60 * scale * 1.2) * len(lines)
        total = pad + nh + (10 if num and lines else 0) + rh + pad - 6
        if len(lines) <= 2 and (num == "" or _tw(d0, num, nf) <= inner_w) and (bottom is None or top + total <= bottom):
            layout = (nf, rf, lines, nh, rh, total)
            break
        scale -= 0.06
    if layout is None:                                   # nothing fits above the head: smallest block, text trimmed to 1 line
        nf, rf = (_font(80) if num else None), _font(36)
        lines = [rest[:34]] if rest else []
        nh, rh = (76 if num else 0), 44 * len(lines)
        layout = (nf, rf, lines, nh, rh, pad + nh + rh + pad - 6)
        scale = 0.4
    nf, rf, lines, nh, rh, total = layout
    SS = 2
    layer = Image.new("RGBA", (W * SS, H * SS), (0, 0, 0, 0))
    x0, y0, x1, y1 = 70 * SS, top * SS, 1010 * SS, (top + total) * SS
    shape = Image.new("L", layer.size, 0)
    ImageDraw.Draw(shape).rounded_rectangle((x0, y0, x1, y1), radius=26 * SS, fill=255)
    layer.alpha_composite(_shadow(shape, 14 * SS, 170, (0, 8 * SS)))
    d = ImageDraw.Draw(layer)
    d.rounded_rectangle((x0, y0, x1, y1), radius=26 * SS, fill=_hex("#08141F", 238), outline=_hex("#FFFFFF", 28), width=SS)
    bar = Image.new("L", layer.size, 0)
    ImageDraw.Draw(bar).rectangle((x0, y0, x0 + 14 * SS, y1), fill=255)
    layer.paste(Image.new("RGBA", layer.size, col), (0, 0), ImageChops.multiply(shape, bar))
    d = ImageDraw.Draw(layer)
    y = y0 + pad * SS - 6 * SS
    tx = x0 + (pad + 14) * SS
    if num:
        big = _font(int(150 * scale) * SS)
        _text(d, (tx, y - 12 * SS), num, big, col, stroke=0)
        y += (nh + 10) * SS
    small = _font(int(60 * scale) * SS) if lines else None
    for ln in lines:
        _text(d, (tx, y), ln, small, _hex("#F3F6FA"))
        y += int(60 * scale * 1.2) * SS
    layer = layer.resize((W, H), Image.Resampling.LANCZOS)
    layer.save(dest, optimize=True)
    return {"top": top, "bottom": top + total, "size": int(150 * scale), "lines": lines, "number": num}


# ------------------------------------------------------------------------------------------------------------- cutaway cards
def chart_card(tpl: dict, direction: int, dest: Path, w: int = 640, h: int = 400) -> Path:
    """Generic up/down chart: no axis numbers, no ticker - a labelled illustration, never data."""
    SS = 2
    img = Image.new("RGBA", (w * SS, h * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((0, 0, w * SS - 1, h * SS - 1), radius=30 * SS, fill=_hex("#0B1B2E", 250), outline=_hex("#FFFFFF", 40), width=2 * SS)
    col = _hex(tpl["captions"]["pos_color"] if direction >= 0 else tpl["captions"]["neg_color"])
    m = 44 * SS
    for i in range(1, 5):                                              # faint grid
        y = m + (h * SS - 2 * m) * i / 5
        d.line((m, y, w * SS - m, y), fill=(255, 255, 255, 22), width=SS)
    n = 9
    base = [0.50, 0.58, 0.46, 0.55, 0.42, 0.50, 0.36, 0.44, 0.28] if direction >= 0 else [0.30, 0.38, 0.28, 0.40, 0.46, 0.42, 0.58, 0.55, 0.70]
    pts = [(m + (w * SS - 2 * m) * i / (n - 1), m + (h * SS - 2 * m) * base[i]) for i in range(n)]
    area = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(area).polygon(pts + [(pts[-1][0], h * SS - m), (pts[0][0], h * SS - m)], fill=(*col[:3], 46))
    img.alpha_composite(area)
    d = ImageDraw.Draw(img)
    d.line(pts, fill=col, width=9 * SS, joint="curve")
    for x, y in pts[-1:]:
        d.ellipse((x - 13 * SS, y - 13 * SS, x + 13 * SS, y + 13 * SS), fill=(255, 255, 255, 255), outline=col, width=5 * SS)
    _text(d, (m, 12 * SS), "ILUSTRASI", _font(18 * SS), _hex("#9FB3C8", 200), 2.5 * SS)
    img = img.resize((w, h), Image.Resampling.LANCZOS)
    img.save(dest, optimize=True)
    return Path(dest)


def burst_layer(w: int, h: int, color=(255, 214, 10), rays: int = 26, seed: int = 3) -> Image.Image:
    """Comic burst: alternating radial wedges from the centre on a pale panel."""
    SS = 2
    img = Image.new("RGBA", (w * SS, h * SS), (255, 250, 232, 255))
    d = ImageDraw.Draw(img)
    cx, cy = w * SS / 2, h * SS / 2
    R = math.hypot(w, h) * SS
    for i in range(rays):
        a0 = 2 * math.pi * i / rays
        a1 = a0 + math.pi / rays * (0.9 if i % 2 == 0 else 0.35)
        d.polygon([(cx, cy), (cx + R * math.cos(a0), cy + R * math.sin(a0)), (cx + R * math.cos(a1), cy + R * math.sin(a1))], fill=(*color, 255))
    return img.resize((w, h), Image.Resampling.LANCZOS)


def cutaway_card(tpl: dict, image: Path, dest: Path, kind: str = "object") -> Path:
    """Card PNG for a cutaway (sized from stickers.card_w/h).  vtuber (burst): comic burst panel + black border + tilt;
    finance: navy card with a thin accent border.  `image` is a transparent cut-out (sticker_gen) or a ready chart card."""
    s = tpl["stickers"]
    w, h = int(s["card_w"]), int(s["card_h"])
    obj = Image.open(image).convert("RGBA")
    if kind == "chart":                                       # a ready card: pass through, only (re)scale
        card = obj.resize((w, round(w * obj.height / obj.width)), Image.Resampling.LANCZOS)
        card.save(dest, optimize=True)
        return Path(dest)
    SS = 2
    if s["burst"]:
        pal = (255, 214, 10)
        panel = burst_layer(w * SS, h * SS, pal)
        mask = Image.new("L", panel.size, 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, panel.width - 1, panel.height - 1), radius=26 * SS, fill=255)
        card = Image.new("RGBA", panel.size, (0, 0, 0, 0))
        card.paste(panel, (0, 0), mask)
        d = ImageDraw.Draw(card)
        d.rounded_rectangle((0, 0, card.width - 1, card.height - 1), radius=26 * SS, outline=(16, 16, 16, 255), width=9 * SS)
    else:
        card = Image.new("RGBA", (w * SS, h * SS), (0, 0, 0, 0))
        d = ImageDraw.Draw(card)
        d.rounded_rectangle((0, 0, card.width - 1, card.height - 1), radius=30 * SS, fill=_hex("#0B1B2E", 250))
        d.rounded_rectangle((SS, SS, card.width - 1 - SS, card.height - 1 - SS), radius=30 * SS, outline=_hex(tpl["hook"]["accent"], 220), width=3 * SS)
    box_h = card.height - 56 * SS
    box_w = card.width - 80 * SS
    sc = min(box_w / obj.width, box_h / obj.height)
    o2 = obj.resize((max(2, int(obj.width * sc)), max(2, int(obj.height * sc))), Image.Resampling.LANCZOS)
    if s["burst"]:                                            # white cut-out edge + soft shadow so it pops off the rays
        sil = o2.getchannel("A").filter(ImageFilter.MaxFilter(15)).filter(ImageFilter.GaussianBlur(1.5))
        edge = Image.new("RGBA", o2.size, (255, 255, 255, 255))
        edge.putalpha(sil)
        pos = ((card.width - o2.width) // 2, (card.height - o2.height) // 2)
        card.alpha_composite(edge, pos)
    else:
        pos = ((card.width - o2.width) // 2, (card.height - o2.height) // 2)
        card.alpha_composite(_shadow(o2.getchannel("A"), 8 * SS, 140, (0, 8 * SS)), pos)
    card.alpha_composite(o2, pos)
    card = card.resize((w, h), Image.Resampling.LANCZOS)
    if s["burst"]:
        card = card.rotate(-2.5, resample=Image.Resampling.BICUBIC, expand=True)
    card.save(dest, optimize=True)
    return Path(dest)


# ------------------------------------------------------------------------------------------------------------- end card / marks / grade
def end_card_png(tpl: dict, dest: Path) -> Path:
    e = tpl["end_card"]
    layer = Image.new("RGBA", (W, H), (8, 20, 31, 215))
    d = ImageDraw.Draw(layer)
    f1, f2 = _font(84), _font(40)
    t, s = (e["text"] or tpl["badge"]["text"]).upper(), e["sub"].upper()
    d.text(((W - d.textlength(t, font=f1)) / 2, H * 0.44), t, font=f1, fill=_hex("#F3F6FA"))
    if s:
        d.text(((W - d.textlength(s, font=f2)) / 2, H * 0.44 + 120), s, font=f2, fill=_hex(tpl["hook"]["accent"]))
    layer.save(dest, optimize=True)
    return Path(dest)


def finance_mark(dest: Path, size: int = 1024) -> Path:
    """Viewfinder mark: four cream corner brackets + one slanted amber slip (an up-arrow)."""
    SS = 2
    S = size * SS
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cream, amber = (246, 241, 229, 255), (224, 163, 74, 255)
    m, ln, wd = int(S * 0.13), int(S * 0.24), int(S * 0.055)
    for sx, sy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        x = m if sx == 0 else S - m
        y = m if sy == 0 else S - m
        dx = 1 if sx == 0 else -1
        dy = 1 if sy == 0 else -1
        d.line((x, y + dy * ln, x, y), fill=cream, width=wd)
        d.line((x, y, x + dx * ln, y), fill=cream, width=wd)
        d.ellipse((x - wd // 2, y - wd // 2, x + wd // 2, y + wd // 2), fill=cream)
        d.ellipse((x - wd // 2, y + dy * ln - wd // 2, x + wd // 2, y + dy * ln + wd // 2), fill=cream)
        d.ellipse((x + dx * ln - wd // 2, y - wd // 2, x + dx * ln + wd // 2, y + wd // 2), fill=cream)
    # slanted slip with an up arrow cut out of it
    slip = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    sd = ImageDraw.Draw(slip)
    cx, cy = S * 0.54, S * 0.50
    pw, ph = S * 0.34, S * 0.40
    sd.rounded_rectangle((cx - pw / 2, cy - ph / 2, cx + pw / 2, cy + ph / 2), radius=int(S * 0.045), fill=amber)
    a = int(S * 0.085)
    cut = [(cx, cy - ph * 0.30), (cx + pw * 0.32, cy + ph * 0.02), (cx + a * 0.55, cy + ph * 0.02), (cx + a * 0.55, cy + ph * 0.30),
           (cx - a * 0.55, cy + ph * 0.30), (cx - a * 0.55, cy + ph * 0.02), (cx - pw * 0.32, cy + ph * 0.02)]
    hole = Image.new("L", (S, S), 0)
    ImageDraw.Draw(hole).polygon(cut, fill=255)
    slip.paste((0, 0, 0, 0), (0, 0), hole)
    slip = slip.rotate(-9, resample=Image.Resampling.BICUBIC, center=(cx, cy))
    img.alpha_composite(slip)
    img = img.resize((size, size), Image.Resampling.LANCZOS)
    img.save(dest, optimize=True)
    return Path(dest)


def grade_filter(tpl: dict) -> str:
    """ffmpeg filter string for the template grade ('' when neutral)."""
    g = tpl["grade"]
    e = g.get("_effective") or T.PRESET_GRADES["none"]
    parts = []
    sat, con, bri, gam = e["saturation"], e["contrast"], e["brightness"], e["gamma"]
    if abs(sat - 1) > 1e-3 or abs(con - 1) > 1e-3 or abs(bri) > 1e-4 or abs(gam - 1) > 1e-3:
        parts.append(f"eq=saturation={sat:.3f}:contrast={con:.3f}:brightness={bri:.4f}:gamma={gam:.3f}")
    wm = float(e["warmth"])
    if abs(wm) > 1e-3:
        k = wm * 0.6
        parts.append(f"colorbalance=rs={k:.4f}:rm={k:.4f}:rh={k:.4f}:bs={-k:.4f}:bm={-k:.4f}:bh={-k:.4f}")
    if float(e["vignette"]) > 1e-3:
        parts.append(f"vignette=angle={0.35 + 0.5 * float(e['vignette']):.3f}")
    return ",".join(parts)


def apply_grade_pil(img: Image.Image, tpl: dict) -> Image.Image:
    """The same grade on a PIL frame (previews/mockups)."""
    from PIL import ImageEnhance
    e = (tpl["grade"].get("_effective") or T.PRESET_GRADES["none"])
    im = img.convert("RGB")
    if abs(e["contrast"] - 1) > 1e-3:
        im = ImageEnhance.Contrast(im).enhance(e["contrast"])
    if abs(e["saturation"] - 1) > 1e-3:
        im = ImageEnhance.Color(im).enhance(e["saturation"])
    if abs(e["gamma"] - 1) > 1e-3:
        lut = [min(255, int(255 * (i / 255) ** (1.0 / e["gamma"]))) for i in range(256)]
        im = im.point(lut * 3)
    if abs(e["warmth"]) > 1e-3:
        r, g, b = im.split()
        k = int(255 * e["warmth"] * 0.6 * 0.5)
        r = r.point(lambda v: max(0, min(255, v + k)))
        b = b.point(lambda v: max(0, min(255, v - k)))
        im = Image.merge("RGB", (r, g, b))
    return im
