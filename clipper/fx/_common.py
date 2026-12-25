"""fx._common: shared drawing helpers (PIL text -> RGBA, alpha blend, easing).  Effect modules expose KIND + one function:

    KIND = "geom"   geom(ev, t, ctx)  -> (scale, dx, dy)  virtual-camera change of the main panel (t = seconds since the event started)
    KIND = "post"   post(canvas, ev, t, ctx) -> canvas      effect on the finished 1080x1920 BGR frame
    KIND = "hold"   hold(ev, t) -> bool                     show the frozen frame
    KIND = "audio"  audio(sig, sr, ev, ctx) -> sig          effect on the mixed source audio (float32 stereo)
    KIND = "layout" a layout handled in sheet_render (module documents the contract)
    KIND = "segment" documented contract for the hook visual
Every function is a pure function of time, so re-rendering a sheet always gives the same pixels.
"""
from __future__ import annotations

import math
import re
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONTS = Path(__file__).resolve().parent.parent / "assets" / "fonts"
W, H = 1080, 1920


def ease_out(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return 1 - (1 - x) ** 3


def ease_in_out(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def bounce(x: float) -> float:
    """pop-in scale curve: rises past 1.0 and settles at 1.0."""
    if x >= 1.0:
        return 1.0
    x = max(0.0, x)
    return min(1.0, x * 3.2) * (1.0 + 0.18 * math.sin(x * math.pi) * (1 - x))


@lru_cache(maxsize=16)
def font(name: str, size: int) -> ImageFont.FreeTypeFont:
    for f in (FONTS / name, Path("C:/Windows/Fonts") / name, Path("C:/Windows/Fonts/bahnschrift.ttf"), Path("C:/Windows/Fonts/arialbd.ttf")):
        if f.exists():
            return ImageFont.truetype(str(f), size)
    return ImageFont.load_default()


EMOJI_RE = re.compile("(?:[🇦-🇿]{2}|[🌀-🫿☀-➿⌚-⏿⬅-⬇⭐⭕⬛⬜❤✅❌❗❓](?:️|[🏻-🏿])?(?:‍[🌀-🫿☀-➿](?:️)?)*)")
EMOJI_FONT = Path("C:/Windows/Fonts/seguiemj.ttf")            # colour emoji (COLR) rendered by Pillow with embedded_color; no extra download


def _run_img(txt: str, size: int, fill: tuple, stroke: int, stroke_fill: tuple, fname: str, emoji: bool) -> np.ndarray:
    if emoji:
        f = ImageFont.truetype(str(EMOJI_FONT), int(size * 0.92)) if EMOJI_FONT.exists() else font(fname, size)
        d = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
        l, t, r, b = d.textbbox((0, 0), txt, font=f, embedded_color=True)
        pad = stroke + 3
        img = Image.new("RGBA", (r - l + 2 * pad, b - t + 2 * pad), (0, 0, 0, 0))
        dr = ImageDraw.Draw(img)
        sh = Image.new("RGBA", img.size, (0, 0, 0, 0))                              # soft dark outline so the emoji reads on any video
        ImageDraw.Draw(sh).text((pad - l, pad - t), txt, font=f, embedded_color=True)
        a = np.array(sh)[..., 3]
        edge = cv2.dilate(a, np.ones((2 * stroke // 2 + 1, 2 * stroke // 2 + 1), np.uint8))
        base = np.zeros((*img.size[::-1], 4), np.uint8)
        base[..., :3] = stroke_fill
        base[..., 3] = edge
        out = Image.alpha_composite(Image.fromarray(base), sh)
        return np.array(out)
    f = font(fname, size)
    d = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    l, t, r, b = d.textbbox((0, 0), txt, font=f, stroke_width=stroke)
    img = Image.new("RGBA", (r - l + 2 * stroke + 4, b - t + 2 * stroke + 4), (0, 0, 0, 0))
    ImageDraw.Draw(img).text((stroke + 2 - l, stroke + 2 - t), txt, font=f, fill=fill + (255,), stroke_width=stroke, stroke_fill=stroke_fill + (255,))
    return np.array(img)


@lru_cache(maxsize=512)
def text_rgba(text: str, size: int, fill: tuple, stroke: int = 8, stroke_fill: tuple = (0, 0, 0), fname: str = "Anton-Regular.ttf") -> np.ndarray:
    """RGBA uint8 image of `text`: plain runs in the display font, emoji runs in colour (Segoe UI Emoji), laid out left to right and centred vertically."""
    parts, pos = [], 0
    for m in EMOJI_RE.finditer(text):
        if m.start() > pos:
            parts.append((text[pos:m.start()], False))
        parts.append((m.group(0), True))
        pos = m.end()
    if pos < len(text):
        parts.append((text[pos:], False))
    imgs = []
    for txt, is_emoji in parts:
        if not is_emoji:
            txt = "".join(ch for ch in txt if ord(ch) < 0x2500 or ch in "?!")
            if not txt.strip():
                if txt:
                    imgs.append(np.zeros((8, int(size * 0.28) * len(txt), 4), np.uint8))
                continue
        imgs.append(_run_img(txt, size, fill, stroke, stroke_fill, fname, is_emoji))
    if not imgs:
        imgs = [_run_img(" ", size, fill, stroke, stroke_fill, fname, False)]
    gap = max(4, size // 10)
    H_ = max(i.shape[0] for i in imgs)
    W_ = sum(i.shape[1] for i in imgs) + gap * (len(imgs) - 1)
    out = np.zeros((H_, W_, 4), np.uint8)
    x = 0
    for i in imgs:
        y = (H_ - i.shape[0]) // 2
        sub = out[y:y + i.shape[0], x:x + i.shape[1]]
        a = i[..., 3:4].astype(np.float32) / 255.0
        sub[...] = np.where(a > 0, np.clip(i.astype(np.float32) * a + sub.astype(np.float32) * (1 - a), 0, 255), sub).astype(np.uint8)
        sub[..., 3] = np.maximum(sub[..., 3], i[..., 3])
        x += i.shape[1] + gap
    return out


def paste(canvas: np.ndarray, rgba: np.ndarray, cx: int, cy: int, scale: float = 1.0, alpha: float = 1.0) -> None:
    """alpha-composite an RGBA image (centred at cx,cy) onto the BGR canvas, in place."""
    if scale != 1.0:
        rgba = cv2.resize(rgba, (max(1, int(rgba.shape[1] * scale)), max(1, int(rgba.shape[0] * scale))), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    h, w = rgba.shape[:2]
    x0, y0 = int(cx - w / 2), int(cy - h / 2)
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(canvas.shape[1], x0 + w), min(canvas.shape[0], y0 + h)
    if X0 >= X1 or Y0 >= Y1:
        return
    s = rgba[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
    a = (s[..., 3:4].astype(np.float32) / 255.0) * alpha
    dst = canvas[Y0:Y1, X0:X1].astype(np.float32)
    bgr = s[..., 2::-1].astype(np.float32)             # RGBA -> BGR
    canvas[Y0:Y1, X0:X1] = (dst * (1 - a) + bgr * a).astype(np.uint8)


def gray3(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
