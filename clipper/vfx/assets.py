"""Procedural overlay assets of the VFX engine (numpy / PIL only: no stock, no licence).

Every generator takes the OUTPUT size (W, H), so a 540x960 preview gets pictures that are already the right size.  Results are cached by the
sha1 of the arguments in `<work>/<kind>-<sha1>/`; a second call with the same arguments only returns the path.  Sizes of the 1080 master are
scaled by W / 1080 inside.  Fonts: system Arial Black (the caption font), falling back to PIL's default font when it is missing.
"""
from __future__ import annotations

import hashlib
import json
import math
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONT_FILES = ("C:/Windows/Fonts/ariblk.ttf", "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/arial.ttf")


def _font(size: int):
    for f in FONT_FILES:
        try:
            return ImageFont.truetype(f, max(8, int(size)))
        except OSError:
            continue
    return ImageFont.load_default()


def _dir(work, kind: str, key: dict) -> tuple[Path, bool]:
    """(cache dir, already_built)."""
    base = Path(work) if work else Path(tempfile.gettempdir()) / "clipper_vfx_assets"
    h = hashlib.sha1(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:12]
    d = base / f"{kind}-{h}"
    d.mkdir(parents=True, exist_ok=True)
    return d, (d / ".done").exists()


def _done(d: Path) -> None:
    (d / ".done").write_text("1", encoding="ascii")


def posix(p) -> str:
    return Path(p).as_posix()


# ----------------------------------------------------------------------------------------------------------------------------- comic
def speed_lines(work, W: int, H: int, n_images: int, *, lines: int = 70, alpha: int = 170, cx: float | None = None, cy: float | None = None,
                clear: float = 0.36, seed: int = 7) -> str:
    """Radial anime speed lines.  `n_images` pictures `sl_000.png ...` (a fresh random set each; show each for 2 frames = 12.5 fps).  The centre
    (default 0.42 H) stays clean.  Returns the ffmpeg image-sequence pattern."""
    S = W / 1080.0
    cx = W / 2 if cx is None else cx
    cy = H * 0.42 if cy is None else cy
    d, built = _dir(work, "speedlines", dict(W=W, H=H, n=n_images, lines=lines, alpha=alpha, cx=round(cx), cy=round(cy), clear=clear, seed=seed))
    if not built:
        rng = np.random.default_rng(seed)
        R = math.hypot(W, H)
        for f in range(max(1, n_images)):
            angs = rng.uniform(0, 2 * math.pi, lines)
            widths = rng.uniform(0.004, 0.014, lines)
            starts = rng.uniform(clear, clear + 0.18, lines)
            im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            dr = ImageDraw.Draw(im)
            for a, w, s in zip(angs, widths, starts):
                r0 = s * min(W, H) * 1.1
                p0 = (cx + r0 * math.cos(a), cy + r0 * math.sin(a))
                p1 = (cx + R * math.cos(a - w), cy + R * math.sin(a - w))
                p2 = (cx + R * math.cos(a + w), cy + R * math.sin(a + w))
                dr.polygon([p0, p1, p2], fill=(255, 255, 255, int(alpha)))
            im.save(d / f"sl_{f:03d}.png")
        _done(d)
    return posix(d / "sl_%03d.png")


def halftone(work, W: int, H: int, *, step: int = 18, alpha: int = 60, cy: float | None = None) -> str:
    """Dot screen whose dots grow toward the edges (the centre / face stays clean).  Returns the png path."""
    S = W / 1080.0
    step_px = max(4, int(round(step * S)))
    cy = H * 0.42 if cy is None else cy
    d, built = _dir(work, "halftone", dict(W=W, H=H, step=step_px, alpha=alpha, cy=round(cy)))
    p = d / "halftone.png"
    if not built:
        im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        dr = ImageDraw.Draw(im)
        for y in range(0, H, step_px):
            for x in range((y // step_px % 2) * step_px // 2, W, step_px):
                r = (math.hypot((x - W / 2) / W, (y - cy) / H) * 2.0) * step_px * 0.55
                if r > 1.2:
                    dr.ellipse([x - r, y - r, x + r, y + r], fill=(0, 0, 0, int(alpha)))
        im.save(p)
        _done(d)
    return posix(p)


def burst(work, text: str, size: int, *, color=(255, 214, 0), ink=(20, 20, 20), seed: int = 3) -> str:
    """Comic burst panel (spiky star + own onomatopoeia).  `size` is the square size in OUTPUT px."""
    size = max(64, int(size))
    d, built = _dir(work, "burst", dict(text=text, size=size, color=color, ink=ink, seed=seed))
    p = d / "burst.png"
    if not built:
        im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        dr = ImageDraw.Draw(im)
        c = size / 2
        rng = np.random.default_rng(seed)
        pts = []
        for i in range(28):
            a = 2 * math.pi * i / 28
            r = size * (0.48 if i % 2 == 0 else 0.30 + rng.uniform(-0.03, 0.03))
            pts.append((c + r * math.cos(a), c + r * math.sin(a)))
        dr.polygon(pts, fill=ink)
        dr.polygon([(c + (x - c) * 0.9, c + (y - c) * 0.9) for x, y in pts], fill=color)
        sw = max(3, int(size * 0.016))
        f = _font(size * 0.2 if len(text) <= 5 else size * 0.15)
        bb = dr.textbbox((0, 0), text, font=f, stroke_width=sw)
        dr.text((c - (bb[2] - bb[0]) / 2, c - (bb[3] - bb[1]) / 2 - bb[1]), text, font=f, fill=(255, 255, 255), stroke_width=sw, stroke_fill=ink)
        im.rotate(-8, resample=Image.BICUBIC).save(p)
        _done(d)
    return posix(p)


# ----------------------------------------------------------------------------------------------------------------------------- shockwave
def ring_seq(work, W: int, H: int, n_frames: int, *, r_max: float = 900.0, cx: float | None = None, cy: float | None = None) -> str:
    """Shockwave ring pictures `ring_000.png ...` (radius eases out, alpha fades).  r_max in OUTPUT px.  Returns the sequence pattern."""
    cx = W / 2 if cx is None else cx
    cy = H * 0.42 if cy is None else cy
    n = max(2, int(n_frames))
    d, built = _dir(work, "ring", dict(W=W, H=H, n=n, r=round(r_max), cx=round(cx), cy=round(cy)))
    if not built:
        S = W / 1080.0
        for f in range(n):
            u = (f + 1) / n
            e = 1 - (1 - u) ** 3
            r = 80 * S + e * (r_max - 80 * S)
            a = int(200 * (1 - u))
            im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            ImageDraw.Draw(im).ellipse([cx - r, cy - r, cx + r, cy + r], outline=(255, 255, 255, a), width=max(2, int((26 * (1 - u) + 4) * S)))
            im.filter(ImageFilter.GaussianBlur(max(1, 3 * S))).save(d / f"ring_{f:03d}.png")
        _done(d)
    return posix(d / "ring_%03d.png")


# ----------------------------------------------------------------------------------------------------------------------------- freeze label / spotlight / leak
def label(work, W: int, H: int, text: str, y: int) -> str:
    """Full-frame transparent picture with a rounded dark pill holding `text` (Arial Black, white, black stroke) at top = y."""
    d, built = _dir(work, "label", dict(W=W, H=H, text=text, y=int(y)))
    p = d / "label.png"
    if not built:
        S = W / 1080.0
        im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        dr = ImageDraw.Draw(im)
        f = _font(110 * S)
        sw = max(3, int(10 * S))
        bb = dr.textbbox((0, 0), text, font=f, stroke_width=sw)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        x = (W - tw) / 2
        pad = 40 * S
        dr.rounded_rectangle([x - pad, y - 30 * S, x + tw + pad, y + th + 50 * S], radius=int(28 * S), fill=(0, 0, 0, 170))
        dr.text((x, y - bb[1] + 10 * S), text, font=f, fill=(255, 255, 255), stroke_width=sw, stroke_fill=(0, 0, 0))
        im.save(p)
        _done(d)
    return posix(p)


def spot(work, W: int, H: int, *, alpha: int = 130, clear_px: float = 420.0) -> str:
    """Spotlight mask 2W x 2H: transparent ellipse (vertical radius `clear_px`) in the middle, darkening toward the edges.  The overlay is positioned
    on the face, so the clear area follows it and the whole frame stays covered wherever the face is."""
    d, built = _dir(work, "spot", dict(W=W, H=H, alpha=int(alpha), clear=round(clear_px)))
    p = d / "spot.png"
    if not built:
        w2, h2 = W * 2, H * 2
        ry0 = max(8.0, clear_px)
        rx0 = ry0 * 0.8
        y, x = np.mgrid[0:h2, 0:w2].astype(np.float32)
        r = np.hypot((x - w2 / 2) / rx0, (y - h2 / 2) / ry0)
        a = np.clip((r - 1.0) / 1.1, 0, 1) ** 1.6 * alpha
        img = np.zeros((h2, w2, 4), np.uint8)
        img[..., 3] = a.astype(np.uint8)
        Image.fromarray(img, "RGBA").save(p)
        _done(d)
    return posix(p)


def leak(work, W: int, H: int, *, alpha: float = 0.25, color=(255, 154, 60)) -> str:
    """Light leak blob 1.3W x 1.3H: radial orange gradient fading to transparent (replaces the slow, artefact-prone `gradients` source)."""
    bw, bh = int(W * 1.3), int(H * 1.3)
    d, built = _dir(work, "leak", dict(W=W, H=H, alpha=round(alpha, 3), color=color))
    p = d / "leak.png"
    if not built:
        y, x = np.mgrid[0:bh, 0:bw].astype(np.float32)
        r = np.hypot((x - bw * 0.3) / (bw * 0.6), (y - bh * 0.35) / (bh * 0.55))
        a = np.clip(1.0 - r, 0, 1) ** 1.5 * (alpha * 255.0)
        img = np.zeros((bh, bw, 4), np.uint8)
        img[..., 0], img[..., 1], img[..., 2] = color
        img[..., 3] = a.astype(np.uint8)
        Image.fromarray(img, "RGBA").save(p)
        _done(d)
    return posix(p)


# ----------------------------------------------------------------------------------------------------------------------------- preview sources
def title_sample(work, W: int, H: int, text: str = "ADA TOUR TIKUS|DI NEW YORK?!", top: int = 250) -> str:
    """Full-frame transparent title picture (2 lines split by '|') used by the word_slam preview."""
    d, built = _dir(work, "title", dict(W=W, H=H, text=text, top=top))
    p = d / "title.png"
    if not built:
        S = W / 1080.0
        im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        dr = ImageDraw.Draw(im)
        f = _font(78 * S)
        y = top * S
        for ln in text.split("|"):
            bb = dr.textbbox((0, 0), ln, font=f, stroke_width=max(2, int(8 * S)))
            dr.text(((W - (bb[2] - bb[0])) / 2, y), ln, font=f, fill=(255, 255, 255), stroke_width=max(2, int(8 * S)), stroke_fill=(0, 0, 0))
            y += 92 * S
        im.save(p)
        _done(d)
    return posix(p)


def word_card(work, W: int, H: int, text: str = "TOUR TIKUS", y: float = 0.72) -> tuple[str, int, int]:
    """Caption-like word picture (cropped to its box) used by the kinetic_keyword preview.  Returns (png path, width, height)."""
    d, built = _dir(work, "word", dict(W=W, H=H, text=text, y=y))
    p = d / "word.png"
    S = W / 1080.0
    f = _font(110 * S)
    sw = max(3, int(10 * S))
    tmp = Image.new("RGBA", (W, int(220 * S)), (0, 0, 0, 0))
    bb = ImageDraw.Draw(tmp).textbbox((0, 0), text, font=f, stroke_width=sw)
    tw, th = bb[2] - bb[0] + 2 * sw, bb[3] - bb[1] + 2 * sw
    if not built:
        im = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
        ImageDraw.Draw(im).text((sw - bb[0], sw - bb[1]), text, font=f, fill=(255, 215, 0), stroke_width=sw, stroke_fill=(0, 0, 0))
        im.save(p)
        _done(d)
    return posix(p), tw, th


def test_card(path: Path, W: int = 1080, H: int = 1920) -> Path:
    """Synthetic preview source (grey gradient + a face-like ellipse + a caption bar) for previews without a real source."""
    S = W / 1080.0
    y, x = np.mgrid[0:H, 0:W]
    g = (90 + 60 * (y / H)).astype(np.uint8)
    im = Image.fromarray(np.dstack([g, g + 6, g + 14]).clip(0, 255).astype(np.uint8), "RGB")
    dr = ImageDraw.Draw(im)
    dr.ellipse([340 * S, 610 * S, 740 * S, 1030 * S], fill=(214, 170, 140))
    dr.ellipse([440 * S, 760 * S, 490 * S, 800 * S], fill=(40, 30, 30))
    dr.ellipse([590 * S, 760 * S, 640 * S, 800 * S], fill=(40, 30, 30))
    dr.rectangle([300 * S, 1060 * S, 780 * S, 1500 * S], fill=(40, 60, 110))
    dr.text((250 * S, 1360 * S), "CONTOH CAPTION", font=_font(90 * S), fill=(255, 255, 255), stroke_width=max(2, int(8 * S)), stroke_fill=(0, 0, 0))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    im.save(path)
    return Path(path)


def anchor_xy(anchor: str, w: float, h: float, W: int, H: int, scene: dict | None, face: dict | None) -> tuple[float, float]:
    """Top-left of a w x h box for a footprint anchor (rules of the design, section 5.3).  Missing scene data falls back to the 1080x1920 master layout."""
    S = W / 1080.0
    scene = scene or {}
    tz = scene.get("title_zone") or [160 * S, 430 * S]
    tb = float(tz[1])
    fcy = float((face or {}).get("cy", H * 0.42))
    fh = float((face or {}).get("h", 420 * S))
    caps = [c.get("box") for c in scene.get("captions", []) if c.get("box")]
    cap_y0 = min([b[1] for b in caps], default=H * 0.67)
    m, g = 60 * S, 24 * S
    table = {
        "upper_right": (W - m - w, tb + g), "upper_left": (m, tb + g),
        "mid_right": (W - m - w, fcy - h / 2), "mid_left": (m, fcy - h / 2),
        "below_face": ((W - w) / 2, fcy + fh / 2 + g), "above_caption": ((W - w) / 2, cap_y0 - g - h),
    }
    return table.get(anchor or "upper_right", table["upper_right"])


# ----------------------------------------------------------------------------------------------------------------------------- impact sequence (KUALITAS WP6)
STAMP_FONTS = (str(Path(__file__).resolve().parent.parent / "assets" / "fonts" / "Bangers-Regular.ttf"), "C:/Windows/Fonts/impact.ttf", "C:/Windows/Fonts/ariblk.ttf")
CANVAS_W, CANVAS_H = 1080, 1920            # the sequences are drawn on the 1080x1920 master and scaled once when the output is smaller
STAMP_POPS = (1.4, 1.15, 0.96, 1.02)       # pop scale of the first 4 frames, then 1.0 (maximum 1.4: a 1.9 pop covered the face in the lab)
STAMP_PX = (200, 170, 145, 120)            # font sizes tried until the stamp (at its maximum pop) fits the free box


def _stamp_font(px: int):
    for f in STAMP_FONTS:
        try:
            return ImageFont.truetype(f, max(8, int(px)))
        except OSError:
            continue
    return ImageFont.load_default()


def stamp(text: str, px: int = 200, angle: float = -7.0) -> Image.Image:
    """Sticker text: Bangers, yellow #FFE000, 14 px black stroke, blurred drop shadow, tilted `angle` degrees.  RGBA, tight around the (rotated) text."""
    f = _stamp_font(px)
    sw = max(3, int(round(14 * px / 200.0)))
    pad = int(round(30 * px / 200.0))
    tmp = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    x0, y0, x1, y1 = tmp.textbbox((0, 0), text, font=f, stroke_width=sw)
    w, h = x1 - x0 + 2 * pad, y1 - y0 + 2 * pad
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    sh = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(sh).text((pad - x0 + 10, pad - y0 + 12), text, font=f, fill=(0, 0, 0, 170), stroke_width=sw, stroke_fill=(0, 0, 0, 170))
    im = Image.alpha_composite(im, sh.filter(ImageFilter.GaussianBlur(4)))
    ImageDraw.Draw(im).text((pad - x0, pad - y0), text, font=f, fill=(255, 224, 0, 255), stroke_width=sw, stroke_fill=(15, 15, 15, 255))
    return im.rotate(angle, resample=Image.BICUBIC, expand=True)


def stamp_layout(text: str, face: dict | None, caption_boxes, *, title_bottom: float | None = None, pop: float = 1.4, gap: float = 40.0, above_ok: bool = False,
                 top_limit: float = 130.0) -> dict | None:
    """Where the stamp goes (1080x1920 canvas): centred in the free band BELOW the face and above the captions.  The TOP of the stamp at its biggest pop (`pop`) stays >= `gap` px
    below the face, its BOTTOM >= `gap` px above the first caption box.  A close-up face often leaves no such band; with `above_ok` (the title is gone) the band ABOVE the face
    (from `top_limit` to the face top - `gap`) is the second candidate.  The candidate that takes the biggest font of STAMP_PX wins (below first on a tie).  None when even the
    smallest does not fit anywhere ("stamp_no_room": the other layers stay, the effect is not dropped).
    Returns {"xy": (cx, cy), "px", "box": [x0,y0,x1,y1] at max pop, "size": (w, h), "where": "below"|"above"}."""
    face = face or {}
    fcy, fh = float(face.get("cy", CANVAS_H * 0.40)), float(face.get("h", 420.0))
    caps = [b for b in (caption_boxes or []) if b]
    bands = {"below": (fcy + fh / 2.0 + gap, min([float(b[1]) for b in caps], default=CANVAS_H * 0.67) - gap)}
    if title_bottom is not None:
        bands["below"] = (max(bands["below"][0], float(title_bottom) + gap), bands["below"][1])
    if above_ok:
        bands["above"] = (float(top_limit), fcy - fh / 2.0 - gap)
    for px in STAMP_PX:
        im = stamp(text, px)
        w, h = im.size
        if w * pop > CANVAS_W - 2 * 30:
            continue
        for where in ("below", "above"):
            if where not in bands:
                continue
            top, bot = bands[where]
            if h * pop <= bot - top:
                cy = (top + bot) / 2.0
                cx = CANVAS_W / 2.0
                return {"xy": (round(cx, 1), round(cy, 1)), "px": px, "size": (w, h), "where": where,
                        "box": [round(cx - w * pop / 2), round(cy - h * pop / 2), round(cx + w * pop / 2), round(cy + h * pop / 2)]}
    return None


def _vignette_mask() -> np.ndarray:
    """Dark-edge mask (float 0..1, 1920x1080): the strength of the pulse is this mask times the frame's alpha."""
    w4, h4 = CANVAS_W // 4, CANVAS_H // 4
    vg = Image.new("L", (w4, h4), 0)
    vd = ImageDraw.Draw(vg)
    for k in range(40):
        r = k / 40
        vd.ellipse([w4 / 2 - (w4 / 2) * (1.6 - r), h4 / 2 - (h4 / 2) * (1.25 - r * 0.6), w4 / 2 + (w4 / 2) * (1.6 - r), h4 / 2 + (h4 / 2) * (1.25 - r * 0.6)],
                   fill=int(255 * (1 - r) ** 0.5))
    vg = vg.resize((CANVAS_W, CANVAS_H), Image.BILINEAR).filter(ImageFilter.GaussianBlur(20))
    return np.asarray(vg, np.float32) / 255.0


def impact_seq(work, W: int, H: int, n: int, cfg: dict, face: dict | None, text: str | None, xy, *, px: int = 200, fade: bool = True, seed: int = 5) -> str:
    """ONE RGBA picture sequence `o_000.png ...` (n frames, 25 fps) with every overlay layer of an impact, composited by PIL: vignette pulse (0.6 s, alpha ~ (1-u)^2),
    radial speed lines (0.36 s, a new set every 2 frames), shock ring (0.48 s, r0 230 -> 870 px, outside the face) and the sticker (pop 1.4 -> 1.15 -> 0.96 -> 1.02 -> 1,
    held, faded over the last 4 frames unless `fade` is False = the picture is frozen to the end).  The graph then needs one input + one overlay per event.
    cfg: {"vig": alpha 0..255 or 0, "lines": bool, "ring": bool, "stamp": bool}.  face = {"cx","cy","h"} and xy = sticker centre, both in the OUTPUT size (W x H).
    Cached by the sha1 of the arguments under `<work>/impact-<sha1>/`.  Returns the ffmpeg pattern (`.../o_%03d.png`)."""
    S = W / float(CANVAS_W)
    fc = face or {}
    cx, cy = float(fc.get("cx", W / 2)) / S, float(fc.get("cy", H * 0.40)) / S
    key = dict(W=W, H=H, n=int(n), cfg={k: cfg.get(k) for k in ("vig", "lines", "ring", "stamp")}, cx=round(cx), cy=round(cy), text=text,
               xy=[round(float(xy[0]) / S), round(float(xy[1]) / S)] if xy else None, px=px, fade=bool(fade), seed=seed, v=2)
    d, built = _dir(work, "impact", key)
    if not built:
        rnd = np.random.default_rng(seed)
        st = stamp(text, px) if (cfg.get("stamp") and text and xy) else None
        sx, sy = (float(xy[0]) / S, float(xy[1]) / S) if xy else (0.0, 0.0)
        vmask = _vignette_mask() if cfg.get("vig") else None
        lines_set = None
        hold = int(n)
        for i in range(int(n)):
            im = Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
            if vmask is not None and i < 15:                      # vignette pulse 0.6 s
                a = float(cfg["vig"]) * (1 - i / 15.0) ** 2 / 255.0
                black = np.zeros((CANVAS_H, CANVAS_W, 4), np.uint8)
                black[..., 3] = np.clip(vmask * a * 255.0, 0, 255).astype(np.uint8)
                im = Image.alpha_composite(im, Image.fromarray(black, "RGBA"))
            if cfg.get("lines") and i < 9:                        # speed lines 0.36 s, a new set every 2 frames
                if i % 2 == 0:
                    lines_set = [(float(rnd.uniform(0, 2 * math.pi)), float(rnd.uniform(0.006, 0.02))) for _ in range(56)]
                a = int(170 * (1 - i / 9.0))
                dr = ImageDraw.Draw(im)
                for ang, wd in lines_set:
                    r0, r1 = 470, 1500
                    dr.polygon([(cx + r1 * math.cos(ang - wd), cy + r1 * math.sin(ang - wd)), (cx + r0 * math.cos(ang), cy + r0 * math.sin(ang)),
                                (cx + r1 * math.cos(ang + wd), cy + r1 * math.sin(ang + wd))], fill=(255, 255, 255, a))
            if cfg.get("ring") and i < 12:                        # shock ring 0.48 s
                u = i / 11.0
                r = 230 + 640 * (1 - (1 - u) ** 3)              # starts OUTSIDE the face (r0 230 px: a 40 px start was a white dot on the eye)
                ring = Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
                ImageDraw.Draw(ring).ellipse([cx - r, cy - r, cx + r, cy + r], outline=(255, 255, 255, int(235 * (1 - u) ** 1.5)), width=int(26 * (1 - u) + 4))
                im = Image.alpha_composite(im, ring.filter(ImageFilter.GaussianBlur(2)))
            if st is not None:
                sc = STAMP_POPS[i] if i < len(STAMP_POPS) else 1.0
                al = 0.6 if i == 0 else (1.0 if (not fade or i < hold - 4) else max(0.0, (hold - i) / 5.0))
                s2 = st.resize((max(2, int(st.width * sc)), max(2, int(st.height * sc))), Image.BICUBIC)
                if al < 1.0:
                    s2.putalpha(s2.getchannel("A").point(lambda v, al=al: int(v * al)))
                layer = Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
                layer.paste(s2, (int(sx - s2.width / 2), int(sy - s2.height / 2)), s2)
                im = Image.alpha_composite(im, layer)
            if (W, H) != (CANVAS_W, CANVAS_H):
                im = im.resize((W, H), Image.BICUBIC)
            im.save(d / f"o_{i:03d}.png", compress_level=1)
        _done(d)
    return posix(d / "o_%03d.png")


# ----------------------------------------------------------------------------------------------------------------------------- word slam title lines
def title_lines(png, *, max_lines: int = 2) -> list[tuple[int, int]]:
    """Row bands (y0, y1) of the title lines of a full-frame title picture, found from the alpha profile: rows that hold bright opaque pixels (the white text fill; a dark panel
    or the black stroke do not count) are grouped, groups are separated by the middle of the gap between them.  More than `max_lines` groups are merged at the smallest gaps.
    [] when the picture has no text."""
    im = Image.open(png).convert("RGBA")
    a = np.asarray(im)
    alpha, lum = a[..., 3], (0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2])
    fg = (alpha > 200) & (lum > 120)
    rows = fg.sum(axis=1) >= 3
    if not rows.any():
        rows = (alpha > 16).sum(axis=1) >= 3
    ys = np.flatnonzero(rows)
    if ys.size == 0:
        return []
    runs, s, prev = [], int(ys[0]), int(ys[0])
    for y in ys[1:]:
        y = int(y)
        if y - prev > 6:
            runs.append((s, prev))
            s = y
        prev = y
    runs.append((s, prev))
    while len(runs) > max_lines:
        k = min(range(len(runs) - 1), key=lambda i: runs[i + 1][0] - runs[i][1])
        runs[k:k + 2] = [(runs[k][0], runs[k + 1][1])]
    nz = np.flatnonzero((alpha > 16).any(axis=1))
    top_lim, bot_lim = (int(nz[0]), int(nz[-1]) + 1) if nz.size else (runs[0][0], runs[-1][1] + 1)
    bands = []
    for i, (r0, r1) in enumerate(runs):
        y0 = top_lim if i == 0 else (runs[i - 1][1] + r0) // 2 + 1
        y1 = bot_lim if i == len(runs) - 1 else (r1 + runs[i + 1][0]) // 2 + 1
        bands.append((max(0, min(y0, r0)), min(im.height, max(y1, r1 + 1))))
    return bands


def slam_seq(work, W: int, H: int, png, bands: list[tuple[int, int]], cfg: dict, *, n: int = 25, back_k: float = 1.4) -> str:
    """Picture sequence of the word slam (n frames, 25 fps, a full-frame RGBA each): every title LINE starts `gap_s` after the previous one, scale s0 -> 1 over `line_s` s with an
    ease-out-back overshoot, alpha 0 -> 1 in 2 frames, Gaussian blur (`blur` px -> 0) over the first 35 % of its move.  What is not in a line (a panel behind the text) is drawn
    from the first frame (alpha in 2 frames).  After the last line landed the pictures equal the plain title picture, so the pipeline's own title overlay can take over at
    t0 + hold_s without a visible change.  `png` is the title picture; it is scaled to (W, H) when it has another size (bands are rows of the picture as given).  Returns the ffmpeg pattern."""
    from .effects._geom import line_scale_at
    s0, gap, line_s, blur = float(cfg.get("s0", 2.3)), float(cfg.get("gap_s", 0.16)), float(cfg.get("line_s", 0.24)), float(cfg.get("blur", 6.0))
    st = Path(png).stat()
    key = dict(W=W, H=H, png=str(png), mt=int(st.st_mtime), sz=st.st_size, bands=[list(b) for b in bands], n=n, cfg={k: cfg.get(k) for k in ("s0", "gap_s", "line_s", "blur")}, k=back_k, v=2)
    d, built = _dir(work, "slam", key)
    if not built:
        title = Image.open(png).convert("RGBA")
        if title.size != (W, H):
            sy = H / float(title.height)
            title = title.resize((W, H), Image.BICUBIC)
            bands = [(int(round(a * sy)), int(round(b * sy))) for a, b in bands]
        base = title.copy()
        for y0, y1 in bands:
            base.paste((0, 0, 0, 0), (0, y0, W, y1))
        for i in range(n):
            t = i / 25.0
            im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            b = base.copy()
            ab = min(1.0, (t * 25 + 1) / 2.0)
            if ab < 1.0:
                b.putalpha(b.getchannel("A").point(lambda v, ab=ab: int(v * ab)))
            im.alpha_composite(b)
            for k, (y0, y1) in enumerate(bands):
                u = (t - k * gap) / line_s
                if u < 0:
                    continue
                band = title.crop((0, y0, W, y1))
                s = line_scale_at(u, s0, back_k)
                bw, bh = max(2, int(round(W * s))), max(2, int(round((y1 - y0) * s)))
                b2 = band if (bw, bh) == band.size else band.resize((bw, bh), Image.BICUBIC)
                if u < 0.35 and blur > 0:
                    b2 = b2.filter(ImageFilter.GaussianBlur(blur * (1 - u / 0.35)))
                al = min(1.0, (min(u, 1.0) * line_s * 25 + 1) / 2.0)
                if al < 1.0:
                    b2.putalpha(b2.getchannel("A").point(lambda v, al=al: int(v * al)))
                x, y = int(round(W / 2 - bw / 2)), int(round((y0 + y1) / 2 - bh / 2))
                layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                layer.paste(b2, (x, y), b2)
                im = Image.alpha_composite(im, layer)
            im.save(d / f"o_{i:03d}.png", compress_level=1)
        _done(d)
    return posix(d / "o_%03d.png")
