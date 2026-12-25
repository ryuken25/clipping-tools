"""keyword_caption: template-driven captions.  A template (fx/caption_templates/<id>.json, schema in SCHEMA.md) defines font, colours, card layout, box, the word-in animation,
the emphasis of the word being spoken and how the VOICE TONE of a word (loud / soft / high / drawl / laugh, from tone_detect.py) changes it.
The words come from the transcript words of the beat (never invented).  beat.captions = {style_id | template, keywords[], keyword_fx{color}}.
Called by sheet_render once per frame: post(canvas, caps, t_src, words, ctx).  Every effect is a pure function of (t - word.start) -> re-rendering gives the same pixels."""
from __future__ import annotations

import json
import math
import zlib
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFilter

from ._common import paste, text_rgba

KIND = "post"
CAP_Y = 1470
TEMPLATES = Path(__file__).resolve().parent / "caption_templates"
LEGACY = {"word_bounce_yellow": "clean_pop", "word_bounce_white": "clean_pop", "clean_subtitle_white": "clean_pop"}

DEFAULT = {
    "id": "clean_pop", "name": "Clean Pop", "font": "ariblk.ttf", "size": 92, "case": "upper", "fill": "#FFFFFF", "key_fill": "#FFD400",
    "stroke": {"width": 9, "color": "#000000"}, "shadow": None,
    "layout": {"max_words": 5, "max_lines": 2, "gap": 22, "line_height": 0.98, "align": "center", "y": CAP_Y, "break_on": [".", "?", "!", ","]},
    "box": {"type": "none"}, "appear": "progressive", "unspoken_alpha": 0.35,
    "word_in": {"type": "fade", "dur": 0.10, "from_scale": 0.95, "from_alpha": 0.3, "dy": 0, "overshoot": 0.0},
    "active": {"mode": "none"}, "card_out": {"type": "fade", "dur": 0.1}, "tone": {},
}


def _hex(h: str) -> tuple:
    h = (h or "#FFFFFF").lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in (over or {}).items():
        out[k] = _merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


@lru_cache(maxsize=32)
def load_template(tid: str | None) -> dict:
    tid = LEGACY.get(tid or "", tid or "clean_pop")
    f = TEMPLATES / f"{tid}.json"
    if f.is_file():
        try:
            return _merge(DEFAULT, json.loads(f.read_text(encoding="utf-8")))
        except Exception:                                                  # noqa: BLE001 - a broken template file must not break a render
            pass
    return DEFAULT


def list_templates() -> list[dict]:
    out = [{"id": "clean_pop", "name": DEFAULT["name"], "mood": "v1 baseline", "best_for": []}]
    for f in sorted(TEMPLATES.glob("*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            if d.get("id") != "clean_pop":
                out.append({"id": d.get("id", f.stem), "name": d.get("name", f.stem), "mood": d.get("mood", ""), "best_for": d.get("best_for", [])})
        except Exception:                                                  # noqa: BLE001
            continue
    return out


def alnum(s):
    return "".join(c for c in s.lower() if c.isalnum())


def chunks(words, per=5, break_on=(".", "?", "!", ",")):
    out, cur = [], []
    for w in words:
        cur.append(w)
        if len(cur) >= per or w["text"].rstrip().endswith(tuple(break_on)):
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


_CARD_CACHE: dict = {}
PAUSE_BREAK = 0.30          # s of silence between two words that ends the card
HOLD_AFTER = 0.06           # s the finished card stays after its last word


def _eff_end(w) -> float:
    """end of the word as heard: transcript ends are sometimes stretched over a pause, so cap a word at what its letters need (never before its own end - 0.0)"""
    if "_e" not in w:
        letters = max(1, sum(c.isalnum() for c in w["text"]))
        w["_e"] = min(float(w["end"]), float(w["start"]) + 0.28 + 0.07 * letters)
    return w["_e"]


def _plan_cards(words, tp, cap_w):
    """cards = consecutive words that fit max_lines lines of the safe width (no line is ever squeezed); a card also ends at max_words / break_on."""
    lay = tp["layout"]
    key = (id(words), len(words), tp["id"], int(cap_w))
    if key in _CARD_CACHE:
        return _CARD_CACHE[key]
    st = tp["stroke"]
    gap, max_l, max_w = int(lay["gap"]), int(lay["max_lines"]), int(lay["max_words"])
    wid = [_word_img(_case(w["text"], tp["case"]), int(tp["size"]), (255, 255, 255), int(st["width"]), (0, 0, 0), tp["font"], None, 1.0).shape[1] for w in words]

    def fits(idx):
        n_lines, cur = 1, 0
        for i in idx:
            if cur and cur + gap + wid[i] > cap_w:
                n_lines, cur = n_lines + 1, 0
            cur += wid[i] + (gap if cur else 0)
        return n_lines <= max_l
    cards, cur = [], []
    for i, w in enumerate(words):
        _eff_end(w)
        if cur and (len(cur) >= max_w or not fits(cur + [i]) or w["start"] - words[cur[-1]]["_e"] > PAUSE_BREAK):      # a pause ends the card: nothing hangs on screen while nobody speaks
            cards.append(cur)
            cur = []
        cur.append(i)
        if w["text"].rstrip().endswith(tuple(lay["break_on"])):
            cards.append(cur)
            cur = []
    if cur:
        cards.append(cur)
    out = [[words[i] for i in c] for c in cards]
    if len(_CARD_CACHE) > 64:
        _CARD_CACHE.clear()
    _CARD_CACHE[key] = out
    return out


def _case(txt: str, mode: str) -> str:
    txt = txt.strip().replace("-", " ").strip()
    return {"upper": txt.upper(), "lower": txt.lower(), "title": txt.title()}.get(mode, txt)


@lru_cache(maxsize=1024)
def _word_img(txt: str, size: int, fill: tuple, sw: int, sc: tuple, font: str, shadow: tuple | None, stretch: float) -> np.ndarray:
    img = text_rgba(txt, size, fill, sw, sc, font)
    if stretch and abs(stretch - 1.0) > 0.01:
        img = cv2.resize(img, (max(1, int(img.shape[1] * stretch)), img.shape[0]), interpolation=cv2.INTER_LINEAR)
    if shadow:
        dx, dy, blur, alpha = shadow
        pad = int(blur * 2 + abs(dx) + abs(dy)) + 2
        h, w = img.shape[:2]
        big = np.zeros((h + 2 * pad, w + 2 * pad, 4), np.uint8)
        big[pad:pad + h, pad:pad + w] = img
        a = np.zeros((h + 2 * pad, w + 2 * pad), np.uint8)
        a[pad + dy:pad + dy + h, pad + dx:pad + dx + w] = img[..., 3]
        if blur > 0:
            a = np.array(Image.fromarray(a).filter(ImageFilter.GaussianBlur(blur)))
        sh = np.zeros_like(big)
        sh[..., 3] = (a.astype(np.float32) * alpha).astype(np.uint8)
        al = big[..., 3:4].astype(np.float32) / 255.0
        rgb = big[..., :3].astype(np.float32) * al + sh[..., :3].astype(np.float32) * (1 - al)
        out = np.zeros_like(big)
        out[..., :3] = rgb.astype(np.uint8)
        out[..., 3] = np.maximum(big[..., 3], sh[..., 3])
        return out
    return img


def _rrect(canvas, x0, y0, x1, y1, color_rgb, alpha, radius):
    h, w = canvas.shape[:2]
    x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(w, int(x1)), min(h, int(y1))
    if x1 <= x0 or y1 <= y0 or alpha <= 0:
        return
    roi = canvas[y0:y1, x0:x1]
    m = np.zeros(roi.shape[:2], np.uint8)
    r = int(min(radius, (x1 - x0) // 2, (y1 - y0) // 2))
    cv2.rectangle(m, (r, 0), (x1 - x0 - r - 1, y1 - y0 - 1), 255, -1)
    cv2.rectangle(m, (0, r), (x1 - x0 - 1, y1 - y0 - r - 1), 255, -1)
    for cx, cy in ((r, r), (x1 - x0 - r - 1, r), (r, y1 - y0 - r - 1), (x1 - x0 - r - 1, y1 - y0 - r - 1)):
        cv2.circle(m, (cx, cy), r, 255, -1)
    a = (m.astype(np.float32) / 255.0 * alpha)[..., None]
    col = np.array(color_rgb[::-1], np.float32)
    canvas[y0:y1, x0:x1] = (roi.astype(np.float32) * (1 - a) + col * a).astype(np.uint8)


def _ease(k: float) -> float:
    k = min(1.0, max(0.0, k))
    return 1 - (1 - k) ** 3


def _anim(wi: dict, k: float) -> tuple[float, float, float]:
    """(scale, alpha, dy) of the word-in animation at progress k (0..1, >=1 = settled)"""
    ty = wi.get("type", "fade")
    if ty == "none" or k >= 1.0:
        return 1.0, 1.0, 0.0
    e = _ease(k)
    fs, fa, dy, ov = float(wi.get("from_scale", 0.9)), float(wi.get("from_alpha", 0.0)), float(wi.get("dy", 0)), float(wi.get("overshoot", 0.0))
    alpha = fa + (1 - fa) * min(1.0, k * 1.6)
    over = ov * math.sin(min(1.0, k) * math.pi) * (1 - k)
    if ty == "fade":
        return fs + (1 - fs) * e, alpha, 0.0
    if ty in ("pop", "zoom_out"):
        return fs + (1 - fs) * e + over, alpha, 0.0
    if ty == "slide_up":
        return fs + (1 - fs) * e, alpha, dy * (1 - e)
    if ty == "slide_down":
        return fs + (1 - fs) * e, alpha, -dy * (1 - e)
    if ty == "drop":
        return fs + (1 - fs) * e + over, alpha, -dy * (1 - e) + (6 * math.sin(k * math.pi) * (1 - k) if ov else 0.0)
    return 1.0, 1.0, 0.0


def post(canvas, caps, t_src, words, ctx):
    if not caps or not words:
        return canvas
    tp = load_template(caps.get("template") or caps.get("style_id"))
    lay, wi, act, box, tone = tp["layout"], tp["word_in"], tp["active"], tp["box"], tp["tone"]
    keys = {alnum(k) for k in caps.get("keywords", [])}
    fxc = (caps.get("keyword_fx") or {}).get("color")
    key_rgb = _hex(fxc) if fxc else _hex(tp["key_fill"])
    cap_x, cap_w = int(ctx.get("cap_x", 540)), float(ctx.get("cap_w", 840))
    cur = next((ch for ch in _plan_cards(words, tp, cap_w) if ch[0]["start"] - 0.05 <= t_src <= _eff_end(ch[-1]) + HOLD_AFTER + float((tp["card_out"] or {}).get("dur", 0))), None)
    if not cur:
        return canvas
    base_y = int(ctx.get("cap_y", CAP_Y)) + int(lay["y"]) - CAP_Y                    # template offset relative to the renderer's safe caption line
    gap = int(lay["gap"])
    sh = tp.get("shadow")
    shadow = (int(sh["dx"]), int(sh["dy"]), int(sh["blur"]), float(sh["alpha"])) if sh else None
    st = tp["stroke"]

    def look(w, spoken_active):
        """(img, scale, alpha, dx, dy, tone_label) of a word at t_src"""
        is_key = alnum(w["text"]) in keys
        fill = key_rgb if is_key else _hex(tp["fill"])
        if spoken_active and act.get("mode") in ("color", "color_scale"):
            fill = _hex(act["color"])
        size, sw, stretch, alpha, sc = int(tp["size"]), int(st["width"]), 1.0, 1.0, 1.0
        dx = dy = 0.0
        lab = w.get("tone")
        tn = tone.get(lab) if lab else None
        text = _case(w["text"], tp["case"])
        if tn:
            fill = _hex(tn["fill"]) if tn.get("fill") else fill
            sc *= float(tn.get("scale", 1.0))
            alpha *= float(tn.get("alpha", 1.0))
            sw = int(tn.get("stroke_width", sw))
            stretch = float(tn.get("stretch", 1.0))
            ph = (zlib.crc32(w["text"].encode("utf-8")) % 97) / 97.0 * 6.28
            tt = t_src - w["start"]
            if tn.get("shake"):
                dx += float(tn["shake"]) * math.sin(2 * math.pi * 11 * tt + ph)
                dy += float(tn["shake"]) * 0.6 * math.cos(2 * math.pi * 13 * tt + ph)
            if tn.get("rise"):
                dy -= float(tn["rise"]) * _ease(tt / 0.25)
            if tn.get("wave"):
                dy += float(tn["wave"]) * math.sin(2 * math.pi * 1.6 * tt + ph)
            if tn.get("emoji"):
                text = text + " " + tn["emoji"]
        if spoken_active and act.get("mode") in ("scale", "color_scale"):
            sc *= float(act.get("scale", 1.08))
        return _word_img(text, size, tuple(fill), sw, tuple(_hex(st["color"])), tp["font"], shadow, stretch), sc, alpha, dx, dy, lab

    imgs = [look(w, False)[0] for w in cur]
    # layout once for the whole card (nothing moves while words appear); reserve width for tone scaling
    lines, line, wsum = [], [], 0
    for i, im in enumerate(imgs):
        iw = im.shape[1]
        if line and wsum + gap + iw > cap_w and len(lines) < int(lay["max_lines"]) - 1:
            lines.append(line)
            line, wsum = [], 0
        line.append(i)
        wsum += iw + (gap if len(line) > 1 else 0)
    if line:
        lines.append(line)
    lh = max(i.shape[0] for i in imgs) * float(lay["line_height"])
    y0 = base_y - (len(lines) - 1) * lh / 2
    t_first, t_last = cur[0]["start"], _eff_end(cur[-1])
    ca = 1.0
    co = tp.get("card_out") or {}
    if co.get("type") == "fade" and t_src > t_last + HOLD_AFTER:
        ca = max(0.0, 1.0 - (t_src - t_last - HOLD_AFTER) / max(0.02, float(co.get("dur", 0.1))))
    if tp["appear"] == "card":
        ca *= min(1.0, max(0.0, (t_src - (t_first - 0.05)) / 0.06))
    if ca <= 0.01:
        return canvas

    pos, fit = {}, {}
    for li, idxs in enumerate(lines):
        total = sum(imgs[i].shape[1] for i in idxs) + gap * (len(idxs) - 1)
        f = min(1.0, cap_w / max(1, total))                                # a line that is too wide is scaled down to fit the safe width
        x = cap_x - total * f / 2 if lay["align"] == "center" else cap_x - cap_w / 2
        for i in idxs:
            iw = imgs[i].shape[1] * f
            pos[i] = (x + iw / 2, y0 + li * lh)
            fit[i] = f
            x += iw + gap * f
    if box.get("type") == "card":
        vis = [i for i, w in enumerate(cur) if tp["appear"] != "progressive" or t_src >= w["start"] - 0.02]
        lines_vis = {round(pos[i][1]) for i in vis}
        sel = [i for i in pos if round(pos[i][1]) in lines_vis]
        if sel:
            xs0 = min(pos[i][0] - imgs[i].shape[1] * fit[i] / 2 for i in sel)
            xs1 = max(pos[i][0] + imgs[i].shape[1] * fit[i] / 2 for i in sel)
            ys0 = min(pos[i][1] - imgs[i].shape[0] / 2 for i in sel)
            ys1 = max(pos[i][1] + imgs[i].shape[0] / 2 for i in sel)
            _rrect(canvas, xs0 - box["pad_x"], ys0 - box["pad_y"], xs1 + box["pad_x"], ys1 + box["pad_y"], _hex(box["color"]), float(box["alpha"]) * ca, int(box["radius"]))
    for i, w in enumerate(cur):
        started = t_src >= w["start"] - 0.02
        if tp["appear"] == "progressive" and not started:
            continue
        spoken_active = w["start"] - 0.02 <= t_src <= _eff_end(w) + 0.06
        img, sc, al, dx, dy, lab = look(w, spoken_active)
        cx, cy = pos[i]
        sc *= fit[i]
        if tp["appear"] == "karaoke":
            al *= 1.0 if started else float(tp.get("unspoken_alpha", 0.35))
        if started:
            asc, aal, ady = _anim(wi, (t_src - (w["start"] - 0.02)) / max(0.03, float(wi.get("dur", 0.1))))
            sc, al, dy = sc * asc, al * aal, dy + ady
        if box.get("type") == "word":
            _rrect(canvas, cx - img.shape[1] / 2 * sc - box["pad_x"] / 2, cy - img.shape[0] / 2 * sc - box["pad_y"] / 2, cx + img.shape[1] / 2 * sc + box["pad_x"] / 2,
                   cy + img.shape[0] / 2 * sc + box["pad_y"] / 2, _hex(box["color"]), float(box["alpha"]) * al * ca, int(box["radius"]))
        if spoken_active and act.get("mode") == "highlight_box":
            _rrect(canvas, cx - img.shape[1] / 2 * sc - 12, cy - img.shape[0] / 2 * sc, cx + img.shape[1] / 2 * sc + 12, cy + img.shape[0] / 2 * sc, _hex(act["color"]), 0.9 * ca, 18)
        paste(canvas, img, int(cx + dx), int(cy + dy), sc, alpha=min(1.0, al * ca))
        if spoken_active and act.get("mode") == "underline":
            uy = int(cy + dy + img.shape[0] / 2 * sc * 0.82)
            uw = img.shape[1] / 2 * sc * 0.9
            cv2.line(canvas, (int(cx + dx - uw), uy), (int(cx + dx + uw), uy), _hex(act["color"])[::-1], 8, cv2.LINE_AA)
    return canvas

