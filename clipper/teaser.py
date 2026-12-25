"""Opening teaser ("pemanis awal", 2026-10-05): the first ~3 s of a clip are a MUTED flash of the hook scene with a kinetic headline on top,
then a branded swipe panel (with a whoosh) wipes into the clip's real start.  Live video throughout: no title card, no frozen frame.

Pieces (all pure / testable, the renderer in pipeline.py only wires them):
    teaser_range()        which 3 s of the clip to flash (the hook line's scene, else the seconds before the final punchline)
    headline_ok()         honesty gate for the longer context headline (names / numbers must be in the transcript)
    pick_emph()           which 1-2 words get the accent colour
    make_opening_frames() PNG sequence: words pop in one by one (kinetic text), then the last frame is held
    make_swipe_png()      the branded panel (channel mark + name) that sweeps right -> left over the cut
    overlay_graph()       ffmpeg filter lines + inputs for the headline and the swipe
Template keys: intro.mode = "teaser" and the `intro.teaser` block (see templates.py / EDIT_RULES.md).
"""
from __future__ import annotations

import math
import re
from pathlib import Path

# tokens that may sit in a headline although nobody spoke them (framing words, not facts)
FILLER_OK = {
    "momen", "detik", "bikin", "bikinan", "satu", "semua", "tapi", "tetap", "masih", "malah", "ternyata", "kejadian", "cerita", "saat", "ketika",
    "waktu", "pas", "langsung", "auto", "kok", "yang", "ini", "itu", "dan", "di", "ke", "dari", "sama", "tidak", "nggak", "ga", "bukan", "jadi",
    "kalau", "masa", "bisa", "mau", "ada", "pernah", "udah", "sudah", "belum", "lagi", "kah", "nya", "kak", "apa", "siapa", "kenapa", "gimana",
    "studio", "panik", "heboh", "kocak", "lucu", "reaksi", "gara", "gara-gara", "sampai", "bikin", "dapet", "dapat", "bisa-bisanya",
}


# grammar / framing words that never get the accent colour (the payoff words do, even when they are "framing" for the honesty gate above)
EMPH_SKIP = {"yang", "ini", "itu", "dan", "di", "ke", "dari", "sama", "tidak", "nggak", "ga", "bukan", "jadi", "kalau", "masa", "bisa", "mau", "ada", "pernah", "udah", "sudah",
             "belum", "lagi", "kah", "nya", "kak", "apa", "siapa", "kenapa", "gimana", "tapi", "tetap", "masih", "malah", "satu", "semua", "bikin", "momen", "saat", "ketika",
             "waktu", "pas", "langsung", "auto", "kok", "dapet", "dapat", "sampai", "ternyata", "kejadian", "cerita", "detik"}


def ntok(text: str) -> list[str]:
    return [t for t in re.sub(r"[^\w\s'-]", " ", str(text).lower(), flags=re.UNICODE).split() if t]


def headline_ok(text: str, vocab: set[str], max_words: int = 9) -> bool:
    """A context headline may describe ("momen ... bikin ... panik") but may never invent facts: every number must be spoken in the clip and at least
    half of the content words (>= 3 letters, not framing words) must be words of the transcript.  Names count as content words."""
    toks = ntok(text)
    if not 2 <= len(toks) <= max_words:
        return False
    if any(t.isdigit() and t not in vocab for t in toks):
        return False
    content = [t for t in toks if t not in FILLER_OK and len(t) > 2 and not t.isdigit()]
    if not content:
        return True
    return sum(1 for t in content if t in vocab) >= math.ceil(0.5 * len(content))


def pick_emph(text: str, hint=None, n: int = 2) -> list[str]:
    """Words to colour (UPPERCASE, as drawn): the model's hint when its words are in the headline, else the last content words (the payoff)."""
    words = str(text).upper().split()
    chosen: list[str] = []
    for h in hint or []:
        for w in str(h).upper().split():
            w2 = re.sub(r"[^\w'-]", "", w, flags=re.UNICODE)
            if w2 and any(re.sub(r"[^\w'-]", "", x, flags=re.UNICODE) == w2 for x in words) and w2 not in chosen:
                chosen.append(w2)
    if chosen:
        return chosen[:n]
    for w in reversed(words):
        w2 = re.sub(r"[^\w'-]", "", w, flags=re.UNICODE)
        if len(w2) > 2 and w2.lower() not in EMPH_SKIP and w2 not in chosen:
            chosen.append(w2)
        if len(chosen) >= n:
            break
    return list(reversed(chosen))


def teaser_range(span, clip_start: float, clip_end: float, begin_s: float, punch_s, seconds: float = 3.0, min_clip_s: float = 9.0):
    """(from_s, to_s) in SOURCE seconds of the muted flash, or None.
    1st choice: the scene of the hook line (`span` = (s, e) of the transcript lines the hook was built from; a long span flashes its last seconds).  2nd: the `seconds` just before the final
    punchline.  Never a copy of the clip's own opening seconds (|from - begin| >= seconds + 0.5) and always inside the clip."""
    sec = max(1.5, min(float(seconds), 4.0))
    if clip_end - clip_start < min_clip_s:
        return None
    cands = []
    if span:                                   # a short hook line: flash it from its first word; a long one (a whole story): its last seconds, where the payoff is
        cands.append(float(span[1]) - sec - 0.2 if float(span[1]) - float(span[0]) > sec + 0.5 else float(span[0]) - 0.15)
    if punch_s:
        cands.append(float(punch_s) - sec - 0.25)
    for a in cands:
        a = max(clip_start, min(a, clip_end - 0.3 - sec))
        b = a + sec
        if b <= clip_end - 0.3 and abs(a - float(begin_s)) >= sec + 0.5:
            return (round(a, 2), round(b, 2))
    return None


# ------------------------------------------------------------------------------------------------ kinetic headline
def _wrap(words: list[str], font, max_w: float, space_w: float, max_lines: int = 3) -> list[list[str]] | None:
    """Balanced wrap: the fewest lines that fit, then the partition with the narrowest widest line.  None when it needs more than max_lines."""
    n = len(words)
    w_len = [font.getlength(w) for w in words]

    def width(i, j):
        return sum(w_len[i:j]) + space_w * (j - i - 1)
    for k in range(1, max_lines + 1):
        best, best_w = None, None

        def rec(start, left, acc):
            nonlocal best, best_w
            if left == 1:
                if width(start, n) <= max_w:
                    ws = [width(a, b) for a, b in acc + [(start, n)]]
                    if best is None or max(ws) < best_w:
                        best, best_w = acc + [(start, n)], max(ws)
                return
            for cut in range(start + 1, n - left + 2):
                if width(start, cut) <= max_w:
                    rec(cut, left - 1, acc + [(start, cut)])
        if k <= n:
            rec(0, k, [])
        if best:
            return [words[a:b] for a, b in best]
    return None


def _ease_out_back(u: float) -> float:
    u = max(0.0, min(1.0, u))
    c1 = 2.2
    c3 = c1 + 1
    return 1 + c3 * (u - 1) ** 3 + c1 * (u - 1) ** 2


def make_opening_frames(text: str, outdir: Path, *, font_path, emph=None, accent: str = "#FFD23F", top: int = 278, bottom: int | None = None,
                        max_size: int = 118, min_size: int = 76, fps: int = 30, scrim: bool = True, gap_s: float = 0.09, width: int = 940) -> dict:
    """Kinetic headline: words pop in one by one (0.2 s each, 0.09 s apart, overshoot), accent words coloured, thick outline + soft shadow, optional dark
    scrim from the top so it reads on bright rooms.  Writes outdir/open-000.png ... and open-hold.png (the final look, held until the swipe).
    `top`/`bottom` bound the text block in the 1080x1920 frame (bottom = highest head top of the opening shots).  Returns the layout info."""
    from PIL import Image, ImageDraw, ImageFilter, ImageFont
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    words = str(text).upper().split()
    emph_set = {re.sub(r"[^\w'-]", "", w, flags=re.UNICODE) for w in (emph or [])}
    chosen = None
    for size in range(int(max_size), int(min_size) - 1, -4):
        font = ImageFont.truetype(str(font_path), size)
        lines = _wrap(words, font, float(width), font.getlength(" "))
        if not lines:
            continue
        line_h = int(size * 1.10)
        block = line_h * (len(lines) - 1) + size + 24
        if bottom is None or top + block <= bottom:
            chosen = (size, font, lines, line_h, block)
            break
    if chosen is None:                                           # nothing fits above the heads: smallest size, widest wrap allowed
        size = int(min_size)
        font = ImageFont.truetype(str(font_path), size)
        lines = _wrap(words, font, float(width), font.getlength(" "), max_lines=4) or [words]
        line_h = int(size * 1.10)
        chosen = (size, font, lines, line_h, line_h * (len(lines) - 1) + size + 24)
    size, font, lines, line_h, block = chosen
    space_w = font.getlength(" ")
    stroke = max(7, round(size * 0.105))
    layout = []                                                  # (word, x_left, y_top, is_accent)
    for li, ln in enumerate(lines):
        lw = sum(font.getlength(w) for w in ln) + space_w * (len(ln) - 1)
        x = (1080 - lw) / 2
        for w in ln:
            layout.append((w, x, top + li * line_h, re.sub(r"[^\w'-]", "", w, flags=re.UNICODE) in emph_set))
            x += font.getlength(w) + space_w
    acc_rgb = tuple(int(accent.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)) if re.match(r"^#[0-9a-fA-F]{6}$", accent) else (255, 210, 63)
    pad = stroke + 18

    def tile(word: str, is_acc: bool):
        wl = int(font.getlength(word)) + 2 * pad
        hl = int(size * 1.35) + 2 * pad
        t = Image.new("RGBA", (wl, hl), (0, 0, 0, 0))
        d = ImageDraw.Draw(t)
        sh = Image.new("RGBA", (wl, hl), (0, 0, 0, 0))
        ImageDraw.Draw(sh).text((pad, pad + 8), word, font=font, fill=(0, 0, 0, 200), stroke_width=stroke, stroke_fill=(0, 0, 0, 200))
        sh = sh.filter(ImageFilter.GaussianBlur(6))
        t.alpha_composite(sh)
        d.text((pad, pad), word, font=font, fill=(*(acc_rgb if is_acc else (255, 255, 255)), 255), stroke_width=stroke, stroke_fill=(0, 0, 0, 255))
        return t

    tiles = [tile(w, a) for w, _x, _y, a in layout]
    base = Image.new("RGBA", (1080, 1920), (0, 0, 0, 0))
    if scrim:
        grad = Image.new("L", (1, 1920), 0)
        gpx = grad.load()
        h_s = min(1100, top + block + 220)
        for yy in range(h_s):
            gpx[0, yy] = int(150 * (1 - yy / h_s) ** 1.6)
        sc = Image.new("RGBA", (1080, 1920), (0, 0, 0, 255))
        sc.putalpha(grad.resize((1080, 1920)))
        base.alpha_composite(sc)
    reveal_s = 0.04 + gap_s * (len(layout) - 1) + 0.22
    n_frames = int(math.ceil(reveal_s * fps)) + 1
    for k in range(n_frames):
        t = k / fps
        fr = base.copy()
        for j, ((w, x, y, a), tl) in enumerate(zip(layout, tiles)):
            u = (t - (0.04 + j * gap_s)) / 0.22
            if u <= 0:
                continue
            sc_f = 0.55 + 0.45 * _ease_out_back(u)
            alpha = min(1.0, u * 3.0)
            tw, th = tl.size
            tt = tl.resize((max(1, round(tw * sc_f)), max(1, round(th * sc_f))), Image.Resampling.LANCZOS) if abs(sc_f - 1) > 0.004 else tl
            if alpha < 0.999:
                tt = tt.copy()
                tt.putalpha(tt.getchannel("A").point(lambda v, al=alpha: int(v * al)))
            cx, cy = x + font.getlength(w) / 2, y + size * 0.55
            fr.alpha_composite(tt, (round(cx - tt.width / 2), round(cy - tt.height / 2)))
        fr.save(outdir / f"open-{k:03d}.png")
        if k == n_frames - 1:
            fr.save(outdir / "open-hold.png", optimize=True)
    return {"pattern": str(outdir / "open-%03d.png"), "frames": n_frames, "hold": str(outdir / "open-hold.png"), "reveal_s": round(reveal_s, 3),
            "size": size, "lines": [" ".join(l) for l in lines], "top": top, "bottom": top + block, "emph": sorted(emph_set), "words": len(words)}


# ------------------------------------------------------------------------------------------------ swipe panel
def make_swipe_png(dest: Path, *, label: str = "", mark=None, accent: str = "#E0A34A", bg: str = "#15120E", font=None, font_path=None,
                   panel_w: int = 1500, height: int = 1920) -> dict:
    """The branded wipe: dark panel, accent bar on the leading (left) edge, channel mark + name centred.  Slid right -> left it hides the cut: the panel is
    centred on the frame exactly when the clip cuts (x = (frame_w - panel_w) / 2), so the label sits in the middle of the screen at that moment.
    `mark` = a PIL image or a path (optional); `font` = a PIL font (e.g. brand_badge._font(88)) else `font_path`."""
    from PIL import Image, ImageDraw, ImageFilter, ImageFont
    acc = tuple(int(accent.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)) if re.match(r"^#[0-9a-fA-F]{6}$", accent) else (224, 163, 74)
    bgc = tuple(int(bg.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)) if re.match(r"^#[0-9a-fA-F]{6}$", bg) else (21, 18, 14)
    img = Image.new("RGBA", (panel_w, height), (*bgc, 255))
    lines = Image.new("RGBA", (panel_w, height), (0, 0, 0, 0))              # speed lines on their own layer, then blended (drawing RGBA on RGBA would punch holes)
    ld = ImageDraw.Draw(lines)
    for i in range(60, panel_w, 110):
        ld.rectangle([i, 0, i + 5, height], fill=(255, 255, 255, max(6, 26 - i // 70)))
    img.alpha_composite(lines)
    glow = Image.new("RGBA", (panel_w, height), (0, 0, 0, 0))               # soft accent glow along the leading edge
    ImageDraw.Draw(glow).rectangle([0, 0, 90, height], fill=(*acc, 70))
    img.alpha_composite(glow.filter(ImageFilter.GaussianBlur(26)))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 24, height], fill=(*acc, 255))
    d.rectangle([24, 0, 34, height], fill=(*acc, 255))
    cx, y_mid = panel_w // 2, height // 2
    mk = None
    if mark is not None:
        try:
            mk = Image.open(mark).convert("RGBA") if isinstance(mark, (str, Path)) else mark.convert("RGBA")
            if mk.height != 220:
                mk = mk.resize((max(1, round(mk.width * 220 / mk.height)), 220), Image.Resampling.LANCZOS)
        except Exception:  # noqa: BLE001 - a missing / broken mark must never break a render
            mk = None
    fnt = font or (ImageFont.truetype(str(font_path), 88) if font_path else ImageFont.load_default())
    tw = fnt.getlength(label)
    ty = y_mid + (60 if mk else -44)
    d.text((cx - tw / 2, ty), label, font=fnt, fill=(246, 241, 229, 255), stroke_width=2, stroke_fill=(0, 0, 0, 255))      # opaque: drawing a translucent stroke straight onto the RGBA panel would punch holes
    d.rectangle([cx - 90, ty + 118, cx + 90, ty + 124], fill=(*acc, 255))   # accent underline
    if mk:
        img.alpha_composite(mk, (round(cx - mk.width / 2), y_mid - 60 - mk.height))
    img.save(dest, optimize=True)
    return {"path": str(dest), "w": panel_w, "h": height, "label": label, "mark": bool(mk)}


# ------------------------------------------------------------------------------------------------ ffmpeg wiring
def swipe_window(offset: float, swipe_s: float) -> tuple[float, float]:
    return max(0.0, offset - swipe_s / 2.0), offset + swipe_s / 2.0


def swipe_blur_lines(label_in: str, label_out: str, t0: float, t1: float, sigma: float = 10.0) -> list[str]:
    """Horizontal motion blur for the swipe: two stacked gaussian blurs on the frame, the wide light one over most of the swipe and the narrow strong one around its
    fastest part (the smoothstep sweep is fastest in the middle), so the picture smears like a whip pan while the panel crosses and is sharp again at both ends."""
    d = max(0.05, t1 - t0)
    a0, a1, b0, b1 = t0 + 0.12 * d, t1 - 0.12 * d, t0 + 0.30 * d, t1 - 0.30 * d
    return [f"[{label_in}]gblur=sigma={sigma * 0.55:.1f}:sigmaV=0:steps=2:enable='between(t,{a0:.3f},{a1:.3f})'[{label_out}_mb]",
            f"[{label_out}_mb]gblur=sigma={sigma * 0.85:.1f}:sigmaV=0:steps=2:enable='between(t,{b0:.3f},{b1:.3f})'[{label_out}]"]


def overlay_graph(label: str, n_in: int, *, fps: int, offset: float, swipe_s: float, open_info: dict, swipe_png, total_s: float,
                  panel_w: int = 1500, frame_w: int = 1080, motion_blur: bool = False, blur_sigma: float = 10.0) -> tuple[list[str], list[str], str, int]:
    """(extra ffmpeg input args, filter lines, new video label, new input count).  Headline: the pop-in sequence then its held last frame until the
    swipe covers the screen; swipe: the branded panel eases right -> left across [offset - swipe_s/2, offset + swipe_s/2]."""
    args: list[str] = []
    g: list[str] = []
    reveal = float(open_info["reveal_s"])
    t0, t1 = swipe_window(offset, swipe_s)
    args += ["-framerate", str(fps), "-start_number", "0", "-i", str(open_info["pattern"])]
    i_seq, n_in = n_in, n_in + 1
    args += ["-loop", "1", "-framerate", str(fps), "-t", f"{offset + 0.5:.3f}", "-i", str(open_info["hold"])]
    i_hold, n_in = n_in, n_in + 1
    args += ["-loop", "1", "-framerate", str(fps), "-t", f"{total_s:.3f}", "-i", str(swipe_png)]
    i_sw, n_in = n_in, n_in + 1
    g.append(f"[{i_seq}:v]format=rgba,setpts=PTS-STARTPTS[oseq]")
    g.append(f"[{label}][oseq]overlay=0:0:format=auto:eof_action=pass:enable='lt(t,{reveal:.3f})'[vo1]")
    g.append(f"[{i_hold}:v]format=rgba[ohold]")
    g.append(f"[vo1][ohold]overlay=0:0:format=auto:eof_action=pass:enable='between(t,{reveal:.3f},{offset:.3f})'[vo2]")
    p = f"clip((t-{t0:.3f})/{max(0.05, swipe_s):.3f},0,1)"
    x = f"{frame_w}-({frame_w}+{panel_w})*pow({p},2)*(3-2*{p})"
    g.append(f"[{i_sw}:v]format=rgba[swp]")
    if motion_blur:
        g.append(f"[vo2][swp]overlay=x='{x}':y=0:format=auto:eof_action=pass:enable='between(t,{t0:.3f},{t1:.3f})'[vo3pre]")
        g += swipe_blur_lines("vo3pre", "vo3", t0, t1, blur_sigma)
    else:
        g.append(f"[vo2][swp]overlay=x='{x}':y=0:format=auto:eof_action=pass:enable='between(t,{t0:.3f},{t1:.3f})'[vo3]")
    return args, g, "vo3", n_in
