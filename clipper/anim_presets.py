"""Text-animation presets shared by the renderer (ASS tags / ffmpeg overlay expressions) and the editor's live preview (CSS / JS).

ONE contract: every preset is plain numbers, so Python builds the ASS override tags / filter expressions from the same spec the browser interpolates
(`GET /api/anim-presets` serves `public()`).  The choice lives in `edits.anim` (per clip) with the template default underneath:

    anim = {"caption": {"word": "pop", "in": "none", "out": "none"},     # word: how each caption word appears (and the keyword's mid-animation)
            "title":   {"in": "fade", "out": "none"},                    # the hook title painted at the top
            "logo":    {...}}                                            # see logo intro (anim_presets.LOGO)

The DEFAULTS reproduce what the renderer always did (word pop, title fade-in 0.25 s) byte for byte, so a clip without `anim` renders exactly as before.
"""
from __future__ import annotations

BS = chr(92)

# ---- caption words: how a word appears when it is spoken.  alpha0 = starting opacity (1 = visible), scale0 = starting scale in %, ms = how long it takes,
# bounce = overshoot (% above 100 reached at 55 % of the time), rot = wobble in degrees (+-rot, settles to 0), blur0 = starting blur radius.
CAPTION_WORD = {
    "none":   {"label": "Tanpa animasi", "ms": 0, "alpha0": 1.0, "scale0": 100, "bounce": 0, "rot": 0, "blur0": 0},
    "pop":    {"label": "Pop (bawaan)", "ms": 100, "alpha0": 0.30, "scale0": 95, "bounce": 0, "rot": 0, "blur0": 0},
    "bounce": {"label": "Memantul", "ms": 170, "alpha0": 0.0, "scale0": 60, "bounce": 15, "rot": 0, "blur0": 0},
    "zoom":   {"label": "Zoom masuk", "ms": 140, "alpha0": 0.0, "scale0": 140, "bounce": 0, "rot": 0, "blur0": 0},
    "fade":   {"label": "Fade", "ms": 160, "alpha0": 0.0, "scale0": 100, "bounce": 0, "rot": 0, "blur0": 0},
    "shake":  {"label": "Goyang", "ms": 120, "alpha0": 0.35, "scale0": 100, "bounce": 0, "rot": 4, "blur0": 0},
    "blur":   {"label": "Blur ke tajam", "ms": 180, "alpha0": 0.0, "scale0": 100, "bounce": 0, "rot": 0, "blur0": 10},
}
# ---- caption card (applies to the whole card: first / last event of a card)
CAPTION_IN = {"none": {"label": "Tanpa", "ms": 0}, "fade": {"label": "Fade masuk", "ms": 140}}
CAPTION_OUT = {"none": {"label": "Tanpa", "ms": 0}, "fade": {"label": "Fade keluar", "ms": 140}, "shrink": {"label": "Mengecil", "ms": 140}}

# ---- title (hook) painted at the top.  in/out: kind fade | slide (px, y direction) | pop (scale around the title's centre)
TITLE_IN = {
    "none":       {"label": "Langsung muncul", "kind": "none", "ms": 0},
    "fade":       {"label": "Fade (bawaan)", "kind": "fade", "ms": 250},
    "slide_down": {"label": "Turun dari atas", "kind": "slide", "ms": 320, "dy": -260},
    "slide_up":   {"label": "Naik dari bawah", "kind": "slide", "ms": 320, "dy": 160},
    "drop":       {"label": "Jatuh memantul", "kind": "slide", "ms": 420, "dy": -420, "bounce": True},
}
TITLE_OUT = {
    "none":     {"label": "Tetap sampai habis", "kind": "none", "ms": 0},
    "fade":     {"label": "Fade keluar", "kind": "fade", "ms": 250},
    "slide_up": {"label": "Naik keluar", "kind": "slide", "ms": 320, "dy": -260},
}

# ---- logo intro: the channel's mark animates in over the first seconds (edits.logo = {style, seconds, size, pos, at}); default none
LOGO = {
    "none":  {"label": "Tanpa intro logo"},
    "pop":   {"label": "Pop memantul di tengah"},
    "fade":  {"label": "Fade di tengah"},
    "slide": {"label": "Geser masuk lalu keluar"},
    "zoom":  {"label": "Zoom dari besar"},
}
LOGO_POS = {"center": 0.5, "top": 0.27, "bottom": 0.73}
LOGO_DEFAULT = {"style": "none", "seconds": 1.2, "size": 42, "pos": "center", "at": 0.0}
LOGO_RANGES = {"seconds": (0.6, 3.0), "size": (20, 90), "at": (0.0, 60.0)}

DEFAULTS = {"caption": {"word": "pop", "in": "none", "out": "none"}, "title": {"in": "fade", "out": "none"}}


def normalise(anim: dict | None) -> dict:
    """The effective choice: DEFAULTS under `anim`, unknown ids fall back to the default (never an exception: a typo must not stop a render)."""
    a = anim if isinstance(anim, dict) else {}
    cap = a.get("caption") if isinstance(a.get("caption"), dict) else {}
    tit = a.get("title") if isinstance(a.get("title"), dict) else {}
    return {"caption": {"word": cap.get("word") if cap.get("word") in CAPTION_WORD else DEFAULTS["caption"]["word"],
                        "in": cap.get("in") if cap.get("in") in CAPTION_IN else "none",
                        "out": cap.get("out") if cap.get("out") in CAPTION_OUT else "none"},
            "title": {"in": tit.get("in") if tit.get("in") in TITLE_IN else DEFAULTS["title"]["in"],
                      "out": tit.get("out") if tit.get("out") in TITLE_OUT else "none"}}


def is_default(anim: dict | None) -> bool:
    return normalise(anim) == normalise(None)


def validate(anim) -> list[str]:
    """Problems with a user-supplied `anim` ([] = fine).  Used by edit_core.validate_edits."""
    if not isinstance(anim, dict):
        return ["anim harus object"]
    bad = []
    pools = {"caption": {"word": CAPTION_WORD, "in": CAPTION_IN, "out": CAPTION_OUT}, "title": {"in": TITLE_IN, "out": TITLE_OUT}}
    for grp, keys in pools.items():
        g = anim.get(grp)
        if g is None:
            continue
        if not isinstance(g, dict):
            bad.append(f"anim.{grp} harus object")
            continue
        for k, v in g.items():
            if k not in keys:
                bad.append(f"anim.{grp}.{k} tidak dikenal")
            elif v not in keys[k]:
                bad.append(f"anim.{grp}.{k}: preset '{v}' tidak ada")
    for k in anim:
        if k not in pools:
            bad.append(f"anim.{k} tidak dikenal")
    return bad


# ------------------------------------------------------------------ captions -> ASS override tags
def _alpha_hex(visible: float) -> str:
    """ASS alpha is transparency: 00 = opaque, FF = invisible."""
    return "%02X" % round(255 * (1.0 - max(0.0, min(1.0, visible))))


def caption_word_tags(preset: str) -> tuple[str, str]:
    """(alpha tags, scale/extra tags) of the word that is being spoken now.  For 'pop' with the template's numbers use caption_word_tags_pop (byte compatible)."""
    p = CAPTION_WORD.get(preset) or CAPTION_WORD["pop"]
    ms = int(p["ms"])
    if ms <= 0:
        return BS + "alpha&H00&", BS + "fscx100" + BS + "fscy100"
    alpha = BS + "alpha&H" + _alpha_hex(p["alpha0"]) + "&" + BS + "t(0," + str(ms) + "," + BS + "alpha&H00&)" if p["alpha0"] < 1.0 else BS + "alpha&H00&"
    sc = ""
    if p["bounce"]:
        peak = 100 + int(p["bounce"])
        t1 = round(ms * 0.55)
        sc = (BS + "fscx%d" % p["scale0"] + BS + "fscy%d" % p["scale0"] + BS + "t(0,%d," % t1 + BS + "fscx%d" % peak + BS + "fscy%d" % peak + ")" +
              BS + "t(%d,%d," % (t1, ms) + BS + "fscx100" + BS + "fscy100)")
    elif p["scale0"] != 100:
        sc = BS + "fscx%d" % p["scale0"] + BS + "fscy%d" % p["scale0"] + BS + "t(0,%d," % ms + BS + "fscx100" + BS + "fscy100)"
    else:
        sc = BS + "fscx100" + BS + "fscy100"
    if p["rot"]:
        r, q = int(p["rot"]), max(1, ms // 3)
        sc += BS + "frz-%d" % r + BS + "t(0,%d," % q + BS + "frz%d)" % r + BS + "t(%d,%d," % (q, 2 * q) + BS + "frz-%d)" % (r // 2 or 1) + BS + "t(%d,%d," % (2 * q, ms) + BS + "frz0)"
    if p["blur0"]:
        sc += BS + "blur%d" % p["blur0"] + BS + "t(0,%d," % ms + BS + "blur0)"
    return alpha, sc


def card_fade_tag(in_id: str, out_id: str, first: bool, last: bool) -> str:
    """`\\fad(in,out)` for the first / last event of a card ('' when nothing applies)."""
    fi = int(CAPTION_IN.get(in_id, CAPTION_IN["none"])["ms"]) if first else 0
    fo = int(CAPTION_OUT.get(out_id, CAPTION_OUT["none"])["ms"]) if (last and out_id == "fade") else 0
    return BS + "fad(%d,%d)" % (fi, fo) if (fi or fo) else ""


def card_shrink_tag(out_id: str, last: bool, event_ms: int) -> str:
    """The shrink-out: the last event scales down during its final part."""
    if not (last and out_id == "shrink"):
        return ""
    ms = int(CAPTION_OUT["shrink"]["ms"])
    a = max(0, event_ms - ms)
    return BS + "t(%d,%d," % (a, event_ms) + BS + "fscx70" + BS + "fscy70" + BS + "alpha&HFF&)"


# ------------------------------------------------------------------ title -> ffmpeg overlay
def title_overlay_expr(in_id: str, out_id: str, t_in: float, t_out: float | None) -> tuple[str, str]:
    """(fade chain on the PNG input, y expression of the overlay).  The fade filter handles fade in/out; slides move the overlay with an eased expression.
    t_in = when the title appears (s), t_out = when it leaves (s) or None (stays)."""
    tin, tout = TITLE_IN[in_id], TITLE_OUT[out_id]
    fades = []
    if tin["kind"] == "fade":
        fades.append(f"fade=t=in:st={t_in:.3f}:d={tin['ms'] / 1000:.3f}:alpha=1")
    if t_out is not None and tout["kind"] == "fade":
        fades.append(f"fade=t=out:st={max(0.0, t_out - tout['ms'] / 1000):.3f}:d={tout['ms'] / 1000:.3f}:alpha=1")
    y = "0"
    if tin["kind"] == "slide":
        d = tin["ms"] / 1000
        p = f"clip((t-{t_in:.3f})/{d:.3f},0,1)"
        ease = f"(1-pow(1-{p},3))" if not tin.get("bounce") else f"(1-pow(1-{p},3)*cos({p}*9.4248))"
        y = f"{tin['dy']}*(1-{ease})"
    if t_out is not None and tout["kind"] == "slide":
        d = tout["ms"] / 1000
        p = f"clip((t-{max(0.0, t_out - d):.3f})/{d:.3f},0,1)"
        y = f"({y})+{tout['dy']}*pow({p},2)"
    return ",".join(fades), y


# ------------------------------------------------------------------ for the UI
def public() -> dict:
    def lst(d):
        return [{"id": k, **v} for k, v in d.items()]
    return {"caption": {"word": lst(CAPTION_WORD), "in": lst(CAPTION_IN), "out": lst(CAPTION_OUT)}, "title": {"in": lst(TITLE_IN), "out": lst(TITLE_OUT)}, "defaults": DEFAULTS,
            "logo": {"style": lst(LOGO), "pos": [{"id": k, "label": {"center": "Tengah", "top": "Atas", "bottom": "Bawah"}[k], "y": v} for k, v in LOGO_POS.items()],
                     "default": LOGO_DEFAULT, "ranges": {k: list(v) for k, v in LOGO_RANGES.items()}}}


def logo_normalise(cfg: dict | None) -> dict:
    c = cfg if isinstance(cfg, dict) else {}
    out = dict(LOGO_DEFAULT)
    if c.get("style") in LOGO:
        out["style"] = c["style"]
    if c.get("pos") in LOGO_POS:
        out["pos"] = c["pos"]
    for k, (lo, hi) in LOGO_RANGES.items():
        try:
            v = float(c.get(k, out[k]))
            out[k] = max(lo, min(hi, v))
        except (TypeError, ValueError):
            pass
    out["size"] = int(round(out["size"]))
    return out


def logo_validate(cfg) -> list[str]:
    if not isinstance(cfg, dict):
        return ["logo harus object"]
    bad = []
    for k, v in cfg.items():
        if k == "style":
            if v not in LOGO:
                bad.append(f"logo.style: '{v}' tidak ada")
        elif k == "pos":
            if v not in LOGO_POS:
                bad.append(f"logo.pos: '{v}' tidak ada")
        elif k in LOGO_RANGES:
            lo, hi = LOGO_RANGES[k]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= float(v) <= hi:
                bad.append(f"logo.{k} harus angka {lo:g}-{hi:g}")
        else:
            bad.append(f"logo.{k} tidak dikenal")
    return bad


def logo_graph(src_idx: int, base: str, cfg: dict, out: str = "vlogo", W: int = 1080, H: int = 1920) -> list[str]:
    """Two graph lines: the logo input `[src_idx:v]` animated (scale / fade / slide) and overlaid on `[base]` -> `[out]`.  The input's clock is moved to the clip's clock
    (setpts + `at`), so every expression uses the clip time `t`."""
    c = logo_normalise(cfg)
    st, T, at, size = c["style"], float(c["seconds"]), float(c["at"]), int(c["size"])
    p_in = f"clip((t-{at:.3f})/0.300,0,1)"
    p_out = f"clip((t-{at + T - 0.25:.3f})/0.250,0,1)"
    ease = f"(1-pow(1-{p_in},3))"
    scale = "1"
    if st == "pop":
        scale = f"(0.55+0.45*(1-pow(1-{p_in},3)*cos({p_in}*9.4248)))"
    elif st == "zoom":
        scale = f"(1.7-0.7*{ease})"
    x = "(W-w)/2"
    if st == "slide":
        x = f"(W-w)/2+{W}*(pow({p_out},2)-(1-{ease}))"
    y = f"{int(round(H * LOGO_POS[c['pos']]))}-h/2"
    base_px = int(round(W * size / 100.0))
    fades = f"fade=t=in:st={at:.3f}:d=0.200:alpha=1,fade=t=out:st={at + T - 0.25:.3f}:d=0.250:alpha=1" if st != "slide" else f"fade=t=in:st={at:.3f}:d=0.100:alpha=1"
    return [f"[{src_idx}:v]format=rgba,setpts=PTS+{at:.3f}/TB,scale=w='{base_px}*{scale}':h=-1:eval=frame,{fades}[lg]",
            f"[{base}][lg]overlay=x='{x}':y='{y}':format=auto:eof_action=pass:enable='between(t,{at:.3f},{at + T:.3f})'[{out}]"]
