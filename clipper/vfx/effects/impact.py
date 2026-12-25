"""Impact (KUALITAS WP6, DESIGN_VFX_VISIBLE 2.1 / 2.2): the punchline hit that the eye really sees.  Stage: pixel (+ geom terms, + one overlay picture sequence).

Layers (intensity 2 = Hype / Komik, tables in presets/impact_flash.json, measured in the lab: visible 1.24 s instead of 0.36 s):
  * punch zoom on the face: 0 -> 15 % in 0.08 s, down to 8 % at +0.40 s, HELD to +1.0 s, released over 0.25 s (the hold is what makes it readable);
  * damped shake of 2.4 % of the width (covered by the overscan of the zoom);
  * ONE soft flash: brightness 0.24 * (1 - u)^2 over 0.35 s (a single rise and fall, WCAG-safe), saturation x1.35 for 0.4 s;
  * RGB split 16 px (3 frames) then 8 px (3 frames), zoom blur (mix of 3 scaled copies) for 3 frames;
  * ONE PNG sequence (assets.impact_seq): shock ring (r0 230 px, outside the face), radial speed lines, vignette pulse, text stamp (Bangers) - one input, one overlay.
`params["off"]` switches layers off per pack ("lines", "stamp", "rgb", "ring"; Clean / Cinematic).  `params["text"]` = stamp text.  `params["tail_hold_s"]` > 0 = the final impact:
the zoom is never released and the stamp never fades (the pipeline freezes the last frame for that long).  A camera cut (scene["cut_times"]) inside the hold ends the zoom / shake
one frame before it (the new shot starts at normal scale).  A stamp that finds no free box (between the face and the captions, or above the face once the title is gone) is left
out and reported in `meta.info.dropped` (`stamp_no_room`); the effect itself is never dropped for it.
"""
from __future__ import annotations

import math

from .. import assets
from ..context import FxCtx, FxOut, GeomTerms
from ..timeline import FPS, en, num
from ._geom import impact_flash_expr, impact_shake_exprs, impact_zoom_expr, lead_blank

STAGE = "pixel"
UP_S, DOWN_S, REL_S, SHAKE_S = 0.08, 0.32, 0.25, 0.5
BLUR_FRAMES = 3


def _next_cut(cuts, T: float, horizon: float) -> float | None:
    """First camera cut after the onset (>= 0.12 s later) and before the end of the hold: the zoom must end at it."""
    return min((float(c) for c in (cuts or []) if T + 0.12 <= float(c) < T + horizon), default=None)


def stamp_box_for(ctx: FxCtx, text: str, life_s: float):
    """Layout of the stamp for this item (1080x1920 canvas numbers + the output-size centre), or None."""
    S = ctx.scale
    scene = ctx.scene or {}
    T = ctx.f0 / FPS
    face = ctx.face
    fc = {"cx": face["cx"] / S, "cy": face["cy"] / S, "h": face["h"] / S} if face else None
    caps = [c["box"] for c in (scene.get("captions") or []) if c.get("box") and float(c.get("t0", 0)) < T + life_s and float(c.get("t1", 1e9)) > T]
    tz = scene.get("title_zone")
    until = float(scene.get("title_until") or 0.0)
    title_on = bool(tz) and T < until + 0.05
    lay = assets.stamp_layout(text, fc, caps, title_bottom=(float(tz[1]) if (tz and title_on) else None), above_ok=not title_on)
    return lay


def build(ctx: FxCtx) -> FxOut:
    p = ctx.params
    off = {str(x) for x in (p.get("off") or [])}
    S, W, H, L = ctx.scale, ctx.W, ctx.H, ctx.label
    f0 = ctx.f0
    T = f0 / FPS
    scene = ctx.scene or {}
    punch, settle = float(p.get("punch", 0.15)), float(p.get("settle", 0.08))
    hold_s = float(p.get("hold_s", 1.0))
    tail = float(p.get("tail_hold_s", 0.0) or 0.0) > 0.0
    total = scene.get("out_total")
    total = float(total) if total is not None else None
    horizon = (total - T) if (tail and total is not None) else hold_s + REL_S
    te = _next_cut(scene.get("cut_times"), T, horizon)
    te = None if te is None else te - 1.0 / FPS                         # the last frame BEFORE the cut
    geo_end = T + hold_s + REL_S if not tail else (total if total is not None else T + hold_s + REL_S)
    if te is not None:
        geo_end = min(geo_end, te)

    # ---- geometry: punch zoom on the face + damped shake -----------------------------------------------------------------------------------------------------------
    z = impact_zoom_expr(T, punch, settle, hold_s, up_s=UP_S, down_s=DOWN_S, rel_s=REL_S, te=te, tail=tail)
    amp = float(p.get("shake_pct", 0.024)) * W
    dx, dy = impact_shake_exprs(T, amp, k=float(p.get("shake_k", 6.0)), dur=SHAKE_S, te=te)
    fx, fy = 0.5, 0.40
    if ctx.face:
        fx = min(0.72, max(0.28, float(ctx.face["cx"]) / W))
        fy = min(0.62, max(0.25, float(ctx.face["cy"]) / H))
    # the zoom follows the face: crop x = (iw-W)*fx  =  (iw-W)/2 + W*P*(fx-0.5)  (iw - W = W*P), same on y against the stage's anchor ctx.ay
    dxs = [dx, f"{num(W * (fx - 0.5), 2)}*({z})"]
    dys = [dy, f"{num(H * (fy - ctx.ay), 2)}*({z})"]

    # ---- pixel: zoom blur (3 frames) -> flash + saturation -> RGB split ---------------------------------------------------------------------------------------------
    e3 = en(f0, f0 + BLUR_FRAMES)
    k1, k2 = float(p.get("blur_k1", 0.035)), float(p.get("blur_k2", 0.07))
    flash = impact_flash_expr(T, float(p.get("flash", 0.24)), float(p.get("flash_s", 0.35)))
    sat = float(p.get("sat", 0.35))
    lines = [f"[{ctx.label_in}]split=3[{L}a][{L}b][{L}c]"]
    for tag, k in (("b", k1), ("c", k2)):
        lines.append(f"[{L}{tag}]scale=w='trunc({W}*(1+{num(k)}*{e3})/2)*2':h='trunc({H}*(1+{num(k)}*{e3})/2)*2':eval=frame:flags=fast_bilinear,crop={W}:{H}[{L}{tag}2]")
    lines.append(f"[{L}a][{L}b2][{L}c2]mix=inputs=3:weights='1 1 1':enable='{e3}'[{L}m]")
    chain = f"[{L}m]eq=brightness='{flash}':saturation='1+{num(sat)}*{en(f0, f0 + int(round(0.4 * FPS)))}':eval=frame"
    rgb = int(round(ctx.px(float(p.get("rgb_px", 16)))))
    out = f"{L}o"
    if "rgb" not in off and rgb > 0:
        # `rgbashift` only takes RGB formats: put in the main chain it would convert EVERY frame of the clip yuv -> rgb -> yuv (chroma loss everywhere, even with `enable`).  So only the 6 frames
        # of the effect go through a side branch (trim -> gbrp -> rgbashift 16 px x3 frames, 8 px x3 frames -> yuv420p) that is laid back over the main picture for exactly those frames.
        lines.append(chain + f"[{L}p]")
        a, b = (f0 - 0.5) / FPS, (f0 + 6 - 0.5) / FPS
        lines.append(f"[{L}p]split=2[{L}p1][{L}p2]")
        lines.append(f"[{L}p2]trim=start={num(a, 3)}:end={num(b, 3)},format=gbrp,rgbashift=rh=-{rgb}:bh={rgb}:edge=smear:enable='{en(f0, f0 + 3)}',"
                     f"rgbashift=rh=-{max(1, rgb // 2)}:bh={max(1, rgb // 2)}:edge=smear:enable='{en(f0 + 3, f0 + 6)}',format=yuv420p,setpts=PTS-STARTPTS[{L}r0]")
        r_lab = lead_blank(lines, L, f"{L}r0", int(round(a * FPS)), ctx.W, ctx.H, FPS)
        lines.append(f"[{L}p1][{r_lab}]overlay=0:0:format=yuv420:eof_action=pass:enable='{en(f0, f0 + 6)}'[{out}]")
    else:
        lines.append(chain + f"[{out}]")

    # ---- overlay: ring + speed lines + vignette + stamp as ONE picture sequence ----------------------------------------------------------------------------------------
    cfg = {"ring": bool(p.get("ring", True)) and "ring" not in off, "lines": bool(p.get("lines", True)) and "lines" not in off,
           "vig": 0 if "vig" in off else int(p.get("vig", 120)), "stamp": bool(p.get("stamp", True)) and "stamp" not in off}
    text = str(p.get("text") or "").strip().upper()[:10] or None
    life = (total - T + 1.0 / FPS) if (tail and total is not None) else hold_s
    lay, info = None, {}
    if cfg["stamp"] and not text:
        cfg["stamp"] = False
        info.setdefault("dropped", []).append({"layer": "stamp", "why": "no_text"})
    if cfg["stamp"]:
        lay = stamp_box_for(ctx, text, life)
        if lay is None:
            cfg["stamp"] = False
            info.setdefault("dropped", []).append({"layer": "stamp", "why": "stamp_no_room"})
    n_seq = max(15, int(math.ceil(life * FPS)) + 1) if cfg["stamp"] else 15
    pat = assets.impact_seq(ctx.work, W, H, n_seq, cfg, ctx.face or {"cx": W / 2, "cy": H * 0.40, "h": 420 * S}, text if cfg["stamp"] else None,
                            (lay["xy"][0] * S, lay["xy"][1] * S) if lay else None, px=(lay["px"] if lay else 200), fade=not tail)
    if lay:
        info["stamp"] = {"text": text, "px": lay["px"], "xy": [round(lay["xy"][0] * S, 1), round(lay["xy"][1] * S, 1)], "where": lay["where"], "box": [round(v * S) for v in lay["box"]]}
    if tail:
        info["tail_hold_s"] = float(p.get("tail_hold_s"))
    if te is not None:
        info["cut_clamp_s"] = round(te, 3)
    q, o2 = f"{L}q", f"{L}x"
    ov = FxOut(stage="overlay",
               lines=[f"[{{IN0}}:v]format=rgba,setpts=PTS-STARTPTS+{num(T, 3)}/TB[{q}]", f"[{ctx.label_in}][{q}]overlay=0:0:format=yuv420:eof_action=pass[{o2}]"],
               inputs=[["-framerate", str(FPS), "-start_number", "0", "-i", pat]], label_out=o2,
               meta={"assets": [pat], "footprint": ([round(v * S) for v in lay["box"]] if lay else None), "info": info})
    f_end = max(int(math.ceil(geo_end * FPS)) + 1, f0 + n_seq, f0 + 12)
    return FxOut(stage=STAGE, lines=lines, label_out=out, geom=GeomTerms(z=[z], dx=dxs, dy=dys), also=[ov],
                 meta={"scale_dz": round(punch, 4), "flash": float(p.get("flash", 0.24) or 0.0) > 0.0, "window": [f0, f_end], "info": info})   # text_pop: no flash layer, so no flash-safety event
