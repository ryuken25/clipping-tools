"""Word slam (KUALITAS WP6, DESIGN_VFX_VISIBLE 2.5): the hook title is slammed in at the start, line by line, and the camera lands with it.  Stage: pixel (+ geom terms, + overlay).

Recipe (intensity 2, measured in the lab: visible 1.00 s instead of 0.08 s):
  * the title picture is split into its LINES (assets.title_lines: alpha profile); line 1 starts at t0, line 2 0.16 s later, each scale 2.3 -> 1 over 0.24 s (ease-out-back),
    alpha in 2 frames, Gaussian blur while it is big (done by PIL in assets.slam_seq, never by a `scale eval=frame`);
  * the camera lands with every line (+0.10 s): zoom bump +4 % `exp(-12 tau)` and an x shake of 11 px at 12 Hz `exp(-10 tau)`, on a 2.5 % overscan that is released smoothly;
  * the backdrop dips by 0.10 brightness (kept 0.2 s, back to 0 at 0.7 s) so the title reads - a dip, not a flash;
  * from t0 + 1 s the pipeline's own title overlay takes over (`engine.title_rewrite` hides it before that); the sequence ends on the very same picture.
The title picture comes from `scene["title_png"]` (or `params["title_png"]`).  Without it (preview, old caller) the effect falls back to the scale-only slam of `engine.title_lines`
(`FxOut.title` mode "scale").  Sound is not this module's business: the SFX of the beat belong to the SFX engine, nothing is paired here.
"""
from __future__ import annotations

from pathlib import Path

from .. import assets
from ..context import FxCtx, FxOut, GeomTerms
from ..timeline import FPS, num
from ._geom import slam_dip_expr, slam_terms

STAGE = "pixel"
HOLD_S = 1.0
BACK_K = 1.4


def title_picture(ctx: FxCtx) -> str | None:
    png = ctx.params.get("title_png") or (ctx.scene or {}).get("title_png")
    return str(png) if png and Path(str(png)).is_file() else None


def build(ctx: FxCtx) -> FxOut:
    p = ctx.params
    S, W, H, L = ctx.scale, ctx.W, ctx.H, ctx.label
    f0 = ctx.f0
    t0 = f0 / FPS
    gap, line_s = float(p.get("gap_s", 0.16)), max(0.08, float(p.get("line_s", p.get("dur_s", 0.24))))
    lines_n = 2
    png = title_picture(ctx)
    bands = assets.title_lines(png) if png else []
    if bands:
        lines_n = len(bands)
    landings = [t0 + k * gap + float(p.get("land_dt", 0.10)) for k in range(lines_n)]
    z, dx = slam_terms(t0, landings, bump=float(p.get("bump", 0.04)), bump_k=float(p.get("bump_k", 12.0)), shake_px=ctx.px(float(p.get("shake_px", 11.0))),
                       shake_k=float(p.get("shake_k", 10.0)), shake_hz=float(p.get("shake_hz", 12.0)), over=float(p.get("overscan", 0.025)), hold_s=HOLD_S)
    geom = GeomTerms(z=z, dx=[dx])
    dip = float(p.get("dip", 0.10))
    out = f"{L}o"
    lines = [f"[{ctx.label_in}]eq=brightness='{slam_dip_expr(t0, dip, float(p.get('dip_s', 0.7)))}':eval=frame[{out}]"] if dip > 0 else [f"[{ctx.label_in}]null[{out}]"]
    meta = {"scale_dz": 0.0, "flash": False, "window": [f0, f0 + int(round(HOLD_S * FPS)) + 1]}      # the camera bump is part of the slam, not a scale change of the shot
    base = dict(s0=float(p.get("s0", 2.3)), gap_s=gap, line_s=line_s, blur=ctx.px(float(p.get("blur", 6.0))))
    if png and bands:
        sq = f"{L}q"
        pat = assets.slam_seq(ctx.work, W, H, png, bands, base, n=int(round(HOLD_S * FPS)), back_k=BACK_K)
        ov = FxOut(stage="overlay",
                   lines=[f"[{{IN0}}:v]format=rgba,setpts=PTS-STARTPTS+{num(t0, 3)}/TB[{sq}]", f"[{ctx.label_in}][{sq}]overlay=0:0:format=yuv420:eof_action=pass[{L}x]"],
                   inputs=[["-framerate", str(FPS), "-start_number", "0", "-i", pat]], label_out=f"{L}x",
                   meta={"assets": [pat], "window": meta["window"]})
        meta["info"] = {"mode": "seq", "lines": [list(b) for b in bands], "title_png": png}
        title = {"mode": "seq", "t0": t0, "hold_s": HOLD_S, "s0": base["s0"], "dur": line_s, "lines": [list(b) for b in bands]}
        return FxOut(stage=STAGE, lines=lines, label_out=out, geom=geom, also=[ov], title=title, meta=meta)
    # fallback: no title picture known here -> the pipeline's title statements are rewritten with the scale-only slam (engine.title_lines)
    title = {"mode": "scale", "s0": base["s0"], "dur": line_s, "overshoot": float(p.get("overshoot", 0.06)), "blur": base["blur"], "t0": t0}
    meta["info"] = {"mode": "scale"}
    return FxOut(stage=STAGE, lines=lines, label_out=out, geom=geom, title=title, meta=meta)
