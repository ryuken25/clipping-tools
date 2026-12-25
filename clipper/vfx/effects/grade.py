"""Grade per mood (grade_film: eq + chroma tint with lutyuv + temporal grain) and light leak (procedural PNG blob drifting over the picture).  Stage: ambient.

`colorbalance` is NOT used: it only takes planar RGB / 4:4:4 formats, so ffmpeg converts EVERY frame, even those the timeline disables (pixels outside the window change).
Both are limited to the item window with the timeline `enable` (a whole-clip item simply spans the clip).  The leak is a numpy picture, not the
`gradients` source (slow at 1080x1920 and it leaves a red line at the right edge).  Mood table: preset field `extra.moods`, built-in copy below.
"""
from __future__ import annotations

from .. import assets
from ..context import FxCtx, FxOut, GeomTerms
from ..timeline import FPS, en, num

STAGE = "ambient"

MOODS = {
    "neutral": {"sat": 1.04, "con": 1.03, "gamma": 1.0, "du": 0, "dv": 0},
    "warm": {"sat": 1.08, "con": 1.05, "gamma": 0.98, "du": -4, "dv": 4},
    "cool": {"sat": 1.02, "con": 1.05, "gamma": 1.0, "du": 4, "dv": -3},
    "noir": {"sat": 0.35, "con": 1.18, "gamma": 0.95, "du": 0, "dv": 0},
}


def build(ctx: FxCtx) -> FxOut:
    if ctx.preset_id == "light_leak":
        return _leak(ctx)
    if ctx.preset_id == "drama_noir":
        return _noir(ctx)
    p = ctx.params
    moods = {**MOODS, **(p.get("moods") or {})}
    m = moods.get(str(p.get("mood") or p.get("default_mood") or "warm"), moods["neutral"])
    e = en(ctx.f0, ctx.f1)
    grain = int(p.get("grain", 6))
    out = f"{ctx.label}o"
    line = (f"[{ctx.label_in}]eq=saturation={num(m['sat'])}:contrast={num(m['con'])}:gamma={num(m['gamma'])}:enable='{e}',"
            f"lutyuv=u='clip(val+({int(m['du'])}),16,240)':v='clip(val+({int(m['dv'])}),16,240)':enable='{e}',"
            f"noise=c0s={grain}:c0f=t+u:c0_seed=5:enable='{e}'[{out}]")
    return FxOut(stage=STAGE, lines=[line], label_out=out, meta={"scale_dz": 0.0, "flash": False, "window": [ctx.f0, ctx.f1]})


def _leak(ctx: FxCtx) -> FxOut:
    p = ctx.params
    f0, f1 = ctx.f0, ctx.f1
    t0, t1 = f0 / FPS, f1 / FPS
    S = ctx.scale
    png = assets.leak(ctx.work, ctx.W, ctx.H, alpha=float(p.get("alpha", 0.25)))
    fd = min(0.4, max(0.05, (t1 - t0) / 3))
    lab, out = f"{ctx.label}k", f"{ctx.label}o"
    lines = [f"[{{IN0}}:v]format=rgba,setpts=PTS-STARTPTS+{num(t0)}/TB,fade=t=in:st={num(t0)}:d={num(fd)}:alpha=1,fade=t=out:st={num(t1 - fd)}:d={num(fd)}:alpha=1[{lab}]",
             f"[{ctx.label_in}][{lab}]overlay=x='{num(-200 * S, 1)}+{num(60 * S, 1)}*sin(t*0.7)':y='{num(-150 * S, 1)}+{num(40 * S, 1)}*sin(t*0.5)'"
             f":format=yuv420:eof_action=pass:enable='{en(f0, f1)}'[{out}]"]
    return FxOut(stage=STAGE, lines=lines, label_out=out,
                 inputs=[["-loop", "1", "-framerate", str(FPS), "-t", num(t1 - t0 + 0.2), "-i", png]],
                 meta={"scale_dz": 0.0, "flash": False, "window": [f0, f1], "assets": [png]})


def _noir(ctx: FxCtx) -> FxOut:
    """drama_noir (tegas lucu, mood sok_serius): fake-dramatic beat = saturation / contrast ramp into near black-and-white + a static vignette
    (eval=init) + a slow push-in (a geom piece in `also`).  The ramp (`ramp_s`) keeps the luminance step gradual (flash safety)."""
    p = ctx.params
    f0, f1 = ctx.f0, ctx.f1
    t0 = f0 / FPS
    e = en(f0, f1)
    r = f"clip((t-{num(t0)})/{num(max(0.08, float(p.get('ramp_s', 0.3))))},0,1)"
    sat, con = float(p.get("sat", 0.3)), float(p.get("con", 1.12))
    out = f"{ctx.label}o"
    line = (f"[{ctx.label_in}]eq=saturation='1-{num(1 - sat)}*{r}':contrast='1+{num(con - 1)}*{r}':eval=frame:enable='{e}',"
            f"vignette=angle={num(float(p.get('vignette', 0.6)))}:eval=init:enable='{e}'[{out}]")
    amount = float(p.get("push", 0.05))
    span = max(0.2, (f1 - f0) / FPS)
    q = f"clip((t-{num(t0)})/{num(span)},0,1)"
    push = FxOut(stage="geom", geom=GeomTerms(z=[f"{num(amount)}*{e}*({q}*{q}*(3-2*{q}))"]), meta={"window": [f0, f1]})
    return FxOut(stage=STAGE, lines=[line], label_out=out, also=[push], meta={"scale_dz": round(amount, 4), "flash": False, "window": [f0, f1]})
