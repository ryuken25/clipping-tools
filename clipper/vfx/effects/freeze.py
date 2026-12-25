"""Freeze frame + desaturation + vignette + label pill ("HENING").  Stage: retime (+ a label overlay as a secondary piece).

ONE chain does the retime: `loop` repeats frame F N times, the `select` drops the N-1 frames that follow, so the clip keeps its length and every
later frame stays in sync.  Frame numbers are stream indices, so they use `ctx.n0` (0 in a final render, `fa` in a preview window); the setpts
add `n0` back so the absolute output time survives in a preview window.  Vignette is `eval=init` (the `eval=frame` form costs about 80 ms per frame).
"""
from __future__ import annotations

from .. import assets
from ..context import FxCtx, FxOut
from ..timeline import FPS, en, num

STAGE = "retime"


def _pts(n0: int) -> str:
    return f"(N+{n0})/({FPS}*TB)" if n0 else f"N/({FPS}*TB)"


def build(ctx: FxCtx) -> FxOut:
    p = ctx.params
    f0 = ctx.f0
    n = max(2, int(p.get("frames", 20)))
    loc = f0 - ctx.n0
    sat, vig = float(p.get("sat", 0.2)), float(p.get("vignette", 0.8))
    e = en(f0, f0 + n)
    out = f"{ctx.label}r"
    line = (f"[{ctx.label_in}]loop=loop={n - 1}:size=1:start={loc},setpts={_pts(ctx.n0)},"
            f"select='not(between(n,{loc + n},{loc + 2 * n - 2}))',setpts={_pts(ctx.n0)},"
            f"hue=s='if({e},{num(sat)},1)':enable='{e}',vignette=angle={num(vig)}:eval=init:enable='{e}'[{out}]")
    main = FxOut(stage=STAGE, lines=[line], label_out=out, meta={"scale_dz": 0.0, "flash": False, "window": [f0, f0 + n]})
    text = str(p.get("text") or p.get("label") or "...")
    if text:
        if ctx.face:   # between the bottom of the face and the caption: just under the chin
            y = int(ctx.face["cy"] + ctx.face["h"] / 2 + ctx.px(24))
        else:
            y = int(ctx.H * 0.615)
        y = max(int(ctx.H * 0.3), min(y, int(ctx.H * 0.78)))
        png = assets.label(ctx.work, ctx.W, ctx.H, text, y)
        lab = f"{ctx.label}l"
        o2 = f"{ctx.label}t"
        main.also.append(FxOut(
            stage="overlay",
            lines=[f"[{{IN0}}:v]format=rgba,setpts=PTS-STARTPTS+{num(f0 / FPS)}/TB[{lab}]",
                   f"[{ctx.label_in}][{lab}]overlay=0:0:format=yuv420:eof_action=pass:enable='{e}'[{o2}]"],
            inputs=[["-loop", "1", "-framerate", str(FPS), "-t", num(n / FPS + 0.2), "-i", png]],
            label_out=o2, meta={"assets": [png], "window": [f0, f0 + n], "footprint": [0, y, ctx.W, y + int(ctx.px(190))]}))
    return main
