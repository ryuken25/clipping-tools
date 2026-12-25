"""Slow-mo ramp before a punchline: 0.5x for N output frames, then a jump back in sync (duration unchanged).  Stage: retime.

Source frames F..F+N/2 are shown twice as long (the gaps are filled by `framerate` with blended frames), the frames F+N/2..F+N-1 are dropped.  After
the `select` the frame counter N is shifted by the dropped frames, so the part after the window gets `N + (N_win - half)` (design pitfall 6).
The audio is NOT touched, so the selector only allows this in a window without words.
"""
from __future__ import annotations

from ..context import FxCtx, FxOut
from ..timeline import FPS

STAGE = "retime"


def build(ctx: FxCtx) -> FxOut:
    n = max(4, int(ctx.params.get("frames", 12)))
    half = n // 2
    F = ctx.f0 - ctx.n0
    shift = f"{ctx.n0}+" if ctx.n0 else ""
    pts = f"{shift}if(lt(N,{F}),N,if(lt(N,{F + half}),{F}+2*(N-{F}),N+{n - half}))"
    out = f"{ctx.label}r"
    line = (f"[{ctx.label_in}]select='not(between(n,{F + half},{F + n - 1}))',setpts='({pts})/({FPS}*TB)',"
            f"framerate=fps={FPS}:interp_start=0:interp_end=255:scene=100[{out}]")
    return FxOut(stage=STAGE, lines=[line], label_out=out, meta={"scale_dz": 0.0, "flash": False, "window": [ctx.f0, ctx.f0 + n]})
