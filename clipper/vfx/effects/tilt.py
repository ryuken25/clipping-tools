"""Tilt punch / jelly wobble: a rotated (rolled) close-up held over the window.  Stage: pixel.

Style card (data/style_refs/STYLE_CARD.md, 65.03 s): on a big laugh the reference cuts to a tight, strongly rolled close-up for ~1.2 s.
`tilt_punch`  : the roll eases out (cubic) to `angle_deg` within `up_s` and is held; `dir` = +1 / -1 picks the side.
`jelly_wobble`: a damped sine roll (`freq_hz`, `damp`) for an absurd / awkward beat.

The geom stage has no rotation, so this effect works on a trimmed copy of the window only: split -> trim to [f0, f1) -> rotate -> constant zoom k
-> centre crop -> overlay back with `enable` on the window (format=yuv420).  Frames outside the window are the untouched main branch, so they stay
bit-identical.  k is the smallest zoom whose centre W x H crop never shows the rotated frame's black corners:  k = cos(a) + max(H/W, W/H) * sin(a).
"""
from __future__ import annotations

import math

from ..context import FxCtx, FxOut
from ..timeline import FPS, en, num
from ._geom import lead_blank

STAGE = "pixel"


def cover_zoom(angle_deg: float, W: int, H: int) -> float:
    """Zoom factor that keeps a W x H crop of a frame rotated by `angle_deg` free of empty corners (pure)."""
    a = math.radians(abs(float(angle_deg)))
    return math.cos(a) + max(H / W, W / H) * math.sin(a)


def angle_expr(mode: str, t0: float, rad: float, p: dict) -> str:
    """ffmpeg expression of the roll angle (radians) at time t."""
    tau = f"(t-{num(t0)})"
    if mode == "wobble":
        return f"{num(rad, 5)}*sin(6.2832*{num(float(p.get('freq_hz', 3.5)), 3)}*{tau})*exp(-{num(float(p.get('damp', 3.5)), 3)}*{tau})"
    up = max(0.04, float(p.get("up_s", 0.12)))
    return f"{num(rad, 5)}*(1-pow(1-clip({tau}/{num(up)},0,1),3))"


def build(ctx: FxCtx) -> FxOut:
    p = ctx.params
    mode = "wobble" if (p.get("mode") == "wobble" or ctx.preset_id == "jelly_wobble") else "tilt"
    ang = max(0.5, min(12.0, float(p.get("angle_deg", 6.0))))
    sign = -1.0 if float(p.get("dir", 1)) < 0 else 1.0
    rad = sign * math.radians(ang)
    f0, f1 = ctx.f0, ctx.f1
    t0 = f0 / FPS
    k = cover_zoom(ang, ctx.W, ctx.H) * 1.01
    lo, hi = f0 - ctx.n0, f1 - ctx.n0
    L = ctx.label
    W, H = ctx.W, ctx.H
    lines = [
        f"[{ctx.label_in}]split=2[{L}m][{L}s]",
        f"[{L}s]trim=start_frame={max(0, lo)}:end_frame={max(1, hi)},"
        f"rotate=a='{angle_expr(mode, t0, rad, p)}':ow=iw:oh=ih:c=black:bilinear=1,"
        f"scale=w={2 * int(math.ceil(W * k / 2))}:h={2 * int(math.ceil(H * k / 2))}:flags=bicubic,"
        f"crop={W}:{H}:x='(iw-{W})/2':y='(ih-{H})/2',setpts=PTS-STARTPTS[{L}r0]",
    ]
    r_lab = lead_blank(lines, L, f"{L}r0", max(0, lo), W, H, FPS)
    lines.append(f"[{L}m][{r_lab}]overlay=0:0:format=yuv420:eof_action=pass:enable='{en(f0, f1)}'[{L}o]")
    return FxOut(stage=STAGE, lines=lines, label_out=f"{L}o",
                 meta={"scale_dz": round(k - 1.0, 4), "flash": False, "window": [f0, f1], "info": {"mode": mode, "angle_deg": ang * sign, "zoom": round(k, 4)}})
