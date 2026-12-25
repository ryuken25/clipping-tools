"""Time helpers of the VFX engine (pure).

All effect times are OUTPUT seconds snapped to the 25 fps grid.  A frame window [f0, f1) is turned into an ffmpeg expression with a half-frame
guard (`en`), so it selects exactly the frames f0..f1-1 whatever the float rounding of the pts is and it stays right in a preview window whose
pts are shifted (the expressions use absolute output time t, never the local frame counter).
"""
from __future__ import annotations

import math

FPS = 25


def frame(t: float, fps: int = FPS) -> int:
    """Nearest frame number of output time `t`."""
    return int(round(float(t) * fps))


def snap(t: float, fps: int = FPS) -> float:
    """`t` moved onto the frame grid."""
    return frame(t, fps) / float(fps)


def num(v: float, nd: int = 4) -> str:
    """Compact decimal for filter expressions (no exponent, no trailing zeros)."""
    s = f"{float(v):.{nd}f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def en(f0: int, f1: int, fps: int = FPS) -> str:
    """ffmpeg expression that is true for frames f0..f1-1 only (half-frame guards; `between` is inclusive at both ends)."""
    return f"between(t,{num((f0 - 0.5) / fps)},{num((f1 - 0.5) / fps)})"


def smoothstep(p: float) -> float:
    p = min(1.0, max(0.0, p))
    return p * p * (3.0 - 2.0 * p)


def out_back(p: float, overshoot: float = 0.25) -> float:
    """Ease-out-back, same formula as the ffmpeg expression of punch_in (c1 = 1.70158 * (1 + 2 * overshoot))."""
    p = min(1.0, max(0.0, p))
    c1 = 1.70158 * (1.0 + 2.0 * overshoot)
    return 1.0 + (c1 + 1.0) * (p - 1.0) ** 3 + c1 * (p - 1.0) ** 2


def ease_out_cubic(p: float) -> float:
    p = min(1.0, max(0.0, p))
    return 1.0 - (1.0 - p) ** 3


def finite(v, default: float = 0.0) -> float:
    try:
        f = float(v)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default
