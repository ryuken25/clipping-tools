"""bw_flash: grayscale flash.  params: dur (0.5 s), fade_ms (180)."""
from ._common import gray3

KIND = "post"
DEFAULTS = {"dur": 0.5, "fade_ms": 180}


def post(canvas, ev, t, ctx):
    p = {**DEFAULTS, **(ev.get("params") or {})}
    if t < 0 or t > p["dur"]:
        return canvas
    fade = p["fade_ms"] / 1000.0
    a = 1.0 if t < p["dur"] - fade else max(0.0, (p["dur"] - t) / fade)
    g = gray3(canvas)
    if a >= 0.99:
        return g
    return (canvas.astype("float32") * (1 - a) + g.astype("float32") * a).astype("uint8")
