"""quick_zoom: punch-in to the active speaker's face.  params: scale (1.5), in_ms (120), hold (0.9 s), out_ms (350)."""
from ._common import ease_in_out, ease_out

KIND = "geom"
DEFAULTS = {"scale": 1.5, "in_ms": 120, "hold": 0.9, "out_ms": 350}


def geom(ev, t, ctx):
    p = {**DEFAULTS, **(ev.get("params") or {})}
    a = max(0.0, float(p.get("in_ms", 120)) / 1000.0)
    h = max(0.0, float(p.get("hold", p.get("dur", 0.9))))
    o = max(0.0, float(p.get("out_ms", 350)) / 1000.0)
    if t < 0 or t > a + h + o:
        return 1.0, 0.0, 0.0
    if a > 0 and t < a:
        k = ease_out(t / a)
    elif t < a + h:
        k = 1.0
    elif o > 0:
        k = 1.0 - ease_in_out((t - a - h) / o)
    else:
        k = 0.0
    return 1.0 + (float(p["scale"]) - 1.0) * k, 0.0, 0.0

