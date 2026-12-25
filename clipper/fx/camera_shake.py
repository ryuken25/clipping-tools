"""camera_shake: short decaying shake of the main panel.  params: intensity (0.3), dur (0.3 s)."""
import math

KIND = "geom"
DEFAULTS = {"intensity": 0.3, "dur": 0.3}


def geom(ev, t, ctx):
    p = {**DEFAULTS, **(ev.get("params") or {})}
    if t < 0 or t > p["dur"]:
        return 1.0, 0.0, 0.0
    amp = 36.0 * float(p["intensity"]) * (1 - t / p["dur"])
    return 1.0 + 0.02 * float(p["intensity"]), amp * math.sin(t * 95.0), amp * 0.7 * math.sin(t * 131.0 + 1.3)
