"""slow_zoom: Ken Burns.  params: from (1.0), to (1.12), dur (3 s)."""
from ._common import ease_in_out

KIND = "geom"
DEFAULTS = {"from": 1.0, "to": 1.12, "dur": 3.0}


def geom(ev, t, ctx):
    p = {**DEFAULTS, **(ev.get("params") or {})}
    if t < 0:
        return 1.0, 0.0, 0.0
    if t > p["dur"]:
        return float(p["to"]), 0.0, 0.0
    return p["from"] + (p["to"] - p["from"]) * ease_in_out(t / p["dur"]), 0.0, 0.0
