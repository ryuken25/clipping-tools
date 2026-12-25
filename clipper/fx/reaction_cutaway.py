"""reaction_cutaway: potong cepat 0.6-1.5s ke wajah yang bereaksi (close-up), lalu balik.
Default untuk reaksi tawa / kaget setelah punchline.
Params: dur (0.6-1.5s), target (speaker name / 'others'), scale (1.2-1.35x close-up).
"""
from __future__ import annotations

KIND = "geom"
DEFAULTS = {"dur": 1.1, "scale": 1.25}


def geom(ev: dict, t: float, ctx: dict) -> tuple[float, float, float]:
    p = {**DEFAULTS, **(ev.get("params") or {})}
    dur = float(p.get("dur", 1.1))
    if t < 0 or t > dur:
        return 1.0, 0.0, 0.0
    scale = float(p.get("scale", 1.25))
    return scale, 0.0, 0.0
