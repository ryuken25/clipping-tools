"""The 15 effect modules (+ tilt: tilt_punch / jelly_wobble, tegas lucu).  Each exposes STAGE and build(ctx: FxCtx) -> FxOut (see vfx/context.py)."""
from __future__ import annotations

import importlib

NAMES = ("punch_in", "impact", "shake", "freeze", "whip", "glitch", "spotlight", "push", "word_slam", "kinetic", "shockwave", "speed_ramp", "comic", "grade", "tilt")


def get(name: str):
    """Effect module by name (ValueError for an unknown one)."""
    if name not in NAMES:
        raise ValueError(f"unknown vfx effect {name!r}")
    return importlib.import_module(f"{__name__}.{name}")
