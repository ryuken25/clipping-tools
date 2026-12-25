"""Data contract between the engine and the effect modules (pure dataclasses).

Every effects/<name>.py module exposes

    STAGE = "pixel"                      # retime | geom | pixel | ambient | overlay | title | ass
    def build(ctx: FxCtx) -> FxOut: ...

`build` reads ONLY `ctx.label_in`, returns filter statements `[label_in]...[label_out]`, the extra ffmpeg input arguments those statements need
(referenced as `[{IN0}:v]`, `[{IN1}:v]`... = index inside this effect's own input list) and the label it ends in.  The geometric terms of every
zoom / shake / whip are NOT emitted by the effect: they travel in `FxOut.geom` and the engine merges them into the ONE scale+crop stage.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class FxCtx:
    fps: int                       # 25
    W: int                         # output size (1080x1920 final, 540x960 / 720x1280 preview)
    H: int
    t0: float                      # output seconds, snapped to the grid
    t1: float                      # exclusive end (frame round(t1*fps) is NOT part of the effect)
    intensity: int                 # 1..3 (already pack-capped)
    params: dict                   # preset["extra"] + preset["intensity"][str(i)] + item["params"]
    label_in: str                  # the effect must read only this label
    uid: str                       # unique per item: every label the effect makes starts with "fx" + uid
    n0: int = 0                    # frame number of the first frame of label_in (0 final, fa in a preview window)
    face: dict | None = None       # {"cx","cy","h"} output px at t0 (None = wide / unknown)
    work: Path | None = None       # cache dir for procedural assets
    scale: float = 1.0             # W / 1080: every pixel amount in params is for 1080 wide and is multiplied by this
    scene: dict | None = None      # optional scene (title_zone, captions, ...) for the overlay anchors
    preset_id: str = ""            # id of the preset the item came from
    ay: float = 0.46               # vertical crop anchor of the ONE geometric stage (engine.geom_stage): a zoom that follows a face shifts the crop by H * (face_y - ay) * zoom

    @property
    def f0(self) -> int:
        return int(round(self.t0 * self.fps))

    @property
    def f1(self) -> int:
        return max(self.f0 + 1, int(round(self.t1 * self.fps)))

    @property
    def label(self) -> str:
        """Label prefix of this item."""
        return "fx" + self.uid

    def px(self, v: float) -> float:
        """A pixel amount of the 1080 master in output pixels."""
        return float(v) * self.scale


@dataclass
class GeomTerms:
    """Contribution to the ONE geometric stage: Z = 1 + sum(z), DX = sum(dx), DY = sum(dy); every term is 0 outside its window."""
    z: list[str] = field(default_factory=list)
    dx: list[str] = field(default_factory=list)
    dy: list[str] = field(default_factory=list)


@dataclass
class FxOut:
    stage: str                     # "retime" | "geom" | "pixel" | "ambient" | "overlay" | "title" | "ass"
    lines: list[str] = field(default_factory=list)          # filter statements label_in -> label_out (empty for geom / title / ass)
    inputs: list[list[str]] = field(default_factory=list)   # extra ffmpeg input args, referenced as [{IN0}:v], [{IN1}:v] ...
    label_out: str = ""
    geom: GeomTerms | None = None
    title: dict | None = None      # word_slam: {"s0", "dur", "overshoot", "blur", "t0"} applied by engine.title_lines
    ass: dict | None = None        # kinetic: {"t", "peak", "up_ms", "down_ms", "tag"}
    also: list["FxOut"] = field(default_factory=list)        # secondary pieces of the same effect (e.g. the label overlay of a freeze)
    meta: dict = field(default_factory=dict)                 # {"scale_dz", "flash", "window": [f0, f1], "assets": [...], "footprint": [x0,y0,x1,y1]|None, "at_cut": bool}
