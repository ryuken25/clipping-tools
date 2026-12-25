"""Clipping Tools VFX engine (P3).  Public surface:

    build_chain / strip_block / substitute_inputs / title_lines / title_rewrite    engine.py   (filter block of the render graph)
    load_presets / presets.public()                                                presets.py  (vfx/presets/*.json)
    PACKS / packs.resolve                                                          packs.py    (clean / hype / komik / cinematic / off; max_per_10s ceiling, no minimum)
    report.write / report.read                                                     report.py   (<slug>-vfx.json sidecar)
    mark_kinetic / kinetic_tag                                                     effects/kinetic.py

`select.py` (beat sheet -> items) is imported eagerly and `vfx.select` IS the selector function (`vfx.select(beats, pack, presets, pinned, scene)`);
the function carries the module's public names as attributes, so `from vfx import select as S; S.select(...)` and `S.heuristic_beats` keep working.
`flash.py` (flash gate) and `edit.py` (editor draft helpers) belong to other engineers and are imported lazily, so this package works while they do not exist.
"""
from __future__ import annotations

from . import packs, presets, report, timeline
from .effects.kinetic import mark_kinetic, tag as kinetic_tag
from .engine import (VfxChainError, assert_no_placeholders, build_chain, geom_stage, strip_block, substitute_inputs, title_lines, title_rewrite,
                     validate_lines)
from .packs import PACKS, resolve as resolve_pack
from .presets import ids, load_presets
from . import select as _select_module                       # the submodule (sys.modules["vfx.select"]) ...
from .select import (Selection, apply_judge, beat_block, density_ok, heuristic_beats, mark_cards, merge_zooms, scene_from_render, select, split_zooms)   # ... and the name `select` rebound to the function
for _n in dir(_select_module):                                # the function answers module-style access too (S.select, S.BEAT_ROLES ...)
    if not _n.startswith("__") and not hasattr(select, _n):
        setattr(select, _n, getattr(_select_module, _n))
select.select = select

__all__ = ["build_chain", "strip_block", "substitute_inputs", "title_lines", "title_rewrite", "geom_stage", "validate_lines", "assert_no_placeholders",
           "VfxChainError", "select", "apply_judge", "beat_block", "density_ok", "heuristic_beats", "scene_from_render", "merge_zooms", "split_zooms", "mark_cards", "Selection", "load_presets", "ids", "PACKS", "resolve_pack", "packs", "presets", "report", "timeline", "mark_kinetic", "kinetic_tag"]


def __getattr__(name: str):
    """Lazy access to the modules owned by other engineers (vfx.flash, vfx.edit)."""
    if name in ("flash", "edit"):
        import importlib
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(name)
