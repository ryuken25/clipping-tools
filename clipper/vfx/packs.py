"""VFX packs (clean / hype / komik / cinematic / off) and the resolution of a template's `vfx` block against a pack.

    resolve(block, override=None) -> effective dict, or None when the pack is "off" / the block is disabled

A template block uses sentinels for "take the pack's value": intensity 0, budget_heavy_per_10s < 0, no_vfx_first_s < 0, max_per_clip 0, empty
allowed / banned lists, hook_interrupt "auto".  `override` (candidate["v2"]["vfx_pack"] -> {"pack": "hype"}) wins key by key over the block.
`max_per_10s` (pack default: hype / komik 2, clean / cinematic 1) is the CEILING of effects in any sliding 10 s window (mandatory effects and kinetic keywords count);
there is no minimum and nothing fills the clip up to a density (KUALITAS WP6: fewer effects, but right ones).  A legacy `min_per_10s` in a template block is read as `max_per_10s`.
`mandatory` (default True) = word slam in the first second + final impact are pinned: see vfx/guarantee.py.
`impact_off` = layers of the impact recipe a pack switches off (DESIGN_VFX_VISIBLE 2.4); `stamp_texts` = reaction words of the impact stamp.
Budget rule (used by the selector and the QA gate): at most ceil(b) heavy effects in any 10 s window and round(3*b) in any 30 s window.
"""
from __future__ import annotations

import copy
import math

STAMP_REACTIONS = ("WKWKWK", "NGAKAK", "ANJIR!", "HAH?!")      # final-punchline stamp (and the fallback when the keyword of a punchline is doubtful)
PACKS: dict[str, dict] = {
    "off": {"intensity": 0},
    "clean": {"intensity": 1, "max_per_10s": 1.0, "impact_off": ["lines", "stamp", "rgb"], "stamp_texts": [], "budget_heavy_per_10s": 1.0, "no_vfx_first_s": 1.0, "hook_interrupt": "punch_in", "max_per_clip": 6, "cap_intensity": 2,
              "allowed": ["punch_in", "impact_flash", "camera_shake", "slow_push", "spotlight", "whip_zoom", "kinetic_keyword", "freeze_desat"],
              "banned": ["rgb_glitch", "comic_speedlines", "comic_halftone", "comic_burst", "shockwave", "speed_ramp", "light_leak"], "ambient": []},
    "hype": {"intensity": 2, "max_per_10s": 2.0, "impact_off": [], "stamp_texts": list(STAMP_REACTIONS), "budget_heavy_per_10s": 2.0, "no_vfx_first_s": 0.8, "hook_interrupt": "word_slam", "max_per_clip": 12, "cap_intensity": 3,
             "allowed": ["punch_in", "impact_flash", "camera_shake", "rgb_glitch", "whip_zoom", "word_slam", "kinetic_keyword", "shockwave", "speed_ramp", "freeze_desat",
                         "tilt_punch", "jelly_wobble", "drama_noir", "text_pop"],
             "banned": ["comic_speedlines", "comic_halftone", "comic_burst", "grade_film", "light_leak"], "ambient": []},
    "komik": {"intensity": 2, "max_per_10s": 2.0, "impact_off": [], "stamp_texts": list(STAMP_REACTIONS), "budget_heavy_per_10s": 2.0, "no_vfx_first_s": 0.8, "hook_interrupt": "word_slam", "max_per_clip": 12, "cap_intensity": 3,
              "allowed": ["comic_speedlines", "comic_halftone", "comic_burst", "impact_flash", "camera_shake", "punch_in", "rgb_glitch", "freeze_desat", "whip_zoom", "shockwave", "word_slam",
                           "tilt_punch", "jelly_wobble", "text_pop"],
              "banned": ["spotlight", "slow_push", "grade_film", "light_leak", "kinetic_keyword"], "ambient": []},
    "cinematic": {"intensity": 1, "max_per_10s": 1.0, "impact_off": ["lines", "stamp", "rgb", "ring"], "stamp_texts": [], "budget_heavy_per_10s": 0.7, "no_vfx_first_s": 1.5, "hook_interrupt": "punch_in", "max_per_clip": 6, "cap_intensity": 2,
                  "allowed": ["slow_push", "spotlight", "punch_in", "freeze_desat", "speed_ramp", "whip_zoom", "light_leak", "grade_film", "drama_noir"],
                  "banned": ["rgb_glitch", "comic_speedlines", "comic_halftone", "comic_burst", "shockwave", "word_slam"], "ambient": ["grade_film"]},
}
NAMES = tuple(PACKS)
DEFAULT_PACK = "clean"


def resolve(block: dict | None, override: dict | None = None) -> dict | None:
    """Template `vfx` block (+ per-clip override) -> effective pack dict; None when VFX are off.  Never raises."""
    b = dict(block or {})
    b.update({k: v for k, v in (override or {}).items() if v is not None})
    name = str(b.get("pack") or DEFAULT_PACK)
    if name not in PACKS:
        name = DEFAULT_PACK
    if name == "off" or (block is not None and block.get("enabled") is False and not (override or {}).get("pack")):
        return None
    base = copy.deepcopy(PACKS[name])

    def num(key, sentinel_ok):
        v = b.get(key)
        return v if isinstance(v, (int, float)) and not isinstance(v, bool) and sentinel_ok(v) else base[key]

    eff = {
        "pack": name,
        "intensity": int(num("intensity", lambda v: v > 0)),
        "budget_heavy_per_10s": float(num("budget_heavy_per_10s", lambda v: v >= 0)),
        "no_vfx_first_s": float(num("no_vfx_first_s", lambda v: v >= 0)),
        "max_per_clip": int(num("max_per_clip", lambda v: v > 0)),
        "cap_intensity": int(base["cap_intensity"]),
        "max_per_10s": float(_max_per_10s(b, base)),                      # ceiling of effects in any 10 s window (mandatory + kinetic included); no minimum exists
        "impact_off": list(base.get("impact_off") or []),
        "stamp_texts": list(base.get("stamp_texts") or []),
        "mandatory": b.get("mandatory") is not False,                    # word slam in 0-1 s + impact frame on the final punchline are pinned from the template
        "hook_interrupt": base["hook_interrupt"],
        "ambient": list(base["ambient"]),
    }
    hi = b.get("hook_interrupt")
    if hi in ("none", "punch_in", "word_slam"):
        eff["hook_interrupt"] = hi
    allowed = [x for x in (b.get("allowed") or []) if isinstance(x, str)]
    banned = [x for x in (b.get("banned") or []) if isinstance(x, str)]
    eff["allowed"] = allowed or list(base["allowed"])
    eff["banned"] = sorted(set(base["banned"]) | set(banned))      # a template can only ban more, never un-ban the pack's list
    eff["allowed"] = [x for x in eff["allowed"] if x not in eff["banned"]]
    eff["ambient"] = [x for x in eff["ambient"] if x not in eff["banned"]]
    return eff


def _max_per_10s(b: dict, base: dict) -> float:
    """Template / override value > 0 wins; a legacy `min_per_10s` > 0 is read as the ceiling (templates.py warns); else the pack's."""
    for key in ("max_per_10s", "min_per_10s"):
        v = b.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
            return float(v)
    return float(base["max_per_10s"])


def window_limit(max_per_10s: float) -> int:
    """Whole effects allowed in any 10 s window for a `max_per_10s` ceiling (2.0 -> 2, 1.0 -> 1, 0.7 -> 1)."""
    return max(1, int(math.floor(float(max_per_10s) + 1e-9)))


def heavy_limits(budget_heavy_per_10s: float) -> tuple[int, int]:
    """(max heavy effects in any 10 s window, in any 30 s window)."""
    b = float(budget_heavy_per_10s)
    return int(math.ceil(b - 1e-9)), int(round(3 * b))
