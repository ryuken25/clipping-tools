"""Preset loader / validator: `vfx/presets/<id>.json`.

    load_presets(template_id=None)   {id: preset} (only the presets a template may use when `template_id` is given)
    ids() / get(id) / canonical(id)  all ids / one preset / id with old aliases resolved ("slow_push_in" -> "slow_push")
    validate(raw)                    (preset | None, [errors])   never raises; a broken preset is skipped and logged in `LAST_WARNINGS`
    public()                         list for the UI (GET /api/vfx/presets): no internal numbers

Optional fields added to the design schema: `extra` (module constants such as the grade moods, merged UNDER the intensity params) and
`pair_min_intensity` (the paired SFX only from that intensity, default 1).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .effects import NAMES as EFFECTS

HERE = Path(__file__).resolve().parent
PRESET_DIR = HERE / "presets"
PREVIEW_DIR = HERE / "previews"

CATEGORIES = ("zoom", "impact", "shake", "freeze", "transition", "glitch", "light", "text", "retime", "comic", "grade")
WEIGHTS = ("heavy", "light", "ambient")
ANCHORS = ("beat_start", "beat_end", "last_word_end", "before_beat", "nearest_cut", "clip")
BEAT_ROLES = ("hook", "setup", "build", "reveal", "punchline", "final_punchline", "kaget", "canggung", "fail", "emosional", "transisi")
PAIR_ROLES = ("impact", "whoosh", "riser", "scratch", "glitch", "pop", "boing", "swoosh")
ALIASES = {"slow_push_in": "slow_push"}     # beat_fx.py still uses the old id

LAST_WARNINGS: list[str] = []
_CACHE: dict[str, dict] | None = None


def validate(raw) -> tuple[dict | None, list[str]]:
    """Schema check of ONE preset.  Returns (preset, errors); preset is None when it must be skipped."""
    err: list[str] = []
    if not isinstance(raw, dict):
        return None, ["preset is not an object"]
    r = dict(raw)

    def need(key, kinds, label=None):
        if key not in r or not isinstance(r[key], kinds) or isinstance(r[key], bool) and bool not in (kinds if isinstance(kinds, tuple) else (kinds,)):
            err.append(f"{key}: missing or wrong type")
            return False
        return True

    if need("id", str) and not re.fullmatch(r"[a-z0-9_]{2,32}", r["id"]):
        err.append("id: must match [a-z0-9_]{2,32}")
    need("name", str)
    if need("version", int) and r["version"] != 1:
        err.append("version: only 1 is known")
    for key, enum in (("category", CATEGORIES), ("weight", WEIGHTS), ("anchor", ANCHORS)):
        if need(key, str) and r[key] not in enum:
            err.append(f"{key}: {r[key]!r} not in {list(enum)}")
    if need("effect", str) and r["effect"] not in EFFECTS:
        err.append(f"effect: unknown module {r['effect']!r}")
    if need("roles", list):
        bad = [x for x in r["roles"] if x not in BEAT_ROLES]
        if bad:
            err.append(f"roles: unknown {bad}")
    r.setdefault("offset_s", 0.0)
    if not isinstance(r["offset_s"], (int, float)) or not -1.0 <= r["offset_s"] <= 1.0:
        err.append("offset_s: -1..1")
    if need("duration_s", (int, float)) and not 0.04 <= r["duration_s"] <= 8:
        err.append("duration_s: 0.04..8")
    inten = r.get("intensity")
    if not isinstance(inten, dict) or set(inten) != {"1", "2", "3"} or not all(isinstance(v, dict) for v in inten.values()):
        err.append("intensity: must be an object with the dict levels '1', '2', '3'")
    pair = r.get("pair_sfx_role", "missing")
    if pair == "missing" or (pair is not None and pair not in PAIR_ROLES):
        err.append(f"pair_sfx_role: null or one of {list(PAIR_ROLES)}")
    r.setdefault("sfx_offset_s", 0.0)
    if not isinstance(r["sfx_offset_s"], (int, float)) or not -0.3 <= r["sfx_offset_s"] <= 0.3:
        err.append("sfx_offset_s: -0.3..0.3")
    need("cooldown_s", (int, float))
    need("max_per_clip", int)
    for key in ("covers_face", "flash", "scale_change"):
        need(key, bool)
    if r.get("footprint") is not None:
        fp = r["footprint"]
        if not (isinstance(fp, dict) and isinstance(fp.get("w"), (int, float)) and isinstance(fp.get("h"), (int, float)) and isinstance(fp.get("anchors"), list) and fp["anchors"]):
            err.append("footprint: null or {w, h, anchors[]}")
    else:
        r["footprint"] = None
    for key in ("needs_silence", "needs_face", "at_cut"):
        r.setdefault(key, False)
    if need("templates", list) and not all(isinstance(x, str) for x in r["templates"]):
        err.append("templates: list of ids")
    r.setdefault("max_intensity_by_pack", {})
    r.setdefault("pair_min_intensity", 1)
    r.setdefault("extra", {})
    if need("css", dict) and "kind" not in r["css"]:
        err.append("css.kind missing")
    if need("preview", dict) and not (r["preview"].get("src") in ("real", "synthetic") and isinstance(r["preview"].get("t"), (int, float)) and isinstance(r["preview"].get("seconds"), (int, float))):
        err.append("preview: {src: real|synthetic, t, seconds}")
    return (None if err else r), err


def _load_all() -> dict[str, dict]:
    global _CACHE
    LAST_WARNINGS.clear()
    out: dict[str, dict] = {}
    for p in sorted(PRESET_DIR.glob("*.json")):
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            LAST_WARNINGS.append(f"{p.name}: unreadable ({exc}) -> skipped")
            continue
        preset, errs = validate(raw)
        if preset is not None and preset["id"] != p.stem:
            preset, errs = None, [f"id {preset['id']!r} differs from the file name"]
        if preset is None:
            LAST_WARNINGS.append(f"{p.name}: {'; '.join(errs)} -> skipped")
            continue
        out[preset["id"]] = preset
    _CACHE = out
    return out


def reload() -> dict[str, dict]:
    return _load_all()


def all_presets() -> dict[str, dict]:
    return _CACHE if _CACHE is not None else _load_all()


def canonical(pid: str) -> str:
    pid = str(pid or "")
    return ALIASES.get(pid, pid)


def get(pid: str) -> dict | None:
    return all_presets().get(canonical(pid))


def ids() -> list[str]:
    return sorted(all_presets())


def load_presets(template_id: str | None = None) -> dict[str, dict]:
    """{id: preset}; with a template id only the presets whose `templates` list contains it."""
    allp = all_presets()
    if not template_id:
        return dict(allp)
    return {k: v for k, v in allp.items() if template_id in v["templates"]}


def resolve_params(preset: dict, intensity: int, item_params: dict | None = None) -> dict:
    """preset["extra"] + preset["intensity"][level] + item params (later wins)."""
    i = str(min(3, max(1, int(intensity))))
    return {**preset.get("extra", {}), **preset["intensity"][i], **(item_params or {})}


_INTERNAL = ("intensity", "effect", "extra", "version")


def public() -> list[dict]:
    """Presets for the editor picker: everything the UI needs, nothing internal.  `preview_url` / `poster_url` only when the files exist."""
    out = []
    for pid, p in sorted(all_presets().items()):
        d = {k: v for k, v in p.items() if k not in _INTERNAL}
        d["levels"] = 3
        d["has_dur"] = any("dur_s" in lv for lv in p["intensity"].values()) or p["category"] in ("zoom", "light", "comic")
        d["preview_url"] = f"/api/vfx/previews/{pid}.mp4" if (PREVIEW_DIR / f"{pid}.mp4").is_file() else ""
        d["poster_url"] = f"/api/vfx/previews/{pid}.jpg" if (PREVIEW_DIR / f"{pid}.jpg").is_file() else ""
        out.append(d)
    return out
