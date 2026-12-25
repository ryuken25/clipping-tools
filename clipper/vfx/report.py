"""Render sidecar `<slug>-vfx.json` (written by the pipeline, read by QA, the editor backend and edit_render).  Shape: design section 2.3.

    write(path, sel, scene, vrep, *, label_in, first_input, n_inputs, pack, W=1080, H=1920, fps=25) -> dict
    read(path)  -> dict | None
    windows(sidecar, kinds=...) -> [(t0, t1)] for the QA gates that must ignore frames the effects change on purpose
"""
from __future__ import annotations

import json
from pathlib import Path

VERSION = 1
FLASHY = ("impact_flash",)
CUT_LIKE = ("whip_zoom", "rgb_glitch", "freeze_desat", "speed_ramp", "impact_flash")


def _get(o, key, default=None):
    if isinstance(o, dict):
        return o.get(key, default)
    return getattr(o, key, default)


def build(sel, scene, vrep, *, label_in, first_input, n_inputs, pack, W=1080, H=1920, fps=25, legacy_dropped=None, notes=None, dropped=None) -> dict:
    """Sidecar dict.  `vrep` is the report of engine.build_chain; `sel` the selector result (items / rejected / pairs, dict or object) or None.
    Selector fields (beat_id, beat_role, pinned, pair_sfx) are merged into the rendered items by id."""
    sel_items = {str(_get(i, "id")): i for i in (_get(sel, "items", []) or []) if _get(i, "id") is not None}
    pairs = {str(_get(p, "vfx")): p for p in (_get(sel, "pairs", []) or [])}
    items = []
    for n, it in enumerate(vrep.get("items", [])):
        iid = str(it.get("id", f"v{n}"))
        s = sel_items.get(iid)
        row = {"id": iid, "t": it["t"], "end": it["end"], "f0": it["f0"], "f1": it["f1"], "preset": it["preset"], "intensity": it["intensity"],
               "beat_id": it.get("beat_id") or _get(s, "beat_id"), "beat_role": it.get("beat_role") or _get(s, "beat_role"),
               "weight": it["weight"], "flash": it["flash"], "scale_dz": it["scale_dz"], "pinned": bool(it.get("pinned") or _get(s, "pinned", False)),
               "params": it.get("params") or {}, "face": it.get("face"), "window": it.get("window"), "assets": it.get("assets", []),
               "footprint": it.get("footprint"), "info": it.get("info"), "origin": it.get("origin") or _get(s, "origin", "plan"), "mandatory": bool(it.get("mandatory") or _get(s, "mandatory", False)),
               **({"judge": _get(s, "judge")} if _get(s, "judge") else {}),     # P5 v3 fix: the judge verdict (apply_judge) reaches the sidecar, vfx.justified reads it there
               **({"lowered_from": _get(s, "lowered_from")} if _get(s, "lowered_from") else {}), **({"shifted_from": _get(s, "shifted_from")} if _get(s, "shifted_from") is not None else {}), "zoom_legacy": bool(it.get("zoom_legacy") or _get(s, "zoom_legacy", False))}     # zoom_legacy: a plan zoom the pipeline moved into the chain (QA budget / calm_scale read it)
        pr = pairs.get(iid)
        if pr:                                  # KUALITAS WP6: Selection.pairs is always [] now; an old sidecar's pair_sfx is inert information, never an SFX event
            row["pair_sfx"] = {"t": _get(pr, "t"), "role": _get(pr, "kind"), "active": False}
        items.append(row)
    packd = dict(pack or {}) if isinstance(pack, dict) else {}
    return {"version": VERSION, "fps": fps, "W": W, "H": H, "label_in": label_in, "label_out": vrep.get("label_out", "vx"),
            "first_input": first_input, "n_inputs": n_inputs, "pack": packd, "items": items,
            "rejected": list(_get(sel, "rejected", []) or []) + list(vrep.get("rejected", [])),
            "title": vrep.get("title"), "ass": vrep.get("ass", []), "scene": scene if isinstance(scene, dict) else {},
            "legacy_zoom_dropped": [dict(d) for d in (legacy_dropped or [])],
            "notes": dict(notes or {}), "dropped": _dropped(sel, vrep, legacy_dropped, dropped)}


def _dropped(sel, vrep, legacy, given) -> list[dict]:
    """Every effect that did not make it, with the reason (stage plan / select / chain / zoom_stack).  QA prints it; a dropped PINNED item fails `vfx.present`."""
    out = [dict(d) for d in (given or [])]
    seen = {(d.get("preset"), str(d.get("t")), d.get("why")) for d in out}
    for r in list(vrep.get("rejected", []) or []):
        why = str(r.get("why") or "")
        if why == "no_pair_role":
            continue
        row = {"preset": r.get("preset"), "t": r.get("t"), "why": why, "stage": r.get("stage") or "chain", "pinned": bool(r.get("pinned")), "beat_id": r.get("beat_id")}
        if (row["preset"], str(row["t"]), why) not in seen:
            out.append(row)
    for it in vrep.get("items", []) or []:          # a LAYER of an effect that found no room (the stamp): listed, but the effect itself stays and is not "lost"
        for lay in ((it.get("info") or {}).get("dropped") or []):
            out.append({"preset": it.get("preset"), "t": it.get("t"), "why": lay.get("why"), "stage": "chain", "pinned": False, "beat_id": it.get("beat_id"), "layer": lay.get("layer")})
    for d in legacy or []:
        out.append({"preset": "punch_in", "t": d.get("t"), "why": d.get("why") or "zoom_stack", "stage": "zoom_stack", "pinned": False, "beat_id": None})
    return out


def write(path, sel, scene, vrep, **kw) -> dict:
    data = build(sel, scene, vrep, **kw)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return data


def read(path) -> dict | None:
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) and d.get("version") == VERSION else None


def windows(sidecar: dict | None, presets=CUT_LIKE, pad_frames: int = 1) -> list[tuple[float, float]]:
    """(t0, t1) seconds of the frames the listed presets change on purpose (a cut detector / freeze detector must look away there)."""
    if not sidecar:
        return []
    fps = float(sidecar.get("fps") or 25)
    out = []
    for it in sidecar.get("items", []):
        if it.get("preset") in presets:
            f0, f1 = (it.get("window") or [it["f0"], it["f1"]])[:2]
            out.append(((f0 - pad_frames) / fps, (f1 + pad_frames) / fps))
    return out
