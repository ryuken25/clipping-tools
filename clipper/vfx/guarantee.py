"""VFX wajib: the TWO effects of a clip are GUARANTEED, not hoped for.  Pure module: no ffmpeg, no files, no network.

Why it exists: the P5 clips were planned with 5 effects each but the user saw none.  The plan items arrived at the renderer as they were written (a word slam at 1.4 s that made the
title appear 1.4 s late, intensity 1 effects of 4 frames, a plan with `vfx: []` meaning "zero effects") and nothing checked the outcome.  This module is the "pinned" half (word slam
+ final impact come from the template, never from luck); `vfx.visible` is the measuring half.

KUALITAS WP6 (K4): there is NO density filler any more.  `min_per_10s` is gone (the pack has a CEILING, `max_per_10s`, enforced by the selector); `fill_density` is a deprecated stub
that does nothing.  Every other effect has to earn its place on a strong beat (see vfx.select).  What stays here:

    apply_mandatory(rows, beats, pack, presets, scene, *, word_slam_ok) -> (rows, info)   plan rows (OUTPUT seconds) + the two template effects, pinned
    stamp_text(beat, scene, pack, *, final, seed)                       -> str | None      text of the impact stamp (beat keyword + "!", or a reaction word)
    tail_hold_s(items)                                                   -> float           seconds the pipeline must freeze the last frame (0.6 for a final impact near the end)
    dropped_rows(rejected, extra=())                                    -> [{"preset","t","why","stage","pinned"}]  what the report lists as dropped
    graph_presence(graph_text, sidecar, ass_text)                       -> {item id: bool}  does the effect really sit in the ffmpeg graph / the caption file
    present_findings(sidecar, graph_text, ass_text, dur_s)              -> {"ok", "problems", "n", ...}  the data of the `vfx.present` gate (no minimum count)

Rows are dicts: t, preset, intensity, beat_role, beat_id, pinned, params, end?, origin ("plan" | "mandatory" | "beat"), mandatory.
"""
from __future__ import annotations

import math
import re

from . import packs as _packs
from .timeline import FPS, snap

TAIL_HOLD_S = 0.6            # the last frame is held this long when the final impact sits within TAIL_TRIGGER_S of the end (stamp + zoom stay, the end sting plays on it)
TAIL_TRIGGER_S = 1.0
CUT_CLEAR_S = 0.12           # an effect starts at least this long after a camera cut (and not just before the next one)
CUT_SHIFT_S = 0.10           # ... so an onset on a cut moves to cut + 0.10 s

SLAM_WINDOW_S = 1.0          # the word slam sits inside the first second (it replaces the title's own fade-in: a later slam = a title that shows up late)
IMPACT_ADOPT_S = 1.5         # a plan impact frame this close to the final punchline IS the mandatory one
LIGHT_ROLES = ["build", "setup", "reveal", "kaget", "punchline", "transisi", "fail", "canggung", "emosional", "hook"]
NOT_AN_EFFECT = ("no_pair_role",)            # Selection.rejected also holds the SFX pairs the template has no sound for: that is not a dropped effect


def _f(v, d=0.0) -> float:
    try:
        x = float(v)
        return x if math.isfinite(x) else d
    except (TypeError, ValueError):
        return d


def _preset(presets: dict, pid: str) -> dict:
    from . import presets as _p
    return (presets or {}).get(pid) or _p.get(pid) or {}


def _dur(pr: dict, intensity: int) -> float:
    row = (pr.get("intensity") or {}).get(str(intensity)) or {}
    return max(1.0 / FPS, _f(row.get("dur_s")) or _f(pr.get("duration_s"), 0.4))


def intensity_floor(pack: dict, preset: str) -> int:
    """Hype / komik: the two mandatory effects are never weaker than intensity 2 (intensity 1 = 4 frames of a title pop, a single faint flash frame)."""
    if preset in ("word_slam", "impact_flash") and str((pack or {}).get("pack")) in ("hype", "komik"):
        return 2
    return 1


def _clamp_i(i, lo=1, hi=3) -> int:
    return max(lo, min(hi, int(_f(i, 2) or 2)))


def final_beat(beats) -> dict | None:
    """The beat the impact frame belongs to: the last final_punchline, else the last punchline."""
    bl = [b for b in (beats or []) if isinstance(b, dict) and str(b.get("role")) in ("final_punchline", "punchline")]
    fin = [b for b in bl if b.get("role") == "final_punchline"]
    pick = fin or bl
    return max(pick, key=lambda b: _f(b.get("t"))) if pick else None


def _last_word_end(scene, b) -> float:
    ends = [_f(s[1]) for s in (scene.get("speech") or []) if _f(b["t"]) - 0.05 <= _f(s[1]) <= _f(b["end"]) + 0.3]
    return max(ends) if ends else _f(b["end"])


def impact_anchor(scene, b: dict) -> tuple[float, dict]:
    """P5 v4 (E): where the final impact lands.  Returns (time of a word END in output seconds, info).  The impact does not QUOTE a word (its stamp is a reaction word), so a doubtful
    SPELLING must not move it or drop it; only an unmeasured TIMING does.  Ladder over the words of the beat (scene["words"] rows [s, e, is_kw, spelling_ok, timing_ok]):
      1. the last word, spelling and timing fine                                  -> its end                                   rule "last_word"
      2. the last word with a doubtful spelling but a measured timing (aligned)   -> its end (the aligned end of the word)     rule "last_word_ragu_spelling"
      3. the last word has no measured timing: the last word of the beat that does   -> its end, `shifted_from` = the old end rule "last_timed_word"
      4. no word of the beat has a measured timing                                 -> the loudest point of the beat (`scene["energy"]` [[t, dB]])  rule "energy_peak"
      5. nothing to go on                                                          -> the old speech-span end, `rule` "speech_end" (the gate says so: HARD stays, reason is clear)"""
    lo, hi = _f(b["t"]) - 0.05, _f(b["end"]) + 0.3
    rows = sorted([w for w in (scene.get("words") or []) if lo <= _f(w[1]) <= hi], key=lambda w: _f(w[1]))
    spell = lambda w: len(w) > 3 and bool(w[3])           # noqa: E731
    timed = lambda w: (bool(w[4]) if len(w) > 4 else True)   # noqa: E731
    if rows:
        last = rows[-1]
        if spell(last) and timed(last):
            return _f(last[1]), {"rule": "last_word"}
        if timed(last):
            return _f(last[1]), {"rule": "last_word_ragu_spelling"}
        good = [w for w in rows if timed(w)]
        if good:
            return _f(good[-1][1]), {"rule": "last_timed_word", "shifted_from": round(_f(last[1]), 3)}
    en = [e for e in (scene.get("energy") or []) if _f(b["t"]) <= _f(e[0]) <= _f(b["end"]) + 0.3]
    if en:
        t_pk = max(en, key=lambda e: _f(e[1]))
        return _f(t_pk[0]), {"rule": "energy_peak", "db": round(_f(t_pk[1]), 1)}
    return _last_word_end(scene, b), {"rule": "speech_end"}


def apply_mandatory(rows: list[dict], beats, pack: dict, presets: dict, scene: dict, *, word_slam_ok: bool = True) -> tuple[list[dict], dict]:
    """Plan rows + the template's two pinned effects.  Returns (rows, info); info = {"word_slam": {...}, "impact": {...}, "adjusted": [...], "enabled": bool}.
    Nothing is silent: every move / adoption / refusal is in `info`."""
    info: dict = {"enabled": bool((pack or {}).get("mandatory", True)), "adjusted": []}
    rows = [dict(r) for r in rows]
    for r in rows:
        r.setdefault("origin", "plan")
    if not info["enabled"] or not pack:
        return rows, info
    scene = scene if isinstance(scene, dict) else dict(scene or {})
    allowed = set(pack.get("allowed") or [])
    banned = set(pack.get("banned") or [])
    offset = _f(scene.get("offset"), 0.0)
    total = _f(scene.get("out_total"), 1e9)
    cuts = [_f(c) for c in (scene.get("cut_times") or [])]

    # ---- word slam in the first second (or, when the title cannot slam, the pack's hook effect) -------------------------------------------------------
    hi = pack.get("hook_interrupt")
    want = "word_slam" if hi == "word_slam" and "word_slam" in allowed and "word_slam" not in banned else ("punch_in" if hi in ("word_slam", "punch_in") else None)
    if want == "word_slam" and not word_slam_ok:
        want = "punch_in" if "punch_in" in allowed else None
        info["word_slam"] = {"status": "fallback", "why": "judul tidak bisa di-slam (tanpa judul besar / gaya judul lain): efek hook = punch_in"}
    if want is None:
        info.setdefault("word_slam", {"status": "unavailable", "why": f"paket {pack.get('pack')} tidak punya efek hook"})
    else:
        same = sorted([r for r in rows if r["preset"] == want], key=lambda r: _f(r["t"]))
        if want == "punch_in":                                  # any hook-time scale effect counts
            same = [r for r in same if _f(r["t"]) - offset <= SLAM_WINDOW_S]
        if same:
            keep = same[0]
            for extra in same[1:]:
                if want == "word_slam":                         # one title, one slam
                    rows.remove(extra)
                    info["adjusted"].append({"preset": want, "t": round(_f(extra["t"]), 3), "why": "duplikat word slam dibuang (judul cuma satu)", "stage": "mandatory"})
            if _f(keep["t"]) - offset > SLAM_WINDOW_S and want == "word_slam":
                info["adjusted"].append({"preset": want, "from": round(_f(keep["t"]), 3), "to": round(offset, 3), "why": "word slam dipindah ke detik 0 (judul muncul bersama slam)", "stage": "mandatory"})
                keep["t"] = offset
                keep.pop("end", None)
            keep["pinned"], keep["mandatory"] = True, True
            lo = intensity_floor(pack, want)
            if _clamp_i(keep.get("intensity"), 1, 3) < lo:
                info["adjusted"].append({"preset": want, "from_intensity": keep.get("intensity"), "to_intensity": lo, "why": "intensitas dinaikkan agar terlihat", "stage": "mandatory"})
                keep["intensity"] = lo
                keep.pop("end", None)
            info.setdefault("word_slam", {"status": "adopted", "t": round(_f(keep["t"]), 3)})
        else:
            pr = _preset(presets, want)
            i = max(intensity_floor(pack, want), 1 if want == "punch_in" else 2)
            row = {"t": offset, "preset": want, "intensity": i, "beat_role": "hook", "beat_id": None, "pinned": True, "mandatory": True, "origin": "mandatory", "params": {}}
            if pr:
                rows.append(row)
                info.setdefault("word_slam", {"status": "placed", "t": round(offset, 3)})
            else:
                info.setdefault("word_slam", {"status": "unavailable", "why": f"preset {want} tidak ada"})
        if want == "word_slam" and "word_slam" not in info:
            info["word_slam"] = {"status": "placed"}

    # ---- impact frame on the final punchline ------------------------------------------------------------------------------------------------------------
    if "impact_flash" in allowed and "impact_flash" not in banned:
        pr = _preset(presets, "impact_flash")
        fb = final_beat(beats)
        anchor_info: dict = {}
        if fb is not None:
            t_anchor, anchor_info = impact_anchor(scene, fb)
            t_imp = t_anchor + _f(pr.get("offset_s"), -0.04)
            role = "final_punchline" if fb.get("role") == "final_punchline" else "punchline"
            why_at = f"akhir kata terakhir beat {fb.get('id')} ({fb.get('role')})" + ("" if anchor_info.get("rule") == "last_word" else f" [{anchor_info.get('rule')}]")
        else:
            sp = [_f(s[1]) for s in (scene.get("speech") or []) if _f(s[1]) <= total + 1e-6]
            t_imp = (max(sp) if sp else total - 0.5) + _f(pr.get("offset_s"), -0.04)
            role = "final_punchline"
            why_at = "akhir ucapan terakhir (tidak ada beat final)"
        cap = int(((pr.get("max_intensity_by_pack") or {}).get((pack or {}).get("pack"))) or 3)
        i0 = min(max(intensity_floor(pack, "impact_flash"), 1), cap)
        # the recipe is long (zoom hold ~1.25 s): the effect may run past the end of the clip, so only the onset has to leave a few frames of picture (the stamp, the zoom hold and the
        # tail freeze do the rest).  Earlier versions pulled the onset back by the effect's duration, i.e. off the punchline.
        t_imp = snap(max(offset + 0.5, min(t_imp, total - 0.25)))
        while t_imp > total - 0.2 and t_imp > offset + 0.5:
            t_imp = snap(t_imp - 1.0 / FPS)
        t_cut, moved = clear_of_cuts(t_imp, cuts, hi=min(total - 0.2, t_imp + 0.3))
        if moved:
            info["adjusted"].append({"preset": "impact_flash", "from": round(t_imp, 3), "to": round(t_cut, 3), "why": "onset jatuh di potongan kamera: digeser ke 0,1 dtk sesudahnya", "stage": "mandatory"})
            t_imp = t_cut
        near = sum(1 for c in cuts if abs(c - t_imp) <= 0.5)
        if near >= 2 and i0 > 1:                               # flash safety: a flash on top of two camera cuts = lower intensity first, never remove
            i0 = 1
            info["adjusted"].append({"preset": "impact_flash", "t": round(t_imp, 3), "to_intensity": 1, "why": "dekat 2 potongan kamera: intensitas flash diturunkan (bukan dibuang)", "stage": "flash_safety"})
        cand = sorted([r for r in rows if r["preset"] == "impact_flash" and (abs(_f(r["t"]) - t_imp) <= IMPACT_ADOPT_S or r.get("mandatory"))], key=lambda r: abs(_f(r["t"]) - t_imp))
        if cand:
            keep = cand[0]
            keep["pinned"], keep["mandatory"] = True, True
            keep["beat_role"] = keep.get("beat_role") or role
            if _clamp_i(keep.get("intensity"), 1, 3) < i0 or _clamp_i(keep.get("intensity"), 1, 3) > cap:
                keep["intensity"] = i0
                keep.pop("end", None)
            info["impact"] = {"status": "adopted", "t": round(_f(keep["t"]), 3), "at": why_at, "anchor": anchor_info}
            row = keep
        elif pr:
            row = {"t": t_imp, "preset": "impact_flash", "intensity": i0, "beat_role": role, "beat_id": (fb or {}).get("id"), "pinned": True, "mandatory": True,
                   "origin": "mandatory", "params": {}}
            rows.append(row)
            info["impact"] = {"status": "placed", "t": round(t_imp, 3), "at": why_at, "anchor": anchor_info}
        else:
            row = None
            info["impact"] = {"status": "unavailable", "why": "preset impact_flash tidak ada"}
        if row is not None:
            prm = dict(row.get("params") or {})
            prm.setdefault("off", list(pack.get("impact_off") or []))
            txt = stamp_text(fb, scene, pack, final=(role == "final_punchline"), seed=_f(row["t"]))
            if txt and "text" not in prm:
                prm["text"] = txt
            if total - _f(row["t"]) < TAIL_TRIGGER_S:
                prm["tail_hold_s"] = TAIL_HOLD_S
                info["impact"]["tail_hold_s"] = TAIL_HOLD_S
                info["tail_hold_s"] = TAIL_HOLD_S
            row["params"] = prm
    else:
        info["impact"] = {"status": "unavailable", "why": f"paket {pack.get('pack')} tidak mengizinkan impact_flash"}
    # the word slam is capped by the pack as well (Clean: intensity 1)
    for r in rows:
        if r.get("mandatory") and r.get("preset") == "word_slam":
            cap = int(((_preset(presets, "word_slam").get("max_intensity_by_pack") or {}).get((pack or {}).get("pack"))) or 3)
            if _clamp_i(r.get("intensity"), 1, 3) > cap:
                r["intensity"] = cap
    return rows, info


def clear_of_cuts(t: float, cuts, *, lo: float | None = None, hi: float | None = None) -> tuple[float, bool]:
    """An effect must not start ON a camera cut (the cut swallows it: lab, onset within 0.12 s of a cut = invisible).  t within CUT_CLEAR_S of a cut moves to cut + CUT_SHIFT_S
    (grid-snapped).  The move must stay inside [lo, hi] when given, else the time is left alone.  Returns (t, moved)."""
    for c in sorted(_f(x) for x in (cuts or [])):
        if abs(t - c) < CUT_CLEAR_S - 1e-9:
            t2 = math.ceil((c + CUT_SHIFT_S) * FPS - 1e-6) / FPS          # up to the next frame: the shifted onset must be >= cut + 0.10 s after snapping too
            if (lo is None or t2 >= lo) and (hi is None or t2 <= hi):
                return t2, True
            return t, False
    return t, False


_STOP = frozenset("yang dan di ke dari ini itu nya aja sih lah deh dong kok kan ya tuh mah nih lu gue gw lo aku kamu dia kita kami mereka ada udah sudah mau bisa jadi karena tapi atau kalau kalo buat sama dengan untuk pada juga masih lagi emang memang cuma".split())


def stamp_text(beat, scene, pack, *, final: bool = False, seed: float = 0.0) -> str | None:
    """Text of the impact stamp.  Punchline: the keyword of the beat (its longest real word, 3-9 letters) + "!" (<= 10 characters); final punchline, a beat without a usable
    word, or a keyword that is doubtful (`ragu`): a reaction word of the pack.  Clean / Cinematic have no stamp (None)."""
    reactions = [r for r in ((pack or {}).get("stamp_texts") or []) if r]
    if not reactions or "stamp" in ((pack or {}).get("impact_off") or []):
        return None
    pick = reactions[int(abs(seed) * 25) % len(reactions)]
    if final:
        return reactions[0] if (pack or {}).get("pack") == "hype" else pick
    ragu = {str(x).lower() for x in ((scene or {}).get("ragu_words") or [])}
    kw = re.sub(r"[^A-Za-zÀ-ɏ]", "", str((beat or {}).get("keyword") or ""))
    if 3 <= len(kw) <= 9 and kw.lower() not in ragu and not (beat or {}).get("ragu"):         # the keyword the director marked wins over the longest word
        return kw.upper() + "!"
    words = re.findall(r"[A-Za-zÀ-ɏ]+", str((beat or {}).get("words") or ""))
    good = [w for w in words if 3 <= len(w) <= 9 and w.lower() not in _STOP and w.lower() not in ragu]
    if (beat or {}).get("ragu") or not good:
        return pick
    return max(good, key=lambda w: (len(w), -words.index(w))).upper() + "!"


def tail_hold_s(items) -> float:
    """Seconds the last frame must be frozen for these effects (the final impact of a clip that ends within a second of the punchline).  items: sidecar items / selection items."""
    out = 0.0
    for it in items or []:
        prm = (it.get("params") if hasattr(it, "get") else None) or {}
        out = max(out, _f(prm.get("tail_hold_s")))
    return out


def _row_of(it) -> dict:
    g = it.get if hasattr(it, "get") else (lambda k, d=None: getattr(it, k, d))
    return {"id": g("id"), "t": g("t"), "end": g("end"), "preset": g("preset"), "intensity": g("intensity"), "beat_id": g("beat_id"), "beat_role": g("beat_role"),
            "pinned": bool(g("pinned")), "params": dict(g("params") or {}), "origin": g("origin") or "plan", "mandatory": bool(g("mandatory"))}


def _count(items) -> int:
    return sum(1 for i in items if str(i.get("weight") or "") != "ambient")


def keyword_beats(scene: dict, existing: list[dict], gap: float = 2.0) -> list[dict]:
    """REMOVED (KUALITAS WP6): pseudo beats on keyword words existed only to fill the density minimum.  Always []."""
    return []


def fill_density(sel, beats, pack: dict, presets: dict, scene: dict, select_fn) -> tuple[object, dict]:
    """DEPRECATED NO-OP (KUALITAS WP6, K4): the density filler pushed effects that did not fit ("fewer but right beats many but wrong").  The pack has a ceiling (`max_per_10s`,
    enforced in vfx.select) and no minimum.  Kept only so an old caller does not crash: the selection is returned untouched."""
    n = _count(sel.items)
    return sel, {"disabled": True, "deprecated": "fill_density removed (KUALITAS WP6)", "min_per_10s": None, "need": 0, "have_before": n, "have_after": n, "added": [], "tried": 0, "short": 0}


def dropped_rows(rejected, extra=()) -> list[dict]:
    """What the QA report lists as dropped effects: selector / plan / chain refusals (stage + reason), minus the SFX pair misses."""
    out = []
    for r in list(rejected or []) + list(extra or []):
        why = str(r.get("why") or "")
        if why in NOT_AN_EFFECT:
            continue
        out.append({"preset": r.get("preset"), "t": r.get("t", r.get("anchor")), "why": why, "stage": r.get("stage") or ("select" if r.get("beat_id") else "plan"),
                    "pinned": bool(r.get("pinned")), "beat_id": r.get("beat_id")})
    return out


# ----------------------------------------------------------------------------------------------------------------------------- evidence in the graph
_NUM = re.compile(r"(?<![\w.])(\d+\.\d+|\d+)(?![\w.])")


def graph_presence(graph_text: str, sidecar: dict, ass_text: str = "") -> dict[str, bool]:
    """Per sidecar item: is its effect really in the render recipe?  kinetic = its ASS override is in the caption file, word slam = the title statement carries the slam curve,
    everything else = a statement of the effect block (`[fx...]`) carries a time number within 0.06 s of the item's start."""
    stmts = (graph_text or "").split(";\n")
    fx_text = " ".join(s for s in stmts if re.search(r"\[fx[\w]*\]\s*$", s.strip()) or "[fx" in s)
    fx_nums = [float(x) for x in _NUM.findall(fx_text)]
    title_ok = any(s.rstrip().endswith("[hk]") and "pow(1-clip(" in s for s in stmts)
    res = {}
    tags = [a.get("tag") for a in (sidecar or {}).get("ass") or [] if a.get("tag")]
    for it in (sidecar or {}).get("items") or []:
        p, t = it.get("preset"), _f(it.get("t"))
        if p == "kinetic_keyword":
            res[str(it.get("id"))] = bool(ass_text) and any(tg in ass_text for tg in tags)
        elif p == "word_slam":
            # P5 v3 fix: in "seq" mode the slam is a picture-sequence input in the fx block (title overlay only takes over 1 s later), so there is no
            # `pow(1-clip(` curve on the title statement: look for the item's start time in the fx block like any other effect
            seq_ = str(((it.get("info") or {}).get("mode") or "")) == "seq"
            res[str(it.get("id"))] = bool(title_ok) or (seq_ and any(abs(n - t) <= 0.061 for n in fx_nums))
        else:
            res[str(it.get("id"))] = any(abs(n - t) <= 0.061 or abs(n - _f(it.get("end"))) <= 0.061 for n in fx_nums)
    return res


def present_findings(sidecar: dict | None, graph_text: str | None, ass_text: str | None, dur_s: float) -> dict:
    """Facts for the `vfx.present` gate (HARD).  problems = reasons it fails (plan vs render, pinned lost, mandatory missing); there is NO minimum count any more."""
    sc = sidecar or {}
    items = [i for i in sc.get("items") or [] if str(i.get("weight")) != "ambient"]
    pack = sc.get("pack") or {}
    notes_in = sc.get("notes") or {}
    mand = notes_in.get("mandatory") or {}
    pres = graph_presence(graph_text or "", sc, ass_text or "") if graph_text is not None else {}
    in_graph = [i for i in items if pres.get(str(i.get("id")))] if pres else items
    problems, warns = [], []
    plan_n = int(notes_in.get("plan_count") or 0)
    if plan_n and not items:
        problems.append(f"plan punya {plan_n} efek tapi render nol")
    if items and pres and not in_graph:
        problems.append("efek ada di sidecar tapi tidak satu pun ada di filter graph / file caption")
    for it in items:
        if pres and not pres.get(str(it.get("id"))):
            warns.append(f"{it.get('preset')}@{it.get('t')}s tidak ditemukan di graph")
    lost_pinned = [d for d in sc.get("dropped") or [] if d.get("pinned")]
    for d in lost_pinned:
        problems.append(f"efek pinned dibuang: {d.get('preset')}@{d.get('t')}s ({d.get('why')})")
    if mand and (pack.get("mandatory", True) is not False):
        for k, label in (("word_slam", "word slam judul 0-1 dtk"), ("impact", "impact frame final_punchline")):
            m = mand.get(k) or {}
            if m.get("status") in ("placed", "adopted", "fallback"):
                kind = "word_slam" if k == "word_slam" else "impact_flash"
                ok = any((i.get("preset") == kind or (k == "word_slam" and i.get("preset") == "punch_in" and _f(i.get("t")) <= SLAM_WINDOW_S + 1)) and (not pres or pres.get(str(i.get("id")))) for i in items)
                if not ok:
                    problems.append(f"{label} dijanjikan ({m.get('status')}) tapi tidak ada di render")
            elif m.get("status") == "unavailable":
                warns.append(f"{label}: tidak bisa dipasang ({m.get('why')})")
    return {"ok": not problems, "problems": problems, "warns": warns, "n_items": len(items), "n_in_graph": len(in_graph) if pres else None, "need": 0,
            "plan_count": plan_n, "pack": pack.get("pack"), "min_per_10s": None, "max_per_10s": pack.get("max_per_10s"), "mandatory": mand}      # min_per_10s kept (None) so an old gate label does not KeyError
