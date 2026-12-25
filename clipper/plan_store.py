"""Plans for "pilih momen & hook sebelum render" (migration 0010).

`auto_clip.py --stage plan` stores the Director's candidates and 4 hook options per candidate and stops; the owner reviews them on the dashboard's Review page
(everything here is saved as it is chosen), then `auto_clip.py --stage render --plan <id>` renders ONLY the chosen ones with the range, hook, teaser headline,
title and template the owner picked (the range is locked: the Director never moves it again).

Director v2 (migration 0013): `plan_candidates.director_json` holds the whole director document of the candidate (opening rubric, teaser decision, hooks,
and after a render the beat sheet), `plan_candidates.opening_pick_json` the owner's own opening choice, `plan_hooks.meta_json` the rubric of the line a hook
is built from.  Old plans keep NULL there and behave exactly as before.  `set_director` fills "Tanpa teaser" automatically from the decision.

Story4 (migration 0016): `plan_candidates.story_json` holds the composer's story document (HOOK / PREMIS / PEMBUKTIAN / PUNCHLINE + cuts) and `story_mode` the owner's
switch (auto | story4 | off, NULL = follow the template).  A candidate whose story is used has the story range as its range, the scan's own range stays in ai.seed.

This module is the database + the pure rules (snapping a range to word boundaries, hook linting, link logic); it never calls a model or ffmpeg.
Times are source seconds.  Hook linking: choosing a hook fills BOTH the teaser headline and the title; typing in one of the two fields breaks the link
(`linked` = 0) so the owner can write them differently; re-linking refills both from the chosen hook.
"""
from __future__ import annotations

import bisect
import json
import re
import sqlite3
import threading
from datetime import datetime, timedelta
from pathlib import Path

import db

APP_DIR = Path(__file__).resolve().parent
SOURCES = APP_DIR / "sources"
MIN_CLIP_S = 5.0
SNAP_S = 0.35
TITLE_MAX_WORDS, TEASER_MAX_WORDS, TEXT_MAX_CHARS = 6, 9, 90
DEFAULT_EXPIRY_H = 48
ANGLES = ("penasaran", "konflik", "kutipan_kuat", "konteks")
STATUSES = ("awaiting_choice", "rendering", "done", "expired", "cancelled")
_lock = threading.Lock()


class PlanError(Exception):
    def __init__(self, code: str, message: str, http: int = 400, **extra):
        super().__init__(message)
        self.code, self.http, self.extra = code, http, extra


# ------------------------------------------------------------------ settings
def expiry_hours() -> int:
    try:
        return max(1, min(720, int(db.get_setting("plan_expiry_hours", DEFAULT_EXPIRY_H))))
    except (TypeError, ValueError):
        return DEFAULT_EXPIRY_H


def review_default() -> bool:
    """Generate klip asks for the owner's choice first (default on)."""
    v = db.get_setting("review_before_render", True)
    return True if v is None else bool(v)


def _now() -> datetime:
    return datetime.now().astimezone()


def _iso(dt: datetime) -> str:
    return dt.isoformat(timespec="seconds")


def _dt(s) -> datetime | None:
    try:
        d = datetime.fromisoformat(str(s))
        return d if d.tzinfo else d.astimezone()
    except (TypeError, ValueError):
        return None


# ------------------------------------------------------------------ source words / speakers
_wcache: dict[str, tuple[float, list[dict]]] = {}


def source_words(source_id: str) -> list[dict]:
    """[{i, s, e, t}] of the whole source (cached by file time); [] when there is no transcript."""
    p = SOURCES / source_id / "transcript-segments.json"
    try:
        mt = p.stat().st_mtime
    except OSError:
        return []
    hit = _wcache.get(source_id)
    if hit and hit[0] == mt:
        return hit[1]
    try:
        import ai_director as ad
        words = ad.load_words(p)
    except Exception:  # noqa: BLE001
        words = []
    _wcache[source_id] = (mt, words)
    return words


def speaker_segments(source_id: str) -> list[dict]:
    """[{s, e, speaker}] from the cached diarization of the source ([] when it was never analysed)."""
    try:
        d = json.loads((SOURCES / source_id / "speakers_diar.json").read_text(encoding="utf-8"))
        return [{"s": float(x["s"]), "e": float(x["e"]), "speaker": str(x.get("speaker"))} for x in d.get("segments", [])]
    except (OSError, ValueError, KeyError, TypeError):
        return []


def speaker_at(segs: list[dict], t: float) -> str | None:
    for x in segs:
        if x["s"] <= t < x["e"]:
            return x["speaker"]
    return None


def source_duration(source_id: str) -> float:
    try:
        return float(json.loads((SOURCES / source_id / "source.info.json").read_text(encoding="utf-8")).get("duration") or 0)
    except (OSError, ValueError, TypeError):
        w = source_words(source_id)
        return (w[-1]["e"] + 1) if w else 0.0


def words_in(words: list[dict], s: float, e: float) -> list[dict]:
    return [w for w in words if w["e"] > s and w["s"] < e]


def excerpt_of(words: list[dict], s: float, e: float, limit: int = 420) -> str:
    return " ".join(w["t"] for w in words_in(words, s, e))[:limit]


# ------------------------------------------------------------------ pure rules
def snap_range(words: list[dict], start: float, end: float, tol: float = SNAP_S) -> tuple[float, float]:
    """The start handle snaps to the START of the nearest word, the end handle to the END of the nearest word (within `tol` seconds), so the clip never begins or ends
    in the middle of a word.  No words, or nothing close enough: the value is kept."""
    if not words:
        return float(start), float(end)
    starts = [w["s"] for w in words]
    ends = [w["e"] for w in words]

    def nearest(vals: list[float], x: float) -> float:
        k = bisect.bisect_left(vals, x)
        cands = [vals[j] for j in (k - 1, k) if 0 <= j < len(vals)]
        best = min(cands, key=lambda v: abs(v - x))
        return best if abs(best - x) <= tol else x
    s, e = nearest(starts, float(start)), nearest(ends, float(end))
    return round(s, 3), round(e, 3)


def cut_warnings(words: list[dict], s: float, e: float, min_dur: float = 35.0, max_dur: float = 120.0, out_s: float | None = None) -> list[dict]:
    """[{code, text}] when speech is cut at the start / end or the duration is outside the limits (min 35 s, max 58 s, or the template's / the singing rule).
    Under the minimum is its own code `duration_min` ("durasi < 35 dtk"): it is a warning only (the owner may still render it), the Review shows it in red."""
    out: list[dict] = []
    for w in words:
        if w["s"] + 0.04 < s < w["e"] - 0.04:
            out.append({"code": "cut_start", "text": f"Ucapan terpotong di awal (\"{w['t']}\" dimulai sebelum batas)."})
            break
    for w in words:
        if w["s"] + 0.04 < e < w["e"] - 0.04:
            out.append({"code": "cut_end", "text": f"Ucapan terpotong di akhir (\"{w['t']}\" belum selesai)."})
            break
    d = e - s if out_s is None else float(out_s)            # Story4: the length that counts is the output (after the cuts), not the raw range
    if d < min_dur:
        out.append({"code": "duration_min", "text": f"Durasi {d:.1f} dtk < {min_dur:.0f} dtk (minimum). Perpanjang sampai topiknya selesai (setup + reaksi) atau pilih kandidat lain."})
    elif d > max_dur:
        out.append({"code": "duration", "text": f"Durasi {d:.1f} dtk di atas batas {max_dur:.0f} dtk."})
    return out


def lint_text(kind: str, text: str, template_id: str | None = None, vocab: set[str] | None = None, opener_text: str | None = None) -> list[dict]:
    """Live check of a hook field.  kind: 'title' (max 6 words) | 'teaser' (max 9 words).  [{code, text}] (empty = clean).  The banned phrases are the template's.
    opener_text (Director v2): the line the viewer hears first.  A title that does not say it gets the WARN `not_opener` (never blocks)."""
    t = " ".join(str(text or "").split())
    out: list[dict] = []
    if not t:
        return out
    mx = TITLE_MAX_WORDS if kind == "title" else TEASER_MAX_WORDS
    n = len(t.split())
    if n > mx:
        out.append({"code": "too_long", "text": f"{n} kata, maksimal {mx}."})
    if len(t) > TEXT_MAX_CHARS:
        out.append({"code": "too_many_chars", "text": f"{len(t)} karakter, maksimal {TEXT_MAX_CHARS}."})
    try:
        import smart_desc as SD
        if SD.EMOJI_RX.search(t):
            out.append({"code": "emoji", "text": "Tanpa emoji."})
        low = t.lower()
        for b in SD.rules(template_id or "podcast")["banned"]:
            if b and b.lower() in low:
                out.append({"code": "banned", "text": f"Frasa terlarang: \"{b}\"."})
    except Exception:  # noqa: BLE001 - never block the page because of a rules file problem
        pass
    if kind == "title" and opener_text:
        try:
            import hook_engine as H
            if H.title_consistency(t, opener_text) < H.THRESHOLDS["consistent_min"]:
                out.append({"code": "not_opener", "text": "Judul beda dengan kalimat pertama yang terdengar. QA judul-vs-suara bisa gagal."})
        except Exception:  # noqa: BLE001
            pass
    if vocab:
        try:
            import ai_director as ad
            if not ad.hook_traceable(t, vocab):
                out.append({"code": "untraceable", "text": "Ada kata yang tidak diucapkan di klip ini. Pastikan tidak mengklaim hal yang tidak ada."})
        except Exception:  # noqa: BLE001
            pass
    return out


def clean_hook_text(text: str) -> str:
    return " ".join(str(text or "").split())


# ------------------------------------------------------------------ rows -> dicts
def _j(s, default):
    try:
        return json.loads(s) if s else default
    except ValueError:
        return default


def _hook_row(r) -> dict:
    h = {"id": r["id"], "text": r["text"], "angle": r["angle"], "source": r["source"], "headline": r["headline"], "emph": _j(r["emph_json"], []),
         "span": _j(r["span_json"], None), "quote": r["quote"], "created_at": r["created_at"]}
    h["meta"] = _j(r["meta_json"], None) if "meta_json" in r.keys() else None          # {opener_id, consistency, consistent, default, rubric} or None
    return h


def _cand_row(r, hooks: list[dict], plan: dict | None = None) -> dict:
    s = r["user_start_s"] if r["user_start_s"] is not None else r["start_s"]
    e = r["user_end_s"] if r["user_end_s"] is not None else r["end_s"]
    c = {"id": r["id"], "idx": r["idx"], "key": r["cand_key"], "start_s": r["start_s"], "end_s": r["end_s"], "score": r["score"], "reason": r["reason"], "title_hint": r["title_hint"],
         "excerpt": r["transcript_excerpt"], "speakers": _j(r["speakers_json"], []), "risk_flags": _j(r["risk_flags_json"], []), "duration_ok": bool(r["duration_ok"]),
         "selected": bool(r["selected"]), "user_start_s": r["user_start_s"], "user_end_s": r["user_end_s"], "eff_start": s, "eff_end": e, "duration": round(e - s, 2),
         "hook_choice_id": r["hook_choice_id"], "teaser_text": r["teaser_text"] or "", "title_text": r["title_text"] or "", "linked": bool(r["linked"]),
         "template": r["template_override"], "custom": bool(r["custom"]), "clip_id": r["clip_id"], "render_status": r["render_status"], "render_error": r["render_error"],
         "slug": r["slug"], "teaser_off": bool(r["teaser_off"]) if "teaser_off" in r.keys() else False, "hooks": hooks, "singing": bool(_j(r["ai_json"], {}).get("singing"))}
    c["max_dur"] = 120.0
    c["min_dur"] = 40.0 if c["singing"] else 35.0
    doc = _j(r["director_json"], None) if "director_json" in r.keys() else None
    c["director"] = director_view(doc)                                           # None for plans made before Director v2
    c["quality_warnings"] = quality_warnings(doc, r["title_text"] or "")          # [] when the document has no quality data (old plans)
    c["opening_pick"] = (_j(r["opening_pick_json"], None) if "opening_pick_json" in r.keys() else None) or None
    story = _j(r["story_json"], None) if "story_json" in r.keys() else None
    c["story_mode"] = r["story_mode"] if "story_mode" in r.keys() else None
    c["seed"] = (_j(r["ai_json"], {}) or {}).get("seed")
    c["_story_raw"] = story
    c["story"] = None
    return c


def _decorate(c: dict, plan: dict, words: list[dict]) -> dict:
    tpl = c["template"] or plan.get("template") or "podcast"
    try:
        import ai_director as _ad
        rl = _ad.duration_rules(tpl, {"singing": c.get("singing")})
        lo, hi = rl["min"], rl["max"]
        c["min_dur"], c["max_dur"] = lo, hi
    except Exception:  # noqa: BLE001
        lo, hi = c.get("min_dur", 35.0), c.get("max_dur", 120.0)
    ws = words_in(words, c["eff_start"], c["eff_end"]) if words else []
    c["story"] = story_view(c.pop("_story_raw", None), c.get("story_mode"), c.get("seed"), tpl)
    st = c.get("story") or {}
    c["warnings"] = cut_warnings(ws, c["eff_start"], c["eff_end"], lo, hi, out_s=st.get("out_s") if st.get("active") else None) if words else []
    if st.get("active"):
        c["raw_duration"] = c["duration"]
        c["duration"] = st.get("out_s") or c["duration"]
        if st.get("confidence") == "low":
            c["warnings"].append({"code": "story_low_confidence", "text": "Cerita 4 bagian: dua sampel tidak sepakat. Cek bagian dan cut-nya sebelum render."})
    elif st.get("status") == "fallback" and st.get("fallback_reason"):
        c["warnings"].append({"code": "story_fallback", "text": f"Tanpa cerita 4 bagian: {st['fallback_reason']}. Dirender dengan Director biasa."})
    vocab = None
    try:
        import ai_director as ad
        vocab = {ad.norm(w["t"]) for w in ws} if ws else None
    except Exception:  # noqa: BLE001
        vocab = None
    heard = ((c.get("director") or {}).get("heard") or {}).get("text")
    c["lint"] = {"title": lint_text("title", c["title_text"], tpl, vocab, opener_text=heard), "teaser": lint_text("teaser", c["teaser_text"], tpl)}   # the teaser headline is a context line (own, looser honesty check in the Director): no traceability lint
    return c


# ------------------------------------------------------------------ Director v2 (pure helpers)
def _opener_by_id(doc: dict, oid) -> dict | None:
    return next((o for o in (doc or {}).get("openers", []) if o.get("id") == oid), None)


def heard_opener(doc: dict | None) -> dict | None:
    """The opening line the viewer hears FIRST: the teaser sentence when the decision is a teaser, the stronger line for move_start, else the first sentence."""
    if not doc:
        return None
    dec = doc.get("decision") or {}
    if dec.get("mode") == "teaser" and dec.get("teaser"):
        return _opener_by_id(doc, dec["teaser"].get("opener_id")) or _opener_by_id(doc, dec.get("first_id"))
    if dec.get("mode") == "move_start":
        return _opener_by_id(doc, dec.get("best_id")) or _opener_by_id(doc, dec.get("first_id"))
    return _opener_by_id(doc, dec.get("first_id")) or next((o for o in doc.get("openers", []) if o.get("position") == "first"), None)


def _opener_view(o: dict) -> dict:
    return {"id": o["id"], "text": o["text"], "total": o["total"], "rank": o.get("rank"), "position": o["position"], "eligible": o["eligible"],
            "ineligible_reason": o.get("ineligible_reason"), "s": o["s"], "e": o["e"], "dur": o.get("dur", round(float(o["e"]) - float(o["s"]), 2)), "note": o.get("note", ""),
            "scores": {k: {"score": x["score"], "evidence": x.get("evidence", "")} for k, x in (o.get("scores") or {}).items()}}


EARLY_S = 3.0          # a doubtful (ragu) word this close to the start of the clip is a hand-over blocker (review_sheet.EARLY_S)


def quality_warnings(doc: dict | None, title_text: str = "") -> list[dict]:
    """KUALITAS WP7 (5): warnings for the Review page, from the data the Director document already holds (fields only, the UI is WP9/10).  [{code, level, text}], empty
    when nothing is known or nothing is wrong.  Pure, never raises.  Codes: title_unclear (the title check said no), hook_incomplete (the first sentence is not whole),
    timing_interpolated (word times not measured), ragu_words (the ASR doubts words of the clip), ragu_early (a doubtful word in the first 3 s), ragu_in_title (the title
    holds a doubtful word)."""
    out: list[dict] = []
    if not isinstance(doc, dict):
        return out
    try:
        meta = doc.get("meta") if isinstance(doc.get("meta"), dict) else {}
        tc = meta.get("title_check") if isinstance(meta.get("title_check"), dict) else None
        if tc and tc.get("ok") is False:
            out.append({"code": "title_unclear", "level": "warn", "text": "Judul tidak jelas: " + str(tc.get("why") or ", ".join(tc.get("codes") or []) or "tidak lolos pemeriksaan")[:160]})
        sc = meta.get("sentence_complete") if isinstance(meta.get("sentence_complete"), dict) else None
        if sc and sc.get("ok") is False:
            out.append({"code": "hook_incomplete", "level": "warn", "text": "Kalimat pertama belum utuh: " + str(sc.get("detail") or sc.get("reason") or "terpotong")[:160]})
        if str(meta.get("timing_quality") or "") == "interpolated":
            out.append({"code": "timing_interpolated", "level": "warn", "text": "Waktu kata hasil interpolasi (tidak terukur): SFX dan caption bisa meleset."})
        ragu = [w for w in (meta.get("ragu_words") or []) if isinstance(w, dict)]
        if ragu:
            out.append({"code": "ragu_words", "level": "warn", "text": f"{len(ragu)} kata diragukan ASR: " + ", ".join(str(w.get("t") or w.get("word")) for w in ragu[:6])})
            t0 = float((doc.get("decision") or {}).get("start_s") or (doc.get("clip") or {}).get("start_s") or 0.0)
            early = [w for w in ragu if w.get("s") is not None and float(w["s"]) - t0 < EARLY_S]
            if early:
                out.append({"code": "ragu_early", "level": "warn", "text": "Kata ragu di 3 dtk pertama: " + ", ".join(str(w.get("t") or w.get("word")) for w in early[:4])})
            toks = {str(w.get("t") or w.get("word") or "").strip().lower() for w in ragu}
            hit = [x for x in str(title_text or "").lower().split() if x.strip(".,!?") in toks]
            if hit:
                out.append({"code": "ragu_in_title", "level": "warn", "text": "Judul memuat kata ragu: " + ", ".join(hit[:3])})
    except (KeyError, TypeError, ValueError):
        return out
    return out


def director_view(doc: dict | None) -> dict | None:
    """What the Review page and the API show of a director document: the decision, the openers ranked with their rubric (the first / best / teaser line always
    included), the hooks with their consistency, the line heard first and the beat sheet.  None for a plan made before Director v2 (never raises)."""
    if not doc or not isinstance(doc, dict) or not doc.get("openers") or not isinstance(doc.get("decision"), dict):
        return None
    try:
        dec = doc["decision"]
        ops = sorted(doc["openers"], key=lambda o: o.get("rank", 99))
        keep = [o for o in ops[:5]]
        have = {o["id"] for o in keep}
        for oid in (dec.get("first_id"), dec.get("best_id"), (dec.get("teaser") or {}).get("opener_id")):
            extra = _opener_by_id(doc, oid) if oid and oid not in have else None
            if extra is not None:
                keep.append(extra)
                have.add(extra["id"])
        h = heard_opener(doc)
        return {"version": doc.get("version", 2), "decision": dec, "openers": [_opener_view(o) for o in keep],
                "hooks": [{"text": x["text"], "angle": x["angle"], "consistent": x.get("consistent_with_opener"), "default": bool(x.get("default"))} for x in doc.get("hooks", [])],
                "heard": {"id": h["id"], "text": h["text"], "kind": "teaser" if (dec.get("mode") == "teaser" and dec.get("teaser")) else "start"} if h else None,
                "first_id": dec.get("first_id"), "best_id": dec.get("best_id"), "range_locked": bool((doc.get("clip") or {}).get("range_locked")),
                "timing_quality": (doc.get("meta") or {}).get("timing_quality"), "n_openers": len(ops),
                "title_check": (doc.get("meta") or {}).get("title_check"), "sentence_complete": (doc.get("meta") or {}).get("sentence_complete"),
                "beats": [{"id": b["id"], "t": b["t"], "end": b["end"], "role": b["role"], "intensity": b["intensity"], "words": b["words"]} for b in doc.get("beats", [])],
                "fx_counts": {k: len((doc.get("fx") or {}).get(k, [])) for k in ("sfx", "vfx", "zoom_points")}}
    except (KeyError, TypeError, ValueError):
        return None


def hooks_from_director(doc: dict | None) -> list[dict]:
    """The director's hooks as `add_hooks` input, the default one FIRST (set_default_hook picks the first).  Each carries `meta` with its consistency and the rubric
    of the opening line it is built from."""
    out: list[dict] = []
    for h in sorted((doc or {}).get("hooks", []), key=lambda x: 0 if x.get("default") else 1):
        op = _opener_by_id(doc, h.get("opener_id"))
        meta = {"opener_id": h.get("opener_id"), "consistency": h.get("consistency"), "consistent": bool(h.get("consistent_with_opener")), "default": bool(h.get("default"))}
        if op:
            meta["rubric"] = {"total": op["total"], "rank": op.get("rank"), "text": op["text"], "scores": {k: x["score"] for k, x in (op.get("scores") or {}).items()}}
        out.append({"text": h["text"], "angle": h.get("angle"), "headline": h.get("headline"), "emph": h.get("emph") or [], "span": h.get("span"),
                    "quote": h.get("quote"), "meta": meta})
    return out


def annotate_hooks(hooks: list[dict], doc: dict | None) -> list[dict]:
    """Hooks made later by hook_options ("Opsi hook lain"): add the consistency with the line heard first, so the page can mark `≠ pembuka`."""
    h = heard_opener(doc)
    if not h:
        return hooks
    import hook_engine as H
    for x in hooks:
        c = H.title_consistency(str(x.get("text") or ""), h["text"])
        ok = c >= H.THRESHOLDS["consistent_min"]
        x["meta"] = {"opener_id": h["id"] if ok else None, "consistency": c, "consistent": ok, "default": False}
    return hooks


def teaser_preview(doc: dict | None, words: list[dict], opener_id: str) -> dict:
    """What a teaser made from opener `opener_id` would be (pure, no model): {ok, from_s, to_s, dur, payoff_s, warnings, text} or {ok: False, why}."""
    op = _opener_by_id(doc or {}, opener_id)
    if op is None:
        return {"ok": False, "why": "Kalimat itu tidak ada di penilaian Director."}
    first = _opener_by_id(doc, (doc.get("decision") or {}).get("first_id"))
    out: dict = {"ok": False, "opener_id": opener_id, "text": op["text"], "warnings": []}
    if op.get("sung"):
        out["why"] = "Itu bagian nyanyian: teaser nyanyi hanya dipilih otomatis."
        return out
    if first is not None and op["s"] < first["s"] - 0.05:
        out["why"] = "Kalimat itu ada sebelum awal klip, jadi tidak bisa jadi teaser. Pakai \"Mulai dari sini\"."
        return out
    import hook_engine as H
    sp = H.teaser_span(op, words)
    if sp is None:
        out["why"] = "Kalimat itu tidak bisa dipotong utuh 1,5-4 dtk."
        return out
    out.update(ok=True, from_s=round(sp[0], 3), to_s=round(sp[1], 3), dur=round(sp[1] - sp[0], 2))
    if first is not None:
        gap = float(op["s"]) - float(first["s"])
        out["payoff_s"] = round(out["dur"] + gap, 2)
        if gap > 10.0:
            out["warnings"].append(f"Kalimat ini baru muncul {gap:.0f} dtk setelah awal: janji teaser telat ditepati.")
        if op.get("total") is not None and first.get("total") is not None and op["total"] < first["total"]:
            out["warnings"].append("Skor kalimat ini lebih rendah dari kalimat pembuka asli.")
    return out


def auto_teaser_off(doc: dict | None) -> bool:
    """What "Tanpa teaser" is when the owner touches nothing: on unless the Director decided on a teaser."""
    return not (doc and (doc.get("decision") or {}).get("mode") == "teaser")


# ------------------------------------------------------------------ Story4 (pure helpers + storage)
STORY_MODES = ("auto", "story4", "off")
PART_LABEL = {"hook": "HOOK", "premis": "PREMIS", "pembuktian": "PEMBUKTIAN", "punchline": "PUNCHLINE"}


def story_out_s(story: dict | None) -> float | None:
    return float(story["out_s"]) if story and story.get("out_s") is not None else None


def story_view(story: dict | None, mode: str | None = None, seed=None, template=None) -> dict | None:
    """What the Review page and the API show of a story: the four parts with their SOURCE and OUTPUT seconds, the cuts with their reason (and index, for "Kembalikan"),
    the teaser, the duration against the target, confidence and warnings.  None for a candidate without a story (plans made before Story4).  Pure, never raises."""
    if not story or not isinstance(story, dict):
        return None
    try:
        import ai_director as ad
        cfg = ad.story_cfg(template or "podcast")
        used, why = ad.story_use(story, mode, template or "podcast") if mode != "off" else (False, "dimatikan")
        parts, t = [], 0.0
        tz = story.get("teaser")
        if tz:
            d = float(tz["to_s"]) - float(tz["from_s"])
            parts.append({"part": "hook", "label": PART_LABEL["hook"], "from_s": tz["from_s"], "to_s": tz["to_s"], "out_from": 0.0, "out_to": round(d, 2), "text": tz.get("text"),
                          "source": tz.get("source")})
            t = d
        for i, sg in enumerate(story.get("segments") or []):
            d = float(sg["to_s"]) - float(sg["from_s"])
            parts.append({"part": sg["part"], "label": PART_LABEL.get(sg["part"], sg["part"].upper()), "i": i, "from_s": sg["from_s"], "to_s": sg["to_s"], "out_from": round(t, 2),
                          "out_to": round(t + d, 2), "text": sg.get("text"), "why": sg.get("why")})
            t += d
        out_s = story.get("out_s")
        lo, hi = cfg["target"]
        return {"status": story.get("status"), "mode": story.get("mode"), "active": bool(used and story.get("status") == "ok"), "use_reason": why, "switch": mode or "auto",
                "confidence": story.get("confidence"), "model_confidence": story.get("model_confidence"), "fallback_reason": story.get("fallback_reason"),
                "range": story.get("range"), "window": story.get("window"), "seed": story.get("seed") or seed, "out_s": out_s, "kept_s": story.get("kept_s"), "target": [lo, hi],
                "min_s": cfg["min_s"], "max_s": cfg["max_s"], "duration_state": "bad" if (out_s is not None and not cfg["min_s"] <= out_s <= cfg["max_s"]) else
                ("warn" if (out_s is not None and not lo <= out_s <= hi) else "ok"),
                "parts": parts, "cuts": [{"i": i, **c} for i, c in enumerate(story.get("cuts") or [])], "teaser": tz, "teaser_off": bool(story.get("teaser_off")),
                "title": (story.get("title") or {}).get("text") if isinstance(story.get("title"), dict) else None, "proof_kind": story.get("proof_kind"),
                "warnings": list(story.get("warnings") or [])[:12], "errors": list(story.get("errors") or [])[:8], "timing": story.get("timing"),
                "owner_edits": story.get("owner_edits") or [], "samples": story.get("samples"), "can_force": story.get("status") == "ok" and bool(story.get("segments"))}
    except (KeyError, TypeError, ValueError) as exc:
        return {"status": "error", "active": False, "error": f"{type(exc).__name__}: {exc}"}


def story_hooks(story: dict, base: list[dict]) -> list[dict]:
    """The hooks of a story candidate for `add_hooks`: the story's own title first (it becomes the default hook, title AND band), then the director's hooks."""
    t = (story.get("title") or {}).get("text") if isinstance(story.get("title"), dict) else None
    if not t:
        return base
    head = {"text": t, "angle": "konteks", "headline": t, "emph": [], "meta": {"opener_id": None, "consistency": None, "consistent": True, "default": True, "story": True}}
    return [head] + [h for h in base if str(h.get("text", "")).upper() != str(t).upper()]


def set_story(candidate_id: int, story: dict | None, *, mode: str | None = "auto") -> None:
    """Store the story document of a candidate (None = remove it).  mode None leaves story_mode as it is.  Never raises when migration 0016 has not run (log only)."""
    sets, vals = ["story_json=?"], [json.dumps(story, ensure_ascii=False, default=str) if story else None]
    if mode is not None:
        sets.append("story_mode=?")
        vals.append(mode if mode in STORY_MODES else None)
    con = db.connect()
    try:
        con.execute(f"UPDATE plan_candidates SET {', '.join(sets)} WHERE id=?", (*vals, candidate_id))
        con.commit()
    except sqlite3.OperationalError as exc:
        print(f"plan_store.set_story: {exc} (migration 0016 missing?)")
    finally:
        con.close()


def get_story(candidate_id: int) -> dict | None:
    """The whole stored story document of a candidate, or None."""
    con = db.connect()
    try:
        r = con.execute("SELECT * FROM plan_candidates WHERE id=?", (candidate_id,)).fetchone()
    finally:
        con.close()
    if r is None or "story_json" not in r.keys():
        return None
    return _j(r["story_json"], None)


def apply_recomposed(plan_id: int, cand_id: int, story: dict, *, used: bool) -> None:
    """A fresh composer run replaced the story: it is stored, the switch goes back to auto (off when the new story cannot be used) and the candidate range follows
    (story range when used, the scan's seed otherwise).  The title / hook the owner chose are not touched.  Only while the plan is editable."""
    con = db.connect()
    try:
        _need_open(con, plan_id)
        row = con.execute("SELECT * FROM plan_candidates WHERE id=? AND plan_id=?", (cand_id, plan_id)).fetchone()
        if row is None:
            raise PlanError("not_found", "Kandidat tidak ditemukan.", 404)
        ai = _j(row["ai_json"], {}) or {}
        seed = ai.get("seed") or [row["start_s"], row["end_s"]]
        ai["seed"] = [float(seed[0]), float(seed[1])]
        s0, e0 = (float(story["range"][0]), float(story["range"][1])) if (used and story.get("range")) else (float(seed[0]), float(seed[1]))
        clean = {k: v for k, v in story.items() if not k.startswith("_")}
        con.execute("UPDATE plan_candidates SET story_json=?, story_mode=?, start_s=?, end_s=?, user_start_s=NULL, user_end_s=NULL, ai_json=?, teaser_off=? WHERE id=?",
                    (json.dumps(clean, ensure_ascii=False, default=str), "auto" if used else "off", s0, e0, json.dumps(ai, ensure_ascii=False, default=str),
                     1 if (not used or not story.get("teaser")) else 0, cand_id))
        _touch(con, plan_id)
        con.commit()
    finally:
        con.close()


def _story_apply_edit(plan_id: int, cand_id: int, patch: dict, row, src: str, tpl_id) -> dict:
    """Owner edit of the story (segment edges, restore a cut, drop a stretch, teaser off): re-checked in code (no model), saved, the candidate range follows.  Returns the
    columns to update on plan_candidates."""
    st = _j(row["story_json"], None) if "story_json" in row.keys() else None
    if not st or st.get("status") != "ok":
        raise PlanError("no_story", "Kandidat ini tidak punya cerita 4 bagian yang bisa diedit.", 409)
    import ai_director as ad
    import templates as T
    edit = patch["story_edit"] if isinstance(patch.get("story_edit"), dict) else {}
    new = ad.story_edit(st, edit, source_words(src), sid=src, tpl=T.load_template(tpl_id or "podcast"))
    if new.get("status") != "ok":
        raise PlanError("bad_story_edit", "Hasil edit tidak lolos cek: " + "; ".join((new.get("errors") or ["?"])[:3]), 400, errors=new.get("errors"))
    r0, r1 = float(new["range"][0]), float(new["range"][1])
    return {"story_json": json.dumps(new, ensure_ascii=False, default=str), "start_s": round(r0, 3), "end_s": round(r1, 3), "user_start_s": None, "user_end_s": None,
            "teaser_off": 1 if (new.get("teaser_off") or not new.get("teaser")) else 0}


# ------------------------------------------------------------------ create
def create_plan(*, job_id: str | None, source_id: str, source_url: str, source_title: str, template: str | None, n_requested: int, cost_usd: float = 0.0,
                meta: dict | None = None, status: str = "awaiting_choice") -> int:
    now = _now()
    con = db.connect()
    try:
        cur = con.execute("INSERT INTO clip_plans(job_id, source_id, source_url, source_title, template, n_requested, created_at, updated_at, expires_at, status, cost_usd, meta_json) "
                          "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                          (job_id, source_id, source_url, source_title, template, int(n_requested), _iso(now), _iso(now), _iso(now + timedelta(hours=expiry_hours())),
                           status, float(cost_usd or 0.0), json.dumps(meta or {}, ensure_ascii=False)))
        con.commit()
        return cur.lastrowid
    finally:
        con.close()


def add_candidate(plan_id: int, *, idx: int, key: str, start_s: float, end_s: float, score: float | None = None, reason: str = "", title_hint: str = "",
                  excerpt: str = "", speakers: list | None = None, risk_flags: list | None = None, duration_ok: bool = True, selected: bool = False,
                  custom: bool = False, ai: dict | None = None) -> int:
    con = db.connect()
    try:
        cur = con.execute("INSERT INTO plan_candidates(plan_id, idx, cand_key, start_s, end_s, score, reason, title_hint, transcript_excerpt, speakers_json, risk_flags_json, "
                          "duration_ok, selected, linked, custom, ai_json) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,1,?,?)",
                          (plan_id, idx, key, float(start_s), float(end_s), score, reason, title_hint, excerpt, json.dumps(speakers or [], ensure_ascii=False),
                           json.dumps(risk_flags or [], ensure_ascii=False), 1 if duration_ok else 0, 1 if selected else 0, 1 if custom else 0,
                           json.dumps(ai or {}, ensure_ascii=False, default=str)))
        con.commit()
        return cur.lastrowid
    finally:
        con.close()


def add_hooks(candidate_id: int, hooks: list[dict], source: str = "ai") -> list[int]:
    """hooks: [{text, angle?, headline?, emph?, span?, quote?}]; duplicates of an existing text for the candidate are skipped.  Returns the new ids."""
    ids: list[int] = []
    con = db.connect()
    try:
        have = {r[0].upper() for r in con.execute("SELECT text FROM plan_hooks WHERE candidate_id=?", (candidate_id,)).fetchall()}
        for h in hooks:
            text = clean_hook_text(h.get("text")).upper()
            if not text or text in have:
                continue
            have.add(text)
            vals = (candidate_id, text, h.get("angle"), source, clean_hook_text(h.get("headline")).upper() or None, json.dumps(h.get("emph") or [], ensure_ascii=False),
                    json.dumps(h.get("span")) if h.get("span") else None, h.get("quote"), _iso(_now()))
            try:
                cur = con.execute("INSERT INTO plan_hooks(candidate_id, text, angle, source, headline, emph_json, span_json, quote, created_at, meta_json) VALUES(?,?,?,?,?,?,?,?,?,?)",
                                  vals + (json.dumps(h["meta"], ensure_ascii=False, default=str) if h.get("meta") else None,))
            except sqlite3.OperationalError:            # migration 0013 not applied yet: the hook is saved without its rubric
                cur = con.execute("INSERT INTO plan_hooks(candidate_id, text, angle, source, headline, emph_json, span_json, quote, created_at) VALUES(?,?,?,?,?,?,?,?,?)", vals)
            ids.append(cur.lastrowid)
        con.commit()
    finally:
        con.close()
    return ids


def set_default_hook(candidate_id: int) -> None:
    """A fresh candidate: the first AI hook (the Director's best comes first) becomes the choice and fills both fields (still linked)."""
    con = db.connect()
    try:
        r = con.execute("SELECT hook_choice_id FROM plan_candidates WHERE id=?", (candidate_id,)).fetchone()
        if r is None or r[0] is not None:
            return
        h = con.execute("SELECT * FROM plan_hooks WHERE candidate_id=? ORDER BY id LIMIT 1", (candidate_id,)).fetchone()
        if h is not None:
            con.execute("UPDATE plan_candidates SET hook_choice_id=?, teaser_text=?, title_text=? WHERE id=?", (h["id"], h["headline"] or h["text"], h["text"], candidate_id))
            con.commit()
    finally:
        con.close()


def set_director(candidate_id: int, director: dict | None, *, reset_teaser: bool = True) -> None:
    """Store the candidate's director document (Director v2).  reset_teaser (default): "Tanpa teaser" follows the decision (off unless the decision is a teaser), which
    is what fills the checkbox automatically.  A render write-back passes reset_teaser=False so the owner's own choice stays.  Never raises (log only) when the
    migration 0013 has not run."""
    if not director:
        return
    sets, vals = ["director_json=?"], [json.dumps(director, ensure_ascii=False, default=str)]
    if reset_teaser:
        sets.append("teaser_off=?")
        vals.append(1 if auto_teaser_off(director) else 0)
    con = db.connect()
    try:
        con.execute(f"UPDATE plan_candidates SET {', '.join(sets)} WHERE id=?", (*vals, candidate_id))
        con.commit()
    except sqlite3.OperationalError as exc:
        print(f"plan_store.set_director: {exc} (migration 0013 missing?)")
    finally:
        con.close()


def get_director(candidate_id: int) -> dict | None:
    """The whole stored director document of a candidate, or None (old plan)."""
    con = db.connect()
    try:
        r = con.execute("SELECT * FROM plan_candidates WHERE id=?", (candidate_id,)).fetchone()
    finally:
        con.close()
    if r is None or "director_json" not in r.keys():
        return None
    return _j(r["director_json"], None)


def set_opening_pick(plan_id: int, cand_id: int, pick: dict | None, *, teaser_off: bool | None = None) -> None:
    """Save the owner's own opening choice ({"teaser_opener": "o3"} or None = back to the Director's decision) and, when given, "Tanpa teaser".  Only while the plan is editable."""
    con = db.connect()
    try:
        _need_open(con, plan_id)
        if con.execute("SELECT 1 FROM plan_candidates WHERE id=? AND plan_id=?", (cand_id, plan_id)).fetchone() is None:
            raise PlanError("not_found", "Kandidat tidak ditemukan.", 404)
        sets, vals = ["opening_pick_json=?"], [json.dumps(pick, ensure_ascii=False) if pick else None]
        if teaser_off is not None:
            sets.append("teaser_off=?")
            vals.append(1 if teaser_off else 0)
        try:
            con.execute(f"UPDATE plan_candidates SET {', '.join(sets)} WHERE id=? AND plan_id=?", (*vals, cand_id, plan_id))
        except sqlite3.OperationalError:
            raise PlanError("no_migration", "Database belum punya kolom Director (migrasi 0013). Restart server.", 500) from None
        _touch(con, plan_id)
        con.commit()
    finally:
        con.close()


# ------------------------------------------------------------------ read
def _expire_if_due(con, row) -> str:
    if row["status"] == "awaiting_choice":
        e = _dt(row["expires_at"])
        if e and e < _now():
            con.execute("UPDATE clip_plans SET status='expired', updated_at=? WHERE id=?", (_iso(_now()), row["id"]))
            con.commit()
            return "expired"
    return row["status"]


def _plan_head(row, status: str) -> dict:
    e = _dt(row["expires_at"])
    return {"id": row["id"], "job_id": row["job_id"], "source_id": row["source_id"], "source_url": row["source_url"], "source_title": row["source_title"], "template": row["template"],
            "n_requested": row["n_requested"], "created_at": row["created_at"], "updated_at": row["updated_at"], "expires_at": row["expires_at"], "status": status,
            "expires_in_s": max(0, int((e - _now()).total_seconds())) if e and status == "awaiting_choice" else 0, "render_job_id": row["render_job_id"],
            "cost_usd": row["cost_usd"] or 0.0, "meta": _j(row["meta_json"], {})}


def get_plan(plan_id: int, with_words: bool = True) -> dict | None:
    con = db.connect()
    try:
        row = con.execute("SELECT * FROM clip_plans WHERE id=?", (plan_id,)).fetchone()
        if row is None:
            return None
        plan = _plan_head(row, _expire_if_due(con, row))
        if plan["meta"].get("building"):                      # the plan stage is still writing it: not visible yet
            return None
        hooks: dict[int, list[dict]] = {}
        for h in con.execute("SELECT h.* FROM plan_hooks h JOIN plan_candidates c ON c.id=h.candidate_id WHERE c.plan_id=? ORDER BY h.id", (plan_id,)).fetchall():
            hooks.setdefault(h["candidate_id"], []).append(_hook_row(h))
        cands = [_cand_row(r, hooks.get(r["id"], [])) for r in con.execute("SELECT * FROM plan_candidates WHERE plan_id=? ORDER BY idx, id", (plan_id,)).fetchall()]
    finally:
        con.close()
    words = source_words(plan["source_id"]) if with_words else []
    plan["source_duration_s"] = source_duration(plan["source_id"])
    plan["candidates"] = [_decorate(c, plan, words) for c in cands]
    return plan


def plan_brief(plan_id: int) -> dict | None:
    """Status, expiry and source length of a plan without loading its candidates (what every autosave answer needs)."""
    con = db.connect()
    try:
        row = con.execute("SELECT * FROM clip_plans WHERE id=?", (plan_id,)).fetchone()
        if row is None:
            return None
        h = _plan_head(row, _expire_if_due(con, row))
    finally:
        con.close()
    h["source_duration_s"] = source_duration(h["source_id"])
    return h


def get_candidate(plan_id: int, cand_id: int) -> dict | None:
    p = get_plan(plan_id)
    return next((c for c in (p or {}).get("candidates", []) if c["id"] == cand_id), None)


def list_plans(statuses: tuple[str, ...] | None = None, limit: int = 30) -> list[dict]:
    """Short rows for the Projects cards / the sidebar: newest first."""
    con = db.connect()
    try:
        rows = con.execute("SELECT * FROM clip_plans ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        out = []
        for r in rows:
            st = _expire_if_due(con, r)
            if statuses and st not in statuses:
                continue
            h = _plan_head(r, st)
            if h["meta"].get("building"):
                continue
            cs = con.execute("SELECT COUNT(*), SUM(selected) FROM plan_candidates WHERE plan_id=?", (r["id"],)).fetchone()
            h["n_candidates"], h["n_selected"] = cs[0] or 0, int(cs[1] or 0)
            out.append(h)
        return out
    finally:
        con.close()


def awaiting_count() -> int:
    return len(list_plans(("awaiting_choice",), limit=200))


# ------------------------------------------------------------------ change
def _need_open(con, plan_id: int) -> dict:
    row = con.execute("SELECT * FROM clip_plans WHERE id=?", (plan_id,)).fetchone()
    if row is None:
        raise PlanError("not_found", "Plan tidak ditemukan.", 404)
    st = _expire_if_due(con, row)
    if st not in ("awaiting_choice", "expired"):
        raise PlanError("not_editable", f"Plan berstatus {st}: pilihan tidak bisa diubah lagi.", 409)
    return {"row": row, "status": st}


def _touch(con, plan_id: int) -> None:
    now = _now()
    con.execute("UPDATE clip_plans SET updated_at=?, expires_at=CASE WHEN status='awaiting_choice' THEN ? ELSE expires_at END WHERE id=?",
                (_iso(now), _iso(now + timedelta(hours=expiry_hours())), plan_id))


def patch_candidate(plan_id: int, cand_id: int, patch: dict) -> dict:
    """Save the owner's choices for one candidate (called on every change, debounced by the page).  Returns the candidate as get_plan shows it (+ `snapped`)."""
    con = db.connect()
    snapped = None
    new_range = None
    try:
        info = _need_open(con, plan_id)
        row = con.execute("SELECT * FROM plan_candidates WHERE id=? AND plan_id=?", (cand_id, plan_id)).fetchone()
        if row is None:
            raise PlanError("not_found", "Kandidat tidak ditemukan.", 404)
        sets: dict = {}
        src = info["row"]["source_id"]
        has_story = "story_json" in row.keys() and bool(row["story_json"])
        seed = (_j(row["ai_json"], {}) or {}).get("seed")
        tpl_id = row["template_override"] or info["row"]["template"]
        # --- Story4: the switch (auto | story4 | off) and the owner's edits of the parts / cuts
        if has_story and ("story_mode" in patch or "story_edit" in patch):
            st0 = _j(row["story_json"], None)
            if "story_edit" in patch:
                sets.update(_story_apply_edit(plan_id, cand_id, patch, row, src, tpl_id))
                if row["story_mode"] == "off":
                    sets["story_mode"] = "auto"
            if "story_mode" in patch:
                m = str(patch["story_mode"] or "auto").lower()
                if m not in STORY_MODES:
                    raise PlanError("bad_story_mode", "story_mode harus auto, story4, atau off.", 400)
                if m != "off" and (st0 or {}).get("status") != "ok":
                    raise PlanError("no_story", "Cerita 4 bagian tidak tersedia untuk kandidat ini: " + str((st0 or {}).get("fallback_reason") or "composer gagal") + ".", 409)
                sets["story_mode"] = m
                if m == "off" and seed:                                 # back to the scan's own range: the raw story range is far too long to render as a plain clip
                    sets.update(start_s=float(seed[0]), end_s=float(seed[1]), user_start_s=None, user_end_s=None)
                    patch = {k: v for k, v in patch.items() if k not in ("user_start_s", "user_end_s")}
                    new_range = (float(seed[0]), float(seed[1]))
                elif m != "off" and row["story_mode"] == "off" and (st0 or {}).get("range"):
                    sets.update(start_s=float(st0["range"][0]), end_s=float(st0["range"][1]), user_start_s=None, user_end_s=None)
                    patch = {k: v for k, v in patch.items() if k not in ("user_start_s", "user_end_s")}
        elif has_story and ("user_start_s" in patch or "user_end_s" in patch) and row["story_mode"] != "off" and (_j(row["story_json"], {}) or {}).get("status") == "ok":
            sets["story_mode"] = "off"                                  # the owner moved a handle: the story no longer describes this range
        # --- range
        if "user_start_s" in patch or "user_end_s" in patch:
            s = patch.get("user_start_s", row["user_start_s"] if row["user_start_s"] is not None else row["start_s"])
            e = patch.get("user_end_s", row["user_end_s"] if row["user_end_s"] is not None else row["end_s"])
            try:
                s, e = float(s), float(e)
            except (TypeError, ValueError):
                raise PlanError("bad_range", "Batas klip harus angka (detik).", 400) from None
            dur = source_duration(src)
            if s < 0 or (dur and e > dur + 0.01):
                raise PlanError("bad_range", f"Batas klip di luar sumber (0 - {dur:.0f} dtk).", 400)
            if patch.get("snap", True):
                s2, e2 = snap_range(source_words(src), s, e)
                snapped = {"start": s2, "end": e2} if (s2, e2) != (s, e) else None
                s, e = s2, e2
            if e - s < MIN_CLIP_S:
                raise PlanError("bad_range", f"Klip minimal {MIN_CLIP_S:.0f} detik.", 400)
            same = abs(s - row["start_s"]) < 1e-6 and abs(e - row["end_s"]) < 1e-6
            sets["user_start_s"], sets["user_end_s"] = (None, None) if same else (round(s, 3), round(e, 3))
            new_range = (s, e)
        # --- selection, template
        if "selected" in patch:
            sets["selected"] = 1 if patch["selected"] else 0
        if "teaser_off" in patch:
            sets["teaser_off"] = 1 if patch["teaser_off"] else 0
        if "template" in patch:
            t = str(patch["template"] or "").strip()
            if t:
                import templates as T
                try:
                    T.load_template(t)
                except Exception:  # noqa: BLE001
                    raise PlanError("bad_template", f"Template '{t}' tidak dikenal.", 400) from None
            sets["template_override"] = t or None
        # --- hook choice / own hook / texts / link
        hook_id = row["hook_choice_id"]
        linked = bool(row["linked"])
        teaser, title = row["teaser_text"] or "", row["title_text"] or ""
        refill = False
        if patch.get("hook_text") is not None:                         # the owner's own hook: a new 'user' hook, chosen
            ht = clean_hook_text(patch["hook_text"]).upper()
            if not ht:
                raise PlanError("bad_hook", "Hook tidak boleh kosong.", 400)
            ex = con.execute("SELECT id FROM plan_hooks WHERE candidate_id=? AND upper(text)=?", (cand_id, ht)).fetchone()
            if ex:
                hook_id = ex["id"]
            else:
                cur = con.execute("INSERT INTO plan_hooks(candidate_id, text, angle, source, created_at) VALUES(?,?,?,?,?)", (cand_id, ht, "sendiri", "user", _iso(_now())))
                hook_id = cur.lastrowid
            refill = True
        elif patch.get("hook_choice_id") is not None:
            h = con.execute("SELECT id FROM plan_hooks WHERE id=? AND candidate_id=?", (patch["hook_choice_id"], cand_id)).fetchone()
            if h is None:
                raise PlanError("bad_hook", "Hook itu bukan milik kandidat ini.", 400)
            hook_id = h["id"]
            refill = True
        if "linked" in patch:
            if bool(patch["linked"]) and not linked:
                refill = True
            linked = bool(patch["linked"])
        for key in ("teaser_text", "title_text"):
            if key in patch:
                v = clean_hook_text(patch[key])
                if key == "teaser_text":
                    changed, teaser = v != teaser, v
                else:
                    changed, title = v != title, v
                if changed:
                    linked = False                                     # typing in one field breaks the link: the two may differ
                    refill = False if "hook_choice_id" not in patch and "hook_text" not in patch else refill
        if refill and linked and hook_id is not None:
            h = con.execute("SELECT * FROM plan_hooks WHERE id=?", (hook_id,)).fetchone()
            teaser, title = (h["headline"] or h["text"]), h["text"]
        sets.update(hook_choice_id=hook_id, linked=1 if linked else 0, teaser_text=teaser, title_text=title)
        con.execute("UPDATE plan_candidates SET " + ", ".join(f"{k}=?" for k in sets) + " WHERE id=?", (*sets.values(), cand_id))
        _touch(con, plan_id)
        con.commit()
    finally:
        con.close()
    if new_range is not None:
        _redecide_after_range(plan_id, cand_id, *new_range)
    c = get_candidate(plan_id, cand_id)
    if c is not None and snapped:
        c["snapped"] = snapped
    return c


def _redecide_after_range(plan_id: int, cand_id: int, s: float, e: float) -> None:
    """The owner moved a handle: the opening decision is redone from the STORED rubric (no model call, hook_engine.recompute_decision) for the new range.
    "Tanpa teaser" follows the new decision only when the owner had not touched it (it still equalled the old automatic value).  Never raises."""
    try:
        doc = get_director(cand_id)
        if not doc:
            return
        import hook_engine as H
        import templates as T
        con = db.connect()
        try:
            plan = con.execute("SELECT source_id, template FROM clip_plans WHERE id=?", (plan_id,)).fetchone()
            row = con.execute("SELECT template_override, teaser_off FROM plan_candidates WHERE id=?", (cand_id,)).fetchone()
        finally:
            con.close()
        tpl = T.load_template(row["template_override"] or plan["template"] or "podcast")
        old_auto = auto_teaser_off(doc)
        new = H.recompute_decision(doc, float(s), float(e), range_locked=True, tpl=tpl, words=words_in(source_words(plan["source_id"]), s - 1.0, e + 1.0))
        doc["decision"] = new
        doc["clip"]["start_s"], doc["clip"]["end_s"], doc["clip"]["range_locked"] = round(float(s), 3), round(float(e), 3), True
        untouched = bool(row["teaser_off"]) == old_auto
        set_director(cand_id, doc, reset_teaser=False)
        if untouched:
            con = db.connect()
            try:
                con.execute("UPDATE plan_candidates SET teaser_off=? WHERE id=?", (1 if auto_teaser_off(doc) else 0, cand_id))
                con.commit()
            finally:
                con.close()
    except Exception as exc:  # noqa: BLE001 - the range is saved either way
        print(f"plan_store: opening decision not redone ({type(exc).__name__}: {str(exc)[:100]})")


def set_status(plan_id: int, status: str, **cols) -> None:
    if status not in STATUSES:
        raise ValueError(status)
    con = db.connect()
    try:
        sets = ["status=?", "updated_at=?"] + [f"{k}=?" for k in cols]
        con.execute(f"UPDATE clip_plans SET {', '.join(sets)} WHERE id=?", [status, _iso(_now()), *cols.values(), plan_id])
        con.commit()
    finally:
        con.close()


def cancel_plan(plan_id: int) -> dict:
    con = db.connect()
    try:
        row = con.execute("SELECT * FROM clip_plans WHERE id=?", (plan_id,)).fetchone()
        if row is None:
            raise PlanError("not_found", "Plan tidak ditemukan.", 404)
        if row["status"] in ("rendering", "done"):
            raise PlanError("not_cancellable", "Plan sedang dirender atau sudah selesai.", 409)
    finally:
        con.close()
    set_status(plan_id, "cancelled")
    return get_plan(plan_id, with_words=False)


def resume_plan(plan_id: int) -> dict:
    """An expired (or cancelled) plan comes back to awaiting_choice with a fresh expiry; nothing the owner chose is lost."""
    con = db.connect()
    try:
        row = con.execute("SELECT * FROM clip_plans WHERE id=?", (plan_id,)).fetchone()
        if row is None:
            raise PlanError("not_found", "Plan tidak ditemukan.", 404)
        st = _expire_if_due(con, row)
        if st in ("rendering", "done"):            # after a cancelled or finished render: what is done stays done, the rest can be chosen again
            con.execute("UPDATE plan_candidates SET selected=0 WHERE plan_id=? AND render_status='done'", (plan_id,))
            con.execute("UPDATE plan_candidates SET render_status=NULL, render_error=NULL WHERE plan_id=? AND render_status IN ('queued','rendering','error')", (plan_id,))
            con.commit()
    finally:
        con.close()
    set_status(plan_id, "awaiting_choice", expires_at=_iso(_now() + timedelta(hours=expiry_hours())))
    return get_plan(plan_id)


def next_idx(plan_id: int) -> int:
    con = db.connect()
    try:
        return int(con.execute("SELECT COALESCE(MAX(idx), -1) + 1 FROM plan_candidates WHERE plan_id=?", (plan_id,)).fetchone()[0])
    finally:
        con.close()


def delete_candidate(plan_id: int, cand_id: int) -> None:
    con = db.connect()
    try:
        _need_open(con, plan_id)
        r = con.execute("SELECT custom FROM plan_candidates WHERE id=? AND plan_id=?", (cand_id, plan_id)).fetchone()
        if r is None:
            raise PlanError("not_found", "Kandidat tidak ditemukan.", 404)
        if not r["custom"]:
            raise PlanError("not_custom", "Hanya momen tambahan sendiri yang bisa dihapus; kandidat Director cukup tidak dicentang.", 409)
        con.execute("DELETE FROM plan_hooks WHERE candidate_id=?", (cand_id,))
        con.execute("DELETE FROM plan_candidates WHERE id=?", (cand_id,))
        con.commit()
    finally:
        con.close()


# ------------------------------------------------------------------ render stage
def chosen_for_render(plan_id: int) -> list[dict]:
    """What `auto_clip.py --stage render` renders: the selected candidates with the owner's range, hook, headline, title and template.  The range is locked."""
    plan = get_plan(plan_id)
    if plan is None:
        raise PlanError("not_found", "Plan tidak ditemukan.", 404)
    out = []
    for c in plan["candidates"]:
        if not c["selected"]:
            continue
        hook = next((h for h in c["hooks"] if h["id"] == c["hook_choice_id"]), None)
        title = (c["title_text"] or (hook or {}).get("text") or c["title_hint"] or "").strip()
        teaser = (c["teaser_text"] or (hook or {}).get("headline") or title).strip()
        doc = get_director(c["id"])
        story, story_mode, story_seed = get_story(c["id"]), c.get("story_mode"), c.get("seed")
        s0, e0 = c["eff_start"], c["eff_end"]
        if story:                                                          # a story that is not used renders the scan's own range with the Director as before
            if (c.get("story") or {}).get("active"):
                if c["user_start_s"] is None and c["user_end_s"] is None:
                    s0, e0 = float(story["range"][0]), float(story["range"][1])
            else:
                story = None
                if c.get("seed") and c["user_start_s"] is None and c["user_end_s"] is None:
                    s0, e0 = float(c["seed"][0]), float(c["seed"][1])
        pick = c.get("opening_pick") or None
        mode = ((doc or {}).get("decision") or {}).get("mode")
        # the owner wrote or edited the title when it is not the text of an AI hook (a typed title, a 'user' hook)
        owner_title = bool(title) and (hook is None or hook.get("source") == "user" or title.upper() != str(hook.get("text") or "").upper())
        out.append({"plan_candidate_id": c["id"], "key": c["key"], "source_start": s0, "source_end": e0, "title": title, "teaser_text": teaser,
                    "story": story, "story_mode": story_mode, "story_seed": story_seed,
                    "teaser_span": (hook or {}).get("span"), "emph": (hook or {}).get("emph") or [], "teaser_off": c.get("teaser_off", False), "template": c["template"] or plan["template"], "score": c["score"], "reason": c["reason"],
                    "director": doc, "opening_pick": pick, "title_source": "owner" if owner_title else "ai",
                    # the owner switched the teaser ON although the Director said no: the old teaser_range path makes it (the Director's `none` is not final)
                    "force_teaser": bool(doc) and not c.get("teaser_off", False) and mode != "teaser" and not (pick or {}).get("teaser_opener")})
    return out


def set_render_result(plan_id: int, cand_id: int, *, status: str, slug: str | None = None, clip_id: int | None = None, error: str | None = None) -> None:
    con = db.connect()
    try:
        con.execute("UPDATE plan_candidates SET render_status=?, slug=COALESCE(?, slug), clip_id=COALESCE(?, clip_id), render_error=? WHERE id=? AND plan_id=?",
                    (status, slug, clip_id, error, cand_id, plan_id))
        con.commit()
    finally:
        con.close()


def set_meta(plan_id: int, **kv) -> None:
    con = db.connect()
    try:
        row = con.execute("SELECT meta_json FROM clip_plans WHERE id=?", (plan_id,)).fetchone()
        m = _j(row[0] if row else None, {})
        m.update(kv)
        con.execute("UPDATE clip_plans SET meta_json=? WHERE id=?", (json.dumps(m, ensure_ascii=False, default=str), plan_id))
        con.commit()
    finally:
        con.close()


def link_clips(plan_id: int) -> None:
    """After db.import_renders: connect each rendered candidate (slug = '<run folder>/<file stem>') to its clips row."""
    plan = get_plan(plan_id, with_words=False)
    if plan is None:
        return
    con = db.connect()
    try:
        for c in plan["candidates"]:
            if c["selected"] and c["slug"] and not c["clip_id"]:
                folder, _, stem = c["slug"].partition("/")
                r = con.execute("SELECT id FROM clips WHERE slug=? AND file_path LIKE ? ORDER BY id DESC LIMIT 1", (stem, f"%{folder}%")).fetchone()
                if r:
                    con.execute("UPDATE plan_candidates SET clip_id=? WHERE id=?", (r[0], c["id"]))
        con.commit()
    except Exception:  # noqa: BLE001 - a link is a convenience; the clip is already in Projects
        pass
    finally:
        con.close()


def maybe_finish(plan_id: int) -> bool:
    """The plan becomes 'done' when every chosen candidate has finished (rendered or failed).  True only the moment it flips."""
    plan = get_plan(plan_id, with_words=False)
    if plan is None or plan["status"] != "rendering":
        return False
    sel = [c for c in plan["candidates"] if c["selected"]]
    if sel and all(c["render_status"] in ("done", "error") for c in sel):
        set_status(plan_id, "done")
        return True
    return False
