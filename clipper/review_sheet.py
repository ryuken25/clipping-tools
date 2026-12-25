"""review_sheet: automatic review sheet, lint and hand-over check for one clip (KUALITAS WP2, spec e.1 / f.1-f.4).

Pure functions plus one writer.  Input is the clip record `rec` (all keys optional, missing = empty), times in CLIP seconds ("t_out"):

    rec = {"clip_id", "slug", "duration",
           "gates": {"captions.timing_source": {"status": "PASS|WARN|FAIL|SKIP", "hard": True, "detail": ""}, ...}   (or a list of {"id",...})
           "title": {"text", "source": "ai"|"owner", "codes": [...], "judge": {...}, "first_sentence": str},
           "captions": {"cards": [{"s","e","said","text","ts_src","ragu":[...]}],
                        "changes": [{"t","old","new","rule"}],
                        "ragu": [{"t","word","reason","pass_b","glossary"}]},
           "sfx": [item...], "vfx": [item...],        item = plan item + "t_out" + "justify" + "judge" + "status" ("keep"|"drop")
           "dropped": [item with "reject"/"reject_detail" and "_type": "sfx"|"vfx"|"title"|"caption"],
           "overlay": {"boxes": [...], "applied": [...], "method": str},
           "judge_stats": {...}, "limits": {"max_vfx_per_10s": 2}, "agent_checked_at": iso-str|None}

API
    build(rec) -> review dict (time-ordered `items` with a 3 s play window, tables for every section, handover verdict)
    to_markdown(review) -> str          sections 1-10 of f.1 in fixed order
    write(rec, json_path, md_path) -> review
    lint(rec) -> [{"item_id","kind","code","detail","auto_drop"}]   safety net of f.3
    handover_ok(rec) -> (ok, [reasons])                              f.4; reasons are Indonesian sentences
    dropped_summary(rec) -> [sentence]                               "yang kubuang dan kenapa"
    mark_agent_checked(json_path, by="agent") -> iso timestamp       stamps review.json agent_checked_at (the agent did read the sheet)
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

PLAY_S = 3.0
EARLY_S = 3.0
_TOK = re.compile(r"[a-z0-9']+")

REJECT_TEXT = {
    "tanpa_justifikasi": "justifikasi tidak lengkap",
    "pemicu_tidak_ditemukan": "kata pemicu tidak ada di kata ter-align",
    "pemicu_ragu": "waktu kata pemicu tidak terukur",
    "waktu_salah": "waktu di luar 0,05-0,2 dtk setelah akhir kata pemicu",
    "di_tengah_kata": "jatuh di tengah kata",
    "di_potongan": "jatuh di potongan / dekat batas potongan",
    "intent_tidak_cocok": "jenis bunyi tidak cocok dengan maksud kalimat",
    "lebih_dari_satu_per_beat": "beat itu sudah punya SFX lain",
    "jarak": "terlalu dekat dengan SFX lain",
    "juri_tidak_cocok": "juri menilai tidak cocok",
    "juri_mengganggu": "juri menilai mengganggu",
    "juri_gagal": "juri gagal menilai (budget/error), ditolak demi aman",
    "beat_ditolak": "beat-nya ditolak",
    "lint": "gagal pemeriksaan akhir",
}


# ------------------------------------------------------------------------------------------------------- helpers
def _gates(rec: dict) -> dict:
    g = rec.get("gates") or {}
    if isinstance(g, list):
        return {str(x.get("id")): x for x in g if isinstance(x, dict)}
    return {str(k): (v if isinstance(v, dict) else {"status": str(v)}) for k, v in g.items()}


def _status(g: dict) -> str:
    return str((g or {}).get("status") or "").upper()


def _tok(s) -> set[str]:
    return set(_TOK.findall(str(s or "").lower()))


def play_window(t: float, dur: float | None = None) -> dict:
    a = max(0.0, float(t) - PLAY_S / 2)
    b = a + PLAY_S
    if dur:
        b = min(b, float(dur)); a = max(0.0, b - PLAY_S) if b - a < PLAY_S else a
    return {"start": round(a, 2), "end": round(b, 2)}


def _num(x, d=0.0):
    try:
        return float(x)
    except (TypeError, ValueError):
        return d


def _is_user(it: dict) -> bool:
    return str(it.get("src") or "") == "user"


def _is_required(it: dict) -> bool:
    return bool(it.get("wajib") or it.get("required"))


def _kind_of_dropped(d: dict) -> str:
    return str(d.get("_type") or ("vfx" if (d.get("preset") and not d.get("kind")) else "sfx"))


def _judge_line(j: dict | None) -> str:
    if not j:
        return "-"
    bits = [str(j.get("mode") or "?"), f"heard={j.get('heard_ok')}", str(j.get("verdict") or "?")]
    if j.get("juri_tidak_mendengar"):
        bits.append("juri tidak mendengar")
    r = str(j.get("reason") or "")
    return " / ".join(bits) + (f" - {r[:140]}" if r else "")



# ------------------------------------------------------------------------------------------------------- honest one-line explanations (tegas lucu 3)
_INTERNAL = re.compile(r"\s*\([^()]*(?:harus dijaga|jangan dijump|jangan di-?jump|dijaga >=|jump-?cut|protect|keep_pauses|jangan dipotong)[^()]*\)", re.I)
_OVERCLAIM = re.compile(r"\b(tepat|pas banget|persis)\s+", re.I)


def clean_reason(text) -> str:
    """The director's reason without instructions it wrote to itself (e.g. '(celah ini harus dijaga >= 0,6 dtk, jangan dijump-cut)'), ."""
    t = _INTERNAL.sub("", str(text or "")).strip()
    t = re.sub(r"(?<![.…])\.\s*\.(?!\.)", ".", t)          # 'kata. (internal).' -> 'kata..' -> 'kata.'
    return re.sub(r"\s+", " ", t).strip()


def _first_sentence(text: str, limit: int = 160) -> str:
    t = re.sub(r"\s+", " ", str(text or "")).strip()
    m = re.match(r"(.+?[.!?])(\s|$)", t)
    t = m.group(1) if m else t
    return t[:limit].rstrip()


def _norm(t: str) -> str:
    return " ".join(sorted(_tok(t)))


def judge_text(j: dict | None) -> str:
    """ONE judge sentence, honest about how it judged.  'Juri (audio)' only when it really heard the sound; otherwise 'Juri (teks)', repeated fragments
    ('a | juri audio: b | c') collapse to one, and 'tepat / persis' is dropped from a verdict that was only read."""
    if not j:
        return ""
    audio = j.get("mode") == "audio" and j.get("heard_ok") is True and not j.get("juri_tidak_mendengar")
    parts = [p_.strip() for p_ in str(j.get("reason") or "").split(" | ") if p_.strip()]
    if audio:
        parts = [re.sub(r"^juri audio:\s*", "", p_, flags=re.I) for p_ in parts]
    else:
        parts = [p_ for p_ in parts if not re.match(r"^juri audio:", p_, re.I)] or parts[:1]
    why = _first_sentence(parts[0]) if parts else ""
    if not audio:
        why = _OVERCLAIM.sub("", why)
    v = str(j.get("verdict") or "?")
    return f"Juri ({'audio' if audio else 'teks'}): {v}" + (f" - {why}" if why else "")


def _lift_text(it: dict) -> str:
    lift = it.get("final_lift_db", it.get("lift_db"))
    if it.get("in_gap") or (lift is not None and _num(lift) >= 12.0):
        return "di celah hening"              # the no-SFX twin is near silence there: the dB difference says nothing about being heard
    return "" if lift is None else f"naik {_num(lift):.1f} dB".replace(".", ",")


def _dot(t: str) -> str:
    return t if not t or t.endswith((".", "!", "?")) else t + "."


def _mood_tail(it: dict) -> list[str]:
    return [f"mood {it['mood']}" + (f" / combo {it['combo_id']}" if it.get("combo_id") else "")] if it.get("mood") else []


def explain_sfx(it: dict) -> str:
    """One honest line per SFX: reason, how it was judged, and the facts (gap, lift, trigger, beat)."""
    j = it.get("justify") or {}
    tr = j.get("trigger") or {}
    bits = [_dot(clean_reason(j.get("reason") or it.get("reason"))), _dot(judge_text(it.get("judge")))]
    tail = []
    lt = _lift_text(it)
    if lt:
        tail.append(lt)
    if tr.get("text"):
        word = str(tr["text"]).strip(".,!? ").strip()
        tail.append(f"pemicu {word} @{_num(tr.get('s')):.2f}-{_num(tr.get('e')):.2f}")
    if j.get("beat_role") or j.get("intent"):
        tail.append(f"beat {j.get('beat_role') or '-'}/{j.get('intent') or '-'}")
    tail += _mood_tail(it)
    tail += [f"peringatan: {w}" for w in it.get("warn") or []]
    return " ".join(b for b in bits if b) + (" " + " · ".join(tail) if tail else "")


def explain_vfx(it: dict) -> str:
    why = str(it.get("reason") or it.get("why") or "").strip()
    why = "" if why.lower() in ("", "plan", "selector") else clean_reason(why)
    preset = str(it.get("preset") or "efek")
    if not why:
        why = f"{preset}: efek wajib (word slam di awal / impact di punchline akhir)." if (it.get("wajib") or it.get("required") or it.get("mandatory")) else f"{preset} di beat {it.get('beat_role') or '-'}."
    bits = [_dot(why), _dot(judge_text(it.get("judge")))]
    tail = _mood_tail(it)
    if it.get("warn_ragu"):
        tail.append("peringatan: ada kata caption yang belum pasti di beat ini")
    if it.get("beat_role"):
        tail.append(f"beat {it['beat_role']}")
    return " ".join(b for b in bits if b) + (" " + " · ".join(tail) if tail else "")


# ------------------------------------------------------------------------------------------------------- lint (f.3)
def lint(rec: dict) -> list[dict]:
    """Model-free safety net.  Findings with auto_drop=True are struck from the final render (by: lint)."""
    out: list[dict] = []
    try:
        import fx_justify as FJ
    except ImportError:                      # pragma: no cover
        FJ = None
    ragu_early = _ragu_early_words(rec)
    for it in rec.get("sfx") or []:
        if str(it.get("status", "keep")) == "drop" or _is_user(it):
            continue
        iid = str(it.get("id") or it.get("kind"))
        if FJ is not None:
            ok, why = FJ.justify_complete(it)
            if not ok:
                out.append({"item_id": iid, "kind": "sfx", "code": "tanpa_justifikasi", "detail": why, "auto_drop": True}); continue
        j = it.get("justify") or {}
        trig = j.get("trigger") or {}
        ts = str(trig.get("ts_src") or "").lower()
        if FJ is not None and ts in FJ.FORBIDDEN_TS_SRC:
            out.append({"item_id": iid, "kind": "sfx", "code": "pemicu_ragu", "detail": f"waktu kata pemicu tidak terukur (ts_src={ts!r})", "auto_drop": True})
            continue
        if trig.get("ragu") or trig.get("ragu_warn"):       # tegas lucu 3: a doubtful trigger word is a warning, the sound stays
            out.append({"item_id": iid, "kind": "sfx", "code": "pemicu_ragu_peringatan", "detail": f"kata pemicu '{trig.get('text')}' belum pasti terdengar", "auto_drop": False})
        jd = it.get("judge")
        if not jd:
            out.append({"item_id": iid, "kind": "sfx", "code": "tanpa_putusan_juri", "detail": "SFX AI tanpa putusan juri", "auto_drop": True})
        elif jd.get("mode") == "audio" and jd.get("heard_ok") is False:
            out.append({"item_id": iid, "kind": "sfx", "code": "verdict_audio_dipakai_tanpa_dengar", "detail": "heard_ok false tapi verdict audio dipakai", "auto_drop": True})
    for it in rec.get("vfx") or []:
        if str(it.get("status", "keep")) == "drop" or _is_user(it) or _is_required(it):
            continue
        iid = str(it.get("id") or it.get("preset"))
        if not it.get("judge"):
            out.append({"item_id": iid, "kind": "vfx", "code": "tanpa_putusan_juri", "detail": "VFX non-wajib tanpa putusan juri", "auto_drop": True})
        else:
            t = _num(it.get("t_out"))
            if any(abs(_num(w.get("t")) - t) <= 0.5 for w in (rec.get("captions") or {}).get("ragu") or []):
                out.append({"item_id": iid, "kind": "vfx", "code": "beat_ragu", "detail": "efek di beat yang punya kata ragu (peringatan, efek tetap)", "auto_drop": False})
    # judge never heard anything but its audio verdicts are in use
    stats = rec.get("judge_stats") or {}
    if stats.get("heard_ok_rate") == 0 and any((i.get("judge") or {}).get("mode") == "audio" and (i.get("judge") or {}).get("verdict") == "cocok"
                                               for i in rec.get("sfx") or []):
        out.append({"item_id": "*", "kind": "sfx", "code": "heard_ok_rate_nol", "detail": "heard_ok_rate 0 tapi ada verdict audio dipakai", "auto_drop": True})
    # density per 10 s
    lim = _num((rec.get("limits") or {}).get("max_vfx_per_10s"), 0)
    if lim:
        ts = sorted(_num(i.get("t_out")) for i in rec.get("vfx") or [] if str(i.get("status", "keep")) != "drop")
        for i, a in enumerate(ts):
            n = sum(1 for b in ts if a <= b < a + 10.0)
            if n > lim:
                out.append({"item_id": "*", "kind": "vfx", "code": "melebihi_batas_per_10s", "detail": f"{n} efek dalam 10 dtk dari {a:.1f} dtk (maks {lim:g})", "auto_drop": False})
                break
    for w in ragu_early:
        out.append({"item_id": f"ragu@{_num(w.get('t')):.2f}", "kind": "caption", "code": "ragu_awal", "detail": f"kata ragu '{w.get('word')}' di {EARLY_S:g} dtk pertama", "auto_drop": False})
    return out


def _ragu_early_words(rec: dict) -> list[dict]:
    cap = rec.get("captions") or {}
    out = [w for w in cap.get("ragu") or [] if _num(w.get("t"), 99) < EARLY_S]
    for c in cap.get("cards") or []:
        if c.get("ragu") and _num(c.get("s"), 99) < EARLY_S and not any(abs(_num(w.get("t")) - _num(c.get("s"))) < 0.3 for w in out):
            out.append({"t": _num(c.get("s")), "word": ",".join(map(str, c["ragu"])) if isinstance(c["ragu"], list) else str(c["ragu"]), "reason": "kartu ber-ragu"})
    return out


# ------------------------------------------------------------------------------------------------------- handover (f.4)
def handover_ok(rec: dict) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    gates = _gates(rec)
    for gid, g in gates.items():
        if _status(g) == "FAIL" and g.get("hard", True):
            reasons.append(f"gate HARD gagal: {gid}")
    early = _ragu_early_words(rec)
    if early:
        reasons.append("ada kata ragu di 3 dtk pertama: " + ", ".join(str(w.get("word")) for w in early))
    title = rec.get("title") or {}
    ttoks = _tok(title.get("text"))
    cap_ragu = [w for w in (rec.get("captions") or {}).get("ragu") or [] if _tok(w.get("word")) & ttoks and ttoks]
    if cap_ragu:
        reasons.append("judul memuat kata ragu: " + ", ".join(str(w.get("word")) for w in cap_ragu))
    if str(title.get("source") or "ai") == "ai":
        for gid in ("hook.sentence_complete", "hook.title_clear"):
            st = _status(gates.get(gid))
            if st in ("", "FAIL", "SKIP"):
                reasons.append(f"{gid} {'tidak ada' if st == '' else st} untuk judul AI")
    for it in rec.get("sfx") or []:
        if str(it.get("status", "keep")) == "drop" or _is_user(it):
            continue
        iid = str(it.get("id") or it.get("kind"))
        try:
            import fx_justify as FJ
            ok, why = FJ.justify_complete(it)
        except ImportError:                  # pragma: no cover
            ok, why = bool(it.get("justify")), "justify hilang"
        if not ok:
            reasons.append(f"SFX {iid} tanpa justifikasi lengkap ({why})")
        elif not it.get("judge"):
            reasons.append(f"SFX {iid} tanpa putusan juri")
    st = _status(gates.get("captions.timing_source"))
    if st in ("", "FAIL", "SKIP"):
        reasons.append(f"captions.timing_source {'tidak ada' if st == '' else st}")
    if (rec.get("judge_stats") or {}).get("unjudged"):
        reasons.append("klip ditandai unjudged (--no-judge)")
    if not rec.get("agent_checked_at"):
        reasons.append("lembar review belum ditandai dibaca agen (agent_checked_at kosong)")
    return (not reasons), reasons


# ------------------------------------------------------------------------------------------------------- dropped summary
def _fmt_t(t) -> str:
    return f"{_num(t):.2f}".replace(".", ",")


def dropped_summary(rec: dict) -> list[str]:
    lines: list[str] = []
    for d in rec.get("dropped") or []:
        typ = _kind_of_dropped(d)
        nm = d.get("kind") or d.get("preset") or d.get("name") or typ
        code = str(d.get("reject") or "lint")
        why = REJECT_TEXT.get(code, code)
        det = str(d.get("reject_detail") or "").strip()
        who = f" ({d['by']})" if d.get("by") else ""
        t = d.get("t_out", d.get("t"))
        lines.append(f"{typ.upper()} {nm} {_fmt_t(t)} dtk dibuang{who}: {why}" + (f" [{det[:140]}]" if det else ""))
    for f in lint(rec):
        if f["auto_drop"]:
            lines.append(f"{f['kind'].upper()} {f['item_id']} dicoret lint: {f['code']} [{f['detail'][:120]}]")
    return lines


# ------------------------------------------------------------------------------------------------------- build
def lift_note(it: dict) -> str:
    """Text for the 'lift dB' column.  In a dialogue gap the no-SFX twin is near silence (the end sting after the last word: -54 LU), so 'final - twin' = 30 dB says nothing about
    audibility (P5 v3: 'lift 30,2 dB' for the m2 boing).  There the sheet shows what matters: the sound's own level in LUFS and that the dialogue was silent; over speech the lift."""
    lift = it.get("final_lift_db", it.get("lift_db"))
    if it.get("in_gap"):
        lu, dl = it.get("sfx_lu"), it.get("dlg_lu_local")
        return "celah dialog: SFX " + (f"{float(lu):.1f} LUFS" if lu is not None else "?") + (f", dialog {float(dl):.0f} LU (senyap)" if dl is not None else "")
    return "" if lift is None else f"{float(lift):.1f}"


def _sfx_row(it: dict, dur) -> dict:
    j = it.get("justify") or {}
    tr = j.get("trigger") or {}
    t = _num(it.get("t_out", it.get("t")))
    return {"id": f"sfx:{it.get('id') or it.get('kind')}", "kind": "sfx", "t_out": t, "play": play_window(t, dur),
            "label": str(it.get("kind")), "beat": f"{j.get('beat_role') or '-'}/{j.get('intent') or '-'}",
            "trigger": f"{tr.get('text') or '-'} @{_num(tr.get('s')):.2f}-{_num(tr.get('e')):.2f} ({tr.get('ts_src') or '?'})",
            "reason": clean_reason(j.get("reason")), "summary": explain_sfx(it), "mood": it.get("mood"), "combo_id": it.get("combo_id"),
            "judge": it.get("judge"), "lift_db": it.get("final_lift_db", it.get("lift_db")),
            "status": str(it.get("status") or "keep"), "src": it.get("src") or "director", "in_gap": bool(it.get("in_gap")),
            "lift_note": lift_note(it)}


def _vfx_row(it: dict, dur) -> dict:
    t = _num(it.get("t_out", it.get("t")))
    return {"id": f"vfx:{it.get('id') or it.get('preset')}", "kind": "vfx", "t_out": t, "play": play_window(t, dur), "label": str(it.get("preset")),
            "beat": str(it.get("beat_role") or "-"), "intensity": it.get("intensity"), "reason": str(it.get("reason") or it.get("why") or ""), "summary": explain_vfx(it),
            "mood": it.get("mood"), "combo_id": it.get("combo_id"), "judge": it.get("judge"), "wajib": _is_required(it), "visible": it.get("visible"), "status": str(it.get("status") or "keep"),
            "src": it.get("src") or "director"}


_PART_LABEL = {"hook": "HOOK", "premis": "PREMIS", "pembuktian": "PEMBUKTIAN", "punchline": "PUNCHLINE"}


def story_rows(story: dict | None) -> dict | None:
    """Story4 for the sheet: the four parts with SOURCE seconds and OUTPUT seconds (HOOK first, then every kept part in order), the cuts with their reason, the totals.  Pure."""
    if not isinstance(story, dict) or not story.get("segments"):
        return None
    rows, t = [], 0.0
    tz = story.get("teaser")
    if tz:
        d = _num(tz.get("to_s")) - _num(tz.get("from_s"))
        rows.append({"part": "hook", "label": _PART_LABEL["hook"], "src_from": _num(tz.get("from_s")), "src_to": _num(tz.get("to_s")), "out_from": 0.0, "out_to": round(d, 2), "text": tz.get("text") or ""})
        t = d
    for sg in story["segments"]:
        d = _num(sg.get("to_s")) - _num(sg.get("from_s"))
        rows.append({"part": sg.get("part"), "label": _PART_LABEL.get(str(sg.get("part")), str(sg.get("part")).upper()), "src_from": _num(sg.get("from_s")), "src_to": _num(sg.get("to_s")),
                     "out_from": round(t, 2), "out_to": round(t + d, 2), "text": sg.get("text") or ""})
        t += d
    return {"mode": story.get("mode"), "confidence": story.get("confidence"), "out_s": story.get("out_s"), "parts": rows,
            "cuts": [{"src_from": _num(c.get("from_s")), "src_to": _num(c.get("to_s")), "dur": c.get("dur"), "kind": c.get("kind"), "why": c.get("why")} for c in story.get("cuts") or []],
            "warnings": list(story.get("warnings") or [])[:8]}


def build(rec: dict) -> dict:
    dur = rec.get("duration")
    cap = rec.get("captions") or {}
    items: list[dict] = []
    title = rec.get("title") or {}
    if title.get("text"):
        items.append({"id": "title", "kind": "title", "t_out": 0.0, "play": play_window(1.5, dur), "label": str(title["text"]),
                      "reason": f"sumber {title.get('source') or 'ai'}; kode {','.join(title.get('codes') or []) or '-'}", "judge": title.get("judge"), "status": "keep"})
    for ch in cap.get("changes") or []:
        t = _num(ch.get("t"))
        items.append({"id": f"cap:{t:.2f}", "kind": "caption_change", "t_out": t, "play": play_window(t, dur), "label": f"{ch.get('old')} -> {ch.get('new')}",
                      "reason": str(ch.get("rule") or ""), "status": "keep"})
    for w in cap.get("ragu") or []:
        t = _num(w.get("t"))
        items.append({"id": f"ragu:{t:.2f}", "kind": "ragu_word", "t_out": t, "play": play_window(t, dur), "label": str(w.get("word")),
                      "reason": f"{w.get('reason') or 'ragu'}; pass B: {w.get('pass_b') or '-'}; glosarium: {w.get('glossary') or '-'}", "status": "keep"})
    items += [_sfx_row(i, dur) for i in rec.get("sfx") or []]
    items += [_vfx_row(i, dur) for i in rec.get("vfx") or []]
    items.sort(key=lambda r: (r["t_out"], r["kind"]))
    ok, why = handover_ok(rec)
    gates = _gates(rec)
    cards = []
    for c in cap.get("cards") or []:
        said, shown = str(c.get("said") or ""), str(c.get("text") or "")
        cards.append({"s": _num(c.get("s")), "e": _num(c.get("e")), "said": said, "text": shown, "beda": bool(said) and _tok(said) != _tok(shown),
                      "ts_src": c.get("ts_src"), "ragu": c.get("ragu") or []})
    return {"version": 1, "clip_id": rec.get("clip_id"), "slug": rec.get("slug"), "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "gates": {k: {"status": _status(v), "hard": v.get("hard", True), "detail": v.get("detail", "")} for k, v in gates.items()},
            "items": items, "cards": cards, "ragu": cap.get("ragu") or [], "title": title,
            "sfx": [i for i in items if i["kind"] == "sfx"], "vfx": [i for i in items if i["kind"] == "vfx"],
            "overlay": rec.get("overlay") or {}, "dropped": rec.get("dropped") or [], "dropped_summary": dropped_summary(rec),
            "warnings": list(rec.get("warnings") or []), "lint": lint(rec), "judge_stats": rec.get("judge_stats") or {}, "handover": {"ok": ok, "reasons": why},
            "agent_checked_at": rec.get("agent_checked_at"), "story": story_rows(rec.get("story"))}


# ------------------------------------------------------------------------------------------------------- markdown
def _row(*cells) -> str:
    return "| " + " | ".join(str(c).replace("|", "/").replace("\n", " ") for c in cells) + " |"


def _mood_cell(r: dict) -> str:
    return f"{r.get('mood')} / {r.get('combo_id') or '-'}" if r.get("mood") else ""


def _pct(x) -> str:
    return "-" if x is None else f"{100 * float(x):.0f}%"


def to_markdown(rv: dict) -> str:
    L: list[str] = [f"# Lembar review: {rv.get('slug') or rv.get('clip_id')}", ""]
    L += ["## 1. Status", ""]
    for w in rv.get("warnings") or []:
        L.append(f"- **PERINGATAN KERAS** {w}")
    bad = {k: v for k, v in rv["gates"].items() if v["status"] in ("FAIL", "WARN", "SKIP")}
    if not bad:
        L.append("Semua gate PASS.")
    for k, v in sorted(bad.items(), key=lambda kv: ({"FAIL": 0, "WARN": 1, "SKIP": 2}[kv[1]["status"]], kv[0])):
        tag = "HARD FAIL" if v["status"] == "FAIL" and v["hard"] else v["status"]
        L.append(f"- **{tag}** `{k}` {v['detail']}" + (" (dilewati, bukan lulus)" if v["status"] == "SKIP" else ""))
    sty = rv.get("story")
    if sty:
        L += ["", "## 1b. Cerita 4 bagian", "", f"- {sty.get('mode')}, keyakinan {sty.get('confidence')}, keluaran {sty.get('out_s')} dtk", "",
              _row("bagian", "dtk klip", "dtk sumber", "kalimat"), _row(*["---"] * 4)]
        for r in sty["parts"]:
            L.append(_row(r["label"], f"{r['out_from']:.1f}-{r['out_to']:.1f}", f"{r['src_from']:.1f}-{r['src_to']:.1f}", str(r.get("text") or "")[:110]))
        if sty["cuts"]:
            L += ["", "Yang dibuang:"] + [f"- {c['src_from']:.1f}-{c['src_to']:.1f} dtk sumber ({c.get('dur')} dtk), {str(c.get('kind') or '').replace('_', ' ')}: {c.get('why') or '-'}" for c in sty["cuts"]]
    L += ["", "## 2. Transkrip ter-align vs caption", "", _row("waktu", "diucapkan (pass A)", "caption tampil", "beda?", "ts_src", "ragu"), _row(*["---"] * 6)]
    for c in rv["cards"]:
        L.append(_row(f"{c['s']:.2f}-{c['e']:.2f}", c["said"], c["text"], "BEDA" if c["beda"] else "", c["ts_src"] or "", ",".join(map(str, c["ragu"]))))
    L += ["", "## 3. Kata ragu", "", _row("waktu", "kata", "alasan", "pass B", "saran glosarium"), _row(*["---"] * 5)]
    for w in rv["ragu"]:
        L.append(_row(f"{_num(w.get('t')):.2f}", w.get("word"), w.get("reason"), w.get("pass_b") or "", w.get("glossary") or ""))
    t = rv["title"]
    L += ["", "## 4. Judul", ""]
    if t:
        L += [f"- Teks: **{t.get('text')}** (sumber {t.get('source') or 'ai'})", f"- Kode aturan: {', '.join(t.get('codes') or []) or '-'}",
              f"- Putusan juri: {json.dumps(t.get('judge'), ensure_ascii=False) if t.get('judge') else '-'}",
              f"- Kalimat pertama yang terdengar: {t.get('first_sentence') or '-'}",
              f"- hook.sentence_complete: {rv['gates'].get('hook.sentence_complete', {}).get('status') or 'tidak ada'}"]
    else:
        L.append("(tanpa judul)")
    L += ["", "## 5. SFX", "", _row("#", "waktu", "jenis", "mood / combo", "alasan (satu kalimat jujur)", "status"), _row(*["---"] * 6)]
    for i, r in enumerate(rv["sfx"], 1):
        L.append(_row(i, f"{r['t_out']:.2f}", r["label"], _mood_cell(r), r.get("summary") or r["reason"], r["status"]))
    L += ["", "## 6. VFX", "", _row("#", "waktu", "preset", "intensitas", "mood / combo", "alasan (satu kalimat jujur)", "wajib?", "terlihat", "status"), _row(*["---"] * 9)]
    for i, r in enumerate(rv["vfx"], 1):
        L.append(_row(i, f"{r['t_out']:.2f}", r["label"], r.get("intensity") or "", _mood_cell(r), r.get("summary") or r["reason"], "ya" if r.get("wajib") else "",
                      r.get("visible") if r.get("visible") is not None else "", r["status"]))
    ov = rv["overlay"]
    L += ["", "## 7. Overlay sumber", ""]
    if ov.get("boxes"):
        L.append(f"- Kotak: {json.dumps(ov['boxes'], ensure_ascii=False)}")
        L.append("- Timer sumber dibiarkan terlihat (tidak ditutup); caption bergeser bila perlu.")
    else:
        L.append("Tidak ada overlay statis terdeteksi.")
    L += ["", "## 8. Yang kubuang dan kenapa", ""]
    L += [f"- {s}" for s in rv["dropped_summary"]] or ["(tidak ada)"]
    if rv["lint"]:
        L += ["", "Lint:"] + [f"- [{f['kind']}] {f['item_id']}: {f['code']} ({f['detail']})" for f in rv["lint"]]
    st = rv["judge_stats"]
    L += ["", "## 9. Biaya juri dan metrik buang", ""]
    if st:
        L += [f"- Biaya: ${st.get('cost_usd', 0):.5f}, panggilan {st.get('calls', 0)}, cache {st.get('cached', 0)}, waktu {st.get('wall_s', 0)} dtk",
              f"- Diusulkan {st.get('n_proposed', 0)}, dipertahankan {st.get('n_kept', 0)}, dibuang juri {st.get('n_dropped_judge', 0)}, dibuang aturan {st.get('n_dropped_rules', 0)}",
              f"- discard_rate SFX {_pct(st.get('discard_rate_sfx'))} (audio {_pct(st.get('discard_rate_sfx_audio'))}, teks {_pct(st.get('discard_rate_sfx_text'))}), "
              f"VFX {_pct(st.get('discard_rate_vfx'))}, aturan {_pct(st.get('rule_drop_rate'))}",
              f"- heard_ok_rate {_pct(st.get('heard_ok_rate'))}, unreliable {st.get('unreliable')}"]
    else:
        L.append("(tidak ada data juri)")
    h = rv["handover"]
    L += ["", "## 10. Syarat serah", "", f"- **{'BOLEH diserahkan' if h['ok'] else 'TIDAK boleh diserahkan'}**"]
    L += [f"  - [ ] {r}" for r in h["reasons"]]
    return "\n".join(L) + "\n"


def write(rec: dict, json_path, md_path) -> dict:
    rv = build(rec)
    Path(json_path).parent.mkdir(parents=True, exist_ok=True)
    Path(json_path).write_text(json.dumps(rv, ensure_ascii=False, indent=1), encoding="utf-8")
    Path(md_path).parent.mkdir(parents=True, exist_ok=True)
    Path(md_path).write_text(to_markdown(rv), encoding="utf-8")
    return rv


def mark_agent_checked(json_path, by: str = "agent") -> str:
    p = Path(json_path)
    d = json.loads(p.read_text(encoding="utf-8"))
    ts = time.strftime("%Y-%m-%dT%H:%M:%S")
    d["agent_checked_at"] = ts
    d["agent_checked_by"] = by
    p.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    return ts
