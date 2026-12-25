"""AI Director for Clipping Tools: the model you set picks moments, hooks, edit plans and reviews renders.

Standalone module (no Flask/pipeline imports).  Every public function accepts an optional
``progress(pct, msg)`` callback so a Flask endpoint can run it in a background job.

Key handling: the key is read from env AI_API_KEY at call time and never written anywhere.
Only the CLI helper ``_dev_load_key`` (used for local test runs) reads it from .env.

Public API
    load_words(transcript_path)                       -> list[word]
    scan_moments(words, duration, n=12, ...)          -> list[candidate]   (text only)
    watch_verify(candidate, source_mp4, words, ...)   -> verdict dict      (AI watches + listens)
    watch_verify_many(cands, source_mp4, words, ...)  -> re-ranked candidates
    suggest_hooks(candidate, words, k=4)              -> {"hooks": [...], "cold_open": {...}|None}
    plan_edit(candidate, words, hook=None)            -> edit plan (schema in AI_DIRECTOR.md)
    review_render(video_proxy, plan, words)           -> {"issues": [...], "plan_patch": {...}}
    apply_plan_patch(plan, patch, words)              -> validated plan
    run_auto_edit(source_dir, n, ...)                 -> scan + watch + rerank, saved to ai_out/
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures as cf
import copy
import difflib
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                      # transcript_path is relative to this
OUT = HERE / "ai_out"
CACHE = OUT / "cache"
PROMPT_VERSION = "v1"
DEFAULT_TEXT_MODEL = ""
FFMPEG = os.environ.get("FFMPEG", "ffmpeg")

WINDOW_S = 270.0
OVERLAP_S = 120.0   # >= the longest clip (MAX_CLIP_S, now 2 min): a whole topic that straddles a window edge still sits inside one window
LEAD_S = 0.15       # keep a hair of air before the first word
TAIL_S = 0.35       # laugh tail after the last word
MAX_DUR = 120.0     # tegas lucu 3: a talking clip may run to 2 min when the topic needs it to FINISH (never padded)

# ---- clip duration rules: ONE source of truth (auto_clip, plan_store, clip_qa import these).  A template overrides them in director.min_clip_s /
# target_min_s / target_max_s and ending.max_clip_s.  A clip that holds a song keeps singing.MIN_SING_CLIP_S (40 s) .. MAX_SING_CLIP_S (120 s).
MIN_CLIP_S = 35.0       # HARD floor for a talking clip: a shorter topic is extended to a real topic boundary or dropped, never padded
TARGET_MIN_S = 38.0     # preferred band 38-50 s (the only data we have: every clip >= 35 s got >= 1.2k YouTube views)
TARGET_MAX_S = 50.0
MAX_CLIP_S = 120.0      # same as the template ending.max_clip_s (2 min: the last thought of the topic must finish)
OUT_MARGIN_S = 0.25     # extend_to_min asks for min + this much SOURCE: start_trim / end_room / cut guard move the edges by a few frames and duration.min measures the OUTPUT (P5 v4)
MIN_RAW_S = 12.0        # the scan keeps 12-35 s moments as raw material for extend_to_min

_calls_lock = threading.Lock()
CALLS: list[dict] = []   # per-call log (also appended to ai_out/cost_log.jsonl)


def _noop(pct, msg=""):
    pass


# --------------------------------------------------------------------------- text utils
def norm(t: str) -> str:
    return re.sub(r"[^\w]", "", str(t).lower(), flags=re.UNICODE)


def ntokens(text: str) -> list[str]:
    return [x for x in (norm(w) for w in re.findall(r"\S+", str(text))) if x]


# --------------------------------------------------------------------------- transcript -> words
def load_words(transcript_path: str | Path) -> list[dict]:
    """Clean word list [{i,s,e,t}] from transcript-segments.json (Whisper or rolling-VTT style)."""
    p = Path(transcript_path)
    if not p.is_absolute() and not p.exists():
        p = ROOT / p
    data = json.loads(p.read_text(encoding="utf-8"))
    segs = data.get("segments", []) if isinstance(data, dict) else data
    segs = sorted((s for s in segs if isinstance(s, dict)), key=lambda s: float(s.get("start", 0)))
    out: list[dict] = []
    covered: list[tuple[float, float]] = []
    for s in segs:
        ws = s.get("words") or []
        # rolling-caption cues repeat the tail of the previous cue: drop the repeated prefix
        if ws and out:
            seg_toks = [norm(str(w.get("text", w.get("word", "")))) for w in ws]
            tail = [norm(x["t"]) for x in out[-24:]]
            best = 0
            for k in range(min(len(seg_toks), len(tail), 24), 0, -1):
                if tail[-k:] == seg_toks[:k] and (k >= 2 or ws[0].get("timed") is False):
                    best = k
                    break
            ws = ws[best:]
        for w in ws:
            t = str(w.get("text", w.get("word", ""))).strip()
            if not t:
                continue
            try:
                a = float(w.get("start", s["start"])); b = float(w.get("end", s["end"]))
            except (KeyError, TypeError, ValueError):
                continue
            if out and a < out[-1]["e"] - 0.05:        # rolling-caption duplicate
                continue
            out.append({"s": round(a, 3), "e": round(max(b, a + 0.03), 3), "t": t})
        if s.get("words"):
            covered.append((float(s["start"]), float(s["end"])))
    # final-text segments without word timings that are not covered by word segments: spread evenly
    cov_starts = [c[0] for c in covered]
    extra = []
    import bisect
    for s in segs:
        if s.get("words"):
            continue
        a, b = float(s.get("start", 0)), float(s.get("end", 0))
        if b - a <= 0.3:
            continue
        k = bisect.bisect_left(cov_starts, a)
        cov = 0.0
        for c in covered[max(0, k - 3):k + 4]:
            cov += max(0.0, min(b, c[1]) - max(a, c[0]))
        if cov / (b - a) > 0.4:
            continue
        toks = re.findall(r"\S+", str(s.get("text", "")))
        if not toks:
            continue
        near = [w for w in out if a - 3 <= w["s"] <= b + 3]
        if near and quote_in(" ".join(toks), near, thr=0.7):      # rolling-caption repeat, already have it
            continue
        wts = [max(1, len(norm(x))) for x in toks]; tot = sum(wts); acc = 0
        for x, wt in zip(toks, wts):
            extra.append({"s": round(a + (b - a) * acc / tot, 3), "e": round(a + (b - a) * (acc + wt) / tot, 3), "t": x})
            acc += wt
    if extra:
        out.extend(extra)
        out.sort(key=lambda w: w["s"])
        clean = []
        for w in out:
            if clean and w["s"] < clean[-1]["e"] - 0.05:
                continue
            clean.append(w)
        out = clean
    for i, w in enumerate(out):
        w["i"] = i
    return out


def words_hash(words: list[dict]) -> str:
    h = hashlib.sha1()
    for w in words:
        h.update((w["t"] + "|").encode("utf-8"))
    return h.hexdigest()[:12]


def make_lines(words: list[dict], max_words: int = 16, gap: float = 0.7) -> list[dict]:
    """Sentence-ish lines with exact word index ranges."""
    lines, cur = [], []
    for k, w in enumerate(words):
        cur.append(w)
        nxt = words[k + 1] if k + 1 < len(words) else None
        end = (re.search(r"[.?!…]$", w["t"]) or w["t"].endswith("]")) and len(cur) >= 3
        if end or len(cur) >= max_words or nxt is None or nxt["s"] - w["e"] > gap:
            lines.append({"a": cur[0]["i"], "b": cur[-1]["i"], "s": cur[0]["s"], "e": cur[-1]["e"],
                          "text": " ".join(x["t"] for x in cur)})
            cur = []
    for n, l in enumerate(lines):
        l["n"] = n
    return lines


def lines_prompt(lines: list[dict]) -> str:
    return "\n".join(f"[w{l['a']}-{l['b']} {l['s']:.1f}-{l['e']:.1f}s] {l['text']}" for l in lines)


def _canon_all(toks: list[str]) -> list[str]:
    from spoken_variants import canon
    return [canon(t) for t in toks]


def quote_in(quote: str, words_slice: list[dict], thr: float = 0.85, *, fuzzy: bool = True) -> bool:
    """True when the quote is (nearly) a contiguous run of the transcript words.  fuzzy (P5 v4): when the exact spelling does not match, spelling variants of the same
    spoken word (gak / nggak, gue / gua, lu / lo; spoken_variants) count as equal."""
    return _quote_in(quote, words_slice, thr, False) or (fuzzy and _quote_in(quote, words_slice, thr, True))


def _quote_in(quote: str, words_slice: list[dict], thr: float, canon_tokens: bool) -> bool:
    q = ntokens(quote)
    if not q:
        return False
    toks = [norm(w["t"]) for w in words_slice]
    toks = [t for t in toks if t]
    if canon_tokens:
        q, toks = _canon_all(q), _canon_all(toks)
    n = len(q)
    if n > len(toks) + 2:
        return False
    qs = " ".join(q)
    joined = " ".join(toks)
    if qs in joined:
        return True
    best = 0.0
    step = max(1, n // 4)
    for i in range(0, max(1, len(toks) - n + 1), step):
        seg = toks[i:i + n + 2]
        sm = difflib.SequenceMatcher(None, q, seg, autojunk=False)
        match = sum(b.size for b in sm.get_matching_blocks())
        best = max(best, match / n)
        if best >= thr:
            return True
    return best >= thr


# --------------------------------------------------------------------------- LLM transport
def _text_model(task: str = "text_json") -> str:
    """Primary model for the task, chosen by model_router (env override > config > measured ranking)."""
    try:
        import model_router as _R
        ch = _R.chain(task)
        if ch:
            return ch[0]
    except Exception:  # noqa: BLE001 - router problems must never break the director
        pass
    return os.environ.get("AI_TEXT_MODEL", DEFAULT_TEXT_MODEL).strip() or DEFAULT_TEXT_MODEL


# ---- templates (templates.py): persona fragments are ADDITIVE; template=None / podcast leaves every prompt byte-identical ------------------
def _tpl(template):
    if template is None:
        return None
    try:
        import templates as _T
        if isinstance(template, dict) and "captions" in template:
            return template
        return _T.load_template(template)
    except Exception:  # noqa: BLE001
        return None


def _tpl_frag(template, kind: str) -> str:
    t = _tpl(template)
    if t is None:
        return ""
    try:
        import templates as _T
        return _T.director_fragment(t, kind)
    except Exception:  # noqa: BLE001
        return ""


def _parse_json(text: str) -> dict:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I)
    try:
        v = json.loads(text)
    except json.JSONDecodeError:
        a, b = text.find("{"), text.rfind("}")
        if a < 0 or b <= a:
            raise ValueError("no JSON in reply")
        v = json.loads(text[a:b + 1])
    if not isinstance(v, dict):
        raise ValueError("reply is not an object")
    return v


def _cache_path(source_id: str, key: str) -> Path:
    d = CACHE / (source_id or "_")
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{key}.json"


def llm_json(tag: str, system: str, user: str, *, source_id: str = "", max_tokens: int = 5000,
             video: Path | None = None, fps: float = 2.0, temperature: float = 0.2,
             retries: int = 3, timeout: int = 300, use_cache: bool = True, prefer: str | None = None) -> tuple[dict, dict]:
    """One AI call returning (parsed_json, meta).  Cached on (version, model, prompts, video hash).  prefer: model_router `prefer` (a model-id
    substring such as "gemini" is tried first; Kualitas WP4 title judge)."""
    model = _text_model("video_review" if video is not None else "text_json")
    h = hashlib.sha256()
    for part in (PROMPT_VERSION, model, tag, system, user, str(max_tokens)) + ((str(prefer),) if prefer else ()):
        h.update(part.encode("utf-8")); h.update(b"\0")
    vbytes = None
    if video is not None:
        vbytes = Path(video).read_bytes()
        h.update(hashlib.sha256(vbytes).digest())
    key = h.hexdigest()[:24]
    cp = _cache_path(source_id, f"{tag}-{key}")
    if use_cache and cp.is_file():
        try:
            d = json.loads(cp.read_text(encoding="utf-8"))
            meta = dict(d.get("meta", {})); meta["cached"] = True
            return d["result"], meta
        except (OSError, ValueError, KeyError):
            pass
    apikey = os.environ.get("AI_API_KEY", "").strip()
    if not apikey:
        raise RuntimeError("AI_API_KEY is not set")
    if video is not None:
        data_url = "data:video/mp4;base64," + base64.b64encode(vbytes).decode("ascii")
        user_content = [{"type": "video_url", "video_url": {"url": data_url}, "fps": float(fps),
                         "media_resolution": "default"}, {"type": "text", "text": user}]
    else:
        user_content = user
    t0 = time.time()

    def build(m):
        return {"messages": [{"role": "system", "content": system + "\nOutput exactly one valid JSON object. No markdown."},
                             {"role": "user", "content": user_content}],
                "max_completion_tokens": max_tokens, "temperature": temperature,
                "thinking": {"type": "disabled"}, "custom_params": {"thinking": {"type": "disabled"}},
                "reasoning": {"effort": "none"},
                "response_format": {"type": "json_object"}}

    def parse(res, m):
        content = res["choices"][0]["message"]["content"]
        if isinstance(content, list):
            content = "\n".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
        return _parse_json(content), res

    task_name = "video_review" if video is not None else "text_json"
    try:
        import model_router as _R
        (parsed, res), rmeta = _R.call_with_fallback(task_name, build, parse, tag=tag, source_id=source_id, timeout=timeout,
                                                     attempts_per_model=2, log_cost_line=False, **({"prefer": prefer} if prefer else {}))
    except Exception as e:  # noqa: BLE001 - never print provider bodies
        _log_call(source_id, {"tag": tag, "task": task_name, "model": model, "latency_s": round(time.time() - t0, 1),
                              "attempts": retries, "error": str(e)[:200]}, ok=False)
        raise RuntimeError(f"{tag}: LLM call failed ({str(e)[:160]})") from None
    u = res.get("usage", {}) if isinstance(res.get("usage"), dict) else {}
    meta = {"tag": tag, "task": task_name, "model": rmeta["model"],
            "latency_s": round(time.time() - t0, 1), "attempts": rmeta["attempts"],
            "cost": u.get("cost"), "prompt_tokens": u.get("prompt_tokens"),
            "completion_tokens": u.get("completion_tokens"), "cached": False}
    if rmeta.get("fallback"):
        meta["fallback"] = rmeta["fallback"]          # a later ladder step answered: cost_summary lists it with the reason
    _log_call(source_id, meta, ok=True)
    try:
        cp.write_text(json.dumps({"meta": meta, "result": parsed}, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass
    return parsed, meta


def _log_call(source_id: str, meta: dict, ok: bool) -> None:
    rec = dict(meta); rec.update(ok=ok, source=source_id, ts=int(time.time()))
    with _calls_lock:
        CALLS.append(rec)
        try:
            OUT.mkdir(parents=True, exist_ok=True)
            with open(OUT / "cost_log.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except OSError:
            pass


def cost_summary(calls: list[dict] | None = None) -> dict:
    calls = CALLS if calls is None else calls
    live = [c for c in calls if not c.get("cached")]
    return {"calls": len(live), "failed": sum(1 for c in live if not c.get("ok", True)),
            "cached": sum(1 for c in calls if c.get("cached")),
            "cost": round(sum(float(c.get("cost") or 0) for c in live), 5),
            "avg_latency_s": round(sum(c.get("latency_s", 0) for c in live) / max(1, len(live)), 1)}


# --------------------------------------------------------------------------- hallucination log
VALIDATION: dict[str, int] = {}


def _vlog(kind: str, detail: str = "") -> None:
    with _calls_lock:
        VALIDATION[kind] = VALIDATION.get(kind, 0) + 1
        try:
            OUT.mkdir(parents=True, exist_ok=True)
            with open(OUT / "validation_log.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"kind": kind, "detail": detail[:300], "ts": int(time.time())}, ensure_ascii=False) + "\n")
        except OSError:
            pass


# --------------------------------------------------------------------------- 1. scan
SCAN_SYSTEM = """You are a senior short-form video editor (YouTube Shorts / TikTok / Reels) who cuts Indonesian podcast comedy and talk shows.
You receive a transcript window. Each line is prefixed [wA-B start-end s] where A..B are the exact global word indices of that line.
Find the moments that can stand ALONE as a viral Short. What works (from analysing 2-4M view podcast Shorts):
- a hook inside 3 s (provocative question, named person/conflict, shocking claim) that makes sense with NO prior context
- ONE idea with a setup and a payoff; the clip must END right after the punchline/laugh (no trailing chatter)
- 38-50 s ideal, MINIMUM 35 s, hard max 120 (only when the topic really needs it to finish its last thought, never pad). A moment shorter than 35 s must include its setup and the reactions after the punchline; if the topic cannot fill 35 s, do not return it (never pad with filler or a second topic). Return the WHOLE topic, from its trigger question to its last reaction; laughter markers like [tertawa] near the end are a good signal
- reject: intros/outros, sponsor reads, small talk, long explanations with no payoff, moments needing earlier context, mid-thought starts
Laughter markers like [tertawa] and a chain of people reacting to the same joke (awkward admissions, forgetting names, roasting a friend, absurd twists) are strong signals; a clip needs a complete mini-story, not only a funny line.
Be harsh: returning ZERO moments for a window is correct when nothing is clearly strong. Do not pad the list.
start_word_idx must be the first word index of a line (a real sentence start); end_word_idx must be the last word index of a line (a real sentence end that lands on the punchline).
Scores are integers 1-5 and most moments should NOT be 5. Every score needs an evidence quote copied VERBATIM from the transcript (<= 14 words). Never invent text.
Return JSON: {"moments":[{"start_word_idx":int,"end_word_idx":int,"title":"<=8 words, same language as transcript, built from words actually said",
"hook_line":"the verbatim opening line","why_it_works":"setup / conflict / payoff in 1-2 sentences",
"punchline_quote":"verbatim","punchline_word_idx":int,"retention_risks":["..."],
"scores":{"hook":{"score":1-5,"evidence":"verbatim quote"},"standalone_context":{...},"payoff":{...},"pacing":{...},"share":{...}}}]}"""

SCORE_KEYS = ("hook", "standalone_context", "payoff", "pacing", "share")
SCORE_W = {"hook": 0.28, "standalone_context": 0.2, "payoff": 0.28, "pacing": 0.1, "share": 0.14}


def _word_at(words: list[dict], idx) -> dict | None:
    try:
        idx = int(idx)
    except (TypeError, ValueError):
        return None
    return words[idx] if 0 <= idx < len(words) else None


def _snap_start_end(words, a, b, duration):
    """Return (src_start, src_end, a, b) snapped to word boundaries incl. lead/tail."""
    wa, wb = words[a], words[b]
    start = max(0.0, wa["s"] - LEAD_S)
    if a > 0:
        start = max(start, words[a - 1]["e"] + 0.02 if words[a - 1]["e"] < wa["s"] else start)
    end = wb["e"] + TAIL_S
    if b + 1 < len(words):
        end = min(end, words[b + 1]["s"] - 0.02) if words[b + 1]["s"] > wb["e"] + 0.06 else wb["e"] + 0.05
    end = min(end, duration)
    return round(start, 2), round(end, 2)


def _validate_moment(m: dict, words: list[dict], duration: float, win_a: int, win_b: int) -> tuple[dict | None, list[str]]:
    drops: list[str] = []
    try:
        a, b = int(m["start_word_idx"]), int(m["end_word_idx"])
    except (KeyError, TypeError, ValueError):
        return None, ["bad_indices"]
    a, b = max(a, win_a), min(b, win_b)
    if not (0 <= a < b < len(words)):
        return None, ["bad_indices"]
    start, end = _snap_start_end(words, a, b, duration)
    dur = end - start
    if dur < MIN_RAW_S or dur > MAX_DUR or end > duration + 0.01:      # 12-35 s stays as raw material: extend_to_min decides later
        return None, [f"duration_{dur:.0f}s"]
    sl = words[a:b + 1]
    scores, evid_bad = {}, 0
    raw_scores = m.get("scores") if isinstance(m.get("scores"), dict) else {}
    for k in SCORE_KEYS:
        v = raw_scores.get(k)
        if isinstance(v, dict):
            sc, ev = v.get("score"), str(v.get("evidence", ""))
        else:
            sc, ev = v, ""
        try:
            sc = max(1, min(5, int(round(float(sc)))))
        except (TypeError, ValueError):
            sc = 2
        ok = bool(ev) and quote_in(ev, sl)
        if not ok:
            evid_bad += 1
            _vlog("evidence_rejected", ev)
            sc = min(sc, 3)            # cannot claim a high score without a real quote
            ev = ""
        scores[k] = {"score": sc, "evidence": ev}
    punch_idx = m.get("punchline_word_idx")
    pw = _word_at(words, punch_idx)
    pq = str(m.get("punchline_quote", ""))
    if pq and not quote_in(pq, sl):
        _vlog("punchline_quote_rejected", pq); pq = ""
    if pw is None or not (a <= int(punch_idx) <= b):
        pw = words[b] if not pq else None
        if pw is None:                      # locate quote start
            q0 = ntokens(pq)[0] if ntokens(pq) else ""
            pw = next((w for w in sl if norm(w["t"]) == q0), words[b])
    title = str(m.get("title", "")).strip()
    ttoks = ntokens(title)
    vocab = {norm(w["t"]) for w in sl}
    # title words may paraphrase a bit but most content must be traceable to the clip
    content = [t for t in ttoks if len(t) > 3]
    if content and sum(t in vocab for t in content) / len(content) < 0.5:
        _vlog("title_untraceable", title)
        hl = str(m.get("hook_line", "")).strip()
        title = " ".join(w["t"] for w in sl[:7]).strip(" ,.") if not hl else " ".join(hl.split()[:8])
    hook_line = str(m.get("hook_line", "")).strip()
    if hook_line and not quote_in(hook_line, sl[:40]):
        _vlog("hook_line_rejected", hook_line)
        hook_line = ""
    if not hook_line:
        hook_line = " ".join(w["t"] for w in sl[:14])
    return {"a": a, "b": b, "source_start": start, "source_end": end, "title": title, "hook": hook_line,
            "why": str(m.get("why_it_works", ""))[:600], "punchline_s": round(pw["s"], 2),
            "punchline_quote": pq, "risks": [str(x)[:200] for x in (m.get("retention_risks") or [])][:5],
            "scores_raw": scores, "evid_bad": evid_bad}, drops


def duration_rules(template=None, cand: dict | None = None) -> dict:
    """{"min","target_min","target_max","max"} in seconds.  Defaults are the module constants, a template overrides them (director.min_clip_s /
    target_min_s / target_max_s, ending.max_clip_s).  A candidate that holds singing uses the singing rule (40 s .. 2 min) instead."""
    r = {"min": MIN_CLIP_S, "target_min": TARGET_MIN_S, "target_max": TARGET_MAX_S, "max": MAX_CLIP_S}
    t = _tpl(template)
    if t is not None:
        d = t.get("director") or {}
        for k, key in (("min", "min_clip_s"), ("target_min", "target_min_s"), ("target_max", "target_max_s")):
            v = _f(d.get(key))
            if v is not None and v > 0:
                r[k] = float(v)
        mx = _f((t.get("ending") or {}).get("max_clip_s"))
        if mx is not None and mx > 0:
            r["max"] = float(mx)
    if cand is not None and cand.get("singing"):
        try:
            import singing as _S
            r.update({"min": float(_S.MIN_SING_CLIP_S), "target_min": float(_S.MIN_SING_CLIP_S), "target_max": float(_S.MAX_SING_CLIP_S), "max": float(_S.MAX_SING_CLIP_S)})
        except Exception:  # noqa: BLE001
            pass
    r["target_min"] = max(r["target_min"], r["min"])
    r["target_max"] = max(min(r["target_max"], r["max"]), r["target_min"])
    return r


def duration_adjust(dur: float, rules: dict | None = None) -> float:
    """Score points for a clip length: a bonus inside the target band, a penalty below the minimum (up to -15) and above ~55 s (the old penalty for > 38 s is gone)."""
    r = rules or duration_rules()
    if dur < r["min"]:
        return -min(15.0, (r["min"] - dur) * 1.5)
    if r["target_min"] <= dur <= r["target_max"]:
        return 3.0
    soft = min(55.0, r["max"]) if r["max"] > 55.0 else r["max"] - 3.0
    if dur > soft:
        return -min(15.0, (dur - soft) * 1.5)
    return 0.0


def _base_score(scores_raw: dict, dur: float, evid_bad: int, rules: dict | None = None) -> float:
    s = sum(scores_raw[k]["score"] * SCORE_W[k] for k in SCORE_KEYS)      # 1..5
    val = (s - 1) / 4 * 100
    val += duration_adjust(dur, rules)
    val -= evid_bad * 2.5
    return round(max(0, val), 1)


def _to_candidate(v: dict, source_id: str, transcript_path: str, rules: dict | None = None) -> dict:
    sr = v["scores_raw"]
    cid = f"ai-{int(v['source_start'] * 10)}-{int(v['source_end'] * 10)}"
    scores = {"hook": sr["hook"]["score"], "context": sr["standalone_context"]["score"], "payoff": sr["payoff"]["score"],
              "pacing": sr["pacing"]["score"], "visual": 3.0, "share": sr["share"]["score"]}
    dur = v["source_end"] - v["source_start"]
    base = _base_score(sr, dur, v["evid_bad"], rules)
    return {"id": cid, "title": v["title"], "hook": v["hook"], "source_start": v["source_start"],
            "source_end": v["source_end"], "scores": scores, "note": v["why"],
            "review": "; ".join(v["risks"]) or "Belum ada risiko tercatat.", "status": "ai",
            "transcript_path": transcript_path, "score": base, "viral_score": base,
            "ai": {"punchline_s": v["punchline_s"], "punchline_quote": v["punchline_quote"],
                   "start_word_idx": v["a"], "end_word_idx": v["b"], "evidence": {k: sr[k]["evidence"] for k in SCORE_KEYS},
                   "retention_risks": v["risks"], "base_score": base, "source_id": source_id}}


def _overlap_ratio(a: dict, b: dict) -> float:
    ov = min(a["source_end"], b["source_end"]) - max(a["source_start"], b["source_start"])
    sh = min(a["source_end"] - a["source_start"], b["source_end"] - b["source_start"])
    return max(0.0, ov) / sh if sh > 0 else 0.0


def dedupe(cands: list[dict], max_overlap: float = 0.4) -> list[dict]:
    keep = []
    for c in sorted(cands, key=lambda c: -c["score"]):
        if all(_overlap_ratio(c, k) <= max_overlap for k in keep):
            keep.append(c)
    return keep


# --------------------------------------------------------------------------- moment_hint (owner pointer: keywords and / or mm:ss)
_HINT_TS_RX = re.compile(r"(?<!\d)(\d{1,2}):(\d{2})(?::(\d{2}))?(?!\d)")
HINT_BOOST = 35.0              # score points added to a candidate that matches the owner's hint
HINT_WIN_S = 120.0             # forced scan window: hinted second -/+ this


def parse_moment_hint(text) -> dict | None:
    """'playback Madura operasi laring 05:50' -> {"raw","times":[s],"tokens":[...]} or None when empty.  Times: mm:ss or h:mm:ss anywhere in the text."""
    raw = " ".join(str(text or "").split())
    if not raw:
        return None
    times = []
    for m in _HINT_TS_RX.finditer(raw):
        if m.group(3) is not None:
            sec = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
        else:
            sec = int(m.group(1)) * 60 + int(m.group(2))
        times.append(float(sec))
    rest = _HINT_TS_RX.sub(" ", raw)
    toks: list[str] = []
    for x in re.findall(r"\w+", rest, flags=re.UNICODE):
        t = norm(x)
        if len(t) >= 3 and t not in _TOPIC_STOP and t not in toks and not t.isdigit():
            toks.append(t)
    if not times and not toks:
        return None
    return {"raw": raw[:200], "times": times, "tokens": toks}


def _hint_tok_in(tok: str, wtok: str) -> bool:
    return wtok == tok or (len(tok) >= 5 and (tok in wtok or (len(wtok) >= 5 and wtok in tok)))


def hint_text_match(hint: dict | None, words_slice) -> float:
    """Share of the hint keywords that occur (stem-tolerant) in these words, 0..1."""
    if not hint or not hint.get("tokens"):
        return 0.0
    ws = [norm(w["t"]) for w in words_slice]
    hit = sum(1 for tk in hint["tokens"] if any(_hint_tok_in(tk, x) for x in ws))
    return hit / len(hint["tokens"])


def hint_locate(words: list[dict], hint: dict | None, win_s: float = 75.0, step_s: float = 15.0) -> list[float]:
    """Seconds the owner points at: every explicit time, plus the centres of the best keyword clusters (>= half of the keywords in a 75 s window, at most 2 apart)."""
    if not hint:
        return []
    out = [float(t) for t in hint.get("times") or []]
    if hint.get("tokens") and words:
        end_t = float(words[-1]["e"])
        scored = []
        t = 0.0
        while t < end_t:
            sl = [w for w in words if t <= w["s"] < t + win_s]
            if sl:
                cov = hint_text_match(hint, sl)
                if cov >= 0.5 or (cov > 0 and len(hint["tokens"]) == 1):
                    toks = hint["tokens"]
                    hits = sorted(w["s"] for w in sl if any(_hint_tok_in(tk, norm(w["t"])) for tk in toks))
                    scored.append((cov, -t, hits[len(hits) // 2] if hits else t + win_s / 2))
            t += step_s
        scored.sort(reverse=True)
        n_t = len(out)
        for _cov, _nt, c in scored:
            if all(abs(c - o) > 90.0 for o in out):
                out.append(round(float(c), 2))
            if len(out) >= n_t + 2:
                break
    return out


def apply_moment_hint(cands: list[dict], words: list[dict], duration: float, hint: dict | None, *, source_id: str = "", transcript_path: str = "") -> list[dict]:
    """Boost (+HINT_BOOST) every candidate that covers a hinted second (+-12 s) or holds >= 60 % of the hint keywords; when no candidate covers a hinted second, one is built
    around it (whole sentences, <= 70 s).  The mark is `ai.hint` = {match, boost, at}.  Never raises."""
    if not hint:
        return cands
    try:
        spots = hint_locate(words, hint)
        for c in cands:
            sl = [w for w in words if c["source_start"] - 0.01 <= w["s"] <= c["source_end"] + 0.01]
            m_t = next((t for t in spots if c["source_start"] - 12.0 <= t <= c["source_end"] + 12.0), None)
            cov = hint_text_match(hint, sl)
            if m_t is not None or cov >= 0.6:
                c.setdefault("ai", {})["hint"] = {"match": "waktu" if m_t is not None else "kata kunci", "boost": HINT_BOOST, "at": m_t, "keyword_share": round(cov, 2),
                                                  "score_before": c["score"]}
                c["score"] = round(float(c["score"]) + HINT_BOOST, 1)
        for t in spots:
            if any(c["source_start"] - 12.0 <= t <= c["source_end"] + 12.0 for c in cands if (c.get("ai") or {}).get("hint")):
                continue
            a = next((w["i"] for w in words if w["s"] >= t - 3.0), None)
            b = max((w["i"] for w in words if w["s"] <= t + 60.0), default=None)
            if a is None or b is None or b - a < 20:
                continue
            us = sentence_units(words, a, b)
            if not us:
                continue
            start = us[0]["s"]
            end = start
            for u in us:
                if u["e"] - start > 70.0:
                    break
                end = u["e"]
            if end - start < MIN_RAW_S:
                continue
            tx = " ".join(str(w["t"]) for w in words[a:b + 1][:7])
            base = 60.0
            cands.append({"id": f"ai-{int(start * 10)}-{int(end * 10)}", "title": tx, "hook": tx, "source_start": round(start, 2), "source_end": round(end, 2), "scores": {},
                          "note": "momen dari petunjuk pemilik: " + hint["raw"], "review": "Dibuat dari moment_hint (scan tidak menemukan momen di sini).", "status": "ai",
                          "transcript_path": transcript_path, "score": base + HINT_BOOST, "viral_score": base,
                          "ai": {"source_id": source_id, "start_word_idx": a, "end_word_idx": b, "base_score": base,
                                 "hint": {"match": "dibuat dari petunjuk", "boost": HINT_BOOST, "at": t, "synthetic": True, "score_before": base}}})
        return cands
    except Exception as exc:  # noqa: BLE001 - a hint never breaks the scan
        _vlog("hint_failed", str(exc))
        return cands


def scan_moments(words: list[dict], duration: float, n: int = 12, *, source_id: str = "",
                 transcript_path: str = "", progress=_noop, threads: int = 4, rank: bool = True, template=None, moment_hint=None) -> list[dict]:
    """Chunk transcript into ~8 min windows (30 s overlap), ask AI per window, merge, dedupe, final rank."""
    if not words:
        return []
    progress(2, "membagi transkrip")
    rules = duration_rules(template)
    dur_frag = "" if (rules["min"], rules["target_min"], rules["target_max"]) == (MIN_CLIP_S, TARGET_MIN_S, TARGET_MAX_S) else (
        f"\nDuration for THIS template: ideal {rules['target_min']:.0f}-{rules['target_max']:.0f} s, minimum {rules['min']:.0f} s (overrides the numbers above).")
    wins, t = [], 0.0
    end_t = words[-1]["e"]
    while t < end_t:
        a = next((w["i"] for w in words if w["e"] >= t), None)
        b = max((w["i"] for w in words if w["s"] <= t + WINDOW_S), default=None)
        if a is not None and b is not None and b - a > 40:
            wins.append((a, b, t))
        t += WINDOW_S - OVERLAP_S
    hint = moment_hint if isinstance(moment_hint, dict) else parse_moment_hint(moment_hint)
    wins = [(a_, b_, t_, "") for a_, b_, t_ in wins]
    if hint:                                              # forced windows: the hinted second -/+ HINT_WIN_S is always scanned on its own, with the hint in the prompt
        for hs in hint_locate(words, hint):
            a_ = next((w["i"] for w in words if w["e"] >= hs - HINT_WIN_S), None)
            b_ = max((w["i"] for w in words if w["s"] <= hs + HINT_WIN_S), default=None)
            if a_ is not None and b_ is not None and b_ - a_ > 40:
                wins.append((a_, b_, hs, f"The owner points at about {int(hs // 60)}:{int(hs % 60):02d} ({hint['raw']}). Return the moment that contains it first (whole story, setup to payoff), then up to 2 others."))
    done = [0]
    stats = {"windows": len(wins), "moments_raw": 0, "moments_valid": 0, "dropped": {}}

    def one(win):
        a, b, t0, note = win
        ws = words[a:b + 1]
        lines = make_lines(ws)
        user = (f"Transcript window {ws[0]['s']:.0f}s-{ws[-1]['e']:.0f}s of a {duration/60:.0f} min video. "
                f"Return up to 4 moments (zero is fine).\n" + (note + "\n" if note else "") + "\n" + lines_prompt(lines))
        res, meta = llm_json("scan", SCAN_SYSTEM + dur_frag + _tpl_frag(template, "scan"), user, source_id=source_id, max_tokens=6000)
        out = []
        moms = res.get("moments") if isinstance(res.get("moments"), list) else []
        stats["moments_raw"] += len(moms)
        for m in moms:
            if not isinstance(m, dict):
                continue
            v, drops = _validate_moment(m, words, duration, a, b)
            if v is None:
                for d in drops:
                    stats["dropped"][d.split("_")[0] if d.startswith("duration") else d] = stats["dropped"].get(d.split("_")[0] if d.startswith("duration") else d, 0) + 1
                continue
            stats["moments_valid"] += 1
            out.append(_to_candidate(v, source_id, transcript_path, rules))
        done[0] += 1
        progress(5 + 70 * done[0] / len(wins), f"window {done[0]}/{len(wins)}: {len(out)} momen")
        return out

    cands: list[dict] = []
    failed = 0
    with cf.ThreadPoolExecutor(max_workers=threads) as ex:
        for fut in [ex.submit(one, w) for w in wins]:
            try:
                cands.extend(fut.result())
            except Exception as e:                      # one failing window must not kill the scan
                failed += 1
                _vlog("window_failed", str(e))
    stats["windows_failed"] = failed
    cands = dedupe(cands)
    stats["after_dedupe"] = len(cands)
    if rank and len(cands) > 1:
        progress(78, "ranking lintas-window")
        try:
            cands = rank_candidates(cands, words, source_id=source_id, template=template)
        except Exception as e:
            _vlog("rank_failed", str(e))
    if hint:
        cands = dedupe(apply_moment_hint(cands, words, duration, hint, source_id=source_id, transcript_path=transcript_path))
        stats["hint"] = hint
    cands.sort(key=lambda c: -c["score"])
    cands = cands[:n]
    for c in cands:
        c.setdefault("ai", {})["scan_stats"] = None
    scan_moments.last_stats = stats
    progress(85, f"{len(cands)} kandidat")
    return cands


# --------------------------------------------------------------------------- 1b. minimum duration: extend to a real topic boundary, or drop
LONG_PAUSE_S = 1.5          # a pause this long is a topic boundary for the START (and for the end unless the next line clearly continues the topic)
END_BRIDGE_MAX_S = 4.0      # the END may bridge a pause of 1.5-4 s (a laugh) when the next line clearly continues the topic; never a longer one
SHORT_REACTION_WORDS = 5    # a unit this short ("Bikin juga?", "Hah?") counts as part of the topic it follows
_SENT_END_RX = re.compile(r"[.?!…][\"')\]]*$")
_TOPIC_STOP = {"yang", "dengan", "untuk", "dari", "karena", "tetapi", "tapi", "jadi", "kalau", "sudah", "udah", "belum", "banget", "sekali", "begitu", "gitu", "gimana",
               "bagaimana", "kenapa", "apakah", "nggak", "enggak", "gak", "tidak", "juga", "cuma", "hanya", "lagi", "terus", "emang", "memang", "seperti", "kayak", "kayaknya",
               "orang", "dulu", "tuh", "deh", "dong", "sih", "kali", "pada", "adalah", "ketika", "waktu", "sama", "sebuah", "mereka", "kamu", "gua", "gue", "elu", "kita",
               "saya", "aku", "dia", "itu", "ini", "lah", "nih", "kan", "lagian", "soalnya", "masih", "bisa", "mau", "harus", "punya", "dapat", "ada", "apa", "siapa"}


def _content_tokens(text_words) -> list[str]:
    out = []
    for w in text_words:
        t = norm(w["t"] if isinstance(w, dict) else str(w))
        if len(t) >= 5 and t not in _TOPIC_STOP and not t.isdigit():
            out.append(t)
    return out


def sentence_units(words: list[dict], lo: int, hi: int, gap: float = 0.45) -> list[dict]:
    """Sentence-like units over words[lo..hi] (global indices): a unit ends at end punctuation or before a pause >= `gap`.
    {"s","e" (first word start / last word end), "i0","i1" (global word indices)}."""
    units, cur = [], None
    for k in range(lo, hi + 1):
        w = words[k]
        if cur is None:
            cur = {"s": float(w["s"]), "e": float(w["e"]), "i0": k, "i1": k}
        else:
            cur["e"], cur["i1"] = float(w["e"]), k
        nxt = words[k + 1] if k + 1 <= hi else None
        if nxt is None or _SENT_END_RX.search(str(w["t"]).strip()) or float(nxt["s"]) - float(w["e"]) >= gap:
            units.append(cur)
            cur = None
    if cur is not None:
        units.append(cur)
    return units


def _speaker_of(speakers, s: float, e: float) -> str | None:
    """Speaker with the most overlap with [s, e] in the diarization segments, None when unknown."""
    if not speakers:
        return None
    acc: dict[str, float] = {}
    for x in speakers:
        ov = min(e, x["e"]) - max(s, x["s"])
        if ov > 0:
            acc[x["speaker"]] = acc.get(x["speaker"], 0.0) + ov
    return max(acc, key=acc.get) if acc else None


def _unit_continues(ref: set, words: list[dict], units: list[dict], k: int, *, forward: bool, gap: float, topic_check=None, ref_text: str = "", strong: bool = False) -> bool:
    """Does unit k still belong to the topic whose content tokens are `ref`?
    forward (extending the END): a short reaction ("Bikin juga?", "Hah?") always does; any other unit, together with the two after it, must share >= 2 content tokens
    with the topic (>= 1 for a line of <= 9 words).  `strong` (the clip already reached its target length, only the topic's own closing lines may still join) asks >= 2 shared
    tokens and a short reaction only within 0.8 s.  A gap of 1.5-4 s (a laugh, a breath) is bridged only by a strong match (>= 2 shared tokens), a longer gap never.
    backward (extending the START): stricter, the unit must share tokens itself (>= 1 for <= 9 words, else >= 2) and the gap must be < 1.5 s; no automatic pass for a short line.
    `topic_check(ref_text, unit_text) -> bool | None` (e.g. a model call) wins when it answers."""
    u = units[k]
    ws = words[u["i0"]:u["i1"] + 1]
    if gap >= (END_BRIDGE_MAX_S if forward else LONG_PAUSE_S):
        return False
    if topic_check is not None:
        try:
            ans = topic_check(ref_text, " ".join(w["t"] for w in ws))
        except Exception:  # noqa: BLE001 - the heuristic below is the fallback
            ans = None
        if ans is not None:
            return bool(ans)
    toks = set(_content_tokens(ws))
    if forward:
        for j in (k + 1, k + 2):
            if j < len(units) and units[j]["s"] - units[j - 1]["e"] < LONG_PAUSE_S:
                toks |= set(_content_tokens(words[units[j]["i0"]:units[j]["i1"] + 1]))
    shared = len(toks & ref)
    if forward and len(ws) <= SHORT_REACTION_WORDS and gap < (0.8 if strong else LONG_PAUSE_S):
        return True
    need = 1 if len(ws) <= 9 else 2
    if forward and (gap >= LONG_PAUSE_S or strong):
        need = 2
    return shared >= need


def extend_to_min(cand: dict, words: list[dict], segments=None, *, duration: float | None = None, rules: dict | None = None, speakers=None,
                  force_locked: bool = False, topic_check=None) -> tuple[dict | None, dict]:
    """A moment shorter than the minimum (default 35 s) is extended to its natural topic boundary, never padded.
    Order: (1) the END first, sentence by sentence, while the topic goes on (short reactions count; a pause >= 1.5 s, a topic change or the 58 s cap stops it);
    (2) if still short, the START goes back to earlier sentences only while they are the SAME topic, by the SAME speaker, with no long pause;
    (3) still < min -> (None, report) = the candidate is dropped (reason in report["reason"]); the caller records it as skipped, nothing is filled in.
    Cut points are always word edges (`_snap_start_end`), so no word is ever cut.  A clip that holds singing is left to singing.py; a range locked by the
    user (`range_locked`) is untouched unless force_locked (the --extend-to-min flag).  `segments` (transcript-segments.json) is accepted for the interface
    and unused: the word list already carries the timing.  Returns (candidate copy | None, report)."""
    cs, ce = float(cand["source_start"]), float(cand["source_end"])
    r = rules or duration_rules(None, cand)
    mn, tmin, mx = r["min"], r["target_min"], r["max"]
    rep: dict = {"status": "unchanged", "min_s": mn, "old": [round(cs, 2), round(ce, 2)], "new": [round(cs, 2), round(ce, 2)], "old_dur": round(ce - cs, 2),
                 "new_dur": round(ce - cs, 2), "extended_end_s": 0.0, "extended_start_s": 0.0, "end_stop": None, "start_stop": None, "reason": ""}
    if ce - cs >= mn + OUT_MARGIN_S - 1e-6:
        return cand, rep
    if cand.get("singing"):
        rep.update(status="skipped_singing", reason="momen bernyanyi: durasinya diatur singing.py (40 dtk - 2 menit)")
        return cand, rep
    if cand.get("range_locked") and not force_locked:
        rep.update(status="locked", reason=f"rentang dikunci user ({ce - cs:.1f} dtk): tidak diubah tanpa --extend-to-min")
        return cand, rep
    if not words:
        rep.update(status="dropped", reason="tanpa transkrip kata: tidak bisa memperpanjang")
        return None, rep
    dur_src = float(duration) if duration else float(words[-1]["e"]) + 0.5
    nw = len(words)
    a = next((k for k, w in enumerate(words) if float(w["s"]) >= cs - 0.05), None)
    b = max((k for k, w in enumerate(words) if float(w["s"]) < ce - 0.02), default=None)
    if a is None or b is None or a > b:
        rep.update(status="dropped", reason="tidak ada kata di rentang kandidat")
        return None, rep
    lo = next((k for k, w in enumerate(words) if float(w["e"]) >= cs - 45.0), 0)
    hi = max((k for k, w in enumerate(words) if float(w["s"]) <= ce + 60.0), default=nw - 1)
    units = sentence_units(words, lo, hi)
    ua = next(k for k, u in enumerate(units) if u["i0"] <= a <= u["i1"])
    ub = next(k for k, u in enumerate(units) if u["i0"] <= b <= u["i1"])
    ref = set(_content_tokens(words[a:b + 1]))
    ref_text = " ".join(w["t"] for w in words[a:b + 1])[-600:]

    def span(a_, b_):
        return _snap_start_end(words, a_, b_, dur_src)

    nb, nu = b, ub
    if units[ub]["i1"] > b:                                   # the range stops inside a sentence: finish it first
        nb = units[ub]["i1"]
    while True:                                               # (1) the end
        s_, e_ = span(a, nb)
        reached = e_ - s_ >= tmin - 1e-6                      # past the target start only the topic's own closing lines (strong match, <= target max) still join
        if nu + 1 >= len(units):
            rep["end_stop"] = "source_end" if units[nu]["i1"] >= nw - 1 else "window_end"
            break
        nx, gap = units[nu + 1], units[nu + 1]["s"] - units[nu]["e"]
        if gap >= END_BRIDGE_MAX_S:
            rep["end_stop"] = "long_pause"
            break
        e_next = span(a, nx["i1"])[1]
        if e_next - s_ > (r["target_max"] if reached else mx) + 1e-6 or e_next > dur_src + 1e-6:
            rep["end_stop"] = "target_max" if reached else "max_len"
            break
        if not _unit_continues(ref, words, units, nu + 1, forward=True, gap=gap, topic_check=topic_check, ref_text=ref_text, strong=reached):
            rep["end_stop"] = ("target_reached" if reached else "long_pause") if (reached or gap >= LONG_PAUSE_S) else "topic_shift"
            break
        nu += 1
        nb = nx["i1"]
        ref |= set(_content_tokens(words[nx["i0"]:nx["i1"] + 1]))
        ref_text = (ref_text + " " + " ".join(w["t"] for w in words[nx["i0"]:nx["i1"] + 1]))[-600:]
    na, ju = a, ua
    s_, e_ = span(na, nb)
    first_spk = _speaker_of(speakers, units[ua]["s"], units[ua]["e"])
    while e_ - s_ < mn + OUT_MARGIN_S - 1e-6:                  # (2) the start: only the same topic by the same speaker
        if ju == 0:
            rep["start_stop"] = "window_start"
            break
        pv, gap = units[ju - 1], units[ju]["s"] - units[ju - 1]["e"]
        if gap >= LONG_PAUSE_S:
            rep["start_stop"] = "long_pause"
            break
        if first_spk is not None:
            spk = _speaker_of(speakers, pv["s"], pv["e"])
            if spk is not None and spk != first_spk:
                rep["start_stop"] = "speaker_change"
                break
        if e_ - span(pv["i0"], nb)[0] > mx + 1e-6:
            rep["start_stop"] = "max_len"
            break
        if not _unit_continues(ref, words, units, ju - 1, forward=False, gap=gap, topic_check=topic_check, ref_text=ref_text):
            rep["start_stop"] = "topic_shift"
            break
        ju -= 1
        na = pv["i0"]
        ref |= set(_content_tokens(words[pv["i0"]:pv["i1"] + 1]))
        s_, e_ = span(na, nb)
    rep["new"], rep["new_dur"] = [round(s_, 2), round(e_, 2)], round(e_ - s_, 2)
    rep["extended_end_s"], rep["extended_start_s"] = round(max(0.0, e_ - ce), 2), round(max(0.0, cs - s_), 2)
    if nb > b:
        rep["added_end_text"] = " ".join(w["t"] for w in words[b + 1:nb + 1])[:400]
    if na < a:
        rep["added_start_text"] = " ".join(w["t"] for w in words[na:a])[:400]
    if e_ - s_ < mn - 1e-6:
        why = [f"akhir berhenti: {rep['end_stop']}" if rep["end_stop"] else "", f"awal berhenti: {rep['start_stop']}" if rep["start_stop"] else ""]
        rep.update(status="dropped", reason=f"topik < {mn:.0f} dtk (paling panjang {e_ - s_:.1f} dtk sampai batas topik; " + ", ".join(x for x in why if x) + ")")
        return None, rep
    c2 = copy.deepcopy(cand)
    c2["source_start"], c2["source_end"] = round(s_, 2), round(e_, 2)
    ai = c2.setdefault("ai", {})
    ai["start_word_idx"], ai["end_word_idx"] = na, nb
    ai["extend_to_min"] = {k: v for k, v in rep.items() if k != "status"}
    if "score" in c2:
        delta = duration_adjust(e_ - s_, r) - duration_adjust(ce - cs, r)
        c2["score"] = round(float(c2["score"]) + delta, 1)
        if "viral_score" in c2:
            c2["viral_score"] = c2["score"]
    rep.update(status="extended", reason=f"diperpanjang {ce - cs:.1f} -> {e_ - s_:.1f} dtk (akhir +{rep['extended_end_s']:.1f} dtk, awal +{rep['extended_start_s']:.1f} dtk)")
    return c2, rep


def extend_candidates(cands: list[dict], words: list[dict], sid: str = "", template=None, *, duration: float | None = None, force_locked: bool = False,
                      topic_check=None, log=None) -> tuple[list[dict], list[dict]]:
    """extend_to_min over a candidate list (same order).  Returns (kept: extended or untouched candidates, dropped: [{"id","title","reason","report"}]).  No model call."""
    spk = _speakers_for(sid)
    kept, dropped = [], []
    for c in cands:
        c2, rep = extend_to_min(c, words, duration=duration, rules=duration_rules(template, c), speakers=spk, force_locked=force_locked, topic_check=topic_check)
        if rep["status"] != "unchanged" and log:
            log(f"min durasi {c.get('id')}: {rep['status']} - {rep['reason']}")
        if c2 is not None:                                     # tegas lucu 3: the end must be complete (sentence + thought), up to the duration cap
            c2, erep = extend_to_complete_ending(c2, words, duration=duration, rules=duration_rules(template, c2), speakers=spk, topic_check=topic_check, force_locked=force_locked)
            if erep["status"] not in ("complete", "locked", "skipped_singing") and log:
                log(f"akhir tuntas {c.get('id')}: {erep['status']} - {erep['reason']}")
        if c2 is None:
            dropped.append({"id": c.get("id"), "title": c.get("title"), "reason": rep["reason"], "report": rep})
            kept.append(dict(c, _min_dur_reason=rep["reason"]))   # stays listed (the Review shows why it cannot be rendered), select_moments skips it
        else:
            kept.append(c2)
    return kept, dropped


THOUGHT_GAP_S = 1.0         # a pause this long after a finished sentence is the end of the thought (the laugh / beat after the punchline is kept by the tail, not by extending)
MAX_COMPLETE_EXT_S = 45.0   # extend_to_complete_ending never adds more than this to the end


def extend_to_complete_ending(cand: dict, words: list[dict], *, duration: float | None = None, rules: dict | None = None, speakers=None,
                              topic_check=None, force_locked: bool = False) -> tuple[dict, dict]:
    """Tegas lucu 3: the END of a talking clip must be complete.  The last spoken sentence has to finish (end punctuation or a real pause after it, not a dangling 'yang / dan /
    karena', not cut inside a word, hook_engine.last_sentence_complete) and the thought has to be over (the next line, within a pause < THOUGHT_GAP_S, is not a continuation
    of the same topic: short reactions and lines that share the topic's words DO continue it).  Otherwise the end moves on sentence by sentence (word edges only, no filler)
    up to the duration cap (default 120 s) and MAX_COMPLETE_EXT_S.  When the cap stops it before the thought is complete the candidate gets `ending_incomplete: true`
    (a hard warning in the review sheet, never padding).  Returns (candidate copy, report); report["status"]: complete | extended | incomplete | skipped_singing | locked | no_words."""
    cs, ce = float(cand["source_start"]), float(cand["source_end"])
    r = rules or duration_rules(None, cand)
    mx = float(r["max"])
    rep: dict = {"status": "complete", "old": [round(cs, 2), round(ce, 2)], "new": [round(cs, 2), round(ce, 2)], "extended_end_s": 0.0, "steps": 0, "stop": None,
                 "last_sentence": "", "reason": ""}
    if cand.get("singing"):
        rep.update(status="skipped_singing", reason="momen bernyanyi: akhirnya diatur singing.py")
        return cand, rep
    if cand.get("range_locked") and not force_locked:
        rep.update(status="locked", reason="rentang dikunci user: akhir tidak diubah")
        return cand, rep
    if not words:
        rep.update(status="no_words", reason="tanpa transkrip kata: kelengkapan akhir tidak bisa dinilai")
        return cand, rep
    import hook_engine as _H
    dur_src = float(duration) if duration else float(words[-1]["e"]) + 0.5
    nw = len(words)
    a = next((k for k, w in enumerate(words) if float(w["s"]) >= cs - 0.05), None)
    b = max((k for k, w in enumerate(words) if float(w["s"]) < ce - 0.02), default=None)
    if a is None or b is None or a > b:
        rep.update(status="no_words", reason="tidak ada kata di rentang kandidat")
        return cand, rep
    lo = next((k for k, w in enumerate(words) if float(w["e"]) >= cs - 5.0), 0)
    hi = max((k for k, w in enumerate(words) if float(w["s"]) <= ce + MAX_COMPLETE_EXT_S + 10.0), default=nw - 1)
    units = sentence_units(words, lo, hi)
    ub = next(k for k, u in enumerate(units) if u["i0"] <= b <= u["i1"])
    ref = set(_content_tokens(words[a:b + 1]))
    ref_text = " ".join(w["t"] for w in words[a:b + 1])[-600:]
    nb, nu = b, ub
    if units[ub]["i1"] > b and float(words[b]["e"]) < float(words[units[ub]["i1"]]["s"]):      # the range stops inside a sentence unit: finish it first (inside the cap)
        e_unit = _snap_start_end(words, a, units[ub]["i1"], dur_src)[1]
        if e_unit - cs <= mx + 1e-6 and e_unit <= dur_src + 1e-6 and e_unit - ce <= MAX_COMPLETE_EXT_S:
            nb = units[ub]["i1"]
            rep["steps"] += 1
    while True:
        sc = _H.last_sentence_complete(words, float(words[nb]["e"]) + 0.02)
        rep["last_sentence"] = " ".join(w["t"] for w in words[units[nu]["i0"]:nb + 1])[-160:]
        nxt = units[nu + 1] if nu + 1 < len(units) else None
        gap = (nxt["s"] - words[nb]["e"]) if nxt is not None else None
        if sc["ok"] and (nxt is None or gap >= THOUGHT_GAP_S or not _unit_continues(ref, words, units, nu + 1, forward=True, gap=gap, topic_check=topic_check, ref_text=ref_text)):
            rep["stop"] = "sentence_and_thought_complete"
            break
        if nxt is None:
            rep.update(status="incomplete", stop="source_end", reason="akhir klip menggantung dan transkrip habis")
            break
        e_next = _snap_start_end(words, a, nxt["i1"], dur_src)[1]
        if e_next - cs > mx + 1e-6 or e_next > dur_src + 1e-6 or e_next - ce > MAX_COMPLETE_EXT_S:
            rep.update(status="incomplete", stop="max_len", reason=f"akhir belum tuntas sampai batas {mx:.0f} dtk")
            break
        if gap >= END_BRIDGE_MAX_S:
            rep.update(status="incomplete", stop="long_pause", reason=f"kalimat belum selesai tapi jeda {gap:.1f} dtk")
            break
        nu += 1
        nb = nxt["i1"]
        rep["steps"] += 1
        ref |= set(_content_tokens(words[nxt["i0"]:nxt["i1"] + 1]))
        ref_text = (ref_text + " " + " ".join(w["t"] for w in words[nxt["i0"]:nxt["i1"] + 1]))[-600:]
    c2 = copy.deepcopy(cand)
    new_e = _snap_start_end(words, a, nb, dur_src)[1] if nb > b else ce
    if new_e > ce + 1e-6:
        c2["source_end"] = round(new_e, 2)
        ai = c2.setdefault("ai", {})
        ai["end_word_idx"] = nb
        rep["added_end_text"] = " ".join(w["t"] for w in words[b + 1:nb + 1])[:400]
        if rep["status"] == "complete":
            rep["status"] = "extended"
            rep["reason"] = f"akhir diperpanjang {new_e - ce:.1f} dtk sampai kalimat dan idenya selesai"
    rep["new"] = [round(cs, 2), round(float(c2["source_end"]), 2)]
    rep["extended_end_s"] = round(float(c2["source_end"]) - ce, 2)
    if rep["status"] == "incomplete":
        c2["ending_incomplete"] = True
    c2.setdefault("ai", {})["extend_to_complete_ending"] = {k: v for k, v in rep.items() if k != "status"} | {"status": rep["status"]}
    return c2, rep


# --------------------------------------------------------------------------- speaker-turn signal (Edit Video / multi-speaker)
TURN_BONUS_CLEAR = 6.0          # 2-3 people with a clear back-and-forth
TURN_BONUS_SOME = 3.0
TURN_PENALTY_CROWD = 12.0       # 5+ people talking at once, unless the director judges the chaos itself to be the joke


def turn_signal(source_id: str, start: float, end: float) -> dict | None:
    """Who talks when inside [start, end] (source seconds), from the cached per-source speaker analysis (speakers.py). NO model call;
    None when the source has no analysis yet (the director then behaves exactly as before).
    {"turns":[{"s","e","who"}] (clip-relative, same-person turns merged), "voices": n, "alternations": n, "overlap_frac": 0..1, "max_simul": n, "bonus": float, "reason": str}"""
    try:
        import speakers as _SP
        d = _SP.load_diarization(source_id) if source_id else None
    except Exception:  # noqa: BLE001
        return None
    if not d or not d.get("segments"):
        return None
    segs = [(max(sg["s"], start), min(sg["e"], end), sg["speaker"], bool(sg.get("overlap"))) for sg in d["segments"] if sg["e"] > start and sg["s"] < end]
    segs = [x for x in segs if x[1] - x[0] > 0.3]
    if not segs:
        return {"turns": [], "voices": 0, "alternations": 0, "overlap_frac": 0.0, "max_simul": 0, "bonus": 0.0, "reason": "no speech"}
    turns: list[dict] = []
    for a, b, spk, _ov in sorted(segs):
        who = "p" + spk.split("_")[1]
        if turns and turns[-1]["who"] == who and a - turns[-1]["e"] < 1.0:
            turns[-1]["e"] = round(b - start, 2)
        else:
            turns.append({"s": round(a - start, 2), "e": round(b - start, 2), "who": who})
    secs: dict[str, float] = {}
    for a, b, spk, _ov in segs:
        secs[spk] = secs.get(spk, 0.0) + (b - a)
    voices = sum(1 for v in secs.values() if v >= 1.0)
    alt = sum(1 for x, y in zip(turns, turns[1:]) if x["who"] != y["who"] and (x["e"] - x["s"]) >= 0.8 and (y["e"] - y["s"]) >= 0.8)
    total = sum(b - a for a, b, _, _ in segs) or 1.0
    ov = sum(b - a for a, b, _, o in segs if o) / total
    # most distinct voices inside any 3 s window = how crowded the talking is
    max_simul = 0
    for a, _b, _s, _o in segs:
        w = {spk for x, y, spk, _ in segs if y > a and x < a + 3.0}
        max_simul = max(max_simul, len(w))
    bonus, why = 0.0, ""
    if 2 <= voices <= 3 and alt >= 3:
        bonus, why = TURN_BONUS_CLEAR, f"interaksi jelas: {voices} orang, {alt} pergantian giliran"
    elif 2 <= voices <= 3 and alt >= 1:
        bonus, why = TURN_BONUS_SOME, f"ada interaksi: {voices} orang, {alt} pergantian giliran"
    elif voices >= 5 and (max_simul >= 5 or ov > 0.25):
        bonus, why = -TURN_PENALTY_CROWD, f"{max(voices, max_simul)} orang ngomong barengan (kacau)"
    return {"turns": turns, "voices": voices, "alternations": alt, "overlap_frac": round(ov, 3), "max_simul": max_simul, "bonus": bonus, "reason": why}


def turns_prompt(sig: dict | None, limit: int = 28) -> str:
    """One compact line for the prompts: who talks when (relative to the clip start)."""
    if not sig or not sig.get("turns"):
        return ""
    t = sig["turns"][:limit]
    return ("Speaker turns (who talks when, seconds from clip start; a hook or ending must NOT cut a turn in the middle): "
            + " | ".join(f"{x['who']} {x['s']:.1f}-{x['e']:.1f}" for x in t))


def apply_turn_signal(c: dict, sig: dict | None, chaos_funny: bool = False) -> None:
    """Score bonus/penalty from the turns. A crowd penalty is waived (and the reason written in the plan notes) when the director says the chaos IS the joke."""
    if not sig:
        return
    bonus = float(sig.get("bonus") or 0.0)
    note = sig.get("reason") or ""
    if bonus < 0 and chaos_funny:
        bonus = 0.0
        note = note + " - tapi director menilai kekacauannya sendiri yang lucu (tanpa penalti)"
    c.setdefault("ai", {})["turn_signal"] = {k: sig[k] for k in ("voices", "alternations", "overlap_frac", "max_simul", "bonus", "reason")} | {"applied_bonus": bonus, "chaos_funny": bool(chaos_funny)}
    if bonus:
        c["score"] = round(max(0.0, c["score"] + bonus), 1)
        c["viral_score"] = c["score"]
    if note:
        c["note"] = (str(c.get("note", "")) + " | giliran: " + note).strip(" |")


def _turns_inside(source_id: str, a: float, b: float) -> list[dict]:
    sig = turn_signal(source_id, a, b)
    return [{"s": t["s"] + a, "e": t["e"] + a, "who": t["who"]} for t in (sig or {}).get("turns", [])]


RANK_SYSTEM = """You are the chief editor choosing which short clips to publish from a long podcast. You get shortlisted candidates (full transcript text each).
Judge each ONLY on its transcript: does it hook in 3 s without context, is there one clear setup->payoff, does it end on the punchline, is it actually funny/interesting?
Be strict and comparative: spread rank_score over 1-10 (at most 2 candidates >= 8, most <= 6). Put clips that need prior context or lack a payoff at <= 4.
Some candidates carry a "turns:" line (who talks when). Clear exchanges between 1-3 people are good. 5-6 people talking over each other is normally bad: only set "chaos_funny": true when the crowd chaos ITSELF is the funny part (say why in "reason").
Return JSON: {"ranking":[{"id":"...","rank_score":1-10,"reason":"<= 25 words","drop":bool,"chaos_funny":bool}]}"""


def rank_candidates(cands: list[dict], words: list[dict], *, source_id: str = "", template=None) -> list[dict]:
    short = sorted(cands, key=lambda c: -c["score"])[:20]
    blocks = []
    for c in short:
        a, b = c["ai"]["start_word_idx"], c["ai"]["end_word_idx"]
        txt = " ".join(w["t"] for w in words[a:b + 1])
        sig = turn_signal(source_id or c["ai"].get("source_id", ""), c["source_start"], c["source_end"])
        c["_turn_sig"] = sig
        tl = turns_prompt(sig, 16).replace("Speaker turns (who talks when, seconds from clip start; a hook or ending must NOT cut a turn in the middle): ", "turns: ")
        blocks.append(f"### id={c['id']} ({c['source_end']-c['source_start']:.0f}s) title={c['title']}\n{txt}" + (f"\n{tl}" if tl else ""))
    res, _ = llm_json("rank", RANK_SYSTEM + _tpl_frag(template, "scan"), "\n\n".join(blocks), source_id=source_id, max_tokens=4000)
    byid = {c["id"]: c for c in short}
    seen = set()
    for r in res.get("ranking", []) if isinstance(res.get("ranking"), list) else []:
        c = byid.get(str(r.get("id")))
        if not c:
            _vlog("rank_unknown_id", str(r.get("id"))); continue
        try:
            rs = max(1.0, min(10.0, float(r.get("rank_score"))))
        except (TypeError, ValueError):
            continue
        seen.add(c["id"])
        c["ai"]["rank_score"] = rs
        c["ai"]["rank_reason"] = str(r.get("reason", ""))[:200]
        c["ai"]["rank_drop"] = bool(r.get("drop"))
        c["score"] = round(0.45 * c["ai"]["base_score"] + 0.55 * rs * 10 - (15 if r.get("drop") else 0), 1)
        c["viral_score"] = c["score"]
        apply_turn_signal(c, c.get("_turn_sig"), bool(r.get("chaos_funny")))
    for c in short:                                       # candidates the ranker did not mention still get the turn signal
        if c["id"] not in seen:
            apply_turn_signal(c, c.get("_turn_sig"), False)
        c.pop("_turn_sig", None)
    return [c for c in short if c["id"] in seen or True]


# --------------------------------------------------------------------------- 4. watch + listen
def make_proxy(source_mp4: str | Path, start: float, end: float, out: Path, *, pad: float = 0.0,
               width: int = 640, vertical: bool = False, max_mb: float = 8.0) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    s = max(0.0, start - pad)
    dur = end + pad - s
    vf = "scale=540:960:force_original_aspect_ratio=decrease" if vertical else f"scale={width}:-2"
    for crf, ab in ((30, "64k"), (34, "48k"), (38, "40k")):
        cmd = [FFMPEG, "-y", "-loglevel", "error", "-ss", f"{s:.3f}", "-i", str(source_mp4), "-t", f"{dur:.3f}",
               "-vf", vf, "-r", "25", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
               "-maxrate", "700k", "-bufsize", "1400k", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-b:a", ab, "-ac", "1", "-movflags", "+faststart", str(out)]
        subprocess.run(cmd, check=True, timeout=300)
        if out.stat().st_size <= max_mb * 1e6:
            return out
    raise RuntimeError("proxy exceeds size budget")


WATCH_SYSTEM = """Kamu editor video pendek (Shorts/TikTok) senior. Tonton video ini LENGKAP, lihat gambar DAN dengar suaranya (tawa, intonasi, jeda).
Jawab JSON, bahasa Indonesia, kutipan ucapan harus benar-benar terdengar di video. Jadilah KRITIS: skor AI biasanya terlalu murah hati, jadi nilai 4-5 hanya jika benar-benar kuat.
Video berisi padding tambahan sebelum dan sesudah klip yang dimaksud; waktu semua dalam detik dari awal file video ini."""


def watch_verify(candidate: dict, source_mp4: str | Path, words: list[dict], *, source_id: str = "",
                 hook: str | None = None, pad: float = 3.0, progress=_noop) -> dict:
    """AI watches + listens to the candidate (with +-pad s) and verifies funniness, punchline, hook, boundaries."""
    sid = source_id or candidate.get("ai", {}).get("source_id", "")
    s, e = float(candidate["source_start"]), float(candidate["source_end"])
    tmp = OUT / "proxy" / f"{sid}_{candidate['id']}.mp4"
    progress(5, "bikin proxy")
    ps = max(0.0, s - pad)
    make_proxy(source_mp4, s, e, tmp, pad=pad)
    off_s, off_e = s - ps, e - ps
    hook_txt = hook or candidate.get("hook", "")
    user = (f"Klip yang dimaksud berjalan dari detik {off_s:.1f} sampai {off_e:.1f} dalam video ini (sisanya padding {pad:.0f} detik "
            f"di kedua sisi, sebagai konteks untuk menilai batas awal/akhir). Teks hook yang direncanakan: \"{hook_txt}\".\n"
            "Isi JSON dengan kunci: lucu_atau_menarik (1-5, ketat), alasan (1-2 kalimat), "
            "punchline_detik (detik di file ini saat punchline/tawa utama; null jika tidak ada), punchline_ucapan (kutipan persis), "
            "hook_cocok_3_detik_pertama (bool; apakah 3 detik pertama klip benar-benar memuat/mendukung hook itu), hook_catatan, "
            "awal_pas (bool), awal_saran_detik (detik di file ini tempat klip sebaiknya mulai), "
            "akhir_pas (bool), akhir_saran_detik (detik di file ini tempat klip sebaiknya berhenti, tepat setelah punchline+tawa), "
            "butuh_konteks_sebelumnya (bool), reaksi_tawa_terlihat (bool, siapa/detik), momen_mati (daftar detik jeda/bagian membosankan), "
            "verdict (1-5 ketat: apakah layak diunggah sebagai Short).")
    progress(25, "AI menonton klip")
    res, meta = llm_json("watch", WATCH_SYSTEM, user, source_id=sid, max_tokens=3500, video=tmp, fps=2.0, temperature=0.15)
    progress(100, "selesai")
    res["_offset"] = ps
    res["_meta"] = meta
    return res


def apply_watch(candidate: dict, verdict: dict, words: list[dict], duration: float, max_shift: float = 3.0) -> dict:
    """Return a new candidate with word-snapped boundary tweaks (+-3 s) and a re-blended score."""
    c = json.loads(json.dumps(candidate))
    ps = float(verdict.get("_offset", 0))
    s0, e0 = c["source_start"], c["source_end"]
    changes = {}

    def num(k):
        try:
            return float(verdict.get(k))
        except (TypeError, ValueError):
            return None
    ns, ne = num("awal_saran_detik"), num("akhir_saran_detik")
    new_s, new_e = s0, e0
    if ns is not None and not verdict.get("awal_pas", True):
        ns += ps
        if abs(ns - s0) <= max_shift:
            # snap to the nearest word start (sentence start preferred)
            w = min(words, key=lambda w: abs(w["s"] - ns))
            new_s = round(max(0.0, w["s"] - LEAD_S), 2)
    if ne is not None and not verdict.get("akhir_pas", True):
        ne += ps
        if abs(ne - e0) <= max_shift:
            w = min(words, key=lambda w: abs(w["e"] - ne))
            new_e = round(min(duration, w["e"] + TAIL_S), 2)
    if new_e - new_s < 12 or new_e - new_s > MAX_DUR:
        new_s, new_e = s0, e0
    if (new_s, new_e) != (s0, e0):
        changes = {"from": [s0, e0], "to": [new_s, new_e]}
        c["source_start"], c["source_end"] = new_s, new_e
        c["ai"]["orig_id"] = c["id"]
        c["id"] = f"ai-{int(new_s * 10)}-{int(new_e * 10)}"
    pw = num("punchline_detik")
    if pw is not None and s0 - 1 <= pw + ps <= e0 + 1 and verdict.get("punchline_ucapan"):
        c["ai"]["punchline_s"] = round(pw + ps, 2)
    v5 = num("verdict") or 3
    f5 = num("lucu_atau_menarik") or 3
    vid = (0.6 * v5 + 0.4 * f5)
    pen = (0 if verdict.get("hook_cocok_3_detik_pertama", True) else 6) + (8 if verdict.get("butuh_konteks_sebelumnya") else 0)
    base = c["ai"].get("base_score", c["score"])
    rank = c["ai"].get("rank_score", base / 10)
    # video verdict gets the biggest say: it is the only signal that actually heard the audio
    c["score"] = round(max(0.0, 0.25 * base + 0.25 * rank * 10 + 0.5 * (vid - 1) / 4 * 100 - pen), 1)
    c["viral_score"] = c["score"]
    c["scores"]["visual"] = float(max(1, min(5, round(vid))))
    c["status"] = "ai"
    c["ai"]["watch"] = {k: v for k, v in verdict.items() if not k.startswith("_")}
    c["ai"]["watch"]["boundary_change"] = changes or None
    c["review"] = (c.get("review", "") + " | Tonton: " + str(verdict.get("alasan", ""))[:240]).strip(" |")
    return c


def watch_verify_many(cands: list[dict], source_mp4: str | Path, words: list[dict], duration: float, *,
                      source_id: str = "", k: int = 5, threads: int = 3, progress=_noop) -> list[dict]:
    """Verify the top-k by AI video review in parallel, re-rank and adjust boundaries; the rest follow unchanged."""
    top = sorted(cands, key=lambda c: -c["score"])[:k]
    rest = [c for c in cands if c not in top]
    out, done = [], [0]

    def one(c):
        try:
            v = watch_verify(c, source_mp4, words, source_id=source_id)
            return apply_watch(c, v, words, duration)
        except Exception as e:
            _vlog("watch_failed", f"{c['id']}: {e}")
            c = json.loads(json.dumps(c)); c["ai"]["watch_error"] = str(e)[:200]
            return c
    with cf.ThreadPoolExecutor(max_workers=threads) as ex:
        futs = [ex.submit(one, c) for c in top]
        for f in futs:
            out.append(f.result()); done[0] += 1
            progress(85 + 14 * done[0] / len(futs), f"verifikasi video {done[0]}/{len(futs)}")
    return sorted(out + rest, key=lambda c: -c["score"])


# --------------------------------------------------------------------------- 2. hooks
HOOK_SYSTEM = """You write on-screen hook titles for Indonesian podcast Shorts. You get the clip transcript as numbered lines [L<n> start-end s].
Return K hook options, each MAX 6 words (they will be shown in UPPERCASE), in the transcript's language. Diverse types: "question", "shock_claim", "cold_open_quote", "name_conflict".
Hard rules: build every hook from words/names/facts actually in the transcript; NEVER exaggerate or change the meaning (no invented claims, numbers, accusations, names); the hook must be true for what the clip shows within its first 3 seconds or the payoff.
Each hook must be a complete, grammatical phrase (never cut off mid-sentence like "...makan di"). For each hook cite the line numbers it relies on and one verbatim quote from those lines. Mark exactly one as best:true (the one that makes a stranger stop scrolling AND is fully honest).
Also give cold_open: the single strongest punchline sub-range (<= 1.5 s, a few words) to flash at the very start, as word indices, or null if none works.
For EACH hook also give "headline": a longer on-screen CONTEXT line (4-9 words, same language) shown over a muted 3-second teaser at the very start. It tells a stranger who/what and what
happens, like "Momen Kiki CJR bikin satu studio panik" or "Dapet nilai 48 tapi tetap sombong". It may describe the situation, but every NAME, NUMBER and key noun in it must come from the
transcript: no invented facts, no accusations, no lies to bait a click. Add "emph": the 1-2 words of the headline that carry the punch (they get a highlight colour).
Return JSON: {"hooks":[{"text":"...","headline":"...","emph":["WORD"],"type":"...","lines":[n],"quote":"verbatim","best":bool}],"cold_open":{"start_word_idx":int,"end_word_idx":int,"quote":"verbatim"}|null}"""

ALLOWED_FILLER = {"kenapa", "apa", "siapa", "kok", "bisa", "ini", "itu", "yang", "dia", "gue", "gua", "aku", "kamu", "lu", "kita",
                  "kalau", "jadi", "masa", "ternyata", "tapi", "dan", "di", "ke", "dari", "sama", "tidak", "nggak", "ga", "bukan",
                  "lupa", "sampai", "bisa", "mau", "ada", "pernah", "udah", "sudah", "belum", "lagi", "kah", "nya", "kak"}


def clip_words(words: list[dict], start: float, end: float) -> list[dict]:
    return [w for w in words if w["e"] > start and w["s"] < end]


def hook_traceable(text: str, vocab: set[str]) -> bool:
    toks = ntokens(text)
    if not toks:
        return False
    bad = [t for t in toks if t not in vocab and t not in ALLOWED_FILLER and not t.isdigit()]
    return len(bad) <= (1 if len(toks) >= 4 else 0)


def suggest_hooks(candidate: dict, words: list[dict], k: int = 4, *, source_id: str = "", progress=_noop, template=None) -> dict:
    sid = source_id or candidate.get("ai", {}).get("source_id", "")
    cw = clip_words(words, candidate["source_start"], candidate["source_end"])
    lines = make_lines(cw, max_words=14)
    vocab = {norm(w["t"]) for w in cw}
    progress(10, "minta hook ke AI")
    prompt = (f"K={k}. Clip {candidate['source_start']:.1f}-{candidate['source_end']:.1f}s. "
              f"Planned title: {candidate.get('title','')}\n\n"
              + "\n".join(f"[L{l['n']} {l['s']:.1f}-{l['e']:.1f}s] {l['text']}" for l in lines)
              + f"\n\nFor cold_open use global word indices: this clip's words are w{cw[0]['i']}..w{cw[-1]['i']}; "
              + "see the word list for the punchline: " + " ".join(f"w{w['i']}:{w['t']}" for w in cw[-30:]))
    _tl = turns_prompt(turn_signal(sid, candidate["source_start"], candidate["source_end"]))
    if _tl:
        prompt += "\n\n" + _tl
    res, meta = llm_json("hooks", HOOK_SYSTEM + _tpl_frag(template, "hook"), prompt, source_id=sid, max_tokens=2500, temperature=0.5)
    tpl_ = _tpl(template)
    hook_max = int(tpl_["director"]["hook_max_words"]) if tpl_ else 6
    headline_max = int(tpl_["director"].get("headline_max_words", 9)) if tpl_ else 9
    need_nums = bool(tpl_ and tpl_["hook"]["numbers_must_be_in_transcript"])
    hooks = []
    clip_txt_words = cw
    for h in res.get("hooks", []) if isinstance(res.get("hooks"), list) else []:
        if not isinstance(h, dict):
            continue
        text = " ".join(str(h.get("text", "")).split())
        text_clean = re.sub(r"[^\w\s?!'’-]", "", text, flags=re.UNICODE).strip()
        if not text_clean or len(text_clean.split()) > hook_max:
            _vlog("hook_too_long", text); continue
        idxs = [int(x) for x in h.get("lines", []) if str(x).lstrip("-").isdigit() and 0 <= int(x) < len(lines)]
        if not idxs:
            _vlog("hook_bad_lines", text); continue
        quote = str(h.get("quote", ""))
        if not quote_in(quote, clip_txt_words):
            _vlog("hook_quote_rejected", quote); continue
        if not hook_traceable(text_clean, vocab):
            _vlog("hook_untraceable", text); continue
        if need_nums:       # finance: every number of the hook must be spoken in the clip (digits or number words), never invented
            import templates as _T
            ok_n, missing_n = _T.numbers_traceable(text_clean, [w["t"] for w in cw])
            if not ok_n:
                _vlog("hook_number_not_in_transcript", f"{text}: {missing_n}"); continue
        head = None
        try:                                    # the opening-teaser headline: kept only when it is honest (names / numbers / most content words are in the transcript)
            import teaser as _TZ
            hl = re.sub(r"[^\w\s?!'’-]", "", " ".join(str(h.get("headline", "")).split()), flags=re.UNICODE).strip()
            if hl and _TZ.headline_ok(hl, vocab, headline_max):
                head = {"headline": hl.upper(), "emph": _TZ.pick_emph(hl, h.get("emph") if isinstance(h.get("emph"), list) else None)}
            elif hl:
                _vlog("headline_rejected", hl)
        except Exception:  # noqa: BLE001 - the headline is a bonus; the short hook still works without it
            head = None
        hooks.append({"text": text_clean.upper(), "type": str(h.get("type", "")), "lines": idxs, "quote": quote,
                      "line_times": [[lines[i]["s"], lines[i]["e"]] for i in idxs], "best": bool(h.get("best")),
                      "span": [min(lines[i]["s"] for i in idxs), max(lines[i]["e"] for i in idxs)], **(head or {}),
                      **({"title_en": " ".join(str(h.get("title_en", "")).split())[:90], "title_id": " ".join(str(h.get("title_id", "")).split())[:90]}
                         if tpl_ and tpl_["hook"]["titles"] else {})})
    seen, uniq = set(), []
    for h in hooks:
        if h["text"] not in seen:
            seen.add(h["text"]); uniq.append(h)
    hooks = uniq[:k]
    if hooks and not any(h["best"] for h in hooks):
        hooks[0]["best"] = True
    if sum(h["best"] for h in hooks) > 1:
        first = True
        for h in hooks:
            if h["best"] and not first:
                h["best"] = False
            first = first and not h["best"]
    co = None
    c = res.get("cold_open")
    if isinstance(c, dict):
        a, b = _word_at(words, c.get("start_word_idx")), _word_at(words, c.get("end_word_idx"))
        if a and b and a["i"] <= b["i"] and candidate["source_start"] - 0.5 <= a["s"] and b["e"] <= candidate["source_end"] + 0.5:
            seg = [w for w in words[a["i"]:b["i"] + 1]]
            while len(seg) > 1 and seg[-1]["e"] - seg[0]["s"] > 1.5:   # keep the tail (the punch)
                seg.pop(0)
            if seg[-1]["e"] - seg[0]["s"] <= 1.6 and (not c.get("quote") or quote_in(str(c["quote"]), clip_txt_words)):
                co = {"from_s": round(seg[0]["s"], 2), "to_s": round(seg[-1]["e"], 2), "text": " ".join(w["t"] for w in seg)}
            else:
                _vlog("cold_open_rejected", str(c)[:100])
        else:
            _vlog("cold_open_rejected", str(c)[:100])
    return {"hooks": hooks, "cold_open": co, "meta": meta}


HOOK_OPTIONS_SYSTEM = """You write on-screen hook options for ONE Shorts clip. You get the clip transcript as numbered lines [L<n> start-end s].
Return EXACTLY K hook options, each with a DIFFERENT angle, in this order of angles (use only the angles asked in ANGLES):
- "penasaran": a question or a riddle that makes a stranger want the answer;
- "konflik": who versus whom, or two opinions clashing;
- "kutipan_kuat": the most punchy spoken line, shortened (a quote from the clip);
- "konteks": for a viewer who does not know the people: who + what is happening. Use the pattern NAME + action (e.g. "ALOY PERNAH NGEPELIN SATU BANDARA"):
  the name must be spoken in the clip, the title is whole and has no hedging word (kayaknya, mungkin).
Hard rules: MAX 6 words each (shown UPPERCASE), the transcript's language, NO emoji; build every hook from words/names/facts actually spoken in the clip; NEVER exaggerate or invent claims, numbers, accusations or names; complete grammatical phrase (never cut off).
For each hook cite the line numbers it relies on and one verbatim quote from those lines. Also give "headline": a longer on-screen CONTEXT line (4-9 words, same language) for the 3-second teaser; every NAME, NUMBER and key noun must come from the transcript; and "emph": the 1-2 headline words that carry the punch.
Never repeat or paraphrase a hook listed under AVOID.
Return JSON: {"hooks":[{"angle":"penasaran|konflik|kutipan_kuat|konteks","text":"...","headline":"...","emph":["WORD"],"lines":[n],"quote":"verbatim"}]}"""


def hook_options(candidate: dict, words: list[dict], k: int = 4, *, avoid: list[str] | None = None, source_id: str = "", template=None, angles: list[str] | None = None) -> dict:
    """K hook options with different angles for one candidate (the review page's 4 options and its 'Opsi hook lain' button).  `avoid`: texts already shown, never repeated.
    Every option is checked like suggest_hooks does (<= max words, quote really spoken, traceable words, no emoji, no banned phrase of the template).
    Returns {"hooks": [{text, angle, headline, emph, quote, span}], "meta": ...}; hooks may be fewer than k when the model gave unusable ones."""
    sid = source_id or candidate.get("ai", {}).get("source_id", "")
    cw = clip_words(words, candidate["source_start"], candidate["source_end"])
    if not cw:
        return {"hooks": [], "meta": {}}
    lines = make_lines(cw, max_words=14)
    vocab = {norm(w["t"]) for w in cw}
    angs = [a for a in (angles or ["penasaran", "konflik", "kutipan_kuat", "konteks"])][:k]
    avoid_l = [" ".join(str(a).split()).upper() for a in (avoid or []) if str(a).strip()]
    prompt = (f"K={k}. ANGLES={angs}. Clip {candidate['source_start']:.1f}-{candidate['source_end']:.1f}s.\n\n"
              + "\n".join(f"[L{l['n']} {l['s']:.1f}-{l['e']:.1f}s] {l['text']}" for l in lines)
              + ("\n\nAVOID (already shown, do not repeat):\n" + "\n".join("- " + a for a in avoid_l) if avoid_l else ""))
    tid = (template.get("id") if isinstance(template, dict) else template) or "podcast"
    res, meta = llm_json("hook_options", HOOK_OPTIONS_SYSTEM + _tpl_frag(template, "hook"), prompt, source_id=sid, max_tokens=2500, temperature=0.8 if avoid_l else 0.6)
    tpl_ = _tpl(template)
    hook_max = int(tpl_["director"]["hook_max_words"]) if tpl_ else 6
    headline_max = int(tpl_["director"].get("headline_max_words", 9)) if tpl_ else 9
    need_nums = bool(tpl_ and tpl_["hook"]["numbers_must_be_in_transcript"])
    try:
        import smart_desc as _SD
        banned = [b.lower() for b in _SD.rules(tid)["banned"]]
        emoji_rx = _SD.EMOJI_RX
    except Exception:  # noqa: BLE001
        banned, emoji_rx = [], None
    out, seen = [], set(avoid_l)
    for h in res.get("hooks", []) if isinstance(res.get("hooks"), list) else []:
        if not isinstance(h, dict):
            continue
        raw = " ".join(str(h.get("text", "")).split())
        if emoji_rx is not None and emoji_rx.search(raw):
            _vlog("hook_emoji", raw); continue
        text = re.sub(r"[^\w\s?!'’-]", "", raw, flags=re.UNICODE).strip()
        if not text or len(text.split()) > hook_max:
            _vlog("hook_too_long", raw); continue
        if any(b in text.lower() for b in banned):
            _vlog("hook_banned", raw); continue
        idxs = [int(x) for x in h.get("lines", []) if str(x).lstrip("-").isdigit() and 0 <= int(x) < len(lines)]
        quote = str(h.get("quote", ""))
        if not idxs or not quote_in(quote, cw):
            _vlog("hook_bad_cite", raw); continue
        if not hook_traceable(text, vocab):
            _vlog("hook_untraceable", raw); continue
        if need_nums:
            import templates as _T
            if not _T.numbers_traceable(text, [w["t"] for w in cw])[0]:
                continue
        up = text.upper()
        if up in seen:
            continue
        head = {}
        try:
            import teaser as _TZ
            hl = re.sub(r"[^\w\s?!'’-]", "", " ".join(str(h.get("headline", "")).split()), flags=re.UNICODE).strip()
            if hl and not any(b in hl.lower() for b in banned) and (emoji_rx is None or not emoji_rx.search(hl)) and _TZ.headline_ok(hl, vocab, headline_max):
                head = {"headline": hl.upper(), "emph": _TZ.pick_emph(hl, h.get("emph") if isinstance(h.get("emph"), list) else None)}
        except Exception:  # noqa: BLE001
            head = {}
        seen.add(up)
        ang = str(h.get("angle", "")).strip().lower()
        out.append({"text": up, "angle": ang if ang in angs or ang in ("penasaran", "konflik", "kutipan_kuat", "konteks") else None, "quote": quote,
                    "span": [round(min(lines[i]["s"] for i in idxs), 2), round(max(lines[i]["e"] for i in idxs), 2)], **head})
    return {"hooks": out[:k], "meta": meta}


# --------------------------------------------------------------------------- 3. plan
PLAN_SYSTEM = """You are the editing brain of a short-form video renderer. For ONE podcast-comedy clip (word-timed transcript below, times in SOURCE seconds) design the edit.
Style (proven on 2-4M view Shorts): the clip starts straight on speech (NO intro, NO flash-forward); finish the TOPIC: end_s is the end of the LAST punchline of the same topic (the topic keeps going while the speakers stay on it, a topic change is the boundary), not the first punchline; subtle punch-in zoom on the key word / punchline; yellow-highlighted keywords in captions; max 10 stickers total, ONLY generated picture stickers with "gen" for CONCRETE visual nouns (food, object, animal, vehicle, place) that are spoken (viral Shorts pop a real picture the instant the noun is said); NO emoji stickers (the owner removed them); if no concrete noun fits, use fewer stickers; a pop/swoosh SFX only on punchline or big word; SFX: label BEATS only (surprise, awkward, mental_hit, tease; the final punchline sound is automatic), fewer but fitting (3-5 per 45 s, none when no beat is clear), after the key word ends, never over it, never on a serious topic (death, suicide, accidents, religion accusations, violence); keep natural pauses only where a laugh/beat is the joke.
Hard rules: every time must lie inside the clip; zoom_points at least 2.5 s apart (strength 0.05-0.15, bigger on the punchline); at most 10 stickers (dur 0.8-1.8 s, side left|right), ALL of them "gen" picture stickers: a gen phrase is 1-6 words copied from the transcript words spoken within +-1.5 s of its t (e.g. "bebek panggang"), t = the start of the noun word; never a person's name, brand, or abstract idea, and emotional beats get no sticker; gen stickers are >= 3 s apart; highlight_keywords are 3-6 words taken verbatim from the transcript; end_s = the end of the last spoken word of the topic's final punchline (the renderer adds the laugh tail, so never cut speech or a laugh early); do not invent words.
Return JSON: {"hook_title":"<=6 words UPPERCASE, true to the transcript","start_s":float,"end_s":float,"cold_open":null (never use a flash-forward),
"highlight_keywords":[...],"zoom_points":[{"t":float,"strength":float}],"stickers":[{"t":float,"emoji":"one emoji","dur":float,"side":"left|right"} OR {"t":float,"gen":"concrete noun phrase from the transcript","dur":float,"side":"left|right"}],
"sfx":[{"t":float,"kind":"pop|swoosh"}],"keep_pauses_at":[float],"notes":"1-2 sentences why"}"""


def _clamp(x, lo, hi):
    return max(lo, min(hi, x))


def _f(x, default=None):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


PLAN_MEME_ADDENDUM = """
OPT-IN MEME (allowed for this clip): you MAY add AT MOST ONE meme laugh, only on the single most obviously funny punchline of this safe-for-work clip
(never on a sad, serious, tragic or sensitive moment; if no punchline is clearly funny, add none). Format: one sfx item
{"t":<punchline word end + 0.1>,"kind":"meme_laugh","variant":"short"} (short 1.2 s default; medium 2.0 s / full 3.3 s only if a long laugh gap follows)
and one sticker item {"t":<same t>,"emoji":"cat_laugh","dur":1.4,"side":"right"}. It plays in the laugh gap AFTER the punchline, never over speech."""


# ---- vibe SFX (sfx_vibes.py / assets/sfx_catalog.json): the model picks roles by the VIBE of the moment ----------
_SERIOUS_RE = re.compile(r"meninggal|mati|wafat|jenazah|kanker|tumor|sakit keras|rumah sakit|kecelakaan|tragedi|bunuh|bunuh diri|korban|duka|almarhum|"
                         r"depresi|cerai|pelecehan|perkosa|sesat|kesesatan|setan|kafir|murtad|penistaan|ritual|kekerasan|pembunuhan|tembak|died|death|dead|cancer|funeral|suicide|accident|tragedy|abuse", re.I)


def vibe_sfx_prompt(allow_meme_sfx: bool = False, policy: dict | None = None) -> str:
    """policy = the template's `sfx` block.  With a policy the Director only labels BEATS (the template's sfx.beat_map picks the sound); None = legacy role list."""
    try:
        import sfx_vibes as _sv
    except Exception:
        return ""
    if policy is not None:
        pol = _sv.resolve_policy(policy)
        sp = _sv.DENSITY_SPACING_S[pol["density"]]
        beats = [b for b in pol["beat_map"] if b != "final_punchline"]
        return ("\nSOUND EFFECTS BY BEAT TYPE. You do NOT choose sounds, you label beats; the renderer maps each beat to a sound. Add sfx items "
                "{\"t\":float,\"beat\":\"" + "|".join(beats) + "\",\"words\":\"1-4 transcript words the beat is about\"}.\n"
                "- surprise: a reveal or shock line. awkward: dead silence / an uncomfortable pause. mental_hit: a fail, self-own or dumb moment. tease: a REAL teasing reaction (an 'ooh' moment).\n"
                "- The final punchline gets ONE closing sound automatically: do NOT add it. No clear beat = NO SFX; an empty list is fine.\n"
                f"Rules: FEWER BUT FITTING: at most 3-5 items per 45 s (never closer than {sp:.0f} s); t = the END of the key word + 0.05-0.2 s, in a breath gap or laugh gap, never over the punchline word itself; "
                "every item needs \"words\" copied verbatim from the transcript (spoken within 1.5 s of t); NEVER on a serious topic (death, suicide, accident, illness, religion accusation, violence); "
                "keep it light and funny, the user found loud and dramatic sound effects wrong.\n")
    try:
        roles = _sv.prompt_role_list(allow_meme=allow_meme_sfx, allow_attrib=False)
    except Exception:
        return ""
    if not roles:
        return ""
    rules = ("Rules: AT MOST 2 COMEDY-STING roles per clip and >= 6 s apart; at most 4 vibe items in total; place a comedy sting right AFTER the punchline word ends (t = word end + 0.1), never on top of speech; "
             "use none if the clip is serious or sad (death, illness, accident, tragedy, abuse) or if nothing is clearly funny/shocking; keep it SFW and context-aware; "
             "every vibe item MUST name in \"words\" the transcript words (copied verbatim, spoken within 1.5 s of t) that it reacts to, otherwise it is discarded.\n")
    return ("\nVIBE SFX (extra, optional). Besides pop/swoosh you may add sfx items {\"t\":float,\"kind\":\"<role>\",\"words\":\"1-4 transcript words the sound reacts to\"} using ONLY these roles:\n"
            + roles + "\n" + rules)


MAX_GEN_STICKERS = 10
_GEN_STOP = {"di", "ke", "dan", "yang", "itu", "ini", "dari", "dengan", "untuk", "the", "a", "an", "of", "on", "in", "with", "and", "sebuah", "seekor", "satu"}


def _validate_gen(phrase, t, cw: list[dict]):
    """Return (t_snapped, phrase, context) if the noun phrase is really spoken within +-1.5 s of t, else None."""
    phrase = " ".join(str(phrase or "").split())
    if t is None or not phrase or len(phrase.split()) > 8:
        return None
    toks = [x for x in ntokens(phrase) if x not in _GEN_STOP]
    if not toks:
        return None
    near = [w for w in cw if w["s"] - 0.2 <= t <= w["e"] + 1.5 or abs(w["s"] - t) <= 1.5]
    hits = [w for w in near if norm(w["t"]) in toks]
    got = {norm(w["t"]) for w in hits}
    if not hits or len(got & set(toks)) * 2 < len(set(toks)):
        return None
    first = min(hits, key=lambda w: w["s"])
    ctx = " ".join(w["t"] for w in cw if first["s"] - 4 <= w["s"] <= first["s"] + 4)[:200]
    return round(first["s"], 2), phrase, ctx


def _phrase_end(phrase, t, cw: list[dict]):
    """end (source s) of the LAST spoken word of `phrase` found within 2 s of t; None when the phrase is not spoken there."""
    toks = [x for x in ntokens(str(phrase or "")) if x not in _GEN_STOP]
    if t is None or not toks:
        return None
    hits = [w for w in cw if abs(w["s"] - t) <= 2.5 and norm(w["t"]) in toks]
    return max(w["e"] for w in hits) if hits and len({norm(w["t"]) for w in hits} & set(toks)) * 2 >= len(set(toks)) else None


def validate_plan(plan: dict, candidate: dict, words: list[dict], duration: float, hook: str | None = None,
                  allow_meme: bool = False, allow_meme_sfx: bool = False, *, sfx_policy: dict | None = None,
                  max_extend_s: float = 3.0, max_clip_s: float = MAX_DUR, range_locked: bool = False) -> dict:
    """sfx_policy = the template's `sfx` block (density / spacing per category); None = legacy caps (2 comedy stings, 6 s apart, 4 vibe items).
    max_extend_s: how far past the candidate end the plan may end (semantic endings: the template's ending.max_tail_s); max_clip_s: whole-clip cap.
    range_locked (a range chosen by the user): start_s / end_s are exactly the candidate's, no snapping, no extension.
    SFX items with "pinned": true are never judged by the words / serious-topic / cap rules and are always kept (inside the range, known kind)."""
    cs, ce = float(candidate["source_start"]), float(candidate["source_end"])
    cw = clip_words(words, cs - 0.01, ce + 0.01)
    vocab = {norm(w["t"]) for w in cw}
    notes = []
    s = _f(plan.get("start_s"), cs)
    e = _f(plan.get("end_s"), ce)
    if range_locked:
        s, e = cs, ce
    else:
        s = _clamp(s, cs - 3, ce - 8)
        e = _clamp(e, cs + 8, min(duration, ce + max(3.0, float(max_extend_s))))
        # snap start to a word start, end to a word end (+ tail), no mid-word cuts
        if cw:
            ws = min(cw, key=lambda w: abs(w["s"] - s))
            s = max(0.0, ws["s"] - LEAD_S)
            we = min(cw, key=lambda w: abs(w["e"] - e))
            e = min(duration, we["e"] + TAIL_S)
        punch = candidate.get("ai", {}).get("punchline_s")
        if punch is not None and e < punch + 0.4:
            e = min(duration, punch + 0.8); notes.append("end extended past punchline")
        if e - s > max_clip_s:
            e = s + max_clip_s
    s, e = round(s, 2), round(e, 2)

    def inside(t):
        t = _f(t)
        return None if t is None or not (s <= t <= e) else round(t, 2)

    title = " ".join(str(hook or plan.get("hook_title") or candidate.get("title", "")).split())
    if hook is None and not hook_traceable(title, vocab):
        _vlog("plan_title_untraceable", title)
        title = candidate.get("title", "")
    title = re.sub(r"[^\w\s?!'’-]", "", title, flags=re.UNICODE).upper()
    title = " ".join(title.split()[:6])
    kws = []
    for kw in plan.get("highlight_keywords", []) if isinstance(plan.get("highlight_keywords"), list) else []:
        kt = ntokens(kw)
        if kt and all(t in vocab for t in kt) and " ".join(kt) not in {" ".join(ntokens(x)) for x in kws}:
            kws.append(str(kw).strip())
        else:
            _vlog("keyword_not_in_transcript", str(kw))
    zooms, last = [], -99.0
    for z in sorted((z for z in plan.get("zoom_points", []) if isinstance(z, dict)), key=lambda z: _f(z.get("t"), 0)):
        t = inside(z.get("t"))
        if t is None or t - last < 2.5:
            continue
        zooms.append({"t": t, "strength": round(_clamp(_f(z.get("strength"), 0.1), 0.05, 0.15), 3)})
        last = t
    stickers = []
    n_gen = 0
    for st in sorted((x for x in plan.get("stickers", []) if isinstance(x, dict)), key=lambda x: _f(x.get("t"), 0)):
        t = inside(st.get("t"))
        if st.get("gen"):          # generated picture sticker: the noun must be SPOKEN around t (anti-hallucination)
            g = _validate_gen(st.get("gen"), t, cw)
            if g is None or n_gen >= MAX_GEN_STICKERS or len(stickers) >= 10:
                _vlog("sticker_gen_rejected", str(st.get("gen"))[:60])
                continue
            gt, phrase, ctx = g
            if inside(gt) is None or any(abs(gt - x["t"]) < 1.2 for x in stickers) or any("gen" in x and abs(gt - x["t"]) < 3.0 for x in stickers):
                _vlog("sticker_gen_rejected", "spacing/outside " + phrase)
                continue
            side = "left" if str(st.get("side")) == "left" else "right"
            stickers.append({"t": inside(gt), "gen": phrase, "ctx": ctx, "dur": round(_clamp(_f(st.get("dur"), 1.3), 0.8, 1.8), 2), "side": side})
            n_gen += 1
            continue
        emoji = str(st.get("emoji", "")).strip()
        is_meme_st = allow_meme and emoji == "cat_laugh" and not any(x.get("emoji") == "cat_laugh" for x in stickers)
        if t is None or not emoji or (not is_meme_st and (len(emoji) > 8 or re.search(r"[A-Za-z0-9]", emoji))) or len(stickers) >= 4:
            continue
        if stickers and abs(t - stickers[-1]["t"]) < 1.2:
            continue
        side = "left" if str(st.get("side")) == "left" else "right"
        stickers.append({"t": t, "emoji": emoji, "dur": round(_clamp(_f(st.get("dur"), 1.2), 0.8, 1.8), 2), "side": side})
    stickers.sort(key=lambda x: x["t"])
    sfx = []
    sfx_items = [x for x in (plan.get("sfx") if isinstance(plan.get("sfx"), list) else []) if isinstance(x, dict)]
    try:
        import sfx_vibes as _sv0
        _known = set(_sv0.all_kinds())
    except Exception:
        _sv0, _known = None, set()
    _legacy_kinds = {"pop", "swoosh", "whoosh", "soft_pop", "click", "impact", "ding", "sparkle", "cash_chime", "tape_stop", "riser", "punch", "boing", "meme_laugh"}
    for x in sfx_items:     # pass 1: PINNED items (user / --sfx-json / editor / template rule): kept whatever the words, serious-topic, cap and spacing rules say
        if not x.get("pinned"):
            continue
        t = inside(x.get("t"))
        kind = x.get("kind")
        if t is None or not isinstance(kind, str) or not (kind in _legacy_kinds or kind in _known or kind.startswith("vibe:")):
            _vlog("sfx_pinned_rejected", f"{kind} t={x.get('t')}")
            notes.append(f"pinned {kind} at {x.get('t')} rejected (outside the range or unknown kind)")
            continue
        it = {"t": t, "kind": kind, "pinned": True}
        for k_ in ("words", "variant", "why"):
            if x.get(k_):
                it[k_] = str(x[k_])[:80]
        sfx.append(it)
    if sfx_policy is not None and _sv0 is not None:
        _pol = _sv0.resolve_policy(sfx_policy)
        _cap_vib = max(4, _sv0.density_cap(_pol["density"], e - s))
    else:
        _pol, _cap_vib = None, 4
    serious_topic = bool(_SERIOUS_RE.search(" ".join(w["t"] for w in cw)))
    if _pol is not None and _sv0 is not None:      # TUNTAS2: the Director labels a BEAT, the template's sfx.beat_map picks the role (licence flags decide what is usable)
        norm_items = []
        _user_picked: set = set()                   # P3: user sounds already drawn for this clip (not drawn twice)
        for x in sfx_items:
            if x.get("pinned"):
                norm_items.append(x)
                continue
            beat = str(x.get("beat") or (x.get("kind") if x.get("kind") in _pol["beat_map"] else "")).strip()
            if beat:
                if beat == "final_punchline":
                    _vlog("sfx_beat_final_is_automatic", beat); continue
                # P3: seeded, so a re-render of the same range draws the same sound; user sounds tagged for this beat join the template's candidates (favourites weigh more)
                role = _sv0.pick_beat_role(beat, _pol["beat_map"], allow_meme_sfx, False, seed=(round(cs, 2), _f(x.get("t")), beat), exclude=_user_picked)
                if role is None:
                    _vlog("sfx_beat_no_usable_role", beat); notes.append(f"beat {beat}: no licence-usable sound"); continue
                if role.startswith("usr_"):
                    _user_picked.add(role)
                norm_items.append(dict(x, kind=role, _beat=beat))
            elif x.get("kind") in ("pop", "swoosh"):
                norm_items.append(x)
            else:
                _vlog("sfx_needs_a_beat", str(x.get("kind"))); notes.append(f"{x.get('kind')} dropped: no beat label"); continue
        sfx_items = norm_items
        allowed_ = set(sfx_policy.get("allowed_roles") or [])
        if allowed_:
            sfx_items = [x for x in sfx_items if x.get("pinned") or x.get("kind") in ("pop", "swoosh") or x.get("kind") in allowed_ or _sv0.user_role_ok(str(x.get("kind")))]
        if serious_topic:
            if any(not x.get("pinned") for x in sfx_items):
                notes.append("non-pinned SFX dropped: serious topic")
            sfx_items = [x for x in sfx_items if x.get("pinned")]
    for x in sfx_items:
        if x.get("pinned"):
            continue
        t = inside(x.get("t"))
        kind = x.get("kind")
        if t is not None and kind in ("pop", "swoosh") and len([y for y in sfx if not y.get("pinned")]) < (6 if _pol is None else max(6, _cap_vib)):
            sfx.append({"t": t, "kind": kind})
        elif t is not None and allow_meme and kind == "meme_laugh" and not any(y["kind"] == "meme_laugh" for y in sfx):
            variant = str(x.get("variant", "short")).lower()
            sfx.append({"t": t, "kind": "meme_laugh", "variant": variant if variant in ("short", "medium", "full") else "short"})
        elif t is not None and isinstance(kind, str) and kind not in ("pop", "swoosh", "meme_laugh"):
            # vibe SFX from the catalogue: role must be usable under the flags, must name transcript words it reacts to
            try:
                import sfx_vibes as _sv
                avail = _sv.available_roles(allow_meme=allow_meme_sfx, allow_attrib=False)
                info = _sv.ROLE_INFO.get(kind)
            except Exception:
                avail, info = {}, None
            if kind not in avail or info is None:
                _vlog("sfx_role_unavailable", str(kind)[:40]); continue
            serious = bool(_SERIOUS_RE.search(" ".join(w["t"] for w in cw)))
            vib = [y for y in sfx if y["kind"] not in ("pop", "swoosh", "meme_laugh") and not y.get("pinned")]
            com = [y for y in vib if _sv.is_comedy(y["kind"])]
            if info["comedy"] and serious:
                _vlog("sfx_serious_topic", kind); notes.append(f"{kind} dropped: serious topic"); continue
            if _pol is None:
                too_many = len(vib) >= 4 or (info["comedy"] and (len(com) >= _sv.MEME_MAX_PER_CLIP or any(abs(t - y["t"]) < _sv.MEME_MIN_GAP_S for y in com)))
            else:   # template policy: density-based count, spacing per category (same category; the comedy categories also keep the smaller of the two between them)
                cat = _sv.category_of(kind)
                cross = min(_pol["min_gap_s"]["sting"], _pol["min_gap_s"]["meme"])

                def _need(c2, cat=cat, cross=cross, comedy=info["comedy"]):
                    return _pol["min_gap_s"][cat] if c2 == cat else (cross if comedy and c2 in ("sting", "meme") else 0.0)
                too_many = len(vib) >= _cap_vib or any(abs(t - y["t"]) < _need(_sv.category_of(y["kind"])) for y in sfx)
            if too_many:
                _vlog("sfx_cap", kind); continue
            g = _validate_gen(x.get("words"), t, cw)
            if g is None:
                _vlog("sfx_words_not_in_transcript", f"{kind}: {str(x.get('words'))[:60]}"); continue
            if _pol is not None:                      # TUNTAS2 timing: the sound lands AFTER its key word ends (+0.1 s), never over it
                pe = _phrase_end(x.get("words"), t, cw)
                if pe is None:
                    _vlog("sfx_phrase_end_unknown", f"{kind}: {str(x.get('words'))[:60]}"); continue
                t = inside(pe + 0.1)
                if t is None:
                    continue
            sfx.append({"t": t, "kind": kind, "words": g[1][:60], **({"beat": x["_beat"]} if x.get("_beat") else {})})
    sfx.sort(key=lambda y: y["t"])
    pauses = [t for t in (inside(x) for x in plan.get("keep_pauses_at", []) or []) if t is not None][:6]
    co = plan.get("cold_open")
    cold = None
    if isinstance(co, dict):
        a, b = _f(co.get("from_s")), _f(co.get("to_s"))
        if a is not None and b is not None and s <= a < b <= e and b - a <= 1.6 and b - a >= 0.3:
            cold = {"from_s": round(a, 2), "to_s": round(b, 2)}
        elif a is not None:
            _vlog("plan_cold_open_rejected", str(co)[:100])
    if plan.get("_no_cold_open"):      # template intro.mode == "none": never a flash-forward
        cold = None
    return {"hook_title": title, "start_s": s, "end_s": e, "cold_open": cold, "highlight_keywords": kws,
            "zoom_points": zooms, "stickers": stickers, "sfx": sfx, "keep_pauses_at": pauses, "allow_meme_laugh": bool(allow_meme), "allow_meme_sfx": bool(allow_meme_sfx), "serious": serious_topic,
            "notes": (str(plan.get("notes", ""))[:400] + ((" | validator: " + "; ".join(notes)) if notes else "")).strip(" |")}


def _pinned_from_candidate(candidate: dict) -> list[dict]:
    """SFX the user asked for (--sfx-json, editor, rerender wrapper) ride on the candidate as candidate["pinned_sfx"] = [{t (source s), kind, words?}]."""
    out = []
    for x in candidate.get("pinned_sfx") or []:
        if isinstance(x, dict) and _f(x.get("t")) is not None and isinstance(x.get("kind"), str):
            out.append({**x, "t": _f(x["t"]), "pinned": True})
    return out


def plan_edit(candidate: dict, words: list[dict], hook: str | None = None, *, duration: float | None = None,
              source_id: str = "", progress=_noop, allow_meme_laugh: bool = False, allow_meme_sfx: bool = False, template=None,
              director: dict | None = None, speakers=None, laughs=(), caption_words=None, story: dict | None = None) -> dict:
    """story (Story4, needs director): the composer's story doc.  NO `plan_v2` call: the beats, keywords and cuts come from the story, the effects from beat_fx + the playbook.
    director (P1 v2): a director document from direct_opening -> prompt `plan_v2` (beat sheet, no SFX/zoom from the model), the beats go through
    hook_engine.validate_beats and beat_fx.derive_fx fills plan["sfx"/"vfx"/"zoom_points"/"beats"/"fx_report"].  None = the v1 prompt, unchanged.
    allow_meme_laugh (default False): only when True may AI add ONE meme_laugh sfx + cat_laugh sticker (opt-in, user-supplied asset).
    With False the validator drops any meme item even if the model invents one.
    candidate["range_locked"] (a range chosen by the user): the Director fills hook, title, SFX and the edit plan INSIDE the range and may not
    move start_s / end_s or decide the ending again.  candidate["pinned_sfx"]: SFX that nobody but the user may remove or move."""
    sid = source_id or candidate.get("ai", {}).get("source_id", "")
    duration = duration or (words[-1]["e"] + 5 if words else 1e9)
    cs, ce = float(candidate["source_start"]), float(candidate["source_end"])
    locked = bool(candidate.get("range_locked"))
    tpl_ = _tpl(template)
    e_mode = str(tpl_["ending"]["mode"]) if tpl_ is not None else "semantic"
    look_ahead = float(tpl_["ending"]["window_s"]) if (tpl_ is not None and e_mode == "semantic" and not locked) else 2.0
    cw = clip_words(words, cs - 2, ce + look_ahead)
    lines = make_lines(cw, max_words=10)
    body = "\n".join(f"[{l['s']:.2f}-{l['e']:.2f}] " + " ".join(f"{w['t']}@{w['s']:.2f}" for w in cw if l['a'] <= w['i'] <= l['b'])
                     + ("   <-- candidate range ends in this line; the following lines are context AFTER it" if l['s'] <= ce <= l['e'] and look_ahead > 2.5 else "")
                     for l in lines)
    punch = candidate.get("ai", {}).get("punchline_s")
    pinned = _pinned_from_candidate(candidate)
    user = (f"Clip: {cs:.2f}-{ce:.2f}s (source seconds). Title: {candidate.get('title','')}. "
            f"Detected punchline at ~{punch}s. " + (f"Use this hook_title exactly: {hook}. " if hook else "")
            + ("THE RANGE IS LOCKED by the user: start_s and end_s MUST equal the clip range; only design hook, keywords, zooms, stickers and SFX. " if locked else "")
            + ("These SFX are already fixed by the user, do not repeat them: " + json.dumps([{"t": x["t"], "kind": x["kind"]} for x in pinned]) + ". " if pinned else "")
            + "Words are shown as word@start.\n\n" + body)
    progress(10, "minta edit plan ke AI")
    preview_meme = bool((candidate.get("v2") or {}).get("preview_meme"))
    allow_meme_sfx = bool(preview_meme)       # TUNTAS2: the unverified-licence meme pack is for PREVIEW renders only (Content ID); an upload render never switches it on
    if pinned and not preview_meme:
        bad = [x for x in pinned if _pinned_needs_meme(x["kind"])]
        if bad:
            print(f"WARNING pinned sfx REJECTED (meme-pack only, not licence-clear; use --preview-meme for a preview): {[(x['t'], x['kind']) for x in bad]}", flush=True)
            pinned = [x for x in pinned if x not in bad]
    sfx_pol = tpl_["sfx"] if tpl_ is not None else None
    v2 = director is not None
    ragu_w = _ragu_words(caption_words, cw, cs, ce) if v2 else []
    if v2 and story:
        res = {"start_s": cs, "end_s": ce, "beats": [dict(b) for b in story.get("beats") or []], "highlight_keywords": list(story.get("highlight_keywords") or []),
               "stickers": [], "zoom_points": [], "notes": "story4",
               "keep_pauses_at": [round(float(b["end"]) + 0.1, 2) for b in story.get("beats") or [] if b.get("laugh_after")][:6]}
        meta = {"cost": 0.0, "latency_s": 0.0, "cached": True}
    elif v2:
        user += _plan_v2_user_lines(director, laughs, ragu_w)
        plan_sys = PLAN_V2_SYSTEM + (PLAN_MEME_ADDENDUM if allow_meme_laugh else "") + _tpl_frag(template, "plan")
        ctx_words = " ".join(str(w["t"]) for w in cw if cs <= w["s"] <= ce)[:300]
        neg = _negative_block([({"item_kind": "sfx", "words": ctx_words}, 6), ({"item_kind": "vfx", "words": ctx_words}, 4)])
        rules = _editorial_rules_block()
        plan_sys += "".join("\n\n" + x for x in (neg, rules) if x)
        res, meta = llm_json("plan_v2", plan_sys, user, source_id=sid, max_tokens=3000, temperature=0.4)
        if not isinstance(res.get("beats"), list) or not res["beats"]:       # one retry with the reason
            res, meta = llm_json("plan_v2", plan_sys,
                                 user + '\n\nYOUR PREVIOUS ANSWER HAD NO usable "beats" list. Answer again with the full JSON including the beat sheet.',
                                 source_id=sid, max_tokens=3000, temperature=0.4)
    else:
        res, meta = llm_json("plan", PLAN_SYSTEM + (PLAN_MEME_ADDENDUM if allow_meme_laugh else "") + vibe_sfx_prompt(allow_meme_sfx, sfx_pol) + _tpl_frag(template, "plan"),
                             user, source_id=sid, max_tokens=3000, temperature=0.4)
    res = dict(res)
    if v2:
        res["sfx"] = list(pinned)              # v2: the model gives no SFX, every sound comes from the beats
        res["zoom_points"] = []                # ... and every zoom too
    else:
        res["sfx"] = [x for x in (res.get("sfx") if isinstance(res.get("sfx"), list) else []) if isinstance(x, dict) and not x.get("pinned")] + pinned
    if tpl_ is not None and tpl_["intro"]["mode"] != "cold_open":
        res["_no_cold_open"] = True
    max_ext = float(tpl_["ending"]["max_tail_s"]) if (tpl_ is not None and e_mode == "semantic") else 3.0
    max_clip = float(tpl_["ending"]["max_clip_s"]) if tpl_ is not None else MAX_DUR
    plan = validate_plan(res, candidate, words, duration, hook, allow_meme=allow_meme_laugh, allow_meme_sfx=allow_meme_sfx,
                         sfx_policy=sfx_pol, max_extend_s=max_ext, max_clip_s=max_clip, range_locked=locked)
    if locked:
        plan["range_locked"] = True
        plan["ending"] = {"mode": "locked", "end_s": round(ce, 2), "complete": True, "why": "range locked by the user: the Director does not decide the ending"}
    elif e_mode == "semantic" and plan.get("end_s"):       # the ending decision: end_s stays the punchline, plan["ending"] says where the topic finishes
        try:
            mt = float(tpl_["ending"]["max_tail_s"]) if tpl_ is not None else 10.0
            wd = float(tpl_["ending"]["window_s"]) if tpl_ is not None else 12.0
            plan["ending"] = decide_ending(candidate, words, float(plan["end_s"]), source_id=sid, template=template, hint_end=float(ce), max_tail=mt, window=wd,
                                           max_clip_s=max_clip) \
                or {"mode": "fallback", "why": "director gave no valid ending; the renderer uses the pause heuristic, then tail_extend_s"}
        except Exception as exc:  # noqa: BLE001
            plan["ending"] = {"mode": "fallback", "why": f"ending decision failed ({type(exc).__name__}); the renderer uses the pause heuristic"}
    elif e_mode == "punchline":
        plan["ending"] = {"mode": "punchline", "end_s": plan.get("end_s"), "complete": None, "why": "template: end right after the punchline"}
    if tpl_ is not None:
        _template_plan_extras(plan, res, tpl_, cw, cs, ce)
    if v2:
        cuts_s = []
        if story:                                          # Story4: the cuts the renderer reads (pipeline.v8_apply_plan_cuts), checked by the shared helper
            import auto_clip as _AC
            cuts_s, _crep, _crows = _AC.apply_plan_cuts(plan, story_source_cuts(story), cs, ce)
            plan["serious"] = False                        # the story status already refused serious kept content; a detour that is cut must not mute the effects
            plan["story"] = story_compact(story)
            fpb = next((b for b in story.get("beats") or [] if b.get("role") == "final_punchline"), None)
            if fpb is not None and fpb.get("laugh_after"):
                plan["end_sting"] = False                  # the clip ends on the real laugh, no boing on top (hand plan: end_sting false)
        _apply_beats_v2(plan, res, director, words, cw, tpl_, candidate=candidate, speakers=speakers, laughs=laughs, allow_meme_sfx=allow_meme_sfx, source_id=sid,
                        ragu_words=ragu_w, cuts=cuts_s)
    plan["_meta"] = {"cost": meta.get("cost"), "latency_s": meta.get("latency_s"), "cached": meta.get("cached")}
    return plan


def _pinned_needs_meme(kind: str) -> bool:
    """True when `kind` only exists in the unverified-meme pack (so a clip that pins it must switch the pack on)."""
    try:
        import sfx_vibes as _sv
        role = {"boing": "boing"}.get(kind, kind)
        return bool(_sv.entries(role=role, allow_meme=True)) and not _sv.entries(role=role, allow_meme=False)
    except Exception:
        return False


# --------------------------------------------------------------------------- 5. review render
ENDING_SYSTEM = """You decide where a short vertical video clip should END. A punchline is already chosen; after it the speakers may still be going on about the SAME topic.
You get the words spoken AFTER that punchline (and the last words before it), each as idx|word|start-end seconds, plus detected laughter spans (absolute seconds) when available.
Goal: finish the TOPIC. Pick the word where the topic's LAST punchline / closing line ENDS (the last word of that line, right before the laugh tail): if the speakers stay on the same topic and a later, equally good or bigger punchline follows, take the LATER one (the first punchline is NOT the end); a new topic starting (a different subject, a new question, a different person's unrelated story) is the boundary: end before it.
Rules: never cut mid-sentence or mid-number; the end word must be the last word of a sentence/phrase (a pause or end punctuation follows); if the topic does NOT resolve inside the window, give the best self-contained stopping point (a punchline or a natural pause) before the cap; never end before a laugh that belongs to the last punchline has started.
Return JSON: {"end_word_idx": int (an idx from the list), "complete": true|false (true = the topic really resolves there), "why": "<= 25 words"}"""


def decide_ending(candidate: dict, words: list[dict], punch_end: float, *, source_id: str = "", template=None, hint_end: float | None = None,
                  max_tail: float = 10.0, window: float = 12.0, max_clip_s: float = 120.0, laugh_spans: list | None = None) -> dict | None:
    """Semantic ending (plan["ending"]): one text_json call (tag "ending"). `punch_end` = the planned punchline end (source seconds).
    The model is asked for the LAST punchline of the SAME topic (a topic change is the boundary), with the laughter spans around it as a signal;
    caps: punch_end + max_tail and the whole clip <= max_clip_s.
    Returns {"mode":"semantic","end_s": <source seconds, END of the chosen word>,"complete","why","end_word","laugh_end_s"?} or None (model failed / invalid)."""
    after = [w for w in words if punch_end - 0.2 <= w["s"] <= punch_end + window]
    before = [w for w in words if punch_end - 5.0 <= w["s"] < punch_end - 0.2][-12:]
    if len(after) < 2:
        return None
    seq = before + after
    listing = "\n".join(f"{k}|{w['t']}|{w['s']:.2f}-{w['e']:.2f}" for k, w in enumerate(seq))
    cs = _f(candidate.get("source_start"), punch_end - 30.0)
    cap_t = min(punch_end + max_tail, cs + float(max_clip_s) - 0.8)
    if laugh_spans is None:
        try:
            import laugh_signal as _ls
            laugh_spans = _ls.detect_source(source_id or candidate.get("ai", {}).get("source_id", ""), max(0.0, punch_end - 6.0), cap_t + 4.0, words)
        except Exception as exc:  # noqa: BLE001 - the laughter signal is an extra, never a reason to fail
            _vlog("laugh_signal_failed", f"{type(exc).__name__}: {exc}"[:120])
            laugh_spans = []
    user = (f"Punchline ends at {punch_end:.2f}s (the words up to idx {len(before) - 1} are before/at it). HARD CAP: the end must be <= {cap_t:.2f}s and the whole clip <= {max_clip_s:.0f} s.\n"
            + (f"A video reviewer thought the clip could end around {hint_end:.1f}s (a hint only; its timing is decent, its quotes are not reliable).\n" if hint_end else "")
            + f"Title: {candidate.get('title', '')}\n\n" + listing)
    if laugh_spans:
        user += "\n\nLaughter detected (absolute seconds, start-end): " + " | ".join(f"{a:.1f}-{b:.1f}" for a, b, *_ in laugh_spans[:10])
    _tt = _turns_inside(source_id or candidate.get("ai", {}).get("source_id", ""), max(0.0, punch_end - 5.0), punch_end + window)
    if _tt:
        user += "\n\nSpeaker turns (absolute seconds; do NOT end in the middle of a turn): " + " | ".join(f"{t['who']} {t['s']:.1f}-{t['e']:.1f}" for t in _tt[:16])
    res, _meta = llm_json("ending", ENDING_SYSTEM + _tpl_frag(template, "scan")[:0], user, source_id=source_id, max_tokens=500, temperature=0.1)
    try:
        k = int(res.get("end_word_idx"))
    except (TypeError, ValueError):
        return None
    if not 0 <= k < len(seq):
        return None
    w = seq[k]
    nxt = seq[k + 1] if k + 1 < len(seq) else None
    if w["e"] > cap_t + 0.05 or w["e"] < punch_end - 0.3:
        return None
    gap = (nxt["s"] - w["e"]) if nxt else 9.0
    if not (gap >= 0.25 or re.search(r"[.?!…]$", str(w["t"]).strip())):
        # not a phrase end: walk forward to the next legal stop inside the cap
        for j in range(k + 1, min(len(seq), k + 5)):
            wj, nj = seq[j], (seq[j + 1] if j + 1 < len(seq) else None)
            gj = (nj["s"] - wj["e"]) if nj else 9.0
            if wj["e"] <= cap_t and (gj >= 0.25 or re.search(r"[.?!…]$", str(wj["t"]).strip())):
                w = wj
                break
        else:
            return None
    end_s = float(w["e"])
    for t in _tt:                                          # an ending inside somebody's turn cuts a person off: move it to the turn's end if the cap allows
        if t["s"] + 0.3 < end_s < t["e"] - 0.3:
            if t["e"] <= cap_t:
                later = [x for x in seq if x["e"] >= t["e"] - 0.15 and x["e"] <= cap_t]
                if later:
                    w = min(later, key=lambda x: abs(x["e"] - t["e"]))
                    end_s = float(w["e"])
                    break
            return None
    out = {"mode": "semantic", "end_s": round(end_s, 2), "complete": bool(res.get("complete")), "why": str(res.get("why", ""))[:240], "end_word": str(w["t"])}
    for a, b, *rest in laugh_spans or []:                   # the laugh that answers the last line: the cut waits for it to fall off (renderer: v5_semantic_end)
        if end_s - 0.1 <= a <= end_s + 0.8:
            out["laugh_end_s"] = round(float(rest[0]) if rest else float(b), 2)
            break
    return out


def _template_plan_extras(plan: dict, res: dict, tpl: dict, cw: list[dict], cs: float, ce: float) -> None:
    """Template-only plan keys (additive): topic (finance ticker word), title_en / title_id (vtuber), chart stickers (finance), safety flags."""
    import templates as _T
    vocab = {norm(w["t"]) for w in cw}
    topic = re.sub(r"[^\w]", "", str(res.get("topic", ""))).upper()[:22]
    if topic and norm(topic) in vocab:
        plan["topic"] = topic
    for k in ("title_en", "title_id"):
        v = " ".join(str(res.get(k, "")).split())[:90]
        if v:
            plan[k] = v
    if tpl["stickers"]["chart_cards"]:
        charts = []
        for x in res.get("stickers", []) if isinstance(res.get("stickers"), list) else []:
            if not isinstance(x, dict) or str(x.get("chart", "")).lower() not in ("up", "down"):
                continue
            t = _f(x.get("t"))
            if t is None or not cs <= t <= ce - 0.8 or any(abs(t - y["t"]) < 3.0 for y in charts + plan.get("stickers", [])):
                continue
            near = [w["t"] for w in cw if abs(w["s"] - t) <= 3.5]
            d = _T.direction_of(near)
            if (str(x["chart"]).lower() == "up" and d < 0) or (str(x["chart"]).lower() == "down" and d > 0) or d == 0:
                _vlog("chart_direction_not_in_transcript", str(x)[:80]); continue
            charts.append({"t": round(t, 2), "chart": str(x["chart"]).lower(), "dur": round(_clamp(_f(x.get("dur"), 1.6), 1.0, 2.2), 2), "side": "right"})
        if charts:
            plan["stickers"] = sorted(list(plan.get("stickers", [])) + charts, key=lambda y: y["t"])[:max(1, int(tpl["stickers"]["max"]))]
    cap = int(tpl["stickers"]["max"])
    if len(plan.get("stickers", [])) > cap:
        plan["stickers"] = plan["stickers"][:cap]
    txt = " ".join(w["t"] for w in cw)
    if re.search(r"(?i)\b(pasti cuan|auto kaya|to the moon|guaranteed|dijamin untung|pasti untung)\b", txt) and tpl["id"] == "finance":
        plan["flag"] = "hype_wording_in_clip"
    plan["template"] = tpl["id"]


REVIEW_SYSTEM = """Kamu QA editor video pendek (Shorts) yang kritis. Tonton klip hasil render ini (gambar + suara) dan temukan masalah nyata: caption menutupi wajah,
zoom terlalu sering/kasar, sticker nggak nyambung atau menutupi, jeda mati, audio terpotong, hook lemah di 3 detik pertama, akhir telat setelah punchline, cut kasar di tengah kata.
Waktu issue = detik di file render ini. Plan yang dipakai diberikan (waktu plan dalam detik SUMBER, bukan waktu render; render mulai di plan.start_s, jadi waktu_sumber = start_s + waktu_render
kecuali ada cold_open/jump cut yang menggeser; jelaskan saja issue-nya dan beri perubahan plan bila yakin).
Kembalikan JSON: {"overall":1-5 (ketat),"issues":[{"t":float,"severity":"low|med|high","what":"...","fix":"..."}],
"plan_patch":{"hook_title"?:str,"end_s"?:float,"remove_stickers_at":[t_source],"remove_zoom_at":[t_source],"add_zoom_points"?:[{"t","strength"}],"drop_sfx_at":[t_source],"cold_open"?:null|{"from_s","to_s"},"notes"?:str}}.
Hanya isi plan_patch untuk perubahan yang kamu yakin; kosongkan jika render sudah bagus."""


def review_render(video_proxy: str | Path, plan: dict, words: list[dict] | None = None, *, source_id: str = "",
                  progress=_noop) -> dict:
    p = Path(video_proxy)
    if p.stat().st_size > 8.5e6:
        tmp = OUT / "proxy" / f"review_{p.stem}.mp4"
        make_proxy(p, 0, 70, tmp, width=480)
        p = tmp
    user = "Plan yang dipakai:\n" + json.dumps({k: v for k, v in plan.items() if not k.startswith("_")}, ensure_ascii=False)
    progress(20, "AI menonton hasil render")
    res, meta = llm_json("review", REVIEW_SYSTEM, user, source_id=source_id, max_tokens=3500, video=p, fps=2.0, temperature=0.15)
    issues = []
    for it in res.get("issues", []) if isinstance(res.get("issues"), list) else []:
        if isinstance(it, dict) and _f(it.get("t")) is not None:
            issues.append({"t": _f(it["t"]), "severity": str(it.get("severity", "low")),
                           "what": str(it.get("what", ""))[:300], "fix": str(it.get("fix", ""))[:300]})
    return {"overall": _f(res.get("overall")), "issues": issues,
            "plan_patch": res.get("plan_patch") if isinstance(res.get("plan_patch"), dict) else {}, "meta": meta}


def apply_plan_patch(plan: dict, patch: dict, words: list[dict], candidate: dict | None = None,
                     duration: float | None = None, issues: list[dict] | None = None) -> dict:
    """Merge a review patch into the plan PER FIELD.  The old version re-validated the whole plan, and validate_plan
    judged every SFX item again (words must be quoted, 'mati' in the transcript = serious topic, spacing caps), which silently turned a
    6-event list into [] (render -fix1 of the Balmond clip: sfx(real): [], dropped []).  Now:
      * a field the patch does not mention keeps its OLD value byte for byte (only touched fields take the re-validated value);
      * `sfx` changes only through drop_sfx_at, only for NON-pinned events, and only when a review issue within 2 s gives a reason (a dict
        {"t":..,"why":..} carries its own); a drop that would empty the list is refused; pinned events are never removed or moved;
      * a locked range (plan/candidate range_locked) ignores end_s and cold_open changes.
    The decisions are written to plan["_patch_log"] (underscore keys are stripped before rendering)."""
    p = json.loads(json.dumps({k: v for k, v in plan.items() if not k.startswith("_")}))
    old_sfx = list(p.get("sfx") or [])
    near = lambda a, b: a is not None and b is not None and abs(a - b) < 0.6
    locked = bool(p.get("range_locked") or (candidate or {}).get("range_locked"))
    touched: set[str] = set()
    log: list[str] = []
    if "hook_title" in patch:
        p["hook_title"] = str(patch["hook_title"]); touched.add("hook_title")
    if _f(patch.get("end_s")) is not None:
        if locked:
            log.append("end_s change ignored: the range is locked by the user")
        else:
            p["end_s"] = _f(patch["end_s"]); touched.add("end_s")
    for t in (patch.get("remove_stickers_at") or []):
        p["stickers"] = [s for s in p.get("stickers", []) if not near(s["t"], _f(t))]; touched.add("stickers")
    for t in (patch.get("remove_zoom_at") or []):
        p["zoom_points"] = [z for z in p.get("zoom_points", []) if not near(z["t"], _f(t))]; touched.add("zoom_points")
    if patch.get("add_zoom_points"):
        p["zoom_points"] = list(p.get("zoom_points", [])) + [z for z in patch["add_zoom_points"] if isinstance(z, dict)]; touched.add("zoom_points")
    if "cold_open" in patch:
        if locked or (p.get("cold_open") is None and patch["cold_open"]):
            log.append("cold_open change ignored (no intro / locked range)")
        else:
            p["cold_open"] = patch["cold_open"]; touched.add("cold_open")
    new_sfx = list(old_sfx)
    for item in (patch.get("drop_sfx_at") or []):
        t = _f(item.get("t")) if isinstance(item, dict) else _f(item)
        why = str(item.get("why", "")).strip() if isinstance(item, dict) else ""
        if not why and t is not None:
            iss = [i for i in (issues or []) if i.get("t") is not None and abs(float(i["t"]) - float(t)) <= 2.0]   # review time is in the render, plan time in the source: same order of magnitude, +-2 s
            why = str(iss[0].get("what", ""))[:120] if iss else ""
        hit = [x for x in new_sfx if near(x["t"], t)]
        if not hit:
            continue
        if not why:
            log.append(f"drop_sfx_at {t}: refused (no reason given)")
            continue
        if any(x.get("pinned") for x in hit):
            log.append(f"drop_sfx_at {t}: refused (pinned event; only the user may remove it)")
            hit = [x for x in hit if not x.get("pinned")]
        keep = [x for x in new_sfx if x not in hit]
        if hit and not keep:
            log.append(f"drop_sfx_at {t}: refused (it would empty the SFX list)")
            continue
        if hit:
            new_sfx = keep
            log.append(f"dropped sfx {[x.get('kind') for x in hit]} at {t}: {why}")
    cand = candidate or {"source_start": p["start_s"], "source_end": p["end_s"], "title": p["hook_title"]}
    cand = dict(cand); cand["source_start"], cand["source_end"] = min(cand["source_start"], p["start_s"]), max(cand["source_end"], p["end_s"])
    out = json.loads(json.dumps(p))
    if touched:                      # only the touched fields are re-validated; everything else stays as it was
        checked = validate_plan(dict(p, sfx=[]), cand, words, duration or (words[-1]["e"] + 5), p["hook_title"], allow_meme=bool(p.get("allow_meme_laugh")),
                                allow_meme_sfx=bool(p.get("allow_meme_sfx")), range_locked=locked)
        for k in touched:
            if k in checked:
                out[k] = checked[k]
    out["sfx"] = new_sfx
    if patch.get("notes"):
        out["notes"] = (str(out.get("notes", "")) + " | review: " + str(patch["notes"])[:200]).strip(" |")
    out["_patch_log"] = log
    return out


def auto_fix(plan: dict, render_fn, words: list[dict], candidate: dict | None = None, max_loops: int = 2,
             source_id: str = "", progress=_noop) -> tuple[dict, list[dict]]:
    """render_fn(plan)->proxy mp4 path.  Review -> patch -> re-render, at most max_loops times."""
    history = []
    for i in range(max_loops):
        rev = review_render(render_fn(plan), plan, words, source_id=source_id)
        history.append({"loop": i, "overall": rev["overall"], "issues": rev["issues"], "patch": rev["plan_patch"]})
        if not rev["plan_patch"] or not any(v for v in rev["plan_patch"].values()):
            break
        plan = apply_plan_patch(plan, rev["plan_patch"], words, candidate)
        progress(100 * (i + 1) / max_loops, f"auto-fix loop {i+1}")
    return plan, history


# --------------------------------------------------------------------------- pipeline + CLI
# =====================================================================================================================================================
# Director v2 (P1 A4): sentence-unit rubric -> decision in code -> beat sheet -> SFX/VFX from beats.
# The model only scores, quotes and labels beats.  Everything that decides (totals, teaser, start, effects) is code: hook_engine.py + beat_fx.py.
#
# Public API for auto_clip / plan_store (stage C):
#     engine_of(template)                  -> "v1" | "v2"
#     direct_clip(candidate, words, ...)   -> result dict (ONE call: opening + start + beats + fx; falls back to v1 by itself)
#     direct_opening(candidate, words,...) -> director document (plan stage; beats empty)
#     apply_opening(candidate, director, words, ...) -> (candidate copy with the final start, opening dict)
#     plan_edit(..., director=doc)         -> plan with beats / sfx / vfx / zoom_points
#     pick_title(director, owner_title=None) -> {"text", "source", "consistent", "angle"}
# =====================================================================================================================================================
PROMPT_VERSION_V2 = "opening_v2.2"
START_LEAD_S = 0.08                  # a clip starts this long before the first word of its opening line
LOCKED_ADVANCE_MAX_S = 1.5           # a locked range may only move its start FORWARD, at most this far
MIN_WORDS_PER_S = 0.8                # sparser transcripts skip the hook engine (rule no_transcript -> v1)

OPENING_SYSTEM = """You are the hook editor for Indonesian short-form clips (YouTube Shorts / TikTok / Reels). You decide how ONE clip should OPEN.
You get the transcript around the clip as sentence units: U<n> [w<a>-<b> <start>-<end>s <dur>s <POS>] text
POS: PRE = before the clip, FIRST = the clip's current first sentence, IN = inside the clip, POST = after the clip (context only, never an opener).

TASK 1 - OPENING LINES. Pick 3-6 candidate opening lines. ALWAYS include the FIRST unit. Add the strongest PRE and IN lines that would make a stranger
stop scrolling. A candidate is 1 unit or 2 CONSECUTIVE units ("units":["U7"] or ["U7","U8"]). Never start inside a sentence. Only when told TIMING=interpolated
you may start a candidate at a later word of its first unit ("trim_start_w": <word index>), e.g. to drop a filler like "Nggak".
Score every candidate 0-5 on these six items (the renderer scores length, a second voice, laughter and payoff distance itself; do not score those):
- kejutan: surprise / anomaly. 0 ordinary, 3 unusual ("hah?"), 5 absurd or shocking claim.
- konflik: 0 none, 3 disagreement implied, 4 a firm refusal or pushback, 5 open clash, accusation or roast between named people or sides.
- pertanyaan: open question / curiosity gap. 0 nothing to wonder, 3 raises a why/how, 5 the viewer MUST hear the answer.
- detail: number or concrete specific. 0 vague, 3 a concrete place/object/name, 5 a specific number or vivid detail that is the heart of the story. Numbers must be spoken.
- mandiri: understandable with NO context. 0 needs earlier talk (a dangling "dia", "itu", "tapi", "jadi", "makanya"), 3 mostly clear, 5 fully clear to a stranger.
- nama: 0 no person, 3 a person/role is addressed or named, 5 a known person is named or asked directly. Evidence = the name as spoken.
Every score of 3 or more needs "evidence": 1-10 words copied VERBATIM from that candidate's own words. Without valid evidence the renderer cuts the score to 2.
Be harsh and calibrated: most lines score 1-3; a 5 is rare. You only see text: do not guess loudness or faces.
The best openers in our data are EXCHANGES: a short question, accusation, roast or odd self-claim at 0 s, answered or denied by a second voice within 3 s,
with the first laugh or reveal by ~8 s. A single-speaker monologue over 5 s, a greeting/show intro, a line starting with a connective (jadi, harusnya, soalnya,
tapi, nah, terus, ceritanya) or a term that needs context are weak openers even if the topic is good. Prefer a candidate of at most 2.5 s that a second voice answers.

TASK 2 - HOOKS. Write EXACTLY 4 on-screen titles, one per angle, in this order: kutipan_kuat, penasaran, konflik, konteks.
- MAX 6 words, the transcript's language, no emoji, built only from words actually spoken inside the clip (FIRST/IN units), never a word the viewer
  hears only partly, no invented names, numbers, claims or accusations.
- kutipan_kuat MUST be your best opening line itself, shortened: the title has to match what the viewer HEARS FIRST.
- A title is a COMPLETE phrase that a stranger understands WITHOUT watching: it says who/what (subject plus object or detail). Never open it with a dangling
  connective or relative word (yang, terus, karena, jadi, makanya, tapi, dan, kalau) unless the whole title is a full sentence; never end on a preposition or
  conjunction; never paste a sentence fragment ("YANG NGGAK BISA CUMA SATU" was rejected for exactly that).
- Never use a word the renderer marks uncertain (UNCERTAIN WORDS in the user message) or a name nobody verified; every title word must be heard WHOLE inside the clip.
- penasaran: a question built from the opening line. konflik: who versus whom or two opinions.
- konteks: [NAME] + concrete action/claim heard in the clip, e.g. "ALOY PERNAH NGEPELIN SATU BANDARA". The name must be spoken in the clip or given in SOURCE META;
  never guess a name. Prefer CAPS titles of 4-6 words that start with the person's name, then the action, whole and without hedging words (kayaknya, mungkin, sepertinya).
  The on-screen band and the platform title must be the same promise.
- For each: "opener_id" (the candidate it is built from, or null), "lines" (the unit ids it relies on), "quote" (verbatim from those units),
  "headline" (4-9 words, a context line for an optional teaser; names and numbers from the transcript), "emph" (1-2 headline words).

TASK 3 - RECOMMEND which candidate should open the clip and whether a teaser is needed, with a one-sentence reason in Indonesian.
The renderer makes the final decision from your scores: a teaser is used only when another line is clearly stronger than FIRST.

REAL RESULTS (this channel and comparable Indonesian podcast clips, with views; learn the pattern, never copy the words):
{EXAMPLES}

Return JSON:
{"openers":[{"id":"o1","units":["U.."],"trim_start_w":null,"scores":{"kejutan":{"score":0,"evidence":""},"konflik":{...},"pertanyaan":{...},"detail":{...},"mandiri":{...},"nama":{...}},"note":"<=20 words"}],
 "recommend":{"opener_id":"o1","teaser":false,"why":"..."},
 "hooks":[{"angle":"kutipan_kuat","text":"...","headline":"...","emph":["..."],"opener_id":"o1","lines":["U.."],"quote":"..."}]}"""

PLAN_V2_SYSTEM = """You are the editing brain of a short-form video renderer. For ONE Indonesian podcast clip (word-timed transcript below, times in SOURCE seconds)
you write the BEAT SHEET and a light edit plan. You do NOT choose sound effects, visual effects or zooms: the renderer derives them from your beats,
so label beats honestly and sparingly.
The opening is already decided (see OPENING): the clip starts there; start_s must equal the given start. Finish the TOPIC: end_s is the end of the LAST
punchline of the same topic (a topic change is the boundary), not the first punchline.

BEATS: [{"t":float,"end":float,"role":ROLE,"intensity":1|2|3,"words":"1-8 words copied verbatim from inside t..end","fx":"auto|sfx_only|vfx_only|none",
 "intent":"bercanda|ejekan|kaget|canggung|gagal|tegang|misteri|haru|serius|pamer","laugh_after":true|false,"trigger_quote":"1-3 words verbatim inside the beat",
 "sfx_reason":"<=20 words: why a sound fits THIS meaning, or \"\" when none should play",
 "mood":"ngakak|canggung|kaget|roasting|absurd|sok_serius|gagal|wholesome|\"\""}]
MOOD (from the MEANING of the sentence and the reaction, never from a keyword): ngakak = a joke lands and people laugh; canggung = awkward silence or a stunned pause;
kaget = a real shock; roasting = teasing the other person; absurd = a nonsense or over-the-top claim; sok_serius = fake drama, showing off, "wait a minute" suspense;
gagal = a plan or action that fails, embarrassment; wholesome = sweet and sincere; "" = no comedic mood (setup, build). The renderer picks a ready sound + visual combo
for each mood from a playbook, so label only the beats where the mood is real; a weak beat gets "" and no effect.
Roles and intent come from what the sentence MEANS and how people react (laughter, a pause, a stunned silence), NEVER from keywords: "setan" said as a joke
is bercanda (laugh_after true), not misteri.  A beat is one idea, so "trigger_quote" is the word where a sound would land.
Words listed under UNCERTAIN WORDS (the ASR is unsure how they were spoken): prefer a certain neighbouring word as trigger_quote; a beat on an uncertain
phrase is still allowed (it only gets a warning in the review), never invent a word for it.
ROLES:
- hook: the opening line; exactly one; it starts at the clip start.
- setup: context the joke needs.   - build: tension rising toward a payoff.   - reveal: the twist or fact that changes the picture.
- punchline: a joke that lands (a laugh usually follows).   - final_punchline: the LAST punchline of the topic; exactly one.
- kaget: a genuine shock reaction.   - canggung: awkward pause, embarrassment, silence.   - fail: a self-own, mistake or dumb moment.
- emosional: sincere, sad or touching; the renderer adds NO effects there.   - transisi: a step to a new part of the story inside the clip.
Rules: t = start of the beat's first word, end = end of its last word; beats never overlap and lie inside start_s..end_s; gaps between beats are fine;
4-12 beats for a 20-60 s clip; intensity 3 only for the 1-2 biggest moments; serious content (death, illness, accident, religion accusation, violence)
is emosional, never a comedic role; "fx":"none" where any effect would feel wrong; copy "words" exactly; never invent words.
Also return: highlight_keywords (3-6 words verbatim from the transcript); stickers: at most 10, ALL generated pictures {"t","gen","dur","side"} for CONCRETE
visual nouns (food, object, animal, vehicle, place) that are spoken, gen = 1-6 words copied from the words spoken within +-1.5 s of t, t = the noun's start,
never a person's name, brand or abstract idea, no sticker on emotional beats, >= 3 s apart, dur 0.8-1.8, side left|right;
keep_pauses_at (times where a pause/laugh is the joke); notes (1-2 sentences why).
LAUGHTER: every audible laugh within 2 s after a punchline or reveal is part of the joke. List its start in keep_pauses_at and set laugh_after true; never place a
beat or sound on top of a laugh. If the first punchline/reveal/kaget beat starts more than 10 s after start_s, say so in notes ("payoff_late") so the renderer can
tighten the setup. The opening should be an exchange: a second voice answering within ~3 s counts as the reaction beat (role kaget or canggung when it is a stunned
"hah?"), and a setup line that only repeats what was already said (e.g. "Bikin juga. Iya kan? Bikin juga.") is role transisi with fx none; the renderer may cut it.
The on-screen title is NAME + action in CAPS (max 6 words, whole, no hedging) and the screen band must carry the same promise as the platform title.
Return JSON: {"start_s":float,"end_s":float,"beats":[...],"highlight_keywords":[...],"stickers":[...],"keep_pauses_at":[float],"notes":"..."}"""

_FX_VFX_KEYS = ("t", "preset", "intensity", "beat_role", "beat_id", "dur", "heavy", "pinned", "word", "params", "mood", "combo_id")


_SECRET_RX = re.compile(r"(?i)(sk-[A-Za-z0-9_-]{6,}|(?:api[_-]?key|token|secret|authorization|bearer)\S*\s*[=:]\s*\S+)")


def _redact(text) -> str:
    """Error texts end up in plan JSON and logs: never let a key-looking string through."""
    return _SECRET_RX.sub("***", str(text))


class DirectorError(RuntimeError):
    """The v2 director could not produce a valid document (model failure, schema errors after the retry, transcript too thin).  Callers fall back to v1."""


def _he():
    import hook_engine as H
    return H


def engine_of(template) -> str:
    """"v2" only when the template says director.engine == "v2"; template None (or unreadable) -> "v1" (the old prompts and paths)."""
    t = _tpl(template)
    if t is None:
        return "v1"
    return "v2" if str((t.get("director") or {}).get("engine", "v1")).lower() == "v2" else "v1"


def _tid(template) -> str:
    t = template.get("id") if isinstance(template, dict) else template
    return str(t or "podcast")


def _read_segments(path) -> list | None:
    try:
        p = Path(path)
        if not p.is_absolute() and not p.exists():
            p = ROOT / p
        d = json.loads(p.read_text(encoding="utf-8"))
        return d.get("segments", []) if isinstance(d, dict) else d
    except (OSError, ValueError, TypeError):
        return None


def _segments_for(candidate: dict, sid: str) -> list | None:
    """Raw transcript-segments.json list (hook_engine.transcript_meta needs the `timed` flag that load_words drops)."""
    for p in (candidate.get("transcript_path"), HERE / "sources" / sid / "transcript-segments.json" if sid else None):
        if p:
            segs = _read_segments(p)
            if segs:
                return segs
    return None


def _speakers_for(sid: str) -> list[dict] | None:
    """[{s, e, speaker}] from the cached diarization (same file plan_store.speaker_segments reads; read here so no DB import)."""
    if not sid:
        return None
    try:
        d = json.loads((HERE / "sources" / sid / "speakers_diar.json").read_text(encoding="utf-8"))
        return [{"s": float(x["s"]), "e": float(x["e"]), "speaker": str(x.get("speaker"))} for x in d.get("segments", [])] or None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _spans_of(candidate: dict, singing_spans) -> list[dict]:
    raw = singing_spans if singing_spans is not None else candidate.get("singing_spans") or candidate.get("singing") or []
    out = []
    for sp in raw if isinstance(raw, (list, tuple)) else []:
        try:
            a, b = (sp.get("s"), sp.get("e")) if isinstance(sp, dict) else (sp[0], sp[1])
            out.append({"s": float(a), "e": float(b)})
        except (TypeError, ValueError, IndexError, AttributeError):
            continue
    return out


def _skip_leading_fragment(units: list[dict], cs: float, locked: bool) -> tuple[float, str]:
    """(effective clip start for unit building, skipped text).  The FIRST unit is a leftover of the previous sentence (<= 2 words, <= 1.0 s: "ya.", "kali ya.")
    followed within 1.0 s by the next unit: the opening line is that next unit.  A locked range moves forward at most LOCKED_ADVANCE_MAX_S."""
    fi = next((k for k, u in enumerate(units) if u["pos"] == "FIRST"), None)
    if fi is None or fi + 1 >= len(units):
        return cs, ""
    f, n = units[fi], units[fi + 1]
    if len(f["text"].split()) <= 2 and f["dur"] <= 1.0 and n["pos"] in ("IN", "FIRST") and 0 <= n["s"] - f["e"] <= 1.0             and (not locked or n["s"] - cs <= LOCKED_ADVANCE_MAX_S):
        return float(n["s"]), f["text"]
    return cs, ""


def _transcript_start(first_s: float, cs: float, locked: bool) -> float:
    """Start without audio checks: a hair before the first word.  A locked range never starts earlier and moves forward at most LOCKED_ADVANCE_MAX_S."""
    want = first_s - START_LEAD_S
    if locked:
        return round(min(max(want, cs), cs + LOCKED_ADVANCE_MAX_S), 3)
    return round(max(0.0, want), 3)


def _opener(doc: dict, oid) -> dict | None:
    return next((o for o in doc.get("openers", []) if o["id"] == oid), None)


def _start_opener(doc: dict) -> dict | None:
    """The line the clip body starts on: the stronger line for move_start, else the original first sentence."""
    dec = doc.get("decision") or {}
    return _opener(doc, dec.get("best_id") if dec.get("mode") == "move_start" else dec.get("first_id")) \
        or next((o for o in doc.get("openers", []) if o.get("position") == "first"), None)


def _heard_opener(doc: dict) -> dict | None:
    """The line the viewer hears FIRST: the teaser sentence when a teaser plays, else the start line.  The top title has to match this one."""
    dec = doc.get("decision") or {}
    if dec.get("mode") == "teaser" and dec.get("teaser"):
        return _opener(doc, dec["teaser"].get("opener_id")) or _start_opener(doc)
    return _start_opener(doc)


def _plan_v2_user_lines(director: dict, laughs, ragu_words=()) -> str:
    dec = director.get("decision") or {}
    op = _start_opener(director) or {}
    tz = ""
    if dec.get("mode") == "teaser" and dec.get("teaser"):
        t_op = _opener(director, dec["teaser"].get("opener_id")) or {}
        tz = f', teaser plays "{t_op.get("text", "")}" first'
    start = float((director.get("clip") or {}).get("start_s", 0.0))
    lines = (f'\n\nOPENING: the clip starts at {start:.2f}s on "{op.get("text", "")}" ({dec.get("mode", "none")}{tz}). '
             f"Do not label a beat before {start:.2f}s.")
    ls = []
    for x in laughs or ():
        try:
            ls.append(round(float(x[0]), 1))
        except (TypeError, ValueError, IndexError):
            continue
    if ls:
        lines += "\nLaughter (absolute s): " + json.dumps(ls[:10])
    if ragu_words:
        lines += "\nUNCERTAIN WORDS (the ASR is unsure; never the base of a beat, role, trigger_quote or effect): " + ", ".join(
            f'{str(w["t"]).strip()}@{w["s"]:.1f}s' for w in list(ragu_words)[:12])
    return lines


def _beats_with_combos(beats: list[dict], fx: dict) -> list[dict]:
    """plan["beats"][i] keeps `mood` and `combo_id` (the combo derive_fx picked from the playbook) for the review sheet and the render."""
    pick = (fx or {}).get("combos") or {}
    out = []
    for b in beats:
        nb = dict(b)
        c = pick.get(str(b.get("id")))
        if c:
            nb["combo_id"] = c.get("combo_id")
        out.append(nb)
    return out


def _apply_beats_v2(plan: dict, res: dict, director: dict, words: list[dict], cw: list[dict], tpl_, *, candidate: dict | None = None, speakers=None,
                    laughs=(), allow_meme_sfx: bool = False, source_id: str = "", ragu_words=(), cuts=()) -> None:
    """Beats from the model -> validated beat sheet -> beat_fx.derive_fx -> plan["beats", "sfx", "vfx", "zoom_points", "fx_report"] (in place).
    cuts: [(a, b)] source spans the plan removes (Story4): no effect is planned inside them."""
    import beat_fx as BF
    H = _he()
    s, e = float(plan["start_s"]), float(plan["end_s"])
    beats, bdrops = H.validate_beats(res.get("beats"), words, s, e, speakers=speakers, opener=_start_opener(director), ragu_words=ragu_words, laughs=list(laughs or ()))
    import comedy_playbook as _CPB
    pinned = [x for x in plan.get("sfx", []) if x.get("pinned")]
    teaser_on = bool((director.get("decision") or {}).get("mode") == "teaser" and not (candidate or {}).get("no_teaser"))
    fx = BF.derive_fx(beats, start_s=s, end_s=e, words=cw, tpl=tpl_ if isinstance(tpl_, dict) else {}, pinned_sfx=pinned, teaser=teaser_on,
                      serious=bool(plan.get("serious")), laughs=list(laughs or ()), allow_meme=allow_meme_sfx, seed=(round(s, 2), source_id),
                      playbook=_CPB.load() or None, cuts_out=[tuple(c) for c in cuts or ()])
    plan["beats"] = _beats_with_combos(beats, fx)
    plan["sfx"] = sorted(pinned + list(fx.get("sfx") or []), key=lambda x: float(x["t"]))
    plan["vfx"] = list(fx.get("vfx") or [])
    plan["zoom_points"] = list(fx.get("zoom_points") or [])
    plan["fx_report"] = list(fx.get("report") or []) + bdrops
    if fx.get("rejected"):
        plan["fx_rejected"] = fx["rejected"]


# ---------------------------------------------------------------------------------------------------------------------------------- Kualitas WP4
# Title clarity: rules T1-T4 in hook_engine.validate_title, a SECOND model as judge ("without watching, is the title
# clear? ya/tidak + reason"), a four-step fallback when a title is rejected, and the sentence-complete planning data for the gate hook.sentence_complete.
MAX_NEGATIVE_EXAMPLES = 10

TITLE_RETRY_SYSTEM = """You write a REPLACEMENT on-screen title for ONE Indonesian short clip. Earlier titles were rejected (reasons below).
A title is a COMPLETE phrase of at most 6 words that a stranger understands WITHOUT watching: it names who/what (subject plus object or detail).
Never open with a dangling connective or relative word (yang, terus, karena, jadi, makanya, tapi, dan, kalau) unless the whole title is a full sentence, never end
on a preposition or conjunction, never use a word listed under UNCERTAIN WORDS, and build it only from words that are spoken WHOLE in the opening lines given.
Return JSON: {"hooks":[{"angle":"kutipan_kuat","text":"...","headline":"","emph":[],"opener_id":null,"lines":[],"quote":"verbatim from the opening lines"}]}
Prefer the pattern NAME + action in CAPS (e.g. "ALOY PERNAH NGEPELIN SATU BANDARA") when a person is named in the opening lines; the name must be spoken there.
Give 1-3 different titles (angle kutipan_kuat, penasaran or konteks), best first."""


def _ragu_words(caption_words, words, cs: float, ce: float) -> list[dict]:
    """Words the ASR is unsure about ({t, s, e}, source seconds) inside [cs - 0.5, ce + 0.5].  Sources: caption_words (caption_asr output, `ragu` True) and
    any transcript word that carries `ragu`."""
    out, seen = [], set()
    for w in list(caption_words or ()) + [x for x in words if x.get("ragu")]:
        if not w.get("ragu") or w.get("s") is None or w.get("e") is None:
            continue
        s, e = float(w["s"]), float(w["e"])
        if e > cs - 0.5 and s < ce + 0.5 and (round(s, 2), str(w.get("t"))) not in seen:
            seen.add((round(s, 2), str(w.get("t"))))
            out.append({"t": str(w.get("t", "")), "s": s, "e": e})
    return sorted(out, key=lambda x: x["s"])


def _ragu_tokens(ragu_words) -> list[str]:
    H = _he()
    return sorted({H._norm(w["t"]) for w in ragu_words or () if H._norm(w["t"])})


def _glossary_for(sid: str):
    if not sid:
        return None
    try:
        import glossary as _G
        g = _G.load(sid)
        return g if g.get("entries") else None
    except Exception:  # noqa: BLE001 - the glossary is optional
        return None


def _heard_words(doc: dict, words: list[dict]) -> list[dict]:
    """The words the viewer hears WHOLE: the clip from its final start to its end plus the teaser span.  A word cut in half at the start is not in it."""
    dec = doc["decision"]
    start, end = float(dec["start_s"]), float(doc["clip"]["end_s"])
    out = [w for w in words if w["s"] >= start - 0.03 and w["e"] <= end + 0.03]
    tz = dec.get("teaser") if dec.get("mode") == "teaser" else None
    if tz:
        ids = {id(w) for w in out}
        out += [w for w in words if w["s"] >= float(tz["from_s"]) - 0.03 and w["e"] <= float(tz["to_s"]) + 0.03 and id(w) not in ids]
    return sorted(out, key=lambda w: w["s"])


def _pre_cut_tokens(doc: dict, words: list[dict]) -> list[str]:
    """Source words just before the clip start (incl. a word the cut sliced): a title word that is ONLY there was cut off the audio."""
    start = float(doc["decision"]["start_s"])
    return [str(w["t"]) for w in words if w["s"] < start - 0.03 and w["e"] > start - 4.0]


def _judge_prefer() -> str:
    """Judge = a model of ANOTHER family than the director (design b.2): the router sorts ids containing this string first."""
    return "gemini" if "gpt" in _text_model("text_json").lower() else "gpt"


def _judge_cache_path(title: str) -> Path:
    d = CACHE / "title_judge"
    d.mkdir(parents=True, exist_ok=True)
    blob = "|".join([" ".join(str(title).upper().split()), _he().TITLE_RULES_VERSION, _judge_prefer(), _text_model("text_json")])
    return d / (hashlib.sha1(blob.encode("utf-8")).hexdigest()[:24] + ".json")


def _judge_call(prompt: str, *, source_id: str = "", prefer: str | None = None) -> tuple[dict, dict]:
    """One cheap router call (task text_json, tag title_judge, temperature 0, JSON; `prefer` = model family to try first) -> (parsed reply, meta).
    Goes through llm_json like every other director call (same key rule, cost log and test seam).  Raises on any failure."""
    parsed, meta = llm_json("title_judge", "You judge on-screen titles for Indonesian short videos. Answer with the JSON the user asks for.", prompt,
                            source_id=source_id, max_tokens=400, temperature=0.0, timeout=90, use_cache=False, prefer=prefer)
    return parsed, {"model": meta.get("model"), "cost": meta.get("cost"), "latency_s": meta.get("latency_s")}


def judge_title(title: str, *, source_id: str = "", use_cache: bool = True) -> dict:
    """The second-LLM judge: 'Tanpa menonton, apakah judul ini jelas maksudnya?'.  Returns {"reply": title_judge.schema reply, "mode": "llm" | "heuristic",
    "model", "cost", "cached", "error"}.  A failing / invalid judge falls back to hook_engine.heuristic_judge (mode "heuristic").  Cached per
    (title, rules version, judge model) in ai_out/cache/title_judge, so one title is never judged twice.  Never raises."""
    H = _he()
    cp = None
    if use_cache:
        try:
            cp = _judge_cache_path(title)
            if cp.is_file():
                d = json.loads(cp.read_text(encoding="utf-8"))
                if not H.judge_reply_errors(d.get("reply")):
                    return {"reply": d["reply"], "mode": "llm", "model": d.get("model"), "cost": 0.0, "cached": True, "error": None}
        except (OSError, ValueError):
            cp = None
    err = None
    try:
        reply, meta = _judge_call(H.title_judge_prompt(title), source_id=source_id, prefer=_judge_prefer())
        errs = H.judge_reply_errors(reply)
        if not errs:
            if cp is not None:
                try:
                    cp.write_text(json.dumps({"reply": reply, "model": meta.get("model"), "title": title}, ensure_ascii=False), encoding="utf-8")
                except OSError:
                    pass
            return {"reply": reply, "mode": "llm", "model": meta.get("model"), "cost": meta.get("cost"), "cached": False, "error": None}
        err = "judge_reply_invalid: " + errs[0][:100]
    except Exception as exc:  # noqa: BLE001 - the judge must never block a clip
        err = f"{type(exc).__name__}: {_redact(exc)[:140]}"
    return {"reply": H.heuristic_judge(title), "mode": "heuristic", "model": None, "cost": None, "cached": False, "error": err}


def check_title(title: str, words_clip: list[dict] | None, *, source_id: str = "", glossary: dict | None = None, ragu_tokens=(), pre_cut=(),
                source: str = "ai", use_judge: bool = True, use_cache: bool = True) -> dict:
    """Full title check = hook_engine.validate_title (T1-T4, no model) + the second-LLM judge.  words_clip = the words the viewer hears WHOLE (a word cut
    at the start must not be in it), pre_cut = tokens of the source words just before the cut, glossary/ragu_tokens as in validate_title.
    Result: {"ok", "level" ("ok" | "warn" | "fail"), "text", "codes", "detail", "t1", "mode" ("llm" | "heuristic" | "skipped"), "why", "judge" (reply or
    None), "model", "cost", "cached"}.  A title with a hard code (T2-T4) is rejected without spending a judge call.  source "owner": never rejected,
    `ok` True and level "warn" when anything is wrong.  use_judge False: only the rules (mode "skipped"; a T1 title then fails, as no judge can rescue it).
    Gate hook.title_clear = `ok` (and level != "fail")."""
    H = _he()
    det = H.validate_title(title, words_clip, glossary=glossary, ragu_tokens=ragu_tokens, source="ai", pre_cut=pre_cut)
    owner = str(source or "").lower() == "owner"
    out = {"ok": False, "level": "fail", "text": " ".join(str(title or "").split()), "codes": list(det["codes"]), "detail": dict(det["detail"]), "t1": det["t1"],
           "mode": "skipped", "why": "", "judge": None, "model": None, "cost": None, "cached": False}
    if det["hard"]:
        out["why"] = "title_unclear: " + ", ".join(det["hard"]) + " (" + "; ".join(det["detail"][c] for c in det["hard"][:2]) + ")"
    elif not use_judge:
        out["why"] = "title_unclear: awal_menggantung tanpa juri" if det["t1"] else ""
        out["ok"] = not det["t1"]
    else:
        j = judge_title(title, source_id=source_id, use_cache=use_cache)
        v = H.judge_verdict(j["reply"], t1=det["t1"])
        out.update(mode=j["mode"], judge=j["reply"], model=j["model"], cost=j["cost"], cached=j["cached"], ok=bool(v["ok"]), why=v["why"])
        if j.get("error"):
            out["judge_error"] = j["error"]
    out["level"] = "ok" if out["ok"] else "fail"
    if owner:                                              # the owner's own title is never rejected, only flagged
        out["level"] = "ok" if (out["ok"] and not det["codes"]) else "warn"
        out["ok"] = True
    return out


def check_clip_title(title: str, words: list[dict], start_s: float, end_s: float, *, source_id: str = "", caption_words=None, glossary: dict | None = None,
                     source: str = "ai", teaser: dict | None = None, use_judge: bool = True, use_cache: bool = True) -> dict:
    """check_title for a title that is NOT from the director's own documents (a Claude/P5 external plan, an owner title, a gate): builds the heard words
    (start_s..end_s, plus the teaser span {from_s, to_s} when one plays first), the pre-cut tokens and the `ragu` tokens from `words` (source seconds).
    glossary None = glossary.load(source_id).  Same result as check_title."""
    ws = [w for w in words if w["s"] >= start_s - 0.03 and w["e"] <= end_s + 0.03]
    if teaser:
        ids = {id(w) for w in ws}
        ws += [w for w in words if w["s"] >= float(teaser["from_s"]) - 0.03 and w["e"] <= float(teaser["to_s"]) + 0.03 and id(w) not in ids]
    pre = [str(w["t"]) for w in words if w["s"] < start_s - 0.03 and w["e"] > start_s - 4.0]
    rw = _ragu_words(caption_words, words, start_s, end_s)
    return check_title(title, sorted(ws, key=lambda w: w["s"]), source_id=source_id, glossary=glossary if glossary is not None else _glossary_for(source_id),
                       ragu_tokens=_ragu_tokens(rw), pre_cut=pre, source=source, use_judge=use_judge, use_cache=use_cache)


def _compact_check(chk: dict) -> dict:
    return {"ok": bool(chk["ok"]), "codes": list(chk["codes"]), "t1": bool(chk["t1"]), "judged": chk["mode"] in ("llm", "heuristic"), "mode": chk["mode"],
            "why": str(chk["why"])[:200], "judge": chk.get("judge"), "model": chk.get("model")}


def _title_retry(doc: dict, words: list[dict], rejected: list[dict], *, sid: str, ragu_words, use_cache: bool) -> list[dict]:
    """Fallback step 2: ONE model call with the rejection reasons; the answers go through hook_engine.validate_hooks_v2 again.  Never raises."""
    H = _he()
    try:
        dec = doc["decision"]
        cs, ce = float(dec["start_s"]), float(doc["clip"]["end_s"])
        seen, lines = set(), []
        for op in [_heard_opener(doc), _start_opener(doc)] + sorted(doc.get("openers") or [], key=lambda o: o.get("rank", 99))[:3]:
            if op and op["text"] not in seen and op.get("eligible", True):
                seen.add(op["text"])
                lines.append(f'- "{op["text"]}"')
        user = ("OPENING LINES (the viewer hears the first one first):\n" + "\n".join(lines[:5])
                + "\n\nREJECTED TITLES:\n" + "\n".join(f'- "{r["text"]}": {r["why"]}' for r in rejected[:6]))
        if ragu_words:
            user += "\n\nUNCERTAIN WORDS (never use): " + ", ".join(sorted({str(w["t"]).strip() for w in ragu_words})[:12])
        raw, meta = llm_json("title_retry", TITLE_RETRY_SYSTEM, user, source_id=sid, max_tokens=700, temperature=0.3, use_cache=use_cache)
        banned, emoji_rx = _banned_and_emoji(doc["clip"].get("template", "podcast"))
        cw = [w for w in words if w["s"] >= cs - 0.03 and w["e"] <= ce + 0.03]
        hooks, _drops = H.validate_hooks_v2(raw.get("hooks"), cw, doc.get("openers") or [], tpl=_tpl(doc["clip"].get("template")), banned=banned,
                                            emoji_rx=emoji_rx, glossary=_glossary_for(sid), ragu_tokens=_ragu_tokens(ragu_words), pre_cut=_pre_cut_tokens(doc, words))
        c = meta.get("cost")
        if isinstance(c, (int, float)):
            doc["meta"]["title_retry_cost_usd"] = round(float(c), 6)
        bad = {H._norm(r["text"]) for r in rejected}
        return [h for h in hooks if H._norm(h["text"]) not in bad]
    except Exception as exc:  # noqa: BLE001
        doc["meta"].setdefault("warnings", []).append(f"judul pengganti gagal dibuat: {type(exc).__name__}")
        return []


def _deterministic_title(doc: dict, words: list[dict]) -> dict | None:
    """Fallback step 3: the first sentence the viewer hears, when it is at most 6 words (a whole sentence, never a cut piece)."""
    H = _he()
    op = _heard_opener(doc)
    if not op:
        return None
    n = len(H._ntokens(op["text"]))
    return _synth_hook(op, words) if 1 < n <= 6 else None


def _finalize_title(doc: dict, words: list[dict], *, sid: str, glossary, ragu_words, use_cache: bool = True, retry: bool = True, use_judge: bool = True) -> dict:
    """Pick a title that is clear without watching (in place; returns doc["meta"]["title_check"]).  Order:
      1 the next hook of the list that passes T1-T4 + judge   2 ONE retry of the model with the rejection reasons   3 the first heard sentence when
      <= 6 words and it passes   4 nothing passes: the best candidate stays, `title_check.ok` False (gate hook.title_clear FAIL, clip NEEDS_REVIEW,
      not to be handed over).  Rejected hooks leave `doc["hooks"]` (listed in `drops`) when a replacement passes."""
    H = _he()
    heard, pre, rtok = _heard_words(doc, words), _pre_cut_tokens(doc, words), _ragu_tokens(ragu_words)
    cost = 0.0
    state = {"first": None}

    def run(h):
        nonlocal cost
        chk = check_title(h["text"], heard, source_id=sid, glossary=glossary, ragu_tokens=rtok, pre_cut=pre, use_cache=use_cache, use_judge=use_judge)
        if isinstance(chk.get("cost"), (int, float)):
            cost += float(chk["cost"])
        h["title_check"] = _compact_check(chk)
        if state["first"] is None:
            state["first"] = chk
        return chk

    rejected: list[dict] = []
    picked, chosen, step = None, None, "none"
    for h in _ordered_hooks(doc):
        chk = run(h)
        if chk["ok"]:
            picked, chosen, step = h, chk, "hook_list"
            break
        rejected.append({"text": h["text"], "why": chk["why"], "codes": chk["codes"], "angle": h["angle"]})
    heard_op = _heard_opener(doc)
    if picked is None and retry and rejected:
        for h in _title_retry(doc, words, rejected, sid=sid, ragu_words=ragu_words, use_cache=use_cache):
            chk = run(h)
            if chk["ok"]:
                picked, chosen, step = h, chk, "retry"
                break
            rejected.append({"text": h["text"], "why": chk["why"], "codes": chk["codes"], "angle": h["angle"]})
    if picked is None:
        h = _deterministic_title(doc, words)
        if h is not None and H._norm(h["text"]) not in {H._norm(r["text"]) for r in rejected}:
            chk = run(h)
            if chk["ok"]:
                picked, chosen, step = h, chk, "deterministic"
            else:
                rejected.append({"text": h["text"], "why": chk["why"], "codes": chk["codes"], "angle": h["angle"]})
    hooks = doc["hooks"]
    if picked is not None:
        if not any(x is picked for x in hooks):                    # a new hook replaces the rejected one of the same angle
            hooks = [x for x in hooks if x["angle"] != picked["angle"]] + [picked]
            if heard_op:
                picked["consistency"] = H.title_consistency(picked["text"], heard_op["text"])
                picked["consistent_with_opener"] = bool(picked["consistency"] >= H.THRESHOLDS["consistent_min"])
        bad = {H._norm(r["text"]) for r in rejected}
        for x in hooks:
            if x is not picked and H._norm(x["text"]) in bad:
                doc["drops"].append({"what": f"hook {x['text'][:40]}", "why": next((r["why"] for r in rejected if H._norm(r["text"]) == H._norm(x["text"])), "title_unclear")})
        hooks = [x for x in hooks if x is picked or H._norm(x["text"]) not in bad]
        for x in hooks:
            x["default"] = x is picked
        hooks.sort(key=lambda x: H.ANGLES.index(x["angle"]))
        doc["hooks"] = hooks[:4]
        text, ok = picked["text"], True
    else:
        first = state["first"] or {"ok": False, "codes": [], "mode": "skipped", "why": "tidak ada judul", "text": ""}
        chosen = first
        text = (_ordered_hooks(doc) or [{"text": ""}])[0]["text"]
        ok = False
        doc["meta"].setdefault("warnings", []).append("judul tidak lolos kejelasan (gate hook.title_clear): " + str(first.get("why", ""))[:140])
    tc = {"ok": ok, "text": text, "codes": list(chosen["codes"]) if chosen else [], "mode": chosen["mode"] if chosen else "skipped",
          "why": str(chosen["why"])[:200] if chosen else "", "step": step, "rejected": [{"text": r["text"], "why": r["why"][:160]} for r in rejected[:6]],
          "rules_version": H.TITLE_RULES_VERSION}
    if chosen and chosen.get("judge"):
        tc["judge"] = chosen["judge"]
    if cost:
        tc["cost_usd"] = round(cost, 6)
    doc["meta"]["title_check"] = tc
    return tc


def _first_sentence_plan(doc: dict, words: list[dict], *, no_teaser: bool = False) -> dict:
    """Planning-level data for the gate hook.sentence_complete (source seconds): which sentence the viewer hears first, where it ends, which range
    pipeline.v2_plan_cuts must put in `protect` (no jump-cut inside), and hook_engine.sentence_complete for the plan (no cuts known yet).
    Teaser: the teaser sentence must end inside the teaser span.  No teaser: the first sentence from the final clip start must end inside the clip."""
    H = _he()
    dec = doc["decision"]
    start, end = float(dec["start_s"]), float(doc["clip"]["end_s"])
    tz = dec.get("teaser") if (dec.get("mode") == "teaser" and not no_teaser) else None
    if tz:
        op = _opener(doc, tz.get("opener_id")) or {}
        s0 = float(op.get("s", tz["from_s"]))
        e0 = float(op["e"]) if op.get("e") is not None else H.first_sentence_end(words, s0)
        res = H.sentence_complete(e0, [], (float(tz["from_s"]), float(tz["to_s"])), start_s=s0)
        text, where = op.get("text"), "teaser"
    else:
        cw = clip_words(words, start - 0.03, end)
        s0 = next((float(w["s"]) for w in cw if w["s"] >= start - 0.03), start)
        e0 = H.first_sentence_end(cw, start)
        res = H.sentence_complete(e0, [], (start, end), start_s=s0)
        text = " ".join(str(w["t"]).strip() for w in cw if s0 - 0.01 <= w["s"] and (e0 is None or w["e"] <= e0 + 0.01))[:160]
        where = "clip"
    out = {**res, "where": where, "first_sentence": {"s": round(s0, 3), "e": res["first_sentence_end_s"], "text": text,
                                                     "protect": [round(s0, 3), res["first_sentence_end_s"]] if res["first_sentence_end_s"] is not None else None}}
    return out


def _negative_block(ctxs: list[tuple[dict, int]], *, exclude_source: str | None = None) -> str:
    """Negative examples from the user's thumbs-down (feedback_store.examples_block), at most MAX_NEGATIVE_EXAMPLES lines in total; '' when none."""
    try:
        import feedback_store as _FS
        lines: list[str] = []
        for ctx, k in ctxs:
            blk = _FS.examples_block(ctx, k, exclude_source_id=exclude_source)
            lines += [x for x in blk.splitlines() if x.startswith("- ") and x not in lines]
        lines = lines[:MAX_NEGATIVE_EXAMPLES]
        return ("CONTOH YANG DITOLAK USER (jangan ulangi):\n" + "\n".join(lines)) if lines else ""
    except Exception:  # noqa: BLE001 - feedback is optional
        return ""


def _editorial_rules_block(max_chars: int = 1500) -> str:
    try:
        import feedback_store as _FS
        t = _FS.rules_text()
        return ("ATURAN EDITORIAL DARI USER:\n" + t[:max_chars]) if t.strip() else ""
    except Exception:  # noqa: BLE001
        return ""


# ---------------------------------------------------------------------------------------------------------------------------------- opening
def _laughs_for(sid: str, t0: float, t1: float, words: list[dict]):
    """Laugh spans (laugh_signal tuples, source seconds) in [t0, t1] or None when the source audio is not there / detection failed (never raises)."""
    try:
        import laugh_signal as _ls
        if not sid or not (_ls.SOURCES / sid / "source.mp4").is_file():
            return None
        return _ls.detect_source(sid, max(0.0, t0), min(t1, t0 + 180.0), words)
    except Exception as exc:  # noqa: BLE001 - the laugh signal is an extra, never a reason to fail
        _vlog("laugh_signal_failed", f"{type(exc).__name__}: {exc}"[:120])
        return None


def _opening_user(cand: dict, cs: float, ce: float, tid: str, timing: str, locked: bool, units_txt: str, spans: list[dict], sid: str, ragu=None, names=None) -> str:
    punch = (cand.get("ai") or {}).get("punchline_s")
    turns = ""
    try:
        turns = turns_prompt(turn_signal(sid, cs, ce)) if sid else ""
    except Exception:  # noqa: BLE001 - the speaker hint is optional
        turns = ""
    head = (f"Clip {cs:.2f}-{ce:.2f}s ({ce - cs:.1f} s). Template {tid}. TIMING={timing}. "
            + ("Range LOCKED by the owner: PRE units are shown for comparison only." if locked else "Range free.") + "\n"
            + f"Working title: {cand.get('title', '')}. Detected punchline at ~{punch if punch is not None else '?'}s.\n")
    if spans:
        head += "Singing (do not score these units): " + ", ".join(f"{x['s']:.1f}-{x['e']:.1f}s" for x in spans) + "\n"
    if turns:
        head += turns + "\n"
    if names:
        head += "SOURCE META (verified people heard in this clip; a title may use them): " + ", ".join(str(n) for n in list(names)[:6]) + "\n"
    if ragu:
        head += "UNCERTAIN WORDS (the ASR is unsure; never in a title): " + ", ".join(f'{str(w["t"]).strip()}@{w["s"]:.1f}s' for w in ragu[:12]) + "\n"
    return head + "\nUNITS:\n" + units_txt


def _banned_and_emoji(tid: str):
    try:
        import smart_desc as _SD
        return [b.lower() for b in _SD.rules(tid)["banned"]], _SD.EMOJI_RX
    except Exception:  # noqa: BLE001
        return [], None


def _ask_validated(tag: str, system: str, user: str, build, *, source_id: str, max_tokens: int, temperature: float, use_cache: bool):
    """llm_json + `build(raw, final)` -> (result, errors).  On errors the call is repeated ONCE with the errors appended (final=True lets build
    repair instead of reject).  Returns (result, metas); raises DirectorError when the second answer is still invalid."""
    metas, errs = [], []
    for attempt in (1, 2):
        u = user if attempt == 1 else (user + "\n\nYOUR PREVIOUS ANSWER WAS REJECTED. Fix exactly these problems and answer again with the full JSON:\n- "
                                       + "\n- ".join(errs[:8]))
        try:
            raw, meta = llm_json(tag, system, u, source_id=source_id, max_tokens=max_tokens, temperature=temperature, use_cache=use_cache)
        except Exception as exc:  # noqa: BLE001 - llm_json already redacts provider bodies
            raise DirectorError(f"{tag}: {type(exc).__name__}: {_redact(exc)[:160]}") from None
        metas.append(meta or {})
        result, errs = build(raw, attempt == 2)
        if not errs:
            return result, metas
    raise DirectorError(f"{tag}: invalid after retry: " + "; ".join(errs[:3])[:300])


def _synth_hook(op: dict, words: list[dict], max_words: int = 6) -> dict | None:
    """A kutipan_kuat hook made from the heard opener's own words (fallback when no model hook matches what the viewer hears first)."""
    H = _he()
    ws = [w for w in words if op["a"] <= int(w.get("i", -1)) <= op["b"]] or [w for w in words if op["s"] - 0.01 <= w["s"] and w["e"] <= op["e"] + 0.01]
    toks = []
    for w in ws:
        t = re.sub(r"[^\w\s?!'’-]", "", str(w["t"]), flags=re.UNICODE).strip()
        if t and not H.NONSPEECH.match(str(w["t"]).strip()):
            toks.append(t)
    toks = toks[:max_words]
    if not toks:
        return None
    text = H.clean_title_text(" ".join(toks)).upper()
    return {"angle": "kutipan_kuat", "text": text, "headline": None, "emph": [], "quote": " ".join(toks), "span": [round(op["s"], 3), round(op["e"], 3)],
            "opener_id": op["id"], "consistency": H.title_consistency(text, op["text"]), "consistent_with_opener": True, "default": False}


def _align_hooks(doc: dict, words: list[dict]) -> None:
    """Re-score every hook against the line the viewer hears first, re-pick the default, and synthesise a kutipan_kuat hook when none matches (in place)."""
    H = _he()
    heard = _heard_opener(doc)
    hooks = doc["hooks"]
    if heard:
        for h in hooks:
            h["consistency"] = H.title_consistency(h["text"], heard["text"])
            h["consistent_with_opener"] = bool(h["consistency"] >= H.THRESHOLDS["consistent_min"])
    for h in hooks:
        h["default"] = False
    pick = next((h for h in hooks if h["angle"] == "kutipan_kuat" and h["consistent_with_opener"]), None) or next((h for h in hooks if h["consistent_with_opener"]), None)
    if pick is None and heard:
        syn = _synth_hook(heard, words)
        if syn:
            doc["hooks"] = hooks = [h for h in hooks if h["angle"] != "kutipan_kuat"] + [syn]
            hooks.sort(key=lambda h: H.ANGLES.index(h["angle"]))
            doc["meta"].setdefault("warnings", []).append("tidak ada judul model yang cocok dengan kalimat pertama yang terdengar: judul dibuat dari kalimat itu")
            pick = syn
    if pick is None and hooks:
        pick = hooks[0]
    if pick is not None:
        pick["default"] = True


def _opening_cache_key(pv: str, ev: str, sid: str, cs: float, ce: float, locked: bool, tid: str, tpl, timing: str, spans, whash: str, model: str) -> str:
    dcfg = (tpl or {}).get("director", {})
    cfg = {k: dcfg.get(k) for k in ("engine", "teaser_margin", "teaser_payoff_max_s", "move_start_window_s", "hook_max_words", "headline_max_words",
                                    "persona", "hook_prompt")}
    cfg["intro"] = ((tpl or {}).get("intro") or {}).get("mode")
    blob = json.dumps([pv, ev, sid, round(cs, 2), round(ce, 2), locked, tid, cfg, timing, spans, whash, model], sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]


def direct_opening(candidate: dict, words: list[dict], *, source_id: str = "", template=None, range_locked: bool | None = None,
                   exclude_examples_source: str | None = None, segments: list | None = None, speakers=None, singing_spans=None,
                   use_cache: bool = True, progress=_noop, caption_words=None, glossary: dict | None = None, judge_titles: bool = True) -> dict:
    """ONE model call (tag `opening_v2`) -> director document with openers (rubric), decision, 4 hooks; `beats` and `fx` are empty until plan_edit.

    candidate: needs source_start / source_end (plus optional title, transcript_path, ai.punchline_s, range_locked, singing).  words: ai_director.load_words.
    range_locked: None = candidate["range_locked"].  segments: the RAW transcript-segments list (for the VTT/interpolated timing check; loaded from
    candidate["transcript_path"] / sources/<id>/ when None).  exclude_examples_source: hide few-shot examples of that source (blind tests).
    The document is cached per (source, range, template, timing, examples version, model): a second call costs nothing and returns the same JSON.
    Kualitas WP4: caption_words (caption_asr words with `ragu`, source seconds) and glossary (None = glossary.load(source)) feed the title rules; the
    chosen title passed hook_engine.validate_title + the second-LLM judge (`meta.title_check`; judge_titles=False = rules only), thumbs-down examples of
    feedback_store go into the prompt (max 10).
    Raises DirectorError (call failed, still invalid after the single retry, or transcript too thin); the caller then uses the v1 path."""
    H = _he()
    sid = source_id or (candidate.get("ai") or {}).get("source_id", "")
    cs, ce = float(candidate["source_start"]), float(candidate["source_end"])
    locked = bool(candidate.get("range_locked")) if range_locked is None else bool(range_locked)
    tpl = _tpl(template)
    tid = _tid(template)
    ww = [w for w in words if w["e"] >= cs - 20.0 and w["s"] <= ce + 20.0]
    cw = clip_words(words, cs, ce)
    if not cw or len(cw) / max(ce - cs, 1.0) < MIN_WORDS_PER_S:
        raise DirectorError("no_transcript: transkrip terlalu jarang untuk menilai pembuka")
    segs = segments if segments is not None else _segments_for(candidate, sid)
    timing = H.timing_quality(ww, H.transcript_meta(segs, cs, ce) if segs else None)
    spans = _spans_of(candidate, singing_spans)
    spk = speakers if speakers is not None else _speakers_for(sid)
    units = H.build_units(words, cs, ce, speakers=spk)
    cs_u, skipped = _skip_leading_fragment(units, cs, locked)
    if cs_u != cs:                                 # a cut-off tail of the previous sentence ("ya.") is not an opening line: units restart after it
        units = H.build_units(words, cs_u, ce, speakers=spk)
        cw = clip_words(words, cs_u, ce)
    if not any(u["pos"] == "FIRST" for u in units):
        raise DirectorError("no_transcript: tidak ada kalimat pertama di rentang klip")
    examples = H.examples_block(exclude_source=exclude_examples_source)
    ev = H.examples_version(exclude_source=exclude_examples_source)
    ragu_w = _ragu_words(caption_words, ww, cs_u, ce)
    gl = glossary if glossary is not None else _glossary_for(sid)
    first_txt = " ".join(u["text"] for u in units if u["pos"] in ("FIRST", "IN"))[:300]
    neg = _negative_block([({"item_kind": "title", "words": first_txt}, MAX_NEGATIVE_EXAMPLES)], exclude_source=exclude_examples_source)
    system = OPENING_SYSTEM.replace("{EXAMPLES}", examples or "(none yet)") + (("\n\n" + neg) if neg else "") + _tpl_frag(template, "hook")
    user = _opening_user(candidate, cs_u, ce, tid, timing, locked, H.units_prompt(units), spans, sid, ragu_w,
                         names=H.spoken_person_names(gl, cw))
    ev_key = ev + "-" + hashlib.sha1(json.dumps([H.TITLE_RULES_VERSION, neg, _ragu_tokens(ragu_w), (gl or {}).get("version"), bool(judge_titles)],
                                                  ensure_ascii=False, default=str).encode("utf-8")).hexdigest()[:8]
    ck = _opening_cache_key(PROMPT_VERSION_V2, ev_key, sid, cs, ce, locked, tid, tpl, timing, spans, words_hash(ww), _text_model())
    cp = _cache_path(sid, f"director_v2-{ck}")
    if use_cache and cp.is_file():
        try:
            doc = json.loads(cp.read_text(encoding="utf-8"))
            doc.setdefault("meta", {})["cached"] = True
            return doc
        except (OSError, ValueError):
            pass
    banned, emoji_rx = _banned_and_emoji(tid)
    laughs_src = _laughs_for(sid, cs_u - 20.0, ce, ww)           # audible laughs for the rubric items tawa / payoff (None = no audio, items left out)
    progress(10, "director v2: nilai kalimat pembuka")

    def build(raw, final):
        if not isinstance(raw, dict) or not isinstance(raw.get("openers"), list) or not raw["openers"]:
            return None, ["openers: harus berupa daftar tidak kosong"]
        openers, odrops = H.validate_opening_raw(raw, units, words, timing=timing, singing_spans=spans, range_locked=locked, laughs=laughs_src)
        if not [o for o in openers if o.get("ineligible_reason") != "unscored"]:
            return None, ["openers: tidak ada opener valid (" + "; ".join(d["why"] for d in odrops[:3]) + ")"]
        hooks, hdrops = H.validate_hooks_v2(raw.get("hooks"), cw, openers, tpl=tpl, banned=banned, emoji_rx=emoji_rx, units=units, glossary=gl,
                                            ragu_tokens=_ragu_tokens(ragu_w), pre_cut=[str(w["t"]) for w in ww if w["s"] < cs_u - 0.03 and w["e"] > cs_u - 4.0])
        if not hooks and not final:
            return None, ["hooks: tidak ada hook valid (" + "; ".join(d["why"] for d in hdrops[:4]) + ")"]
        rec = raw.get("recommend") if isinstance(raw.get("recommend"), dict) else {}
        dec = H.decide_opening(openers, clip_start=cs_u, clip_end=ce, range_locked=locked, tpl=tpl, singing_spans=spans, timing=timing, words=ww,
                               model_hint=str(rec.get("why", "") or "") or None)
        if dec["mode"] != "move_start":
            first = _opener({"openers": openers}, dec.get("first_id"))
            dec["start_s"] = _transcript_start(first["s"], cs, locked) if first else round(cs_u, 3)
        drops = [{"what": d["what"], "why": d["why"]} for d in odrops + hdrops]
        doc = {"version": 2,
               "clip": {"source_id": sid, "start_s": dec["start_s"], "end_s": round(ce, 3), "orig_start_s": round(cs, 3), "range_locked": locked,
                        "template": tid, "singing": bool(spans), "lang": "id"},
               "openers": openers, "decision": dec, "hooks": hooks, "beats": [], "fx": {"sfx": [], "vfx": [], "zoom_points": [], "report": []},
               "drops": drops,
               "meta": {"prompt_version": PROMPT_VERSION_V2, "examples_version": ev, "timing_quality": timing, "brain": "llm", "warnings": []}}
        if timing != "whisper":
            doc["meta"]["warnings"].append(f"timing {timing}: awal diverifikasi start_trim saat render")
        if skipped:
            doc["meta"]["warnings"].append(f"awal klip memotong kalimat sebelumnya ('{skipped}'): dilewati")
        _align_hooks(doc, words)
        errs = H.validate_director(doc, ww, {"tpl": tpl, "singing_spans": spans})
        return (None, errs) if errs else (doc, [])

    doc, metas = _ask_validated("opening_v2", system, user, build, source_id=sid, max_tokens=3000, temperature=0.3, use_cache=use_cache)
    progress(60, "director v2: juri judul")
    try:                                                   # KUALITAS: the title must be clear without watching (rules + second-LLM judge + fallbacks)
        _finalize_title(doc, ww, sid=sid, glossary=gl, ragu_words=ragu_w, use_cache=use_cache, use_judge=bool(judge_titles))
    except Exception as exc:  # noqa: BLE001 - a title-check bug must never block the clip
        doc["meta"].setdefault("warnings", []).append(f"pemeriksaan judul gagal: {type(exc).__name__}")
        doc["meta"]["title_check"] = {"ok": False, "text": (doc["hooks"][0]["text"] if doc["hooks"] else ""), "codes": [], "mode": "skipped",
                                      "why": "pemeriksaan judul gagal", "step": "none", "rejected": []}
    errs2 = H.validate_director(doc, ww, {"tpl": tpl, "singing_spans": spans})
    if errs2:
        raise DirectorError("opening_v2: dokumen tidak valid setelah pemeriksaan judul: " + "; ".join(errs2[:3])[:300])
    doc["meta"]["sentence_complete"] = _first_sentence_plan(doc, ww)
    costs = [m.get("cost") for m in metas if isinstance(m.get("cost"), (int, float))]
    doc["meta"].update({"models": [m["model"] for m in metas if m.get("model")][-1:], "cost_usd": round(sum(costs), 6) if costs else None,
                        "latency_s": round(sum(float(m.get("latency_s") or 0) for m in metas), 1), "attempts": len(metas), "cached": False})
    try:
        cp.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass
    return doc


def apply_opening(candidate: dict, director: dict, words: list[dict], *, sdir=None, source_mp4=None, template=None, title_source: str = "ai",
                  log=print) -> tuple[dict, dict]:
    """Fix the clip START from the director's decision (render time).  Returns (candidate copy with the final source_start, opening dict for plan["opening"]).
    UPDATES `director` IN PLACE: clip.start_s and decision.start_s follow the final start; with a non-whisper transcript and a teaser, the teaser sentence
    must be found in the audio (start_trim, `verified_ids`) or the decision is redone and becomes none/low_confidence.
    Start: the first word of the opening line - 0.08 s.  With `source_mp4`, start_trim.refine_start (Whisper 7 s + energy onset) confirms the word and
    sets the cut (method "whisper"); without it the transcript start is kept (method "transcript").  A locked range moves forward only, <= 1.5 s."""
    H = _he()
    cand = dict(candidate)
    clip, dec = director["clip"], director["decision"]
    cs0 = float(candidate["source_start"])
    ce = float(clip["end_s"])
    locked = bool(clip.get("range_locked"))
    timing = (director.get("meta") or {}).get("timing_quality", "vtt")
    anchor = _start_opener(director)
    start = float(dec["start_s"])
    method, verified, warns, first_word = "transcript", None, [], None
    onset_s, onset_src = None, None                    # the energy onset of the opener's first word (render needs it to make that word the first caption)
    mp4 = Path(source_mp4) if source_mp4 else None
    if anchor:
        aw = [w for w in words if anchor["a"] <= int(w.get("i", -1)) <= anchor["b"]]
        first_word = str(aw[0]["t"]).strip() if aw else None
    verified_ids: set[str] = set()

    def _refine(op: dict, *, lock: bool):
        import start_trim as ST
        fw = next((str(w["t"]).strip() for w in words if op["a"] <= int(w.get("i", -1)) <= op["b"]), None)
        pick = ST.refine_start(mp4, float(op["s"]), hint=fw, locked=lock, range_start=cs0 if lock else None, range_end=ce if lock else None,
                               vtt_words=[w for w in words if op["s"] - 4.0 <= w["s"] <= op["s"] + 3.0], cache_dir=Path(sdir or CACHE) / "start_trim", log=log)
        ok = bool(pick.onset_src in ("whisper", "energy", "vtt") and pick.first_word and fw and ST.same_first_word(pick.first_word, fw))
        return pick, ok

    if anchor and mp4 is not None and mp4.is_file():
        try:
            pick, ok = _refine(anchor, lock=locked)
            onset_s, onset_src = pick.onset_s, pick.onset_src
            if pick.onset_src != "none":
                start, method = float(pick.start_s), "whisper"
            verified = ok
            if ok:
                verified_ids.add(anchor["id"])
            warns += [str(x) for x in (pick.warnings or [])]
            if dec["mode"] == "teaser" and timing != "whisper" and dec.get("best_id"):
                t_op = _opener(director, dec["best_id"])
                if t_op is not None:
                    _p2, ok2 = _refine(t_op, lock=False)
                    if ok2:
                        verified_ids.add(t_op["id"])
        except Exception as exc:  # noqa: BLE001 - never block a render on the trim
            warns.append(f"start_trim gagal: {type(exc).__name__}")
    if locked:
        start = min(start, cs0 + LOCKED_ADVANCE_MAX_S)
    start = round(max(0.0, min(start, ce - 1.0)), 3)
    if anchor and anchor.get("starts_mid_unit") and not verified and timing != "whisper":
        warns.append("awal kalimat di tengah unit belum terverifikasi di audio")
    if mp4 is not None and mp4.is_file() and dec["mode"] == "teaser" and timing != "whisper" and dec.get("rule") != "story4":
        ww = [w for w in words if w["e"] >= cs0 - 20.0 and w["s"] <= ce + 20.0]
        new = H.decide_opening(director["openers"], clip_start=start, clip_end=ce, range_locked=locked, tpl=_tpl(template),
                               singing_spans=_spans_of(candidate, None), timing=timing, words=ww, verified_ids=verified_ids,
                               model_hint=dec.get("model_hint"))
        if (new["mode"], new["rule"]) != (dec["mode"], dec["rule"]):
            warns.append(f"keputusan pembuka diturunkan saat render: {new['rule']}")
            director["decision"] = dec = new
            director.setdefault("meta", {}).setdefault("warnings", []).append("keputusan diubah saat render: " + new["reason"])
    dec["start_s"] = start
    clip["start_s"] = start
    cand["source_start"] = start
    cand["orig_source_start"] = cs0
    t_op = _opener(director, (dec.get("teaser") or {}).get("opener_id")) if dec.get("teaser") else None
    opening = {"mode": dec["mode"], "rule": dec["rule"], "reason": dec["reason"], "confidence": dec.get("confidence"), "start_s": start, "orig_start_s": round(cs0, 3),
               "moved": abs(start - cs0) > 0.005, "method": method, "first_word": first_word, "verified": verified, "timing_quality": timing,
               "onset_s": onset_s, "onset_src": onset_src,
               "anchor_opener_id": anchor["id"] if anchor else None, "anchor_text": anchor["text"] if anchor else None,
               "teaser_opener_id": t_op["id"] if t_op else None, "teaser_text": t_op["text"] if t_op else None,
               "title_source": title_source, "warnings": warns}
    log(f"[opening] {dec['mode']} ({dec['rule']}): start {cs0:.2f} -> {start:.2f} via {method}")
    return cand, opening


def pick_title(director: dict | None, *, owner_title: str | None = None) -> dict:
    """The top title and whether it matches the line the viewer hears first.  Owner title wins (source "owner", consistency still reported so a
    gate can WARN); otherwise the default hook of the director (<= 6 words, built from the heard line).  Never raises."""
    H = _he()
    heard = _heard_opener(director) if director else None
    if owner_title and str(owner_title).strip():
        t = " ".join(str(owner_title).split())
        cons = H.title_consistency(t, heard["text"]) if heard else None
        return {"text": t, "source": "owner", "consistent": (cons >= H.THRESHOLDS["consistent_min"]) if cons is not None else None, "angle": None}
    hooks = (director or {}).get("hooks") or []
    h = next((x for x in hooks if x.get("default")), hooks[0] if hooks else None)
    if h is None:
        return {"text": "", "source": "none", "consistent": None, "angle": None}
    tc = ((director or {}).get("meta") or {}).get("title_check")
    return {"text": h["text"], "source": "director", "consistent": bool(h.get("consistent_with_opener")), "angle": h["angle"],
            "clear": (bool(tc.get("ok")) if tc else None), "check": tc}


def _ordered_hooks(doc: dict) -> list[dict]:
    hs = list(doc.get("hooks") or [])
    return sorted(hs, key=lambda h: 0 if h.get("default") else 1)


def _teaser_of(doc: dict, no_teaser: bool) -> dict | None:
    dec = doc["decision"]
    if dec["mode"] != "teaser" or not dec.get("teaser") or no_teaser:
        return None
    op = _opener(doc, dec["teaser"]["opener_id"]) or {}
    d = next((h for h in doc.get("hooks", []) if h.get("default")), None) or {}
    return {**dec["teaser"], "text": op.get("text"), "headline": d.get("headline"), "emph": d.get("emph") or []}


def _story_teaser_text(teaser: dict | None, story: dict | None) -> dict | None:
    """The text of a story teaser is what the story plays (its own sentence), not the text of whichever rubric opener overlaps it."""
    if teaser and story and (story.get("teaser") or {}).get("text"):
        teaser = dict(teaser, text=story["teaser"]["text"])
    return teaser


def _pattern_interrupt(plan: dict) -> list[dict]:
    """Effects of the hook beat inside the first second of the clip (the pattern interrupt)."""
    s = float(plan["start_s"])
    return [{"kind": "sfx", **x} for x in plan.get("sfx", []) if float(x["t"]) - s <= 1.0 and not x.get("pinned")] \
        + [{"kind": "vfx", **x} for x in plan.get("vfx", []) if float(x["t"]) - s <= 1.0 and x.get("beat_role") == "hook"]


def _direct_v1(candidate, words, hook, *, sid, template, duration, allow_meme_laugh, allow_meme_sfx, progress, why: str, error: str | None) -> dict:
    """The old path: plan_edit v1 + hook_options.  Used when the template says v1 or v2 failed."""
    out = {"engine": "v1", "ok": True, "fallback": error is not None, "director": None, "decision": None, "teaser": None, "beats": [], "hooks": [],
           "title": {"text": hook or "", "source": "owner" if hook else "none", "consistent": None, "angle": None}, "opening": None, "cand": dict(candidate),
           "pattern_interrupt": [], "plan": None, "cost_usd": None, "error": error, "reason": why, "warnings": []}
    try:
        if not hook:
            hs = hook_options(candidate, words, 4, source_id=sid, template=template).get("hooks", [])
            out["hooks"] = hs
            if hs:
                out["title"] = {"text": hs[0]["text"], "source": "director", "consistent": None, "angle": hs[0].get("angle")}
    except Exception as exc:  # noqa: BLE001
        out["warnings"].append(f"hook_options gagal: {type(exc).__name__}")
    hook_text = hook or out["title"]["text"] or None
    out["plan"] = plan_edit(candidate, words, hook_text, duration=duration, source_id=sid, progress=progress, allow_meme_laugh=allow_meme_laugh,
                            allow_meme_sfx=allow_meme_sfx, template=template)
    return out


def direct_clip(candidate: dict, words: list[dict], hook: str | None = None, *, source_id: str = "", template=None, duration: float | None = None,
                range_locked: bool | None = None, no_teaser: bool = False, source_mp4=None, sdir=None, segments: list | None = None, speakers=None,
                singing_spans=None, laughs=None, title_source: str = "ai", exclude_examples_source: str | None = None, allow_meme_laugh: bool = False,
                allow_meme_sfx: bool = False, use_cache: bool = True, progress=_noop, log=print, caption_words=None, glossary: dict | None = None,
                judge_titles: bool = True, story: dict | None = None) -> dict:
    """THE entry point for auto_clip: opening decision + final start + beat sheet + SFX/VFX/zoom plan in one call.  Never raises for model problems.

    story (Story4, the composer's doc after story_resnap + story_recheck): the candidate range IS the story range (locked).  The opening document still comes from
    direct_opening (rubric, hooks, gate data), but its decision is replaced by the story's teaser (rule `story4`), plan_edit makes NO `plan_v2` call (beats / keywords /
    cuts come from the story) and plan["cuts"] / plan["story"] / plan["end_sting"] are set.  The story title is used when no owner title is given and it passes check_clip_title.

    hook: an owner title (kept as the title, `title.source == "owner"`); None = the director's default hook.  no_teaser: the owner switched the teaser off.
    source_mp4 / sdir: when given, start_trim confirms the start in the audio.  laughs: [(s, e)] laugh spans (source seconds) for beat_fx.
    Returns a dict:
      engine       "v2" | "v1" (v1 = template engine v1, or v2 failed: then `fallback` True and `error` says why)
      ok           True when `plan` exists
      director     the full director document (validates against schema/director_v2.schema.json), None on v1
      plan         plan_edit result: start_s/end_s, beats, sfx, vfx, zoom_points, fx_report, keywords, stickers, ... (feed it to the renderer)
      cand         candidate copy with the FINAL source_start (use it instead of the input candidate)
      opening      apply_opening dict (mode, rule, reason, start_s, orig_start_s, method, verified, warnings) for plan["opening"]
      decision     director["decision"] (mode none|move_start|teaser, rule, reason, start_s, teaser, confidence, model_hint)
      teaser       None, or {from_s, to_s, opener_id, kind, text, headline, emph} to play first (None when no_teaser)
      hooks        4 hooks, default first: {angle, text, headline, emph, quote, span, consistent_with_opener, default}
      title        {text, source: owner|director|none, consistent, angle}: the top title; text <= 6 words and matches the line heard first
      beats        validated beat sheet (source seconds)
      pattern_interrupt  fx items of the hook beat inside the first second (no sound with a teaser)
      title_check  Kualitas WP4: {ok, text, codes, mode llm|heuristic|skipped, why, step hook_list|retry|deterministic|none, rejected, judge}; ok False =
                   gate hook.title_clear FAIL (NEEDS_REVIEW, not to be handed over).  Also in director["meta"]["title_check"] and opening["title_check"]
      sentence_complete  {ok, reason, detail, first_sentence_end_s, where teaser|clip, first_sentence {s, e, text, protect [s, e]}} in SOURCE seconds,
                   planning level (no cuts known yet): the pipeline puts `protect` into v2_plan_cuts and the gate re-checks with real cuts
                   (hook_engine.sentence_complete).  Also in opening["sentence_complete"] / opening["protect"]
      cost_usd, warnings, error, reason
    caption_words: caption_asr words ({t, s, e, ragu}, source seconds): `ragu` words never end up in a title or a beat.  glossary: None = glossary.load(source).
    judge_titles False: title rules only (no second-LLM judge; a dangling 'yang/terus/...' title then fails)."""
    sid = source_id or (candidate.get("ai") or {}).get("source_id", "")
    if engine_of(template) != "v2":
        return _direct_v1(candidate, words, hook, sid=sid, template=template, duration=duration, allow_meme_laugh=allow_meme_laugh,
                          allow_meme_sfx=allow_meme_sfx, progress=progress, why="template engine v1", error=None)
    H = _he()
    try:
        doc = direct_opening(candidate, words, source_id=sid, template=template, range_locked=range_locked, exclude_examples_source=exclude_examples_source,
                             segments=segments, speakers=speakers, singing_spans=singing_spans, use_cache=use_cache, progress=progress,
                             caption_words=caption_words, glossary=glossary, judge_titles=judge_titles)
        doc = copy.deepcopy(doc)
        cand_r, opening = apply_opening(candidate, doc, words, sdir=sdir, source_mp4=source_mp4, template=template, title_source=title_source, log=log)
        cand_r["no_teaser"] = bool(no_teaser or candidate.get("no_teaser"))
        if doc["clip"]["range_locked"]:
            cand_r["range_locked"] = True
        owner = pick_title(doc, owner_title=hook) if hook else None
        st_title, st_check = None, None
        if story:
            doc["decision"] = story_decision(story, doc)
            doc["clip"]["start_s"] = doc["decision"]["start_s"]
            doc["meta"].setdefault("warnings", []).append("cerita 4 bagian: keputusan pembuka = teaser cerita (" + str(story.get("mode")) + ")")
            sttext = " ".join(str(((story.get("title") or {}).get("text")) or "").upper().split()[:6])
            if sttext and not owner:
                try:
                    st_check = check_clip_title(sttext, words, float(candidate["source_start"]), float(candidate["source_end"]), source_id=sid, caption_words=caption_words,
                                                glossary=glossary, source="ai", teaser=doc["decision"].get("teaser") if doc["decision"].get("mode") == "teaser" else None,
                                                use_judge=judge_titles, use_cache=use_cache)
                except Exception:  # noqa: BLE001 - the story title falls back to the Director's own
                    st_check = None
                if st_check is not None and st_check.get("ok"):
                    st_title = {"text": sttext, "source": "director", "consistent": None, "angle": "story"}
        title = owner or st_title or pick_title(doc)
        spk = speakers if speakers is not None else _speakers_for(sid)
        plan = plan_edit(cand_r, words, title["text"] or None, duration=duration, source_id=sid, progress=progress, allow_meme_laugh=allow_meme_laugh,
                         allow_meme_sfx=allow_meme_sfx, template=template, director=doc, speakers=spk, laughs=laughs or (), caption_words=caption_words, story=story)
        cs, ce = float(plan["start_s"]), float(plan["end_s"])
        doc["clip"]["start_s"] = doc["decision"]["start_s"] = round(cs, 3)
        doc["clip"]["end_s"] = round(ce, 3)
        if story:                                          # Kotak run: a story beat whose quote the aligned words do not carry (the story was made on caption text) is dropped, the story is NOT
            bad = []
            for b in plan.get("beats", []):
                near = [w for w in words if w["e"] > b["t"] - 0.3 and w["s"] < b["end"] + 0.3]
                if near and not quote_in(str(b.get("words") or ""), near):
                    bad.append(b)
            if bad:
                ids = {b["id"] for b in bad}
                plan["beats"] = [x for x in plan.get("beats", []) if x.get("id") not in ids]
                for key in ("sfx", "vfx"):
                    plan[key] = [x for x in plan.get(key, []) if x.get("beat_id") not in ids]
                plan["fx_report"] = [x for x in plan.get("fx_report", []) if x.get("beat_id") not in ids]
                for b in bad:
                    plan.setdefault("fx_report", []).append({"what": "beat", "why": f"beat {b['id']} '{b.get('words')}' dibuang: kata tidak diucapkan di waktunya (kata ter-align)"})
                log(f"[director v2] {len(bad)} beat cerita dibuang (kata tidak cocok dengan suara): " + ", ".join(str(b.get("words")) for b in bad))
        doc["beats"] = plan.get("beats", [])
        doc["fx"] = {"sfx": plan.get("sfx", []), "vfx": [{k: v for k, v in x.items() if k in _FX_VFX_KEYS} for x in plan.get("vfx", [])],
                     "zoom_points": plan.get("zoom_points", []), "report": [x for x in plan.get("fx_report", []) if "beat_id" in x]}
        for x in plan.get("fx_report", []):
            if "beat_id" not in x:
                doc["drops"].append({"what": x.get("what", "beat"), "why": x.get("why", "")})
        ww = [w for w in words if w["e"] >= cs - 20.0 and w["s"] <= ce + 20.0]
        errs = H.validate_director(doc, ww, {"tpl": _tpl(template), "singing_spans": _spans_of(candidate, singing_spans)})
        if errs:
            raise DirectorError("final document invalid: " + "; ".join(errs[:3])[:300])
        sc = _first_sentence_plan(doc, ww, no_teaser=bool(cand_r["no_teaser"]))
        doc["meta"]["sentence_complete"] = sc
        if owner:                                          # the owner's title is kept, but flagged (warn) when it is not clear
            oc = check_clip_title(title["text"], words, float(doc["decision"]["start_s"]), ce, source_id=sid, caption_words=caption_words, glossary=glossary,
                                  source="owner", teaser=doc["decision"].get("teaser") if doc["decision"].get("mode") == "teaser" else None,
                                  use_judge=judge_titles, use_cache=use_cache)
            tcheck = {**_compact_check(oc), "level": oc["level"], "text": title["text"]}
            title["clear"] = oc["level"] == "ok"
        elif st_title is not None:
            tcheck = {**_compact_check(st_check), "level": st_check["level"], "text": title["text"]}
            title["clear"] = True
        else:
            tcheck = doc["meta"].get("title_check")
            title["clear"] = bool(tcheck and tcheck.get("ok"))
        title["check"] = tcheck
        opening["title_check"], opening["sentence_complete"], opening["protect"] = tcheck, sc, (sc.get("first_sentence") or {}).get("protect")
        pm = plan.get("_meta") or {}
        dc = doc["meta"].get("cost_usd")
        doc["meta"]["cost_usd"] = round((dc or 0) + (pm.get("cost") or 0), 6) if (dc is not None or pm.get("cost") is not None) else None
        return {"engine": "v2", "ok": True, "fallback": False, "director": doc, "plan": plan, "cand": cand_r, "opening": opening, "decision": doc["decision"],
                "teaser": _story_teaser_text(_teaser_of(doc, cand_r["no_teaser"]), story), "hooks": _ordered_hooks(doc), "title": title, "beats": doc["beats"],
                "pattern_interrupt": _pattern_interrupt(plan), "cost_usd": doc["meta"]["cost_usd"], "warnings": list(doc["meta"].get("warnings", [])),
                "error": None, "reason": None, "title_check": tcheck, "sentence_complete": sc, "story": story_compact(story) if story else None}
    except Exception as exc:  # noqa: BLE001 - the director must never block a clip
        err = f"{type(exc).__name__}: {_redact(exc)[:200]}"
        _vlog("director_v2_failed", err)
        log(f"[director v2] gagal, pakai jalur v1: {err}")
        return _direct_v1(candidate, words, hook, sid=sid, template=template, duration=duration, allow_meme_laugh=allow_meme_laugh,
                          allow_meme_sfx=allow_meme_sfx, progress=progress, why="director v2 failed", error=err)


# ---------------------------------------------------------------------------------------------------------------------------------- Story4 (WP1)
# Story composer: a RAW window (2-5 min) of the podcast -> HOOK / PREMIS / PEMBUKTIAN / PUNCHLINE + `cuts`.  The model only picks sentence
# UNITS (ids) and labels them; every second, cut, teaser span and check is computed here with the validators hook_engine / auto_clip already have.
STORY4_VERSION = "story4_v4"
STORY_SCHEMA = "story4-1"
STORY_MIN_S, STORY_MAX_S = 35.0, 120.0
STORY_LAUGH_TOKENS = ("[tertawa]", "[tawa]", "[bersorak]", "[laughter]", "[laughs]")
STORY_PARTS = ("premis", "pembuktian", "punchline")
STORY_MAX_WINDOW_S = 300.0
STORY_MERGE_GAP_S = 1.0          # kept spans closer than this are one run (the jump-cut pass handles the gap)

STORY4_SYSTEM = """You are the story editor of an Indonesian podcast-clip channel (YouTube Shorts / TikTok, vertical, 45-90 s).
You get a RAW window (2-5 minutes) of a podcast as numbered sentence units: U<n> [start-end s, speaker] text.  "(tawa)" after a unit = audible laughter there.
Your job: decide whether this window holds ONE complete comic story with the shape
  HOOK -> PREMIS -> PEMBUKTIAN -> PUNCHLINE
and, if it does, which units to KEEP (in their original order) so the story plays tight, and which stretches to DROP as detours.

Definitions (Indonesian podcast comedy):
- PREMIS: the claim or situation that starts the story, ideally as an exchange: someone claims something surprising and the other person doubts, teases or asks
  ("Ada 2PM pengen ketemu gue" / "Buat anting?" / "Serius ini").  It must be understandable without anything before it: start on the claim, never on a connective
  (jadi, nah, terus, tapi, soalnya, makanya) or a pronoun that needs context.
- PEMBUKTIAN: the part that tests or proves the premise: reading a news item / chat / screenshot aloud, showing something, a witness, a demonstration, a quiz,
  or the doubter's big reaction once the proof lands ("Anjing, bener lagi!").  Optional: when the premise is self-evident and the payoff follows directly,
  leave it out (structure story3 = HOOK -> PREMIS -> PUNCHLINE).
- PUNCHLINE: the payoff that CLOSES the topic (a twist, a deadpan answer, a fail, the funniest line), followed by the laugh.  The clip ends right after that laugh,
  before anyone starts a new sentence.  There may be an earlier smaller punchline; the LAST kept unit belongs to the final punchline.
- HOOK: a teaser of 1.5-4 s (5-12 words) played BEFORE the story: ONE complete sentence (or two short ones) copied verbatim from a KEPT unit, the strongest line
  of the story (usually the reaction in PEMBUKTIAN or the punchline), understandable on its own, not the whole joke spoiled.  If no line fits, hook = null.
- The HOOK must NOT be the final punchline sentence itself (no spoiler): prefer the doubter's reaction when the proof lands (e.g. "Anjing, bener lagi!") or the
  strangest claim of the premise.  Offer up to 3 DIFFERENT hook options in "hooks" (best first, each a verbatim quote from a KEPT unit, one whole sentence, 1.5-4 s):
  a line where a second voice reacts, a surprising claim, or a line right before a laugh.  The code scores them and picks; never invent words.
- A PEMBUKTIAN is optional.  When the window has no real proof / test / reading step, answer "story3": a normal, good answer.  Never stretch a detour into a fake proof.
- The PUNCHLINE includes the second voice's roast, joke or laugh that answers the reveal when it comes within ~25 s and is the same topic (audience / host reacting,
  "(tawa)"): do not end the clip before such a reply; end right after the laugh.  Boring neutral stretches before it are DROPs, not part of the premise.
- If the user line carries OWNER HINT, the owner says which story he means: prefer the story that matches it, but still answer "no" if it truly is not a story.
- DROP (cuts): repetition (the same fact said again), side stories and long explanations, a tangent about something else, imitations or accents that are
  hard to follow without context, the host reading out a visual we cannot show, dead air.  NEVER drop: the laugh after a punchline, the second voice's answer
  that makes an exchange, or a word the next kept unit depends on ("itu", "dia" without its referent).

Rules:
- Keep units in ORIGINAL order (no reordering).  Kept spans are contiguous runs of units: {"from":"U5","to":"U9","part":"premis|pembuktian|punchline"}.
- Total kept speech 45-90 s (min 35, max 120).  Prefer fewer, longer spans (2-8 spans); a span shorter than 2 s is choppy.
- Start the first span on the premise claim; end the last span after the final punchline's laugh.
- Every dropped stretch between two kept spans needs a reason (kind: pengulangan|detour|penjelasan_panjang|tidak_jelas|visual_pihak_ketiga|jeda|lainnya).
- Also return "highlight_keywords": 3-6 words copied verbatim from KEPT units (the caption highlights them).
- Title: the on-screen band and platform title: NAME + concrete action, CAPS, 3-6 words, every word heard in the kept units, names only as spoken
  (e.g. "2PM MINTA KETEMU CHARLY", "ALOY PERNAH NGEPELIN SATU BANDARA").  Give 3 options, best first.
- Beats: 4-10 moments in the KEPT units, each {"unit":"U12","quote":"1-6 words verbatim from that unit","role":ROLE,"mood":MOOD,"intensity":1-3,"laugh_after":bool}.
  ROLE: hook|setup|build|reveal|punchline|final_punchline|kaget|canggung|fail|transisi.  MOOD (from meaning and reaction, not keywords):
  ngakak|canggung|kaget|roasting|absurd|sok_serius|gagal|wholesome|"" (none).  Exactly one final_punchline (in the last span).
- fit = "story4" (all four parts), "story3" (no pembuktian), or "no" when the window is not one story with a payoff (a monologue, an explanation, two
  unrelated topics, a joke that needs the whole 4 minutes, no clear payoff, serious/sad content).  Be strict: "no" is a normal, good answer.

Return JSON only:
{"fit":"story4|story3|no","fit_reason":"<=30 words","confidence":0.0-1.0,
 "keep":[{"from":"U..","to":"U..","part":"premis|pembuktian|punchline","why":"<=15 words"}],
 "drops":[{"from":"U..","to":"U..","kind":"...","why":"<=15 words"}],
 "proof_kind":"bacaan_berita|bukti_ditunjukkan|saksi|tes|reaksi|none",
 "hook":{"unit":"U..","quote":"verbatim","why":"<=15 words"} | null,
 "hooks":[{"unit":"U..","quote":"verbatim","why":"<=15 words"}, ...up to 3],
 "titles":["...","...","..."],
 "highlight_keywords":["...","..."],
 "beats":[...],
 "end_reason":"<=20 words: why the clip ends here"}"""


STORY_ANSWER_SCHEMA = HERE / "schema" / "story4.schema.json"


def _story_answer_errors(raw) -> list[str]:
    """Shape of the model answer against schema/story4.schema.json (hook_engine.schema_errors).  A missing schema file never blocks."""
    if not isinstance(raw, dict):
        return ["bukan objek JSON"]
    try:
        sc = json.loads(STORY_ANSWER_SCHEMA.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return _he().schema_errors(raw, sc)


def story_cfg(template) -> dict:
    """director.structure + director.story4 of the template (defaults: off).  Never raises."""
    t = _tpl(template) or {}
    d = t.get("director") or {}
    s = d.get("story4") or {}
    tgt = s.get("target_s") or [45.0, 90.0]
    try:
        lo, hi = float(tgt[0]), float(tgt[1])
    except (TypeError, ValueError, IndexError):
        lo, hi = 45.0, 90.0
    return {"structure": str(d.get("structure", "off")), "samples": max(1, min(3, int(s.get("samples", 2)))), "pre": float(s.get("window_pre_s", 45.0)),
            "post": float(s.get("window_post_s", 180.0)), "target": (lo, hi), "teaser": str(s.get("teaser", "auto")), "min_conf": float(s.get("min_confidence", 0.7)),
            "min_s": float(d.get("min_clip_s", STORY_MIN_S)) if float(d.get("min_clip_s", STORY_MIN_S)) >= 10 else STORY_MIN_S,
            "max_s": float((t.get("ending") or {}).get("max_clip_s", STORY_MAX_S))}


def _speech_words(words):
    H = _he()
    return [w for w in words if not H.NONSPEECH.match(str(w["t"]).strip())]


def story_units(words: list[dict], w0: float, w1: float, *, speakers=None, laughs=None) -> list[dict]:
    """Sentence units over the raw window.  No `cap_units` (a 4-minute window is the point).  `laugh_after` = a laughter token or a laugh_signal span starts between the end of
    the unit and the start of the next one."""
    H = _he()
    us = H.build_units(words, w0, w1, window_s=0.0, gap_s=0.45, max_unit_s=7.0, speakers=speakers)
    us = [u for u in us if u["s"] >= w0 - 0.05 and u["e"] <= w1 + 0.05 and u["text"].strip(" .,?!")]
    marks = [float(w["s"]) for w in words if str(w["t"]).strip().lower() in STORY_LAUGH_TOKENS and w0 <= w["s"] <= w1]
    for x in laughs or ():
        try:
            marks.append(float(x["s"]) if isinstance(x, dict) else float(x[0]))
        except (KeyError, TypeError, ValueError, IndexError):
            continue
    for k, u in enumerate(us):
        nxt = us[k + 1]["s"] if k + 1 < len(us) else u["e"] + 3.0
        u["laugh_after"] = any(u["e"] - 0.3 <= t <= nxt + 0.1 for t in marks)
    return us


def story_units_text(us: list[dict]) -> str:
    def spk(u):
        return f", {u['speaker']}" if u.get("speaker") else ""
    return "\n".join(f"{u['id']} [{u['s']:.2f}-{u['e']:.2f}s{spk(u)}] {u['text']}" + (" (tawa)" if u.get("laugh_after") else "") for u in us)


def _uidx(us, uid):
    for k, u in enumerate(us):
        if u["id"] == str(uid).strip():
            return k
    return None


def _story_span_edges(us, a, b, words):
    """Kept span seconds: 0.08 s before the first word (never into the previous word), after the last word up to the next speech word - 0.05 s, at most +0.35 s, or
    through a laugh token right after (<= LAUGH_GAP_KEEP_S 3.3 s)."""
    sp = _speech_words(words)
    s0, e0 = us[a]["s"], us[b]["e"]
    prev = max((w["e"] for w in sp if w["e"] <= s0 + 0.01 and w["s"] < s0 - 0.01), default=None)
    s = s0 - 0.08 if prev is None else max(prev + 0.02, s0 - 0.08)
    nxt = min((w["s"] for w in sp if w["s"] >= e0 - 0.01 and w["s"] > s0 and w["e"] > e0 + 0.01), default=e0 + 3.0)
    e = min(e0 + 0.35, nxt - 0.05)
    if us[b].get("laugh_after"):
        lw = [w for w in words if str(w["t"]).strip().lower() in STORY_LAUGH_TOKENS and e0 - 0.3 <= w["s"] <= nxt]
        if lw:
            e = max(e, min(max(w["e"] for w in lw) + 0.2, e0 + 3.3, nxt - 0.05))
    return round(s, 3), round(max(e, e0), 3)


def _story_words_text(words, a: float, b: float, limit: int = 140) -> str:
    return " ".join(str(w["t"]).strip() for w in _speech_words(words) if w["s"] >= a - 0.01 and w["e"] <= b + 0.01)[:limit]


def _edge_times(words: list[dict], a: float, b: float) -> dict:
    """VTT time of the first / last speech word inside [a, b] (the anchors story_resnap moves onto the aligned words)."""
    ws = [w for w in _speech_words(words) if w["s"] >= a - 0.001 and w["e"] <= b + 0.02]
    if not ws:
        return {}
    H = _he()
    return {"fw_s": round(ws[0]["s"], 3), "lw_e": round(ws[-1]["e"], 3), "ftok": H._norm(str(ws[0]["t"])), "ltok": H._norm(str(ws[-1]["t"])),
            "ftoks": [H._norm(str(w["t"])) for w in ws[:3]], "ltoks": [H._norm(str(w["t"])) for w in ws[-3:]]}


def _teaser_from_quote(quote: str, kept_words: list[dict], words: list[dict]):
    """hook quote -> (teaser {from_s,to_s,dur,text} | None, note).  The quote must sit in KEPT words; the span is a whole sentence of 1.5-4 s (too long: its last sentence,
    too short: grown by whole sentences, forward first)."""
    H = _he()
    sw = _speech_words(kept_words)
    loc = H._locate(str(quote), sw)
    if loc is None:
        return None, f"hook '{quote}' tidak ketemu di kata yang disimpan"
    fw, lw = loc
    if H._norm(str(fw["t"])) in H.CONNECTIVE_START:
        return None, f"hook '{quote}' dibuka kata sambung"
    span = H.teaser_span({"s": fw["s"], "e": lw["e"]}, words)
    if span is None:
        ws_ = [w for w in _speech_words(words) if fw["s"] - 0.01 <= w["s"] and w["e"] <= lw["e"] + 0.01]
        ends = [k for k, w in enumerate(ws_[:-1]) if H.SENTENCE_END.search(str(w["t"]).strip())]
        for k in ends:
            span = H.teaser_span({"s": ws_[k + 1]["s"], "e": lw["e"]}, words)
            if span:
                break
    if span is None:
        i0 = next(k for k, w in enumerate(sw) if w is fw)
        i1 = next(k for k, w in enumerate(sw) if w is lw)

        def _sent_end(k):
            return H.SENTENCE_END.search(str(sw[k]["t"]).strip()) or (k + 1 < len(sw) and sw[k + 1]["s"] - sw[k]["e"] >= 0.45)
        for direction in ("fwd", "back"):
            a_, b_ = i0, i1
            while span is None:
                if direction == "fwd":
                    nb = b_ + 1
                    while nb < len(sw) - 1 and not _sent_end(nb):
                        nb += 1
                    if nb >= len(sw) or sw[nb]["e"] - sw[a_]["s"] > 4.0:
                        break
                    b_ = nb
                else:
                    na = a_ - 1
                    while na > 0 and not _sent_end(na - 1):
                        na -= 1
                    if na < 0 or sw[b_]["e"] - sw[na]["s"] > 4.0:
                        break
                    a_ = na
                span = H.teaser_span({"s": sw[a_]["s"], "e": sw[b_]["e"]}, words)
            if span:
                break
    if span is None:
        return None, "hook bukan 1,5-4 dtk kalimat utuh"
    return {"from_s": round(span[0], 3), "to_s": round(span[1], 3), "dur": round(span[1] - span[0], 2), "text": _story_words_text(words, span[0], span[1])}, ""


def _teaser_by_score(us: list[dict], blocks: list[dict], words: list[dict], laughs_t: list[float] | None, last_uid: str | None):
    """Code-only teaser pick (hook_engine scores `panjang` + `reaksi` + `tawa` + `payoff`, no model): the strongest whole sentence inside a kept PEMBUKTIAN / PUNCHLINE
    span that is NOT the final punchline sentence.  -> teaser dict (+ score, unit) | None."""
    H = _he()
    best = None
    for k, u in enumerate(us):
        if u["id"] == last_uid:
            continue
        blk = next((x for x in blocks if x["from_s"] - 0.1 <= u["s"] and u["e"] <= x["to_s"] + 0.1), None)
        if blk is None or not set(blk.get("parts") or [blk["part"]]) & {"pembuktian", "punchline"}:
            continue
        if len(str(u["text"]).split()) < 4 or H._norm(str(u["text"]).split()[0]) in H.CONNECTIVE_START:
            continue
        op = {"s": u["s"], "e": u["e"], "units": [u["id"]]}
        sc = {"panjang": {"score": H.length_score(u["e"] - u["s"])}, "reaksi": H.reaksi_score(op, us), "tawa": H.tawa_score(op, laughs_t),
              "payoff": H.payoff_score(op, laughs_t)}
        tot = H.total(sc)
        span = H.teaser_span({"s": u["s"], "e": u["e"]}, words)
        if span is None:
            continue
        key = (tot, min(u["e"] - u["s"], 3.0), -u["s"])
        if best is None or key > best[0]:
            best = (key, span, u, tot)
    if best is None:
        return None
    _, span, u, tot = best
    return {"from_s": round(span[0], 3), "to_s": round(span[1], 3), "dur": round(span[1] - span[0], 2), "text": _story_words_text(words, span[0], span[1]),
            "unit": u["id"], "score": tot}


HOOK_SWITCH_MARGIN = 0.5


def _score_teaser(t: dict, us: list[dict] | None, laughs_t) -> float:
    """hook_engine rubric (panjang + reaksi + tawa + payoff, code only) of a teaser span; units = the story units the span touches."""
    H = _he()
    ids = [u["id"] for u in (us or []) if u["e"] > t["from_s"] + 0.05 and u["s"] < t["to_s"] - 0.05] or ([us[0]["id"]] if us else [])
    op = {"s": t["from_s"], "e": t["to_s"], "units": ids}
    sc = {"panjang": {"score": H.length_score(t["to_s"] - t["from_s"])}, "reaksi": H.reaksi_score(op, us), "tawa": H.tawa_score(op, laughs_t), "payoff": H.payoff_score(op, laughs_t)}
    return H.total(sc)


def _pick_teaser(raw, us, blocks, kept_words, words, laughs_t, last_u, last_uid, warns: list[str]):
    """Flexible hook: the model proposes up to 3 hooks (`hooks`, plus the old single `hook`), each must sit in KEPT words as 1.5-4 s whole sentences and not be the final
    punchline; the one with the best hook_engine score wins (the model's first stays unless another scores > HOOK_SWITCH_MARGIN higher); when none survives, the code's own best sentence (`_teaser_by_score`).  -> (teaser | None, source)."""
    opts = []
    props = []
    if isinstance(raw, dict):
        if isinstance(raw.get("hook"), dict):
            props.append(raw["hook"])
        props += [h for h in (raw.get("hooks") or []) if isinstance(h, dict)]
    seen = set()
    for h in props:
        q = str(h.get("quote") or "").strip()
        if not q or q.lower() in seen:
            continue
        seen.add(q.lower())
        t, note = _teaser_from_quote(q, kept_words, words)
        if t is None:
            warns.append(note)
            continue
        if last_u is not None and t["from_s"] < last_u["e"] + 0.01 and t["to_s"] > last_u["s"] - 0.01:
            warns.append(f"hook '{q[:40]}' = kalimat punchline akhir (spoiler), dilewati")
            continue
        opts.append(dict(t, source="composer", why=h.get("why")))
    if us and not opts:                                    # the code's own best sentence only when no model option survived the checks
        cb = _teaser_by_score(us, blocks, words, laughs_t, last_uid)
        if cb is not None:
            opts.append(dict(cb, source="hook_score"))
    if not opts:
        return None, None
    for o in opts:
        o["score"] = round(_score_teaser(o, us, laughs_t), 2) if us else float(o.get("score") or 0.0)
    first = next((o for o in opts if o["source"] == "composer"), None)           # the model's first hook stays unless another option scores clearly better (> HOOK_SWITCH_MARGIN)
    top = max(opts, key=lambda o: (o["score"], o["source"] == "composer"))
    best = first if (first is not None and top["score"] <= first["score"] + HOOK_SWITCH_MARGIN) else top
    uniq = []
    for o in sorted(opts, key=lambda o: -o["score"]):
        if all(abs(o["from_s"] - x["from_s"]) > 0.5 for x in uniq):
            uniq.append(o)
    best = dict(best, options=[{"text": o["text"], "from_s": o["from_s"], "to_s": o["to_s"], "score": o["score"], "source": o["source"]} for o in uniq[:4]])
    return best, best["source"]


def story_check(raw: dict, us: list[dict], words: list[dict], *, sid: str = "", tpl=None, laughs=None, caption_words=None, glossary=None, teaser_mode: str | None = None) -> dict:
    """PURE (no model).  Model answer `raw` + units -> story doc (schema story4-1).  status: ok | invalid (errors, the caller may retry once) | fallback (model says no / serious)."""
    H = _he()
    cfg = story_cfg(tpl)
    errors: list[str] = []
    warns: list[str] = []
    fit = str(raw.get("fit", "")).strip().lower() if isinstance(raw, dict) else ""
    serrs = _story_answer_errors(raw)
    if serrs:
        return {"schema": STORY_SCHEMA, "version": STORY4_VERSION, "status": "invalid", "mode": "none", "fit": fit, "errors": ["jawaban model: " + e for e in serrs[:6]], "warnings": [],
                "segments": [], "cuts": [], "teaser": None, "owner_edits": [], "timing": "vtt", "fallback_reason": None}
    try:
        mconf = float(raw.get("confidence")) if isinstance(raw, dict) and raw.get("confidence") is not None else None
    except (TypeError, ValueError):
        mconf = None
    doc = {"schema": STORY_SCHEMA, "version": STORY4_VERSION, "status": "invalid", "mode": "none", "fit": fit, "fit_reason": (raw or {}).get("fit_reason") if isinstance(raw, dict) else None,
           "model_confidence": mconf, "fallback_reason": None, "timing": "vtt", "errors": errors, "warnings": warns, "proof_kind": (raw or {}).get("proof_kind"),
           "end_reason": (raw or {}).get("end_reason"), "owner_edits": []}
    if fit not in ("story4", "story3"):
        doc.update(status="fallback", fallback_reason=f"model: fit={fit or '?'} ({doc['fit_reason']})")
        return doc
    spans = []
    for k in raw.get("keep") or []:
        a, b = _uidx(us, k.get("from")), _uidx(us, k.get("to"))
        part = str(k.get("part", "")).lower()
        if a is None or b is None or b < a:
            errors.append(f"keep {k.get('from')}-{k.get('to')}: unit tidak ada / terbalik")
            continue
        if part not in STORY_PARTS:
            errors.append(f"keep {k.get('from')}: part '{part}' tidak dikenal")
            continue
        s, e = _story_span_edges(us, a, b, words)
        spans.append({"a": a, "b": b, "from_u": us[a]["id"], "to_u": us[b]["id"], "part": part, "from_s": s, "to_s": e, "why": k.get("why")})
    spans.sort(key=lambda x: x["a"])
    for p, q in zip(spans, spans[1:]):
        if q["a"] <= p["b"]:
            errors.append(f"span {q['from_u']} tumpang tindih dengan {p['from_u']}-{p['to_u']}")
    order = {"premis": 0, "pembuktian": 1, "punchline": 2}
    seq = [order[x["part"]] for x in spans]
    if seq != sorted(seq):
        errors.append("urutan bagian bukan premis -> pembuktian -> punchline")
    parts = {x["part"] for x in spans}
    if "premis" not in parts or "punchline" not in parts:
        errors.append("premis dan punchline wajib ada")
    if fit == "story4" and "pembuktian" not in parts:
        errors.append("fit story4 tanpa pembuktian (pakai story3)")
    if not spans:
        errors.append("tidak ada span")
        doc.update(errors=errors)
        return doc
    # touching spans (gap < 1 s) form one run; the parts stay visible in `segments`, the cuts only exist between runs
    for p, q in zip(spans, spans[1:]):
        if 0 <= q["from_s"] - p["to_s"] < STORY_MERGE_GAP_S:
            p["to_s"] = q["from_s"]
    blocks: list[dict] = []
    for x in spans:
        if blocks and x["from_s"] - blocks[-1]["to_s"] < 1e-6:
            blocks[-1]["to_s"], blocks[-1]["b"], blocks[-1]["to_u"] = x["to_s"], x["b"], x["to_u"]
            blocks[-1]["parts"].append(x["part"])
        else:
            blocks.append(dict(x, parts=[x["part"]]))
    for x in blocks:
        if x["to_s"] - x["from_s"] < 2.0:
            warns.append(f"span {x['from_u']}-{x['to_u']} pendek ({x['to_s'] - x['from_s']:.1f} dtk), terasa patah-patah")
    # "move_past_connective": a connective first word is skipped when the next word starts <= 0.3 s after it ("Makanya ada 2PM itu" -> "Ada 2PM itu")
    sp_all = _speech_words(words)
    fw0 = next((w for w in sp_all if w["s"] >= blocks[0]["from_s"] - 0.001), None)
    if fw0 is not None and H._norm(str(fw0["t"])) in H.CONNECTIVE_START:
        nw = next((w for w in sp_all if w["s"] > fw0["s"] + 0.001), None)
        if nw is not None and nw["s"] - fw0["e"] <= 0.3 and nw["s"] < blocks[0]["to_s"] - 1.0:
            ns = round(max(fw0["e"] + 0.02, nw["s"] - 0.08), 3)
            blocks[0]["from_s"] = ns
            spans[0]["from_s"] = ns
            doc["opening_rule"] = "move_past_connective"
    return _story_finish(doc, spans, blocks, raw, us, words, sid=sid, tpl=tpl, laughs=laughs, caption_words=caption_words, glossary=glossary, teaser_mode=teaser_mode)


def _story_finish(doc: dict, spans: list[dict], blocks: list[dict], raw: dict | None, us: list[dict] | None, words: list[dict], *, sid: str, tpl, laughs=None,
                  caption_words=None, glossary=None, teaser_mode: str | None = None, teaser_keep: dict | None = None) -> dict:
    """Checks 2.4 3-10 on the kept spans: cuts, duration, first / last sentence, teaser, title, beats.  Shared by story_check (model answer) and story_recheck (owner edit /
    re-snap on aligned words, `raw` None and teaser_keep given)."""
    import auto_clip as AC
    H = _he()
    cfg = story_cfg(tpl)
    errors, warns = doc["errors"], doc["warnings"]
    rs, re_ = blocks[0]["from_s"], blocks[-1]["to_s"]
    cuts_raw = [[p["to_s"], q["from_s"]] for p, q in zip(blocks, blocks[1:])]
    cuts, cut_rej = AC.validate_ext_cuts(cuts_raw, rs, re_)
    errors += [f"cut {r['cut']}: {r['why']}" for r in cut_rej]
    drops = (raw or {}).get("drops") or [] if isinstance(raw, dict) else []
    old_cuts = doc.get("cuts") or []
    cut_rows = []
    for c in cuts:
        d = None
        for dd in drops:
            ia, ib = _uidx(us or [], dd.get("from")), _uidx(us or [], dd.get("to"))
            if ia is not None and us[ia]["s"] < c[1] and us[ib if ib is not None else ia]["e"] > c[0]:
                d = dd
                break
        prev = next((x for x in old_cuts if abs(x["from_s"] - c[0]) < 1.5 and abs(x["to_s"] - c[1]) < 1.5), None) if not d else None
        cut_rows.append({"from_s": c[0], "to_s": c[1], "dur": round(c[1] - c[0], 2), "kind": (d or prev or {}).get("kind", "tidak_dipilih"),
                         "why": (d or prev or {}).get("why", "tidak dipilih model")})
    kept_s = round(sum(x["to_s"] - x["from_s"] for x in blocks), 2)
    kept_words = [w for w in words if any(x["from_s"] - 0.02 <= w["s"] and w["e"] <= x["to_s"] + 0.02 for x in blocks)]
    kept_text = " ".join(str(w["t"]) for w in _speech_words(kept_words))
    if _SERIOUS_RE.search(kept_text):
        doc.update(status="fallback", fallback_reason="isi serius (duka / kecelakaan / sakit): tidak dijadikan cerita komedi")
        return doc
    # teaser
    tz_mode = teaser_mode or cfg["teaser"]
    laughs_t = H._laugh_starts(laughs, words)
    last_u = us[blocks[-1]["b"]] if (us and blocks[-1].get("b") is not None and blocks[-1]["b"] < len(us)) else None
    last_uid = last_u["id"] if last_u else None
    teaser, tsrc = None, None
    if tz_mode != "off":
        if teaser_keep:
            teaser, tsrc = teaser_keep, teaser_keep.get("source", "composer")
        else:
            teaser, tsrc = _pick_teaser(raw, us, blocks, kept_words, words, laughs_t, last_u, last_uid, warns)
            if teaser is None:
                warns.append("tidak ada kalimat teaser yang cocok: tanpa teaser")
        if teaser is not None and teaser_keep:           # an edited story: the old teaser must still sit in kept words
            tw_ = [w for w in _speech_words(words) if teaser["from_s"] - 0.01 <= w["s"] and w["e"] <= teaser["to_s"] + 0.01]
            inside_ = [w for w in tw_ if any(x["from_s"] - 0.45 <= w["s"] and w["e"] <= x["to_s"] + 0.45 for x in blocks)]          # aligned words move a part edge by a few tenths: most of the sentence must be kept text
            if not tw_ or len(inside_) < max(1, int(0.7 * len(tw_))):
                warns.append("teaser tidak lagi ada di bagian yang disimpan: tanpa teaser")
                teaser = None
        if teaser is not None:
            teaser = dict(teaser, source=tsrc, **_edge_times(words, teaser["from_s"], teaser["to_s"]))
    out_s = round(kept_s + (teaser["dur"] if teaser else 0.0), 2)
    lo, hi = cfg["target"]
    if out_s < cfg["min_s"]:
        errors.append(f"durasi {out_s} dtk < {cfg['min_s']:.0f}")
    elif out_s > cfg["max_s"]:
        errors.append(f"durasi {out_s} dtk > {cfg['max_s']:.0f}")
    elif not (lo <= out_s <= hi):
        warns.append(f"durasi {out_s} dtk di luar target {lo:.0f}-{hi:.0f}")
    # first sentence whole (no CUT inside: camera cuts do not count), last sentence finished
    fse = H.first_sentence_end(words, rs)
    sc = H.sentence_complete(fse, [c for c in cuts], (rs, re_), start_s=rs)
    soft = doc.get("timing") == "aligned"            # aligned words: the VTT check already passed, a sentence-end the ASR did not punctuate is a warning
    if not sc["ok"]:
        (warns if soft and sc["reason"] == "sentence_end_unknown" else errors).append(f"kalimat pertama: {sc['reason']} ({sc['detail']})")
    first_tok = H._norm(str(next((w["t"] for w in _speech_words(words) if w["s"] >= rs - 0.001), "")))
    if first_tok in H.CONNECTIVE_START:
        warns.append(f"premis dibuka kata sambung '{first_tok}'")
    lsc = H.last_sentence_complete(words, re_)
    if not lsc["ok"]:
        (warns if soft else errors).append(f"akhir: {lsc['reason']} (kata terakhir '{lsc['last_word']}')")
    for x in blocks[:-1]:
        l_ = H.last_sentence_complete(words, x["to_s"], pause_s=0.45)
        if not l_["ok"]:
            warns.append(f"potongan setelah '{l_['last_word']}' ({x['to_s']:.2f}) bukan akhir kalimat: {l_['reason']}")
    # title
    rtitles = (raw or {}).get("titles") if isinstance(raw, dict) else None
    titles = [H.clean_title_text(t) for t in (rtitles or []) if str(t).strip()]
    if not titles and doc.get("title"):
        titles = [str((doc["title"] or {}).get("text") or "")] + [str(x) for x in (doc["title"] or {}).get("options") or []]
        titles = [t for t in titles if t.strip()]
    heard = _speech_words(kept_words) + ([w for w in _speech_words(words) if teaser and teaser["from_s"] - 0.01 <= w["s"] <= teaser["to_s"]] if teaser else [])
    gl = glossary if glossary is not None else _glossary_for(sid)
    ragu_t = _ragu_tokens(_ragu_words(caption_words, words, rs, re_)) if caption_words else []
    tchecks = []
    for t in titles:
        v = H.validate_title(t, heard, glossary=gl, ragu_tokens=ragu_t)
        tchecks.append({"title": t, "ok": v["ok"], "codes": v["codes"], "warnings": v.get("warnings", [])})
    title = next((c["title"] for c in tchecks if c["ok"]), None)
    if titles and title is None:
        warns.append("tidak ada judul lolos validate_title: pakai pick_title Director v2")
    # beats: quote located inside its unit, beats inside a cut dropped, validated on the clip range
    rawb = []
    src_beats = (raw or {}).get("beats") if isinstance(raw, dict) else None
    if src_beats is None:
        src_beats = doc.get("beats") or []
    for b in src_beats:
        if us and b.get("unit") is not None:
            k = _uidx(us, b.get("unit"))
            if k is None:
                continue
            uw = [w for w in _speech_words(words) if us[k]["s"] - 0.01 <= w["s"] and w["e"] <= us[k]["e"] + 0.01]
            loc = H._locate(str(b.get("quote", "")), uw)
            if loc is None:
                continue
            t, e = loc[0]["s"], loc[1]["e"]
            q = b.get("quote")
        else:                                                  # an already validated beat (re-check): keep its times when it is still inside a kept run
            t, e, q = float(b["t"]), float(b["end"]), b.get("words")
        if any(c[0] < t < c[1] for c in cuts) or not any(x["from_s"] - 0.05 <= t <= x["to_s"] + 0.05 for x in blocks) or t < rs - 0.05 or e > re_ + 0.05:
            continue
        rawb.append({"t": t, "end": e, "role": b.get("role"), "intensity": b.get("intensity", 2), "words": q, "fx": "auto", "mood": b.get("mood") or "",
                     "intent": b.get("intent") or "bercanda", "laugh_after": bool(b.get("laugh_after")), "trigger_quote": b.get("trigger_quote") or q})
    beats, bdrops = H.validate_beats(rawb, words, rs, re_, speakers=None, laughs=list(laughs or ()))
    if not any(b["role"] == "final_punchline" for b in beats) and last_u is not None:
        lw = [w for w in _speech_words(words) if last_u["s"] - 0.01 <= w["s"] and w["e"] <= last_u["e"] + 0.01][-4:]
        if lw:
            beats, more = H.validate_beats(rawb + [{"t": lw[0]["s"], "end": lw[-1]["e"], "role": "final_punchline", "intensity": 3, "words": " ".join(str(w["t"]) for w in lw),
                                                    "fx": "auto", "mood": "ngakak", "intent": "bercanda", "laugh_after": bool(last_u.get("laugh_after"))}],
                                           words, rs, re_, speakers=None, laughs=list(laughs or ()))
            bdrops += more
    # highlight keywords: copied from KEPT words only
    hk = []
    rawk = (raw or {}).get("highlight_keywords") if isinstance(raw, dict) else doc.get("highlight_keywords")
    for k in rawk or []:
        kk = " ".join(str(k).split())
        if kk and _quote_in(kk, kept_words, 0.9, False) and kk.upper() not in [h.upper() for h in hk]:
            hk.append(kk.upper())
    hk = hk[:6]
    # segments for display: the model spans (part labels), times touching inside a run
    segs = []
    for x in spans:
        tx = _story_words_text(words, x["from_s"], x["to_s"], 220)
        segs.append({"part": x["part"], "from_s": x["from_s"], "to_s": x["to_s"], "from_u": x.get("from_u"), "to_u": x.get("to_u"), "text": tx, "why": x.get("why"),
                     **_edge_times(words, x["from_s"], x["to_s"])})
    for row in segs:
        row["dur"] = round(row["to_s"] - row["from_s"], 2)
    doc.update(status="invalid" if errors else "ok", mode=("story3" if "pembuktian" not in {s_["part"] for s_ in segs} else "story4"), window=doc.get("window"),
               range=[rs, re_], kept_s=kept_s, out_s=out_s, segments=segs, cuts=cut_rows, teaser=teaser,
               title={"text": title, "options": titles, "checks": tchecks} if titles else None, highlight_keywords=hk, beats=beats,
               checks={"first_sentence": sc, "last_sentence": lsc, "duration": {"out_s": out_s, "target": [lo, hi], "min": cfg["min_s"], "max": cfg["max_s"]}},
               beat_drops=[{"what": d.get("what"), "why": d.get("why")} for d in bdrops][:12])
    return doc


# --------------------------------------------------------------------------------------------------------------------------- sample scoring / consensus
def _story_iou(a: dict, b: dict) -> float:
    def iv(d):
        return [(s["from_s"], s["to_s"]) for s in d.get("segments") or []]
    A, B = iv(a), iv(b)
    inter = sum(max(0.0, min(x1, y1) - max(x0, y0)) for x0, x1 in A for y0, y1 in B)
    uni = sum(x1 - x0 for x0, x1 in A) + sum(y1 - y0 for y0, y1 in B) - inter
    return round(inter / uni, 3) if uni > 0 else 0.0


def story_score(doc: dict, cfg: dict | None = None) -> float:
    """Sample score (2.4 item 11): +3 ok, +2 out_s inside the target band, +1 teaser, +1 title without `tanpa_nama`, +1 laugh <= 2.5 s after the final punchline, -1 per
    warning, -2 for a premise that opens on a connective.  Ties go to the sample closer to 60-75 s."""
    if doc.get("status") != "ok":
        return -99.0
    lo, hi = (cfg or {}).get("target", (45.0, 90.0))
    sc = 3.0
    if lo <= float(doc.get("out_s") or 0) <= hi:
        sc += 2
    if doc.get("teaser"):
        sc += 1
    tc = next((c for c in ((doc.get("title") or {}).get("checks") or []) if c.get("title") == (doc.get("title") or {}).get("text")), None)
    if tc is not None and "tanpa_nama" not in (tc.get("warnings") or []) and "tanpa_nama" not in (tc.get("codes") or []):
        sc += 1
    fp = next((b for b in doc.get("beats") or [] if b.get("role") == "final_punchline"), None)
    if fp is not None and fp.get("laugh_after"):
        sc += 1
    warns = doc.get("warnings") or []
    sc -= len(warns)
    if any("kata sambung" in w for w in warns):
        sc -= 2
    mid = abs(float(doc.get("out_s") or 0) - 67.5)
    return round(sc - mid / 1000.0, 4)


CHOICE_FIT_BONUS = 8.0         # a usable story (fit story4 / story3) is worth this many scan points ...
CHOICE_NOFIT_PENALTY = 15.0    # ... `fit: no` / a failed check costs this many (the clip then goes through Director v2 and the Review shows why)
CHOICE_BORING_RATIO = 0.6      # ... but only when the moment itself is interesting: scan score >= 60 % of the best candidate (else "fit tapi tidak menarik")


def choice_score(scan_score: float, best_scan: float, story: dict | None, evaluated: bool = True) -> tuple[float, list[str]]:
    """Which candidates the plan picks (after the stories are composed).  Scan score (the model's share / payoff / hook rating, +HINT_BOOST for an owner hint) stays the base;
    a usable story adds CHOICE_FIT_BONUS + funny signals (audible laugh after the final punchline, laughs inside the kept spans, a scored hook), a model `fit: no` costs
    CHOICE_NOFIT_PENALTY, a low-confidence story gets a smaller bonus and the chip is shown on the card.  -> (score, reasons in Indonesian)."""
    why = [f"skor scan {scan_score:.0f}"]
    sc = float(scan_score)
    if not evaluated or story is None:
        return sc, why + ["cerita belum dinilai"]
    if story.get("status") != "ok" or not story.get("segments"):
        why.append(f"cerita tidak cocok ({str(story.get('fallback_reason') or 'gagal cek')[:70]}): -{CHOICE_NOFIT_PENALTY:.0f}")
        return sc - CHOICE_NOFIT_PENALTY, why
    if best_scan and scan_score < CHOICE_BORING_RATIO * best_scan:
        why.append(f"cerita cocok tapi momen kurang menarik (skor scan < {int(CHOICE_BORING_RATIO * 100)}% terbaik): tanpa bonus")
        return sc, why
    bonus = CHOICE_FIT_BONUS * (0.5 if story.get("confidence") == "low" else 1.0)
    why.append(f"{story.get('mode', 'story')} {'kepercayaan rendah' if story.get('confidence') == 'low' else 'tinggi'}: +{bonus:.0f}")
    sc += bonus
    beats = story.get("beats") or []
    n_laugh = sum(1 for b in beats if b.get("laugh_after"))
    fb = next((b for b in beats if b.get("role") == "final_punchline"), None)
    fun = min(6.0, 2.0 * n_laugh) + (4.0 if fb and fb.get("laugh_after") else 0.0)
    tz = story.get("teaser") or {}
    if (tz.get("score") or 0) >= 3.5:
        fun += 3.0
    if fun:
        why.append(f"lucu (tawa {n_laugh}, punchline akhir {'ada tawa' if fb and fb.get('laugh_after') else 'tanpa tawa'}, hook {tz.get('score', '-')}): +{fun:.0f}")
        sc += fun
    return round(sc, 1), why


def story_confidence(docs: list[dict], best: dict, cfg: dict) -> str:
    """high = the other ok sample starts and ends within 3 s of the best one and the kept seconds overlap (IoU) >= 0.6; one sample alone = the model's own confidence."""
    oks = [d for d in docs if d.get("status") == "ok" and d is not best]
    if not oks:
        if len(docs) == 1:
            return "high" if (best.get("model_confidence") or 0) >= max(0.85, cfg["min_conf"]) else "low"
        return "low"
    agree = []
    for o in oks:
        iou = _story_iou(best, o)
        agree.append(iou)
        best.setdefault("samples_agree", []).append({"iou": iou, "d_start": round(abs(best["range"][0] - o["range"][0]), 2), "d_end": round(abs(best["range"][1] - o["range"][1]), 2)})
    return "high" if all(a >= 0.6 for a in agree) and all(abs(best["range"][0] - o["range"][0]) <= 3.0 and abs(best["range"][1] - o["range"][1]) <= 3.0 for o in oks) else "low"


def _story_window(cs: float, ce: float, cfg: dict, duration: float | None) -> tuple[float, float]:
    w0, w1 = max(0.0, cs - cfg["pre"]), ce + cfg["post"]
    if duration:
        w1 = min(w1, float(duration))
    if w1 - w0 > STORY_MAX_WINDOW_S:
        over = (w1 - w0) - STORY_MAX_WINDOW_S
        cut_post = min(over, max(0.0, w1 - ce - 60.0))
        w1 -= cut_post
        over -= cut_post
        w0 += over
    return round(w0, 2), round(w1, 2)


def _story_user(meta_line: str, us: list[dict], k: int, retry_note: str = "", hint_line: str = "") -> str:
    mark = f"[sample {k + 1}]\n" if k > 0 else ""
    return (mark + (f"OWNER HINT: {hint_line}\n" if hint_line else "") + f"SOURCE: {meta_line}\nWINDOW: {us[0]['s']:.2f}-{us[-1]['e']:.2f} s ({us[-1]['e'] - us[0]['s']:.0f} s raw), {len(us)} units.\n\n" + story_units_text(us)
            + ("\n\n" + retry_note if retry_note else ""))


def _story_fallback(reason: str, **kw) -> dict:
    return {"schema": STORY_SCHEMA, "version": STORY4_VERSION, "status": "fallback", "mode": "none", "fallback_reason": reason, "timing": "vtt", "errors": [], "warnings": [],
            "segments": [], "cuts": [], "teaser": None, "owner_edits": [], **kw}


def compose_story(candidate: dict, words: list[dict], *, source_id: str = "", template=None, duration: float | None = None, speakers=None, laughs=None, caption_words=None,
                  glossary: dict | None = None, samples: int | None = None, use_cache: bool = True, log=print, meta_line: str = "", hint_line: str = "") -> dict:
    """Seed candidate (scan, 38-60 s) -> RAW window -> story doc (schema story4-1).  `samples` model calls (default template director.story4.samples, in parallel), each with ONE
    retry that lists the failed checks; the best sample by `story_score` wins, `confidence` high/low from the agreement of the samples.  NEVER raises: status "fallback" +
    `fallback_reason` instead (the clip then goes through Director v2 as before)."""
    sid = source_id or (candidate.get("ai") or {}).get("source_id", "")
    try:
        cfg = story_cfg(template)
        n = max(1, min(3, int(samples if samples is not None else cfg["samples"])))
        cs, ce = float(candidate["source_start"]), float(candidate["source_end"])
        w0, w1 = _story_window(cs, ce, cfg, duration)
        if laughs is None:                                 # audible laughs of the whole window (laugh_signal reads at most 180 s per call)
            got, t_ = None, w0
            while t_ < w1 - 1.0:
                part = _laughs_for(sid, t_, min(w1, t_ + 170.0), words)
                if part is not None:
                    got = (got or []) + list(part)
                t_ += 170.0
            laughs = got
        us = story_units(words, w0, w1, speakers=speakers if speakers is not None else _speakers_for(sid), laughs=laughs)
        if len(us) < 8:
            return _story_fallback("transkrip jendela terlalu pendek", window=[w0, w1], seed=[cs, ce])
        if not meta_line:
            try:
                info = json.loads((HERE / "sources" / sid / "source.info.json").read_text(encoding="utf-8"))
                meta_line = f"{info.get('title')} ({info.get('channel') or info.get('uploader')})"
            except (OSError, ValueError):
                meta_line = sid
        gl = glossary if glossary is not None else _glossary_for(sid)
        names = _he().spoken_person_names(gl, [w for w in words if w0 <= w["s"] <= w1]) if gl else []
        if names:
            meta_line += ". Speakers: " + ", ".join(names[:6])

        def one(k: int) -> dict:
            metas = []
            try:
                raw, meta = llm_json(STORY4_VERSION, STORY4_SYSTEM, _story_user(meta_line, us, k, hint_line=hint_line), source_id=sid, max_tokens=4000, temperature=0.2, use_cache=use_cache)
                metas.append(meta)
                doc = story_check(raw, us, words, sid=sid, tpl=template, laughs=laughs, caption_words=caption_words, glossary=gl)
                if doc["status"] == "invalid":
                    raw2, meta2 = llm_json(STORY4_VERSION, STORY4_SYSTEM,
                                           _story_user(meta_line, us, k, "YOUR PREVIOUS ANSWER FAILED THESE CHECKS, fix them: " + "; ".join(doc["errors"])[:900], hint_line=hint_line),
                                           source_id=sid, max_tokens=4000, temperature=0.2, use_cache=use_cache)
                    metas.append(meta2)
                    first_errors = doc["errors"]
                    doc = story_check(raw2, us, words, sid=sid, tpl=template, laughs=laughs, caption_words=caption_words, glossary=gl)
                    doc["first_errors"] = first_errors
            except Exception as exc:  # noqa: BLE001 - a model failure is a fallback, never an exception
                doc = _story_fallback(f"model gagal: {type(exc).__name__}: {_redact(exc)[:120]}")
            costs = [m.get("cost") for m in metas if isinstance(m.get("cost"), (int, float))]
            doc["call"] = {"model": (metas[-1] or {}).get("model") if metas else None, "cost": round(sum(costs), 6) if costs else None, "calls": len(metas),
                           "cached": all(m.get("cached") for m in metas) if metas else None}
            return doc

        if n == 1:
            docs = [one(0)]
        else:
            with cf.ThreadPoolExecutor(max_workers=n) as ex:
                docs = list(ex.map(one, range(n)))
        for d in docs:
            d["score"] = story_score(d, cfg)
        oks = [d for d in docs if d["status"] == "ok"]
        info = [{"model": d.get("call", {}).get("model"), "cost": d.get("call", {}).get("cost"), "status": d["status"], "score": d.get("score"),
                 "out_s": d.get("out_s"), "reason": d.get("fallback_reason") or "; ".join((d.get("errors") or [])[:2])} for d in docs]
        if not oks:
            fb = next((d for d in docs if d["status"] == "fallback"), None)
            why = (fb or {}).get("fallback_reason") or ("gagal validasi: " + "; ".join((docs[0].get("errors") or ["?"])[:2]))
            return _story_fallback(why, window=[w0, w1], seed=[cs, ce], samples=info, n_units=len(us))
        best = max(oks, key=lambda d: d["score"])
        best["confidence"] = story_confidence(docs, best, cfg)
        best.update(window=[w0, w1], seed=[cs, ce], n_units=len(us), samples=info, source_id=sid, cost_usd=round(sum(x["cost"] or 0 for x in info), 6))
        for k in ("raw", "call", "first_errors"):
            best.pop(k, None)
        log(f"[story4] {best['mode']} {best['range'][0]:.1f}-{best['range'][1]:.1f}s out {best['out_s']}s confidence {best['confidence']} ({len(oks)}/{len(docs)} sampel ok)")
        return best
    except Exception as exc:  # noqa: BLE001
        return _story_fallback(f"composer gagal: {type(exc).__name__}: {_redact(exc)[:120]}")


def story_use(story: dict | None, mode: str | None, template=None) -> tuple[bool, str]:
    """May this story drive the clip?  mode: owner switch auto|story4|off (None = template director.structure).  auto: status ok, confidence >= min_confidence (the
    model's own) and no errors; story4: any ok doc with valid spans; off / no story: no."""
    cfg = story_cfg(template)
    m = str(mode or cfg["structure"] or "off")
    if m == "off" or not story:
        return False, "struktur cerita mati" if story else "tanpa cerita"
    if story.get("status") != "ok" or not story.get("segments"):
        return False, str(story.get("fallback_reason") or "composer gagal")
    if m == "story4":
        return True, "dipaksa"
    mc = story.get("model_confidence")
    if mc is not None and float(mc) < cfg["min_conf"]:
        return False, f"keyakinan model {float(mc):.2f} < {cfg['min_conf']:.2f}"
    return True, "otomatis"


# --------------------------------------------------------------------------------------------------------------------------- re-snap / re-check / owner edit
def _norm_tok(t) -> str:
    return _he()._norm(str(t))


def story_resnap(story: dict, words_aligned: list[dict]) -> dict:
    """PURE.  The story was made on VTT times; the render has ALIGNED words.  The first / last word of every segment (`fw_s`, `lw_e`, `ftok`, `ltok`) is looked up in the
    aligned words (same token within 0.8 s, else the nearest word boundary within 0.3 s) and the edge moves by the same delta (the laugh tail stays).  No match = the edge
    stays and a warning is added.  The teaser too.  Returns a new doc, timing "aligned" (call story_recheck after)."""
    H = _he()
    st = copy.deepcopy(story)
    sp = _speech_words(words_aligned)
    warns = st.setdefault("warnings", [])

    def close(a: str, b: str) -> bool:
        a, b = H._norm(str(a)), H._norm(str(b))
        if not a or not b:
            return False
        if a == b:
            return True
        if min(len(a), len(b)) >= 3 and (a.startswith(b) or b.startswith(a) or a.endswith(b) or b.endswith(a)):
            return True
        return difflib.SequenceMatcher(None, a, b).ratio() >= 0.72

    def find(t: float, kind: str, token: str | None, toks=None):
        """The aligned word that is the same edge word.  YouTube captions and Whisper differ in spelling ("nggak" / "gak", "Aska" / "Askan") and by up to ~1 s, so the
        first / last THREE words are compared (fuzzy) inside +-1.5 s; one close token is the fallback, the nearest word boundary within 0.3 s the last resort."""
        key = "s" if kind == "s" else "e"
        toks = [x for x in (toks or []) if x]
        if len(toks) >= 2:
            best = None
            for j, w in enumerate(sp):
                if abs(w[key] - t) > 1.5:
                    continue
                seq = sp[j:j + len(toks)] if kind == "s" else sp[max(0, j - len(toks) + 1):j + 1]
                if len(seq) < len(toks):
                    continue
                sc = sum(1 for a, b in zip(toks, [x["t"] for x in seq]) if close(a, b))
                if sc >= min(2, len(toks)) and (best is None or (sc, -abs(w[key] - t)) > best[0]):
                    best = ((sc, -abs(w[key] - t)), w)
            if best is not None:
                return best[1]
        near = [w for w in sp if abs(w[key] - t) <= 0.8]
        same = [w for w in near if token and close(token, w["t"])]
        if same:
            return min(same, key=lambda w: abs(w[key] - t))
        if toks:                                           # the edge words are known and none is close: a nearby word that is something else would cut mid-sentence
            return None
        cl = [w for w in sp if abs(w[key] - t) <= 0.3]
        return min(cl, key=lambda w: abs(w[key] - t)) if cl else None

    def edges(obj):
        """(first aligned word, last aligned word) of a segment / the teaser.  One edge that cannot be matched by words (the aligned ASR dropped "lima M") borrows the drift of the
        other one and snaps to the nearest word boundary within 0.5 s."""
        wf, wl = find(obj["fw_s"], "s", obj.get("ftok"), obj.get("ftoks")), find(obj["lw_e"], "e", obj.get("ltok"), obj.get("ltoks"))
        if wf is not None and wl is None:
            cl_ = [w for w in sp if abs(w["e"] - (obj["lw_e"] + wf["s"] - obj["fw_s"])) <= 0.5 and w["e"] > wf["s"]]
            wl = min(cl_, key=lambda w: abs(w["e"] - (obj["lw_e"] + wf["s"] - obj["fw_s"]))) if cl_ else None
        elif wl is not None and wf is None:
            cl_ = [w for w in sp if abs(w["s"] - (obj["fw_s"] + wl["e"] - obj["lw_e"])) <= 0.5 and w["s"] < wl["e"]]
            wf = min(cl_, key=lambda w: abs(w["s"] - (obj["fw_s"] + wl["e"] - obj["lw_e"]))) if cl_ else None
        return wf, wl

    for seg in st.get("segments") or []:
        if seg.get("fw_s") is None or seg.get("lw_e") is None:
            continue
        wf, wl = edges(seg)
        if wf is not None:
            prev = max((w["e"] for w in sp if w["e"] <= wf["s"] + 0.001 and w is not wf), default=None)
            seg["from_s"] = round(max(seg["from_s"] + (wf["s"] - seg["fw_s"]), (prev + 0.02) if prev is not None else 0.0), 3)
            seg["from_s"] = min(seg["from_s"], wf["s"])
        else:
            warns.append(f"awal bagian {seg['part']} {seg['from_s']:.2f} tidak cocok dengan kata ter-align")
        if wl is not None:
            nxt = min((w["s"] for w in sp if w["s"] >= wl["e"] - 0.001 and w is not wl), default=wl["e"] + 3.0)
            seg["to_s"] = round(max(wl["e"], min(seg["to_s"] + (wl["e"] - seg["lw_e"]), nxt - 0.05)), 3)
        else:
            warns.append(f"akhir bagian {seg['part']} {seg['to_s']:.2f} tidak cocok dengan kata ter-align")
    tz = st.get("teaser")
    if tz and tz.get("fw_s") is not None:
        wf, wl = edges(tz)
        span = H.teaser_span({"s": wf["s"], "e": wl["e"]}, words_aligned) if (wf is not None and wl is not None and wl["e"] > wf["s"]) else None
        if span:
            tz.update(from_s=round(span[0], 3), to_s=round(span[1], 3), dur=round(span[1] - span[0], 2))
        else:
            st["teaser"] = None
            warns.append("teaser tidak cocok / tidak bisa dipotong utuh pada kata ter-align: tanpa teaser")
    st["timing"] = "aligned"
    return st


def story_recheck(story: dict, words: list[dict], *, sid: str = "", tpl=None, laughs=None, caption_words=None, glossary=None) -> dict:
    """PURE, no model.  Re-derive everything computed from `segments` (cuts, kept / out seconds, first / last sentence checks, teaser, beats, title checks) after a re-snap
    or an owner edit.  Keeps the part labels, the cut reasons, the title options and the owner's switches (teaser_off)."""
    st = copy.deepcopy(story)
    segs = sorted([dict(s) for s in st.get("segments") or []], key=lambda s: s["from_s"])
    st["errors"], st["warnings"] = [], [w for w in st.get("warnings") or [] if w.startswith(("awal bagian", "akhir bagian", "teaser tidak"))]
    if not segs:
        st.update(status="invalid", errors=["tidak ada bagian tersisa"])
        return st
    for p, q in zip(segs, segs[1:]):
        if -STORY_MERGE_GAP_S <= q["from_s"] - p["to_s"] < STORY_MERGE_GAP_S:       # touching parts: aligned words moved both edges a little, they meet at the next part's start
            p["to_s"] = round(max(p["from_s"] + 0.3, min(p["to_s"], q["from_s"])) if q["from_s"] < p["to_s"] else q["from_s"], 3)
        elif q["from_s"] < p["to_s"] - 1e-6:
            st["errors"].append(f"bagian {q['part']} {q['from_s']:.2f} tumpang tindih dengan bagian sebelumnya")
    blocks: list[dict] = []
    for x in segs:
        if blocks and x["from_s"] - blocks[-1]["to_s"] < 1e-6:
            blocks[-1]["to_s"] = x["to_s"]
            blocks[-1]["parts"].append(x["part"])
        else:
            blocks.append(dict(x, parts=[x["part"]], b=None))
    st["segments"] = segs
    tzk = None
    if st.get("teaser") and not st.get("teaser_off"):
        tzk = dict(st["teaser"])
    doc = _story_finish(st, segs, blocks, None, None, words, sid=sid, tpl=tpl, laughs=laughs, caption_words=caption_words, glossary=glossary,
                        teaser_mode="off" if (st.get("teaser_off") or story_cfg(tpl)["teaser"] == "off") else None, teaser_keep=tzk)
    return doc


def story_edit(story: dict, edit: dict, words: list[dict], *, sid: str = "", tpl=None) -> dict:
    """Owner edit from the Review page: {"segments": [{"i", "from_s", "to_s"}] (edges snapped to words), "restore_cut": i (the cut is kept again), "drop": [a, b] (a
    stretch is cut out of the segment that holds it), "teaser_off": bool}.  PURE (no model); the result goes through story_recheck and records `owner_edits`."""
    H = _he()
    st = copy.deepcopy(story)
    segs = [dict(s) for s in st.get("segments") or []]
    sp = _speech_words(words)
    log = st.setdefault("owner_edits", [])

    def snap_in(t: float) -> float:
        w = next((w for w in sp if w["s"] - 0.001 <= t < w["e"]), None)
        if w:
            return round(w["s"] - 0.08, 3) if (t - w["s"]) < (w["e"] - t) else round(w["e"] + 0.05, 3)
        return round(t, 3)

    def snap_start(t: float) -> float:
        ws_ = [w for w in sp if abs(w["s"] - t) <= 0.4]
        if ws_:
            w = min(ws_, key=lambda w: abs(w["s"] - t))
            prev = max((x["e"] for x in sp if x["e"] <= w["s"] + 0.001 and x is not w), default=None)
            return round(max(w["s"] - 0.08, (prev + 0.02) if prev is not None else 0.0), 3)
        return snap_in(t)

    def snap_end(t: float) -> float:
        ws_ = [w for w in sp if abs(w["e"] - t) <= 0.5]
        if ws_:
            w = min(ws_, key=lambda w: abs(w["e"] - t))
            nxt = min((x["s"] for x in sp if x["s"] >= w["e"] - 0.001 and x is not w), default=w["e"] + 3.0)
            return round(max(w["e"], min(w["e"] + 0.35, nxt - 0.05)), 3)
        return snap_in(t)

    for e in (edit.get("segments") or []):
        try:
            i = int(e["i"])
            seg = segs[i]
        except (KeyError, TypeError, ValueError, IndexError):
            continue
        if e.get("from_s") is not None:
            seg["from_s"] = snap_start(float(e["from_s"]))
        if e.get("to_s") is not None:
            seg["to_s"] = snap_end(float(e["to_s"]))
        log.append({"edit": "segment", "i": i, "from_s": seg["from_s"], "to_s": seg["to_s"]})
    if edit.get("restore_cut") is not None:
        try:
            c = (st.get("cuts") or [])[int(edit["restore_cut"])]
        except (TypeError, ValueError, IndexError):
            c = None
        if c:
            prev = max((s for s in segs if s["to_s"] <= c["from_s"] + 0.5), key=lambda s: s["to_s"], default=None)
            nxt = min((s for s in segs if s["from_s"] >= c["to_s"] - 0.5), key=lambda s: s["from_s"], default=None)
            if prev is not None and nxt is not None:
                prev["to_s"] = nxt["from_s"]
                log.append({"edit": "restore_cut", "from_s": c["from_s"], "to_s": c["to_s"]})
    drop = edit.get("drop")
    if isinstance(drop, (list, tuple)) and len(drop) == 2:
        a, b = snap_end(float(drop[0])), snap_start(float(drop[1]))
        for k, seg in enumerate(segs):
            if seg["from_s"] <= a and b <= seg["to_s"] and b - a >= 0.5:
                tail = dict(seg, from_s=b, why="sisa setelah dibuang pemilik")
                seg["to_s"] = a
                segs.insert(k + 1, tail)
                st.setdefault("cuts", []).append({"from_s": a, "to_s": b, "dur": round(b - a, 2), "kind": "lainnya", "why": "dibuang pemilik di Review"})
                log.append({"edit": "drop", "from_s": a, "to_s": b})
                break
    if "teaser_off" in edit:
        st["teaser_off"] = bool(edit["teaser_off"])
        log.append({"edit": "teaser_off", "value": st["teaser_off"]})
    segs = [s for s in segs if s["to_s"] - s["from_s"] >= 0.3]
    st["segments"] = segs
    out = story_recheck(st, words, sid=sid, tpl=tpl)
    out["owner_edits"] = log
    out["confidence"] = "owner"
    return out


def story_from_any(doc: dict, words: list[dict], *, sid: str = "", tpl=None, laughs=None) -> dict:
    """A story document written elsewhere (`--story-json`): a story4-1 doc, or the lab format of tmp_sing/story4_lab (`segments` + `cuts` + `teaser` + `beats` + `range`).
    Always re-derived with story_recheck on `words`, so the times, cuts, checks and beat sheet are the code's own.  Raises ValueError for a document without segments."""
    if not isinstance(doc, dict) or not (doc.get("segments") or doc.get("spans")):
        raise ValueError("dokumen cerita tanpa segments")
    st = copy.deepcopy(doc)
    st.setdefault("schema", STORY_SCHEMA)
    st.setdefault("version", STORY4_VERSION)
    st["segments"] = [{k: v for k, v in x.items() if k in ("part", "from_s", "to_s", "from_u", "to_u", "text", "why")} for x in (doc.get("segments") or doc.get("spans"))]
    for x in st["segments"]:
        x["part"] = str(x.get("part") or "premis").lower()
        x["from_s"], x["to_s"] = float(x["from_s"]), float(x["to_s"])
    t = doc.get("title")
    if isinstance(t, str):
        st["title"] = {"text": t, "options": [t], "checks": []}
    elif isinstance(t, dict) and t.get("text") is None and not t.get("options"):
        st["title"] = None
    st.setdefault("model_confidence", doc.get("confidence") if isinstance(doc.get("confidence"), (int, float)) else None)
    st["confidence"] = "owner"
    st["errors"], st["warnings"], st["status"] = [], [], "ok"
    out = story_recheck(st, words, sid=sid, tpl=tpl, laughs=laughs)
    out["confidence"] = "owner"
    return out


def story_compact(story: dict | None) -> dict | None:
    """Small form for plan["story"] / rec["story"] / the render report (no raw answers, no units).  It still carries everything a RE-RENDER needs (segments with their word anchors,
    cuts, teaser, beats, keywords): the plan store keeps this form after a render, so a second render of the candidate sees the same story."""
    if not story:
        return None
    keys = ("schema", "version", "status", "mode", "confidence", "model_confidence", "timing", "range", "window", "seed", "kept_s", "out_s", "segments", "cuts", "teaser", "proof_kind",
            "end_reason", "warnings", "errors", "title", "highlight_keywords", "beats", "owner_edits", "fallback_reason", "teaser_off", "opening_rule", "checks", "samples", "used",
            "use_reason", "fit", "n_units", "source_id")
    return json.loads(json.dumps({k: story[k] for k in keys if k in story}, default=str))


def story_source_cuts(story: dict) -> list[list[float]]:
    """The `cuts` of a story as [a, b] source-second pairs (what plan["cuts"] carries)."""
    return [[float(c["from_s"]), float(c["to_s"])] for c in story.get("cuts") or []]


def story_decision(story: dict, director: dict) -> dict:
    """Director decision for a story clip (rule story4): the teaser of the story (None = start on the first sentence).  Pure; the document's openers stay for the Review
    rubric, the decision is the story's own."""
    tz = story.get("teaser")
    start = float((story.get("range") or [0.0])[0])
    first = (director.get("decision") or {}).get("first_id")
    op = next((o for o in director.get("openers") or [] if tz and o.get("s") is not None and float(o["s"]) <= float(tz["from_s"]) + 0.3 and float(o["e"]) >= float(tz["to_s"]) - 0.5), None)
    teaser = None
    if tz:
        teaser = {"from_s": float(tz["from_s"]), "to_s": float(tz["to_s"]), "opener_id": (op or {}).get("id") or "story_hook", "kind": "sentence"}
    mode = "teaser" if teaser else "none"
    reason = ("Cerita 4 bagian: teaser memutar \"" + str(tz.get("text", ""))[:110] + "\" lebih dulu, lalu premis.") if teaser else "Cerita 4 bagian tanpa teaser: klip mulai dari premis."
    return {"mode": mode, "rule": "story4", "first_id": first, "best_id": (op or {}).get("id"), "margin": 0.0, "start_s": round(start, 3), "teaser": teaser,
            "reason": reason[:300], "confidence": "high" if story.get("confidence") in ("high", "owner") else "low", "source": "director"}


def source_info(source_dir: str | Path) -> tuple[str, Path, Path, float, str]:
    sd = Path(source_dir)
    sid = sd.name
    tp = sd / "transcript-segments.json"
    mp4 = sd / "source.mp4"
    dur = 0.0
    try:
        dur = float(json.loads((sd / "source.info.json").read_text(encoding="utf-8")).get("duration") or 0)
    except (OSError, ValueError):
        pass
    try:
        rel = str(tp.resolve().relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        rel = str(tp)
    return sid, tp, mp4, dur, rel


def run_auto_edit(source_dir: str | Path, n: int = 12, *, watch: int = 4, progress=_noop, template=None, moment_hint=None) -> dict:
    """Full automatic flow used after import: scan -> (video verify top-N) -> ranked candidates saved to ai_out."""
    sid, tp, mp4, dur, rel = source_info(source_dir)
    words = load_words(tp)
    dur = dur or (words[-1]["e"] + 1 if words else 0)
    t0 = time.time()
    c0 = len(CALLS)
    cands = scan_moments(words, dur, n, source_id=sid, transcript_path=rel,
                         progress=lambda p, m="": progress(p * 0.8, m), template=template, moment_hint=moment_hint)
    if watch and mp4.is_file():
        cands = watch_verify_many(cands, mp4, words, dur, source_id=sid, k=watch,
                                  progress=lambda p, m="": progress(p, m))
    cands = dedupe_keep_order(cands)
    res = {"source": sid, "transcript_hash": words_hash(words), "prompt_version": PROMPT_VERSION,
           "elapsed_s": round(time.time() - t0, 1), "scan_stats": getattr(scan_moments, "last_stats", {}),
           "cost": cost_summary(CALLS[c0:]), "validation": dict(VALIDATION), "candidates": cands}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{sid}_candidates.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    progress(100, "selesai")
    return res


def dedupe_keep_order(cands: list[dict]) -> list[dict]:
    keep = []
    for c in cands:
        if all(_overlap_ratio(c, k) <= 0.4 for k in keep):
            keep.append(c)
    return keep


def _dev_load_key() -> None:
    import model_router
    model_router.apply_env()


def _load_cand(path: str, pick: int = 0) -> dict:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(d, dict) and "candidates" in d:
        d = d["candidates"]
    if isinstance(d, list):
        return d[pick]
    return d


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Clipping Tools AI Director")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan"); s.add_argument("source_dir"); s.add_argument("--n", type=int, default=12)
    s.add_argument("--watch", type=int, default=0, help="video-verify top K")
    for name in ("hooks", "plan", "verify"):
        p = sub.add_parser(name); p.add_argument("source_dir"); p.add_argument("candidate"); p.add_argument("--pick", type=int, default=0)
        p.add_argument("--hook", default=None)
    r = sub.add_parser("review"); r.add_argument("source_dir"); r.add_argument("video"); r.add_argument("plan")
    a = ap.parse_args(argv)
    _dev_load_key()
    prog = lambda p, m="": print(f"[{p:5.1f}%] {m}", file=sys.stderr, flush=True)
    sid, tp, mp4, dur, rel = source_info(a.source_dir)
    words = load_words(tp)
    dur = dur or (words[-1]["e"] + 1)
    if a.cmd == "scan":
        res = run_auto_edit(a.source_dir, a.n, watch=a.watch, progress=prog)
        for c in res["candidates"]:
            print(f"{c['source_start']:8.2f}-{c['source_end']:8.2f} {c['score']:5.1f}  {c['title']}")
        print(json.dumps({"cost": res["cost"], "elapsed_s": res["elapsed_s"]}))
        return 0
    cand = _load_cand(a.candidate, a.pick)
    if a.cmd == "hooks":
        print(json.dumps(suggest_hooks(cand, words, source_id=sid, progress=prog), ensure_ascii=False, indent=1))
    elif a.cmd == "plan":
        print(json.dumps(plan_edit(cand, words, a.hook, duration=dur, source_id=sid, progress=prog), ensure_ascii=False, indent=1))
    elif a.cmd == "verify":
        v = watch_verify(cand, mp4, words, source_id=sid, progress=prog)
        print(json.dumps(apply_watch(cand, v, words, dur)["ai"]["watch"], ensure_ascii=False, indent=1))
    elif a.cmd == "review":
        plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
        print(json.dumps(review_render(a.video, plan, words, source_id=sid, progress=prog), ensure_ascii=False, indent=1))
    print(json.dumps(cost_summary()), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
