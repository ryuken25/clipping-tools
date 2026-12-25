"""Caption proofreader for Indonesian colloquial ASR (reusable by any render script).

    from caption_proof import proof_words, apply_overrides
    fixed, changes = proof_words(words, context_before, context_after,
                                 audio_path=<wav/mp4>, audio_offset=<seconds in that file where words t=0 sits>)
    # words: [{"start","end","text"}] clip-relative; fixed has the SAME timings (1:1), except an accepted merge/split.

CLI:
    python caption_proof.py <source_dir> <start_s> <end_s> [--out proof.json] [--words words.json]
                            [--asr-model large-v3] [--check-model medium] [--no-llm-cache]
    -> prints proposed changes + verdict, writes <out>.json:
       {"overrides": [{"op","start","end","old","new"}...], "changes": [... with status/why ...], "words": fixed}
    apply_overrides(words, json["overrides"]) re-applies the accepted word overrides on a fresh words list (by start time).

How it works: AI (text only) proposes corrections of OBVIOUS ASR errors (names, slang, broken words). Each proposal is
validated: (1) structure (1 word -> 1 word; merge of two neighbours; split only when ASR agrees), (2) accept when it is a
small edit (<= 2 chars / ratio >= 0.75) OR a faster-whisper re-ASR of just that audio span (independent model) hears
the new word. Everything is logged in `changes` (accepted/rejected + reason). The API key is read at runtime from
AI_API_KEY (or .env) and is never printed or written.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL = ""
CACHE_DIR = HERE / "ai_out" / "caption_proof_cache"
PROOF_VERSION = "p1"

SYSTEM = (
    "You proofread automatic speech recognition (ASR) subtitles of Indonesian COLLOQUIAL speech (podcast, slang: gua/lu, "
    "bego, tolol, bener, dateng, kayak, nih, dong...). Correct ONLY obvious ASR mistakes: misheard names, slang spelled wrong, "
    "broken or half words, a word that makes no sense in context but sounds like a slang word. "
    "Hard rules: keep the speaker's words (never rewrite meaning, never paraphrase, never add new words, never remove or "
    "censor or soften words, never fix grammar or formal-ise slang such as gua/lu/gak/udah/nggak). Prefer NO change when unsure. "
    "Operations: 'replace' = word index i gets a new single word (same timing); 'merge' = words i and i+1 are one word that ASR split "
    "('ke tem' + 'en' -> 'temen'); 'split' = ONE word is really two words that ASR glued together "
    "(only when really obvious, 'new' has the two words separated by a space); "
    "'insert' = ONE short word that ASR clearly dropped goes right AFTER word i ('padahal [lu] bego juga'; only when you are sure the speaker said it). "
    "Output JSON: {\"changes\":[{\"i\":int,\"op\":\"replace|merge|split|insert\",\"old\":str,\"new\":str,\"reason\":str}]}. "
    "'old' must equal the current word(s) (for merge both words joined by a space). No punctuation in 'new'."
)


# --------------------------------------------------------------------------- helpers
def _norm(s: str) -> str:
    return re.sub(r"[^0-9a-z]", "", s.lower())


def edit_distance(a: str, b: str) -> int:
    a, b = _norm(a), _norm(b)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def sim(a: str, b: str) -> float:
    a, b = _norm(a), _norm(b)
    return difflib.SequenceMatcher(None, a, b).ratio() if a or b else 1.0


def _load_key() -> None:
    import model_router
    model_router.apply_env()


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


def _router_model() -> str:
    """Model chosen by model_router for JSON text work (env override AI_TEXT_MODEL still wins)."""
    try:
        import model_router as _R
        ch = _R.chain("text_json")
        tc = [m for m in _R._cfg_list(_R.load_config(), "tag_chains", "caption_proof") if m in ch]   # per-step order (config tag_chains)
        if tc:
            return tc[0]
        if ch:
            return ch[0]
    except Exception:  # noqa: BLE001
        pass
    return MODEL


def _llm_json(system: str, user: str, use_cache: bool = True, retries: int = 3, timeout: int = 120) -> dict:
    """One text call through model_router.call_with_fallback (cheapest model that passed the gate; falls back on errors). Cached by prompt hash."""
    h = hashlib.sha256("\0".join((PROOF_VERSION, _router_model(), system, user)).encode("utf-8")).hexdigest()[:24]
    cp = CACHE_DIR / f"{h}.json"
    if use_cache and cp.is_file():
        try:
            return json.loads(cp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    _load_key()
    key = os.environ.get("AI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("AI_API_KEY is not set")

    def build(m):
        return {"messages": [{"role": "system", "content": system + "\nOutput exactly one valid JSON object. No markdown."},
                             {"role": "user", "content": user}],
                "max_completion_tokens": 3000, "temperature": 0.1,
                "thinking": {"type": "disabled"}, "custom_params": {"thinking": {"type": "disabled"}},
                "reasoning": {"effort": "none"}, "response_format": {"type": "json_object"}}

    def parse(res, m):
        content = res["choices"][0]["message"]["content"]
        if isinstance(content, list):
            content = "\n".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
        return _parse_json(content)

    import model_router as _R
    try:
        parsed, _meta = _R.call_with_fallback("text_json", build, parse, tag="caption_proof", timeout=max(timeout, 150),
                                              attempts_per_model=2)
    except Exception as e:  # noqa: BLE001 - never print provider bodies
        raise RuntimeError(f"caption_proof LLM call failed ({str(e)[:120]})") from None
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cp.write_text(json.dumps(parsed, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass
    return parsed


# --------------------------------------------------------------------------- re-ASR cross-check
_ENGINES: dict = {}


def _engine(name: str):
    if name not in _ENGINES:
        from faster_whisper import WhisperModel
        try:
            _ENGINES[name] = WhisperModel(name, device="cuda", compute_type="float16")
        except Exception:
            _ENGINES[name] = WhisperModel(name, device="cpu", compute_type="int8")
    return _ENGINES[name]


def reasr_span(audio_path: str | Path, t0: float, t1: float, model: str = "medium", pad: float = 0.9) -> list[dict]:
    """Word-level faster-whisper on just [t0, t1] (+pad each side) of the audio file (seconds in THAT file).
    Returns words overlapping [t0-0.1, t1+0.1] with times in the same file clock."""
    a = max(0.0, t0 - pad)
    wav = Path(os.environ.get("TEMP", ".")) / f"cproof_{os.getpid()}_{int(t0 * 1000)}.wav"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{a:.3f}", "-t", f"{t1 + pad - a:.3f}",
                    "-i", str(audio_path), "-vn", "-ac", "1", "-ar", "16000", str(wav)], check=True)
    try:
        segs, _ = _engine(model).transcribe(str(wav), language=(None if os.environ.get("CLIPPER_LANG") == "auto" else os.environ.get("CLIPPER_LANG") or "id"), word_timestamps=True, beam_size=5,
                                            condition_on_previous_text=False)
        out = [{"start": a + w.start, "end": a + w.end, "text": w.word.strip()} for s in segs for w in (s.words or []) if w.word.strip()]
    finally:
        try:
            wav.unlink()
        except OSError:
            pass
    return [w for w in out if w["end"] >= t0 - 0.1 and w["start"] <= t1 + 0.1]


# --------------------------------------------------------------------------- core
def _split_punct(text: str) -> tuple[str, str, str]:
    m = re.match(r"^(\W*)(.*?)(\W*)$", text, flags=re.S)
    return m.group(1), m.group(2), m.group(3)


def _recase(old_core: str, new_core: str) -> str:
    if old_core[:1].isupper() and not old_core.isupper():
        return new_core[:1].upper() + new_core[1:]
    if old_core.isupper() and len(old_core) > 1:
        return new_core.upper()
    return new_core


def proof_words(words: list[dict], context_before: str = "", context_after: str = "", *,
                audio_path: str | Path | None = None, audio_offset: float = 0.0, check_model: str = "medium",
                use_llm_cache: bool = True, small_edit: int = 2, log=None,
                locked: list[tuple[float, float]] | None = None) -> tuple[list[dict], list[dict]]:
    """Return (fixed_words, changes). Never raises on LLM/ASR failure (returns the input words + a 'error' change).
    Edit Video: words with word["locked"] (or overlapping a `locked` (start, end) range, same time base as the words) are the user's: never changed."""
    log = log or (lambda m: None)
    fixed = [dict(w) for w in words]
    changes: list[dict] = []
    if not words:
        return fixed, changes
    listing = " ".join(f"{i}:{w['text']}" for i, w in enumerate(words))
    user = (f"Context before the clip: {context_before or '(none)'}\nContext after the clip: {context_after or '(none)'}\n"
            f"Clip words (index:word), in order:\n{listing}\n\nList only the corrections that are needed.")
    try:
        proposal = _llm_json(SYSTEM, user, use_cache=use_llm_cache)
        props = proposal.get("changes") or []
    except Exception as e:  # noqa: BLE001
        changes.append({"status": "error", "why": f"LLM failed: {e}"})
        return fixed, changes

    ops = []  # validated structural ops, applied afterwards (indexes refer to the ORIGINAL list)
    used: set[int] = set()
    for p in props:
        rec = {"i": p.get("i"), "op": p.get("op", "replace"), "old": p.get("old"), "new": p.get("new"),
               "reason": p.get("reason", ""), "status": "rejected", "why": ""}
        changes.append(rec)
        try:
            i = int(p["i"])
            op = rec["op"]
            new = str(p["new"]).strip()
            assert 0 <= i < len(words)
        except Exception:  # noqa: BLE001
            rec["why"] = "malformed proposal"
            continue
        if not new or not re.search(r"[0-9A-Za-z]", new) or "*" in new:
            rec["why"] = "empty/censored new text"
            continue
        n_old = 2 if op == "merge" else 1
        if op == "merge" and i + 1 >= len(words):
            rec["why"] = "merge past the end"
            continue
        if any(k in used for k in range(i, i + n_old)):
            rec["why"] = "overlaps another change"
            continue
        if any(_is_locked(words[k], locked) for k in range(i, min(len(words), i + n_old + (1 if op == "insert" else 0)))):
            rec["why"] = "locked by a user edit"
            continue
        if any(words[k].get("locked") for k in range(i, min(len(words), i + n_old + (1 if op == "insert" else 0)))):
            rec["why"] = "locked by user edit (Edit Video)"      # the user's edit is the top override layer: never touched by the proofreader
            continue
        old_text = " ".join(words[k]["text"] for k in range(i, i + n_old))
        old_core = " ".join(_split_punct(words[k]["text"])[1] for k in range(i, i + n_old))
        new_tokens = new.split()
        if op in ("replace", "merge") and len(new_tokens) != 1:
            rec["why"] = f"{op} must give exactly one word"
            continue
        if op == "split" and len(new_tokens) != 2:
            rec["why"] = "split must give exactly two words"
            continue
        if op == "insert" and len(new_tokens) != 1:
            rec["why"] = "insert must be exactly one word"
            continue
        if op not in ("replace", "merge", "split", "insert"):
            rec["why"] = "unknown op"
            continue
        # meaning guard: refuse a replacement that is not related to the old sound at all unless the ASR agrees
        d = edit_distance(old_core.replace(" ", ""), new.replace(" ", ""))
        ratio = sim(old_core.replace(" ", ""), new.replace(" ", ""))
        small = d <= small_edit or ratio >= 0.75
        t0, t1 = words[i]["start"], words[i + n_old - 1]["end"]
        if op == "insert" and i + 1 < len(words):
            t1 = words[i + 1]["end"]  # the dropped word sits between word i and word i+1
        asr_ok, asr_text = None, ""
        if audio_path:
            try:
                heard = reasr_span(audio_path, audio_offset + t0, audio_offset + t1, check_model)
                asr_text = " ".join(h["text"] for h in heard)
                asr_ok = any(sim(h["text"], t) >= 0.8 for h in heard for t in new_tokens) or sim(asr_text, new) >= 0.8
                rec["asr_heard"] = asr_text
            except Exception as e:  # noqa: BLE001
                rec["asr_heard"] = f"(re-ASR failed: {type(e).__name__})"
        rec.update(edit_distance=d, ratio=round(ratio, 2), asr_agrees=asr_ok)
        if op in ("split", "insert"):
            if not asr_ok:
                rec["why"] = f"{op} needs the re-ASR to hear the word"
                continue
        elif not (small or asr_ok):
            rec["why"] = f"big edit (d={d}, ratio={ratio:.2f}) and re-ASR heard '{asr_text}'"
            continue
        rec["status"] = "accepted"
        rec["why"] = ("small edit" if small else "") + (" + " if small and asr_ok else "") + ("ASR agrees" if asr_ok else "")
        rec["old"], rec["new"] = old_text, new
        used.update(range(i, i + n_old))
        ops.append((i, op, new_tokens, old_core))

    # apply (descending so indexes stay valid)
    for i, op, toks, old_core in sorted(ops, key=lambda o: -o[0]):
        if op == "replace":
            pre, core, post = _split_punct(fixed[i]["text"])
            fixed[i]["text"] = pre + _recase(core, toks[0]) + post
            fixed[i]["proof"] = True
        elif op == "merge":
            a, b = fixed[i], fixed[i + 1]
            pre, core, _ = _split_punct(a["text"])
            _, _, post = _split_punct(b["text"])
            fixed[i:i + 2] = [{"start": a["start"], "end": b["end"], "text": pre + _recase(core, toks[0]) + post, "proof": True}]
        elif op == "insert":  # borrow the tail of word i (<= 0.12 s, <= 35% of it) for the dropped word
            w = fixed[i]
            take = min(0.12, 0.35 * (w["end"] - w["start"]))
            mid = round(w["end"] - take, 3)
            pre, core, post = _split_punct(w["text"])
            fixed[i:i + 1] = [dict(w, end=mid), {"start": mid, "end": w["end"], "text": _recase(core, toks[0]) if False else toks[0], "proof": True}]
        else:  # split: divide the span proportionally to the letter count
            w = fixed[i]
            pre, core, post = _split_punct(w["text"])
            n0, n1 = max(1, len(toks[0])), max(1, len(toks[1]))
            mid = w["start"] + (w["end"] - w["start"]) * n0 / (n0 + n1)
            fixed[i:i + 1] = [{"start": w["start"], "end": round(mid, 3), "text": pre + _recase(core, toks[0]), "proof": True},
                              {"start": round(mid, 3), "end": w["end"], "text": toks[1] + post, "proof": True}]
    return fixed, changes


def _is_locked(w: dict, locked) -> bool:
    if w.get("locked"):
        return True
    return any(w["start"] < b and w["end"] > a for a, b in (locked or []))


def make_overrides(words: list[dict], changes: list[dict]) -> list[dict]:
    """Accepted changes as time-keyed overrides: [{"op","start","end","old","new"}] (robust to re-indexing)."""
    out = []
    for c in changes:
        if c.get("status") != "accepted":
            continue
        i = int(c["i"])
        n = 2 if c["op"] == "merge" else 1
        out.append({"op": c["op"], "start": words[i]["start"], "end": words[i + n - 1]["end"], "old": c["old"], "new": c["new"]})
    return out


def apply_overrides(words: list[dict], overrides: list[dict], locked: list[tuple[float, float]] | None = None) -> list[dict]:
    """Re-apply accepted overrides (from the CLI json) to a fresh word list, matching by start time (+-30 ms). Locked words are skipped."""
    fixed = [dict(w) for w in words]
    for o in sorted(overrides, key=lambda o: -o["start"]):
        idx = next((k for k, w in enumerate(fixed) if abs(w["start"] - o["start"]) < 0.03), None)
        if idx is None or _is_locked(fixed[idx], locked):
            continue
        toks = o["new"].split()
        if o["op"] == "replace":
            pre, core, post = _split_punct(fixed[idx]["text"])
            fixed[idx]["text"] = pre + _recase(core, toks[0]) + post
        elif o["op"] == "merge" and idx + 1 < len(fixed):
            a, b = fixed[idx], fixed[idx + 1]
            pre, core, _ = _split_punct(a["text"])
            fixed[idx:idx + 2] = [{"start": a["start"], "end": b["end"], "text": pre + _recase(core, toks[0]) + _split_punct(b["text"])[2]}]
        elif o["op"] == "insert":
            w = fixed[idx]
            mid = round(w["end"] - min(0.12, 0.35 * (w["end"] - w["start"])), 3)
            fixed[idx:idx + 1] = [dict(w, end=mid), {"start": mid, "end": w["end"], "text": toks[0]}]
        elif o["op"] == "split" and len(toks) == 2:
            w = fixed[idx]
            pre, core, post = _split_punct(w["text"])
            n0, n1 = max(1, len(toks[0])), max(1, len(toks[1]))
            mid = w["start"] + (w["end"] - w["start"]) * n0 / (n0 + n1)
            fixed[idx:idx + 1] = [{"start": w["start"], "end": round(mid, 3), "text": pre + _recase(core, toks[0])},
                                  {"start": round(mid, 3), "end": w["end"], "text": toks[1] + post}]
    return fixed


# --------------------------------------------------------------------------- CLI
def _words_for_range(source_dir: Path, start: float, end: float, model: str, cache: Path) -> list[dict]:
    if cache.is_file():
        return json.loads(cache.read_text(encoding="utf-8"))
    video = source_dir / "source.mp4"
    wav = cache.with_suffix(".16k.wav")
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}",
                    "-i", str(video), "-vn", "-ac", "1", "-ar", "16000", str(wav)], check=True)
    segs, _ = _engine(model).transcribe(str(wav), language=(None if os.environ.get("CLIPPER_LANG") == "auto" else os.environ.get("CLIPPER_LANG") or "id"), word_timestamps=True, beam_size=5)
    words = [{"start": round(w.start, 3), "end": round(w.end, 3), "text": w.word.strip()} for s in segs for w in (s.words or []) if w.word.strip()]
    for w in words:  # glue "-bunga" continuations to the previous token
        pass
    merged: list[dict] = []
    for w in words:
        if w["text"].startswith("-") and merged:
            merged[-1]["text"] = merged[-1]["text"].rstrip(".,?!") + w["text"]
            merged[-1]["end"] = w["end"]
        else:
            merged.append(w)
    cache.write_text(json.dumps(merged, ensure_ascii=False), encoding="utf-8")
    return merged


def _context(source_dir: Path, start: float, end: float) -> tuple[str, str]:
    p = source_dir / "transcript-segments.json"
    if not p.is_file():
        return "", ""
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        segs = data if isinstance(data, list) else data.get("segments", [])        # VTT sources store a plain list of cues
        before = " ".join(s.get("text", "") for s in segs if start - 25 <= float(s.get("start", 0)) < start)
        after = " ".join(s.get("text", "") for s in segs if end <= float(s.get("start", 0)) < end + 20)
        return before.strip()[-400:], after.strip()[:300]
    except Exception:  # noqa: BLE001
        return "", ""


def main(argv: list[str]) -> int:
    args = [a for a in argv if not a.startswith("--")]
    opt = {a.split("=", 1)[0]: a.split("=", 1)[1] for a in argv if a.startswith("--") and "=" in a}
    if len(args) < 3:
        print(__doc__)
        return 2
    source_dir, start, end = Path(args[0]), float(args[1]), float(args[2])
    out = Path(opt.get("--out", f"caption_proof_{source_dir.name}_{int(start)}_{int(end)}.json"))
    if opt.get("--words"):
        words = json.loads(Path(opt["--words"]).read_text(encoding="utf-8"))
    else:
        words = _words_for_range(source_dir, start, end, opt.get("--asr-model", "large-v3"), out.with_suffix(".words.json"))
    before, after = _context(source_dir, start, end)
    fixed, changes = proof_words(words, before, after, audio_path=source_dir / "source.mp4", audio_offset=start,
                                 check_model=opt.get("--check-model", "medium"), use_llm_cache="--no-llm-cache" not in argv)
    overrides = make_overrides(words, changes)
    out.write_text(json.dumps({"source": source_dir.name, "start": start, "end": end, "overrides": overrides,
                               "changes": changes, "words": fixed}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(words)} words, {len(changes)} proposed, {len(overrides)} accepted -> {out}")
    for c in changes:
        print(f"  [{c.get('status')}] {c.get('op')} #{c.get('i')}: {c.get('old')!r} -> {c.get('new')!r} | {c.get('why')} | heard={c.get('asr_heard', '')!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
