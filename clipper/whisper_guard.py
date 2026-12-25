"""Whisper hallucination filter shared by every path (auto_clip, rerender_extended, editor re-renders: it runs inside pipeline.render_clip_v2).

Rules (data in data/whisper_hallucinations.json, nothing show-specific in code):
  1. stock closing phrases ('sampai jumpa di video selanjutnya', 'terima kasih telah menonton' ...) as a run of words anywhere in the clip;
     the short ones ('terima kasih', 'sampai jumpa') only inside the last tail.window_s seconds;
  2. words that mix letters and digits ('BROTH3RMAX');
  3. words with a high no_speech_prob (segment level, stored by v2_transcribe_words as w["nsp"]) or outside the VAD speech segments;
  4. one short isolated word in the tail of the clip (gap > 0.6 s on both sides, < 0.7 s long).
filter_words returns (kept, dropped) where dropped = [{text, start, end, rule, why}]; the renderer writes them to <slug>-whisper-filter.json
and clip_qa prints them in the QA report ('Kata yang dibuang dicatat di log QA').
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "whisper_hallucinations.json"
# short band / brand style tokens ('2PM', 'ST12', 'K3') are real words, not 'BROTH3RMAX' style garbage
_SHORT_NAME = re.compile(r"^(?:\d{1,2}[A-Za-z]{2,3}|[A-Za-z]{1,2}\d{1,3})$")
_FALLBACK = {"stock_phrases": ["sampai jumpa di video selanjutnya", "terima kasih telah menonton", "thanks for watching", "subtitle by", "amara.org"],
             "stock_phrases_tail_only": [], "mixed_letters_digits": True, "no_speech_prob_max": 0.6,
             "vad": {"enabled": True, "pad_s": 0.25}, "tail": {"window_s": 4.0, "isolated_gap_s": 0.6, "max_word_s": 0.7}}


def load_rules(path: Path | None = None) -> dict:
    try:
        raw = json.loads(Path(path or DATA).read_text(encoding="utf-8"))
        out = json.loads(json.dumps(_FALLBACK))
        for k, v in raw.items():
            if k.startswith("_"):
                continue
            if isinstance(v, dict) and isinstance(out.get(k), dict):
                out[k].update(v)
            else:
                out[k] = v
        return out
    except Exception:  # noqa: BLE001 - a missing/broken data file must not break a render
        return json.loads(json.dumps(_FALLBACK))


def _tok(text: str) -> str:
    return re.sub(r"[^\w]", "", str(text).lower())


def vad_spans(source: Path, start: float, duration: float) -> list[tuple[float, float]] | None:
    """Silero VAD (shipped with faster-whisper) speech spans in clip seconds; None when VAD is unavailable."""
    try:
        import numpy as np
        from faster_whisper.vad import VadOptions, get_speech_timestamps
        r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", str(source), "-vn", "-ac", "1", "-ar", "16000",
                            "-f", "f32le", "-"], capture_output=True, timeout=180)
        x = np.frombuffer(r.stdout, dtype=np.float32)
        if x.size < 16000:
            return None
        ts = get_speech_timestamps(x, VadOptions(min_silence_duration_ms=300, speech_pad_ms=200))
        return [(c["start"] / 16000.0, c["end"] / 16000.0) for c in ts]
    except Exception:  # noqa: BLE001
        return None


def filter_words(words: list[dict], *, spans: list[tuple[float, float]] | None = None, rules: dict | None = None,
                 clip_len: float | None = None) -> tuple[list[dict], list[dict]]:
    """words: [{start, end, text, nsp?}] in clip seconds.  spans: VAD speech spans (clip seconds) or None (rule 3b skipped)."""
    R = rules or load_rules()
    words = list(words or [])
    if not words:
        return [], []
    toks = [_tok(w.get("text", "")) for w in words]
    drop: dict[int, tuple[str, str]] = {}
    end_t = clip_len if clip_len is not None else max(float(w["end"]) for w in words)
    tail_from = end_t - float(R["tail"]["window_s"])

    def mark(i, rule, why):
        drop.setdefault(i, (rule, why))

    for ph in R.get("stock_phrases", []):
        pt = [_tok(t) for t in ph.split() if _tok(t)]
        n = len(pt)
        for i in range(len(toks) - n + 1):
            if n and toks[i:i + n] == pt:
                for k in range(i, i + n):
                    mark(k, "stock_phrase", ph)
    for ph in R.get("stock_phrases_tail_only", []):
        pt = [_tok(t) for t in ph.split() if _tok(t)]
        n = len(pt)
        for i in range(len(toks) - n + 1):
            if n and toks[i:i + n] == pt and float(words[i]["start"]) >= tail_from:
                for k in range(i, i + n):
                    mark(k, "stock_phrase_tail", ph)
    for i, w in enumerate(words):
        t = str(w.get("text", ""))
        if t.startswith("["):          # [tertawa] style markers are not words
            continue
        if R.get("mixed_letters_digits", True) and re.search(r"[A-Za-z]", t) and re.search(r"\d", t) and not _SHORT_NAME.match(re.sub(r"[^\w]", "", t)):
            mark(i, "letters_digits", t)
            continue
        nsp = w.get("nsp")
        if nsp is not None and float(nsp) >= float(R["no_speech_prob_max"]):
            mark(i, "no_speech_prob", f"{float(nsp):.2f}")
            continue
        if spans is not None and R.get("vad", {}).get("enabled", True) and re.search(r"\w", t):
            c = (float(w["start"]) + float(w["end"])) / 2.0
            pad = float(R["vad"]["pad_s"])
            if not any(a - pad <= c <= b + pad for a, b in spans):
                mark(i, "outside_vad", f"{c:.2f}s")
                continue
        try:   # one short isolated word in the tail
            if float(w["start"]) >= tail_from and i > 0:
                gp = float(w["start"]) - float(words[i - 1]["end"])
                gn = float(words[i + 1]["start"]) - float(w["end"]) if i + 1 < len(words) else 99.0
                if gp > float(R["tail"]["isolated_gap_s"]) and gn > float(R["tail"]["isolated_gap_s"]) and float(w["end"]) - float(w["start"]) < float(R["tail"]["max_word_s"]):
                    mark(i, "isolated_tail_word", f"gap {gp:.1f}/{gn:.1f}s")
        except (KeyError, TypeError, ValueError):
            pass
    kept = [w for i, w in enumerate(words) if i not in drop]
    dropped = [{"text": str(words[i].get("text", "")), "start": round(float(words[i]["start"]), 2), "end": round(float(words[i]["end"]), 2),
                "rule": r, "why": y} for i, (r, y) in sorted(drop.items())]
    return kept, dropped
