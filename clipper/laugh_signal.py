"""Simple laughter detector (energy + 'no word' + syllable-rate modulation), used by the Director's ending decision.

Not a trained model: a laugh is a loud stretch that Whisper has no word for and whose amplitude envelope pulses at the 3-9 Hz syllable rate
("ha-ha-ha"); a long loud non-word stretch (>= 1.0 s, crowd laughter / applause-like) counts without the pulse test.  Calibrated on a few
podcast clips only (see CHANGES.md); the Director only uses it as a hint, the renderer has its own energy-based detector (pipeline.v4_detect_laughs).
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCES = HERE / "sources"
HOP = 0.02


def _env_db(x: np.ndarray, sr: int = 16000) -> np.ndarray:
    n = int(sr * HOP)
    m = (len(x) // n) * n
    f = x[:m].reshape(-1, n)
    return 20 * np.log10(np.sqrt((f ** 2).mean(axis=1)) + 1e-6)


def modulation_ratio(env_db: np.ndarray) -> float:
    """share of the envelope's (non-DC) modulation power that sits at 3-9 Hz (syllable rate of a laugh)."""
    e = 10 ** (np.asarray(env_db, dtype=float) / 20.0)
    if len(e) < 12:
        return 0.0
    e = e - e.mean()
    spec = np.abs(np.fft.rfft(e * np.hanning(len(e)), n=max(256, 1 << int(np.ceil(np.log2(len(e) * 4)))))) ** 2
    f = np.fft.rfftfreq(max(256, 1 << int(np.ceil(np.log2(len(e) * 4)))), d=HOP)
    tot = spec[(f >= 0.5) & (f <= 20.0)].sum()
    return float(spec[(f >= 3.0) & (f <= 9.0)].sum() / tot) if tot > 0 else 0.0


def detect(x: np.ndarray, t0: float, words: list[dict], fall_db: float = 12.0, sr: int = 16000) -> list[tuple]:
    """x: mono float audio (16 kHz) starting at absolute second t0.  words: [{s, e, t}] absolute seconds.
    Returns [(start, end, fall_end, score)] absolute seconds; `fall_end` = first time after the laugh peak where the level is `fall_db` below it (<= end + 1 s)."""
    db = _env_db(x, sr)
    n = len(db)
    if n < 10:
        return []
    covered = np.zeros(n, bool)
    for w in words:
        a = int((float(w["s"]) - t0 - 0.06) / HOP)
        b = int((float(w["e"]) - t0 + 0.06) / HOP) + 1
        if b > 0 and a < n:
            covered[max(0, a):min(n, b)] = True
    speech_db = float(np.median(db[covered])) if covered.sum() > 10 else float(np.percentile(db, 70))
    floor = float(np.percentile(db, 5))
    thr = max(speech_db - 10.0, floor + 6.0)
    loud = (~covered) & (db > thr)
    spans, i = [], 0
    while i < n:
        if not loud[i]:
            i += 1
            continue
        j, gap, k = i, 0, i
        while k < n and gap <= int(0.15 / HOP):
            if loud[k]:
                j, gap = k, 0
            else:
                gap += 1
            k += 1
        if (j - i) * HOP >= 0.35:
            spans.append((i, j + 1))
        i = j + 1
    out = []
    for a, b in spans:
        seg = db[a:b]
        mod = modulation_ratio(seg)
        dur = (b - a) * HOP
        if mod < 0.18 and dur < 1.0:
            continue
        pk = int(a + np.argmax(seg))
        fe = b
        while fe < min(n, b + int(1.0 / HOP)) and db[fe] > db[pk] - fall_db:
            fe += 1
        out.append((round(t0 + a * HOP, 2), round(t0 + b * HOP, 2), round(t0 + fe * HOP, 2), round(mod, 2)))
    return out


def detect_source(source_id: str, t0: float, t1: float, words: list[dict], fall_db: float = 12.0) -> list[tuple]:
    """Laughs in [t0, t1] of sources/<id>/source.mp4 (absolute seconds); words = the Director's word dicts ({s, e, t})."""
    src = SOURCES / source_id / "source.mp4"
    if not src.is_file() or t1 - t0 < 1.0:
        return []
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t0:.3f}", "-t", f"{t1 - t0:.3f}", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                       capture_output=True, timeout=120)
    x = np.frombuffer(r.stdout, dtype=np.float32).astype(np.float64)
    if x.size < 16000:
        return []
    return detect(x, t0, [w for w in words if t0 - 1 <= float(w["s"]) <= t1 + 1], fall_db)
