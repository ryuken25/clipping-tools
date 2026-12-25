"""Singing detection: where a speaker SINGS inside a source, so a clip never ends in the middle of a song and never jump-cuts a held note.

Two signals, no model call:
  1. the YouTube captions tag sung lines ([bernyanyi], [musik], [bernyanyi dalam bahasa ...]); a tag marks the cue that was sung,
  2. the audio: sung notes hold a steady pitch for >= 0.24 s (speech glides), measured with pyin on the 16 kHz mono audio around the clip.
A span is the union of both signals (steady-pitch windows are only trusted near a caption tag, or when they are long and dense, because speech sometimes plateaus too).

`adjust_candidate(cand, ...)` is the rule the pipeline uses:
  * the clip ends inside a song (or within 1 s of its last note)  ->  it runs to the end of the song, then the reaction, then the end of that sentence;
  * a clip that contains singing is at least MIN_SING_CLIP_S long (the reaction after the song is what makes it funny) and at most MAX_SING_CLIP_S;
  * nothing inside a song is jump-cut (only real silence is ever skipped): `keep_points` feeds the plan's keep_pauses.
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

MIN_SING_CLIP_S = 40.0
MAX_SING_CLIP_S = 120.0
REACT_S = 2.5                   # reaction kept after the last sung note
END_PAD_S = 0.35                # room after the last word of the closing sentence (the QA gate wants >= 0.2 s of tail)
TAG_RX = re.compile(r"\[(?:bernyanyi|menyanyi|musik|music|singing|nyanyi)[^\]]*\]", re.I)
APP_DIR = Path(__file__).resolve().parent
_cache: dict[tuple, list[dict]] = {}


def _segments(sdir: Path) -> list[dict]:
    try:
        d = json.loads((sdir / "transcript-segments.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [x for x in (d.get("segments", []) if isinstance(d, dict) else d) if isinstance(x, dict)]


def tag_points(sdir: Path, a: float, b: float) -> list[tuple[float, float]]:
    """(start, end) of caption cues tagged as singing / music inside [a, b]."""
    out = []
    for s in _segments(sdir):
        try:
            st, en = float(s["start"]), float(s["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if en >= a and st <= b and TAG_RX.search(str(s.get("text", ""))):
            out.append((st, max(en, st + 0.5)))
    return out


def stable_pitch(wav: Path, t0: float) -> list[tuple[float, float]]:
    """Seconds per 1 s window (source time) of the share of frames inside a steady-pitch run (>= 0.24 s within 0.35 semitone).  [] when librosa is missing."""
    try:
        import librosa
        import numpy as np
        y, sr = librosa.load(str(wav), sr=16000)
        hop = 320
        f0, vf, _ = librosa.pyin(y, fmin=75, fmax=700, sr=sr, frame_length=1024, hop_length=hop)
    except Exception:  # noqa: BLE001 - no librosa / unreadable audio: the caption tags alone still work
        return []
    st = np.where(vf, 12 * np.log2(np.where(vf, f0, 1) / 55.0), np.nan)
    n = len(st)
    stab = np.zeros(n, bool)
    i = 0
    while i < n:
        if np.isnan(st[i]):
            i += 1
            continue
        j = i
        while j + 1 < n and not np.isnan(st[j + 1]) and abs(st[j + 1] - st[j]) < 0.35:
            j += 1
        if j - i + 1 >= 12:
            stab[i:j + 1] = True
        i = j + 1
    return [(t0 + w, float(stab[w * 50:(w + 1) * 50].mean())) for w in range(n // 50)]


def _merge(spans: list[list[float]], gap: float) -> list[list[float]]:
    out: list[list[float]] = []
    for s, e in sorted(spans):
        if out and s - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def detect(sdir: Path, a: float, b: float, *, use_audio: bool = True) -> list[dict]:
    """Singing spans [{s, e, src}] overlapping [a, b] (source seconds)."""
    key = (str(sdir), round(a), round(b), use_audio)
    if key in _cache:
        return _cache[key]
    tags = tag_points(sdir, a - 20, b + 30)
    win: list[tuple[float, float]] = []
    if use_audio and (sdir / "source.mp4").is_file():
        t0 = max(0.0, a - 15)
        wav = APP_DIR / "work" / f"sing-{sdir.name}-{int(t0)}-{int(b + 30)}.wav"
        try:
            wav.parent.mkdir(exist_ok=True)
            if not wav.is_file():
                subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{t0:.2f}", "-t", f"{b + 30 - t0:.2f}", "-i", str(sdir / "source.mp4"),
                                "-vn", "-ac", "1", "-ar", "16000", str(wav)], check=True, timeout=300)
            win = stable_pitch(wav, t0)
        except Exception:  # noqa: BLE001
            win = []
        finally:
            try:
                wav.unlink(missing_ok=True)
            except OSError:
                pass
    # audio seeds: 3 s of windows averaging >= 0.33 steady pitch; trusted when a caption tag lies within 6 s, or when the run lasts >= 6 s
    seeds: list[list[float]] = []
    for i in range(len(win) - 2):
        if sum(x[1] for x in win[i:i + 3]) / 3 >= 0.33:
            seeds.append([win[i][0], win[i + 3 - 1][0] + 1.0])
    seeds = _merge(seeds, 1.0)
    audio = [s for s in seeds if (s[1] - s[0] >= 6.0) or any(abs(t[0] - s[0]) < 6 or s[0] <= t[0] <= s[1] for t in tags)]
    spans = _merge([[t[0], t[1]] for t in tags] + audio, 3.0)
    out = []
    for s, e in spans:
        if e - s >= 2.0 and e >= a and s <= b:
            out.append({"s": round(s, 2), "e": round(e, 2), "src": "tag+audio" if audio and tags else "tag" if tags else "audio"})
    _cache[key] = out
    return out


def sentence_end(words: list[dict], t: float, limit: float = 4.0) -> float:
    """First word end >= t that finishes a sentence (. ? !) within `limit` seconds, else the first word end >= t."""
    ws = [w for w in words if w["e"] >= t - 0.01]
    if not ws:
        return t
    for w in ws:
        if w["e"] - t > limit:
            break
        if re.search(r"[.?!]$", str(w["t"]).strip()):
            return float(w["e"]) + END_PAD_S
    return float(ws[0]["e"]) + END_PAD_S


def adjust_candidate(cand: dict, sdir: Path, words: list[dict], duration: float, *, use_audio: bool = True) -> dict | None:
    """Apply the singing rules to a Director candidate in place.  Returns {spans, old_end, new_end, reason} when something changed or singing is in the clip, else None."""
    s0, e0 = float(cand["source_start"]), float(cand["source_end"])
    spans = detect(sdir, s0, e0 + 25.0, use_audio=use_audio)
    inside = [x for x in spans if x["e"] > s0 and x["s"] < e0]
    if not inside:
        return None
    end = e0
    reason = ""
    last = max(inside, key=lambda x: x["e"])
    if last["e"] > e0 - 1.0:                                         # ends inside the song or right after its last note
        end = max(end, last["e"] + REACT_S)
        reason = f"klip berhenti di tengah nyanyian (nyanyi sampai {last['e']:.1f} dtk), diperpanjang sampai nyanyian selesai + reaksi"
    if end - s0 < MIN_SING_CLIP_S:
        end = max(end, s0 + MIN_SING_CLIP_S)
        reason = (reason + "; " if reason else "") + f"klip dengan nyanyian minimal {MIN_SING_CLIP_S:.0f} dtk"
    end = min(sentence_end(words, end), s0 + MAX_SING_CLIP_S, duration or 1e9)
    info = {"spans": inside, "old_end": e0, "new_end": round(end, 2), "reason": reason}
    cand["singing"] = inside
    if end > e0 + 0.05:
        cand["source_end"] = round(end, 2)
        cand["range_locked"] = True            # the end is now deliberate: no ending decision / tail trimming may shorten it again
    return info


def keep_points(spans: list[dict], clip_start: float, step: float = 0.35) -> list[float]:
    """Absolute source times along every song, for the plan's keep_pauses (the jump-cut stage never cuts a gap that holds one of them)."""
    pts: list[float] = []
    for x in spans:
        t = x["s"]
        while t <= x["e"]:
            pts.append(round(t, 2))
            t += step
    return pts


def voiced_points(sdir: Path, a: float, b: float, step: float = 0.3) -> list[float]:
    """Source times (every `step` s) where the audio is clearly VOICED and not quiet (pyin voiced share >= 0.5 in the window, rms >= 0.02).
    Sung words are often missing from the transcript (the caption cue only says [bernyanyi]), so the jump-cut stage sees a "gap" there; a gap that holds one of
    these points is sound, not silence, and is kept.  [] when librosa / ffmpeg are not available."""
    wav = APP_DIR / "work" / f"voiced-{sdir.name}-{int(a)}-{int(b)}.wav"
    try:
        wav.parent.mkdir(exist_ok=True)
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{a:.2f}", "-t", f"{b - a:.2f}", "-i", str(sdir / "source.mp4"),
                        "-vn", "-ac", "1", "-ar", "16000", str(wav)], check=True, timeout=300)
        import librosa
        import numpy as np
        y, sr = librosa.load(str(wav), sr=16000)
        hop = 320
        _f0, vf, _vp = librosa.pyin(y, fmin=75, fmax=700, sr=sr, frame_length=1024, hop_length=hop)
        rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=hop)[0]
    except Exception:  # noqa: BLE001
        return []
    finally:
        try:
            wav.unlink(missing_ok=True)
        except OSError:
            pass
    n = min(len(vf), len(rms))
    w = int(step / 0.02)
    pts = []
    for i in range(0, n - w + 1, w):
        if float(np.mean(vf[i:i + w])) >= 0.5 and float(np.mean(rms[i:i + w])) >= 0.02:
            pts.append(round(a + i * 0.02 + step / 2, 2))
    return pts
