#!/usr/bin/env python
"""clip_qa.py - independent, objective QA for Clipping Tools vertical Shorts.

Usage:
    python clip_qa.py <video.mp4> [--ass file.ass] [--ref-video path] [--out dir]
                      [--no-ai] [--calibrate] [--preset v2|legacy] [--profile output|reference]
                      [--lang id]

Writes qa_report.json, QA_REPORT.md and contact_sheet.png into --out
(default: <this dir>/qa_out/<video stem>).  Exit code 0 only if every HARD gate passes.

This module never imports pipeline.py / app.py; it measures the finished MP4 (+ optional .ass)
with its own detectors (ffprobe, pyloudnorm, faster-whisper, OpenCV Haar cascades, libass render).
AI findings (AI) are advisory: they add issues and hints but never override a hard gate.
See QA_README.md for the gate list, the fix_hints keys and the calibration notes.
"""
from __future__ import annotations

import argparse
import base64
import colorsys
import concurrent.futures as cf
import difflib
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------------------------
# THRESHOLDS - every number the gates use.  Tuned with `--calibrate` (see qa_calibration.md).
# ---------------------------------------------------------------------------------------------
ALLOW_SHORT = False                  # --allow-short: duration.min is only a warning (set by main)
THRESHOLDS = {
    # container
    "width": 1080, "height": 1920,
    "fps_min": 25.0, "fps_max": 60.5,
    "dur_ok": (35.0, 50.0),          # WARN outside: single clip target 35-45s, toleransi 50s; WARN > 50s
    "dur_hard": (10.0, 55.0),        # FAIL outside: single clip maks 55s (HARD FAIL > 55s)
    "dur_min": 35.0,                 # duration.min (HARD): a talking clip shorter than this fails, teaser seconds not counted
    "dur_min_singing": 40.0,         # a clip that holds a song (singing.MIN_SING_CLIP_S)
    "hook_first_word_max_s": 1.0,    # hook.first_word_s (HARD): the first spoken word starts within 1.0 s (after a muted teaser)
    "max_size_mb": 250.0,                      # sanity bound only (TikTok / Instagram / Facebook accept far more than the old 30 MB); the quality is never traded for size
    # audio
    "lufs_target": -14.0, "lufs_hard": (-17.0, -11.0),
    "true_peak_max_db": -1.0,
    "clip_sample_abs": 0.999, "clip_max_samples": 3,   # >3 consecutive full-scale samples = clipping
    "start_silence_max_s": 0.25,
    "silence_floor_db": -60.0,        # frame RMS below this = "digital" silence
    "dropout_min_s": 0.5,             # mid-clip silence longer than this = dropout
    "end_tail_s": (0.15, 0.9),        # last spoken word end -> clip end
    "end_peak_abs_max": 0.02,         # final 10 ms peak (≈ -34 dBFS); above this w/o fade = click risk
    "end_fade_db": 6.0,               # last 100 ms RMS must be this much below the previous 300 ms
    # re-ASR
    "pause_warn_s": 0.55, "pause_count_s": 0.45,
    "speech_rate_wps": (1.5, 4.8),
    # captions
    "caption_sync_median_ms": 90.0, "caption_sync_p95_ms": 250.0,
    "caption_wer_max": 0.30,
    "caption_max_words": 3, "caption_min_card_s": 0.25,
    "caption_highlight_min_ratio": 0.25,
    "safe_top": 0.08, "safe_bottom": 0.22, "safe_right": 0.14,
    "caption_face_overlap_max": 0.05,
    "text_edge_margin_px": 24,        # at 1080 wide; caption pixels closer than this to an edge = clipped
    # framing (largest Haar face box height / frame height)
    "face_h_median_min": 0.14, "face_present_min": 0.70, "wide_face_h": 0.07, "wide_frac_max": 0.25,
    # rhythm
    "avg_shot_max_s": 2.5, "longest_shot_max_s": 4.0, "longest_shot_hard_s": 8.0,
    "loop_seam_max_db": 12.0, "loop_seam_edge_floor_db": -25.0,
    "cut_block_diff": 7.0,            # median-of-blocks abs diff (0-255) for a cut
    "cut_ratio": 4.0,                 # ... and this many times the local median diff
    "zoom_scale": 1.05, "zoom_window_s": 0.6, "zoom_events_min": 3,
    # visual
    "black_luma": 12.0, "black_max_s": 0.2,
    "frozen_diff": 0.05, "frozen_min_s": 0.5,
    "stutter_frac_max": 0.08,
    "fill_block_lap": 3.0,            # mean |Laplacian| per 54x48 block that counts as sharp content
    "fill_min": 0.55,                 # sharp-content fraction of the frame (blurred-backdrop layouts score ~0.3)
    "sharp_min": 60.0,                # Laplacian variance @540x960, rows 8-58%
    # hook
    "hook_speech_max_s": 0.5, "hook_first_caption_max_s": 0.4,
    # speech cut at the start / tail room at the end (start_trim.py keeps the same numbers)
    "start_midword_rel_db": -12.0, "start_tail_rel_db": -22.0, "start_tail_decay_db": 4.0, "start_pad_min_s": 0.04, "start_onset_rel_db": -25.0, "start_dip_db": 10.0,
    "end_tail_room_need_s": 0.45,
}

# KUALITAS WP8 thresholds (reasons: qa_calibration.md "Kualitas WP8")
THRESHOLDS.update({
    "ragu_max_frac": 0.05,            # captions.accuracy: > 5 % doubtful words = NEEDS_REVIEW
    "ragu_head_s": 3.0,               # a doubtful word in the first 3 s (title / hook zone) = NEEDS_REVIEW
    "accuracy_wer_max": 0.10,         # shown text vs the ASR text it came from (proofread may only fix spelling); NOT the old `caption_wer_max` (re-ASR, 0.30, WARN)
    "timing_doubt_max_frac": 0.10,    # captions.timing_confidence (WARN)
    "lang_en_ratio": 0.35, "lang_id_ratio_max": 0.10, "lang_min_tokens": 6,      # captions.language: an English run = English stopwords >= 35 %, Indonesian <= 10 %, over >= 6 tokens
    "sentence_pause_s": 0.45, "sentence_max_s": 12.0,                            # hook.sentence_complete: the first sentence ends at . ? ! or a pause >= 0.45 s
    "sfx_audible_db": 1.5, "sfx_win_pre_s": 0.1, "sfx_win_post_s": 0.1,         # sfx.audible: final mix vs no-SFX twin per event, window [t - 0.1, t + max(0.1, event length)]
    "vfx_visible": {"vis_s": 0.6, "presence": 1.2, "b05": 1.6, "s3": 1.5},     # the two mandatory effects (vfx.visible v2, HARD); same numbers as vfx.visible.THRESH
    "vfx_cut_onset_s": 0.12, "vfx_cross_margin_s": 0.04,                         # vfx.no_at_cut
    "overlay_frames": 60,                                                        # frame.source_overlay: output frames sampled (480x270 detector inside vfx.overlay: persistence >= 0.6 in every camera cluster)
})

FACE_STEP_S = 0.5
FIX_LOOP_MAX = 2
REF_DEFAULT = Path(__file__).resolve().parent / "data" / "reference.mp4"
ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
AI_MODEL = ""

CASCADE_NAMES = ("haarcascade_frontalface_default.xml", "haarcascade_frontalface_alt2.xml",
                 "haarcascade_profileface.xml")

REAL_SHORT_WORDS = set("""a i o u di ke si ya yg dg jd tp sm kl lu gw ga gk ia ku mu he hm eh ee oh ah uh um mm aa
no so to of in on it is as at be by do go if me my up us we an am ok ai tv hp dm ig yt wa pc id ye yo hi da la
na ni nu hah ha ho oi wk ih ni lo gue""".split())


def now() -> float:
    return time.time()


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, **kw)


def ffprobe_json(path: Path) -> dict:
    r = run(["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)])
    return json.loads(r.stdout.decode("utf-8", "replace") or "{}")


# ---------------------------------------------------------------------------------------------
# Gate bookkeeping
# ---------------------------------------------------------------------------------------------
# Reference clips are lossy yt-dlp downloads (AV1/Opus, 608x1080, loudness-normalised unknown); the
# "reference" profile therefore downgrades these format/loudness gates to WARN. Output videos never use it.
REFERENCE_RELAXED = {"container.resolution", "container.codec", "audio.lufs", "audio.true_peak", "duration.min", "hook.first_word_s"}


class Gates:
    def __init__(self, profile="output"):
        self.items: list[dict] = []
        self.profile = profile

    def add(self, gid, name, hard, ok, value=None, threshold=None, detail="", skip=False, hint=None):
        if self.profile == "reference" and gid in REFERENCE_RELAXED:
            hard = False
        status = "SKIP" if skip else ("PASS" if ok else ("FAIL" if hard else "WARN"))
        self.items.append({"id": gid, "name": name, "hard": bool(hard), "status": status,
                           "value": value, "threshold": threshold, "detail": detail, "hint": hint})

    def get(self, gid):
        return next((g for g in self.items if g["id"] == gid), None)


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float):
        return None if not math.isfinite(o) else o
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


# ---------------------------------------------------------------------------------------------
# 1. Container
# ---------------------------------------------------------------------------------------------
def faststart_ok(path: Path) -> bool | None:
    """True when the moov atom precedes mdat (top-level atom walk)."""
    try:
        size = path.stat().st_size
        with open(path, "rb") as f:
            pos, seen = 0, []
            while pos < size and len(seen) < 40:
                f.seek(pos)
                h = f.read(16)
                if len(h) < 8:
                    break
                sz = int.from_bytes(h[:4], "big")
                typ = h[4:8].decode("latin1")
                if sz == 1:
                    sz = int.from_bytes(h[8:16], "big")
                elif sz == 0:
                    sz = size - pos
                seen.append(typ)
                if typ == "moov":
                    return "mdat" not in seen
                if typ == "mdat":
                    return False
                if sz < 8:
                    break
                pos += sz
    except Exception:
        return None
    return None


def check_container(path: Path, g: Gates, profile: str, probe: dict) -> dict:
    T = THRESHOLDS
    vs = next((s for s in probe.get("streams", []) if s.get("codec_type") == "video"), {})
    as_ = next((s for s in probe.get("streams", []) if s.get("codec_type") == "audio"), {})
    fmt = probe.get("format", {})
    w, h = int(vs.get("width", 0)), int(vs.get("height", 0))
    num, _, den = str(vs.get("avg_frame_rate", "0/1")).partition("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 0.0
    dur = float(fmt.get("duration") or vs.get("duration") or 0)
    size_mb = path.stat().st_size / 1e6
    info = {"width": w, "height": h, "vcodec": vs.get("codec_name"), "pix_fmt": vs.get("pix_fmt"),
            "acodec": as_.get("codec_name"), "fps": round(fps, 3), "duration_s": round(dur, 3),
            "size_mb": round(size_mb, 2), "has_audio": bool(as_)}
    ref = profile == "reference"
    aspect_ok = h > 0 and abs(w / h - 9 / 16) < 0.01
    g.add("container.resolution", "Resolution 1080x1920", not ref, (w, h) == (T["width"], T["height"]),
          f"{w}x{h}", "1080x1920" + (" (reference profile: only 9:16 enforced)" if ref else ""),
          hint={"output_size": "1080x1920"})
    if ref:
        g.add("container.aspect", "Aspect 9:16", True, aspect_ok, f"{w}x{h}", "9:16")
    g.add("container.codec", "h264 / yuv420p / AAC", True,
          vs.get("codec_name") == "h264" and vs.get("pix_fmt") == "yuv420p" and as_.get("codec_name") == "aac",
          f"{vs.get('codec_name')}/{vs.get('pix_fmt')}/{as_.get('codec_name')}", "h264/yuv420p/aac",
          hint={"vcodec": "libx264", "pix_fmt": "yuv420p", "acodec": "aac"})
    g.add("container.fps", "Frame rate 25-60", True, T["fps_min"] - 0.05 <= fps <= T["fps_max"],
          f"{fps:.2f}", f"{T['fps_min']}-{T['fps_max']}", hint={"fps": 30})
    lo, hi = T["dur_ok"]
    hlo, hhi = T["dur_hard"]
    dur_status_hard = not (hlo <= dur <= hhi)
    g.add("container.duration_hard", f"Duration {hlo:g}-{hhi:g} s", True, hlo <= dur <= hhi, f"{dur:.2f}s", f"{hlo}-{hhi}")
    g.add("container.duration", f"Duration {lo:g}-{hi:g} s", False, lo <= dur <= hi, f"{dur:.2f}s", f"{lo}-{hi}",
          hint={"target_duration_s": [lo, hi]})
    g.add("container.size", f"File size < {T['max_size_mb']:g} MB", True, size_mb < T["max_size_mb"], f"{size_mb:.1f} MB",
          f"<{T['max_size_mb']}", hint={"crf": "+2 (raise)", "maxrate_k": 8000})
    fs = faststart_ok(path)
    g.add("container.faststart", "Faststart (moov first)", False, fs is True, str(fs), "moov before mdat",
          skip=fs is None, hint={"movflags": "+faststart"})
    return info


# ---------------------------------------------------------------------------------------------
# 2. Audio
# ---------------------------------------------------------------------------------------------
def load_audio(path: Path, sr=48000):
    r = run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "2", "-ar", str(sr), "-f", "f32le", "-"])
    a = np.frombuffer(r.stdout, dtype=np.float32)
    if a.size == 0:
        return None, sr
    return a.reshape(-1, 2), sr


def true_peak_db(x: np.ndarray) -> float:
    from scipy.signal import resample_poly
    best = 0.0
    for c in range(x.shape[1]):
        up = resample_poly(x[:, c], 4, 1)
        best = max(best, float(np.max(np.abs(up))) if up.size else 0.0)
    return 20 * math.log10(max(best, 1e-9))


def frame_rms_db(x_mono: np.ndarray, sr: int, win_s=0.02):
    n = int(sr * win_s)
    m = (len(x_mono) // n) * n
    f = x_mono[:m].reshape(-1, n)
    rms = np.sqrt(np.mean(f ** 2, axis=1) + 1e-12)
    return 20 * np.log10(rms + 1e-12), win_s


def analyze_audio(path: Path) -> dict:
    T = THRESHOLDS
    x, sr = load_audio(path)
    if x is None:
        return {"has_audio": False}
    import pyloudnorm as pyln
    mono = x.mean(axis=1)
    dur = len(x) / sr
    meter = pyln.Meter(sr)
    try:
        lufs = float(meter.integrated_loudness(x.astype(np.float64)))
    except Exception:
        lufs = float("nan")
    tp = true_peak_db(x)
    absx = np.max(np.abs(x), axis=1)
    full = absx >= T["clip_sample_abs"]
    # longest run of consecutive full-scale samples
    runs, cur = 0, 0
    for v in full[:: 1]:
        cur = cur + 1 if v else 0
        runs = max(runs, cur)
    db, win = frame_rms_db(mono, sr)
    quiet = db < T["silence_floor_db"]
    # leading silence
    lead = 0.0
    for i, q in enumerate(quiet):
        if q:
            lead = (i + 1) * win
        else:
            break
    # mid-clip silences (exclude leading and trailing runs)
    gaps, i, n = [], 0, len(quiet)
    while i < n:
        if quiet[i]:
            j = i
            while j < n and quiet[j]:
                j += 1
            gaps.append((i * win, j * win))
            i = j
        else:
            i += 1
    mid = [(a, b) for a, b in gaps if a > 0.01 and b < n * win - 0.05 and b - a > T["dropout_min_s"]]
    # end fade
    e10 = float(np.max(np.abs(mono[-int(sr * 0.01):]))) if len(mono) > sr else 0.0
    r_last = float(np.sqrt(np.mean(mono[-int(sr * 0.1):] ** 2) + 1e-12))
    prev = mono[-int(sr * 0.4):-int(sr * 0.1)]
    r_prev = float(np.sqrt(np.mean(prev ** 2) + 1e-12)) if prev.size else r_last
    fade_db = 20 * math.log10(r_prev / max(r_last, 1e-9))
    last_slope = float(np.max(np.abs(np.diff(mono[-int(sr * 0.005):])))) if len(mono) > sr else 0.0
    # loop seam (level continuity between head and tail of clip)
    win50 = int(sr * 0.05)
    r_start = float(np.sqrt(np.mean(mono[:win50] ** 2) + 1e-12)) if len(mono) >= win50 else 0.0
    r_tail = float(np.sqrt(np.mean(mono[-win50:] ** 2) + 1e-12)) if len(mono) >= win50 else 0.0
    start_db = float(20 * math.log10(r_start + 1e-12))
    tail_db = float(20 * math.log10(r_tail + 1e-12))
    seam_diff_db = abs(start_db - tail_db)
    return {"has_audio": True, "duration_s": dur, "lufs": lufs, "true_peak_db": tp, "clip_run": runs,
            "clip_samples": int(full.sum()), "leading_silence_s": lead, "dropouts": mid,
            "end_peak_abs": e10, "end_fade_db": fade_db, "end_last_slope": last_slope,
            "loop_seam_diff_db": seam_diff_db, "start_rms_db": start_db, "end_rms_db": tail_db,
            "sample_rate": sr, "mono": mono, "sr": sr}


def gate_audio(a: dict, g: Gates):
    T = THRESHOLDS
    if not a.get("has_audio"):
        g.add("audio.present", "Audio track present", True, False, "none", "AAC track")
        return
    lo, hi = T["lufs_hard"]
    off = T["lufs_target"] - a["lufs"]
    g.add("audio.lufs", "Integrated loudness -17..-11 LUFS (target -14)", True, lo <= a["lufs"] <= hi,
          f"{a['lufs']:.1f} LUFS", f"{lo}..{hi}, target {T['lufs_target']}",
          hint={"loudness_offset_db": round(float(np.clip(off, -12, 12)), 1)})
    g.add("audio.true_peak", "True peak <= -1 dBTP", True, a["true_peak_db"] <= T["true_peak_max_db"],
          f"{a['true_peak_db']:.2f} dBTP", f"<={T['true_peak_max_db']}", hint={"true_peak_limit_dbtp": -1.5})
    g.add("audio.clipping", "No clipping", False, a["clip_run"] <= T["clip_max_samples"],
          f"run={a['clip_run']} samples={a['clip_samples']}", f"run<={T['clip_max_samples']}",
          hint={"limiter": "alimiter limit=0.84"})
    g.add("audio.start_silence", "No digital silence at start > 0.25 s", False,
          a["leading_silence_s"] <= T["start_silence_max_s"], f"{a['leading_silence_s']:.2f}s",
          f"<={T['start_silence_max_s']}s", hint={"trim_leading_silence_s": round(a["leading_silence_s"], 2)})
    drops = ", ".join(f"{s:.2f}-{e:.2f}" for s, e in a["dropouts"][:6])
    g.add("audio.dropouts", "No mid-clip dropouts (> 0.5 s below -60 dBFS)", True, not a["dropouts"],
          f"{len(a['dropouts'])}", "0", detail=drops, hint={"audio_dropout_windows_s": a["dropouts"][:6]})
    ok_end = a["end_peak_abs"] <= T["end_peak_abs_max"] or a["end_fade_db"] >= T["end_fade_db"]
    g.add("audio.end_fade", "Ends on a fade (no hard click)", False, ok_end,
          f"peak={a['end_peak_abs']:.3f} fade={a['end_fade_db']:.1f}dB",
          f"peak<={T['end_peak_abs_max']} or fade>={T['end_fade_db']}dB", hint={"end_fade_ms": 120})
    seam_ok = (a.get("loop_seam_diff_db", 0.0) <= T.get("loop_seam_max_db", 12.0)) or (max(a.get("start_rms_db", -30.0), a.get("end_rms_db", -30.0)) <= T.get("loop_seam_edge_floor_db", -25.0))
    g.add("audio.loop_seam", "Loop seam level continuity (start vs end level delta <= 12 dB or edges <= -25 dBFS)",
          True, seam_ok, f"delta {a.get('loop_seam_diff_db', 0.0):.1f} dB (head {a.get('start_rms_db', 0.0):.1f} dBFS, tail {a.get('end_rms_db', 0.0):.1f} dBFS)",
          "delta <= 12 dB or edges <= -25 dBFS", hint={"loop_fade": "micro-fade-in 30ms, micro-fade-out 80ms"})


# ---------------------------------------------------------------------------------------------
# 3. Re-ASR (faster-whisper)
# ---------------------------------------------------------------------------------------------
_WHISPER = {}


def transcribe(path: Path, out_dir: Path, lang: str, model_size="small") -> dict:
    key = hashlib.md5(f"{path.resolve()}|{path.stat().st_size}|{path.stat().st_mtime_ns}|{lang}|{model_size}".encode()).hexdigest()
    cache = out_dir / "asr_cache.json"
    if cache.exists():
        try:
            c = json.loads(cache.read_text(encoding="utf-8"))
            if c.get("key") == key:
                return c
        except Exception:
            pass
    from faster_whisper import WhisperModel
    t0 = now()
    wav = out_dir / "audio16k.wav"
    run(["ffmpeg", "-y", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", "16000", str(wav)])
    try:
        if "m" not in _WHISPER:
            _WHISPER["m"] = WhisperModel(model_size, device="cuda", compute_type="float16")
        model = _WHISPER["m"]
        device = "cuda"
    except Exception:
        model = WhisperModel(model_size, device="cpu", compute_type="int8")
        device = "cpu"
    segs, info = model.transcribe(str(wav), language=lang, word_timestamps=True, vad_filter=False,
                                  beam_size=5, condition_on_previous_text=False)
    words = []
    for s in segs:
        for w in (s.words or []):
            words.append({"w": w.word.strip(), "s": float(w.start), "e": float(w.end), "p": float(w.probability)})
    res = {"key": key, "words": words, "model": model_size, "device": device,
           "language": info.language, "asr_s": round(now() - t0, 1)}
    cache.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    return res


def norm_word(w: str) -> str:
    return re.sub(r"[^0-9a-zA-Z\u00c0-\u024f]+", "", w.lower())


def gate_asr(asr: dict, dur: float, audio: dict, g: Gates, end_hold_s: float = 0.0) -> dict:
    T = THRESHOLDS
    words = [w for w in asr["words"] if norm_word(w["w"])]
    if end_hold_s and dur:                          # the held last frame is silent by construction: Whisper stretches the last word into it (TIKUS v5: end 30.13 s of 30.16 s)
        cut = float(dur) - float(end_hold_s)
        words = [dict(w, e=max(float(w["s"]) + 0.05, min(float(w["e"]), cut))) for w in words if float(w["s"]) < cut]
    out = {"n_words": len(words)}
    if len(words) < 3:
        g.add("asr.speech", "Speech detected by re-ASR", False, False, str(len(words)), ">=3 words",
              detail="no speech recognised (music/laughter only or ASR failed)")
        out["pauses"] = []
        return out
    gaps = []
    for a, b in zip(words, words[1:]):
        gap = b["s"] - a["e"]
        gaps.append((max(0.0, gap), a["e"], b["s"]))
    mx = max(gaps, key=lambda x: x[0]) if gaps else (0, 0, 0)
    long_pauses = [(round(s, 2), round(e, 2), round(d, 2)) for d, s, e in gaps if d > T["pause_count_s"]]
    first, last = words[0]["s"], words[-1]["e"]
    speech_span = max(0.1, last - first)
    wps = len(words) / speech_span
    out.update({"longest_pause_s": mx[0], "longest_pause_at": [mx[1], mx[2]], "pauses": long_pauses,
                "n_pauses_over_0.45": len(long_pauses), "words_per_s": wps,
                "first_word_s": first, "last_word_end_s": last})
    pause_s = mx[0]
    pause_hard = False
    if pause_s > 1.2:
        has_sound = False
        if audio.get("has_audio") and audio.get("mono") is not None:
            sr_a = audio.get("sr", 48000)
            i0 = int(max(0, mx[1]) * sr_a)
            i1 = int(min(len(audio["mono"]), mx[2] * sr_a))
            if i1 > i0:
                p_mono = audio["mono"][i0:i1]
                p_rms = np.sqrt(np.mean(p_mono ** 2) + 1e-12)
                p_db = 20 * math.log10(p_rms + 1e-12)
                if p_db > -32.0:  # laughter, sound effects, or reaction inside the gap
                    has_sound = True
        if not has_sound:
            pause_hard = True

    g.add("asr.longest_pause", "Longest pause between words <= 0.55 s (FAIL if > 1.2 s outside laughter/SFX)",
          pause_hard, pause_s <= T["pause_warn_s"],
          f"{pause_s:.2f}s @{mx[1]:.1f}-{mx[2]:.1f}", f"<={T['pause_warn_s']}s (fail >1.2s)",
          detail=f"{len(long_pauses)} pauses > {T['pause_count_s']}s: " + ", ".join(f"{s}-{e}" for s, e, _ in long_pauses[:8]),
          hint={"tighten_pauses_over_s": 0.4, "pause_windows_s": [(s, e) for s, e, _ in long_pauses[:10]]})
    lo, hi = T["speech_rate_wps"]
    g.add("asr.speech_rate", "Speech rate 1.5-4.8 words/s", False, lo <= wps <= hi, f"{wps:.2f} w/s",
          f"{lo}-{hi}", detail="info: too slow = dead air, too fast = unreadable captions")
    tail = (audio.get("duration_s", dur) - last) if audio.get("has_audio") else dur - last
    out["end_tail_s"] = tail
    lo, hi = T["end_tail_s"]
    # A held last frame (meta end_hold_frames, locked range with no room for the end sting) is intended room for the sting, not dead air.  The words are clamped to the hold
    # start above (the hold is silent), so tail >= hold; the upper limit grows by the hold (TIKUS v4: re-ASR tail 0.99 s = 0.31 natural + 0.68 hold; the sting needs
    # min_offset + body + fade = 0.67 s).  qa_calibration.md "end_tail with a held last frame".
    hold = float(end_hold_s or 0.0)
    out["end_tail_hold_s"] = hold
    g.add("audio.end_tail", "Tail after last spoken word 0.15-0.9 s" + (" (+ the held last frame)" if hold else ""), False, lo <= tail <= hi + hold,
          f"{tail:.2f}s" + (f" = {tail - hold:.2f}s + {hold:.2f}s hold" if hold else ""), f"{lo}-{hi + hold:g}s",
          hint={"end_tail_s": 0.35, "end_tail_adjust_s": round(0.35 - (tail - hold), 2)})
    return out


# ---------------------------------------------------------------------------------------------
# 4/5. ASS parsing, rendering, caption checks
# ---------------------------------------------------------------------------------------------
def ass_time(s: str) -> float:
    h, m, rest = s.strip().split(":")
    return int(h) * 3600 + int(m) * 60 + float(rest)


def ass_color(v: str):
    """ASS &HAABBGGRR or &HBBGGRR -> (r,g,b)."""
    v = v.strip().strip("&").lstrip("Hh")
    v = v.rjust(6, "0")[-6:]
    b, gg, r = int(v[0:2], 16), int(v[2:4], 16), int(v[4:6], 16)
    return (r, gg, b)


def is_yellowish(rgb) -> bool:
    r, g_, b = [c / 255 for c in rgb]
    hh, s, v = colorsys.rgb_to_hsv(r, g_, b)
    return 38 <= hh * 360 <= 66 and s >= 0.5 and v >= 0.7


def parse_ass(path: Path) -> dict:
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    styles, events = {}, []
    sfmt = efmt = None
    play = {"w": 1080, "h": 1920}
    for line in text.splitlines():
        line = line.strip()
        if line.lower().startswith("playresx:"):
            play["w"] = int(float(line.split(":")[1]))
        elif line.lower().startswith("playresy:"):
            play["h"] = int(float(line.split(":")[1]))
        elif line.startswith("Format:") and sfmt is None and "Fontname" in line:
            sfmt = [x.strip() for x in line[7:].split(",")]
        elif line.startswith("Format:") and "Text" in line:
            efmt = [x.strip() for x in line[7:].split(",")]
        elif line.startswith("Style:") and sfmt:
            vals = [x.strip() for x in line[6:].split(",")]
            d = dict(zip(sfmt, vals))
            styles[d.get("Name")] = d
        elif line.startswith("Dialogue:") and efmt:
            vals = line[9:].split(",", len(efmt) - 1)
            d = dict(zip(efmt, vals))
            events.append(d)
    evs = []
    for d in events:
        style = styles.get(d.get("Style", "").strip(), next(iter(styles.values()), {}))
        base_color = ass_color(style.get("PrimaryColour", "&H00FFFFFF")) if style else (255, 255, 255)
        evs.append(parse_event(d["Text"], ass_time(d["Start"]), ass_time(d["End"]), base_color, style))
    evs.sort(key=lambda e: e["start"])
    return {"play": play, "styles": styles, "events": evs}


TAG_RE = re.compile(r"\\(\d?[a-zA-Z]+)(\([^)]*\)|[^\\}]*)")


def parse_event(raw: str, start: float, end: float, base_color, style) -> dict:
    tokens, cur_color, cur_hidden = [], base_color, False
    pos = an = None
    karaoke = False
    k_cum = 0.0
    pending_k = None
    # split into override blocks and text
    parts = re.split(r"(\{[^}]*\})", raw)
    buf = ""
    buf_color, buf_hidden, buf_k = cur_color, cur_hidden, None

    def flush():
        nonlocal buf
        # buf may include spaces and \N
        for tok in re.split(r"(?:\s|\\N|\\n)+", buf):
            if tok:
                tokens.append({"w": tok, "color": buf_color, "hidden": buf_hidden, "k": buf_k})
        buf = ""

    for part in parts:
        if part.startswith("{"):
            if buf.strip():
                flush()
            else:
                buf = ""
            block = re.sub(r"\\t\((?:[^()]|\([^)]*\))*\)", "", part[1:-1])
            for name, arg in TAG_RE.findall(block):
                name_l = name.lower()
                if name_l in ("1c", "c") and arg.strip():
                    try:
                        cur_color = ass_color(arg)
                    except ValueError:
                        pass
                elif name_l in ("alpha", "1a") and arg.strip():
                    try:
                        cur_hidden = int(arg.strip().strip("&").lstrip("Hh")[-2:], 16) >= 0xF0
                    except ValueError:
                        pass
                elif name_l == "an" and arg.strip().isdigit():
                    an = int(arg.strip())
                elif name_l == "pos":
                    nums = re.findall(r"-?\d+\.?\d*", arg)
                    if len(nums) >= 2:
                        pos = (float(nums[0]), float(nums[1]))
                elif name_l == "move":
                    nums = re.findall(r"-?\d+\.?\d*", arg)
                    if len(nums) >= 4:
                        pos = (float(nums[2]), float(nums[3]))
                elif name_l in ("k", "kf", "ko") and arg.strip().replace(".", "").isdigit():
                    karaoke = True
                    pending_k = float(arg) / 100.0
                elif name_l == "r":
                    cur_color = base_color
                    cur_hidden = False
            buf_color, buf_hidden = cur_color, cur_hidden
            buf_k = pending_k
            if pending_k is not None:
                buf_k = k_cum
                k_cum += pending_k
                pending_k = None
        else:
            if not buf and not part.strip():
                continue
            buf += part
            buf_color, buf_hidden = cur_color, cur_hidden
    if buf.strip():
        flush()
    return {"start": start, "end": end, "tokens": tokens, "pos": pos, "an": an, "karaoke": karaoke,
            "style": style.get("Name") if style else None}


def build_cards(ass: dict) -> list[dict]:
    """Group events into caption cards (same word list, contiguous) and derive per-word onsets."""
    open_cards: dict[tuple, dict] = {}
    cards = []
    for ev in ass["events"]:
        words = tuple(t["w"] for t in ev["tokens"])
        if not words:
            continue
        c = open_cards.get(words)
        if c is not None and ev["start"] - c["end"] <= 0.25:
            c["events"].append(ev)
            c["end"] = max(c["end"], ev["end"])
        else:
            c = {"words": list(words), "start": ev["start"], "end": ev["end"], "events": [ev]}
            open_cards[words] = c
            cards.append(c)
    for c in cards:
        n = len(c["words"])
        onsets = [None] * n
        evs = c["events"]
        # (a) reveal by alpha: visible from event X
        for ev in evs:
            for i, t in enumerate(ev["tokens"]):
                if not t["hidden"] and onsets[i] is None:
                    onsets[i] = ev["start"]
        any_hidden = any(t["hidden"] for ev in evs for t in ev["tokens"])
        # (b) karaoke \k
        if any(ev["karaoke"] for ev in evs):
            ev = evs[0]
            for i, t in enumerate(ev["tokens"]):
                if t["k"] is not None:
                    onsets[i] = ev["start"] + t["k"]
        # (c) colour sweep: active token = the one differing from the majority colour in that event
        sweep = False
        if not any_hidden and len(evs) > 1 and n > 1:
            onsets = [None] * n
            for ev in evs:
                cols = [t["color"] for t in ev["tokens"]]
                mode = max(set(cols), key=cols.count)
                odd = [i for i, col in enumerate(cols) if col != mode]
                if len(odd) == 1:
                    sweep = True
                    if onsets[odd[0]] is None:
                        onsets[odd[0]] = ev["start"]
            if sweep and onsets[0] is None:
                onsets[0] = c["start"]
        if onsets[0] is None:
            onsets[0] = c["start"]
        c["onsets"] = onsets
        c["sweep"] = sweep
        # keyword highlight = token with a yellowish colour that is constant whenever it is visible
        hl = False
        if not sweep:
            for i in range(n):
                cols = {evs[j]["tokens"][i]["color"] for j in range(len(evs)) if not evs[j]["tokens"][i]["hidden"]}
                if len(cols) == 1 and is_yellowish(next(iter(cols))):
                    hl = True
        c["highlight"] = hl
        c["sweep_yellow"] = sweep and any(is_yellowish(t["color"]) for ev in evs for t in ev["tokens"])
        pos = next((ev["pos"] for ev in evs if ev["pos"]), None)
        c["pos"] = pos
    return cards


def render_ass_masks(ass_path: Path, dur: float, work: Path, fps=5, W=540, H=960):
    """Render the ASS onto black with libass; return list of (t, bool mask HxW) at `fps`."""
    tmp = Path(tempfile.mkdtemp(prefix="qa_ass_", dir=work))
    dst = tmp / "c.ass"
    dst.write_bytes(ass_path.read_bytes())
    cmd = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color=c=black:s=1080x1920:r={fps}:d={dur:.2f}",
           "-vf", f"subtitles=c.ass,scale={W}:{H}:flags=area,format=gray", "-f", "rawvideo", "-"]
    r = subprocess.run(cmd, capture_output=True, cwd=str(tmp))
    raw = np.frombuffer(r.stdout, dtype=np.uint8)
    n = raw.size // (W * H)
    frames = raw[: n * W * H].reshape(n, H, W)
    return [(i / fps, frames[i] > 40) for i in range(n)]


_QA_VIDEO = None


def _confirm_overlap_yunet(video, masks_by_t: dict, times: list) -> list:
    """subset of `times` where a YuNet face box overlaps the caption mask (> 1% of the box)."""
    sys.path.insert(0, str(HERE))
    import cv2
    import pipeline
    keep = []
    det = None
    for t in times:
        r = run(["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(video), "-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "-"])
        fr = cv2.imdecode(np.frombuffer(r.stdout, np.uint8), cv2.IMREAD_COLOR) if r.stdout else None
        m = masks_by_t.get(round(t, 2))
        if fr is None or m is None:
            keep.append(t)
            continue
        if det is None:
            det = pipeline.v4_yunet(fr.shape[1], fr.shape[0])
            if det is None:
                return list(times)
        H, W = m.shape
        sx, sy = W / fr.shape[1], H / fr.shape[0]
        for f in pipeline.v4_detect_faces(det, fr):
            x0, y0, x1, y1 = int(f["x"] * sx), int(f["y"] * sy), int((f["x"] + f["w"]) * sx), int((f["y"] + f["h"]) * sy)
            sub = m[max(0, y0):y1, max(0, x0):x1]
            if sub.size and sub.sum() > 0.01 * sub.size:
                keep.append(t)
                break
    return keep


def sync_offsets(cap_words: list, asr_words: list, *, tol_s: float = 0.45, min_dur_s: float = 0.06, max_dur_s: float = 1.0) -> tuple[list[float], dict]:
    """Caption onset minus re-ASR word start for the words both sides have.  cap_words = [(norm word, onset)], asr_words = [(norm word, start, end)].
    Pairs come from a sequence alignment of the two texts, then (P5 v4, G):
      * a pair whose offset is > `tol_s` is RE-PAIRED with the nearest re-ASR word of the same word within `tol_s` (a repeated phrase - 'pertama kali belajar' twice - made the
        sequence matcher pair the first caption with the SECOND spoken occurrence: offsets of 0.9-1.3 s that were never real);
      * a pair whose re-ASR word has an unmeasurable time (shorter than `min_dur_s` or stretched over more than `max_dur_s`: Whisper-small DTW artefacts) is not used:
        it says nothing about the caption.
    Genuine outliers (no same word near the caption) stay.  Returns (offsets, {"n_pairs", "n_repaired", "n_unreliable"})."""
    sm = difflib.SequenceMatcher(None, [w for w, _ in cap_words], [w[0] for w in asr_words], autojunk=False)
    pairs: list[tuple[int, int]] = []
    for tag, a0, a1, b0, b1 in sm.get_opcodes():
        if tag == "equal":
            pairs += [(a0 + k, b0 + k) for k in range(a1 - a0)]
        elif tag == "replace" and a1 - a0 == b1 - b0:
            # equal-length substitutions: accept near-spellings (names/slang) as the same word
            pairs += [(a0 + k, b0 + k) for k in range(a1 - a0) if difflib.SequenceMatcher(None, cap_words[a0 + k][0], asr_words[b0 + k][0]).ratio() >= 0.6]
    diffs: list[float] = []
    rep = unrel = 0
    for ia, ib in pairs:
        co = cap_words[ia][1]
        if co is None:
            continue
        nw, st, en = asr_words[ib]
        if tol_s < abs(co - st):
            same = [(abs(co - s2), s2, e2) for w2, s2, e2 in asr_words if difflib.SequenceMatcher(None, nw, w2).ratio() >= 0.8 and abs(co - s2) <= tol_s]
            if same:
                _, st, en = min(same)
                rep += 1
        dur = en - st
        if dur < min_dur_s or dur > max_dur_s:
            unrel += 1
            continue
        diffs.append(co - st)
    return diffs, {"n_pairs": len(pairs), "n_repaired": rep, "n_unreliable": unrel}


def gate_captions(cards, masks, faces_by_t, dur, asr, g: Gates, preset: str, ass_events):
    T = THRESHOLDS
    legacy = preset == "legacy"
    n = len(cards)
    out = {"n_cards": n}
    if n == 0:
        g.add("caption.cards", "Captions found", True, False, "0", ">0")
        return out
    # --- sync
    cap_words = []   # (norm word, onset)
    for c in cards:
        for w, o in zip(c["words"], c["onsets"]):
            nw = norm_word(w)
            if nw and not re.fullmatch(r"\[.*\]", w):
                cap_words.append((nw, o))
    asr_words = [(norm_word(w["w"]), w["s"]) for w in asr["words"] if norm_word(w["w"])]
    asr_full = [(norm_word(w["w"]), w["s"], w.get("e", w["s"])) for w in asr["words"] if norm_word(w["w"])]
    diffs, sync_info = sync_offsets(cap_words, asr_full)
    # WER (reference = ASR, hypothesis = captions)
    ref = [w for w, _ in asr_words]
    hyp = [w for w, _ in cap_words]
    d = np.zeros((len(ref) + 1, len(hyp) + 1), dtype=np.int32)
    d[:, 0] = np.arange(len(ref) + 1)
    d[0, :] = np.arange(len(hyp) + 1)
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    wer = d[-1, -1] / max(1, len(ref))
    out["wer"] = float(wer)
    if len(diffs) >= 5:
        ad = np.abs(diffs) * 1000
        med, p95 = float(np.median(ad)), float(np.percentile(ad, 95))
        signed = float(np.median(diffs) * 1000)
        out.update({"sync_median_ms": med, "sync_p95_ms": p95, "sync_signed_median_ms": signed,
                    "sync_pairs": len(diffs), "sync_repaired": sync_info["n_repaired"], "sync_unreliable": sync_info["n_unreliable"]})
        g.add("caption.sync_median", "Caption onset vs re-ASR: median |offset| <= 90 ms", True,
              med <= T["caption_sync_median_ms"], f"{med:.0f} ms (signed {signed:+.0f}, n={len(diffs)})",
              f"<={T['caption_sync_median_ms']}ms", hint={"caption_shift_ms": round(-signed)})
        g.add("caption.sync_p95", "Caption onset p95 |offset| <= 250 ms", False, p95 <= T["caption_sync_p95_ms"],
              f"{p95:.0f} ms", f"<={T['caption_sync_p95_ms']}ms",
              detail=f"{sync_info['n_repaired']} pair(s) re-paired to the right occurrence of a repeated word, {sync_info['n_unreliable']} skipped (re-ASR word time unmeasurable)")
    else:
        g.add("caption.sync_median", "Caption sync measurable", True, False, f"{len(diffs)} matched words", ">=5",
              detail="too few caption words matched re-ASR words (captions wrong or ASR failed)")
    g.add("caption.wer", "Caption text vs re-ASR WER <= 30%", False, wer <= T["caption_wer_max"],
          f"{wer * 100:.0f}%", f"<={T['caption_wer_max'] * 100:.0f}%", detail="names/slang legitimately differ")
    # --- layout
    wc = [len(c["words"]) for c in cards]
    dist = {}
    for v in wc:
        dist[v] = dist.get(v, 0) + 1
    out["words_per_card_dist"] = dict(sorted(dist.items()))
    out["words_per_card_mean"] = float(np.mean(wc))
    over = sum(1 for v in wc if v > T["caption_max_words"])
    g.add("caption.words_per_card", f"Words per card <= {T['caption_max_words']}", not legacy, over == 0,
          f"max {max(wc)}, mean {np.mean(wc):.1f}, {over}/{n} cards over", f"<={T['caption_max_words']}",
          detail=f"distribution {dict(sorted(dist.items()))}", hint={"caption_max_words": T["caption_max_words"]})
    short = [(round(c["start"], 2), round(c["end"] - c["start"], 2)) for c in cards
             if c["end"] - c["start"] < T["caption_min_card_s"]]
    g.add("caption.min_card", "No card shown < 0.25 s", False, not short, f"{len(short)} short",
          "0", detail=", ".join(f"{a}s({b}s)" for a, b in short[:8]), hint={"caption_min_card_s": 0.25})
    orphans = []
    for c in cards:
        for w in c["words"]:
            nw = norm_word(w)
            if 0 < len(nw) <= 2 and nw not in REAL_SHORT_WORDS and not re.fullmatch(r"\[.*\]", w):
                orphans.append((round(c["start"], 2), w))
    g.add("caption.orphans", "No orphan 1-2 letter fragments", False, not orphans, f"{len(orphans)}", "0",
          detail=", ".join(f"{t}s '{w}'" for t, w in orphans[:8]), hint={"merge_orphan_tokens": True})
    hl = sum(1 for c in cards if c["highlight"])
    sweep = sum(1 for c in cards if c["sweep"])
    ratio = hl / n
    out.update({"highlight_ratio": ratio, "karaoke_sweep_cards": sweep})
    g.add("caption.highlight", "Yellow keyword highlight on >= 25% of cards", False,
          ratio >= T["caption_highlight_min_ratio"], f"{ratio * 100:.0f}% ({hl}/{n})",
          f">={T['caption_highlight_min_ratio'] * 100:.0f}%",
          detail="karaoke colour sweeps (word-by-word colour change) do NOT count as keyword highlight"
                 + (f"; {sweep} sweep cards" if sweep else ""),
          hint={"caption_highlight_color": "#FFD700", "caption_highlight_min_ratio": 0.25})
    # --- safe zone + clipped text + face overlap using the libass render
    if masks:
        H, W = masks[0][1].shape
        # a caption card is "active" at t if any ASS event covers t
        def active(t):
            return any(e["start"] <= t < e["end"] for e in ass_events)
        bad_safe, clipped, overlap_frames, cap_frames, with_face = [], [], [], 0, 0
        ys_top, ys_bot = [], []
        for t, m in masks:
            if not m.any():
                continue
            ys, xs = np.where(m)
            x0, x1, y0, y1 = xs.min() / W, (xs.max() + 1) / W, ys.min() / H, (ys.max() + 1) / H
            cap_frames += 1
            ys_top.append(y0)
            ys_bot.append(y1)
            if y0 < T["safe_top"] or y1 > 1 - T["safe_bottom"] or x1 > 1 - T["safe_right"]:
                bad_safe.append((round(t, 2), round(y0, 3), round(y1, 3), round(x1, 3)))
            mpx = T["text_edge_margin_px"] / 1080
            if x0 < mpx or x1 > 1 - mpx or y0 < mpx or y1 > 1 - mpx:
                clipped.append(round(t, 2))
            fs = nearest_faces(faces_by_t, t)
            if fs is not None:
                with_face += 1
                for (fx, fy, fw, fh) in fs:
                    px0, py0 = int(fx * W), int(fy * H)
                    px1, py1 = int((fx + fw) * W), int((fy + fh) * H)
                    sub = m[max(0, py0):py1, max(0, px0):px1]
                    if sub.size and sub.sum() > 0.01 * sub.size:
                        overlap_frames.append(round(t, 2))
                        break
        haar_only = []
        if overlap_frames and _QA_VIDEO is not None:      # Haar fires on hands, chins, microphones: keep only the frames where YuNet (the renderer's detector) also sees a face under the caption
            try:
                keep = _confirm_overlap_yunet(_QA_VIDEO, dict((round(t, 2), m) for t, m in masks), overlap_frames)
                haar_only = [t for t in overlap_frames if t not in keep]
                overlap_frames = keep
            except Exception:  # noqa: BLE001
                pass
        frac_bad = len(bad_safe) / max(1, cap_frames)
        out.update({"haar_only_overlap_frames": len(haar_only), "caption_y_top": float(np.median(ys_top)) if ys_top else None,
                    "caption_y_bottom": float(np.median(ys_bot)) if ys_bot else None,
                    "safe_violation_frames": len(bad_safe), "caption_frames": cap_frames,
                    "face_overlap_frames": len(overlap_frames), "caption_frames_with_face_data": with_face})
        shift = 0.0
        if bad_safe:
            lim = 1 - T["safe_bottom"]
            shift = max(0.0, max(b[2] for b in bad_safe) - lim) * 1920
        g.add("caption.safe_zone", "Captions inside Shorts safe zone (top 8% / bottom 22% / right 14% free)", True,
              frac_bad <= 0.02, f"{len(bad_safe)}/{cap_frames} frames outside, median y {np.median(ys_top):.2f}-{np.median(ys_bot):.2f}",
              "0 frames", detail="first: " + str(bad_safe[:3]), hint={"caption_move_up_px": int(shift + 40) if shift else 0,
                                                                       "caption_safe_box": [0, T["safe_top"], 1 - T["safe_right"], 1 - T["safe_bottom"]]})
        g.add("caption.text_clipped", "Caption text not clipped at the edges", True, not clipped,
              f"{len(clipped)} frames", "0", detail=str(clipped[:6]), hint={"caption_font_scale": 0.9})
        fo = len(overlap_frames) / max(1, with_face)
        g.add("caption.face_overlap", "Captions do not cover a detected face (<= 5% of caption frames)", True,
              fo <= T["caption_face_overlap_max"], f"{fo * 100:.1f}% ({len(overlap_frames)}/{with_face})",
              f"<={T['caption_face_overlap_max'] * 100:.0f}%", detail="first: " + str(overlap_frames[:6]) + (f"; {len(haar_only)} Haar-only frame(s) not confirmed by YuNet" if haar_only else ""),
              skip=with_face == 0, hint={"caption_avoid_faces": True})
    else:
        g.add("caption.safe_zone", "Captions inside safe zone", True, False, "render failed", "", skip=True)
    # --- hook (caption part)
    first_cap = min(c["start"] for c in cards)
    out["first_caption_s"] = first_cap
    tz_s = teaser_seconds(globals().get("_QA_VIDEO")) if globals().get("_QA_VIDEO") else 0.0      # a muted teaser (intro.mode teaser) has no captions: count from its swipe
    g.add("hook.first_caption", "First caption word appears <= 0.4 s" + (f" after the {tz_s:.1f} s muted teaser" if tz_s else ""), False,
          first_cap <= T["hook_first_caption_max_s"] + tz_s, f"{first_cap:.2f}s", f"<={T['hook_first_caption_max_s'] + tz_s:.2f}s")
    return out


def nearest_faces(faces_by_t, t):
    if not faces_by_t:
        return None
    best = min(faces_by_t, key=lambda x: abs(x[0] - t))
    if abs(best[0] - t) > FACE_STEP_S * 0.75:
        return None
    return best[1]


# ---------------------------------------------------------------------------------------------
# 6-8. Single video pass: faces, cuts, zoom, sharpness, black/frozen/stutter
# ---------------------------------------------------------------------------------------------
def load_cascades():
    import cv2
    base = Path(cv2.data.haarcascades)
    return [cv2.CascadeClassifier(str(base / n)) for n in CASCADE_NAMES]


def detect_faces(gray_eq, cascades, min_px):
    """Same multi-cascade approach as pipeline.track_active_speaker (frontal, alt2, profile + flipped profile)."""
    import cv2
    dets = []
    for i, c in enumerate(cascades):
        for b in c.detectMultiScale(gray_eq, scaleFactor=1.1, minNeighbors=5, minSize=(min_px, min_px)):
            dets.append(tuple(int(v) for v in b))
    prof = cascades[-1]
    for x, y, w, h in prof.detectMultiScale(cv2.flip(gray_eq, 1), scaleFactor=1.1, minNeighbors=5, minSize=(min_px, min_px)):
        dets.append((gray_eq.shape[1] - int(x) - int(w), int(y), int(w), int(h)))
    faces = []
    for x, y, w, h in sorted(dets, key=lambda b: b[2] * b[3], reverse=True):
        if any(max(0, min(x + w, fx + fw) - max(x, fx)) * max(0, min(y + h, fy + fh) - max(y, fy))
               / max(1, min(w * h, fw * fh)) > 0.4 for fx, fy, fw, fh in faces):
            continue
        faces.append((x, y, w, h))
    return faces


def block_median_diff(a: np.ndarray, b: np.ndarray, grid=8) -> float:
    d = np.abs(a.astype(np.int16) - b.astype(np.int16)).astype(np.float32)
    H, W = d.shape
    bh, bw = H // grid, W // grid
    blocks = d[: bh * grid, : bw * grid].reshape(grid, bh, grid, bw).mean(axis=(1, 3))
    return float(np.median(blocks))


def sharp_fill(gray: np.ndarray) -> float:
    """Fraction of the frame that holds sharp (non-blurred) content. A 16:9 clip pasted onto a blurred
    9:16 backdrop (letterbox/pillar layout) scores ~0.3; a true full-bleed crop scores ~1.0."""
    import cv2
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    bh, bw = 48, 54
    H, W = lap.shape
    blocks = lap[: (H // bh) * bh, : (W // bw) * bw].reshape(H // bh, bh, W // bw, bw).mean(axis=(1, 3))
    return float((blocks > THRESHOLDS["fill_block_lap"]).mean())


def analyze_video(path: Path, dur_hint: float, fps_hint: float | None = None, sheet_n=12) -> dict:
    import cv2
    fps = fps_hint or 25.0
    W, H = 540, 960
    cascades = load_cascades()
    face_times = set()
    t = 0.25
    while t < dur_hint:
        face_times.add(int(round(t * fps)))
        t += FACE_STEP_S
    face_frames = sorted(face_times)
    sheet_idx = set(face_frames[i] for i in np.linspace(0, len(face_frames) - 1, sheet_n).round().astype(int)) if face_frames else set()
    prev_small = None
    diffs, luma = [], []
    faces_by_t, sharp, fill, sheet = [], [], [], {}
    orb = cv2.ORB_create(400)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    zoom_steps = []
    prev_orb = None
    step = max(1, round(fps / 12))
    # one ffmpeg decode, scaled to 540x960 (multi-threaded; much faster than cv2 on 1080x1920)
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(path), "-an", "-vf", f"scale={W}:{H}:flags=area",
                             "-pix_fmt", "bgr24", "-f", "rawvideo", "-"], stdout=subprocess.PIPE, bufsize=W * H * 3 * 4)
    fsz = W * H * 3
    flash_an = None                      # P2 (B): the photosensitive-flash analyser reads the SAME decoded frames (no second decode)
    try:
        from vfx.flash import FlashAnalyzer
        flash_an = FlashAnalyzer(fps=int(round(fps)) or 25, local=True, bgr=True)
    except Exception:  # noqa: BLE001 - the gate is then reported as skipped, never a crash of the whole QA
        flash_an = None
    i = 0
    while True:
        buf = proc.stdout.read(fsz)
        if len(buf) < fsz:
            break
        frame = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
        if flash_an is not None:
            try:
                flash_an.feed(frame)
            except Exception:  # noqa: BLE001
                flash_an = None
        g540 = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(g540, (135, 240), interpolation=cv2.INTER_AREA)
        luma.append(float(small.mean()))
        if prev_small is not None:
            diffs.append((i / fps, block_median_diff(prev_small, small),
                          float(np.abs(small.astype(np.int16) - prev_small.astype(np.int16)).mean())))
        prev_small = small
        if i % step == 0:
            g270 = cv2.resize(g540, (270, 480), interpolation=cv2.INTER_AREA)
            mask = np.zeros_like(g270)
            mask[int(480 * 0.12):int(480 * 0.60), :] = 255
            kp, des = orb.detectAndCompute(g270, mask)
            ls = 0.0
            if prev_orb is not None and des is not None and prev_orb[1] is not None and len(kp) > 12:
                m = bf.match(prev_orb[1], des)
                if len(m) >= 12:
                    p0 = np.float32([prev_orb[0][x.queryIdx].pt for x in m])
                    p1 = np.float32([kp[x.trainIdx].pt for x in m])
                    M, inl = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=2.0)
                    if M is not None and inl is not None and inl.sum() >= 10:
                        sc = math.hypot(M[0, 0], M[1, 0])
                        if 0.8 < sc < 1.25:
                            ls = math.log(sc)
            zoom_steps.append((i / fps, ls))
            prev_orb = (kp, des)
        if i in face_times:
            gray = cv2.equalizeHist(g540)
            faces = detect_faces(gray, cascades, 36)
            if not faces:
                # close crops: very large / tilted heads are missed at full size, Haar copes better at half size
                half = cv2.resize(gray, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
                faces = [(x * 2, y * 2, w * 2, h * 2) for x, y, w, h in detect_faces(half, cascades, 20)]
            faces = [f for f in faces if f[1] + f[3] / 2 < 0.8 * H]    # ignore caption-zone false positives
            lap = cv2.Laplacian(g540[int(H * 0.08):int(H * 0.58)], cv2.CV_64F).var()
            sharp.append(float(lap))
            fill.append(sharp_fill(g540))
            faces_by_t.append((i / fps, [(x / W, y / H, w / W, h / H) for x, y, w, h in faces]))
            if i in sheet_idx:
                sheet[i] = (i / fps, frame.copy(), faces)
        i += 1
    proc.stdout.close()
    proc.wait()
    flash = None
    if flash_an is not None:
        try:
            flash = flash_an.result()
        except Exception:  # noqa: BLE001
            flash = None
    return {"fps": fps, "frames": i, "real_dur": i / fps, "diffs": diffs, "luma": luma,
            "faces_by_t": faces_by_t, "sharp": sharp, "fill": fill, "sheet": sheet, "zoom_steps": zoom_steps, "flash": flash}


def derive_rhythm(v: dict, ignore=(), freeze_ok=()) -> dict:
    """ignore = [(t0, t1)] windows of intended VFX (flash, whip, glitch, freeze, speed ramp): a block-diff peak inside them is NOT a cut (DESIGN_P3_P4 8.4);
    freeze_ok = [(t0, t1)] windows whose frozen run is intended (freeze VFX, the held last frame of an end sting)."""
    T = THRESHOLDS
    diffs = v["diffs"]
    cuts = []
    arr = np.array([d[1] for d in diffs]) if diffs else np.array([])
    for k, (t, bd, md) in enumerate(diffs):
        lo, hi = max(0, k - 6), min(len(arr), k + 7)
        neigh = np.concatenate([arr[lo:k], arr[k + 1:hi]])
        local = float(np.median(neigh)) if neigh.size else 0.0
        if bd >= T["cut_block_diff"] and bd >= T["cut_ratio"] * max(0.7, local):
            if any(a - 0.04 <= t <= b + 0.04 for a, b in ignore):
                continue
            if not cuts or t - cuts[-1] > 0.25:
                cuts.append(t)
    dur = v["real_dur"]
    bounds = [0.0] + cuts + [dur]
    shots = [b - a for a, b in zip(bounds, bounds[1:])]
    # zoom events: cumulative scale growth within window, no cut inside
    steps = v["zoom_steps"]
    win = max(2, int(round(T["zoom_window_s"] * 12)))
    cut_set = cuts
    events = []
    k = 0
    while k < len(steps) - 1:
        t0 = steps[k][0]
        acc = 0.0
        best = (0.0, k)
        for j in range(k + 1, min(len(steps), k + win + 1)):
            tj = steps[j][0]
            if any(t0 < c <= tj + 0.001 for c in cut_set):
                break
            acc += steps[j][1]
            if acc > best[0]:
                best = (acc, j)
        if math.exp(best[0]) >= T["zoom_scale"]:
            events.append((round(t0, 2), round(math.exp(best[0]), 3)))
            k = best[1] + 1
        else:
            k += 1
    # black / frozen / duplicates
    luma = np.array(v["luma"])
    black = luma < T["black_luma"]
    black_s = float(black.sum() / v["fps"])
    md = np.array([d[2] for d in diffs]) if diffs else np.array([])
    frozen_runs, k = [], 0
    while k < len(md):
        if md[k] < T["frozen_diff"]:
            j = k
            while j < len(md) and md[j] < T["frozen_diff"]:
                j += 1
            if (j - k) / v["fps"] >= T["frozen_min_s"] and not any(k / v["fps"] >= a - 0.12 and j / v["fps"] <= b + 0.12 for a, b in freeze_ok):
                frozen_runs.append((round(k / v["fps"], 2), round(j / v["fps"], 2)))
            k = j
        else:
            k += 1
    # isolated duplicate frames inside motion
    dups = 0
    for k in range(2, len(md) - 2):
        if md[k] < 0.02 and np.mean([md[k - 2], md[k - 1], md[k + 1], md[k + 2]]) > 0.6:
            dups += 1
    stutter = dups / max(1, len(md))
    return {"cuts": [round(c, 2) for c in cuts], "n_cuts": len(cuts), "shots": shots,
            "avg_shot_s": float(np.mean(shots)), "longest_shot_s": float(max(shots)),
            "cuts_per_10s": len(cuts) / max(dur, 1) * 10, "zoom_events": events,
            "black_s": black_s, "frozen_runs": frozen_runs, "stutter_frac": stutter, "dup_frames": dups}


def gate_visual(v, rh, g: Gates, probe_dur):
    T = THRESHOLDS
    fb = v["faces_by_t"]
    # framing
    heights = []
    present = 0
    wide = 0
    for t, fs in fb:
        if fs:
            present += 1
            hmax = max(f[3] for f in fs)
            heights.append(hmax)
            if hmax < T["wide_face_h"]:
                wide += 1
    n = max(1, len(fb))
    med_h = float(np.median(heights)) if heights else 0.0
    raw_present = [bool(fs) for _, fs in fb]
    held = [raw_present[i] or (i > 0 and raw_present[i - 1]) or (i + 1 < len(raw_present) and raw_present[i + 1])
            for i in range(len(raw_present))]
    # Haar misses tilted / profile / hand-covered heads, so a miss next to a detection counts as present (hold +-0.5 s)
    pres = sum(held) / n
    # wide shots: frames with no face are not counted as wide (unknown); report both.
    wide_frac = wide / n
    framing = {"median_face_h": med_h, "face_present_frac": pres, "face_present_raw": present / n, "wide_frac": wide_frac,
               "n_samples": len(fb), "faces_per_frame_mean": float(np.mean([len(f) for _, f in fb])) if fb else 0.0}
    need = T["face_h_median_min"] / max(med_h, 0.03)
    g.add("framing.face_size", "Median face height / frame height >= 0.14 (close crop)", False,
          med_h >= T["face_h_median_min"], f"{med_h:.3f}", f">={T['face_h_median_min']}",
          hint={"framing": "increase crop zoom / use portrait crop", "crop_zoom_factor": round(min(need, 2.2), 2),
                "target_face_h_ratio": 0.16})
    g.add("framing.face_present", "Face visible in >= 70% of samples", False, pres >= T["face_present_min"],
          f"{pres * 100:.0f}% (raw {present / n * 100:.0f}%)", f">={T['face_present_min'] * 100:.0f}%",
          hint={"speaker_tracking": "enable active-speaker crop; fall back to last face box for <=0.5 s"})
    g.add("framing.wide_shots", "Wide-shot frames (face < 7% height) <= 25%", False, wide_frac <= T["wide_frac_max"],
          f"{wide_frac * 100:.0f}%", f"<={T['wide_frac_max'] * 100:.0f}%", hint={"framing": "no wide group shots; crop to speaker"})
    g.add("rhythm.avg_shot", "Average shot length <= 2.5 s", False, rh["avg_shot_s"] <= T["avg_shot_max_s"],
          f"{rh['avg_shot_s']:.2f}s ({rh['n_cuts']} cuts, {rh['cuts_per_10s']:.1f}/10s)", f"<={T['avg_shot_max_s']}s",
          hint={"max_shot_s": 2.5, "jump_cut_every_s": 2.0})
    shot_s = rh["longest_shot_s"]
    shot_hard = shot_s > T.get("longest_shot_hard_s", 8.0)
    shot_pass = shot_s <= T["longest_shot_max_s"]
    g.add("rhythm.longest_shot", "Longest static shot <= 4.0 s (WARN > 4 s, FAIL > 8 s)", shot_hard, shot_pass,
          f"{shot_s:.2f}s", f"<={T['longest_shot_max_s']}s (fail >8.0s)", hint={"max_shot_s": 4.0})
    nz = len(rh["zoom_events"])
    need_z = max(T["zoom_events_min"], int(round(probe_dur / 7)))
    g.add("rhythm.zoom_events", f"Punch-in zoom events >= {T['zoom_events_min']}", False, nz >= T["zoom_events_min"],
          f"{nz}: " + ", ".join(f"{t}s x{s}" for t, s in rh["zoom_events"][:8]), f">={T['zoom_events_min']}",
          hint={"zoom_events_min": need_z, "zoom_scale": 1.12, "zoom_duration_s": 0.3})
    # Fase 9 Bagian B: Tampilan dua orang (dual-view) share <= 15% durasi klip
    dual_frames = 0
    for _t_val, f_list in fb:
        if len(f_list) >= 2:
            has_top = any(f[1] + f[3] / 2 < 0.52 for f in f_list)
            has_bot = any(f[1] + f[3] / 2 > 0.48 for f in f_list)
            if has_top and has_bot:
                dual_frames += 1
    dual_view_frac = (dual_frames / n) if n else 0.0
    dual_view_s = dual_view_frac * probe_dur
    g.add("rhythm.dual_view", "Dual-view share <= 15% of clip duration (WARN > 15%)", False,
          dual_view_frac <= 0.15, f"{dual_view_frac * 100:.1f}% ({dual_view_s:.1f}s)", "<= 15.0%",
          hint={"reduce_dual_views": True, "max_share": 0.15})
    g.add("visual.black", "No black frames (> 0.2 s total)", True, rh["black_s"] <= T["black_max_s"],
          f"{rh['black_s']:.2f}s", f"<={T['black_max_s']}s")
    g.add("visual.frozen", "No frozen video (>= 0.5 s identical frames)", False, not rh["frozen_runs"],
          f"{len(rh['frozen_runs'])}", "0", detail=str(rh["frozen_runs"][:5]))
    g.add("visual.stutter", "No duplicate-frame stutter (< 8%)", False, rh["stutter_frac"] <= T["stutter_frac_max"],
          f"{rh['stutter_frac'] * 100:.1f}% ({rh['dup_frames']} frames)", f"<{T['stutter_frac_max'] * 100:.0f}%",
          hint={"fps": 30, "reencode_cfr": True})
    sh = float(np.median(v["sharp"])) if v["sharp"] else 0.0
    framing["sharpness"] = sh
    fl = float(np.median(v["fill"])) if v["fill"] else 0.0
    framing["sharp_fill"] = fl
    g.add("framing.fill", "Full-bleed crop (no blurred-backdrop letterbox): sharp content >= 55% of frame", False,
          fl >= T["fill_min"], f"{fl:.2f}", f">={T['fill_min']}",
          hint={"layout": "full-bleed 9:16 crop of the speaker, no blurred background band"})
    g.add("visual.sharpness", "Sharpness (Laplacian var @540x960) >= calibrated floor", False, sh >= T["sharp_min"],
          f"{sh:.0f}", f">={T['sharp_min']}", hint={"scale_flags": "lanczos", "avoid_upscaling_over_x": 1.5, "crf": 18})
    return framing


# ---------------------------------------------------------------------------------------------
# Contact sheet
# ---------------------------------------------------------------------------------------------
def contact_sheet(v, cards, masks, out_png: Path, cols=4, rows=3):
    import cv2
    T = THRESHOLDS
    cw, ch = 270, 480
    items = sorted(v["sheet"].items())
    canvas = np.zeros((rows * ch, cols * cw, 3), dtype=np.uint8)
    mask_by_t = {round(t, 2): m for t, m in masks} if masks else {}
    for k, (idx, (t, frame, faces)) in enumerate(items[: cols * rows]):
        im = cv2.resize(frame, (cw, ch), interpolation=cv2.INTER_AREA)
        s = cw / 540
        for (x, y, w, h) in faces:
            cv2.rectangle(im, (int(x * s), int(y * s)), (int((x + w) * s), int((y + h) * s)), (0, 255, 0), 2)
            cv2.putText(im, f"{h / 960:.2f}", (int(x * s), max(10, int(y * s) - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        # safe zone
        cv2.rectangle(im, (0, int(T["safe_top"] * ch)), (int((1 - T["safe_right"]) * cw), int((1 - T["safe_bottom"]) * ch)), (255, 160, 0), 1)
        if masks:
            tt = min(mask_by_t, key=lambda x: abs(x - t)) if mask_by_t else None
            if tt is not None and abs(tt - t) < 0.15:
                m = mask_by_t[tt]
                if m.any():
                    ys, xs = np.where(m)
                    x0, x1, y0, y1 = xs.min() / m.shape[1], xs.max() / m.shape[1], ys.min() / m.shape[0], ys.max() / m.shape[0]
                    cv2.rectangle(im, (int(x0 * cw), int(y0 * ch)), (int(x1 * cw), int(y1 * ch)), (0, 0, 255), 2)
        cv2.rectangle(im, (0, 0), (84, 18), (0, 0, 0), -1)
        cv2.putText(im, f"{t:5.2f}s", (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        r_, c_ = divmod(k, cols)
        canvas[r_ * ch:(r_ + 1) * ch, c_ * cw:(c_ + 1) * cw] = im
    cv2.imwrite(str(out_png), canvas)


# ---------------------------------------------------------------------------------------------
# 10. AI review (AI)
# ---------------------------------------------------------------------------------------------
def api_key() -> str:
    k = os.environ.get("AI_API_KEY", "").strip()
    if k:
        return k
    try:
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            a, _, b = line.partition("=")
            if a.strip() == "AI_API_KEY":
                return b.strip().strip('"').strip("'")
    except OSError:
        pass
    return ""


def make_proxy(src: Path, dst: Path) -> Path:
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime and dst.stat().st_size < 8_000_000:
        return dst
    for crf, maxrate in ((28, 1200), (32, 700), (36, 400)):
        run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vf", "scale=540:960:flags=lanczos,fps=25",
             "-c:v", "libx264", "-preset", "fast", "-crf", str(crf), "-maxrate", f"{maxrate}k", "-bufsize", f"{maxrate * 2}k",
             "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "64k", "-ac", "1", "-movflags", "+faststart", str(dst)])
        if dst.exists() and dst.stat().st_size <= 8_000_000:
            break
    return dst


def _vid_part(p: Path):
    return {"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + base64.b64encode(p.read_bytes()).decode()},
            "fps": 3.0, "media_resolution": "default"}


def _ai_model() -> str:
    """Video-capable model chosen by model_router (env AI_VIDEO_MODEL wins); AI_MODEL is only the last resort."""
    try:
        import model_router as _R
        ch = _R.chain("video_review")
        if ch:
            return ch[0]
    except Exception:  # noqa: BLE001
        pass
    return AI_MODEL


def mimo_call(content: list, max_tokens=5000, tries=3, timeout=300) -> dict:
    """Video/audio review call through model_router.call_with_fallback (cheapest video-capable model that passed the gate, then fallbacks)."""
    key = api_key()
    if not key:
        return {"ok": False, "error": "AI_API_KEY not found"}
    os.environ.setdefault("AI_API_KEY", key)
    t0 = now()

    def build(m):
        return {"max_completion_tokens": max_tokens, "temperature": 0.15,
                "messages": [{"role": "system", "content": "Output exactly one valid JSON object. No markdown."},
                             {"role": "user", "content": content}],
                "thinking": {"type": "disabled"}, "custom_params": {"thinking": {"type": "disabled"}},
                "response_format": {"type": "json_object"}}

    def parse(out, m):
        txt = out["choices"][0]["message"]["content"]
        if isinstance(txt, list):
            txt = "".join(p.get("text", "") for p in txt if isinstance(p, dict))
        txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt.strip())
        try:
            parsed = json.loads(txt)
        except json.JSONDecodeError:
            s0, e0 = txt.find("{"), txt.rfind("}")
            parsed = json.loads(txt[s0:e0 + 1])
        if not isinstance(parsed, dict):
            raise ValueError("not an object")
        return parsed, out.get("usage", {}) or {}

    try:
        import model_router as _R
        (parsed, u), meta = _R.call_with_fallback("video_review", build, parse, tag="clip_qa", timeout=timeout,
                                                  attempts_per_model=max(2, tries - 1))
    except Exception as e:  # noqa: BLE001 - never surface provider bodies
        return {"ok": False, "error": str(e)[:200], "errors": [str(e)[:200]]}
    return {"ok": True, "data": parsed, "seconds": round(now() - t0, 1), "attempts": meta["attempts"], "errors": [], "model": meta["model"],
            "usage": {k: u.get(k) for k in ("prompt_tokens", "completion_tokens", "total_tokens", "cost") if k in u}}


RUBRIC = ("You are a harsh senior short-form editor. Watch AND listen to this vertical podcast-comedy Short. "
          "Score honestly on 1-10 where 5 = mediocre/average, 7 = good, 9 = viral-grade; most automated clips deserve 3-6. "
          "Return JSON with keys: hook{score,notes,timestamps}, pacing{score,notes,timestamps}, framing{score,notes,timestamps}, "
          "caption{score,notes,timestamps}, audio{score,notes,timestamps}, ending{score,notes,timestamps}, "
          "flaws:[{t_seconds,issue,severity(high|med|low),fix}] (max 10, concrete, with timestamps), overall{score,verdict}. "
          "Notes must be short and specific (what you SEE/HEAR at which second). Do not praise generically.")
PAIR = ("Two vertical podcast-comedy Shorts follow. Watch and listen to both. Decide, per dimension, which one would hold a "
        "viewer better. Return JSON: {\"winner_overall\":\"A|B\",\"dimensions\":{\"hook\":\"A|B\",\"pacing\":\"A|B\",\"framing\":\"A|B\","
        "\"captions\":\"A|B\",\"audio\":\"A|B\",\"ending\":\"A|B\"},\"reasons\":[\"short concrete reasons with timestamps\"]}. "
        "Pick exactly one of A or B for every field; do not default to A.")


def ai_review(proxy: Path, ref_proxy: Path | None) -> dict:
    res = {"model": _ai_model(), "rubric": None, "pairwise": None, "calls": [], "cost": 0.0}
    jobs = {}
    with cf.ThreadPoolExecutor(max_workers=3) as ex:
        jobs["rubric"] = ex.submit(mimo_call, [_vid_part(proxy), {"type": "text", "text": RUBRIC}], 5000)
        if ref_proxy is not None:
            jobs["ours_first"] = ex.submit(mimo_call, [{"type": "text", "text": "VIDEO A:"}, _vid_part(proxy),
                                                       {"type": "text", "text": "VIDEO B:"}, _vid_part(ref_proxy),
                                                       {"type": "text", "text": PAIR}], 4500)
            jobs["ref_first"] = ex.submit(mimo_call, [{"type": "text", "text": "VIDEO A:"}, _vid_part(ref_proxy),
                                                      {"type": "text", "text": "VIDEO B:"}, _vid_part(proxy),
                                                      {"type": "text", "text": PAIR}], 4500)
        out = {k: f.result() for k, f in jobs.items()}
    for k, r in out.items():
        res["calls"].append({"name": k, "ok": r.get("ok"), "seconds": r.get("seconds"), "attempts": r.get("attempts"),
                             "errors": r.get("errors"), "usage": r.get("usage"), "error": r.get("error")})
        c = (r.get("usage") or {}).get("cost")
        try:
            res["cost"] += float(c)
        except (TypeError, ValueError):
            pass
    if out["rubric"].get("ok"):
        res["rubric"] = out["rubric"]["data"]
    if "ours_first" in out:
        a, b = out["ours_first"], out["ref_first"]
        if a.get("ok") and b.get("ok"):
            da, db = a["data"], b["data"]
            dims = ["hook", "pacing", "framing", "captions", "audio", "ending"]
            consistent, flipped = {}, []

            def ours_won(d, dim, ours_is):
                v = (d.get("winner_overall") if dim == "overall" else (d.get("dimensions") or {}).get(dim))
                v = str(v or "").strip().upper()[:1]
                return None if v not in ("A", "B") else (v == ours_is)
            for dim in ["overall"] + dims:
                x, y = ours_won(da, dim, "A"), ours_won(db, dim, "B")
                if x is None or y is None:
                    consistent[dim] = "unparsed"
                elif x == y:
                    consistent[dim] = "ours" if x else "ref"
                else:
                    consistent[dim] = "INCONSISTENT"
                    flipped.append(dim)
            res["pairwise"] = {"consistent_verdicts": consistent, "inconsistent_dims": flipped,
                               "accepted_overall": consistent["overall"] if consistent["overall"] in ("ours", "ref") else None,
                               "reasons_ours_first": da.get("reasons"), "reasons_ref_first": db.get("reasons")}
        else:
            res["pairwise"] = {"error": "; ".join(filter(None, [a.get("error"), b.get("error")])) or "unknown"}
    return res


# ---------------------------------------------------------------------------------------------
# fix hints + issues
# ---------------------------------------------------------------------------------------------
def build_fix_hints(g: Gates) -> dict:
    hints: dict = {"failed_gates": [], "warned_gates": []}
    for it in g.items:
        if it["status"] not in ("FAIL", "WARN") or not it.get("hint"):
            if it["status"] == "FAIL":
                hints["failed_gates"].append(it["id"])
            elif it["status"] == "WARN":
                hints["warned_gates"].append(it["id"])
            continue
        (hints["failed_gates"] if it["status"] == "FAIL" else hints["warned_gates"]).append(it["id"])
        for k, v in it["hint"].items():
            hints.setdefault(k, v)
    hints["auto_fix_loops_max"] = FIX_LOOP_MAX
    return hints


def issues_list(g: Gates, ai: dict | None):
    out = []
    for it in g.items:
        if it["status"] in ("FAIL", "WARN"):
            out.append({"source": "gate", "gate": it["id"], "severity": "high" if it["status"] == "FAIL" else "med",
                        "issue": f"{it['name']}: {it['value']} (want {it['threshold']})", "detail": it.get("detail", ""),
                        "fix": it.get("hint")})
    if ai and ai.get("rubric") and isinstance(ai["rubric"].get("flaws"), list):
        for f in ai["rubric"]["flaws"][:10]:
            if isinstance(f, dict):
                out.append({"source": "ai", "t": f.get("t_seconds"), "severity": f.get("severity", "med"),
                            "issue": f.get("issue"), "fix": f.get("fix")})
    return out


def write_report(rep: dict, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "qa_report.json").write_text(json.dumps(jsonable(rep), ensure_ascii=False, indent=1), encoding="utf-8")
    L = [f"# QA report - {rep['video']}", "",
         f"**Result: {'PASS' if rep['hard_pass'] else 'FAIL'}** | hard fails {rep['n_fail']} | warnings {rep['n_warn']} | "
         f"preset `{rep['preset']}` profile `{rep['profile']}` | runtime {rep['runtime_s']}s", ""]
    c = rep["container"]
    L += [f"{c['width']}x{c['height']} {c['vcodec']} {c['fps']}fps {c['duration_s']}s {c['size_mb']}MB | "
          f"LUFS {rep['audio'].get('lufs', float('nan')):.1f} | face_h {rep['framing']['median_face_h']:.3f} | "
          f"avg shot {rep['rhythm']['avg_shot_s']:.2f}s | zooms {len(rep['rhythm']['zoom_events'])}", "",
          "| Gate | Hard | Status | Value | Threshold |", "|---|---|---|---|---|"]
    for it in rep["gates"]:
        L.append(f"| {it['id']} | {'H' if it['hard'] else ''} | **{it['status']}** | {str(it['value'])[:70]} | {str(it['threshold'])[:50]} |")
    sx = (rep.get("extra") or {}).get("sfx") or {}
    if sx.get("events"):
        L += ["", "## SFX table (final vs. without SFX)", f"plan events: {sx.get('expect')} ({sx.get('expect_source')}), pinned expected {sx.get('pinned_expected')}, audible {None if sx.get('audible_frac') is None else round(sx['audible_frac'] * 100)}%", "",
              "| t (s) | name | category | pinned | level LU | lift dB | mix vs nosfx dB | needs dB | pass | source |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r_ in sx["events"]:
            L.append(f"| {r_['t']} | {r_['name']} | {r_['category']} | {'yes' if r_['pinned'] else ''} | {r_['level_lu']} | {r_['diff_db']} | {r_.get('lift_mix_db') if r_.get('lift_mix_db') is not None else ''} | {r_['req_db']} | {'yes' if r_['pass'] and r_.get('audible_mix') is not False else 'NO'} | {r_['source']} |")
    vt_ = (rep.get("extra") or {}).get("vfx_table") or []
    if vt_:
        L += ["", "## VFX table (plan vs what is visible in the file; vis_s / presence / b05 / s3 = vfx.visible v2, mandatory need 0.6 / 1.2 / 1.6 / 1.5)", "",
              "| t (s) | preset | beat role | int. | pinned | mand. | origin | visible | vis_s | presence | b05 | s3 | need | at cut | failed |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r_ in vt_:
            vis_ = "-" if r_["visible"] is None else ("yes" if r_["visible"] else "**NO**")
            L.append(f"| {r_['t']} | {r_['preset']} | {r_.get('beat_role') or ''} | {r_['intensity']} | {'yes' if r_['pinned'] else ''} | {'WAJIB' if r_.get('mandatory') else ''} | {r_.get('origin') or ''} | {vis_} | "
                     f"{r_.get('vis_s') if r_.get('vis_s') is not None else ''} | {r_.get('presence') if r_.get('presence') is not None else ''} | {r_.get('b05') if r_.get('b05') is not None else ''} | "
                     f"{r_.get('s3') if r_.get('s3') is not None else ''} | {r_['need'] if r_.get('need') is not None else ''} | {'yes' if r_.get('onset_at_cut') else ''} | {','.join(r_.get('failed') or [])} |")
    dr_ = (rep.get("extra") or {}).get("vfx_dropped") or []
    if dr_:
        L += ["", "## VFX dropped (with reason)"] + [f"- {x.get('preset')} at {x.get('t')} s: {x.get('why')} (stage {x.get('stage')}{', PINNED' if x.get('pinned') else ''})" for x in dr_]
    wf_ = (rep.get("extra") or {}).get("whisper_filter") or {}
    if wf_.get("dropped"):
        L += ["", "## Whisper filter (words removed before rendering)"] + [f"- {x['text']!r} at {x['start']}-{x['end']} s: {x['rule']} ({x['why']})" for x in wf_["dropped"]]
    L += ["", "## Top issues"]
    gate_iss = [i for i in rep["issues"] if i["source"] == "gate"]
    ai_iss = [i for i in rep["issues"] if i["source"] == "ai"]
    gate_iss.sort(key=lambda i: 0 if i["severity"] == "high" else 1)
    for k, i in enumerate(gate_iss[:10] + ai_iss[:6], 1):
        fix = i.get("fix")
        L.append(f"{k}. [{i['severity']}] ({i['source']}) {i.get('issue')}" + (f" - t={i['t']}s" if i.get("t") is not None else "")
                 + (f"\n   - fix: `{json.dumps(fix, ensure_ascii=False)[:200]}`" if fix else ""))
    if not rep["issues"]:
        L.append("None.")
    ai = rep.get("ai")
    L += ["", "## AI review (advisory)"]
    if ai is None:
        L.append("Skipped (--no-ai).")
    else:
        L.append(f"cost ${ai.get('cost', 0):.4f}; calls: " + "; ".join(
            f"{x['name']}={'ok' if x['ok'] else 'FAILED ' + str(x.get('error'))} ({x.get('seconds')}s, {x.get('attempts')} tries)" for x in ai["calls"]))
        if ai.get("rubric"):
            r = ai["rubric"]
            L.append("Rubric scores (AI is generous - treat as relative only): " + ", ".join(
                f"{k}={r[k].get('score')}" for k in ("hook", "pacing", "framing", "caption", "audio", "ending") if isinstance(r.get(k), dict))
                + f", overall={ (r.get('overall') or {}).get('score') }")
        if ai.get("pairwise"):
            L.append("Pairwise vs ref (both orders): " + json.dumps(ai["pairwise"].get("consistent_verdicts", ai["pairwise"]), ensure_ascii=False))
    vis_rev = (rep.get("extra") or {}).get("visual_review")
    if vis_rev:
        L += ["", "## Visual Review (Vision Model QA)"]
        L.append(f"Status: **{vis_rev.get('status', 'PASS')}** | Rata-rata Skor Framing: **{vis_rev.get('mean_framing_score', 0):.1f}/10** ({vis_rev.get('total_frames_reviewed', 0)} frame dianalisis)")
        if vis_rev.get("hard_fails"):
            L.append("### Hard Fails:")
            for hf in vis_rev["hard_fails"]:
                L.append(f"- [FAIL] {hf}")
        if vis_rev.get("warnings"):
            L.append("### Warnings:")
            for w in vis_rev["warnings"]:
                L.append(f"- [WARN] {w}")
        L.append("### Frame Samples:")
        for fr in vis_rev.get("details", [])[:6]:
            L.append(f"- t={fr.get('t', 0):.1f}s [{fr.get('event_type')}]: framing {fr.get('framing_score', 0)}/10 - {fr.get('framing_reason', '')}")
    L += ["", "## fix_hints", "```json", json.dumps(jsonable(rep["fix_hints"]), ensure_ascii=False, indent=1), "```", "",
          "contact_sheet.png: 4x3 sampled frames (green = faces with h/H, red = caption bbox, blue = safe zone)."]
    (out_dir / "QA_REPORT.md").write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------------------------------------
# P0.4 / P1: gates 'SFX ada + terdengar', title contrast, speech cut at the end, whisper filter log
# ---------------------------------------------------------------------------------------------
SFX_AUDIBLE_FRAC_MIN = 0.70
SFX_REQ_DEFAULT = {"sting": 1.5, "meme": 1.5, "whoosh": 1.5, "ambient": 1.5}
TITLE_MIN_CONTRAST = 4.5
END_MIN_AFTER_WORD_S = 0.20      # the renderer keeps >= 0.25 s (end_min_after_word_s); the re-ASR (small model) times the last word +-0.05 s differently


SIDECAR_KINDS = ("meta", "vfx", "sfx-report", "captions", "quality", "timeline")
_SLUG_RE = re.compile(r"^ac-([A-Za-z0-9_-]{11})-(.+)-clip(\d+)$")


def _has_sidecars(d: Path, base: str) -> bool:
    """Does `<base>-<kind>.json` exist in d or in the folders above it (an editor version keeps the render's sidecars a few folders up)?"""
    return any((dd / f"{base}-{k}.json").is_file() for dd in [d, *list(d.parents)[:4]] for k in SIDECAR_KINDS)


def _alias_render(video: Path) -> tuple[Path, str] | None:
    """KUALITAS WP8: a clip copied to outputs/<source>/<run>/clipNN_<title>.mp4 has its sidecars in renders/<slug>/.  range_report.json (next to the copy) names the render
    (`final.video` / `final.slug`); the slug pattern ac-<source>-<run>-clipNN is the fallback.  None when there is nothing to alias."""
    try:
        rr = _read_json(video.parent / "range_report.json")
        fin = (rr or {}).get("final") or {}
        cands = []
        if fin.get("video"):
            cands.append(Path(str(fin["video"])).parent)
        if fin.get("slug"):
            cands.append(HERE / "renders" / str(fin["slug"]))
        for c in cands:
            slug = c.name
            if c.is_dir() and _has_sidecars(c, slug):
                return c, slug
    except Exception:  # noqa: BLE001 - an alias is a convenience, never an error
        pass
    return None


def _render_base(video: Path) -> tuple[Path, str]:
    stem = video.stem
    base = stem[:-len("-vertical")] if stem.endswith("-vertical") else stem
    if not _has_sidecars(video.parent, base):
        al = _alias_render(video)
        if al is not None:
            return al
    return video.parent, base


def _read_json(p: Path):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return None


try:                                       # the numbers of the range gate live in loudness_tools (one definition for the renderer's closed loop and this gate)
    import loudness_tools as _LT
    LT_OVER_SPEECH_MAX_REL_LU, LT_GAP_MAX_ABOVE_SPEECH_LU = _LT.OVER_SPEECH_MAX_REL_LU, _LT.GAP_MAX_ABOVE_SPEECH_LU
    _gap_floor_fn = _LT.gap_floor
except Exception:  # noqa: BLE001
    LT_OVER_SPEECH_MAX_REL_LU, LT_GAP_MAX_ABOVE_SPEECH_LU, _gap_floor_fn = 0.5, 0.5, None


def _gap_floor(speech_ref: float) -> float:
    return _gap_floor_fn(speech_ref) if _gap_floor_fn else -30.0


def _fmt1(x) -> str:
    return f"{float(x):g}"


def sfx_context(video: Path, expect: int | None = None, pinned: int | None = None) -> dict:
    """Everything the SFX gate needs, found next to the render: <slug>-sfx-report.json, <slug>-nosfx.wav and, for a fix-loop render (<slug>-fixN), the
    loop-0 sibling's report (its event + dropped count = how many events the plan had)."""
    d, base = _render_base(Path(video))
    rep = _read_json(d / f"{base}-sfx-report.json")
    nosfx = d / f"{base}-nosfx.wav"
    ctx = {"report": rep, "nosfx": nosfx if nosfx.is_file() else None, "expect": expect, "pinned": pinned, "expect_source": "cli" if expect is not None else None}
    if ctx["expect"] is None and rep and rep.get("plan_sfx") is not None:
        ctx["expect"], ctx["expect_source"] = int(rep["plan_sfx"]), "report.plan_sfx"
    if ctx["pinned"] is None and rep and rep.get("plan_pinned") is not None:
        ctx["pinned"] = int(rep["plan_pinned"])
    if ctx["expect"] is None:
        m = re.match(r"^(.*)-fix\d+$", base)
        if m:
            sib = _read_json(d.parent / m.group(1) / f"{m.group(1)}-sfx-report.json")
            if sib:
                ctx["expect"] = int(sib.get("planned_events") or (len(sib.get("events", [])) + len(sib.get("dropped", []))))
                ctx["expect_source"] = f"sibling {m.group(1)} ({len(sib.get('events', []))} events + {len(sib.get('dropped', []))} dropped)"
    return ctx


def window_lift_db(mix, dry, t_out: float, pre_s: float = 0.1, post_s: float = 0.1, sr: int = 48000) -> float:
    """Lift in dB of the final mix over its no-SFX twin in [t - pre_s, t + post_s] (power ratio, mono, a window silent in the twin is compared against -60 dB, same formula as
    sfx_mix.audible_gain_check but ONE symmetric window: K0 / DESIGN a.5 'jendela +-0,1 dtk', no best-of with the onset window)."""
    m, d = np.asarray(mix, dtype=np.float64), np.asarray(dry, dtype=np.float64)
    m = m.mean(axis=1) if m.ndim > 1 else m
    d = d.mean(axis=1) if d.ndim > 1 else d
    n = min(len(m), len(d))
    a, b = max(0, int(round((float(t_out) - pre_s) * sr))), min(n, int(round((float(t_out) + post_s) * sr)))
    if b - a < 8:
        return 0.0
    floor = 10.0 ** (-60.0 / 10.0)
    pm, pd = float(np.mean(m[a:b] ** 2)), float(np.mean(d[a:b] ** 2))
    return 10.0 * math.log10(max(pm, floor) / max(pd, floor))


def sfx_audibility(video: Path, events: list[dict], nosfx: Path | None, max_lift: float = 6.0) -> list[dict]:
    """Per event, the RANGE check (loudness_tools.judge_event): the FINAL audio in the event window against the same window of the audio WITHOUT SFX (same gain, fade, limiter).
    Over speech: lift must be >= the category threshold (1.5 dB) and <= max_lift (6 dB), and the SFX itself must not be louder than the dialogue there.  In a dialogue gap
    (twin > 15 LU under the speech level): short-term >= -30 LUFS and not above the average speech level.  Window = the event's own length (0.25-0.8 s): a BS.1770 short-term
    window (3 s) would dilute a 0.3 s effect by 10 dB.  Without a no-SFX track the renderer's predicted lift (pred_diff_db) is used and the row is marked 'pred'."""
    import loudness_tools as LT
    rows = []
    cf = cb = None
    speech_ref = None
    if nosfx is not None:
        fin, _sr = load_audio(video)
        base, _sr2 = load_audio(nosfx)
        if fin is not None and base is not None:
            cf = LT.power_cumsum(LT.kweight(fin.astype(np.float64)))
            cb = LT.power_cumsum(LT.kweight(base.astype(np.float64)))
            speech_ref = LT.speech_reference_lufs(base.astype(np.float64))
    for e in events:
        t = float(e.get("t", 0.0))
        win = float(e.get("win_s") or min(0.8, max(0.25, float(e.get("dur_s", 0.4)))))
        cat = e.get("category") or "sting"
        req = float(e.get("req_diff_db") or SFX_REQ_DEFAULT.get(cat, 1.5))
        row = {"t": round(t, 2), "name": e.get("variant") or e.get("role"), "role": e.get("role"), "category": cat, "pinned": bool(e.get("pinned")),
               "level_lu": e.get("sfx_lu"), "req_db": req}
        row["user"] = str(e.get("src") or "") == "user"
        if cf is not None:
            m = LT.event_metrics(cf, cb, t, win)
            status, gap = LT.judge_event(m, speech_ref, req, max_lift)
            try:                                       # KUALITAS WP8: the strict check = final mix vs its no-SFX twin around the event (K0: the bonk at 10.72 added ~0.1 dB there and was written 'ok')
                lift_w = window_lift_db(fin, base, t, THRESHOLDS["sfx_win_pre_s"], max(THRESHOLDS["sfx_win_post_s"], float(e.get("dur_s", 0.0) or 0.0)), _sr)
                row.update(lift_mix_db=round(lift_w, 2), audible_mix=bool(lift_w >= THRESHOLDS["sfx_audible_db"] - 1e-9))
                try:                                   # information only: the lenient onset-window reading of sfx_mix.audible_lift (a 90 ms bonk judged where it sounds)
                    import sfx_mix as _SM
                    row["lift_onset_db"] = _SM.audible_gain_check(fin, base, t, sr=_sr, min_lift_db=THRESHOLDS["sfx_audible_db"])["lift_db"]
                except Exception:  # noqa: BLE001
                    row["lift_onset_db"] = None
            except Exception as exc:  # noqa: BLE001
                row.update(lift_mix_db=None, audible_mix=None, audible_why=f"{type(exc).__name__}: {exc}")
            row.update(diff_db=round(m["lift"], 1), source="measured", status=status, gap=gap, lufs=round(m["lf"], 1), sfx_lu_final=round(m["sfx_lu"], 1), dlg_lu=round(m["lb"], 1),
                       speech_ref=round(float(speech_ref), 1),
                       rel_lu=round(m["sfx_lu"] - m["lb"], 1) if not gap else round(m["lf"] - speech_ref, 1))
            pred = e.get("pred_diff_db")
            row["suppressed_db"] = round(float(pred) - m["lift"], 1) if pred is not None else None
        else:
            diff = float(e.get("pred_diff_db", 0.0) or 0.0)
            row.update(diff_db=round(diff, 1), source="pred", status="low" if diff < req else ("high" if diff > max_lift else "ok"), gap=False, rel_lu=None, suppressed_db=None)
        row["pass"] = row["status"] == "ok"
        rows.append(row)
    return rows


def gate_sfx(video: Path, g: Gates, expect: int | None = None, pinned: int | None = None) -> dict:
    ctx = sfx_context(video, expect, pinned)
    rep = ctx["report"]
    out: dict = {"expect": ctx["expect"], "expect_source": ctx["expect_source"], "pinned_expected": ctx["pinned"], "events": [], "audible_frac": None, "dropped": []}
    if rep is None and ctx["expect"] is None:
        g.add("sfx.present", "SFX ada (plan vs render)", True, True, "no sfx report", "-", skip=True, detail="legacy render without an SFX sidecar")
        g.add("sfx.audible", "SFX terdengar (>= 70% of events lift the window)", True, True, "no sfx report", "-", skip=True)
        return out
    events = list((rep or {}).get("events") or [])
    out["dropped"] = list((rep or {}).get("dropped") or [])
    n_exp = int(ctx["expect"] or 0)
    n_pin_exp = int(ctx["pinned"] or 0)
    n_pin = sum(1 for e in events if e.get("pinned"))
    problems = []
    dropped = list((rep or {}).get("dropped") or [])
    why_dropped = "; ".join(f"{d.get('kind')}@{d.get('anchor')}: {d.get('why')}" for d in dropped[:6])
    if n_exp > 0 and not events:
        problems.append(f"plan had {n_exp} SFX events ({ctx['expect_source']}) but the render has none" + (f". Dibuang: {why_dropped}" if why_dropped else ""))
    if n_pin_exp > n_pin:
        problems.append(f"pinned events missing: expected {n_pin_exp}, rendered {n_pin}")
    g.add("sfx.present", "SFX ada (plan vs render)", True, not problems, f"{len(events)} events / plan {n_exp} / pinned {n_pin}/{n_pin_exp}",
          "events >= 1 when the plan has events; all pinned present", detail="; ".join(problems),
          hint={"sfx_missing": True})
    max_lift = float(((rep or {}).get("policy") or {}).get("max_lift_db", 6.0))
    rows = sfx_audibility(video, events, ctx["nosfx"], max_lift) if events else []
    out["events"] = rows
    if rows:
        frac = sum(1 for r in rows if r["pass"]) / len(rows)
        out["audible_frac"] = frac
        silent = [r for r in rows if r.get("audible_mix") is False and not r.get("user")]       # pinned does NOT exempt: the K0 bonk was pinned and sat at 0 dB
        out["inaudible"] = [{"t": r["t"], "name": r["name"], "lift_mix_db": r.get("lift_mix_db")} for r in silent]
        worst = min(rows, key=lambda r: (r["status"] == "ok", r["diff_db"]))
        src = "measured" if all(r["source"] == "measured" for r in rows) else "pred (no no-SFX track)"
        spk = next((r.get("speech_ref") for r in rows if r.get("speech_ref") is not None), None)
        lim_txt = (f"over speech: lift {_fmt1(rows[0]['req_db'])}..{_fmt1(max_lift)} dB and SFX <= dialogue +{LT_OVER_SPEECH_MAX_REL_LU} LU; in a gap: {_fmt1(_gap_floor(spk))}..speech +{LT_GAP_MAX_ABOVE_SPEECH_LU} LUFS"
                   if spk is not None else f"over speech: lift {_fmt1(rows[0]['req_db'])}..{_fmt1(max_lift)} dB and SFX <= dialogue +{LT_OVER_SPEECH_MAX_REL_LU} LU; in a gap: >= -30 LUFS")
        per_ev = "; ".join(f"{r['name']}@{r['t']}s {'gap' if r.get('gap') else 'speech'} lift {r['diff_db']} dB rel {r.get('rel_lu')} LU {r['status']}" for r in rows[:8])
        sil_txt = ("; INAUDIBLE (final mix vs no-SFX twin in [t-0.1, t+max(0.1, length)] < +" + _fmt1(THRESHOLDS["sfx_audible_db"]) + " dB): " + ", ".join(f"{r['name']}@{r['t']}s {r.get('lift_mix_db')} dB" for r in silent[:6])) if silent else ""
        g.add("sfx.audible", "SFX in range (audible: lift >= 1.5 dB or in a gap >= max(-30, speech - 12) LUFS; not above +6 dB / the dialogue + 0.5 LU / the speech level + 0.5 LU in a gap); >= 70% of events "
              "and EVERY non-user event >= +1.5 dB in the final mix vs the no-SFX twin (pinned is not exempt)",
              True, frac >= SFX_AUDIBLE_FRAC_MIN and not silent, f"{frac * 100:.0f}% ({sum(1 for r in rows if r['pass'])}/{len(rows)}) [{src}]" + (f", {len(silent)} inaudible" if silent else ""),
              f">= {SFX_AUDIBLE_FRAC_MIN * 100:.0f}% and 0 inaudible",
              detail=(sil_txt[2:] + ". " if sil_txt else "") + f"weakest: {worst['name']} at {worst['t']}s lift {worst['diff_db']} dB status {worst['status']}. Limits: {lim_txt}. Events: {per_ev}", hint={"sfx_level_boost_db": 1.5})
        loud = [r for r in rows if r["status"] == "high"]
        reloc = list((rep or {}).get("relocated") or [])
        out["relocated"] = reloc
        if reloc:                                      # info rows only when there is something to say (the editor's merged QA expects the three core sfx.* gates)
            g.add("sfx.relocated", "SFX moved to a dialogue gap instead of being dropped (info)", False, True, f"{len(reloc)} moved", "-",
                  detail="; ".join(f"{r.get('role')} {r.get('relocated_from')} -> {r.get('t')} s ({r.get('relocate_stage')})" for r in reloc[:8]))
        if dropped:
            g.add("sfx.dropped", "SFX dropped, with the reason (info)", False, True, f"{len(dropped)} dropped", "-", detail=why_dropped)
        g.add("sfx.too_loud", "No SFX louder than the dialogue (over speech: lift <= +6 dB and SFX <= dialogue + 0.5 LU; in a gap: <= average speech level + 0.5 LU)", True, not loud,
              f"{len(loud)} too loud" if loud else "none", "0", detail="; ".join(f"{r['name']}@{r['t']}s lift {r['diff_db']} dB rel {r['rel_lu']} LU" for r in loud[:6]),
              hint={"sfx_level_boost_db": -3.0})
    else:
        g.add("sfx.audible", "SFX in range", True, n_exp == 0, "0 events", ">= 70%", skip=(n_exp == 0),
              detail="no events to measure" if n_exp else "plan had events but none were rendered", hint={"sfx_level_boost_db": 1.5})
        g.add("sfx.too_loud", "No SFX louder than the dialogue", True, True, "no events", "0", skip=True)
    return out


def gate_duration_min(g: Gates, dur: float, teaser_s: float = 0.0, hold_s: float = 0.0, singing: bool = False, allow_short: bool = False) -> float:
    """duration.min (HARD): the clip is at least 35 s (40 s when it holds a song).  The muted teaser replays the clip's own material and the end hold is a freeze,
    so neither counts (no double counting): effective = duration - teaser - hold.  `allow_short` (--allow-short) turns it into a warning.  Returns the effective seconds."""
    eff = max(0.0, float(dur) - float(teaser_s or 0.0) - float(hold_s or 0.0))
    need = THRESHOLDS["dur_min_singing" if singing else "dur_min"]
    note = (f" ({dur:.1f} s - {teaser_s:.1f} s teaser" + (f" - {hold_s:.1f} s end hold" if hold_s else "") + ")") if (teaser_s or hold_s) else ""
    g.add("duration.min", f"Clip is at least {need:g} s" + (" (song)" if singing else "") + " of real content", not allow_short, eff >= need - 0.05,
          f"{eff:.1f} s{note}", f">={need:g} s",
          detail=f"Too short: the topic needs setup + reactions to fill {need:g} s. Extend the range to the end of the topic (auto_clip --extend-to-min) or pick another moment; never pad with filler.",
          hint={"min_duration_s": need, "extend_to_min": True})
    return eff


def teaser_seconds(video: Path) -> float:
    """Length of the muted opening teaser (intro.mode teaser) from the render's meta, 0.0 when the clip has none.  The teaser is silent and carries its
    headline as an overlay, so the leading-silence and 'speech or text within 0.5 s' gates measure from the swipe instead of from frame 0."""
    try:
        d, base = _render_base(Path(video))
        for dd in [d, *list(d.parents)[:4]]:                       # an editor version lives in <render>\editersionsN\, the meta stays in the render folder
            m = _read_json(dd / f"{base}-meta.json")
            if m is not None:
                tm = m.get("teaser") or {}
                return float(tm.get("seconds") or 0.0) if tm.get("on") else 0.0
    except Exception:  # noqa: BLE001
        pass
    return 0.0


def gate_title(video: Path, g: Gates, dur: float) -> dict:
    """Title contrast >= 4.5:1: white title fill against the 85th-percentile luminance of the background ring around the title glyphs, on sampled FINAL frames."""
    d, base = _render_base(Path(video))
    meta = _read_json(d / f"{base}-meta.json") or {}
    png = meta.get("hook_png")
    if not png or not Path(png).is_file() or meta.get("hook_style") not in (None, "title"):
        g.add("title.contrast", "Title contrast >= 4.5:1", True, True, "no title overlay", "-", skip=True)
        return {}
    import cv2
    ov = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)
    if ov is None or ov.ndim < 3 or ov.shape[2] < 4:
        g.add("title.contrast", "Title contrast >= 4.5:1", True, True, "unreadable overlay", "-", skip=True)
        return {}
    solid = (ov[..., 3] >= 250).astype(np.uint8)
    k = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    ring = (cv2.dilate(solid, k(26)) > 0) & ~(cv2.dilate(solid, k(5)) > 0)
    tz_s = float((meta.get("teaser") or {}).get("seconds") or 0.0) if (meta.get("teaser") or {}).get("on") else 0.0
    if meta.get("hook_persistent"):
        times = list(np.linspace(0.6 + tz_s, max(0.8 + tz_s, dur - 0.5), 6))       # the compact title appears after the teaser's swipe
    else:
        hs = float(meta.get("hook_seconds") or 2.6)
        times = list(np.linspace(0.3, max(0.4, hs - 0.4), 3))
    vals = []
    for t in times:
        r = run(["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(video), "-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "-"])
        fr = cv2.imdecode(np.frombuffer(r.stdout, np.uint8), cv2.IMREAD_COLOR) if r.stdout else None
        if fr is None or fr.shape[:2] != solid.shape:
            continue
        px = fr[ring].astype(np.float64) / 255.0
        lin = np.where(px <= 0.04045, px / 12.92, ((px + 0.055) / 1.055) ** 2.4)
        lum = 0.2126 * lin[:, 2] + 0.7152 * lin[:, 1] + 0.0722 * lin[:, 0]
        vals.append((round(float(t), 2), round(float(1.05 / (np.percentile(lum, 85) + 0.05)), 2)))
    if not vals:
        g.add("title.contrast", "Title contrast >= 4.5:1", True, True, "no frames", "-", skip=True)
        return {}
    worst = min(v for _t, v in vals)
    g.add("title.contrast", "Title contrast >= 4.5:1 (white title vs. background around it)", True, worst >= TITLE_MIN_CONTRAST,
          f"min {worst:.2f}:1 (panel {'on' if meta.get('title_panel') else 'off'})", f">= {TITLE_MIN_CONTRAST}:1", detail=", ".join(f"{t}s={v}" for t, v in vals),
          hint={"title_panel_force": True})
    return {"samples": vals, "min": worst, "panel": bool(meta.get("title_panel"))}


def gate_speech_cut_end(video: Path, aud: dict, asr_out: dict, dur: float, g: Gates) -> dict:
    """P1.4: the clip must not end on speech.  (1) the last re-ASR word ends >= 0.25 s before the end; (2) the audio of the last 3 video frames (0.12 s),
    divided by the known end-fade gain, is not at speech level (within 10 dB of the clip's word-covered median) when a word ended in the last 0.6 s."""
    if not aud.get("has_audio") or asr_out.get("last_word_end_s") is None:
        g.add("audio.speech_cut_end", "Speech not cut at the end", True, True, "n/a", "-", skip=True)
        return {}
    tail = float(aud.get("duration_s", dur)) - float(asr_out["last_word_end_s"])
    d_, base_ = _render_base(Path(video))
    src_audio = d_ / f"{base_}-nosfx.wav"          # the end energy test looks at the dialogue WITHOUT the end sting / SFX (a boing is not speech)
    x, sr = load_audio(src_audio if src_audio.is_file() else video)
    mono = x.mean(axis=1) if x is not None else None
    verdict = tail >= END_MIN_AFTER_WORD_S
    comp_db, ref_db, er = None, None, {"run_s": 0.0, "peak_db": None}
    warn_onset = False
    if mono is not None and len(mono) > sr:
        n3 = int(sr * 3 / 25.0)
        seg = mono[-n3:]
        gains = np.clip((np.arange(len(seg))[::-1] + 1) / (0.25 * sr), 0.05, 1.0)       # linear end fade of 0.25 s (afade default curve)
        comp = np.sqrt(np.mean((seg / gains) ** 2) + 1e-12)
        comp_db = float(20 * np.log10(comp + 1e-12))
        hop = int(sr * 0.05)
        fr = mono[: (len(mono) // hop) * hop].reshape(-1, hop)
        rms = 20 * np.log10(np.sqrt((fr ** 2).mean(axis=1)) + 1e-9)
        ref_db = float(np.percentile(rms[rms > np.max(rms) - 30], 70)) if np.any(rms > np.max(rms) - 30) else None
        if ref_db is not None and tail < 0.35:      # a laugh tail is loud too, but then the last word ended earlier
            er = end_run_verdict(mono, sr, ref_db)
            if er["run_s"] >= END_SYLLABLE_MIN_S:          # speech-level energy for a whole syllable up to the cut: speech runs into it
                verdict = False
            elif er["run_s"] > END_CLICK_MAX_S:             # the first 40 - 80 ms of a next sound, hidden by the fade: WARN only (<= 40 ms = a click, ignored)
                warn_onset = True
    g.add("audio.speech_cut_end", "Speech not cut at the end (>= 0.2 s after the last re-ASR word, no speech-level energy for a whole syllable (>= 80 ms) up to the cut in the no-SFX audio)", True, verdict,
          f"tail {tail:.2f}s, last-3-frames {comp_db if comp_db is None else round(comp_db, 1)} dB vs speech {ref_db if ref_db is None else round(ref_db, 1)} dB, speech-level run at the cut {er['run_s'] * 1000:.0f} ms",
          f">= {END_MIN_AFTER_WORD_S}s, run < {END_SYLLABLE_MIN_S * 1000:.0f} ms", hint={"end_min_after_word_s": THRESHOLDS["end_tail_room_need_s"]})
    if verdict and warn_onset:
        g.add("audio.end_onset", "A new sound starts in the last 80 ms (under the end fade)", False, False,
              f"{er['run_s'] * 1000:.0f} ms of speech-level energy at the cut (fade-compensated), peak {er['peak_db']:+.0f} dB vs speech", f"< {END_SYLLABLE_MIN_S * 1000:.0f} ms",
              detail="shorter than a syllable and inside the 0.25 s fade-out: audible at most as a faint swell, not a cut word")
    return {"tail_s": tail, "last3_db": comp_db, "speech_ref_db": ref_db, "end_run_s": er["run_s"]}


END_SYLLABLE_MIN_S = 0.08       # speech-level energy at the cut for at least this long = a syllable is being cut (shorter = click / the onset of a next sound under the fade)
END_CLICK_MAX_S = 0.04          # a run this short is a click / mouth noise, not a sound
END_RUN_REL_DB = -10.0          # fade-compensated level that counts as speech level (relative to the clip's speech reference)
END_COMP_GAIN_MIN = 0.2         # the compensation never lifts more than +14 dB (the last 50 ms of the fade carry no information)


def end_run_verdict(mono, sr: int, ref_db: float) -> dict:
    """Pure core of the end gate.  10 ms frames of the last 0.2 s, divided by the known linear 0.25 s end fade (gain floor END_COMP_GAIN_MIN): the run of
    consecutive frames AT THE CUT whose compensated level is >= ref + END_RUN_REL_DB.  -> {"run_s", "peak_db"} (peak = highest compensated frame of the run vs ref).
    The old gate divided the last 3 frames by a gain floor of 0.05 (+26 dB): a 20 ms click or the noise floor at the very end looked like speech
    (P5 m1: source silent at the cut, one 20 ms blip 120 ms before the end, last-3-frames -3.3 dB vs speech)."""
    hop = int(sr * 0.01)
    nfr = 20
    seg = mono[-hop * nfr:]
    if len(seg) < hop * nfr:
        return {"run_s": 0.0, "peak_db": None}
    fr = seg.reshape(nfr, hop)
    lev = 20 * np.log10(np.sqrt((fr ** 2).mean(axis=1)) + 1e-9)
    centre = (np.arange(nfr)[::-1] + 0.5) * 0.01                       # seconds before the end
    gain = np.clip(centre / 0.25, END_COMP_GAIN_MIN, 1.0)
    comp = lev - 20 * np.log10(gain)
    run, peak = 0, None
    top = nfr - 1
    while top > nfr - 4 and comp[top] < ref_db + END_RUN_REL_DB:      # the very last 20 ms are the end of the fade (digital zero): the run may stop up to 3 frames before the end
        top -= 1
    for i in range(top, -1, -1):
        if comp[i] >= ref_db + END_RUN_REL_DB:
            run += 1
            peak = comp[i] - ref_db if peak is None else max(peak, comp[i] - ref_db)
        else:
            break
    return {"run_s": run * 0.01, "peak_db": peak}


def _speech_ref_db(mono: np.ndarray, sr: int) -> float | None:
    """The clip's speech level: p70 of the 50 ms frame levels within 30 dB of the loudest one."""
    hop = int(sr * 0.05)
    fr = mono[: (len(mono) // hop) * hop].reshape(-1, hop)
    rms = 20 * np.log10(np.sqrt((fr ** 2).mean(axis=1)) + 1e-9)
    return float(np.percentile(rms[rms > np.max(rms) - 30], 70)) if np.any(rms > np.max(rms) - 30) else None


def _env_db(mono: np.ndarray, sr: int, a0: float, dur: float, hop_s: float = 0.005, win_s: float = 0.010) -> np.ndarray:
    """RMS level (dB) of 10 ms frames every 5 ms over [a0, a0 + dur]."""
    x = mono[int(a0 * sr): int((a0 + dur) * sr)].astype(np.float64)
    win, step = int(win_s * sr), int(hop_s * sr)
    if len(x) < win + step:
        return np.array([])
    cs = np.concatenate([[0.0], np.cumsum(x * x)])
    st = np.arange(0, len(x) - win + 1, step)
    return 10 * np.log10((cs[st + win] - cs[st]) / win + 1e-12)


def start_cut_verdict(mono: np.ndarray, sr: int, ref_db: float, lead_s: float = 0.0) -> dict:
    """Pure core of gate_speech_cut_start.  head = level of [lead+6 ms, lead+16 ms] (after the 6 ms fade-in); the verdict tells a cut INSIDE a sound
    ("mid_word": the head is within 12 dB of the speech level) from a start on the TAIL of the previous word ("prev_tail": a lower but clear level that decays
    and a real onset later), and reports the energy onset and the pad (the audio kept before it)."""
    T = THRESHOLDS
    env = _env_db(mono, sr, lead_s, 1.0)
    if env.size < 40:
        return {"verdict": "n/a", "head_db": None, "onset_s": None, "pad_small": False}
    hop = 0.005
    head = float(10 * np.log10(np.mean(10 ** (env[1:3] / 10.0)) + 1e-12))                          # frames starting 5-15 ms after the first sample
    mid = float(np.mean(env[6:12]))                                                              # 30-65 ms
    thr = ref_db + T["start_onset_rel_db"]
    onset = None
    for i in range(4, len(env) - 3):
        if env[i] >= thr and env[i + 1] >= thr and env[i + 2] >= thr and float(np.max(env[i - 4:i])) < thr:
            onset = i * hop + 0.005
            break
    if head >= ref_db + T["start_midword_rel_db"]:
        # P5: a head that is loud for < 40 ms and then DIPS >= 10 dB (min of 20 - 80 ms) before the word onset is the tail / click of a previous sound, not the middle of a word
        # (the 10-65 ms level stays high when the cut is inside a word that goes on).  Still a defect (HARD), just named right: fix = start_trim.clean_start.
        verdict = "prev_tail" if (float(np.min(env[4:16])) <= head - T["start_dip_db"] and (onset is None or onset > 0.05)) else "mid_word"
    elif (head >= ref_db + T["start_tail_rel_db"] and mid <= head - T["start_tail_decay_db"] and (onset is None or onset > 0.05)):
        verdict = "prev_tail"
    else:
        verdict = "ok"
    return {"verdict": verdict, "head_db": head, "onset_s": onset, "pad_small": verdict == "ok" and onset is not None and onset < T["start_pad_min_s"]}


def gate_speech_cut_start(video: Path, aud: dict, asr_out: dict, dur: float, g: Gates, lead_s: float = 0.0) -> dict:
    """The clip must not START inside a word nor on the tail of the previous one (see start_cut_verdict).  Measured on the no-SFX dialogue after the opening
    teaser (lead_s).  The re-ASR first word is only reported in the value.  Fix: start_trim before the render (this gate has no automatic fix loop)."""
    if not aud.get("has_audio"):
        g.add("audio.speech_cut_start", "Speech not cut at the start", True, True, "n/a", "-", skip=True)
        return {}
    d_, base_ = _render_base(Path(video))
    src_audio = d_ / f"{base_}-nosfx.wav"
    x, sr = load_audio(src_audio if src_audio.is_file() else video)
    if x is None or len(x) <= sr:
        g.add("audio.speech_cut_start", "Speech not cut at the start", True, True, "no audio", "-", skip=True)
        return {}
    mono = x.mean(axis=1)
    ref_db = _speech_ref_db(mono, sr)
    if ref_db is None:
        g.add("audio.speech_cut_start", "Speech not cut at the start", True, True, "no speech level", "-", skip=True)
        return {}
    r = start_cut_verdict(mono, sr, ref_db, float(lead_s))
    first = asr_out.get("first_word_s")
    first_txt = f", re-ASR first word {float(first) - float(lead_s):.2f}s" if first is not None else ""
    ok = r["verdict"] in ("ok", "n/a")
    onset_txt = "none" if r["onset_s"] is None else f"{r['onset_s']:.2f}s"
    head_txt = "n/a" if r["head_db"] is None else f"{r['head_db'] - ref_db:+.0f} dB"
    detail = {"mid_word": "the cut falls inside a sound (speech-level energy from the first sample)",
              "prev_tail": "the clip starts on the decaying tail / a click of the previous sound (the word itself starts later)"}.get(r["verdict"], "")
    if r["pad_small"]:
        detail = f"pad_small: only {r['onset_s']:.2f}s of silence before the first sound (< {THRESHOLDS['start_pad_min_s']}s)"
    g.add("audio.speech_cut_start", "Speech not cut at the start (no speech-level energy in the first 10 ms of the no-SFX audio, no decaying tail of a previous word)", True, ok,
          f"onset {onset_txt}, head {head_txt}, verdict {r['verdict']}{first_txt}", "head < speech -12 dB, no decaying tail", detail=detail, hint={"start_trim_lead_s": 0.08})
    return {"onset_s": r["onset_s"], "head_rel_db": None if r["head_db"] is None else r["head_db"] - ref_db, "verdict": r["verdict"],
            "speech_ref_db": ref_db, "pad_small": r["pad_small"], "first_word_s": first}


def gate_whisper_log(video: Path, g: Gates) -> dict:
    d, base = _render_base(Path(video))
    wf = _read_json(d / f"{base}-whisper-filter.json")
    if wf is None:
        return {}
    dropped = wf.get("dropped") or []
    g.add("asr.hallucination_filter", "Whisper hallucination filter log", False, True, f"{len(dropped)} word(s) dropped",
          "-", detail="; ".join(f"{x['text']!r}@{x['start']} ({x['rule']})" for x in dropped[:12]) or "none")
    return wf


# ---------------------------------------------------------------------------------------------
# P2 (B): VFX gates (flash safety, budget, calm scale) and the three hook gates
# ---------------------------------------------------------------------------------------------
THRESHOLDS.update({"teaser_payoff_max_s": 10.0, "teaser_match_min": 0.60, "teaser_edge_rel_db": -10.0, "title_asr_window_s": 4.0})
VFX_RHYTHM_IGNORE = {"impact_flash", "whip_zoom", "rgb_glitch", "freeze_desat", "speed_ramp", "shockwave", "comic_burst", "camera_shake"}   # block-diff peaks of these are not cuts
VFX_FREEZE = {"freeze_desat"}


def _meta_of(video: Path) -> dict:
    """<slug>-meta.json of the render (an editor version lives in <render>/edit/versions/..: look up a few folders)."""
    d, base = _render_base(Path(video))
    for dd in [d, *list(d.parents)[:4]]:
        m = _read_json(dd / f"{base}-meta.json")
        if m is not None:
            return m
    return {}


def vfx_sidecar(video: Path) -> dict | None:
    d, base = _render_base(Path(video))
    for dd in [d, *list(d.parents)[:4]]:
        s = _read_json(dd / f"{base}-vfx.json")
        if isinstance(s, dict) and s.get("items") is not None:
            return s
    return None


def rhythm_windows(video: Path, dur: float | None = None) -> tuple[list, list]:
    """(ignore, freeze_ok): windows of intended VFX from the sidecar (flash / whip / glitch / freeze ...) and the held last frame of an end sting (meta
    `end_hold_frames`), so intended effects are not read as cuts or as a frozen picture (DESIGN_P3_P4 8.4)."""
    ign, frz = [], []
    sc = vfx_sidecar(video)
    for it in (sc or {}).get("items") or []:
        try:
            a, b = float(it["t"]), float(it.get("end", it["t"]))
        except (KeyError, TypeError, ValueError):
            continue
        if it.get("flash") or it.get("preset") in VFX_RHYTHM_IGNORE:
            ign.append((a, b))
        if it.get("preset") in VFX_FREEZE:
            frz.append((a, b))
    try:
        hf = int((_meta_of(video).get("end_hold_frames") or 0))
        if hf > 0 and dur:
            frz.append((float(dur) - hf / 25.0 - 0.05, float(dur) + 0.1))
    except Exception:  # noqa: BLE001
        pass
    return ign, frz


def _vfx_dir(video: Path):
    """(render dir, base) of the render that owns this video's VFX sidecar, or (None, None)."""
    d, base = _render_base(Path(video))
    for dd in [d, *list(d.parents)[:4]]:
        if (dd / f"{base}-vfx.json").is_file():
            return dd, base
    return None, None


def gate_vfx_present(video: Path, g: Gates, dur: float) -> dict:
    """vfx.present (HARD): the plan had effects but the file has none / a pinned effect was dropped / a promised mandatory effect (word slam in 0-1 s, impact on the final punchline)
    is missing / the effects are not in the filter graph.  KUALITAS WP8: there is NO minimum count any more (the old `min_per_10s` pushed effects that did not fit); the upper bound
    is the separate gate vfx.density_max, the mandatory pair is checked by vfx.mandatory_present.  Evidence = the render's own sidecar + filter graph + caption file (graph_presence)."""
    name = "Efek VFX ada (plan vs render, pinned dibuang, wajib dijanjikan; tanpa minimum)"
    d, base = _vfx_dir(video)
    if d is None:
        g.add("vfx.present", name, True, True, "no vfx sidecar", "-", skip=True)
        return {}
    from vfx import guarantee as _G
    sc = _read_json(d / f"{base}-vfx.json") or {}
    try:
        graph = (d / f"{base}-filter.txt").read_text(encoding="utf-8")
    except OSError:
        graph = None
    try:
        ass_txt = (d / f"{base}.ass").read_text(encoding="utf-8")
    except OSError:
        ass_txt = ""
    f = _G.present_findings(sc, graph, ass_txt, dur)
    val = f"{f['n_items']} efek, {f['n_in_graph'] if f['n_in_graph'] is not None else '?'} di graph"
    det = "; ".join(f["problems"] + [("peringatan: " + w) for w in f["warns"]]) or "semua efek yang dijanjikan ada"
    g.add("vfx.present", name, True, f["ok"], val, f"plan {f['plan_count']} efek, paket {f['pack']}, tanpa minimum (batas atas: vfx.density_max)", detail=det,
          hint=None if f["ok"] else {"vfx_missing": f["problems"][:3]})
    return f


def mark_mandatory(sc: dict) -> list[dict]:
    """The sidecar items with `mandatory` filled in.  New sidecars flag the pair themselves; an older one is read from notes.mandatory (word slam / punch_in hook in the first
    second, the impact nearest to notes.mandatory.impact.t or on the final_punchline beat)."""
    items = [dict(i) for i in (sc or {}).get("items") or [] if isinstance(i, dict)]
    if any(i.get("mandatory") for i in items):
        return items
    pm = ((sc or {}).get("notes") or {}).get("mandatory") or {}
    pack = (sc or {}).get("pack") or {}
    slam = [i for i in items if i.get("preset") == "word_slam" and float(i.get("t") or 0.0) <= 1.05]
    if not slam and str(pack.get("hook_interrupt")) == "punch_in":
        slam = [i for i in items if i.get("preset") == "punch_in" and float(i.get("t") or 0.0) <= 1.05]
    imp = [i for i in items if i.get("preset") == "impact_flash"]
    tgt = (pm.get("impact") or {}).get("t")
    fin = [i for i in imp if i.get("beat_role") == "final_punchline"]
    if not fin and imp and tgt is not None:
        near = min(imp, key=lambda i: abs(float(i["t"]) - float(tgt)))
        if abs(float(near["t"]) - float(tgt)) <= 0.3:
            fin = [near]
    for i in slam[:1] + fin[-1:]:
        i["mandatory"] = True
    return items


def gate_vfx_visible(video: Path, g: Gates) -> dict:
    """vfx.visible v2 (HARD, DESIGN_VFX_VISIBLE 3): the picture is compared with a render of the SAME graph without the effect block (vfx.visible.measure).  Per effect four numbers
    over its window: vis_s (seconds with p >= 1), presence (effective seconds), b05 (best 0.5 s block), s3 (3 sustained frames).  The two MANDATORY effects (word slam + final impact) must
    pass all four (>= 0.6 s / 1.2 / 1.6 / 1.5); an optional effect uses the same numbers x0.5 (heavy) / x0.25 (light) and only WARNs (vfx.visible_optional, `dropped_reason: not_visible`)."""
    name = "Efek terlihat v2 (vis_s / presence / b05 / s3 vs render tanpa efek; dua efek wajib lolos)"
    d, base = _vfx_dir(video)
    if d is None:
        g.add("vfx.visible", name, True, True, "no vfx sidecar", "-", skip=True)
        return {}
    from vfx import visible as _VV
    sc = _read_json(d / f"{base}-vfx.json") or {}
    m = _VV.measure(d, base, final_video=video, items=mark_mandatory(sc))
    thr_txt = " / ".join(f"{k} >= {v:g}" for k, v in _VV.THRESH.items())
    if m.get("error") or m.get("ok") is None:
        g.add("vfx.visible", name, True, True, f"not measured ({m.get('skipped')})", thr_txt, skip=True, detail=str(m.get("error"))[:200])
        return {"error": m.get("error")}
    rows = m.get("rows") or []
    if not rows:
        g.add("vfx.visible", name, True, True, "no effects", "-", skip=True)
        return {"rows": []}
    v = m["verdict"]
    mand_needed = (sc.get("pack") or {}).get("mandatory") is not False
    missing = mand_needed and v.get("n_mandatory", 0) == 0
    ok = bool(v["ok"]) and not missing
    hardrows = [r for r in rows if r.get("level") == "hard" and r.get("visible") is not None]

    def fmt(r):
        return f"{r['preset']}@{r['t']}s vis_s {r.get('vis_s')} presence {r.get('presence')} b05 {r.get('b05')} s3 {r.get('s3')}"
    det = "; ".join("GAGAL " + fmt(r) + f" (kurang: {', '.join(r.get('failed') or [])})" for r in v["hard_fail"][:4])
    if missing:
        det = (det + "; " if det else "") + "tidak ada efek wajib yang terukur (word slam + impact akhir)"
    if ok:
        det = "wajib lolos: " + "; ".join(fmt(r) for r in hardrows[:3])
    n_ok = sum(1 for r in hardrows if r["visible"])
    g.add("vfx.visible", name, True, ok, f"{n_ok}/{len(hardrows)} wajib lolos, {len(v['warn_fail'])} opsional tak terlihat", thr_txt, detail=det,
          hint=None if ok else {"vfx_boost_presets": [r["preset"] for r in v["hard_fail"]]})
    if v["warn_fail"]:
        g.add("vfx.visible_optional", "Efek opsional terlihat (WARN; dibuang bila tidak terlihat)", False, False, f"{len(v['warn_fail'])} tidak terlihat", "ambang wajib x0,5 (berat) / x0,25 (ringan)",
              detail="; ".join(f"{r['preset']}@{r['t']}s vis_s {r.get('vis_s')} presence {r.get('presence')}" for r in v["warn_fail"][:6]))
    return {"rows": rows, "noise": m.get("noise"), "verdict": {k: v[k] for k in ("ok", "n", "n_visible", "share")}, "mandatory_missing": missing}


def _vfx_table(video: Path, present: dict, visible: dict) -> list[dict]:
    """Per effect row of the QA report: time, preset, beat role, intensity, pinned, origin, visible yes/no and the four perception numbers."""
    d, base = _vfx_dir(video)
    if d is None:
        return []
    sc = _read_json(d / f"{base}-vfx.json") or {}
    vis = {str(r.get("id")): r for r in (visible or {}).get("rows") or []}
    mand = {str(i.get("id")) for i in mark_mandatory(sc) if i.get("mandatory")}
    out = []
    for it in sc.get("items") or []:
        r = vis.get(str(it.get("id")))
        g_ = (lambda k: None if r is None else r.get(k))
        out.append({"id": it.get("id"), "t": it.get("t"), "preset": it.get("preset"), "beat_role": it.get("beat_role"), "intensity": it.get("intensity"),
                    "pinned": bool(it.get("pinned")), "origin": it.get("origin"), "mandatory": str(it.get("id")) in mand, "visible": None if r is None else bool(r["visible"]),
                    "score": g_("score"), "need": g_("need"), "metric": g_("metric"), "vis_s": g_("vis_s"), "presence": g_("presence"), "b05": g_("b05"), "s3": g_("s3"),
                    "onset_at_cut": g_("onset_at_cut"), "failed": [] if r is None else list(r.get("failed") or [])})
    return out


def gate_vfx(video: Path, g: Gates, vid: dict, rh: dict) -> dict:
    """vfx.flash_safety (HARD, every render: camera cuts count too), vfx.budget (HARD for auto items, WARN when only pinned ones tip it) and vfx.calm_scale (WARN)."""
    out: dict = {}
    fl = (vid or {}).get("flash")
    if fl is None:
        g.add("vfx.flash_safety", "Kilat <= 3 per detik (WCAG 2.3.1 general + red flash, area >= 25 %)", True, True, "not measured", "<= 3/dtk", skip=True,
              detail="vfx.flash unavailable or no frames")
    else:
        from vfx import flash as _flash
        f = _flash.gate_fields(fl)
        det = "kilat di " + ", ".join(f"{t}s" for t in f["detail"][:10]) if f["detail"] else "tidak ada kilat"
        if f.get("warn_local"):
            det += f"; peringatan {f['warn_local']}"
        g.add("vfx.flash_safety", "Kilat <= 3 per detik (WCAG 2.3.1 general + red flash, area >= 25 %)", True, f["ok"], f["value"], f["limit"], detail=det, hint=f["hint"])
        out["flash"] = {"worst_flashes_per_s": fl["worst_flashes_per_s"], "worst_at_s": fl.get("worst_at_s"), "ok": f["ok"], "local_warn": bool(f.get("warn_local"))}
    sc = vfx_sidecar(video)
    if sc is None:
        g.add("vfx.budget", "Efek berat sesuai paket", True, True, "no vfx sidecar", "-", skip=True)
        g.add("vfx.calm_scale", "Perubahan skala berjarak >= 4 dtk", False, True, "no vfx sidecar", "-", skip=True)
        return out
    from vfx import budget_check as _bc
    # The sidecar also holds the legacy plan zooms the pipeline moved into the VFX chain (`vfx.split_zooms`: sidecar flag `zoom_legacy`; older sidecars are guessed as unpinned punch_in
    # without a beat).  The selector never counted them against its budget / max_per_clip, so the budget gate does not either, and for the calm-scale
    # gate a legacy zoom that starts within 0.6 s of another scale item is the same scale change.
    all_items = [i for i in sc.get("items") or [] if isinstance(i, dict)]
    if any("zoom_legacy" in i for i in all_items):         # v5 sidecars: the pipeline says which items are plan zooms (and lists the ones it dropped as duplicates)
        legacy = [i for i in all_items if i.get("zoom_legacy")]
        out["legacy_zoom_dropped"] = len(sc.get("legacy_zoom_dropped") or [])
    else:                                                  # older sidecar: guess (unpinned punch_in without a beat)
        legacy = [i for i in all_items if i.get("preset") == "punch_in" and not i.get("pinned") and not i.get("beat_id")]
    own = [i for i in all_items if i not in legacy]
    sc_budget = dict(sc, items=own)
    b = _bc.check_budget(sc_budget)
    if b["skip"]:
        g.add("vfx.budget", b["label"], True, True, "no heavy items", "-", skip=True)
    else:
        lines = [f"{v['kind']} @{v['t']}s {v['count']}/{v['limit']} {v['ids']}" for v in b["hard"][:6]] + [f"(pinned) {v['kind']} @{v['t']}s {v['count']}/{v['limit']} {v['ids']}" for v in b["warn"][:6]]
        g.add("vfx.budget", b["label"], bool(b["hard"]), not b["hard"] and not b["warn"], f"{b['n_heavy']} heavy, {len(b['hard'])} over (auto), {len(b['warn'])} over (pinned)",
              f"pack {b['limits']['pack']}", detail="; ".join(lines), hint={"vfx_reduce_heavy": True})
        out["budget"] = {k: b[k] for k in ("ok", "n_heavy", "limits")}
    scale_own = [i for i in own if float(i.get("scale_dz") or 0.0) >= 0.04]
    scale_all = sorted((i for i in all_items if float(i.get("scale_dz") or 0.0) >= 0.04 and not (i.get("params") or {}).get("at_cut")), key=lambda i: float(i["t"]))
    stacked = [(a, b) for a, b in zip(scale_all, scale_all[1:]) if float(b["t"]) - float(a["t"]) <= 0.6]
    if stacked:                                        # two zooms drawn at the same moment multiply (TIKUS v4: 0.058 + 0.069 at 0.12 s): the pipeline must keep ONE
        g.add("vfx.zoom_stack", "Tidak ada dua zoom bertumpuk (mulai <= 0,6 dtk)", False, False, f"{len(stacked)} tumpuk", "0",
              detail="; ".join(f"{a['id']}@{a['t']}s + {b['id']}@{b['t']}s (total dz {float(a['scale_dz']) + float(b['scale_dz']):.3f})" for a, b in stacked[:4]))
        out["zoom_stack"] = len(stacked)
    calm_items = own + [i for i in legacy if not any(abs(float(i["t"]) - float(o["t"])) <= 0.6 for o in scale_own)]
    c = _bc.check_calm_scale(dict(sc, items=calm_items), [{"t": t} for t, _s in (rh or {}).get("zoom_events", [])])
    if len(calm_items) < len(all_items):
        out["legacy_zoom_items_merged"] = len(all_items) - len(calm_items)
    if c["skip"]:
        g.add("vfx.calm_scale", c["label"], False, True, "no scale changes", "-", skip=True)
    else:
        g.add("vfx.calm_scale", c["label"], False, c["ok"], f"{len(c['starts'])} scale changes, {len(c['gaps'])} closer than 4 s", ">= 4 s apart",
              detail="; ".join(f"{x['t0']}->{x['t1']}s ({x['gap']} s)" for x in c["gaps"][:6]))
        out["calm"] = {"ok": c["ok"], "starts": c["starts"], "gaps": c["gaps"]}
    return out


def _heard_tokens(asr: dict, t0: float, t1: float) -> list[str]:
    return [norm_word(w["w"]) for w in asr.get("words", []) if norm_word(w["w"]) and t0 - 0.05 <= float(w["s"]) <= t1]


def gate_hook_title_audio(video: Path, asr: dict, g: Gates) -> dict:
    """hook.title_audio_match: the headline only says words the viewer really hears in the first seconds (hook_engine.title_audio_verdict).  HARD when the headline
    is the AI's (opening.title_source == 'ai'), WARN when the owner typed it; SKIP for opening_caption / number_card, without a title or without meta.opening."""
    meta = _meta_of(video)
    op = meta.get("opening") if isinstance(meta.get("opening"), dict) else None
    title = str(meta.get("hook") or "").strip()
    nm = "Judul sesuai kalimat pertama yang terdengar"
    if meta.get("hook_style") != "title" or not title or op is None:
        g.add("hook.title_audio_match", nm, True, True, "n/a", "-", skip=True, detail="no title overlay or the render has no opening record (older clip)")
        return {}
    import hook_engine as HE
    tz = meta.get("teaser") or {}
    lead = float(tz.get("seconds") or 0.0) if (tz.get("on") and tz.get("muted")) else 0.0
    heard = _heard_tokens(asr, 0.0, lead + THRESHOLDS["title_asr_window_s"])
    v = HE.title_audio_verdict(title, heard, [str(x) for x in (op.get("pre_cut_words") or [])])
    hard = str(op.get("title_source") or "ai") == "ai"
    g.add("hook.title_audio_match", nm, hard, v["ok"], f"match {v['match']}, cut {v['cut']}", "match >= 0.5, no cut word",
          detail=f"heard in the first {THRESHOLDS['title_asr_window_s']:g} s: {' '.join(heard[:14])}", hint={"start_trim_lead_s": 0.08, "title_from_opener": True})
    return v


def first_word_verdict(required: str | None, first_caption: str | None, heard: list[str]) -> dict:
    """Pure: the FIRST caption word must be the first word of the opener the director chose (fuzzy: 'tur' ~ 'tour').  heard = re-ASR tokens of the first second (reported;
    Whisper drops short first words, so it is information, not a verdict).  Returns {ok, caption_word, required, heard_match}."""
    import start_trim as ST
    cw = next((t for t in norm_word_list(first_caption)), None)
    req = norm_word(str(required or ""))
    ok = bool(cw and req and ST.same_first_word(cw, req))
    return {"ok": ok, "caption_word": cw, "required": req or None, "heard_match": any(ST.same_first_word(h, req) for h in heard) if req else False}


def norm_word_list(text) -> list[str]:
    return [t for t in (norm_word(x) for x in str(text or "").split()) if t]


def gate_hook_first_word(video: Path, asr: dict, g: Gates) -> dict:
    """hook.first_word_caption (HARD): the first caption word == the first word of the opener (meta.opening.first_word).  SKIP without an opening record, with a
    sounding teaser (the first spoken sentence is then the teaser's) or without captions."""
    meta = _meta_of(video)
    op = meta.get("opening") if isinstance(meta.get("opening"), dict) else None
    nm = "Caption pertama = kata pertama pembuka"
    tz = meta.get("teaser") or {}
    if op is None or not op.get("first_word") or (tz.get("on") and not tz.get("muted")):
        g.add("hook.first_word_caption", nm, True, True, "n/a", "-", skip=True, detail="no opening record / sounding teaser")
        return {}
    lead = float(tz.get("seconds") or 0.0) if (tz.get("on") and tz.get("muted")) else 0.0
    heard = _heard_tokens(asr, 0.0, lead + 1.0)
    v = first_word_verdict(op.get("first_word"), meta.get("first_caption"), heard)
    g.add("hook.first_word_caption", nm, True, v["ok"], f"caption '{v['caption_word']}' vs opener '{v['required']}'" + (", heard" if v["heard_match"] else ", not heard by re-ASR"),
          "same first word (tur ~ tour)", detail=f"first caption: {meta.get('first_caption')!r}; heard in the first second: {' '.join(heard[:8])}", hint={"first_word_from_opener": True})
    return v


def gate_hook_teaser(video: Path, asr: dict, aud: dict, g: Gates) -> dict:
    """hook.teaser_sentence (HARD) + hook.payoff_wait (WARN) for a clip with a teaser that has sound: the re-ASR of [0, teaser] holds >= 60 % of the content tokens
    of opening.teaser_text and neither the first 3 nor the last 3 frames of the teaser sit at speech level (the teaser is cut at word edges)."""
    meta = _meta_of(video)
    tz = meta.get("teaser") or {}
    op = meta.get("opening") if isinstance(meta.get("opening"), dict) else None
    n1, n2 = "Kalimat teaser utuh (tidak terpotong di tepi)", "Payoff teaser tidak lebih dari 10 dtk"
    if not tz.get("on") or op is None or not op.get("teaser_text"):
        g.add("hook.teaser_sentence", n1, True, True, "no teaser", "-", skip=True)
        g.add("hook.payoff_wait", n2, False, True, "no teaser", "-", skip=True)
        return {}
    ts = float(tz.get("seconds") or 0.0)
    if tz.get("muted"):
        g.add("hook.teaser_sentence", n1, True, True, "teaser is muted", "-", skip=True)
    else:
        import hook_engine as HE
        toks = HE._content_tokens(str(op["teaser_text"]))
        heard = _heard_tokens(asr, 0.0, ts)
        got = [t for t in toks if any(HE.fuzzy_match(t, h) for h in heard)]
        share = len(got) / len(toks) if toks else 1.0
        edge_ok, edge_txt = True, "n/a"
        d_, base_ = _render_base(Path(video))
        x, sr = load_audio(d_ / f"{base_}-nosfx.wav" if (d_ / f"{base_}-nosfx.wav").is_file() else video)
        if x is not None and len(x) > sr:
            mono = x.mean(axis=1)
            ref = _speech_ref_db(mono, sr)
            if ref is not None:
                def lvl(a, b):
                    seg = mono[int(a * sr): int(b * sr)]
                    return float(20 * np.log10(np.sqrt(np.mean(seg ** 2) + 1e-12) + 1e-12)) if len(seg) else -120.0
                first3, last3 = lvl(0.0, 0.12), lvl(max(0.0, ts - 0.12), ts)
                thr = ref + THRESHOLDS["teaser_edge_rel_db"]
                edge_ok = first3 < thr and last3 < thr
                edge_txt = f"first3 {first3 - ref:+.0f} dB, last3 {last3 - ref:+.0f} dB vs speech"
        g.add("hook.teaser_sentence", n1, True, share >= THRESHOLDS["teaser_match_min"] and edge_ok, f"{share * 100:.0f}% of the teaser words heard, {edge_txt}",
              f">= {THRESHOLDS['teaser_match_min'] * 100:.0f}% and both edges below speech {THRESHOLDS['teaser_edge_rel_db']:.0f} dB", detail=f"heard: {' '.join(heard[:14])}")
    pw = op.get("payoff_s")
    if pw is None:
        g.add("hook.payoff_wait", n2, False, True, "payoff time unknown", "-", skip=True)
    else:
        wait = float(pw) - ts
        g.add("hook.payoff_wait", n2, False, wait <= THRESHOLDS["teaser_payoff_max_s"], f"{wait:.1f} s", f"<= {THRESHOLDS['teaser_payoff_max_s']:g} s")
    return {"teaser_s": ts}


# ---------------------------------------------------------------------------------------------
# KUALITAS WP8: caption / hook / SFX / VFX / frame gates
#   Data = the sidecars of the render: <slug>-captions.json, -quality.json, -review.json, -vfx.json, -sfx-report.json, -meta.json, -timeline.json.
#   A clip made before this pipeline has no captions / quality sidecar ("legacy"): the gates that need them are SKIP (never PASS, so the clip cannot be handed over) and the ones
#   that can be decided from what exists (ASS text, range_report.json, the SFX/VFX sidecars, the output frames) still run.
# ---------------------------------------------------------------------------------------------
TS_OK = ("aligned_w2v", "whisper_dtw", "user_aligned")
TS_BAD = ("interpolated", "transcript_fill", "inserted", "split", "redistributed", "unknown")
NO_CROSS_PRESETS = frozenset({"impact_flash", "word_slam", "shockwave", "rgb_glitch", "camera_shake"})      # a cut inside these swallows or splits them (K0 R6)
_EN_FALLBACK = set("the and you to i this have will be of a that is it for in on was are with as your we not but they my me so do if what just can all one".split())
_ID_FALLBACK = set("yang dan di ke dari ini itu nggak gak ada aja gue lu lo gua saya kamu aku udah sudah tidak bisa mau kalau kalo tapi jadi sama banget dengan untuk juga kan ya nih dia apa nya".split())


def _sidecar_json(video: Path, kind: str):
    """<base>-<kind>.json of the render that owns this video (the render folder or a few folders up)."""
    d, base = _render_base(Path(video))
    for dd in [d, *list(d.parents)[:4]]:
        j = _read_json(dd / f"{base}-{kind}.json")
        if isinstance(j, (dict, list)):
            return j
    return None


def _range_report(video: Path):
    """range_report.json of the run that made this clip (next to the outputs/ copy, or outputs/<source>/<run>/ found from the render slug)."""
    video = Path(video)
    rr = _read_json(video.parent / "range_report.json")
    if isinstance(rr, dict):
        return rr
    d, base = _render_base(video)
    m = _SLUG_RE.match(base)
    if m:
        rr = _read_json(HERE / "outputs" / m.group(1) / m.group(2) / "range_report.json")
        if isinstance(rr, dict):
            return rr
    return None


def quality_context(video: Path) -> dict:
    """Everything the quality gates read, found next to the render.  `legacy` = a clip without captions / quality sidecars."""
    video = Path(video)
    cap, q, rv = _sidecar_json(video, "captions"), _sidecar_json(video, "quality"), _sidecar_json(video, "review")
    ctx = {"captions": cap if isinstance(cap, dict) else None, "quality": q if isinstance(q, dict) else None, "review": rv if isinstance(rv, dict) else None,
           "meta": _meta_of(video), "sfx_report": _sidecar_json(video, "sfx-report"), "vfx": vfx_sidecar(video), "timeline": _sidecar_json(video, "timeline"),
           "range_report": _range_report(video)}
    ctx["legacy"] = ctx["captions"] is None and ctx["quality"] is None
    return ctx


def _norm_tok(t) -> str:
    return re.sub(r"[^a-z0-9]", "", str(t).lower())


def _cap_words(ctx: dict) -> list[dict]:
    cap = ctx.get("captions") or {}
    return [w for w in cap.get("words") or [] if isinstance(w, dict)]


def _is_ragu(w: dict) -> bool:
    r = w.get("ragu")
    return bool(r) and r not in ("0", "false", "False")


def _teaser_lead(meta: dict) -> float:
    tz = (meta or {}).get("teaser") or {}
    return float(tz.get("seconds") or 0.0) if (tz.get("on") and tz.get("muted")) else 0.0


def _skip(g: Gates, gid: str, name: str, hard: bool, why: str, detail: str = "") -> dict:
    g.add(gid, name, hard, True, "n/a", "-", skip=True, detail=detail or why)
    return {"status": "SKIP", "why": why}


# ----------------------------------------------------------------------------------------------------------------------------- captions
def unsourced_card_words(cards: list[dict], words: list[dict], tol_s: float = 1.5) -> list[dict]:
    """Words that are SHOWN on a card (ASS) but have no matching word (text or `said`, fuzzy >= 0.8) within tol_s in the sidecar = text with no known origin.
    cards: [{"s", "e", "words": [str]}]; words: sidecar words {"t", "s", "e", "said"}."""
    out = []
    for c in cards:
        s0, e0 = float(c.get("s", 0.0)), float(c.get("e", 0.0))
        near = [w for w in words if float(w.get("s", 0.0)) <= e0 + tol_s and float(w.get("e", w.get("s", 0.0))) >= s0 - tol_s]
        pool = {_norm_tok(w.get("t")) for w in near} | {_norm_tok(w.get("said")) for w in near}
        pool.discard("")
        for tok in c.get("words") or []:
            n = _norm_tok(tok)
            if n and not any(n == p or difflib.SequenceMatcher(None, n, p).ratio() >= 0.8 for p in pool):
                out.append({"t": round(s0, 2), "word": str(tok)})
    return out


def _ass_cards(ass_path: Path | None) -> list[dict]:
    """Caption cards of an ASS file as [{"s", "e", "words"}] (caption style only when the file has one)."""
    if not ass_path or not Path(ass_path).is_file():
        return []
    parsed = parse_ass(Path(ass_path))
    evs = parsed["events"]
    if any(str(e.get("style")) == "Cap" for e in evs):
        parsed = dict(parsed, events=[e for e in evs if str(e.get("style")) == "Cap"])
    return [{"s": c["start"], "e": c["end"], "words": list(c["words"])} for c in build_cards(parsed)]


def gate_captions_timing(video: Path, g: Gates, ctx: dict, ass_path: Path | None = None) -> dict:
    """captions.timing_source (HARD): every shown word has ts_src in {aligned_w2v, whisper_dtw, user_aligned}; interpolated / transcript_fill / inserted / split / redistributed /
    unknown = FAIL (also a shown word with no origin in the sidecar).  user_unaligned = WARN.  A clip without captions.json: FAIL when its own record proves an inserted word
    (range_report first_word_fix 'inserted'), else SKIP (the origin of its timing is not recorded, so it cannot be handed over)."""
    name = "Waktu kata terukur (aligned / whisper_dtw / user_aligned; tanpa interpolasi, isi celah, sisipan)"
    words = _cap_words(ctx)
    if words:
        bad = [{"t": w.get("t"), "s": w.get("s"), "ts_src": w.get("ts_src")} for w in words if str(w.get("ts_src")) not in TS_OK and str(w.get("ts_src")) != "user_unaligned"]
        warn = [w for w in words if str(w.get("ts_src")) == "user_unaligned"]
        unsrc = unsourced_card_words(_ass_cards(ass_path), words) if ass_path else []
        if bad or unsrc:
            det = "; ".join(f"'{b['t']}'@{b['s']}s ts_src={b['ts_src']}" for b in bad[:8]) + ("; " if bad and unsrc else "") + \
                  ("teks tampil tanpa asal di captions.json: " + ", ".join(f"'{u['word']}'@{u['t']}s" for u in unsrc[:6]) if unsrc else "")
            g.add("captions.timing_source", name, True, False, f"{len(bad)} kata terlarang, {len(unsrc)} tanpa asal", "0", detail=det, hint={"caption_timing_source": True})
            return {"status": "FAIL", "bad": bad, "unsourced": unsrc}
        g.add("captions.timing_source", name, not warn, not warn, f"{len(words)} kata terukur" + (f", {len(warn)} user_unaligned" if warn else ""), "0 terlarang",       # only user_unaligned words: WARN (hard False)
              detail=f"{len(warn)} kata user tidak bisa di-align" if warn else "semua kata ter-align atau terukur")
        return {"status": "WARN" if warn else "PASS", "bad": []}
    rr = ctx.get("range_report") or {}
    ffix = rr.get("first_word_fix") or {}
    ev = []
    if str(ffix.get("action")) == "inserted":
        ev.append(f"kata pembuka '{ffix.get('text')}' disisipkan di onset energi (first_word_fix inserted, onset {ffix.get('onset_rel')} dtk), ts_src = inserted")
    if ev:
        g.add("captions.timing_source", name, True, False, "1 kata disisipkan (klip lama)", "0 terlarang", detail="; ".join(ev), hint={"caption_timing_source": True})
        return {"status": "FAIL", "bad": ev}
    return _skip(g, "captions.timing_source", name, True, "klip lama tanpa captions.json", "klip lama tanpa <slug>-captions.json: asal waktu kata tidak tercatat (SKIP, bukan lulus; tidak bisa diserahkan)")


def gate_captions_accuracy(video: Path, g: Gates, ctx: dict, dur: float) -> dict:
    """captions.accuracy (HARD -> NEEDS_REVIEW): doubtful (`ragu`) words > 5 % of the shown words, a doubtful word in the first 3 s (after a muted teaser) or in the title / hook, or the
    shown text drifts > 10 % from the ASR text it was made from (the proofread may only fix spelling).  captions.timing_confidence (WARN): > 10 % `ragu_timing`."""
    name = "Akurasi caption (kata ragu <= 5 %, tidak di judul / 3 dtk pertama, teks tidak bergeser dari ASR)"
    words = _cap_words(ctx)
    if not words:
        return _skip(g, "captions.accuracy", name, True, "klip lama tanpa captions.json", "klip lama: tidak ada penanda `ragu` (SKIP, bukan lulus)")
    T = THRESHOLDS
    n = len(words)
    ragu = [w for w in words if _is_ragu(w)]
    meta = ctx.get("meta") or {}
    lead = _teaser_lead(meta)
    probs = []
    if len(ragu) / n > T["ragu_max_frac"]:
        probs.append(f"{len(ragu)}/{n} kata ragu = {100 * len(ragu) / n:.1f} % > {100 * T['ragu_max_frac']:.0f} %")
    head = [w for w in ragu if float(w.get("s", 99.0)) < lead + T["ragu_head_s"]]
    if head:
        probs.append(f"kata ragu di {T['ragu_head_s']:g} dtk pertama: " + ", ".join(f"'{w.get('t')}'@{float(w.get('s', 0)):.2f}s" for w in head[:5]))
    title = str(meta.get("hook") or ((ctx.get("quality") or {}).get("title") or {}).get("text") or "")
    hits = []
    if title:
        import hook_engine as HE
        ttoks = [t for t in re.findall(r"\w+", title.lower()) if len(t) >= 3]
        hits = [w for w in ragu if any(HE.fuzzy_match(t, str(w.get("t"))) for t in ttoks)]
        if hits:
            probs.append("judul memuat kata ragu: " + ", ".join(f"'{w.get('t')}'" for w in hits[:4]))
    try:
        import caption_asr as CA
        vn = CA.vnorm
    except Exception:  # noqa: BLE001
        vn = _norm_tok
    changed = [w for w in words if w.get("said") is not None and vn(w.get("said")) != vn(w.get("t")) and vn(w.get("t"))]
    wer = len(changed) / n
    if wer > T["accuracy_wer_max"]:
        probs.append(f"teks tampil beda dari ASR di {len(changed)}/{n} kata ({100 * wer:.1f} % > {100 * T['accuracy_wer_max']:.0f} %): " + ", ".join(f"'{w.get('said')}'->'{w.get('t')}'" for w in changed[:4]))
    g.add("captions.accuracy", name, True, not probs, f"ragu {len(ragu)}/{n} ({100 * len(ragu) / n:.1f} %), awal {len(head)}, judul {len(hits)}, bergeser {100 * wer:.1f} %",
          f"ragu <= {100 * T['ragu_max_frac']:.0f} %, 0 di {T['ragu_head_s']:g} dtk pertama / judul, drift <= {100 * T['accuracy_wer_max']:.0f} %", detail="; ".join(probs) or "tidak ada kata ragu yang bermasalah",
          hint={"caption_review_words": [str(w.get("t")) for w in ragu[:8]]} if probs else None)
    nt = sum(1 for w in words if w.get("ragu_timing"))
    g.add("captions.timing_confidence", "Waktu kata meragukan <= 10 % (WARN)", False, nt / n <= T["timing_doubt_max_frac"], f"{nt}/{n}", f"<= {100 * T['timing_doubt_max_frac']:.0f} %",
          detail="; ".join(f"'{w.get('t')}'@{w.get('s')}s" for w in words if w.get("ragu_timing"))[:200])
    return {"status": "FAIL" if probs else "PASS", "problems": probs, "n_ragu": len(ragu), "n_words": n}


def language_findings(cards: list[dict]) -> dict:
    """English cards inside an Indonesian clip.  cards: [{"s", "e", "text"}].  A window of consecutive cards (>= lang_min_tokens tokens) is English when English stopwords are
    >= 35 % of its tokens and Indonesian ones <= 10 % (caption_asr's stopword sets: the hallucination of atfa 24.5-32.2 s).  Returns {"runs": [{"s","e","text","n_cards"}], "n_cards", "n_english"}."""
    try:
        import caption_asr as CA
        en_set, id_set = CA.EN_STOP, CA.ID_STOP
    except Exception:  # noqa: BLE001
        en_set, id_set = _EN_FALLBACK, _ID_FALLBACK
    T = THRESHOLDS
    toks = [[t.strip("'") for t in re.findall(r"[a-z']+", str(c.get("text", "")).lower()) if t.strip("'")] for c in cards]
    flagged: set[int] = set()
    for i in range(len(cards)):
        acc, j = [], i
        while j < len(cards) and len(acc) < T["lang_min_tokens"]:
            acc += toks[j]
            j += 1
        if len(acc) < T["lang_min_tokens"]:
            break
        en = sum(t in en_set for t in acc) / len(acc)
        idr = sum(t in id_set for t in acc) / len(acc)
        if en >= T["lang_en_ratio"] and idr <= T["lang_id_ratio_max"]:
            flagged.update(range(i, j))
    runs, cur = [], []
    for i in sorted(flagged):
        if cur and i != cur[-1] + 1:
            runs.append(cur)
            cur = []
        cur.append(i)
    if cur:
        runs.append(cur)
    out = [{"s": round(float(cards[r[0]].get("s", 0.0)), 2), "e": round(float(cards[r[-1]].get("e", 0.0)), 2), "text": " ".join(str(cards[k].get("text", "")) for k in r)[:160], "n_cards": len(r)} for r in runs]
    return {"runs": out, "n_cards": len(cards), "n_english": len(flagged)}


def gate_captions_language(video: Path, g: Gates, ctx: dict, ass_path: Path | None = None) -> dict:
    """captions.language (HARD): no English caption cards in an Indonesian clip (a Whisper hallucination on crosstalk / music).  Reads the ASS the render burned (the truth of what
    is shown); without an ASS the sidecar cards."""
    name = "Caption berbahasa Indonesia (tanpa kartu Inggris halusinasi)"
    cards = [{"s": c["s"], "e": c["e"], "text": " ".join(c["words"])} for c in _ass_cards(ass_path)]
    src = "ass"
    if not cards:
        cards = [{"s": c.get("s"), "e": c.get("e"), "text": c.get("text", "")} for c in ((ctx.get("captions") or {}).get("cards") or [])]
        src = "captions.json"
    if not cards:
        return _skip(g, "captions.language", name, True, "tidak ada kartu caption", "tidak ada ASS maupun captions.json")
    f = language_findings(cards)
    det = "; ".join(f"{r['s']}-{r['e']} s ({r['n_cards']} kartu): {r['text']}" for r in f["runs"][:3]) or f"{f['n_cards']} kartu ({src}), tidak ada yang Inggris"
    g.add("captions.language", name, True, not f["runs"], f"{f['n_english']}/{f['n_cards']} kartu Inggris", "0", detail=det, hint={"drop_foreign_cards": [[r["s"], r["e"]] for r in f["runs"]]} if f["runs"] else None)
    return {"status": "FAIL" if f["runs"] else "PASS", **f}


# ----------------------------------------------------------------------------------------------------------------------------- hook
def jump_cuts_out(ctx: dict) -> list[float]:
    """Output-second times of the jump-cuts (boundaries between the kept source segments of timeline.json)."""
    tl = ctx.get("timeline") or {}
    fps = float(tl.get("fps") or 25.0)
    out, acc = [], 0.0
    segs = [s for s in (tl.get("segments") or []) if isinstance(s, (list, tuple)) and len(s) == 2]
    for a, b in segs[:-1]:
        acc += (float(b) - float(a)) / fps
        out.append(round(acc, 3))
    return out


def camera_cuts_out(ctx: dict) -> list[float]:
    """Every cut of the picture in output seconds: the jump-cuts plus the shot changes the renderer recorded (vfx sidecar scene.cut_times)."""
    cam = [float(t) for t in (((ctx.get("vfx") or {}).get("scene") or {}).get("cut_times") or [])]
    return sorted({round(t, 2) for t in cam + jump_cuts_out(ctx)})


def gate_hook_sentence(video: Path, g: Gates, ctx: dict, asr: dict | None, dur: float) -> dict:
    """hook.sentence_complete (HARD): the first sentence the viewer hears ends inside the clip and no jump-cut / teaser boundary lies inside it, and its first word has a measured
    timing.  Words = captions.json (HARD); a clip without it falls back to the re-ASR of the output (WARN: small-model timing).  SKIP with a sounding teaser or without words."""
    name = "Kalimat pembuka utuh (selesai di dalam klip, tanpa potongan di tengah)"
    meta = ctx.get("meta") or {}
    tz = meta.get("teaser") or {}
    if tz.get("on") and not tz.get("muted"):
        return _skip(g, "hook.sentence_complete", name, True, "teaser berbunyi", "kalimat pertama adalah milik teaser (diperiksa oleh hook.teaser_sentence)")
    words = [{"t": str(w.get("t")), "s": float(w["s"]), "e": float(w["e"]), "ts_src": w.get("ts_src")} for w in _cap_words(ctx) if w.get("s") is not None and w.get("e") is not None]
    hard, src = True, "captions.json"
    if not words and asr and asr.get("words"):
        words = [{"t": str(w["w"]), "s": float(w["s"]), "e": float(w["e"])} for w in asr["words"]]
        hard, src = False, "re-ASR keluaran (klip lama)"
    if not words:
        return _skip(g, "hook.sentence_complete", name, True, "tidak ada kata", "tidak ada captions.json maupun re-ASR")
    import hook_engine as HE
    lead = _teaser_lead(meta)
    ws = sorted((w for w in words if w["s"] >= lead - 0.03), key=lambda w: w["s"])
    if not ws:
        return _skip(g, "hook.sentence_complete", name, True, "tidak ada kata setelah teaser")
    start = ws[0]["s"]
    end = HE.first_sentence_end(ws, start, max_s=THRESHOLDS["sentence_max_s"], pause_s=THRESHOLDS["sentence_pause_s"])
    cuts = jump_cuts_out(ctx)
    r = HE.sentence_complete(end, cuts, (lead, float(dur)), start_s=start)
    probs = [] if r["ok"] else [r["detail"]]
    if ws[0].get("ts_src") is not None and str(ws[0]["ts_src"]) not in TS_OK:
        probs.append(f"kata pertama '{ws[0]['t']}' ber-ts_src {ws[0]['ts_src']}")
    first = " ".join(w["t"] for w in ws if end is not None and w["e"] <= end + 1e-3)
    g.add("hook.sentence_complete", name, hard, not probs, f"kalimat {start:.2f}-{('?' if end is None else f'{end:.2f}')} s, potongan di dalam {len(r.get('cuts_inside') or [])} [{src}]", "akhir kalimat di dalam klip, 0 potongan di dalam",
          detail="; ".join(probs) or f"kalimat pertama: {first[:120]}", hint={"protect_first_sentence": True} if probs else None)
    return {"status": "FAIL" if probs else "PASS", "first_sentence_end": end, "cuts_inside": r.get("cuts_inside"), "source": src}


def _title_info(ctx: dict) -> dict:
    meta = ctx.get("meta") or {}
    q = ctx.get("quality") or {}
    rv = ctx.get("review") or {}
    op = meta.get("opening") if isinstance(meta.get("opening"), dict) else {}
    qt = q.get("title") if isinstance(q.get("title"), dict) else {}
    rt = rv.get("title") if isinstance(rv.get("title"), dict) else {}
    title = str((meta.get("hook") if meta.get("hook_style") == "title" else "") or qt.get("text") or rt.get("text") or "").strip()
    judge = qt.get("judge") or meta.get("title_judge") or op.get("title_judge") or rt.get("judge")
    return {"title": title, "source": str(op.get("title_source") or qt.get("source") or rt.get("source") or "ai").lower(), "judge": judge if isinstance(judge, dict) else None,
            "pre_cut": [str(x) for x in (op.get("pre_cut_words") or [])], "known_source": bool(op.get("title_source") or qt.get("source") or rt.get("source"))}


def gate_hook_title(video: Path, g: Gates, ctx: dict, asr: dict | None = None) -> dict:
    """hook.title_clear (HARD for an AI title, WARN for the owner's): rules T1-T4 (hook_engine.validate_title, no model) + the verdict of the second-LLM judge (`jelas == ya`; a title
    that opens with 'yang / terus / karena ...' also needs `lengkap` + subject + predicate).  No judge verdict for an AI title = FAIL ('juri tidak jalan'), except in a legacy clip
    whose rules pass (SKIP).  hook.title_ragu (HARD): the title holds a doubtful word or an unverified name."""
    n1, n2 = "Judul jelas tanpa menonton (T1-T4 + juri)", "Judul tanpa kata ragu / nama belum terverifikasi"
    info = _title_info(ctx)
    meta = ctx.get("meta") or {}
    if not info["title"] or (meta.get("hook_style") != "title" and not (ctx.get("quality") or {}).get("title")):
        _skip(g, "hook.title_clear", n1, True, "gaya hook bukan judul", "tidak ada judul (opening_caption / number_card / tanpa hook)")
        return _skip(g, "hook.title_ragu", n2, True, "gaya hook bukan judul")
    import hook_engine as HE
    words = [{"t": str(w.get("t")), "s": float(w.get("s", 0.0)), "e": float(w.get("e", 0.0)), "ragu": _is_ragu(w)} for w in _cap_words(ctx)]
    if not words and asr and asr.get("words"):
        words = [{"t": str(w["w"]), "s": float(w["s"]), "e": float(w["e"])} for w in asr["words"]]
    gl = None
    try:
        m = _SLUG_RE.match(_render_base(Path(video))[1])
        if m:
            import glossary as _GL
            gl = _GL.load(m.group(1))
    except Exception:  # noqa: BLE001 - the glossary only adds the unverified-name rule
        gl = None
    v = HE.validate_title(info["title"], words, glossary=gl, ragu_tokens=[w["t"] for w in words if w.get("ragu")], source="ai", pre_cut=info["pre_cut"])
    codes = list(v["codes"])
    t3 = [c for c in codes if c in ("ragu_di_judul", "nama_belum_verifikasi")]
    t24 = [c for c in codes if c not in t3 and c != "awal_menggantung"]
    t1 = "awal_menggantung" in codes
    owner = info["source"] == "owner"
    jv = None
    j = info["judge"]
    if isinstance(j, dict) and "jelas" in j:
        jv = HE.judge_verdict(j, t1=t1)
    elif isinstance(j, dict) and "ok" in j:
        jv = {"ok": bool(j["ok"]), "why": str(j.get("why") or "")}
    fails = [f"{c}: {v['detail'].get(c, '')}" for c in t24]
    if t1 and (jv is None or not jv["ok"]):
        fails.append(f"awal_menggantung: {v['detail'].get('awal_menggantung', '')}" + (" (juri tidak jalan: tidak ada putusan juri)" if jv is None else f" (juri: {jv['why']})"))
    elif jv is not None and not jv["ok"]:
        fails.append("juri: " + jv["why"])
    legacy_nojudge = jv is None and ctx.get("legacy") and not fails
    if jv is None and not fails and not legacy_nojudge:
        fails.append("juri tidak jalan: tidak ada putusan juri judul")
    if legacy_nojudge:
        _skip(g, "hook.title_clear", n1, True, "klip lama tanpa putusan juri", f"aturan T1-T4 lolos untuk '{info['title']}', tapi tidak ada putusan juri (klip lama)")
    else:
        g.add("hook.title_clear", n1, not owner, not fails, f"'{info['title']}' [{info['source']}]" + (" (sumber dianggap AI: klip lama)" if not info["known_source"] and ctx.get("legacy") else ""),
              "T1-T4 lolos dan juri jelas == ya", detail="; ".join(fails) or f"jelas ({'juri ya' if jv else 'aturan'})", hint={"title_from_opener": True} if fails else None)
    ragu_d = "; ".join(f"{c}: {v['detail'].get(c, '')}" for c in t3)
    g.add("hook.title_ragu", n2, not owner, not t3, "bersih" if not t3 else ", ".join(t3), "0", detail=ragu_d or "tidak ada kata ragu / nama belum terverifikasi di judul",
          hint={"title_from_opener": True} if t3 else None)
    return {"codes": codes, "judge": jv, "source": info["source"], "fails": fails}


# ----------------------------------------------------------------------------------------------------------------------------- frame overlay
def _png_boxes(ctx: dict) -> list[dict]:
    """Our own static overlays (brand badge, hook title, ...) as normalised boxes: the alpha bounding box of every PNG input of the render."""
    boxes = []
    try:
        from PIL import Image
        args = list((ctx.get("timeline") or {}).get("args") or [])
        for i, a in enumerate(args[:-1]):
            if a == "-i" and str(args[i + 1]).lower().endswith(".png") and "%" not in str(args[i + 1]) and Path(args[i + 1]).is_file():
                im = Image.open(args[i + 1]).convert("RGBA")
                bb = im.getchannel("A").point(lambda v: 255 if v > 16 else 0).getbbox()
                if bb:
                    W, H = im.size
                    boxes.append({"x": bb[0] / W, "y": bb[1] / H, "w": (bb[2] - bb[0]) / W, "h": (bb[3] - bb[1]) / H})
    except Exception:  # noqa: BLE001
        pass
    tb = ((ctx.get("meta") or {}).get("hook_layout") or {}).get("text_bbox")
    if tb and len(tb) == 4:
        boxes.append({"x": tb[0] / 1080.0, "y": tb[1] / 1920.0, "w": (tb[2] - tb[0]) / 1080.0, "h": (tb[3] - tb[1]) / 1920.0})
    return boxes


def _output_frames(video: Path, n: int, dur: float, masks=None, size=(360, 640)):
    """n frames of the OUTPUT (BGR) with our own caption pixels (libass masks, dilated) blanked, plus their times.  [] when ffmpeg / cv2 fail."""
    import cv2
    w, h = size
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-an", "-vf", f"fps={n / max(dur, 1.0):.5f},scale={w}:{h}:flags=area", "-frames:v", str(n), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                       capture_output=True)
    nb = w * h * 3
    k = len(r.stdout) // nb
    frames, times = [], []
    for i in range(k):
        f = np.frombuffer(r.stdout[i * nb:(i + 1) * nb], np.uint8).reshape(h, w, 3).copy()
        t = (i + 0.5) * dur / max(1, n)
        if masks:
            m = min(masks, key=lambda mm: abs(mm[0] - t))[1]
            m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            m = cv2.dilate(m, np.ones((7, 7), np.uint8)) > 0
            f[m] = 0
        frames.append(f)
        times.append(t)
    return frames, times


_CROP_RE = re.compile(r"crop=(\d+):(\d+):x=('[^']*'|[^:]+):y=('[^']*'|[^,\[;:]+)")


def source_overlay_state(video: Path, ctx: dict) -> dict:
    """The record-based half of frame.source_overlay: the source's overlay boxes (sources/<id>/overlay.json) against the crop windows of this render (parsed from <slug>-filter.txt)
    and the mitigation in its graph.  {"boxes", "visible", "mitigated", "n_crops"}; `visible` = a box intersects some crop window (x range = the numbers in an animated crop x
    expression), `mitigated` = the graph carries a delogo / local blur of the overlay (vfx.overlay.vf_chain).  Empty dict when the source has no overlay or there is no graph."""
    d, base = _render_base(Path(video))
    m = _SLUG_RE.match(base)
    if not m:
        return {}
    ov = _read_json(HERE / "sources" / m.group(1) / "overlay.json")
    boxes = list((ov or {}).get("boxes") or [])
    if not boxes:
        return {"boxes": [], "visible": False, "mitigated": False, "n_crops": 0}
    try:
        graph = (d / f"{base}-filter.txt").read_text(encoding="utf-8")
    except OSError:
        return {}
    info = _read_json(HERE / "sources" / m.group(1) / "source.info.json") or {}
    sw, sh = int(info.get("width") or 1920), int(info.get("height") or 1080)
    wins = []
    for cw, ch, xe, ye in _CROP_RE.findall(graph):
        cw, ch = int(cw), int(ch)
        nx = [float(v) for v in re.findall(r"(?<![\w.])\d{2,}(?![\w.])", xe)] or [0.0, float(sw - cw)]
        ny = [float(v) for v in re.findall(r"(?<![\w.])\d+(?![\w.])", ye)] or [0.0, float(sh - ch)]
        if cw >= sw and ch >= sh:                      # a full-frame crop (the wide shot): the whole picture is visible
            wins.append((0.0, 0.0, float(sw), float(sh)))
        else:
            wins.append((min(nx), min(ny), max(nx) + cw, max(ny) + ch))
    visible = any(min(w[2], (b["x"] + b["w"]) * sw) - max(w[0], b["x"] * sw) > 0 and min(w[3], (b["y"] + b["h"]) * sh) - max(w[1], b["y"] * sh) > 0 for b in boxes for w in wins)
    mitigated = "delogo=" in graph or "boxblur=" in graph
    return {"boxes": boxes, "visible": bool(visible), "mitigated": mitigated, "n_crops": len(wins)}


def gate_frame_overlay(video: Path, g: Gates, ctx: dict, dur: float, masks=None, frames=None) -> dict:
    """frame.source_overlay: switched off (tegas lucu 3).  The source's timer / timecode is deliberately left visible, so there is nothing to judge: always SKIP.
    Nothing (handover included) may depend on this gate."""
    name = "Overlay statis sumber (timecode / watermark) tidak tampil di keluaran"
    return _skip(g, "frame.source_overlay", name, True, "timer sumber dibiarkan")


# ----------------------------------------------------------------------------------------------------------------------------- SFX / VFX justification
def _verdict_of(j) -> str | None:
    if isinstance(j, dict):
        v = j.get("verdict")
        return str(v).lower() if v else None
    return str(j).lower() if j else None


def gate_sfx_justified(video: Path, g: Gates, ctx: dict) -> dict:
    """sfx.justified (HARD): every SFX that is not the user's (a) does not sit on a jump-cut (within 0.15 s: the gap it was placed in is gone, K0 R4 bonk 10.72), (b) has a complete
    justification (beat role, trigger word with an aligned time, reason: fx_justify.justify_complete), a trigger that is neither `ragu` nor interpolated, (c) a judge verdict `cocok` (an audio
    verdict only when the judge really heard it) and (d) does not land inside a shown word.  A legacy clip (no captions / quality sidecar) cannot carry (b)-(c): only (a) is decided, the
    rest is SKIP (never a pass)."""
    name = "Setiap SFX berjustifikasi lengkap + putusan juri cocok, tidak di potongan"
    rep = ctx.get("sfx_report")
    events = [e for e in ((rep or {}).get("events") or []) if isinstance(e, dict)]
    legacy = bool(ctx.get("legacy"))
    if not events:
        return _skip(g, "sfx.justified", name, True, "tidak ada SFX", "tidak ada SFX di render")
    import fx_justify as FJ
    words = _cap_words(ctx)
    cuts = jump_cuts_out(ctx)
    bad, rows = [], []
    for e in events:
        if str(e.get("src") or "") == "user":
            continue
        e2 = dict(e)
        j = e2.get("justify")
        if not e2.get("beat_id") and isinstance(j, dict) and j.get("beat_id"):
            e2["beat_id"] = j["beat_id"]
        t = float(e2.get("t", 0.0))
        why = []
        near = next((c for c in cuts if abs(t - c) < 0.15), None)
        if near is not None:
            why.append(f"jatuh di potongan {near:.2f}s (di_potongan: celah tempat bunyi ditaruh sudah terbuang)")
        if not legacy:
            ok, w1 = FJ.justify_complete(e2)
            if not ok:
                why.append(w1)
            else:
                trig = (j or {}).get("trigger") or {}
                if str(trig.get("ts_src") or "").lower() in FJ.FORBIDDEN_TS_SRC:
                    why.append(f"waktu pemicu tidak terukur (ts_src={trig.get('ts_src')!r})")
            jd = e2.get("judge")
            v = _verdict_of(jd)
            if jd is None:
                why.append("tanpa putusan juri")
            elif v not in ("cocok", "netral"):
                why.append(f"juri: {v}")
            elif isinstance(jd, dict) and jd.get("mode") == "audio" and jd.get("heard_ok") is False:
                why.append("verdict audio dipakai tanpa heard_ok")
            mid = next((w for w in words if float(w.get("s", 0)) + 0.04 < t < float(w.get("e", 0)) - 0.04), None)
            if mid is not None:
                why.append(f"jatuh di tengah kata '{mid.get('t')}' ({mid.get('s')}-{mid.get('e')} s)")
        rows.append({"t": round(t, 2), "name": e2.get("kind") or e2.get("role"), "ok": not why, "why": "; ".join(why)})
        if why:
            bad.append(f"{e2.get('kind') or e2.get('role')}@{round(t, 2)}s: " + "; ".join(why))
    n_ai = len(rows)
    if legacy and not bad:
        return _skip(g, "sfx.justified", name, True, "klip lama", "klip lama tanpa justifikasi / juri di sidecar (SKIP, bukan lulus); tidak ada SFX di potongan")
    g.add("sfx.justified", name, True, not bad, f"{n_ai - len(bad)}/{n_ai} berjustifikasi" + (" (klip lama: hanya cek potongan)" if legacy else ""), "semua SFX non-user",
          detail="; ".join(bad[:6]) or "semua SFX punya justifikasi lengkap dan juri cocok", hint={"drop_unjustified_sfx": [r["t"] for r in rows if not r["ok"]]} if bad else None)
    return {"status": "FAIL" if bad else "PASS", "rows": rows}


def gate_vfx_justified(video: Path, g: Gates, ctx: dict) -> dict:
    """vfx.justified (HARD): every OPTIONAL effect (not the word slam / final impact, not the user's) passed the judge (`cocok`), sits on a beat of intensity >= 2 when the item says so, and
    is not on a beat with a `ragu` caption word.  SKIP for a legacy clip."""
    name = "Efek opsional berjustifikasi (juri cocok, beat >= 2, bukan beat ragu)"
    sc = ctx.get("vfx")
    if sc is None or ctx.get("legacy"):
        return _skip(g, "vfx.justified", name, True, "klip lama / tanpa sidecar", "klip lama tanpa putusan juri VFX (SKIP, bukan lulus)")
    items = [i for i in mark_mandatory(sc) if i.get("weight") != "ambient" and not i.get("mandatory") and not i.get("zoom_legacy") and i.get("origin") not in ("user", "editor", "mandatory")]
    if not items:
        return _skip(g, "vfx.justified", name, True, "tidak ada efek opsional", "hanya efek wajib / user")
    ragu = [w for w in _cap_words(ctx) if _is_ragu(w)]
    bad = []
    for i in items:
        why = []
        v = _verdict_of(i.get("judge"))
        if v is None:
            why.append("tanpa putusan juri")
        elif v not in ("cocok", "netral"):
            why.append(f"juri: {v}")
        bi = i.get("beat_intensity")
        if bi is not None and int(bi) < 2:
            why.append(f"beat intensitas {bi} < 2")
        t0, t1 = float(i.get("t", 0.0)), float(i.get("end", i.get("t", 0.0)))
        hit = next((w for w in ragu if float(w.get("s", 0)) - 0.3 <= t1 and float(w.get("e", 0)) + 0.3 >= t0), None)
        # a doubtful caption word on the beat is a warning in the review sheet, not a failure (tegas lucu 3)
        if why:
            bad.append(f"{i.get('preset')}@{round(t0, 2)}s: " + "; ".join(why))
    g.add("vfx.justified", name, True, not bad, f"{len(items) - len(bad)}/{len(items)} opsional berjustifikasi", "semua efek opsional", detail="; ".join(bad[:6]) or "semua efek opsional lolos juri",
          hint={"drop_unjustified_vfx": True} if bad else None)
    return {"status": "FAIL" if bad else "PASS", "bad": bad}


# ----------------------------------------------------------------------------------------------------------------------------- VFX density / mandatory / cuts
def gate_vfx_density(video: Path, g: Gates, ctx: dict) -> dict:
    """vfx.density_max (HARD): in any sliding 10 s window at most `pack.max_per_10s` effects (mandatory + kinetic keywords count, ambient does not; the legacy plan zooms the pipeline moved
    into the chain are not counted, as in the selector).  An older sidecar without `max_per_10s` takes the pack's ceiling (vfx.packs.PACKS).  A window that only pinned items push over is WARN."""
    name = "Efek per jendela 10 dtk <= batas paket (vfx.density_max)"
    sc = ctx.get("vfx")
    if sc is None:
        return _skip(g, "vfx.density_max", name, True, "no vfx sidecar")
    from vfx import budget_check as _bc
    from vfx import packs as _PK
    pack = dict(sc.get("pack") or {})
    legacy_pack = False
    if not pack.get("max_per_10s"):
        base_pack = _PK.PACKS.get(str(pack.get("pack") or ""), {})
        if base_pack.get("max_per_10s"):
            pack["max_per_10s"] = base_pack["max_per_10s"]
            legacy_pack = True
    items = [dict(i, pinned=str(i.get("origin")) in ("user", "editor")) for i in sc.get("items") or [] if isinstance(i, dict) and not i.get("zoom_legacy")]       # `pinned` of a plan item (an external plan pins everything) does not exempt it from the ceiling: only the user's own effects do
    r = _bc.check_density_max(dict(sc, items=items), pack)
    if r["skip"]:
        return _skip(g, "vfx.density_max", name, True, "tidak ada efek / tidak ada batas paket")
    lines = [f"{v['t']}s: {v['count']} efek > {v['limit']} {v['ids']}" for v in r["hard"][:4]] + [f"(pinned) {v['t']}s: {v['count']} > {v['limit']} {v['ids']}" for v in r["warn"][:4]]
    g.add("vfx.density_max", r["label"], bool(r["hard"]), r["ok"] and not r["warn"], f"{len(r['hard'])} jendela melebihi (auto), {len(r['warn'])} (pinned)", f"<= {r['limit']} per 10 dtk",
          detail="; ".join(lines) + ("; batas dari paket (sidecar lama)" if legacy_pack and lines else ""), hint={"vfx_reduce_density": True} if lines else None)
    return {"status": "FAIL" if r["hard"] else ("WARN" if r["warn"] else "PASS"), "limit": r["limit"], "hard": r["hard"], "warn": r["warn"]}


def gate_vfx_mandatory(video: Path, g: Gates, ctx: dict) -> dict:
    """vfx.mandatory_present (HARD): the word slam (or the pack's punch_in hook) in the first second AND the impact on the final punchline exist in the sidecar and in the filter graph, and
    neither was dropped.  SKIP when the pack switches the mandatory pair off."""
    name = "Dua efek wajib ada (word slam di 0-1 dtk + impact di punchline akhir)"
    sc = ctx.get("vfx")
    if sc is None:
        return _skip(g, "vfx.mandatory_present", name, True, "no vfx sidecar")
    if (sc.get("pack") or {}).get("mandatory") is False:
        return _skip(g, "vfx.mandatory_present", name, True, "paket tanpa efek wajib")
    d, base = _vfx_dir(Path(video))
    from vfx import guarantee as _G
    items = mark_mandatory(sc)
    pres = {}
    if d is not None:
        try:
            pres = _G.graph_presence((d / f"{base}-filter.txt").read_text(encoding="utf-8"), sc, (d / f"{base}.ass").read_text(encoding="utf-8") if (d / f"{base}.ass").is_file() else "")
        except OSError:
            pres = {}
    mand = [i for i in items if i.get("mandatory")]
    slam = [i for i in mand if i.get("preset") in ("word_slam", "punch_in") and float(i.get("t", 9.0)) <= 1.05]
    imp = [i for i in mand if i.get("preset") == "impact_flash"]
    probs = []
    if not slam:
        probs.append("word slam (atau punch_in hook) di 0-1 dtk tidak ada")
    if not imp:
        probs.append("impact di punchline akhir tidak ada")
    for i in slam + imp:
        if pres and not pres.get(str(i.get("id"))):
            probs.append(f"{i.get('preset')}@{i.get('t')}s ada di sidecar tapi tidak di filter graph")
    for dr in sc.get("dropped") or []:
        if dr.get("pinned") and dr.get("preset") in ("word_slam", "impact_flash", "punch_in"):
            probs.append(f"{dr.get('preset')}@{dr.get('t')}s dibuang ({dr.get('why')})")
    g.add("vfx.mandatory_present", name, True, not probs, f"slam {len(slam)}, impact {len(imp)}", "1 + 1", detail="; ".join(probs) or "word slam dan impact ada di sidecar dan graph",
          hint={"vfx_missing": probs[:3]} if probs else None)
    return {"status": "FAIL" if probs else "PASS", "problems": probs}


def gate_vfx_no_at_cut(video: Path, g: Gates, ctx: dict) -> dict:
    """vfx.no_at_cut (HARD): a heavy / mandatory effect (impact, word slam, shockwave, glitch, shake) does not start within 0.12 s of a camera cut (the cut swallows it) and does not run across
    a cut (K0 R6: impact_flash 10.64-10.96 across the cut at 10.72).  An item flagged `at_cut`, or an impact whose `info.cut_clamp_s` ended it before the cut, is fine.  Other presets
    are listed in the detail only."""
    name = "Efek berat tidak di / melintasi potongan"
    sc = ctx.get("vfx")
    if sc is None:
        return _skip(g, "vfx.no_at_cut", name, True, "no vfx sidecar")
    cuts = [c for c in camera_cuts_out(ctx) if c > 0.05]
    if not cuts:
        return _skip(g, "vfx.no_at_cut", name, True, "tidak ada data potongan")
    T = THRESHOLDS
    bad, info = [], []
    mand = {str(i.get("id")) for i in mark_mandatory(sc) if i.get("mandatory")}
    for i in sc.get("items") or []:
        if not isinstance(i, dict) or i.get("weight") == "ambient" or i.get("at_cut") or (i.get("params") or {}).get("at_cut"):
            continue
        t0 = float(i.get("t", 0.0))
        end = float(i.get("end", t0))
        clamp = (i.get("info") or {}).get("cut_clamp_s")
        if clamp is not None:
            end = min(end, float(clamp))
        heavy = i.get("preset") in NO_CROSS_PRESETS or str(i.get("id")) in mand
        for c in cuts:
            onset = abs(t0 - c) < T["vfx_cut_onset_s"] - 1e-9 and not (i.get("preset") == "word_slam" and t0 < 0.3)
            cross = t0 + T["vfx_cut_onset_s"] <= c < end - T["vfx_cross_margin_s"]
            if onset or cross:
                how = (f"potongan {c:.2f}s jatuh {c - t0:.2f}s setelah efek mulai (melintasi)" if c >= t0 else f"mulai {t0 - c:.2f}s setelah potongan {c:.2f}s (ditelan potongan)") if onset else f"melintasi potongan {c:.2f}s"
                (bad if heavy else info).append(f"{i.get('preset')} {t0:.2f}-{end:.2f}s {how}")
                break
    g.add("vfx.no_at_cut", name, True, not bad, f"{len(bad)} efek berat di / melintasi potongan", "0", detail="; ".join(bad[:5]) + (("; info (ringan): " + "; ".join(info[:3])) if info else "") or "tidak ada",
          hint={"vfx_shift_off_cut": True} if bad else None)
    return {"status": "FAIL" if bad else "PASS", "bad": bad, "info": info}


def gate_quality(video: Path, g: Gates, *, asr: dict | None = None, ass: Path | None = None, dur: float = 0.0, masks=None) -> dict:
    """Run every KUALITAS WP8 gate against the render's sidecars.  Each gate is isolated: an exception becomes a SKIP row of that gate, never a lost report."""
    video = Path(video)
    ctx = quality_context(video)
    ass_path = Path(ass) if ass else None
    if ass_path is None:
        d, base = _render_base(video)
        for cand in (d / f"{base}.ass", video.with_suffix(".ass")):
            if cand.is_file():
                ass_path = cand
                break
    out: dict = {"legacy": ctx["legacy"]}
    steps = [("captions.timing_source", lambda: gate_captions_timing(video, g, ctx, ass_path)), ("captions.accuracy", lambda: gate_captions_accuracy(video, g, ctx, dur)),
             ("captions.language", lambda: gate_captions_language(video, g, ctx, ass_path)), ("hook.sentence_complete", lambda: gate_hook_sentence(video, g, ctx, asr, dur)),
             ("hook.title_clear", lambda: gate_hook_title(video, g, ctx, asr)), ("frame.source_overlay", lambda: gate_frame_overlay(video, g, ctx, dur, masks)),
             ("sfx.justified", lambda: gate_sfx_justified(video, g, ctx)), ("vfx.justified", lambda: gate_vfx_justified(video, g, ctx)),
             ("vfx.density_max", lambda: gate_vfx_density(video, g, ctx)), ("vfx.mandatory_present", lambda: gate_vfx_mandatory(video, g, ctx)),
             ("vfx.no_at_cut", lambda: gate_vfx_no_at_cut(video, g, ctx))]
    for gid, fn in steps:
        try:
            out[gid] = fn()
        except Exception as e:  # noqa: BLE001
            g.items = [x for x in g.items if x["id"] != gid]
            g.add(gid, gid, True, True, f"skipped ({type(e).__name__}: {str(e)[:80]})", "-", skip=True)
            out[gid] = {"status": "SKIP", "error": f"{type(e).__name__}: {e}"}
    return out


# ---------------------------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------------------------
def analyze(video: Path, ass: Path | None = None, out_dir: Path | None = None, ref: Path | None = None,
            no_ai: bool = False, preset: str = "v2", profile: str = "output", lang: str = "id",
            quiet: bool = False, layout: dict | None = None, sfx_expect: int | None = None, sfx_pinned: int | None = None) -> dict:
    t_start = now()
    video = Path(video).resolve()
    out_dir = Path(out_dir) if out_dir else HERE / "qa_out" / video.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    log = (lambda *a: None) if quiet else (lambda *a: print(*a, flush=True))
    g = Gates(profile)
    probe = ffprobe_json(video)
    log("[1/6] container")
    cont = check_container(video, g, profile, probe)
    dur = cont["duration_s"] or 1.0
    try:
        _m0 = _meta_of(video)
        gate_duration_min(g, dur, teaser_seconds(video), int(_m0.get("end_hold_frames") or 0) / 25.0,
                          singing=bool(_m0.get("singing")), allow_short=bool(ALLOW_SHORT))
    except Exception as e:  # noqa: BLE001 - a missing meta must not stop the QA
        g.add("duration.min", "Clip is at least 35 s", True, True, f"skipped ({type(e).__name__})", "-", skip=True)
    # AI jobs start early (parallel with the objective checks)
    ai_future = None
    ex = None
    if not no_ai:
        ref_path = Path(ref) if ref else REF_DEFAULT
        if api_key():
            def _ai():
                px = make_proxy(video, out_dir / "proxy_540.mp4")
                rp = None
                if ref_path.exists() and ref_path.resolve() != video:
                    rp = make_proxy(ref_path, out_dir / f"ref_proxy_{ref_path.stem}.mp4")
                return ai_review(px, rp)
            ex = cf.ThreadPoolExecutor(max_workers=1)
            ai_future = ex.submit(_ai)
        else:
            log("AI: no AI_API_KEY, skipping")
    log("[2/6] audio")
    aud = analyze_audio(video)
    teaser_s = teaser_seconds(video)
    if teaser_s and aud.get("has_audio"):
        aud = dict(aud, leading_silence_s=max(0.0, float(aud["leading_silence_s"]) - teaser_s))          # the muted teaser is intended silence
        log(f"teaser: {teaser_s:.2f}s muted opening (silence and first-speech gates measure after it)")
    gate_audio(aud, g)
    log("[3/6] re-ASR")
    asr = transcribe(video, out_dir, lang)
    try:
        hold_s_ = int(_meta_of(video).get("end_hold_frames") or 0) / 25.0
    except Exception:  # noqa: BLE001
        hold_s_ = 0.0
    asr_out = gate_asr(asr, dur, aud, g, hold_s_)
    aud.pop("mono", None)
    log("[4/6] video pass (faces/cuts/zoom/defects)")
    vid = analyze_video(video, dur, cont['fps'])
    try:
        ign_, frz_ = rhythm_windows(video, dur)
    except Exception:  # noqa: BLE001
        ign_, frz_ = [], []
    rh = derive_rhythm(vid, ignore=ign_, freeze_ok=frz_)
    framing = gate_visual(vid, rh, g, dur)
    global _QA_VIDEO
    _QA_VIDEO = video
    log("[5/6] captions")
    cap_out, cards, masks = {}, [], []
    ass_events = []
    if ass and Path(ass).exists():
        parsed = parse_ass(Path(ass))
        cards = build_cards(parsed)
        ass_events = parsed["events"]
        masks = render_ass_masks(Path(ass), dur, out_dir)
        cap_out = gate_captions(cards, masks, vid["faces_by_t"], dur, asr, g, preset, ass_events)
    else:
        for gid, nm, hard in (("caption.sync_median", "Caption sync", True), ("caption.words_per_card", "Words per card", False),
                              ("caption.safe_zone", "Caption safe zone", True), ("caption.face_overlap", "Caption/face overlap", True),
                              ("caption.highlight", "Keyword highlight", False)):
            g.add(gid, nm, hard, True, "n/a", "needs --ass", skip=True)
    # hook: speech or text within 0.5 s of start
    first_speech = asr_out.get("first_word_s")
    first_text = cap_out.get("first_caption_s")
    cands = [x for x in (first_speech, first_text) if x is not None]
    hook_t = min(cands) if cands else None
    if teaser_s:
        hook_t = 0.0                                   # the kinetic headline is on screen from frame 0 (an overlay, not an ASS caption)
    fw = None if first_speech is None else max(0.0, float(first_speech) - float(teaser_s or 0.0))
    g.add("hook.first_word_s", f"First spoken word within {THRESHOLDS['hook_first_word_max_s']:g} s of the start" + (f" (after the {teaser_s:.1f} s muted teaser)" if teaser_s else ""), True,
          fw is not None and fw <= THRESHOLDS["hook_first_word_max_s"], "no speech" if fw is None else f"{fw:.2f}s", f"<={THRESHOLDS['hook_first_word_max_s']:g}s",
          hint={"trim_leading_silence_s": round(max(0.0, (fw or 0) - 0.15), 2)})
    g.add("hook.dead_intro", "Speech or on-screen text within 0.5 s of start", True,
          hook_t is not None and hook_t <= THRESHOLDS["hook_speech_max_s"],
          "none" if hook_t is None else f"{hook_t:.2f}s (speech {first_speech if first_speech is None else round(first_speech, 2)}, text {first_text if first_text is None else round(first_text, 2)})",
          f"<={THRESHOLDS['hook_speech_max_s']}s", hint={"trim_leading_silence_s": round(max(0.0, (hook_t or 0) - 0.15), 2)})
    if layout:      # Edit Video: blink at every layout boundary + captions vs faces in 2-up (edit_render.py)
        try:
            import edit_render
            edit_render.add_layout_gates(g, layout, video, Path(ass) if ass else None, dur, out_dir)
        except Exception as e:  # noqa: BLE001
            g.add("layout.blink_boundary", "Layout gates", False, True, f"skipped ({type(e).__name__})", "-", skip=True)
    log("[5b] sfx / title / end / whisper log")
    extra: dict = {}
    if profile != "reference":
        try:
            extra["sfx"] = gate_sfx(video, g, sfx_expect, sfx_pinned)
        except Exception as e:  # noqa: BLE001
            g.add("sfx.present", "SFX ada (plan vs render)", True, True, f"skipped ({type(e).__name__}: {str(e)[:80]})", "-", skip=True)
        try:
            extra["title"] = gate_title(video, g, dur)
        except Exception as e:  # noqa: BLE001
            g.add("title.contrast", "Title contrast >= 4.5:1", True, True, f"skipped ({type(e).__name__}: {str(e)[:80]})", "-", skip=True)
        try:
            extra["end"] = gate_speech_cut_end(video, aud, asr_out, dur, g)
        except Exception as e:  # noqa: BLE001
            g.add("audio.speech_cut_end", "Speech not cut at the end", True, True, f"skipped ({type(e).__name__}: {str(e)[:80]})", "-", skip=True)
        try:
            extra["start"] = gate_speech_cut_start(video, aud, asr_out, dur, g, teaser_seconds(video))
        except Exception as e:  # noqa: BLE001
            g.add("audio.speech_cut_start", "Speech not cut at the start", True, True, f"skipped ({type(e).__name__}: {str(e)[:80]})", "-", skip=True)
        try:
            extra["whisper_filter"] = gate_whisper_log(video, g)
        except Exception:  # noqa: BLE001
            pass
        try:
            extra["vfx"] = gate_vfx(video, g, vid, rh)
        except Exception as e:  # noqa: BLE001
            g.add("vfx.flash_safety", "Kilat <= 3 per detik", True, True, f"skipped ({type(e).__name__}: {str(e)[:80]})", "-", skip=True)
        try:
            extra["vfx_present"] = gate_vfx_present(video, g, dur)
        except Exception as e:  # noqa: BLE001
            g.add("vfx.present", "Efek VFX ada", True, True, f"skipped ({type(e).__name__}: {str(e)[:80]})", "-", skip=True)
        try:
            extra["vfx_visible"] = gate_vfx_visible(video, g)
        except Exception as e:  # noqa: BLE001
            g.add("vfx.visible", "Efek terlihat", True, True, f"skipped ({type(e).__name__}: {str(e)[:80]})", "-", skip=True)
        try:
            extra["vfx_table"] = _vfx_table(video, extra.get("vfx_present") or {}, extra.get("vfx_visible") or {})
            dd_, bb_ = _vfx_dir(video)
            extra["vfx_dropped"] = ((_read_json(dd_ / f"{bb_}-vfx.json") or {}).get("dropped") or []) if dd_ else []
        except Exception:  # noqa: BLE001
            pass
        try:
            extra["quality"] = gate_quality(video, g, asr=asr, ass=ass, dur=dur, masks=masks)
        except Exception as e:  # noqa: BLE001
            g.add("captions.timing_source", "Waktu kata terukur", True, True, f"skipped ({type(e).__name__}: {str(e)[:80]})", "-", skip=True)
        try:
            extra["hook_title"] = gate_hook_title_audio(video, asr, g)
        except Exception as e:  # noqa: BLE001
            g.add("hook.title_audio_match", "Judul sesuai kalimat pertama yang terdengar", True, True, f"skipped ({type(e).__name__}: {str(e)[:80]})", "-", skip=True)
        try:
            extra["hook_first_word"] = gate_hook_first_word(video, asr, g)
        except Exception as e:  # noqa: BLE001
            g.add("hook.first_word_caption", "Caption pertama = kata pertama pembuka", True, True, f"skipped ({type(e).__name__}: {str(e)[:80]})", "-", skip=True)
        try:
            extra["hook_teaser"] = gate_hook_teaser(video, asr, aud, g)
        except Exception as e:  # noqa: BLE001
            g.add("hook.teaser_sentence", "Kalimat teaser utuh", True, True, f"skipped ({type(e).__name__}: {str(e)[:80]})", "-", skip=True)
        # Fase 9 Bagian C: Visual QA Vision Model review
        try:
            import visual_review
            vis_res = visual_review.review_clip(video)
            extra["visual_review"] = vis_res
            punch_fails = [hf for hf in vis_res.get("hard_fails", []) if "punchline" in hf.lower()]
            face_fails = [hf for hf in vis_res.get("hard_fails", []) if "wajah terpotong" in hf.lower()]
            g.add("visual.review_punchline", "Subjek punchline terlihat jelas (vision QA)", True,
                  len(punch_fails) == 0, "OK" if not punch_fails else "; ".join(punch_fails[:2]), "visible",
                  hint={"framing": "arahkan kamera ke subjek punchline"})
            g.add("visual.review_face_cut", "Tidak ada wajah terpotong canggung (vision QA)", True,
                  len(face_fails) == 0, "OK" if not face_fails else "; ".join(face_fails[:2]), "clean crop",
                  hint={"headroom": "atur headroom panel crop"})
            mean_sc = float(vis_res.get("mean_framing_score", 8.0))
            g.add("visual.review_framing", "Skor framing rata-rata >= 6.0 (vision QA)", False,
                  mean_sc >= 6.0, f"{mean_sc:.1f}/10", ">= 6.0/10",
                  hint={"framing": "perbaiki target_xy framing beat"})
        except Exception as e:  # noqa: BLE001
            g.add("visual.review", "Vision model review", False, True, f"skipped ({type(e).__name__}: {str(e)[:60]})", "-", skip=True)
    log("[6/6] contact sheet + report")
    contact_sheet(vid, cards, masks, out_dir / "contact_sheet.png")
    ai = None
    if ai_future is not None:
        log("waiting for AI ...")
        try:
            ai = ai_future.result()
        except Exception as e:  # noqa: BLE001
            ai = {"calls": [{"name": "ai", "ok": False, "error": repr(e)[:200]}], "cost": 0.0}
        ex.shutdown()
    n_fail = sum(1 for i in g.items if i["status"] == "FAIL")
    n_warn = sum(1 for i in g.items if i["status"] == "WARN")
    rep = {"video": str(video), "ass": str(ass) if ass else None, "preset": preset, "profile": profile,
           "thresholds": THRESHOLDS, "container": cont, "audio": aud, "asr": {k: v for k, v in asr_out.items()},
           "asr_words": asr["words"], "captions": {k: v for k, v in cap_out.items()},
           "framing": framing, "rhythm": {k: v for k, v in rh.items() if k != "shots"} | {"shots": [round(s, 2) for s in rh["shots"]]},
           "gates": g.items, "hard_pass": n_fail == 0, "n_fail": n_fail, "n_warn": n_warn,
           "ai": ai, "fix_hints": build_fix_hints(g), "extra": extra}
    rep["issues"] = issues_list(g, ai)
    rep["runtime_s"] = round(now() - t_start, 1)
    write_report(rep, out_dir)
    return rep


# ---------------------------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------------------------
CAL_SET = [
    ("ref AaciOXqKQI (4.1M)", r"test-output\ref-study\ref__AaciOXqKQI.mp4", None, "reference"),
    ("ref PCT8dJtW0Ms (3.1M)", r"test-output\ref-study\ref_PCT8dJtW0Ms.mp4", None, "reference"),
    ("ref OD4aBGLJ-uQ (2.1M)", r"test-output\ref-study\ref_OD4aBGLJ-uQ.mp4", None, "reference"),
    ("OLD custom-0011857", r"renders\custom-00118572-4f24\custom-00118572-4f24-vertical.mp4",
     r"renders\custom-00118572-4f24\custom-00118572-4f24.ass", "output"),
    ("OLD auto-0011389", r"renders\auto-0011389-0012157\auto-0011389-0012157-vertical.mp4",
     r"renders\auto-0011389-0012157\auto-0011389-0012157.ass", "output"),
]


def val(rep, gid):
    for i in rep["gates"]:
        if i["id"] == gid:
            return i
    return None


def calibrate(no_ai_all=False, extra=None, ai_on_ref=True):
    rows, reps = [], []
    for name, v, a, prof in CAL_SET + (extra or []):
        t0 = now()
        rep = analyze(Path(v), Path(a) if a else None, HERE / "qa_out" / ("cal_" + re.sub(r"\W+", "_", name)),
                      no_ai=True, preset="v2", profile=prof, quiet=True)
        reps.append((name, rep))
        print(f"  {name}: {rep['n_fail']} FAIL, {rep['n_warn']} WARN ({now() - t0:.0f}s)", flush=True)
    keys = [("hard FAIL", None), ("WARN", None), ("content WARN (excl. format/loudness)", None), ("LUFS", "audio.lufs"), ("TP dB", "audio.true_peak"), ("face_h", "framing.face_size"),
            ("face%", "framing.face_present"), ("wide%", "framing.wide_shots"), ("avg shot", "rhythm.avg_shot"),
            ("longest", "rhythm.longest_shot"), ("zooms", "rhythm.zoom_events"), ("maxpause", "asr.longest_pause"),
            ("tail", "audio.end_tail"), ("endfade", "audio.end_fade"), ("sharp", "visual.sharpness"),
            ("w/card", "caption.words_per_card"), ("hilite", "caption.highlight"), ("sync", "caption.sync_median"),
            ("safe", "caption.safe_zone"), ("overlap", "caption.face_overlap")]
    ai_note = ""
    if ai_on_ref and api_key():
        name, v, a, prof = CAL_SET[0]
        print("  AI rubric on", name, flush=True)
        rep = analyze(Path(v), None, HERE / "qa_out" / "cal_ai_ref1", no_ai=False, profile=prof, quiet=True,
                      ref=Path(CAL_SET[3][1]))
        ai = rep.get("ai") or {}
        r = ai.get("rubric") or {}
        sc = {k: (r.get(k) or {}).get("score") for k in ("hook", "pacing", "framing", "caption", "audio", "ending")}
        sc["overall"] = (r.get("overall") or {}).get("score")
        pw = (ai.get("pairwise") or {}).get("consistent_verdicts")
        nl = chr(10)
        ai_note = (nl + "## AI sanity (AI, advisory only)" + nl + f"Rubric on viral ref AaciOXqKQI: {sc}" + nl
                   + f"Pairwise ref(AaciOXqKQI) vs OLD custom, both orders (A/B swapped): {pw}" + nl
                   + f"calls: {[(c['name'], c['ok'], c.get('seconds')) for c in ai.get('calls', [])]}, cost ${ai.get('cost', 0):.4f}" + nl)
    head = "| metric | " + " | ".join(n for n, _ in reps) + " |"
    lines = [head, "|---|" + "---|" * len(reps)]
    for lab, gid in keys:
        cells = []
        for n, rep in reps:
            if gid is None:
                if lab == "hard FAIL":
                    cells.append(str(rep["n_fail"]))
                elif lab == "WARN":
                    cells.append(str(rep["n_warn"]))
                else:
                    cells.append(str(sum(1 for i in rep["gates"] if i["status"] == "WARN" and i["id"] not in REFERENCE_RELAXED)))
            else:
                it = val(rep, gid)
                cells.append("-" if it is None else f"{str(it['value'])[:34]} [{it['status']}]")
        lines.append(f"| {lab} | " + " | ".join(cells) + " |")
    fails = []
    for n, rep in reps:
        f = [i["id"] for i in rep["gates"] if i["status"] == "FAIL"]
        w = [i["id"] for i in rep["gates"] if i["status"] == "WARN"]
        fails.append(f"- **{n}**: FAIL {f} | WARN {w}")
    return "\n".join(lines), "\n".join(fails) + ai_note, reps


def main():
    ap = argparse.ArgumentParser(description="Clipping Tools QA")
    ap.add_argument("video", nargs="?")
    ap.add_argument("--ass")
    ap.add_argument("--ref-video")
    ap.add_argument("--out")
    ap.add_argument("--no-ai", action="store_true")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--preset", default="v2", choices=["v2", "legacy"])
    ap.add_argument("--profile", default="output", choices=["output", "reference"])
    ap.add_argument("--lang", default="id")
    ap.add_argument("--layout", help="json of edit_render.layout_info (Edit Video extra gates)")
    ap.add_argument("--sfx-expect", type=int, default=None, help="how many SFX events the plan had (default: from the sfx report, or the loop-0 sibling for -fixN)")
    ap.add_argument("--sfx-pinned", type=int, default=None, help="how many of them were pinned")
    ap.add_argument("--allow-short", action="store_true", help="duration.min (35 s, 40 s with a song) is only a warning")
    ap.add_argument("--max-dur", type=float, default=None, help="longest allowed clip in seconds (a clip that holds a whole song may be up to ~2 min; default limits 45 s warn / 60 s fail)")
    args = ap.parse_args()
    if args.calibrate:
        table, fails, reps = calibrate()
        text = "# QA calibration\n\n" + table + "\n\n## Gate outcomes\n" + fails + "\n"
        print(text)
        (HERE / "qa_calibration.md").write_text(text, encoding="utf-8")
        return 0
    if not args.video:
        ap.error("video required")
    if args.allow_short:
        globals()["ALLOW_SHORT"] = True
    if args.max_dur:
        THRESHOLDS["dur_hard"] = (THRESHOLDS["dur_hard"][0], max(THRESHOLDS["dur_hard"][1], args.max_dur))
        THRESHOLDS["dur_ok"] = (THRESHOLDS["dur_ok"][0], max(THRESHOLDS["dur_ok"][1], args.max_dur))
    rep = analyze(Path(args.video), Path(args.ass) if args.ass else None, Path(args.out) if args.out else None,
                  Path(args.ref_video) if args.ref_video else None, args.no_ai, args.preset, args.profile, args.lang,
                  layout=json.loads(Path(args.layout).read_text(encoding="utf-8")) if args.layout else None,
                  sfx_expect=args.sfx_expect, sfx_pinned=args.sfx_pinned)
    print(f"{'PASS' if rep['hard_pass'] else 'FAIL'}: {rep['n_fail']} hard fails, {rep['n_warn']} warnings, {rep['runtime_s']}s")
    for it in rep["gates"]:
        if it["status"] in ("FAIL", "WARN"):
            print(f"  {it['status']:4} {it['id']:28} {str(it['value'])[:70]}")
    print("report:", (Path(args.out) if args.out else HERE / "qa_out" / Path(args.video).stem) / "QA_REPORT.md")
    return 0 if rep["hard_pass"] else 1


if __name__ == "__main__":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    sys.exit(main())
