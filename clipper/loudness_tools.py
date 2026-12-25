"""Small BS.1770 helpers (K-weighted mean-square windows) for the SFX level policy and the 'SFX audible' QA gate.

All functions work on mono or stereo float arrays at 48 kHz.  Loudness here is the ungated K-weighted level of a short window (LU relative to
full scale = LUFS-like): good enough to compare "dialogue around an event" with "the SFX itself" and "final vs. without SFX".
"""
from __future__ import annotations

import numpy as np

SR = 48000
# ITU-R BS.1770 K-weighting at 48 kHz: high-shelf then RLB high-pass
_SHELF_B = [1.53512485958697, -2.69169618940638, 1.19839281085285]
_SHELF_A = [1.0, -1.69065929318241, 0.73248077421585]
_HP_B = [1.0, -2.0, 1.0]
_HP_A = [1.0, -1.99004745483398, 0.99007225036621]
FLOOR_LU = -80.0


def _mono(x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim > 1:
        # BS.1770 sums channel powers; for the (near-)dual-mono material used here the mean channel power is the right scale
        return x
    return x


def kweight(x, sr: int = SR) -> np.ndarray:
    """K-weighted copy of x (same shape).  Only 48 kHz coefficients are exact; other rates are resampled by the caller."""
    from scipy.signal import lfilter
    x = np.asarray(x, dtype=np.float64)
    axis = 0
    y = lfilter(_SHELF_B, _SHELF_A, x, axis=axis)
    return lfilter(_HP_B, _HP_A, y, axis=axis)


def power_cumsum(kw: np.ndarray) -> np.ndarray:
    """cumulative sum of the per-sample K-weighted power (channels averaged) -> O(1) window loudness."""
    p = kw ** 2 if kw.ndim == 1 else (kw ** 2).mean(axis=1)
    return np.concatenate([[0.0], np.cumsum(p)])


def window_lufs(cum: np.ndarray, t0: float, t1: float, sr: int = SR) -> float:
    n = len(cum) - 1
    a = int(max(0, min(n, round(t0 * sr))))
    b = int(max(0, min(n, round(t1 * sr))))
    if b - a < 8:
        return FLOOR_LU
    ms = (cum[b] - cum[a]) / (b - a)
    return float(-0.691 + 10.0 * np.log10(ms + 1e-12)) if ms > 1e-12 else FLOOR_LU


def lufs_of(x, sr: int = SR) -> float:
    """loudness of a whole (short) array."""
    kw = kweight(x, sr)
    cum = power_cumsum(kw)
    return window_lufs(cum, 0.0, len(cum) / sr, sr)


def event_lufs(x, max_window_s: float = 0.4, hop_s: float = 0.05, sr: int = SR) -> float:
    """Loudest 'momentary' level of a short sound: max over windows of min(len, max_window_s) (no zero padding, so a 0.1 s click is
    judged on its own 0.1 s, not diluted over 400 ms).  Used as the SFX loudness for the level policy."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    n = len(x)
    if n < 16:
        return FLOOR_LU
    cum = power_cumsum(kweight(x, sr))
    w = int(min(n, max_window_s * sr))
    hop = max(1, int(hop_s * sr))
    best = FLOOR_LU
    for a in range(0, max(1, n - w + 1), hop):
        best = max(best, window_lufs(cum, a / sr, (a + w) / sr, sr))
    return best


def momentary_track(x, hop_s: float = 0.1, win_s: float = 0.4, sr: int = SR) -> tuple[np.ndarray, np.ndarray]:
    """(centres in s, loudness LUFS) of a sliding window; used for the speech reference."""
    cum = power_cumsum(kweight(x, sr))
    n = (len(cum) - 1) / sr
    centres = np.arange(win_s / 2, max(win_s / 2 + 1e-6, n - win_s / 2), hop_s)
    vals = np.array([window_lufs(cum, c - win_s / 2, c + win_s / 2, sr) for c in centres]) if len(centres) else np.array([FLOOR_LU])
    return centres, vals


def speech_reference_lufs(x, sr: int = SR) -> float:
    """loudness of the dialogue itself: median momentary level of the frames within 15 LU of the loudest 5 percent (silence, laughter
    troughs and breaths are ignored)."""
    _c, v = momentary_track(x, sr=sr)
    v = v[v > FLOOR_LU + 1]
    if v.size == 0:
        return -23.0
    top = float(np.percentile(v, 95))
    act = v[v >= top - 15.0]
    return float(np.median(act)) if act.size else top


def window_ms(cum: np.ndarray, t0: float, t1: float, sr: int = SR) -> float:
    n = len(cum) - 1
    a = int(max(0, min(n, round(t0 * sr))))
    b = int(max(0, min(n, round(t1 * sr))))
    return float((cum[b] - cum[a]) / (b - a)) if b - a >= 8 else 0.0


def ms_to_lufs(ms: float) -> float:
    return float(-0.691 + 10.0 * np.log10(ms + 1e-12)) if ms > 1e-12 else FLOOR_LU


def event_metrics(cum_final: np.ndarray, cum_nosfx: np.ndarray, t: float, win: float, sr: int = SR) -> dict:
    """final window loudness, no-SFX twin loudness, lift (final - twin) and the SFX's own estimated loudness (power difference)."""
    mf, mb = window_ms(cum_final, t, t + win, sr), window_ms(cum_nosfx, t, t + win, sr)
    return {"lf": ms_to_lufs(mf), "lb": ms_to_lufs(mb), "lift": min(40.0, ms_to_lufs(mf) - ms_to_lufs(mb)), "sfx_lu": ms_to_lufs(max(mf - mb, 0.0))}


def window_lufs_of(x, win: float, sr: int = SR) -> float:
    """loudness of the sound itself over the QA judge window [0, win] (zero-padded when the sound is shorter): the quantity the range gate compares with the
    dialogue of the same window (event_lufs uses the loudest 400 ms and ignores the window, which made short sounds look louder than the gate saw them)."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    n = int(round(win * sr))
    if n < 8:
        return FLOOR_LU
    k = kweight(np.pad(x, (0, max(0, n - len(x)))), sr)[:n]
    return ms_to_lufs(float(np.mean(k ** 2)))


# range gate numbers (DESIGN_P2_sfx.md 5.3): over speech lift >= `req` (1.5 dB, i.e. the SFX at >= -3.8 LU under the dialogue) and the SFX at most +0.5 LU above the
# dialogue of the window (lift about <= 3.3 dB for a sound at the dialogue level); in a gap the short-term level must reach max(-30, speech_ref - 12) LUFS and not exceed
# the speech level by more than +0.5 LU
GAP_BELOW_SPEECH_LU = 15.0       # a window more than this far under the speech reference is a dialogue gap
OVER_SPEECH_MAX_REL_LU = 0.5
GAP_MAX_ABOVE_SPEECH_LU = 0.5
GAP_FLOOR_ABS_LUFS = -30.0
GAP_FLOOR_BELOW_SPEECH_LU = 12.0


def gap_floor(speech_ref: float, floor_lufs: float = GAP_FLOOR_ABS_LUFS) -> float:
    """lowest short-term level (LUFS) that still counts as audible in a dialogue gap."""
    return max(float(floor_lufs), float(speech_ref) - GAP_FLOOR_BELOW_SPEECH_LU)


def judge_event(m: dict, speech_ref: float, req: float, max_lift: float, floor_lufs: float = GAP_FLOOR_ABS_LUFS) -> tuple[str, bool]:
    """RANGE gate for one event -> (status 'low' | 'ok' | 'high', in_gap).
    In a dialogue gap (twin more than 15 LU under the speech level): audible = short-term >= gap_floor(speech_ref) (max(-30, speech_ref - 12) LUFS) and at most
    the average speech level + 0.5 LU.
    Over speech: audible = lift >= req; too loud = lift > max_lift or the SFX itself more than 0.5 LU above the dialogue in that window."""
    gap = m["lb"] < speech_ref - 15.0
    if gap:
        if m["lf"] < gap_floor(speech_ref, floor_lufs):
            return "low", True
        if m["lf"] > speech_ref + GAP_MAX_ABOVE_SPEECH_LU:
            return "high", True
        return "ok", True
    if m["lift"] < req:
        return "low", False
    if m["lift"] > max_lift or m["sfx_lu"] > m["lb"] + OVER_SPEECH_MAX_REL_LU:
        return "high", False
    return "ok", False
