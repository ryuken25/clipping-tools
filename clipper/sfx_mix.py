"""Pure helpers of the SFX mix stage (DESIGN_P2_sfx.md 5.4 - 5.6).  No Flask, no ffmpeg, no model, no I/O.

* relocate_slots   : candidate start times inside a dialogue gap near an event that would otherwise be dropped.
* end_tail_plan    : how much room the closing sting needs after the last word and how to get it on a LOCKED range
                     (extend into the source when it is quiet there, else hold the last frame).
* source_quiet_s   : how long a source stretch is quiet (by energy, not by the transcript, whose times drift 0.3 - 0.8 s).
* layer_stack      : sum a transient + body + tail taken from DIFFERENT files into one event.
* layer_plan_ok    : the rule that decides when an event may be layered.

Contract: every function is deterministic and returns plain Python / numpy values.
"""
from __future__ import annotations

import math

import numpy as np

SR = 48000
GAP_BELOW_REF_LU = 15.0          # same gap definition as loudness_tools.judge_event
MIN_START_GAP = 0.40             # sfx_library.MIN_GAP: any two SFX starts
EARLIER_BIAS = 1.6               # a reaction after the line reads better than one before it
LATER_BIAS = 1.0
TIED_MAX_SHIFT_S = 0.15          # whoosh / cut / VFX-paired events are tied to the picture: never moved further than this
SOFT_TIED_MAX_SHIFT_S = 0.60     # over-speech fallback for a plan whoosh / zoom / cut that has NO paired VFX item (the tie to the picture is nominal)
SPEECH_SLOT_MIN_SEP_S = 0.10     # two over-speech candidates closer than this are the same place

LAYER_REL_DB = {"transient": -6.0, "body": 0.0, "tail": -10.0}      # event loudness of each layer relative to the body, before the stack is levelled
LAYER_OFFSET_S = {"transient": 0.0, "body": 0.0, "tail": 0.025}
LAYER_ROLES = {"punch_hit", "boom_thud", "vine_boom", "suspense_hit"}
LAYER_BEATS = {"punchline", "final_punchline", "reveal"}


# ----------------------------------------------------------------------------------------------------------------------------- relocation
def relocate_slots(t: float, length: float, cum_twin, speech_ref: float, others, cat: str, pol: dict, clip_dur: float, *,
                   radius: float = 1.2, step: float = 0.02, max_shift: float | None = None, sr: int = SR) -> list:
    """Candidate starts (s) within +-radius of `t` where the event sits in a dialogue gap.  -> [(cost, start, twin_lufs, win)] sorted by cost.
    cum_twin = loudness_tools.power_cumsum of the K-weighted dialogue WITHOUT the sfx; speech_ref = its speech reference (LUFS);
    others = [{"t": start, "role": r}] already placed events (>= 0.40 s from any start, category gap kept);
    pol = sfx_vibes.resolve_policy(...).  A slot is valid when the first min(0.30, length) s of the event is > 15 LU under the speech reference.
    max_shift limits |start - t| (events tied to a cut or a VFX).  Earlier slots cost 1.6x (a reaction after the line is more natural)."""
    import loudness_tools as LT
    import sfx_vibes as V
    win = min(0.8, max(0.25, float(length)))
    need = min(0.30, float(length))
    rad = radius if max_shift is None else min(radius, max_shift)
    out = []
    kmax = int(rad / step + 1e-9)                 # whole steps only: never further than `rad`
    for k in range(-kmax, kmax + 1):
        s = round(t + k * step, 3)
        if s < 0 or s + min(length, 0.25) > clip_dur - 0.12:
            continue
        lb = LT.window_lufs(cum_twin, s, s + need, sr)
        if lb >= speech_ref - GAP_BELOW_REF_LU:
            continue
        if any(abs(s - float(o["t"])) < MIN_START_GAP for o in others):
            continue
        if any(V.category_of(o["role"]) == cat and abs(s - float(o["t"])) < float(pol["min_gap_s"][cat]) for o in others):
            continue
        out.append((abs(k * step) * (LATER_BIAS if k >= 0 else EARLIER_BIAS), s, lb, win))
    return sorted(out)


def speech_slots(t: float, length: float, cum_twin, speech_ref: float, others, cat: str, pol: dict, clip_dur: float, *,
                 radius: float = 1.2, step: float = 0.02, max_shift: float | None = None, max_n: int = 4, sr: int = SR) -> list:
    """Over-speech fallback of relocate_slots (the clip has no dialogue gap near `t`, e.g. a dense monologue): the QUIETEST dialogue windows within +-radius.
    -> [(cost, start, twin_lufs, win)] with cost = dialogue window loudness (quieter = better: the same sound level lifts the window more there), at most
    `max_n` places, >= SPEECH_SLOT_MIN_SEP_S apart.  Gap slots (window > 15 LU under the speech reference) are NOT returned here (relocate_slots owns them).
    Same spacing rules as relocate_slots; max_shift limits |start - t|."""
    import loudness_tools as LT
    import sfx_vibes as V
    win = min(0.8, max(0.25, float(length)))
    need = min(0.30, float(length))
    rad = radius if max_shift is None else min(radius, max_shift)
    cands = []
    kmax = int(rad / step + 1e-9)
    for k in range(-kmax, kmax + 1):
        s = round(t + k * step, 3)
        if s < 0 or s + min(length, 0.25) > clip_dur - 0.12:
            continue
        lb = LT.window_lufs(cum_twin, s, s + need, sr)
        if lb < speech_ref - GAP_BELOW_REF_LU or lb < -60.0:
            continue                                   # a real gap or digital silence: not over speech
        if any(abs(s - float(o["t"])) < MIN_START_GAP for o in others):
            continue
        if any(V.category_of(o["role"]) == cat and abs(s - float(o["t"])) < float(pol["min_gap_s"][cat]) for o in others):
            continue
        cands.append((lb + 0.001 * abs(k * step), s, lb, win))
    cands.sort()
    out: list = []
    for c in cands:
        if all(abs(c[1] - o[1]) >= SPEECH_SLOT_MIN_SEP_S for o in out):
            out.append(c)
            if len(out) >= max_n:
                break
    return out


# ----------------------------------------------------------------------------------------------------------------------------- end sting room
def end_tail_plan(last_word_end_out: float, out_total: float, sting_len_s: float, *, min_offset_s: float = 0.10, body_s: float = 0.45,
                  end_fade_s: float = 0.12, range_locked: bool = True, src_room_s: float | None = None, max_hold_s: float = 0.8,
                  fps: int = 25, onset_guard_s: float = 0.08) -> dict:
    """-> {"mode": "fits"|"extend_source"|"extend_source+hold"|"hold"|"skip", "extend_s", "hold_s", "hold_frames", "need_s", "room_s", "why"}.
    need = min_offset + min(sting length, body_s) + end_fade (the audible body of the sting ends before the closing fade).
    Free range: the ending decision owns the tail, so `skip` when short.  Locked range: first extend into the source (whole frames, never closer than
    onset_guard_s to the next speech onset; src_room_s = quiet source seconds after the range end, None = unknown = no extension), then hold the last frame
    (hold_frames = ceil(missing * fps), at most max_hold_s)."""
    need = min_offset_s + min(sting_len_s, body_s) + end_fade_s
    room = max(0.0, out_total - last_word_end_out)
    out = {"need_s": round(need, 3), "room_s": round(room, 3), "extend_s": 0.0, "hold_s": 0.0, "hold_frames": 0}
    if room >= need - 1e-6:
        return {**out, "mode": "fits", "why": "enough room after the last word"}
    if not range_locked:
        return {**out, "mode": "skip", "why": "free range: the ending decision owns the tail (end guard already keeps >= 0.25 s)"}
    missing = need - room
    ext = 0.0
    if src_room_s is not None:
        avail = math.floor(max(0.0, src_room_s - onset_guard_s) * fps + 1e-9) / fps
        ext = min(math.ceil(missing * fps - 1e-9) / fps, avail)
    if ext >= missing - 1e-6:
        return {**out, "mode": "extend_source", "extend_s": round(ext, 3), "why": f"source is quiet for {src_room_s:.2f} s after the range"}
    hold = missing - ext
    frames = math.ceil(hold * fps - 1e-9)
    if frames / fps > max_hold_s + 1e-9:
        return {**out, "mode": "skip", "extend_s": round(ext, 3), "why": f"would need a {frames / fps:.2f} s hold (> {max_hold_s} s)"}
    return {**out, "mode": "hold" if ext == 0 else "extend_source+hold", "extend_s": round(ext, 3), "hold_s": round(frames / fps, 3), "hold_frames": frames,
            "why": "next speech starts right after the range: freeze the last frame and pad the dialogue with silence"}


def source_quiet_s(x, sr: int, ref_db: float | None = None, *, drop_db: float = 20.0, frame_s: float = 0.05, horizon_s: float = 1.0) -> float:
    """Seconds of quiet at the START of `x` (mono samples that follow the range end): the first 50 ms frame whose RMS exceeds ref_db - drop_db ends the quiet
    stretch.  ref_db None = the loudest frame of `x` minus 6 dB cannot be used (x is only the tail), so it must be given; None returns 0.0 (unknown = no room)."""
    if ref_db is None:
        return 0.0
    x = np.asarray(x, dtype=np.float64)
    x = x.mean(axis=1) if x.ndim > 1 else x
    n = int(frame_s * sr)
    if n < 1 or len(x) < n:
        return 0.0
    k = min(len(x) // n, int(horizon_s / frame_s))
    rms = np.sqrt((x[: k * n].reshape(k, n) ** 2).mean(axis=1) + 1e-18)
    db = 20.0 * np.log10(rms + 1e-12)
    loud = np.nonzero(db > ref_db - drop_db)[0]
    return float((int(loud[0]) if len(loud) else k) * frame_s)


def speech_ref_db(x, sr: int, frame_s: float = 0.05) -> float:
    """P95 of the 50 ms RMS (dBFS) of the frames within 40 dB of the loudest: the 'speech level' used by source_quiet_s."""
    x = np.asarray(x, dtype=np.float64)
    x = x.mean(axis=1) if x.ndim > 1 else x
    n = int(frame_s * sr)
    k = len(x) // n
    if k < 2:
        return -20.0
    db = 20.0 * np.log10(np.sqrt((x[: k * n].reshape(k, n) ** 2).mean(axis=1) + 1e-18) + 1e-12)
    act = db[db > db.max() - 40.0]
    return float(np.percentile(act, 95)) if len(act) else -20.0


# ----------------------------------------------------------------------------------------------------------------------------- layering
def layer_wanted(role: str, beat: str | None, intensity: int, cfg: dict | None, *, placed_layers: int = 0, last_layer_t: float | None = None, t: float = 0.0) -> bool:
    """True when this event may become a layered impact: template `sfx.layering.enabled`, role in LAYER_ROLES or beat in LAYER_BEATS with intensity >= 2,
    at most `max_per_clip` stacks and `min_gap_s` apart."""
    cfg = cfg or {}
    if not cfg.get("enabled"):
        return False
    if placed_layers >= int(cfg.get("max_per_clip", 2)):
        return False
    if last_layer_t is not None and abs(t - last_layer_t) < float(cfg.get("min_gap_s", 6.0)):
        return False
    return role in LAYER_ROLES or (beat in LAYER_BEATS and int(intensity or 0) >= 2)


def onset_trim(x, sr: int = SR, rel_db: float = -40.0, pre_s: float = 0.002):
    """cut the leading silence: first 1 ms frame within rel_db of the loudest, minus 2 ms pre-roll."""
    x = np.asarray(x, dtype=np.float64)
    w = max(1, sr // 1000)
    k = len(x) // w
    if k < 2:
        return x
    f = 20.0 * np.log10(np.sqrt((x[: k * w].reshape(k, w) ** 2).mean(axis=1)) + 1e-12)
    a = max(0, int(np.nonzero(f > f.max() + rel_db)[0][0]) * w - int(pre_s * sr))
    return x[a:]


def layer_stack(layers: dict, rel_db: dict | None = None, offsets: dict | None = None, sr: int = SR, fade_s: float = 0.03):
    """layers = {"transient"?: mono, "body": mono, "tail"?: mono} from DIFFERENT files -> one mono stack.  Each layer is onset-trimmed and levelled so that its
    event loudness (loudness_tools.event_lufs) sits rel_db (default LAYER_REL_DB) from the body's, offset by offsets seconds (default LAYER_OFFSET_S); the end
    of the stack fades over fade_s.  The result is NOT levelled against the dialogue (the caller treats the stack as ONE event)."""
    import loudness_tools as LT
    rel = {**LAYER_REL_DB, **(rel_db or {})}
    off = {**LAYER_OFFSET_S, **(offsets or {})}
    if "body" not in layers:
        raise ValueError("layer_stack needs a body layer")
    parts = {k: onset_trim(v, sr) for k, v in layers.items() if v is not None and len(v)}
    ref = LT.event_lufs(parts["body"], sr=sr)
    n = max(int(off.get(k, 0.0) * sr) + len(v) for k, v in parts.items())
    out = np.zeros(n)
    for k, v in parts.items():
        g = 10.0 ** ((ref + rel.get(k, 0.0) - LT.event_lufs(v, sr=sr)) / 20.0)
        a = int(off.get(k, 0.0) * sr)
        out[a:a + len(v)] += v * g
    fo = min(int(fade_s * sr), len(out) // 2)
    if fo > 1:
        out[-fo:] *= np.linspace(1.0, 0.0, fo) ** 2
    return out


# ----------------------------------------------------------------------------------------------------------------------------- audibility (KUALITAS K0 case 4)
AUDIBLE_MIN_LIFT_DB = 1.5        # mix-final vs the no-SFX twin around a NON-pinned event
AUDIBLE_PRE_S = 0.10
AUDIBLE_POST_S = 0.10
ABS_FLOOR_DB = -60.0             # both windows below this = digital silence: nothing was added


def _mono(x):
    x = np.asarray(x, dtype=np.float64)
    return x.mean(axis=1) if x.ndim > 1 else x


def audible_gain_check(mix, dry, t_out: float, *, sr: int = SR, pre_s: float = AUDIBLE_PRE_S, post_s: float = AUDIBLE_POST_S,
                       min_lift_db: float = AUDIBLE_MIN_LIFT_DB) -> dict:
    """Is the SFX at `t_out` (OUTPUT seconds, the render clock) really audible?  Pure: compares the final mix with its no-SFX twin (`dry`, same length / clock) in
    [t_out - pre_s, t_out + post_s].  lift_db = 10 log10(P_mix / P_dry) over that window; a window that is silent in the twin counts the added energy against
    ABS_FLOOR_DB (so a sound in a gap passes, a sound that never reached the mix gives 0 dB).
    -> {"audible": bool, "lift_db": float, "mix_db", "dry_db", "added_db", "min_lift_db", "why": str}.
    WP3 / WP8 use it after the render: a non-pinned event with audible False is dropped with `why`, never reported "ok"."""
    m, d = _mono(mix), _mono(dry)
    n = min(len(m), len(d))
    a = max(0, int(round((float(t_out) - pre_s) * sr)))
    b = min(n, int(round((float(t_out) + post_s) * sr)))
    if n == 0 or b - a < 8:
        return {"audible": False, "lift_db": 0.0, "mix_db": None, "dry_db": None, "added_db": None, "min_lift_db": min_lift_db,
                "why": f"t={float(t_out):.2f} dtk di luar audio mix ({n / sr:.2f} dtk)"}
    db = lambda p: 10.0 * math.log10(max(p, 1e-12))   # noqa: E731
    floor = 10.0 ** (ABS_FLOOR_DB / 10.0)
    best = None
    # two windows: the symmetric one around the event and the onset window [t, t + post]: a 90 ms bonk is judged where it sounds, not diluted by the speech before it
    for lo in (a, min(b - 8, max(0, int(round(float(t_out) * sr))))):
        pm = float(np.mean(m[lo:b] ** 2))
        pd = float(np.mean(d[lo:b] ** 2))
        pa = float(np.mean((m[lo:b] - d[lo:b]) ** 2))
        lift = 10.0 * math.log10(max(pm, floor) / max(pd, floor))
        if best is None or lift > best[0]:
            best = (lift, pm, pd, pa)
    lift, pm, pd, pa = best
    ok = lift >= min_lift_db - 1e-9
    why = "" if ok else f"mix-final hanya +{lift:.1f} dB di atas versi tanpa SFX di {float(t_out):.2f} dtk (minimal +{min_lift_db:g} dB): SFX tidak terdengar"
    return {"audible": bool(ok), "lift_db": round(lift, 2), "mix_db": round(db(pm), 1), "dry_db": round(db(pd), 1), "added_db": round(db(pa), 1),
            "min_lift_db": float(min_lift_db), "why": why}


audible_lift = audible_gain_check          # name used in spec (clip_qa `sfx.audible`)
