"""vfx.flash - flash-safety analysis for the QA gate `vfx.flash_safety` (WCAG 2.3.1 general flash + red flash).

Pure numpy (frame analysis) plus one thin ffmpeg wrapper.  Nothing here touches clip_qa.py; the gate wiring is done elsewhere.

Algorithm (design section 8.1, ported from the lab prototype `flash_gate.py`):
  * every frame is reduced to a 54x96 grid (one cell = 20x20 px of a 1080x1920 frame), sRGB -> linear light,
    relative luminance L = .2126 R + .7152 G + .0722 B and red value Q = max(0, R-G-B) * 320;
    a cell is "saturated red" when R / (R+G+B) >= 0.8
  * per cell a hysteresis tracker registers a transition when the value moved >= thr away from the last extreme in the
    opposite direction.  General flash: thr 0.10 and the darker side of the pair < 0.80.  Red flash: thr 20 and one side red.
  * a frame is a LARGE transition when the cells that rose (or fell) over frames f-1..f cover >= 25 % of the frame AND that
    direction dominates the opposite one by >= 2x (zoom / shake / pan brighten and darken cells at once, so they are not flashes).
    Consecutive large frames with the same direction merge into one event.
  * flashes(window) = events / 2 inside every sliding 1 s window (25 frames at 25 fps).  FAIL (hard) when general or red > 3.
  * local WARN (not hard): same criterion on 27x27-cell sub-windows (about a 10 degree field of view), area 25 % of the sub-window.

Public interface
----------------
analyse_video(path, fps=25, *, max_seconds=None, local=True) -> dict        # ffmpeg rawvideo reader + analyse_frames
analyse_frames(frames, fps=25, *, bgr=False, local=True) -> dict            # frames: iterable of HxWx3 uint8 arrays
FlashAnalyzer(fps=25, local=True, bgr=False): .feed(frame) ; .result() -> dict   # for a caller that already decodes frames
gate_fields(result) -> dict                                                  # ready-made values for clip_qa `g.add`
THRESHOLDS                                                                   # mirrors the clip_qa THRESHOLDS keys flash_*

Result dict (all JSON-serialisable):
  {"pass": bool,                         # False when general or red worst_flashes_per_s > flash_max_per_s
   "frames": int, "fps": int,
   "worst_flashes_per_s": float,         # max(general, red)
   "worst_at_s": float | None,           # start of the worst 1 s window
   "general": {"events", "worst_transitions_per_s", "worst_flashes_per_s", "at_s", "event_times": [s, ...<=40]},
   "red":     {same keys},
   "local":   {"worst_flashes_per_s", "at_s", "warn": bool, "box": [x0, y0, x1, y1] | None}    # box in grid cells
   "thresholds": {...}}
"""
from __future__ import annotations

import subprocess
from typing import Iterable, Iterator

import numpy as np

GRID_W, GRID_H = 54, 96

# Same keys / values as the clip_qa THRESHOLDS additions in the design (flash_*).
THRESHOLDS = {
    "flash_lum_thr": 0.10,       # relative luminance step that counts as a transition
    "flash_dark_max": 0.80,      # the darker side of a pair must be below this (WCAG: darker image < 0.80)
    "flash_red_thr": 20.0,       # red value step (WCAG red flash: R-G-B scaled by 320)
    "flash_red_sat": 0.80,       # R/(R+G+B) at or above this = saturated red
    "flash_area_frac": 0.25,     # fraction of the frame (or sub-window) that has to move one way
    "flash_dominance": 2.0,      # rise area must be >= this x the fall area (and vice versa)
    "flash_max_per_s": 3.0,      # hard limit, flashes per sliding 1 s window
    "flash_grid": (GRID_W, GRID_H),
    "flash_local_px": 27,        # side of the local sub-window in cells (27 cells = 540 px of 1080)
}

_LOCAL_XS = (0, 13, 27)
_LOCAL_YS = (0, 23, 46, 69)


# ------------------------------------------------------------------ pure helpers
def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    """uint8 / float 0..255 array -> linear light 0..1 (float32)."""
    c = c.astype(np.float32) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def to_grid(frame: np.ndarray, bgr: bool = False) -> np.ndarray:
    """Any HxWx3 uint8 frame -> 96x54x3 RGB uint8 (area average).  Frames already on the grid pass through."""
    if bgr:
        frame = frame[..., ::-1]
    h, w = frame.shape[:2]
    if (w, h) == (GRID_W, GRID_H):
        return np.ascontiguousarray(frame)
    if w % GRID_W == 0 and h % GRID_H == 0:                       # exact integer factor: block mean, no cv2 needed
        fy, fx = h // GRID_H, w // GRID_W
        a = frame.reshape(GRID_H, fy, GRID_W, fx, 3).astype(np.float32).mean(axis=(1, 3))
        return np.rint(a).astype(np.uint8)
    import cv2                                                    # odd sizes only
    return cv2.resize(np.ascontiguousarray(frame), (GRID_W, GRID_H), interpolation=cv2.INTER_AREA)


def luminance_and_red(grid_rgb: np.ndarray, red_sat: float = THRESHOLDS["flash_red_sat"]):
    """96x54x3 uint8 RGB -> (L, Q, sat) float32 / float32 / bool arrays, per cell."""
    r, g, b = (srgb_to_linear(grid_rgb[..., k]) for k in range(3))
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    sat = (r / (r + g + b + 1e-6)) >= red_sat
    q = np.maximum(0.0, r - g - b) * 320.0
    return lum, q.astype(np.float32), sat


class Hysteresis:
    """Vectorised per-cell extreme tracker.  step(v, pair_ok) -> (rise_mask, fall_mask).

    pair_ok(extreme, value) -> bool mask decides whether a pair of values qualifies (dark side < 0.80 / red side saturated).
    """

    def __init__(self, thr: float):
        self.thr = thr
        self.ext = self.lo = self.hi = None
        self.dir = None

    def step(self, v: np.ndarray, pair_ok=None):
        if self.ext is None:
            self.ext, self.lo, self.hi = v.copy(), v.copy(), v.copy()
            self.dir = np.zeros(v.shape, np.int8)
            z = np.zeros(v.shape, bool)
            return z, z
        thr, d = self.thr, self.dir
        # direction still unknown: wait for the first move >= thr from the running min / max
        self.lo = np.where(d == 0, np.minimum(self.lo, v), self.lo)
        self.hi = np.where(d == 0, np.maximum(self.hi, v), self.hi)
        rise0 = (d == 0) & (v - self.lo >= thr)
        fall0 = (d == 0) & (self.hi - v >= thr)
        # rising: track the peak, a drop >= thr from it is a FALL (and the mirror for falling)
        self.ext = np.where((d == 1) & (v > self.ext), v, self.ext)
        fall1 = (d == 1) & (self.ext - v >= thr)
        self.ext = np.where((d == -1) & (v < self.ext), v, self.ext)
        rise1 = (d == -1) & (v - self.ext >= thr)
        rise, fall = rise0 | rise1, fall0 | fall1
        if pair_ok is not None:
            rise &= pair_ok(np.where(d == 0, self.lo, self.ext), v)
            fall &= pair_ok(np.where(d == 0, self.hi, self.ext), v)
        self.dir = np.where(rise, 1, np.where(fall, -1, d)).astype(np.int8)
        self.ext = np.where(rise | fall, v, self.ext)
        return rise, fall


def events_from_series(up, dn, area_frac: float = THRESHOLDS["flash_area_frac"],
                       dominance: float = THRESHOLDS["flash_dominance"]) -> list:
    """Per-frame rise / fall area fractions -> sorted [(frame, direction)] large-transition events (same-direction runs merged)."""
    ev = []
    for direction, s, o in ((1, up, dn), (-1, dn, up)):
        last = None
        for i in range(len(s)):
            if s[i] >= area_frac and s[i] >= dominance * o[i]:
                if last is not None and i - last <= 1:
                    ev[-1] = (i, direction)
                else:
                    ev.append((i, direction))
                last = i
    return sorted(ev)


def worst_window(events: list, fps: int):
    """-> (max transitions inside any sliding 1 s window, start frame of that window)."""
    if not events:
        return 0, None
    fr = np.array([f for f, _ in events])
    best, at = 0, None
    for f in fr:                                   # the maximum is always reached by a window that starts on an event
        c = int(np.searchsorted(fr, f + fps, side="left") - np.searchsorted(fr, f, side="left"))
        if c > best:
            best, at = c, int(f)
    return best, at


def summarize_events(up, dn, fps: int, area_frac: float = THRESHOLDS["flash_area_frac"],
                     dominance: float = THRESHOLDS["flash_dominance"]) -> dict:
    ev = events_from_series(up, dn, area_frac, dominance)
    worst, at = worst_window(ev, fps)
    return {"events": len(ev), "worst_transitions_per_s": worst, "worst_flashes_per_s": worst / 2.0,
            "at_s": None if at is None else round(at / fps, 2), "event_times": [round(f / fps, 2) for f, _ in ev][:40]}


# ------------------------------------------------------------------ streaming analyser
class FlashAnalyzer:
    """Feed frames one by one (RGB uint8 unless bgr=True, any size that to_grid understands), then call result()."""

    def __init__(self, fps: int = 25, local: bool = True, bgr: bool = False, thresholds: dict | None = None):
        self.fps, self.local, self.bgr = int(round(fps)) or 25, local, bgr
        self.t = {**THRESHOLDS, **(thresholds or {})}
        self.hl = Hysteresis(self.t["flash_lum_thr"])
        self.hr = Hysteresis(self.t["flash_red_thr"])
        self.prev = None
        self.sat_prev = None
        self.up, self.dn, self.rup, self.rdn = [], [], [], []
        self._wins = [(x, y) for x in _LOCAL_XS for y in _LOCAL_YS]
        self.lseries = {w: ([], [], [], []) for w in self._wins} if local else {}

    def feed(self, frame: np.ndarray) -> None:
        lum, q, sat = luminance_and_red(to_grid(frame, self.bgr), self.t["flash_red_sat"])
        if self.sat_prev is None:
            self.sat_prev = sat
        dark = self.t["flash_dark_max"]
        r1, f1 = self.hl.step(lum, lambda a, b: np.minimum(a, b) < dark)
        r2, f2 = self.hr.step(q, lambda a, b, sp=self.sat_prev, sn=sat: sp | sn)
        self.sat_prev = sat
        cur = (r1, f1, r2, f2)
        prev = self.prev if self.prev is not None else tuple(np.zeros_like(x) for x in cur)
        m = tuple(c | p for c, p in zip(cur, prev))          # a transition counts for the frame it happens in and the next
        n = lum.size
        self.up.append(float(m[0].sum()) / n)
        self.dn.append(float(m[1].sum()) / n)
        self.rup.append(float(m[2].sum()) / n)
        self.rdn.append(float(m[3].sum()) / n)
        if self.local:
            s = int(self.t["flash_local_px"])
            cells = float(s * s)
            for (x, y), ser in self.lseries.items():
                for k in range(4):
                    ser[k].append(float(m[k][y:y + s, x:x + s].sum()) / cells)
        self.prev = cur

    def result(self) -> dict:
        t, fps = self.t, self.fps
        a, d = t["flash_area_frac"], t["flash_dominance"]
        gen = summarize_events(self.up, self.dn, fps, a, d)
        red = summarize_events(self.rup, self.rdn, fps, a, d)
        worst = max(gen["worst_flashes_per_s"], red["worst_flashes_per_s"])
        at = gen["at_s"] if gen["worst_flashes_per_s"] >= red["worst_flashes_per_s"] else red["at_s"]
        out = {"pass": bool(worst <= t["flash_max_per_s"]), "frames": len(self.up), "fps": fps,
               "worst_flashes_per_s": worst, "worst_at_s": at, "general": gen, "red": red,
               "local": {"worst_flashes_per_s": 0.0, "at_s": None, "warn": False, "box": None}, "thresholds": _jsonable(t)}
        if self.local and self.up:
            best = (0.0, None, None)
            s = int(t["flash_local_px"])
            for (x, y), (gu, gd, ru, rd) in self.lseries.items():
                for u, dn in ((gu, gd), (ru, rd)):
                    r = summarize_events(u, dn, fps, a, d)
                    if r["worst_flashes_per_s"] > best[0]:
                        best = (r["worst_flashes_per_s"], r["at_s"], [x, y, x + s, y + s])
            out["local"] = {"worst_flashes_per_s": best[0], "at_s": best[1], "warn": bool(best[0] > t["flash_max_per_s"]), "box": best[2]}
        return out


def _jsonable(t: dict) -> dict:
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in t.items()}


def analyse_frames(frames: Iterable[np.ndarray], fps: int = 25, *, bgr: bool = False, local: bool = True,
                   thresholds: dict | None = None) -> dict:
    """Run the whole analysis over an iterable of frames.  See the module docstring for the result format."""
    an = FlashAnalyzer(fps, local=local, bgr=bgr, thresholds=thresholds)
    for fr in frames:
        an.feed(fr)
    return an.result()


# ------------------------------------------------------------------ ffmpeg wrapper
def iter_video_frames(path, fps: int = 25, max_seconds: float | None = None, ffmpeg: str = "ffmpeg") -> Iterator[np.ndarray]:
    """Yield 96x54 RGB frames at `fps` through an ffmpeg rawvideo pipe (area scaling, audio ignored)."""
    cmd = [ffmpeg, "-v", "error", "-threads", "2", "-i", str(path)]
    if max_seconds:
        cmd += ["-t", f"{max_seconds:.3f}"]
    cmd += ["-an", "-vf", f"fps={int(fps)},scale={GRID_W}:{GRID_H}:flags=area", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    n = GRID_W * GRID_H * 3
    try:
        while True:
            b = p.stdout.read(n)
            if len(b) < n:
                break
            yield np.frombuffer(b, np.uint8).reshape(GRID_H, GRID_W, 3)
    finally:
        try:
            p.stdout.close()
        except Exception:
            pass
        try:
            p.kill()
        except Exception:
            pass
        p.wait()


def analyse_video(path, fps: int = 25, *, max_seconds: float | None = None, local: bool = True) -> dict:
    """Decode `path` with ffmpeg (one pass, no files written) and return the analyse_frames result."""
    return analyse_frames(iter_video_frames(path, fps, max_seconds), fps, local=local)


# ------------------------------------------------------------------ gate helper
def gate_fields(res: dict) -> dict:
    """Values for clip_qa: g.add("vfx.flash_safety", label, True, ok, value, limit, detail=..., hint=...).

    -> {"ok": bool, "value": str, "limit": str, "detail": [event times], "warn_local": str | None, "hint": {...}}
    """
    w = res["worst_flashes_per_s"]
    at = res.get("worst_at_s")
    value = f"maks {w:.1f}/dtk di {at}s (merah {res['red']['worst_flashes_per_s']:.1f})" if at is not None else f"maks {w:.1f}/dtk"
    loc = res.get("local") or {}
    warn = None
    if loc.get("warn"):
        warn = f"lokal {loc['worst_flashes_per_s']:.1f}/dtk di {loc['at_s']}s (kotak {loc['box']})"
    ev = sorted(set(res["general"]["event_times"] + res["red"]["event_times"]))
    return {"ok": bool(res["pass"]), "value": value, "limit": "<= %g/dtk" % THRESHOLDS["flash_max_per_s"], "detail": ev,
            "warn_local": warn, "hint": {"vfx_flash_reduce": True}}
