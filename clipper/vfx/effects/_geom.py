"""Geometric building blocks shared by the effects (ffmpeg expression strings + their python twins).

The python twins (`*_at`) evaluate the SAME formula as the ffmpeg expression; they feed `meta.scale_dz` and the curve fixtures that the JS live
preview is checked against (tests/fixtures/vfx_curves.json).
"""
from __future__ import annotations

import math

from ..timeline import FPS, en, num, out_back, smoothstep, ease_out_cubic


def shake_terms(f0: int, f1: int, amp_px: float, k: float, W: int) -> tuple[str, str, str]:
    """Damped procedural shake over frames [f0, f1): two incommensurate sines per axis x exp decay.  Returns (z_overscan, dx, dy)."""
    tau = f"(t-{num(f0 / FPS)})"
    gate = en(f0, f1)
    env = f"{num(amp_px, 2)}*exp(-{num(k, 2)}*{tau})*{gate}"
    dx = f"{env}*(0.65*sin(6.2832*13*{tau})+0.35*sin(6.2832*21*{tau}+1.3))"
    dy = f"{env}*(0.65*sin(6.2832*11*{tau}+0.7)+0.35*sin(6.2832*17*{tau}+2.1))"
    z = f"{num(2.2 * amp_px / W)}*{gate}"
    return z, dx, dy


def shake_at(t: float, f0: int, f1: int, amp_px: float, k: float) -> tuple[float, float]:
    """(dx, dy) of the shake at output time t (python twin)."""
    if not (f0 - 0.5) / FPS <= t <= (f1 - 0.5) / FPS:
        return 0.0, 0.0
    tau = t - f0 / FPS
    env = amp_px * math.exp(-k * tau)
    return (env * (0.65 * math.sin(6.2832 * 13 * tau) + 0.35 * math.sin(6.2832 * 21 * tau + 1.3)),
            env * (0.65 * math.sin(6.2832 * 11 * tau + 0.7) + 0.35 * math.sin(6.2832 * 17 * tau + 2.1)))


def back_expr(f0: int, up: float, overshoot: float) -> str:
    """ease-out-back factor (0 -> ~1 within `up` s starting at frame f0) as an ffmpeg expression."""
    p = f"clip((t-{num(f0 / FPS)})/{num(up)},0,1)"
    c1 = 1.70158 * (1.0 + 2.0 * overshoot)
    return f"(1+{num(c1 + 1)}*pow({p}-1,3)+{num(c1)}*pow({p}-1,2))"


def punch_at(t: float, f0: int, f1: int, amount: float, up: float, overshoot: float) -> float:
    if not (f0 - 0.5) / FPS <= t <= (f1 - 0.5) / FPS:
        return 0.0
    return amount * out_back((t - f0 / FPS) / up, overshoot)


def small_punch_expr(f0: int, f1: int, amount: float, up: float = 0.12) -> str:
    """Monotone punch (ease-out cubic, no overshoot) held to f1: used by impact / shockwave so their scale change stays below 0.04."""
    p = f"clip((t-{num(f0 / FPS)})/{num(up)},0,1)"
    return f"{num(amount)}*{en(f0, f1)}*(1-pow(1-{p},3))"


def small_punch_at(t: float, f0: int, f1: int, amount: float, up: float = 0.12) -> float:
    if not (f0 - 0.5) / FPS <= t <= (f1 - 0.5) / FPS:
        return 0.0
    return amount * ease_out_cubic((t - f0 / FPS) / up)


def push_at(t: float, f0: int, f1: int, amount: float) -> float:
    if not (f0 - 0.5) / FPS <= t <= (f1 - 0.5) / FPS:
        return 0.0
    return amount * smoothstep((t - f0 / FPS) / max(1e-3, (f1 - f0) / FPS))


def peak(fn, f0: int, f1: int) -> float:
    """max |fn(t)| sampled on the frames of the window (and half-way between them)."""
    return max([abs(fn((f + h) / FPS)) for f in range(f0, f1) for h in (0.0, 0.5)] or [0.0])


# ----------------------------------------------------------------------------------------------------------------------------- impact (KUALITAS WP6)
# Recipe of DESIGN_VFX_VISIBLE 2.1 / 2.2.  T = start time of the effect (frame grid), tau = t - T.  Every term is 0 outside its own gate, so frames outside the effect
# window stay bit-identical.  The python twins below evaluate the SAME formulas (they feed the curve fixture the editor preview is checked against).
def _gate(a: float, b: float | None) -> str:
    """ffmpeg 0/1 expression for a <= t <= b (b None = to the end of the clip)."""
    return f"gte(t,{num(a, 3)})" if b is None else f"between(t,{num(a, 3)},{num(b, 3)})"


def impact_zoom_expr(T: float, punch: float, settle: float, hold_s: float, *, up_s: float = 0.08, down_s: float = 0.32, rel_s: float = 0.25,
                     te: float | None = None, tail: bool = False) -> str:
    """Punch zoom fraction P(t) (Z = 1 + P): 0 -> `punch` in `up_s` (ease-out cubic), down to `settle` over `down_s`, held until T + hold_s, released over `rel_s`.
    tail=True: the hold never releases (final impact whose clip ends before the hold does).  te = last second of the geometry (a camera cut follows): P is 0 after it."""
    up = (f"{num(punch)}*(1-pow(1-clip((t-{num(T, 3)})/{num(up_s)},0,1),3))"
          f"-{num(punch - settle)}*(1-pow(1-clip((t-{num(T + up_s, 3)})/{num(down_s)},0,1),3))")
    if not tail:
        up += f"-{num(settle)}*clip((t-{num(T + hold_s, 3)})/{num(rel_s)},0,1)"
    end = None if tail else T + hold_s + rel_s + 0.5 / FPS
    if te is not None:
        end = te + 0.5 / FPS if end is None else min(end, te + 0.5 / FPS)
    return f"{_gate(T - 0.5 / FPS, end)}*({up})"


def impact_zoom_at(t: float, T: float, punch: float, settle: float, hold_s: float, *, up_s: float = 0.08, down_s: float = 0.32, rel_s: float = 0.25,
                   te: float | None = None, tail: bool = False) -> float:
    if t < T - 0.5 / FPS:
        return 0.0
    end = None if tail else T + hold_s + rel_s + 0.5 / FPS
    if te is not None:
        end = te + 0.5 / FPS if end is None else min(end, te + 0.5 / FPS)
    if end is not None and t > end:
        return 0.0
    tau = t - T
    c = lambda x: min(1.0, max(0.0, x))
    v = punch * (1 - (1 - c(tau / up_s)) ** 3) - (punch - settle) * (1 - (1 - c((tau - up_s) / down_s)) ** 3)
    if not tail:
        v -= settle * c((tau - hold_s) / rel_s)
    return v


def impact_shake_exprs(T: float, amp_px: float, *, k: float = 6.0, dur: float = 0.5, te: float | None = None) -> tuple[str, str]:
    """(dx, dy) damped shake: amp * exp(-k tau), 11 Hz on x, 9 Hz (x0.7, phase 1.1) on y.  Covered by the overscan of the punch zoom."""
    end = T + dur if te is None else min(T + dur, te)
    env = f"{num(amp_px, 2)}*exp(-{num(k, 2)}*(t-{num(T, 3)}))*{_gate(T - 0.5 / FPS, end + 0.5 / FPS)}"
    return (f"{env}*sin(6.2832*11*(t-{num(T, 3)}))", f"0.7*{env}*sin(6.2832*9*(t-{num(T, 3)})+1.1)")


def impact_shake_at(t: float, T: float, amp_px: float, *, k: float = 6.0, dur: float = 0.5, te: float | None = None) -> tuple[float, float]:
    end = T + dur if te is None else min(T + dur, te)
    if not T - 0.5 / FPS <= t <= end + 0.5 / FPS:
        return 0.0, 0.0
    tau = t - T
    env = amp_px * math.exp(-k * tau)
    return env * math.sin(6.2832 * 11 * tau), 0.7 * env * math.sin(6.2832 * 9 * tau + 1.1)


def impact_flash_expr(T: float, b: float, flash_s: float) -> str:
    """Soft flash: one rise, one quadratic decay (b * (1-u)^2, u = tau / flash_s), a single flash per event."""
    return f"{num(b)}*pow(1-clip((t-{num(T, 3)})/{num(flash_s)},0,1),2)*gte(t,{num(T - 0.5 / FPS, 3)})"


def impact_flash_at(t: float, T: float, b: float, flash_s: float) -> float:
    if t < T - 0.5 / FPS:
        return 0.0
    u = min(1.0, max(0.0, (t - T) / flash_s))
    return b * (1 - u) ** 2


# ----------------------------------------------------------------------------------------------------------------------------- word slam camera landing
def slam_terms(t0: float, landings: list[float], *, bump: float, bump_k: float, shake_px: float, shake_k: float, shake_hz: float, over: float, hold_s: float = 1.0) -> tuple[list[str], str]:
    """(z terms, dx expression) of the camera that 'lands' with every title line: a zoom bump `bump * exp(-bump_k tau)` + an x shake, both inside the first second,
    on top of a 2.5 % push-in that is held for the first 0.75 s and eased out over the last 0.25 s (the lab held it to the second and let it drop at once: a visible pop at
    t0 + 1; the held push is what keeps the slam on screen for a whole second)."""
    z, sh = [], []
    gate = _gate(t0 - 0.5 / FPS, t0 + hold_s)
    for L in landings:
        z.append(f"{num(bump)}*exp(-{num(bump_k, 2)}*(t-{num(L, 3)}))*gte(t,{num(L - 0.5 / FPS, 3)})*{gate}")
        sh.append(f"{num(shake_px, 2)}*exp(-{num(shake_k, 2)}*(t-{num(L, 3)}))*gte(t,{num(L - 0.5 / FPS, 3)})*{gate}*sin(6.2832*{num(shake_hz, 1)}*(t-{num(L, 3)}))")
    z.append(f"{num(over)}*(1-clip((t-{num(t0 + hold_s - 0.25, 3)})/0.25,0,1))*{_gate(t0 - 0.5 / FPS, t0 + hold_s + 0.5 / FPS)}")
    return z, "+".join(sh) if sh else "0"


def slam_zoom_at(t: float, t0: float, landings: list[float], *, bump: float, bump_k: float, over: float, hold_s: float = 1.0) -> float:
    if not t0 - 0.5 / FPS <= t <= t0 + hold_s:
        return 0.0
    v = 0.0
    for L in landings:
        if t >= L - 0.5 / FPS:
            v += bump * math.exp(-bump_k * (t - L))
    if t <= t0 + hold_s + 0.5 / FPS:
        v += over * (1 - min(1.0, max(0.0, (t - (t0 + hold_s - 0.25)) / 0.25)))
    return v


def slam_dip_expr(t0: float, dip: float, hold_s: float = 0.7) -> str:
    """Brightness of the backdrop: -dip, kept 0.2 s, back to 0 at `hold_s` (the title reads better; a dip, NOT a flash)."""
    return f"-{num(dip)}*(1-clip((t-{num(t0 + 0.2, 3)})/{num(hold_s - 0.2, 3)},0,1))*{_gate(t0 - 0.5 / FPS, t0 + hold_s + 0.5 / FPS)}"


def slam_dip_at(t: float, t0: float, dip: float, hold_s: float = 0.7) -> float:
    if not t0 - 0.5 / FPS <= t <= t0 + hold_s + 0.5 / FPS:
        return 0.0
    return -dip * (1 - min(1.0, max(0.0, (t - (t0 + 0.2)) / (hold_s - 0.2))))


def line_scale_at(u: float, s0: float, back_k: float = 1.4) -> float:
    """Scale of one title line at progress u (0..1 of its 0.24 s): s0 -> 1 with an ease-out-back overshoot (c1 = 1.70158 * back_k), as drawn by assets.slam_seq."""
    u = min(1.0, max(0.0, u))
    c1 = 1.70158 * back_k
    e = 1 + (c1 + 1) * (u - 1) ** 3 + c1 * (u - 1) ** 2
    return s0 - (s0 - 1) * e


def lead_blank(lines: list[str], L: str, src: str, lead_frames: int, W: int, H: int, fps: int, tag: str = "r") -> str:
    """A side branch that only starts at frame `lead_frames` (a late `trim`) makes ffmpeg's overlay wait for its first frame, so the whole clip up to that frame piles up
    in memory (~8 GB per branch for a 65 s 1080x1920 clip).  Prepend `lead_frames` black frames from a pull-driven `color` source: the overlay gets a frame from t=0 and the
    main picture streams through.  Appends the filter lines to `lines` and returns the label of the padded branch (`src` must carry setpts-reset frames)."""
    if lead_frames <= 0:
        return src
    blank, out = f"{L}{tag}b", f"{L}{tag}"
    lines.append(f"color=c=black:s={W}x{H}:r={fps}:d={lead_frames / fps:.5f},format=yuv420p,setsar=1[{blank}]")
    lines.append(f"[{src}]setsar=1[{src}s]")
    lines.append(f"[{blank}][{src}s]concat=n=2:v=1:a=0[{out}]")
    return out
