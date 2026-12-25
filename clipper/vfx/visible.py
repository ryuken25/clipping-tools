"""VFX visibility measurement (gate `vfx.visible`, v2 = PERCEPTION gate, KUALITAS WP6 / DESIGN_VFX_VISIBLE section 3).

Why v2: the old gate took the PEAK of one frame, so a 2-frame white flash (dluma 106) passed while the eye read it as a faint blink: the user saw "no VFX at all" on clips
that the gate had passed.  What the eye notices is a change that LASTS.  So the gate now measures how many seconds the picture differs from the same render without the effect.

Method (unchanged and cheap): render the SAME filter graph once more WITHOUT the effect block (block statements, its PNG inputs, the word-slam title rewrite and the kinetic ASS tags
are taken out), burn the same captions, scale both videos to 270x480 and compare frame by frame with the final file.  Per frame:
    tone   = mean |dY| on a 27x48 grid (area average: grain, codec noise and tiny shifts vanish; flashes, vignettes, zoom holds, big overlays stay)           [luma levels]
    struct = share of pixels whose max |dRGB| > 40 after a 3x3 blur of both frames (stamp, ring, lines, RGB split, title lines)
    p      = max(tone / 8, struct / 0.04)             1.0 = clearly noticeable on a phone
Per effect, in the window [T - 0.08, max(T + 1.2, end of the effect)] (a final impact with a freeze tail: to the end of the clip):
    vis_s     seconds with p >= level            (level = max(1, 3 x the median p outside every effect window = the noise floor))
    s3        max over 3 consecutive frames of min p              (sustained, not a one-frame blip)
    b05       max over 0.5 s blocks of mean(min(p, 2))
    presence  sum(min(p, 2)) / fps                                 (effective seconds)
Thresholds of the two MANDATORY effects (word slam, final impact; HARD): vis_s >= 0.6, presence >= 1.2, b05 >= 1.6, s3 >= 1.5.  Other effects use the SAME four numbers scaled
down (heavy x0.5, light x0.25: a keyword pop is not a punch zoom) and are WARN only; one that fails is listed as `not_visible`, never forced.  Calibrated on m1 (lab
`tmp_sing/vfx_lab/visible2`): the old effects fail 3 of 4 (impact) and 4 of 4 (slam), the new recipes pass all four with margin >= 1.25x.  The old "< 70 % visible = FAIL" rule is gone.
Also reported per effect: `onset_at_cut` (the onset is within 0.12 s of a camera cut: the cut swallows the effect).

    reference_command(render_dir, slug)              -> dict(args, graph, label, cwd, ass_ref, ...) or raises RefError (old clip without timeline / sidecar)
    measure(render_dir, slug, final_video=None, ...) -> {"ok", "rows", "noise", "verdict", "series": {"p", "tone", "struct"}}  (runs the reference render on CPU, ~0.5-1x clip duration)
    frame_metrics(a, b)                              -> (tone, struct) of two 270x480 rgb24 frames
    score_items(items, p, fps, cuts=(), tail_end=None) -> (rows, noise): pure, per item the four numbers + verdict level (hard / warn)
    verdict(rows)                                    -> {"ok", "n", "n_visible", "share", "hidden", "hard_fail", "warn_fail"}  ok = every MANDATORY effect passes
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

W_REF, H_REF = 270, 480
GSEP = ";\n"
GRID_W, GRID_H = 27, 48
TONE_DIV, STRUCT_DIV, STRUCT_LEVEL, P_CAP = 8.0, 0.04, 40, 2.0
WIN_PRE_S, WIN_POST_S, CUT_CLEAR_S = 0.08, 1.2, 0.12
THRESH = {"vis_s": 0.6, "presence": 1.2, "b05": 1.6, "s3": 1.5}          # mandatory effects (HARD)
REL = {"mandatory": 1.0, "heavy": 0.5, "light": 0.25}                    # share of THRESH that an optional effect needs (WARN)
MANDATORY = ("word_slam", "impact_flash")
SKIP_WEIGHTS = ("ambient",)


class RefError(RuntimeError):
    pass


# ----------------------------------------------------------------------------------------------------------------------------- pure scoring
def level_of(it: dict) -> str:
    """"hard" for the two mandatory effects (flagged `mandatory`, or a pinned word slam of the template), "warn" for everything else."""
    if it.get("mandatory") or (it.get("preset") == "word_slam" and it.get("pinned") and it.get("origin") in (None, "mandatory")):
        return "hard"
    return "warn"


def thresholds_for(it: dict) -> dict:
    """The four thresholds of one effect: THRESH for a mandatory one, scaled by REL[weight] for an optional one."""
    k = 1.0 if level_of(it) == "hard" else REL.get(str(it.get("weight") or "heavy"), REL["heavy"])
    return {m: round(v * k, 3) for m, v in THRESH.items()}


def frame_metrics(a, b) -> tuple[float, float]:
    """(tone, struct) of two 270x480 rgb24 frames (uint8, shape (480, 270, 3)): see the module docstring."""
    import numpy as np
    wl = np.array([0.299, 0.587, 0.114], np.float32)
    fa, fb = a.astype(np.float32), b.astype(np.float32)
    ya, yb = fa @ wl, fb @ wl
    gh, gw = ya.shape[0] // GRID_H, ya.shape[1] // GRID_W
    area = lambda y: y[:GRID_H * gh, :GRID_W * gw].reshape(GRID_H, gh, GRID_W, gw).mean(axis=(1, 3))
    tone = float(np.abs(area(ya) - area(yb)).mean())

    def box3(x):
        p = np.pad(x, ((1, 1), (1, 1), (0, 0)), mode="edge")
        h, w = x.shape[:2]
        return sum(p[i:i + h, j:j + w] for i in range(3) for j in range(3)) / 9.0
    struct = float((np.abs(box3(fa) - box3(fb)).max(axis=2) > STRUCT_LEVEL).mean())
    return tone, struct


def p_of(tone: float, struct: float) -> float:
    return max(tone / TONE_DIV, struct / STRUCT_DIV)


def noise_floor(p: list[float], windows: list[tuple[int, int]]) -> dict:
    """Median p over the frames outside every effect window (codec noise, caption burn differences).  The median, not a high percentile: a held zoom or a title that fades
    differently around a word slam would otherwise lift the floor and hide every effect."""
    out = sorted(v for i, v in enumerate(p) if not any(a - 2 <= i <= b + 2 for a, b in windows))
    return {"p_median": round(out[len(out) // 2], 4) if out else 0.0, "n": len(out)}


def window_metrics(w: list[float], fps: int, level: float = 1.0) -> dict:
    """The four numbers of one effect window (a list of per-frame p)."""
    if not w:
        return {"vis_s": 0.0, "presence": 0.0, "b05": 0.0, "s3": 0.0, "peak": 0.0}
    c = [min(v, P_CAP) for v in w]
    s3 = max(min(w[i:i + 3]) for i in range(max(1, len(w) - 2)))
    n05 = max(1, int(round(0.52 * fps)))                     # 13 frames at 25 fps
    b05 = max(sum(c[i:i + n05]) / n05 for i in range(max(1, len(c) - n05 + 1)))
    return {"vis_s": round(sum(1 for v in w if v >= level) / fps, 3), "presence": round(sum(c) / fps, 3), "b05": round(b05, 3), "s3": round(s3, 3), "peak": round(max(w), 3)}


def score_items(items: list[dict], p: list[float], fps: int = 25, cuts=(), tail_end: float | None = None) -> tuple[list[dict], dict]:
    """Per item: the four perception numbers inside its window and the verdict against its thresholds.  An item may carry f0 / f1 / window (frames, sidecar) or t / end (seconds).
    `tail_end`: seconds up to which an impact with `params.tail_hold_s` is judged (the end of the clip incl. its freeze tail); default = the last frame."""
    n = len(p)
    spans = []
    for it in items:
        t = float(it["t"]) if it.get("t") is not None else (it.get("f0") or 0) / float(fps)
        end = float(it.get("end") if it.get("end") is not None else t)
        win = it.get("window") or [it.get("f0"), it.get("f1")]
        w_end = (float(win[1]) / fps) if win and win[1] is not None else end
        hi_t = max(t + WIN_POST_S, w_end, end)
        if float((it.get("params") or {}).get("tail_hold_s") or 0.0) > 0:
            hi_t = (tail_end if tail_end is not None else n / float(fps))
        lo = max(0, int(round((t - WIN_PRE_S) * fps)))
        hi = min(n - 1, int(round(hi_t * fps)))
        spans.append((t, lo, hi))
    noise = noise_floor(p, [(lo, hi) for _, lo, hi in spans if hi >= lo])
    level = max(1.0, 3.0 * noise["p_median"])
    noise["level"] = round(level, 3)
    cuts = [float(c) for c in (cuts or [])]
    rows = []
    for it, (t, lo, hi) in zip(items, spans):
        if str(it.get("weight") or "") in SKIP_WEIGHTS or hi < lo:
            rows.append({"id": it.get("id"), "preset": it.get("preset"), "t": it.get("t", t), "visible": None, "skipped": "ambient / outside the measured frames", "pinned": bool(it.get("pinned")),
                         "intensity": it.get("intensity"), "beat_role": it.get("beat_role"), "level": level_of(it), "metric": "p", "score": None, "need": None})
            continue
        m = window_metrics(p[lo:hi + 1], fps, level)
        th = thresholds_for(it)
        fails = [k for k, v in th.items() if m[k] < v - 1e-9]
        rows.append({"id": it.get("id"), "preset": it.get("preset"), "t": it.get("t", t), "f0": lo, "f1": hi, "metric": "p", "score": m["peak"], "need": round(level, 3),
                     **{k: m[k] for k in THRESH}, "needs": th, "failed": fails, "visible": not fails, "level": level_of(it), "mandatory": level_of(it) == "hard",
                     "pinned": bool(it.get("pinned")), "intensity": it.get("intensity"), "beat_role": it.get("beat_role"),
                     "onset_at_cut": any(abs(t - c) < CUT_CLEAR_S - 1e-9 for c in cuts),
                     **({"dropped_reason": "not_visible"} if fails and level_of(it) != "hard" else {})})
    return rows, noise


def verdict(rows: list[dict]) -> dict:
    """ok = every MANDATORY effect passes its four thresholds (HARD).  Optional effects that fail are listed (`warn_fail`, `dropped_reason: not_visible`) but never fail the clip."""
    meas = [r for r in rows if r.get("visible") is not None]
    vis = sum(1 for r in meas if r["visible"])
    hard = [r for r in meas if r.get("level") == "hard"]
    return {"ok": all(r["visible"] for r in hard), "n": len(meas), "n_visible": vis, "share": round(vis / len(meas), 3) if meas else 1.0,
            "n_mandatory": len(hard), "hard_fail": [r for r in hard if not r["visible"]], "warn_fail": [r for r in meas if r.get("level") != "hard" and not r["visible"]],
            "hidden": [r for r in meas if not r["visible"]], "min_share": None}


# ----------------------------------------------------------------------------------------------------------------------------- reference graph
def _parse_stmt(st: str):
    """(inputs, outputs) labels of one filter statement."""
    m = re.match(r"^((?:\[[^\]]+\])*)", st.strip())
    ins = re.findall(r"\[([^\]]+)\]", m.group(1)) if m else []
    tail = re.search(r"((?:\[[^\]]+\])+)\s*$", st.strip())
    outs = re.findall(r"\[([^\]]+)\]", tail.group(1)) if tail else []
    return ins, outs


def strip_graph(graph: str, side: dict) -> str:
    """The graph without the VFX block (statements whose outputs are all `fx*` / `vx`), readers of [vx] back on the block's input, the plain title statements restored."""
    lab = str(side.get("label_in") or "vz")
    keep = []
    for st in graph.split(GSEP):
        _i, outs = _parse_stmt(st)
        if outs and all(o.startswith("fx") or o == "vx" for o in outs):
            continue
        keep.append(st.replace("[vx]", f"[{lab}]"))
    gl = keep
    orig = (side.get("title") or {}).get("orig")
    if orig and len(orig) == 2:
        hi = next((i for i, ln in enumerate(gl) if ln.rstrip().endswith("[hk]") and re.match(r"^\[\d+:v\]", ln)), None)
        oi = next((i for i, ln in enumerate(gl) if "[hk]overlay=" in ln), None)
        if hi is not None and oi is not None:
            gl[hi], gl[oi] = orig[0], orig[1].replace("[vx]", f"[{lab}]")
    return GSEP.join(gl)


def dangling_outputs(graph: str) -> list[str]:
    produced, used = [], set()
    for st in graph.split(GSEP):
        ins, outs = _parse_stmt(st)
        used.update(ins)
        produced.extend(outs)
    return [o for o in produced if o not in used]


def strip_ass(text: str, tags: list[str]) -> str:
    """ASS text without the kinetic override strings the VFX pass added."""
    for t in {t for t in tags if t}:
        text = text.replace(t, "")
    return text


def remove_input_groups(args: list[str], n: int) -> list[str]:
    from .engine import _remove_input_groups
    return _remove_input_groups(args, n)


def reference_command(render_dir, slug: str, *, w: int = W_REF, h: int = H_REF) -> dict:
    d = Path(render_dir).resolve()
    tl, fx, gr = d / f"{slug}-timeline.json", d / f"{slug}-vfx.json", d / f"{slug}-filter.txt"
    if not (tl.is_file() and fx.is_file() and gr.is_file()):
        raise RefError("timeline / sidecar / filter file missing (render older than the VFX pipeline)")
    tj, side = json.loads(tl.read_text(encoding="utf-8")), json.loads(fx.read_text(encoding="utf-8"))
    args = tj.get("args")
    if not args:
        raise RefError("timeline.json has no ffmpeg arguments")
    graph = strip_graph(gr.read_text(encoding="utf-8"), side)
    args = remove_input_groups(args, int(side.get("n_inputs") or 0))
    dang = dangling_outputs(graph)
    vlabels = [o for o in dang if not o.startswith("a")]
    if len(vlabels) != 1:
        raise RefError(f"cannot find the video output of the graph (dangling: {dang})")
    label = vlabels[0]
    ass_src = d / f"{slug}.ass"
    ass_ref = None
    tags = [a.get("tag") for a in side.get("ass") or []]
    chain = ""
    if ass_src.is_file():
        ass_ref = d / "work" / f"{slug}-vfxref.ass"
        ass_ref.parent.mkdir(parents=True, exist_ok=True)
        ass_ref.write_text(strip_ass(ass_src.read_text(encoding="utf-8"), tags), encoding="utf-8")
        flt = tj.get("ass_filter") or f"ass={ass_src.name}"
        flt = flt.replace(ass_src.name, ass_ref.name) if ass_src.name in flt else flt
        chain = f"{flt},"
    if ass_ref is not None and "ass=" in graph and ass_src.name in graph:        # captions burned inside the graph (the pipeline's burn_later = False): point them at the reference file
        graph = graph.replace(ass_src.name, ass_ref.name)
        chain = ""
    graph = graph + f";\n[{label}]{chain}scale={w}:{h}:flags=area,format=rgb24[vref]"
    return {"args": args, "graph": graph, "label": "vref", "ass_ref": str(ass_ref) if ass_ref else None, "extra_out": [o for o in dang if o.startswith("a")],
            "cwd": str(ass_ref.parent if ass_ref else d), "out_final": float(tj.get("out_final") or tj.get("out_total") or 0.0), "fps": int(tj.get("fps") or 25)}


# ----------------------------------------------------------------------------------------------------------------------------- I/O
def _read_exact(f, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = f.read(n - len(buf))
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


def measure(render_dir, slug: str, final_video=None, items: list[dict] | None = None, *, timeout_s: float = 900.0, log=None) -> dict:
    """Run the reference render and the final decode side by side.  Returns {"ok", "rows", "noise", "verdict", "series", "error"}; never raises."""
    import numpy as np
    d = Path(render_dir).resolve()
    try:
        side = json.loads((d / f"{slug}-vfx.json").read_text(encoding="utf-8"))
        items = items if items is not None else side.get("items") or []
        if not items:
            return {"ok": True, "rows": [], "noise": {}, "verdict": verdict([]), "skipped": "no items"}
        ref = reference_command(d, slug)
    except (RefError, OSError, ValueError) as exc:
        return {"ok": None, "error": f"{type(exc).__name__}: {exc}", "rows": [], "skipped": "reference graph unavailable"}
    final_video = Path(final_video or (d / f"{slug}-vertical.mp4"))
    script = d / "work" / f"{slug}-vfxref-filter.txt"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text(ref["graph"], encoding="utf-8")
    dur = ref["out_final"]
    cmd = list(ref["args"]) + ["-filter_complex_script", str(script), "-map", f"[{ref['label']}]", "-t", f"{dur:.3f}", "-r", str(ref["fps"]), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    for lab in ref["extra_out"]:
        cmd += ["-map", f"[{lab}]", "-f", "null", "-"]
    fin = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(final_video), "-an", "-vf", f"scale={W_REF}:{H_REF}:flags=area,fps={ref['fps']}", "-t", f"{dur:.3f}",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    nb = W_REF * H_REF * 3
    tone, struct = [], []
    p1 = p2 = None
    try:
        p1 = subprocess.Popen(cmd, cwd=ref["cwd"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        p2 = subprocess.Popen(fin, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        while True:
            a, b = _read_exact(p1.stdout, nb), _read_exact(p2.stdout, nb)
            if len(a) < nb or len(b) < nb:
                break
            tn, st = frame_metrics(np.frombuffer(a, np.uint8).reshape(H_REF, W_REF, 3), np.frombuffer(b, np.uint8).reshape(H_REF, W_REF, 3))
            tone.append(tn)
            struct.append(st)
        for p in (p1, p2):
            p.stdout.close()
        p1.wait(timeout=60)
        p2.wait(timeout=60)
    except Exception as exc:  # noqa: BLE001
        for p in (p1, p2):
            if p is not None and p.poll() is None:
                p.kill()
        return {"ok": None, "error": f"{type(exc).__name__}: {exc}", "rows": [], "skipped": "reference render failed"}
    if len(tone) < 5:
        return {"ok": None, "error": f"reference render gave {len(tone)} frames (ffmpeg code {p1.returncode})", "rows": [], "skipped": "reference render failed"}
    p = [p_of(a, b) for a, b in zip(tone, struct)]
    cuts = (side.get("scene") or {}).get("cut_times") or []
    rows, noise = score_items(items, p, ref["fps"], cuts=cuts, tail_end=len(p) / float(ref["fps"]))
    return {"ok": True, "rows": rows, "noise": noise, "verdict": verdict(rows), "frames": len(p),
            "series": {"p": [round(v, 4) for v in p], "tone": [round(v, 3) for v in tone], "struct": [round(v, 5) for v in struct]}}
