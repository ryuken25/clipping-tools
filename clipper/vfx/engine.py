"""VFX engine: effect items -> ONE filter block between the video chain and the brand overlay (design sections 1-3).

    build_chain(items, scene, W=, H=, label_in=, uid=, n0=, work=)  -> (lines, inputs, label_out, report)
    strip_block(graph_text, args, sidecar)                         -> (graph_text, args)    remove a rendered block (edit replay)
    substitute_inputs(line, first_input)                           -> line with {IN<k>} -> first_input + k
    title_lines(n_in, label_in, title, hook_info)                  -> the word-slam version of the hook title lines
    title_rewrite(graph_text, title, hook_meta)                    -> graph with the hook lines replaced (edit replay)

Order inside the block: retime -> ONE geom stage (scale eval=frame + crop, all zoom / shake / whip terms summed) -> pixel -> ambient -> overlay.
Extra inputs (PNG / PNG sequences) are returned separately and must be appended LAST to the ffmpeg arguments: statements refer to them as
`{IN0}`, `{IN1}`... and the caller substitutes the real indices, so a block can be dropped and rebuilt without renumbering any other input.

Hard rules (violations raise VfxChainError instead of producing a graph that segfaults or silently changes pixels):
  * a blur (gblur / boxblur / avgblur) never follows a `scale eval=frame` whose size is not restored by a crop (ffmpeg segfaults, rc 139);
  * every VFX `overlay` uses `format=yuv420` (format=auto turns the main picture into gbrap and changes pixels outside the effect window);
  * no `vignette eval=frame` (80 ms per frame) and no `gradients` source (slow, red edge artefact).
"""
from __future__ import annotations

import re
from pathlib import Path

from . import effects as _effects
from . import presets as _presets
from .context import FxCtx, FxOut
from .timeline import FPS, en, frame, num, snap

GSEP = ";\n"
STAGES = ("retime", "geom", "pixel", "ambient", "overlay")
BLURS = ("gblur", "boxblur", "avgblur")
_IN = re.compile(r"\{IN(\d+)\}")
_PLACE = "@IN@"


class VfxChainError(ValueError):
    """A VFX chain that would break ffmpeg or the pixels outside the effect windows."""


# ----------------------------------------------------------------------------------------------------------------------------- graph text helpers
def substitute_inputs(line: str, first_input: int) -> str:
    """`{IN<k>}` -> `first_input + k`."""
    return _IN.sub(lambda m: str(first_input + int(m.group(1))), line)


def assert_no_placeholders(text: str) -> None:
    if "{IN" in text:
        raise VfxChainError("unsubstituted {IN<k>} placeholder left in the filter graph")


def _split_statements(text: str) -> tuple[list[str], str]:
    """Split a filter graph on ';' outside quotes.  Returns (statements, separator that was used)."""
    out, cur, q = [], [], False
    for ch in text:
        if ch == "'":
            q = not q
        if ch == ";" and not q:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    out.append("".join(cur))
    sep = GSEP if GSEP in text else ";"
    return [s.strip("\n") for s in out if s.strip()], sep


def _split_filters(chain: str) -> list[str]:
    """Split a filter chain on ',' outside quotes."""
    out, cur, q = [], [], False
    for ch in chain:
        if ch == "'":
            q = not q
        if ch == "," and not q:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    out.append("".join(cur))
    return out


_LAB = re.compile(r"\[([^\[\]]+)\]")


def _parse(stmt: str) -> tuple[list[str], str, list[str]]:
    """(input labels, chain text, output labels) of one statement."""
    s = stmt.strip()
    ins: list[str] = []
    while True:
        m = re.match(r"\s*\[([^\[\]]+)\]", s)
        if not m:
            break
        ins.append(m.group(1))
        s = s[m.end():]
    outs: list[str] = []
    while True:
        m = re.search(r"\[([^\[\]]+)\]\s*$", s)
        if not m:
            break
        outs.insert(0, m.group(1))
        s = s[:m.start()]
    return ins, s, outs


def validate_lines(lines: list[str], tainted: set[str] | None = None) -> None:
    """Order / pixel rules (module docstring).  Raises VfxChainError.  `tainted` = labels whose size may vary per frame (updated in place)."""
    tainted = tainted if tainted is not None else set()
    for stmt in lines:
        ins, chain, outs = _parse(stmt)
        varying = any(i in tainted for i in ins)
        for f in _split_filters(chain):
            name = f.split("=", 1)[0].strip()
            if name in BLURS and varying:
                raise VfxChainError(f"{name} after a size-changing 'scale eval=frame' (ffmpeg segfault): put the blur BEFORE the scale -> {stmt[:120]}")
            if name == "scale" and "eval=frame" in f:
                varying = True
            elif name == "crop":
                varying = False
            elif name == "overlay" and "format=yuv420" not in f:
                raise VfxChainError(f"VFX overlay without format=yuv420 changes the picture outside its window -> {stmt[:120]}")
            elif name == "vignette" and "eval=frame" in f:
                raise VfxChainError("vignette eval=frame is ~80 ms per frame: use eval=init or a mask picture")
            elif name == "gradients":
                raise VfxChainError("the gradients source is slow at 1080x1920 and leaves a red edge: use a procedural PNG")
        if varying:
            tainted.update(outs)


# ----------------------------------------------------------------------------------------------------------------------------- geometry
def geom_stage(lab_in: str, lab_out: str, z: list[str], dx: list[str], dy: list[str], W: int, H: int, ay: float = 0.46) -> list[str]:
    """ONE scale(eval=frame) + crop for every geometric effect: Z(t) = 1 + sum(z), DX / DY = pixel offsets.  Every term is 0 outside its window,
    so there Z = 1, the scale keeps the size and the frame passes through untouched (md5-identical, verified in the lab)."""
    Z = "1" + "".join(f"+({t})" for t in z)
    DX = "+".join(f"({t})" for t in dx) if dx else "0"
    DY = "+".join(f"({t})" for t in dy) if dy else "0"
    return [f"[{lab_in}]scale=w='trunc({W}*({Z})/2)*2':h='trunc({H}*({Z})/2)*2':eval=frame:flags=bicubic,"
            f"crop={W}:{H}:x='clip((iw-{W})/2+({DX}),0,iw-{W})':y='clip((ih-{H})*{num(ay)}+({DY}),0,ih-{H})'[{lab_out}]"]


def face_at(scene: dict | None, t: float) -> dict | None:
    """{"cx","cy","h"} (output px) of the face at output time t from scene["face"] or scene["piece_geo"][].fbox, else None."""
    if not scene:
        return None
    if isinstance(scene.get("face"), dict):
        return scene["face"]
    for g in scene.get("piece_geo") or []:
        fb = g.get("fbox")
        if fb and g.get("t0", 0) - 1e-6 <= t < g.get("t1", 1e9):
            return {"cx": (fb[0] + fb[2]) / 2, "cy": (fb[1] + fb[3]) / 2, "h": fb[3] - fb[1]}
    return None


# ----------------------------------------------------------------------------------------------------------------------------- build_chain
def _clean_uid(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def _resolve(it: dict, k: int, uid: str, W: int, H: int, fps: int, n0: int, work, scene, report_rej: list, ay: float = 0.46) -> tuple[FxCtx, object, dict] | None:
    pid = _presets.canonical(it.get("preset"))
    preset = _presets.get(pid)
    if preset is None:
        report_rej.append({"id": it.get("id"), "preset": it.get("preset"), "why": "unknown_preset"})
        return None
    i = min(3, max(1, int(it.get("intensity") or 2)))
    params = _presets.resolve_params(preset, i, it.get("params"))
    t0 = snap(float(it["t"]), fps)
    if it.get("end") is not None:
        end = float(it["end"])
    elif it.get("dur") is not None:
        end = t0 + float(it["dur"])
    elif params.get("dur_s") is not None:
        end = t0 + float(params["dur_s"])
    else:
        end = t0 + float(preset["duration_s"])
    t1 = max(snap(end, fps), t0 + 1.0 / fps)
    face = it.get("face") or face_at(scene, t0)
    ctx = FxCtx(fps=fps, W=W, H=H, t0=t0, t1=t1, intensity=i, params=params, label_in=_PLACE, uid=f"{uid}i{k}", n0=n0, face=face,
                work=Path(work) if work else None, scale=W / 1080.0, scene=scene, preset_id=preset["id"], ay=float(ay))
    return ctx, _effects.get(preset["effect"]), preset


def build_chain(items, scene=None, *, W: int, H: int, label_in: str, uid: str = "", n0: int = 0, work=None, ay: float = 0.46,
                fps: int = FPS, out_label: str | None = None) -> tuple[list[str], list[list[str]], str, dict]:
    """items: [{"t", "preset", "intensity"?, "end"|"dur"?, "params"?, "face"?, "id"?, ...}] (output seconds).  Returns (lines, inputs, label_out, report).

    `inputs` is a list of ffmpeg argument lists (one per extra input); statements refer to input k of the list as `{IN<k>}` (see module docstring).
    No effect lines -> ([], [], label_in, report) and the caller keeps its graph as it is.  report: {"items": [...], "title", "ass", "rejected", "label_in",
    "label_out", "geom_stages", "n_inputs"}.  Unknown presets are rejected into report["rejected"], never silently dropped and never raised."""
    uid = _clean_uid(uid)
    report: dict = {"items": [], "title": None, "ass": [], "rejected": [], "label_in": label_in, "label_out": label_in, "geom_stages": 0, "n_inputs": 0}
    pieces: list[tuple[FxOut, dict]] = []
    seq = sorted([dict(i) for i in (items or [])], key=lambda x: (float(x.get("t", 0)), str(x.get("preset"))))
    for k, it in enumerate(seq):
        r = _resolve(it, k, uid, W, H, fps, n0, work, scene, report["rejected"], ay)
        if r is None:
            continue
        ctx, mod, preset = r
        out = mod.build(ctx)
        rep = {**{x: v for x, v in it.items() if x not in ("params",)}, "preset": preset["id"], "intensity": ctx.intensity, "t": ctx.t0, "end": ctx.t1,
               "f0": ctx.f0, "f1": ctx.f1, "weight": preset["weight"], "flash": bool(out.meta.get("flash")), "scale_dz": float(out.meta.get("scale_dz", 0.0)),
               "window": list(out.meta.get("window") or [ctx.f0, ctx.f1]), "params": it.get("params") or {}, "face": ctx.face,
               "assets": [a for piece in [out] + out.also for a in piece.meta.get("assets", [])],
               "footprint": next((p.meta["footprint"] for p in [out] + out.also if p.meta.get("footprint")), None),
               "info": next((p.meta["info"] for p in [out] + out.also if p.meta.get("info")), {})}      # KUALITAS WP6: layers the effect dropped (stamp_no_room), stamp text / box, tail hold
        if out.title:
            report["title"] = {**out.title, "item": it.get("id")}
        if out.ass:
            report["ass"].append({**out.ass, "item": it.get("id")})
        report["items"].append(rep)
        for pc in [out] + out.also:
            pieces.append((pc, rep))

    order = {s: n for n, s in enumerate(STAGES)}
    cur = label_in
    lines: list[str] = []
    inputs: list[list[str]] = []

    def emit(piece: FxOut) -> None:
        nonlocal cur
        if not piece.lines:
            return
        k0 = len(inputs)
        inputs.extend([list(a) for a in piece.inputs])
        for ln in piece.lines:
            ln = ln.replace(f"[{_PLACE}]", f"[{cur}]")
            ln = _IN.sub(lambda m: "{IN%d}" % (k0 + int(m.group(1))), ln)
            lines.append(ln)
        cur = piece.label_out

    for pc, _ in pieces:
        if pc.stage == "retime":
            emit(pc)
    gz = [t for pc, _ in pieces if pc.geom for t in pc.geom.z]
    gx = [t for pc, _ in pieces if pc.geom for t in pc.geom.dx]
    gy = [t for pc, _ in pieces if pc.geom for t in pc.geom.dy]
    if gz or gx or gy:
        g_out = f"fx{uid}g"
        lines += geom_stage(cur, g_out, gz, gx, gy, W, H, ay)
        cur = g_out
        report["geom_stages"] = 1
    for stage in ("pixel", "ambient", "overlay"):
        for pc, _ in pieces:
            if pc.stage == stage:
                emit(pc)
    if lines:
        final = out_label or (f"fx{uid}out" if uid.startswith("w") else "vx")
        lines.append(f"[{cur}]null[{final}]")
        cur = final
    else:
        inputs = []
    validate_lines(lines)
    used = {int(m.group(1)) for ln in lines for m in _IN.finditer(ln)}
    if used != set(range(len(inputs))):
        raise VfxChainError(f"input placeholders {sorted(used)} do not match {len(inputs)} extra inputs")
    report["label_out"] = cur
    report["n_inputs"] = len(inputs)
    return lines, inputs, cur, report


# ----------------------------------------------------------------------------------------------------------------------------- strip / replay
def _remove_input_groups(args: list[str], n: int) -> list[str]:
    """Drop the last `n` input groups (options + `-i path`) of an ffmpeg argument list."""
    if n <= 0:
        return list(args)
    pos = [i for i, a in enumerate(args) if a == "-i"]
    if len(pos) < n:
        raise VfxChainError(f"sidecar says {n} VFX inputs but the arguments hold only {len(pos)} inputs")
    keep_to = pos[-n - 1] + 2 if len(pos) > n else 0          # end of the last input group that stays
    tail = args[pos[-1] + 2:]                                 # whatever follows the last input (kept)
    head = list(args[:keep_to])
    return head + list(tail)


def strip_block(graph_text: str, args: list[str], sidecar: dict | None) -> tuple[str, list[str]]:
    """Remove a rendered VFX block: statements whose output label starts with `fx` or is `vx`, and the `sidecar["n_inputs"]` last input groups.
    Consumers of `[vx]` are pointed back to `sidecar["label_in"]`.  No sidecar (render without VFX) -> the graph as it is."""
    if not sidecar:
        return graph_text, list(args)
    stmts, sep = _split_statements(graph_text)
    label_in = str(sidecar.get("label_in") or "vz")
    keep: list[str] = []
    for s in stmts:
        _, _, outs = _parse(s)
        if outs and all(o.startswith("fx") or o == "vx" for o in outs):
            continue
        keep.append(s.replace("[vx]", f"[{label_in}]"))
    return sep.join(keep), _remove_input_groups(args, int(sidecar.get("n_inputs") or 0))


# ----------------------------------------------------------------------------------------------------------------------------- word slam title
def title_lines(n_in: int, label_in: str, title: dict, hook_info: dict | None = None, *, W: int = 1080, H: int = 1920,
                out_label: str = "vh", hk_label: str = "hk") -> list[str]:
    """Hook title with the word slam: `[n_in:v]` is the full-frame title picture (looped), `label_in` the video it is laid over, `out_label` the result.
    hook_info: {"cy": centre y of the title (output px), "enable": ffmpeg expression or None (the pipeline's own on-screen window)}.  The blur comes BEFORE
    the size-changing scale (design pitfall 2).  Overlay uses format=yuv420."""
    info = hook_info or {}
    t0, d = float(title["t0"]), max(0.05, float(title["dur"]))
    s0, os_ = float(title["s0"]), float(title.get("overshoot", 0.06))
    cy = float(info.get("cy", H * 0.17))
    p = f"clip((t-{num(t0)})/{num(d)},0,1)"
    s = f"(1+{num(s0 - 1)}*pow(1-{p},3)-{num(os_)}*sin(3.1416*{p}))"
    blur = float(title.get("blur", 0.0))
    pre = f"[{n_in}:v]format=rgba,setpts=PTS-STARTPTS+{num(t0)}/TB"
    if blur > 0:
        pre += f",gblur=sigma={num(blur, 1)}:enable='lt(t,{num(t0 + 0.12)})'"
    en_expr = info.get("enable")
    lines = [pre + f",scale=w='trunc({W}*{s}/2+0.001)*2':h='trunc({H}*{s}/2+0.001)*2':eval=frame[{hk_label}]",
             f"[{label_in}][{hk_label}]overlay=x='(W-w)/2':y='{num(cy, 1)}-{num(cy, 1)}*h/{H}':format=yuv420:eof_action=pass:shortest=1"
             + (f":enable='{en_expr}'" if en_expr else "") + f"[{out_label}]"]
    validate_lines(lines)
    return lines


def title_rewrite(graph_text: str, title: dict, hook_meta: dict | None = None, *, W: int = 1080, H: int = 1920) -> str:
    """Make the pipeline's `[N:v]...[hk]` + `[X][hk]overlay=...[Y]` title pair fit the word slam (edit replay and the pipeline call this one).  A graph without a title picture is
    returned unchanged.
      * title["mode"] == "seq" (KUALITAS WP6): the slam itself is drawn inside the VFX block from a picture sequence; here the title's own fade-in is removed and its overlay
        is enabled only from t0 + hold_s (the old enable window is kept: `gte(t,T)*(old)`), so the original title takes over on the very picture the sequence ends with.
      * otherwise (scale-only slam): the pair is replaced by `title_lines`; the enable window of the old overlay is kept."""
    stmts, sep = _split_statements(graph_text)
    hi = next((i for i, s in enumerate(stmts) if s.rstrip().endswith("[hk]") and re.match(r"^\[\d+:v\]", s)), None)
    oi = next((i for i, s in enumerate(stmts) if "[hk]overlay=" in s), None)
    if hi is None or oi is None:
        return graph_text
    if title.get("mode") == "seq":
        until = float(title["t0"]) + float(title.get("hold_s", 1.0))
        hk = re.sub(r"fade=t=in:[^,\[\]]*,?", "", stmts[hi])
        hk = hk.replace(",[hk]", "[hk]").replace(",setpts", ",setpts") if hk.rstrip().endswith(",[hk]") else hk
        ov = stmts[oi]
        m = re.search(r"enable='([^']*)'", ov)
        gate = f"gte(t,{num(until, 3)})"
        if m:
            ov = ov.replace(m.group(0), f"enable='{gate}*({m.group(1)})'", 1)
        else:
            ov = re.sub(r"(\[hk\]overlay=[^\[]*?)(\[[^\[\]]+\]\s*)$", lambda mm: f"{mm.group(1)}:enable='{gate}'{mm.group(2)}", ov, count=1)
        stmts[hi], stmts[oi] = hk, ov
        return sep.join(stmts)
    n_in = int(re.match(r"^\[(\d+):v\]", stmts[hi]).group(1))
    ins, _, outs = _parse(stmts[oi])
    m = re.search(r"enable='([^']*)'", stmts[oi])
    info = {"cy": (hook_meta or {}).get("cy") or (hook_meta or {}).get("center_y") or H * 0.17, "enable": m.group(1) if m else None}
    new = title_lines(n_in, ins[0], title, info, W=W, H=H, out_label=outs[-1])
    stmts[hi:hi + 1] = [new[0]]
    oi = next(i for i, s in enumerate(stmts) if "[hk]overlay=" in s)
    stmts[oi] = new[1]
    return sep.join(stmts)
