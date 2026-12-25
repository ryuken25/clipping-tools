"""Comic overlays: speed lines, halftone screen, burst panel (all procedural pictures).  Stage: overlay.

`params["kind"]`: "lines" (radial speed lines, a fresh set every 2 frames = a 12.5 fps picture sequence), "halftone" (dot screen, clean centre),
"burst" (spiky panel with an onomatopoeia that pops in over 0.12 s at an anchor that the selector found free of faces / captions / title).
Every overlay is `format=yuv420` (an RGBA overlay with format=auto converts the main picture to gbrap and changes pixels outside the window).
"""
from __future__ import annotations

from .. import assets
from ..context import FxCtx, FxOut
from ..timeline import FPS, en, num

STAGE = "overlay"


def build(ctx: FxCtx) -> FxOut:
    p = ctx.params
    kind = str(p.get("kind", "lines"))
    f0, f1 = ctx.f0, ctx.f1
    t0 = f0 / FPS
    dur = (f1 - f0) / FPS
    L = ctx.label
    face = ctx.face or {}
    cx, cy = float(face.get("cx", ctx.W / 2)), float(face.get("cy", ctx.H * 0.42))
    out = f"{L}o"
    lab = f"{L}c"
    meta = {"scale_dz": 0.0, "flash": False, "window": [f0, f1]}
    if kind == "lines":
        n_img = max(1, (f1 - f0 + 1) // 2)
        pat = assets.speed_lines(ctx.work, ctx.W, ctx.H, n_img, lines=int(p.get("lines", 70)), alpha=int(p.get("alpha", 170)), cx=cx, cy=cy)
        lines = [f"[{{IN0}}:v]format=rgba,setpts=PTS-STARTPTS+{num(t0)}/TB[{lab}]",
                 f"[{ctx.label_in}][{lab}]overlay=0:0:format=yuv420:eof_action=pass:enable='{en(f0, f1)}'[{out}]"]
        inputs = [["-framerate", "12.5", "-start_number", "0", "-i", pat]]
    elif kind == "halftone":
        png = assets.halftone(ctx.work, ctx.W, ctx.H, step=int(p.get("step", 18)), alpha=int(p.get("alpha", 60)), cy=cy)
        lines = [f"[{{IN0}}:v]format=rgba,setpts=PTS-STARTPTS+{num(t0)}/TB[{lab}]",
                 f"[{ctx.label_in}][{lab}]overlay=0:0:format=yuv420:eof_action=pass:enable='{en(f0, f1)}'[{out}]"]
        inputs = [["-loop", "1", "-framerate", str(FPS), "-t", num(dur + 0.2), "-i", png]]
        pat = png
    else:   # burst
        size = int(round(ctx.px(float(p.get("size", 520)))))
        texts = p.get("texts") or ["DUAR!"]
        text = str(p.get("text") or texts[f0 % len(texts)])
        pat = assets.burst(ctx.work, text, size)
        x, y = assets.anchor_xy(str(p.get("anchor") or "upper_right"), size, size, ctx.W, ctx.H, ctx.scene, ctx.face)
        bx, by = x + size / 2, y + size / 2
        meta["footprint"] = [round(x), round(y), round(x + size), round(y + size)]
        lines = [f"[{{IN0}}:v]format=rgba,setpts=PTS-STARTPTS+{num(t0)}/TB,"
                 f"scale=w='iw*(0.4+0.6*min(1,(t-{num(t0)})/0.12))':h=-1:eval=frame[{lab}]",
                 f"[{ctx.label_in}][{lab}]overlay=x='{num(bx, 1)}-w/2':y='{num(by, 1)}-h/2':format=yuv420:eof_action=pass:enable='{en(f0, f1)}'[{out}]"]
        inputs = [["-loop", "1", "-framerate", str(FPS), "-t", num(dur + 0.2), "-i", pat]]
    meta["assets"] = [pat]
    return FxOut(stage=STAGE, lines=lines, inputs=inputs, label_out=out, meta=meta)
