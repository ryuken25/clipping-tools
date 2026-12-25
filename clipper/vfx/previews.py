"""Preset previews for the editor picker: `vfx/previews/<id>.mp4` (270x480, h264 baseline, no audio) + `<id>.jpg` poster, plus `index.json`.

    python -m vfx.previews [--only id[,id]] [--src real|synthetic] [--force]

Each preset is rendered at intensity 2 on a 3 s source (a 540x960 cut of one of our own renders in `_src/podcast.mp4`, or a synthetic test card with a slow
zoom when no real source exists), through the SAME `engine.build_chain` the renders use, with a synthetic scene (face, caption box, title zone).  The work is
repeatable: a preset is only rendered again when the sha1 of its json (+ source + this module's version) changed, or with --force.

Differences from the design text (documented in CHANGES.md): the chain is rendered straight at 540x960 (the picker shows 270x480, so 1080x1920 would only cost
time), CPU libx264 without the GPU queue, and the kinetic preview emulates the ASS pop with a caption picture scaled by the same up / down numbers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import assets, engine, presets
from .timeline import FPS, num

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "previews"
SRC_DIR = OUT_DIR / "_src"
VERSION = 1
W, H = 540, 960
S = W / 1080.0
SRC_SECONDS = 3.0
SCENE = {"face": {"cx": W / 2, "cy": H * 0.427, "h": 0.2187 * H}, "title_zone": [160 * S, 430 * S], "captions": [{"t0": 0, "t1": 99, "box": [40 * S, 1300 * S, 1040 * S, 1500 * S]}]}
RENDERS = HERE.parent / "renders"


def _ffmpeg(args: list[str]) -> None:
    r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({r.returncode}): {r.stderr[-600:]}")


def ensure_sources(src: str = "real") -> Path:
    """Path of the preview source clip (3 s, 540x960, 25 fps).  `real` falls back to the synthetic card when no render is available."""
    SRC_DIR.mkdir(parents=True, exist_ok=True)
    real = SRC_DIR / "podcast.mp4"
    if src == "real":
        if not real.is_file():
            cand = sorted(RENDERS.glob("ac-oRWfLs1tISg-*/*-vertical.mp4")) or sorted(RENDERS.glob("*/*-vertical.mp4"))
            if cand:
                _ffmpeg(["-ss", "3", "-t", str(SRC_SECONDS), "-i", str(cand[0]), "-an", "-vf", f"scale={W}:{H}:flags=lanczos,fps={FPS}", "-c:v", "libx264", "-crf", "20",
                         "-preset", "veryfast", "-pix_fmt", "yuv420p", str(real)])
        if real.is_file():
            return real
    card = assets.test_card(SRC_DIR / "synthetic.png", W, H)
    syn = SRC_DIR / "synthetic.mp4"
    if not syn.is_file():
        _ffmpeg(["-loop", "1", "-framerate", str(FPS), "-t", str(SRC_SECONDS), "-i", str(card), "-vf", f"zoompan=z='1+0.0006*on':d=1:s={W}x{H}:fps={FPS}",
                 "-c:v", "libx264", "-crf", "20", "-preset", "veryfast", "-pix_fmt", "yuv420p", str(syn)])
    return syn


def item_for(preset: dict, seconds: float) -> dict:
    pv = preset["preview"]
    t = float(pv["t"])
    it = {"t": t, "preset": preset["id"], "intensity": 2, "id": "pv"}
    if pv.get("params"):                                         # e.g. the stamp text of the impact preview
        it["params"] = dict(pv["params"])
    if preset["weight"] == "ambient":
        it.update(t=0.0, end=seconds)
    elif preset["duration_s"] >= 2.5:      # long beat effects run to the end of the preview
        it["end"] = seconds
    return it


def _kinetic_lines(work: Path, preset: dict, label_in: str, n_in: int, t: float) -> list[str]:
    """Preview emulation of the ASS keyword pop: a caption-like word picture scaled by the same up / down numbers."""
    row = preset["intensity"]["2"]
    png, w, h = assets.word_card(work, W, H)
    up, dn, pk = row["up_ms"] / 1000.0, row["down_ms"] / 1000.0, row["peak"] / 100.0
    u = f"(t-{num(t)})"
    s = f"(1+{num(pk - 1)}*if(lt({u},{num(up)}),{u}/{num(up)},if(lt({u},{num(up + dn)}),1-({u}-{num(up)})/{num(dn)},0)))"
    return [f"[{n_in}:v]format=rgba[kw]", f"[kw]scale=w='trunc(iw*{s}/2)*2':h=-1:eval=frame[kw2]",
            f"[{label_in}][kw2]overlay=x='(W-w)/2':y='{num(H * 0.72)}-h/2':format=yuv420:eof_action=pass[vk]"], ["-loop", "1", "-framerate", str(FPS), "-t", num(SRC_SECONDS), "-i", png]


def render_one(preset: dict, src: Path, tmp: Path) -> tuple[Path, Path]:
    """Render one preview into OUT_DIR, return (mp4, jpg)."""
    pid = preset["id"]
    seconds = float(preset["preview"]["seconds"])
    work = tmp / "work"
    it = item_for(preset, seconds)
    title_png = assets.title_sample(work, W, H) if preset["effect"] == "word_slam" else None
    scene = dict(SCENE, **({"title_png": title_png} if title_png else {}))
    lines, vin, lab, rep = engine.build_chain([it], scene, W=W, H=H, label_in="pv", work=work)
    args = ["-i", str(src)]
    graph = [f"[0:v]scale={W}:{H},fps={FPS},format=yuv420p[pv]"]
    n_in = 1
    if rep["title"]:                                             # word slam: the sample title picture is input 1, the VFX inputs follow
        args += ["-loop", "1", "-framerate", str(FPS), "-t", num(SRC_SECONDS + 1), "-i", title_png or assets.title_sample(work, W, H)]
        n_in = 2
        first = n_in
        graph += [engine.substitute_inputs(ln, first) for ln in lines]
        if rep["title"].get("mode") == "seq":                    # the slam is drawn in the block from a picture sequence; the plain title takes over at t0 + 1 s
            plain = [f"[1:v]format=rgba,fade=t=in:st=0:d=0.25:alpha=1,setpts=PTS-STARTPTS[hk]", f"[{lab}][hk]overlay=0:0:format=auto:eof_action=pass:shortest=1[vh]"]
            graph += engine.title_rewrite(engine.GSEP.join(plain), rep["title"], {"cy": 330 * S}, W=W, H=H).split(engine.GSEP)
        else:
            graph += engine.title_lines(1, lab, rep["title"], {"cy": 330 * S}, W=W, H=H)
        lab = "vh"
    else:
        graph += [engine.substitute_inputs(ln, n_in) for ln in lines]
    for a in vin:
        args += a
    if preset["effect"] == "kinetic":
        kl, ka = _kinetic_lines(work, preset, lab, n_in + len(vin), it["t"])
        args += ka
        graph += kl
        lab = "vk"
    engine.assert_no_placeholders("\n".join(graph))
    graph.append(f"[{lab}]null[final]")
    gfile = tmp / f"g_{pid}.txt"
    gfile.write_text(engine.GSEP.join(graph), encoding="utf-8")
    full = tmp / f"full_{pid}.mkv"
    _ffmpeg([*args, "-filter_complex_script", str(gfile), "-map", "[final]", "-t", num(seconds), "-an", "-c:v", "ffv1", "-pix_fmt", "yuv420p", str(full)])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mp4, jpg = OUT_DIR / f"{pid}.mp4", OUT_DIR / f"{pid}.jpg"
    _ffmpeg(["-i", str(full), "-an", "-vf", "scale=270:480:flags=lanczos", "-c:v", "libx264", "-profile:v", "baseline", "-crf", "28", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(mp4)])
    _ffmpeg(["-ss", num(min(seconds - 0.1, float(preset["preview"]["t"]) + 0.08)), "-i", str(full), "-frames:v", "1", "-vf", "scale=270:480:flags=lanczos", "-q:v", "4", str(jpg)])
    return mp4, jpg


def _sha(preset_id: str, src: Path) -> str:
    raw = (presets.PRESET_DIR / f"{preset_id}.json").read_bytes()
    return hashlib.sha1(raw + src.name.encode() + str(VERSION).encode()).hexdigest()


def run(only: list[str] | None = None, src: str = "real", force: bool = False, log=print) -> dict:
    """Render every (or the chosen) preset whose sha1 changed.  Returns the index {id: {mp4, jpg, sha1, bytes}}.  One ffmpeg at a time."""
    source = ensure_sources(src)
    idx_path = OUT_DIR / "index.json"
    try:
        index = json.loads(idx_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        index = {}
    allp = presets.all_presets()
    for pid in sorted(allp):
        if only and pid not in only:
            continue
        sha = _sha(pid, source)
        old = index.get(pid) or {}
        if not force and old.get("sha1") == sha and (OUT_DIR / f"{pid}.mp4").is_file() and (OUT_DIR / f"{pid}.jpg").is_file():
            log(f"skip  {pid} (unchanged)")
            continue
        t0 = time.time()
        with tempfile.TemporaryDirectory(prefix="vfxprev_") as td:
            mp4, jpg = render_one(allp[pid], source, Path(td))
        index[pid] = {"mp4": mp4.name, "jpg": jpg.name, "sha1": sha, "bytes": mp4.stat().st_size, "jpg_bytes": jpg.stat().st_size, "src": source.name}
        log(f"made  {pid}: {mp4.stat().st_size / 1024:.0f} KB mp4 + {jpg.stat().st_size / 1024:.0f} KB jpg in {time.time() - t0:.1f}s")
    for stale in [k for k in index if k not in allp]:
        index.pop(stale)
    idx_path.write_text(json.dumps(index, indent=1, ensure_ascii=False), encoding="utf-8")
    return index


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Render the VFX preset previews")
    ap.add_argument("--only", default="", help="comma separated preset ids")
    ap.add_argument("--src", choices=("real", "synthetic"), default="real")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    idx = run([x for x in a.only.split(",") if x] or None, a.src, a.force)
    total = sum(v.get("bytes", 0) + v.get("jpg_bytes", 0) for v in idx.values())
    print(f"{len(idx)} previews, {total / 1024:.0f} KB in total ({OUT_DIR})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
