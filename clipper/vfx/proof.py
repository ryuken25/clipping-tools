"""Proof for the user (VFX wajib section 5): a contact sheet with a before / after frame pair at every effect, and 3 s cuts around the word slam and the final impact.

    python -m vfx.proof <render dir> <slug> [--video FINAL.mp4] [--out DIR ...]

Writes `vfx_sheet.jpg`, `slam_3s.mp4` and `impact_3s.mp4` into the render directory (and copies them to every --out).  "Before" = the frame of the SAME graph rendered without the
effect block (vfx.visible.reference_command), "after" = the frame of the final file, both at the moment the effect differs most from the reference, labelled with time and preset.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from . import visible as VIS

PAIR_W, PAIR_H = VIS.W_REF, VIS.H_REF


def render_reference_video(render_dir, slug: str, out_mp4: Path) -> Path:
    """The no-effects reference as a small mp4 (same 270x480 scale as the measurement), CPU."""
    ref = VIS.reference_command(render_dir, slug)
    d = Path(render_dir).resolve()
    script = d / "work" / f"{slug}-vfxref-filter.txt"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text(ref["graph"], encoding="utf-8")
    cmd = list(ref["args"]) + ["-filter_complex_script", str(script), "-map", f"[{ref['label']}]", "-t", f"{ref['out_final']:.3f}", "-r", str(ref["fps"]),
                               "-c:v", "libx264", "-preset", "veryfast", "-crf", "14", "-pix_fmt", "yuv420p", str(out_mp4)]
    for lab in ref["extra_out"]:
        cmd += ["-map", f"[{lab}]", "-f", "null", "-"]
    subprocess.run(cmd, cwd=ref["cwd"], check=True, capture_output=True)
    return out_mp4


def _frame(video: Path, t: float, out_png: Path, w: int = PAIR_W, h: int = PAIR_H) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{max(0.0, t):.3f}", "-i", str(video), "-frames:v", "1", "-vf", f"scale={w}:{h}:flags=area", str(out_png)], check=True)


def peak_time(row: dict, series: dict | None, fps: int = 25) -> float:
    """Frame (seconds) with the strongest difference of the effect's own metric inside its window."""
    f0, f1 = int(row["f0"]), int(row["f1"])
    ser = (series or {}).get(row.get("metric")) or []
    lo, hi = max(0, f0 - 1), min(len(ser) - 1, f1 + 1) if ser else f1
    if ser and hi >= lo:
        k = max(range(lo, hi + 1), key=lambda i: ser[i])
        return k / fps
    return (f0 + f1) / 2 / fps


def make_sheet(render_dir, slug: str, final_video: Path, out_jpg: Path, rows: list[dict], series: dict | None, fps: int = 25) -> Path:
    from PIL import Image, ImageDraw
    d = Path(render_dir).resolve()
    tmp = d / "work" / "proof"
    tmp.mkdir(parents=True, exist_ok=True)
    ref_mp4 = render_reference_video(d, slug, tmp / "ref_small.mp4")
    cells = []
    for k, r in enumerate(rows):
        t = peak_time(r, series, fps)
        a, b = tmp / f"b{k}.png", tmp / f"a{k}.png"
        _frame(ref_mp4, t, a)
        _frame(final_video, t, b)
        cells.append((r, t, Image.open(a).convert("RGB"), Image.open(b).convert("RGB")))
    cols = 3
    n_rows = (len(cells) + cols - 1) // cols
    cw, ch, head = PAIR_W * 2 + 12, PAIR_H + 44, 8
    sheet = Image.new("RGB", (cols * cw + head, n_rows * ch + head), (18, 18, 22))
    dr = ImageDraw.Draw(sheet)
    for k, (r, t, im_a, im_b) in enumerate(cells):
        x, y = head + (k % cols) * cw, head + (k // cols) * ch
        sheet.paste(im_a, (x, y + 36))
        sheet.paste(im_b, (x + PAIR_W + 4, y + 36))
        mark = "TERLIHAT" if r.get("visible") else "TIDAK TERLIHAT"
        dr.text((x + 2, y + 2), f"{t:5.2f}s  {r['preset']}  int {r.get('intensity')}  {'PINNED' if r.get('pinned') else ''}", fill=(255, 235, 120))
        num_ = (f"terlihat {r.get('vis_s')} dtk  presence {r.get('presence')}  b05 {r.get('b05')}  s3 {r.get('s3')}" if r.get("vis_s") is not None
                else f"skor {r.get('score')} / butuh {r.get('need')} ({r.get('metric')})")
        dr.text((x + 2, y + 18), f"{num_}  {mark}", fill=(130, 255, 160) if r.get("visible") else (255, 110, 110))
        dr.text((x + 2, y + 36 + 2), "TANPA EFEK", fill=(255, 255, 255))
        dr.text((x + PAIR_W + 6, y + 36 + 2), "DENGAN EFEK", fill=(255, 255, 255))
    sheet.save(out_jpg, quality=88)
    return out_jpg


def cut_3s(final_video: Path, center_t: float, out_mp4: Path, total: float, lead: float = 1.0, length: float = 3.0) -> Path:
    t0 = max(0.0, min(center_t - lead, max(0.0, total - length)))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t0:.3f}", "-i", str(final_video), "-t", f"{length:.3f}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", str(out_mp4)], check=True)
    return out_mp4


def run(render_dir, slug: str, final_video=None, outs=()) -> dict:
    d = Path(render_dir).resolve()
    final_video = Path(final_video or (d / f"{slug}-vertical.mp4"))
    m = VIS.measure(d, slug, final_video=final_video)
    if not m.get("rows"):
        raise SystemExit(f"nothing to show: {m.get('error') or m.get('skipped')}")
    side = json.loads((d / f"{slug}-vfx.json").read_text(encoding="utf-8"))
    total = float(json.loads((d / f"{slug}-timeline.json").read_text(encoding="utf-8")).get("out_final") or 0.0)
    made = {"vfx_sheet.jpg": make_sheet(d, slug, final_video, d / "vfx_sheet.jpg", m["rows"], m.get("series"))}
    items = side.get("items") or []
    slam = next((i for i in items if i.get("preset") == "word_slam"), None) or (items[0] if items else None)
    imps = [i for i in items if i.get("preset") == "impact_flash"]
    imp = max(imps, key=lambda i: float(i["t"])) if imps else None
    if slam is not None:
        made["slam_3s.mp4"] = cut_3s(final_video, float(slam["t"]), d / "slam_3s.mp4", total, lead=0.0)
    if imp is not None:
        made["impact_3s.mp4"] = cut_3s(final_video, float(imp["t"]), d / "impact_3s.mp4", total, lead=1.0)
    for o in outs:
        o = Path(o)
        o.mkdir(parents=True, exist_ok=True)
        for name, p in made.items():
            shutil.copy2(p, o / name)
    return {"made": {k: str(v) for k, v in made.items()}, "rows": m["rows"], "verdict": m["verdict"], "noise": m.get("noise")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="VFX proof: sheet + 3 s cuts")
    ap.add_argument("render_dir")
    ap.add_argument("slug")
    ap.add_argument("--video")
    ap.add_argument("--out", action="append", default=[])
    a = ap.parse_args(argv)
    res = run(a.render_dir, a.slug, a.video, a.out)
    print(json.dumps({"made": res["made"], "verdict": res["verdict"]}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
