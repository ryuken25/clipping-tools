"""blink_check.py - objective detector for 'blink' artefacts in Clipping Tools renders.

    python blink_check.py <clip.mp4> [--ass file.ass] [--plan plan.json] [--start SRC_START] [--source source.mp4]
                          [--out DIR] [--tag name]

Checks (each finding = (time_s, type, severity, detail)):
  cadence      ffprobe frame timestamps: VFR, irregular steps, duplicate-frame pattern vs the source cadence (25 fps)
  spike        A-B-A frame pattern (one frame that differs from both neighbours which are equal) - full frame + regions
  flash        one-frame luminance / colour flash
  caption-gap  1-6 frame (<=300 ms) holes between consecutive ASS events, weak pop-in (scale < 95% / low alpha at frame 1)
  cut-wrong    (needs --plan + --start) for frames around every piece boundary and the clip start/end: which SOURCE frame and
               which crop each output frame came from; flags frames drawn from the wrong shot / with the wrong crop
  overlay-edge hook / sticker ending or starting in a single frame (no 2-3 frame ease), zoom first-frame scale jump
Writes <out>/<tag>_blink.json and <tag>_blink_strip.png (contact sheet of the suspicious frames: t-1, t, t+1).
Importable: run_check(mp4, ...) -> dict.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

SRC_FPS = 25.0
SEV = {"high": 3, "medium": 2, "low": 1}


def _probe_frames(mp4):
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "frame=best_effort_timestamp_time,pkt_duration_time", "-of", "csv=p=0", str(mp4)],
                       capture_output=True, text=True)
    ts = []
    for line in p.stdout.splitlines():
        a = line.split(",")[0]
        try:
            ts.append(float(a))
        except ValueError:
            pass
    return np.array(ts)


def _decode(mp4, w, h, start=None, dur=None, fmt="gray", extra=""):
    cmd = ["ffmpeg", "-v", "error"]
    if start is not None:
        cmd += ["-ss", f"{start:.3f}"]
    if dur is not None:
        cmd += ["-t", f"{dur:.3f}"]
    cmd += ["-i", str(mp4), "-an", "-vf", f"{extra}scale={w}:{h}:flags=area,format={fmt}", "-f", "rawvideo", "-"]
    p = subprocess.run(cmd, capture_output=True)
    ch = 3 if fmt == "rgb24" else 1
    a = np.frombuffer(p.stdout, np.uint8)
    n = a.size // (w * h * ch)
    return a[: n * w * h * ch].reshape((n, h, w) if ch == 1 else (n, h, w, 3))


def parse_ass(path):
    ev = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.startswith("Dialogue:"):
            continue
        f = line.split(",", 9)
        def ck(s):
            h, m, sec = s.split(":")
            return int(h) * 3600 + int(m) * 60 + float(sec)
        ev.append((ck(f[1]), ck(f[2]), f[9]))
    return sorted(ev)


def ass_findings(path, fps_out):
    out = []
    ev = parse_ass(path)
    # union of intervals
    merged = []
    for s, e, _ in ev:
        if merged and s <= merged[-1][1] + 1e-6:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    fr = 1.0 / fps_out
    for (a0, a1), (b0, b1) in zip(merged, merged[1:]):
        gap = b0 - a1
        if 0.004 < gap <= 0.30:
            frames = gap / fr
            sev = "high" if frames <= 6.5 else "medium"
            out.append((a1, "caption-gap", sev, f"{gap * 1000:.0f} ms empty ({frames:.1f} frames) between cards"))
    # pop-in strength: first-frame scale / alpha of the popping word
    pops = []
    for s, e, text in ev:
        m = re.search(r"\\fscx(\d+)\\fscy\d+\\t\(0,\d+,\\fscx100", text)
        if m:
            pops.append(int(m.group(1)))
    if pops:
        low = [p for p in pops if p < 92]
        if low:
            out.append((ev[0][0], "caption-pop", "medium", f"{len(low)}/{len(pops)} word pop-ins start at <=85-90% scale (flashy at 25-30 fps)"))
    alpha_start = [bool(re.search(r"\\alpha&H(?!00)[0-9A-F]{2}&\\t\(0", t)) for _, _, t in ev]
    return out, merged


def zoom_scale_series(frames_small, rows=(0.15, 0.52)):
    """Per consecutive-frame global scale estimate on the centre region; returns array len n-1 (1.0 = no zoom)."""
    n, h, w = frames_small.shape
    r0, r1 = int(rows[0] * h), int(rows[1] * h)
    scales = np.linspace(0.96, 1.04, 33)
    res = np.ones(n - 1)
    for i in range(n - 1):
        a = frames_small[i].astype(np.float32)
        b = frames_small[i + 1].astype(np.float32)
        if np.abs(a[r0:r1] - b[r0:r1]).mean() > 18:
            res[i] = np.nan  # a cut
            continue
        best, bs = 1e9, 1.0
        for s in scales:
            M = np.array([[s, 0, (1 - s) * w / 2], [0, s, (1 - s) * h * 0.46]], np.float32)
            wa = cv2.warpAffine(a, M, (w, h), flags=cv2.INTER_LINEAR)
            d = np.abs(wa[r0:r1, w // 8: -w // 8] - b[r0:r1, w // 8: -w // 8]).mean()
            if d < best:
                best, bs = d, s
        res[i] = bs
    return res


def run_check(mp4, ass=None, plan=None, start=None, source=None, outdir=None, tag=None, quiet=False):
    mp4 = Path(mp4)
    outdir = Path(outdir or mp4.parent)
    tag = tag or mp4.stem
    findings = []
    ts = _probe_frames(mp4)
    n = len(ts)
    dt = np.diff(ts)
    fps = 1.0 / np.median(dt) if n > 2 else 25.0
    # ---- cadence ----
    if n > 2:
        irregular = np.where(np.abs(dt - np.median(dt)) > 0.25 * np.median(dt))[0]
        if len(irregular) > 0:
            findings.append((float(ts[irregular[0]]), "vfr", "high", f"{len(irregular)} irregular frame intervals (first at {ts[irregular[0]]:.3f}s)"))
    ratio = fps / SRC_FPS
    # ---- decode the output ----
    W, H = 270, 480
    g = _decode(mp4, W, H, fmt="gray").astype(np.float32)
    nf = len(g)
    d1 = np.abs(np.diff(g, axis=0)).mean(axis=(1, 2)) if nf > 1 else np.zeros(0)
    # duplicates (static scenes are rare in a talking-head clip with a moving caption/zoom), compare picture rows 0.12-0.52
    rows = slice(int(0.12 * H), int(0.52 * H))
    d_pic = np.abs(np.diff(g[:, rows], axis=0)).mean(axis=(1, 2))
    med = np.median(d_pic)
    dups = np.where(d_pic < 0.06)[0] + 1   # exact repeats (a static scene differs by >0.1 from compression noise alone)
    if len(dups) and nf > 50:
        gaps = np.diff(dups)
        periodic = int((gaps == np.bincount(gaps).argmax()).sum()) if len(gaps) else 0
        mode = int(np.bincount(gaps).argmax()) if len(gaps) else 0
        if abs(ratio - 1.0) > 0.01 and len(dups) >= nf * 0.08 and mode in (5, 6):
            findings.append((float(dups[0] / fps), "cadence", "high",
                             f"{len(dups)} duplicated frames, repeating every {mode} frames: {SRC_FPS:g} fps source shown at {fps:.2f} fps (pulldown judder)"))
        elif len(dups) >= nf * 0.08:
            findings.append((float(dups[0] / fps), "cadence", "medium", f"{len(dups)} duplicated frames (period {mode})"))
    # ---- spikes (A-B-A) ----
    regions = {"full": (0.0, 1.0), "caption": (0.55, 0.78), "top": (0.0, 0.30), "bottom": (0.78, 1.0), "mid": (0.30, 0.55)}
    spikes = []
    for rname, (r0, r1) in regions.items():
        sl = slice(int(r0 * H), int(r1 * H))
        a = g[:, sl]
        dd = np.abs(np.diff(a, axis=0)).mean(axis=(1, 2))
        d2 = np.abs(a[2:] - a[:-2]).mean(axis=(1, 2))  # n-1 vs n+1
        base = np.median(dd) + 1e-3
        for i in range(1, nf - 1):
            x, y, z = dd[i - 1], dd[i], d2[i - 1]
            if min(x, y) > max(6.0, 4 * base) and z < 0.4 * min(x, y):
                sev = "high" if rname in ("full", "mid") else "medium"
                if rname == "caption":
                    sev = "high"
                spikes.append((i / fps, "spike", sev, f"{rname}: frame {i} differs from both neighbours ({x:.1f}/{y:.1f}) that agree ({z:.1f})"))
    # merge spikes at same frame across regions
    seen = {}
    for sp in spikes:
        k = round(sp[0] * fps)
        if k not in seen or SEV[sp[2]] > SEV[seen[k][2]]:
            seen[k] = sp
    findings += list(seen.values())
    # ---- luminance / colour flashes ----
    lum = g.mean(axis=(1, 2))
    for i in range(1, nf - 1):
        nb = 0.5 * (lum[i - 1] + lum[i + 1])
        if abs(lum[i] - nb) > 14 and abs(lum[i - 1] - lum[i + 1]) < 6:
            findings.append((i / fps, "flash", "high", f"luma {lum[i]:.0f} vs neighbours {lum[i - 1]:.0f}/{lum[i + 1]:.0f}"))
    if nf > 3:
        for i in (0, 1, nf - 2, nf - 1):
            if lum[i] < 6 or lum[i] > 245:
                findings.append((i / fps, "flash", "high", f"black/white frame at the edge (luma {lum[i]:.0f})"))
    # ---- ASS ----
    merged = []
    if ass and Path(ass).is_file():
        af, merged = ass_findings(ass, fps)
        findings += af
    # ---- plan / source frame provenance ----
    if plan and start is not None and cv2 is not None:
        findings += cut_provenance(mp4, g, Path(plan), float(start), source, fps)
        findings += overlay_edges(g, Path(plan), fps, merged, d1)
    # sort
    findings.sort(key=lambda f: f[0])
    res = {"mp4": str(mp4), "fps": round(fps, 3), "frames": int(nf), "findings": [
        {"t": round(t, 3), "type": ty, "severity": sv, "detail": dt_} for t, ty, sv, dt_ in findings]}
    res["high"] = sum(1 for f in findings if f[2] == "high")
    res["medium"] = sum(1 for f in findings if f[2] == "medium")
    (outdir / f"{tag}_blink.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    make_strip(mp4, findings, outdir / f"{tag}_blink_strip.png", fps)
    if not quiet:
        print(f"{mp4.name}: {nf} frames @ {fps:.2f} fps -> high={res['high']} medium={res['medium']} total={len(findings)}")
        for f in res["findings"][:60]:
            print(f"  {f['t']:7.3f}s  {f['severity']:6s} {f['type']:13s} {f['detail']}")
    return res


def _piece_crop(plan, piece, src_w=1920, src_h=1080):
    """crop window (x0,y0,cw,ch) in source px for a piece, or None for blur-fill."""
    pa, pb, shot, tight = piece[:4]
    face = plan["framing"][shot]
    if face is None:
        return None
    info = plan["crop_info"]
    opts = plan["options"]
    full_h = int(info.get("crop_max_y") or info["height"])
    min_h = int(face.get("min_h", 600))
    ratio = float(opts["target_face_ratio"])
    tighten = 0.9 if tight else 1.0
    crop_h = max(min_h, min(full_h, round(face["fh"] / ratio)))
    if face.get("crop_h"):
        crop_h = int(face["crop_h"])
    crop_h = max(min_h, round(crop_h * tighten))
    crop_h = min(full_h, crop_h) // 2 * 2
    crop_w = round(crop_h * 9 / 16) // 2 * 2
    x0 = int(max(0, min(info["width"] - crop_w, round(face["cx"] - crop_w / 2))))
    y0 = int(max(0, min(full_h - crop_h, round(face["cy"] - 0.46 * crop_h))))
    return x0, y0, crop_w, crop_h


def cut_provenance(mp4, g, planp, start, source, fps):
    plan = json.loads(planp.read_text(encoding="utf-8"))
    pieces = plan["pieces"]
    pfps = int(plan["options"]["fps"])
    if source is None:
        source = Path("sources/ZX9t-bilqsk/source.mp4")
    nf, H, W = g.shape
    off = math.ceil(start * SRC_FPS - 1e-6) / SRC_FPS - start
    # per output frame: (piece idx, nominal source frame index)
    cum = []
    c = 0
    for i, p in enumerate(pieces):
        cum.append((c, c + (p[1] - p[0]), i))
        c += p[1] - p[0]
    total = c
    dur = total / pfps
    SW, SH = 640, 360
    s = _decode(source, SW, SH, start=start, dur=dur + 0.6)
    ns = len(s)
    scale = 1920 / SW
    # frame indices to test: boundaries +-3, clip start 0..3, last 3
    test = set(range(0, 4)) | set(range(max(0, nf - 3), nf))
    for a, b, i in cum[1:]:
        test |= set(range(max(0, a - 3), min(nf, a + 4)))
    hooks = plan.get("hook_info") or {}
    hk_rows = (hooks.get("top", 0), hooks.get("bottom", 0))
    zooms = plan.get("zooms") or []
    out = []
    pcrops = [_piece_crop(plan, p) for p in pieces]
    th, tw = 240, 135
    # choose scoring rows: picture band excluding caption band and hook
    def nominal(n_out):
        for a, b, i in cum:
            if a <= n_out < b:
                pa = pieces[i][0]
                t_clip = (pa + (n_out - a)) / pfps
                return i, int(round((t_clip - off) / (1 / SRC_FPS)))
        return len(pieces) - 1, ns - 1

    def piece_of(n_out):
        for a, b, i in cum:
            if a <= n_out < b:
                return i
        return len(pieces) - 1

    def hyp_img(j, crop, zf):
        fr = s[min(max(j, 0), ns - 1)]
        if crop is None:
            im = cv2.resize(fr, (tw, int(round(tw * 9 / 16))), interpolation=cv2.INTER_AREA)
            can = np.zeros((th, tw), np.float32)
            y = (th - im.shape[0]) // 2
            can[y:y + im.shape[0]] = im
            return can, (y, y + im.shape[0])
        x0, y0, cw, ch = [v / scale for v in crop]
        # zoom about (centre, 0.46)
        cwz, chz = cw / zf, ch / zf
        xz = x0 + (cw - cwz) / 2
        yz = y0 + (ch - chz) * 0.46
        M = np.array([[tw / cwz, 0, -xz * tw / cwz], [0, th / chz, -yz * th / chz]], np.float32)
        return cv2.warpAffine(fr.astype(np.float32), M, (tw, th), flags=cv2.INTER_AREA if False else cv2.INTER_LINEAR), (0, th)

    starts = {a for a, b, i in cum}
    for n_out in sorted(test):
        # frames deliberately held (clone of the next frame at a piece start / of the previous one at the end) are not errors
        if any(n_out - a_ in (0, 1, 2, 3) and n_out + 1 < nf and np.abs(g[n_out] - g[n_out + 1]).mean() < 0.3 for a_ in starts):
            continue
        pi, jn = nominal(n_out)
        t_out = n_out / fps
        cand_pieces = {pi}
        for a, b, i in cum:
            if abs(n_out - a) <= 3 or abs(n_out - b) <= 3:
                cand_pieces.add(i)
        cand_pieces = {p for p in cand_pieces if 0 <= p < len(pieces)}
        o = cv2.resize(g[n_out], (tw, th), interpolation=cv2.INTER_AREA)
        r0, r1 = int(0.16 * th), int(0.50 * th)
        mask = np.ones(th, bool)
        mask[:r0] = False
        mask[r1:] = False
        if t_out < 2.8 and hk_rows[1]:
            mask[int(hk_rows[0] / 1920 * th) - 2:int(hk_rows[1] / 1920 * th) + 3] = False
        best = (1e9, None, None)
        scores = {}
        zmax = 1.0 + max([z.get("amount", z.get("strength", 0.12)) for z in zooms if z["t"] <= t_out <= z["end"] + 0.05] or [0.0])
        zfs = [1.0] if zmax == 1.0 else [1.0, 1 + (zmax - 1) / 2, zmax]
        for p in cand_pieces:
            for dj in range(-4, 5):
                j = jn + dj
                if j < 0 or j >= ns:
                    continue
                for zf in zfs:
                    h, (ya, yb) = hyp_img(j, pcrops[p], zf)
                    mm = mask.copy()
                    mm[:ya] = False
                    mm[yb:] = False
                    if mm.sum() < 8:
                        continue
                    sc = float(np.abs(h[mm] - o[mm]).mean())
                    key = (p, j)
                    scores[key] = min(scores.get(key, 1e9), sc)
        if not scores:
            continue
        (bp, bj), bsc = min(scores.items(), key=lambda kv: kv[1])
        exp_sc = scores.get((pi, jn), 1e9)
        # tie-break to the expected hypothesis when it is almost as good
        if exp_sc >= 1e8 and bp == pi:
            continue
        if bsc > 12.0 or exp_sc - bsc < 8.0:
            continue  # no convincing match, or the expected hypothesis is nearly as good (noise / pan / heavy overlay)
        dj = bj - jn
        if bp == pi and abs(dj) == 1 and fps > SRC_FPS * 1.05 and exp_sc - bsc < 20.0:
            continue  # normal 25->30 fps frame repeat
        bshot = pieces[bp][2]
        what = []
        if bp != pi:
            what.append(f"crop of piece {bp} (shot {bshot}) instead of piece {pi} (shot {pieces[pi][2]})")
        if dj != 0:
            what.append(f"source frame {dj:+d} off")
        sev = "high" if (bp != pi or exp_sc > 25.0) else "medium"  # medium = whole piece shifted by a frame or two (sync offset)
        # frames where the expected hypothesis is itself poor (> 25) are unreliable (heavy overlay)
        out.append((t_out, "cut-wrong", sev, f"out frame {n_out}: best match {', '.join(what)} (score {bsc:.1f} vs expected {exp_sc:.1f})"))
    return out


def overlay_edges(g, planp, fps, merged, d1):
    plan = json.loads(planp.read_text(encoding="utf-8"))
    out = []
    nf, H, W = g.shape
    # hook: white-pixel count in the top rows around the end (2.6 s)
    hi = plan.get("hook_info")
    if hi:
        r0, r1 = int(hi["top"] / 1920 * H), min(H, int(hi["bottom"] / 1920 * H) + 1)
        reg = g[:, r0:r1]
        dd = np.abs(np.diff(reg, axis=0)).mean(axis=(1, 2))
        for label, c in (("appears", 0), ("ends", int(round(2.6 * fps)))):
            w = dd[max(0, c - 1): c + 12] if label == "appears" else dd[max(0, c - 10): c + 6]
            if len(w) >= 3 and w.sum() > 0:
                share = w.max() / w.sum()
                if share > 0.6 and w.max() > 4.0:
                    out.append((c / fps, "overlay-edge", "medium", f"hook title {label} in one frame ({share * 100:.0f}% of the change in a single step)"))
    # stickers: region diff step concentrated in one frame at start / end
    for st in plan.get("stickers", []):
        x, y = st["x"] / 1080, st["y"] / 1920
        r = (slice(max(0, int((y - 0.1) * H)), int((y + 0.1) * H)), slice(max(0, int((x - 0.2) * W)), max(1, int((x + 0.2) * W))))
        reg = g[:, r[0], r[1]]
        dd = np.abs(np.diff(reg, axis=0)).mean(axis=(1, 2))
        s0 = int(round(st["t"] * fps))
        e0 = int(round((st["t"] + float(st.get("dur", 0.9))) * fps))
        for label, c in (("start", s0), ("end", e0)):
            w = dd[max(0, c - 4): c + 5]
            if len(w) >= 3 and w.sum() > 0:
                share = w.max() / w.sum()
                last_frames = w[-3:] if label == "end" else w[:3]
                if share > 0.7 and w.max() > 3.0:
                    out.append((c / fps, "overlay-edge", "medium", f"sticker {label}: {share * 100:.0f}% of the change in one frame ({w.max():.1f})"))
    # zoom first-frame scale jump: analytic from the plan options (measured scale on live footage is contaminated by real motion)
    opts = plan["options"]
    if not opts.get("zoom_ease", False):
        for z in plan.get("zooms") or []:
            amt = float(z.get("amount", z.get("strength", opts.get("zoom_amount", 0.12))))
            jump = amt * (1 - (1 - 1 / (0.3 * fps)) ** 2)
            if jump >= 0.01:
                out.append((z["t"], "overlay-edge", "medium", f"zoom ease-out start: {jump * 100:.1f}% scale jump on its first frame"))
    return out


def make_strip(mp4, findings, dest, fps, maxn=18):
    if cv2 is None or not findings:
        return
    pick = sorted(findings, key=lambda f: (-SEV[f[2]], f[0]))[:maxn]
    pick.sort(key=lambda f: f[0])
    cell_w, cell_h = 144, 256
    rows = []
    for t, ty, sv, det in pick:
        k = int(round(t * fps))
        imgs = []
        for kk in (k - 1, k, k + 1):
            cap = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(0, kk / fps):.4f}", "-i", str(mp4), "-frames:v", "1",
                                  "-vf", f"scale={cell_w}:{cell_h}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True)
            a = np.frombuffer(cap.stdout, np.uint8)
            im = a.reshape(cell_h, cell_w, 3).copy() if a.size == cell_w * cell_h * 3 else np.zeros((cell_h, cell_w, 3), np.uint8)
            cv2.putText(im, f"f{kk}", (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
            imgs.append(im)
        row = np.hstack(imgs)
        lab = np.zeros((cell_h, 200, 3), np.uint8)
        for li, line in enumerate([f"{t:.2f}s", ty, sv, det[:28], det[28:56]]):
            cv2.putText(lab, line, (4, 20 + 18 * li), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        rows.append(np.hstack([lab, row]))
    cols = 2
    while len(rows) % cols:
        rows.append(np.zeros_like(rows[0]))
    sheet = np.vstack([np.hstack(rows[i:i + cols]) for i in range(0, len(rows), cols)])
    cv2.imwrite(str(dest), sheet)


STARTS = {"nilai48": 3771.5, "bebek": 3999.35, "hercules": 3471.2, "sate": 4098.5}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mp4")
    ap.add_argument("--ass", nargs="?", const="auto")
    ap.add_argument("--plan", nargs="?", const="auto")
    ap.add_argument("--start", type=float)
    ap.add_argument("--source")
    ap.add_argument("--out")
    ap.add_argument("--tag")
    a = ap.parse_args()
    mp4 = Path(a.mp4)
    folder = mp4.parent
    ass = a.ass
    if ass == "auto":
        cands = sorted(folder.glob("*.ass"))
        ass = cands[0] if cands else None
    plan = a.plan
    if plan == "auto":
        plan = folder / "plan.json"
    start = a.start
    if plan and start is None:
        for k, v in STARTS.items():
            if k in str(folder):
                start = v
    run_check(mp4, ass, plan, start, a.source, a.out, a.tag)


if __name__ == "__main__":
    main()
