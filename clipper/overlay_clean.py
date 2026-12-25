"""overlay_clean: take a burnt-in source overlay (a translucent white timecode) OUT of the picture with a per-frame inpaint instead of a big `delogo` box.

Why: ffmpeg `delogo` interpolates a whole rectangle from its border.  The detector's box for the Deddy timecode is 666 x 245 px (the text is 556 x 78): the interpolation smears
long vertical streaks across the shirt, the arm and the mic (P5 v3 m2 seconds 10-12: 'bercak').  The timecode strokes are the only thing to remove, so:

  tight_box(source, coarse_px)     the glyph band of the timecode (rows by the row profile of a bright / low-saturation stroke mask over ~30 frames spread over the source, columns
                                   by the union of the per-frame text runs), cached next to the source (overlay_tight.json)
  glyph_mask(roi_bgr)              pure: the pixels of ONE frame that are timecode strokes (light, low saturation, brighter than their surroundings), dilated
  clean_frame(frame_bgr, box)      pure: the frame with the strokes inpainted (cv2.INPAINT_TELEA, radius 4), only inside the box
  clean_segment(source, start, dur, box, out_path, fps)   decode source[start, start + dur] at `fps`, clean every frame, encode (libx264 crf 12) -> out_path (frames are the
                                   same ones the render graph would read: `-ss start -i source`, `fps=fps`)

The render uses the cleaned file as its picture input (`-ss 0 -i cleaned.mp4`) and keeps the old `delogo` chain only as the fallback when this fails.  Never raises into the caller:
clean_segment returns None on any failure.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError:                                  # pragma: no cover
    cv2 = None

VERSION = 1
SAT_MAX = 60             # HSV saturation: the timecode is grey / white
GRAY_LO, GRAY_HI = 120, 240   # luminance of a translucent white stroke over a dark / mid picture (pure white graphics, e.g. a shirt print, are above)
LOCAL_RISE = 10          # a stroke is brighter than the median of its 51 px surroundings by at least this much
ROW_FRAC = 0.45          # the timecode band = rows whose stroke density is >= this share of the peak row
PAD_X, PAD_Y = 14, 10    # margin around the tight glyph box
DILATE = 7               # mask growth (px): antialiased edges and the soft shadow
INPAINT_R = 4


def glyph_mask(roi_bgr) -> "np.ndarray":
    """uint8 {0, 255} mask of the timecode strokes in a BGR crop (before dilation)."""
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    g = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    med = cv2.medianBlur(g, 51)
    m = ((hsv[..., 1] < SAT_MAX) & (g > GRAY_LO) & (g < GRAY_HI) & (g.astype(np.int16) - med.astype(np.int16) > LOCAL_RISE)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))        # thick junctions of a digit are not 'brighter than the median' in their core: fill the holes
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 60:                                       # specular spots of the mic / the watch are small; a digit stroke is not
            m[lab == i] = 0
    return m * 255


def clean_frame(frame_bgr, box: tuple[int, int, int, int]):
    """`frame_bgr` (full frame) with the strokes inside box = (x, y, w, h) inpainted.  Returns the same array (modified in place) and the mask coverage (0..1)."""
    x, y, w, h = box
    roi = frame_bgr[y:y + h, x:x + w]
    m = glyph_mask(roi)
    if not m.any():
        return frame_bgr, 0.0
    md = cv2.dilate(m, np.ones((DILATE, DILATE), np.uint8))
    frame_bgr[y:y + h, x:x + w] = cv2.inpaint(roi, md, INPAINT_R, cv2.INPAINT_TELEA)
    return frame_bgr, float((md > 0).mean())


def _grab(source, t: float, box: tuple[int, int, int, int]):
    x, y, w, h = box
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", str(source), "-frames:v", "1", "-vf", f"crop={w}:{h}:{x}:{y}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                         capture_output=True).stdout
    return np.frombuffer(raw, np.uint8)[: w * h * 3].reshape(h, w, 3).copy() if len(raw) >= w * h * 3 else None


def tight_from_frames(frames: list, origin: tuple[int, int]) -> tuple[int, int, int, int] | None:
    """PURE.  frames = BGR crops of the coarse box (all the same size) at `origin` = (x0, y0) in source px -> tight glyph box (x, y, w, h) in source px, or None.
    Rows: the band whose stroke density is >= ROW_FRAC of the peak row (the timecode is in every frame, clutter changes with the shot).  Columns: per frame the widest run of
    text-like columns inside the band (gaps up to 40 px closed), then the union over the frames that found a run of >= 150 px."""
    if len(frames) < 5:
        return None
    ms = [(glyph_mask(f) > 0).astype(np.float32) for f in frames]
    M = np.array(ms)
    rows = M.mean(axis=(0, 2))
    pk = float(rows.max())
    if pk < 0.05:
        return None
    band = np.where(rows >= ROW_FRAC * pk)[0]
    y0, y1 = int(band.min()), int(band.max())
    left, right = [], []
    for m in ms:
        occ = m[y0:y1 + 1].mean(axis=0) > 0.10
        xs = np.where(occ)[0]
        if len(xs) < 20:
            continue
        runs, a, b = [], xs[0], xs[0]
        for v in xs[1:]:
            if v - b <= 40:
                b = v
            else:
                runs.append((a, b))
                a, b = v, v
        runs.append((a, b))
        a, b = max(runs, key=lambda r: r[1] - r[0])
        if b - a >= 150:
            left.append(int(a))
            right.append(int(b))
    if len(left) < 3:
        return None
    x0, x1 = int(np.percentile(left, 5)), int(np.percentile(right, 95))
    return origin[0] + x0, origin[1] + y0, x1 - x0 + 1, y1 - y0 + 1


def tight_box(source, coarse_px: tuple[int, int, int, int], n: int = 30, cache: Path | None = None) -> tuple[int, int, int, int] | None:
    """Tight glyph box (x, y, w, h) of the timecode inside the coarse delogo box (x, y, w, h in source px), cached per source."""
    source = Path(source)
    cache = Path(cache) if cache else source.parent / "overlay_tight.json"
    key = list(coarse_px)
    try:
        d = json.loads(cache.read_text(encoding="utf-8"))
        if d.get("version") == VERSION and d.get("coarse") == key and d.get("tight"):
            return tuple(int(v) for v in d["tight"])        # type: ignore[return-value]
    except (OSError, ValueError):
        pass
    try:
        dur = float(json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(source)], capture_output=True, text=True,
                                              check=True).stdout)["format"]["duration"])
    except Exception:  # noqa: BLE001
        return None
    x, y, w, h = (int(v) for v in coarse_px)
    x, y = max(0, x - 40) // 2 * 2, max(0, y - 30) // 2 * 2         # the coarse box may be tighter than the text on one side (even numbers: yuv420 crops are rounded to even)
    w, h = (w + 80) // 2 * 2, (h + 60) // 2 * 2
    frames = [f for f in (_grab(source, dur * (k + 0.5) / n, (x, y, w, h)) for k in range(n)) if f is not None]
    tb = tight_from_frames(frames, (x, y))
    if tb is None:
        return None
    try:
        cache.write_text(json.dumps({"version": VERSION, "coarse": key, "tight": list(tb), "frames": len(frames)}), encoding="utf-8")
    except OSError:
        pass
    return tb


def padded(box: tuple[int, int, int, int], width: int, height: int) -> tuple[int, int, int, int]:
    x, y, w, h = box
    x0, y0 = max(1, x - PAD_X), max(1, y - PAD_Y)
    x1, y1 = min(width - 1, x + w + PAD_X), min(height - 1, y + h + PAD_Y)
    return x0, y0, x1 - x0, y1 - y0


def clean_segment(source, start: float, dur: float, box: tuple[int, int, int, int], out_path, fps: int = 25, log=print, width: int = 1920, height: int = 1080) -> Path | None:
    """Cleaned copy of source[start, start + dur] at `fps` (same frames as the render graph's `-ss start -i source,fps=fps`).  box = padded glyph box (x, y, w, h).  None on failure."""
    if cv2 is None:
        return None
    out_path = Path(out_path)
    dec = enc = None
    try:
        dec = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(source), "-an", "-vf", f"fps={fps}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264",
                                "-preset", "veryfast", "-crf", "12", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path)], stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
        nb = width * height * 3
        n, cov = 0, []
        while True:
            buf = dec.stdout.read(nb)
            if len(buf) < nb:
                break
            fr = np.frombuffer(buf, np.uint8).reshape(height, width, 3).copy()
            fr, c = clean_frame(fr, box)
            cov.append(c)
            enc.stdin.write(fr.tobytes())
            n += 1
        enc.stdin.close()
        enc.wait(timeout=300)
        dec.wait(timeout=60)
        if n < 3 or enc.returncode != 0 or not out_path.is_file():
            log(f"overlay_clean: failed (frames {n}, encoder rc {enc.returncode})")
            return None
        log(f"overlay_clean: {n} frames cleaned, mean mask coverage {float(np.mean(cov)) * 100:.1f} % of the box {box}")
        return out_path
    except Exception as exc:  # noqa: BLE001
        log(f"overlay_clean: failed ({type(exc).__name__}: {str(exc)[:120]})")
        for p in (dec, enc):
            try:
                if p is not None:
                    p.kill()
            except Exception:  # noqa: BLE001
                pass
        return None
