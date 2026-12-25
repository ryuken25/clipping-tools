"""vfx.overlay: static source-overlay detector (burnt-in timecode, watermark, ticker) + mitigation planner (KUALITAS WP2, spec d.4).

Idea: sample N frames spread over the whole source (different shots).  Mark "text-stroke" pixels (bright, near-neutral colour, thin stroke on a darker
surround).  The background changes between shots, an overlay does not move, so only the overlay keeps a high persistence.  A candidate is kept only if
  1. persistence >= 0.6 in EVERY big camera cluster (>= 3 frames with a similar 32x18 thumbnail), and
  2. it looks like a text line: tight width/height >= 1.8, >= 40 px wide (of 480) and >= 5 character-like column runs (this removes a small set poster
     that sits in a repeating camera shot; the lab poster is 24 px wide, the timecode 81 px).  Marks narrower than ~8 % of the frame are ignored on purpose.

Public API
    sample_frames(source, n=40, size=(480, 270)) -> [BGR ndarray]        ffmpeg seek sampling, one process at a time, CPU only
    detect_from_frames(frames, ignore_boxes=None) -> {"boxes": [...], "version", "frames", "clusters"}   pure (numpy/cv2)
    detect(source, n=40, cache_path=None, force=False) -> same dict, cached in <source dir>/overlay.json
    mitigation(boxes, piece_geo, src_w, src_h) -> [action]               which boxes need delogo / blur; each action has a ready ffmpeg `filter`
    vf_chain(actions) -> str                                              the actions joined into one -vf chain applied BEFORE the crop
    gate_output(frames_out, ignore_boxes=None, applied=None) -> {"status","boxes"}   frame.source_overlay check on rendered frames

boxes: normalised to the frame {"x","y","w","h","persistence","per_cluster":[...],"kind":"text_like"} (already padded 15 % / 25 %).
piece_geo (optional keys per piece, all in SOURCE pixels): "crop": (x0, y0, w, h) the crop window, "face_src": (x0, y0, x1, y1).
Without "crop" a piece is assumed to show the whole frame (conservative: the overlay is then treated as visible).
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

VERSION = 2
W, H = 480, 270
PAD_X, PAD_Y = 0.15, 0.25
MIN_PERSIST = 0.6
HOT_PERSIST = 0.35
FACE_BLUR_FRAC = 0.30
MIN_TEXT_W = 40          # px at 480 px frame width
MIN_CHAR_RUNS = 5


def sample_frames(source, n: int = 40, size=(W, H)) -> list:
    """n frames evenly spread over the source (offset half a step), scaled to `size`, BGR uint8."""
    w, h = size
    dur = float(json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(source)],
                                          capture_output=True, text=True, check=True).stdout)["format"]["duration"])
    frames = []
    for k in range(n):
        t = dur * (k + 0.5) / n
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", str(source), "-frames:v", "1", "-vf", f"scale={w}:{h}:flags=area",
                              "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True).stdout
        if len(raw) >= w * h * 3:
            frames.append(np.frombuffer(raw, np.uint8)[: w * h * 3].reshape(h, w, 3).copy())
    return frames


def _stroke_mask(f) -> tuple:
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    y = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bright = (y > 175) & (hsv[..., 1] < 60)
    tophat = cv2.morphologyEx(y, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))
    return (bright & (tophat > 18)).astype(np.float32), cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (32, 18)).astype(np.float32).ravel()


def _clusters(thumbs: list, thr: float = 18.0) -> list[list[int]]:
    cl: list[list[int]] = []
    for i, th in enumerate(thumbs):
        for c in cl:
            if np.abs(thumbs[c[0]] - th).mean() < thr:
                c.append(i)
                break
        else:
            cl.append([i])
    return cl


def _runs(v) -> int:
    r, prev = 0, False
    for x in v:
        if x and not prev:
            r += 1
        prev = bool(x)
    return r


def _looks_like_text(pers, x0, y0, x1, y1) -> bool:
    """Text-line shape on the persistence map inside a candidate box: tight box is wide (aspect >= 1.8, >= 40 px of the 480 px frame, so a small
    set poster does not qualify) and the stroke columns break into >= 5 separate runs (characters)."""
    sub = pers[y0:y1, x0:x1] >= HOT_PERSIST
    ys, xs = np.nonzero(sub)
    if len(xs) == 0:
        return False
    tw, th = int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)
    if tw < MIN_TEXT_W or tw / max(1, th) < 1.8:
        return False
    return _runs((pers[y0:y1, x0:x1] >= 0.3).any(axis=0)) >= MIN_CHAR_RUNS


def detect_from_frames(frames: list, ignore_boxes=None) -> dict:
    """Pure detector.  `ignore_boxes` = normalised boxes (our own captions / badges) masked out before analysis."""
    if cv2 is None:
        raise RuntimeError("opencv is required for overlay detection")
    masks, thumbs = [], []
    for f in frames:
        if f.shape[:2] != (H, W):
            f = cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)
        m, th = _stroke_mask(f)
        for b in ignore_boxes or []:
            x0, y0 = int(b["x"] * W), int(b["y"] * H)
            m[y0:y0 + int(b["h"] * H) + 1, x0:x0 + int(b["w"] * W) + 1] = 0
        masks.append(m); thumbs.append(th)
    if len(masks) < 3:
        return {"boxes": [], "version": VERSION, "frames": len(masks), "clusters": [], "note": "too few frames"}
    M = np.array(masks)
    pers = M.mean(axis=0)
    hot0 = (pers >= HOT_PERSIST).astype(np.uint8)
    hot = cv2.dilate(hot0, np.ones((5, 9), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(hot)
    cl = _clusters(thumbs)
    big = [c for c in cl if len(c) >= 3]
    boxes = []
    for i in range(1, n):
        x, y, w, h, area = [int(v) for v in stats[i]]
        if area < 40 or w < 8:
            continue
        persistence = float(pers[lab == i].max())
        per = [float(M[c][:, y:y + h, x:x + w].max(axis=(1, 2)).mean()) for c in big]
        if not per or min(per) < MIN_PERSIST or persistence < MIN_PERSIST:
            continue
        if not _looks_like_text(pers, x, y, x + w, y + h):
            continue
        px, py = w * PAD_X, h * PAD_Y
        x0, y0 = max(0.0, x - px), max(0.0, y - py)
        x1, y1 = min(float(W), x + w + px), min(float(H), y + h + py)
        boxes.append({"x": round(x0 / W, 4), "y": round(y0 / H, 4), "w": round((x1 - x0) / W, 4), "h": round((y1 - y0) / H, 4),
                      "persistence": round(persistence, 2), "per_cluster": [round(p, 2) for p in per], "kind": "text_like"})
    boxes.sort(key=lambda b: (b["y"], b["x"]))
    return {"boxes": boxes, "version": VERSION, "frames": len(masks), "clusters": [len(c) for c in cl]}


def detect(source, n: int = 40, cache_path=None, force: bool = False) -> dict:
    """Detect once per source; cached at <source dir>/overlay.json."""
    source = Path(source)
    cache = Path(cache_path) if cache_path else source.parent / "overlay.json"
    if not force and cache.is_file():
        try:
            d = json.loads(cache.read_text(encoding="utf-8"))
            if d.get("version") == VERSION and "boxes" in d:
                return d
        except (OSError, ValueError):
            pass
    d = detect_from_frames(sample_frames(source, n))
    try:
        cache.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    except OSError:
        pass
    return d


# ------------------------------------------------------------------------------------------------------- mitigation
def _px(b: dict, sw: int, sh: int) -> tuple[int, int, int, int]:
    x, y = int(round(b["x"] * sw)), int(round(b["y"] * sh))
    w, h = int(round(b["w"] * sw)), int(round(b["h"] * sh))
    x, y = max(1, x), max(1, y)                       # delogo refuses a box touching the frame edge
    w, h = max(2, min(w, sw - x - 1)), max(2, min(h, sh - y - 1))
    return x, y, w, h


def _inter(a, b) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    iw, ih = min(ax1, bx1) - max(ax0, bx0), min(ay1, by1) - max(ay0, by0)
    return max(0.0, iw) * max(0.0, ih)


def mitigation(boxes: list[dict], piece_geo: list[dict] | None, src_w: int, src_h: int) -> list[dict]:
    """One action per box: {"box","box_px","method":"none"|"delogo"|"blur","reason","filter"}.
    none  = outside every crop window (invisible, nothing to do).
    blur  = a piece shows the box AND the box covers > 30 % of a face there (delogo smears faces).
    delogo = visible and clear of faces."""
    actions = []
    pieces = piece_geo or [{}]
    for idx, b in enumerate(boxes or []):
        x, y, w, h = _px(b, src_w, src_h)
        rect = (x, y, x + w, y + h)
        visible, on_face = False, False
        for g in pieces:
            crop = g.get("crop")
            if crop is not None:
                cx0, cy0, cw, ch = crop
                if _inter(rect, (cx0, cy0, cx0 + cw, cy0 + ch)) <= 0:
                    continue
            visible = True
            face = g.get("face_src")
            if face is None and g.get("fbox") is not None and crop is not None:         # output-px face box -> source px (ignores zoom)
                fx0, fy0, fx1, fy1 = g["fbox"]
                cx0, cy0, cw, ch = crop
                sx, sy = cw / 1080.0, ch / 1920.0
                face = (cx0 + fx0 * sx, cy0 + fy0 * sy, cx0 + fx1 * sx, cy0 + fy1 * sy)
            if face is not None:
                fa = max(1.0, (face[2] - face[0]) * (face[3] - face[1]))
                if _inter(rect, tuple(face)) / fa > FACE_BLUR_FRAC:
                    on_face = True
        if not visible:
            actions.append({"box": b, "box_px": (x, y, w, h), "method": "none", "reason": "di luar semua jendela crop", "filter": ""})
        elif on_face:
            k = idx
            rl, rc = max(1, min(w, h) // 3), min(max(1, min(w, h) // 3), min(w, h) // 4)          # chroma planes are half size: their radius limit is min(w, h) / 4
            flt = (f"split[ovA{k}][ovB{k}];[ovB{k}]crop={w}:{h}:{x}:{y},boxblur=luma_radius={rl}:luma_power=2:chroma_radius={rc}:chroma_power=2[ovC{k}];"
                   f"[ovA{k}][ovC{k}]overlay={x}:{y}")
            actions.append({"box": b, "box_px": (x, y, w, h), "method": "blur", "reason": "menutupi wajah > 30 %, delogo akan terlihat cacat", "filter": flt})
        else:
            actions.append({"box": b, "box_px": (x, y, w, h), "method": "delogo", "reason": "overlay terlihat di crop",
                            "filter": f"delogo=x={x}:y={y}:w={w}:h={h}"})
    return actions


def vf_chain(actions: list[dict]) -> str:
    """Join the actions into one -vf chain (delogo = comma step, blur = split/overlay sub-graph).  Empty string when nothing to do."""
    out = ""
    for a in actions:
        if not a.get("filter"):
            continue
        out = a["filter"] if not out else out + "," + a["filter"]
    return out


def gate_output(frames_out: list, ignore_boxes=None, applied: list[dict] | None = None) -> dict:
    """frame.source_overlay on rendered frames (480x270, our own zones in `ignore_boxes` masked).  FAIL when an overlay is still found while
    `applied` has no method for it; PASS otherwise.  A frame set that is too small is reported as SKIP, never as a pass."""
    res = detect_from_frames(frames_out, ignore_boxes=ignore_boxes)
    if res.get("note"):
        return {"status": "SKIP", "boxes": [], "detail": res["note"]}
    if res["boxes"]:
        mitigated = [a for a in (applied or []) if a.get("method") in ("delogo", "blur")]
        return {"status": "FAIL", "boxes": res["boxes"], "detail": f"overlay masih terlihat ({len(res['boxes'])} kotak), mitigasi dipasang: {len(mitigated)}"}
    return {"status": "PASS", "boxes": [], "detail": ""}
