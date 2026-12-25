"""vtuber_layout: layout planning, comic captions and cutaways for VTuber-style 9:16 clips (Clipping Tools).

Pure, import-safe module (numpy / cv2 / PIL only; no network, no pipeline imports).  See VTUBER_STANDARD.md for the measured
standard these defaults come from.  Nothing here touches pipeline.py / app.py / ai_director.py: the owner wires it in.

Public API
    detect_avatars(frame_bgr)                          -> [{"box","face","conf","src"}]   2D anime avatar finder (LBP anime-face + YuNet + saliency)
    dominant_hue(frame_bgr, box)                       -> hue 0..179 of the avatar's hair/clothes (for speaker colours)
    plan_layout(shots, avatars_per_shot, speakers)     -> [layout dict per shot]  (avatar_full / stacked / game_plus_avatar / blur_fill)
    compose_frame(frame_bgr, layout, out_size)         -> BGR output frame for one shot layout (pure, testable)
    speaker_palette(speakers, hues=None, bg_luma=None) -> {speaker: "#RRGGBB"} readable on bright and dark
    split_cards(cues, ...)                             -> caption cards (<=2 lines, <=6 words, uppercase, timed)
    render_comic_captions(cues, speakers, style, layouts=None) -> ASS text (two stacked layers: colour stroke + black stroke + white fill)
    ass_filter(ass_path)                               -> ffmpeg filter string that burns the ASS with the bundled fonts
    make_cutaway(image_png, label, anim)               -> Cutaway (lazy RGBA overlay frames, pop in/out <= 4 frames, <= 2.5 s)

Coordinate conventions: source boxes are (x, y, w, h) in source pixels; output boxes are in output pixels (default 1080x1920).
Times are seconds.  All defaults live in STYLE / PLAN_DEFAULTS so the owner can tune them without touching code.
"""
from __future__ import annotations

import colorsys
import math
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
MODELS = HERE / "assets" / "models"
FONTS_DIR = HERE / "assets" / "fonts"
ANIMEFACE_XML = MODELS / "lbpcascade_animeface.xml"      # nagadomi, MIT licence
YUNET_ONNX = MODELS / "yunet.onnx"                       # OpenCV zoo YuNet, MIT licence

# --------------------------------------------------------------------------------------------------------------------
# 1. Avatar detection
# --------------------------------------------------------------------------------------------------------------------
_CASCADE = None
_YUNET = {}


def _cascade():
    global _CASCADE
    if _CASCADE is None:
        c = cv2.CascadeClassifier(str(ANIMEFACE_XML))
        if c.empty():
            raise FileNotFoundError(f"cannot load {ANIMEFACE_XML}")
        _CASCADE = c
    return _CASCADE


def _iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    u = aw * ah + bw * bh - inter
    return inter / u if u > 0 else 0.0


def _same_face(a, b, thr: float) -> bool:
    """Same head if the boxes overlap a lot OR one centre lies inside the other box (YuNet boxes are tighter than LBP ones)."""
    if _iou(a, b) >= thr:
        return True
    acx, acy, bcx, bcy = a[0] + a[2] / 2, a[1] + a[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    inside = (b[0] <= acx <= b[0] + b[2] and b[1] <= acy <= b[1] + b[3]) or (a[0] <= bcx <= a[0] + a[2] and a[1] <= bcy <= a[1] + a[3])
    ratio = min(a[3], b[3]) / max(a[3], b[3], 1)
    return inside and ratio > 0.45


def _nms(dets: list[dict], thr: float = 0.35) -> list[dict]:
    dets = sorted(dets, key=lambda d: -d["conf"])
    keep: list[dict] = []
    for d in dets:
        if all(not _same_face(d["face"], k["face"], thr) for k in keep):
            keep.append(d)
    return keep


def _group(dets: list[dict]) -> list[dict]:
    """Keep the best cluster of similar-size heads on one horizontal band (facecam strip / collab row / stacked pair) and drop
    stray look-alikes (in-game characters, icons).  A lone avatar is its own cluster."""
    if len(dets) <= 1:
        return dets
    best, best_score = [], -1.0
    for seed in dets:
        sh = seed["face"][3]
        scy = seed["face"][1] + sh / 2
        grp = [d for d in dets if 0.6 <= d["face"][3] / sh <= 1.0 / 0.6 and abs(d["face"][1] + d["face"][3] / 2 - scy) < 0.8 * sh]
        score = sum(d["conf"] * d["face"][3] for d in grp) * (1 + 0.15 * min(len(grp), 4))
        if score > best_score:
            best, best_score = grp, score
    return best


def body_box_from_face(face, frame_wh) -> tuple[int, int, int, int]:
    """Head + hair + shoulders region from a face box (anime avatars: hair is wider and taller than the face)."""
    x, y, w, h = face
    W, H = frame_wh
    x0 = max(0, int(x - 0.9 * w))
    x1 = min(W, int(x + 1.9 * w))
    y0 = max(0, int(y - 0.8 * h))
    y1 = min(H, int(y + 2.4 * h))
    return (x0, y0, x1 - x0, y1 - y0)


def _detect_lbp(bgr, min_face_frac: float) -> list[dict]:
    H, W = bgr.shape[:2]
    g = cv2.equalizeHist(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    out = []
    for sc in (1.0, 0.5, 0.33):                 # tiny facecam avatars at 1.0, huge close-ups at 0.33
        gs = cv2.resize(g, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA) if sc != 1.0 else g
        min_px = max(24, int(min_face_frac * H * sc))
        if min(gs.shape[:2]) < min_px * 2:
            continue
        try:
            rects, _, weights = _cascade().detectMultiScale3(gs, 1.1, 4, minSize=(min_px, min_px), outputRejectLevels=True)
        except cv2.error:
            continue
        for r, wgt in zip(rects, weights if len(rects) else []):
            x, y, w, h = (int(round(v / sc)) for v in r)
            conf = float(min(1.0, 0.35 + 0.12 * float(wgt)))
            out.append({"face": (x, y, w, h), "conf": conf, "src": "lbp"})
    return out


def _detect_yunet(bgr, thr: float = 0.7) -> list[dict]:
    if not YUNET_ONNX.is_file() or not hasattr(cv2, "FaceDetectorYN"):
        return []
    H, W = bgr.shape[:2]
    s = min(1.0, 960.0 / max(H, W))
    small = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else bgr
    sh, sw = small.shape[:2]
    key = (sw, sh)
    try:
        det = _YUNET.get(key)
        if det is None:
            det = cv2.FaceDetectorYN.create(str(YUNET_ONNX), "", (sw, sh), thr, 0.3, 50)
            _YUNET[key] = det
        _, faces = det.detect(small)
    except cv2.error:
        return []
    out = []
    for f in (faces if faces is not None else []):
        x, y, w, h = (float(v) / s for v in f[:4])
        out.append({"face": (int(x), int(y), int(w), int(h)), "conf": float(f[-1]) * 0.9, "src": "yunet"})
    return out


def _detect_saliency(bgr) -> list[dict]:
    """Colour / saliency fallback: the biggest saturated, high-detail blob (hair + face of a flat-shaded avatar)."""
    H, W = bgr.shape[:2]
    s = 320.0 / max(H, W)
    small = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    sat = hsv[..., 1].astype(np.float32) / 255
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    edge = cv2.GaussianBlur(np.abs(cv2.Laplacian(gray, cv2.CV_32F)), (0, 0), 3)
    edge /= edge.max() + 1e-6
    # colour rarity: distance from the median colour of the frame border (the "background")
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    border = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    dist = np.linalg.norm(lab - np.median(border, axis=0), axis=2)
    dist /= dist.max() + 1e-6
    sal = cv2.GaussianBlur(0.45 * dist + 0.35 * edge + 0.2 * sat, (0, 0), 4)
    m = (sal > 0.55 * sal.max()).astype(np.uint8)
    n, lab_img, stats, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return []
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = (int(v / s) for v in stats[i, :4])
    side = int(min(w, h * 0.9))
    if side < 0.05 * H:
        return []
    # head sits in the upper part of the blob
    return [{"face": (x + (w - side) // 2, y, side, side), "conf": 0.2, "src": "saliency"}]


def detect_avatars(frame_bgr: np.ndarray, *, min_face_frac: float = 0.04, max_n: int = 4, use_yunet: bool = True,
                   fallback: bool = True, min_conf: float = 0.0, group: bool = True) -> list[dict]:
    """Find 2D avatar(s) in a BGR frame.  Returns [{"box": head+shoulders (x,y,w,h), "face": (x,y,w,h), "conf": 0..1,
    "src": "lbp"|"yunet"|"saliency"}] sorted left to right.

    Cascade 1: nagadomi lbpcascade_animeface at 3 scales (tiny facecam / normal / full-frame close-up).
    Cascade 2: YuNet (works for semi-realistic / 3D avatars and real faces).  Both are merged with NMS.
    Fallback : saturation + edge + colour-rarity saliency blob, conf 0.2 (only if nothing else fired).
    A detection seen by both detectors gets a confidence bonus.  group=True keeps the best cluster of similar-size heads on one band
    (drops in-game characters / UI icons that look like faces; pass group=False for 2x2 collab grids, which have several bands).  `box` is the avatar region to crop, `face` the head box."""
    if frame_bgr is None or frame_bgr.size == 0:
        return []
    H, W = frame_bgr.shape[:2]
    dets = _detect_lbp(frame_bgr, min_face_frac)
    if use_yunet:
        dets += _detect_yunet(frame_bgr)
    # agreement bonus
    for d in dets:
        for o in dets:
            if o is not d and o["src"] != d["src"] and _iou(d["face"], o["face"]) > 0.3:
                d["conf"] = min(1.0, d["conf"] + 0.2)
                break
    dets = [d for d in _nms(dets) if d["conf"] >= min_conf and d["face"][2] >= min_face_frac * H * 0.9]
    if dets:                                   # small low-confidence blobs next to a big avatar are UI icons / props, not avatars
        mh = max(d["face"][3] for d in dets)
        dets = [d for d in dets if not (d["conf"] < 0.62 and d["face"][3] < 0.4 * mh)]
    if group:
        dets = _group(dets)
    if not dets and fallback:
        dets = _detect_saliency(frame_bgr)
    dets = sorted(dets, key=lambda d: -d["conf"] * d["face"][2])[:max_n]
    for d in dets:
        fx, fy, fw, fh = d["face"]
        d["face"] = (max(0, fx), max(0, fy), min(fw, W - max(0, fx)), min(fh, H - max(0, fy)))
        d["box"] = body_box_from_face(d["face"], (W, H))
    return sorted(dets, key=lambda d: d["face"][0])


def dominant_hue(frame_bgr: np.ndarray, box) -> int | None:
    """Dominant saturated hue (OpenCV 0..179) inside `box` (hair is the biggest saturated area of an avatar); None if grey/white."""
    x, y, w, h = (int(v) for v in box)
    crop = frame_bgr[max(0, y):y + h, max(0, x):x + w]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    m = (hsv[..., 1] > 70) & (hsv[..., 2] > 60)
    if m.sum() < 0.03 * m.size:
        return None
    hist = np.bincount(hsv[..., 0][m].ravel(), minlength=180).astype(np.float32)
    hist = np.convolve(np.r_[hist[-4:], hist, hist[:4]], np.ones(9) / 9, mode="valid")
    return int(np.argmax(hist))


# --------------------------------------------------------------------------------------------------------------------
# 2. Layout planning
# --------------------------------------------------------------------------------------------------------------------
OUT_W, OUT_H = 1080, 1920
PLAN_DEFAULTS = {
    "out_size": (OUT_W, OUT_H),
    "face_frac": 0.40,            # avatar_full: face box height >= 40% of the output height (reference measures ~0.34)
    "face_frac_stack": 0.44,      # stacked: face height / panel height
    "face_frac_game": 0.46,       # game_plus_avatar: face height / avatar panel height
    "face_cy": 0.54,              # face centre at 54% of the crop height: top third stays free for the caption
    "max_upscale": 3.2,           # beyond this the avatar is too soft: loosen the crop and flag quality="soft"
    "min_conf": 0.30,
    "min_shot_s": 1.0,            # shots shorter than this merge into the previous one (no flicker)
    "game_face_frac": 0.22,       # avatar face < 22% of the source height => it is a facecam over a game / screen
    "game_split": 0.55,           # game panel height share
    "stack_seam": 0.5,
    "jitter_px": 0.04,            # keep the previous crop centre if the avatar moved < 4% of the crop (no micro-pans)
}
ASPECT = lambda size: size[0] / size[1]


def _clamp_box(x, y, w, h, W, H):
    w = min(w, W)
    h = min(h, H)
    x = min(max(0.0, x), W - w)
    y = min(max(0.0, y), H - h)
    return (int(round(x)), int(round(y)), int(round(w)), int(round(h)))


def _crop_around(face, src_wh, panel_wh, face_frac, face_cy, max_upscale, face_cx=0.5):
    """Crop (x,y,w,h) with the aspect of the panel; face height = face_frac of the crop height, face centre at face_cy."""
    W, H = src_wh
    pw, ph = panel_wh
    fx, fy, fw, fh = face
    ch = fh / max(face_frac, 1e-3)
    ch = min(ch, H, W * ph / pw)                      # cannot be bigger than the source
    quality = "ok"
    if ph / ch > max_upscale:                          # would be upscaled more than max_upscale: loosen
        ch = ph / max_upscale
        quality = "soft"
    cw = ch * pw / ph
    cx = fx + fw / 2 - (face_cx - 0.5) * cw
    cy = fy + fh / 2 - (face_cy - 0.5) * ch
    box = _clamp_box(cx - cw / 2, cy - ch / 2, cw, ch, W, H)
    return box, quality


def _map_box(box, crop, dst):
    """Map a source box into the output rectangle `dst` that shows `crop`."""
    if box is None:
        return None
    sx = dst[2] / crop[2]
    sy = dst[3] / crop[3]
    return (int(dst[0] + (box[0] - crop[0]) * sx), int(dst[1] + (box[1] - crop[1]) * sy), int(box[2] * sx), int(box[3] * sy))


def _shot_t(s, key):
    return float(s[key]) if isinstance(s, dict) else float(s[0 if key == "start" else 1])


def plan_layout(shots: Sequence, avatars_per_shot: Sequence[Sequence[dict]], speakers: Sequence, *,
                src_size: tuple[int, int] | None = None, slots: dict | None = None, modes: Sequence | None = None, **opts) -> list[dict]:
    """Choose a layout per shot.

    shots            [{"start","end"} | (start, end)] frame-exact boundaries, seconds (optionally also "f0","f1" frame numbers, copied through)
    avatars_per_shot per shot: detect_avatars() output for a representative frame of that shot, in SOURCE pixels
    speakers         per shot: None | "name" | ["a","b"] (two names = both react => stacked when two avatars are visible)
    src_size         (W, H) of the source (default: inferred from the avatar boxes, so pass it)
    slots            optional {speaker: avatar_index_left_to_right}; default: speakers get slots in order of first appearance
    modes            optional per-shot override ('avatar_full'|'stacked'|'game_plus_avatar'|None=auto); lets an editor / the director force a look

    Modes: 'avatar_full' | 'stacked' | 'game_plus_avatar' | 'blur_fill'.  Calm-rhythm rules enforced here:
      * the crop SIZE per avatar slot is locked (median over the clip) so the same avatar never ping-pongs loose/tight,
      * variety comes from speaker changes: consecutive shots with the same mode+slot are merged into one hold (hold_with_prev),
      * shots shorter than min_shot_s merge into the previous shot, centres do not jitter (jitter_px).
    Each layout: {start,end,mode,slot,panels:[{name,src_box,dst_box,face_dst}],caption:{zone,avoid},quality,notes,hold_with_prev}"""
    cfg = dict(PLAN_DEFAULTS)
    cfg.update(opts)
    OW, OH = cfg["out_size"]
    if src_size is None:
        raise ValueError("plan_layout needs src_size=(W,H)")
    W, H = src_size
    n = len(shots)
    if not (len(avatars_per_shot) == n and len(speakers) == n):
        raise ValueError("shots / avatars_per_shot / speakers must have the same length")

    # --- slots: speaker -> avatar index (left to right), by first appearance if not given
    slot_of: dict[str, int] = dict(slots or {})
    for sp in speakers:
        for name in ([sp] if isinstance(sp, str) else (sp or [])):
            if name not in slot_of:
                slot_of[name] = len(slot_of)

    # --- locked face height per slot (median across shots where that slot's avatar is seen)
    heights: dict[int, list[float]] = {}
    for avs in avatars_per_shot:
        good = sorted([a for a in avs if a["conf"] >= cfg["min_conf"]], key=lambda a: a["face"][0])
        for i, a in enumerate(good):
            heights.setdefault(i, []).append(a["face"][3])
    locked_h = {i: float(np.median(v)) for i, v in heights.items()}

    plan: list[dict] = []
    last_centre: dict[tuple, tuple] = {}
    for i, (shot, avs, sp) in enumerate(zip(shots, avatars_per_shot, speakers)):
        hint = modes[i] if modes else None
        good = sorted([a for a in avs if a["conf"] >= cfg["min_conf"]], key=lambda a: a["face"][0])
        names = [sp] if isinstance(sp, str) else list(sp or [])
        lay = {"start": _shot_t(shot, "start"), "end": _shot_t(shot, "end"), "mode": "blur_fill", "slot": None, "panels": [],
               "caption": {"zone": (0.12, 0.36), "avoid": []}, "quality": "ok", "notes": [], "hold_with_prev": False,
               "speaker": names[0] if names else None, "out_size": (OW, OH), "src_size": (W, H)}
        if isinstance(shot, dict):
            for k in ("f0", "f1"):
                if k in shot:
                    lay[k] = shot[k]

        def face_for(idx):
            a = good[idx]
            fx, fy, fw, fh = a["face"]
            lh = locked_h.get(idx, fh)
            if abs(lh - fh) / max(fh, 1) < 0.35:      # lock the zoom unless the avatar really moved a lot
                cx, cy = fx + fw / 2, fy + fh / 2
                fh2 = lh
                return (cx - fh2 * fw / fh / 2, cy - fh2 / 2, fh2 * fw / fh, fh2), a
            return a["face"], a

        def smooth(key, face):
            """anti-jitter: reuse the previous face centre when the avatar barely moved."""
            fx, fy, fw, fh = face
            c = (fx + fw / 2, fy + fh / 2)
            prev = last_centre.get(key)
            if prev and math.hypot(c[0] - prev[0], c[1] - prev[1]) < cfg["jitter_px"] * H:
                c = prev
            last_centre[key] = c
            return (c[0] - fw / 2, c[1] - fh / 2, fw, fh)

        if not good:
            lay["notes"].append("no avatar detected: blur_fill")
            lay["panels"] = [{"name": "main", "src_box": (0, 0, W, H), "dst_box": (0, 0, OW, OH), "face_dst": None}]
        else:
            big = max(good, key=lambda a: a["face"][3])
            is_game = hint == "game_plus_avatar" or (hint is None and big["face"][3] < cfg["game_face_frac"] * H)
            if is_game:
                # facecam / small avatar over a game or screen: game on top, avatar below
                slot = slot_of.get(names[0]) if names else None
                idx = slot if (slot is not None and slot < len(good)) else good.index(big)
                face, a = face_for(idx)
                face = smooth(("g", idx), face)
                gh_out = int(OH * cfg["game_split"])
                ah_out = OH - gh_out
                game_dst = (0, 0, OW, gh_out)
                av_dst = (0, gh_out, OW, ah_out)
                # game crop: full source height, window pushed away from the facecam strip (union of all detected avatars) when possible
                gw = min(W, H * OW / gh_out)
                ux0 = min(g["box"][0] for g in good)
                ux1 = max(g["box"][0] + g["box"][2] for g in good)
                x0 = (W - gw) / 2
                if (ux0 + ux1) / 2 < W / 2:
                    x0 = max(x0, ux1)
                else:
                    x0 = min(x0, ux0 - gw)
                x0 = min(max(0.0, x0), W - gw)
                gcrop = _clamp_box(x0, 0, gw, gw * gh_out / OW, W, H)
                acrop, q = _crop_around(face, (W, H), (av_dst[2], av_dst[3]), cfg["face_frac_game"], 0.58, cfg["max_upscale"] * 1.4)
                lay.update(mode="game_plus_avatar", slot=idx, quality=q)
                lay["panels"] = [
                    {"name": "game", "src_box": gcrop, "dst_box": game_dst, "face_dst": None},
                    {"name": "avatar", "src_box": acrop, "dst_box": av_dst, "face_dst": _map_box(a["face"], acrop, av_dst)},
                ]
                lay["caption"] = {"zone": (cfg["game_split"] - 0.03, cfg["game_split"] + 0.07), "avoid": [lay["panels"][1]["face_dst"]]}
                lay["notes"].append("small avatar vs frame: game_plus_avatar")
            elif len(good) >= 2 and (hint == "stacked" or (hint is None and len(names) >= 2)):
                # both react: two biggest avatars, left one on top (stable ordering)
                two = sorted(sorted(good, key=lambda a: -a["face"][3])[:2], key=lambda a: a["face"][0])
                pw, ph = OW, int(OH * cfg["stack_seam"])
                panels = []
                q_all = "ok"
                for k, a in enumerate(two):
                    idx = good.index(a)
                    face, _ = face_for(idx)
                    face = smooth(("s", idx), face)
                    dst = (0, 0 if k == 0 else ph, pw, ph)
                    crop, q = _crop_around(face, (W, H), (pw, ph), cfg["face_frac_stack"], 0.40 if k == 0 else 0.60, cfg["max_upscale"])
                    q_all = "soft" if q == "soft" else q_all
                    panels.append({"name": "top" if k == 0 else "bottom", "src_box": crop, "dst_box": dst,
                                   "face_dst": _map_box(a["face"], crop, dst)})
                lay.update(mode="stacked", slot=None, quality=q_all, panels=panels)
                lay["caption"] = {"zone": (cfg["stack_seam"] - 0.05, cfg["stack_seam"] + 0.05), "avoid": [p["face_dst"] for p in panels]}
            else:
                slot = slot_of.get(names[0], 0) if names else None
                idx = slot if (slot is not None and slot < len(good)) else good.index(big)
                if slot is not None and slot >= len(good):
                    lay["notes"].append("speaker slot not visible: used the biggest avatar")
                face, a = face_for(idx)
                face = smooth(("f", idx), face)
                crop, q = _crop_around(face, (W, H), (OW, OH), cfg["face_frac"], cfg["face_cy"], cfg["max_upscale"])
                dst = (0, 0, OW, OH)
                lay.update(mode="avatar_full", slot=idx, quality=q)
                lay["panels"] = [{"name": "main", "src_box": crop, "dst_box": dst, "face_dst": _map_box(a["face"], crop, dst)}]
                lay["caption"] = {"zone": (0.12, 0.36), "avoid": [lay["panels"][0]["face_dst"]]}
        plan.append(lay)

    # --- calm rhythm 1: merge too-short shots into the previous one
    merged: list[dict] = []
    for lay in plan:
        if merged and (lay["end"] - lay["start"]) < cfg["min_shot_s"]:
            merged[-1]["end"] = lay["end"]
            merged[-1]["notes"].append(f"absorbed a {lay['end'] - lay['start']:.2f}s shot (min_shot_s)")
            continue
        merged.append(lay)
    # --- calm rhythm 2: same mode + slot as the previous shot = one hold, not a cut
    for a, b in zip(merged, merged[1:]):
        if b["mode"] == a["mode"] and b["slot"] == a["slot"] and b["mode"] in ("avatar_full", "game_plus_avatar"):
            b["hold_with_prev"] = True
            for pa, pb in zip(a["panels"], b["panels"]):          # identical framing: no re-cut, no zoom change
                pb["src_box"], pb["dst_box"], pb["face_dst"] = pa["src_box"], pa["dst_box"], pa["face_dst"]
            b["caption"] = a["caption"]
    return merged


def with_cutaway(layout: dict, cutaway_bottom_frac: float = 0.46) -> dict:
    """Copy of a layout for a shot that shows a top cutaway panel: the caption is pinned just under the panel so it never
    fights the photo / label (pass the result to render_comic_captions(layouts=...))."""
    lay = dict(layout)
    lay["caption"] = {"zone": (cutaway_bottom_frac + 0.02, cutaway_bottom_frac + 0.12), "avoid": [], "pin": True}
    lay["notes"] = list(layout["notes"]) + ["cutaway on top: caption pinned under the panel"]
    return lay


def _blur_fill(frame, out_size):
    OW, OH = out_size
    H, W = frame.shape[:2]
    s = max(OW / W, OH / H)
    bg = cv2.resize(frame, (int(W * s) + 1, int(H * s) + 1), interpolation=cv2.INTER_AREA)
    x0, y0 = (bg.shape[1] - OW) // 2, (bg.shape[0] - OH) // 2
    bg = cv2.GaussianBlur(bg[y0:y0 + OH, x0:x0 + OW], (0, 0), 28)
    bg = (bg * 0.55).astype(np.uint8)
    fs = OW / W
    fg = cv2.resize(frame, (OW, int(H * fs)), interpolation=cv2.INTER_AREA if fs < 1 else cv2.INTER_CUBIC)
    y = (OH - fg.shape[0]) // 2
    bg[y:y + fg.shape[0]] = fg
    return bg


def compose_frame(frame_bgr: np.ndarray, layout: dict, out_size: tuple[int, int] | None = None) -> np.ndarray:
    """Render one source frame with one plan_layout() entry -> BGR frame of out_size.  Pure; used by the demo and by tests."""
    OW, OH = out_size or layout.get("out_size", (OUT_W, OUT_H))
    if layout["mode"] == "blur_fill" or not layout["panels"]:
        return _blur_fill(frame_bgr, (OW, OH))
    out = np.zeros((OH, OW, 3), np.uint8)
    sx, sy = OW / layout["out_size"][0], OH / layout["out_size"][1]
    for p in layout["panels"]:
        x, y, w, h = p["src_box"]
        dx, dy, dw, dh = (int(round(v)) for v in (p["dst_box"][0] * sx, p["dst_box"][1] * sy, p["dst_box"][2] * sx, p["dst_box"][3] * sy))
        crop = frame_bgr[y:y + h, x:x + w]
        interp = cv2.INTER_AREA if dw < w else cv2.INTER_CUBIC
        out[dy:dy + dh, dx:dx + dw] = cv2.resize(crop, (dw, dh), interpolation=interp)
    if layout["mode"] == "stacked":                                # thin seam line so the two panels read as two
        y = int(OH * 0.5)
        out[y - 2:y + 2] = (255, 255, 255)
    return out


# --------------------------------------------------------------------------------------------------------------------
# 3. Comic captions
# --------------------------------------------------------------------------------------------------------------------
FONT_FILES = {
    "Bangers": FONTS_DIR / "Bangers-Regular.ttf",          # OFL 1.1 (Google Fonts)  -- default: comic, condensed, heavy
    "Anton": FONTS_DIR / "Anton-Regular.ttf",              # OFL 1.1
    "Lilita One": FONTS_DIR / "LilitaOne-Regular.ttf",     # OFL 1.1
    "Luckiest Guy": FONTS_DIR / "LuckiestGuy-Regular.ttf", # Apache 2.0
    "Bowlby One": FONTS_DIR / "BowlbyOne-Regular.ttf",     # OFL 1.1
    "Impact": Path(r"C:\Windows\Fonts\impact.ttf"),        # system font, not redistributable: fallback only
}
# Rendered cap height (px) of "HEHEH" at s100 through ffmpeg/libass, measured per font (vtuber_work/calib.py); fs = cap_px / (value/100)
FS_CAP_PX = {"Bangers": 42, "Anton": 49, "Lilita One": 61, "Luckiest Guy": 58, "Bowlby One": 48, "Impact": 65}
# Named hue families: (name, [light variant, dark variant]).  Outer stroke must separate from the footage; the black inner stroke
# keeps the white fill readable on anything, so the outer colour is chosen purely for speaker identity + visibility.
PALETTE = {
    "red":    ("#FF1F3D", "#D80F2E"),
    "pink":   ("#FF4FA3", "#E0278A"),
    "orange": ("#FF8A00", "#E06A00"),
    "yellow": ("#FFD400", "#F2B600"),
    "green":  ("#2EE56F", "#12B84F"),
    "cyan":   ("#18D6FF", "#0AA9DB"),
    "blue":   ("#2F8CFF", "#1666E0"),
    "purple": ("#A45CFF", "#7F36E0"),
}
_HUE_FAMILY = [(0, "red"), (8, "orange"), (22, "yellow"), (38, "green"), (82, "cyan"), (100, "blue"), (130, "purple"), (150, "pink"), (172, "red")]
DEFAULT_ORDER = ["red", "blue", "green", "orange", "purple", "cyan", "yellow", "pink"]

STYLE = {
    "font": "Bangers",
    "cap_frac": 0.050,           # cap height / frame height (reference: 51 px of 1080 = 4.7%)
    "cap_frac_stack": 0.042,
    "max_width_frac": 0.84,      # widest line / frame width (reference 84%)
    "max_lines": 2,
    "max_words": 6,
    "min_words_split": 7,
    "outer_px_frac": 0.0075,     # coloured stroke thickness (reference ~8 px of 1080 = 0.74% of H)
    "inner_px_frac": 0.0065,     # black stroke thickness
    "shadow_px_frac": 0.004,
    "pop_from": 0.90, "pop_over": 1.05, "pop_ms": 80, "settle_ms": 60,
    "fade_out_ms": 30,
    "lead_s": 0.05,              # card shows this much before the speech starts
    "min_card_s": 0.7,
    "uppercase": True,
    "tilt_deg": 0.0,
    "safe_top": 0.08, "safe_bottom": 0.78,   # Shorts UI covers the bottom ~20% and the top ~8%
    "anchor_candidates": (0.24, 0.17, 0.31, 0.38, 0.72, 0.76),   # caption centre y fractions tried in order
}


def _hex_to_ass(hexcol: str) -> str:
    h = hexcol.lstrip("#")
    return f"&H{h[4:6]}{h[2:4]}{h[0:2]}&".upper().replace("&H", "&H", 1)


def _hue_family(hue_cv: int | None) -> str | None:
    if hue_cv is None:
        return None
    fam = "red"
    for start, name in _HUE_FAMILY:
        if hue_cv >= start:
            fam = name
    return fam


def speaker_palette(speakers: Sequence[str], hues: dict | None = None, bg_luma: dict | float | None = None) -> dict[str, str]:
    """Outline colour per speaker.  `hues` {speaker: OpenCV hue of their hair} -> the closest family, distinct per speaker
    (a speaker keeps the complement-free family of their avatar so viewers map colour -> character at a glance).
    `bg_luma` (0..1, global or per speaker): bright footage gets the deeper variant, dark footage the brighter one."""
    used: set[str] = set()
    out: dict[str, str] = {}
    order = list(DEFAULT_ORDER)
    for sp in speakers:
        fam = _hue_family((hues or {}).get(sp))
        if fam is None or fam in used:
            fam = next((f for f in ([fam] if fam and fam not in used else []) + order if f not in used), order[0])
        used.add(fam)
        luma = bg_luma.get(sp) if isinstance(bg_luma, dict) else bg_luma
        light, dark = PALETTE[fam]
        out[sp] = dark if (luma is not None and luma > 0.62) else light
    return out


def _font_path(name: str) -> Path:
    p = FONT_FILES.get(name)
    if p and Path(p).is_file():
        return Path(p)
    for alt in ("Bangers", "Anton", "Impact"):
        q = FONT_FILES[alt]
        if Path(q).is_file():
            return Path(q)
    raise FileNotFoundError("no caption font available")


def _clean(text: str, upper: bool) -> str:
    t = re.sub(r"[\u2018\u2019]", "'", text)
    t = re.sub(r"[\u201c\u201d]", '"', t)
    t = re.sub(r"[^\w\s'\",.!?:;%$&+\-\u2026()/#@]", "", t, flags=re.UNICODE)       # drops emoji and symbols the font lacks
    t = re.sub(r"\s+", " ", t).strip()
    return t.upper() if upper else t


def _balance_lines(words: list[str], font: ImageFont.FreeTypeFont, max_w: float, max_lines: int) -> list[str] | None:
    """Break into <= max_lines lines, widest line minimised, top line >= bottom line (pyramid like the reference)."""
    def width(ws):
        return font.getlength(" ".join(ws))
    if width(words) <= max_w:
        return [" ".join(words)]
    best = None
    for k in range(1, len(words)):
        a, b = words[:k], words[k:]
        wa, wb = width(a), width(b)
        if max(wa, wb) > max_w:
            continue
        score = max(wa, wb) + (0.15 * (wb - wa) if wb > wa else 0)
        if best is None or score < best[0]:
            best = (score, [" ".join(a), " ".join(b)])
    return best[1] if best else None


def split_cards(cues: Sequence[dict], *, max_words: int = 6, max_lines: int = 2, min_card_s: float = 0.7, lead_s: float = 0.05,
                upper: bool = True) -> list[dict]:
    """cues [{start,end,text,speaker, words?:[{w,start,end}]}] -> cards [{start,end,text,speaker}] with <= max_words words.
    Splits at punctuation first, then evenly; times follow word timings when given, else character-weighted.  Cards never overlap
    and are extended to min_card_s when the next card leaves room."""
    cards: list[dict] = []
    for cue in cues:
        text = _clean(cue.get("text", ""), upper)
        if not text:
            continue
        words = text.split(" ")
        wt = cue.get("words")
        t0, t1 = float(cue["start"]), float(cue["end"])
        # chunking: prefer breaks after , . ! ? ; : when the chunk is already >= 2 words
        chunks: list[list[int]] = []
        cur: list[int] = []
        for i, w in enumerate(words):
            cur.append(i)
            left = len(words) - i - 1
            hard = (bool(re.search(r"[.!?;:]$", w)) and len(cur) >= 2 and left >= 2) or (w.endswith(",") and len(cur) >= 4 and left >= 3)
            if len(cur) >= max_words or hard:
                chunks.append(cur)
                cur = []
        if cur:
            chunks.append(cur)
        # fold a dangling 1-word chunk into its neighbour when it fits
        fixed: list[list[int]] = []
        for c in chunks:
            if fixed and len(c) == 1 and len(fixed[-1]) < max_words:
                fixed[-1] += c
            else:
                fixed.append(c)
        chunks = fixed
        tot_chars = sum(len(w) + 1 for w in words)
        pos = 0
        for c in chunks:
            if wt and len(wt) == len(words):
                s, e = float(wt[c[0]]["start"]), float(wt[c[-1]]["end"])
            else:
                before = sum(len(words[i]) + 1 for i in range(c[0]))
                upto = sum(len(words[i]) + 1 for i in range(c[-1] + 1))
                s, e = t0 + (t1 - t0) * before / tot_chars, t0 + (t1 - t0) * upto / tot_chars
            piece = " ".join(words[i] for i in c).strip(" ,;:")
            cards.append({"start": max(0.0, s - lead_s), "end": e, "text": piece, "speaker": cue.get("speaker")})
    cards.sort(key=lambda c: c["start"])
    for i, c in enumerate(cards):                      # no overlap, minimum duration when there is room
        nxt = cards[i + 1]["start"] if i + 1 < len(cards) else None
        if nxt is not None and c["end"] > nxt:
            c["end"] = nxt
        if c["end"] - c["start"] < min_card_s:
            c["end"] = c["start"] + min_card_s if nxt is None else min(c["start"] + min_card_s, nxt)
    return cards


@dataclass
class _Fit:
    lines: list[str]
    size_em: float          # PIL em size in px
    ass_fs: float           # \fs value for libass
    width: float
    height: float
    cap_px: float


def _fit_card(text: str, font_name: str, out_w: int, out_h: int, cap_frac: float, st: dict) -> _Fit:
    path = _font_path(font_name)
    probe = ImageFont.truetype(str(path), 200)
    cap200 = probe.getbbox("H")[3] - probe.getbbox("H")[1]
    asc, desc = probe.getmetrics()
    em = cap_frac * out_h / (cap200 / 200)
    max_w = st["max_width_frac"] * out_w
    words = text.split(" ")
    while em > 24:
        font = ImageFont.truetype(str(path), max(8, int(round(em))))
        lines = _balance_lines(words, font, max_w, st["max_lines"])
        if lines and len(lines) <= st["max_lines"]:
            break
        em *= 0.95
    else:
        lines = [text]
    font = ImageFont.truetype(str(path), max(8, int(round(em))))
    wmax = max(font.getlength(l) for l in lines)
    line_h = (font.getmetrics()[0] + font.getmetrics()[1]) * 0.86
    cap_per_fs = FS_CAP_PX.get(font_name, 42 * (cap200 / 200) / 0.70) / 100       # measured: rendered cap px per 1 unit of \fs (libass)
    ass_fs = (cap200 / 200 * em) / cap_per_fs
    return _Fit(lines, em, ass_fs, wmax, line_h * len(lines), cap200 / 200 * em)


def _rect_overlap(a, b) -> float:
    if a is None or b is None:
        return 0.0
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    return ix * iy


def _eye_mouth_box(face):
    """Region of a face box that must stay readable: eyes to chin (rows 30..95%), inner 90% of the width."""
    if face is None:
        return None
    x, y, w, h = face
    return (x + 0.05 * w, y + 0.30 * h, 0.90 * w, 0.65 * h)


def place_caption(fit: _Fit, layout: dict | None, out_size, st: dict) -> tuple[float, float, str]:
    """Pick the caption centre (cx, cy) in output px.  Stacked / game layouts pin it to the seam; otherwise try
    st['anchor_candidates'] and keep the first one that does not cover eyes / mouth, preferring the zone of the layout."""
    OW, OH = out_size
    cx = OW / 2
    if layout is not None and (layout["mode"] in ("stacked", "game_plus_avatar") or layout["caption"].get("pin")):
        z = layout["caption"]["zone"]
        return cx, OH * (z[0] + z[1]) / 2, "seam"
    avoid = [_eye_mouth_box(f) for f in (layout["caption"]["avoid"] if layout else [])]
    best = None
    for fy in st["anchor_candidates"]:
        cy = fy * OH
        r = (cx - fit.width / 2, cy - fit.height / 2, fit.width, fit.height)
        if r[1] < st["safe_top"] * OH or r[1] + r[3] > st["safe_bottom"] * OH:
            continue
        ov = sum(_rect_overlap(r, a) for a in avoid)
        if best is None or ov < best[0]:
            best = (ov, cx, cy)
        if ov == 0:
            break
    if best is None:
        return cx, st["anchor_candidates"][0] * OH, "default"
    return best[1], best[2], ("clear" if best[0] == 0 else f"overlap{int(best[0])}")


def _ass_time(t: float) -> str:
    t = max(0.0, t)
    cs = int(round(t * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def _ass_escape(s: str) -> str:
    return s.replace("\\", "").replace("{", "(").replace("}", ")")


def render_comic_captions(cues: Sequence[dict], speakers: Sequence[str] | dict, style: dict | None = None, *,
                          layouts: Sequence[dict] | None = None, out_size: tuple[int, int] = (OUT_W, OUT_H),
                          hues: dict | None = None, bg_luma: dict | float | None = None, return_cards: bool = False):
    """Comic caption ASS.  Look: heavy uppercase font, WHITE fill, BLACK inner stroke, thick per-speaker COLOUR outer stroke
    (two stacked Dialogue layers, same pop transform), soft shadow; <= 2 lines, <= 6 words per card; pop 90% -> 105% -> 100%
    in 80+60 ms, 30 ms fade-out; caption centred, in the upper third (never below the Shorts UI line), moved off eyes / mouth
    when `layouts` (plan_layout output) tell where the faces are; pinned to the seam in stacked / game_plus_avatar layouts;
    cards crossing a layout change are split at the cut (the 2nd part does not re-pop).
    `speakers` is a list of names or a {name: "#RRGGBB"} mapping (explicit colours win over the auto palette).
    Returns the ASS text (or (ass, cards) with return_cards=True).  Burn with ffmpeg: -vf "<ass_filter(path)>"."""
    st = dict(STYLE)
    st.update(style or {})
    OW, OH = out_size
    if isinstance(speakers, dict):
        explicit = dict(speakers)
        names = list(explicit)
    else:
        explicit, names = {}, list(speakers)
    for c in cues:
        if c.get("speaker") and c["speaker"] not in names:
            names.append(c["speaker"])
    pal = speaker_palette([n for n in names if n not in explicit], hues, bg_luma)
    pal.update(explicit)
    cards = split_cards(cues, max_words=st["max_words"], max_lines=st["max_lines"], min_card_s=st["min_card_s"], lead_s=st["lead_s"], upper=st["uppercase"])
    fam = st["font"] if st["font"] in FONT_FILES else "Bangers"
    path = _font_path(fam)
    fam_name = fam if Path(FONT_FILES.get(fam, "")).is_file() else path.stem.split("-")[0]

    def layout_at(t):
        for lay in layouts or []:
            if lay["start"] - 1e-6 <= t < lay["end"] - 1e-6:
                return lay
        return None

    ev: list[str] = []
    for card in cards:
        # split at layout boundaries
        segs = []
        t0 = card["start"]
        for lay in layouts or []:
            if t0 < lay["end"] < card["end"] - 0.12 and lay["end"] > t0 + 0.12:
                segs.append((t0, lay["end"]))
                t0 = lay["end"]
        segs.append((t0, card["end"]))
        for si, (a, b) in enumerate(segs):
            lay = layout_at(a + 0.01)
            stacked = bool(lay and (lay["mode"] in ("stacked", "game_plus_avatar") or lay["caption"].get("pin")))
            fit = _fit_card(card["text"], fam, OW, OH, st["cap_frac_stack"] if stacked else st["cap_frac"], st)
            cx, cy, why = place_caption(fit, lay, (OW, OH), st)
            col = pal.get(card["speaker"], PALETTE["red"][0]) if card["speaker"] else "#FFD400"
            outer = max(2, round(st["outer_px_frac"] * OH + st["inner_px_frac"] * OH))
            inner = max(2, round(st["inner_px_frac"] * OH))
            txt = "\\N".join(_ass_escape(l) for l in fit.lines)
            pop = ""
            if si == 0:
                p0, p1, ov = int(st["pop_from"] * 100), 100, int(st["pop_over"] * 100)
                pop = (f"\\fscx{p0}\\fscy{p0}\\t(0,{st['pop_ms']},\\fscx{ov}\\fscy{ov})"
                       f"\\t({st['pop_ms']},{st['pop_ms'] + st['settle_ms']},\\fscx{p1}\\fscy{p1})")
            fad = f"\\fad(0,{st['fade_out_ms']})"
            tilt = f"\\frz{st['tilt_deg']}" if st["tilt_deg"] else ""
            common = f"\\an5\\pos({cx:.0f},{cy:.0f}){tilt}{pop}{fad}\\fs{fit.ass_fs:.1f}\\b0\\fsp0"
            sh = round(st["shadow_px_frac"] * OH)
            # layer 0: colour outer stroke (+ shadow);  layer 1: black inner stroke + white fill
            ev.append(f"Dialogue: 0,{_ass_time(a)},{_ass_time(b)},Comic,,0,0,0,,{{{common}\\bord{outer}\\shad{sh}\\1c{_hex_to_ass(col)}\\3c{_hex_to_ass(col)}\\4c&H000000&\\4a&H70&}}{txt}")
            ev.append(f"Dialogue: 1,{_ass_time(a)},{_ass_time(b)},Comic,,0,0,0,,{{{common}\\bord{inner}\\shad0\\1c&HFFFFFF&\\3c&H000000&}}{txt}")
    head = (f"[Script Info]\nScriptType: v4.00+\nPlayResX: {OW}\nPlayResY: {OH}\nWrapStyle: 2\nScaledBorderAndShadow: yes\nYCbCr Matrix: None\n\n"
            f"[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
            f"ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
            f"Style: Comic,{fam_name},60,&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,6,0,5,10,10,10,1\n\n"
            f"[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n")
    ass = head + "\n".join(ev) + "\n"
    return (ass, cards) if return_cards else ass


def ass_filter(ass_path: str | Path, fonts_dir: str | Path | None = None) -> str:
    """ffmpeg -vf fragment that burns `ass_path` using the bundled caption fonts (Windows-safe escaping)."""
    def esc(p):
        return str(Path(p)).replace("\\", "/").replace(":", r"\:").replace("'", r"\'")
    return f"ass='{esc(ass_path)}':fontsdir='{esc(fonts_dir or FONTS_DIR)}'"


# --------------------------------------------------------------------------------------------------------------------
# 4. Cutaways
# --------------------------------------------------------------------------------------------------------------------
@dataclass
class Cutaway:
    """Lazy RGBA overlay sequence for a photo cutaway.  Frame size = (width, height) of the PANEL region; place it at (x, y) of
    the output (top of the frame).  `frame(i)` -> RGBA PIL image, `write_png_sequence(dir)` -> pattern for ffmpeg."""
    width: int
    height: int
    x: int
    y: int
    fps: int
    n_frames: int
    in_frames: int
    out_frames: int
    _render: object = field(repr=False, default=None)

    def frame(self, i: int) -> Image.Image:
        return self._render(max(0, min(self.n_frames - 1, i)))

    def __iter__(self):
        for i in range(self.n_frames):
            yield self.frame(i)

    def write_png_sequence(self, out_dir: str | Path, prefix: str = "cut_") -> str:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        for i in range(self.n_frames):
            self.frame(i).save(d / f"{prefix}{i:04d}.png", compress_level=1)
        return str(d / f"{prefix}%04d.png")


CUTAWAY_DEFAULTS = {
    "out_size": (OUT_W, OUT_H), "panel_h_frac": 0.40, "fps": 30, "dur": 2.0, "pop_in_frames": 4, "pop_out_frames": 3,
    "border_px": 10, "burst": True, "burst_seed": 7, "label_color": "#FFD400", "label_font": "Bangers", "label_cap_frac": 0.038,
    "label_tilt": -2.0, "ken_burns": 0.05, "shake_px": 7, "font_color_text": "#FFFFFF",
}


def _cover(img: Image.Image, w: int, h: int, zoom: float = 1.0) -> Image.Image:
    """Resize-and-crop `img` to exactly (w,h) (centre crop), zoomed by `zoom` (>= 1)."""
    s = max(w / img.width, h / img.height) * zoom
    r = img.resize((max(w, int(img.width * s) + 1), max(h, int(img.height * s) + 1)), Image.LANCZOS)
    x, y = (r.width - w) // 2, (r.height - h) // 2
    return r.crop((x, y, x + w, y + h))


def _burst_layer(w: int, h: int, seed: int) -> Image.Image:
    """Comic impact lines: black wedges (white hairline edge) shooting inward from the panel border, never reaching the centre 60%."""
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    rnd = random.Random(seed)
    cx, cy = w / 2, h / 2
    n = 34
    for k in range(n):
        ang = 2 * math.pi * (k + rnd.uniform(-0.3, 0.3)) / n
        dx, dy = math.cos(ang), math.sin(ang)
        # entry point on the border, tip towards the centre
        t_edge = 1 / max(abs(dx) / (w / 2), abs(dy) / (h / 2))
        depth = rnd.uniform(0.18, 0.34)
        base = (cx + dx * t_edge * 1.05, cy + dy * t_edge * 1.05)
        tip = (cx + dx * t_edge * (1 - depth), cy + dy * t_edge * (1 - depth))
        wid = rnd.uniform(0.012, 0.03) * max(w, h)
        px, py = -dy * wid, dx * wid
        poly = [(base[0] + px, base[1] + py), (base[0] - px, base[1] - py), tip]
        d.polygon(poly, fill=(10, 10, 10, 235))
    return layer


def _label_img(label: str, w_max: int, cap_px: float, color: str, font_name: str, tilt: float) -> Image.Image:
    path = _font_path(font_name)
    probe = ImageFont.truetype(str(path), 200)
    cap200 = probe.getbbox("H")[3] - probe.getbbox("H")[1]
    em = cap_px / (cap200 / 200)
    text = _clean(label, True)
    while em > 20:
        font = ImageFont.truetype(str(path), int(em))
        if font.getlength(text) <= w_max * 0.86:
            break
        em *= 0.94
    font = ImageFont.truetype(str(path), int(em))
    stroke = max(4, int(em * 0.11))
    tw = int(font.getlength(text)) + 2 * stroke + 60
    th = int(sum(font.getmetrics()) * 1.0) + 2 * stroke + 28
    plate = Image.new("RGBA", (tw + 24, th + 24), (0, 0, 0, 0))
    d = ImageDraw.Draw(plate)
    d.rounded_rectangle((14, 14, tw + 14, th + 14), radius=int(th * 0.22), fill=(0, 0, 0, 120))              # drop shadow
    d.rounded_rectangle((6, 6, tw + 6, th + 6), radius=int(th * 0.22), fill=color, outline=(10, 10, 10, 255), width=6)
    d.text((6 + tw / 2, 6 + th / 2 + 2), text, font=font, fill="white", stroke_width=stroke, stroke_fill=(10, 10, 10, 255), anchor="mm")
    return plate.rotate(tilt, expand=True, resample=Image.BICUBIC)


def make_cutaway(image_png: str | Path | Image.Image, label: str, anim: dict | None = None) -> Cutaway:
    """Photo cutaway panel at the top of the frame: the photo (centre-cover, slow Ken-Burns zoom, small impact shake on entry),
    a white+black frame, comic burst lines, and a CLEAN label plate (solid colour, heavy comic font, black stroke, slight tilt,
    never over the photo's centre).  Pops in over `pop_in_frames` (<= 4) and out over `pop_out_frames` (<= 4); total <= 2.5 s.
    anim keys: see CUTAWAY_DEFAULTS (out_size, panel_h_frac, fps, dur, pop_in_frames, pop_out_frames, label_color, burst ...)."""
    a = dict(CUTAWAY_DEFAULTS)
    a.update(anim or {})
    OW, OH = a["out_size"]
    fps = int(a["fps"])
    dur = min(float(a["dur"]), 2.5)
    n = max(8, int(round(dur * fps)))
    pin = min(4, max(1, int(a["pop_in_frames"])))
    pout = min(4, max(1, int(a["pop_out_frames"])))
    ph = int(OH * a["panel_h_frac"])
    img = image_png if isinstance(image_png, Image.Image) else Image.open(image_png)
    if img.mode == "RGBA":                                   # transparent sticker/photo: put it on a blurred cover of itself
        flat = Image.new("RGB", img.size, (238, 232, 222))
        flat.paste(img, mask=img.split()[3])
        bgp = _cover(flat, OW, ph, 1.6).filter(ImageFilter.GaussianBlur(24))
        fg = flat.copy()
        fg.thumbnail((int(OW * 0.8), int(ph * 0.85)), Image.LANCZOS)
        bgp.paste(fg, ((OW - fg.width) // 2, (ph - fg.height) // 2))
        img = bgp
    img = img.convert("RGB")
    burst = _burst_layer(OW, ph, a["burst_seed"]) if a["burst"] else None
    label_plate = _label_img(label, OW, a["label_cap_frac"] * OH, a["label_color"], a["label_font"], a["label_tilt"]) if label else None
    pad = 0                                                  # panel bleeds to the frame edges like the reference
    total_h = ph + (label_plate.height // 2 if label_plate else 0) + 6
    border = int(a["border_px"])

    def render(i: int) -> Image.Image:
        # --- animation curve: scale 0.78 -> 1.05 -> 1.0 over pin frames, 1.0 -> 0.85 + fade over pout frames
        if i < pin:
            u = (i + 1) / pin
            sc = 0.78 + (1.05 - 0.78) * u if u < 1 else 1.0
            sc = 0.78 + 0.27 * u
            alpha = min(1.0, 0.35 + 0.65 * u)
        elif i == pin:
            sc, alpha = 1.02, 1.0
        elif i >= n - pout:
            u = (i - (n - pout) + 1) / pout
            sc, alpha = 1.0 - 0.15 * u, 1.0 - u
        else:
            sc, alpha = 1.0, 1.0
        kb = 1.0 + a["ken_burns"] * (i / max(1, n - 1))
        panel = _cover(img, OW, ph, kb).convert("RGBA")
        if burst is not None:
            panel.alpha_composite(burst)
        d = ImageDraw.Draw(panel)
        d.rectangle((0, 0, OW - 1, ph - 1), outline=(10, 10, 10, 255), width=border)
        d.rectangle((border, border, OW - 1 - border, ph - 1 - border), outline=(255, 255, 255, 255), width=max(3, border // 2))
        canvas = Image.new("RGBA", (OW, total_h), (0, 0, 0, 0))
        canvas.alpha_composite(panel, (0, 0))
        if label_plate is not None:
            # label slides up from the panel with the pop (second half of the pop-in, so the photo lands first)
            lu = min(1.0, max(0.0, (i - 1) / max(1, pin)))
            ly = int(ph - label_plate.height * 0.5 + (1 - lu) * 26)
            lp = label_plate
            if lu < 1.0:
                lp = lp.copy()
                lp.putalpha(lp.getchannel("A").point(lambda v: int(v * (0.3 + 0.7 * lu))))
            canvas.alpha_composite(lp, ((OW - lp.width) // 2, ly))
        # pop transform (scale about the top-centre so the panel grows downward from the frame edge)
        if abs(sc - 1.0) > 1e-3:
            nw, nh = int(OW * sc), int(total_h * sc)
            rs = canvas.resize((nw, nh), Image.BICUBIC)
            c2 = Image.new("RGBA", (OW, total_h), (0, 0, 0, 0))
            c2.alpha_composite(rs, ((OW - nw) // 2, 0)) if nw <= OW else c2.paste(rs.crop(((nw - OW) // 2, 0, (nw - OW) // 2 + OW, min(nh, total_h))), (0, 0))
            canvas = c2
        if i < 3 and a["shake_px"]:                         # 3-frame impact shake
            sx = int(a["shake_px"] * (1 - i / 3) * (-1 if i % 2 else 1))
            c3 = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
            c3.alpha_composite(canvas, (max(sx, 0), 0)) if sx >= 0 else c3.alpha_composite(canvas.crop((-sx, 0, OW, total_h)), (0, 0))
            canvas = c3
        if alpha < 1.0:
            canvas.putalpha(canvas.getchannel("A").point(lambda v: int(v * alpha)))
        return canvas

    return Cutaway(width=OW, height=total_h, x=0, y=0, fps=fps, n_frames=n, in_frames=pin, out_frames=pout, _render=render)


def overlay_rgba(base_bgr: np.ndarray, rgba: Image.Image, x: int = 0, y: int = 0) -> np.ndarray:
    """Alpha-composite a PIL RGBA image onto a BGR frame (in place on a copy)."""
    out = base_bgr.copy()
    arr = np.asarray(rgba)
    h, w = arr.shape[:2]
    h = min(h, out.shape[0] - y)
    w = min(w, out.shape[1] - x)
    a = arr[:h, :w, 3:4].astype(np.float32) / 255
    rgb = arr[:h, :w, :3][..., ::-1].astype(np.float32)
    roi = out[y:y + h, x:x + w].astype(np.float32)
    out[y:y + h, x:x + w] = (rgb * a + roi * (1 - a)).astype(np.uint8)
    return out
