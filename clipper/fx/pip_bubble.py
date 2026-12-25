"""pip_bubble: picture-in-picture bubble (+-30% lebar, ~324px) di pojok atas.
Wajah lawan bicara / reaktor muncul dengan animasi pop kecil, tanpa bar pemisah tebal.
Cocok saat speaker masih bicara sambil lawan bicara bereaksi.
Params: dur (<= 2.0s), target (speaker name / 'others'), corner ('top_right' | 'top_left').
"""
from __future__ import annotations

import math
from pathlib import Path
import cv2
import numpy as np

from ._common import ease_out, paste

KIND = "post"
DEFAULTS = {"dur": 1.8, "corner": "top_right", "diameter": 324}


def get_reactor_crop(raw_frame: np.ndarray, rx: float, ry: float, fh: float, size: int) -> np.ndarray:
    """Crop square face region with proper headroom and resize to size x size."""
    h, w = raw_frame.shape[:2]
    box_s = max(int(fh * 1.8), int(h * 0.35))
    x0 = int(rx - box_s / 2)
    y0 = int(ry - box_s * 0.45)  # headroom
    x1 = x0 + box_s
    y1 = y0 + box_s

    # Clamp and pad if needed
    pad_top = max(0, -y0)
    pad_bot = max(0, y1 - h)
    pad_left = max(0, -x0)
    pad_right = max(0, x1 - w)

    cx0 = max(0, x0)
    cy0 = max(0, y0)
    cx1 = min(w, x1)
    cy1 = min(h, y1)

    crop = raw_frame[cy0:cy1, cx0:cx1]
    if pad_top or pad_bot or pad_left or pad_right:
        crop = cv2.copyMakeBorder(crop, pad_top, pad_bot, pad_left, pad_right, cv2.BORDER_REFLECT)

    if crop.shape[0] != size or crop.shape[1] != size:
        crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_LANCZOS4)
    return crop


def make_circle_bubble(crop: np.ndarray, size: int) -> np.ndarray:
    """Apply circular anti-aliased mask and subtle 3px outer border. Returns BGRA image."""
    bgra = cv2.cvtColor(crop, cv2.COLOR_BGR2BGRA)
    radius = size // 2
    center = (radius, radius)

    # Circular mask with smooth anti-aliasing
    mask = np.zeros((size, size), dtype=np.uint8)
    cv2.circle(mask, center, radius - 2, 255, -1, lineType=cv2.LINE_AA)
    bgra[:, :, 3] = mask

    # Subtle double border (1px dark outer ring, 3px clean white inner ring)
    cv2.circle(bgra, center, radius - 1, (40, 40, 40, 255), 1, lineType=cv2.LINE_AA)
    cv2.circle(bgra, center, radius - 3, (255, 255, 255, 255), 3, lineType=cv2.LINE_AA)
    return bgra


def post(canvas: np.ndarray, ev: dict, t: float, ctx: dict) -> np.ndarray:
    params = {**DEFAULTS, **(ev.get("params") or {})}
    dur = min(2.5, float(params.get("dur", 1.8)))
    if t < 0 or t > dur:
        return canvas

    raw_frame = ctx.get("raw_frame")
    if raw_frame is None:
        return canvas

    size = int(params.get("diameter", 324))

    # Determine reactor location
    # Priority: ctx['reactor_xy'] -> ctx['second_face'] -> entry second face
    rx, ry, r_fh = None, None, 200.0
    if ctx.get("reactor_xy"):
        rx, ry = ctx["reactor_xy"]
        r_fh = ctx.get("reactor_fh", 200.0)
    elif ctx.get("second_face"):
        rx, ry, r_fh = ctx["second_face"][:3]
    elif ctx.get("_entry", {}).get("second"):
        sec = ctx["_entry"]["second"]
        rx, ry, r_fh = sec[0], sec[1], sec[2]
    else:
        # Fallback to opposite side of active speaker in 16:9 frame
        cx = ctx.get("_entry", {}).get("cx", 960)
        rx = 480 if cx > 960 else 1440
        ry = 540
        r_fh = 220.0

    crop = get_reactor_crop(raw_frame, rx, ry, r_fh, size)
    bubble_img = make_circle_bubble(crop, size)

    # Pop-in and pop-out animation
    pop_in_s = 0.14
    pop_out_s = 0.12
    if t < pop_in_s:
        k = t / pop_in_s
        scale = 0.2 + 0.85 * ease_out(k)
        alpha = min(1.0, k * 1.5)
    elif t > dur - pop_out_s:
        k = (dur - t) / pop_out_s
        scale = max(0.0, k)
        alpha = max(0.0, k)
    else:
        scale = 1.0
        alpha = 1.0

    # Placement coordinates (safe zone)
    corner = params.get("corner", "top_right")
    radius = size // 2
    if corner == "top_left":
        pos_x = radius + 40
    else:
        pos_x = 1080 - radius - 40
    pos_y = 300  # Below title overlay, above captions

    # Avoid timer overlap if tc_rect intersects
    tc = ctx.get("tc_rect")
    if tc:
        tc_x, tc_y, tc_w, tc_h = tc
        if abs(pos_x - (tc_x + tc_w / 2)) < (radius + tc_w / 2) and abs(pos_y - (tc_y + tc_h / 2)) < (radius + tc_h / 2):
            pos_y = max(380, tc_y + tc_h + radius + 10)

    paste(canvas, bubble_img, pos_x, pos_y, scale=scale, alpha=alpha)
    return canvas
