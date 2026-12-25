"""zoom_blur: radial-ish zoom blur accent (3 scaled copies blended).  params: dur (0.35), mode zoom_in | zoom_out | whip (horizontal motion blur), flash (0..1 white peak).
Also the hook -> clip transition (sheet_render picks a different mode per clip of a batch)."""
import cv2
import numpy as np

KIND = "post"
MODES = ("zoom_in", "zoom_out", "whip", "flash_zoom")


def post(canvas, ev, t, ctx):
    p = ev.get("params") or {}
    dur = float(p.get("dur", 0.35))
    if t < 0 or t > dur:
        return canvas
    mode = p.get("mode", "zoom_in")
    k = np.sin(np.pi * t / dur)
    h, w = canvas.shape[:2]
    acc = canvas.astype("float32")
    if mode == "whip":
        for s in (1, 2, 3):
            M = np.float32([[1, 0, s * 40 * k * float(p.get("dir", 1))], [0, 1, 0]])
            acc += cv2.warpAffine(canvas, M, (w, h), borderMode=cv2.BORDER_REFLECT).astype("float32")
    else:
        sgn = -1.0 if mode == "zoom_out" else 1.0
        for s in (1.03, 1.06, 1.09):
            M = cv2.getRotationMatrix2D((w / 2, h / 2), 0, 1 + sgn * (s - 1) * k)
            acc += cv2.warpAffine(canvas, M, (w, h), borderMode=cv2.BORDER_REFLECT).astype("float32")
    out = acc / 4.0
    fl = float(p.get("flash", 0.6 if mode == "flash_zoom" else 0.0))
    if fl > 0:
        out = out * (1 - fl * k) + 255.0 * fl * k
    return np.clip(out, 0, 255).astype("uint8")
