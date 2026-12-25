"""vignette_pulse: darkening ring that pulses once.  params: dur (0.6)."""
import numpy as np

KIND = "post"
_mask = {}


def post(canvas, ev, t, ctx):
    dur = float((ev.get("params") or {}).get("dur", 0.6))
    if t < 0 or t > dur:
        return canvas
    h, w = canvas.shape[:2]
    if (h, w) not in _mask:
        yy, xx = np.mgrid[0:h, 0:w].astype("float32")
        r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
        _mask[(h, w)] = np.clip((r - 0.45) / 0.9, 0, 1)[..., None]
    k = np.sin(np.pi * t / dur) * 0.75
    return (canvas.astype("float32") * (1 - _mask[(h, w)] * k)).astype("uint8")
