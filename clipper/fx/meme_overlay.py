"""meme_overlay / meme_cutaway: a sticker image (assets\\memes\\index.json) popped in a corner for `dur` s (overlay) or in the middle (cutaway).
event = {t_src, fx: "meme_overlay", params: {asset_tag: "laugh_cat", dur: 1.6, corner: "br"}, reason}.  The meme's sound is mixed by the audio stage.
A missing tag is skipped and reported in QA."""
import cv2

from ._common import bounce, paste

KIND = "post"
_img = {}


def post(canvas, ev, t, ctx):
    p = ev.get("params") or {}
    dur = float(p.get("dur", 1.6))
    meme = ctx.get("memes", {}).get(p.get("asset_tag"))
    if t < 0 or t > dur or not meme or not meme.get("image"):
        return canvas
    path = meme["image"]
    if path not in _img:
        im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if im is None:
            return canvas
        if im.shape[2] == 3:
            im = cv2.cvtColor(im, cv2.COLOR_BGR2BGRA)
        im = cv2.resize(im, None, fx=380.0 / max(im.shape[:2]), fy=380.0 / max(im.shape[:2]), interpolation=cv2.INTER_AREA)
        _img[path] = cv2.cvtColor(im, cv2.COLOR_BGRA2RGBA)
    cx, cy = (820, 1180) if p.get("corner", "br") == "br" else (260, 1180)
    if ev.get("fx") == "meme_cutaway":
        cx, cy = 540, 900
    paste(canvas, _img[path], cx, cy, bounce(t / 0.3), 1.0 if t < dur - 0.2 else max(0.0, (dur - t) / 0.2))
    return canvas
