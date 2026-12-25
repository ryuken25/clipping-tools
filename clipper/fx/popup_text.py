"""popup_text: bold centre pop-up with a bounce.  event.popup_text = {text, style_id}; params: dur (1.2 s).
Quotes presented as speech carry event.quote (the linter checks the transcript)."""
from ._common import bounce, paste, text_rgba

KIND = "post"
STYLES = {"center_pop": {"size": 118, "fill": (255, 212, 0), "stroke": 10, "y": 760},
          "red_stamp": {"size": 128, "fill": (255, 60, 60), "stroke": 10, "y": 700},
          "white_pop": {"size": 112, "fill": (255, 255, 255), "stroke": 10, "y": 800}}


def popup_y(ev, ctx) -> int:
    """vertical centre of the pop-up: the style's default, moved up when it would sit on the burned-in source timer (ctx["tc_rect"])."""
    st = STYLES.get((ev.get("popup_text") or {}).get("style_id"), STYLES["center_pop"])
    y = st["y"]
    tc = ctx.get("tc_rect")
    if tc and tc[1] < y + 100 and tc[1] + tc[3] > y - 100:
        y = max(380, tc[1] - 120)
    return y


def post(canvas, ev, t, ctx):
    pt = ev.get("popup_text") or {}
    dur = float((ev.get("params") or {}).get("dur", 1.2))
    if t < 0 or t > dur or not pt.get("text"):
        return canvas
    st = STYLES.get(pt.get("style_id"), STYLES["center_pop"])
    img = text_rgba(pt["text"], st["size"], st["fill"], st["stroke"])
    sc = bounce(t / 0.28) * min(1.0, float(ctx.get("cap_w", 972)) / img.shape[1])
    alpha = 1.0 if t < dur - 0.2 else max(0.0, (dur - t) / 0.2)
    paste(canvas, img, int(ctx.get("cap_x", 540)), popup_y(ev, ctx), sc, alpha)
    return canvas
