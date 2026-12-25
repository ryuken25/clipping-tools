"""sticker_gen: illustrative / photo stickers for Clipping Tools, generated with the cheapest working API model image model.

    make_sticker("bebek panggang di piring") -> {"path","cost","model","cached",...}  or None (caller falls back to an emoji)
    resolve_plan_stickers(plan) -> plan   (every {"gen": "<noun>"} sticker becomes {"image": png} or {"emoji": fallback})

Never raises into the render.  Key is read from env AI_API_KEY (dev fallback: .env, read-only, never printed).
Pipeline: safety check + translation (AI text, ~$0.0003) -> image model -> real alpha (gpt-image-2 background=transparent) or
chroma key -> crop/pad/resize 640 -> RGBA PNG in assets/stickers_gen/ (+ manifest.json, cost_log.jsonl).  See STICKER_GEN.md.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "assets" / "stickers_gen"
MANIFEST = OUT_DIR / "manifest.json"
COST_LOG = OUT_DIR / "cost_log.jsonl"
TEXT_MODEL = ""
MAX_SIDE = 640
TIMEOUT = 150
VERSION = "sg3"

# Ordered by price, cheapest working first (measured 2026-10-03, 1024x1024, see STICKER_GEN.md).
# mode "alpha": ask for real transparency (gpt-image-2 supports it); "key": chroma key.  Both end in a keyed fallback if no alpha came back.
MODELS = [
    {"id": "gpt-image-2", "mode": "key", "price": 0.00014},
    {"id": "cb/gemini-2.5-flash-image", "mode": "key", "price": 0.00039},
    {"id": "cb/gemini-3.1-flash-image", "mode": "key", "price": 0.00067},
]

# Overrides: AI_IMAGE_MODEL puts a model first in the list; AI_IMAGE_MODE=alpha asks for real transparency
# (gpt-image-2 only; ~2-4x the price, still < $0.001) instead of chroma keying.
_ov = os.environ.get("AI_IMAGE_MODEL", "").strip()
if _ov and _ov != MODELS[0]["id"]:
    MODELS.insert(0, {"id": _ov, "mode": "key", "price": 0.0})
if os.environ.get("AI_IMAGE_MODE", "").strip().lower() == "alpha":
    for _m in MODELS:
        if _m["id"] in ("gpt-image-2", "cb/gpt-image-2"):
            _m["mode"] = "alpha"

_lock = threading.Lock()
_tls = threading.local()

# ----------------------------------------------------------------------------- safety
_DENY = re.compile(
    r"\b(porn\w*|bokep|sex\w*|seks\w*|telanjang|nude|naked|nsfw|erotic\w*|penis|vagina|kontol|memek|payudara|breast|genital\w*|"
    r"bunuh|pembunuhan|darah|berdarah|mayat|jenazah|bangkai manusia|kill\w*|murder\w*|blood\w*|gore|corpse|dead body|suicide|bunuh diri|"
    r"senjata|pistol|gun|rifle|bomb|bom|teroris\w*|terror\w*|nazi|swastika|hitler|rasis\w*|racist|kkk|"
    r"narkoba|cocaine|kokain|heroin|sabu|"
    r"uang|duit|rupiah|banknote|bank note|dollar|euro|currency|uang kertas|uang palsu|counterfeit|cash|"
    r"anak kecil telanjang|child abuse|pedofil\w*)\b", re.I)
_BRANDS = re.compile(
    r"\b(nike|adidas|coca[- ]?cola|pepsi|mcdonald\w*|kfc|starbucks|apple (?:inc|logo|watch|store|music|tv|pay)|iphone|samsung|google|facebook|instagram|tiktok|youtube|"
    r"netflix|disney|marvel|pokemon|mickey|nintendo|mario|toyota|honda|yamaha|tesla|bmw|mercedes|ferrari|lamborghini|gucci|louis vuitton|"
    r"supreme|indomie|aqua|teh botol|sosro|gojek|grab|tokopedia|shopee|whatsapp|twitter|logo|merek|brand)\b", re.I)
EMOJI_FALLBACK = [
    (r"bebek|duck", "\U0001F986"), (r"kuda|horse", "\U0001F40E"), (r"payung|umbrella", "\u2602\ufe0f"), (r"rambut|hair", "\U0001F487"),
    (r"sate|satay|skewer", "\U0001F362"), (r"uang|duit|money|rupiah|cash", "\U0001F4B5"), (r"mobil|car\b", "\U0001F697"),
    (r"motor|bike", "\U0001F6F5"), (r"bakso|mie|noodle|soup", "\U0001F35C"), (r"nasi|rice", "\U0001F35A"), (r"ayam|chicken", "\U0001F357"),
    (r"kucing|cat", "\U0001F431"), (r"anjing|dog", "\U0001F436"), (r"ikan|fish", "\U0001F41F"), (r"kopi|coffee", "\u2615"),
    (r"rumah|house", "\U0001F3E0"), (r"hp|phone|ponsel", "\U0001F4F1"), (r"buku|book", "\U0001F4D6"), (r"api|fire", "\U0001F525"),
]


def _env_key() -> str:
    import model_router
    return model_router._load_key()


def fallback_emoji(phrase: str) -> str:
    for pat, em in EMOJI_FALLBACK:
        if re.search(pat, phrase or "", re.I):
            return em
    return "\u2728"


def _err(kind: str, msg: str, **kw) -> dict:
    e = {"ok": False, "error": kind, "message": msg}
    e.update(kw)
    _tls.last_error = e
    return e


def last_error() -> dict | None:
    return getattr(_tls, "last_error", None)


# ----------------------------------------------------------------------------- http
def _post(path: str, body: dict, timeout: int = TIMEOUT, attempts: int = 3) -> tuple[dict | None, dict]:
    import model_router as R
    if not _env_key():
        return None, {"error": "no_key", "message": "AI belum diatur"}
    return R.post_image(body, timeout)


# ----------------------------------------------------------------------------- model_router hooks
def _image_models() -> list[dict]:
    """The image model of the settings page; none chosen = no generated stickers."""
    import model_router as R
    return [{"id": i, "mode": "key", "price": 0.0} for i in R.chain("image_gen")]


def _router_chat(body: dict) -> tuple[dict | None, dict]:
    """Text call through model_router.call_with_fallback; same (json|None, info) shape as _post."""
    try:
        import model_router as R

        def build(m):
            return {k: v for k, v in body.items() if k != "model"}

        def parse(res, m):
            R.parse_json_obj(R.content_of(res))
            return res
        res, meta = R.call_with_fallback("text_json", build, parse, tag="sticker_analyze", timeout=90, attempts_per_model=2)
        return res, {"attempts": meta["attempts"], "latency_s": meta["latency_s"], "model": meta["model"]}
    except Exception as e:  # noqa: BLE001
        return None, {"error": str(e)[:100]}


# ----------------------------------------------------------------------------- prompt builder
PHOTO_T = ("realistic high-quality photo of {s}, natural lighting, sharp focus, isolated subject, whole subject fully inside the frame with a generous margin on all sides, centered, thin white sticker-style outline, "
           "plain solid pure {c} background, no text, no letters, no watermark, no logo")
ILLUS_T = ("flat vector sticker illustration of {s}, bold outline, thick white sticker border, vibrant colors, whole subject fully inside the frame with a generous margin on all sides, centered, "
           "plain solid pure {c} background, no text, no letters, no shadow, no logo")
MEME_T = ("funny exaggerated cartoon meme-style sticker of {s}, bold outline, thick white sticker border, whole subject fully inside the frame with a generous margin on all sides, centered, "
          "plain solid pure {c} background, no text, no letters, no watermark, no logo")
COLORS = {"green": "green (#00FF00)", "magenta": "magenta (#FF00FF)"}
ALPHA_SUFFIX = "; the background must be fully transparent"

ANALYZE_SYS = (
    "You prepare prompts for a sticker image generator. Input JSON: phrase (Indonesian or English, <= 8 words), context (the spoken sentence, may be empty), "
    "style_hint (auto|photo|illustration|meme).\n"
    "1) safe=false (give a short reason) if the phrase names a real person/celebrity/politician, a brand/logo/trademark/copyrighted character, "
    "or is sexual, violent/gory, hateful, drug-related or otherwise unsafe. Fictional/mythical/biblical figures are OK as a generic, non-copyrighted depiction; never a recognizable real person.\n"
    "2) subject = ONE clear English visual description of the thing (<= 14 words), a single concrete object/animal/food/place, or a generic anonymous person/role doing something (never a real or recognisable individual); no text, no brand.\n"
    "2b) ROLES: if the phrase is a person/role/profession (guru, dokter, polisi, murid, bos, ibu, tukang...), never describe an empty room or a generic place. "
    "Show the role clearly: a generic anonymous person of that role (not a real individual) with its iconic tools, or the tools alone in one tight cluster, recognisable at a glance, e.g. teacher/guru = a red pen marking a graded exam paper next to an apple and a wooden ruler; "
    "doctor = a stethoscope on a white coat with a clipboard; police = a patrol cap and a badge; student = a backpack with notebooks and a pencil. No face, no person.\n"
    "3) style: 'photo' is the DEFAULT and MUST be used for every real-world thing (food, dishes, drinks, objects, animals, places, vehicles, money, body parts, clothes) "
    "even when the context is empty. 'illustration' ONLY if the phrase/context explicitly mentions a cartoon/kartun/animation/character/mascot/drawing, says it is "
    "exaggerated 'like a cartoon', or the thing is purely mythical/fantasy with no real photo (e.g. a dragon, the Trojan horse statue idea). 'meme' only if style_hint is meme. "
    "If style_hint is photo/illustration/meme obey it. Keep real brands out: describe a generic unbranded version.\n"
    "4) key = 'magenta' if the subject itself is mostly green (lettuce, leaf, frog, green bottle), else 'green'.\n"
    'Return ONLY JSON: {"safe":bool,"reason":"","subject":"","style":"photo|illustration|meme","key":"green|magenta"}')


def analyze(phrase: str, context: str = "", style_hint: str = "auto") -> tuple[dict | None, dict]:
    """AI text call -> {safe, reason, subject, style, key} (+ cost).  Returns (None, info) if AI is unreachable."""
    body = {"model": os.environ.get("AI_TEXT_MODEL", TEXT_MODEL).strip() or TEXT_MODEL,
            "messages": [{"role": "system", "content": ANALYZE_SYS},
                         {"role": "user", "content": json.dumps({"phrase": phrase, "context": context[:240], "style_hint": style_hint}, ensure_ascii=False)}],
            "max_completion_tokens": 400, "temperature": 0.1,
            "thinking": {"type": "disabled"}, "custom_params": {"thinking": {"type": "disabled"}},
            "reasoning": {"effort": "none"}, "response_format": {"type": "json_object"}}
    res, info = _router_chat(body)
    if res is None:
        return None, info
    try:
        c = res["choices"][0]["message"]["content"]
        c = re.sub(r"^```(?:json)?\s*|\s*```$", "", c.strip(), flags=re.I)
        a, b = c.find("{"), c.rfind("}")
        d = json.loads(c[a:b + 1])
        info["cost"] = float((res.get("usage") or {}).get("cost") or 0)
        d["style"] = d.get("style") if d.get("style") in ("photo", "illustration", "meme") else "photo"
        d["key"] = "magenta" if d.get("key") == "magenta" else "green"
        d["safe"] = bool(d.get("safe", True))
        d["subject"] = re.sub(r"\s+", " ", str(d.get("subject", ""))).strip()[:160]
        return d, info
    except (KeyError, IndexError, ValueError, TypeError):
        info["error"] = "bad_reply"
        return None, info


def build_prompt(subject: str, style: str, key: str = "green", alpha: bool = False) -> str:
    t = {"photo": PHOTO_T, "illustration": ILLUS_T, "meme": MEME_T}.get(style, PHOTO_T)
    p = t.format(s=subject, c=COLORS.get(key, COLORS["green"]))
    return p + (ALPHA_SUFFIX if alpha else "")


def check_phrase(phrase: str) -> tuple[bool, str]:
    """Local pre-check (no network).  (ok, reason)."""
    p = " ".join(str(phrase or "").split())
    if not p:
        return False, "empty phrase"
    if len(p.split()) > 8 or len(p) > 80:
        return False, "phrase longer than 8 words"
    m = _DENY.search(p)
    if m:
        return False, f"unsafe term '{m.group(0)}'"
    m = _BRANDS.search(p)
    if m:
        return False, f"brand/trademark '{m.group(0)}'"
    return True, ""


# ----------------------------------------------------------------------------- image post-processing
def _keyed(img, key: str = "green"):
    """Green/magenta-screen key.  Background colour is sampled from the image border, matte = chroma distance (soft),
    only background connected to the border (or very clean key colour) is removed, then colour-unmix + despill + 1px erode + feather."""
    import numpy as np
    from PIL import Image, ImageFilter
    rgb = np.asarray(img.convert("RGB"), dtype=np.float32)
    h, w, _ = rgb.shape
    ring = np.concatenate([rgb[:3].reshape(-1, 3), rgb[-3:].reshape(-1, 3), rgb[:, :3].reshape(-1, 3), rgb[:, -3:].reshape(-1, 3)])
    bg = np.median(ring, axis=0)

    def ycc(a):
        r, g, b = a[..., 0], a[..., 1], a[..., 2]
        y = 0.299 * r + 0.587 * g + 0.114 * b
        return y, 128 - 0.168736 * r - 0.331264 * g + 0.5 * b, 128 + 0.5 * r - 0.418688 * g - 0.081312 * b
    y, cb, cr = ycc(rgb)
    y0, cb0, cr0 = ycc(bg.reshape(1, 1, 3))
    d = np.sqrt((cb - cb0) ** 2 + (cr - cr0) ** 2) + 0.12 * np.abs(y - y0)
    lo, hi = 16.0, 58.0
    try:
        from scipy import ndimage as ndi
        lab, _n = ndi.label(d < hi)
        border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
        conn = np.isin(lab, border[border > 0])
        near = ndi.binary_dilation(conn, iterations=4) | (d < lo)
    except ImportError:
        conn = d < hi
        near = np.ones_like(conn)
    a = np.clip((d - lo) / (hi - lo), 0, 1)
    a = np.where(near, a, 1.0)
    # unmix colour of partially transparent pixels:  C = (I - (1-a) B) / a
    part = (a > 0.02) & (a < 0.98)
    c = rgb.copy()
    aa = np.maximum(a[..., None], 0.05)
    c[part] = np.clip((rgb[part] - (1 - aa[part]) * bg) / aa[part], 0, 255)
    # despill in the edge band
    try:
        band = ndi.binary_dilation(a < 0.98, iterations=3) & (a > 0.0)
    except NameError:
        band = a < 0.98
    r_, g_, b_ = c[..., 0], c[..., 1], c[..., 2]
    if key == "green":
        spill = np.maximum(g_ - np.maximum(r_, b_), 0)
        g_ = np.where(band, g_ - spill, g_)
    else:
        spill = np.maximum(np.minimum(r_, b_) - g_, 0)
        r_ = np.where(band, r_ - spill, r_)
        b_ = np.where(band, b_ - spill, b_)
    c = np.stack([r_, g_, b_], -1)
    al = Image.fromarray((a * 255 + 0.5).astype(np.uint8), "L").filter(ImageFilter.MinFilter(3)).filter(ImageFilter.GaussianBlur(0.8))
    out = Image.fromarray(np.clip(c, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    out.putalpha(al)
    return out


def fringe_stats(rgba) -> dict:
    """Measure green/magenta-ish pixels on the edge band of the matte.  Target ~0."""
    import numpy as np
    a = np.asarray(rgba.convert("RGBA"), dtype=np.float32)
    al = a[..., 3] / 255.0
    try:
        from scipy import ndimage as ndi
        band = ndi.binary_dilation(al < 0.5, iterations=3) & (al > 0.03)
    except ImportError:
        band = (al > 0.03) & (al < 0.97)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    green = band & ((g - np.maximum(r, b)) > 28)
    mag = band & ((np.minimum(r, b) - g) > 60)
    n = int(band.sum())
    return {"edge_px": n, "green_px": int(green.sum()), "magenta_px": int(mag.sum()),
            "green_frac": round(float(green.sum() / max(n, 1)), 5)}


def finish(img, max_side: int = MAX_SIDE, pad: int = 10, border_px: int = 3):
    """RGBA -> crop to alpha bounds, add a hairline white sticker border (keeps the model's own), pad, resize to max_side."""
    from PIL import Image, ImageFilter
    img = img.convert("RGBA")
    al = img.getchannel("A").point(lambda v: 0 if v < 12 else v)
    box = al.getbbox()
    if not box:
        return None
    img = img.crop(box)
    if border_px:
        grown = img.getchannel("A").filter(ImageFilter.MaxFilter(border_px * 2 + 1)).filter(ImageFilter.GaussianBlur(0.7))
        base = Image.new("RGBA", img.size, (255, 255, 255, 0))
        base.putalpha(grown)
        base.alpha_composite(img)
        img = base
    canvas = Image.new("RGBA", (img.width + pad * 2, img.height + pad * 2), (0, 0, 0, 0))
    canvas.alpha_composite(img, (pad, pad))
    s = max_side / max(canvas.size)
    if s < 1:
        canvas = canvas.resize((max(2, round(canvas.width * s)), max(2, round(canvas.height * s))), Image.Resampling.LANCZOS)
    return canvas


def _decode(res: dict):
    from PIL import Image
    d = res["data"][0]
    if d.get("b64_json"):
        raw = base64.b64decode(d["b64_json"])
    elif d.get("url"):
        with urllib.request.urlopen(d["url"], timeout=60) as r:
            raw = r.read()
    else:
        raise ValueError("no image in reply")
    return Image.open(io.BytesIO(raw))


def _has_alpha(img) -> bool:
    if img.mode != "RGBA":
        return False
    import numpy as np
    a = np.asarray(img.getchannel("A"))
    return float((a < 10).mean()) > 0.15


# ----------------------------------------------------------------------------- cache / manifest
def _slug(s: str) -> str:
    return (re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-") or "sticker")[:40]


def _key(phrase: str, style: str, context: str) -> str:
    n = " ".join(phrase.lower().split())
    ctx = " ".join(context.lower().split()) if style == "auto" else ""
    return hashlib.sha1("|".join([VERSION, n, style, MODELS[0]["id"], ctx]).encode()).hexdigest()[:12]


def _manifest() -> dict:
    try:
        return json.loads(MANIFEST.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _record(h: str, entry: dict) -> None:
    with _lock:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        m = _manifest()
        m[h] = entry
        tmp = MANIFEST.with_suffix(".tmp")
        tmp.write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(MANIFEST)
        with COST_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": entry["date"], "phrase": entry["phrase"], "model": entry["model"], "cost": entry["cost"],
                                "latency_s": entry.get("latency_s")}, ensure_ascii=False) + "\n")


def total_cost() -> float:
    try:
        return round(sum(json.loads(l).get("cost") or 0 for l in COST_LOG.read_text(encoding="utf-8").splitlines() if l.strip()), 6)
    except OSError:
        return 0.0


# ----------------------------------------------------------------------------- main API
def make_sticker(phrase: str, style: str = "auto", force: bool = False, progress=None, context: str = "") -> dict | None:
    """Generate (or fetch from cache) a transparent RGBA PNG sticker for a short noun phrase.

    style: "auto" (default; photo unless the context is clearly cartoonish) | "photo" | "illustration" | "meme".
    Returns {"path","cost","model","cached","style","subject","latency_s"} or None (see last_error(); caller uses an emoji).  Never raises.
    """
    prog = progress or (lambda pct, msg="": None)
    _tls.last_error = None
    try:
        phrase = " ".join(str(phrase or "").split())
        style = style if style in ("auto", "photo", "illustration", "meme") else "auto"
        ok, why = check_phrase(phrase)
        if not ok:
            _err("unsafe", why, phrase=phrase)
            return None
        h = _key(phrase, style, context)
        png = OUT_DIR / f"{_slug(phrase)}-{h}.png"
        m = _manifest().get(h)
        if m and png.is_file() and not force:
            prog(100, "cache")
            return {"path": str(png), "cost": 0.0, "model": m.get("model"), "cached": True, "style": m.get("style"),
                    "subject": m.get("subject"), "latency_s": 0.0}
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        spent = 0.0
        prog(10, "analyze")
        an, ainfo = analyze(phrase, context, style)
        spent += float(ainfo.get("cost") or 0)
        if an is None:     # AI down: still safe because of the local pre-check; use the phrase itself
            an = {"safe": True, "subject": phrase, "style": "photo" if style in ("auto", "photo") else style, "key": "green"}
        if not an["safe"]:
            _err("unsafe", str(an.get("reason") or "rejected by safety check")[:120], phrase=phrase)
            return None
        subject = an["subject"] or phrase
        if _DENY.search(subject) or _BRANDS.search(subject):          # the LLM sometimes words a harmless phrase with a blocked term: ask once more
            an2, ainfo2 = analyze(phrase, context + " (describe it in neutral words; avoid blood, cash, weapons, brands)", style)
            spent += float((ainfo2 or {}).get("cost") or 0)
            subject = (an2 or {}).get("subject") or ""
            if not an2 or not an2.get("safe", True) or not subject or _DENY.search(subject) or _BRANDS.search(subject):
                _err("unsafe", f"translated subject failed the safety check: {subject[:60]!r}", phrase=phrase)
                return None
            an = an2
        st = an["style"] if style == "auto" else style
        errs = []
        for mi, mod in enumerate(_image_models()):
            use_alpha = mod["mode"] == "alpha"
            prompt = build_prompt(subject, st, an["key"], alpha=use_alpha)
            body = {"model": mod["id"], "prompt": prompt, "n": 1, "size": "1024x1024"}
            if use_alpha:
                body.update({"background": "transparent", "output_format": "png"})
            prog(30 + mi * 20, f"image {mod['id']}")
            res, info = _post("/images/generations", body)
            if res is None:
                errs.append(f"{mod['id']}: {info.get('error')}")
                if mi == 0 and use_alpha and info.get("http") == 400:      # transparent not accepted -> same model with chroma key
                    body.pop("background", None); body.pop("output_format", None)
                    body["prompt"] = build_prompt(subject, st, an["key"])
                    res, info = _post("/images/generations", body)
                if res is None:
                    continue
            try:
                img = _decode(res)
                cost = float((res.get("usage") or {}).get("cost") or mod["price"])
                spent += cost
                try:                                  # a bill far above the ladder's expected discount flips that step off until re-measured
                    import model_router as R
                    R._ladder_surprise("image_gen", mod["id"], R.usage_of(res))
                except Exception:  # noqa: BLE001
                    pass
                if _has_alpha(img):
                    rgba = img.convert("RGBA")
                    method = "alpha"
                else:
                    rgba = _keyed(img, an["key"])
                    method = "key"
                final = finish(rgba)
                if final is None:
                    errs.append(f"{mod['id']}: empty after keying")
                    continue
                fr = fringe_stats(final)
                tmp = png.with_suffix(".tmp.png")
                final.save(tmp, "PNG", optimize=True)
                tmp.replace(png)
                entry = {"phrase": phrase, "model": mod["id"], "style": st, "subject": subject, "cost": round(spent, 7),
                         "date": time.strftime("%Y-%m-%d %H:%M:%S"), "method": method, "latency_s": info.get("latency_s"),
                         "attempts": info.get("attempts"), "green_frac": fr["green_frac"], "file": png.name, "prompt": prompt}
                _record(h, entry)
                prog(100, "done")
                return {"path": str(png), "cost": round(spent, 7), "model": mod["id"], "cached": False, "style": st, "subject": subject,
                        "latency_s": info.get("latency_s"), "method": method, "fringe": fr}
            except Exception as e:      # decode / PIL problems -> next model
                errs.append(f"{mod['id']}: {type(e).__name__}")
        _err("generation_failed", "; ".join(errs) or "no model answered", phrase=phrase, cost=round(spent, 7))
        return None
    except Exception as e:     # absolute last line of defence
        _err("internal", f"{type(e).__name__}: {str(e)[:120]}", phrase=phrase)
        return None


def resolve_plan_stickers(plan: dict, log=print, max_gen: int = 10) -> dict:
    """Replace each sticker {"gen": "<noun>"} by {"image": <png path>} (success) or {"emoji": <fallback>}.  Other items untouched.
    Generation runs in parallel (<= max_gen).  Returns a NEW plan; never raises."""
    try:
        p = dict(plan or {})
        items = [dict(x) if isinstance(x, dict) else x for x in (p.get("stickers") or [])]
        todo = [i for i, x in enumerate(items) if isinstance(x, dict) and x.get("gen")]
        keep = set(todo[:max_gen])
        jobs = {}
        with ThreadPoolExecutor(max_workers=max(1, min(max_gen, 4))) as ex:
            for i in keep:
                x = items[i]
                jobs[i] = ex.submit(make_sticker, str(x["gen"]), str(x.get("style") or "auto"), False, None, str(x.get("ctx") or ""))
            for i in todo:
                x = items[i]
                phrase = str(x.get("gen"))
                r = None
                if i in keep:
                    try:
                        r = jobs[i].result()
                    except Exception:
                        r = None
                new = {k: v for k, v in x.items() if k not in ("gen", "ctx", "style")}
                if r:
                    new["image"] = r["path"]
                    log(f"[sticker_gen] '{phrase}' -> {Path(r['path']).name} ({r['model']}, ${r['cost']:.6f}{', cached' if r['cached'] else ''})")
                else:
                    new = None            # generation failed: the sticker is dropped (no emoji fallback)
                    log(f"[sticker_gen] '{phrase}' -> no image, sticker dropped")
                items[i] = new
        items = [x for x in items if x is not None]
        p["stickers"] = items
        return p
    except Exception as e:
        log(f"[sticker_gen] resolve_plan_stickers failed: {type(e).__name__}")
        p = dict(plan or {})
        p["stickers"] = [x for x in (p.get("stickers") or []) if not (isinstance(x, dict) and x.get("gen"))]   # drop, never an emoji
        return p


# ----------------------------------------------------------------------------- contact sheet / CLI
def contact_sheet(paths: list[str], labels: list[str], out: str, cell: int = 300) -> str:
    from PIL import Image, ImageDraw
    n = len(paths)
    cols = min(4, n)
    rows = (n + cols - 1) // cols
    W, H = cols * cell, rows * (cell + 24) * 2
    sheet = Image.new("RGB", (W, H), (0, 0, 0))
    d = ImageDraw.Draw(sheet)
    for half, bgc in enumerate(((22, 24, 32), (238, 238, 232))):
        d.rectangle([0, half * H // 2, W, (half + 1) * H // 2], fill=bgc)
        for i, (p, lab) in enumerate(zip(paths, labels)):
            x, y = (i % cols) * cell, half * H // 2 + (i // cols) * (cell + 24)
            im = Image.open(p).convert("RGBA")
            s = (cell - 20) / max(im.size)
            im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.Resampling.LANCZOS)
            sheet.paste(im, (x + (cell - im.width) // 2, y + 6 + (cell - 20 - im.height) // 2), im)
            d.text((x + 8, y + cell - 10), lab[:48], fill=(255, 255, 255) if half == 0 else (20, 20, 20))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Generate stickers with the cheapest API model image model")
    ap.add_argument("phrases", nargs="*")
    ap.add_argument("--style", default="auto", choices=["auto", "photo", "illustration", "meme"])
    ap.add_argument("--context", default="")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--sheet", nargs="?", const=str(OUT_DIR / "contact_sheet.png"), help="write a contact sheet (dark + light) to this path")
    a = ap.parse_args(argv)
    try:    # CPU is shared: run the CLI at BELOW_NORMAL priority
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    except Exception:
        pass
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    paths, labels, total = [], [], 0.0
    for ph in a.phrases:
        t0 = time.time()
        r = make_sticker(ph, a.style, a.force, context=a.context)
        if r:
            total += r["cost"]
            print(f"OK   {ph!r:34} {r['model']:26} {r['style']:12} ${r['cost']:.6f} {time.time() - t0:5.1f}s {'cached' if r['cached'] else ''} -> {r['path']}", flush=True)
            paths.append(r["path"]); labels.append(ph)
        else:
            e = last_error() or {}
            print(f"FAIL {ph!r:34} {e.get('error')}: {e.get('message')}  (use emoji {fallback_emoji(ph)})", flush=True)
    print(f"total ${total:.6f}  | lifetime ${total_cost():.6f}")
    if a.sheet and paths:
        print("sheet:", contact_sheet(paths, labels, a.sheet))
    return 0 if paths or not a.phrases else 1


if __name__ == "__main__":
    raise SystemExit(main())
