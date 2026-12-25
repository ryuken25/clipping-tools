"""Render-time glue for the Clipping Tools templates (called from pipeline.py only when options["tpl"] is set).

Kept out of pipeline.py so the 5000-line renderer only gets small hook calls.  Every function is fail-safe: an exception here is
logged by the caller and the render continues with the un-templated behaviour of that feature.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import templates as T
import template_overlays as O

H = 1920
PEOPLE_WORDS = {"man", "men", "woman", "women", "person", "people", "boy", "girl", "child", "kid", "ceo", "trader", "businessman", "businesswoman",
                "orang", "pria", "wanita", "laki", "perempuan", "anak", "bapak", "ibu", "presiden", "menteri", "face", "wajah", "portrait", "potret",
                "selfie", "crowd", "kerumunan", "customer", "pelanggan"}
BRAND_WORDS = {"bca", "bri", "bni", "mandiri", "gopay", "ovo", "shopeepay", "tokopedia", "shopee", "lazada", "binance", "coinbase", "tesla", "apple", "google",
               "amazon", "microsoft", "meta", "facebook", "instagram", "tiktok", "visa", "mastercard", "paypal", "bitcoin", "ethereum", "dogecoin", "nike",
               "gojek", "grab", "bukalapak", "pertamina", "telkomsel", "indomie", "samsung", "iphone", "android", "netflix", "spotify", "youtube"}


# --------------------------------------------------------------------------------------------------------------------------------- fonts
def tpl_of(options: dict):
    t = options.get("tpl")
    return t if isinstance(t, dict) and "captions" in t else None


def cap_font(options: dict, size: int, default_loader):
    """PIL font that measures like the ASS caption font of the template; default_loader(size) = the legacy font."""
    t = tpl_of(options)
    if t is None:
        return default_loader(size)
    try:
        return T.pil_font(t, size)
    except Exception:  # noqa: BLE001
        return default_loader(size)


# --------------------------------------------------------------------------------------------------------------------------------- speakers
def assign_speakers(cards: list[dict], pieces: list, pf: list, out_starts: list[float], fps: int, width: int) -> list[int]:
    """card["speaker"] = index of the person on screen when the card starts.  Persons are clusters of the piece face x (fallback for the
    speaker_crop engine; the vtuber engine hands real labels).  Wide layouts (no face) keep the previous speaker."""
    centres: list[float] = []

    def pid(cx: float) -> int:
        for i, c in enumerate(centres):
            if abs(c - cx) < 0.13 * width:
                return i
        centres.append(cx)
        return len(centres) - 1
    seq = []
    prev = 0
    for i, (pa, pb, _sh, _tg) in enumerate(pieces):
        f = pf[i]
        who = pid(float(f["cx"])) if f is not None else prev
        seq.append((out_starts[i], out_starts[i] + (pb - pa) / fps, who))
        prev = who
    used = []
    for c in cards:
        t = c["words"][0]["start_out"]
        who = next((w for a, b, w in seq if a - 1e-6 <= t < b), seq[-1][2] if seq else 0)
        c["speaker"] = who
        used.append(who)
    return used


# --------------------------------------------------------------------------------------------------------------------------------- number colouring
def colour_words(cards: list[dict], tpl: dict) -> int:
    """Finance: card["wcolor"] = {word index: '#RRGGBB'} for numbers, % / currency / tickers and up/down words.  Returns #coloured words."""
    cs = tpl["captions"]
    if not cs["number_highlight"]:
        return 0
    flat = [(ci, j, w) for ci, c in enumerate(cards) for j, w in enumerate(c["words"])]
    raws = [str(w.get("raw", w["shown"])) for _ci, _j, w in flat]
    n = 0
    for k, (ci, j, w) in enumerate(flat):
        raw = raws[k]
        low = re.sub(r"[^\w]", "", raw).lower()
        col = None
        if T.is_numeric_token(raw):
            score = float(T.direction_of([raw]))            # a sign on the number itself (+3% / -3%) is the strongest evidence
            for m in range(max(0, k - 4), min(len(flat), k + 5)):
                if m != k and abs(flat[m][2]["start_out"] - w["start_out"]) <= 2.6:
                    score += T.direction_of([raws[m]]) / (1.0 + abs(m - k)) * (1.15 if m < k else 1.0)   # nearer words count more, 'naik 4%' > '4% naik'
            d = 1 if score > 0.05 else (-1 if score < -0.05 else 0)
            col = cs["pos_color"] if d > 0 else (cs["neg_color"] if d < 0 else cs["neutral_num_color"])
        elif low in T.POS_WORDS:
            col = cs["pos_color"]
        elif low in T.NEG_WORDS:
            col = cs["neg_color"]
        elif T.is_money_or_ticker(raw, w["shown"]):
            col = cs["neutral_num_color"]
        if col:
            cards[ci].setdefault("wcolor", {})[j] = col
            n += 1
    return n


def clip_direction(words: list[dict], upto_s: float | None = None) -> int:
    toks = [str(w.get("text", "")) for w in words if (upto_s is None or w.get("start", 0) <= upto_s)]
    return T.direction_of(toks)


# --------------------------------------------------------------------------------------------------------------------------------- hook numbers
def scrub_hook_numbers(hook: str, words: list[dict]) -> tuple[str, list[str]]:
    """Remove numbers of the hook that are not spoken in the clip (digits or number words).  Returns (hook, removed)."""
    spoken = [str(w.get("text", "")) for w in words if not str(w.get("text", "")).startswith("[")]
    ok, missing = T.numbers_traceable(hook, spoken)
    if ok:
        return hook, []
    out = hook
    for m in missing:
        out = re.sub(r"[+\-]?(?:rp\.?\s?|us\$|\$)?" + re.escape(m) + r"\s?(?:%|persen|juta|miliar|milyar|triliun|ribu|rb|jt|x|kali)?", "", out, flags=re.I)
    return " ".join(out.split()), missing


# --------------------------------------------------------------------------------------------------------------------------------- stickers
def phrase_ok(phrase: str, tpl: dict) -> tuple[bool, str]:
    s = tpl["stickers"]
    words = {re.sub(r"[^\w]", "", w).lower() for w in str(phrase).split()}
    if s["no_people"] and words & PEOPLE_WORDS:
        return False, "people are not allowed in this template"
    if s["no_logos"] and words & BRAND_WORDS:
        return False, "brand/logo words are not allowed in this template"
    return True, ""


def prepare_plan_stickers(raw_plan: dict, tpl: dict, work: Path, words: list[dict], log) -> dict:
    """Before sticker generation: template style default + people/brand filter on gen phrases, chart items -> chart-card images."""
    s = tpl["stickers"]
    items = raw_plan.get("stickers")
    if not isinstance(items, list):
        return raw_plan
    out = []
    for i, it in enumerate(items):
        if not isinstance(it, dict):
            continue
        it = dict(it)
        if it.get("chart") is not None:
            if not s["chart_cards"]:
                log(f"template {tpl['id']}: chart cards are off, sticker at {it.get('t')} dropped")
                continue
            d = str(it.get("chart")).lower()
            direction = 1 if d in ("up", "naik", "1", "+") else (-1 if d in ("down", "turun", "-1", "-") else 0)
            if direction == 0:
                continue
            png = work / f"chart-{i}-{'up' if direction > 0 else 'down'}.png"
            O.chart_card(tpl, direction, png, int(s["card_w"]), int(s["card_h"]))
            out.append({"t": it.get("t"), "image": str(png), "dur": it.get("dur", 1.6), "side": it.get("side", "")})
            continue
        if it.get("gen"):
            ok, why = phrase_ok(str(it["gen"]), tpl)
            if not ok:
                log(f"template {tpl['id']}: sticker {it['gen']!r} dropped ({why})")
                continue
            if not it.get("style") and s["style"] != "auto":
                it["style"] = s["style"]
            hint = []
            if s["no_people"]:
                hint.append("no people, no faces")
            if s["no_logos"]:
                hint.append("no logos, no brand names, no readable text")
            if hint:
                it["ctx"] = (str(it.get("ctx") or "") + " " + ", ".join(hint)).strip()
        out.append(it)
    return {**raw_plan, "stickers": out}


def build_cutaways(stickers: list[dict], tpl: dict, work: Path, hook_secs: float, hook_on: bool, total: float, log) -> list[dict]:
    """cutaway mode: every generated/chart sticker becomes a card in the open space above the head; returns the kept stickers."""
    s = tpl["stickers"]
    if s["mode"] != "cutaway":
        return stickers
    kept = []
    cw, ch = int(s["card_w"]), int(s["card_h"])
    canvas = int(max(cw, ch) * 1.32)
    cy = int(H * s["card_y_frac"] + ch / 2)
    for i, st in enumerate(stickers):
        png = st.get("_png")
        if not png:
            kept.append(st)
            continue
        if hook_on and st["t"] < hook_secs:
            st = dict(st, t=hook_secs + 0.1)
            if st["t"] > total - 1.0:
                log(f"cutaway at clip t={st['t']:.1f}s dropped (hook card on screen, no room)")
                continue
        kind = "chart" if Path(png).name.startswith("chart-") else "object"
        card = work / f"cutaway{i}.png"
        O.cutaway_card(tpl, Path(png), card, kind)
        kept.append(dict(st, _png=str(card), x=540, y=cy, canvas=canvas, card_w=cw, side=st.get("side") or ""))
    return kept


# --------------------------------------------------------------------------------------------------------------------------------- sfx policy
def _user_role_ok(role: str) -> bool:
    """P3: a user sound with beats that is not flagged dramatic is not held back by the template's allowed_roles list (sfx_vibes.user_role_ok); blocked_roles still apply."""
    try:
        import sfx_vibes
        return sfx_vibes.user_role_ok(role)
    except Exception:  # noqa: BLE001
        return False


def sfx_filter(events: list[dict], tpl: dict, role_of, log) -> list[dict]:
    """Apply the template SFX policy to [{t, kind}] events: allowed/blocked roles, riser, max per clip.  A punch hit that is not allowed
    becomes a ding when a ding is, a whoosh kind falls back to a plain whoosh, anything else not allowed is dropped."""
    p = tpl["sfx"]
    allowed, blocked = set(p["allowed_roles"]), set(p["blocked_roles"])
    out = []
    for e in events:
        kind = e.get("kind")
        role = role_of(kind)
        if e.get("pinned"):          # pinned (user / --sfx-json / editor / end_sting): no template policy removes or caps it
            out.append(e)
            continue
        if kind == "riser" and not p["riser"]:
            continue
        if role in blocked:
            continue
        if allowed and role not in allowed and not _user_role_ok(role):
            if kind == "punch" and "ding_pos" in allowed:
                e = dict(e, kind="ding")
            elif kind in ("zoom", "cut") and "whoosh" in allowed:
                pass
            else:
                log(f"sfx policy ({tpl['id']}): {kind}/{role} at {e.get('t', 0):.2f}s not allowed, dropped")
                continue
        out.append(e)
    cap = int(p["max_per_clip"])
    if cap and len(out) > cap:
        pinned = [e for e in out if e.get("pinned")]
        rest = sorted((e for e in out if not e.get("pinned")), key=lambda e: e["t"])[:max(0, cap - len(pinned))]
        out = sorted(pinned + rest, key=lambda e: e["t"])
    return out


# --------------------------------------------------------------------------------------------------------------------------------- translation
def translate_cards(cards: list[dict], tpl: dict, log, source_id: str = "") -> bool:
    """captions.language.mode translate_en | both.  Replaces (or, for 'both', adds a second line under) every card text.  The model sees all
    cards of the clip at once (context), returns one string per card; timing: the translated tokens share the card's time span by length.
    Returns True when applied.  Any failure keeps the original captions."""
    lang = tpl["captions"]["language"]
    mode, target = lang["mode"], lang["target"]
    if mode == "orig" or not cards:
        return False
    try:
        import ai_director as ad
        names = {"en": "English", "id": "Indonesian"}
        lines = [{"n": i, "t": " ".join(w["shown"] for w in c["words"])} for i, c in enumerate(cards)]
        system = (f"You translate burned-in video captions into natural, spoken {names.get(target, target)} for a short comedy/clip video. "
                  "Keep each caption short (same length or shorter), keep names, keep the joke and the tone, no explanations, no added content, "
                  "keep ! and ? where they are. If a caption is already in the target language return it unchanged. "
                  "Return JSON {\"t\":[\"caption for line 0\", ...]} with EXACTLY one string per input line, in order.")
        res, _meta = ad.llm_json("translate_caps", system, json.dumps(lines, ensure_ascii=False), source_id=source_id, max_tokens=3000, temperature=0.2)
        outs = res.get("t") if isinstance(res, dict) else None
        if not isinstance(outs, list) or len(outs) != len(cards):
            log(f"translation: model returned {len(outs) if isinstance(outs, list) else 'no'} lines for {len(cards)} cards -> originals kept")
            return False
        for c, txt in zip(cards, outs):
            txt = " ".join(str(txt).upper().split()).replace("{", "(").replace("}", ")")
            if not txt:
                continue
            if mode == "both":
                c["sub"] = txt
                continue
            toks = txt.split()
            t0, t1 = c["words"][0]["start_out"], c["words"][-1]["end_out"]
            c0, c1 = c["words"][0]["start"], c["words"][-1]["end"]
            weights = [max(2, len(t)) for t in toks]
            tot = float(sum(weights))
            acc = 0.0
            nw = []
            for t, wgt in zip(toks, weights):
                a, b = acc / tot, (acc + wgt) / tot
                nw.append({"text": t, "shown": t, "raw": t, "start": c0 + (c1 - c0) * a, "end": c0 + (c1 - c0) * b,
                           "start_out": t0 + (t1 - t0) * a, "end_out": max(t0 + (t1 - t0) * b, t0 + (t1 - t0) * a + 0.06),
                           "sentence_end": bool(re.search(r"[.?!]$", t))})
                acc += wgt
            c["words"] = nw
            c["keywords"], c["keyword"] = set(), None
            c.pop("lines", None)
        log(f"captions translated ({mode}, -> {target}): {len(cards)} cards")
        return True
    except Exception as exc:  # noqa: BLE001
        log(f"translation failed ({type(exc).__name__}: {str(exc)[:120]}) -> original captions")
        return False


# --------------------------------------------------------------------------------------------------------------------------------- vtuber engine
def vtuber_module():
    """vtuber_layout.py (written by the vtuber agent) or None.  The renderer only calls what the module exposes (see TEMPLATES.md)."""
    try:
        import importlib
        return importlib.import_module("vtuber_layout")
    except Exception:  # noqa: BLE001
        return None


def write_vtuber_ass(cards: list[dict], dest: Path, options: dict) -> bool:
    """vtuber engine: comic captions from vtuber_layout.render_comic_captions (heavy comic font, white fill, black stroke, thick speaker-colour stroke,
    upper third).  Cards are the pipeline's (output time); the speaker of a card selects the template palette colour.  False = not handled."""
    tpl = tpl_of(options)
    vt = vtuber_module()
    if tpl is None or tpl["layout"]["engine"] != "vtuber" or vt is None or not hasattr(vt, "render_comic_captions"):
        return False
    try:
        cols = tpl["captions"]["speaker_colors"] or ["#E5243B", "#1E9BFF"]
        names: dict[str, str] = {}
        cues = []
        for c in cards:
            spk = int(c.get("speaker") or 0)
            nm = f"S{spk}"
            names[nm] = cols[spk % len(cols)]
            cues.append({"start": float(c["words"][0]["start_out"]), "end": float(c["words"][-1]["end_out"]) + 0.18,
                         "text": " ".join(w["shown"] for w in c["words"]), "speaker": nm})
        fam = tpl["captions"]["font"]["family"]
        style = {"font": fam if fam in getattr(vt, "FONT_FILES", {}) else "Bangers", "max_words": max(4, int(tpl["captions"]["words_per_card"]) + 1)}
        # pin the caption under a cutaway panel while one is on screen (vtuber_layout.with_cutaway convention)
        lays = []
        for a, b in options.get("_cut_spans") or []:
            base = {"start": a, "end": b, "mode": "avatar_full", "panels": [], "caption": {"zone": (0.5, 0.6), "avoid": []}, "notes": []}
            lays.append(vt.with_cutaway(base, float(tpl["stickers"].get("card_h", 470)) / 1920 + float(tpl["stickers"].get("card_y_frac", 0.3)) - 0.04))
        ass = vt.render_comic_captions(cues, names, style, layouts=lays or None)
        Path(dest).write_text(ass, encoding="utf-8")
        return True
    except Exception:  # noqa: BLE001 - fall back to the template's own ASS writer
        return False


def ass_filter_for(ass: Path, options: dict) -> str:
    """-vf / filter_complex fragment burning the ASS (the module's bundled caption fonts when it wrote the file)."""
    if options.get("_vt_ass"):
        vt = vtuber_module()
        if vt is not None and hasattr(vt, "ass_filter"):
            return vt.ass_filter(Path(ass).resolve())
    return f"ass={Path(ass).name}"


def badge_args(tpl: dict | None, dash_dir: Path) -> dict:
    """text / mark_path / enabled for brand_badge.render_badge from the template."""
    if not tpl:
        return {}
    b = tpl["badge"]
    mark = None
    if b["mark"] and b["mark"] != "default":
        p = Path(b["mark"])
        p = p if p.is_absolute() else (dash_dir / p)
        mark = str(p) if p.is_file() else None
    return {"enabled": bool(b["enabled"]), "style": b["style"], "text": b["text"], "mark_path": mark, "scale": b["scale"]}
