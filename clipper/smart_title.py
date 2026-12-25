"""Hook-style YouTube title for a clip (never the file slug).

    smart_title.make_title(clip: dict, project: dict | None) -> str     (uppercase hook, <= 60 chars, only facts from the transcript)

The title is generated once (model_router text_json), cached into clips.title_final by the caller, and falls back to the first clause of the
clip description / context line / transcript, so even without the LLM the title is readable.  A slug-like title ('v4auto-zx-a', 'ac-...') is rejected."""
from __future__ import annotations

import json
import re

import smart_desc as SD

MAX_LEN = 60
_SLUGISH = re.compile(r"^(?:v\d+[-_]|ac-|clip\d+|[a-z0-9]+(?:-[a-z0-9]+){2,}$)", re.I)


def looks_like_slug(title: str, slug: str = "") -> bool:
    t = (title or "").strip()
    return (not t) or (slug and t.lower() == slug.lower()) or bool(_SLUGISH.match(t)) or t.lower().startswith("ini potongan momen v")


def _tidy(s: str) -> str:
    s = re.sub(r"\s+", " ", str(s or "")).strip(" .-|\"'")
    s = re.sub(r"[!]{2,}", "!", s)
    return s.upper()[:MAX_LEN].rstrip(" ,;:-")


def _llm(transcript: str, context: str) -> str:
    import model_router as R
    R._load_key()
    system = ("Kamu menulis JUDUL YouTube Shorts berbahasa Indonesia seperti hook di layar: pendek (maks 55 karakter), memancing penasaran, tanpa kebohongan. "
              "Aturan keras: hanya fakta dari transkrip; jangan mengarang angka, nama, atau tuduhan; tanpa emoji; tanpa kata hype (epik, luar biasa, wajib ditonton, "
              "bikin ngakak, gak nyangka); boleh berupa pertanyaan atau pernyataan lucu. Contoh gaya: 'NILAI 48 TAPI TERTINGGI SEKELAS?'. "
              'Balas hanya JSON: {"title": "..."}')
    user = f"Konteks klip: {context[:300]}\nTranskrip klip:\n{transcript[:2500]}"

    def build(m):
        return {"messages": [{"role": "system", "content": system}, {"role": "user", "content": user}], "max_completion_tokens": 200, "temperature": 0.5,
                "thinking": {"type": "disabled"}, "custom_params": {"thinking": {"type": "disabled"}}, "reasoning": {"effort": "none"},
                "response_format": {"type": "json_object"}}

    def parse(res, m):
        c = res["choices"][0]["message"]["content"]
        if isinstance(c, list):
            c = "\n".join(str(p.get("text", "")) for p in c if isinstance(p, dict))
        t = str(json.loads(re.search(r"\{.*\}", c, re.S).group(0))["title"]).strip()
        if not t:
            raise ValueError("empty")
        return t
    val, _meta = R.call_with_fallback("text_json", build, parse, tag="smart_title", attempts_per_model=2, max_models=3, timeout=60)
    return val


def fallback_title(clip: dict) -> str:
    for src in (clip.get("context_line"), (clip.get("description") or "").split("\n")[0], clip.get("title_final")):
        src = str(src or "").strip()
        if src and not looks_like_slug(src, clip.get("slug", "")):
            first = re.split(r"[.,;:!?]| padahal | tapi | sampai ", src)[0].strip()
            if len(first.split()) >= 3:
                return _tidy(first)
            return _tidy(src)
    return ""


def make_title(clip: dict, project: dict | None = None, llm=None) -> str:
    banned = [b.lower() for b in SD.rules(str(clip.get("template") or "podcast"))["banned"]]
    transcript = SD.clip_transcript(clip)
    context = str(clip.get("context_line") or (clip.get("description") or "").split("\n")[0] or "")
    try:
        t = _tidy((llm or _llm)(transcript, context))
        if t and not looks_like_slug(t, clip.get("slug", "")) and not any(b in t.lower() for b in banned) and len(t.split()) >= 2:
            return t
    except Exception:  # noqa: BLE001 - model/network failure: readable fallback
        pass
    return fallback_title(clip)
