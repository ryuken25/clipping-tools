"""Smart, non-slop YouTube descriptions.

Deterministic structure; the LLM (model_router, task text_json) only fills ONE context sentence (max 220 chars):

    <context sentence(s)>

    Sumber: <link to the original video at the clip's timestamp>
    <source url with ?t= timestamp>

    <channel disclaimer, fixed per template>

    <hashtags>        (assembled at upload time from core + user + #Shorts; see hashtags.py)

`lint_description` rejects banned phrases (templates\\*.json description_rules.banned + settings), more than 1 emoji, more than 1 '!',
more than 2 ALL-CAPS words, and claims whose key nouns are missing from the transcript.  Generation retries max 2x, then falls back to a
sentence built from the title.  A user's own edits only get warnings (lint never blocks saving).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import db
import hashtags as H

APP_DIR = Path(__file__).resolve().parent
MAX_CONTEXT = 220
MAX_REGEN = 2
EMOJI_RX = re.compile("[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F2FF\U00002B50\U00002B55\U0000203C\U00002049\U0001F1E6-\U0001F1FF]")
STOP = set("""yang untuk dengan dalam dari pada atau juga akan adalah karena sebagai tetapi namun setelah sebelum ketika sedang tentang antara
bahwa dapat harus lebih sangat sudah belum masih hanya setiap semua banyak seorang mereka kamu kita kami dia ini itu ada tidak bukan
about their there which would could should these those being after before while where because through during between another other
klip video momen cerita kejadian orang sesuatu lalu kemudian akhirnya malah tapi ternyata""".split())
FALLBACK_DISCLAIMER = "Klip ini diambil dari video asli. Hak cipta milik pemilik video asli."


# ------------------------------------------------------------------ rules
def _template_raw(tid: str) -> dict:
    try:
        return json.loads((APP_DIR / "templates" / f"{re.sub(r'[^a-z0-9_-]', '', str(tid or 'podcast').lower())}.json").read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def rules(template_id: str | None) -> dict:
    r = (_template_raw(template_id or "podcast").get("description_rules") or {})
    extra = []
    try:
        extra = [str(x) for x in (db.get_setting("banned_phrases", []) or [])]
    except Exception:  # noqa: BLE001
        pass
    banned = [str(x).strip() for x in (r.get("banned") or []) + extra if str(x).strip()]
    return {"banned": list(dict.fromkeys(banned)), "disclaimer": str(r.get("disclaimer") or FALLBACK_DISCLAIMER)}


# ------------------------------------------------------------------ linter
def _authored(text: str, disclaimer: str = "") -> str:
    """Strip what we did not write ourselves (source line, urls, hashtag line, fixed disclaimer) before linting."""
    out = []
    dis = (disclaimer or "").strip()
    for ln in text.splitlines():
        s = ln.strip()
        if not s:
            continue
        if s.lower().startswith("sumber:") or s.lower().startswith("suara:") or re.match(r"https?://", s) or (dis and s == dis):
            continue
        if re.fullmatch(r"(?:#\w+\s*)+", s):
            continue
        out.append(s)
    return "\n".join(out)


def _tokens(s: str) -> list[str]:
    return re.findall(r"[^\W\d_]{3,}", s.lower(), flags=re.UNICODE)


_VERBISH = re.compile(r"^(meng|meny|mem|men|me|ber|ter|di|ke|se)[a-z]{3,}|[a-z]{3,}(kan|nya|lah|kah)$")


def key_nouns(text: str) -> list[str]:
    """Content words worth checking against the transcript: long, not a stopword, and not an Indonesian verb/paraphrase form
    (meng-/ber-/ter-/di-... or -kan/-nya), because paraphrasing legitimately changes those words."""
    return [w for w in dict.fromkeys(_tokens(text)) if len(w) >= 5 and w not in STOP and not _VERBISH.match(w)]


def missing_in_transcript(text: str, transcript: str) -> list[str]:
    """Key words of `text` that never appear in the transcript (substring or same 5-letter stem)."""
    tr = transcript.lower()
    stems = {w[:5] for w in _tokens(transcript)}
    return [w for w in key_nouns(text) if w not in tr and w[:5] not in stems]


def lint_description(text: str, banned=None, transcript: str = "", *, disclaimer: str = "", template: str | None = None) -> dict:
    """{'ok': bool, 'issues': [{'code', 'msg'}]}.  Pass `template` to load that template's banned list + disclaimer automatically."""
    if template is not None and banned is None:
        rl = rules(template)
        banned, disclaimer = rl["banned"], disclaimer or rl["disclaimer"]
    body = _authored(text or "", disclaimer)
    issues: list[dict] = []
    low = body.lower()
    for ph in banned or []:
        if re.search(r"(?<!\w)" + re.escape(ph.lower()) + r"(?!\w)", low):
            issues.append({"code": "banned_phrase", "msg": f"Frasa terlarang: '{ph}'"})
    n_emoji = len(EMOJI_RX.findall(body))
    if n_emoji > 1:
        issues.append({"code": "emoji", "msg": f"{n_emoji} emoji (maks 1)"})
    n_excl = body.count("!") + body.count("‼") * 2 + body.count("❗")
    if n_excl > 1:
        issues.append({"code": "exclamation", "msg": f"{n_excl} tanda seru (maks 1)"})
    caps = [w for w in re.findall(r"[^\W\d_]{3,}", body, flags=re.UNICODE) if w.isupper()]
    if len(caps) > 2:
        issues.append({"code": "all_caps", "msg": f"{len(caps)} kata HURUF BESAR (maks 2): {', '.join(caps[:4])}"})
    if transcript and transcript.strip():
        missing = missing_in_transcript(body, transcript)
        keys = key_nouns(body)
        if missing and (len(missing) >= 3 or (len(missing) >= 2 and len(missing) / max(1, len(keys)) > 0.5)):
            issues.append({"code": "unsupported_claim", "msg": "Kata kunci tidak ada di transkrip: " + ", ".join(missing[:5])})
    return {"ok": not issues, "issues": issues}


# ------------------------------------------------------------------ pieces
def clip_transcript(clip: dict) -> str:
    d = Path(clip.get("file_path") or "").parent
    try:
        f = next(d.glob("*.srt"), None)
        if not f:
            return ""
        return " ".join(l.strip() for l in f.read_text(encoding="utf-8", errors="replace").splitlines()
                        if l.strip() and not l.strip().isdigit() and "-->" not in l)
    except OSError:
        return ""


def source_lines(project: dict | None, clip: dict) -> str:
    p = project or {}
    url = str(p.get("source_url") or "")
    if not url:
        return ""
    title = re.sub(r"[<>]", "", str(p.get("source_title") or "")).strip()
    chan = re.sub(r"[<>]", "", str(p.get("source_channel") or "")).strip()
    head = "Sumber:"
    m = re.search(r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})", url)
    t = clip.get("source_start_s")
    if m and t is not None:
        link = f"https://youtu.be/{m.group(1)}?t={int(float(t))}"
    else:
        link = url
    return f"{head} {link}"


def source_credit(row, desc: str = "") -> str:
    """The 'Sumber: <link at the clip's timestamp>' line every platform's description / caption carries (YouTube description, Instagram + Facebook caption, TikTok caption).
    The line the description already holds wins (the owner may have edited it); else it is built from the clip's source.  "" when the clip has no source link."""
    lines = str(desc or "").replace(chr(13), "").split(chr(10))
    for i, ln in enumerate(lines):
        if ln.strip().lower().startswith("sumber:") and len(ln.strip()) > 8:
            out = ln.strip()
            nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
            if re.fullmatch(r"https?://\S+", nxt) and nxt not in out:         # the link may sit on its own line right below (tidy format): keep it with the credit
                out += " " + nxt
            return out
    try:
        keys = row.keys()
        proj = {"source_url": row["source_url"] if "source_url" in keys else "", "source_title": row["source_title"] if "source_title" in keys else ""}
        clip = {"source_start_s": row["source_start_s"] if "source_start_s" in keys else None}
    except Exception:  # noqa: BLE001
        return ""
    return source_lines(proj, clip)


def ensure_source_line(desc: str, row) -> str:
    """A description that has no 'Sumber:' line yet (written before the clip had its source, or typed by hand) gets one before it is sent: a new paragraph before the
    copyright disclaimer when there is one, else at the end.  A description that already has the line is returned as it is."""
    text = str(desc or "")
    if any(ln.strip().lower().startswith("sumber:") for ln in text.replace(chr(13), "").split(chr(10))):
        return text
    credit = source_credit(row, "")
    if not credit:
        return text
    lines = text.rstrip().split(chr(10))
    for i, ln in enumerate(lines):
        if re.search(r"klip ini (dipotong|diambil) dari video (asli|aslinya)", ln, re.I):
            head = chr(10).join(lines[:i]).rstrip()
            return (head + chr(10) * 2 if head else "") + credit + chr(10) * 2 + chr(10).join(lines[i:])
    return text.rstrip() + chr(10) * 2 + credit


def title_fallback(title: str) -> str:
    """Deterministic one-liner from the title that always passes the linter."""
    t = EMOJI_RX.sub("", title or "").replace("!", ".").replace("‼", ".")
    t = re.sub(r"\s+", " ", t).strip(" .-|")
    t = " ".join(w.capitalize() if (len(w) >= 3 and w.isupper()) else w for w in t.split())
    s = f"Ini potongan momen {t}." if t else "Ini potongan dari video aslinya."
    return s[:MAX_CONTEXT].rstrip()


def attribution_lines(clip: dict | None, video_path=None) -> list[str]:
    """Credit lines the description MUST carry (the hook shared with the music swap, MUSIC_SWAP_INTEGRATION.md): the clip's replacement-music credit
    (`clips.music_attribution`, when a track with an attribution was used) and the user's own CC BY sounds in the video ('Suara: <attribution>', sfx_user_lib).
    video_path = the exact file being uploaded (an edit version); else the clip's own render and its active edit version."""
    clip = clip or {}
    out: list[str] = []
    ma = str(clip.get("music_attribution") or "").strip()
    if ma:
        out.append(ma)
    try:
        import sfx_user_lib as UL
        out += UL.attribution_for_clip(clip, video_path)
    except Exception:  # noqa: BLE001 - credits must never break description generation
        pass
    return list(dict.fromkeys(x for x in out if x))


def with_attribution(desc: str, clip: dict | None, video_path=None) -> str:
    """`desc` with the missing credit lines inserted right under the 'Sumber:' line (else at the end).  Idempotent: lines already present are not added twice."""
    lines = attribution_lines(clip, video_path)
    body = desc or ""
    have = {ln.strip() for ln in body.splitlines()}
    missing = [ln for ln in lines if ln.strip() not in have]
    if not missing:
        return body
    rows = body.splitlines()
    idx = next((i for i, ln in enumerate(rows) if ln.strip().lower().startswith("sumber:")), None)
    if idx is None:
        return (body.rstrip() + "\n\n" if body.strip() else "") + "\n".join(missing)
    return "\n".join(rows[: idx + 1] + missing + rows[idx + 1:])


def assemble(context: str, project: dict | None, clip: dict, disclaimer: str) -> str:
    parts = [context.strip()]
    src = source_lines(project, clip)
    cred = attribution_lines(clip)
    if src:
        parts.append("\n".join([src] + cred))
    elif cred:
        parts.append("\n".join(cred))
    if disclaimer:
        parts.append(disclaimer.strip())
    return "\n\n".join(parts)


COMMENT_RULES = (
    "SATU komen pancingan buat di-pin (Instagram/Facebook): pertanyaan pendek ke penonton, maksimal 70 karakter, gaul banget dan tidak baku, kayak anak nongkrong ngetik di komen. "
    "Bentuk utama: 'Siapa disini yang <hal spesifik dari klip> juga?? KWKW' (ambil kata atau kejadian PERSIS dari klip, jangan pakai 'pernah ngalamin' atau judul klip mentah). "
    "Bentuk lain kalau klipnya soal pendapat: 'Kalian setuju <hal dari klip>??' atau 'Kalian <suka/cinta/takut> <hal dari klip> juga?? WKKW'. Boleh dua tanda tanya '??' dan tawa huruf besar di akhir (WKWK, KWKW, WKKW). "
    "Contoh GAYA saja (jangan disalin kalau klipnya beda topik): 'Kalian setuju Balmond satanik??' | 'Siapa disini yang juara kelas nilainya 48 juga?? KWKW' | 'Siapa disini yang cinta janda juga?? KWKW'."
)


def _llm_context(title: str, transcript: str, template_id: str, feedback: str = "") -> str:
    """One text_json call through model_router. Returns the context sentence (not yet linted)."""
    import model_router as R
    R._load_key()
    system = ("Kamu menulis deskripsi singkat YouTube Shorts dari klip, seperti temen yang lagi cerita ke temennya: bahasa Indonesia gaul, santai, "
              "kayak ngomong beneran (boleh 'nih', 'banget', 'wkwk' maksimal satu kali, 'ini mereka bahas ...'). Bukan bahasa laporan atau berita: "
              "jangan pakai 'Obrolan ini membahas', 'Video ini menampilkan', 'disarankan', 'kemudian'. Satu kalimat saja, maksimal 160 karakter. Tambah juga 2 sampai 3 hashtag topik (satu kata atau gabungan kata, huruf kecil, tanpa spasi, sesuai isi klip, bukan nama brand atau orang yang tidak disebut, contoh: #wifi #keluarga #makanan). "
              "Contoh gaya: 'ini mereka bahas wifi mama yang ada masalah wkwk'. "
              "Tambah juga field comment: " + COMMENT_RULES + " Hanya dari isi klip, tanpa hashtag, tanpa link, tanpa ajakan like/subscribe. "
              "Aturan keras: hanya fakta yang benar-benar ada di transkrip, jangan ngarang atau melebih-lebihkan; tanpa emoji; tanpa tanda seru; "
              "tanpa ajakan like/subscribe; tanpa kata hype (epik, luar biasa, wajib ditonton, bikin ngakak, gak nyangka). "
              'Balas hanya JSON: {"context": "...", "hashtags": ["#...", "#..."], "comment": "..."}')
    user = f"Judul klip: {title}\nTemplate: {template_id}\nTranskrip klip:\n{transcript[:3000]}\n" + (f"\nPerbaiki, versi sebelumnya ditolak: {feedback}\n" if feedback else "")

    def build(m):
        return {"messages": [{"role": "system", "content": system}, {"role": "user", "content": user}], "max_completion_tokens": 400, "temperature": 0.3,
                "thinking": {"type": "disabled"}, "custom_params": {"thinking": {"type": "disabled"}}, "reasoning": {"effort": "none"},
                "response_format": {"type": "json_object"}}

    def parse(res, m):
        c = res["choices"][0]["message"]["content"]
        if isinstance(c, list):
            c = "\n".join(str(p.get("text", "")) for p in c if isinstance(p, dict))
        js = json.loads(re.search(r"\{.*\}", c, re.S).group(0))
        s = str(js["context"]).strip()
        if not s:
            raise ValueError("empty")
        tags = js.get("hashtags") if isinstance(js.get("hashtags"), list) else []
        return {"context": s, "hashtags": [str(t) for t in tags][:5], "comment": " ".join(str(js.get("comment") or "").split())}

    val, _meta = R.call_with_fallback("text_json", build, parse, tag="smart_desc", attempts_per_model=2, max_models=3, timeout=90)
    return val


def generate(clip: dict, project: dict | None = None, *, llm=None) -> dict:
    """Build the description for a clip.  `llm(title, transcript, template, feedback) -> str` is injectable (tests).
    Returns {context, description, hashtags, full_text, lint, fallback_used, attempts, transcript_found}."""
    llm = llm or _llm_context
    tid = str(clip.get("template") or "podcast")
    rl = rules(tid)
    title = clip.get("title_final") or clip.get("title_id") or clip.get("title_en") or clip.get("slug") or ""
    transcript = clip_transcript(clip)
    context, feedback, attempts, fallback = "", "", 0, False
    topic_tags: list = []
    comment_raw = ""
    last_lint = None
    for attempt in range(1 + MAX_REGEN):
        attempts += 1
        try:
            got = llm(title, transcript, tid, feedback)
            if isinstance(got, dict):
                cand, topic_tags = str(got.get("context") or "").strip(), (got.get("hashtags") or [])
                if got.get("comment"):
                    comment_raw = str(got["comment"])
            else:
                cand = str(got or "").strip()
        except Exception as exc:  # noqa: BLE001 - model/network failure: go straight to the deterministic fallback
            feedback = f"llm error {type(exc).__name__}"
            break
        if len(cand) > MAX_CONTEXT:
            feedback = f"terlalu panjang ({len(cand)} karakter, maks {MAX_CONTEXT})"
            last_lint = {"ok": False, "issues": [{"code": "too_long", "msg": feedback}]}
            continue
        last_lint = lint_description(cand, rl["banned"], transcript, disclaimer=rl["disclaimer"])
        if last_lint["ok"]:
            context = cand
            break
        feedback = "; ".join(i["msg"] for i in last_lint["issues"])
    if not context:
        context, fallback = title_fallback(title), True
    desc = assemble(context, project, clip, rl["disclaimer"])
    try:
        user_tags = json.loads(clip.get("user_hashtags_json") or "[]")
    except ValueError:
        user_tags = []
    core = db.get_setting("core_hashtags", {}) or {}
    tags = H.status(core.get(clip.get("channel") or "momen", H.DEFAULT_CORE.get(clip.get("channel") or "momen", [])), user_tags)["tags"]
    suggested = []
    banned_low = [b.lower() for b in rl["banned"]]
    for t in H.normalize_list(topic_tags):
        if t.lower() not in [x.lower() for x in tags] and t.lower() != "#shorts" and not any(b in t.lower() for b in banned_low) and len(suggested) < 3:
            suggested.append(t)
    # auto-fill: the suggestions join the clip's hashtags (the user can still delete or replace them in the drawer)
    tags = H.status(core.get(clip.get("channel") or "momen", H.DEFAULT_CORE.get(clip.get("channel") or "momen", [])), [*user_tags, *suggested])["tags"]
    comment = ""
    try:                      # the smart comment written in the same call: kept only when it passes its own lint, saved for the clip unless the owner already edited one
        import smart_comment as SC
        if comment_raw and not SC.lint(comment_raw, rl["banned"]) and not SC.copies_example(comment_raw, f"{title} {transcript}"):
            comment = comment_raw
            if clip.get("id") and not (SC.get(int(clip["id"])) or {}).get("edited"):
                SC.save(int(clip["id"]), comment, "question", edited=False)
    except Exception:  # noqa: BLE001 - never let the bonus comment break a description
        comment = ""
    return {"context": context, "comment": comment, "description": desc, "hashtags": tags, "suggested_hashtags": suggested, "full_text": desc + "\n\n" + " ".join(tags),
            "lint": lint_description(desc, rl["banned"], transcript, disclaimer=rl["disclaimer"]), "fallback_used": fallback,
            "attempts": attempts, "transcript_found": bool(transcript.strip()), "feedback": feedback if fallback else ""}


def deterministic(clip: dict, project: dict | None = None) -> str:
    """Description body without any LLM call (used when a clip is uploaded with no saved description)."""
    rl = rules(str(clip.get("template") or "podcast"))
    ctx = (clip.get("context_line") or "").strip()
    if not ctx or not lint_description(ctx, rl["banned"], disclaimer=rl["disclaimer"])["ok"] or len(ctx) > MAX_CONTEXT:
        ctx = title_fallback(clip.get("title_final") or clip.get("title_id") or clip.get("title_en") or clip.get("slug") or "")
    return assemble(ctx, project, clip, rl["disclaimer"])
