"""Fenced proofread (WP1 / Kualitas, spec a.3).  The LLM may only suggest spelling / punctuation / case / glossary fixes for words
that already exist.  Code is the final judge: every proposal goes through `validate_change`, and every proposal (accepted or not) is logged.

    proof(words, glossary=None, *, passb=None, lexicon=None, llm=None, use_llm=True, source_id="") -> (words_out, proof_log)

words: [{"t","s","e","ragu","reasons","p",...}] - times are never touched, no word is ever added, removed, split or merged
       (merge only when pass B has the merged word in the same time range).
Allowed ops
    punct     only leading/trailing punctuation changes ("tau" -> "tau.")
    case      only upper/lower case changes ("jimny" -> "Jimny")
    spelling  same word after the variant table (ngak -> nggak), OR edit distance <= 1 with the same consonant skeleton and the new word is in
              the source lexicon
    glossary  the word is `ragu`, the replacement is a VERIFIED glossary term (plus the -nya/-lah suffix the word already had) and
              pass B agrees or the words look alike (ratio >= 0.75)
Rejected hard: replace, insert, delete, split, merge (except the pass-B exception above), any change to a word that is not allowed by the above.
`house_spelling` (gak -> nggak ...) is applied by code, not by the LLM.
proof_log item: {"i","t","old","new","op","rule","reason_llm","accepted","why"}
`llm(payload) -> [{"i": int, "op": str, "new": str, "reason": str}]` can be injected (tests); the default calls model_router (text_json,
tag "proofread_guard") and degrades to "no LLM proposals" when the router or the key is missing.
"""
from __future__ import annotations

import difflib
import json
import re

ALLOWED_OPS = ("punct", "case", "spelling", "glossary")
REJECTED_OPS = ("replace", "insert", "delete", "split", "merge")
# variant groups: every member normalises to the first one
VARIANT_GROUPS = [
    ("nggak", "gak", "ga", "enggak", "ngga", "ngak", "nggk", "gk", "engga"), ("gue", "gua", "gw"), ("lu", "lo", "loe", "elu"),
    ("tahu", "tau"), ("sudah", "udah", "udh"), ("kalau", "kalo", "klo"), ("saja", "aja"), ("memang", "emang", "emg"),
    ("bagaimana", "gimana"), ("tidak", "gak"), ("banget", "bgt"), ("sama", "sm"), ("yang", "yg"), ("dengan", "dgn"),
]
_VARIANT = {}
for _grp in VARIANT_GROUPS:
    for _w in _grp:
        _VARIANT.setdefault(_w, _grp[0])
_SUFFIX_RE = re.compile(r"(nya|lah|kah|ku|mu)$")


def variant_norm(token: str) -> str:
    n = re.sub(r"[^0-9a-z]", "", str(token).lower())
    return _VARIANT.get(n, n)


def _edge_split(tok: str) -> tuple[str, str, str]:
    m = re.match(r"^([^\w]*)(.*?)([^\w]*)$", tok, flags=re.UNICODE | re.S)
    return (m.group(1), m.group(2), m.group(3)) if m else ("", tok, "")


def _skeleton(w: str) -> str:
    return re.sub(r"[aiueo]", "", w.lower())


def _edit1(a: str, b: str) -> bool:
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    # at most one single-character edit
    ops = [o for o in sm.get_opcodes() if o[0] != "equal"]
    if len(ops) != 1:
        return False
    tag, i1, i2, j1, j2 = ops[0]
    return max(i2 - i1, j2 - j1) <= 1


def classify_change(old: str, new: str) -> str | None:
    """Cheapest op that explains old -> new, or None."""
    if old == new:
        return None
    lo, co, to = _edge_split(old)
    ln, cn, tn = _edge_split(new)
    if co == cn and (lo, to) != (ln, tn):
        return "punct"
    if old.lower() == new.lower():
        return "case"
    if co.lower() == cn.lower():          # case + punctuation
        return "case"
    return "spelling"


def validate_change(old: str, new: str, op: str, *, ragu: bool = False, glossary: dict | None = None, passb: str | None = None,
                    lexicon: set | None = None) -> tuple[bool, str, str]:
    """-> (accepted, rule, why).  `op` is what the proposer claimed; the code checks it against the real difference."""
    op = str(op or "").lower()
    if op in REJECTED_OPS or op not in ALLOWED_OPS:
        return False, "op_not_allowed", f"op '{op}' is not allowed"
    if not new or not str(new).strip() or " " in str(new).strip():
        return False, "multi_or_empty", "replacement must be exactly one non-empty token"
    if old == new:
        return False, "no_change", "identical"
    real = classify_change(old, new)
    lo, co, to = _edge_split(old)
    ln, cn, tn = _edge_split(new)
    if op == "punct":
        if co == cn:
            return True, "punct", "only punctuation changed"
        return False, "punct_changed_letters", "letters differ"
    if op == "case":
        if co.lower() == cn.lower():
            return True, "case", "only case changed"
        return False, "case_changed_letters", "letters differ"
    if op == "spelling":
        if co.lower() == cn.lower():
            return True, "case", "only case changed"
        if variant_norm(co) == variant_norm(cn) and variant_norm(co):
            return True, "spelling_variant", "same word in the variant table"
        a, b = co.lower(), cn.lower()
        if lexicon is not None and _edit1(a, b) and _skeleton(a) == _skeleton(b) and b in lexicon and a not in lexicon:
            return True, "spelling_edit1", "edit distance 1, same consonants, new word is in the source lexicon and the old one is not"
        return False, "spelling_not_proven", "not a variant and not an edit-1 consonant-preserving fix inside the lexicon"
    if op == "glossary":
        if not ragu:
            return False, "glossary_not_ragu", "only words flagged ragu may be replaced from the glossary"
        if glossary is None:
            return False, "glossary_missing", "no glossary"
        import glossary as G
        ent = None
        base, suffix = cn.lower(), ""
        m = _SUFFIX_RE.search(base)
        for e in glossary.get("entries", []):
            if not e.get("verified"):
                continue
            terms = [e["term"], *e.get("aliases", [])]
            for t in terms:
                tl = re.sub(r"[^0-9a-z ]", "", t.lower())
                if cn.lower() == tl or (m and base[: m.start()] == tl):
                    ent, suffix = e, (m.group(1) if m and base[: m.start()] == tl else "")
                    break
            if ent is not None:
                break
        if ent is None or " " in ent["term"].strip() and cn.lower().replace(suffix, "") != ent["term"].lower():
            return False, "glossary_not_verified", "replacement is not a verified glossary term"
        sim = difflib.SequenceMatcher(None, re.sub(r"[^0-9a-z]", "", co.lower()), re.sub(r"[^0-9a-z]", "", cn.lower()), autojunk=False).ratio()
        pb = variant_norm(passb) if passb else ""
        if pb and pb == variant_norm(cn):
            return True, "glossary_passb", "pass B agrees with the glossary term"
        sim_core = difflib.SequenceMatcher(None, G._strip_suffix(re.sub(r"[^0-9a-z]", "", co.lower())),
                                           G._strip_suffix(re.sub(r"[^0-9a-z]", "", cn.lower())), autojunk=False).ratio()
        if max(sim, sim_core) >= 0.75:
            return True, "glossary_similar", f"similarity {max(sim, sim_core):.2f} to a verified term"
        return False, "glossary_dissimilar", f"similarity {max(sim, sim_core):.2f} < 0.75 and pass B does not agree"
    return False, "unknown", real or ""


# --------------------------------------------------------------------------- default LLM proposer
SYSTEM = (
    "Kamu korektor caption bahasa Indonesia santai (podcast). Tugasmu SANGAT sempit: usulkan perbaikan ejaan, tanda baca, atau huruf besar untuk kata "
    "yang SUDAH ADA. DILARANG mengganti kata dengan kata lain, menambah, menghapus, memecah, atau menggabung kata. Jangan menebak nama. "
    "Op yang boleh: punct, case, spelling, glossary. glossary hanya untuk kata bertanda ragu dan hanya ke istilah glosarium yang diberikan. "
    'Balas HANYA JSON: {"changes":[{"i":int,"op":"punct|case|spelling|glossary","new":"satu kata","reason":"maks 15 kata"}]}. '
    "Kalau tidak ada yang perlu diubah balas {\"changes\":[]}.")


def _default_llm(payload: dict) -> list[dict]:
    try:
        import model_router as R
        R._load_key()

        def build(m):
            return {"messages": [{"role": "system", "content": SYSTEM},
                                 {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                    "max_completion_tokens": 2000, "temperature": 0.0, "response_format": {"type": "json_object"},
                    "thinking": {"type": "disabled"}, "custom_params": {"thinking": {"type": "disabled"}}, "reasoning": {"effort": "none"}}

        def parse(res, m):
            content = res["choices"][0]["message"]["content"]
            if isinstance(content, list):
                content = "\n".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
            d = json.loads(re.sub(r"^```(?:json)?|```$", "", str(content).strip(), flags=re.M).strip())
            return d.get("changes", [])
        out, _meta = R.call_with_fallback("text_json", build, parse, tag="proofread_guard", timeout=120, attempts_per_model=2)
        return list(out or [])
    except Exception:  # noqa: BLE001 - never block a render on the proofreader; no proposals = no changes
        return []


# --------------------------------------------------------------------------- main
def proof(words: list[dict], glossary: dict | None = None, *, passb: list | None = None, lexicon: set | None = None, llm=None,
          use_llm: bool = True) -> tuple[list[dict], list[dict]]:
    """Returns (new words list, proof_log).  Input words are not mutated."""
    out = [dict(w) for w in words]
    log: list[dict] = []
    house = {}
    if glossary:
        import glossary as G
        house = G.house_spelling(glossary)

    def passb_for(w: dict) -> str | None:
        if w.get("b"):
            return w.get("b")
        return None

    def apply(i: int, new: str, op: str, rule: str, reason: str, why: str):
        old = out[i]["t"]
        out[i]["changed_from"] = out[i].get("changed_from", old)
        out[i]["t"] = new
        if op == "glossary":
            rs = [r for r in out[i].get("reasons", []) if r != "nama_belum_verifikasi"]
            out[i]["reasons"] = rs
            out[i]["ragu"] = bool(rs)
        log.append({"i": i, "t": out[i].get("s"), "old": old, "new": new, "op": op, "rule": rule, "reason_llm": reason, "accepted": True, "why": why})

    def reject(i: int, new, op, rule, reason, why):
        log.append({"i": i, "t": out[i].get("s"), "old": out[i]["t"], "new": new, "op": op, "rule": rule, "reason_llm": reason, "accepted": False, "why": why})

    # 1. house spelling by code (word-for-word table, case and punctuation kept)
    for i, w in enumerate(out):
        lo, core, tr = _edge_split(w["t"])
        tgt = house.get(core.lower())
        if tgt and tgt != core.lower():
            new = lo + (tgt.capitalize() if core[:1].isupper() else tgt) + tr
            ok, rule, why = validate_change(w["t"], new, "spelling", lexicon=lexicon)
            if ok:
                apply(i, new, "spelling", "house_spelling", "", why)

    # 2. deterministic glossary fix for ragu name words
    if glossary:
        import glossary as G
        for i, w in enumerate(out):
            if not w.get("ragu") or "nama_belum_verifikasi" not in w.get("reasons", []):
                continue
            lo, core, tr = _edge_split(w["t"])
            ent = G.lookup(glossary, core, 0.75, verified=True)
            if ent is None or " " in ent["term"].strip():
                continue
            m = _SUFFIX_RE.search(core.lower())
            suf = m.group(1) if m and G._strip_suffix(re.sub(r"[^0-9a-z]", "", core.lower())) != re.sub(r"[^0-9a-z]", "", core.lower()) else ""
            new = lo + ent["term"] + suf + tr
            if new == w["t"]:
                continue
            ok, rule, why = validate_change(w["t"], new, "glossary", ragu=True, glossary=glossary, passb=passb_for(w), lexicon=lexicon)
            if ok:
                apply(i, new, "glossary", rule, "", why)
            else:
                reject(i, new, "glossary", rule, "", why)

    # 3. LLM proposals, then code validation
    if use_llm and out:
        payload = {"words": [{"i": i, "t": w["t"], "ragu": bool(w.get("ragu")), "reasons": w.get("reasons", []), "pass_b": w.get("b")}
                             for i, w in enumerate(out)],
                   "glossary": [e["term"] for e in (glossary or {}).get("entries", []) if e.get("verified")]}
        try:
            proposals = (llm or _default_llm)(payload) or []
        except Exception as exc:  # noqa: BLE001
            proposals = []
            log.append({"i": -1, "t": None, "old": None, "new": None, "op": "llm", "rule": "llm_error", "reason_llm": "", "accepted": False,
                        "why": f"{type(exc).__name__}: {str(exc)[:100]}"})
        seen = set()
        for pr in proposals:
            try:
                i = int(pr.get("i"))
            except (TypeError, ValueError):
                continue
            op, new, reason = str(pr.get("op", "")).lower(), str(pr.get("new", "")), str(pr.get("reason", ""))[:200]
            if not (0 <= i < len(out)):
                log.append({"i": i, "t": None, "old": None, "new": new, "op": op, "rule": "bad_index", "reason_llm": reason, "accepted": False,
                            "why": "index out of range"})
                continue
            if op == "merge":
                ok, rule, why = _check_merge(out, i, new, passb)
                if ok:
                    reject(i, new, op, "merge_unsupported_in_place", reason, "merge accepted by rule but never applied automatically (timing)")
                else:
                    reject(i, new, op, rule, reason, why)
                continue
            if i in seen:
                reject(i, new, op, "duplicate", reason, "one change per word")
                continue
            ok, rule, why = validate_change(out[i]["t"], new, op, ragu=bool(out[i].get("ragu")), glossary=glossary, passb=passb_for(out[i]),
                                            lexicon=lexicon)
            if ok:
                seen.add(i)
                apply(i, new, op, rule, reason, why)
            else:
                reject(i, new, op, rule, reason, why)
    return out, log


def _check_merge(words: list[dict], i: int, new: str, passb: list | None) -> tuple[bool, str, str]:
    """merge words[i] + words[i+1] is allowed only when pass B holds that merged word over the same time range."""
    if i + 1 >= len(words) or not passb:
        return False, "merge_no_passb", "merge needs pass B evidence"
    target = re.sub(r"[^0-9a-z]", "", new.lower())
    s, e = words[i]["s"], words[i + 1]["e"]
    for b in passb:
        bt = re.sub(r"[^0-9a-z]", "", str(b.get("t", "")).lower())
        if bt == target and b["s"] < e and b["e"] > s:
            return True, "merge_passb", "pass B has the merged word"
    return False, "merge_no_passb", "pass B does not have the merged word"
