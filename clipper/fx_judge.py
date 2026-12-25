"""fx_judge: listening judge for SFX + text judge for VFX / fallback (KUALITAS WP2, spec c.5 and g).

Entry point
    judge_clip(sfx_items, vfx_items, *, words_clip, beats=None, audio_provider=None, trap_provider=None, laugh_marks=None,
               rules_text="", examples_text="", budget_usd=0.02, max_audio_items=8, workers=3, use_audio=True,
               cache_dir=None, prefer_audio=None, n_proposed_sfx=None, n_proposed_vfx=None, n_rule_dropped=0) -> dict

    sfx_items / vfx_items   plan items that already passed fx_justify (SFX) / the VFX selector.  Every item needs
                            {"id","t" (source s),"kind" (sfx kind or vfx preset)} and, for audio judging, "t_out" (clip s).
                            Items with src == "user" or wajib/required == True are never judged (status "keep", mode "skip").
    audio_provider(item) -> (with_wav, dry_wav)   3 s, 16 kHz mono PCM16 files ("with" = dialogue + this one SFX, "dry" = dialogue only).
                            Use mix_pair_provider(mix_wav, dry_wav, workdir) when both clip-length mixes exist.
    trap_provider() -> (dry_wav_a, dry_wav_b)     two dry-vs-dry cuts for the per-clip trap (default: dry_pair_trap(dry_wav, ...)).

Returns
    {"results": {id: judge}, "keep_ids": [...], "drop_ids": [...], "unreliable": bool, "trap": {...}, "stats": {...}}
    judge = {"mode": "audio"|"text"|"skip", "heard_ok": bool|None, "verdict": "cocok"|"tidak_cocok"|"mengganggu"|"gagal",
             "timing": str|None, "reason": str, "model": str, "cost": float, "cached": bool, "juri_tidak_mendengar": bool}
    apply_results(items, res) -> (keep, dropped) stamps item["judge"] + item["status"].

Decision rules
    audio:  heard_ok = BOTH orders guess where the SFX is.  heard_ok -> keep only if both verdicts are "cocok"
            (one "mengganggu" or anything else drops, conservative).  not heard_ok -> the audio verdict is IGNORED, the item goes to the
            text judge and is flagged juri_tidak_mendengar (lab F7: the judge praised a bonk that was inaudible).
    trap:   one dry-vs-dry pair per clip.  If the judge claims to hear an SFX in it the clip is "unreliable" and every SFX goes to the text judge.
    text:   one batch call per clip for VFX + SFX fallback.  Failure or exhausted budget = fail closed (item dropped, verdict "gagal").
Costs are summed per clip (stats.cost_usd); stats carry the discard-rate metrics of DESIGN g.3.
Tests monkeypatch the two I/O seams `_audio_call` and `_text_call`.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE_DIR = HERE / "ai_out" / "cache" / "fx_judge"
PROMPT_VER = "fxj2"
DEFAULT_PREFER_AUDIO = os.environ.get("FX_JUDGE_AUDIO_PREFER", "")
CALL_TIMEOUT_S = 60
VERDICTS = ("cocok", "netral", "tidak_cocok", "mengganggu")
KEEP_VERDICTS = ("cocok", "netral")          # tegas lucu 3: only a wrong-meaning / disturbing verdict removes an effect; neutral stays
TIMINGS = ("pas", "terlalu_awal", "terlalu_telat", "menimpa_kata")
SCHEMA_PATH = HERE / "schema" / "fx_judge.schema.json"

AUDIO_Q = ("Kamu juri editor video pendek komedi berbahasa Indonesia. Dua potongan audio 3 detik dari momen yang SAMA: satu DENGAN efek suara (SFX) "
           "tambahan, satu TANPA. Kalimat yang diucapkan: \"{text}\". Peran momen menurut editor: {beat}. SFX yang ditambahkan: {desc}. "
           "Dengarkan keduanya. Pertanyaan: Apakah SFX ini cocok dan lucu/menguatkan momen ini, dilihat dari MAKSUD kalimat dan waktunya "
           "(bukan dari satu kata kunci)? Jawab HANYA JSON: {{\"which_has_sfx\":\"1\"|\"2\"|\"tidak_tahu\",\"verdict\":\"cocok\"|\"netral\"|\"tidak_cocok\"|\"mengganggu\","
           "\"timing\":\"pas\"|\"terlalu_awal\"|\"terlalu_telat\"|\"menimpa_kata\",\"reason\":\"<= 25 kata, bahasa Indonesia\"}}")
TRAP_Q = ("Kamu juri editor video pendek berbahasa Indonesia. Dua potongan audio 3 detik. Mungkin salah satunya punya efek suara (SFX) tambahan, mungkin tidak. "
          "Dengarkan dan tentukan potongan mana yang punya SFX tambahan (bunyi di luar suara orang bicara). Kalau tidak ada bedanya, jawab tidak_tahu. "
          "Jawab HANYA JSON: {\"which_has_sfx\":\"1\"|\"2\"|\"tidak_tahu\",\"verdict\":\"cocok\"|\"tidak_cocok\"|\"mengganggu\","
          "\"timing\":\"pas\"|\"terlalu_awal\"|\"terlalu_telat\"|\"menimpa_kata\",\"reason\":\"<= 25 kata\"}")
TEXT_SYS = ("Kamu juri editor video pendek komedi berbahasa Indonesia. Kamu TIDAK bisa mendengar audio, hanya membaca transkrip ter-align. "
            "Untuk tiap item (SFX atau efek visual) yang dipasang AI editor, nilai apakah cocok dengan MAKSUD kalimat (bukan kata kunci tunggal): "
            "cocok = menguatkan momen, netral = tidak menambah dan tidak merusak, tidak_cocok = salah makna/suasana, mengganggu = menimpa/menutupi momen. Kalimat yang bercanda tidak boleh diberi "
            "suspense. Penanda ⟦...⟧ di transkrip = posisi item. Jawab HANYA JSON "
            "{\"items\":[{\"id\":str,\"verdict\":\"cocok\"|\"netral\"|\"tidak_cocok\"|\"mengganggu\",\"intent_kalimat\":str,\"reason\":\"<= 25 kata\"}]}.")

_lock = threading.Lock()


# ------------------------------------------------------------------------------------------------------- audio helpers
def cut_wav(src: str | Path, t: float, dst: str | Path, dur: float = 3.0) -> Path:
    """Cut [t - dur/2, t + dur/2] of `src` into a 16 kHz mono PCM16 wav (one ffmpeg process, CPU only)."""
    a = max(0.0, float(t) - dur / 2.0)
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{a:.3f}", "-t", f"{dur:.3f}", "-i", str(src),
                    "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(dst)], check=True)
    return Path(dst)


def mix_pair_provider(mix_wav: str | Path, dry_wav: str | Path, workdir: str | Path):
    """provider(item) -> (with, dry): cuts item['t_out'] +-1.5 s from the final mix and from the no-SFX mix (same loudness chain)."""
    wd = Path(workdir); wd.mkdir(parents=True, exist_ok=True)

    def provider(item: dict):
        key = re.sub(r"[^A-Za-z0-9_.-]", "_", str(item.get("id") or item.get("t_out")))
        return cut_wav(mix_wav, item["t_out"], wd / f"{key}_with.wav"), cut_wav(dry_wav, item["t_out"], wd / f"{key}_dry.wav")
    return provider


def dry_pair_trap(dry_wav: str | Path, t_out: float, workdir: str | Path):
    """trap_provider(): two identical dry cuts, so an honest judge cannot find an SFX."""
    wd = Path(workdir); wd.mkdir(parents=True, exist_ok=True)

    def provider():
        return cut_wav(dry_wav, t_out, wd / "trap_a.wav"), cut_wav(dry_wav, t_out, wd / "trap_b.wav")
    return provider


def _sha(*parts) -> str:
    h = hashlib.sha1()
    for p in parts:
        if isinstance(p, (str, Path)) and Path(str(p)).is_file() and str(p).lower().endswith(".wav"):
            h.update(Path(str(p)).read_bytes())
        else:
            h.update(str(p).encode("utf-8"))
        h.update(b"|")
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------------- I/O seams (patched in tests)
def _audio_call(prompt: str, first: Path, second: Path, *, tag: str, prefer: str | None, timeout: int = CALL_TIMEOUT_S):
    """One listening call.  Returns (reply_dict, meta).  Reply keys: which_has_sfx, verdict, timing, reason."""
    import model_router as R
    R._load_key()

    def build(model):
        return R.chat_body([{"role": "user", "content": [
            {"type": "text", "text": "Potongan 1:"}, R.audio_part(Path(first)),
            {"type": "text", "text": "Potongan 2:"}, R.audio_part(Path(second)),
            {"type": "text", "text": prompt}]}], max_tokens=4000, temperature=0.0, json_mode=True)

    def parse(js, model):
        d = R.parse_json_obj(R.content_of(js))
        if d.get("verdict") not in VERDICTS:
            raise ValueError("verdict")
        return d
    return R.call_with_fallback("audio_listen", build, parse, tag=tag, prefer=prefer, max_models=2, attempts_per_model=1, timeout=timeout)


def _text_call(system: str, user: str, *, tag: str, timeout: int = 120):
    """One text batch call.  Returns (reply_dict, meta)."""
    import model_router as R
    R._load_key()

    def build(model):
        return R.chat_body([{"role": "system", "content": system}, {"role": "user", "content": user}], max_tokens=3000, temperature=0.0, json_mode=True)

    def parse(js, model):
        d = R.parse_json_obj(R.content_of(js))
        if not isinstance(d.get("items"), list):
            raise ValueError("items")
        return d
    return R.call_with_fallback("text_json", build, parse, tag=tag, max_models=3, attempts_per_model=1, timeout=timeout)


# ------------------------------------------------------------------------------------------------------- cache
def _cache_path(cache_dir, key: str) -> Path:
    return Path(cache_dir) / f"{key}.json"


def _cache_get(cache_dir, key: str):
    try:
        return json.loads(_cache_path(cache_dir, key).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _cache_put(cache_dir, key: str, val: dict) -> None:
    try:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        _cache_path(cache_dir, key).write_text(json.dumps(val, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass


# ------------------------------------------------------------------------------------------------------- pure decisions
def _wt(w):
    return str(w.get("w") if w.get("w") is not None else w.get("word") if w.get("word") is not None else w.get("text") or "")


def spoken_text(words: list[dict], t: float, half: float = 1.5) -> str:
    """Aligned words inside [t - half, t + half] (source time) as one string."""
    out = [_wt(w) for w in words or [] if float(w.get("e", w.get("end", 0))) >= t - half and float(w.get("s", w.get("start", 0))) <= t + half]
    return " ".join(out).strip()


def transcript_marked(words: list[dict], item: dict, half: float = 3.0, laugh_marks=None) -> str:
    """Transcript window with a ⟦item⟧ marker at the item time and [tawa] where a laugh starts."""
    t = float(item["t"])
    pieces: list[tuple[float, str]] = []
    for w in words or []:
        s, e = float(w.get("s", w.get("start", 0))), float(w.get("e", w.get("end", 0)))
        if e >= t - half and s <= t + half:
            pieces.append((s, _wt(w)))
    pieces.append((t, f"⟦{item.get('kind')}⟧"))
    for a, b in laugh_marks or []:
        if t - half <= float(a) <= t + half:
            pieces.append((float(a), "[tawa]"))
    pieces.sort(key=lambda x: x[0])
    return " ".join(p[1] for p in pieces)


def _beat_desc(item: dict) -> str:
    j = item.get("justify") or {}
    bits = [str(j.get("beat_role") or item.get("beat_role") or "").strip(), f"intent {j.get('intent')}" if j.get("intent") else "", str(j.get("reason") or "")]
    return "; ".join(b for b in bits if b) or "tidak ada keterangan"


def audio_prompt(item: dict, words: list[dict]) -> str:
    j = item.get("justify") or {}
    return AUDIO_Q.format(text=spoken_text(words, float(item["t"])) or "(tidak ada kata ter-align)", beat=_beat_desc(item),
                          desc=str(j.get("sound_desc") or item.get("kind")))


def decide_audio(r_with_first: dict | None, r_dry_first: dict | None) -> dict:
    """Pure decision from the two listening replies (order 1 = SFX is potongan 1, order 2 = SFX is potongan 2)."""
    out = {"heard_ok": False, "verdict": "gagal", "timing": None, "reason": ""}
    if not r_with_first or not r_dry_first:
        out["reason"] = "panggilan audio gagal"
        return out
    heard = str(r_with_first.get("which_has_sfx")) == "1" and str(r_dry_first.get("which_has_sfx")) == "2"
    out["heard_ok"] = bool(heard)
    v1, v2 = r_with_first.get("verdict"), r_dry_first.get("verdict")
    if heard:
        if "mengganggu" in (v1, v2):
            out["verdict"] = "mengganggu"
        elif v1 == "cocok" and v2 == "cocok":
            out["verdict"] = "cocok"
        elif "tidak_cocok" in (v1, v2):
            out["verdict"] = "tidak_cocok"
        else:
            out["verdict"] = "netral"                   # cocok + netral / netral + netral: stays (only `mengganggu` / wrong meaning is removed)
    else:
        out["verdict"] = "diabaikan"                    # audio verdict is worthless when the judge could not even find the SFX
    out["timing"] = r_with_first.get("timing") if r_with_first.get("timing") == r_dry_first.get("timing") else (r_with_first.get("timing") or r_dry_first.get("timing"))
    out["reason"] = " | ".join(str(r.get("reason") or "")[:200] for r in (r_with_first, r_dry_first))
    return out


def decide_text(row: dict | None) -> dict:
    if not row or row.get("verdict") not in VERDICTS:
        return {"verdict": "gagal", "reason": "tidak dinilai juri teks"}
    return {"verdict": row["verdict"], "reason": str(row.get("reason") or "")[:200], "intent_kalimat": row.get("intent_kalimat")}


def compute_stats(*, n_proposed_sfx: int, n_proposed_vfx: int, results: dict, items_by_id: dict, n_rule_dropped: int = 0, cost: float = 0.0,
                  wall_s: float = 0.0, calls: int = 0, cached: int = 0, unreliable: bool = False, heard: list | None = None) -> dict:
    """DESIGN g.3 metrics.  `results` = {id: judge}.  Required/user items are not judged and not counted as dropped."""
    judged = {i: r for i, r in results.items() if r.get("mode") != "skip"}
    def kind_of(i):
        return items_by_id[i].get("_kind")
    sfx_j = [i for i in judged if kind_of(i) == "sfx"]
    vfx_j = [i for i in judged if kind_of(i) == "vfx"]
    dropped = lambda ids: [i for i in ids if judged[i].get("verdict") != "cocok"]
    sfx_d, vfx_d = dropped(sfx_j), dropped(vfx_j)
    audio_j = [i for i in sfx_j if judged[i].get("mode") == "audio"]
    text_j = [i for i in sfx_j if judged[i].get("mode") == "text"]
    n_kept = len([i for i in results if results[i].get("verdict") == "cocok" or results[i].get("mode") == "skip"])
    heard = heard or []
    return {
        "n_proposed": n_proposed_sfx + n_proposed_vfx, "n_proposed_sfx": n_proposed_sfx, "n_proposed_vfx": n_proposed_vfx,
        "n_kept": n_kept, "n_dropped_judge": len(sfx_d) + len(vfx_d), "n_dropped_rules": int(n_rule_dropped),
        "heard_ok_rate": (sum(1 for h in heard if h) / len(heard)) if heard else None,
        "unreliable": bool(unreliable), "cost_usd": round(cost, 6), "wall_s": round(wall_s, 1), "calls": calls, "cached": cached,
        "discard_rate_sfx": (len(sfx_d) / n_proposed_sfx) if n_proposed_sfx else None,
        "discard_rate_vfx": (len(vfx_d) / n_proposed_vfx) if n_proposed_vfx else None,
        "rule_drop_rate": (n_rule_dropped / (n_proposed_sfx + n_proposed_vfx + n_rule_dropped)) if (n_proposed_sfx + n_proposed_vfx + n_rule_dropped) else None,
        "discard_rate_sfx_audio": (len(dropped(audio_j)) / len(audio_j)) if audio_j else None,
        "discard_rate_sfx_text": (len(dropped(text_j)) / len(text_j)) if text_j else None,
    }


# ------------------------------------------------------------------------------------------------------- main
def _skip(item: dict) -> bool:
    return str(item.get("src") or "") == "user" or bool(item.get("wajib") or item.get("required"))


class _Cost:
    def __init__(self, cap: float):
        self.cap, self.spent, self.calls, self.cached = float(cap), 0.0, 0, 0

    def room(self) -> bool:
        with _lock:
            return self.spent < self.cap

    def add(self, meta: dict | None, cached: bool = False) -> None:
        with _lock:
            if cached:
                self.cached += 1
                return
            self.calls += 1
            self.spent += float((meta or {}).get("cost") or 0.0)


def _listen_item(item, words, provider, cost: _Cost, cache_dir, prefer) -> dict:
    """Both orders for one SFX.  Returns {"decision":…, "replies":[…], "model":…, "cost":…, "cached":…} or {"error":…}."""
    try:
        w, d = provider(item)
    except Exception as e:  # noqa: BLE001
        return {"error": f"potongan audio gagal: {type(e).__name__}"}
    prompt = audio_prompt(item, words)
    replies, models, spent, all_cached = [], [], 0.0, True
    for order, (a, b) in (("with_first", (w, d)), ("dry_first", (d, w))):
        key = _sha(PROMPT_VER, a, b, prompt, prefer or "", order)
        hit = _cache_get(cache_dir, key) if cache_dir else None
        if hit:
            cost.add(None, cached=True)
            replies.append(hit["reply"]); models.append(hit.get("model", "")); continue
        if not cost.room():
            return {"error": "budget juri habis"}
        try:
            reply, meta = _audio_call(prompt, Path(a), Path(b), tag="sfx_judge", prefer=prefer)
        except Exception as e:  # noqa: BLE001
            return {"error": f"{type(e).__name__}: {str(e)[:120]}"}
        cost.add(meta)
        all_cached = False
        spent += float(meta.get("cost") or 0.0)
        replies.append(reply); models.append(meta.get("model", ""))
        if cache_dir:
            _cache_put(cache_dir, key, {"reply": reply, "model": meta.get("model", ""), "cost": meta.get("cost", 0.0)})
    return {"decision": decide_audio(replies[0], replies[1]), "replies": replies, "model": models[0], "cost": spent, "cached": all_cached}


def judge_clip(sfx_items: list[dict], vfx_items: list[dict], *, words_clip: list[dict], beats: list[dict] | None = None, audio_provider=None,
               trap_provider=None, laugh_marks=None, rules_text: str = "", examples_text: str = "", budget_usd: float = 0.02,
               max_audio_items: int = 8, workers: int = 3, use_audio: bool = True, cache_dir=None, prefer_audio: str | None = None,
               n_proposed_sfx: int | None = None, n_proposed_vfx: int | None = None, n_rule_dropped: int = 0) -> dict:
    t0 = time.time()
    cache_dir = CACHE_DIR if cache_dir is None else cache_dir
    prefer = prefer_audio or DEFAULT_PREFER_AUDIO
    cost = _Cost(budget_usd)
    results: dict[str, dict] = {}
    items_by_id: dict[str, dict] = {}
    for kind, lst in (("sfx", sfx_items or []), ("vfx", vfx_items or [])):
        for i, it in enumerate(lst):
            it.setdefault("id", f"{kind}{i}")
            items_by_id[str(it["id"])] = {**it, "_kind": kind}
    n_sfx = len(sfx_items or []) if n_proposed_sfx is None else n_proposed_sfx
    n_vfx = len(vfx_items or []) if n_proposed_vfx is None else n_proposed_vfx

    judgeable_sfx = []
    for it in sfx_items or []:
        if _skip(it):
            results[str(it["id"])] = {"mode": "skip", "heard_ok": None, "verdict": "cocok", "timing": None, "reason": "tidak dinilai (user/wajib)",
                                      "model": "", "cost": 0.0, "cached": False, "juri_tidak_mendengar": False}
        else:
            judgeable_sfx.append(it)
    judgeable_vfx = []
    for it in vfx_items or []:
        if _skip(it):
            results[str(it["id"])] = {"mode": "skip", "heard_ok": None, "verdict": "cocok", "timing": None, "reason": "tidak dinilai (user/wajib)",
                                      "model": "", "cost": 0.0, "cached": False, "juri_tidak_mendengar": False}
        else:
            judgeable_vfx.append(it)

    # ---- trap: dry vs dry
    trap = {"ran": False, "claimed_hear": None}
    unreliable = False
    can_audio = bool(use_audio and audio_provider and judgeable_sfx)
    if can_audio:
        if trap_provider is not None:
            trap["ran"] = True
            try:
                a, b = trap_provider()
                key = _sha(PROMPT_VER, "trap", a, b, prefer or "")
                hit = _cache_get(cache_dir, key) if cache_dir else None
                if hit:
                    reply = hit["reply"]; cost.add(None, cached=True)
                else:
                    reply, meta = _audio_call(TRAP_Q, Path(a), Path(b), tag="sfx_judge_trap", prefer=prefer)
                    cost.add(meta)
                    if cache_dir:
                        _cache_put(cache_dir, key, {"reply": reply, "cost": meta.get("cost", 0.0)})
                trap["claimed_hear"] = str(reply.get("which_has_sfx")) in ("1", "2")
                unreliable = bool(trap["claimed_hear"])
            except Exception as e:  # noqa: BLE001  - cannot verify the judge -> do not trust it
                trap["error"] = f"{type(e).__name__}: {str(e)[:100]}"
                unreliable = True
        else:
            trap["note"] = "tanpa perangkap (trap_provider tidak ada)"

    # ---- audio per SFX
    heard_list: list[bool] = []
    text_queue: list[dict] = list(judgeable_vfx)
    audio_items = judgeable_sfx[:max_audio_items] if (can_audio and not unreliable) else []
    overflow = [it for it in judgeable_sfx if it not in audio_items]
    audio_out: dict[str, dict] = {}
    if audio_items:
        with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
            futs = {str(it["id"]): ex.submit(_listen_item, it, words_clip, audio_provider, cost, cache_dir, prefer) for it in audio_items}
            for iid, f in futs.items():
                audio_out[iid] = f.result()
    for it in audio_items:
        iid = str(it["id"]); r = audio_out[iid]
        if "error" in r:
            if "budget" in r["error"]:
                results[iid] = {"mode": "audio", "heard_ok": None, "verdict": "gagal", "timing": None, "reason": r["error"], "model": "", "cost": 0.0,
                                "cached": False, "juri_tidak_mendengar": False}
            else:
                text_queue.append(it)                     # audio path unavailable -> text fallback
                results[iid] = {"_pending": True, "audio_error": r["error"]}
            continue
        dec = r["decision"]
        heard_list.append(dec["heard_ok"])
        if dec["heard_ok"]:
            results[iid] = {"mode": "audio", "heard_ok": True, "verdict": dec["verdict"], "timing": dec["timing"], "reason": dec["reason"], "model": r["model"],
                            "cost": r["cost"], "cached": r["cached"], "juri_tidak_mendengar": False}
        else:
            text_queue.append(it)
            results[iid] = {"_pending": True, "heard_ok": False, "audio_reason": dec["reason"], "model": r["model"], "cost": r["cost"], "cached": r["cached"]}
    for it in overflow:
        text_queue.append(it)
        results[str(it["id"])] = {"_pending": True, "overflow": True}
    if not can_audio or unreliable:
        for it in judgeable_sfx:
            if it not in text_queue:
                text_queue.append(it)
                results[str(it["id"])] = {"_pending": True}

    # ---- text batch
    text_rows: dict[str, dict] = {}
    text_meta: dict = {}
    text_err = ""
    if text_queue:
        payload = [{"id": str(it["id"]), "jenis": "sfx" if str(it["id"]) in items_by_id and items_by_id[str(it["id"])]["_kind"] == "sfx" else "vfx",
                    "nama": it.get("kind") or it.get("preset"), "t": round(float(it["t"]), 2), "peran_beat": (it.get("justify") or {}).get("beat_role") or it.get("beat_role"),
                    "intent": (it.get("justify") or {}).get("intent") or it.get("intent"), "alasan_director": (it.get("justify") or {}).get("reason") or it.get("reason"),
                    "deskripsi": (it.get("justify") or {}).get("sound_desc"), "transkrip": transcript_marked(words_clip, it, laugh_marks=laugh_marks)} for it in text_queue]
        system = TEXT_SYS + (("\n\nATURAN EDITORIAL:\n" + rules_text) if rules_text else "") + (("\n\n" + examples_text) if examples_text else "")
        user = json.dumps({"items": payload}, ensure_ascii=False)
        key = _sha(PROMPT_VER, "text", system, user)
        hit = _cache_get(cache_dir, key) if cache_dir else None
        try:
            if hit:
                reply, text_meta = hit["reply"], {"model": hit.get("model", ""), "cost": 0.0, "cached": True}
                cost.add(None, cached=True)
            elif not cost.room():
                raise RuntimeError("budget juri habis")
            else:
                reply, text_meta = _text_call(system, user, tag="fx_judge_text")
                cost.add(text_meta)
                if cache_dir:
                    _cache_put(cache_dir, key, {"reply": reply, "model": text_meta.get("model", ""), "cost": text_meta.get("cost", 0.0)})
            text_rows = {str(r.get("id")): r for r in reply.get("items", []) if isinstance(r, dict)}
        except Exception as e:  # noqa: BLE001
            text_err = f"{type(e).__name__}: {str(e)[:120]}"
    n_text = max(1, len(text_queue))
    for it in text_queue:
        iid = str(it["id"]); prev = results.get(iid, {})
        dec = decide_text(text_rows.get(iid)) if not text_err else {"verdict": "gagal", "reason": f"juri teks gagal: {text_err}"}
        was_sfx = items_by_id[iid]["_kind"] == "sfx"
        results[iid] = {"mode": "text", "heard_ok": prev.get("heard_ok"), "verdict": dec["verdict"], "timing": None,
                        "reason": dec["reason"] + (f" | juri audio: {prev['audio_reason']}" if prev.get("audio_reason") else ""),
                        "model": text_meta.get("model", "") or prev.get("model", ""), "cost": round(float(text_meta.get("cost") or 0.0) / n_text + float(prev.get("cost") or 0.0), 6),
                        "cached": bool(text_meta.get("cached")), "juri_tidak_mendengar": bool(was_sfx and (can_audio or prev.get("heard_ok") is False)),
                        "audio_error": prev.get("audio_error")}
        if unreliable and was_sfx:
            results[iid]["juri_tidak_mendengar"] = True
        if not can_audio and was_sfx:
            results[iid]["juri_tidak_mendengar"] = True   # text only: the judge never heard anything

    order = [i for i in items_by_id if i in results]                 # input order: SFX first, then VFX
    keep_ids = [i for i in order if results[i].get("verdict") in KEEP_VERDICTS]
    drop_ids = [i for i in order if i not in keep_ids]
    stats = compute_stats(n_proposed_sfx=n_sfx, n_proposed_vfx=n_vfx, results=results, items_by_id=items_by_id, n_rule_dropped=n_rule_dropped,
                          cost=cost.spent, wall_s=time.time() - t0, calls=cost.calls, cached=cost.cached, unreliable=unreliable, heard=heard_list)
    return {"results": results, "keep_ids": keep_ids, "drop_ids": drop_ids, "unreliable": unreliable, "trap": trap, "stats": stats}


def apply_results(items: list[dict], res: dict) -> tuple[list[dict], list[dict]]:
    """Stamp item['judge'] + item['status'] from judge_clip() output.  Returns (keep, dropped); the order of `items` is kept."""
    keep, dropped = [], []
    for it in items:
        j = res["results"].get(str(it.get("id")))
        out = dict(it)
        if j is None:
            out["status"] = "drop"; out["reject"] = "juri_tidak_menilai"
            dropped.append(out); continue
        out["judge"] = j
        if j.get("verdict") in KEEP_VERDICTS:
            out["status"] = "keep"; keep.append(out)
        else:
            out["status"] = "drop"; out["reject"] = f"juri_{j.get('verdict')}"; out["reject_detail"] = j.get("reason", "")
            dropped.append(out)
    return keep, dropped


def honest_capability(res: dict) -> dict:
    """Plain summary of what the judge could actually do (for reports)."""
    st = res.get("stats", {})
    modes = {i: (r.get("mode"), r.get("heard_ok")) for i, r in res.get("results", {}).items()}
    return {"heard_ok_rate": st.get("heard_ok_rate"), "unreliable": res.get("unreliable"), "trap": res.get("trap"), "modes": modes, "cost_usd": st.get("cost_usd")}
