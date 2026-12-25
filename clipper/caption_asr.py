"""Per-range caption ASR with two passes, forced alignment and honest word-level uncertainty.  WP1 / Kualitas.

Why: the full-source transcript gave wrong words ("Nabrak" instead of "Naik sepeda"), clip-range ASR hallucinated English, gap filling pasted words
from the full transcript and interpolated timings.  Here every word carries the origin of its TEXT and of its TIME, and nothing is guessed.

Public API (times are SOURCE seconds unless a function says clip/output seconds)
    transcribe_range(source, s0, s1, *, glossary=None, cache_dir=None, device=None, context_s=3.0, use_cache=True, align=True, log=print) -> AsrResult
    align_words(wav, words, *, lang="id", device=None, wav_offset=0.0, log=print) -> words      forced alignment of EXISTING text (CTC, cahya wav2vec2)
    align_user_text(source, s0, s1, text, *, device=None, pad_s=0.5, log=print) -> words         editor cards written by the user (ts_src "user_aligned")
    mark_ragu(a, b, aligned=None, glossary=None, *, p_min=0.5) -> (a_marked, b_only)             uncertainty flags (text), pure function
    to_clip(words, clip_start, segments=None, fps=25) -> words                                    source seconds -> clip/output seconds
    caption_asr_report(result) -> dict                                                            numbers for the QA report / review sheet
    gate_timing_source(words) / gate_accuracy(words, ...)                                         captions.timing_source / captions.accuracy checks
    find_unheard_spans(samples, words, ...)                                                       loud audio with no caption (reported, never filled)

Word record
    {"t": text as shown, "s": start, "e": end, "src": "A" (text origin: pass A), "ragu": bool, "reasons": [codes], "p": pass-A probability,
     "b": pass-B text or None, "alt": [alternatives], "ts_src": "aligned_w2v" | "whisper_dtw" | "user_aligned",
     "timing_source": "aligned" | "whisper", "align_score": float|None, "ragu_timing": bool, "dtw_s": raw whisper start, "dtw_e": raw whisper end}
`timing_source` is the coarse label the gates use (whisper | aligned).  ts_src values that must NEVER reach a final clip (FORBIDDEN_TS):
interpolated, transcript_fill, inserted, split, redistributed, unknown.  There is no gap filling: loud audio without words is reported in
`unheard_spans`.  ragu reasons: beda_pass, prob_rendah, nama_belum_verifikasi, cuma_satu_pass, crosstalk.

Measured choices (m2, 2026-10-07): pass B = temperature 0, no prompt (sampling at 0.4 garbled clear speech and varied with the RNG seed);
faster-whisper `hotwords` OFF (cut the output 6 s short and spelled "Aska" as "Askat"); the aligner runs with cuDNN disabled (torch and ctranslate2 cuDNN
clash in one process and killed it on long inputs); CTC word starts lag the acoustic onset by ~0.1-0.15 s, so after a pause the start is moved back to the
measured energy onset (still ts_src aligned_w2v, original kept in snapped_from).

GPU: with device cuda the models are used inside gpu_lock.hold("cli") unless this process already holds the GPU turn (CLI run via
gpu_lock.acquire_cli, or a child of a queued dashboard job).  CPU runs take no lock.
"""
from __future__ import annotations

import contextlib
import difflib
import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
import time
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE_DIR = HERE / "ai_out" / "cache" / "caption_asr"
VERSION = "wp1-2"      # wp1-2: pass-A gap fill from pass B
WHISPER_MODEL = "large-v3"
ALIGN_MODEL = "cahya/wav2vec2-large-xlsr-indonesian"
ALIGN_LANG = "id"
SR = 16000

FORBIDDEN_TS = ("interpolated", "transcript_fill", "inserted", "split", "redistributed", "unknown")
OK_TS = ("aligned_w2v", "whisper_dtw", "user_aligned")
P_MIN = 0.50
PASS_B_SEED = 1234
# Pass B = same model, NO prompt, greedy-beam temperature 0.  The design's temperature 0.4 (sampling) was measured on m2: it dropped punctuation, read
# "Naik sepeda" as "Next peda" and changed with the RNG seed, so it flagged clear speech.  Disagreement now comes from the prompt only.
PASS_B_TEMPERATURE = 0.0
# faster-whisper `hotwords` made large-v3 stop ~6 s early on the m2 range (60 of 99 words) and turned "Aska" into "Askat": measured, so OFF.  The prompt alone is fine.
USE_HOTWORDS = False
NAME_P_MAX = 0.90        # an unverified name is only flagged when pass-A confidence is below this

EN_STOP = {"the", "and", "you", "to", "i", "this", "have", "will", "be", "of", "a", "that", "is", "it", "for", "in", "on", "was", "are", "with", "as", "your",
           "we", "not", "but", "they", "my", "me", "so", "do", "if", "what", "just", "can", "all", "one"}
ID_STOP = {"yang", "dan", "di", "ke", "dari", "ini", "itu", "nggak", "gak", "ada", "aja", "gue", "lu", "lo", "gua", "saya", "kamu", "aku", "udah", "sudah",
           "tidak", "bisa", "mau", "kalau", "kalo", "tapi", "jadi", "sama", "banget", "dengan", "untuk", "juga", "kan", "ya", "nih", "dia", "apa", "nya"}

# text variants that are NOT a disagreement between the passes
from spoken_variants import VARIANT_GROUPS, _VAR  # noqa: E402  (one table for every module that compares spoken variants)


def vnorm(t: str) -> str:
    n = re.sub(r"[^0-9a-z]", "", str(t).lower())
    return _VAR.get(n, n)


# --------------------------------------------------------------------------- audio helpers
def _ffmpeg_wav(source: Path, start: float, dur: float, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{max(0.0, start):.3f}", "-t", f"{dur:.3f}", "-i", str(source),
                    "-vn", "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", str(out)], check=True, timeout=600)
    return out


def _read_wav(path: Path):
    import numpy as np
    with wave.open(str(path), "rb") as wf:
        if wf.getframerate() != SR or wf.getnchannels() != 1:
            raise ValueError("wav must be 16 kHz mono")
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def _rms_db(x, frame: int):
    import numpy as np
    n = len(x) // frame
    if n <= 0:
        return np.zeros(0)
    r = np.sqrt((x[: n * frame].reshape(n, frame) ** 2).mean(axis=1) + 1e-12)
    return 20 * np.log10(r + 1e-9)


# --------------------------------------------------------------------------- GPU
def _pick_device(device: str | None) -> str:
    if device:
        return device
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:  # noqa: BLE001
        return "cpu"


@contextlib.contextmanager
def _gpu_guard(device: str, label: str = "caption_asr"):
    """cuda work goes through the shared GPU queue unless this process already holds the turn."""
    if device != "cuda" or os.environ.get("CLIPPER_NO_GPU_LOCK") == "1" or os.environ.get("CLIPPER_GPU_JOB"):
        yield None
        return
    try:
        import gpu_lock
    except Exception:  # noqa: BLE001
        yield None
        return
    if getattr(gpu_lock, "_cli_state", {}).get("job"):
        yield None
        return
    with gpu_lock.hold("cli", {"label": label}) as ctx:
        yield ctx


# --------------------------------------------------------------------------- models (module cache)
_MODELS: dict = {}


def unload_models() -> None:
    _MODELS.clear()
    try:
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def _whisper(device: str):
    key = ("whisper", device)
    if key not in _MODELS:
        from faster_whisper import WhisperModel
        _MODELS[key] = WhisperModel(WHISPER_MODEL, device=device, compute_type="float16" if device == "cuda" else "int8")
    return _MODELS[key]


def _align_snapshot_dir() -> Path | None:
    """Local HF-cache snapshot dir of the alignment model (no network): the one that holds config.json."""
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
        root = Path(HF_HUB_CACHE) / ("models--" + ALIGN_MODEL.replace("/", "--")) / "snapshots"
        for d in sorted(root.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True):
            if (d / "config.json").exists() and ((d / "pytorch_model.bin").exists() or (d / "model.safetensors").exists()):
                return d
    except Exception:  # noqa: BLE001
        pass
    return None


def ensure_safetensors() -> str | None:
    """transformers refuses torch.load of pytorch_model.bin on torch < 2.6 (CVE-2025-32434).  Convert the cached checkpoint ONCE to
    model.safetensors next to it in the HF cache (torch.load with weights_only=True is safe on 2.5).  Returns the snapshot dir or None.
    Downloads the model (1.26 GB, Apache-2.0) first when it is not cached at all."""
    try:
        snap = _align_snapshot_dir()
        if snap is None:
            from huggingface_hub import snapshot_download
            snapshot_download(ALIGN_MODEL, allow_patterns=["*.json", "pytorch_model.bin", "README.md"])
            snap = _align_snapshot_dir()
        if snap is None:
            return None
        st, binf = snap / "model.safetensors", snap / "pytorch_model.bin"
        if st.exists() or not binf.exists():
            return str(snap)
        import torch
        from safetensors.torch import save_file
        sd = torch.load(str(binf), map_location="cpu", weights_only=True)
        sd = {k: v.contiguous() for k, v in sd.items()}
        tmp = snap / "model.safetensors.tmp"
        save_file(sd, str(tmp), metadata={"format": "pt"})
        os.replace(tmp, st)
        return str(snap)
    except Exception:  # noqa: BLE001
        return None


def _aligner(device: str):
    key = ("align", device)
    if key not in _MODELS:
        if _align_snapshot_dir() is None and os.environ.get("CLIPPER_ALIGN") != "1":        # 1.26 GB: never downloaded without asking
            raise RuntimeError("model perapat kata tidak dipasang (setup_models.py --align), waktu kata dari Whisper dipakai")
        import whisperx
        snap = ensure_safetensors()
        model, meta = whisperx.load_align_model(ALIGN_LANG, device, model_name=snap or ALIGN_MODEL)
        _MODELS[key] = (model, meta)
    return _MODELS[key]


# --------------------------------------------------------------------------- pass A / B
def _run_pass(model, wav: Path, base_s: float, *, prompt: str | None, hotwords: str | None, temperature: float) -> list[dict]:
    """One faster-whisper pass -> words in SOURCE seconds (base_s = source time of wav sample 0)."""
    kw = dict(language=(None if os.environ.get("CLIPPER_LANG") == "auto" else os.environ.get("CLIPPER_LANG") or "id"), beam_size=5, word_timestamps=True, condition_on_previous_text=False, vad_filter=True,
              vad_parameters={"min_silence_duration_ms": 300}, temperature=temperature)
    if prompt:
        kw["initial_prompt"] = prompt
    if hotwords:
        kw["hotwords"] = hotwords
    if temperature > 0:                        # pass B samples: fix the RNG so a re-run gives the same words (and the cache stays honest)
        try:
            import ctranslate2
            ctranslate2.set_random_seed(PASS_B_SEED)
        except Exception:  # noqa: BLE001
            pass
    try:
        segs, _info = model.transcribe(str(wav), **kw)
        segs = list(segs)
    except TypeError:                          # older faster-whisper without `hotwords`
        kw.pop("hotwords", None)
        segs, _info = model.transcribe(str(wav), **kw)
        segs = list(segs)
    out: list[dict] = []
    for si, sg in enumerate(segs):
        for w in sg.words or []:
            t = w.word.strip()
            if not t:
                continue
            out.append({"t": t, "s": round(base_s + w.start, 3), "e": round(base_s + w.end, 3), "p": round(float(w.probability), 3),
                        "seg": si, "nsp": round(float(sg.no_speech_prob), 3), "seg_lp": round(float(sg.avg_logprob), 3)})
    return out


def filter_language_and_hallucinations(words: list[dict], rules: dict | None = None) -> tuple[list[dict], list[dict]]:
    """Drop English-hallucinated segments (stopword ratio) and stock phrases / no-speech words.  -> (kept, dropped)."""
    dropped: list[dict] = []
    by_seg: dict[int, list[int]] = {}
    for i, w in enumerate(words):
        by_seg.setdefault(w.get("seg", 0), []).append(i)
    bad = set()
    for seg, idx in by_seg.items():
        toks = [re.sub(r"[^a-z]", "", words[i]["t"].lower()) for i in idx]
        toks = [t for t in toks if t]
        if len(toks) < 3:
            continue
        en = sum(t in EN_STOP for t in toks) / len(toks)
        idn = sum(t in ID_STOP for t in toks) / len(toks)
        if en >= 0.5 and idn <= 0.10:
            bad.update(idx)
    for i in sorted(bad):
        w = words[i]
        dropped.append({"t": w["t"], "s": w["s"], "e": w["e"], "reason": "lang_en"})
    rest = [w for i, w in enumerate(words) if i not in bad]
    try:       # shared hallucination rules (stock phrases, high no_speech_prob, ...); the tail rule is disabled by a huge clip_len
        import whisper_guard
        if rules is None:       # no_speech_prob is unreliable with VAD + sampling (a clean pass B read 0.62 everywhere): keep stock-phrase rules only
            rules = whisper_guard.load_rules()
            rules["no_speech_prob_max"] = 1.01
        base = min((w["s"] for w in rest), default=0.0)
        view = [{"text": w["t"], "start": w["s"] - base, "end": w["e"] - base, "nsp": w.get("nsp"), "_i": k} for k, w in enumerate(rest)]
        kept_v, dropped_v = whisper_guard.filter_words(view, spans=None, rules=rules, clip_len=max((v["end"] for v in view), default=0) + 100.0)
        if dropped_v:
            keep = {v["_i"] for v in kept_v}
            for k, w in enumerate(rest):
                if k not in keep:
                    dropped.append({"t": w["t"], "s": w["s"], "e": w["e"], "reason": "whisper_guard"})
            rest = [w for k, w in enumerate(rest) if k in keep]
    except Exception:  # noqa: BLE001 - the extra rules are best-effort
        pass
    return rest, dropped


# --------------------------------------------------------------------------- pass comparison -> ragu
def _ratio(x: str, y: str) -> float:
    return difflib.SequenceMatcher(None, vnorm(x), vnorm(y)).ratio()


def mark_ragu(a: list[dict], b: list[dict], aligned: list[dict] | None = None, glossary: dict | None = None, *,
              p_min: float = P_MIN) -> tuple[list[dict], list[dict]]:
    """Mark uncertain words of pass A using pass B and the glossary.  -> (a_marked [copies], b_only [pass-B words with no A counterpart]).
    reasons: beda_pass, prob_rendah (p < p_min), nama_belum_verifikasi, crosstalk (>= 3 consecutive disagreements).  cuma_satu_pass words
    (only in pass B, p < 0.7) are returned in b_only and are NOT shown, only reported."""
    G = None
    if glossary is not None:
        import glossary as G                     # noqa: N811
    out = [dict(w) for w in a]
    sm = difflib.SequenceMatcher(None, [vnorm(w["t"]) for w in a], [vnorm(w["t"]) for w in b], autojunk=False)
    used_b: set[int] = set()
    match: dict[int, int | None] = {}
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            for k in range(i2 - i1):
                match[i1 + k] = j1 + k
                used_b.add(j1 + k)
        else:
            for i in range(i1, i2):
                cands = list(range(j1, j2))
                best, bs = None, -9.0
                for j in cands:
                    sc = _ratio(a[i]["t"], b[j]["t"]) - abs(a[i]["s"] - b[j]["s"])
                    if sc > bs:
                        best, bs = j, sc
                if best is not None and _ratio(a[i]["t"], b[best]["t"]) >= 0.8 and abs(a[i]["s"] - b[best]["s"]) <= 0.25 and best not in used_b:
                    match[i] = best
                    used_b.add(best)
                else:
                    match[i] = None
    prev_end = True
    for i, w in enumerate(out):
        reasons: list[str] = []
        j = match.get(i)
        w["b"] = b[j]["t"] if j is not None else None
        w["d_ab"] = round(abs(w["s"] - b[j]["s"]), 3) if j is not None else None
        if j is None:
            reasons.append("beda_pass")
            # nearest B word at about the same time = the alternative reading
            near = [x for k, x in enumerate(b) if k not in used_b and abs(x["s"] - w["s"]) <= 0.6]
            if near:
                alt = min(near, key=lambda x: abs(x["s"] - w["s"]))
                w["alt"] = [alt["t"]]
        if w.get("p") is not None and float(w["p"]) < p_min:
            reasons.append("prob_rendah")
        core = re.sub(r"[^\w'\-]", "", w["t"])
        nm = (bool(core) and core[:1].isupper() and not core.isupper() and not prev_end and vnorm(core) not in _bad_names()
              and not is_common_word(core) and not _seen_lower(a, core))
        if G is not None and core:
            if G.is_verified_name(glossary, core):
                nm = False
            elif G.is_unverified_name(glossary, core):
                nm = True
        if nm and float(w.get("p", 0.0) or 0.0) < NAME_P_MAX:        # spec: unverified name AND low confidence -> flag, never guess
            reasons.append("nama_belum_verifikasi")
        w["reasons"] = reasons
        prev_end = bool(re.search(r"[.?!]$", w["t"]))
    # crosstalk: >= 3 consecutive words where the passes disagree
    run: list[int] = []
    for i, w in enumerate(out + [{"reasons": []}]):
        if "beda_pass" in w["reasons"]:
            run.append(i)
        else:
            if len(run) >= 3:
                for k in run:
                    out[k]["reasons"].append("crosstalk")
            run = []
    for w in out:
        w["ragu"] = bool(w["reasons"])
        w.setdefault("alt", [])
    # words only pass B heard (not shown): "maybe a missed word"
    b_only = []
    for k, x in enumerate(b):
        if k in used_b:
            continue
        if any(w["s"] - 0.05 <= x["s"] <= w["e"] + 0.05 for w in a):
            continue
        if float(x.get("p", 1.0)) < 0.7:
            b_only.append({"t": x["t"], "s": x["s"], "e": x["e"], "p": x.get("p"), "reason": "cuma_satu_pass"})
    return out, b_only


# Common Indonesian function / slang / everyday words (lower case, vnorm form).  A capitalised one in mid-sentence ("Gak", "Nitip", "Jadi") is a sentence start that the
# punctuation of the ASR hid, never a name (P5 v3: "Gak" was flagged nama_belum_verifikasi 3x on m2 and made the title NEEDS_REVIEW).
FUNC_WORDS = frozenset("""
lu gue gua gw lo loe elu aku kamu kau dia kita kami mereka ini itu situ sini sana
yang dan di ke dari pada untuk buat sama dengan atau tapi tetapi karena soalnya makanya jadi terus trus lalu abis habis kalau kalo jika bila meski walau padahal
nggak gak ga enggak ngga tidak bukan belum udah sudah lagi masih baru pernah mau bisa boleh harus musti perlu
ada apa siapa kenapa gimana bagaimana kapan dimana mana berapa
kan ya yah nih tuh sih dong deh kok lah kah mah banget aja saja cuma cuman doang pun juga lho loh nah eh oh ah hmm wah yuk ayo
iya yaudah oke ok enak
ke dalam luar atas bawah sebelum sesudah sampai hingga
""".split())
COMMON_WORDS_ID = frozenset("""
nitip titip kasih tau tahu bilang kata ngomong omong lihat liat denger dengar mikir pikir kerja kerjaan rumah mobil motor sepeda orang anak teman temen
gila bener benar salah susah mudah gede besar kecil banyak sedikit bagus jelek baik buruk lucu serem takut berani sayang cinta suka benci
hari malam pagi siang sore tadi nanti besok kemarin sekarang dulu nanti tahun bulan minggu jam menit detik
satu dua tiga empat lima enam tujuh delapan sembilan sepuluh pertama kedua ketiga
beli jual bayar uang duit harga murah mahal
pergi datang pulang masuk keluar naik turun jalan lari duduk berdiri tidur makan minum
ingat lupa tahu paham ngerti ngerti kenal
pertanyaan jawaban cerita kisah kejadian momen kali kalian semua setiap tiap lain lainnya
""".split())


def is_common_word(tok: str) -> bool:
    """True for a plain Indonesian word that is not a name (function / slang word or an everyday word)."""
    n = vnorm(tok)
    return bool(n) and (n in FUNC_WORDS or n in COMMON_WORDS_ID or _VAR.get(n, n) in FUNC_WORDS)


def _seen_lower(words: list[dict], core: str) -> bool:
    """The same word is written in lower case somewhere else in the range: a capital here is sentence-initial, not a name."""
    n = vnorm(core)
    return any(vnorm(x["t"]) == n and re.sub(r"[^\w'\-]", "", x["t"])[:1].islower() for x in words)


def _bad_names() -> set:
    try:
        import glossary as G
        return {vnorm(x) for x in G.BAD_NAMES} | set(G.BAD_NAMES)
    except Exception:  # noqa: BLE001
        return set()


# --------------------------------------------------------------------------- number spelling for alignment text
_ONES = ["nol", "satu", "dua", "tiga", "empat", "lima", "enam", "tujuh", "delapan", "sembilan", "sepuluh", "sebelas"]


def num_to_id(n: int) -> str:
    if n < 12:
        return _ONES[n]
    if n < 20:
        return _ONES[n - 10] + " belas"
    if n < 100:
        return _ONES[n // 10] + " puluh" + (" " + _ONES[n % 10] if n % 10 else "")
    if n < 200:
        return "seratus" + (" " + num_to_id(n - 100) if n > 100 else "")
    if n < 1000:
        return _ONES[n // 100] + " ratus" + (" " + num_to_id(n % 100) if n % 100 else "")
    if n < 2000:
        return "seribu" + (" " + num_to_id(n - 1000) if n > 1000 else "")
    if n < 1_000_000:
        return num_to_id(n // 1000) + " ribu" + (" " + num_to_id(n % 1000) if n % 1000 else "")
    if n < 1_000_000_000:
        return num_to_id(n // 1_000_000) + " juta" + (" " + num_to_id(n % 1_000_000) if n % 1_000_000 else "")
    if n < 1_000_000_000_000:
        return num_to_id(n // 1_000_000_000) + " miliar" + (" " + num_to_id(n % 1_000_000_000) if n % 1_000_000_000 else "")
    return " ".join(_ONES[int(c)] for c in str(n))


def align_text(token: str) -> str:
    """Display token -> text for the CTC aligner only: lower case, digits spelled out, '-' removed, only a-z (+ inner spaces)."""
    t = str(token).lower().replace("-", "")
    t = re.sub(r"\d+", lambda m: " " + num_to_id(int(m.group())) + " ", t)
    t = re.sub(r"[^a-z ]", "", t)
    return re.sub(r"\s+", " ", t).strip()


# --------------------------------------------------------------------------- forced alignment
def _forced_align_group(model, meta, samples, device: str, words: list[dict], t1: float, t2: float):
    """Align the words of one group inside samples[t1:t2].  -> list of (start, end, score) per word or None per word."""
    import torch
    import torchaudio.functional as AF
    dic = meta["dictionary"]
    blank = dic.get("[pad]", dic.get("<pad>", 0))
    f1, f2 = int(max(0.0, t1) * SR), int(min(len(samples) / SR, t2) * SR)
    seg = samples[f1:f2]
    if len(seg) < 400:
        return [None] * len(words)
    texts = [align_text(w["t"]) for w in words]
    ids: list[int] = []
    word_tok: list[tuple[int, int] | None] = []
    sep = dic.get("|")
    for k, tx in enumerate(texts):
        chars = [("|" if c == " " else c) for c in tx]
        chars = [c for c in chars if c in dic]
        if not chars:
            word_tok.append(None)
            continue
        if ids and sep is not None:
            ids.append(sep)
        a0 = len(ids)
        ids.extend(dic[c] for c in chars)
        word_tok.append((a0, len(ids) - 1))
    if not ids:
        return [None] * len(words)
    wav = torch.from_numpy(seg.copy()).unsqueeze(0)
    # cuDNN of torch and of ctranslate2 clash in one process ("Could not load symbol cudnnGetLibConfig" killed the process on long inputs): plain kernels
    cudnn_was = torch.backends.cudnn.enabled
    torch.backends.cudnn.enabled = False
    try:
        em = _emission(model, wav, device)
    finally:
        torch.backends.cudnn.enabled = cudnn_was
    T = em.size(0)
    if T < len(ids):
        return [None] * len(words)
    targets = torch.tensor(ids, dtype=torch.int32).unsqueeze(0)
    return _spans_to_words(AF, em, targets, blank, ids, word_tok, len(seg), t1_base(f1))


def _emission(model, wav, device):
    import torch
    with torch.inference_mode():
        x = (wav - wav.mean()) / (wav.std() + 1e-7)             # wav2vec2 feature extractor normalisation
        em = model(x.to(device)).logits
        return torch.log_softmax(em, dim=-1)[0].cpu()


def _spans_to_words(AF, em, targets, blank, ids, word_tok, n_samples, base_s):
    T = em.size(0)
    try:
        al, sc = AF.forced_align(em.unsqueeze(0), targets, blank=blank)
    except Exception:  # noqa: BLE001
        return [None] * len(word_tok)
    spans = AF.merge_tokens(al[0], sc[0].exp(), blank=blank)
    if len(spans) != len(ids):
        return [None] * len(word_tok)
    ratio = (n_samples / SR) / T
    out = []
    for wt in word_tok:
        if wt is None:
            out.append(None)
            continue
        sp = spans[wt[0]:wt[1] + 1]
        score = sum(float(s_.score) for s_ in sp) / len(sp)
        out.append((base_s + sp[0].start * ratio, base_s + sp[-1].end * ratio, score))
    return out


def t1_base(f1: int) -> float:
    return f1 / SR


def snap_onsets(samples, words: list[dict], *, wav_offset: float = 0.0, back_s: float = 0.05, fwd_s: float = 0.30, rise_db: float = 6.0) -> list[dict]:
    """Fallback timing: move each word start to the first energy onset (10 ms RMS rising >= 6 dB above the local floor) inside
    [s - 0.05, s + 0.30].  Every number is measured from the audio, never interpolated.  Words keep ts_src 'whisper_dtw'."""
    import numpy as np
    frame = int(SR * 0.01)
    db = _rms_db(samples, frame)
    out = []
    last_s = -1e9
    for w in words:
        w = dict(w)
        s0 = w["s"] - wav_offset
        i0 = int(max(0, (s0 - 0.25) / 0.01))
        i1 = int(max(i0 + 1, (s0 + 0.05) / 0.01))
        floor = float(np.min(db[i0:i1])) if len(db) and i0 < len(db) else None
        new_s = w["s"]
        if floor is not None:
            a, b = int(max(0, (s0 - back_s) / 0.01)), int(min(len(db), (s0 + fwd_s) / 0.01))
            for k in range(a, b):
                if db[k] >= floor + rise_db:
                    new_s = round(wav_offset + k * 0.01, 3)
                    break
        new_s = max(new_s, last_s)
        if new_s != w["s"]:
            w["snapped_from"] = w["s"]
            w["s"] = new_s
        if w["e"] < w["s"] + 0.02:
            w["e"] = round(w["s"] + 0.02, 3)
        last_s = w["s"]
        out.append(w)
    return out


def _onset_before(samples, t: float, not_before: float, window_s: float = 0.25, rise_db: float = 8.0) -> float | None:
    """Energy onset (10 ms RMS rising >= rise_db above the quiet floor just before) in [t - window_s, t]; None when there is no clear one."""
    import numpy as np
    db = _rms_db(samples, int(SR * 0.01))
    lo = max(not_before, t - window_s)
    k0, k1 = int(lo / 0.01), int(t / 0.01)
    if k1 <= k0 + 2 or k1 >= len(db):
        return None
    floor = float(np.min(db[max(0, k0 - 10):k0 + 3])) if k0 > 0 else float(np.min(db[k0:k0 + 3]))
    for k in range(k0, k1 + 1):
        if db[k] >= floor + rise_db and (k == 0 or db[k - 1] < floor + rise_db):
            return k * 0.01
    return None


def _chunks(words: list[dict], max_len: float = 24.0, max_gap: float = 1.2) -> list[list[int]]:
    groups, cur = [], []
    for i, w in enumerate(words):
        if cur and (w["s"] - words[cur[-1]]["e"] > max_gap or w["e"] - words[cur[0]]["s"] > max_len):
            groups.append(cur)
            cur = []
        cur.append(i)
    if cur:
        groups.append(cur)
    return groups


def align_words(wav: Path | str, words: list[dict], *, lang: str = ALIGN_LANG, device: str | None = None, wav_offset: float = 0.0,
                log=print, model_pair=None) -> list[dict]:
    """Forced alignment (CTC wav2vec2, whisperx model for Indonesian) of the text in `words` against the audio in `wav`.
    words: {"t","s","e",...} with times in the SAME clock as wav_offset + audio time (source seconds when wav_offset = source time of sample 0).
    Returns copies with s/e replaced by aligned times, ts_src "aligned_w2v", timing_source "aligned", align_score, ragu_timing; words that cannot
    be aligned (no letters, alignment failure, absurd drift) keep their Whisper DTW time with ts_src "whisper_dtw" snapped to an energy onset.
    Never interpolates."""
    samples = _read_wav(Path(wav))
    dev = _pick_device(device)
    out = [dict(w) for w in words]
    for w in out:
        w.setdefault("dtw_s", w["s"])
        w.setdefault("dtw_e", w["e"])
    res: list[tuple | None] = [None] * len(out)
    err = None
    try:
        model, meta = model_pair or _aligner(dev)
        for grp in _chunks(out):
            gw = [out[i] for i in grp]
            t1 = max(0.0, gw[0]["s"] - wav_offset - 0.3)
            t2 = min(len(samples) / SR, gw[-1]["e"] - wav_offset + 0.3)
            r = _forced_align_group(model, meta, samples, dev, [{"t": w["t"]} for w in gw], t1, t2)
            for k, i in enumerate(grp):
                res[i] = r[k]
    except Exception as exc:  # noqa: BLE001 - model missing / OOM: everything falls back to DTW + snap
        err = f"{type(exc).__name__}: {str(exc)[:160]}"
        log(f"[caption_asr] alignment unavailable ({err}); using whisper_dtw + energy snap")
        res = [None] * len(out)
    todo: list[int] = []
    prev_s = -1e9
    for i, w in enumerate(out):
        r = res[i]
        if r is not None:
            s_al, e_al, score = r[0] + wav_offset, r[1] + wav_offset, r[2]
            # no acoustic support (score < 0.15) and a different place than Whisper: trust DTW + energy snap instead
            if (abs(s_al - w["dtw_s"]) > 0.25 and score < 0.15) or (abs(s_al - w["dtw_s"]) > 1.0 and score < 0.2):
                r = None
                w["align_rejected"] = round(score, 3)
        if r is None:
            todo.append(i)
            continue
        s_al = max(s_al, prev_s)
        e_al = max(e_al, s_al + 0.02)
        w.update(s=round(s_al, 3), e=round(e_al, 3), ts_src="aligned_w2v", timing_source="aligned", align_score=round(score, 3))
        w["ragu_timing"] = bool(score < 0.35 or abs(s_al - w["dtw_s"]) > 0.25 or (e_al - s_al) <= 0.02)
        prev_s = s_al
    # CTC peaks lag the acoustic onset; after a pause the onset is directly measurable, so move the start back to it (never before the previous end)
    prev_e = -1e9
    for i, w in enumerate(out):
        if w.get("ts_src") == "aligned_w2v" and w["s"] - prev_e >= 0.15:
            on = _onset_before(samples, w["s"] - wav_offset, max(0.0, prev_e - wav_offset if prev_e > -1e8 else 0.0))
            if on is not None and on < w["s"] - 0.01:
                w["snapped_from"] = w["s"]
                w["s"] = round(on + wav_offset, 3)
        prev_e = w["e"]
    if todo:
        snapped = snap_onsets(samples, [out[i] for i in todo], wav_offset=wav_offset)
        for i, sw in zip(todo, snapped):
            out[i].update(s=sw["s"], e=sw["e"], ts_src="whisper_dtw", timing_source="whisper", align_score=None,
                          ragu_timing=bool((sw["e"] - sw["s"]) <= 0.02 or "align_rejected" in out[i] or err))
            if "snapped_from" in sw:
                out[i]["snapped_from"] = sw["snapped_from"]
    # keep the sequence monotone without ever inventing a time: an end may not run into the next word's start
    for i in range(len(out) - 1):
        if out[i]["e"] > out[i + 1]["s"]:
            out[i]["e"] = round(max(out[i]["s"] + 0.02, out[i + 1]["s"]), 3)
    return out


def align_user_text(source: Path | str, s0: float, s1: float, text: str, *, device: str | None = None, pad_s: float = 0.5, log=print) -> list[dict]:
    """Editor: align text typed by the user to the audio of [s0, s1] (source seconds, +- pad_s).  Words get ts_src 'user_aligned';
    a word that cannot be aligned gets s = e = None and ts_src 'user_unaligned' (WARN in the gate, never silently spread)."""
    toks = [t for t in re.split(r"\s+", str(text).strip()) if t]
    if not toks:
        return []
    a = max(0.0, s0 - pad_s)
    dur = (s1 + pad_s) - a
    dev = _pick_device(device)
    with tempfile.TemporaryDirectory(prefix="capuser_") as td:
        wav = _ffmpeg_wav(Path(source), a, dur, Path(td) / "u.wav")
        seed = []
        step = max(0.05, (s1 - s0) / max(1, len(toks)))
        for k, t in enumerate(toks):             # seeds only choose the alignment window; the returned times come from the aligner
            seed.append({"t": t, "s": s0 + k * step, "e": s0 + (k + 1) * step})
        with _gpu_guard(dev, "caption_user_align"):
            aligned = align_words(wav, seed, device=dev, wav_offset=a, log=log)
    out = []
    for w in aligned:
        if w.get("ts_src") == "aligned_w2v":
            w["ts_src"] = "user_aligned"
            w["timing_source"] = "aligned"
            out.append(w)
        else:
            out.append({"t": w["t"], "s": None, "e": None, "ts_src": "user_unaligned", "timing_source": None, "ragu": False, "reasons": []})
    return out


# --------------------------------------------------------------------------- unheard audio
def find_unheard_spans(samples, words: list[dict], *, wav_offset: float = 0.0, s0: float | None = None, s1: float | None = None, drop_db: float = 15.0,
                       min_s: float = 0.6) -> list[dict]:
    """Loud audio (> reference - 15 dB for >= 0.6 s) that no word covers.  Reported for the review sheet (laughter, crosstalk), never filled."""
    import numpy as np
    frame = int(SR * 0.02)
    db = _rms_db(samples, frame)
    if len(db) == 0:
        return []
    ref = float(np.percentile(db, 95))
    loud = db > ref - drop_db
    covered = np.zeros(len(db), dtype=bool)
    for w in words:
        a = int(max(0, (w["s"] - wav_offset - 0.05) / 0.02))
        b = int(min(len(db), (w["e"] - wav_offset + 0.05) / 0.02) + 1)
        covered[a:b] = True
    spans, k = [], 0
    while k < len(db):
        if loud[k] and not covered[k]:
            j = k
            while j < len(db) and loud[j] and not covered[j]:
                j += 1
            if (j - k) * 0.02 >= min_s:
                a, b = wav_offset + k * 0.02, wav_offset + j * 0.02
                if (s0 is None or b > s0) and (s1 is None or a < s1):
                    spans.append({"s": round(a, 2), "e": round(b, 2), "db": round(float(db[k:j].mean()), 1)})
            k = j
        else:
            k += 1
    return spans


# --------------------------------------------------------------------------- main entry
def _cache_key(source: Path, s0: float, s1: float, ctx: float, glossary: dict | None, align: bool) -> str:
    try:
        st = source.stat()
        sig = f"{source.resolve()}|{st.st_size}|{int(st.st_mtime)}"
    except OSError:
        sig = str(source)
    gv = f"{(glossary or {}).get('source_id')}:{(glossary or {}).get('version')}"
    return hashlib.sha1(f"{VERSION}|{sig}|{s0:.3f}|{s1:.3f}|{ctx:.2f}|{gv}|{align}".encode()).hexdigest()[:24]


def fill_pass_a_gaps(a: list[dict], b: list[dict], lo: float, hi: float, *, min_gap_s: float = 3.0, min_words: int = 4) -> tuple[list[dict], list[dict]]:
    """Pass A (prompted with a glossary) can skip a whole stretch of speech that the unprompted pass B hears.  Every span >= `min_gap_s` between two A words (or the window
    edges) that holds >= `min_words` pass-B words is filled with those B words (marked `gapfill`).  Pure.  -> (words sorted by time, [{s, e, n}] of the filled spans)."""
    aw = sorted(a, key=lambda w: w["s"])
    edges = [lo] + [x for w in aw for x in (w["s"], w["e"])] + [hi]
    spans = [(edges[i], edges[i + 1]) for i in range(0, len(edges) - 1, 2)] if aw else [(lo, hi)]
    spans = [(x, y) for x, y in spans if y - x >= min_gap_s]
    out = list(aw)
    filled = []
    for x, y in spans:
        got = [dict(w, gapfill=True) for w in b if x - 0.05 <= (w["s"] + w["e"]) / 2 <= y + 0.05]
        if len(got) >= min_words:
            out += got
            filled.append({"s": round(x, 2), "e": round(y, 2), "n": len(got)})
    out.sort(key=lambda w: w["s"])
    return out, filled


def transcribe_range(source: Path | str, s0: float, s1: float, *, glossary: dict | None = None, cache_dir: Path | None = None,
                     device: str | None = None, context_s: float = 3.0, use_cache: bool = True, align: bool = True, log=print) -> dict:
    """Two-pass large-v3 ASR over [s0 - context_s, s1 + context_s] + CTC forced alignment; words outside [s0, s1] are dropped (context only).
    -> AsrResult {"words", "pass_a", "pass_b", "meta", "dropped", "uncertain", "b_only", "unheard_spans", "report"}   (source seconds)."""
    source = Path(source)
    cache_dir = Path(cache_dir) if cache_dir else CACHE_DIR
    key = _cache_key(source, s0, s1, context_s, glossary, align)
    cp = cache_dir / f"{key}.json"
    if use_cache and cp.is_file():
        try:
            r = json.loads(cp.read_text(encoding="utf-8"))
            r["meta"]["cached"] = True
            return r
        except (OSError, ValueError):
            pass
    import glossary as G
    prompt = G.prompt(glossary) if glossary else ""
    hot = G.hotwords(glossary) if (glossary and USE_HOTWORDS) else ""
    a0 = max(0.0, s0 - context_s)
    a1 = s1 + context_s
    dev = _pick_device(device)
    meta = {"version": VERSION, "model_a": WHISPER_MODEL, "model_b": WHISPER_MODEL, "pass_b_temperature": PASS_B_TEMPERATURE, "device": dev, "window": [round(a0, 3), round(a1, 3)],
            "range": [s0, s1], "prompt": prompt, "hotwords": hot, "glossary_version": (glossary or {}).get("version"), "align_model": None,
            "cached": False}
    t_all = time.time()
    with tempfile.TemporaryDirectory(prefix="capasr_") as td:
        wav = _ffmpeg_wav(source, a0, a1 - a0, Path(td) / "w.wav")
        samples = _read_wav(wav)
        with _gpu_guard(dev):
            t = time.time()
            wm = _whisper(dev)
            meta["load_s"] = round(time.time() - t, 1)
            t = time.time()
            A = _run_pass(wm, wav, a0, prompt=prompt or None, hotwords=hot or None, temperature=0.0)
            meta["pass_a_s"] = round(time.time() - t, 1)
            t = time.time()
            B = _run_pass(wm, wav, a0, prompt=None, hotwords=None, temperature=PASS_B_TEMPERATURE)
            meta["pass_b_s"] = round(time.time() - t, 1)
            raw_a, raw_b = [dict(w) for w in A], [dict(w) for w in B]
            A, dropped_a = filter_language_and_hallucinations(A)
            B, _dropped_b = filter_language_and_hallucinations(B)
            A, filled = fill_pass_a_gaps(A, B, a0, a1)
            meta["gap_filled"] = filled
            if filled:
                log(f"[caption_asr] pass A had {len(filled)} silent gap(s) that pass B heard: filled from B {[(g['s'], g['e'], g['n']) for g in filled]}")
            marked, b_only = mark_ragu(A, B, None, glossary)
            t = time.time()
            if align and marked and (os.environ.get("CLIPPER_LANG") or "id") == ALIGN_LANG:
                for w in marked:
                    w["dtw_s"], w["dtw_e"] = w["s"], w["e"]
                try:
                    pair = _aligner(dev)
                    meta["align_model"] = ALIGN_MODEL
                except Exception as exc:  # noqa: BLE001
                    pair = None
                    meta["align_error"] = f"{type(exc).__name__}: {str(exc)[:120]}"
                    log(f"[caption_asr] align model unavailable: {meta['align_error']}")
                words = align_words(wav, marked, device=dev, wav_offset=a0, log=log, model_pair=pair) if pair else \
                    _dtw_only(samples, marked, a0)
            else:
                words = _dtw_only(samples, marked, a0)
            meta["align_s"] = round(time.time() - t, 1)
    for i, w in enumerate(words):
        w["src"] = "A"
        w["idx"] = i
        mid = (w["s"] + w["e"]) / 2
        w["in_range"] = bool(s0 <= mid <= s1)
    shown = [w for w in words if w["in_range"]]
    for w in shown:
        w.pop("in_range", None)
    for w in words:
        w.pop("in_range", None)
    unheard = find_unheard_spans(samples, words, wav_offset=a0, s0=s0, s1=s1)
    # unaligned seg/nsp helper keys are not part of the public word
    for w in shown:
        for k in ("seg", "nsp", "seg_lp"):
            w.pop(k, None)
    uncertain = [{"i": k, "t": w["t"], "s": w["s"], "e": w["e"], "reasons": list(w["reasons"]), "alt": list(w.get("alt", [])), "p": w.get("p")}
                 for k, w in enumerate(shown) if w.get("ragu")]
    uncertain += [{"i": None, "t": x["t"], "s": x["s"], "e": x["e"], "reasons": ["cuma_satu_pass"], "alt": [], "p": x.get("p"),
                   "note": "mungkin ada kata terlewat (hanya pass B)"} for x in b_only if s0 <= x["s"] <= s1]
    meta["total_s"] = round(time.time() - t_all, 1)
    result = {"words": shown, "pass_a": [_pub(w) for w in raw_a], "pass_b": [_pub(w) for w in raw_b], "meta": meta,
              "dropped": [d for d in dropped_a if s0 - context_s <= d["s"] <= s1 + context_s], "uncertain": uncertain,
              "b_only": [x for x in b_only if s0 <= x["s"] <= s1], "unheard_spans": unheard}
    result["report"] = caption_asr_report(result)
    if use_cache:
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            cp.write_text(json.dumps(result, ensure_ascii=False, default=lambda o: o.item()), encoding="utf-8")
        except OSError:
            pass
    return result


def _pub(w: dict) -> dict:
    return {k: w[k] for k in ("t", "s", "e", "p") if k in w}


def _dtw_only(samples, marked: list[dict], base: float) -> list[dict]:
    """No aligner: whisper_dtw timestamps snapped to energy onsets (measured, not interpolated)."""
    snapped = snap_onsets(samples, marked, wav_offset=base)
    for w in snapped:
        w.update(ts_src="whisper_dtw", timing_source="whisper", align_score=None, ragu_timing=bool((w["e"] - w["s"]) <= 0.02))
    return snapped


# --------------------------------------------------------------------------- ragu calibration (P5 v4, D)
CALIB_VERSION = "cal-1"
CAL_P_FUNC = 0.20        # a short function word both passes spell the same: low Whisper word probability alone is not doubt when p >= this ...
CAL_ALIGN_FUNC = 0.45    # ... or when the CTC aligner finds its letters in the audio (mean char posterior >= this)
CAL_P_CONTENT = 0.20     # an everyday content word needs BOTH p >= this and a clear acoustic match
CAL_ALIGN_CONTENT = 0.60
CAL_BEDA_P = 0.80        # a function word only the pass-B segmentation lost (beda_pass alone): p >= this and align >= CAL_BEDA_ALIGN
CAL_BEDA_ALIGN = 0.60
CAL_BEDA_VTT_P = 0.60    # pass B lost the word but pass A is confident and the source captions spell it too
CAL_VTT_P = 0.15         # a third, independent system (the source's own captions) spells the word within +-1 s: p only has to be non-hopeless
CAL_VTT_WIN_S = 1.0


def _agreed(w: dict) -> bool:
    """Pass B spelled this word the same (variant-normalised) at about the same time."""
    b = w.get("b")
    return b is not None and vnorm(b) == vnorm(w.get("t", "")) and (w.get("d_ab") is None or float(w["d_ab"]) <= 0.5)


def calibrate_ragu(words: list[dict], vtt_words: list[dict] | None = None, glossary: dict | None = None) -> tuple[list[dict], dict]:
    """Remove FALSE-POSITIVE doubt from words (pure; never adds doubt).  `ragu` is a statement about the SPELLING of a word; the measured false positives were short common
    words (lu, gak, kan, ya, tuh, tapi, kalau, jadi) that Whisper gives a low word probability although both passes spell them alike and the aligner finds the letters.
    Rules (each removal is logged on the word as `calibrated`):
      1. `prob_rendah` goes when pass B agrees and (function word: p >= 0.20 or align >= 0.45; everyday content word: p >= 0.20 and align >= 0.60) or when the source's
         own captions (`vtt_words`, source seconds) hold the same word within 1 s and p >= 0.15.
      2. `beda_pass` goes for a function word with p >= 0.80 and align >= 0.60 (alone, no crosstalk), or when the source captions hold the word within 1 s and p >= 0.60
         (the crosstalk mark derived from it goes with it).  Three-system agreement (A, B, captions) clears `prob_rendah` at any p.
      3. `nama_belum_verifikasi` goes for a common word (not a name) unless the glossary itself lists the token as an unverified name.
    NEVER touched: real names (Aska, Askanya), words only one pass heard with a low probability AND weak alignment, crosstalk, words without alignment evidence.
    Returns (words, report {"version", "n_before", "n_after", "removed": {reason: n}})."""
    G = None
    if glossary is not None:
        try:
            import glossary as G  # noqa: N811
        except Exception:  # noqa: BLE001
            G = None
    vtt = [(vnorm(x.get("t", x.get("text", ""))), float(x["s"] if "s" in x else x["start"])) for x in (vtt_words or []) if (x.get("t") or x.get("text"))]
    out, removed = [], {}
    n_before = sum(1 for w in words if w.get("ragu"))
    for w0 in words:
        w = dict(w0)
        reasons = list(w.get("reasons") or [])
        if not reasons:
            out.append(w)
            continue
        n = vnorm(w.get("t", ""))
        func = n in FUNC_WORDS or _VAR.get(n, n) in FUNC_WORDS
        common = is_common_word(w.get("t", ""))
        p = float(w.get("p")) if w.get("p") is not None else None
        al = float(w["align_score"]) if w.get("align_score") is not None else None
        s0 = float(w.get("s") or 0.0)
        vtt_has = any(vn == n and abs(vs - s0) <= CAL_VTT_WIN_S for vn, vs in vtt) if vtt else False
        agreed = _agreed(w)
        log: list[str] = []

        def drop(code: str, why: str) -> None:
            if code in reasons:
                reasons.remove(code)
                removed[code] = removed.get(code, 0) + 1
                log.append(f"{code}: {why}")
        if "prob_rendah" in reasons and p is not None and "nama_belum_verifikasi" not in reasons:
            if agreed and func and (p >= CAL_P_FUNC or (al is not None and al >= CAL_ALIGN_FUNC)):
                drop("prob_rendah", f"fungsi, pass B sepakat, p={p:.2f}, align={al}")
            elif agreed and common and p >= CAL_P_CONTENT and al is not None and al >= CAL_ALIGN_CONTENT:
                drop("prob_rendah", f"kata umum, pass B sepakat, p={p:.2f}, align={al:.2f}")
            elif vtt_has and agreed:
                drop("prob_rendah", f"tiga sistem sepakat (pass A, pass B, caption sumber), p={p:.2f}")
            elif vtt_has and func and p >= CAL_VTT_P:
                drop("prob_rendah", f"fungsi, caption sumber sepakat, p={p:.2f}")
        if reasons and set(reasons) <= {"beda_pass", "crosstalk"} and "beda_pass" in reasons and p is not None:
            if func and reasons == ["beda_pass"] and p >= CAL_BEDA_P and al is not None and al >= CAL_BEDA_ALIGN:
                drop("beda_pass", f"fungsi, p={p:.2f}, align={al:.2f}")
            elif vtt_has and p >= CAL_BEDA_VTT_P:
                drop("beda_pass", f"caption sumber sepakat dengan pass A, p={p:.2f}")
        if "nama_belum_verifikasi" in reasons and common:
            listed = bool(G is not None and glossary is not None and G.is_unverified_name(glossary, re.sub(r"[^\w'\-]", "", w.get("t", ""))))
            if not listed:
                drop("nama_belum_verifikasi", "kata umum, bukan nama")
        if "crosstalk" in reasons and "beda_pass" not in reasons:
            reasons.remove("crosstalk")                       # crosstalk is derived from beda_pass runs: nothing left to derive it from
            removed["crosstalk"] = removed.get("crosstalk", 0) + 1
        w["reasons"] = reasons
        w["ragu"] = bool(reasons)
        if log:
            w["calibrated"] = log
        out.append(w)
    return out, {"version": CALIB_VERSION, "n_before": n_before, "n_after": sum(1 for w in out if w.get("ragu")), "removed": removed}


# --------------------------------------------------------------------------- one source of truth: canonical window + reuse (P5 v4, A)
CANON_GRID_S = 1.0       # a NEW transcription range is snapped outward to this grid ...
CANON_PAD_S = 2.5        # ... after this much extra room, so a start_trim / end_room shift (<= 1.5 s) still sits inside the cached window
COVER_MARGIN_S = 0.5     # a cached range serves a request when it reaches at least this far past both ends of it


def canonical_range(s0: float, s1: float) -> tuple[float, float]:
    """The range a new caption transcription is made on: [s0 - pad, s1 + pad] snapped outward to a 1 s grid.  Every caller (plan inputs, Director, render) asks through
    words_for_range, so the same clip range always reads the same words."""
    a = math.floor((float(s0) - CANON_PAD_S) / CANON_GRID_S + 1e-9) * CANON_GRID_S
    b = math.ceil((float(s1) + CANON_PAD_S) / CANON_GRID_S - 1e-9) * CANON_GRID_S
    return max(0.0, a), b


def _cache_files(cache_dir: Path):
    try:
        return sorted(Path(cache_dir).glob("*.json"))
    except OSError:
        return []


def find_cached_cover(source: Path, s0: float, s1: float, glossary: dict | None, *, cache_dir: Path | None = None, context_s: float = 3.0, align: bool = True,
                      margin: float = COVER_MARGIN_S) -> tuple[dict | None, Path | None]:
    """A cached transcription (same source file, glossary version, context, version) whose range reaches `margin` past [s0, s1] on both sides -> (result, path).
    The entry belongs to this source when the cache key recomputed from its own range equals its file name.  Several covers: the one whose centre is nearest to the
    request, ties by file name (deterministic)."""
    cache_dir = Path(cache_dir) if cache_dir else CACHE_DIR
    best = None
    for f in _cache_files(cache_dir):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            m = d.get("meta") or {}
            r0, r1 = (float(x) for x in m["range"])
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if m.get("version") != VERSION or r0 > s0 - margin + 1e-9 or r1 < s1 + margin - 1e-9:
            continue
        if _cache_key(source, r0, r1, context_s, glossary, align) != f.stem:
            continue
        score = (abs((r0 + r1) / 2 - (s0 + s1) / 2), f.name)
        if best is None or score < best[0]:
            best = (score, d, f)
    return (best[1], best[2]) if best else (None, None)


def slice_result(res: dict, s0: float, s1: float, *, vtt_words: list[dict] | None = None, glossary: dict | None = None, served_from: str | None = None) -> dict:
    """A (wider) AsrResult cut to [s0, s1] (word centre inside, the transcribe_range rule) with the ragu calibration applied.  The Whisper passes and the aligned words are
    NOT recomputed: the clip reads exactly the words a plan made on the wider window read."""
    words = [dict(w) for w in res.get("words") or [] if s0 <= (float(w["s"]) + float(w["e"])) / 2 <= s1]
    words, cal = calibrate_ragu(words, vtt_words, glossary)
    uncertain = [{"i": k, "t": w["t"], "s": w["s"], "e": w["e"], "reasons": list(w["reasons"]), "alt": list(w.get("alt", [])), "p": w.get("p")} for k, w in enumerate(words) if w.get("ragu")]
    b_only = [x for x in res.get("b_only") or [] if s0 <= float(x["s"]) <= s1]
    uncertain += [{"i": None, "t": x["t"], "s": x["s"], "e": x["e"], "reasons": ["cuma_satu_pass"], "alt": [], "p": x.get("p"), "note": "mungkin ada kata terlewat (hanya pass B)"} for x in b_only]
    out = dict(res)
    out["words"] = words
    out["uncertain"], out["b_only"] = uncertain, b_only
    out["unheard_spans"] = [u for u in res.get("unheard_spans") or [] if float(u["e"]) > s0 and float(u["s"]) < s1]
    out["dropped"] = [d for d in res.get("dropped") or [] if s0 - 3.0 <= float(d["s"]) <= s1 + 3.0]
    meta = dict(res.get("meta") or {})
    meta.update(requested_range=[round(float(s0), 3), round(float(s1), 3)], served_from=served_from, calibration=cal)
    out["meta"] = meta
    out["report"] = caption_asr_report(out)
    out["report"]["calibration"] = cal
    return out


def words_for_range(source: Path | str, s0: float, s1: float, *, glossary: dict | None = None, vtt_words: list[dict] | None = None, cache_dir: Path | None = None,
                    device: str | None = None, context_s: float = 3.0, align: bool = True, log=print) -> dict:
    """THE entry point for the words of a clip range (plan inputs, Director / external-plan validation, render, editor): -> AsrResult for [s0, s1].
    1. a cached transcription that covers [s0 - 0.5, s1 + 0.5] is reused (cut + calibrated), nothing is transcribed again;
    2. else ONE new transcription on `canonical_range(s0, s1)` (grid-snapped and padded) is made, cached, and cut.
    So a clip whose start / end moved by start_trim / end_room / a user nudge reads the SAME words as the plan that was written for it (P5 v3: the render re-ASR'd the shifted
    range and heard 'Askat' for 'Aska', 'Naik' for 'Next', lost 'Oke' -> trigger quotes and beats of the plan no longer matched)."""
    source = Path(source)
    cache_dir = Path(cache_dir) if cache_dir else CACHE_DIR
    s0, s1 = float(s0), float(s1)
    hit, path = find_cached_cover(source, s0, s1, glossary, cache_dir=cache_dir, context_s=context_s, align=align)
    if hit is not None:
        log(f"[caption_asr] words of {s0:.2f}-{s1:.2f} read from the cached transcription {hit['meta']['range'][0]:.2f}-{hit['meta']['range'][1]:.2f} ({path.name})")
        return slice_result(hit, s0, s1, vtt_words=vtt_words, glossary=glossary, served_from=path.name)
    c0, c1 = canonical_range(s0, s1)
    res = transcribe_range(source, c0, c1, glossary=glossary, cache_dir=cache_dir, device=device, context_s=context_s, align=align, log=log)
    log(f"[caption_asr] words of {s0:.2f}-{s1:.2f} from a new transcription on the canonical range {c0:.2f}-{c1:.2f}")
    return slice_result(res, s0, s1, vtt_words=vtt_words, glossary=glossary, served_from=_cache_key(source, c0, c1, context_s, glossary, align) + ".json")


# --------------------------------------------------------------------------- clip time
def to_clip(words: list[dict], clip_start: float, segments: list | None = None, fps: float = 25) -> list[dict]:
    """Source seconds -> clip/output seconds.  segments: kept pieces in output order, [(src_start, src_end), ...] (a jump-cut timeline);
    None means one continuous piece starting at clip_start.  A word that falls in a cut-away part is dropped; a word that straddles a cut edge
    is clamped to the piece and flagged cut_inside.  Source times stay in src_s / src_e.  Durations are at least one frame."""
    frame = 1.0 / float(fps)
    out: list[dict] = []
    if not segments:
        for w in words:
            if w.get("s") is None:
                continue
            n = dict(w)
            n["src_s"], n["src_e"] = w["s"], w["e"]
            n["s"], n["e"] = round(w["s"] - clip_start, 3), round(max(w["e"] - clip_start, w["s"] - clip_start + frame), 3)
            out.append(n)
        return out
    pieces, acc = [], 0.0
    for a, b in segments:
        pieces.append((float(a), float(b), acc))
        acc += float(b) - float(a)
    for w in words:
        if w.get("s") is None:
            continue
        mid = (w["s"] + w["e"]) / 2
        hit = next((p for p in pieces if p[0] <= mid <= p[1]), None)
        if hit is None:
            continue
        a, b, off = hit
        s, e = max(w["s"], a), min(w["e"], b)
        n = dict(w)
        n["src_s"], n["src_e"] = w["s"], w["e"]
        n["s"], n["e"] = round(off + s - a, 3), round(max(off + e - a, off + s - a + frame), 3)
        if s != w["s"] or e != w["e"]:
            n["cut_inside"] = True
        out.append(n)
    return out


# --------------------------------------------------------------------------- report and gates
def caption_asr_report(result: dict) -> dict:
    words = result.get("words", [])
    n = len(words)
    nr = sum(1 for w in words if w.get("ragu"))
    reasons: dict[str, int] = {}
    for w in words:
        for r in w.get("reasons", []):
            reasons[r] = reasons.get(r, 0) + 1
    ts: dict[str, int] = {}
    for w in words:
        ts[str(w.get("ts_src"))] = ts.get(str(w.get("ts_src")), 0) + 1
    meta = result.get("meta", {})
    return {"n_words": n, "n_ragu": nr, "ragu_pct": round(100.0 * nr / n, 1) if n else 0.0, "ragu_reasons": reasons,
            "ragu_timing_pct": round(100.0 * sum(1 for w in words if w.get("ragu_timing")) / n, 1) if n else 0.0,
            "ts_src": ts, "forbidden_ts": sum(v for k, v in ts.items() if k in FORBIDDEN_TS or k in ("None", "user_unaligned")),
            "dropped_lang_en": sum(1 for d in result.get("dropped", []) if d.get("reason") == "lang_en"),
            "dropped_other": sum(1 for d in result.get("dropped", []) if d.get("reason") != "lang_en"),
            "unheard_spans": len(result.get("unheard_spans", [])), "b_only": len(result.get("b_only", [])),
            "models": {"asr": meta.get("model_a"), "align": meta.get("align_model")}, "device": meta.get("device"),
            "seconds": {k: meta.get(k) for k in ("load_s", "pass_a_s", "pass_b_s", "align_s", "total_s")}, "cached": bool(meta.get("cached"))}


def gate_timing_source(words: list[dict] | None) -> dict:
    """captions.timing_source (HARD): every shown word needs ts_src in OK_TS.  user_unaligned = WARN.  No words/sidecar = SKIP."""
    if not words:
        return {"id": "captions.timing_source", "status": "SKIP", "detail": "no caption words", "bad": []}
    bad = [{"t": w.get("t"), "s": w.get("s"), "ts_src": w.get("ts_src")} for w in words if w.get("ts_src") not in OK_TS and w.get("ts_src") != "user_unaligned"]
    warn = [{"t": w.get("t"), "ts_src": "user_unaligned"} for w in words if w.get("ts_src") == "user_unaligned"]
    if bad:
        return {"id": "captions.timing_source", "status": "FAIL", "detail": f"{len(bad)} word(s) with a forbidden/unknown timing source", "bad": bad}
    if warn:
        return {"id": "captions.timing_source", "status": "WARN", "detail": f"{len(warn)} user word(s) could not be aligned", "bad": warn}
    return {"id": "captions.timing_source", "status": "PASS", "detail": "all words aligned or measured", "bad": []}


def _wer(ref: list[str], hyp: list[str]) -> float:
    r, h = [vnorm(x) for x in ref if vnorm(x)], [vnorm(x) for x in hyp if vnorm(x)]
    if not r:
        return 0.0
    prev = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        cur = [i] + [0] * len(h)
        for j in range(1, len(h) + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r[i - 1] != h[j - 1]))
        prev = cur
    return prev[-1] / len(r)


def gate_accuracy(words: list[dict] | None, *, title: str = "", head_s: float = 3.0, ragu_max: float = 0.05, ref_words: list[str] | None = None,
                  wer_max: float = 0.10, wav_hint=None) -> dict:
    """captions.accuracy (HARD).  `words` are the words shown, in OUTPUT seconds (use to_clip first).  FAIL when:
    (1) ragu words > ragu_max of shown words, (2) a ragu word starts before head_s, (3) a ragu word / unverified name is in the title,
    (4) the captions are English (stopword ratio), (5) WER versus `ref_words` (pass A text) > wer_max."""
    if not words:
        return {"id": "captions.accuracy", "status": "SKIP", "detail": "no caption words", "problems": []}
    probs: list[str] = []
    n = len(words)
    ragu = [w for w in words if w.get("ragu")]
    if n and len(ragu) / n > ragu_max:
        probs.append(f"ragu {len(ragu)}/{n} = {100 * len(ragu) / n:.1f}% > {100 * ragu_max:.0f}%")
    head = [w for w in ragu if w.get("s") is not None and float(w["s"]) < head_s]
    if head:
        probs.append("ragu in first %.0fs: %s" % (head_s, ", ".join(str(w["t"]) for w in head)))
    tt = [vnorm(x) for x in re.findall(r"\w+", title or "")]
    bad_title = [w["t"] for w in ragu if vnorm(w["t"]) and any(difflib.SequenceMatcher(None, vnorm(w["t"]), x).ratio() >= 0.85 for x in tt)]
    if bad_title:
        probs.append("title contains uncertain word(s): " + ", ".join(bad_title))
    toks = [re.sub(r"[^a-z]", "", str(w.get("t", "")).lower()) for w in words]
    toks = [t for t in toks if t]
    if len(toks) >= 4 and sum(t in EN_STOP for t in toks) / len(toks) >= 0.5 and sum(t in ID_STOP for t in toks) / len(toks) <= 0.1:
        probs.append("captions look English (hallucination)")
    if ref_words:
        wr = _wer(ref_words, [str(w.get("t", "")) for w in words])
        if wr > wer_max:
            probs.append(f"WER vs pass A {100 * wr:.1f}% > {100 * wer_max:.0f}% (text was injected?)")
    return {"id": "captions.accuracy", "status": "FAIL" if probs else "PASS", "detail": "; ".join(probs) or f"ragu {len(ragu)}/{n}", "problems": probs,
            "ragu_pct": round(100.0 * len(ragu) / n, 1)}
