"""speakers: who talks when (FASE 1).  One analysis per SOURCE video (cached in sources\\<id>\\speakers_diar.json), then cut per clip.

    python speakers.py analyze <source_id|url> [--backend auto|pyannote|ecapa] [--min N] [--max N] [--force]
    python speakers.py enroll --name "Riko" --from <url|source_id|file> --start 120 --end 140 [--channel momen] [--color "#3E7CB1"] [--id riko]
    python speakers.py talents          list the registry (assets\\talents.json)
    python speakers.py config [--backend ecapa] [--threshold 0.5]

Backends (config key `speakers.backend` = auto | pyannote | ecapa, db setting "speakers" {"backend":...} or env CLIPPER_SPEAKERS_BACKEND)
    pyannote  pyannote.audio speaker-diarization-3.1 / community-1, gated model: token read from %LOCALAPPDATA%\\clipping-tools\\hf.token (never
              written, never logged). Audio is passed as an in-memory waveform dict (torchcodec is broken on this machine).
    ecapa     UNGATED fallback that actually runs here: energy/webrtc VAD -> sliding-window ECAPA embeddings (speechbrain/spkrec-ecapa-voxceleb)
              -> agglomerative clustering (min/max speakers hints) -> VAD-snapped turns.  Turn edges are only as good as the 0.3 s window hop;
              short sahutan (< ~1 s) are usually absorbed by the surrounding turn (they never move the camera anyway).
    auto      pyannote if the token exists AND the pipeline loads, else ecapa.
Everything degrades to CPU and never raises into the server: analyze() returns {"ok": False, "error": ...} instead of crashing.
Talent matching always uses ECAPA embeddings (192-d) whatever the diarization backend was, so the registry works with both.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCES = HERE / "sources"
ASSETS = HERE / "assets"
TALENTS_PATH = ASSETS / "talents.json"
TALENT_FACES = ASSETS / "talent_faces"
ECAPA_DIR = ASSETS / "models" / "spkrec-ecapa-voxceleb"
HF_TOKEN_PATH = Path(os.environ.get("LOCALAPPDATA", "")) / "clipping-tools" / "hf.token"
SR = 16000
PALETTE = ["#3E7CB1", "#C2507A", "#D08A2E", "#3F9466", "#8A62C9", "#2B93A0"]    # 6 colours, distinguishable also for red-green colour blindness
DIAR_VERSION = 2

CONFIG_DEFAULTS = {
    "backend": "auto",                  # auto | pyannote | ecapa
    "min_turn_s": 1.0,                  # shorter turns are backchannels
    "talent_threshold": 0.72,           # cosine (ECAPA) to match a diarized voice to a registry talent. Measured: same voice 0.70-0.94, DIFFERENT people up to 0.67 (qa_calibration.md)
    "window_s": 2.0, "hop_s": 0.5,      # ecapa sliding window
    "vad_aggressiveness": 2,
    "min_cluster_s": 6.0,               # a voice with less speech than this in the whole source is merged into the closest one
    "model_pyannote": ["pyannote/speaker-diarization-3.1", "pyannote/speaker-diarization-community-1"],
}
_lock = threading.Lock()
_ecapa = {"model": None, "device": None, "failed": False}


def log(msg: str) -> None:
    print("[speakers]", msg, flush=True)


# ------------------------------------------------------------------ config
def load_config() -> dict:
    cfg = dict(CONFIG_DEFAULTS)
    try:
        import db
        for key in ("speakers",):
            v = db.get_setting(key, None)
            if isinstance(v, dict):
                cfg.update({k: v[k] for k in v if k in CONFIG_DEFAULTS})
        flat = db.get_setting("speakers.backend", None)
        if isinstance(flat, str):
            cfg["backend"] = flat
    except Exception:  # noqa: BLE001 - the CLI must work without a DB
        pass
    env = os.environ.get("CLIPPER_SPEAKERS_BACKEND", "").strip().lower()
    if env:
        cfg["backend"] = env
    if cfg["backend"] not in ("auto", "pyannote", "ecapa"):
        cfg["backend"] = "auto"
    return cfg


# ------------------------------------------------------------------ audio
def decode_audio(path: str | Path, start: float | None = None, dur: float | None = None, sr: int = SR) -> np.ndarray:
    """ffmpeg -> mono float32 at sr (16 kHz) in memory."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin"]
    if start:
        cmd += ["-ss", f"{start:.3f}"]
    if dur:
        cmd += ["-t", f"{dur:.3f}"]
    cmd += ["-i", str(path), "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    out = subprocess.run(cmd, capture_output=True, timeout=1800).stdout
    return np.frombuffer(out, dtype=np.float32).copy()


def vad_mask(wav: np.ndarray, sr: int = SR, aggressiveness: int = 2, frame_ms: int = 30) -> tuple[np.ndarray, float]:
    """Speech mask per 30 ms frame. webrtcvad when installed, else a log-energy gate. Short gaps are bridged, tiny blips dropped."""
    fl = int(sr * frame_ms / 1000)
    n = len(wav) // fl
    if n == 0:
        return np.zeros(0, bool), frame_ms / 1000
    x = wav[: n * fl].reshape(n, fl)
    mask = None
    try:
        import webrtcvad
        v = webrtcvad.Vad(int(aggressiveness))
        pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
        mask = np.fromiter((v.is_speech(pcm[i].tobytes(), sr) for i in range(n)), dtype=bool, count=n)
    except Exception:  # noqa: BLE001
        mask = None
    if mask is None:
        e = 10 * np.log10(np.mean(x * x, axis=1) + 1e-10)
        thr = max(np.percentile(e, 20) + 6.0, -50.0)
        mask = e > thr
    return _smooth_mask(mask, int(0.3 / (frame_ms / 1000)), int(0.15 / (frame_ms / 1000))), frame_ms / 1000


def _smooth_mask(mask: np.ndarray, fill_gap: int, drop_blip: int) -> np.ndarray:
    m = mask.copy()
    n = len(m)
    runs = _runs(m)
    for (a, b, v) in runs:                      # fill short silences between speech
        if not v and b - a < fill_gap and a > 0 and b < n:
            m[a:b] = True
    for (a, b, v) in _runs(m):                  # drop tiny speech blips
        if v and b - a < drop_blip:
            m[a:b] = False
    return m


def _runs(m: np.ndarray):
    out = []
    if len(m) == 0:
        return out
    a = 0
    for i in range(1, len(m) + 1):
        if i == len(m) or m[i] != m[a]:
            out.append((a, i, bool(m[a])))
            a = i
    return out


# ------------------------------------------------------------------ ECAPA
def _device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:  # noqa: BLE001
        return "cpu"


def ecapa_model():
    """speechbrain ECAPA (public, ungated). Cached in assets\\models\\spkrec-ecapa-voxceleb. None if it cannot be loaded."""
    with _lock:
        if _ecapa["model"] is not None or _ecapa["failed"]:
            return _ecapa["model"]
        try:
            import warnings
            warnings.filterwarnings("ignore")
            from speechbrain.inference.speaker import EncoderClassifier
            dev = _device()
            try:
                m = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", savedir=str(ECAPA_DIR), run_opts={"device": dev})
            except Exception:  # noqa: BLE001 - CUDA trouble: CPU
                dev = "cpu"
                m = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", savedir=str(ECAPA_DIR), run_opts={"device": "cpu"})
            _ecapa.update(model=m, device=dev)
        except Exception as exc:  # noqa: BLE001
            log(f"ECAPA unavailable: {type(exc).__name__}: {str(exc)[:160]}")
            _ecapa["failed"] = True
    return _ecapa["model"]


def embed_windows(wav: np.ndarray, starts: np.ndarray, win: int, batch: int = 96) -> np.ndarray:
    """L2-normalised ECAPA embeddings (N,192) of wav[start:start+win] for every start (samples)."""
    import torch
    m = ecapa_model()
    if m is None:
        raise RuntimeError("ECAPA model not available (pip install speechbrain; the model downloads once from huggingface, no token needed)")
    out = []
    dev = _ecapa["device"]
    for i in range(0, len(starts), batch):
        chunk = np.stack([wav[s:s + win] if s + win <= len(wav) else np.pad(wav[s:], (0, s + win - len(wav))) for s in starts[i:i + batch]])
        try:
            with torch.no_grad():
                e = m.encode_batch(torch.from_numpy(chunk).to(dev)).squeeze(1).float().cpu().numpy()
        except RuntimeError:                                         # CUDA OOM -> CPU for the rest
            m.device = "cpu"
            m.mods.to("cpu")
            _ecapa["device"] = dev = "cpu"
            with torch.no_grad():
                e = m.encode_batch(torch.from_numpy(chunk)).squeeze(1).float().cpu().numpy()
        out.append(e)
    if not out:
        return np.zeros((0, 192), np.float32)
    e = np.concatenate(out)
    return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)


def embed_segment(wav: np.ndarray, a: float, b: float, win_s: float = 1.5) -> np.ndarray | None:
    """Mean embedding (192,) of the audio in [a,b] seconds (windows of win_s, hop win_s/2)."""
    s, e = int(a * SR), min(len(wav), int(b * SR))
    win = int(win_s * SR)
    if e - s < int(0.6 * SR):
        return None
    if e - s < win:
        win = e - s
    starts = np.arange(s, e - win + 1, max(1, win // 2))
    if len(starts) == 0:
        starts = np.array([s])
    em = embed_windows(wav, starts, win)
    c = em.mean(0)
    return c / (np.linalg.norm(c) + 1e-9)


# ------------------------------------------------------------------ clustering
def _ward_labels(es: np.ndarray, k: int, Z=None):
    from scipy.cluster.hierarchy import fcluster, linkage
    Z = linkage(es, "ward") if Z is None else Z
    return fcluster(Z, k, "maxclust") - 1, Z


def _cluster(emb: np.ndarray, cfg: dict, n_min: int | None, n_max: int | None, win_seconds: float) -> tuple[np.ndarray, np.ndarray]:
    """Ward clustering of window embeddings (average-linkage chains on this audio: measured, it peels single outliers).
    k = silhouette argmax inside [n_min, n_max] (default 2..6; the source hint narrows it). Returns (labels per window, centroids (k,192))."""
    from sklearn.metrics import silhouette_score
    n = len(emb)
    rng = np.random.default_rng(7)
    sub = np.arange(n) if n <= 2500 else np.sort(rng.choice(n, 2500, replace=False))
    es = emb[sub]
    lo = max(2, int(n_min)) if n_min else 2
    hi = max(lo, int(n_max)) if n_max else 6
    hi = min(hi, 8, max(2, len(es) // 20))
    lo = min(lo, hi)
    best, bk, bl = -9.0, lo, None
    Z = None
    for k in range(lo, hi + 1):
        lab, Z = _ward_labels(es, k, Z)
        if lab.max() < 1:
            continue
        sc = float(silhouette_score(es, lab, metric="cosine"))
        if sc > best:
            best, bk, bl = sc, k, lab
    if bl is None:
        bl = np.zeros(len(es), int)
    k = int(bl.max()) + 1
    cents = np.stack([es[bl == c].mean(0) for c in range(k)])
    cents /= np.linalg.norm(cents, axis=1, keepdims=True) + 1e-9
    # refine: every window -> closest centroid, recompute centroids; a voice with less than min_cluster_s of speech is dropped (windows go to the next closest)
    for _ in range(3):
        a = (emb @ cents.T).argmax(1)
        dur = np.bincount(a, minlength=len(cents)) * win_seconds
        keep = [c for c in range(len(cents)) if dur[c] >= cfg["min_cluster_s"]]
        if len(keep) < max(1, lo if n_min else 1):
            keep = list(np.argsort(-dur)[:max(1, lo if n_min else 1)])
        if len(keep) < len(cents):
            cents = cents[sorted(keep)]
            continue
        newc = np.stack([emb[a == c].mean(0) if (a == c).any() else cents[c] for c in range(len(cents))])
        cents = newc / (np.linalg.norm(newc, axis=1, keepdims=True) + 1e-9)
    return (emb @ cents.T).argmax(1), cents


def diarize_ecapa(wav: np.ndarray, cfg: dict, n_min: int | None = None, n_max: int | None = None) -> dict:
    t0 = time.time()
    mask, fs = vad_mask(wav, SR, cfg["vad_aggressiveness"])
    win, hop = int(cfg["window_s"] * SR), int(cfg["hop_s"] * SR)
    csum = np.concatenate([[0], np.cumsum(mask)])
    fpw = int(round(cfg["window_s"] / fs))
    starts = []
    for s in range(0, max(1, len(wav) - win + 1), hop):
        a = int(s / SR / fs)
        b = min(len(mask), a + fpw)
        if b > a and (csum[b] - csum[a]) / (b - a) >= 0.7:
            starts.append(s)
    if len(starts) < 3:
        return {"backend": "ecapa", "segments": [], "speakers": [], "speech_s": float(mask.sum() * fs), "elapsed_s": time.time() - t0}
    starts = np.array(starts)
    emb = embed_windows(wav, starts, win)
    labels, cents = _cluster(emb, cfg, n_min, n_max, cfg["hop_s"])
    sim = emb @ cents.T
    best = sim.max(1)
    sec = np.sort(sim, axis=1)
    second = sec[:, -2] if sim.shape[1] > 1 else np.full(len(sim), -1.0)
    # label grid (hop seconds); median filter over 3 windows against 1-window flips
    centers = (starts + win / 2) / SR
    lab = labels.copy()
    if len(lab) >= 3:
        for i in range(1, len(lab) - 1):
            if lab[i - 1] == lab[i + 1] and lab[i] != lab[i - 1] and abs(centers[i + 1] - centers[i - 1] - 2 * cfg["hop_s"]) < 0.01:
                lab[i] = lab[i - 1]
    own = cfg["hop_s"] / 2
    segs = []
    cur = None
    for i, c in enumerate(centers):
        a, b = c - own, c + own
        overlap_i = bool(second[i] > 0.35 and second[i] >= 0.8 * best[i])
        if cur and cur["spk"] == int(lab[i]) and a - cur["e"] < 0.05:
            cur["e"] = b
            cur["sims"].append(float(best[i]))
            cur["ov"].append(overlap_i)
        else:
            if cur:
                segs.append(cur)
            cur = {"spk": int(lab[i]), "s": a, "e": b, "sims": [float(best[i])], "ov": [overlap_i]}
    if cur:
        segs.append(cur)
    # snap to VAD: trim non-speech edges, and extend into the adjacent speech run (<= 1 hop) so turns start where the voice starts
    out = []
    for sg in segs:
        a, b = sg["s"], sg["e"]
        fa, fb = int(a / fs), min(len(mask), int(math.ceil(b / fs)))
        while fa < fb and not mask[fa]:
            fa += 1
        while fb > fa and not mask[fb - 1]:
            fb -= 1
        ext = int(cfg["hop_s"] / fs)
        k = 0
        while fa > 0 and mask[fa - 1] and k < ext:
            fa -= 1
            k += 1
        k = 0
        while fb < len(mask) and mask[fb] and k < ext:
            fb += 1
            k += 1
        if fb - fa < 3:
            continue
        out.append({"s": round(fa * fs, 3), "e": round(fb * fs, 3), "spk": sg["spk"], "conf": round(float(np.mean(sg["sims"])), 3),
                    "overlap": bool(np.mean(sg["ov"]) > 0.5)})
    out.sort(key=lambda x: x["s"])
    # resolve tiny overlaps created by the extension: the earlier turn ends where the next starts
    for i in range(len(out) - 1):
        if out[i]["e"] > out[i + 1]["s"]:
            mid = (out[i]["e"] + out[i + 1]["s"]) / 2
            out[i]["e"] = out[i + 1]["s"] = round(mid, 3)
    out = [s for s in out if s["e"] - s["s"] > 0.15]
    k = len(cents)
    secs = [float(sum(s["e"] - s["s"] for s in out if s["spk"] == c)) for c in range(k)]
    order = list(np.argsort(-np.array(secs)))                          # spk index 0 = the voice with the most speech
    remap = {int(c): i for i, c in enumerate(order)}
    segments = [{"s": s["s"], "e": s["e"], "speaker": f"spk_{remap[s['spk']]}", "conf": s["conf"], "overlap": s["overlap"]} for s in out]
    speakers = [{"speaker": f"spk_{remap[c]}", "seconds": round(secs[c], 1), "centroid": [round(float(v), 5) for v in cents[c]]} for c in range(k)]
    speakers.sort(key=lambda x: int(x["speaker"][4:]))
    return {"backend": "ecapa", "segments": segments, "speakers": speakers, "speech_s": round(float(mask.sum() * fs), 1), "windows": int(len(starts)),
            "device": _ecapa["device"], "elapsed_s": round(time.time() - t0, 1)}


# ------------------------------------------------------------------ pyannote
def _dotenv_value(key: str) -> str | None:
    """KEY=value from the first .env that has it (.env, .env); read only, never logged."""
    for p in (HERE.parent / ".env", Path(__file__).resolve().parent.parent / ".env"):
        try:
            for ln in p.read_text(encoding="utf-8").splitlines():
                ln = ln.strip()
                if ln.startswith(key + "=") and not ln.startswith("#"):
                    v = ln.split("=", 1)[1].strip().strip('"').strip("'")
                    if v:
                        return v
        except OSError:
            continue
    return None


def hf_token() -> str | None:
    """HuggingFace token for pyannote (never written / logged): env HF_TOKEN, then HF_TOKEN in a .env, then %LOCALAPPDATA%/clipping-tools/hf.token.
    No token -> None and the ecapa backend is used (backend 'auto')."""
    t = os.environ.get("HF_TOKEN", "").strip() or _dotenv_value("HF_TOKEN")
    if t:
        return t
    try:
        t = HF_TOKEN_PATH.read_text(encoding="utf-8").strip()
        return t or None
    except OSError:
        return None


def diarize_pyannote(wav: np.ndarray, cfg: dict, n_min: int | None = None, n_max: int | None = None) -> dict:
    """pyannote.audio 4.x / 3.x. Raises when the token is missing or the gated model cannot be loaded (callers fall back to ecapa)."""
    token = hf_token()
    if not token:
        raise RuntimeError("no HuggingFace token at %LOCALAPPDATA%\\clipping-tools\\hf.token")
    import torch
    from pyannote.audio import Pipeline
    t0 = time.time()
    pipe = None
    last = ""
    for name in cfg["model_pyannote"]:
        try:
            try:
                pipe = Pipeline.from_pretrained(name, token=token)               # pyannote 4.x
            except TypeError:
                pipe = Pipeline.from_pretrained(name, use_auth_token=token)      # pyannote 3.x
            if pipe is not None:
                break
        except Exception as exc:  # noqa: BLE001
            last = type(exc).__name__ + ": " + str(exc).replace(token, "[token]")[:140]
    if pipe is None:
        raise RuntimeError("pyannote pipeline did not load (" + last + ")")
    dev = "cpu"
    try:
        if torch.cuda.is_available():
            pipe.to(torch.device("cuda"))
            dev = "cuda"
    except Exception:  # noqa: BLE001
        dev = "cpu"
    audio = {"waveform": torch.from_numpy(wav).unsqueeze(0).float(), "sample_rate": SR}      # in-memory: torchcodec is broken here
    kw = {}
    if n_min:
        kw["min_speakers"] = int(n_min)
    if n_max:
        kw["max_speakers"] = int(n_max)
    res = pipe(audio, **kw)
    ann = getattr(res, "speaker_diarization", res)                                           # 4.x DiarizeOutput | 3.x Annotation
    raw = [(float(seg.start), float(seg.end), str(lab)) for seg, _, lab in ann.itertracks(yield_label=True)]
    labels = sorted({r[2] for r in raw}, key=lambda l: -sum(e - s for s, e, x in raw if x == l))
    remap = {l: f"spk_{i}" for i, l in enumerate(labels)}
    segs = []
    for s, e, l in raw:
        ov = any(min(e, e2) - max(s, s2) > 0.1 for s2, e2, l2 in raw if l2 != l)
        segs.append({"s": round(s, 3), "e": round(e, 3), "speaker": remap[l], "conf": 0.8, "overlap": ov})
    segs.sort(key=lambda x: x["s"])
    speakers = []
    for l in labels:                                  # centroid in ECAPA space (for the talent registry)
        c = _centroid_from_segments(wav, [(s["s"], s["e"]) for s in segs if s["speaker"] == remap[l] and not s["overlap"]])
        speakers.append({"speaker": remap[l], "seconds": round(sum(e - s for s, e, x in raw if x == l), 1), "centroid": c})
    return {"backend": "pyannote", "segments": segs, "speakers": speakers, "device": dev, "elapsed_s": round(time.time() - t0, 1)}


def _centroid_from_segments(wav: np.ndarray, spans: list[tuple[float, float]], max_s: float = 90.0) -> list[float] | None:
    spans = sorted(spans, key=lambda x: x[0] - x[1])           # longest first
    embs, tot = [], 0.0
    for a, b in spans:
        if tot >= max_s:
            break
        try:
            e = embed_segment(wav, a, min(b, a + 8.0))
        except Exception:  # noqa: BLE001
            return None
        if e is not None:
            embs.append(e)
            tot += min(b - a, 8.0)
    if not embs:
        return None
    c = np.mean(embs, 0)
    c /= np.linalg.norm(c) + 1e-9
    return [round(float(v), 5) for v in c]


# ------------------------------------------------------------------ source analysis (cached)
def source_id_of(s: str) -> str:
    m = re.search(r"(?:v=|youtu\.be/|shorts/)([A-Za-z0-9_-]{11})", s or "")
    return m.group(1) if m else str(s)


def source_dir(source_id: str) -> Path:
    return SOURCES / source_id


def diar_cache_path(source_id: str) -> Path:
    return source_dir(source_id) / "speakers_diar.json"


def load_diarization(source_id: str) -> dict | None:
    try:
        d = json.loads(diar_cache_path(source_id).read_text(encoding="utf-8"))
        return d if d.get("version") == DIAR_VERSION else None
    except (OSError, ValueError):
        return None


def source_hints(source_id: str) -> tuple[int | None, int | None]:
    """min/max speakers from the source hints (names.json beside the source: the names of the people in the video)."""
    try:
        names = json.loads((source_dir(source_id) / "names.json").read_text(encoding="utf-8")).get("names") or []
    except (OSError, ValueError):
        names = []
    return (None, None) if len(names) < 2 else (max(2, len(names) - 1), min(8, len(names) + 1))


def analyze_source(source_id: str, backend: str | None = None, n_min: int | None = None, n_max: int | None = None, force: bool = False,
                   progress=lambda pct, msg="": None) -> dict:
    """Diarize the whole source once and cache it. Never raises: {"ok": False, "error": ...} on failure."""
    try:
        cfg = load_config()
        backend = (backend or cfg["backend"]).lower()
        cached = None if force else load_diarization(source_id)
        if cached and (backend == "auto" or cached.get("backend") == backend):
            return {"ok": True, "cached": True, **cached}
        src = source_dir(source_id) / "source.mp4"
        if not src.is_file():
            return {"ok": False, "error": f"sumber tidak ada: {src}"}
        if n_min is None and n_max is None:
            n_min, n_max = source_hints(source_id)
        progress(5, "decode audio sumber 16 kHz")
        wav = decode_audio(src)
        if len(wav) < SR * 5:
            return {"ok": False, "error": "audio sumber kosong"}
        res = None
        tried = []
        if backend in ("auto", "pyannote"):
            if hf_token() is None:
                tried.append("pyannote: tidak ada token HF")
                if backend == "pyannote":
                    return {"ok": False, "error": "backend pyannote dipilih tapi token HF tidak ada di %LOCALAPPDATA%\\clipping-tools\\hf.token"}
            else:
                try:
                    progress(15, "pyannote diarization")
                    res = diarize_pyannote(wav, cfg, n_min, n_max)
                except Exception as exc:  # noqa: BLE001
                    tried.append("pyannote: " + (type(exc).__name__ + ": " + str(exc))[:160])
                    if backend == "pyannote":
                        return {"ok": False, "error": tried[-1]}
        if res is None:
            progress(15, "ECAPA sliding-window diarization")
            res = diarize_ecapa(wav, cfg, n_min, n_max)
        res.update({"version": DIAR_VERSION, "source_id": source_id, "audio_s": round(len(wav) / SR, 1), "hints": {"min": n_min, "max": n_max},
                    "fallback_notes": tried, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "params": {k: cfg[k] for k in ("window_s", "hop_s", "min_cluster_s", "vad_aggressiveness")}})
        p = diar_cache_path(source_id)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(res), encoding="utf-8")
        tmp.replace(p)
        progress(100, "speaker analysis done")
        return {"ok": True, "cached": False, **res}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:200]}"}


# ------------------------------------------------------------------ talents registry
def load_talents() -> list[dict]:
    try:
        d = json.loads(TALENTS_PATH.read_text(encoding="utf-8"))
        return d if isinstance(d, list) else d.get("talents", [])
    except (OSError, ValueError):
        return []


def save_talents(items: list[dict]) -> None:
    TALENTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = TALENTS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(TALENTS_PATH)


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "talent"


def add_talent(name: str, embedding: list[float], channel: str = "", color: str = "", tid: str = "", face_thumbs: list[str] | None = None) -> dict:
    """Create or extend a registry talent with one more voice embedding (and face thumbs)."""
    items = load_talents()
    tid = tid or _slug(name)
    t = next((x for x in items if x["id"] == tid), None)
    if t is None:
        t = {"id": tid, "name": name, "channel": channel, "voice_embeddings": [], "face_thumbs": [],
             "color": color if re.fullmatch(r"#[0-9a-fA-F]{6}", color or "") else PALETTE[len(items) % len(PALETTE)]}
        items.append(t)
    if name:
        t["name"] = name
    if channel:
        t["channel"] = channel
    if re.fullmatch(r"#[0-9a-fA-F]{6}", color or ""):
        t["color"] = color
    t["voice_embeddings"].append([round(float(v), 5) for v in embedding])
    t["voice_embeddings"] = t["voice_embeddings"][-8:]
    for f in face_thumbs or []:
        if f not in t["face_thumbs"]:
            t["face_thumbs"].append(f)
    save_talents(items)
    try:                                              # mirror (id, name, channel, color) into the DB table when it exists
        import db
        con = db.connect()
        con.execute("INSERT INTO talents(id,name,channel,color,created_at) VALUES(?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET name=excluded.name, channel=excluded.channel, color=excluded.color",
                    (t["id"], t["name"], t.get("channel") or "", t["color"], db.now_iso()))
        con.commit()
        con.close()
    except Exception:  # noqa: BLE001
        pass
    return t


def match_talents(speakers: list[dict], threshold: float | None = None, talents: list[dict] | None = None) -> dict[str, dict]:
    """speakers [{"speaker","centroid"}] -> {speaker: {"talent_id","name","color","sim"}} (one-to-one, greedy by similarity, above the threshold)."""
    cfg_th = load_config()["talent_threshold"] if threshold is None else threshold
    talents = load_talents() if talents is None else talents
    pairs = []
    for sp in speakers:
        c = sp.get("centroid")
        if not c:
            continue
        c = np.asarray(c, np.float32)
        c = c / (np.linalg.norm(c) + 1e-9)
        for t in talents:
            embs = [np.asarray(e, np.float32) for e in t.get("voice_embeddings") or []]
            if not embs:
                continue
            embs = [e / (np.linalg.norm(e) + 1e-9) for e in embs]
            mean = np.mean(embs, 0)
            mean /= np.linalg.norm(mean) + 1e-9
            sim = max(float(c @ mean), max(float(c @ e) for e in embs))
            if sim >= cfg_th:
                pairs.append((sim, sp["speaker"], t))
    pairs.sort(key=lambda x: -x[0])
    used_s, used_t, out = set(), set(), {}
    for sim, spk, t in pairs:
        if spk in used_s or t["id"] in used_t:
            continue
        used_s.add(spk)
        used_t.add(t["id"])
        out[spk] = {"talent_id": t["id"], "name": t["name"], "color": t.get("color"), "sim": round(sim, 3)}
    return out


def people_for_source(diar: dict, threshold: float | None = None) -> list[dict]:
    """Stable people list for a source: index k of the speaker order = pid p<k>. Registry match -> name/colour; others "Tamu N"."""
    spk = diar.get("speakers") or []
    matched = match_talents(spk, threshold)
    guests = 0
    out = []
    used_colors: set[str] = set()
    for sp in spk:
        k = int(sp["speaker"].split("_")[1])
        m = matched.get(sp["speaker"])
        if m:
            name, tid, col = m["name"], m["talent_id"], m.get("color") or PALETTE[k % len(PALETTE)]
        else:
            guests += 1
            name, tid, col = f"Tamu {guests}", None, PALETTE[k % len(PALETTE)]
        out.append({"pid": f"p{k}", "speaker": sp["speaker"], "name": name, "talent_id": tid, "color": col, "seconds": sp.get("seconds", 0.0),
                    "sim": (m or {}).get("sim")})
    seen = set()
    for p in out:                                    # colours must differ inside one source (up to 6 distinct)
        if p["color"].lower() in seen:
            free = [c for c in PALETTE if c.lower() not in seen]
            if free:
                p["color"] = free[0]
        seen.add(p["color"].lower())
    return out


# ------------------------------------------------------------------ enroll
def _resolve_audio(src: str, start: float, end: float) -> np.ndarray:
    p = Path(src)
    if p.is_file():
        return decode_audio(p, start, end - start)
    sid = source_id_of(src)
    local = source_dir(sid) / "source.mp4"
    if local.is_file():
        return decode_audio(local, start, end - start)
    if re.match(r"^https?://", src):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "a.%(ext)s"
            subprocess.run([sys.executable, "-m", "yt_dlp", "-q", "-f", "bestaudio", "--download-sections", f"*{start}-{end}", "-o", str(out), src],
                           capture_output=True, timeout=900)
            got = next(Path(td).glob("a.*"), None)
            if got is None:
                raise RuntimeError("yt-dlp tidak menghasilkan audio untuk rentang itu")
            return decode_audio(got)
    raise FileNotFoundError(src)


def enroll(name: str, src: str, start: float, end: float, channel: str = "", color: str = "", tid: str = "") -> dict:
    """Voice embedding from a 10-30 s range (+ a face thumb when the range comes from a local source video)."""
    if end - start < 8:
        raise ValueError("sampel suara minimal 8 detik (disarankan 10-30 detik)")
    wav = _resolve_audio(src, start, end)
    mask, fs = vad_mask(wav)
    if mask.sum() * fs < 6:
        raise ValueError("terlalu sedikit suara bicara di rentang itu")
    emb = embed_segment(wav, 0, len(wav) / SR, win_s=2.0)
    if emb is None:
        raise ValueError("audio terlalu pendek")
    thumbs = []
    sid = source_id_of(src)
    vid = source_dir(sid) / "source.mp4"
    if vid.is_file():
        try:
            import speaker_visual as SV
            th = SV.face_thumb_from_video(vid, (start + end) / 2, TALENT_FACES / f"{tid or _slug(name)}_{int(time.time())}.jpg")
            if th:
                thumbs.append(str(Path("assets") / "talent_faces" / Path(th).name))
        except Exception:  # noqa: BLE001
            pass
    t = add_talent(name, emb.tolist(), channel, color, tid, thumbs)
    return {"id": t["id"], "name": t["name"], "color": t["color"], "voice_samples": len(t["voice_embeddings"]), "face_thumbs": t["face_thumbs"]}


# ------------------------------------------------------------------ CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="speakers.py")
    sub = ap.add_subparsers(dest="cmd")
    a = sub.add_parser("analyze")
    a.add_argument("source")
    a.add_argument("--backend", default=None)
    a.add_argument("--min", type=int, default=None)
    a.add_argument("--max", type=int, default=None)
    a.add_argument("--force", action="store_true")
    e = sub.add_parser("enroll")
    e.add_argument("--name", required=True)
    e.add_argument("--from", dest="src", required=True)
    e.add_argument("--start", type=float, required=True)
    e.add_argument("--end", type=float, required=True)
    e.add_argument("--channel", default="")
    e.add_argument("--color", default="")
    e.add_argument("--id", default="")
    sub.add_parser("talents")
    c = sub.add_parser("config")
    c.add_argument("--backend", default=None)
    c.add_argument("--threshold", type=float, default=None)
    ns = ap.parse_args(argv)
    if ns.cmd == "analyze":
        r = analyze_source(source_id_of(ns.source), ns.backend, ns.min, ns.max, ns.force, progress=lambda p, m="": log(f"{p}% {m}"))
        print(json.dumps({k: v for k, v in r.items() if k not in ("segments", "speakers")}, indent=1)[:2000])
        if r.get("ok"):
            print("speakers:", [(s["speaker"], s["seconds"]) for s in r["speakers"]], "segments:", len(r["segments"]))
        return 0 if r.get("ok") else 1
    if ns.cmd == "enroll":
        print(json.dumps(enroll(ns.name, ns.src, ns.start, ns.end, ns.channel, ns.color, ns.id), ensure_ascii=False))
        return 0
    if ns.cmd == "talents":
        for t in load_talents():
            print(t["id"], t["name"], t.get("channel"), t.get("color"), f"{len(t.get('voice_embeddings', []))} voice samples")
        return 0
    if ns.cmd == "config":
        import db
        cur = dict(db.get_setting("speakers", {}) or {})
        if ns.backend:
            cur["backend"] = ns.backend
        if ns.threshold is not None:
            cur["talent_threshold"] = ns.threshold
        db.set_setting("speakers", cur)
        print(json.dumps({**CONFIG_DEFAULTS, **cur}, indent=1))
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
