"""sfx_catalog: reader / single writer of the SFX catalogue v2 (assets\\sfx_catalog_v2.json) + waveform peaks.  No Flask, no audio rendering.

P2 (A).  The v1 catalogue (assets\\sfx_catalog.json, read by sfx_vibes.load_catalog) is never modified.  v2 has the same shape
({"version": 2, ..., "files": [entry, ...]}) with extra fields per entry:

    file            catalogue key relative to assets\\ (stable id, e.g. "sfx_real/boing_01.wav", "sfx_synth/boing_1003.wav")
    norm_file       normalised copy relative to assets\\ ("sfx_norm/sfx_real/boing_01.wav") or absent / None (qa_failed, synth = same as file)
    role, category, beat_roles, mood, vibes, duration, licence_class, licence, attribution, author, source_url, own_work
    status          "active" | "review" | "retired" | "qa_failed"
    status_reasons  [str]
    lufs, tp_dbtp, loudness_limited_db, audit {...}
    synth only: kind, seed, params, qa

Public interface (for the pipeline stage that comes next):

    load(refresh=False)  -> {"raw": {...}, "files": {file: entry}}     {} files when v2 does not exist
    exists()             -> bool
    audio_path(entry)    -> Path of the file to PLAY / MIX (norm_file when it exists on disk, else file) or None
    upsert(entries)      -> int     atomic write (temp + os.replace), first write makes assets\\sfx_catalog_v2.json.bak-p2, process lock
    peaks(entry_or_id, n=120) -> {"n", "dur", "p": [0..127]}          cached in data\\sfx_peaks.json (key = id + mtime + size)

Environment: CLIPPER_SFX_ASSETS overrides the assets folder (tests).  Rollback of everything v2 = delete / rename assets\\sfx_catalog_v2.json.
"""
from __future__ import annotations

import json
import os
import shutil
import threading
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SR = 48000
PEAK_BUCKETS = 120
_LOCK = threading.RLock()
_CACHE: dict = {}


def assets_dir() -> Path:
    return Path(os.environ.get("CLIPPER_SFX_ASSETS") or (HERE / "assets"))


def catalog_path() -> Path:
    return assets_dir() / "sfx_catalog_v2.json"


def exists() -> bool:
    return catalog_path().is_file()


def load(refresh: bool = False) -> dict:
    """{"raw": whole json, "files": {file: entry}}; cached by (path, mtime, size).  A missing / broken file gives empty files."""
    p = catalog_path()
    try:
        st = p.stat()
        key = (str(p), st.st_mtime_ns, st.st_size)
    except OSError:
        return {"raw": {}, "files": {}}
    with _LOCK:
        if not refresh and _CACHE.get("key") == key:
            return _CACHE["val"]
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            files = {e["file"]: e for e in raw.get("files", []) if isinstance(e, dict) and e.get("file")}
        except Exception:  # noqa: BLE001 - a broken v2 must never take the engine down: callers fall back to v1
            raw, files = {}, {}
        _CACHE["key"], _CACHE["val"] = key, {"raw": raw, "files": files}
        return _CACHE["val"]


def audio_path(entry: dict) -> Path | None:
    """file used for playing / mixing: the normalised copy when present, else the original; None when neither exists."""
    a = assets_dir()
    for k in ("norm_file", "file"):
        v = entry.get(k)
        if v and (a / v).is_file():
            return a / v
    return None


def _write_atomic(path: Path, obj) -> None:
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def upsert(entries: list[dict], meta: dict | None = None, replace_all: bool = False) -> int:
    """insert / replace entries by `file`.  replace_all=True drops every entry not given (a full rebuild by sfx_normalize).
    `meta` = top-level keys to set (version, roles, ...).  Returns the number of entries written."""
    p = catalog_path()
    with _LOCK:
        raw = {}
        if p.is_file() and not replace_all:
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                raw = {}
        elif p.is_file():
            try:
                raw = {k: v for k, v in json.loads(p.read_text(encoding="utf-8")).items() if k != "files"}
            except Exception:  # noqa: BLE001
                raw = {}
        if meta:
            raw.update(meta)
        raw.setdefault("version", 2)
        by = {} if replace_all else {e["file"]: e for e in raw.get("files", []) if isinstance(e, dict) and e.get("file")}
        for e in entries:
            by[e["file"]] = e
        raw["files"] = [by[k] for k in sorted(by)]
        p.parent.mkdir(parents=True, exist_ok=True)
        bak = p.with_name(p.name + ".bak-p2")
        if p.is_file() and not bak.exists():
            shutil.copy2(p, bak)
        _write_atomic(p, raw)
        _CACHE.pop("key", None)
        _CACHE.pop("val", None)
        return len(entries)


# ------------------------------------------------------------------ peaks
def compute_peaks(x: np.ndarray, n: int = PEAK_BUCKETS) -> list[int]:
    """max |x| per bucket, scaled so the loudest bucket = 127 (a waveform shows shape, not level)."""
    x = np.abs(np.asarray(x, dtype=np.float64))
    if x.ndim > 1:
        x = x.max(axis=1)
    if len(x) == 0:
        return [0] * n
    edges = np.linspace(0, len(x), n + 1).astype(int)
    p = np.array([x[a:max(b, a + 1)].max() if a < len(x) else 0.0 for a, b in zip(edges[:-1], edges[1:])])
    top = p.max()
    if top <= 0:
        return [0] * n
    return [int(v) for v in np.round(p / top * 127)]


def _peaks_cache_file() -> Path:
    base = os.environ.get("CLIPPER_SFX_ASSETS")
    if base:
        return Path(base) / "sfx_peaks_cache.json"
    return HERE / "data" / "sfx_peaks.json"


def peaks_for_file(sid: str, path: Path, n: int = PEAK_BUCKETS) -> dict | None:
    """cached peaks of one audio file; recomputed when mtime / size changed.  None when the file cannot be read."""
    import soundfile as sf
    try:
        st = path.stat()
    except OSError:
        return None
    stamp = f"{st.st_mtime_ns}:{st.st_size}:{n}"
    cf = _peaks_cache_file()
    with _LOCK:
        held = _CACHE.get("peaks")
        if held is None or held[0] != str(cf):
            try:
                cache = json.loads(cf.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                cache = {}
            _CACHE["peaks"] = (str(cf), cache)
        else:
            cache = held[1]
        hit = cache.get(sid)
        if hit and hit.get("stamp") == stamp:
            return {"n": n, "dur": hit["dur"], "p": hit["p"]}
        try:
            x, sr = sf.read(str(path), dtype="float64", always_2d=True)
        except Exception:  # noqa: BLE001
            return None
        rec = {"stamp": stamp, "dur": round(len(x) / sr, 3), "p": compute_peaks(x.max(axis=1) if x.shape[1] > 1 else x[:, 0], n)}
        cache[sid] = rec
        try:
            cf.parent.mkdir(parents=True, exist_ok=True)
            _write_atomic(cf, cache)
        except OSError:
            pass
        return {"n": n, "dur": rec["dur"], "p": rec["p"]}


def peaks(entry_or_id, n: int = PEAK_BUCKETS) -> dict | None:
    e = entry_or_id if isinstance(entry_or_id, dict) else load()["files"].get(str(entry_or_id))
    if not e:
        return None
    p = audio_path(e)
    return peaks_for_file(e["file"], p, n) if p else None
