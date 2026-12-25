"""Auto Clip: fully automatic YouTube -> finished Shorts orchestrator for Clipping Tools.

    python auto_clip.py <youtube url | source id> [--n 3] [--no-render] [--out DIR] [--max-fix 2]

Flow: import (yt-dlp quality ladder) -> transcript (YouTube id captions, else faster-whisper large-v3) ->
ai_director.run_auto_edit (scan + video verification, cached) -> pick N non-overlapping SFW moments ->
per clip: hooks -> plan_edit -> word timings -> caption_proof -> render_clip_v2 -> QA loop (clip_qa --no-ai hard gates,
blink_check, AI review, apply_plan_patch / fix_hints, max 2 loops, best render kept) -> outputs/<id>/<timestamp>/.

Importable: run_auto_clip(source, n, render, out_dir, progress, log) -> report dict.
Nothing is uploaded or published. Only transcript text and small proxies go to API model. The key is read from the
environment (AI_API_KEY) by ai_director and is never printed or written here.

Parity hook (for the hand-made tricks being ported into pipeline.py): the renderer is resolved at call time:
  1. pipeline.render_clip_auto  (if it exists)  else pipeline.render_clip_v2
  2. pipeline.v2_auto_hints(project, candidate, words, source, plan, log) -> {"options": {...}, "kwargs": {...}} (optional)
     returns extra v2 options and extra render kwargs (only kwargs accepted by the renderer signature are passed)
  3. PARITY_OPTIONS below are switched on; pipeline.v2_options() silently drops the ones V2_DEFAULTS does not know yet,
     so they start working as soon as pipeline.py adds them with the same names.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import copy
import contextlib
import hashlib
import html
import inspect
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUTPUTS = ROOT / "outputs"
LANG = (os.environ.get("CLIPPER_LANG") or "id").strip().lower()      # spoken language of the video (subtitles + Whisper)
sys.path.insert(0, str(HERE))
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

# options that only take effect once pipeline.V2_DEFAULTS knows them (see module docstring)
PARITY_OPTIONS = {
    "auto_subshots": True,        # reaction / punch-in sub-shot cuts inside long camera shots
    "laugh_trim": True,           # trim long laughter gaps after a punchline
    "closeup_caption_y": True,    # lower captions on close-up shots (not on the chin)
    "static_face_override": True, # per-shot face override from detection confidence
}
# AV1 first: measured on ZX9t (same frames, Laplacian variance): AV1 399 = 2292, 614 (VP9 2.2 Mbps) = 981,
# 270 (H.264 3.3 Mbps) = 1031. The "HQ" ids are NOT sharper, so they are only fallbacks.
SOURCE_LADDER = ["399+ba[ext=m4a]/bv*[height<=1080][vcodec^=av01]+ba/bv*[height<=1080]+ba/b[ext=mp4]/b",
                 "270+ba[ext=m4a]/270+ba", "137+ba[ext=m4a]/137+ba", "614+ba[ext=m4a]/614+ba"]
import model_router as _MR   # noqa: E402,F401  (fills the AI settings)
import ai_director as _AD   # noqa: E402  (one source for the duration rules: MIN_CLIP_S 35, target 38-50, MAX_CLIP_S 58; templates override them, singing keeps 40 s - 2 min)
MIN_DUR, MAX_DUR, GOOD_LO, GOOD_HI = _AD.MIN_CLIP_S, _AD.MAX_CLIP_S, _AD.TARGET_MIN_S, _AD.TARGET_MAX_S
RENDER_LOCK = contextlib.nullcontext()   # app.py sets this to its V2_RENDER_LOCK so manual and auto renders never overlap


def _noop(pct, msg=""):
    pass


def _tail(text: str, n: int = 300) -> str:
    return (text or "")[-n:]


def _redact(text: str) -> str:
    key = os.environ.get("AI_API_KEY", "")
    return text.replace(key, "***") if key and len(key) > 6 else text


class Ctx:
    def __init__(self, progress, log):
        self.progress = progress or _noop
        self.log = lambda m: (log or print)(_redact(str(m)))
        self.warnings: list[str] = []

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)
        self.log("PERINGATAN: " + msg)


def _sub(pct0, pct1, progress):
    return lambda p, m="": progress(pct0 + (pct1 - pct0) * max(0, min(100, p)) / 100.0, m)


# --------------------------------------------------------------------------------------------- source / import
def youtube_id(text: str) -> str:
    text = text.strip()
    if re.fullmatch(r"[A-Za-z0-9_-]{6,20}", text):
        return text
    u = urllib.parse.urlparse(text)
    host = u.netloc.lower().split(":")[0]
    vid = ""
    if host.endswith("youtu.be"):
        vid = u.path.strip("/").split("/")[0]
    elif host.endswith("youtube.com"):
        vid = urllib.parse.parse_qs(u.query).get("v", [""])[0]
        if not vid and u.path.startswith(("/shorts/", "/live/", "/embed/")):
            vid = u.path.split("/")[2]
    if not re.fullmatch(r"[A-Za-z0-9_-]{6,20}", vid or ""):
        raise ValueError("Masukkan URL YouTube yang valid atau ID sumber yang sudah ada.")
    return vid


def _probe_duration(path: Path) -> float:
    try:
        out = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
                                      text=True, timeout=60)
        return float(json.loads(out)["format"]["duration"])
    except Exception:  # noqa: BLE001
        return 0.0


def _source_ok(src: Path, info_path: Path) -> bool:
    if not src.is_file() or src.stat().st_size < 1_000_000:
        return False
    dur = _probe_duration(src)
    if dur <= 0:
        return False
    try:
        want = float(json.loads(info_path.read_text(encoding="utf-8")).get("duration") or 0)
    except Exception:  # noqa: BLE001
        want = 0
    return not want or abs(dur - want) <= 3.0


def _run_logged(cmd: list[str], ctx: Ctx, progress=None, timeout: int = 7200) -> tuple[int, str]:
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    last = ""
    t0 = time.time()
    assert proc.stdout is not None
    for line in proc.stdout:
        last = (last + line)[-4000:]
        m = re.search(r"(\d+(?:\.\d+)?)%", line)
        if m and progress:
            progress(float(m.group(1)), line.strip()[:110])
        if time.time() - t0 > timeout:
            proc.kill()
            break
    return proc.wait(), last


@contextlib.contextmanager
def source_lock(vid: str, timeout_s: float = 7200.0):
    """One download / transcript per source at a time (two generate jobs for the same video no longer queue behind each other on the GPU lock, so they could
    otherwise write the same files together).  A lock file next to the source; a lock older than 2 h is considered dead."""
    d = HERE / "sources" / re.sub(r"[^A-Za-z0-9_-]", "", vid)
    d.mkdir(parents=True, exist_ok=True)
    lf = d / ".fetch.lock"
    t0 = time.time()
    while True:
        try:
            fd = os.open(str(lf), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            break
        except FileExistsError:
            try:
                if time.time() - lf.stat().st_mtime > timeout_s:
                    lf.unlink(missing_ok=True)
                    continue
            except OSError:
                pass
            if time.time() - t0 > timeout_s:
                raise RuntimeError(f"sumber {vid} masih dikunci proses lain (unduhan lain berjalan)")
            time.sleep(2.0)
    try:
        yield
    finally:
        try:
            lf.unlink(missing_ok=True)
        except OSError:
            pass


def ensure_source(vid: str, url: str, ctx: Ctx, progress) -> Path:
    sdir = HERE / "sources" / vid
    sdir.mkdir(parents=True, exist_ok=True)
    src, info = sdir / "source.mp4", sdir / "source.info.json"
    if _source_ok(src, info):
        ctx.log(f"Sumber sudah ada, dilewati: {src}")
        progress(100, "Sumber sudah ada")
        return sdir
    dl = shutil.which("yt-dlp.exe") or shutil.which("yt-dlp")
    if not dl:
        raise RuntimeError("yt-dlp tidak ditemukan. Jalankan: pip install -U yt-dlp")
    if not url.startswith("http"):
        raise RuntimeError(f"Sumber {vid} belum ada di clipper/sources dan tidak ada URL untuk mengunduhnya.")
    last_err = ""
    for fmt in SOURCE_LADDER:
        for attempt in range(3):            # resume (-c) on 403 / network errors, same format
            ctx.log(f"yt-dlp format {fmt.split('/')[0]} percobaan {attempt + 1}")
            part = sdir / "source.mp4"
            cmd = [dl, "--no-playlist", "-f", fmt, "-N", "4", "--retries", "20", "--fragment-retries", "20", "-c",
                   "--write-info-json", "--merge-output-format", "mp4", "-o", str(sdir / "source.%(ext)s"), url]
            code, tail = _run_logged(cmd, ctx, progress)
            last_err = tail
            if code == 0 and _source_ok(part, info):
                break
            if "requested format is not available" in tail.lower() or "format is not available" in tail.lower():
                break                       # next rung of the ladder
            time.sleep(3)
        if _source_ok(sdir / "source.mp4", info):
            break
        # a partial/corrupt file must not be mistaken for a source on the next rung
        bad = sdir / "source.mp4"
        if bad.is_file() and not _source_ok(bad, info):
            bad.unlink()
    if not _source_ok(sdir / "source.mp4", info):
        raise RuntimeError("Unduhan YouTube gagal di semua format: " + _tail(_redact(last_err), 200))
    ctx.log(f"Sumber diunduh: {_probe_duration(sdir / 'source.mp4'):.0f} detik")
    return sdir


def _import_app_helpers():
    """The VTT parser."""
    import importlib
    return importlib.import_module("vtt")


def ensure_transcript(sdir: Path, url: str, ctx: Ctx, progress) -> Path:
    out = sdir / "transcript-segments.json"
    if out.is_file() and out.stat().st_size > 200:
        ctx.log("Transkrip sudah ada, dilewati.")
        progress(100, "Transkrip sudah ada")
        return out
    progress(5, "Mencari subtitle Indonesia YouTube…")
    vtts = list(sdir.glob("source*.vtt"))
    dl = shutil.which("yt-dlp.exe") or shutil.which("yt-dlp")
    if not vtts and dl and url.startswith("http"):
        _run_logged([dl, "--skip-download", "--no-playlist", "--write-auto-subs", "--write-subs", "--sub-langs", f"{LANG},{LANG}-orig,{LANG}-ID",
                     "--sub-format", "vtt", "-o", str(sdir / "source.%(ext)s"), url], ctx, timeout=300)
        vtts = list(sdir.glob("source*.vtt"))
    if vtts:
        try:
            segs = _import_app_helpers()._parse_vtt(vtts[0])
            if len(segs) >= 20:
                out.write_text(json.dumps(segs, ensure_ascii=False), encoding="utf-8")
                ctx.log(f"Memakai subtitle YouTube: {len(segs)} cue")
                progress(100, "Subtitle YouTube dipakai")
                return out
        except Exception as exc:  # noqa: BLE001
            ctx.warn(f"Subtitle YouTube tidak terbaca ({type(exc).__name__}); pakai Whisper.")
    from faster_whisper import WhisperModel
    device, ct = "cpu", "int8"
    try:
        import ctranslate2
        if ctranslate2.get_cuda_device_count() > 0:
            device, ct = "cuda", "float16"
    except Exception:  # noqa: BLE001
        pass
    ctx.log(f"Whisper large-v3 ({device}) — bisa lama untuk video panjang")
    progress(8, f"Memuat Whisper large-v3 ({device})…")
    model = WhisperModel("large-v3", device=device, compute_type=ct)
    src = sdir / "source.mp4"
    dur = _probe_duration(src) or 1.0
    segments, info = model.transcribe(str(src), language=None if LANG == "auto" else LANG, word_timestamps=True, vad_filter=True)
    items = []
    for i, s in enumerate(segments):
        it = {"start": s.start, "end": s.end, "text": s.text.strip()}
        if s.words:
            it["words"] = [{"start": w.start, "end": w.end, "text": w.word, "probability": w.probability} for w in s.words]
        items.append(it)
        if i % 40 == 0:
            progress(8 + 90 * min(1.0, s.end / dur), f"Transkrip {s.end:.0f}/{dur:.0f} detik")
    out.write_text(json.dumps({"model": "large-v3", "language": info.language, "segments": items, "source": src.name},
                              ensure_ascii=False), encoding="utf-8")
    return out


# --------------------------------------------------------------------------------------------- selection
SAFETY_SYSTEM = (
    "Kamu reviewer konten untuk Shorts yang akan dipublikasikan ke penonton umum (semua umur, merek/brand-safe). "
    "Baca transkrip klip dan putuskan apakah AMAN untuk audiens umum. TIDAK AMAN jika klip berisi: konten seksual atau "
    "innuendo eksplisit; kematian/tragedi/duka/penyakit parah yang dijadikan bahan; olok-olok yang kejam atau merendahkan orang "
    "nyata (bullying, body shaming, SARA, ujaran kebencian); kekerasan, narkoba, judi; politik partisan. Humor biasa, "
    "roasting ringan antar teman yang jelas bercanda, dan kata kasar ringan seperti 'bego' TIDAK otomatis tidak aman. "
    "Jawab JSON: {\"safe\":bool,\"category\":\"ok|sexual|tragic|mean_spirited|hate|violence|drugs_gambling|political|other\","
    "\"reason\":\"1 kalimat Indonesia\",\"quote\":\"kutipan pendek yang jadi dasar, atau kosong\"}")


def judge_safety(cand: dict, words: list[dict], sid: str) -> dict:
    import ai_director as ad
    cw = ad.clip_words(words, cand["source_start"], cand["source_end"])
    text = " ".join(w["t"] for w in cw)[:3500]
    try:
        res, meta = ad.llm_json("safety", SAFETY_SYSTEM, f"Judul usulan: {cand.get('title', '')}\nTranskrip klip:\n{text}",
                                source_id=sid, max_tokens=800, temperature=0.0)
        safe = bool(res.get("safe", False))
        return {"safe": safe, "category": str(res.get("category", "ok" if safe else "other")),
                "reason": str(res.get("reason", ""))[:240], "quote": str(res.get("quote", ""))[:160],
                "cost": meta.get("cost")}
    except Exception as exc:  # noqa: BLE001
        # fail closed: an unjudged clip is not auto-picked
        return {"safe": False, "category": "unjudged", "reason": f"Penilaian keamanan gagal ({exc}); tidak dipilih otomatis.",
                "quote": "", "cost": None}


def _overlap(a: dict, b: dict) -> float:
    lo, hi = max(a["source_start"], b["source_start"]), min(a["source_end"], b["source_end"])
    return max(0.0, hi - lo) / max(1e-6, min(a["source_end"] - a["source_start"], b["source_end"] - b["source_start"]))


def max_duration(c: dict, template=None) -> float:
    """58 s (template ending.max_clip_s), or up to 120 s for a moment that contains singing (the song runs to its end, see singing.py)."""
    return _AD.duration_rules(template, c)["max"]


def min_duration(c: dict, template=None) -> float:
    """35 s (template director.min_clip_s), or 40 s for a moment that contains singing (see singing.py)."""
    return _AD.duration_rules(template, c)["min"]


def apply_min_duration(cands: list[dict], words: list[dict], sid: str, dur: float, ctx, template=None, force_locked: bool = False) -> list[dict]:
    """Every talking moment under the minimum is extended to its topic boundary (the end first, then the start while it is the same topic) or marked
    unrenderable (`_min_dur_reason`, nothing is padded).  Returns the dropped ones as skipped rows.  The candidates are replaced in place (same list object)."""
    kept, dropped = _AD.extend_candidates(cands, words, sid, template, duration=dur, force_locked=force_locked, log=ctx.log)
    cands[:] = kept
    for d in dropped:
        ctx.log(f"Dibuang {d['id']}: {d['reason']}")
    return [{"id": d["id"], "title": d.get("title"), "reason": d["reason"]} for d in dropped]


def apply_singing(cands: list[dict], sdir: Path, words: list[dict], dur: float, ctx) -> None:
    """A clip that ends inside a song runs to the end of the song (+ the reaction, >= 40 s, <= 120 s); the end becomes deliberate (range_locked)."""
    try:
        import singing
    except Exception:  # noqa: BLE001
        return
    for k, c in enumerate(cands, 1):
        ctx.log(f"cek ada nyanyian di momen {k}/{len(cands)}")
        try:
            info = singing.adjust_candidate(c, sdir, words, dur)
        except Exception as exc:  # noqa: BLE001 - detection is a bonus: a failure leaves the Director's range as it was
            ctx.warn(f"deteksi nyanyi {c.get('id')}: {type(exc).__name__}")
            continue
        if info:
            ctx.log(f"nyanyi di {c['id']}: {[(x['s'], x['e']) for x in info['spans']]}" + (f" | akhir {info['old_end']:.1f} -> {info['new_end']:.1f}: {info['reason']}" if info["new_end"] > info["old_end"] + 0.05 else ""))


def select_moments(cands: list[dict], words: list[dict], sid: str, n: int, ctx: Ctx, template=None) -> tuple[list[dict], list[dict]]:
    """Top-N non-overlapping, SFW moments. Returns (picked, skipped-with-reason)."""
    ranked = sorted(cands, key=lambda c: -float(c.get("score", 0)))
    picked, skipped = [], []
    pool = []
    for c in ranked:
        dur = c["source_end"] - c["source_start"]
        rules = _AD.duration_rules(template, c)
        min_d, max_d = rules["min"], rules["max"]
        if not (min_d <= dur <= max_d):
            skipped.append({"id": c["id"], "title": c.get("title"), "reason": c.get("_min_dur_reason") if dur < min_d and c.get("_min_dur_reason") else f"durasi {dur:.0f} dtk di luar {min_d:.0f}-{max_d:.0f} dtk"})
            continue
        w = (c.get("ai") or {}).get("watch") or {}
        try:
            verdict = float(w.get("verdict")) if w.get("verdict") is not None else None
        except (TypeError, ValueError):
            verdict = None
        if verdict is not None and verdict <= 2:
            skipped.append({"id": c["id"], "title": c.get("title"), "reason": f"AI menonton klip: verdict {verdict:g}/5 (lemah)"})
            continue
        if any(_overlap(c, p) > 0.1 for p in pool):
            skipped.append({"id": c["id"], "title": c.get("title"), "reason": "tumpang tindih dengan kandidat yang lebih tinggi"})
            continue
        pool.append(c)
    # prefer the 38-50 s target band slightly when scores are close (a template may move the band)
    def _band(c):
        r_ = _AD.duration_rules(template, c)
        return r_["target_min"] <= c["source_end"] - c["source_start"] <= r_["target_max"]
    pool.sort(key=lambda c: -(float(c.get("score", 0)) + (2.0 if _band(c) else 0.0)))
    checks = pool[: max(n * 3 + 2, 6)]
    with cf.ThreadPoolExecutor(max_workers=3) as ex:
        judged = list(ex.map(lambda c: judge_safety(c, words, sid), checks))
    for c, j in zip(checks, judged):
        c["_safety"] = j
        if len(picked) >= n:
            break
        if j["safe"]:
            picked.append(c)
        else:
            skipped.append({"id": c["id"], "title": c.get("title"), "reason": f"tidak aman untuk audiens umum ({j['category']}): {j['reason']}"})
            ctx.log(f"Dilewati {c['id']}: {j['category']} - {j['reason']}")
    return picked, skipped


# --------------------------------------------------------------------------------------------- render helpers
def _plan_for_v2(plan: dict | None) -> dict:
    """ai_director zoom strength is additive (0.05-0.15); render_clip_v2 expects a multiplier (1.12)."""
    out = {k: v for k, v in (plan or {}).items() if not str(k).startswith("_")}
    zooms = []
    for z in out.get("zoom_points") or []:
        if isinstance(z, dict):
            try:
                st = float(z.get("strength", 0.12))
            except (TypeError, ValueError):
                st = 0.12
            zooms.append({**z, "strength": round(1.0 + st, 3) if st < 1.0 else st})
    if "zoom_points" in out:
        out["zoom_points"] = zooms
    return out


def _laugh_marks(sdir: Path, start: float, end: float) -> list[float]:
    """Laughter tokens only exist in YouTube captions ([tertawa] etc.); Whisper transcripts give none."""
    try:
        data = json.loads((sdir / "transcript-segments.json").read_text(encoding="utf-8"))
        segs = data.get("segments", []) if isinstance(data, dict) else data
        marks = []
        for s in segs:
            if re.search(r"[\[\(]\s*(tertawa|tawa|laugh|ketawa)", str(s.get("text", "")), re.I) and start <= float(s["start"]) <= end:
                marks.append(round(float(s["start"]) - start, 3))
        return sorted(set(marks))
    except Exception:  # noqa: BLE001
        return []


def _renderer(pipeline):
    fn = getattr(pipeline, "render_clip_auto", None) or pipeline.render_clip_v2
    return fn, set(inspect.signature(fn).parameters)


def tail_safety_checker(sid: str):
    """SFW check (AI) of the text that tail_extend adds after the punchline; fail closed (no tail)."""
    def check(text: str) -> dict:
        import ai_director as ad
        try:
            res, _meta = ad.llm_json("safety", SAFETY_SYSTEM, f"Potongan lanjutan di akhir klip (setelah punchline): " + chr(10) + f"{text[:1500]}",
                                     source_id=sid, max_tokens=500, temperature=0.0)
            return {"safe": bool(res.get("safe", False)), "reason": str(res.get("reason", ""))[:160]}
        except Exception as exc:  # noqa: BLE001
            return {"safe": False, "reason": f"tidak terverifikasi: {exc}"}
    return check


def render_once(*, pipeline, project: dict, cand: dict, words: list[dict], plan: dict, opts: dict, slug: str,
                laugh: list[float], log, tail_checker=None) -> dict:
    fn, params = _renderer(pipeline)
    cand = dict(cand, v2={**(cand.get("v2") or {}), **PARITY_OPTIONS, **opts})
    kwargs = {}
    hints_fn = getattr(pipeline, "v2_auto_hints", None)
    if callable(hints_fn):
        try:
            hints = hints_fn(project, cand, words, (ROOT / project["source_path"]).resolve(), plan, log) or {}
            cand["v2"].update(hints.get("options") or {})
            kwargs.update(hints.get("kwargs") or {})
        except Exception as exc:  # noqa: BLE001
            log(f"v2_auto_hints gagal ({type(exc).__name__}); lanjut tanpa.")
    call = dict(out_name=slug, laugh_marks=laugh, edit_plan=_plan_for_v2(plan), log=log, tail_checker=tail_checker)
    call.update({k: v for k, v in kwargs.items() if k in params})
    call = {k: v for k, v in call.items() if k in params}
    with RENDER_LOCK:
        return fn(project, cand, words, ROOT, **call)


def _proxy(video: Path, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(video), "-vf", "scale=540:960,fps=25",
                    "-c:v", "libx264", "-crf", "29", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "64k",
                    "-movflags", "+faststart", str(out)], check=True, timeout=600)
    return out


def run_qa(video: Path, ass: Path | None, outdir: Path, ctx: Ctx, sfx_expect: int | None = None, sfx_pinned: int | None = None, max_dur: float | None = None) -> dict | None:
    script = HERE / "clip_qa.py"
    if not script.is_file():
        ctx.warn("clip_qa.py tidak ada; QA objektif dilewati.")
        return None
    cmd = [sys.executable, str(script), str(video), "--out", str(outdir), "--no-ai"]
    if sfx_expect is not None:
        cmd += ["--sfx-expect", str(int(sfx_expect))]
    if sfx_pinned is not None:
        cmd += ["--sfx-pinned", str(int(sfx_pinned))]
    if ass and ass.is_file():
        cmd += ["--ass", str(ass)]
    if max_dur:
        cmd += ["--max-dur", str(float(max_dur))]
    proc = subprocess.run(cmd, cwd=str(HERE), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1500)
    rp = outdir / "qa_report.json"
    if not rp.is_file():
        ctx.warn("clip_qa.py tidak menghasilkan laporan: " + _tail(proc.stderr or proc.stdout, 200))
        return None
    return json.loads(rp.read_text(encoding="utf-8"))


def run_blink(video: Path, ass: Path | None, outdir: Path, ctx: Ctx) -> dict | None:
    script = HERE / "blink_check.py"
    if not script.is_file():
        return None
    outdir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(script), str(video), "--out", str(outdir), "--tag", "blink"]
    if ass and ass.is_file():
        cmd += ["--ass", str(ass)]
    try:
        subprocess.run(cmd, cwd=str(HERE), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
        rp = outdir / "blink_blink.json"
        return json.loads(rp.read_text(encoding="utf-8")) if rp.is_file() else None
    except Exception as exc:  # noqa: BLE001
        ctx.warn(f"blink_check gagal ({type(exc).__name__}).")
        return None


def derive_fixes(qa: dict | None, opts: dict, plan: dict) -> tuple[dict, dict, list[str], list[str]]:
    """Objective failures -> render options / plan changes through clip_qa's fix_hints. Returns (opts, plan, applied, unfixable)."""
    opts, plan = dict(opts), json.loads(json.dumps(plan))
    applied, unfixable = [], []
    if not qa:
        return opts, plan, applied, unfixable
    h = qa.get("fix_hints") or {}
    failed = list(h.get("failed_gates") or [])
    for g in failed:
        if g in ("caption.safe_zone", "caption.face_overlap"):
            px = float(h.get("caption_move_up_px") or 120)
            y = float(opts.get("caption_y", 0.65))
            if y > 0.52:
                opts["caption_y"] = round(max(0.5, y - px / 1920.0), 3)
                applied.append(f"{g}: caption_y {y:.2f} -> {opts['caption_y']:.2f}")
                continue
            unfixable.append(g)
        elif g == "audio.lufs" and h.get("loudness_offset_db") is not None:
            t = float(opts.get("target_lufs", -14.0)) + max(-6.0, min(6.0, float(h["loudness_offset_db"])))
            opts["target_lufs"] = round(max(-16.0, min(-12.0, t)), 1)
            applied.append(f"{g}: target_lufs -> {opts['target_lufs']}")
        elif g == "audio.true_peak":
            opts["true_peak"] = round(float(opts.get("true_peak", -1.5)) - 0.7, 1)
            applied.append(f"{g}: true_peak -> {opts['true_peak']}")
        elif g == "container.size":
            opts["crf"] = int(opts.get("crf", 16)) + 3                       # only reachable for a truly huge file (clip_qa bound 250 MB); no size loop any more
            applied.append(f"{g}: crf -> {opts['crf']}")
        elif g in ("sfx.audible", "sfx.too_loud"):
            step = 1.5 if g == "sfx.audible" else -3.0
            opts["sfx_boost_db"] = round(max(-6.0, min(3.0, float(opts.get("sfx_boost_db", 0.0)) + step)), 1)
            applied.append(f"{g}: sfx_boost_db -> {opts['sfx_boost_db']}")
        elif g == "vfx.visible":
            # VFX wajib: a hidden effect gets one intensity step more (pipeline: plan["vfx_boost"][preset], cap 3), never removed
            hid = [str(x) for x in (h.get("vfx_boost_presets") or [])]
            if hid:
                vb = dict(plan.get("vfx_boost") or {})
                for pid_ in hid:
                    vb[pid_] = min(2, int(vb.get(pid_, 0)) + 1)
                plan["vfx_boost"] = vb
                applied.append(f"{g}: intensitas +1 untuk {sorted(set(hid))}")
            else:
                unfixable.append(g)
        elif g == "vfx.flash_safety":
            vb = dict(plan.get("vfx_boost") or {})
            if int(vb.get("impact_flash", 0)) > -2:
                vb["impact_flash"] = int(vb.get("impact_flash", 0)) - 1     # a weaker flash first, never the effect itself
                plan["vfx_boost"] = vb
                applied.append(f"{g}: impact_flash intensitas {vb['impact_flash']:+d}")
            else:
                unfixable.append(g)
        elif g == "title.contrast":
            opts["hook_panel"] = {"mode": "always", "opacity": 0.6, "pad": 26, "radius": 30, "edge_thr": 0.10, "min_contrast": 4.5}
            applied.append(f"{g}: title panel forced on")
        elif g == "audio.speech_cut_end":
            opts["end_min_after_word_s"] = round(float(opts.get("end_min_after_word_s", 0.25)) + 0.2, 2)
            applied.append(f"{g}: end_min_after_word_s -> {opts['end_min_after_word_s']}")
        elif g == "hook.title_audio_match":
            # the title says words the viewer does not hear first (or a word is cut): an AI title becomes the director's hook built from the line heard first.
            # An owner title is never changed (the gate only warns for it).
            op_ = plan.get("opening") or {}
            alt = next((x for x in (plan.get("director") or {}).get("hooks", []) if x.get("consistent") and x.get("angle") == "kutipan_kuat"), None)                 or next((x for x in (plan.get("director") or {}).get("hooks", []) if x.get("consistent")), None)
            if op_.get("title_source") == "ai" and alt and str(alt["text"]).upper() != str(plan.get("hook_title") or "").upper():
                applied.append(f"{g}: judul {plan.get('hook_title')!r} -> {alt['text']!r} (dari kalimat pertama yang terdengar)")
                plan["hook_title"] = alt["text"]
                if isinstance(op_, dict):
                    op_["title"] = alt["text"]
            else:
                unfixable.append(g)
        elif g == "hook.dead_intro" and h.get("trim_leading_silence_s") and plan.get("start_s") is not None and not plan.get("range_locked"):
            plan["start_s"] = round(float(plan["start_s"]) + min(1.5, float(h["trim_leading_silence_s"])), 2)
            applied.append(f"{g}: start_s +{h['trim_leading_silence_s']} s")
        else:
            unfixable.append(g)
    return opts, plan, applied, unfixable


def _sfx_key(x: dict) -> tuple:
    return (round(float(x.get("t", 0.0)), 2), str(x.get("kind")))


def guard_plan_sfx(prev: dict, new: dict, log=None) -> dict:
    """P0.1: the SFX list of a patched plan may lose NON-pinned events only when the patch said so (apply_plan_patch logs why), never a pinned
    one, and never everything.  Anything else is put back from the previous plan."""
    ps, ns = list(prev.get("sfx") or []), list(new.get("sfx") or [])
    have = {_sfx_key(x) for x in ns}
    lost_pinned = [x for x in ps if x.get("pinned") and _sfx_key(x) not in have]
    out = dict(new)
    if ps and not ns:
        out["sfx"] = ps
        (log or print)(f"SFX guard: the patch emptied the SFX list ({len(ps)} events); the previous list is kept")
    elif lost_pinned:
        out["sfx"] = sorted(ns + lost_pinned, key=lambda x: float(x["t"]))
        (log or print)(f"SFX guard: {len(lost_pinned)} pinned event(s) restored after the patch: {[(x['t'], x['kind']) for x in lost_pinned]}")
    return out


def _vfx_key(x: dict) -> tuple:
    return (round(float(x.get("t", 0.0)), 2), str(x.get("preset")))


def guard_plan_vfx(prev: dict, new: dict, log=None) -> dict:
    """VFX wajib: a patched plan never loses its effects.  The fix loop / apply_plan_patch re-validated whole plans before and emptied the SFX list that way (render -fix1 of the
    Balmond clip), the VFX list had no guard at all.  Merge per field: a missing / emptied `vfx` list is restored from the previous plan, and pinned effects always come back."""
    pv, nv = list(prev.get("vfx") or []), list(new.get("vfx") or [])
    have = {_vfx_key(x) for x in nv}
    lost_pinned = [x for x in pv if x.get("pinned") and _vfx_key(x) not in have]
    out = dict(new)
    if pv and not nv:
        out["vfx"] = pv
        (log or print)(f"VFX guard: the patch emptied the VFX list ({len(pv)} effects); the previous list is kept")
    elif lost_pinned:
        out["vfx"] = sorted(nv + lost_pinned, key=lambda x: float(x["t"]))
        (log or print)(f"VFX guard: {len(lost_pinned)} pinned effect(s) restored after the patch: {[(x['t'], x['preset']) for x in lost_pinned]}")
    for k in ("beats", "vfx_boost"):                   # the beat sheet and the intensity corrections ride along unchanged unless the patch set them
        if k in prev and k not in new:
            out[k] = prev[k]
    return out


def vfx_guard(plan: dict, result: dict) -> list[str]:
    """VFX wajib assertion after every render: a render with a VFX pack that ends with zero effects, or fewer than the pinned ones of its plan, is a violation."""
    rep = result.get("vfx_report")
    if rep is None:
        return []                                      # no pack on this template: nothing promised
    n = int(rep.get("n_items") or 0)
    pinned_plan = sum(1 for x in (plan.get("vfx") or []) if x.get("pinned"))
    viol = []
    if n == 0:
        viol.append("the render has a VFX pack but zero effects")
    elif n < pinned_plan:
        viol.append(f"pinned VFX missing in the render: plan {pinned_plan}, rendered {n}")
    return viol


def sfx_guard(plan: dict, result: dict) -> list[str]:
    """P0.1 assertion after every render: final SFX events >= pinned events, and not zero when the plan has events.  Returns the violations."""
    rep = result.get("sfx_report") or {}
    events = rep.get("events") or []
    items = plan.get("sfx") or []
    pinned_plan = sum(1 for x in items if x.get("pinned"))
    pinned_final = sum(1 for e in events if e.get("pinned"))
    viol = []
    if pinned_plan and pinned_final < pinned_plan:
        viol.append(f"pinned SFX missing in the render: plan {pinned_plan}, rendered {pinned_final}")
    expected = rep.get("plan_sfx", len(items))
    if expected and not events:
        viol.append(f"the plan has {expected} SFX events but the render has none")
    if len(events) < pinned_plan:
        viol.append(f"final events {len(events)} < pinned {pinned_plan}")
    return viol


def _qa_counts(qa: dict | None) -> tuple[int, int]:
    if not qa:
        return 99, 99
    return int(qa.get("n_fail", 0)), int(qa.get("n_warn", 0))


def _score(entry: dict) -> tuple:
    f, w = _qa_counts(entry.get("qa"))
    blink_high = int((entry.get("blink") or {}).get("high", 0))
    rev = entry.get("review") or {}
    rev_high = sum(1 for i in rev.get("issues", []) if i.get("severity") in ("high", "med"))
    return (f, blink_high + rev_high, w)


def uncertain_words(changes: list[dict]) -> list[dict]:
    return [c for c in changes if c.get("status") == "rejected" and c.get("old")]


def speaker_notes(result: dict, pipeline) -> dict:
    notes = {"multi_face_shots": [], "blur_fill_shots": [], "max_upscale_x": None}
    try:
        framing = result.get("framing") or {}
        info = result.get("crop_info") or {}
        ups = []
        for shot, face in (framing.items() if isinstance(framing, dict) else enumerate(framing)):
            if face is None:
                notes["blur_fill_shots"].append(int(shot))
                continue
            if face.get("fallback"):
                notes.setdefault("fallback_shots", []).append({"shot": int(shot), "how": face["fallback"], "conf": face.get("conf")})
            elif face.get("conf") is not None and float(face["conf"]) < 0.6 and int(face.get("faces_in_shot", 1) or 1) >= 2:
                notes.setdefault("low_conf_shots", []).append({"shot": int(shot), "conf": face.get("conf")})
            elif face.get("conf") is None and int(face.get("faces_in_shot", 1) or 1) >= 3 and not face.get("static"):
                notes["multi_face_shots"].append(int(shot))
            try:
                cw, ch, _x, _y = pipeline.v2_crop_window(face, info, float(result["options"]["target_face_ratio"]))
                ups.append(1920.0 / ch)
            except Exception:  # noqa: BLE001
                pass
        if ups:
            notes["max_upscale_x"] = round(max(ups), 2)
    except Exception:  # noqa: BLE001
        pass
    return notes


# --------------------------------------------------------------------------------------------- start trim (P0.2)
def _vtt_word_at(words_all: list[dict], t: float) -> str | None:
    """The transcript word that contains t, else the next one (a hint for start_trim: VTT only LOCATES the word, the energy decides the cut)."""
    for w in words_all:
        if w["s"] - 0.05 <= t < w["e"]:
            return str(w["t"])
    nxt = next((w for w in words_all if w["s"] >= t), None)
    return str(nxt["t"]) if nxt else None


def _move_sfx_out(plan: dict, lo: float, hi: float | None, why: str, stage: str) -> int:
    """Non-pinned SFX outside [lo, hi] (source seconds) go to plan['sfx_rejected'] with the reason (the renderer joins them to the report's `dropped`), never silently."""
    keep, out = [], list(plan.get("sfx_rejected") or [])
    n = 0
    for f in plan.get("sfx") or []:
        t = float(f.get("t", 0.0))
        if not f.get("pinned") and (t < lo or (hi is not None and t > hi)):
            out.append({"anchor": round(t, 2), "kind": f.get("kind"), "why": why, "pinned": False, "stage": stage})
            n += 1
        else:
            keep.append(f)
    if n:
        plan["sfx"], plan["sfx_rejected"] = keep, out
    return n


def _trim_range(cand: dict, *, source: Path, cdir: Path, words_all: list[dict], project: dict, locked: bool, render: bool, ctx, tag: str, rec: dict,
                start: bool = True, end: bool = True) -> tuple[dict, dict | None]:
    """start_trim BEFORE the hook / plan exist: the clip starts on the first sentence (onset - 0.08 s) and a locked range keeps tail room for the end sting.
    start=False: only the tail room (Director v2: its apply_opening picks the start from the opening line).  Returns (cand, end_room-or-None).  Never raises."""
    import ai_director as ad
    import start_trim as ST
    log = lambda m: ctx.log(f"[{tag}] {m}")  # noqa: E731
    er = None
    try:
        s0, e0 = float(cand["source_start"]), float(cand["source_end"])
        pinned_t = [float(x["t"]) for x in cand.get("pinned_sfx") or [] if "t" in x]
        prompt = str(project.get("title", ""))[:120]
        if start:
            sp = ST.refine_start(source, s0, hint=cand.get("first_word_hint"), locked=locked, range_start=s0, range_end=e0,
                                 vtt_words=ad.clip_words(words_all, s0 - 4, s0 + 3), cache_dir=cdir, device=None if render else "cpu",
                                 prompt=prompt, pinned_t=pinned_t, log=log)
            if abs(sp.start_s - s0) > 0.005:
                cand = dict(cand, source_start=sp.start_s, range_start_req=s0)
            rec["start_trim"], rec["source_start"] = sp.as_dict(), cand["source_start"]
        if locked and end:
            er = ST.refine_end(source, e0, locked=True, cache_dir=cdir, device=None if render else "cpu", prompt=prompt, log=log)
            if abs(er.end_s - e0) > 0.005:
                cand = dict(cand, source_end=er.end_s)
            rec["end_room"], rec["source_end"] = er.as_dict(), cand["source_end"]
    except Exception as exc:  # noqa: BLE001 - trimming is an improvement, never a reason to stop a clip
        log(f"start_trim dilewati ({type(exc).__name__}: {str(exc)[:100]})")
    return cand, (er.as_dict() if er is not None else None)


def plan_words_splice(words_all: list[dict], aligned: list[dict], lo: float, hi: float) -> list[dict]:
    """PURE.  The transcript words (`words_all`, ai_director shape {i, s, e, t}) with the ones whose centre lies in [lo, hi] replaced by the ALIGNED caption words of
    caption_asr (same keys + ts_src / ragu / reasons / p / ragu_timing), re-indexed.  The plan inputs, the Director, the external-plan validators and the render then read
    the SAME words for the clip range (P5 v3: plans were validated on YouTube-caption words, rendered on a re-ASR of a shifted range)."""
    keep_before = [dict(w) for w in words_all if (float(w["s"]) + float(w["e"])) / 2 < lo]
    keep_after = [dict(w) for w in words_all if (float(w["s"]) + float(w["e"])) / 2 > hi]
    mid = []
    for w in sorted(aligned or [], key=lambda x: (float(x["s"]), float(x["e"]))):
        if w.get("s") is None or not str(w.get("t", "")).strip():
            continue
        if not (lo <= (float(w["s"]) + float(w["e"])) / 2 <= hi):
            continue
        mid.append({"s": float(w["s"]), "e": float(w["e"]), "t": str(w["t"]).strip(), "ts_src": w.get("ts_src"), "ragu": bool(w.get("ragu")), "reasons": list(w.get("reasons") or []),
                    "p": w.get("p"), "ragu_timing": bool(w.get("ragu_timing")), "align_score": w.get("align_score")})
    out = keep_before + mid + keep_after
    for i, w in enumerate(out):
        w["i"] = i
    return out


def aligned_plan_words(source: Path, project: dict, cand: dict, words_all: list[dict], ctx, tag: str, *, pad: float = 1.6) -> tuple[list[dict], dict]:
    """The words the plan is made / validated on: caption_asr.words_for_range over the clip range +- `pad` (room for start_trim / end_room), spliced into the transcript words.
    Also stores a compact copy of the transcript words of the range on the candidate (`vtt_words`: the third vote of the ragu calibration).  Never raises: on any failure the
    transcript words stay and the record says why."""
    info: dict = {"source": "transcript"}
    try:
        import caption_asr as CA
        import glossary as G
        import pipeline
        s0, e0 = float(cand["source_start"]) - pad, float(cand["source_end"]) + pad
        vtt = [{"t": str(w["t"]), "s": float(w["s"]), "e": float(w["e"])} for w in words_all if s0 - 3.0 <= float(w["s"]) <= e0 + 3.0]
        cand["vtt_words"] = vtt
        g = G.load(pipeline.v8_source_id(project, source))
        res = CA.words_for_range(source, max(0.0, s0), e0, glossary=g, vtt_words=vtt, log=lambda m: ctx.log(f"[{tag}] {m}"))
        spliced = plan_words_splice(words_all, res["words"], max(0.0, s0), e0)
        info = {"source": "caption_asr", "served_from": (res.get("meta") or {}).get("served_from"), "n_words": len(res["words"]), "n_ragu": (res.get("report") or {}).get("n_ragu"),
                "range": [round(max(0.0, s0), 3), round(e0, 3)], "calibration": (res.get("report") or {}).get("calibration")}
        ctx.log(f"[{tag}] plan words: {info['n_words']} aligned caption words ({info['n_ragu']} ragu) from {info['served_from']}")
        return spliced, info
    except Exception as exc:  # noqa: BLE001 - the plan then reads the transcript words, and the record says so
        info = {"source": "transcript", "error": f"{type(exc).__name__}: {str(exc)[:140]}"}
        ctx.warn(f"[{tag}] plan words: aligned caption words unavailable ({info['error']}), the transcript words are used")
        return words_all, info


# --------------------------------------------------------------------------------------------- Director v2 (P1 stage C)
DIRECTOR_MODES = ("auto", "v1", "v2")
VFX_PACKS = ("off", "clean", "hype", "komik", "cinematic")
_FX_VFX_KEYS = ("t", "preset", "intensity", "beat_role", "beat_id", "dur", "heavy", "pinned", "word", "params", "mood", "combo_id")


STRUCTURES = ("story4", "auto", "off")


def apply_director_options(template, *, director: str | None = None, vfx_pack: str | None = None, structure: str | None = None):
    """CLI overrides on top of a template (`--director v1|v2|auto`, `--vfx-pack`, `--structure story4|auto|off` = director.structure of Story4).  Returns the template untouched for auto / None.
    director: "v1" / "v2" force `director.engine` (template None + v2 = the podcast template, template None + v1 = None).  vfx_pack: the pack the director's beat_fx
    plans with (the renderer gets the same name through candidate["v2"]["vfx_pack"]).  Raises ValueError for an unknown value."""
    mode = str(director or "auto").lower()
    if mode not in DIRECTOR_MODES:
        raise ValueError(f"--director harus salah satu dari {DIRECTOR_MODES}")
    pack = str(vfx_pack).lower() if vfx_pack else None
    if pack is not None and pack not in VFX_PACKS:
        raise ValueError(f"--vfx-pack harus salah satu dari {VFX_PACKS}")
    struct = str(structure).lower() if structure else None
    if struct is not None and struct not in STRUCTURES:
        raise ValueError(f"--structure harus salah satu dari {STRUCTURES}")
    if mode == "auto" and (pack is None or template is None) and struct is None:
        return template
    if template is None and mode == "v1":
        return None
    import copy
    import templates as T
    tpl = copy.deepcopy(template) if isinstance(template, dict) else T.load_template(template)
    if mode in ("v1", "v2"):
        tpl.setdefault("director", {})["engine"] = mode
    if pack:
        tpl["vfx"] = {**(tpl.get("vfx") or {}), "pack": pack, "enabled": pack != "off"}
    if struct:
        tpl.setdefault("director", {})["structure"] = struct
    return tpl


def _speakers_of(sid: str):
    """Diarization segments of a source for hook_engine.validate_beats (None when the source was never analysed).  Never raises."""
    try:
        import plan_store as PS
        return PS.speaker_segments(sid) or None
    except Exception:  # noqa: BLE001
        return None


def title_source_of(cand: dict) -> str:
    """"owner" when a person chose the title (typed it, edited it, --title), else "ai".  The hook gate is hard only for an AI title."""
    return str(cand.get("title_source") or ("owner" if cand.get("hook_title") else "ai"))


def _laugh_spans(sdir: Path, start: float, end: float) -> list[tuple[float, float]]:
    """Laugh spans in SOURCE seconds for beat_fx (caption laughter tokens only mark where a laugh starts: 1.5 s each)."""
    return [(round(start + m, 3), round(start + m + 1.5, 3)) for m in _laugh_marks(sdir, start, end)]


def _singing_spans(cand: dict) -> list[dict]:
    out = []
    for sp in cand.get("singing") or []:
        try:
            out.append({"s": float(sp["s"]), "e": float(sp["e"])})
        except (KeyError, TypeError, ValueError):
            continue
    return out


def adapt_director_doc(doc: dict, cs: float, ce: float, *, locked: bool, tpl: dict | None, words: list[dict]) -> dict | None:
    """The render uses another range than the one the stored document was made for (the owner locked it, moved a handle): redo the decision from the STORED
    rubric (no model call, hook_engine.recompute_decision) and move the opener positions with it.  Returns a new document, or None when the new first
    sentence was never scored (rule user_range_changed): the caller then asks the Director again."""
    import copy
    import hook_engine as H
    d = copy.deepcopy(doc)
    dec = H.recompute_decision(d, cs, ce, range_locked=locked, tpl=tpl, words=words)
    if dec.get("first_id") is None:
        return None
    first = next(o for o in d["openers"] if o["id"] == dec["first_id"])
    keep = []
    for o in d["openers"]:
        if o is first:
            o["position"] = "first"
        elif o["s"] < first["s"] - 0.05:
            o["position"] = "pre"
        elif o["e"] <= ce + 0.3:
            o["position"] = "inside"
        else:
            continue
        if o["position"] == "pre" and locked and o.get("eligible"):
            o["eligible"], o["ineligible_reason"] = False, "locked_range_pre: rentang dikunci, kalimat ada sebelum klip"
        keep.append(o)
    d["openers"] = keep
    d["decision"] = dec
    d["clip"].update(start_s=round(cs, 3), end_s=round(ce, 3), orig_start_s=round(cs, 3), range_locked=bool(locked))
    return d


def direct_from_doc(doc: dict, cand: dict, words: list[dict], hook: str | None, *, sid: str, template, duration: float | None, source_mp4, sdir,
                    laughs, title_source: str, allow_meme_sfx: bool, log, progress=None, story: dict | None = None) -> dict | None:
    """direct_clip without the opening model call: the document stored by the plan stage (what the owner saw on the Review page) is adapted to the render
    range (adapt_director_doc) and goes through apply_opening -> plan_edit(director=) -> validate_director, like ai_director.direct_clip.  Same result keys
    as direct_clip.  None = the stored rubric cannot judge this range (use direct_clip).  Raises on an invalid document (the caller falls back)."""
    import ai_director as ad
    import hook_engine as H
    import plan_store as PS
    tpl = ad._tpl(template)
    cs, ce = float(cand["source_start"]), float(cand["source_end"])
    locked = bool(cand.get("range_locked"))
    ww = [w for w in words if w["e"] >= cs - 20.0 and w["s"] <= ce + 20.0]
    d = adapt_director_doc(doc, cs, ce, locked=locked, tpl=tpl, words=ww)
    if d is None:
        return None
    ad._align_hooks(d, words)
    if story:                                          # Story4: the decision is the composer's teaser (rule story4), the rubric stays for the Review page
        d["decision"] = ad.story_decision(story, d)
        d["clip"]["start_s"] = d["decision"]["start_s"]
    cand_r, opening = ad.apply_opening(cand, d, words, sdir=sdir, source_mp4=source_mp4, template=template, title_source=title_source, log=log)
    cand_r["no_teaser"] = bool(cand.get("no_teaser"))
    if d["clip"]["range_locked"]:
        cand_r["range_locked"] = True
    owner = ad.pick_title(d, owner_title=hook) if hook else None
    title = owner or ad.pick_title(d)
    spk = PS.speaker_segments(sid) or None
    plan = ad.plan_edit(cand_r, words, title["text"] or None, duration=duration, source_id=sid, progress=progress or _noop, allow_meme_sfx=allow_meme_sfx,
                        template=template, director=d, speakers=spk, laughs=laughs or (), story=story)
    ps, pe = float(plan["start_s"]), float(plan["end_s"])
    d["clip"]["start_s"] = d["decision"]["start_s"] = round(ps, 3)
    d["clip"]["end_s"] = round(pe, 3)
    d["beats"] = plan.get("beats", [])
    d["fx"] = {"sfx": plan.get("sfx", []), "vfx": [{k: v for k, v in x.items() if k in _FX_VFX_KEYS} for x in plan.get("vfx", [])],
               "zoom_points": plan.get("zoom_points", []), "report": [x for x in plan.get("fx_report", []) if "beat_id" in x]}
    for x in plan.get("fx_report", []):
        if "beat_id" not in x:
            d["drops"].append({"what": x.get("what", "beat"), "why": x.get("why", "")})
    ww2 = [w for w in words if w["e"] >= ps - 20.0 and w["s"] <= pe + 20.0]
    errs = H.validate_director(d, ww2, {"tpl": tpl, "singing_spans": _singing_spans(cand)})
    if errs:
        raise RuntimeError("stored director document invalid for this range: " + "; ".join(errs[:3])[:300])
    dec = d["decision"]
    teaser = None
    if dec["mode"] == "teaser" and dec.get("teaser") and not cand_r["no_teaser"]:
        op = next((o for o in d["openers"] if o["id"] == dec["teaser"]["opener_id"]), {})
        dh = next((h for h in d["hooks"] if h.get("default")), {})
        teaser = {**dec["teaser"], "text": ((story or {}).get("teaser") or {}).get("text") or op.get("text"), "headline": dh.get("headline"), "emph": dh.get("emph") or []}
    pm = plan.get("_meta") or {}
    return {"engine": "v2", "ok": True, "fallback": False, "director": d, "plan": plan, "cand": cand_r, "opening": opening, "decision": dec, "teaser": teaser,
            "hooks": sorted(d["hooks"], key=lambda h: 0 if h.get("default") else 1), "title": title, "beats": d["beats"], "cost_usd": pm.get("cost"),
            "warnings": list((d.get("meta") or {}).get("warnings", [])), "error": None, "reason": None, "source": "stored",
            "story": ad.story_compact(story) if story else None}


# --------------------------------------------------------------------------------------------- Story4 (DESIGN_STORY4)
def story_seed_range(story: dict | None, cand: dict) -> tuple[float, float]:
    """The range the clip had BEFORE the composer widened it (the scan's seed): where a story that cannot be used falls back to."""
    seed = (story or {}).get("seed") or (cand.get("ai") or {}).get("seed")
    try:
        return float(seed[0]), float(seed[1])
    except (TypeError, ValueError, IndexError):
        return float(cand["source_start"]), float(cand["source_end"])


def compose_story_for(c: dict, *, words_all: list[dict], sid: str, tpl, dur: float, speakers=None, ctx, tag: str, hint_line: str = "") -> dict | None:
    """Story doc of one candidate, or None when the template says `structure: off` / engine v1.  Never raises (compose_story returns status fallback instead)."""
    import ai_director as ad
    if ad.engine_of(tpl) != "v2" or ad.story_cfg(tpl)["structure"] == "off":
        return None
    try:
        return ad.compose_story(c, words_all, source_id=sid, template=tpl, duration=dur, speakers=speakers or None, log=lambda m: ctx.log(f"[{tag}] {m}"), hint_line=hint_line)
    except Exception as exc:  # noqa: BLE001
        ctx.warn(f"[{tag}] cerita gagal: {_redact(str(exc))[:160]}")
        return None


def story_range_of(story: dict) -> tuple[float, float]:
    r = story.get("range") or [story["segments"][0]["from_s"], story["segments"][-1]["to_s"]]
    return float(r[0]), float(r[1])


def run_director(cand: dict, *, sid: str, sdir: Path, words_all: list[dict], duration: float, template, mp4, ctx, tag: str) -> dict:
    """Director v2 for one clip: the stored document (cand["director"], from the plan stage or --director-json) when it fits, else ai_director.direct_clip.
    Returns the direct_clip-shaped result (engine "v2", source "stored" or "fresh") or {"engine": "v1", "error": why} when the clip must use the v1 path."""
    import ai_director as ad
    log = lambda m: ctx.log(f"[{tag}] {m}")  # noqa: E731
    hook = " ".join(str(cand["hook_title"]).upper().split()[:6]) if cand.get("hook_title") else None
    laughs = _laugh_spans(sdir, float(cand["source_start"]), float(cand["source_end"]))
    t_src = title_source_of(cand)
    meme = bool(cand.get("allow_meme_sfx"))
    res = None
    doc = cand.get("director")
    story = cand.get("story") if cand.get("story_active") else None
    if isinstance(doc, dict) and doc.get("version") == 2 and doc.get("openers"):
        try:
            res = direct_from_doc(doc, cand, words_all, hook, sid=sid, template=template, duration=duration, source_mp4=mp4, sdir=sdir, laughs=laughs,
                                  title_source=t_src, allow_meme_sfx=meme, log=log, story=story)
            if res is None:
                log("director tersimpan tidak menilai kalimat pertama rentang ini: tanya Director lagi")
        except Exception as exc:  # noqa: BLE001
            log(f"director tersimpan tidak dipakai ({type(exc).__name__}: {_redact(str(exc))[:160]}): tanya Director lagi")
            res = None
    if res is None:
        res = ad.direct_clip(cand, words_all, hook, source_id=sid, template=template, duration=duration, range_locked=bool(cand.get("range_locked")),
                             no_teaser=bool(cand.get("no_teaser")), source_mp4=mp4, sdir=sdir, laughs=laughs, title_source=t_src, allow_meme_sfx=meme, log=log, story=story)
        res["source"] = "fresh"
    if res.get("engine") != "v2" or not res.get("ok"):
        ctx.warn(f"[{tag}] director v2 gagal, jalur v1 dipakai: {res.get('error') or res.get('reason')}")
        return {"engine": "v1", "error": res.get("error") or res.get("reason")}
    return res


def build_opening_record(director: dict | None, opening: dict | None, *, start_s: float, words_all: list[dict], title: str, title_source: str,
                         teaser: dict | None = None, teaser_text: str | None = None, payoff_s: float | None = None) -> dict:
    """The data the hook gates need, in ONE dict (plan["opening"], rec["opening"], <clip>.director.json): the title, the sentence the viewer hears FIRST,
    the words just before the cut, the teaser and the decision with its reason.  Pure: no model, no ffmpeg."""
    import ai_director as ad
    import plan_store as PS
    out = dict(opening or {})
    heard = PS.heard_opener(director) if director else None
    if teaser and teaser.get("text"):                  # whatever made the teaser (decision, the owner's pick, the old range): the viewer hears THAT line first
        heard = {"id": teaser.get("opener_id"), "text": teaser["text"]}
    start_op = None
    if director:
        dec = director.get("decision") or {}
        start_op = PS._opener_by_id(director, dec.get("best_id") if dec.get("mode") == "move_start" else dec.get("first_id"))
    pre = [ad.norm(w["t"]) for w in words_all if w["e"] > start_s - 1.2 and w["s"] < start_s + 0.05]
    out.update({
        "opener_id": heard["id"] if heard else None,
        "first_sentence": heard["text"] if heard else None,
        "start_sentence": (start_op or {}).get("text"),
        "start_method": out.get("method"),
        "start_s": round(float(start_s), 3),
        "pre_cut_words": [w for w in pre if w],
        "title": title,
        "title_source": title_source,
        "teaser": teaser,
        "teaser_text": teaser_text if teaser else None,
        "payoff_s": payoff_s if teaser else None,
    })
    if director:
        dec = director.get("decision") or {}
        out["decision"] = {"mode": dec.get("mode"), "rule": dec.get("rule"), "reason": dec.get("reason"), "confidence": dec.get("confidence"),
                           "margin": dec.get("margin"), "first_id": dec.get("first_id"), "best_id": dec.get("best_id"), "source": dec.get("source")}
        if title and heard:
            import hook_engine as H
            out["title_consistency"] = H.title_consistency(title, heard["text"])
    return out


def use_legacy_teaser(cand: dict) -> bool:
    """True when the OLD teaser_range path makes the teaser even with Director v2: the owner switched the teaser ON against the Director (`force_teaser`, --force-teaser)
    or gave the scene by hand (--teaser-span).  A span that only came from the chosen hook (plan render) is a hint for the v1 fallback, not an order."""
    return bool(cand.get("force_teaser") or (cand.get("teaser_span") and not cand.get("teaser_span_hint")))


def plan_director_teaser(plan: dict, dres: dict, cand: dict, tpl_t: dict | None, hook_text: str, best: dict | None, words_all: list[dict], ctx, tag: str) -> dict | None:
    """Director v2 teaser into the plan: plan["teaser"] / ["opening_hook"] / ["opening_emph"].  The teaser is the decision's own sentence (hook_engine.teaser_span), or the
    sentence the owner picked on the Review page (opening_pick.teaser_opener).  --no-teaser wins over both (dres["teaser"] is already None then).  Returns what was
    planned ({from_s, to_s, kind, opener_id, text, headline, source, payoff_s}) or None; every refusal is logged with its reason."""
    import hook_engine as H
    import teaser as _TZ
    if cand.get("no_teaser"):
        return None
    if tpl_t is None or tpl_t["intro"]["mode"] != "teaser":
        ctx.log(f"[{tag}] no teaser: template tanpa teaser")
        return None
    d = dres["director"]
    tz, src = dres.get("teaser"), "director"
    pick = (cand.get("opening_pick") or {}).get("teaser_opener")
    if pick:
        op = next((o for o in d["openers"] if o["id"] == pick), None)
        sp = H.teaser_span(op, words_all) if op else None
        if sp:
            tz = {"from_s": round(sp[0], 3), "to_s": round(sp[1], 3), "opener_id": op["id"], "kind": "sentence", "text": op["text"], "headline": None, "emph": []}
            src = "owner_pick"
        else:
            ctx.warn(f"[{tag}] kalimat teaser pilihanmu ({pick}) tidak bisa dipotong utuh: pakai keputusan Director")
    if not tz:
        return None
    head = str(cand.get("teaser_text") or tz.get("headline") or (best or {}).get("headline") or hook_text or "").strip()
    if not head:
        ctx.log(f"[{tag}] no teaser: no hook text")
        return None
    tzc = tpl_t["intro"]["teaser"]
    plan["teaser"] = {"from_s": float(tz["from_s"]), "to_s": float(tz["to_s"])}
    plan["opening_hook"] = head
    plan["opening_emph"] = list(cand.get("teaser_emph") or tz.get("emph") or (best or {}).get("emph") or _TZ.pick_emph(head, None, int(tzc["emph_words"])))
    op = next((o for o in d["openers"] if o["id"] == tz.get("opener_id")), None)
    start_s = float(plan.get("start_s") or cand["source_start"])
    payoff = round((float(tz["to_s"]) - float(tz["from_s"])) + max(0.0, float(op["s"]) - start_s), 2) if op else None
    ctx.log(f"[{tag}] teaser {tz['from_s']:.2f}-{tz['to_s']:.2f}s ({src}) memutar \"{(op or {}).get('text') or tz.get('text')}\" headline: {head}")
    return {"from_s": float(tz["from_s"]), "to_s": float(tz["to_s"]), "kind": tz.get("kind", "sentence"), "opener_id": tz.get("opener_id"), "text": (op or {}).get("text") or tz.get("text"),
            "headline": head, "source": src, "payoff_s": payoff, "muted": bool(tzc.get("mute"))}



def opener_first_word_target(rec: dict, opening: dict | None, start: float) -> tuple[str | None, float | None]:
    """(required first word, its energy onset in CLIP seconds) for the clip start.  Director v2: the opener the director chose (opening.first_word + the onset
    apply_opening measured); the old path: start_trim's own pick.  The onset must lie within 0.35 s of the cut, else it belongs to another sound -> (None, None)."""
    op = opening or {}
    fw = op.get("first_word")
    on, src = op.get("onset_s"), op.get("onset_src")
    if not fw:
        stp = rec.get("start_trim") or {}
        fw, on, src = stp.get("first_word"), stp.get("onset_s"), stp.get("onset_src")
    if not fw or on is None or src != "energy":
        return None, None
    rel = float(on) - float(start)
    return (str(fw), rel) if -0.05 <= rel <= 0.35 else (None, None)


def _enforce_opener_first_word(words, raw_words, pre, rec, cand, hook_text, plan, start, trim_mode, ctx, tag, dres):
    """The director's opener decides the first caption (TIKUS v5): 'tur tikus kota New York' = the word 'tour' must be the first clip word at the energy onset, spelled
    like the title / VTT ('Tour', not 'Tur'), even when the clip ASR timed it before the cut or dropped it.  Never raises; the result is in rec["first_word_fix"]."""
    if trim_mode == "off":
        return words
    try:
        import start_trim as _ST
        fw, onset_rel = opener_first_word_target(rec, (dres or {}).get("opening"), start)
        if not fw:
            return words
        spell = [x.lower() for x in re.findall(r"[\w]+", str(hook_text or ""))] + [str(w).lower() for w in ((dres or {}).get("opening") or {}).get("pre_cut_words") or []]
        raw_rel = [dict(w, start=round(float(w["start"]) - pre, 3), end=round(float(w["end"]) - pre, 3)) for w in raw_words or []]
        out, info = _ST.enforce_first_word(words, raw_rel, fw, onset_rel, spellings=spell)
        rec["first_word_fix"] = dict(info, required=fw, onset_rel=round(onset_rel, 3))
        if info["action"] in ("moved", "inserted"):
            rec["first_word_inserted"] = info["text"]
            ctx.log(f"[{tag}] kata pertama pembuka '{fw}' -> caption pertama '{info['text']}' ({info['action']} di onset energi {onset_rel:.2f} dtk)")
        if info["dropped"]:
            ctx.log(f"[{tag}] {info['dropped']} kata hantu sebelum onset dibuang")
        return out
    except Exception as exc:  # noqa: BLE001 - never stop a clip for the first-word fix
        ctx.log(f"[{tag}] first-word fix dilewati ({type(exc).__name__}: {str(exc)[:100]})")
        return words

# --------------------------------------------------------------------------------------------- P5 CLI (blind test: external plan, plan dump, fingerprint)
P5_SCHEMA = "p5-plan-1"
MOMENT_RE = re.compile(r"^[A-Za-z0-9_-]{1,20}$")
# plan keys an external plan may carry on top of what ai_director.validate_plan returns
PLAN_PASS_THROUGH = ("teaser", "opening_hook", "opening_emph", "title_en", "title_id", "openings", "teaser_decision", "hook_options", "beats", "vfx", "vfx_boost", "end_sting", "ending",
                     "range_locked")
# plan keys that never go into a dump (internal records or values the next validate_plan recomputes)
_DUMP_DROP = {"director_json", "opening", "director", "fx_report", "fx_rejected", "template", "allow_meme_laugh", "allow_meme_sfx", "serious", "sfx_rejected", "vfx_rejected"}
_LEGACY_SFX = {"pop", "swoosh", "whoosh", "soft_pop", "click", "impact", "ding", "sparkle", "cash_chime", "tape_stop", "riser", "punch", "boing"}   # meme_laugh is preview-only


class PlanArgError(Exception):
    """A P5 argument / file error: nothing is rendered, the CLI exits 2.  `code` is a stable slug, the message is Indonesian."""

    def __init__(self, code: str, message: str, **extra):
        super().__init__(message)
        self.code, self.extra = code, extra


def _num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def load_plan_file(arg: str) -> dict:
    """--plan-json @PATH: the plan file as {path, sha256, plan, source_id, range, moment}.  The hash is over the file BYTES as they are (never over re-serialised JSON),
    the file is never rewritten.  A p5-plan-1 envelope or a bare plan dict is accepted.  Raises PlanArgError (file missing / not JSON / not an object / unknown schema /
    no hook_title)."""
    text = str(arg or "")
    path = Path(text[1:] if text.startswith("@") else text)
    try:
        raw = path.read_bytes()
    except OSError:
        raise PlanArgError("plan_file_missing", f"--plan-json: berkas plan tidak ada atau tidak terbaca: {path}") from None
    try:
        doc = json.loads(raw.decode("utf-8-sig"))
    except ValueError:
        raise PlanArgError("plan_not_json", f"--plan-json: isi berkas bukan JSON yang sah: {path}") from None
    if not isinstance(doc, dict):
        raise PlanArgError("plan_not_object", "--plan-json: plan harus berupa objek JSON")
    env = doc if "plan" in doc else None
    body = doc["plan"] if env is not None else doc
    if not isinstance(body, dict):
        raise PlanArgError("plan_not_object", "--plan-json: kunci `plan` harus berupa objek JSON")
    if env is not None and env.get("schema") not in (None, P5_SCHEMA):
        raise PlanArgError("plan_schema_unknown", f"--plan-json: schema {env.get('schema')!r} tidak dikenal (harus {P5_SCHEMA})")
    if not isinstance(body.get("hook_title"), str) or not body["hook_title"].strip():
        raise PlanArgError("plan_no_hook_title", "--plan-json: plan tidak punya hook_title")
    rng = (env or {}).get("range")
    return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "plan": body, "source_id": (env or {}).get("source_id"),
            "range": [float(x) for x in rng] if isinstance(rng, (list, tuple)) and len(rng) == 2 and all(_num(x) is not None for x in rng) else None,
            "moment": (env or {}).get("moment")}


def check_plan_target(loaded: dict, vid: str, start: float, end: float) -> None:
    """The plan file must be for this source and this range (3 s tolerance: a dump holds the range AFTER start_trim)."""
    if loaded.get("source_id") and str(loaded["source_id"]) != str(vid):
        raise PlanArgError("plan_source_mismatch", f"--plan-json untuk sumber {loaded['source_id']}, bukan {vid}")
    rg = loaded.get("range")
    if rg and (abs(rg[0] - float(start)) > 3.0 or abs(rg[1] - float(end)) > 3.0):
        raise PlanArgError("plan_range_mismatch", f"--plan-json untuk rentang {rg[0]:.2f}-{rg[1]:.2f}, bukan {float(start):.2f}-{float(end):.2f} (beda > 3 dtk)")


def check_dump_target(path, *, with_plan: bool = False) -> Path:
    """--dump-plan PATH: never overwrites (the hash protocol) and never together with --plan-json (an external plan is not a Director plan)."""
    if with_plan:
        raise PlanArgError("dump_with_plan", "--dump-plan hanya untuk plan buatan Director, tidak bisa bersama --plan-json")
    p = Path(path)
    if p.exists():
        raise PlanArgError("dump_exists", f"--dump-plan: berkas sudah ada, tidak ditimpa: {p}")
    return p


def check_p5_cli(a) -> dict | None:
    """Validate the P5 flags of a parsed CLI namespace BEFORE the GPU lock or any download.  Returns the loaded plan file (or None).  Raises PlanArgError."""
    flags = {"--plan-json": a.plan_json, "--dump-plan": a.dump_plan, "--moment-key": a.moment_key, "--share-words": a.share_words, "--no-ai-review": a.no_ai_review,
             "--sfx-seed": a.sfx_seed, "--title auto": (a.title or "").strip().lower() == "auto", "--no-judge": getattr(a, "no_judge", False), "--story-json": getattr(a, "story_json", "")}
    if not a.range:
        used = [k for k, v in flags.items() if v]
        if used:
            raise PlanArgError("range_required", f"{', '.join(used)} hanya berlaku bersama --range S E")
        return None
    if a.moment_key is not None and not MOMENT_RE.match(str(a.moment_key)):
        raise PlanArgError("moment_key_invalid", "--moment-key harus cocok ^[A-Za-z0-9_-]{1,20}$ (contoh m1)")
    loaded = load_plan_file(a.plan_json) if a.plan_json else None
    if a.dump_plan:
        check_dump_target(a.dump_plan, with_plan=bool(a.plan_json))
    return loaded


def _sha_file(p) -> str | None:
    try:
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    except OSError:
        return None


def _ffmpeg_version() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        return "unknown"
    try:
        out = subprocess.run([exe, "-version"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15).stdout
        return (out.splitlines() or ["unknown"])[0].strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def render_fingerprint(tpl: dict | None = None, template_id: str | None = None) -> dict:
    """What a P5 render ran on: SHA-256 of the render code, the template file, the SFX catalogue, the VFX presets (combined, sorted), start_trim ...  plus the first
    line of `ffmpeg -version`.  `template_effective` (the template after the CLI overrides --director / --vfx-pack) and `vfx/code` are extra keys: two renders with
    equal fingerprints ran the same renderer, the same template and the same VFX code.  Equal for every clip of one test or the test refuses to compare them."""
    tid = str(template_id or (tpl or {}).get("id") or "podcast")
    fp: dict = {}
    for rel in ("pipeline.py", f"templates/{tid}.json", "assets/sfx_catalog.json"):
        fp[rel] = _sha_file(HERE / rel)
    h = hashlib.sha256()
    pdir = HERE / "vfx" / "presets"
    for f in sorted(pdir.glob("*.json")) if pdir.is_dir() else []:
        h.update(f.name.encode("utf-8") + b"\0" + str(_sha_file(f)).encode("ascii") + b"\n")
    fp["vfx/presets"] = h.hexdigest()
    for rel in ("sfx_library.py", "edit_render.py", "start_trim.py"):
        fp[rel] = _sha_file(HERE / rel)
    hc = hashlib.sha256()
    vdir = HERE / "vfx"
    for f in sorted(vdir.glob("*.py")) if vdir.is_dir() else []:
        hc.update(f.name.encode("utf-8") + b"\0" + str(_sha_file(f)).encode("ascii") + b"\n")
    fp["vfx/code"] = hc.hexdigest()
    if tpl:
        fp["template_effective"] = hashlib.sha256(json.dumps(tpl, sort_keys=True, default=str, ensure_ascii=True).encode("utf-8")).hexdigest()
    fp["ffmpeg"] = _ffmpeg_version()
    return fp


def director_run_record(calls: list[dict], wall_s: float, *, agent: str = "llm") -> dict:
    """The `director` block of a dump (design B4.3): who made the plan, how long, what it cost.  `calls` = the ai_director.CALLS entries made while planning."""
    import ai_director as ad
    keys = ("tag", "model", "cost", "latency_s", "cached", "fallback")
    return {"agent": agent, "models": sorted({str(c.get("model")) for c in calls if c.get("model")}), "wall_s": round(float(wall_s), 1),
            "cost_usd": ad.cost_summary(list(calls))["cost"], "n_calls": len(calls), "cached": any(c.get("cached") for c in calls),
            "calls": [{k: c.get(k) for k in keys} for c in calls]}


def validate_ext_vfx(raw, s: float, e: float, ids: set, canon=lambda p: p) -> tuple[list[dict], list[dict]]:
    """External `vfx` list -> (kept, rejected).  A preset must exist in vfx/presets, t must lie inside the clip range, intensity is clamped to 1-3.  `canon` resolves old ids
    (vfx.presets.canonical: "slow_push_in" -> "slow_push"), the id as written stays in the plan.  Rejected items go to plan["vfx_rejected"] (the renderer reports
    them) and never stop the run."""
    out, rej, seen = [], [], set()
    for x in raw if isinstance(raw, list) else []:
        if not isinstance(x, dict):
            rej.append({"preset": None, "t": None, "why": "bukan objek"})
            continue
        preset, t = str(x.get("preset") or "").strip(), _num(x.get("t"))
        if not preset or canon(preset) not in ids:
            rej.append({"preset": preset or None, "t": t, "why": "preset tidak dikenal"})
            continue
        if t is None or not (s - 0.001 <= t <= e):
            rej.append({"preset": preset, "t": t, "why": "di luar rentang klip"})
            continue
        inten = _num(x.get("intensity"))
        row = {"t": round(t, 3), "preset": preset, "intensity": max(1, min(3, int(round(inten if inten is not None else 2))))}
        if (row["t"], preset) in seen:
            rej.append({"preset": preset, "t": row["t"], "why": "duplikat"})
            continue
        seen.add((row["t"], preset))
        for k in ("beat_role", "beat_id", "word", "mood", "combo_id"):          # mood / combo_id: comedy playbook (tegas lucu 3), kept so a dump replays identically
            if x.get(k):
                row[k] = str(x[k])[:60]
        d = _num(x.get("dur"))
        if d is not None and 0.0 < d <= 8.0:
            row["dur"] = round(d, 3)
        if "heavy" in x:
            row["heavy"] = bool(x["heavy"])
        if x.get("pinned"):
            row["pinned"] = True
        if x.get("mandatory") and canon(preset) in ("word_slam", "impact_flash"):
            row["mandatory"] = True                      # P5 v4 (E): the plan's own mandatory effect stays mandatory (it used to lose the flag here and then fall to the ragu-beat rule)
        if isinstance(x.get("params"), dict):
            row["params"] = x["params"]
        out.append(row)
    out.sort(key=lambda r: r["t"])
    return out, rej


def validate_ext_sfx(raw, s: float, e: float) -> tuple[list[dict], list[dict]]:
    """External NON-pinned sfx items -> (kept, rejected).  Time inside the range, the kind must be a known legacy / catalogue / user kind with a clear licence (the
    preview-only meme pack is refused).  The item is kept as it is (kind, beat, words, auto): ai_director.validate_plan would re-pick roles from the beat map and
    shift the time, so a Director dump would not replay identically.  Pinned items go through ai_director.validate_plan instead."""
    import sfx_vibes as SV
    known = set(SV.all_kinds())
    out, rej = [], []
    for x in raw if isinstance(raw, list) else []:
        if not isinstance(x, dict) or x.get("pinned"):
            continue
        kind, t = x.get("kind"), _num(x.get("t"))
        if not isinstance(kind, str) or not kind:
            rej.append({"t": t, "kind": None, "why": "kind kosong"})
            continue
        if t is None or not (s - 1e-6 <= t <= e):
            rej.append({"t": t, "kind": kind, "why": "di luar rentang klip"})
            continue
        if kind not in _LEGACY_SFX and kind not in known and not kind.startswith(("vibe:", "usr_")):
            rej.append({"t": t, "kind": kind, "why": "kind tidak dikenal"})
            continue
        if kind not in _LEGACY_SFX and not SV.licence_clear(kind):
            rej.append({"t": t, "kind": kind, "why": "tidak ada rekaman berlisensi jelas (hanya untuk preview)"})
            continue
        row = {"t": round(t, 3), "kind": kind}
        for k in ("beat", "beat_id", "variant"):
            if x.get(k):
                row[k] = str(x[k])[:40]
        if x.get("words"):
            row["words"] = " ".join(str(x["words"]).split())[:60]
        if x.get("auto"):
            row["auto"] = True
        for k in ("id", "reason", "intent", "sound_desc"):           # KUALITAS WP7: what fx_justify needs to complete / check the justification
            if x.get(k):
                row[k] = " ".join(str(x[k]).split())[:200]
        if isinstance(x.get("justify"), dict):
            row["justify"] = json.loads(json.dumps(x["justify"], default=str))
        if "laugh_after" in x:
            row["laugh_after"] = bool(x["laugh_after"])
        out.append(row)
    out.sort(key=lambda r: r["t"])
    return out, rej


def _ext_beat_for(item: dict, beats: list[dict]) -> dict | None:
    """The beat an external SFX belongs to: its beat_id, else `beat` as an id or a role, else the beat that holds its time."""
    for k in ("beat_id", "beat"):
        v = item.get(k)
        if v:
            hit = next((b for b in beats if b.get("id") == v), None) or next((b for b in beats if b.get("role") == v), None)
            if hit:
                return hit
    t = _num(item.get("t"))
    if t is None:
        return None
    return next((b for b in beats if float(b.get("t", 0)) - 0.05 <= t <= float(b.get("end", 0)) + 0.5), None)


_DEFERRED_CODES = ("waktu_salah", "di_tengah_kata")        # decided against the ALIGNED words in the render (the plan only knows VTT times)


def complete_ext_sfx(items: list[dict], beats: list[dict], words_all: list[dict]) -> tuple[list[dict], list[dict], dict]:
    """KUALITAS WP7 (3): external SFX items get a justification through the official route (fx_justify.make_justify + validate_sfx), never a silent pass.
    An item with a complete `justify` is only checked; an item without one is completed from its `words` (trigger text) + `reason` + its beat, and REJECTED
    (code tanpa_justifikasi / pemicu_tidak_ditemukan / ...) when it cannot be.  The word timing rules (waktu_salah, di_tengah_kata) cannot be decided on VTT words, so those
    items are kept and marked `deferred`: the pipeline re-checks them on the aligned words in the render (it drops what fails).
    Returns (items, rejected rows for plan_check, summary)."""
    import fx_justify as FJ
    ws = [{"text": str(w["t"]), "s": float(w["s"]), "e": float(w["e"]), "ts_src": str(w.get("ts_src") or "vtt"), "ragu": w.get("ragu")} for w in words_all]
    rows: list[dict] = []
    pending: list[dict] = []
    for n, it in enumerate(items):
        it = json.loads(json.dumps(it, default=str))
        it.setdefault("id", f"sfx{n + 1}")
        beat = _ext_beat_for(it, beats)
        if beat is not None and not it.get("beat_id"):
            it["beat_id"] = beat.get("id")

        def reject(code: str, why: str, it=it) -> None:
            rows.append({"what": "sfx", "t": it.get("t"), "kind": it.get("kind"), "code": code, "why": f"{code}: {why}"})
        if not FJ.justify_complete(it)[0]:
            if not it.get("reason"):
                reject("tanpa_justifikasi", "plan eksternal tidak memberi alasan (reason) untuk SFX ini; SFX tanpa alasan tidak dipakai")
                continue
            if not it.get("words"):
                reject("tanpa_justifikasi", "plan eksternal tidak menyebut kata pemicu (words) untuk SFX ini")
                continue
            if beat is None:
                reject("tanpa_justifikasi", "SFX ini tidak menempel di beat mana pun (beat/beat_id kosong dan tidak ada beat di waktu itu)")
                continue
            m = FJ.locate_trigger(str(it["words"]), ws, float(beat["t"]), float(beat["end"]), near=float(it["t"]) - 0.1)
            fz = None
            if not m:                                      # P5 v4 (A): a spelling variant of the same spoken word ('gak' / 'nggak') counts, and the justification says so
                m = FJ.locate_trigger(str(it["words"]), ws, float(beat["t"]), float(beat["end"]), near=float(it["t"]) - 0.1, fuzzy=True)
                if m:
                    fz = f"'{it['words']}' ~ '{' '.join(str(w['text']) for w in m)}' (varian ejaan kata yang sama)"
            if not m:
                reject("pemicu_tidak_ditemukan", f"'{it['words']}' tidak ada di kata transkrip dalam beat {beat.get('id')}")
                continue
            it["justify"] = FJ.make_justify(beat, m, reason=str(it["reason"]), intent=str(it.get("intent") or ""), sound_desc=str(it.get("sound_desc") or ""),
                                            offset_s=float(it["t"]) - float(m[-1]["e"]), laugh_after=it.get("laugh_after"))
            if fz:
                it["justify"]["trigger"]["fuzzy"] = fz
        pending.append(it)
    keep, dropped = FJ.validate_sfx(pending, ws, beats, cuts_out=None)
    by_id = {str(x.get("id")): x for x in pending}
    out = list(keep)
    deferred: list[dict] = []
    for d in dropped:
        code = str(d.get("reject"))
        if code in _DEFERRED_CODES and str(d.get("id")) in by_id:
            back = dict(by_id[str(d["id"])])
            jj = back.get("justify") or {}
            ok_i, why_i = FJ.intent_compatible(FJ.category_of_item(back), str(jj.get("intent") or ""), bool(jj.get("laugh_after", False)))     # the timing rules wait for the render, this one does not
            if not ok_i:
                rows.append({"what": "sfx", "t": d.get("t"), "kind": d.get("kind"), "code": "intent_tidak_cocok", "why": f"intent_tidak_cocok: {why_i}"})
                continue
            back["deferred"] = code
            out.append(back)
            deferred.append({"what": "sfx", "t": d.get("t"), "kind": d.get("kind"), "code": code,
                             "why": f"{code}: {d.get('reject_detail')} (dicek ulang pada kata ter-align saat render)"})
        else:
            rows.append({"what": "sfx", "t": d.get("t"), "kind": d.get("kind"), "code": code, "why": f"{code}: {d.get('reject_detail')}"})
    out = sorted(({k: v for k, v in x.items() if k != "status"} for x in out), key=lambda r: float(r["t"]))
    return out, rows, {"level": "rencana (kata VTT, belum ter-align)", "given": len(items), "kept": len(out), "rejected": len(rows), "deferred_to_render": len(deferred),
                       "deferred": deferred}


def validate_ext_zooms(raw, s: float, e: float) -> list[dict]:
    """External zoom_points: the rules of ai_director.validate_plan (inside the range, strength 0.05-0.15, >= 2.5 s apart) but the time keeps 3 decimals (validate_plan
    rounds to 2: a Director dump would then not replay identically)."""
    out, last = [], -99.0
    for z in sorted((z for z in raw if isinstance(z, dict) and _num(z.get("t")) is not None), key=lambda z: float(z["t"])) if isinstance(raw, list) else []:
        t = float(z["t"])
        if not (s <= t <= e) or t - last < 2.5:
            continue
        st = _num(z.get("strength"))
        out.append({"t": round(t, 3), "strength": round(max(0.05, min(0.15, st if st is not None else 0.1)), 3)})
        last = t
    return out


def validate_ext_teaser(tz, s: float, e: float) -> dict | None:
    """plan["teaser"]: None / false = no teaser.  A dict {from_s, to_s} must last 1.5-4 s and lie inside the clip range (pipeline.v2_validate_plan would silently drop
    anything else, and a blind test must not compare a teaser that never played), so a bad teaser stops the run with exit 2."""
    if tz in (None, False):
        return None
    a, b = (_num(tz.get("from_s")), _num(tz.get("to_s"))) if isinstance(tz, dict) else (None, None)
    if a is None or b is None or b <= a:
        raise PlanArgError("plan_teaser_invalid", "--plan-json: teaser harus berisi from_s dan to_s (from_s < to_s)")
    if not (1.5 - 0.01 <= b - a <= 4.0 + 0.01):
        raise PlanArgError("plan_teaser_invalid", f"--plan-json: teaser {b - a:.2f} dtk, harus 1,5-4 dtk")
    if a < s - 0.01 or b > e + 0.01:
        raise PlanArgError("plan_teaser_invalid", f"--plan-json: teaser {a:.2f}-{b:.2f} di luar rentang klip {s:.2f}-{e:.2f}")
    return {"from_s": round(a, 3), "to_s": round(b, 3)}


def validate_ext_cuts(raw, s: float, e: float) -> tuple[list[list[float]], list[dict]]:
    """plan["cuts"]: source spans [a, b] the edit removes.  A cut that is malformed, outside the clip range or overlaps an earlier (kept) cut is rejected with its reason
    (rec["plan_check"]["cuts"]); the rest is returned sorted.  Pure."""
    ok: list[list[float]] = []
    rej: list[dict] = []
    for x in raw if isinstance(raw, list) else []:
        a, b = (_num(x[0]), _num(x[1])) if isinstance(x, (list, tuple)) and len(x) == 2 else (None, None)
        if a is None or b is None or b <= a:
            rej.append({"cut": x, "code": "cut_tidak_valid", "why": "potongan harus [dari, sampai] dengan dari < sampai"})
        elif a < s - 0.01 or b > e + 0.01:
            rej.append({"cut": [a, b], "code": "cut_di_luar_rentang", "why": f"potongan {a:.2f}-{b:.2f} di luar rentang klip {s:.2f}-{e:.2f}"})
        else:
            ok.append([round(a, 3), round(b, 3)])
    ok.sort()
    keep: list[list[float]] = []
    for c in ok:
        if keep and c[0] < keep[-1][1] - 1e-6:
            rej.append({"cut": c, "code": "cut_tumpang_tindih", "why": f"potongan {c[0]:.2f}-{c[1]:.2f} tumpang tindih dengan {keep[-1][0]:.2f}-{keep[-1][1]:.2f}"})
        else:
            keep.append(c)
    return keep, rej


def _in_cut(t: float, cuts: list[list[float]], pad: float = 0.0) -> list[float] | None:
    return next((c for c in cuts if c[0] + pad < t < c[1] - pad), None)


LEAD_IN_CLAMP_MAX_S = 0.5     # plan items anchored this close before the trimmed start still belong to the clip


def clamp_lead_in(items, req0: float, s: float, *, skip_pinned: bool = True) -> tuple[list, int]:
    """P5 gate fix: start_trim moves a locked range's start forward over leading silence (P5: 88.79 -> 88.96 / 89.00).  A plan item anchored in that silence (a hook whoosh
    on the range start, a VFX on the first word) is NOT out of the clip, the clip just starts later: its time becomes the new start instead of the item being
    rejected (the old rule dropped the only SFX of a clip).  Only items in [req0, s) and at most LEAD_IN_CLAMP_MAX_S before s move; pinned ones never.  -> (items, n_moved)."""
    out, n = [], 0
    for x in items:
        if isinstance(x, dict) and not (skip_pinned and x.get("pinned")):
            t = _num(x.get("t"))
            if t is not None and req0 - 1e-6 <= t < s - 1e-6 and s - t <= LEAD_IN_CLAMP_MAX_S:
                x = dict(x, t=round(s, 3))
                n += 1
        out.append(x)
    return out, n


def apply_plan_cuts(plan: dict, cuts, s: float, e: float) -> tuple[list[list[float]], dict, list[dict]]:
    """Shared by the external plan (`--plan-json`) and the Story4 composer: validate `cuts` against the clip range [s, e] (validate_ext_cuts), put the valid ones into
    plan["cuts"] (the renderer reads them: pipeline.v2_validate_plan / v8_apply_plan_cuts) and return (cuts_ok, report, check_rows).  `report` = {given, kept, rejected,
    removed_s, out_s_estimate} (the teaser is added by the caller); `check_rows` = the rejected cuts as rec["plan_check"] rows.  Mutates only plan["cuts"]."""
    cuts_ok, cuts_rej = validate_ext_cuts(cuts, s, e)
    plan["cuts"] = cuts_ok
    rows = [dict(r, what="cuts") for r in cuts_rej]
    rep = {"given": len(cuts) if isinstance(cuts, list) else 0, "kept": cuts_ok, "rejected": cuts_rej, "removed_s": round(sum(b - a for a, b in cuts_ok), 3),
           "out_s_estimate": round(e - s - sum(b - a for a, b in cuts_ok), 3)}
    return cuts_ok, rep, rows


def drop_in_cuts(rows: list[dict], what: str, cuts_ok: list[list[float]], check: list[dict]) -> list[dict]:
    """Items (sfx / vfx rows with `t`) that fall inside a removed span cannot play: they are dropped and listed in `check` (code di_potongan), except `mandatory` ones."""
    kept_ = []
    for x in rows:
        c_ = _in_cut(float(x["t"]), cuts_ok)
        if c_ is None or x.get("mandatory"):
            kept_.append(x)
        else:
            check.append({"what": what, "t": x["t"], "kind": x.get("kind") or x.get("preset"), "code": "di_potongan",
                          "why": f"di_potongan: jatuh di bagian yang dipotong {c_[0]:.2f}-{c_[1]:.2f}"})
    return kept_


def apply_external_plan(ext: dict, cand: dict, words_all: list[dict], duration: float, *, template, sid: str, speakers=None) -> tuple[dict, str, dict]:
    """--plan-json: the external plan replaces the Director (hook title, teaser decision, beats, SFX, VFX, zooms, stickers) with NO model call.  Everything goes through the
    existing validators: ai_director.validate_plan (title, keywords, zooms, stickers, pinned SFX, range), hook_engine.validate_beats (beat sheet), vfx.edit presets (VFX),
    plus validate_ext_sfx / validate_ext_teaser above.  Items that fail are dropped and listed in the returned check dict (rec["plan_check"]), a teaser that cannot play
    raises PlanArgError.  Returns (plan, hook_text, check).  Idempotent: a Director dump (`--dump-plan`) fed back through here gives the same plan."""
    import ai_director as ad
    import hook_engine as H
    s, e = float(cand["source_start"]), float(cand["source_end"])
    locked = bool(cand.get("range_locked"))
    tpl_d = ad._tpl(template)
    hook_raw = " ".join(str(ext["hook_title"]).upper().split()[:6])
    hook_text = " ".join(H.clean_title_text(hook_raw).split()[:6])                   # P5 v4 (G): doubled word / dangling hyphen of a caption-built title
    sfx_in = [x for x in ext.get("sfx") or [] if isinstance(x, dict)] if isinstance(ext.get("sfx"), list) else []
    req0 = cand.get("range_start_req")
    n_clamped = 0
    if req0 is not None and float(req0) < s - 1e-6:
        sfx_in, n1 = clamp_lead_in(sfx_in, float(req0), s)
        n_clamped += n1
        if isinstance(ext.get("vfx"), list):
            vfx_c, n2 = clamp_lead_in(ext["vfx"], float(req0), s, skip_pinned=False)
            ext = dict(ext, vfx=vfx_c)
            n_clamped += n2
        if isinstance(ext.get("beats"), list):
            beats_c, n3 = clamp_lead_in(ext["beats"], float(req0), s, skip_pinned=False)
            ext = dict(ext, beats=beats_c)
            n_clamped += n3
    pinned_in = [x for x in sfx_in if x.get("pinned")] + [x for x in ad._pinned_from_candidate(cand)]
    base_in = {k: v for k, v in ext.items() if k not in ("sfx", "beats", "vfx", "teaser")}
    base_in["sfx"] = pinned_in
    if tpl_d is not None and tpl_d["intro"]["mode"] != "cold_open":
        base_in["_no_cold_open"] = True
    plan = ad.validate_plan(base_in, cand, words_all, duration, hook_text, allow_meme=False, allow_meme_sfx=False, sfx_policy=(tpl_d or {}).get("sfx") or None,
                            range_locked=locked)
    check: list[dict] = []
    if isinstance(ext.get("zoom_points"), list):
        plan["zoom_points"] = validate_ext_zooms(ext["zoom_points"], s, e)
    for k in ("zoom_points", "stickers", "highlight_keywords"):
        n_in = len(ext.get(k) or []) if isinstance(ext.get(k), list) else 0
        if n_in > len(plan.get(k) or []):
            check.append({"what": k, "why": f"{n_in - len(plan.get(k) or [])} dari {n_in} item dibuang oleh validate_plan"})
    got = {(round(float(x["t"]), 2), x["kind"]) for x in plan["sfx"]}
    for x in pinned_in:
        t_, k_ = _num(x.get("t")), x.get("kind")
        if t_ is None or (round(t_, 2), k_) not in got:
            check.append({"what": "sfx_pinned", "t": t_, "kind": k_, "why": "ditolak oleh validate_plan (di luar rentang atau kind tidak dikenal)"})
    cuts_ok: list[list[float]] = []
    cuts_rep: dict | None = None
    if isinstance(ext.get("cuts"), list):                  # the plan's cuts: validated here, read by the renderer (pipeline.v8_apply_plan_cuts); an item inside a removed span cannot play
        cuts_ok, cuts_rep, cuts_rows = apply_plan_cuts(plan, ext["cuts"], s, e)
        check += cuts_rows

    def _drop_in_cuts(rows: list[dict], what: str) -> list[dict]:
        return drop_in_cuts(rows, what, cuts_ok, check)
    sfx_ok, sfx_rej = validate_ext_sfx(sfx_in, s, e)
    check += [dict(r, what="sfx") for r in sfx_rej]
    sfx_ok = _drop_in_cuts(sfx_ok, "sfx")
    pinned_plan = list(plan["sfx"])
    plan["sfx"] = sorted(pinned_plan + sfx_ok, key=lambda x: float(x["t"]))
    if isinstance(ext.get("vfx"), list):                   # an explicit list (even an empty one) = the plan's own effects, the renderer does not derive more
        from vfx import presets as VP
        vfx_ok, vfx_rej = validate_ext_vfx(ext["vfx"], s, e, set(VP.ids()), VP.canonical)
        plan["vfx"] = _drop_in_cuts(vfx_ok, "vfx")
        if vfx_rej:
            plan["vfx_rejected"] = vfx_rej
            check += [dict(r, what="vfx") for r in vfx_rej]
    if isinstance(ext.get("beats"), list) and ext["beats"]:
        beats, bdrops = H.validate_beats(ext["beats"], words_all, s, e, speakers=speakers)
        plan["beats"] = beats
        check += [{"what": "beat", "why": str(d.get("why")), "item": str(d.get("what"))} for d in bdrops]
    sfx_sum = {"level": "rencana (kata VTT, belum ter-align)", "given": len(sfx_ok), "kept": len(sfx_ok), "rejected": 0, "deferred_to_render": 0}
    if sfx_ok:                                         # KUALITAS WP7: every external SFX is justified through fx_justify (or rejected with the reason), not passed silently
        sfx_done, sfx_rows, sfx_sum = complete_ext_sfx(sfx_ok, list(plan.get("beats") or []), words_all)
        plan["sfx"] = sorted(pinned_plan + sfx_done, key=lambda x: float(x["t"]))
        check += sfx_rows
    tz = validate_ext_teaser(ext.get("teaser"), s, e)
    if cand.get("no_teaser"):
        tz = None
    if tz:
        plan["teaser"] = tz
        oh = ext.get("opening_hook")
        plan["opening_hook"] = " ".join(str(oh).upper().split()[:14]) if isinstance(oh, str) and oh.strip() else hook_text
        emph = ext.get("opening_emph")
        plan["opening_emph"] = [str(x).upper() for x in emph if str(x).strip()][:4] if isinstance(emph, list) else []
    for k in ("title_en", "title_id"):
        if isinstance(ext.get(k), str) and ext[k].strip():
            plan[k] = " ".join(ext[k].split())[:90]
    if isinstance(ext.get("end_sting"), bool):
        plan["end_sting"] = ext["end_sting"]
    if locked:
        plan["range_locked"] = True
        plan["ending"] = {"mode": "locked", "end_s": round(e, 2), "complete": True, "why": "range locked by the user: the Director does not decide the ending"}
    elif isinstance(ext.get("ending"), dict):
        plan["ending"] = ext["ending"]
    for k in ("openings", "teaser_decision", "hook_options"):      # information for the reveal page: carried, never used by the renderer
        if isinstance(ext.get(k), (list, dict)):
            plan[k] = json.loads(json.dumps(ext[k], default=str))
    if tpl_d is not None:
        ad._template_plan_extras(plan, ext, tpl_d, ad.clip_words(words_all, s - 0.01, e + 0.01), s, e)
    tcheck: dict = {}
    try:                                               # the title through the official check (rules T1-T4, no model: a plan file means no model call), same as a Director title
        chk = ad.check_clip_title(hook_text, words_all, s, e, source_id=sid, source="ai", teaser=plan.get("teaser") if isinstance(plan.get("teaser"), dict) else None, use_judge=False,
                                  use_cache=False)
        tcheck = {**ad._compact_check(chk), "level": chk.get("level"), "text": hook_text}
    except Exception as exc:  # noqa: BLE001 - a check that cannot run is reported, never invented
        tcheck = {"ok": None, "error": f"{type(exc).__name__}: {str(exc)[:120]}", "text": hook_text}
    ok_ = tcheck.get("ok") is not False
    if cuts_rep is not None and plan.get("teaser"):
        cuts_rep["out_s_estimate"] = round(cuts_rep["out_s_estimate"] + float(plan["teaser"]["to_s"]) - float(plan["teaser"]["from_s"]), 3)
    return plan, hook_text, {"cuts": cuts_rep, "ok": ok_, "rejected": check, "notes": plan.get("notes", ""), "lead_in_clamped": n_clamped, "title_check": tcheck, "sfx_justify": sfx_sum,
                             "honest": "Judul dicek dengan aturan T1-T4 tanpa juri model. SFX dilengkapi lewat fx_justify pada kata VTT; waktu SFX dan status ragu diputuskan ulang pada kata "
                                       "ter-align saat render (SFX yang gagal dibuang di sana)."}


def dump_plan_body(plan: dict, director: dict | None) -> dict:
    """The plan a dump holds: the final plan minus internal records, plus the three information keys the reveal page reads (openings, teaser_decision, hook_options),
    built from the Director document.  Pure."""
    body = {k: v for k, v in plan.items() if k not in _DUMP_DROP and not str(k).startswith("_")}
    body.setdefault("range_locked", bool(plan.get("range_locked")))
    body["end_sting"] = bool(plan.get("end_sting", True))
    body.setdefault("teaser", None)
    if director:
        ops = sorted([o for o in director.get("openers") or [] if isinstance(o, dict)], key=lambda o: o.get("rank") or 99)[:4]
        body["openings"] = [{"rank": o.get("rank"), "t": o.get("s"), "end": o.get("e"), "text": o.get("text"), "total": o.get("total"),
                             "scores": {k: (v or {}).get("score") for k, v in (o.get("scores") or {}).items()}, "evidence": o.get("note") or ""} for o in ops]
        dec = director.get("decision") or {}
        first = next((o for o in director.get("openers") or [] if o.get("id") == dec.get("first_id")), None) or {}
        body["teaser_decision"] = {"use": dec.get("mode") == "teaser" and bool(plan.get("teaser")), "mode": dec.get("mode"), "rule": dec.get("rule"),
                                   "chosen_rank": first.get("rank"), "margin": dec.get("margin"), "reason": dec.get("reason")}
        body["hook_options"] = [h.get("text") for h in director.get("hooks") or [] if isinstance(h, dict) and h.get("text")]
    return json.loads(json.dumps(body, default=str))


def build_dump_envelope(rec: dict, plan: dict, *, source_id: str, moment: str | None, start_s: float, end_s: float, director_doc: dict | None = None) -> dict:
    """The p5-plan-1 envelope of a Director plan.  `range` is the range that will be rendered (after start_trim / end room)."""
    return {"schema": P5_SCHEMA, "origin": "llm", "source_id": source_id, "moment": moment, "range": [round(float(start_s), 3), round(float(end_s), 3)],
            "director": rec.get("director_run") or {}, "plan": dump_plan_body(plan, director_doc)}


def write_dump(path, env: dict) -> Path:
    """Atomic write (tmp file + os.replace), UTF-8, indent 1, never over an existing file (the hash protocol: a plan file is never replaced)."""
    p = check_dump_target(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(env, ensure_ascii=False, indent=1), encoding="utf-8")
    if p.exists():                                     # created by someone else while we worked
        tmp.unlink(missing_ok=True)
        raise PlanArgError("dump_exists", f"--dump-plan: berkas sudah ada, tidak ditimpa: {p}")
    os.replace(tmp, p)
    return p


def blind_clip_entry(rec: dict, run_dir: Path, *, moment: str, plan_sha256: str | None, sfx_seed: str | None, fingerprint: dict) -> dict | None:
    """One `blind_clips` entry of range_report.json (spec section 4) for the final clip of `rec`; None when nothing was rendered."""
    fin = rec.get("final")
    if not fin or not (rec.get("files") or {}).get("video"):
        return None
    try:
        import blind_test as BT
        qa = BT.qa_summary(rec)
    except Exception:  # noqa: BLE001
        qa = {"status": rec.get("status"), "hard_fails": [h.get("id") for h in rec.get("hard_fails") or []], "gates": {}, "duration_s": fin.get("duration"),
              "handover": rec.get("handover")}
    p = (fin.get("plan") or rec.get("plan") or {})
    return {"moment": moment, "video": str((Path(run_dir) / rec["files"]["video"]).resolve()), "slug": fin.get("slug"),
            "start_s": round(float(p.get("start_s") or rec.get("source_start") or 0.0), 3), "end_s": round(float(p.get("end_s") or rec.get("source_end") or 0.0), 3),
            "plan_sha256": plan_sha256, "sfx_seed": sfx_seed, "clip_id": None, "qa": qa, "fingerprint": fingerprint}


# --------------------------------------------------------------------------------------------- KUALITAS WP7: quality verdict + K6 self-review
RAGU_MAX_RATIO = 0.05           # more than 5 % uncertain (ragu) caption words = NEEDS_REVIEW
SELF_REVIEW_MAX_LOOPS = 1       # K6: one drop + re-render pass at most
_AGENT_CHECK_MARK = "agent_checked_at"
# review_sheet.lint codes whose item must be struck out of the render (auto_drop) and that are about an SFX without a valid justification
_UNJUSTIFIED_CODES = ("tanpa_justifikasi", "pemicu_ragu", "tanpa_putusan_juri", "verdict_audio_dipakai_tanpa_dengar")


def _gate_status(q: dict | None, gid: str) -> str:
    for g in (q or {}).get("gates") or []:
        if isinstance(g, dict) and g.get("id") == gid:
            return str(g.get("status") or "").upper()
    return ""


def review_findings(q: dict | None) -> list[dict]:
    """The review_sheet.lint findings the pipeline stored in its quality record (`quality["review"]["lint"]`).  When the pipeline also hands over the review record itself
    (`quality["rec"]`), lint runs again on it so the answer is current.  Never raises."""
    if not isinstance(q, dict):
        return []
    rec = q.get("rec")
    if isinstance(rec, dict):
        try:
            import review_sheet as RS
            return list(RS.lint(rec))
        except Exception:  # noqa: BLE001
            pass
    return [f for f in ((q.get("review") or {}).get("lint") or []) if isinstance(f, dict)]


def assess_quality(q: dict | None, *, qa_hard_fails=(), plan_check: dict | None = None, unresolved: list[dict] | None = None, agent_checked: bool = True) -> dict:
    """PURE.  The final verdict of one rendered clip from the pipeline's quality record `q` (pipeline.v8_finish_quality) -> {"status", "reasons", "handover", "ragu_ratio"}.

    status NEEDS_REVIEW when: a doubtful (ragu) word is in the title or in the first 3 s, the hook is not whole (`hook.sentence_complete`), an SFX without a valid
    justification is still in the clip, ragu words are > 5 % of the caption words, the pipeline itself said NEEDS_REVIEW, a hard QA gate failed, an auto-drop finding
    could not be struck out, or the external plan's title is not clear.  handover = {"ok", "reasons"}: false for everything above except the 5 % rule (that one is a
    status only, the owner resolves it on "Cek kata ini") and always false while `q` is missing (an old / quality-off render can never be handed over)."""
    reasons: list[str] = []
    hand: list[str] = []
    if not isinstance(q, dict) or not q:
        why = "catatan kualitas pipeline tidak ada (render tanpa mode kualitas): klip tidak bisa diserahkan"
        return {"status": "NEEDS_REVIEW", "reasons": [why], "handover": {"ok": False, "reasons": [why]}, "ragu_ratio": None}
    reasons += [str(r) for r in q.get("reasons") or []]
    cap = q.get("captions") or {}
    n_words, n_ragu = cap.get("n_words"), cap.get("n_ragu")
    ratio = (float(n_ragu) / float(n_words)) if n_words and n_ragu is not None else None
    if ratio is not None and ratio > RAGU_MAX_RATIO:
        reasons.append(f"kata ragu {ratio * 100:.1f}% dari caption (batas {RAGU_MAX_RATIO * 100:.0f}%)")
    title = q.get("title") or {}
    if "ragu_di_judul" in (title.get("codes") or []):
        msg = ("kata ragu di judul: " + str((title.get("detail") or {}).get("ragu_di_judul") or "")).strip()
        reasons.append(msg)
        hand.append(msg)
    findings = review_findings(q)
    early = [f for f in findings if f.get("code") == "ragu_awal"]
    if early:
        msg = "kata ragu di 3 dtk pertama: " + "; ".join(str(f.get("detail")) for f in early[:3])
        reasons.append(msg)
        hand.append(msg)
    if _gate_status(q, "hook.sentence_complete") == "FAIL":
        msg = "hook tidak utuh: kalimat pertama terpotong atau tidak selesai (hook.sentence_complete)"
        reasons.append(msg)
        hand.append(msg)
    left = list(unresolved) if unresolved is not None else [f for f in findings if f.get("auto_drop")]
    unj = [f for f in left if f.get("code") in _UNJUSTIFIED_CODES]
    if unj:
        msg = "SFX tanpa justifikasi / juri masih ada: " + "; ".join(f"{f.get('item_id')} ({f.get('code')})" for f in unj[:4])
        reasons.append(msg)
        hand.append(msg)
    other = [f for f in left if f not in unj]
    if other:
        msg = "elemen yang tidak bisa dibenarkan belum dibuang: " + "; ".join(f"{f.get('kind')} {f.get('item_id')} ({f.get('code')})" for f in other[:4])
        reasons.append(msg)
        hand.append(msg)
    hf = [str(x) for x in qa_hard_fails or []]
    if hf:
        msg = "gate QA keras gagal: " + ", ".join(hf[:6])
        reasons.append(msg)
        hand.append(msg)
    if isinstance(plan_check, dict):
        tc = plan_check.get("title_check") or {}
        if tc and tc.get("ok") is False:
            msg = "judul plan eksternal tidak jelas: " + str(tc.get("why") or ",".join(tc.get("codes") or []))[:160]
            reasons.append(msg)
            hand.append(msg)
    pre = ((q.get("handover") or {}).get("reasons") or []) if isinstance(q.get("handover"), dict) else []
    hand += [str(r) for r in pre if _AGENT_CHECK_MARK not in str(r)]          # the "agent has not read the sheet" reason is answered by the self-review itself
    if not isinstance(q.get("handover"), dict) or not q.get("handover"):
        hand.append("pipeline tidak mengisi pemeriksaan serah (handover_ok)")
    if not agent_checked:
        hand.append("lembar review belum ditandai dibaca agen")
    hand = list(dict.fromkeys(hand))
    reasons = list(dict.fromkeys(reasons + hand))
    return {"status": "NEEDS_REVIEW" if reasons else "OK", "reasons": reasons, "handover": {"ok": not hand, "reasons": hand}, "ragu_ratio": ratio}


def drop_plan_items(plan: dict, findings: list[dict]) -> tuple[dict, list[dict]]:
    """PURE.  Strike the plan items the review_sheet.lint findings (auto_drop) point at.  SFX are matched by id, else by kind; VFX the same by id / preset (the plan must
    carry its own explicit `vfx` list, else the renderer derives them and a plan edit cannot remove one).  Pinned and user items are never removed.
    Returns (new plan, dropped rows)."""
    new = dict(plan)
    dropped: list[dict] = []
    for key in ("sfx", "vfx"):
        items = list(plan.get(key) or [])
        if not items:
            continue
        gone: set[int] = set()
        for f in findings:
            if not f.get("auto_drop") or f.get("kind") != key:
                continue
            iid = str(f.get("item_id"))
            for i, x in enumerate(items):
                if i in gone or x.get("pinned") or str(x.get("src") or "") == "user":
                    continue
                name = str(x.get("kind") if key == "sfx" else x.get("preset"))
                if str(x.get("id")) == iid or (x.get("id") in (None, "") and name == iid):
                    gone.add(i)
                    dropped.append({"_type": key, "kind": name, "t": x.get("t"), "reject": f.get("code"), "reject_detail": f.get("detail"), "by": "self_review", "id": x.get("id")})
                    break
        if gone:
            new[key] = [x for i, x in enumerate(items) if i not in gone]
    return new, dropped


def write_self_review_files(entry: dict, verdict: dict, self_drops: list[dict], *, unresolved: list[dict]) -> dict:
    """Stamp the review sheet as read by the agent, put the final hand-over verdict into it and write `<slug>-dropped.md` ("yang kubuang dan kenapa", K6 step 4) next to it.
    Returns {"review_json", "review_md", "dropped_md"} (names that exist).  Never raises: a missing file is just not listed."""
    out: dict = {}
    video = entry.get("video")
    outdir = Path(entry.get("outdir") or (Path(str(video)).parent if video else "."))
    slug = str(entry.get("slug") or "")
    q = entry.get("quality") or {}
    rj, rm, dm = outdir / f"{slug}-review.json", outdir / f"{slug}-review.md", outdir / f"{slug}-dropped.md"
    lines = [f"# Yang kubuang dan kenapa: {slug}", "", "Dibuat otomatis oleh auto_clip (self-review K6, setelah render).", ""]
    base = [str(s) for s in ((q.get("review") or {}).get("dropped_summary") or [])]
    lines += ["## Dibuang pipeline, aturan dan juri", ""] + ([f"- {s}" for s in base] or ["- (tidak ada)"]) + [""]
    lines += ["## Dibuang self-review (render ulang)", ""]
    for d in self_drops:
        at = f" {float(d['t']):.2f} dtk sumber" if d.get("t") is not None else ""
        lines.append(f"- {str(d['_type']).upper()} {d.get('kind')}{at} dibuang: {d.get('reject')} [{str(d.get('reject_detail') or '')[:140]}]")
    if not self_drops:
        lines.append("- (tidak ada)")
    lines += ["", "## Belum bisa dibenarkan", ""]
    lines += [f"- {f.get('kind')} {f.get('item_id')}: {f.get('code')} ({str(f.get('detail'))[:140]})" for f in unresolved] or ["- (tidak ada)"]
    lines += ["", "## Putusan serah", "", f"- Status: {verdict['status']}", f"- {'BOLEH diserahkan' if verdict['handover']['ok'] else 'TIDAK boleh diserahkan'}"]
    lines += [f"  - {r}" for r in verdict["handover"]["reasons"]]
    try:
        dm.parent.mkdir(parents=True, exist_ok=True)
        dm.write_text("\n".join(lines) + "\n", encoding="utf-8")
        out["dropped_md"] = dm.name
    except OSError:
        pass
    try:
        import review_sheet as RS
        if rj.is_file():
            ts = RS.mark_agent_checked(rj, by="auto_clip.self_review")
            rv = json.loads(rj.read_text(encoding="utf-8"))
            rv["handover"] = dict(verdict["handover"])
            rv["agent_checked_at"] = ts
            rv["dropped_summary"] = list(rv.get("dropped_summary") or []) + [f"{str(d['_type']).upper()} {d.get('kind')} dibuang self-review: {d.get('reject')}" for d in self_drops]
            rj.write_text(json.dumps(rv, ensure_ascii=False, indent=1), encoding="utf-8")
            rm.write_text(RS.to_markdown(rv), encoding="utf-8")
            out.update(review_json=rj.name, review_md=rm.name)
    except Exception:  # noqa: BLE001 - the sheet is documentation, the verdict is already in rec["handover"]
        pass
    return out


def judge_discard_line(js: dict | None) -> str:
    """One line for REPORT.md: how much of the director's proposal the judge threw away (it shows how wild the director is)."""
    js = js or {}
    if not js:
        return "juri: tidak ada data"

    def pc(x):
        return "-" if x is None else f"{100 * float(x):.0f}%"
    return (f"juri: usulan director {js.get('n_proposed', 0)}, dipertahankan {js.get('n_kept', 0)}, dibuang juri {js.get('n_dropped_judge', 0)}, dibuang aturan {js.get('n_dropped_rules', 0)}; "
            f"discard SFX {pc(js.get('discard_rate_sfx'))}, VFX {pc(js.get('discard_rate_vfx'))}" + ("; BELUM DINILAI (--no-judge)" if js.get("unjudged") else ""))


# --------------------------------------------------------------------------------------------- one clip
def make_clip(idx: int, cand: dict, *, sid: str, sdir: Path, words_all: list[dict], duration: float, project: dict,
              run_dir: Path, work_root: Path, ctx: Ctx, progress, max_fix: int, render: bool, template=None) -> dict:
    import ai_director as ad
    import caption_proof
    import pipeline
    tag = f"clip{idx:02d}"
    cdir = work_root / tag
    cdir.mkdir(parents=True, exist_ok=True)
    rec: dict = {"index": idx, "id": cand["id"], "title": cand.get("title"), "why": cand.get("note"),
                 "source_start": cand["source_start"], "source_end": cand["source_end"], "score": cand.get("score"),
                 "safety": cand.get("_safety"), "watch": (cand.get("ai") or {}).get("watch"), "steps": []}
    c0 = len(ad.CALLS)
    dmark = {"t": time.time(), "c": c0}                # where the Director / plan work starts: P5 wall time + calls of the plan (set again right before it)

    locked = bool(cand.get("range_locked"))
    trim_mode = str(cand.get("start_trim", "auto"))
    ext = cand.get("edit_plan")                        # P5 --plan-json: an external plan replaces the Director (no hook / plan / teaser model call)
    shared_dir = work_root.parent / "_shared"          # P5 --share-words: the clip words and the start_trim windows of every render of this source
    tcache = shared_dir if cand.get("share_words") else cdir
    source = (ROOT / project["source_path"]).resolve()
    end_room = None
    if cand.get("vfx_pack"):                           # --vfx-pack: the renderer reads the per-clip pack from candidate["v2"]
        cand = dict(cand, v2={**(cand.get("v2") or {}), "vfx_pack": cand["vfx_pack"]})
    plan_trim = bool(cand.get("p5_trim"))               # P5: a plan dump / an external plan check also measures the start (CPU) without a render
    story = None                                        # Story4: the composer's story drives the clip (range, cuts, teaser, beats); None = Director v2 as before
    if cand.get("story") and ext is None and ad.engine_of(template) == "v2" and not cand.get("no_director") and bool(words_all):
        ok_s, why_s = ad.story_use(cand["story"], cand.get("story_mode"), template)
        if ok_s:
            story = cand["story"]
            s0_, e0_ = story_range_of(story)
            cand = dict(cand, source_start=s0_, source_end=e0_, range_locked=True, story_active=True)
            locked = True
            ctx.log(f"[{tag}] story4 ({why_s}): {story.get('mode')} {s0_:.1f}-{e0_:.1f}s, {len(story.get('cuts') or [])} cut")
        else:
            rec["story_skipped"] = why_s
            ctx.log(f"[{tag}] story4 tidak dipakai: {why_s}")
            cand = dict(cand, story=None, story_active=False)
    if (render or plan_trim) and source.is_file() and bool(cand.get("range_locked")) and not cand.get("no_aligned_plan_words"):
        words_all, rec["plan_words"] = aligned_plan_words(source, project, cand, words_all, ctx, tag)      # P5 v4 (A): plan / Director / render read the same words
    if story is not None:                               # the story was made on VTT times: move its edges onto the plan words (aligned when the render has them), then check again
        try:
            if (rec.get("plan_words") or {}).get("source") == "caption_asr":
                story = ad.story_resnap(story, words_all)
            story = ad.story_recheck(story, words_all, sid=sid, tpl=template)
            if story.get("status") != "ok":
                raise ValueError("; ".join(story.get("errors") or [story.get("fallback_reason") or "cerita tidak valid"])[:200])
            s0_, e0_ = story_range_of(story)
            cand = dict(cand, source_start=s0_, source_end=e0_, story=story)
            rec["story"] = ad.story_compact(story)
        except Exception as exc:  # noqa: BLE001 - the clip falls back to the Director on the seed range
            ctx.warn(f"[{tag}] story4 gagal di kata ter-align ({_redact(str(exc))[:160]}): Director v2 biasa pada rentang awal")
            rec["story_skipped"] = f"gagal saat render: {_redact(str(exc))[:120]}"
            seed0, seed1 = story_seed_range(story, cand)
            cand = dict(cand, source_start=seed0, source_end=seed1, story=None, story_active=False)
            story = None
    trim_on = (render or plan_trim) and trim_mode != "off"
    dres = None
    v2_on = ad.engine_of(template) == "v2" and not cand.get("no_director") and bool(words_all) and ext is None
    if v2_on:                                          # Director v2: ONE opening decision + beat sheet; its apply_opening picks the start (start_trim inside)
        if trim_on:
            progress(1, "Merapikan ekor klip (start_trim)…")
            cand, end_room = _trim_range(cand, source=source, cdir=tcache, words_all=words_all, project=project, locked=locked, render=render, ctx=ctx, tag=tag, rec=rec, start=False)
        dmark.update(t=time.time(), c=len(ad.CALLS))
        progress(2, "Director v2: kalimat pembuka + beat sheet…")
        dres = run_director(cand, sid=sid, sdir=sdir, words_all=words_all, duration=duration, template=template, mp4=source if (trim_on and source.is_file()) else None, ctx=ctx, tag=tag)
        if dres.get("engine") != "v2":
            rec["director_error"] = dres.get("error")
            dres = None
            if story is not None:                      # no Director = no story: the wide raw range must not be rendered as it is
                seed0, seed1 = story_seed_range(story, cand)
                cand = dict(cand, source_start=seed0, source_end=seed1, story=None, story_active=False)
                story = None
                rec.pop("story", None)
                rec["story_skipped"] = "Director v2 gagal: rentang awal dipakai"
    rec["engine"] = "external" if ext is not None else ("v2" if dres is not None else "v1")
    if dres is not None:
        cand = dres["cand"]
        if story is not None:
            cand = dict(cand, story=story, story_active=True)
        plan = dres["plan"]
        hooks = {"hooks": dres["hooks"], "cold_open": None}
        hook_text = dres["title"]["text"] or str(cand.get("hook") or cand.get("title") or "")[:40].upper()
        best = next((h for h in dres["hooks"] if str(h["text"]).upper() == hook_text.upper()), None) or (dres["hooks"][0] if dres["hooks"] else None)
        rec["source_start"] = cand["source_start"]
        rec["hook"] = {"chosen": hook_text, "options": [h["text"] for h in hooks["hooks"]], "cold_open": None}
        rec["range_locked"] = locked
        ctx.log(f"[{tag}] hook: {hook_text} ({dres['title']['source']}, " + ("sama dengan kalimat pertama" if dres["title"].get("consistent") else "BEDA dengan kalimat pertama") + ")"
                + (" (range locked by the user)" if locked else ""))
    else:
        if trim_on:                                    # before the hook / plan: they (and the SFX plan) then use the final range
            progress(1, "Merapikan awal klip (start_trim)…")
            cand, end_room = _trim_range(cand, source=source, cdir=tcache, words_all=words_all, project=project, locked=locked, render=render, ctx=ctx, tag=tag, rec=rec,
                                         start=True, end=not v2_on)
            if v2_on and end_room is None:
                end_room = rec.get("end_room")
        dmark.update(t=time.time(), c=len(ad.CALLS))
        progress(2, "Membuat hook…")
        if ext is not None:                # P5: the plan comes from the file, the validators below decide what survives
            plan, hook_text, rec["plan_check"] = apply_external_plan(ext, cand, words_all, duration, template=template, sid=sid, speakers=_speakers_of(sid))
            best, hooks = None, {"hooks": [], "cold_open": None}
            rec.update(plan_source="external", plan_sha256=cand.get("plan_sha256"))
            for r_ in rec["plan_check"]["rejected"]:
                ctx.warn(f"[{tag}] plan eksternal: {r_.get('what')} dibuang: {r_.get('why')}")
        elif cand.get("hook_title"):       # a title chosen by the user: no hook generation
            best, hooks = None, {"hooks": [], "cold_open": None}
            hook_text = " ".join(str(cand["hook_title"]).upper().split()[:6])
        else:
            hooks = ad.suggest_hooks(cand, words_all, source_id=sid, template=template)
            best = next((h for h in hooks["hooks"] if h.get("best")), None) or (hooks["hooks"][0] if hooks["hooks"] else None)
            hook_text = best["text"] if best else str(cand.get("hook") or cand.get("title") or "")[:40].upper()
        rec["hook"] = {"chosen": hook_text, "options": [h["text"] for h in hooks["hooks"]], "cold_open": hooks.get("cold_open")}
        rec["range_locked"] = locked
        ctx.log(f"[{tag}] hook: {hook_text}" + (" (range locked by the user)" if locked else ""))

        if ext is None:
            progress(10, "Menyusun edit plan…")
            plan = ad.plan_edit(cand, words_all, hook_text, duration=duration, source_id=sid, template=template, allow_meme_sfx=bool(cand.get("allow_meme_sfx")))
            if best and (best.get("title_en") or best.get("title_id")):
                plan["title_en"], plan["title_id"] = best.get("title_en", ""), best.get("title_id", "")
    if (render or plan_trim) and trim_mode != "off":
        try:
            import start_trim as ST
            if not locked and plan.get("start_s") is not None and abs(float(plan["start_s"]) - float(cand["source_start"])) > 0.05:
                # validate_plan snaps start_s to a VTT word (- LEAD_S): re-measure it with energy, so the VTT error does not come back
                sp2 = ST.refine_start(source, float(plan["start_s"]), hint=_vtt_word_at(words_all, float(plan["start_s"])), locked=False, cache_dir=tcache,
                                      device=None if render else "cpu", prompt=str(project.get("title", ""))[:120], pinned_t=[float(x["t"]) for x in plan.get("sfx") or [] if x.get("pinned")],
                                      log=lambda m: ctx.log(f"[{tag}] {m}"))
                plan["start_s"] = sp2.start_s
                if sp2.start_s < float(cand["source_start"]):
                    cand = dict(cand, source_start=sp2.start_s)
                rec["start_trim_plan"], rec["source_start"] = sp2.as_dict(), cand["source_start"]
            n_out = _move_sfx_out(plan, float(plan.get("start_s") or cand["source_start"]), float(cand["source_end"]), "di luar rentang klip (start_trim)", "start_trim")
            if n_out:
                ctx.log(f"[{tag}] {n_out} SFX non-pinned di luar rentang dicatat di sfx_rejected")
            if end_room is not None and not end_room.get("sting_room"):
                plan["end_sting"] = False
                ctx.warn(f"[{tag}] end sting dimatikan: {'; '.join(end_room.get('warnings') or ['tidak ada ruang ekor'])}")
        except Exception as exc:  # noqa: BLE001
            ctx.log(f"[{tag}] start_trim plan step dilewati ({type(exc).__name__}: {str(exc)[:100]})")
    tz_used = None
    try:                                   # opening teaser (template intro.mode == "teaser"): the muted 3 s flash of the hook scene + the longer headline
        tpl_t = ad._tpl(template)
        if dres is not None:
            d_ = dres["decision"]
            ctx.log(f"[{tag}] opening: {d_['mode']} ({d_['rule']}): {d_['reason']}")
        if dres is not None and not use_legacy_teaser(cand):          # Director v2: the decision (or the owner's own pick) says what the teaser is
            tz_used = plan_director_teaser(plan, dres, cand, tpl_t, hook_text, best, words_all, ctx, tag)
        elif ext is None and tpl_t is not None and tpl_t["intro"]["mode"] == "teaser" and not cand.get("no_teaser"):          # no_teaser: the clip starts straight on its first sentence
            import teaser as _TZ
            tzc = tpl_t["intro"]["teaser"]
            span = tuple(best["span"]) if best and best.get("span") else (tuple(cand["teaser_span"]) if cand.get("teaser_span") else None)
            rng = _TZ.teaser_range(span, float(cand["source_start"]), float(cand["source_end"]), float(plan.get("start_s") or cand["source_start"]),
                                   plan.get("end_s"), float(tzc["seconds"]), float(tzc["min_clip_s"]))
            head = str(cand.get("teaser_text") or (best or {}).get("headline") or hook_text or "").strip()     # teaser_text: the headline the owner chose on the review page
            if rng and head:
                plan["teaser"] = {"from_s": rng[0], "to_s": rng[1]}
                plan["opening_hook"] = head
                plan["opening_emph"] = list(cand.get("teaser_emph") or (best or {}).get("emph") or _TZ.pick_emph(head, None, int(tzc["emph_words"])))
                ctx.log(f"[{tag}] teaser {rng[0]:.2f}-{rng[1]:.2f}s (muted) headline: {head}" + ("" if (best or {}).get("headline") else " (short hook, no context headline)"))
                tz_used = {"from_s": rng[0], "to_s": rng[1], "kind": "legacy", "opener_id": None, "headline": head, "source": "owner" if dres is not None else "legacy", "muted": bool(tzc.get("mute")),
                           "text": " ".join(str(w["t"]) for w in words_all if w["e"] > rng[0] and w["s"] < rng[1]), "payoff_s": None}
            else:
                ctx.log(f"[{tag}] no teaser: " + ("no safe 3 s window" if head else "no hook text"))
    except Exception as exc:  # noqa: BLE001 - the teaser is a bonus: a failure here must never stop the clip
        ctx.log(f"[{tag}] teaser planning failed ({type(exc).__name__}: {exc})")
    director_full = None
    if dres is not None:                   # the data the hook gates and the Review page read: title, the sentence heard first, teaser, decision with its reason
        director_full = dres["director"]
        opening_rec = build_opening_record(director_full, dres.get("opening"), start_s=float(plan.get("start_s") or cand["source_start"]), words_all=words_all, title=hook_text,
                                           title_source=title_source_of(cand), teaser=tz_used, teaser_text=(tz_used or {}).get("text"), payoff_s=(tz_used or {}).get("payoff_s"))
        import hook_engine as _H
        plan["opening"], plan["director"] = opening_rec, _H.compact(director_full)
        rec["opening"], rec["director"], rec["director_source"] = opening_rec, plan["director"], dres.get("source")
        try:
            (cdir / "director.json").write_text(json.dumps({"director": director_full, "opening": opening_rec, "fx_rejected": plan.get("fx_rejected"), "engine": "v2"},
                                                           ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        except OSError:
            pass
    if cand.get("singing"):             # inside a song only real silence may be skipped: no jump cut over a held note
        import singing
        vp = singing.voiced_points(sdir, float(cand["source_start"]), float(cand["source_end"]))
        plan["keep_pauses_at"] = sorted(set(list(plan.get("keep_pauses_at") or []) + singing.keep_points(cand["singing"], float(cand["source_start"])) + vp))
        rec["singing"] = cand["singing"]
        ctx.log(f"[{tag}] nyanyi: {len(cand['singing'])} bagian, {len(vp)} titik suara yang tidak boleh di-jump-cut")
    if story is not None:                              # same record as the external plan: rec["plan_check"]["cuts"]
        _c_ok, c_rep, c_rows = apply_plan_cuts({}, [list(c) for c in plan.get("cuts") or []], float(cand["source_start"]), float(cand["source_end"]))
        if plan.get("teaser"):
            c_rep["out_s_estimate"] = round(c_rep["out_s_estimate"] + float(plan["teaser"]["to_s"]) - float(plan["teaser"]["from_s"]), 3)
        rec["plan_check"] = {"cuts": c_rep, "ok": True, "rejected": c_rows, "notes": "story4", "story_out_s": story.get("out_s")}
        rec["story"] = ad.story_compact(story)
    rec["template"] = (template or {}).get("id") if isinstance(template, dict) else template
    rec["plan"] = {k: v for k, v in plan.items() if not k.startswith("_")}
    if director_full is not None:
        rec["plan"]["director_json"] = director_full          # the full document (rubric, decision, beats, fx): only here, the render loops carry the compact `director`
    rec["director_run"] = director_run_record(ad.CALLS[dmark["c"]:], time.time() - dmark["t"], agent="external" if ext is not None else "llm")   # P5: who made the plan, time, cost
    if ext is not None:
        rec["director_run"]["plan_sha256"] = cand.get("plan_sha256")
    if cand.get("dump_plan"):          # P5 --dump-plan: the plan the Director made, written BEFORE the render so a failed render still leaves it (never overwrites)
        d_start, d_end = float(plan.get("start_s") or cand["source_start"]), float(plan.get("end_s") or cand["source_end"])
        env_ = build_dump_envelope(rec, rec["plan"], source_id=sid, moment=cand.get("moment_key"), start_s=d_start, end_s=d_end, director_doc=director_full)
        rec["dump_plan"] = str(write_dump(cand["dump_plan"], env_))
        ctx.log(f"[{tag}] plan dump: {rec['dump_plan']}")
    if not render:
        rec["cost_ai"] = ad.cost_summary(ad.CALLS[c0:])["cost"]
        rec["status"] = "PLAN_ONLY"
        return rec

    start, end = float(cand["source_start"]), float(cand["source_end"])
    progress(14, "Whisper menghitung waktu kata…")
    names = pipeline.v4_known_names(source) if hasattr(pipeline, "v4_known_names") else []
    prompt = (str(project.get("title", ""))[:120] + (". " + ", ".join(names[:12]) if names else ""))[:220]
    import start_trim as _ST
    pre = min(1.5, start)                              # ASR with pre-roll: a short first word right at the cut keeps its context (else Whisper drops "Tour")
    wcache = tcache / f"words-pre{int(pre * 100)}-{int(start * 100)}-{int((end - start) * 100)}.json"
    tcache.mkdir(parents=True, exist_ok=True)
    raw_words = pipeline.v2_transcribe_words(source, start - pre, end - start + pre, wcache, prompt=prompt)
    words = _ST.shift_words(raw_words, pre)
    words = _enforce_opener_first_word(words, raw_words, pre, rec, cand, hook_text, plan, start, trim_mode, ctx, tag, dres)
    if end_room and end_room.get("last_word_end_s") is not None and end_room.get("case") != "fallback":
        words, n_clamped = _ST.clamp_tail_words(words, float(end_room["last_word_end_s"]) - start)       # the last sound by ENERGY, not Whisper's stretched word end
        if n_clamped:
            ctx.log(f"[{tag}] {n_clamped} kata di ekor dikoreksi ke akhir suara terakhir ({float(end_room['last_word_end_s']):.2f} dtk sumber)")
            rec["tail_words_clamped"] = n_clamped
    rec["words_raw"] = len(words)
    if hasattr(pipeline, "v4_clean_words"):   # generic clean-up: names (safe ones), the show's own spelling, "-apa" fragments
        words = pipeline.v4_clean_words(words, pipeline.v4_known_names(source, strong_only=True), pipeline.v4_detect_spelling(source))

    progress(24, "Proofreading caption (AI + re-ASR)…")
    before, after = caption_proof._context(sdir, start, end)
    if names:
        before = "Nama yang disebut di video ini: " + ", ".join(names) + ". " + before
    proofed, changes = caption_proof.proof_words(words, before, after, audio_path=source, audio_offset=start, check_model="medium")
    if hasattr(pipeline, "v4_learn_names"):
        learned = pipeline.v4_learn_names(source, changes)
        if learned:
            ctx.log(f"[{tag}] nama baru dipelajari untuk sumber ini: {learned}")
    accepted = [c for c in changes if c.get("status") == "accepted"]
    rec["caption_proof"] = {"accepted": accepted, "uncertain": uncertain_words(changes),
                            "errors": [c for c in changes if c.get("status") == "error"],
                            "overrides": caption_proof.make_overrides(words, changes) if accepted else []}
    for c in changes:
        ctx.log(f"[{tag}] proof {c.get('status')}: {c.get('old')!r} -> {c.get('new')!r} | {c.get('why')}")
    words = proofed
    laugh = _laugh_marks(sdir, start, end)

    opts: dict = {}
    if locked:                         # a user-chosen range is final: no ending decision, no tail extension, no start trimming
        opts.update({"ending_mode": "punchline", "tail_extend_s": 0.0, "range_locked": True})
    if cand.get("singing"):            # a clip with a song: only real silence is ever skipped (no laugh-gap trimming either: it cut a sung part that sounded like laughter)
        opts["laugh_trim"] = False
    history: list[dict] = []
    singing_max_s = 125.0              # QA hard duration limit for a clip that holds a whole song (the usual limit is 60 s)
    cur_plan = plan
    if trim_mode != "off":                             # a clip word that straddles the plan's begin: the begin moves back to that word's start - 0.08 s
        nb, lead_warn = _ST.check_lead(words, max(0.0, float(cur_plan.get("start_s") or start) - start))
        if lead_warn:
            cur_plan["start_s"] = round(start + nb, 3)
            rec.setdefault("warnings", []).extend(lead_warn)
            ctx.warn(f"[{tag}] {lead_warn[0]}")
    def render_pass(loop: int, slug: str, base: float, opts_: dict, plan_: dict) -> tuple[dict, list[str]]:
        """One render of `plan_` -> (entry, sfx guard violations).  KUALITAS WP7: the entry also keeps what the pipeline's quality mode produced (quality record, judge stats,
        captions summary, the output folder), the self-review below reads it."""
        progress(base, "Render" + (f" (perbaikan {loop})" if loop else "") + "…")
        t0 = time.time()
        result = render_once(pipeline=pipeline, project=project, cand=cand, words=words, plan=plan_, opts=opts_, slug=slug,
                             laugh=laugh, log=lambda m: ctx.log(f"[{tag}] {m}"), tail_checker=tail_safety_checker(sid))
        video, ass = Path(result["video"]), Path(result["ass"]) if result.get("ass") else None
        entry = {"loop": loop, "slug": slug, "video": str(video), "ass": str(ass) if ass else None, "srt": result.get("srt"),
                 "render_s": round(time.time() - t0), "duration": result.get("duration"), "options": dict(opts_),
                 "plan": json.loads(json.dumps(plan_, default=str)), "speaker": speaker_notes(result, pipeline)}
        entry["quality"], entry["judge_stats"], entry["captions_info"], entry["outdir"] = (result.get("quality"), result.get("judge_stats"), result.get("captions"), result.get("outdir"))
        rep_sfx = result.get("sfx_report") or {}
        entry["sfx"] = {k: rep_sfx.get(k) for k in ("events", "dropped", "planned_events", "pinned_planned", "pinned_placed", "plan_sfx", "plan_pinned", "speech_ref_lu", "end_sting", "duck")}
        entry["whisper_filter"] = result.get("whisper_filter")
        entry["title_panel"], entry["title_zone"] = result.get("title_panel"), result.get("title_zone")
        entry["ending"] = result.get("ending")
        viol = sfx_guard(plan_, result)          # P0.1 assertion: final events >= pinned, never zero when the plan has events
        entry["sfx_guard"] = viol
        entry["vfx_guard"] = vfx_guard(plan_, result)           # VFX wajib: planned = rendered
        entry["vfx_report"] = result.get("vfx_report")
        if entry["vfx_guard"]:
            ctx.warn(f"[{tag}] VFX guard loop {loop}: {entry['vfx_guard']}")
        return entry, viol

    def qa_pass(entry: dict, loop: int, base: float, plan_: dict) -> None:
        video, ass = Path(entry["video"]), Path(entry["ass"]) if entry.get("ass") else None
        progress(base + 8, "QA objektif (clip_qa, blink)…")
        qa_dir = cdir / f"qa{loop}"
        entry["qa"] = run_qa(video, ass, qa_dir, ctx, sfx_expect=len(plan_.get("sfx") or []), sfx_pinned=sum(1 for x in (plan_.get("sfx") or []) if x.get("pinned")),
                           max_dur=(singing_max_s if cand.get("singing") else None))
        entry["blink"] = run_blink(video, ass, qa_dir, ctx)
        entry["qa_dir"] = str(qa_dir)
        if cand.get("ai_review", True) is False:      # P5 --no-ai-review: the render is not judged by the model that may have made the plan
            entry["review"] = {"issues": [], "plan_patch": {}, "skipped": True}
        else:
            progress(base + 14, "AI mereview hasil render…")
            try:
                prox = _proxy(video, cdir / f"proxy{loop}.mp4")
                entry["review"] = ad.review_render(prox, plan_, words_all, source_id=sid)
            except Exception as exc:  # noqa: BLE001
                entry["review"] = {"issues": [], "plan_patch": {}, "error": str(exc)[:200]}
                ctx.warn(f"[{tag}] review AI gagal: {exc}")

    for loop in range(max_fix + 1):
        slug = f"ac-{sid}-{run_dir.name}-{tag}" + (f"-fix{loop}" if loop else "")
        base = 28 + loop * 22
        entry, viol = render_pass(loop, slug, base, opts, cur_plan)
        if viol:
            ctx.warn(f"[{tag}] SFX guard loop {loop}: {viol}")
            if loop >= 1:                          # a fix-loop render that lost SFX is rejected: the previous version stays the best
                entry["rejected"] = "; ".join(viol)
                history.append(entry)
                ctx.log(f"[{tag}] loop {loop} rejected ({entry['rejected']}); keeping the previous render")
                break
        qa_pass(entry, loop, base, cur_plan)
        history.append(entry)
        f, w = _qa_counts(entry["qa"])
        rev = entry["review"]
        sev = [i for i in rev.get("issues", []) if i.get("severity") in ("high", "med")]
        ctx.log(f"[{tag}] loop {loop}: hard fail {f}, warn {w}, blink high {(entry['blink'] or {}).get('high', '?')}, review issues {len(rev.get('issues', []))} ({len(sev)} med/high)")
        if loop >= max_fix:
            break
        n_opts, n_plan, applied, unfixable = derive_fixes(entry["qa"], opts, cur_plan)
        if cand.get("user_edits"):      # Edit Video: user-locked ranges/text are never changed by the fix loop; blocked fixes are only reported
            import edit_render
            n_opts, n_plan, blocked = edit_render.guard_fix(cand["user_edits"], opts, cur_plan, n_opts, n_plan)
            entry["locked_blocked"] = blocked
            if blocked:
                ctx.warn(f"[{tag}] fix diblok (editan user terkunci): {blocked}")
        entry["applied_fixes"], entry["unfixable_gates"] = applied, unfixable
        patch = rev.get("plan_patch") or {}
        patched = False
        if patch and any(v for v in patch.values()) and sev:
            try:
                start_s_ = float(cur_plan.get("start_s") or cand["source_start"])
                iss_src = [dict(i, t=float(i["t"]) + start_s_) for i in rev.get("issues", []) if i.get("t") is not None]   # review times are render seconds, the plan is in source seconds
                n_plan = ad.apply_plan_patch(n_plan, patch, words_all, cand, issues=iss_src)
                entry["patch_log"] = n_plan.get("_patch_log")
                n_plan = {k: v for k, v in n_plan.items() if not k.startswith("_")}
                patched = True
                applied.append("plan_patch AI: " + ", ".join(k for k, v in patch.items() if v and k != "notes"))
            except Exception as exc:  # noqa: BLE001
                ctx.warn(f"[{tag}] plan_patch ditolak: {exc}")
        n_plan = guard_plan_sfx(cur_plan, n_plan, lambda m: ctx.log(f"[{tag}] {m}"))
        n_plan = guard_plan_vfx(cur_plan, n_plan, lambda m: ctx.log(f"[{tag}] {m}"))
        if not applied and not patched:
            break
        opts, cur_plan = n_opts, n_plan
    best_entry = min([e for e in history if not e.get("rejected")] or history, key=_score)
    # ---- KUALITAS K6: self-review.  The review sheet the pipeline wrote is read here (lint + hand-over), what cannot be justified is struck out and the clip is rendered
    # again ONCE (SELF_REVIEW_MAX_LOOPS), then the final verdict (status, handover, "yang kubuang dan kenapa") is written.
    self_drops: list[dict] = []
    sr_info: dict = {"loops": 0, "rerender": None, "error": None}
    findings0 = review_findings(best_entry.get("quality"))
    todo = [f for f in findings0 if f.get("auto_drop")]
    if todo and SELF_REVIEW_MAX_LOOPS > 0 and not best_entry.get("rejected"):
        new_plan, dropped_now = drop_plan_items(best_entry.get("plan") or cur_plan, todo)
        if dropped_now:
            sr_info["loops"] = 1
            loop_i = len(history)
            slug_rv = f"ac-{sid}-{run_dir.name}-{tag}-rv"
            ctx.log(f"[{tag}] self-review: {len(dropped_now)} elemen dicoret ({', '.join(str(d['kind']) + ' ' + str(d['reject']) for d in dropped_now[:4])}); render ulang sekali")
            try:
                e2, viol2 = render_pass(loop_i, slug_rv, 92, best_entry.get("options") or opts, new_plan)
                e2["self_review_of"] = best_entry["loop"]
                if viol2:
                    e2["rejected"] = "; ".join(viol2)
                    history.append(e2)
                    ctx.warn(f"[{tag}] render ulang self-review kehilangan SFX ({e2['rejected']}); versi sebelumnya dipakai")
                else:
                    qa_pass(e2, loop_i, 92, new_plan)
                    history.append(e2)
                    f_old, f_new = _qa_counts(best_entry.get("qa"))[0], _qa_counts(e2.get("qa"))[0]
                    if f_new <= f_old:
                        best_entry = e2
                        self_drops = dropped_now
                        sr_info["rerender"] = e2["slug"]
                    else:
                        ctx.warn(f"[{tag}] render ulang self-review lebih buruk di QA ({f_new} vs {f_old} hard fail); versi sebelumnya dipakai")
            except Exception as exc:  # noqa: BLE001 - the first render stays; the clip then simply is not handed over
                sr_info["error"] = f"{type(exc).__name__}: {_redact(str(exc))[:160]}"
                ctx.warn(f"[{tag}] render ulang self-review gagal: {sr_info['error']}")
    qa = best_entry.get("qa")
    hard_fail = [g for g in (qa or {}).get("gates", []) if g.get("hard") and g.get("status") == "FAIL"]
    rec.update(status="OK" if qa and not hard_fail else "NEEDS_REVIEW", hard_fails=[{"id": g["id"], "name": g["name"], "value": g.get("value")} for g in hard_fail],
               best_loop=best_entry["loop"], loops=[{k: v for k, v in e.items() if k not in ("plan",)} for e in history], final=best_entry)
    if qa is None:
        rec["status"] = "NEEDS_REVIEW"
        rec["hard_fails"] = [{"id": "qa.missing", "name": "QA tidak berjalan", "value": ""}]
    left = [f for f in review_findings(best_entry.get("quality")) if f.get("auto_drop")]
    verdict = assess_quality(best_entry.get("quality"), qa_hard_fails=[g["id"] for g in hard_fail] + (["qa.missing"] if qa is None else []), plan_check=rec.get("plan_check"),
                             unresolved=left)
    if verdict["status"] != "OK":
        rec["status"] = "NEEDS_REVIEW"
    files_sr = write_self_review_files(best_entry, verdict, self_drops, unresolved=left) if best_entry.get("quality") else {}
    q_final = best_entry.get("quality") or {}
    rec["handover"] = dict(verdict["handover"])                     # ok False = never marked ready / handed over / registered in a blind test
    rec["ready"] = bool(verdict["handover"]["ok"] and rec["status"] == "OK")
    rec["needs_review"] = {"status": verdict["status"], "reasons": verdict["reasons"]}
    rec["judge_stats"] = best_entry.get("judge_stats") or q_final.get("judge_stats")
    rec["captions_sidecar"] = (q_final.get("captions") or {}).get("sidecar")
    rec["quality"] = {"status": q_final.get("status"), "reasons": q_final.get("reasons"), "captions": q_final.get("captions"), "title": q_final.get("title"),
                      "gates": q_final.get("gates"), "ragu_ratio": verdict["ragu_ratio"], "review": q_final.get("review"), "files": files_sr} if q_final else None
    rec["self_review"] = {**sr_info, "dropped": self_drops, "files": files_sr, "findings_before": [{k: f.get(k) for k in ("item_id", "kind", "code", "auto_drop")} for f in findings0]}
    if self_drops:
        rec.setdefault("dropped_by_self_review", self_drops)
    if verdict["status"] != "OK":
        ctx.log(f"[{tag}] NEEDS_REVIEW: " + "; ".join(verdict["reasons"])[:300])
    rec["cost_ai"] = ad.cost_summary(ad.CALLS[c0:])["cost"]
    return rec


def collect_clip_files(rec: dict, run_dir: Path, slug: str) -> None:
    fin = rec["final"]
    src_video = Path(fin["video"])
    name = f"clip{rec['index']:02d}_{slug}"
    dst = run_dir / f"{name}.mp4"
    shutil.copy2(src_video, dst)
    files = {"video": dst.name}
    if fin.get("srt") and Path(fin["srt"]).is_file():
        shutil.copy2(fin["srt"], run_dir / f"{name}.srt")
        files["srt"] = f"{name}.srt"
    if fin.get("ass") and Path(fin["ass"]).is_file():
        shutil.copy2(fin["ass"], run_dir / f"{name}.ass")
        files["ass"] = f"{name}.ass"
    thumb = run_dir / f"{name}.png"
    t = min(1.2, float(fin.get("duration") or 3) / 3)
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{t:.2f}", "-i", str(dst), "-frames:v", "1",
                    "-vf", "scale=360:-2", str(thumb)], check=False)
    if thumb.is_file():
        files["thumb"] = thumb.name
    dj = (Path(fin["qa_dir"]).parent / "director.json") if fin.get("qa_dir") else None
    if dj is not None and dj.is_file():                    # Director v2: the whole document (rubric, decision, beats, fx) next to the clip, for P5 and debugging
        shutil.copy2(dj, run_dir / f"{name}.director.json")
        files["director"] = f"{name}.director.json"
    qd = Path(fin.get("qa_dir", ""))
    for nm in ("QA_REPORT.md", "contact_sheet.png"):
        if (qd / nm).is_file():
            shutil.copy2(qd / nm, run_dir / f"{name}_{nm}")
            files[nm] = f"{name}_{nm}"
    rdir = Path(fin.get("outdir") or src_video.parent)               # KUALITAS: review sheet, "yang kubuang dan kenapa", quality record and caption sidecar of the final render
    for key, suffix in (("review_md", "review.md"), ("review_json", "review.json"), ("dropped", "dropped.md"), ("quality_json", "quality.json"), ("captions", "captions.json")):
        src_q = rdir / f"{fin.get('slug')}-{suffix}"
        if src_q.is_file():
            shutil.copy2(src_q, run_dir / f"{name}_{suffix}")
            files[key] = f"{name}_{suffix}"
    rec["files"] = files


def human_checks(rec: dict) -> list[str]:
    out = []
    st = rec.get("story")
    if isinstance(st, dict) and st.get("segments"):
        out.append(f"story4: {len(st['segments'])} bagian, {len(st.get('cuts') or [])} cut, out {st.get('out_s')} dtk, keyakinan {st.get('confidence')}"
                   + (" (teaser: " + str((st.get('teaser') or {}).get('text'))[:60] + ")" if st.get("teaser") else "") + ".")
    elif rec.get("story_skipped"):
        out.append(f"story4 tidak dipakai: {rec['story_skipped']}.")
    ho = rec.get("handover")
    if isinstance(ho, dict):
        if ho.get("ok"):
            out.append("Serah: lembar review sudah dibaca agen (self-review), tidak ada alasan yang menahan klip ini.")
        else:
            out.append("TIDAK boleh diserahkan: " + "; ".join(str(r) for r in ho.get("reasons") or [])[:400])
    for d in (rec.get("self_review") or {}).get("dropped") or []:
        out.append(f"Self-review membuang {str(d.get('_type')).upper()} {d.get('kind')} ({d.get('reject')}) lalu render ulang.")
    cp = rec.get("caption_proof") or {}
    if cp.get("accepted"):
        out.append(f"Caption: {len(cp['accepted'])} kata diubah AI (sudah dicek ke re-ASR, tapi belum didengar manusia): "
                   + "; ".join(f"{c['old']} -> {c['new']}" for c in cp["accepted"][:8]))
    else:
        out.append("Caption: tidak ada koreksi AI yang diterima; teks tetap hasil Whisper medium, belum diproofread manusia.")
    if cp.get("uncertain"):
        out.append("Kata ragu-ragu (AI curiga salah, re-ASR tidak setuju, TIDAK diubah): "
                   + "; ".join(f"{c['old']} ?-> {c['new']}" for c in cp["uncertain"][:8]))
    if cp.get("errors"):
        out.append("Caption proofreader gagal jalan (teks mentah dipakai): " + str(cp["errors"][0].get("why", ""))[:120])
    fin = rec.get("final") or {}
    sp = fin.get("speaker") or {}
    if sp.get("multi_face_shots"):
        out.append(f"Speaker tracking: shot {sp['multi_face_shots']} punya 3+ wajah, pembicara dipilih dari gerak mulut (tidak ada skor kepercayaan). Cek crop-nya.")
    if sp.get("low_conf_shots"):
        out.append("Speaker tracking: keyakinan rendah di " + ", ".join(f"shot {x['shot']} ({x['conf']})" for x in sp["low_conf_shots"]) + ". Cek crop-nya.")
    if sp.get("fallback_shots"):
        out.append("Speaker tidak yakin, dipakai fallback: " + ", ".join(f"shot {x['shot']} {x['how']}" for x in sp["fallback_shots"]) + ".")
    if sp.get("blur_fill_shots"):
        out.append(f"Shot {sp['blur_fill_shots']} dibuat layout lebar (blur-fill): tanpa wajah, split-screen kecil, atau pembicara tidak yakin.")
    if sp.get("max_upscale_x") and sp["max_upscale_x"] > 1.6:
        out.append(f"Upscale sampai {sp['max_upscale_x']}x dari sumber 1080p: wajah bisa terlihat lembek.")
    qa = fin.get("qa") or {}
    warned = {g["id"]: g for g in qa.get("gates", []) if g.get("status") == "WARN"}
    for gid, msg in (("framing.fill", "Kemungkinan split-screen / inset di atas backdrop blur (sharp-fill rendah)."),
                     ("framing.wide_shots", "Banyak frame wide-shot (wajah kecil)."),
                     ("framing.face_present", "Wajah sering tidak terdeteksi."),
                     ("visual.sharpness", "Ketajaman di bawah batas kalibrasi (upscale lembek?)."),
                     ("caption.wer", "Caption berbeda dari re-ASR (WER > 30%): periksa kata demi kata."),
                     ("caption.sync_p95", "Sebagian caption telat/cepat > 250 ms.")):
        if gid in warned:
            out.append(f"{msg} ({gid}: {warned[gid].get('value')})")
    if (fin.get("blink") or {}).get("high"):
        out.append(f"blink_check menemukan {fin['blink']['high']} temuan HIGH (lihat blink_strip di folder QA).")
    for i in ((fin.get("review") or {}).get("issues") or [])[:6]:
        out.append(f"AI @{i.get('t')}s [{i.get('severity')}]: {i.get('what')}")
    for g in rec.get("hard_fails") or []:
        out.append(f"GATE KERAS GAGAL: {g['id']} ({g.get('value')})")
    out.append("SFX/musik/zoom tidak bisa dinilai mesin: dengarkan seluruh klip sekali sebelum diunggah.")
    return out


# --------------------------------------------------------------------------------------------- reports
def write_reports(report: dict, run_dir: Path) -> None:
    (run_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    L = [f"# Auto Clip: {report['title']}", "",
         f"Sumber `{report['source_id']}` | {report['started']} | biaya AI ${report['cost']['total']:.4f} | {report['elapsed_s']} dtk", ""]
    for r in report["clips"]:
        L += [f"## {r['index']:02d}. {r.get('title')}  [{r['status']}]", "",
              f"- Momen: sumber {r['source_start']:.1f}-{r['source_end']:.1f} dtk. {r.get('why') or ''}",
              f"- Hook: **{(r.get('hook') or {}).get('chosen')}** (opsi: {', '.join((r.get('hook') or {}).get('options', []))})"]
        sf = r.get("safety") or {}
        L.append(f"- Aman umum (AI): {sf.get('safe')} / {sf.get('category')} - {sf.get('reason')}")
        fin = r.get("final") or {}
        qa = fin.get("qa") or {}
        if qa:
            L += ["", "| Gate | Status | Nilai |", "|---|---|---|"]
            for g in qa.get("gates", []):
                if g.get("status") in ("FAIL", "WARN"):
                    L.append(f"| {g['id']} | {g['status']}{' (keras)' if g.get('hard') else ''} | {g.get('value')} |")
            L.append(f"\nHard fail {qa.get('n_fail')}, warn {qa.get('n_warn')}. Loop terbaik: {r.get('best_loop')} dari {len(r.get('loops', []))}.")
        if isinstance(r.get("handover"), dict):
            L.append(f"- Serah: {'BOLEH' if r['handover'].get('ok') else 'TIDAK boleh'}" + ("" if r["handover"].get("ok") else " - " + "; ".join(map(str, r["handover"].get("reasons") or []))[:300]))
            L.append(f"- {judge_discard_line(r.get('judge_stats'))}")
        if r.get("files"):
            L.append(f"- File: {r['files'].get('video')}")
        L += ["", "**Harus dicek manusia:**"] + [f"- {x}" for x in r.get("human_check", [])] + [""]
    if report.get("skipped"):
        L += ["## Kandidat dilewati", ""] + [f"- {s.get('title')}: {s['reason']}" for s in report["skipped"][:20]]
    if report.get("warnings"):
        L += ["", "## Peringatan", ""] + [f"- {w}" for w in report["warnings"]]
    (run_dir / "REPORT.md").write_text("\n".join(L), encoding="utf-8")

    e = html.escape
    cards = []
    for r in report["clips"]:
        f = r.get("files") or {}
        qa = (r.get("final") or {}).get("qa") or {}
        rows = "".join(f"<tr><td>{e(g['id'])}</td><td class={g['status']}>{g['status']}</td><td>{e(str(g.get('value')))}</td></tr>"
                       for g in qa.get("gates", []) if g.get("status") in ("FAIL", "WARN"))
        vid = f"<video controls preload='metadata' src='{e(f['video'])}' poster='{e(f.get('thumb', ''))}'></video>" if f.get("video") else ""
        cards.append(f"<section><h2>{r['index']:02d}. {e(str(r.get('title')))} <span class='tag {r['status']}'>{r['status']}</span></h2>"
                     f"<div class='row'>{vid}<div><p><b>Hook:</b> {e(str((r.get('hook') or {}).get('chosen')))}</p>"
                     f"<p><b>Momen:</b> {r['source_start']:.1f}-{r['source_end']:.1f} dtk. {e(str(r.get('why') or ''))}</p>"
                     f"<table><tr><th>Gate</th><th>Status</th><th>Nilai</th></tr>{rows}</table>"
                     f"<h3>Harus dicek manusia</h3><ul>{''.join('<li>' + e(x) + '</li>' for x in r.get('human_check', []))}</ul></div></div></section>")
    page = ("<!doctype html><meta charset=utf-8><title>Auto Clip</title><style>body{font:15px system-ui;background:#111411;color:#eeeae1;margin:24px;max-width:1100px}"
            "section{border:1px solid #2c332d;border-radius:12px;padding:16px;margin:16px 0;background:#191d19}.row{display:flex;gap:18px;flex-wrap:wrap}"
            "video{width:270px;border-radius:8px;background:#000}table{border-collapse:collapse}td,th{border:1px solid #2c332d;padding:3px 8px;text-align:left}"
            ".FAIL{color:#ec826e}.WARN{color:#e8bf67}.tag{font-size:12px;padding:2px 8px;border-radius:9px;background:#2c332d}.NEEDS_REVIEW{background:#5a3d33}.OK{background:#27492b}"
            "li{margin:3px 0}</style>"
            f"<h1>{e(report['title'])}</h1><p>Biaya AI ${report['cost']['total']:.4f}. Tidak ada yang dipublikasikan.</p>" + "".join(cards))
    (run_dir / "index.html").write_text(page, encoding="utf-8")


# --------------------------------------------------------------------------------------------- main entry
def resolve_template(choice, title: str, channel: str, words: list[dict], ctx: Ctx):
    """choice: None | podcast | vtuber | finance | <custom id> | auto.  The user's choice always wins; 'auto' runs templates.detect_template.
    Returns (template dict or None, detection info or None).  None = the engine defaults (identical to the podcast template)."""
    import templates as T
    if not choice:
        return None, None
    if str(choice).lower() == "auto":
        head = words[: min(len(words), 2500)]
        det = T.detect_template([{"text": w["t"]} for w in head], title, channel)
        ctx.log(f"template auto: {det['template']} ({det['confidence']:.2f}, {det['method']}): {det['why']}")
        return T.load_template(det["template"]), det
    warns: list[str] = []
    tpl = T.load_template(choice, warnings=warns)
    for w in warns:
        ctx.warn(f"template {choice}: {w}")
    return tpl, {"template": tpl["id"], "confidence": 1.0, "why": "chosen by the user", "method": "user"}


def run_auto_clip(source: str, n: int = 3, render: bool = True, out_dir: str | Path | None = None, *, progress=None,
                  log=None, max_fix: int = 2, template=None, director: str | None = None, vfx_pack: str | None = None, structure: str | None = None) -> dict:
    ctx = Ctx(progress, log)
    P = ctx.progress
    t_start = time.time()
    if not os.environ.get("AI_API_KEY", "").strip():
        raise RuntimeError("AI_API_KEY belum diset. Buka Pengaturan, isi base URL dan API key.")
    import ai_director as ad
    vid = youtube_id(source)
    url = source if source.startswith("http") else f"https://www.youtube.com/watch?v={vid}"
    n = max(1, min(8, int(n)))
    c_all = len(ad.CALLS)

    P(1, "Impor sumber…")
    with source_lock(vid):
        sdir = ensure_source(vid, url, ctx, _sub(1, 10, P))
        P(10, "Transkrip…")
        ensure_transcript(sdir, url, ctx, _sub(10, 24, P))

    P(25, "AI Director: scan momen + verifikasi video…")
    sid, tp, mp4, dur, rel = ad.source_info(sdir)
    words_all = ad.load_words(tp)
    dur = dur or (words_all[-1]["e"] + 1)
    try:
        info0 = json.loads((sdir / "source.info.json").read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        info0 = {}
    tpl, tpl_det = resolve_template(template, str(info0.get("title") or vid), str(info0.get("channel") or info0.get("uploader") or ""), words_all, ctx)
    res = ad.run_auto_edit(sdir, 12, watch=max(4, min(8, n * 2)), progress=_sub(25, 40, P), template=tpl, moment_hint=ad.parse_moment_hint(os.environ.get("CLIPPER_MOMENT_HINT")))
    cand_list = res["candidates"]
    skipped_pre: list[dict] = []
    if tpl is not None and tpl["id"] == "finance":    # safety: pure price predictions are not clipped
        keep = []
        for c in cand_list:
            blob = json.dumps(c.get("ai", {}), ensure_ascii=False) + " " + str(c.get("note", ""))
            if "PRICE_PREDICTION" in blob.upper():
                skipped_pre.append({"id": c["id"], "title": c.get("title"), "reason": "finance template: mostly a price prediction (not clipped)"})
            else:
                keep.append(c)
        cand_list = keep
    apply_singing(cand_list, sdir, words_all, dur, ctx)
    apply_min_duration(cand_list, words_all, sid, dur, ctx, template=tpl)
    picked, skipped = select_moments(cand_list, words_all, sid, n, ctx, template=tpl)
    skipped = skipped_pre + skipped
    if not picked:
        ctx.warn("Tidak ada momen yang lolos filter (durasi/aman/verdict).")
    ctx.log(f"Terpilih {len(picked)} momen: " + ", ".join(f"{c['id']} ({c['source_end'] - c['source_start']:.0f}s)" for c in picked))

    info = {}
    try:
        info = json.loads((sdir / "source.info.json").read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        pass
    title = info.get("title") or vid
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path(out_dir) if out_dir else OUTPUTS / vid / stamp
    run_dir.mkdir(parents=True, exist_ok=True)
    work_root = HERE / "work_autoclip" / vid / stamp
    work_root.mkdir(parents=True, exist_ok=True)
    import pipeline
    project = {"project_id": vid, "title": title, "source_url": url, "source_path": (sdir / "source.mp4").relative_to(ROOT).as_posix(),
               "transcript_path": rel, "audio_processing": pipeline.normalize_audio_settings(None)}
    if tpl is not None:
        project["template"] = tpl["id"]

    clips = []
    span = 55.0 / max(1, len(picked))
    mk_tpl = apply_director_options(tpl, director=director, vfx_pack=vfx_pack, structure=structure)         # --director / --vfx-pack / --structure (auto = the template's engine)
    story_ranges: list[tuple[float, float]] = []
    for k, cand in enumerate(picked, 1):
        p0 = 40 + span * (k - 1)
        if vfx_pack:
            cand = dict(cand, vfx_pack=vfx_pack)
        if mk_tpl is not None and ad.engine_of(mk_tpl) == "v2" and ad.story_cfg(mk_tpl)["structure"] != "off":      # Story4 without a Review step: same composer, same rules
            a0_, a1_ = float(cand["source_start"]), float(cand["source_end"])
            dup = next((r for r in story_ranges if (min(a1_, r[1]) - max(a0_, r[0])) > 0.4 * (a1_ - a0_)), None)
            if dup is not None:
                ctx.log(f"[clip{k:02d}] {cand['id']}: bahan sama dengan cerita sebelumnya, dilewati")
                continue
            st_ = compose_story_for(cand, words_all=words_all, sid=sid, tpl=mk_tpl, dur=dur, speakers=_speakers_of(sid), ctx=ctx, tag=f"clip{k:02d}")
            ok_, why_ = ad.story_use(st_, None, mk_tpl) if st_ else (False, "tanpa cerita")
            if ok_:
                cand = dict(cand, story=st_, story_mode=None)
                story_ranges.append(story_range_of(st_))
            elif st_:
                ctx.log(f"[clip{k:02d}] story4 tidak dipakai: {why_}")
        try:
            rec = make_clip(k, cand, sid=sid, sdir=sdir, words_all=words_all, duration=dur, project=project, run_dir=run_dir,
                            work_root=work_root, ctx=ctx, progress=_sub(p0, p0 + span, P), max_fix=max_fix, render=render, template=mk_tpl)
            if rec.get("final"):
                slug = re.sub(r"[^a-z0-9]+", "-", str(rec.get("title") or "clip").lower()).strip("-")[:40] or "clip"
                collect_clip_files(rec, run_dir, slug)
            rec["human_check"] = human_checks(rec) if rec.get("final") else ["Render tidak dijalankan (--no-render)."]
        except Exception as exc:  # noqa: BLE001
            ctx.warn(f"Klip {k} gagal: {_redact(str(exc))[:300]}")
            rec = {"index": k, "id": cand["id"], "title": cand.get("title"), "status": "FAILED", "error": _redact(str(exc))[:500],
                   "source_start": cand["source_start"], "source_end": cand["source_end"], "human_check": ["Klip gagal dibuat; lihat error."]}
        clips.append(rec)

    cost = ad.cost_summary(ad.CALLS[c_all:])
    report = {"source_id": vid, "title": title, "url": url, "n_requested": n, "render": render, "template": tpl["id"] if tpl else None, "template_detection": tpl_det,
              "started": datetime.fromtimestamp(t_start).isoformat(timespec="seconds"), "elapsed_s": round(time.time() - t_start),
              "out_dir": str(run_dir), "clips": clips, "skipped": skipped, "warnings": ctx.warnings,
              "models_used": sorted({c.get("model") for c in ad.CALLS[c_all:] if c.get("model")}),
              "cost": {"total": cost["cost"], "calls": cost["calls"], "cached_calls": cost["cached"], "failed_calls": cost["failed"],
                       "note": "Jumlah usage.cost dari ai_director (scan, watch, hooks, plan, safety, review). caption_proof tidak melaporkan biaya (kira-kira $0.002/klip)."},
              "key_logged": False}
    write_reports(report, run_dir)
    P(100, "Selesai")
    ctx.log(f"Selesai: {run_dir}")
    try:
        import db as _db
        _db.import_renders()   # register the new clips in clipper.db (idempotent)
    except Exception as exc:  # noqa: BLE001 - never fail the run because of the DB
        ctx.warn(f"DB import gagal: {type(exc).__name__}")
    return report


def _risk_flags(c: dict, skip_reason: str | None, template=None) -> list[dict]:
    flags: list[dict] = []
    dur = c["source_end"] - c["source_start"]
    lo, hi = min_duration(c, template), max_duration(c, template)
    if not (lo <= dur <= hi):
        flags.append({"code": "duration", "text": c.get("_min_dur_reason") or f"di luar durasi ({dur:.0f} dtk, batas {lo:.0f}-{hi:.0f} dtk)"})
    if c.get("singing"):
        flags.append({"code": "singing", "text": "ada nyanyian: klip dibiarkan sampai nyanyiannya selesai (maks 2 menit)"})
    if skip_reason and not flags:
        flags.append({"code": "skipped", "text": skip_reason})
    sf = c.get("_safety") or {}
    if sf and not sf.get("safe", True):
        flags.append({"code": "unsafe", "text": f"tidak aman untuk audiens umum ({sf.get('category')}): {sf.get('reason')}"})
    return flags


def run_plan_stage(source: str, n: int = 3, *, progress=None, log=None, template=None, job_id: str | None = None, director: str | None = None, vfx_pack: str | None = None,
                   structure: str | None = None, moment_hint: str | None = None) -> dict:
    """--stage plan: download -> transcript -> (cached speaker analysis) -> AI Director picks moments, then 4 hook options per candidate.  Everything goes to the DB
    (plan_store, status awaiting_choice); NOTHING is rendered, no encoder runs, and the process exits so the GPU lock is released while the owner chooses."""
    ctx = Ctx(progress, log)
    P = ctx.progress
    if not os.environ.get("AI_API_KEY", "").strip():
        raise RuntimeError("AI_API_KEY belum diset. Buka Pengaturan, isi base URL dan API key.")
    import ai_director as ad
    import plan_store as PS
    vid = youtube_id(source)
    url = source if source.startswith("http") else f"https://www.youtube.com/watch?v={vid}"
    n = max(1, min(8, int(n)))
    c_all = len(ad.CALLS)
    P(1, "Impor sumber…")
    with source_lock(vid):
        sdir = ensure_source(vid, url, ctx, _sub(1, 10, P))
        P(10, "Transkrip…")
        ensure_transcript(sdir, url, ctx, _sub(10, 24, P))
    P(25, "AI Director: scan momen + verifikasi video…")
    sid, tp, mp4, dur, rel = ad.source_info(sdir)
    words_all = ad.load_words(tp)
    dur = dur or (words_all[-1]["e"] + 1)
    try:
        info0 = json.loads((sdir / "source.info.json").read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        info0 = {}
    title = info0.get("title") or vid
    tpl, tpl_det = resolve_template(template, str(title), str(info0.get("channel") or info0.get("uploader") or ""), words_all, ctx)
    hint_d = ad.parse_moment_hint(moment_hint if moment_hint is not None else os.environ.get("CLIPPER_MOMENT_HINT"))
    hint_raw = hint_d["raw"] if hint_d else ""
    if hint_d:
        ctx.log(f"moment_hint: {hint_raw} | waktu {hint_d['times']} | kata kunci {hint_d['tokens']}")
    res = ad.run_auto_edit(sdir, 12, watch=max(4, min(8, n * 2)), progress=_sub(25, 55, P), template=tpl, moment_hint=hint_d)
    cand_list = res["candidates"]
    apply_singing(cand_list, sdir, words_all, dur, ctx)
    apply_min_duration(cand_list, words_all, sid, dur, ctx, template=tpl)
    picked, skipped = select_moments(cand_list, words_all, sid, n, ctx, template=tpl)
    why = {s["id"]: s["reason"] for s in skipped}
    picked_ids = {c["id"] for c in picked}
    ordered = sorted(cand_list, key=lambda c: -float(c.get("score", 0)))
    seg = PS.speaker_segments(sid)
    tid = tpl["id"] if tpl else (template if isinstance(template, str) and template != "auto" else "podcast")
    # the director template: the render stage always loads the chosen template (None = podcast), so the plan judges the openers with the same engine
    import templates as T
    dtpl = apply_director_options(tpl if tpl is not None else T.load_template(tid), director=director, vfx_pack=vfx_pack, structure=structure)
    v2_plan = ad.engine_of(dtpl) == "v2"
    P(58, f"Pembuka + opsi hook untuk {len(ordered)} kandidat…" if v2_plan else f"Opsi hook untuk {len(ordered)} kandidat…")

    def hooks_old(c):
        try:
            return ad.hook_options(c, words_all, 4, source_id=sid, template=tpl)["hooks"]
        except Exception as exc:  # noqa: BLE001 - a candidate without hooks can still be rendered with the owner's own text
            ctx.warn(f"hook {c['id']}: {_redact(str(exc))[:160]}")
            return []

    def director_for(c):
        """(director document or None, hooks).  Director v2: ONE model call per candidate scores the opening lines and writes the hooks (it replaces hook_options);
        a failure never blocks the plan: the old hook options are used and the candidate has no director."""
        if not v2_plan:
            return None, hooks_old(c)
        try:
            d = ad.direct_opening(c, words_all, source_id=sid, template=dtpl, range_locked=False)
            return d, PS.hooks_from_director(d)
        except Exception as exc:  # noqa: BLE001
            ctx.warn(f"director {c['id']}: {_redact(str(exc))[:160]} (pakai opsi hook lama)")
            return None, hooks_old(c)
    hooks_all: list[tuple[dict | None, list[dict]]] = []
    with cf.ThreadPoolExecutor(max_workers=3) as ex:
        for done, dh in enumerate(ex.map(director_for, ordered), 1):
            hooks_all.append(dh)
            P(58 + 36 * done / max(1, len(ordered)), f"pembuka {done}/{len(ordered)}")
    # Story4: the top candidates get a story (raw window -> HOOK / PREMIS / PEMBUKTIAN / PUNCHLINE + cuts); one that is used gets its opening judged again on the story range.
    # Flexible pick (Kotak run): the clips to render are chosen AFTER the stories, by `ad.choice_score` (scan score + usable story + funny signals; `fit: no` is demoted), and a
    # picked candidate that has no story yet gets one (fallback chain: next candidate) instead of silently going to Director v2 on the wrong moment.
    stories: dict[int, dict] = {}
    evaluated: set[int] = set()
    choice: dict[int, tuple[float, list[str]]] = {}
    use_story = bool(v2_plan and ad.story_cfg(dtpl)["structure"] != "off" and ordered)

    def story_for(k):
        c = ordered[k]
        h_ = (c.get("ai") or {}).get("hint") or {}
        st = compose_story_for(c, words_all=words_all, sid=sid, tpl=dtpl, dur=dur, speakers=seg, ctx=ctx, tag=f"cand{k}", hint_line=(hint_raw if h_ else ""))
        if not st:
            return k, None
        ok_s, why_s = ad.story_use(st, None, dtpl)
        st["used"], st["use_reason"] = ok_s, why_s
        if ok_s:                                   # the rubric / hooks of the story range (Review: Pembuka panel, title, gate data)
            try:
                r0, r1 = story_range_of(st)
                cs_ = dict(c, source_start=r0, source_end=r1, range_locked=True)
                dd2 = ad.direct_opening(cs_, words_all, source_id=sid, template=dtpl, range_locked=True)
                dd2 = copy.deepcopy(dd2)
                dd2["decision"] = ad.story_decision(st, dd2)
                st["_director"] = dd2
            except Exception as exc:  # noqa: BLE001 - the story still works without its own rubric: the seed document stays
                ctx.warn(f"cerita {c['id']}: pembuka rentang cerita gagal ({_redact(str(exc))[:120]})")
        return k, st

    def run_stories(idx):
        idx = [k for k in idx if k not in evaluated]
        evaluated.update(idx)
        if not idx:
            return
        with cf.ThreadPoolExecutor(max_workers=3) as ex:
            for k, st in ex.map(story_for, idx):
                if st:
                    stories[k] = st

    def range_of(k):
        st = stories.get(k)
        return story_range_of(st) if (st and st.get("used")) else (float(ordered[k]["source_start"]), float(ordered[k]["source_end"]))

    def choose():
        best_scan = max((float(c.get("score", 0)) for c in ordered), default=0.0)
        rows = []
        for k, c in enumerate(ordered):
            if c["id"] in why and not str(why[c["id"]]).startswith("tumpang tindih"):    # skipped by select_moments (duration, weak verdict, unsafe); "same material as a higher one" is judged here, on the final ranges
                continue
            sc, w = ad.choice_score(float(c.get("score", 0)), best_scan, stories.get(k), evaluated=k in evaluated) if use_story else (float(c.get("score", 0)), [f"skor scan {float(c.get('score', 0)):.0f}"])
            choice[k] = (sc, w)
            rows.append((sc, k))
        rows.sort(key=lambda r: -r[0])
        chosen: list[int] = []
        for _sc, k in rows:
            if len(chosen) >= n:
                break
            r0, r1 = range_of(k)
            if any(min(r1, range_of(k2)[1]) - max(r0, range_of(k2)[0]) > 0.4 * min(r1 - r0, range_of(k2)[1] - range_of(k2)[0]) for k2 in chosen):
                continue
            chosen.append(k)
        return chosen

    if use_story:
        n_story = min(len(ordered), max(6, 2 * n), 8)
        P(94, f"Cerita 4 bagian untuk {n_story} kandidat…")
        run_stories(range(n_story))
    chosen_k: list[int] = []
    for rnd in range(4):
        chosen_k = choose()
        todo = [k for k in chosen_k if use_story and k not in evaluated]
        unsafe = [k for k in chosen_k if "_safety" not in ordered[k]]
        for k in unsafe:                               # a candidate that rose into the picks was never safety-judged
            ordered[k]["_safety"] = judge_safety(ordered[k], words_all, sid)
            if not ordered[k]["_safety"]["safe"]:
                why[ordered[k]["id"]] = "tidak aman untuk audiens umum: " + str(ordered[k]["_safety"].get("reason"))
        if not todo and not any(not ordered[k]["_safety"]["safe"] for k in unsafe):
            break
        if todo:
            ctx.log(f"pilih: {len(todo)} kandidat naik ke daftar dan belum punya cerita, dinilai dulu (rantai fallback)")
            P(95, f"Cerita untuk {len(todo)} kandidat cadangan…")
            run_stories(todo)
    picked_ids = {ordered[k]["id"] for k in chosen_k}
    for k, c in enumerate(ordered):
        st = stories.get(k)
        if st and not st.get("used") and k in chosen_k:
            ctx.log(f"pilih: {c['id']} tanpa cerita ({st.get('use_reason')}); Director biasa")
    # the plan is written only now, in one go: the owner never sees a half-made plan (candidates without their hooks)
    plan_id = PS.create_plan(job_id=job_id, source_id=vid, source_url=url, source_title=title, template=tid, n_requested=n,
                             meta={"template_detection": tpl_det, "picked": sorted(picked_ids), "building": True})
    n_dir = 0
    n_story_used = 0
    for k, (c, (dd, hs)) in enumerate(zip(ordered, hooks_all)):
        st = stories.get(k)
        use_st = bool(st and st.get("used"))
        spk = sorted({x["speaker"] for x in seg if x["e"] > c["source_start"] and x["s"] < c["source_end"]})
        start0, end0 = c["source_start"], c["source_end"]
        if use_st:                                                 # the candidate IS the story: its range is the story's, the scan's seed is kept in ai.seed
            start0, end0 = story_range_of(st)
            dd = st.get("_director") or dd
            hs = PS.story_hooks(st, PS.hooks_from_director(dd) if dd else hs)
        elif dd and dd["decision"]["mode"] == "move_start":         # a clearly stronger line sits just before the start: the candidate starts there (the owner sees it on Review)
            start0 = float(dd["decision"]["start_s"])
        cc = dict(c, source_start=start0, source_end=end0)
        dur_ok = (min_duration(cc, tpl) <= float(st["out_s"]) <= max_duration(cc, tpl)) if use_st else min_duration(cc, tpl) <= end0 - start0 <= max_duration(cc, tpl)
        flags = _risk_flags(cc, why.get(c["id"]), tpl) if not use_st else []
        if c.get("_overlap_story"):
            flags.append({"code": "overlap_story", "text": f"bahan yang sama dengan cerita kandidat {c['_overlap_story']}"})
        h_ = (c.get("ai") or {}).get("hint")
        if h_:
            flags.append({"code": "hint", "text": f"cocok dengan petunjuk pemilik ({h_.get('match')}): skor +{h_.get('boost'):.0f}" + (", dibuat dari petunjuk" if h_.get("synthetic") else "")})
        if st and st.get("used") and st.get("confidence") == "low":
            flags.append({"code": "story_low", "text": "Cerita dipakai tapi kepercayaan rendah: dua sampel model tidak sepakat soal awal, akhir, atau isinya. Cek bagian dan cut di panel Cerita."})
        elif st and not st.get("used"):
            flags.append({"code": "story_no", "text": "Cerita tidak dipakai (" + str(st.get("use_reason") or st.get("fallback_reason") or "?")[:140] + "): klip lewat Director biasa."})
        ch_ = choice.get(k)
        ai_ = {"id": c["id"], "title": c.get("title"), "note": c.get("note"), "watch": (c.get("ai") or {}).get("watch"), "singing": bool(c.get("singing")), "_safety": c.get("_safety"),
               "hint": h_, "choice": {"score": ch_[0], "why": ch_[1], "picked": c["id"] in picked_ids} if ch_ else None}
        if st:
            ai_["seed"] = [float(c["source_start"]), float(c["source_end"])]
        cid = PS.add_candidate(plan_id, idx=k, key=str(c["id"]), start_s=start0, end_s=end0, score=c.get("score"), reason=(str(c.get("note") or "") + (" | Pilih: " + "; ".join(ch_[1]) if ch_ else ""))[:900],
                               title_hint=str(c.get("title") or ""), excerpt=PS.excerpt_of(words_all, start0, end0), speakers=spk,
                               risk_flags=flags, duration_ok=dur_ok, selected=c["id"] in picked_ids, ai=ai_)
        PS.add_hooks(cid, hs)
        if dd:
            PS.set_director(cid, dd)                                # also fills "Tanpa teaser" from the decision
            n_dir += 1
        if st:
            PS.set_story(cid, {k_: v for k_, v in st.items() if not k_.startswith("_")}, mode="auto" if use_st else "off")
            n_story_used += 1 if use_st else 0
        PS.set_default_hook(cid)
    cost = ad.cost_summary(ad.CALLS[c_all:])
    hc = [c for c in ad.CALLS[c_all:] if c.get("tag") == "hook_options" and not c.get("cached") and c.get("cost")]
    oc = [c for c in ad.CALLS[c_all:] if c.get("tag") == "opening_v2" and not c.get("cached") and c.get("cost")]
    PS.set_meta(plan_id, moment_hint=hint_raw or None, n_evaluated=len(evaluated), building=False, hook_call_cost_usd=round(sum(float(c["cost"]) for c in hc) / len(hc), 5) if hc else None,
                director_engine="v2" if v2_plan else "v1", n_director=n_dir, n_story=n_story_used,
                director_call_cost_usd=round(sum(float(c["cost"]) for c in oc) / len(oc), 5) if oc else None)
    PS.set_status(plan_id, "awaiting_choice", cost_usd=cost["cost"])
    P(100, f"Plan #{plan_id} siap dipilih ({len(ordered)} kandidat)")
    ctx.log(f"PLAN {plan_id} awaiting_choice | kandidat {len(ordered)} | biaya ${cost['cost']:.4f}")
    try:
        import notify
        notify.plan_ready(plan_id)
    except Exception as exc:  # noqa: BLE001 - the notification is optional
        ctx.log(f"notifikasi dilewati: {type(exc).__name__}")
    return {"plan_id": plan_id, "n_candidates": len(ordered), "cost": cost["cost"]}


def run_plan_render(plan_id: int, cand_ids: list[int] | None = None, *, progress=None, log=None, max_fix: int = 2, director: str | None = None, vfx_pack: str | None = None,
                    structure: str | None = None) -> list[dict]:
    """--stage render --plan <id>: render ONLY what the owner chose (or just `cand_ids`), each with the owner's locked range, hook (title), teaser headline and template."""
    ctx = Ctx(progress, log)
    import ai_director as ad
    import plan_store as PS
    import pipeline
    import templates as T
    plan = PS.get_plan(plan_id, with_words=False)
    if plan is None:
        raise RuntimeError(f"plan {plan_id} tidak ada")
    chosen = PS.chosen_for_render(plan_id)
    if cand_ids is not None:
        chosen = [c for c in chosen if c["plan_candidate_id"] in cand_ids]
    if not chosen:
        raise RuntimeError("tidak ada kandidat terpilih untuk dirender")
    vid = plan["source_id"]
    sdir = HERE / "sources" / vid
    sid, tp, _mp4, dur, rel = ad.source_info(sdir)
    words_all = ad.load_words(tp)
    dur = dur or (words_all[-1]["e"] + 1)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S") + "-plan"
    run_dir = OUTPUTS / vid / stamp
    run_dir.mkdir(parents=True, exist_ok=True)
    work_root = HERE / "work_autoclip" / vid / stamp
    work_root.mkdir(parents=True, exist_ok=True)
    out: list[dict] = []
    span = 95.0 / len(chosen)
    for k, ch in enumerate(chosen, 1):
        p0 = 2 + span * (k - 1)
        tpl = apply_director_options(T.load_template(ch["template"] or "podcast"), director=director, vfx_pack=vfx_pack, structure=structure)
        project = {"project_id": vid, "title": plan["source_title"] or vid, "source_url": plan["source_url"], "source_path": (sdir / "source.mp4").relative_to(ROOT).as_posix(),
                   "transcript_path": rel, "audio_processing": pipeline.normalize_audio_settings(None), "template": tpl["id"]}
        cand = {"id": ch["key"], "title": ch["title"], "note": ch["reason"] or ch["title"], "source_start": float(ch["source_start"]), "source_end": float(ch["source_end"]),
                "score": ch["score"], "_safety": None, "ai": {}, "range_locked": True, "hook_title": ch["title"], "teaser_text": ch["teaser_text"],
                "teaser_span": ch["teaser_span"], "teaser_span_hint": True, "teaser_emph": ch["emph"], "no_teaser": bool(ch.get("teaser_off")), "pinned_sfx": [], "allow_meme_sfx": False, "start_trim": "auto",
                "title_source": ch.get("title_source") or "ai", "director": ch.get("director"), "opening_pick": ch.get("opening_pick"), "force_teaser": bool(ch.get("force_teaser")),
                "story": ch.get("story"), "story_mode": ch.get("story_mode"), "ai": {"seed": ch.get("story_seed")} if ch.get("story_seed") else {}}
        if vfx_pack:
            cand["vfx_pack"] = vfx_pack
        PS.set_render_result(plan_id, ch["plan_candidate_id"], status="rendering")
        try:
            rec = make_clip(k, cand, sid=sid, sdir=sdir, words_all=words_all, duration=dur, project=project, run_dir=run_dir, work_root=work_root, ctx=ctx,
                            progress=_sub(p0, p0 + span, ctx.progress), max_fix=max_fix, render=True, template=tpl)
            slug = None
            if rec.get("final"):
                slug = re.sub(r"[^a-z0-9]+", "-", str(rec.get("title") or "clip").lower()).strip("-")[:40] or "clip"
                collect_clip_files(rec, run_dir, slug)
                slug = f"{run_dir.name}/clip{rec['index']:02d}_{slug}"          # run folder + file stem: how _link_plan_clips finds the clip row
            rec["human_check"] = human_checks(rec) if rec.get("final") else ["Render gagal."]
            rec["out_dir"] = str(run_dir)
            full = (rec.get("plan") or {}).get("director_json")
            if full:                                   # the Review page then shows what the render really used (decision for the locked range, beat sheet, fx)
                PS.set_director(ch["plan_candidate_id"], full, reset_teaser=False)
            if rec.get("story"):                       # ... and the story as it was rendered (edges moved onto the aligned words); what the compact form leaves out stays as it was
                PS.set_story(ch["plan_candidate_id"], {**(ch.get("story") or {}), **rec["story"]}, mode=None)
            st = "done" if rec.get("final") else "error"
            PS.set_render_result(plan_id, ch["plan_candidate_id"], status=st, slug=slug, error=None if st == "done" else str(rec.get("status")))
        except Exception as exc:  # noqa: BLE001
            ctx.warn(f"Kandidat {ch['key']} gagal: {_redact(str(exc))[:300]}")
            rec = {"index": k, "id": ch["key"], "title": ch["title"], "status": "FAILED", "error": _redact(str(exc))[:500]}
            PS.set_render_result(plan_id, ch["plan_candidate_id"], status="error", error=_redact(str(exc))[:300])
        out.append(rec)
    try:
        (run_dir / "plan_report.json").write_text(json.dumps({"plan_id": plan_id, "clips": out}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    try:
        import db as _db
        ctx.log("dashboard import: " + str(_db.import_renders()))
        _link_plan_clips(plan_id)
    except Exception as exc:  # noqa: BLE001
        ctx.warn(f"DB import gagal: {type(exc).__name__}")
    return out


def _link_plan_clips(plan_id: int) -> None:
    import plan_store as PS
    PS.link_clips(plan_id)
    if PS.maybe_finish(plan_id):
        try:
            import notify
            notify.render_done(plan_id)
        except Exception:  # noqa: BLE001 - the notification is optional
            pass


def add_intro_hold(mp4: Path, seconds: float) -> None:
    """Muted still of the first frame for `seconds`, then the clip starts (template intro.mode "hold"; default is NO intro).  Post-process on the finished file."""
    tmp = mp4.with_name(mp4.stem + "-hold.mp4")
    ms = int(seconds * 1000)
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(mp4), "-vf", f"tpad=start_mode=clone:start_duration={seconds:.2f}", "-af", f"adelay={ms}|{ms}",
           "-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "21", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(tmp)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:                                   # NVENC failed: x264 fallback
        cmd[cmd.index("h264_nvenc"):cmd.index("h264_nvenc") + 7] = ["libx264", "-preset", "medium", "-crf", "20"]
        r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("intro hold failed: " + r.stderr[-200:])
    shutil.move(str(tmp), str(mp4))


def load_story_json(text: str, words: list[dict], start: float, end: float, tpl: dict | None, sid: str = "") -> dict:
    """--story-json: a story document (story4-1 or the lab format; JSON text or @path).  Re-derived on `words` with ai_director.story_from_any (times, cuts, checks and the beat
    sheet are the code's own); an invalid story, or one for another range than --range (start / end more than 3 s apart), stops the run."""
    import ai_director as ad
    raw = Path(text[1:]).read_text(encoding="utf-8") if text.startswith("@") else text
    try:
        doc = json.loads(raw)
    except ValueError as exc:
        raise RuntimeError(f"--story-json bukan JSON: {exc}") from None
    try:
        st = ad.story_from_any(doc, words, sid=sid, tpl=tpl)
    except ValueError as exc:
        raise RuntimeError(f"--story-json tidak valid: {exc}") from None
    if st.get("status") != "ok":
        raise RuntimeError("--story-json gagal dicek: " + " | ".join((st.get("errors") or [st.get("fallback_reason") or "?"])[:5]))
    r0, r1 = story_range_of(st)
    if abs(r0 - float(start)) > 3.0 or abs(r1 - float(end)) > 3.0:
        raise RuntimeError(f"--story-json untuk rentang lain dari --range ({r0:.1f}-{r1:.1f} vs {float(start):.1f}-{float(end):.1f})")
    return st


def load_director_json(text: str, words: list[dict], start: float, end: float, tpl: dict | None) -> dict:
    """--director-json: a director document (JSON text or @path) written by something else (P5 blind test: Claude).  Validated with hook_engine.validate_director
    (JSON Schema + semantic rules) BEFORE anything is rendered; an invalid document stops the run with every error listed."""
    import hook_engine as H
    raw = Path(text[1:]).read_text(encoding="utf-8") if text.startswith("@") else text
    try:
        doc = json.loads(raw)
    except ValueError as exc:
        raise RuntimeError(f"--director-json bukan JSON: {exc}") from None
    if not isinstance(doc, dict):
        raise RuntimeError("--director-json harus berupa objek JSON")
    clip = doc.get("clip") if isinstance(doc.get("clip"), dict) else {}
    ww = [w for w in words if w["e"] >= start - 20.0 and w["s"] <= end + 20.0]
    errs = H.validate_director(doc, ww, {"tpl": tpl})
    if errs:
        raise RuntimeError("--director-json tidak valid: " + " | ".join(errs[:6]))
    if clip and (abs(float(clip.get("start_s", start)) - start) > 3.0 or abs(float(clip.get("end_s", end)) - end) > 3.0):
        raise RuntimeError("--director-json untuk rentang lain dari --range (start/end beda > 3 dtk)")
    return doc


def parse_sfx_json(text: str | None) -> list[dict]:
    """--sfx-json: a JSON list of {t (SOURCE seconds), kind, words?} or @path to such a file.  Everything given here is pinned."""
    if not text:
        return []
    raw = Path(text[1:]).read_text(encoding="utf-8") if text.startswith("@") else text
    data = json.loads(raw)
    if isinstance(data, dict):
        data = data.get("sfx") or []
    return [{"t": float(x["t"]), "kind": str(x["kind"]), **({"words": str(x["words"])} if x.get("words") else {})} for x in data if isinstance(x, dict) and "t" in x and "kind" in x]


def run_range(source: str, start: float, end: float, title: str, *, template="podcast", sfx: list[dict] | None = None, max_fix: int = 1,
              out_dir: str | Path | None = None, progress=None, log=None, note: str = "", hook_mode: str | None = None, intro_hold: float = 0.0,
              allow_meme_sfx: bool = False, render: bool = True, preview_meme: bool = False, teaser_text: str = "", teaser_span: tuple[float, float] | None = None,
              singing_flag: bool = False, no_teaser: bool = False, start_trim: str = "auto", director: str | None = None, vfx_pack: str | None = None,
              director_json: str | None = None, force_teaser: bool = False, plan_json: str | None = None, dump_plan: str | None = None, sfx_seed: str | None = None,
              share_words: bool = False, ai_review: bool = True, moment_key: str | None = None, extend_to_min: bool | None = None, no_judge: bool = False,
              structure: str | None = None, story_json: str | None = None, two_up: str | None = None) -> dict:
    """ONE clip from a range the user chose (rerender_extended.py, `--range`, the editor): the same make_clip path as the automatic mode, but
    the range is LOCKED (the Director only fills hook / SFX / edit plan inside it, never moves start or end, no tail extension) and the
    SFX in `sfx` are PINNED (the fix loop, the reviewer patch and the spacing policy can never remove or move them).
    hook_mode: None = the template's (persistent title at the top), "none", "intro", "persistent_top".
    director: "auto" (the template's engine) | "v1" | "v2".  vfx_pack: off | clean | hype | komik | cinematic.  director_json: a director document (JSON text or @path, P5
    blind test) that replaces the opening model call; it is validated first.  force_teaser: the old teaser_range teaser even when the Director decided none.
    no_teaser always wins.
    P5: plan_json (@path) = an external plan replaces the Director, no model call for hook / plan / teaser, its file SHA-256 goes to
    cand / rec / blind_clips; title "auto" = no fixed title, the Director picks it; dump_plan = path of the p5-plan-1 file the Director's plan is written to (never over an
    existing file, not together with plan_json); sfx_seed = seed of the SFX variants and the end sting (default: the render slug); share_words = the clip words and
    start_trim windows are cached in work_autoclip/<vid>/_shared; ai_review False = no AI review of the render; moment_key (m1) = adds `blind_clips` to range_report.json.
    extend_to_min (min duration 35 s, ai_director.extend_to_min): a range under the minimum is extended to its topic boundary (end first, then the start while it is the
    same topic and speaker) and the result goes to rec["extend_to_min"] (range_report.json).  None = ON for a P5 run (moment_key / dump_plan) and OFF for a plain --range,
    which stays exactly as given; True = the --extend-to-min flag; False = never.  Never together with plan_json (the plan's times are fixed).  A range that cannot reach the
    minimum is kept as given with a warning (the owner locked it), it is never filled.
    Raises PlanArgError (exit 2 in the CLI) for a bad plan file / flag combination, before anything is downloaded or rendered."""
    ctx = Ctx(progress, log)
    if moment_key is not None and not MOMENT_RE.match(str(moment_key)):
        raise PlanArgError("moment_key_invalid", "--moment-key harus cocok ^[A-Za-z0-9_-]{1,20}$ (contoh m1)")
    ext_loaded = load_plan_file(plan_json) if plan_json else None
    if dump_plan:
        check_dump_target(dump_plan, with_plan=ext_loaded is not None)
    title_auto = str(title or "").strip().lower() == "auto"
    import ai_director as ad
    import templates as T
    import pipeline
    vid = youtube_id(source)
    url = source if source.startswith("http") else f"https://www.youtube.com/watch?v={vid}"
    sdir = ensure_source(vid, url, ctx, _sub(1, 10, ctx.progress))
    sid, tp, _mp4, dur, rel = ad.source_info(sdir)
    words_all = ad.load_words(tp)
    dur = dur or (words_all[-1]["e"] + 1)
    tpl = apply_director_options(T.load_template(template), director=director, vfx_pack=vfx_pack, structure=structure)
    ext_rep = None
    end_incomplete = False
    do_ext = extend_to_min if extend_to_min is not None else bool(moment_key or dump_plan)
    if do_ext and ext_loaded is None and float(end) - float(start) < min_duration({"singing": singing_flag or None}, tpl):
        _c = {"id": "range", "source_start": float(start), "source_end": float(end), "range_locked": True, "singing": [{"s": 0, "e": 0}] if singing_flag else None}
        _c2, ext_rep = _AD.extend_to_min(_c, words_all, duration=dur, rules=_AD.duration_rules(tpl, _c), speakers=_AD._speakers_for(sid), force_locked=True)
        if _c2 is not None and ext_rep["status"] == "extended":
            ctx.log(f"--extend-to-min: {start:.2f}-{end:.2f} -> {_c2['source_start']:.2f}-{_c2['source_end']:.2f} ({ext_rep['reason']})")
            start, end = _c2["source_start"], _c2["source_end"]
        elif _c2 is None:
            ctx.warn(f"--extend-to-min: rentang {end - start:.1f} dtk tidak bisa mencapai {ext_rep['min_s']:.0f} dtk, dipakai apa adanya ({ext_rep['reason']})")
    elif do_ext and ext_loaded is not None:
        ctx.warn("--extend-to-min diabaikan: --plan-json membawa waktu yang tetap")
    end_rep = None
    if do_ext and ext_loaded is None and not singing_flag:        # tegas lucu 3: the END must be complete (last sentence + thought), up to the 2 min cap, never filler
        _ce = {"id": "range", "source_start": float(start), "source_end": float(end), "range_locked": True}
        _ce2, end_rep = _AD.extend_to_complete_ending(_ce, words_all, duration=dur, rules=_AD.duration_rules(tpl, _ce), speakers=_AD._speakers_for(sid), force_locked=True)
        if end_rep["status"] == "extended":
            ctx.log(f"akhir tuntas: {end:.2f} -> {_ce2['source_end']:.2f} ({end_rep['reason']})")
            end = _ce2["source_end"]
        elif end_rep["status"] == "incomplete":
            ctx.warn(f"ending_incomplete: {end_rep['reason']}")
            end_incomplete = True
    if ext_loaded is not None and float(end) - float(start) < min_duration({"singing": singing_flag or None}, tpl):
        # P5 v4 (C): an external plan's times are fixed, the range cannot be extended here, but the report says exactly what WOULD extend it (dry run, nothing is changed)
        try:
            _c = {"id": "range", "source_start": float(start), "source_end": float(end), "range_locked": True, "singing": [{"s": 0, "e": 0}] if singing_flag else None}
            _c2, ext_rep = _AD.extend_to_min(_c, words_all, duration=dur, rules=_AD.duration_rules(tpl, _c), speakers=_AD._speakers_for(sid), force_locked=True)
            ext_rep = dict(ext_rep, dry_run=True, note="plan eksternal: rentang tidak diubah; ini hanya saran")
            if _c2 is not None:
                ctx.warn(f"rentang plan {end - start:.1f} dtk di bawah minimum: perlu diperpanjang ke {_c2['source_start']:.2f}-{_c2['source_end']:.2f} ({ext_rep['reason']}); plan eksternal tidak diubah")
            else:
                ctx.warn(f"rentang plan {end - start:.1f} dtk di bawah minimum dan tidak bisa diperpanjang ({ext_rep['reason']})")
        except Exception as exc:  # noqa: BLE001
            ext_rep = {"status": "unavailable", "dry_run": True, "reason": f"{type(exc).__name__}: {str(exc)[:100]}"}
    if ext_loaded is not None:
        check_plan_target(ext_loaded, vid, float(start), float(end))
    try:
        info0 = json.loads((sdir / "source.info.json").read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        info0 = {}
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S") + "-range"
    run_dir = Path(out_dir) if out_dir else OUTPUTS / vid / stamp
    run_dir.mkdir(parents=True, exist_ok=True)
    work_root = HERE / "work_autoclip" / vid / stamp
    work_root.mkdir(parents=True, exist_ok=True)
    project = {"project_id": vid, "title": info0.get("title") or title, "source_url": url, "source_path": (sdir / "source.mp4").relative_to(ROOT).as_posix(),
               "transcript_path": rel, "audio_processing": pipeline.normalize_audio_settings(None), "template": tpl["id"]}
    v2: dict = {}
    preview_meme = bool(preview_meme or allow_meme_sfx)       # --meme-sfx is the old name of --preview-meme
    if preview_meme:
        v2["preview_meme"] = True
        ctx.warn("PREVIEW render: the unverified-licence meme SFX pack is allowed. Do NOT upload this file (Content ID).")
    else:                                                     # an upload render: pinned sounds that only exist in the meme pack are rejected with a warning
        import sfx_vibes as _V
        bad = [x for x in (sfx or []) if not _V.licence_clear(str(x.get("kind")))]
        if bad:
            ctx.warn(f"pinned SFX REJECTED (no licence-clear recording; use --preview-meme for a preview): {[(x['t'], x['kind']) for x in bad]}")
            sfx = [x for x in (sfx or []) if x not in bad]
    if no_judge:                                              # emergency switch: no SFX / VFX judge; the pipeline marks the clip `unjudged` and review_sheet.handover_ok refuses it
        v2.update({"fx_judge": False, "vfx_judge": False})
        ctx.warn("--no-judge: SFX / VFX tidak dinilai juri, klip ditandai unjudged dan TIDAK bisa diserahkan atau masuk uji buta.")
    if hook_mode == "none":
        v2["big_hook"] = False
    elif hook_mode == "intro":
        v2.update({"big_hook": True, "hook_persistent": False})
    elif hook_mode == "persistent_top":
        v2.update({"big_hook": True, "hook_persistent": True})
    if intro_hold > 0:
        v2["intro_hold_s"] = float(intro_hold)
    cand = {"id": f"range-{int(start * 100)}-{int(end * 100)}", "title": title, "note": (note or title) + " Rentang dikunci user: klip memakai seluruh rentang ini sampai topiknya selesai.",
            "source_start": float(start), "source_end": float(end), "score": 70.0, "_safety": None, "ai": {}, "range_locked": True,
            "hook_title": title, "pinned_sfx": list(sfx or []), "allow_meme_sfx": False, "v2": v2}
    if end_incomplete:
        cand["ending_incomplete"] = True                      # hard warning in the review sheet (v8_finish_quality), not filler
    cand["start_trim"] = start_trim                           # "auto": start_trim picks the cut (silence-only trim / mid-word back-extension), "off": the range as given
    cand["title_source"] = "owner"                            # --title is the owner's own title: the title-vs-audio gate only warns
    if title_auto or ext_loaded is not None:                  # --title auto / --plan-json: the title is not the owner's, the Director (or the plan file) chooses it
        cand.pop("hook_title", None)
        cand.update(title="", title_source="ai")
    if ext_loaded is not None:
        if title and not title_auto:
            ctx.warn("--title diabaikan: --plan-json membawa hook_title sendiri")
        cand.update(edit_plan=ext_loaded["plan"], hook_title=ext_loaded["plan"]["hook_title"], title=ext_loaded["plan"]["hook_title"], plan_sha256=ext_loaded["sha256"])
        cand["no_teaser"] = not bool(ext_loaded["plan"].get("teaser"))
        ctx.log(f"plan eksternal: {ext_loaded['path']} sha256 {ext_loaded['sha256'][:12]}")
    if sfx_seed:
        v2["sfx_seed"] = str(sfx_seed)
    cand.update(share_words=bool(share_words), ai_review=bool(ai_review))
    if dump_plan or ext_loaded is not None:
        cand["p5_trim"] = True                                # the plan is made on the range AFTER start_trim even without a render
    if dump_plan:
        cand["dump_plan"] = str(dump_plan)
    if moment_key:
        cand["moment_key"] = str(moment_key)
    if vfx_pack:
        cand["vfx_pack"] = vfx_pack
    if two_up:                                         # --two-up auto|off: stacked two-person layout (two_up.py); None = the template's framing.two_up
        cand["v2"] = {**(cand.get("v2") or {}), "two_up": str(two_up)}
    if force_teaser:
        cand["force_teaser"] = True
    if director_json:
        doc = load_director_json(director_json, words_all, float(start), float(end), tpl)
        cand["director"] = doc
    story_doc = None
    if story_json:                                            # --story-json: a story written elsewhere (lab / owner), re-derived on the words here, no composer call
        story_doc = load_story_json(story_json, words_all, float(start), float(end), tpl, sid)
    elif structure == "story4" and ext_loaded is None:        # --structure story4: the composer runs on the given range as its seed
        story_doc = compose_story_for(cand, words_all=words_all, sid=sid, tpl=tpl, dur=dur, speakers=_speakers_of(sid), ctx=ctx, tag="range")
        if story_doc is not None and not ad.story_use(story_doc, "story4", tpl)[0]:
            ctx.warn(f"--structure story4: cerita tidak dipakai ({story_doc.get('fallback_reason') or 'tidak valid'})")
            story_doc = None
    if story_doc is not None:
        r0_, r1_ = story_range_of(story_doc)
        story_doc.setdefault("seed", [float(start), float(end)])
        cand.update(story=story_doc, story_mode="story4", source_start=r0_, source_end=r1_, id=f"range-{int(r0_ * 100)}-{int(r1_ * 100)}", ai={"seed": [float(start), float(end)]})
        start, end = r0_, r1_
    if no_teaser:
        cand["no_teaser"] = True
    if teaser_text:                                           # the opening teaser: its headline and which scene of the source it flashes (e.g. the sung moment)
        cand["teaser_text"] = " ".join(str(teaser_text).upper().split())
    if teaser_span:
        cand["teaser_span"] = [float(teaser_span[0]), float(teaser_span[1])]
    try:                                                      # a range that holds singing: no jump cut over sound that only looks like a gap; QA allows up to 2 min
        import singing
        spans = singing.detect(sdir, float(start), float(end))
        if spans or singing_flag:
            cand["singing"] = spans or [{"s": float(start), "e": float(end), "src": "flag"}]
            ctx.log(f"nyanyi di rentang: {[(x['s'], x['e']) for x in cand['singing']]}")
    except Exception as exc:  # noqa: BLE001
        ctx.warn(f"deteksi nyanyi: {type(exc).__name__}")
    rec = make_clip(1, cand, sid=sid, sdir=sdir, words_all=words_all, duration=dur, project=project, run_dir=run_dir, work_root=work_root, ctx=ctx,
                    progress=ctx.progress, max_fix=max_fix, render=render, template=tpl)
    if title_auto and ext_loaded is None and rec.get("hook"):
        rec["title"] = rec["hook"].get("chosen") or rec.get("title")      # the file name and the report carry the title the Director picked
    if rec.get("final"):
        if intro_hold > 0:
            add_intro_hold(Path(rec["final"]["video"]), intro_hold)
            ctx.log(f"intro hold {intro_hold:.1f}s added")
        slug = re.sub(r"[^a-z0-9]+", "-", str(rec.get("title") or "clip").lower()).strip("-")[:40] or "clip"
        collect_clip_files(rec, run_dir, slug)
    if moment_key:                                            # P5: the sidecar tools/p5_prepare.py reads (spec section 4), one entry per final clip
        ent = blind_clip_entry(rec, run_dir, moment=str(moment_key), plan_sha256=ext_loaded["sha256"] if ext_loaded else None, sfx_seed=str(sfx_seed) if sfx_seed else None,
                               fingerprint=render_fingerprint(tpl, tpl.get("id")))
        rec["blind_clips"] = [ent] if ent else []
    rec["human_check"] = human_checks(rec) if rec.get("final") else ["Render tidak dijalankan."]
    if ext_rep is not None:
        rec["extend_to_min"] = ext_rep
    if end_rep is not None:
        rec["extend_to_complete_ending"] = end_rep
    if float(end) - float(start) < min_duration(cand, tpl):
        rec.setdefault("human_check", []).append(f"Durasi rentang {float(end) - float(start):.1f} dtk di bawah minimum {min_duration(cand, tpl):.0f} dtk (rentang dikunci user, tidak diperpanjang).")
    rec["out_dir"] = str(run_dir)
    try:
        (run_dir / "range_report.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    try:
        import db as _db
        ctx.log("dashboard import: " + str(_db.import_renders()))
    except Exception as exc:  # noqa: BLE001
        ctx.warn(f"DB import gagal: {type(exc).__name__}")
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Clipping Tools Auto Clip")
    ap.add_argument("source", help="URL YouTube atau ID sumber yang sudah ada")
    ap.add_argument("--n", type=int, default=None, help="clips per source (default: the dashboard setting clips_per_source, 2)")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--max-fix", type=int, default=2)
    ap.add_argument("--template", default=None, help="podcast | vtuber | finance | <custom id> | auto (detect from the transcript); default: engine defaults (= podcast)")
    ap.add_argument("--range", nargs=2, type=float, metavar=("START", "END"), default=None,
                    help="ONE clip from a user-chosen source range (seconds); the range is LOCKED (the Director never moves it, no tail extension)")
    ap.add_argument("--title", default="", help="with --range: the clip title (persistent at the top)")
    ap.add_argument("--sfx-json", default="", help="with --range: JSON list (or @file) of {t (source s), kind, words?}; every item is PINNED (never removed, moved or re-spaced)")
    ap.add_argument("--preview-meme", "--meme-sfx", dest="meme_sfx", action="store_true", help="with --range: PREVIEW render, the unverified-licence meme SFX pack is allowed (never upload it); without it pinned meme-only sounds are rejected")
    ap.add_argument("--hook-mode", choices=["none", "intro", "persistent_top"], default=None, help="with --range: override the template's title mode")
    ap.add_argument("--teaser-text", default="", help="with --range: headline of the opening teaser (default: the --title)")
    ap.add_argument("--teaser-span", nargs=2, type=float, metavar=("START", "END"), default=None, help="with --range: source seconds of the scene the opening teaser flashes (e.g. the sung moment)")
    ap.add_argument("--start-trim", choices=("auto", "off"), default="auto", help="with --range: start_trim picks the first sentence / onset - 0.08 s and keeps tail room for the end sting (off = the range exactly as given)")
    ap.add_argument("--no-teaser", action="store_true", help="no opening teaser, the clip starts straight on its first sentence (wins over the Director's decision and --force-teaser)")
    ap.add_argument("--force-teaser", action="store_true", help="with --range: the old teaser (hook scene) even when the Director decided on no teaser")
    ap.add_argument("--director", choices=DIRECTOR_MODES, default="auto", help="Director engine: auto = the template's director.engine | v1 = the old hook/plan prompts | v2 = opening rubric + beat sheet")
    ap.add_argument("--vfx-pack", choices=VFX_PACKS, default=None, help="VFX pack for this run (off | clean | hype | komik | cinematic); default: the template's")
    ap.add_argument("--two-up", dest="two_up", choices=("auto", "off"), default=None, help="stacked two-person layout (speaker A on top, B below) while two people talk to each other: auto | off (default: the template's framing.two_up; podcast = auto)")
    ap.add_argument("--structure", choices=STRUCTURES, default=None, help="Story4: story4 = HOOK/PREMIS/PEMBUKTIAN/PUNCHLINE + cuts when the composer has a valid story (with --range it composes on that range) | auto = only when confident | off; default: the template's director.structure")
    ap.add_argument("--story-json", default="", help="with --range: a story document (story4-1 or the lab format, JSON or @file) instead of the composer; re-checked on the words here, no model call")
    ap.add_argument("--director-json", default="", help="with --range: a director document (JSON or @file, P5 blind test) instead of the opening model call; validated first")
    ap.add_argument("--plan-json", default="", help="with --range: P5 blind test, an external plan (p5-plan-1 envelope or a bare plan, JSON file, optional @prefix) replaces the Director: no hook / plan / teaser model call, validated first, its file SHA-256 is recorded")
    ap.add_argument("--dump-plan", default="", metavar="PATH", help="with --range: write the plan the Director made (p5-plan-1, origin llm) to PATH; refuses an existing file (exit 2); meant for --no-render")
    ap.add_argument("--moment-key", default=None, help="with --range: P5 moment key (^[A-Za-z0-9_-]{1,20}$, e.g. m1): goes into the dump and into range_report.json `blind_clips`")
    ap.add_argument("--sfx-seed", default=None, help="with --range: seed of the SFX variants and the end sting (default: the render slug); the same seed gives the same sounds for two slugs")
    ap.add_argument("--share-words", action="store_true", help="with --range: cache the clip Whisper words and the start_trim windows in work_autoclip/<vid>/_shared so every render of the range uses the same words")
    ap.add_argument("--no-ai-review", action="store_true", help="with --range: skip the AI review of the render (the render is not judged by the model that made the plan)")
    ap.add_argument("--no-judge", action="store_true", help="with --range: emergency, no SFX / VFX judge (fx_judge); the clip is marked unjudged and can never be handed over or enter a blind test")
    ap.add_argument("--singing", action="store_true", help="with --range: the range holds singing (never jump-cut sound that looks like a gap; QA allows up to 2 min)")
    ap.add_argument("--extend-to-min", dest="extend_to_min", action=argparse.BooleanOptionalAction, default=None,
                    help="with --range: a range under the minimum (35 s, 40 s for singing) is extended to its topic boundary (end first, then the start while it is the same topic and speaker; the report goes to range_report.json). "
                         "Default: ON for a P5 run (--moment-key / --dump-plan), OFF for a plain --range (the range stays exactly as given); --no-extend-to-min = never")
    ap.add_argument("--intro-hold", type=float, default=0.0, help="with --range: seconds of muted first frame (default 0 = no intro)")
    ap.add_argument("--moment-hint", default=None, help="optional owner pointer to the moment: keywords and / or mm:ss (e.g. 'playback Madura operasi laring 05:50'). Plan stage: forces a scan window there, boosts matching candidates (+35) and tells the story composer")
    ap.add_argument("--stage", choices=["plan", "render", "all", "fetch"], default="all", help="all = as always (default) | fetch = only download + transcript (internet/CPU, no GPU lock) | plan = pick moments + hook options, save to the DB, render nothing | render = render the chosen candidates of --plan")
    ap.add_argument("--plan", type=int, default=None, help="with --stage render: the plan id")
    ap.add_argument("--cand", type=int, nargs="*", default=None, help="with --stage render: only these plan_candidates ids (default: every chosen one)")
    ap.add_argument("--job-id", default=None, help="with --stage plan: the dashboard job that owns the plan")
    a = ap.parse_args(argv)
    if getattr(a, "moment_hint", None):
        os.environ["CLIPPER_MOMENT_HINT"] = str(a.moment_hint)[:200]
    try:                                       # P5: argument / file errors end here with exit 2, before the GPU lock, a download or a render
        if a.range and not a.title and not a.plan_json:
            raise PlanArgError("title_required", "--range needs --title (or --title auto / --plan-json)")
        check_p5_cli(a)
    except PlanArgError as exc:
        print(f"GAGAL [{exc.code}]: {_redact(str(exc))}", flush=True)
        return 2
    try:
        import gpu_lock
        if a.stage not in ("plan", "fetch"):  # the plan and fetch stages never use the GPU: they must not wait in the GPU queue either
            gpu_lock.acquire_cli("auto_clip")      # one GPU job at a time (dashboard queue + CLI share the lock)
    except Exception as _exc:  # noqa: BLE001 - the lock is a convenience, never a reason to fail
        print(f"gpu_lock skipped: {_exc}")
    if a.n is None:                    # P3: the dashboard setting decides when --n is not given
        try:
            import db as _db
            a.n = max(1, min(8, int(_db.settings_value("clips_per_source"))))
        except Exception:  # noqa: BLE001
            a.n = 2
    last = [-1]

    def progress(p, m=""):
        if int(p) != last[0] or m:
            last[0] = int(p)
            print(f"[{int(p):3d}%] {m}", flush=True)
            try:                               # a CLI run holds its own row in the GPU queue panel: keep its percentage current
                import gpu_lock as _gl
                jid = _gl._cli_state.get("job")
                if jid:
                    import db as _db
                    con = _db.connect()
                    try:
                        con.execute("UPDATE jobs SET progress=? WHERE id=? AND status='running'", (max(0, min(99, int(p))), jid))
                        con.commit()
                    finally:
                        con.close()
            except Exception:  # noqa: BLE001 - the panel percentage is cosmetic
                pass
    if a.range:
        try:
            rec = run_range(a.source, a.range[0], a.range[1], a.title or "auto", template=a.template or "podcast", sfx=parse_sfx_json(a.sfx_json), max_fix=min(a.max_fix, 1) if a.max_fix == 2 else a.max_fix,
                            out_dir=a.out, progress=progress, hook_mode=a.hook_mode, intro_hold=a.intro_hold, allow_meme_sfx=a.meme_sfx, render=not a.no_render,
                            teaser_text=a.teaser_text, teaser_span=tuple(a.teaser_span) if a.teaser_span else None, singing_flag=a.singing, no_teaser=a.no_teaser, start_trim=a.start_trim,
                            director=a.director, vfx_pack=a.vfx_pack, director_json=a.director_json or None, force_teaser=a.force_teaser,
                            plan_json=a.plan_json or None, dump_plan=a.dump_plan or None, sfx_seed=a.sfx_seed, share_words=a.share_words, ai_review=not a.no_ai_review,
                            moment_key=a.moment_key, extend_to_min=a.extend_to_min, no_judge=a.no_judge, structure=a.structure, story_json=a.story_json or None, two_up=a.two_up)
        except PlanArgError as exc:
            print(f"GAGAL [{exc.code}]: {_redact(str(exc))}", flush=True)
            return 2
        except Exception as exc:  # noqa: BLE001
            print("GAGAL:", _redact(str(exc)), flush=True)
            return 1
        if rec.get("dump_plan"):
            print(f"DUMP {rec['dump_plan']}")
        print(f"STATUS {rec.get('status')} | serah: {'ya' if (rec.get('handover') or {}).get('ok') else 'TIDAK'} | final: {(rec.get('final') or {}).get('video')} | out: {rec.get('out_dir')}")
        return 0
    if a.stage == "fetch":
        try:
            ctx = Ctx(progress, None)
            vid = youtube_id(a.source)
            url = a.source if a.source.startswith("http") else f"https://www.youtube.com/watch?v={vid}"
            with source_lock(vid):
                sdir = ensure_source(vid, url, ctx, _sub(1, 60, ctx.progress))
                ensure_transcript(sdir, url, ctx, _sub(60, 99, ctx.progress))
        except Exception as exc:  # noqa: BLE001
            print("GAGAL:", _redact(str(exc)), flush=True)
            return 1
        print("FETCH selesai", flush=True)
        return 0
    if a.stage == "plan":
        try:
            r = run_plan_stage(a.source, a.n, progress=progress, template=a.template, job_id=a.job_id, director=a.director, vfx_pack=a.vfx_pack, structure=a.structure, moment_hint=a.moment_hint)
        except Exception as exc:  # noqa: BLE001
            print("GAGAL:", _redact(str(exc)), flush=True)
            return 1
        print(f"PLAN {r['plan_id']} awaiting_choice | kandidat {r['n_candidates']} | biaya AI ${r['cost']:.4f}")
        return 0
    if a.stage == "render":
        if a.plan is None:
            print("GAGAL: --stage render needs --plan <id>", flush=True)
            return 2
        try:
            recs = run_plan_render(a.plan, a.cand, progress=progress, max_fix=a.max_fix, director=a.director, vfx_pack=a.vfx_pack, structure=a.structure)
        except Exception as exc:  # noqa: BLE001
            print("GAGAL:", _redact(str(exc)), flush=True)
            return 1
        for r in recs:
            print(f"  {r.get('index'):02d} {r.get('status'):13s} {r.get('title')}")
        return 0 if all(r.get("status") != "FAILED" for r in recs) else 1
    try:
        rep = run_auto_clip(a.source, a.n, not a.no_render, a.out, progress=progress, max_fix=a.max_fix, template=a.template, director=a.director, vfx_pack=a.vfx_pack, structure=a.structure)
    except Exception as exc:  # noqa: BLE001
        print("GAGAL:", _redact(str(exc)), flush=True)
        return 1
    print(f"\nOutput: {rep['out_dir']}\nBiaya AI: ${rep['cost']['total']:.4f}")
    for r in rep["clips"]:
        print(f"  {r['index']:02d} {r['status']:13s} {r.get('title')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
