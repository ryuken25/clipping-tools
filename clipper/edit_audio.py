"""edit_audio: the FAST audio render of the SFX editor.  Seconds, no video re-encode.

    render_audio(clip_id, mode, progress, note="", edits=None) -> {"rendered_path","qa","version","mode","timings",...}     mode: 'preview' | 'final'
    python edit_audio.py <clip_id> [--mode preview|final]

What it does (see EDIT_VIDEO.md "SFX editor"):
  1. final event list = auto events (renders\\<slug>\\*-sfx-report.json) minus the user's deletes, with moves / changes, plus the user's new events (sfx_edit.merge_events).
     EVERY event of that list is rendered as PINNED + exact (no spacing / density rule may drop or slide it); they are still level-capped.
  2. SFX stem = sfx_library.render_stem (real engine, the clip's own sfx policy: LU relative to the dialogue around the event, 2-4 LU under speech) over the
     stored dialogue-only mix renders\\<slug>\\<slug>-nosfx.wav ("full" mode).  Lite clips (composed / freeze: made outside the pipeline; `meta.lite`) have no such
     twin: the base is the clip's OWN audio track as it is (the sounds baked into it stay) and only the user's NEW events are added ("audio_only" mode).
  3. pipeline.v6_closed_loop_mix = the same closed-loop loudness chain as a normal render (one fixed linear gain to -14 LUFS, limiter at the true-peak ceiling,
     every event measured final-vs-no-SFX twin, too quiet = +gain up to +3 dB, too loud = -gain; a pinned event is never removed).
  4. mux into the existing picture with `-c:v copy` (the video stream stays bit-identical), AAC 192k.
  preview -> edit\\preview\\audio-<hash>.mp4 (meme / attribution sounds allowed);  final -> edit\\versions\\v<N>\\<slug>-vertical.mp4 + clip_edits row (version max+1,
  is_active=1, qa_json with sfx.present / sfx.audible / sfx.too_loud, file_sha256); a final render REJECTS sounds without a clear licence (code 'sfx_licence').
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import clipdata  # noqa: E402
import db  # noqa: E402
import edit_core as EC  # noqa: E402
import edit_store as ES  # noqa: E402
import sfx_edit as SE  # noqa: E402

SR = 48000
CHAIN_FADE_S = 0.03          # the stored dialogue twin already carries the 0.12-0.25 s end fade of the original render; only an anti-click fade is added here


class AudioError(Exception):
    """Anything the API shows as-is: .code is the machine-readable error code (sfx_licence, lite_no_caption_render, lite_baked_sfx, ...)."""

    def __init__(self, code: str, message: str, **extra):
        super().__init__(message)
        self.code, self.extra = code, extra


def _tick(progress, pct, msg=""):
    try:
        progress(pct, msg)
    except Exception:  # noqa: BLE001
        pass


def _run(cmd: list[str], timeout: int = 900) -> subprocess.CompletedProcess:
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    if r.returncode != 0:
        raise AudioError("ffmpeg_failed", "ffmpeg gagal: " + (r.stderr or "")[-300:])
    return r


def _probe_duration(p: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)], capture_output=True, text=True)
    try:
        return float(r.stdout.strip().splitlines()[0])
    except (ValueError, IndexError):
        return 0.0


# ------------------------------------------------------------------ inputs
def current_edits(clip_id: int) -> dict:
    d = ES.get_draft(clip_id)
    if d:
        return d["edits"]
    a = ES.active_version(clip_id)
    return (a or {}).get("edits") or EC.default_edits()


def sfx_plan(clip_id: int, edits: dict | None = None) -> dict:
    """Everything the SFX render (and the API's up-front checks) needs: {row, rdir, edir, auto, meta, lite, baked, events (final list, baked ones removed in baked mode),
    all_events, sfx, edits, nosfx}.  Raises AudioError('not_prepared')."""
    row = clipdata.raw_row(clip_id)
    if not row:
        raise AudioError("not_found", "Klip tidak ditemukan.")
    rdir = Path(row["file_path"]).parent
    edir = rdir / "edit"
    auto = EC.load_auto(edir)
    if auto is None:
        raise AudioError("not_prepared", "Folder edit belum ada (prepare-edit dulu).")
    meta = auto.get("meta") or {}
    edits = {**EC.default_edits(), **(edits if edits is not None else current_edits(clip_id))}
    sfx = edits.get("sfx") or {}
    autos = auto.get("sfx_events") or []
    lite = bool(meta.get("lite"))
    baked = any(a.get("baked") for a in autos) or lite or next(rdir.glob("*-nosfx.wav"), None) is None
    all_events = SE.merge_events(autos, sfx)
    events = [e for e in all_events if not e.get("baked")] if baked else all_events
    nosfx = next(iter(sorted(rdir.glob("*-nosfx.wav"))), None)
    return {"row": row, "rdir": rdir, "edir": edir, "auto": auto, "meta": meta, "lite": lite, "baked": baked, "events": events, "all_events": all_events, "sfx": sfx,
            "edits": edits, "nosfx": None if baked else nosfx, "autos": autos}


def check_plan(plan: dict, mode: str) -> None:
    """Up-front refusals (the API runs this BEFORE it creates a job so the user gets the error code at once)."""
    edits = plan["edits"]
    if plan["lite"] and edits.get("captions"):
        raise AudioError("lite_no_caption_render", "Klip turunan (komposisi / freeze) tidak bisa render ulang caption: caption hanya bisa dilihat, bukan dibakar ulang. "
                                                   "Reset perubahan caption (atau pakai klip yang dirender pipeline) lalu render SFX.")
    if plan["lite"] and (edits.get("framing") or edits.get("speaker_fixes") or edits.get("trim", {}).get("in") is not None or edits.get("trim", {}).get("out") is not None):
        raise AudioError("lite_no_framing", "Klip turunan hanya bisa mengedit SFX (framing / pembicara / trim tidak didukung).")
    touched = SE.touches_baked(plan["autos"], plan["sfx"]) if plan["baked"] else []
    if touched:
        raise AudioError("lite_baked_sfx", "SFX bawaan klip ini sudah menyatu dengan audionya dan tidak bisa dipindah / dihapus (" + ", ".join(touched)
                         + "); kamu hanya bisa menambah SFX baru di atasnya.", ids=touched)
    if mode == "final":
        bad = SE.licence_problems(plan["events"])
        if bad:
            raise AudioError("sfx_licence", SE.licence_message(bad), roles=sorted({b["role"] for b in bad}), events=bad)


def _base_video(plan: dict, clip_id: int) -> Path:
    """The picture to keep: the clip's own mp4; in full mode the ACTIVE edit version when there is one (so framing / caption edits already rendered stay)."""
    own = Path(plan["row"]["file_path"])
    if plan["baked"]:
        return own                           # base audio = the original file's audio, always (re-renders never stack the previous version's SFX)
    act = ES.active_version(clip_id)
    if act and act.get("rendered_path") and Path(act["rendered_path"]).is_file():
        tr = (act.get("edits") or {}).get("trim") or {}
        if tr.get("in") is not None or tr.get("out") is not None:
            raise AudioError("sfx_trim_unsupported", "Versi aktif memakai trim: SFX hanya bisa diedit dari render tanpa trim (aktifkan versi lain).")
        return Path(act["rendered_path"])
    return own


# ------------------------------------------------------------------ per-block fades (P3 C)
FADE_KEYS = ("fade_in_ms", "fade_out_ms")


def fade_envelope(n: int, sr: int, fade_in_ms: float = 0, fade_out_ms: float = 0):
    """Gain curve (length n) of one sound block: linear fade-in over the first `fade_in_ms`, linear fade-out over the last `fade_out_ms` (both clamped to the block,
    and they never overlap: when their sum is longer than the block the fade-out starts where the fade-in ends).  Pure."""
    import numpy as np
    env = np.ones(max(0, int(n)))
    if len(env) == 0:
        return env
    fi = min(len(env), int(round(max(0.0, float(fade_in_ms or 0)) * sr / 1000.0)))
    fo = min(len(env) - fi, int(round(max(0.0, float(fade_out_ms or 0)) * sr / 1000.0)))
    if fi > 0:
        env[:fi] = (np.arange(fi) + 0.5) / fi
    if fo > 0:
        env[len(env) - fo:] *= 1.0 - (np.arange(fo) + 0.5) / fo
    return env


def has_fade(ev: dict) -> bool:
    return any(float(ev.get(k) or 0) > 0 for k in FADE_KEYS)


def apply_event_fades(stem, events: list[dict], render_one, sr: int = SR):
    """Apply the editor's `fade_in_ms` / `fade_out_ms` of each event to the SFX stem.  `render_one(ev) -> (stem_alone, report)` renders that ONE event with the real engine
    (an editor event owns its random stream, so it is the very same sound, speed and gain as in the full stem; the stem is a linear sum).  The faded copy replaces the
    plain one: stem - alone + faded.  The fade-out reaches zero at the end of the sound, and the short room tail after it is muted too (no pop back).
    Returns (stem, [{"eid", "fade_in_ms", "fade_out_ms", "t", "dur_s"}]).  No fades -> the stem object itself, untouched."""
    import numpy as np
    applied = []
    for ev in events:
        if not has_fade(ev):
            continue
        alone, rep = render_one({k: v for k, v in ev.items() if k not in FADE_KEYS})
        rows = (rep or {}).get("events") or []
        if not rows:
            continue
        r = rows[0]
        i0, m = int(round(float(r["t"]) * sr)), int(round(float(r["dur_s"]) * sr))
        i0 = max(0, min(i0, len(alone)))
        m = max(0, min(m, len(alone) - i0))
        if m <= 1:
            continue
        env = fade_envelope(m, sr, ev.get("fade_in_ms"), ev.get("fade_out_ms"))
        faded = np.array(alone, copy=True)
        faded[i0:i0 + m] *= env[:, None] if faded.ndim == 2 else env
        if float(ev.get("fade_out_ms") or 0) > 0:
            faded[i0 + m:] = 0.0                                  # the reverb tail of the room send after the block
        stem = np.asarray(stem) - alone + faded
        applied.append({"eid": ev.get("eid"), "fade_in_ms": int(ev.get("fade_in_ms") or 0), "fade_out_ms": int(ev.get("fade_out_ms") or 0), "t": r["t"], "dur_s": r["dur_s"]})
    return stem, applied


# ------------------------------------------------------------------ core
def _options(template: str) -> dict:
    import pipeline as P
    return P.v2_options({}, {"template": template or "podcast", "v2": {**P.V4_AUTO_ON, **P.V4_AUTO_DEFAULTS}})


def remix(base_video: Path, plan: dict, out_dir: Path, slug: str, progress=lambda p, m="": None, log=lambda *_: None) -> dict:
    """Rebuild the audio of `base_video` from plan['events'] and mux it back (video copied).  Writes into out_dir: <slug>-vertical.mp4, <slug>-nosfx.wav (the
    no-SFX twin at the SAME gain), <slug>-sfx.wav, <slug>-sfx-report.json.  Returns {video, qa, report, timings}."""
    import numpy as np
    import soundfile as sf
    import clip_qa as CQ
    import pipeline as P
    import sfx_library as lib
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    events = plan["events"]
    opts = _options(plan["row"]["template"])
    t_i, t_tp = float(opts["target_lufs"]), float(opts["true_peak"])
    limiter = f"alimiter=limit={10 ** ((t_tp - 0.3) / 20):.3f}:attack=5:release=80:level=0"
    tm: dict = {}
    # ---- dialogue base
    _tick(progress, 8, "Siapkan audio dasar")
    if plan["nosfx"] is not None:
        base_wav = Path(plan["nosfx"])
    else:                                                    # lite: the clip's own audio track, as it is
        base_wav = out_dir / f"{slug}-base-audio.wav"
        _run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(base_video), "-vn", "-ac", "2", "-ar", str(SR), "-c:a", "pcm_f32le", str(base_wav)])
    dlg, sr = sf.read(str(base_wav), dtype="float64", always_2d=True)
    if sr != SR:
        raise AudioError("bad_audio", f"audio dasar {sr} Hz (harus {SR})")
    dur = len(dlg) / SR
    dlg_mono = dlg.mean(axis=1)
    pol = (EC.read_json(SE.find_report(plan["rdir"]), {}) or {}).get("policy") if SE.find_report(plan["rdir"]) else None
    pol = {k: v for k, v in (pol or {}).items() if k in ("min_gap_s", "density", "level_lu", "level_gap_lu", "layering", "audible_db", "duck_db", "max_lift_db", "beat_map", "snap_s")} or None
    if pol is None:
        import sfx_vibes as V
        pol = dict(V.DEFAULT_SFX_POLICY)
    t1 = time.time()
    # ---- stem
    cat = SE.catalogue()
    ev_in = []
    for e in events:
        var = e.get("variant")
        if not var or SE.resolve_variant(e["role"], var, cat) is None and "procedural" in str(var):
            dv = SE.default_variant(e["role"], e["id"], cat)
            var = dv["name"] if dv else None
        ev_in.append({"t": float(e["t"]), "kind": e["role"], "pinned": True, "exact": True, "variant": var, "level_lu": e.get("level_lu"), "eid": e["id"],
                      **{k: int(e[k]) for k in FADE_KEYS if e.get(k)}})        # fade_in_ms / fade_out_ms: applied after the stem is built (apply_event_fades)
    stem_path = out_dir / f"{slug}-sfx.wav"
    report: dict = {"events": [], "dropped": [], "policy": pol}
    cl = None
    mix_wav = base_wav
    twin = base_wav
    if ev_in:
        _tick(progress, 20, "Bangun stem SFX")
        bank_ = SE.build_bank()
        seed_ = lib.seed_for(slug)

        def _stem_of(evs):
            return lib.render_stem(evs, dur, dialogue=dlg_mono, seed=seed_, bank=bank_, engine="real", policy=pol, allow_meme=True, allow_attrib=True, serious=False)
        stem, report = _stem_of([{k: v for k, v in e_.items() if k not in FADE_KEYS} for e_ in ev_in])
        if any(has_fade(e_) for e_ in ev_in):
            stem, fades_ = apply_event_fades(stem, ev_in, lambda one: _stem_of([one]), SR)
            report["fades"] = fades_
        lib.write_stem(stem_path, stem)
        tm["stem_s"] = round(time.time() - t1, 1)
        if report.get("events"):
            _tick(progress, 40, "Mix + loudness (closed loop)")
            t2 = time.time()
            fade_start = max(0.0, dur - CHAIN_FADE_S)
            cl = P.v6_closed_loop_mix(base_wav, stem_path, report, report.get("duck") or [], out_dir, slug, t_i, t_tp, fade_start, CHAIN_FADE_S, limiter, log=log,
                                      max_lift=float(pol.get("max_lift_db", 6.0)))
            tm["mix_s"] = round(time.time() - t2, 1)
    if cl:
        mix_wav, twin = Path(cl["mix"]), Path(cl["nosfx"])
        kept = cl["kept"]
        for e_, r_ in zip(kept, cl["rows"]):
            e_["boost_db"], e_["final_lift_db"], e_["final_status"], e_["rel_lu"] = r_["boost_db"], r_["lift_db"], r_["status"], r_["rel_lu"]
        report["events"] = kept
        if cl["removed"]:
            report["dropped"] = list(report.get("dropped") or []) + [{"anchor": r_["anchor"], "kind": r_["kind"], "why": r_["why"], "pinned": False} for r_ in cl["removed"]]
        report["closed_loop"] = {"iterations": cl["iterations"], "lifts": [r_["lift_db"] for r_ in cl["rows"]]}
    elif ev_in:
        raise AudioError("sfx_render_failed", "Tidak ada SFX yang bisa dirender (sample tidak ada / semua dibuang): " + json.dumps(report.get("dropped") or [], default=str)[:300])
    else:                                                    # every event deleted: the dialogue twin IS the result
        twin = out_dir / f"{slug}-nosfx.wav"
        if Path(base_wav) != twin:
            shutil.copyfile(base_wav, twin)
        mix_wav = twin
    report.update(plan_sfx=len(ev_in), plan_pinned=len(ev_in), planned_events=len(ev_in), engine="real", editor=True)
    rep_path = out_dir / f"{slug}-sfx-report.json"
    rep_path.write_text(json.dumps(report, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    # ---- mux (video untouched)
    _tick(progress, 70, "Mux ke video (-c:v copy)")
    video = out_dir / f"{slug}-vertical.mp4"
    tmp = out_dir / f"{slug}-vertical.tmp.mp4"
    t3 = time.time()
    _run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(base_video), "-i", str(mix_wav), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
          "-c:a", "aac", "-b:a", "192k", "-ar", str(SR), "-movflags", "+faststart", str(tmp)])
    tmp.replace(video)
    tm["mux_s"] = round(time.time() - t3, 1)
    # ---- gates (same functions as the pipeline's QA)
    _tick(progress, 85, "Cek SFX (terdengar / tidak kekerasan)")
    g = CQ.Gates()
    sfx_info = CQ.gate_sfx(video, g, expect=len(ev_in), pinned=len(ev_in))
    fin = P.v4_measure_loudness(video, t_i, t_tp)
    dropped = [d for d in (report.get("dropped") or []) if d.get("pinned", True)]
    for x in g.items:                                    # a sound the USER put there on purpose is reported (WARN), not a hard failure; "too loud" and "missing" stay FAIL
        if x["id"] == "sfx.audible" and x["status"] == "FAIL":
            x["status"], x["hard"] = "WARN", False
            x["detail"] = ("pilihanmu: SFX yang kamu taruh / geser sengaja dibiarkan, level maksimum 2 LU di bawah ucapan. " + (x.get("detail") or "")).strip()
    gates = [{k: x.get(k) for k in ("id", "name", "status", "value", "threshold", "detail")} for x in g.items]
    n_fail = sum(1 for x in g.items if x["status"] == "FAIL")
    n_warn = sum(1 for x in g.items if x["status"] == "WARN")
    qa = {"mode": "audio", "hard_pass": n_fail == 0, "n_fail": n_fail, "n_warn": n_warn, "gates": gates, "lufs": fin.get("input_i"), "true_peak": fin.get("input_tp"),
          "duration_s": round(dur, 3), "sfx": {"n_events": len(ev_in), "rendered": len(report.get("events") or []), "dropped": dropped, "audible_frac": sfx_info.get("audible_frac"),
                                               "events": sfx_info.get("events")},
          "warnings": [f"{d.get('kind')}@{d.get('anchor')}: {d.get('why')}" for d in dropped], "lite": plan["lite"], "baked_sfx": plan["baked"],
          "base_audio": "clip_audio" if plan["nosfx"] is None else "nosfx_twin"}
    tm["total_s"] = round(time.time() - t0, 1)
    qa["timings"] = tm
    for junk in (out_dir / f"{slug}-mix-tmp.wav", out_dir / f"{slug}-mix-final.wav", out_dir / f"{slug}-base-audio.wav"):
        try:
            junk.unlink()
        except OSError:
            pass
    _tick(progress, 100, "Selesai")
    return {"video": video, "qa": qa, "report": report, "timings": tm, "twin": twin}


# ------------------------------------------------------------------ public API
def _preview_tag(plan: dict, base_video: Path) -> str:
    st = base_video.stat()
    key = json.dumps([plan["events"], str(base_video), st.st_mtime, st.st_size, plan["nosfx"] and Path(plan["nosfx"]).stat().st_mtime], sort_keys=True, default=str)
    return hashlib.sha1(key.encode()).hexdigest()[:10]


def render_audio(clip_id: int, mode: str, progress=lambda pct, msg="": None, note: str = "", edits: dict | None = None) -> dict:
    """SFX-only render.  mode 'preview' -> edit\\preview\\audio-<hash>.mp4 (cached by the event list); 'final' -> a new clip_edits version (active)."""
    if mode not in ("preview", "final"):
        raise AudioError("bad_mode", "mode harus 'preview' atau 'final'.")
    plan = sfx_plan(clip_id, edits)
    check_plan(plan, mode)
    base = _base_video(plan, clip_id)
    slug = plan["rdir"].name
    t0 = time.time()
    if mode == "preview":
        tag = _preview_tag(plan, base)
        pdir = plan["edir"] / "preview"
        dest = pdir / f"audio-{tag}.mp4"
        if dest.is_file():
            return {"rendered_path": str(dest), "qa": {"mode": "audio", "cached": True}, "version": 0, "mode": "preview", "cached": True, "timings": {"total_s": 0.0}}
        pdir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(pdir), prefix="audio-work-") as work:
            res = remix(base, plan, Path(work), slug, progress)
            shutil.move(str(res["video"]), str(dest))
        for old in sorted(pdir.glob("audio-*.mp4"), key=lambda q: q.stat().st_mtime)[:-2]:
            try:
                old.unlink()
            except OSError:
                pass
        res["qa"]["events_final"] = [{k: e.get(k) for k in ("id", "t", "role", "level_lu", "variant")} for e in plan["events"]]
        return {"rendered_path": str(dest), "qa": res["qa"], "version": 0, "mode": "preview", "cached": False, "timings": res["timings"], "wall_s": round(time.time() - t0, 1)}
    # final
    ver = ES.next_version(clip_id)
    out_dir = plan["edir"] / "versions" / f"v{ver}"
    res = remix(base, plan, out_dir, slug, progress)
    return _commit_final(clip_id, plan, res, note, ver, t0)


def _commit_final(clip_id: int, plan: dict, res: dict, note: str, ver: int, t0: float) -> dict:
    video = res["video"]
    act = ES.active_version(clip_id)
    stored = {**EC.default_edits(), **((act or {}).get("edits") or {})}          # the picture edits of the version this video is made from stay as they were
    stored.pop("sfx", None)
    if plan["sfx"] and (plan["sfx"].get("deleted") or plan["sfx"].get("items")):
        stored["sfx"] = plan["sfx"]
    try:
        (video.parent / "edits.json").write_text(json.dumps({"edits": stored, "note": note, "version": ver, "mode": "audio"}, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass
    v = ES.create_version(clip_id, stored, note or "SFX", str(video), res["qa"], (act or {}).get("version"), ver)
    return {"rendered_path": str(video), "qa": res["qa"], "version": v, "mode": "final", "timings": res["timings"], "wall_s": round(time.time() - t0, 1),
            "file_sha256": (ES.get_version(clip_id, v) or {}).get("file_sha256")}


def apply_sfx_edits_to_render(clip_id: int, video: Path, edits: dict, progress=lambda p, m="": None) -> dict | None:
    """Picture render (edit_render final) finished -> put the user's SFX edits on its audio.  The video file is replaced in place by a copy with the new audio.
    Returns the sfx qa block, or None when there is nothing to do."""
    sfx = (edits or {}).get("sfx")
    if not sfx or not (sfx.get("deleted") or sfx.get("items")):
        return None
    tr = (edits or {}).get("trim") or {}
    if tr.get("in") is not None or tr.get("out") is not None:
        return {"skipped": "trim: SFX edits not applied (timeline moved)"}
    plan = sfx_plan(clip_id, edits)
    check_plan(plan, "final")
    video = Path(video)
    with tempfile.TemporaryDirectory(dir=str(video.parent), prefix="sfx-work-") as work:
        res = remix(video, plan, Path(work), plan["rdir"].name, progress)
        shutil.move(str(res["video"]), str(video))
        for f in ("nosfx.wav", "sfx-report.json"):
            src = Path(work) / f"{plan['rdir'].name}-{f}"
            if src.is_file():
                shutil.move(str(src), str(video.parent / src.name))
    return res["qa"]


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="SFX-only audio render")
    ap.add_argument("clip_id", type=int)
    ap.add_argument("--mode", default="preview", choices=["preview", "final"])
    a = ap.parse_args(argv)
    r = render_audio(a.clip_id, a.mode, lambda p, m="": print(f"{p:5.0f}% {m}", flush=True))
    print(json.dumps({k: v for k, v in r.items() if k != "qa"}, indent=1, default=str))
    print(json.dumps({k: v for k, v in r["qa"].items() if k in ("hard_pass", "n_fail", "n_warn", "lufs", "true_peak")}, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
