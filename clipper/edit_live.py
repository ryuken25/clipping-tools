"""edit_live: audio-only "dialogue without SFX" track for the editor's LIVE SFX mode.

The editor's proxy.mp4 carries the BAKED audio of the clip (SFX already mixed in).  To let the user hear SFX edits while playing, the editor mutes the
video and plays this track instead (the renders\\<slug>\\*-nosfx.wav twin, converted once to edit\\proxy_nosfx.m4a, AAC 128k, same timeline as proxy.mp4:
both start at clip time 0 and the twin is the dialogue mix of the same render), and schedules the current SFX list on top with the Web Audio API.

    twin_for(row)                       -> Path | None   the nosfx wav, None for lite / composed clips and clips with baked SFX / no twin
    ensure_m4a(row)                     -> Path | None   converts lazily (cached by mtime of the twin), None when there is no usable twin
    info(row)                           -> {nosfx_url|None}

Never raises into the API: a failed conversion returns None (the editor then falls back to the baked proxy audio).
"""
from __future__ import annotations

import subprocess
import threading
from pathlib import Path

import edit_core as EC

_lock = threading.Lock()
M4A = "proxy_nosfx.m4a"


def _rdir(row) -> Path:
    return Path(row["file_path"]).parent


def twin_for(row) -> Path | None:
    rdir = _rdir(row)
    edir = rdir / "edit"
    meta = EC.read_json(edir / "meta.json", None) or {}
    if meta.get("lite") or (rdir / "derived.json").is_file():
        return None
    twin = next(iter(sorted(rdir.glob("*-nosfx.wav"))), None)
    if twin is None or not twin.is_file():
        return None
    try:
        from sfx_edit import auto_events_for_dir
        if any(e.get("baked") for e in auto_events_for_dir(rdir, False)):
            return None          # same rule as edit_audio.sfx_plan: baked events mean the twin is not the base of this clip
    except Exception:  # noqa: BLE001
        pass
    return twin


def ensure_m4a(row, timeout: float = 120.0) -> Path | None:
    twin = twin_for(row)
    if twin is None:
        return None
    edir = _rdir(row) / "edit"
    out = edir / M4A
    with _lock:
        try:
            if out.is_file() and out.stat().st_size > 0 and out.stat().st_mtime >= twin.stat().st_mtime:
                return out
            edir.mkdir(parents=True, exist_ok=True)
            tmp = edir / "proxy_nosfx.tmp.m4a"
            cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-nostdin", "-i", str(twin), "-vn", "-map", "0:a:0", "-c:a", "aac", "-b:a", "128k",
                   "-movflags", "+faststart", str(tmp)]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            if r.returncode != 0 or not tmp.is_file() or tmp.stat().st_size == 0:
                tmp.unlink(missing_ok=True)
                return None
            try:
                tmp.replace(out)
            except OSError:          # Windows: the old file is still being streamed to a browser; keep serving it
                tmp.unlink(missing_ok=True)
                return out if out.is_file() else None
            return out
        except Exception:  # noqa: BLE001
            return out if out.is_file() else None


def info(row) -> dict:
    """Cheap (no conversion): is a LIVE-capable no-SFX track available for this clip?"""
    return {"nosfx_url": f"/api/clips/{row['id']}/edit/proxy-audio?nosfx=1" if twin_for(row) is not None else None}
