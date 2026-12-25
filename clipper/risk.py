"""Local pre-upload risk checklist (0 API units). Result: {level: low|medium|high, reasons[], score, music_ratio, ...}.

What this CAN do: flag hololive/fan-content sources, estimate how much of the clip audio is music-like (possible music claim),
and spot risky wording (gambling, real money).  What it CANNOT do: tell whether Content ID will claim the clip, or whether it
will be monetised.  Those are only visible in YouTube Studio after upload.  A 'low' result is NOT a promise that the clip is safe.
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

DISCLAIMER = ("Cek lokal berdasarkan template, sumber, kata-kata dan energi audio. Tidak bisa menebak klaim Content ID atau status monetisasi: "
              "itu hanya terlihat di YouTube Studio setelah upload (Checks / Monetization).")

HOLOLIVE = re.compile(r"hololive|holo\s?live|ホロライブ|holostars|hololive\s?dreams|holodori|kobo\s?kanaeru|vestia\s?zeta|moona|nijisanji|にじさんじ", re.I)
RISKY_WORDS = [
    (r"\bjudi\b|\bjudol\b|\bslot\b|\bgacor\b|\btaruhan\b|\btogel\b|\bbetting\b|\bgambl\w*|\bcasino\b|\bkasino\b|\bbandar\b", "menyinggung judi/taruhan"),
    (r"uang asli|real money|\bdeposit\b|\bwithdraw\b|cuan pasti|dijamin (?:untung|profit|cuan)|guaranteed profit|get rich quick", "menyinggung uang asli/janji untung"),
    (r"\bnarkoba\b|\bsabu\b|\bganja\b|\bdrugs?\b", "menyinggung narkoba"),
    (r"bunuh diri|suicide|self[- ]harm", "menyinggung bunuh diri/self-harm"),
]
SR = 16000


def wording_flags(*texts: str) -> list[str]:
    blob = " \n ".join(t for t in texts if t).lower()
    out = []
    for rx, why in RISKY_WORDS:
        m = re.search(rx, blob, re.I)
        if m:
            out.append(f"Kata berisiko ('{m.group(0).strip()}'): {why}.")
    return out


def _decode_audio(mp4: Path, max_s: int = 90):
    import numpy as np
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(mp4), "-t", str(max_s), "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                       capture_output=True, timeout=120)
    if r.returncode != 0 or not r.stdout:
        return None
    return np.frombuffer(r.stdout, dtype="<f4")


def music_ratio(samples) -> dict:
    """Simple energy/VAD heuristic on 1 s windows (numpy only).
    A window is 'speech' when it is loud and its 30 ms frame energy fluctuates a lot (syllables, pauses); it is 'music-like' when it is loud,
    sustained (low energy fluctuation) and carries wide-band energy outside the 300-3400 Hz speech band. Silence is ignored.
    Returns {ratio, speech_s, music_s, silent_s}; ratio = music / (music + speech) or None when nothing was loud enough."""
    import numpy as np
    if samples is None or len(samples) < SR:
        return {"ratio": None, "speech_s": 0, "music_s": 0, "silent_s": 0}
    frame = int(0.03 * SR)
    win = int(1.0 * SR)
    music = speech = silent = 0
    for w0 in range(0, len(samples) - win + 1, win):
        x = samples[w0:w0 + win]
        n = len(x) // frame
        fr = x[:n * frame].reshape(n, frame)
        rms = np.sqrt((fr ** 2).mean(axis=1) + 1e-12)
        db = 20 * np.log10(rms + 1e-9)
        if db.mean() < -48:
            silent += 1
            continue
        spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
        freqs = np.fft.rfftfreq(len(x), 1 / SR)
        tot = spec.sum() + 1e-12
        band = spec[(freqs >= 300) & (freqs <= 3400)].sum() / tot
        wide = 1.0 - band
        fluct = float(np.std(db))
        if fluct >= 6.0 and band >= 0.45:
            speech += 1
        elif fluct < 4.5 and wide >= 0.35:
            music += 1
        else:
            speech += 1 if band >= 0.5 else 0           # ambiguous windows only count as speech when clearly speech-banded
    total = music + speech
    return {"ratio": round(music / total, 3) if total else None, "speech_s": speech, "music_s": music, "silent_s": silent}


def _srt_text(d: Path) -> str:
    try:
        f = next(d.glob("*.srt"), None)
        if not f:
            return ""
        txt = f.read_text(encoding="utf-8", errors="replace")
        return " ".join(l for l in txt.splitlines() if l.strip() and not l.strip().isdigit() and "-->" not in l)
    except OSError:
        return ""


def assess(clip: dict, project: dict | None = None, *, audio: bool = True, cache: bool = True) -> dict:
    """clip: db row dict (slug, file_path, file_sha256, template, channel, title_*, description, context_line, user_hashtags_json).
    audio=False skips the ffmpeg decode (cheap list view); a cached full result is reused when the sha matches."""
    mp4 = Path(clip.get("file_path") or "")
    cache_f = mp4.parent / "risk.json"
    music = None
    if cache and cache_f.is_file():
        try:
            c = json.loads(cache_f.read_text(encoding="utf-8"))
            if c.get("sha") == clip.get("file_sha256"):
                music = c.get("music")
        except (OSError, ValueError):
            pass
    audio_done = music is not None
    if music is None and audio and mp4.is_file():
        try:
            music = music_ratio(_decode_audio(mp4))
            audio_done = True
            if cache:
                cache_f.write_text(json.dumps({"sha": clip.get("file_sha256"), "music": music}), encoding="utf-8")
        except Exception:  # noqa: BLE001 - the audio check is advisory
            music = None
    reasons: list[str] = []
    score = 0
    tpl = str(clip.get("template") or "")
    p = project or {}
    src_blob = f"{p.get('source_title') or ''} {p.get('source_channel') or ''}"
    if tpl == "vtuber" or HOLOLIVE.search(src_blob):
        if HOLOLIVE.search(src_blob) or tpl == "vtuber":
            reasons.append("Sumber hololive/vtuber agensi: cek panduan konten turunan (fan-content guidelines) dan tulis disclaimer fan-made."
                           + ("" if HOLOLIVE.search(src_blob) else " (Sumber tidak terdeteksi; template vtuber diasumsikan hololive.)"))
            score += 1
    ratio = (music or {}).get("ratio")
    if ratio is not None:
        if ratio >= 0.6:
            reasons.append(f"Audio banyak mirip musik/BGM ({int(ratio * 100)}% dari bagian bersuara): kemungkinan klaim musik.")
            score += 2
        elif ratio >= 0.3:
            reasons.append(f"Ada segmen mirip musik/BGM ({int(ratio * 100)}% dari bagian bersuara): kemungkinan klaim musik.")
            score += 1
    try:
        tags = " ".join(json.loads(clip.get("user_hashtags_json") or "[]"))
    except ValueError:
        tags = ""
    title_hits = wording_flags(clip.get("title_final") or "", clip.get("title_id") or "", clip.get("title_en") or "", clip.get("description") or "",
                               clip.get("context_line") or "", tags)
    script_hits = [h for h in wording_flags(_srt_text(mp4.parent)) if h not in title_hits]
    for h in title_hits:
        reasons.append("Judul/deskripsi: " + h)
        score += 2
    for h in script_hits:
        reasons.append("Ucapan di klip: " + h)
        score += 1
    level = "high" if score >= 3 else "medium" if score >= 1 else "low"
    return {"level": level, "reasons": reasons, "score": score, "music_ratio": ratio, "audio_checked": audio_done, "note": DISCLAIMER}
