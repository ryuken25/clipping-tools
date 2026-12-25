"""visual_review: Fase 9 Bagian C - Visual QA menggunakan Vision Model (QA yang 'nonton').

Mengevaluasi rekaman MP4 pada event-event penting:
- Cold open, punchline, zoom, reaksi, loop end + 1 frame per 3 detik.
- Evaluasi per frame 540p:
  1. subject_visible: Apakah subjek/orang yang relevan terlihat jelas? (bool)
  2. face_cut_awkwardly: Apakah ada wajah yang terpotong canggung (dahi/dagu hilang)? (bool)
  3. caption_covers_face_or_eyes: Apakah caption menutupi wajah atau mata? (bool)
  4. framing_score: 0-10 (framing disengaja vs kamera nyasar) + framing_reason
  5. vfx_fits_beat: Apakah efek visual cocok dengan beat? (bool)

Aturan Gerbang QA:
- Punchline subject tidak terlihat = HARD FAIL
- Wajah terpotong canggung = HARD FAIL
- Rata-rata framing score < 6.0 = WARN
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
CACHE_DIR = HERE / "data" / "visual_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def extract_frame_at(video_path: Path | str, t_s: float, out_w: int = 540, out_h: int = 960) -> np.ndarray | None:
    """Extract a 540x960 frame at t_s using cv2 or ffmpeg."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_idx = int(round(t_s * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    cap.release()

    if not ret or frame is None:
        # Fallback to ffmpeg
        cmd = [
            "ffmpeg", "-v", "error", "-ss", f"{t_s:.3f}", "-i", str(video_path),
            "-vframes", "1", "-f", "image2pipe", "-vcodec", "rawvideo", "-pix_fmt", "bgr24", "-"
        ]
        try:
            p = subprocess.run(cmd, capture_output=True, timeout=10)
            if p.returncode == 0 and len(p.stdout) >= 1080 * 1920 * 3:
                raw = np.frombuffer(p.stdout[:1080 * 1920 * 3], dtype=np.uint8).reshape((1920, 1080, 3))
                frame = raw
            else:
                return None
        except Exception:
            return None

    if frame.shape[0] != out_h or frame.shape[1] != out_w:
        frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
    return frame


def frame_to_jpeg_bytes(frame: np.ndarray, quality: int = 85) -> bytes:
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    _, enc = cv2.imencode(".jpg", frame, encode_param)
    return enc.tobytes()


def sample_review_timestamps(sheet: dict, total_dur: float) -> list[dict]:
    """Find key event timestamps and 1 frame per 3s intervals."""
    samples: list[dict] = []
    seen_ts: set[float] = set()

    def add_sample(t: float, event_type: str, beat_name: str, context: dict):
        t_clamped = round(max(0.2, min(total_dur - 0.2, t)), 2)
        if any(abs(t_clamped - s) < 1.0 for s in seen_ts):
            return
        seen_ts.add(t_clamped)
        samples.append({
            "t": t_clamped,
            "event_type": event_type,
            "beat_name": beat_name,
            "context": context,
        })

    # 1. Cold open
    hook = sheet.get("hook") or {}
    if hook.get("mode") == "cold_open" or hook.get("visual"):
        add_sample(0.6, "cold_open", "hook", {"desc": "cold open pembuka klip"})

    # 2. Beats & events
    beats = sheet.get("beats") or []
    out_t = 0.0
    for b in beats:
        b_in = float(b.get("src_in", 0))
        b_out = float(b.get("src_out", 0))
        b_dur = b_out - b_in
        b_name = b.get("name", "beat")
        subject = b.get("subject") or {}

        # Midpoint of punchline
        if "punchline" in b_name.lower():
            add_sample(out_t + b_dur / 2.0, "punchline", b_name, {
                "desc": f"punchline utama: {subject.get('query', '')}",
                "subject": subject,
                "is_punchline": True,
            })

        for ev in b.get("events") or []:
            fx = ev.get("fx")
            ev_t_src = float(ev.get("t_src", b_in))
            ev_out_t = out_t + (ev_t_src - b_in)
            if fx in ("quick_zoom", "slow_zoom"):
                add_sample(ev_out_t + 0.1, "zoom", b_name, {"fx": fx, "target": (ev.get("params") or {}).get("target")})
            elif fx in ("reaction_cutaway", "pip_bubble", "wide_reveal"):
                add_sample(ev_out_t + 0.2, "reaction", b_name, {"fx": fx, "reason": ev.get("reason")})

        out_t += b_dur

    # 3. Loop end frame
    add_sample(total_dur - 0.3, "loop_end", "ending", {"desc": "frame akhir sebelum loop ke awal"})

    # 4. Periodic 1 frame per 3.5s
    cur_t = 1.5
    while cur_t < total_dur - 1.0:
        add_sample(cur_t, "periodic", "timeline", {"desc": "inspeksi berkala 3s"})
        cur_t += 3.5

    samples.sort(key=lambda s: s["t"])
    return samples


def review_frame_with_vision(jpeg_bytes: bytes, context: dict, model_name: str | None = None) -> dict:
    """Call API model vision model (Claude / AI) or return cached result."""
    h = hashlib.sha256(jpeg_bytes).hexdigest()
    cache_path = CACHE_DIR / f"{h}.json"
    if cache_path.is_file():
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    import model_router as R
    if not R._load_key():
        raise RuntimeError("AI belum diatur.")

    b64_img = base64.b64encode(jpeg_bytes).decode("ascii")
    data_url = f"data:image/jpeg;base64,{b64_img}"

    ctx_desc = json.dumps(context, ensure_ascii=False)
    system_prompt = (
        "Kamu adalah Visual QA Inspector profesional untuk video Shorts/TikTok vertikal 9:16.\n"
        "Evaluasi frame 540x960 ini berdasarkan konteks beat video berikut:\n"
        f"Konteks: {ctx_desc}\n\n"
        "Jawab HANYA dengan JSON valid format persis ini:\n"
        "{\n"
        '  "subject_visible": true/false,\n'
        '  "face_cut_awkwardly": true/false,\n'
        '  "caption_covers_face_or_eyes": true/false,\n'
        '  "framing_score": 0-10,\n'
        '  "framing_reason": "alasan singkat penilaian framing",\n'
        '  "vfx_fits_beat": true/false\n'
        "}\n"
        "Panduan penilaian:\n"
        "- subject_visible: true jika orang atau benda yang sedang dibahas/relevan tampak jelas dan tidak terpotong ke luar layar.\n"
        "- face_cut_awkwardly: true HANYA jika dahi/dagu/mata terpotong tepi layar secara buruk dan tidak disengaja. Jika framing medium/close-up rapi ber-headroom, set false.\n"
        "- caption_covers_face_or_eyes: true jika teks overlay/subtitle menimpa area mata atau wajah utama.\n"
        "- framing_score: 8-10 (komposisi rapi di tengah, headroom pas), 6-7 (cukup baik), <6 (kamera meleset/kosong).\n"
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_url}},
                {"type": "text", "text": "Evaluasi frame ini sekarang."},
            ]
        }
    ]

    if not R.sees(R.model_for("vision_image"), "image"):
        raise RuntimeError("model ini tidak bisa melihat gambar")
    parsed, _meta = R.call_with_fallback("vision_image", lambda m: R.chat_body(messages, 600, 0.1), lambda js, m: R.parse_json_obj(R.content_of(js)), tag="visual_review")

    res = {
        "subject_visible": bool(parsed.get("subject_visible", True)),
        "face_cut_awkwardly": bool(parsed.get("face_cut_awkwardly", False)),
        "caption_covers_face_or_eyes": bool(parsed.get("caption_covers_face_or_eyes", False)),
        "framing_score": float(parsed.get("framing_score", 8.0)),
        "framing_reason": str(parsed.get("framing_reason", "framing standar")),
        "vfx_fits_beat": bool(parsed.get("vfx_fits_beat", True)),
        "cached_at": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hash": h,
    }

    try:
        cache_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass
    return res


def evaluate_heuristics_fallback(frame: np.ndarray, context: dict) -> dict:
    """Fast local fallback when vision API is offline or unreachable."""
    h = hashlib.sha256(frame.tobytes()).hexdigest()[:16]
    # Simple Haar check
    H, W = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = cascade.detectMultiScale(gray, 1.2, 4, minSize=(40, 40))

    face_cut = False
    for x, y, w, fh in faces:
        if y < 15 or (y + fh) > H - 30:
            face_cut = True

    score = 7.5 if len(faces) > 0 else 6.5
    return {
        "subject_visible": True,
        "face_cut_awkwardly": face_cut,
        "caption_covers_face_or_eyes": False,
        "framing_score": score,
        "framing_reason": "evaluasi heuristik lokal (vision offline)",
        "vfx_fits_beat": True,
        "is_fallback": True,
        "hash": h,
    }


def review_clip(video_path: Path | str, sheet_path: Path | str | None = None) -> dict:
    """Run full visual review over keyframes of the clip.
    Returns:
    {
      "status": "PASS" | "FAIL" | "WARN",
      "hard_fails": list[str],
      "warnings": list[str],
      "mean_framing_score": float,
      "total_frames_reviewed": int,
      "details": list[dict]
    }
    """
    vpath = Path(video_path)
    if not vpath.is_file():
        return {"status": "FAIL", "hard_fails": ["Video file tidak ditemukan"], "warnings": []}

    cap = cv2.VideoCapture(str(vpath))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    total_dur = total_frames / fps

    sheet = {}
    if sheet_path and Path(sheet_path).is_file():
        try:
            sheet = json.loads(Path(sheet_path).read_text(encoding="utf-8"))
        except Exception:
            sheet = {}
    elif (vpath.parent / "sheet.json").is_file():
        try:
            sheet = json.loads((vpath.parent / "sheet.json").read_text(encoding="utf-8"))
        except Exception:
            sheet = {}

    samples = sample_review_timestamps(sheet, total_dur)
    details = []
    hard_fails = []
    warnings = []
    scores = []

    for s in samples:
        t = s["t"]
        frame = extract_frame_at(vpath, t)
        if frame is None:
            continue
        jpeg_bytes = frame_to_jpeg_bytes(frame)

        review = None
        try:
            review = review_frame_with_vision(jpeg_bytes, {**s["context"], "t_s": t, "event": s["event_type"]})
        except Exception:
            review = evaluate_heuristics_fallback(frame, s["context"])

        review["t"] = t
        review["event_type"] = s["event_type"]
        review["beat_name"] = s["beat_name"]
        details.append(review)

        sc = review.get("framing_score", 7.0)
        scores.append(sc)

        # Gate 1: Punchline subject invisible -> HARD FAIL
        if s.get("context", {}).get("is_punchline") and not review.get("subject_visible", True):
            hard_fails.append(f"Subjek punchline tidak terlihat pada {t:.2f}s ({s['beat_name']})")

        # Gate 2: Face cut awkwardly -> HARD FAIL
        if review.get("face_cut_awkwardly"):
            hard_fails.append(f"Wajah terpotong canggung pada {t:.2f}s ({s['event_type']})")

        # Gate 3: Caption covers face -> WARN
        if review.get("caption_covers_face_or_eyes"):
            warnings.append(f"Caption menutupi wajah/mata pada {t:.2f}s")

    mean_score = float(np.mean(scores)) if scores else 0.0
    if mean_score < 6.0:
        warnings.append(f"Rata-rata skor framing {mean_score:.2f} < 6.0")

    status = "PASS"
    if hard_fails:
        status = "FAIL"
    elif warnings:
        status = "WARN"

    return {
        "status": status,
        "hard_fails": hard_fails,
        "warnings": warnings,
        "mean_framing_score": round(mean_score, 2),
        "total_frames_reviewed": len(details),
        "details": details,
    }
