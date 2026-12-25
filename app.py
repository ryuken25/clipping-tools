"""Clipping Tools: the web app.  python app.py  ->  http://127.0.0.1:8765

Only listens on this computer.  Work is done by clipper/auto_clip.py in child processes; this file is the settings, the jobs and the pages.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")      # yt-dlp of the virtual environment
sys.path.insert(0, str(ROOT / "clipper"))

from flask import Flask, jsonify, request, send_file, send_from_directory  # noqa: E402

import api_plans  # noqa: E402
import auto_clip  # noqa: E402
import db  # noqa: E402
import jobs  # noqa: E402
import model_router as router  # noqa: E402

CLIPPER = ROOT / "clipper"
SOURCES = CLIPPER / "sources"
VIDEO_EXT = (".mp4", ".mov", ".mkv", ".webm", ".m4v")
LOW = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
_PCT = re.compile(r"^\[\s*(\d{1,3})%\]\s*(.*)")

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 ** 3
api_plans.init_app(app)
if "api_plans" not in app.blueprints:
    app.register_blueprint(api_plans.bp)


def ok(data=None, http: int = 200):
    return jsonify({"ok": True, "data": data, "error": None}), http


def err(message: str, http: int = 400, code: str = "bad_request"):
    return jsonify({"ok": False, "data": None, "error": message, "code": code}), http


def body() -> dict:
    b = request.get_json(silent=True)
    return b if isinstance(b, dict) else {}


@app.before_request
def only_this_computer():
    """Another website open in the same browser must not be able to use this server (DNS rebinding, cross-site posts)."""
    host = urllib.parse.urlsplit("//" + (request.host or "")).hostname
    if host not in ("127.0.0.1", "localhost"):
        return err("Alamat ini tidak diizinkan.", 403, "bad_host")
    if request.method not in ("GET", "HEAD") and request.headers.get("X-Clipper") != "1":      # a custom header cannot be sent cross-site without permission
        return err("Permintaan ditolak.", 403, "bad_origin")
    return None


# ----------------------------------------------------------------------------------------------- pages
@app.get("/")
def page():
    return send_from_directory(ROOT / "web", "index.html", max_age=0)


@app.get("/web/<path:name>")
def static_file(name: str):
    return send_from_directory(ROOT / "web", name, max_age=0)


@app.get("/fonts/<path:name>")
def font(name: str):
    return send_from_directory(CLIPPER / "assets" / "fonts", name, max_age=86400)


# ----------------------------------------------------------------------------------------------- settings
def public_settings() -> dict:
    s = router.load_settings()
    ready, why = router.ready()
    conf = router._conf()
    return {"base_url": conf.get("base_url", ""), "has_key": bool(router._key()), "model": conf.get("model", ""), "video_model": conf.get("video_model", ""),
            "backup_model": s.get("backup_model", ""), "language": s.get("language") or "id", "ready": ready, "message": why, "presets": router.PRESETS}


@app.get("/api/settings")
def settings_get():
    return ok(public_settings())


@app.post("/api/settings")
def settings_save():
    b = body()
    old = router.load_settings()
    try:
        url = router.clean_base_url(b.get("base_url", ""))
    except ValueError as e:
        return err(str(e))
    new_key = str(b.get("api_key") or "").strip()
    same_host = urllib.parse.urlsplit(url).netloc == urllib.parse.urlsplit(str(old.get("base_url") or "")).netloc
    key = new_key or (str(old.get("api_key") or "") if same_host else "")          # a saved key never follows to a different address
    if not key and not router.is_local(url):
        return err("Isi API key untuk alamat ini.", 400, "need_key")
    lang = str(b.get("language") or "id").strip().lower()
    if not re.fullmatch(r"[a-z]{2,3}|auto", lang):
        return err("Bahasa ditulis dengan kode, misalnya id atau en.")
    new = {**old, "base_url": url, "api_key": key, "language": lang}
    for k in ("model", "video_model", "backup_model"):
        new[k] = str(b.get(k) or "").strip()[:200]
    router.save_settings(new)
    router.apply_env()
    return ok(public_settings())


@app.get("/api/models")
def models():
    try:
        return ok({"models": router.list_models()})
    except (RuntimeError, ValueError) as e:
        return err(str(e), 502, "models_failed")


@app.post("/api/settings/test")
def settings_test():
    try:
        return ok(router.test_connection())
    except (RuntimeError, ValueError, subprocess.SubprocessError, OSError) as e:
        return err(str(e)[:400], 502, "test_failed")


# ----------------------------------------------------------------------------------------------- find moments
def run_engine(job, cmd: list[str]) -> None:
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONWARNINGS="ignore")
    env.pop("CLIPPER_GPU_JOB", None)
    p = subprocess.Popen([sys.executable, "-u", str(CLIPPER / "auto_clip.py"), *cmd], cwd=str(CLIPPER), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace", creationflags=LOW)
    job.set_pid(p.pid)
    last = ""
    for line in p.stdout:
        line = line.rstrip()
        m = _PCT.match(line)
        if m:
            job.progress(min(99, int(m.group(1))), m.group(2))
        elif line:
            job.log(line)
            last = line
    rc = p.wait()
    job.check_cancel()
    if rc:
        raise RuntimeError(last[:300] or f"proses berhenti dengan kode {rc}")


@app.post("/api/generate")
def generate():
    b = body()
    src = str(b.get("source") or "").strip()
    try:
        vid = auto_clip.youtube_id(src)
    except ValueError:
        return err("Tempel link YouTube yang valid, atau pilih file video.")
    if not src.startswith("http") and not (SOURCES / vid / "source.mp4").is_file():
        src = f"https://www.youtube.com/watch?v={vid}"
    ready, why = router.ready()
    if not ready:
        return err(f"{why} Buka Pengaturan AI dulu.", 400, "no_ai")
    try:
        n = max(1, min(8, int(b.get("n") or 3)))
    except (TypeError, ValueError):
        n = 3
    tpl = re.sub(r"[^a-z0-9_-]", "", str(b.get("template") or "auto").lower()) or "auto"
    hint = " ".join(str(b.get("hint") or "").split())[:200]
    router.apply_env()

    def work(job):
        run_engine(job, [src, "--n", str(n), "--template", tpl, "--stage", "plan", "--job-id", job.id] + (["--moment-hint", hint] if hint else []))
        con = db.connect()
        try:
            r = con.execute("SELECT id FROM clip_plans WHERE job_id=? ORDER BY id DESC LIMIT 1", (job.id,)).fetchone()
        finally:
            con.close()
        if r is None:
            raise RuntimeError("AI tidak menemukan momen yang layak di video ini.")
        return {"plan_id": r[0]}
    return ok({"job_id": jobs.run("plan", {"source": src, "n": n, "template": tpl, "hint": hint}, work, gpu=False)}, 202)


@app.post("/api/upload")
def upload():
    """A video file from this computer becomes a source called local-<hash>."""
    f = request.files.get("file")
    ext = Path(f.filename or "").suffix.lower() if f else ""
    if ext not in VIDEO_EXT:
        return err("Pilih file video: mp4, mov, mkv, webm, atau m4v.")
    SOURCES.mkdir(parents=True, exist_ok=True)
    tmp = SOURCES / f"upload-{os.getpid()}-{time.time_ns()}{ext}"
    h = hashlib.sha1()
    try:
        with open(tmp, "wb") as out:
            while chunk := f.stream.read(4 << 20):
                h.update(chunk)
                out.write(chunk)
        vid = "local-" + h.hexdigest()[:10]
        d = SOURCES / vid
        dst = d / "source.mp4"
        if not dst.is_file():
            pr = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,codec_name", "-of", "json", str(tmp)], capture_output=True, text=True, timeout=60)
            st = {s.get("codec_type"): s.get("codec_name") for s in (json.loads(pr.stdout or "{}").get("streams") or [])}
            if "video" not in st or "audio" not in st:
                return err("File ini tidak punya gambar dan suara, jadi tidak bisa dicari momennya.")
            d.mkdir(parents=True, exist_ok=True)
            if ext in (".mp4", ".m4v") and st["video"] in ("h264", "hevc", "av1", "vp9"):
                shutil.move(str(tmp), dst)
            else:
                part = d / "part.mp4"
                v = ["-c:v", "copy"] if st["video"] in ("h264", "hevc", "av1", "vp9") else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18"]
                r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-map", "0:v:0", "-map", "0:a:0", *v, "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(part)],
                                   capture_output=True, text=True, creationflags=LOW)
                if r.returncode:
                    return err("File video tidak bisa dibaca ffmpeg.")
                os.replace(part, dst)
            title = re.sub(r"[_\s]+", " ", Path(f.filename).stem).strip()[:120] or vid
            (d / "source.info.json").write_text(json.dumps({"id": vid, "title": title, "duration": auto_clip._probe_duration(dst)}, ensure_ascii=False), encoding="utf-8")
        return ok({"source": vid})
    finally:
        tmp.unlink(missing_ok=True)


@app.get("/api/jobs")
def jobs_active():
    return ok({"jobs": [slim(j) for j in jobs.recent(12, active=request.args.get("active") == "1")]})


def slim(j: dict) -> dict:
    msg = re.sub(r"^\d\d:\d\d:\d\d ", "", j["log"][-1]) if j["log"] else ""
    return {k: j[k] for k in ("id", "kind", "status", "progress", "error", "result", "args", "queue_pos", "started_at", "finished_at")} | {"message": msg, "log": j["log"][-12:]}


@app.get("/api/jobs/<job_id>")
def job_get(job_id: str):
    j = jobs.get(job_id)
    return ok(slim(j)) if j else err("Job tidak ditemukan.", 404, "not_found")


@app.post("/api/jobs/<job_id>/cancel")
def job_cancel(job_id: str):
    r = jobs.cancel(job_id)
    return ok(r) if r.get("ok") else err(r.get("message", "Gagal."), 409)


# ----------------------------------------------------------------------------------------------- results
def _finished(cid: int | None = None) -> list[dict]:
    """Rendered moments whose finished file is still on disk, newest first."""
    con = db.connect()
    try:
        rows = con.execute("SELECT c.id, c.slug, c.title_text, c.score, p.source_id, p.source_title FROM plan_candidates c JOIN clip_plans p ON p.id=c.plan_id "
                           "WHERE c.render_status='done' AND c.slug IS NOT NULL" + (" AND c.id=?" if cid else ""), (cid,) if cid else ()).fetchall()
    finally:
        con.close()
    out = []
    for r in rows:
        f = ROOT / "outputs" / r["source_id"] / (r["slug"] + ".mp4")
        if f.is_file():
            out.append(dict(r, file=f, made=f.stat().st_mtime))
    return sorted(out, key=lambda x: -x["made"])


def _needs_look(f: Path) -> bool:
    try:
        return json.loads(f.with_name(f.stem + "_quality.json").read_text(encoding="utf-8")).get("status") != "OK"
    except (OSError, ValueError, AttributeError):
        return False


@app.get("/api/clips")
def clips():
    return ok({"clips": [{"id": c["id"], "title": c["title_text"] or c["file"].stem, "source": c["source_title"] or "", "score": c["score"], "check": _needs_look(c["file"]),
                          "video": f"/api/clips/{c['id']}/video"} for c in _finished()[:100]]})


@app.get("/api/clips/<int:cid>/video")
def clip_video(cid: int):
    found = _finished(cid)
    if not found:
        return err("Clip tidak ditemukan.", 404, "not_found")
    f = found[0]["file"]
    return send_file(str(f), mimetype="video/mp4", conditional=True, as_attachment=request.args.get("download") == "1", download_name=f.name)


def main() -> int:
    ap = argparse.ArgumentParser(description="Clipping Tools")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    missing = [t for t in ("ffmpeg", "ffprobe", "yt-dlp") if not shutil.which(t)]
    if missing:
        print("Belum terpasang:", ", ".join(missing), "(lihat README bagian Install)")
    db.connect().close()
    jobs.mark_interrupted()
    url = f"http://127.0.0.1:{a.port}"
    print("Clipping Tools:", url)
    if not a.no_browser:
        threading.Timer(1.0, webbrowser.open, (url,)).start()
    app.run("127.0.0.1", a.port, threaded=True, debug=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
