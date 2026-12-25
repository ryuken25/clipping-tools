"""Clip queries + serialisation for the dashboard API (the exact `clip` shape the frontend expects)."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import db
import risk as RISK

SORTS = {"new", "old", "title", "dur", "qa", "views"}
STATUS_ALIASES = {"versi lama": "superseded", "superseded": "superseded", "belum upload": "rendered", "belum": "rendered", "publik": "public", "disembunyikan": "hidden", "rendered": "rendered",
                  "private": "private", "public": "public", "hidden": "hidden"}

_SELECT = """
SELECT c.*, p.source_url, p.source_title, p.source_channel, p.template AS p_template,
       u.id AS u_id, u.channel AS u_channel, u.video_id, u.studio_url, u.watch_url, u.privacy, u.publish_at, u.uploaded_at, u.published_at,
       u.hidden_at, u.upload_status, u.rejection_reason, u.licensed_content, u.last_checked_at,
       (SELECT views FROM yt_stats s WHERE s.video_id=u.video_id ORDER BY s.fetched_at DESC, s.rowid DESC LIMIT 1) AS views,
       (SELECT likes FROM yt_stats s WHERE s.video_id=u.video_id ORDER BY s.fetched_at DESC, s.rowid DESC LIMIT 1) AS likes,
       (SELECT COUNT(*) FROM clips x WHERE x.version_group IS NOT NULL AND x.version_group=c.version_group) AS version_count
FROM clips c LEFT JOIN projects p ON p.id=c.project_id LEFT JOIN uploads u ON u.clip_id=c.id
"""


def status_of(row) -> str:
    if row["u_id"] is None:
        return "superseded" if row["superseded_by"] else "rendered"
    if row["hidden_at"]:
        return "hidden"
    return "public" if row["privacy"] == "public" else "private"


def _loads(s, default):
    try:
        return json.loads(s) if s else default
    except ValueError:
        return default


def _viral_score_estimate(context_line: str):
    """Read an explicitly labeled editorial estimate from the clip context."""
    m = re.search(r"Skor viral dari brief:\s*(\d+(?:[.,]\d+)?)\s*/\s*10", context_line or "", re.IGNORECASE)
    if not m:
        return None
    try:
        return float(m.group(1).replace(",", "."))
    except ValueError:
        return None


def qa_note(score, flags) -> str:
    if not flags:
        return "Belum ada data QA."
    nf, nw = flags.get("n_fail", 0), flags.get("n_warn", 0)
    if nf:
        return f"Gagal QA ({nf} gate keras): " + ", ".join((flags.get("failed") or [])[:4])
    if nw:
        return f"Lolos QA, {nw} peringatan: " + ", ".join((flags.get("warned") or [])[:4])
    return "Lolos QA tanpa peringatan."


# ------------------------------------------------------------------ NEEDS_REVIEW reasons (P3.4)
_rep_cache: dict = {}


def _read_cached(p: Path):
    try:
        st = p.stat()
    except OSError:
        return None
    key = (str(p), st.st_mtime, st.st_size)
    if key not in _rep_cache:
        if len(_rep_cache) > 400:
            _rep_cache.clear()
        _rep_cache[key] = db._read_json(p)
    return _rep_cache[key]


def _gate_text(g: dict) -> str:
    v, th, det = g.get("value"), g.get("threshold"), (g.get("detail") or "").strip()
    txt = str(g.get("name") or g.get("id"))
    if v not in (None, ""):
        txt += f": {v}" + (f" (batas {th})" if th not in (None, "") else "")
    return txt + (f". {det}" if det else "")


def _qa_for(row) -> tuple[dict | None, dict, str]:
    """(qa report with gates, run-level info, where it came from) for this render: active edit version > auto-clip loop for this slug > clip_qa/qa_report.json."""
    slug, mp4 = row["slug"], Path(row["file_path"])
    info: dict = {}
    con = db.connect()
    try:
        ed = con.execute("SELECT qa_json FROM clip_edits WHERE clip_id=? AND is_active=1 AND qa_json IS NOT NULL ORDER BY version DESC LIMIT 1", (row["id"],)).fetchone()
    except Exception:  # noqa: BLE001
        ed = None
    finally:
        con.close()
    if ed:
        q = _loads(ed[0], None)
        if isinstance(q, dict) and q.get("gates"):
            return q, info, "edit"
    m = db._AC.match(slug)
    if m:
        rep = _read_cached(db.OUTPUTS / m["vid"] / (m["stamp"] + (m["ext"] or "")) / "report.json")
        for c in (rep or {}).get("clips", []):
            if c.get("index") == int(m["idx"]):
                info = {"run_status": c.get("status"), "human_check": [str(x) for x in (c.get("human_check") or [])][:8]}
                for lp in c.get("loops") or []:
                    if lp.get("slug") == slug and isinstance((lp.get("qa") or {}).get("gates"), list):
                        return lp["qa"], info, "report"
                q = (c.get("final") or {}).get("qa")
                if isinstance(q, dict) and q.get("gates") and (c.get("final") or {}).get("slug") == slug:
                    return q, info, "report"
    q = _read_cached(mp4.parent / "clip_qa" / "qa_report.json")
    if isinstance(q, dict) and q.get("gates"):
        return q, info, "clip_qa"
    return None, info, ""


def review_info(row) -> dict:
    """{status, reasons[{id,name,level,hard,value,threshold,text}], human_check[], source}: the gates that failed / warned for this render."""
    try:
        qa, info, src = _qa_for(row)
    except Exception:  # noqa: BLE001
        qa, info, src = None, {}, ""
    reasons = []
    if qa:
        for g in qa.get("gates") or []:
            stt = g.get("status")
            if stt in ("FAIL", "WARN"):
                reasons.append({"id": g.get("id"), "name": g.get("name") or g.get("id"), "level": "fail" if stt == "FAIL" else "warn", "hard": bool(g.get("hard")),
                                "value": g.get("value"), "threshold": g.get("threshold"), "text": _gate_text(g)})
        reasons.sort(key=lambda r: (r["level"] != "fail", not r["hard"]))
    else:                                                  # no report on disk: ids only, from the importer's flags
        fl = _loads(row["qa_flags_json"], None) or {}
        for lvl, key in (("fail", "failed"), ("warn", "warned")):
            for gid in fl.get(key) or []:
                reasons.append({"id": gid, "name": gid, "level": lvl, "hard": lvl == "fail", "value": None, "threshold": None, "text": str(gid)})
    nf = sum(1 for r in reasons if r["level"] == "fail")
    status = info.get("run_status") or (("NEEDS_REVIEW" if nf else "OK") if (qa or reasons) else None)
    if nf and status == "OK":
        status = "NEEDS_REVIEW"
    return {"status": status, "reasons": reasons, "human_check": info.get("human_check") or [], "source": src}


def ready_score(flags, risk_level: str) -> int:
    """Skor 'siap upload' 0-100: QA lolos (40) + loudness -14 +-1 LUFS (25) + ending utuh (20) + risiko bukan high (15)."""
    s = 0
    if flags:
        if flags.get("hard_pass") and not flags.get("n_fail"):
            s += 40
        lufs = flags.get("lufs")
        if isinstance(lufs, (int, float)) and abs(lufs + 14.0) <= 1.0:
            s += 25
        bad = [g for g in (flags.get("failed") or []) + (flags.get("warned") or []) if "end" in str(g) and ("tail" in str(g) or "ending" in str(g))]
        if not bad:
            s += 20
    if risk_level != "high":
        s += 15
    return s


def _thumb_summary(clip_id: int) -> dict:
    """{thumbnails_active: {id, url} | None, thumbnail_count} from clip_thumbnails (thumbs.py); never raises."""
    try:
        import thumbs
        return thumbs.summary(clip_id)
    except Exception:  # noqa: BLE001
        return {"thumbnails_active": None, "thumbnail_count": 0}


def serialize(row, *, risk: dict | None = None) -> dict:
    flags = _loads(row["qa_flags_json"], None)
    clip = dict(row)
    proj = {"source_title": row["source_title"], "source_channel": row["source_channel"], "source_url": row["source_url"]}
    rk = risk or RISK.assess(clip, proj, audio=False)
    title = row["title_final"] or row["title_id"] or ""
    try:
        import smart_title
        if smart_title.looks_like_slug(title, row["slug"]):
            import auto_titles
            title = smart_title._tidy(auto_titles._meta_hook(row["file_path"] or "")) or ""        # the render's own hook (cheap file read); LLM fills the rest in the background
            if smart_title.looks_like_slug(title, row["slug"]):
                title = "Judul sedang dibuat…"                                                   # never show the file slug
    except Exception:  # noqa: BLE001
        title = title if title and "-" not in title else "Tanpa judul"
    st = status_of(row)
    rv = review_info(row)
    return {
        "id": row["id"], "project_id": row["project_id"], "project": row["source_title"] or "", "slug": row["slug"], "title": title,
        "title_en": row["title_en"] or "", "title_id": row["title_id"] or "", "channel": row["channel"], "template": row["template"],
        "duration_s": row["duration_s"], "qa_score": row["qa_score"], "qa_note": qa_note(row["qa_score"], flags), "created_at": row["created_at"],
        "status": st, "video_id": row["video_id"], "studio_url": row["studio_url"], "watch_url": row["watch_url"],
        "views": row["views"], "likes": row["likes"], "description": row["description"] or "",
        "hashtags": _loads(row["user_hashtags_json"], []), "context_line": row["context_line"] or "",
        "viral_score_estimate": _viral_score_estimate(row["context_line"] or ""),
        "draft": (_loads(row["draft_json"], None) if "draft_json" in row.keys() else None),
        "thumb_url": f"/api/clips/{row['id']}/thumb", **_thumb_summary(row["id"]), "ready_score": ready_score(flags, rk["level"]),
        "risk": {"level": rk["level"], "reasons": rk["reasons"]},
        "checks": {"upload_status": row["upload_status"], "rejection_reason": row["rejection_reason"],
                   "licensed_content": None if row["licensed_content"] is None else bool(row["licensed_content"])},
        "source": {"title": row["source_title"] or "", "channel": row["source_channel"] or "", "url": row["source_url"] or ""},
        "privacy": row["privacy"], "publish_at": row["publish_at"], "hidden_at": row["hidden_at"], "last_checked_at": row["last_checked_at"],
        "source_start_s": row["source_start_s"],
        "superseded": bool(row["superseded_by"]) and row["u_id"] is None, "superseded_by": row["superseded_by"], "version_group": row["version_group"],
        "version_count": row["version_count"] or 1,
        "review_status": rv["status"], "needs_review": rv["status"] == "NEEDS_REVIEW", "review_reasons": rv["reasons"], "review_human_check": rv["human_check"],
    }


def playable_path(row) -> str:
    """The file that IS this clip right now: the active edit version's render (Edit Video, final) when it exists on disk, else the original render.
    The player, the YouTube / TikTok / Instagram + Facebook uploads and the 'Versi klip' list all use it, so an edited clip is never posted as its unedited original."""
    try:
        import edit_store as ES
        v = ES.active_version(int(row["id"]))
        rp = (v or {}).get("rendered_path")
        if rp and Path(rp).is_file():
            return str(rp)
    except Exception:  # noqa: BLE001 - never let a missing table / bad row break plain playback
        pass
    return row["file_path"]


def raw_row(clip_id: int):
    con = db.connect()
    try:
        return con.execute(_SELECT + " WHERE c.id=?", (clip_id,)).fetchone()
    finally:
        con.close()


def versions_of(clip_id: int) -> list[dict]:
    """All versions in this clip's group, newest first (empty list when the clip is alone)."""
    con = db.connect()
    try:
        g = con.execute("SELECT version_group FROM clips WHERE id=?", (clip_id,)).fetchone()
        if not g or g[0] is None:
            return []
        rows = con.execute("SELECT id, slug, qa_score, created_at, duration_s, superseded_by FROM clips WHERE version_group=? ORDER BY created_at DESC, id DESC", (g[0],)).fetchall()
    finally:
        con.close()
    return [{"id": r["id"], "slug": r["slug"], "qa_score": r["qa_score"], "created_at": r["created_at"], "duration_s": r["duration_s"],
             "superseded": bool(r["superseded_by"]), "current": r["id"] == clip_id} for r in rows]


def get_clip(clip_id: int) -> dict | None:
    r = raw_row(clip_id)
    if not r:
        return None
    out = serialize(r)
    out["versions"] = versions_of(clip_id)
    return out


def list_clips(channel: str = "", status: str = "", q: str = "", sort: str = "new", include_old: bool = False) -> list[dict]:
    """include_old=False hides superseded versions (older iterations of a clip); status='superseded' shows only those."""
    con = db.connect()
    try:
        rows = con.execute(_SELECT).fetchall()
    finally:
        con.close()
    status = STATUS_ALIASES.get(status.strip().lower(), status.strip().lower()) if status else ""
    needle = q.strip().lower()
    out = []
    for r in rows:
        if channel and r["channel"] != channel:
            continue
        if status and status_of(r) != status:
            continue
        if not include_old and not status and r["superseded_by"] and r["u_id"] is None:
            continue
        if needle:
            blob = " ".join(str(r[k] or "") for k in ("slug", "title_final", "title_id", "title_en", "description", "source_title", "source_channel", "context_line")).lower()
            if needle not in blob:
                continue
        out.append(serialize(r))
    keyf = {
        "new": (lambda c: c["created_at"] or "", True), "old": (lambda c: c["created_at"] or "", False),
        "title": (lambda c: (c["title"] or "").lower(), False), "dur": (lambda c: c["duration_s"] or 0, True),
        "qa": (lambda c: c["qa_score"] if c["qa_score"] is not None else -1, True), "views": (lambda c: c["views"] or 0, True),
    }
    f, rev = keyf.get(sort, keyf["new"])
    out.sort(key=f, reverse=rev)
    return out


def thumb_path(row) -> Path | None:
    """renders\\<dir>\\thumb.jpg (cached): one frame at ~35% of the clip via ffmpeg."""
    mp4 = Path(row["file_path"])
    if not mp4.is_file():
        return None
    th = mp4.parent / "thumb.jpg" if mp4.name.endswith("-vertical.mp4") else mp4.with_name(mp4.stem + ".thumb.jpg")      # sheet clips share one folder: a thumbnail per file
    if th.is_file() and th.stat().st_mtime >= mp4.stat().st_mtime:
        return th
    dur = row["duration_s"] or 10.0
    t = max(0.0, float(dur) * 0.35)
    r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{t:.2f}", "-i", str(mp4), "-frames:v", "1",
                        "-vf", "scale=360:-2", "-q:v", "4", str(th)], capture_output=True, timeout=60)
    return th if r.returncode == 0 and th.is_file() else None
