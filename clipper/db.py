"""Clipping Tools database (single source of truth) + renders importer.

    python db.py import      scan renders\\*\\ and upsert clips (idempotent)
    python db.py migrate     apply db\\migrations\\*.sql
    python db.py stats
    python db.py regroup     recompute clip version groups (clip_versions.py)

DB file: clipper.db (override: env CLIPPER_DB). WAL mode, foreign keys ON.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
MIGRATIONS = APP_DIR / "db" / "migrations"
OUTPUTS = ROOT / "outputs"
CHANNELS = ("vtuber", "momen", "kas")

_migrated: set[str] = set()
_mig_lock = threading.Lock()
_import_lock = threading.Lock()


def db_path() -> Path:
    return Path(os.environ.get("CLIPPER_DB") or (ROOT / "clipper.db"))


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def connect() -> sqlite3.Connection:
    p = db_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(p), timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA foreign_keys=ON")
    con.execute("PRAGMA busy_timeout=30000")
    key = str(p.resolve())
    if key not in _migrated:
        with _mig_lock:
            if key not in _migrated:
                migrate(con)
                _migrated.add(key)
    return con


def migrate(con: sqlite3.Connection) -> list[str]:
    """Apply numbered migrations once each; statements run one by one and 'duplicate column' is tolerated (idempotent)."""
    con.execute("CREATE TABLE IF NOT EXISTS schema_migrations(version TEXT PRIMARY KEY, applied_at TEXT)")
    done = {r[0] for r in con.execute("SELECT version FROM schema_migrations")}
    applied = []
    for f in sorted(MIGRATIONS.glob("[0-9][0-9][0-9][0-9]_*.sql")):
        if f.stem in done:
            continue
        sql = f.read_text(encoding="utf-8")
        sql = "\n".join(ln for ln in sql.splitlines() if not ln.strip().startswith("--"))
        for stmt in (s.strip() for s in sql.split(";")):
            if not stmt:
                continue
            try:
                con.execute(stmt)
            except sqlite3.OperationalError as exc:
                if "duplicate column" in str(exc).lower() or "already exists" in str(exc).lower():
                    continue
                raise
        con.execute("INSERT OR REPLACE INTO schema_migrations(version, applied_at) VALUES(?,?)", (f.stem, now_iso()))
        con.commit()
        applied.append(f.stem)
    return applied


# ------------------------------------------------------------------ settings (key/value json)
SETTINGS_DEFAULTS = {
    "core_hashtags": {},
    "banned_phrases": [],                # extra phrases on top of templates\*.json description_rules.banned
    "scraper_interval_min": 60,
    "renders_path": "",                  # empty = dashboard\renders
    "api_refresh_enabled": False,        # optional 'Refresh via API' (videos.list statistics); default off
    "clips_per_source": 2,               # clips auto_clip makes per source video when --n is not given (1-8)
    "review_before_render": True,        # Generate klip: pick moments + hooks on the Review page before anything is rendered (checkbox default)
    "plan_expiry_hours": 48,             # an unanswered plan expires after this many hours (it stays and can be resumed)
}


def settings_value(key: str, default=None):
    """Validated setting for scripts (auto_clip.py etc.): settings_value('clips_per_source') -> int 1..8 (default 2). Never raises (DB trouble -> default)."""
    try:
        v = get_setting(key, None)
    except Exception:  # noqa: BLE001
        v = None
    if key == "clips_per_source":
        try:
            return max(1, min(8, int(v)))
        except (TypeError, ValueError):
            return SETTINGS_DEFAULTS["clips_per_source"]
    return SETTINGS_DEFAULTS.get(key, default) if v is None else v


def get_setting(key: str, default=None, con: sqlite3.Connection | None = None):
    own = con is None
    con = con or connect()
    try:
        r = con.execute("SELECT value_json FROM settings WHERE key=?", (key,)).fetchone()
    finally:
        if own:
            con.close()
    if r is None:
        return SETTINGS_DEFAULTS.get(key, default) if default is None else default
    try:
        return json.loads(r[0])
    except ValueError:
        return default


def set_setting(key: str, value, con: sqlite3.Connection | None = None) -> None:
    own = con is None
    con = con or connect()
    try:
        con.execute("INSERT INTO settings(key, value_json) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json",
                    (key, json.dumps(value, ensure_ascii=False)))
        con.commit()
    finally:
        if own:
            con.close()


def all_settings() -> dict:
    out = {k: json.loads(json.dumps(v)) for k, v in SETTINGS_DEFAULTS.items()}
    con = connect()
    try:
        for r in con.execute("SELECT key, value_json FROM settings"):
            if r[0].startswith(("_", "quota_exhausted:", "scrape_last", "scrape_public:")):   # internal state, not user settings
                continue
            try:
                out[r[0]] = json.loads(r[1])
            except ValueError:
                pass
    finally:
        con.close()
    return out


def renders_dir() -> Path:
    custom = str(get_setting("renders_path", "") or "").strip()
    return Path(custom) if custom else APP_DIR / "renders"


# ------------------------------------------------------------------ helpers
def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def studio_url(video_id: str) -> str:
    return f"https://studio.youtube.com/video/{video_id}/edit"


def watch_url(video_id: str) -> str:
    return f"https://youtube.com/shorts/{video_id}"


def _ffprobe_duration(p: Path) -> float | None:
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(p)],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        return round(float(out), 2)
    except Exception:  # noqa: BLE001
        return None


def _read_json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


# ------------------------------------------------------------------ importer
_AC = re.compile(r"^ac-(?P<vid>.+)-(?P<stamp>\d{8}-\d{6})(?P<ext>-extended|-range|-plan)?-clip(?P<idx>\d+)(?P<fix>-fix\d+)?$")
SOURCE_GUESS = ()


def _source_info(vid: str) -> dict:
    info = _read_json(APP_DIR / "sources" / vid / "source.info.json") or {}
    return {"url": info.get("webpage_url") or f"https://www.youtube.com/watch?v={vid}", "title": info.get("title") or vid,
            "channel": info.get("channel") or info.get("uploader") or "", "offset": float(info.get("time_offset") or 0.0)}     # offset: a source cut out of a longer video (seconds into the original)


def _guess_template(name: str, meta: dict) -> str:
    t = str((meta or {}).get("template") or "").strip().lower()
    if t in ("vtuber", "podcast", "finance"):
        return t
    n = name.lower()
    if "vtuber" in n or "kobo" in n:
        return "vtuber"
    if "finance" in n:
        return "finance"
    return "podcast"


def _qa_from(rep: dict | None) -> tuple[float | None, dict | None]:
    if not isinstance(rep, dict) or "gates" not in rep:
        return None, None
    gates = rep.get("gates") or []
    nf = int(rep.get("n_fail") or sum(1 for g in gates if g.get("status") == "FAIL"))
    nw = int(rep.get("n_warn") or sum(1 for g in gates if g.get("status") == "WARN"))
    hard = bool(rep.get("hard_pass", nf == 0))
    score = max(0, 100 - 20 * nf - 4 * nw)
    if not hard:
        score = min(score, 59)
    audio = rep.get("audio") or {}
    flags = {"hard_pass": hard, "n_fail": nf, "n_warn": nw, "lufs": audio.get("lufs"),
             "failed": [g.get("id") for g in gates if g.get("status") == "FAIL"],
             "warned": [g.get("id") for g in gates if g.get("status") == "WARN"],
             "duration_s": audio.get("duration_s")}
    return float(score), flags


def _find_vertical(d: Path) -> Path | None:
    exact = d / f"{d.name}-vertical.mp4"
    if exact.is_file():
        return exact
    cands = sorted(p for p in d.glob("*-vertical.mp4") if not p.name.endswith("-clean.mp4"))
    return cands[0] if cands else None


def _ac_report(vid: str, stamp: str) -> dict | None:
    return _read_json(OUTPUTS / vid / stamp / "report.json")


def derive_clip(d: Path, mp4: Path) -> dict:
    """Everything the importer can learn about one render dir (best effort; never raises on odd content)."""
    name = d.name
    meta = {}
    for mp in sorted(d.glob("*-meta.json")):
        meta = _read_json(mp) or {}
        break
    plan = _read_json(d / "plan.json") or {}
    out = {"slug": name, "template": None, "title_en": "", "title_id": "", "context": "", "src": None, "start": None, "end": None, "qa": None, "dur": None,
           "hook": str(meta.get("hook") or "")}
    m = _AC.match(name)
    rclip = {}
    report = None
    if m:
        report = _ac_report(m["vid"], m["stamp"] + (m["ext"] or ""))
        idx = int(m["idx"])
        for c in (report or {}).get("clips", []):
            if c.get("index") == idx:
                rclip = c
                break
        if not rclip and m["ext"] in ("-range", "-plan"):        # a range / plan render writes range_report.json (one clip) or plan_report.json ({clips: [...]}) instead of report.json
            alt = OUTPUTS / m["vid"] / (m["stamp"] + m["ext"])
            rr = _read_json(alt / "range_report.json") if m["ext"] == "-range" else None
            if isinstance(rr, dict) and rr.get("source_start") is not None:
                rclip = rr
            else:
                pr = _read_json(alt / "plan_report.json") or {}
                rclip = next((c for c in pr.get("clips", []) if c.get("index") == idx), {})
        out["src"] = _source_info(m["vid"])
        if report and report.get("url"):
            out["src"]["url"] = report["url"]
            out["src"]["title"] = report.get("title") or out["src"]["title"]
        out["template"] = (report or {}).get("template")
        out["title_id"] = str(rclip.get("title") or "")
        out["start"], out["end"] = rclip.get("source_start"), rclip.get("source_end")
        off = float((out["src"] or {}).get("offset") or 0.0)
        if off and out["start"] is not None:
            out["start"], out["end"] = round(float(out["start"]) + off, 2), (round(float(out["end"]) + off, 2) if out["end"] is not None else None)
        out["hook"] = str((rclip.get("hook") or {}).get("chosen") or out["hook"])
    else:
        tokens = set(re.split(r"[-_]+", name.lower()))
        for tok, vid in SOURCE_GUESS:
            if tok in tokens:
                out["src"] = _source_info(vid)
                break
    out["title_en"] = str(meta.get("title_en") or out["title_en"])
    out["title_id"] = str(meta.get("title_id") or out["title_id"])
    out["template"] = _guess_template(name, {"template": meta.get("template") or out["template"]})
    # QA: clip_qa/qa_report.json beside the render, else the auto-clip report
    qrep = _read_json(d / "clip_qa" / "qa_report.json")
    if qrep is None and rclip:
        qrep = (rclip.get("final") or {}).get("qa")
    out["qa"] = _qa_from(qrep)
    dur = plan.get("duration") or (rclip.get("final") or {}).get("duration") or ((qrep or {}).get("audio") or {}).get("duration_s")
    out["dur"] = round(float(dur), 2) if dur else None
    return out


def _get_project(con: sqlite3.Connection, src: dict | None, template: str, created: str) -> int:
    url = (src or {}).get("url", "")
    row = con.execute("SELECT id FROM projects WHERE source_url=? AND IFNULL(template,'')=?", (url, template)).fetchone()
    if row:
        return row[0]
    title = (src or {}).get("title") or ("Render lokal (tanpa sumber)" if not url else "")
    cur = con.execute("INSERT INTO projects(source_url, source_title, source_channel, template, created_at, notes) VALUES(?,?,?,?,?,?)",
                      (url, title, (src or {}).get("channel", ""), template, created,
                       "" if url else "Sumber tidak diketahui (render manual)."))
    return cur.lastrowid


def backfill_sources(con: sqlite3.Connection) -> int:
    """Clips imported WITHOUT a source (project without a link, no start time) whose folder name says which source they came from (plan renders were not recognised
    before): give them the project of their source and the start / end, so the description carries the "Sumber:" link at the right moment."""
    n = 0
    rows = con.execute("SELECT c.id, c.slug, c.file_path, c.template, c.created_at FROM clips c LEFT JOIN projects p ON p.id=c.project_id "
                       "WHERE (p.source_url IS NULL OR p.source_url='') AND c.slug LIKE 'ac-%'").fetchall()
    for r in rows:
        if not _AC.match(r["slug"] or ""):
            continue
        info = derive_clip(Path(r["file_path"]).parent, Path(r["file_path"]))
        if not (info["src"] or {}).get("url"):
            continue
        pid = _get_project(con, info["src"], r["template"] or info["template"], r["created_at"])
        con.execute("UPDATE clips SET project_id=?, source_start_s=COALESCE(source_start_s, ?), source_end_s=COALESCE(source_end_s, ?), updated_at=? WHERE id=?",
                    (pid, info["start"], info["end"], now_iso(), r["id"]))
        n += 1
    return n


def import_renders(renders: str | Path | None = None, log=None) -> dict:
    """Upsert every renders\\<dir>\\*-vertical.mp4. Key = file_path; user edits (title_final, description, hashtags, context) are never touched."""
    with _import_lock:
        log = log or (lambda *_: None)
        base = Path(renders) if renders else renders_dir()
        stats = {"scanned": 0, "new": 0, "updated": 0, "skipped": 0, "duplicate_sha": 0, "uploads_backfilled": 0}
        if not base.is_dir():
            return stats
        con = connect()
        try:
            for d in sorted(p for p in base.iterdir() if p.is_dir() and not p.name.startswith("_")):
                mp4 = _find_vertical(d)
                if not mp4:
                    continue
                stats["scanned"] += 1
                st = mp4.stat()
                row = con.execute("SELECT id, file_sha256, file_mtime, file_size, duration_s FROM clips WHERE file_path=?", (str(mp4),)).fetchone()
                unchanged = row and row["file_mtime"] == st.st_mtime and row["file_size"] == st.st_size
                if unchanged and row["duration_s"]:
                    stats["skipped"] += 1
                    continue
                sha = row["file_sha256"] if unchanged else sha256_file(mp4)
                info = derive_clip(d, mp4)
                created = datetime.fromtimestamp(st.st_mtime).astimezone().isoformat(timespec="seconds")
                dur = info["dur"] or _ffprobe_duration(mp4)
                score, flags = info["qa"] or (None, None)
                tpl = info["template"]
                channel = "vtuber" if tpl == "vtuber" else "momen"
                if row:
                    con.execute("UPDATE clips SET file_sha256=?, duration_s=?, qa_score=?, qa_flags_json=?, file_mtime=?, file_size=?, updated_at=? WHERE id=?",
                                (sha, dur, score, json.dumps(flags) if flags else None, st.st_mtime, st.st_size, now_iso(), row["id"]))
                    stats["updated"] += 1
                    continue
                other = con.execute("SELECT id, file_path FROM clips WHERE file_sha256=?", (sha,)).fetchone()
                if other:                       # identical file already registered under another path (a copy): keep one
                    stats["duplicate_sha"] += 1
                    continue
                pid = _get_project(con, info["src"], tpl, created)
                con.execute("""INSERT INTO clips(project_id, slug, file_path, file_sha256, duration_s, qa_score, qa_flags_json, template, channel,
                               title_en, title_id, context_line, created_at, updated_at, source_start_s, source_end_s, file_mtime, file_size)
                               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                            (pid, info["slug"], str(mp4), sha, dur, score, json.dumps(flags) if flags else None, tpl, channel,
                             info["title_en"], info["title_id"], "", created, now_iso(), info["start"], info["end"], st.st_mtime, st.st_size))
                stats["new"] += 1
            con.commit()
            stats["uploads_backfilled"] = backfill_uploads(con)
            con.commit()
            try:
                stats["sources_backfilled"] = backfill_sources(con)
                con.commit()
            except Exception as exc:  # noqa: BLE001 - a missing source link must never break the importer
                stats["sources_error"] = f"{type(exc).__name__}: {exc}"[:160]
            try:                                     # P3.2: group iterations of the same clip (hides older versions, deletes nothing)
                import clip_versions
                stats["versions"] = clip_versions.regroup(con)
            except Exception as exc:  # noqa: BLE001 - grouping must never break the importer
                stats["versions_error"] = f"{type(exc).__name__}: {exc}"[:160]
        finally:
            con.close()
        log(f"import: {stats}")
        return stats


def backfill_uploads(con: sqlite3.Connection) -> int:
    return 0


def main(argv=None) -> int:
    a = list(argv if argv is not None else sys.argv[1:])
    cmd = a[0] if a else "import"
    if cmd == "migrate":
        con = connect()
        print("migrations:", [r[0] for r in con.execute("SELECT version FROM schema_migrations ORDER BY version")])
        return 0
    if cmd == "import":
        print(json.dumps(import_renders(log=print), indent=1))
        return 0
    if cmd == "regroup":
        import clip_versions
        print(json.dumps(clip_versions.regroup(), indent=1))
        return 0
    if cmd == "stats":
        con = connect()
        for t in ("projects", "clips", "uploads", "yt_stats", "channel_stats", "quota_log", "jobs"):
            print(t, con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])
        return 0
    print("usage: python db.py import|migrate|stats")
    return 2


if __name__ == "__main__":
    sys.exit(main())
