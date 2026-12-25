"""edit_store: clip_edits table access (drafts, versions, activation) + the `effective edit` loader the renderer uses.

    version 0       = the autosaved draft (PUT /edit/draft); at most one per clip
    version 1..n    = rendered finals (render mode "final"); exactly one is_active at a time
For edit_render.py (render engineer):
    effective_for(clip_id, version=None) -> {"edits","effective","auto","meta","duration","clip"}
        version None  -> the draft if there is one, else the active version, else empty edits
        version N     -> that saved version's edits
        effective = edit_core.effective(auto, edits): people (renamed), turns (speaker_fixes applied), framing (auto + user blocks, each with
                    auto: bool), captions (merged, user ones locked: True, colour = the speaking person's colour), trim, locked ranges.
    next_version(clip_id) -> max(version) + 1  (use it for output file names; the API assigns the row at success)
"""
from __future__ import annotations

import json
from pathlib import Path

import clipdata
import db
import edit_core as EC


def _canon(e) -> str:
    e = dict(e or {})
    if not (e.get("sfx") or {}).get("deleted") and not (e.get("sfx") or {}).get("items"):
        e.pop("sfx", None)                    # an empty sfx block equals "no sfx key" (older versions never had it)
    for k in EC.FUTURE_KEYS:                  # texts / track_fixes / commentary: empty = absent, same reason
        if not e.get(k):
            e.pop(k, None)
    return json.dumps(e, sort_keys=True, ensure_ascii=False)


def _row_dict(r) -> dict:
    d = dict(r)
    d["edits"] = json.loads(d.pop("edits_json") or "{}")
    d["qa"] = json.loads(d["qa_json"]) if d.get("qa_json") else None
    return d


def get_draft(clip_id: int) -> dict | None:
    con = db.connect()
    try:
        r = con.execute("SELECT * FROM clip_edits WHERE clip_id=? AND version=0", (clip_id,)).fetchone()
        return _row_dict(r) if r else None
    finally:
        con.close()


def save_draft(clip_id: int, edits: dict) -> dict:
    con = db.connect()
    try:
        act = con.execute("SELECT version FROM clip_edits WHERE clip_id=? AND is_active=1 AND version>0", (clip_id,)).fetchone()
        parent = act["version"] if act else None
        con.execute("""INSERT INTO clip_edits(clip_id, version, parent_version, edits_json, note, created_at, is_active)
                       VALUES(?,0,?,?,?,?,0)
                       ON CONFLICT(clip_id, version) DO UPDATE SET edits_json=excluded.edits_json, parent_version=excluded.parent_version, created_at=excluded.created_at""",
                    (clip_id, parent, json.dumps(edits, ensure_ascii=False), "draft", db.now_iso()))
        con.commit()
    finally:
        con.close()
    return get_draft(clip_id)


def reset_draft(clip_id: int) -> bool:
    con = db.connect()
    try:
        cur = con.execute("DELETE FROM clip_edits WHERE clip_id=? AND version=0", (clip_id,))
        con.commit()
        return cur.rowcount > 0
    finally:
        con.close()


def list_versions(clip_id: int) -> list[dict]:
    con = db.connect()
    try:
        rows = con.execute("SELECT * FROM clip_edits WHERE clip_id=? AND version>0 ORDER BY version", (clip_id,)).fetchall()
    finally:
        con.close()
    return [_row_dict(r) for r in rows]


def get_version(clip_id: int, version: int) -> dict | None:
    con = db.connect()
    try:
        r = con.execute("SELECT * FROM clip_edits WHERE clip_id=? AND version=?", (clip_id, int(version))).fetchone()
        return _row_dict(r) if r else None
    finally:
        con.close()


def active_version(clip_id: int) -> dict | None:
    con = db.connect()
    try:
        r = con.execute("SELECT * FROM clip_edits WHERE clip_id=? AND is_active=1 AND version>0", (clip_id,)).fetchone()
        return _row_dict(r) if r else None
    finally:
        con.close()


def next_version(clip_id: int) -> int:
    con = db.connect()
    try:
        return int(con.execute("SELECT COALESCE(MAX(version),0)+1 FROM clip_edits WHERE clip_id=?", (clip_id,)).fetchone()[0])
    finally:
        con.close()


def create_version(clip_id: int, edits: dict, note: str, rendered_path: str, qa: dict | None, parent_version: int | None = None,
                   version: int | None = None) -> int:
    """New final version (max+1) and make it the active one. Returns the version number."""
    sha = None
    try:
        if rendered_path and Path(rendered_path).is_file():
            sha = db.sha256_file(rendered_path)
    except OSError:
        sha = None
    con = db.connect()
    try:
        nxt = int(con.execute("SELECT COALESCE(MAX(version),0)+1 FROM clip_edits WHERE clip_id=?", (clip_id,)).fetchone()[0])
        v = version if (isinstance(version, int) and version >= nxt) else nxt
        if parent_version is None:
            a = con.execute("SELECT version FROM clip_edits WHERE clip_id=? AND is_active=1 AND version>0", (clip_id,)).fetchone()
            parent_version = a["version"] if a else None
        con.execute("UPDATE clip_edits SET is_active=0 WHERE clip_id=?", (clip_id,))
        con.execute("""INSERT INTO clip_edits(clip_id, version, parent_version, edits_json, note, created_at, rendered_path, qa_json, is_active, file_sha256)
                       VALUES(?,?,?,?,?,?,?,?,1,?)""",
                    (clip_id, v, parent_version, json.dumps(edits, ensure_ascii=False), note or "", db.now_iso(), rendered_path,
                     json.dumps(qa, ensure_ascii=False, default=str) if qa is not None else None, sha))
        con.commit()
        return v
    finally:
        con.close()


def activate(clip_id: int, version: int) -> dict:
    """Make an older version active again without re-rendering. Raises LookupError / FileNotFoundError."""
    v = get_version(clip_id, version)
    if not v or version == 0:
        raise LookupError(f"versi {version} tidak ada")
    if not v.get("rendered_path") or not Path(v["rendered_path"]).is_file():
        raise FileNotFoundError(v.get("rendered_path") or "")
    con = db.connect()
    try:
        con.execute("UPDATE clip_edits SET is_active=0 WHERE clip_id=?", (clip_id,))
        con.execute("UPDATE clip_edits SET is_active=1 WHERE clip_id=? AND version=?", (clip_id, int(version)))
        con.commit()
    finally:
        con.close()
    return get_version(clip_id, version)


def deactivate_all(clip_id: int) -> None:
    """Back to the original render: no edit version is active (the versions stay, `Jadikan versi utama` on one brings it back)."""
    con = db.connect()
    try:
        con.execute("UPDATE clip_edits SET is_active=0 WHERE clip_id=? AND version>0", (clip_id,))
        con.commit()
    finally:
        con.close()


def set_active(clip_id: int, version: int) -> None:
    """Make an existing version row the active one (no file check; used when the renderer already inserted the row)."""
    con = db.connect()
    try:
        con.execute("UPDATE clip_edits SET is_active=0 WHERE clip_id=?", (clip_id,))
        con.execute("UPDATE clip_edits SET is_active=1 WHERE clip_id=? AND version=?", (clip_id, int(version)))
        con.commit()
    finally:
        con.close()


def is_dirty(clip_id: int) -> bool:
    """Draft differs from what the active version was rendered from ("Belum dirender")."""
    d = get_draft(clip_id)
    if not d:
        return False
    a = active_version(clip_id)
    base = a["edits"] if a else EC.default_edits()
    return _canon(d["edits"]) != _canon(base)


def effective_for(clip_id: int, version: int | None = None) -> dict:
    row = clipdata.raw_row(clip_id)
    if not row:
        raise LookupError("klip tidak ditemukan")
    edir = EC.edit_dir_of(row["file_path"])
    auto = EC.load_auto(edir)
    if auto is None:
        raise LookupError("folder edit belum dibuat (POST /api/clips/<id>/prepare-edit)")
    meta = auto["meta"]
    duration = float(meta.get("duration") or row["duration_s"] or 0)
    if version is None:
        d = get_draft(clip_id)
        edits = d["edits"] if d else ((active_version(clip_id) or {}).get("edits") or EC.default_edits())
    else:
        v = get_version(clip_id, version)
        if v is None:
            raise LookupError(f"versi {version} tidak ada")
        edits = v["edits"]
    edits = {**EC.default_edits(), **(edits or {})}
    return {"edits": edits, "effective": EC.effective(auto, edits, duration), "auto": auto, "meta": meta, "duration": duration, "clip": dict(row), "edit_dir": str(edir)}
