"""Clip version grouping (P3.2): iterations of the same clip (-fix1/-fix2, 'extended' re-renders, vNN lab renders) become ONE group.

    python clip_versions.py            # regroup + print the groups (idempotent; never touches files)

Rules
  * Same clip when: same source video AND source ranges overlap >= 70% of the shorter range, OR same auto-clip run + clip index
    (the -fix chain), OR the same lab name behind a version prefix (v21-zx-a-nilai48 / v33-zx-a-nilai48).
  * Visible version of a group = the one with an upload row (never hide a published clip), else the one whose file is byte-identical to the
    final file in outputs\\ (newest such), else the newest render.  Everything else gets clips.superseded_by = visible id.
  * Nothing is deleted or moved: only the DB columns clips.superseded_by / clips.version_group change; the dashboard hides superseded clips
    unless 'Tampilkan versi lama' is on.
"""
from __future__ import annotations

import json
import re
import sqlite3
import sys
from pathlib import Path

import db

OVERLAP_MIN = 0.70
_SLUG = re.compile(r"^ac-(?P<vid>.+)-(?P<stamp>\d{8}-\d{6})(?P<ext>-extended|-range)?-clip(?P<idx>\d+)(?P<fix>-fix\d+)?$")
_LAB = re.compile(r"^v(?P<ver>\d+)-(?P<name>[a-z0-9].+)$", re.I)
_json_cache: dict = {}
_sha_cache: dict = {}


def _read_json(p: Path):
    try:
        st = p.stat()
    except OSError:
        return None
    key = (str(p), st.st_mtime, st.st_size)
    if key not in _json_cache:
        _json_cache[key] = db._read_json(p)
    return _json_cache[key]


def parse_slug(slug: str) -> dict | None:
    m = _SLUG.match(slug or "")
    if not m:
        return None
    d = m.groupdict()
    d["run"] = d["stamp"] + (d["ext"] or "")
    return d


def derived_info(slug: str, file_path: str | None) -> dict | None:
    """Marker of a clip made OUTSIDE the pipeline (compose_balmond_card / end_freeze, registered by register_derived.py): renders/<slug>/derived.json
    ({"kind": "compose"|"freeze"|..., "base_slug": ...}); older registrations (before the marker existed) are recognised by outputs/<vid>/<run>/clip*_derived.mp4."""
    d = Path(file_path).parent if file_path else None
    if d is not None:
        j = _read_json(d / "derived.json")
        if isinstance(j, dict):
            return j
    m = parse_slug(slug)
    if m:
        od = db.OUTPUTS / m["vid"] / m["run"]
        try:
            if od.is_dir() and next(od.glob("clip*_derived.mp4"), None) is not None:
                return {"kind": "derived"}
        except OSError:
            pass
    return None


def video_id_of(slug: str, source_url: str | None) -> str:
    m = parse_slug(slug)
    if m:
        return m["vid"]
    mm = re.search(r"[?&]v=([\w-]+)", source_url or "")
    return mm.group(1) if mm else ""


def clip_range(file_path: str, slug: str, db_start, db_end) -> tuple[float, float] | None:
    """Source range actually rendered: the timeline.json ffmpeg input window, else timeline start+out_total, else the DB columns."""
    d = Path(file_path).parent
    tl = _read_json(d / f"{slug}-timeline.json")
    if isinstance(tl, dict) and tl.get("start") is not None:
        try:
            a = [str(x) for x in (tl.get("args") or [])]
            if "-ss" in a and "-t" in a and a.index("-ss") < a.index("-t") < (a.index("-i") if "-i" in a else 10 ** 6):
                ss, t = float(a[a.index("-ss") + 1]), float(a[a.index("-t") + 1])
                return ss, ss + t
            return float(tl["start"]), float(tl["start"]) + float(tl.get("out_total") or 0)
        except (ValueError, IndexError):
            pass
    if db_start is not None and db_end is not None and float(db_end) > float(db_start):
        return float(db_start), float(db_end)
    return None


def overlap(a: tuple[float, float], b: tuple[float, float]) -> float:
    inter = min(a[1], b[1]) - max(a[0], b[0])
    short = min(a[1] - a[0], b[1] - b[0])
    return max(0.0, inter) / short if short > 0 else 0.0


def _sha_of(p: Path) -> str | None:
    try:
        st = p.stat()
    except OSError:
        return None
    key = (str(p), st.st_mtime, st.st_size)
    if key not in _sha_cache:
        _sha_cache[key] = db.sha256_file(p)
    return _sha_cache[key]


def outputs_final_shas(vid: str, run: str, sizes: set[int]) -> set[str]:
    """sha256 of every outputs\\<vid>\\<run>\\clip*.mp4 whose size matches one of the candidate clip files (skips hashing everything else)."""
    out = set()
    d = db.OUTPUTS / vid / run
    if not d.is_dir():
        return out
    for f in d.glob("clip*.mp4"):
        try:
            if f.stat().st_size in sizes:
                s = _sha_of(f)
                if s:
                    out.add(s)
        except OSError:
            pass
    return out


class _UF:
    def __init__(self):
        self.p: dict = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def repair_metadata(con: sqlite3.Connection) -> int:
    """Auto-clip renders imported before the importer knew '-extended' slugs have no project/range: fill them (never overwrites a value)."""
    n = 0
    rows = con.execute("SELECT c.id, c.slug, c.file_path, c.source_start_s, c.source_end_s, c.template, c.created_at, p.source_url FROM clips c LEFT JOIN projects p ON p.id=c.project_id").fetchall()
    for r in rows:
        m = parse_slug(r["slug"])
        if not m:
            continue
        if not (r["source_url"] or ""):
            info = db._source_info(m["vid"])
            pid = db._get_project(con, info, r["template"] or "podcast", r["created_at"] or db.now_iso())
            con.execute("UPDATE clips SET project_id=? WHERE id=?", (pid, r["id"]))
            n += 1
        if r["source_start_s"] is None or r["source_end_s"] is None:
            rg = clip_range(r["file_path"], r["slug"], None, None)
            if rg:
                con.execute("UPDATE clips SET source_start_s=?, source_end_s=? WHERE id=?", (round(rg[0], 2), round(rg[1], 2), r["id"]))
                n += 1
    return n


def compute_groups(con: sqlite3.Connection) -> dict[int, dict]:
    """{clip_id: {group, visible_id, members}} for every clip in a group of >= 2 (pure read)."""
    rows = con.execute("""SELECT c.id, c.slug, c.file_path, c.file_sha256, c.file_size, c.source_start_s, c.source_end_s, c.created_at, c.qa_score, p.source_url,
                          (SELECT 1 FROM uploads u WHERE u.clip_id=c.id) AS has_upload, COALESCE(c.preferred, 0) AS preferred
                          FROM clips c LEFT JOIN projects p ON p.id=c.project_id ORDER BY c.id""").fetchall()
    info = {}
    uf = _UF()
    by_family: dict = {}
    for r in rows:
        vid = video_id_of(r["slug"], r["source_url"])
        sl = parse_slug(r["slug"])
        info[r["id"]] = {"row": r, "vid": vid, "slug": sl, "range": clip_range(r["file_path"], r["slug"], r["source_start_s"], r["source_end_s"])}
        uf.find(r["id"])
        fam = None
        if sl:
            fam = ("ac", sl["vid"], sl["run"], sl["idx"])
        else:
            lab = _LAB.match(r["slug"])
            if lab and vid:
                fam = ("lab", vid, lab["name"].lower())
        if fam:
            if fam in by_family:
                uf.union(by_family[fam], r["id"])
            else:
                by_family[fam] = r["id"]
    ids_by_vid: dict = {}
    for cid, i in info.items():
        if i["vid"] and i["range"]:
            ids_by_vid.setdefault(i["vid"], []).append(cid)
    for vid, ids in ids_by_vid.items():
        for x in range(len(ids)):
            for y in range(x + 1, len(ids)):
                if overlap(info[ids[x]]["range"], info[ids[y]]["range"]) >= OVERLAP_MIN:
                    uf.union(ids[x], ids[y])
    groups: dict = {}
    for cid in info:
        groups.setdefault(uf.find(cid), []).append(cid)
    out = {}
    for g, members in groups.items():
        if len(members) < 2:
            continue
        sizes = {info[m]["row"]["file_size"] for m in members if info[m]["row"]["file_size"]}
        final_shas = set()
        for run in {(info[m]["slug"]["vid"], info[m]["slug"]["run"]) for m in members if info[m]["slug"]}:
            final_shas |= outputs_final_shas(run[0], run[1], sizes)

        newest = max(members, key=lambda m: (info[m]["row"]["created_at"] or "", m))
        derived_newest = newest if derived_info(info[newest]["row"]["slug"], info[newest]["row"]["file_path"]) else None

        def key(m):
            r = info[m]["row"]
            return (1 if r["preferred"] else 0, 1 if r["has_upload"] else 0, 1 if m == derived_newest else 0, 1 if r["file_sha256"] in final_shas else 0,
                    r["created_at"] or "", r["qa_score"] or 0, m)
        visible = max(members, key=key)
        for m in members:
            out[m] = {"group": g, "visible_id": visible, "members": sorted(members), "outputs_final": info[m]["row"]["file_sha256"] in final_shas}
    return out


def regroup(con: sqlite3.Connection | None = None) -> dict:
    """Recompute version_group / superseded_by for every clip. Idempotent. Clips with an upload are never superseded."""
    own = con is None
    con = con or db.connect()
    try:
        fixed = repair_metadata(con)
        groups = compute_groups(con)
        con.execute("UPDATE clips SET version_group=NULL, superseded_by=NULL")
        sup = 0
        for cid, g in groups.items():
            has_up = con.execute("SELECT 1 FROM uploads WHERE clip_id=?", (cid,)).fetchone()
            by = None if (cid == g["visible_id"] or has_up) else g["visible_id"]
            con.execute("UPDATE clips SET version_group=?, superseded_by=? WHERE id=?", (g["group"], by, cid))
            sup += 1 if by else 0
        con.commit()
        return {"grouped": len(groups), "groups": len({g["group"] for g in groups.values()}), "superseded": sup, "metadata_fixed": fixed}
    finally:
        if own:
            con.close()


# ------------------------------------------------------------------ API helpers (GET /api/clips/<id>/versions, POST .../prefer)
DERIVED_LABELS = {"compose": "komposisi", "composed": "komposisi", "freeze": "freeze + tawa", "derived": "turunan"}


def version_label(slug: str, derived: dict | None, oldest: bool) -> str:
    """Short human label for the version switcher: komposisi / freeze + tawa / fixN / diperpanjang / render awal / render ulang."""
    if derived:
        return DERIVED_LABELS.get(str(derived.get("kind") or "derived").lower(), str(derived.get("kind")))
    m = parse_slug(slug)
    if m and m["fix"]:
        return "fix" + m["fix"][4:]
    if m and m["ext"] == "-extended":
        return "diperpanjang"
    return "render awal" if oldest else "render ulang"


def versions_payload(clip_id: int, con: sqlite3.Connection | None = None) -> list[dict] | None:
    """Every member of the clip's version group (superseded ones included), NEWEST FIRST (created_at desc, id desc); None when the clip does not exist.
    A clip that is alone in its group is a list of one.  visible = not hidden behind another version (superseded_by is NULL), is_current = the requested clip."""
    own = con is None
    con = con or db.connect()
    try:
        me = con.execute("SELECT id, version_group FROM clips WHERE id=?", (clip_id,)).fetchone()
        if me is None:
            return None
        q = """SELECT c.id, c.slug, c.file_path, c.created_at, c.duration_s, c.qa_score, c.superseded_by, c.version_group, COALESCE(c.preferred, 0) AS preferred,
               (SELECT 1 FROM uploads u WHERE u.clip_id=c.id) AS has_upload,
               (SELECT version FROM clip_edits e WHERE e.clip_id=c.id AND e.is_active=1 AND e.version>0 LIMIT 1) AS edit_version
               FROM clips c WHERE """
        rows = (con.execute(q + "c.version_group=?", (me["version_group"],)).fetchall() if me["version_group"] is not None
                else con.execute(q + "c.id=?", (clip_id,)).fetchall())
    finally:
        if own:
            con.close()
    rows = sorted(rows, key=lambda r: (r["created_at"] or "", r["id"]), reverse=True)
    oldest_id = rows[-1]["id"] if rows else None
    out = []
    for r in rows:
        dv = derived_info(r["slug"], r["file_path"])
        out.append({"id": r["id"], "slug": r["slug"], "created_at": r["created_at"], "duration_s": r["duration_s"], "qa_score": r["qa_score"],
                    "status": "uploaded" if r["has_upload"] else ("superseded" if r["superseded_by"] else "rendered"),
                    "visible": r["superseded_by"] is None, "is_current": r["id"] == clip_id,
                    "label": version_label(r["slug"], dv, r["id"] == oldest_id and not dv),
                    "thumb_url": f"/api/clips/{r['id']}/thumb", "has_upload": bool(r["has_upload"]), "edit_version": r["edit_version"],
                    "preferred": bool(r["preferred"]), "derived": bool(dv)})
    erows = _edit_rows([r["id"] for r in rows], {r["id"]: r for r in rows})
    vis = {v["id"]: v["visible"] for v in out}
    active_edit = {e["clip_id"] for e in erows if e["is_active"] and e["has_file"]}
    for v in out:                                                   # a render is "the main one" when it is the visible one and no edit version of it is playing
        v["has_active_edit"] = v["id"] in active_edit
        v["is_main"] = bool(v["visible"] and v["id"] not in active_edit)
    for e in erows:                                                 # an edit version is main when it is the active one of the visible render
        e["visible"] = bool(vis.get(e["clip_id"]))
        e["is_main"] = bool(e["is_active"] and e["has_file"] and e["visible"])
    out += erows
    out.sort(key=lambda v: (v["created_at"] or "", str(v["id"])), reverse=True)
    return out


def _edit_rows(clip_ids: list[int], by_id: dict) -> list[dict]:
    """Final renders made with Edit Video (clip_edits version >= 1) as rows of the list: they are NOT clips rows, but the owner sees 'a new version at 12:43' just like a re-render."""
    if not clip_ids:
        return []
    con = db.connect()
    try:
        q = ",".join("?" * len(clip_ids))
        es = con.execute(f"SELECT clip_id, version, created_at, is_active, rendered_path, qa_json, note, file_sha256 FROM clip_edits WHERE version>0 AND clip_id IN ({q})", clip_ids).fetchall()
        ups = {r[0]: (r[1], r[2]) for r in con.execute(f"SELECT clip_id, edit_version, file_sha256 FROM uploads WHERE clip_id IN ({q})", clip_ids).fetchall()}
    except sqlite3.Error:
        return []                                                         # no clip_edits table yet (old database)
    finally:
        con.close()
    out = []
    for e in es:
        try:
            qa = json.loads(e["qa_json"] or "{}")
        except ValueError:
            qa = {}
        c = by_id[e["clip_id"]]
        up = ups.get(e["clip_id"])
        out.append({"id": f"e{e['clip_id']}.{e['version']}", "kind": "edit", "clip_id": e["clip_id"], "version": e["version"], "slug": c["slug"], "created_at": e["created_at"],
                    "duration_s": qa.get("duration_s"), "qa_score": None, "qa_pass": qa.get("hard_pass"), "qa_warn": qa.get("n_warn"), "qa_fail": qa.get("n_fail"), "status": "edit", "visible": True, "is_current": False, "label": f"edit v{e['version']}",
                    "thumb_url": f"/api/clips/{e['clip_id']}/thumb", "has_upload": bool(up and (up[0] == e["version"] or (e["file_sha256"] and up[1] == e["file_sha256"]))),
                    "edit_version": e["version"], "is_active": bool(e["is_active"]), "has_file": bool(e["rendered_path"] and Path(e["rendered_path"]).is_file()),
                    "note": e["note"] or "", "preferred": False, "derived": False})
    return out


def prefer(clip_id: int, other_id: int) -> dict:
    """Make `other_id` the visible version of clip_id's group (clips.preferred=1 on it, 0 on the rest of the group), then regroup.
    Raises LookupError (unknown clip) / ValueError (not in the same group)."""
    con = db.connect()
    try:
        a = con.execute("SELECT id, version_group FROM clips WHERE id=?", (clip_id,)).fetchone()
        b = con.execute("SELECT id, version_group FROM clips WHERE id=?", (other_id,)).fetchone()
        if a is None or b is None:
            raise LookupError("klip tidak ditemukan")
        if other_id != clip_id and (a["version_group"] is None or a["version_group"] != b["version_group"]):
            raise ValueError("klip itu bukan versi dari klip ini")
        gid = a["version_group"]
        ids = [r[0] for r in con.execute("SELECT id FROM clips WHERE version_group=?", (gid,))] if gid is not None else [clip_id]
        con.execute(f"UPDATE clips SET preferred=0 WHERE id IN ({','.join('?' * len(ids))})", ids)
        con.execute("UPDATE clips SET preferred=1 WHERE id=?", (other_id,))
        con.commit()
        stats = regroup(con)
        vis = con.execute("SELECT id, superseded_by FROM clips WHERE id=?", (other_id,)).fetchone()
        return {"visible_id": other_id if vis["superseded_by"] is None else vis["superseded_by"], "regroup": stats, "versions": versions_payload(clip_id, con)}
    finally:
        con.close()


def main() -> int:
    con = db.connect()
    print(json.dumps(regroup(con), indent=1))
    for r in con.execute("SELECT version_group g, id, slug, superseded_by s FROM clips WHERE version_group IS NOT NULL ORDER BY g, id"):
        print(f"group {r['g']:>4}  #{r['id']:<4} {'hidden -> #%s' % r['s'] if r['s'] else 'VISIBLE':16s} {r['slug']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
