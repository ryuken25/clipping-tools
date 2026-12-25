"""track_fixes: manual repair of the tracker, kept in the draft as `track_fixes` and applied by ONE pure function.

The automatic tracker (track_detect.py) writes edit\\faces.json.  The user fixes what it got wrong in the editor; nothing is ever written back into faces.json,
the fixes live in the draft (edits_json.track_fixes) and are applied on top, in the editor payload (GET /edit -> data.effective) and in the render (edit_render.load_ctx).

Operations (applied in list order; ids refer to the state AFTER the earlier fixes):
    {"op": "add_person",     "track_id": 1001, "t": 12.4, "box": [x, y, w, h], "name": "Opik"?}   a face the detector missed. The track itself (samples, thumb) was made by
                                                                                                    POST .../edit/tracks/seed and sits in edit\\seeded_tracks.json under `track_id`.
                                                                                                    Creates an EXTRA PERSON pid `x<track_id>` (no voice) that framing can target.
    {"op": "add_person",     "track_id": 3, "name": "Pak Dedi"?}                                  the same op on an EXISTING automatic track: promotes a detected but silent person
                                                                                                    (a track without a voice has no pid, so framing could not point at it) to the extra person x3.
    {"op": "merge",          "a": 3, "b": 7}                                                       the same person: samples are united under `a`, `b` disappears (alias b -> a)
    {"op": "split",          "track": 3, "t": 8.2, "new_id": 1002?}                                 the track swapped two people at t: samples >= t become a new track (`new_id`,
                                                                                                    filled in deterministically when missing); the first part keeps the id and the pid
    {"op": "assign_speaker", "track": 3, "speaker": "p0"}                                           voice p0 = this face (people[p0].track_id; the face belongs to one voice only)
Rename a person = the existing draft `people[{pid, name}]` (extra people included).

    apply_track_fixes(tracks, fixes, seeded=None)                 -> [track]                   (pure, the function the task asks for)
    apply_fixes(tracks, people, fixes, seeded=None)               -> {"tracks","people","extra_people","alias","warnings"}   (pure; people get track_id / visual updated)
    normalize_fixes(fixes, tracks, people, seeded, duration, src_wh, rounded, errors)   -> clean fixes  (strict validation, used by edit_core.validate_edits)
    effective(faces, people, fixes, edit_dir=None)                -> apply_fixes + the seeded tracks of that edit dir + shots_seen recomputed
Pure = no I/O, no clock, no model: `tests\\test_track_fixes.py`.  Seeding (the lightweight tracker run from a clicked box) is in `seed_track()` below (GPU).
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

EPS = 1e-6
FPS = 25
OPS = ("add_person", "merge", "split", "assign_speaker")
SEED_ID_BASE = 1000                 # tracks made by hand / split get ids >= 1000, so they never collide with the 0..N ids of the automatic tracker
SEEDED_FILE = "seeded_tracks.json"
MAX_FIXES = 60
MAX_SEEDED_SAMPLES = 4000


def r25(t: float) -> float:
    return round(round(float(t) * FPS) / FPS, 2)


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


# ------------------------------------------------------------------ ids
def next_track_id(tracks: list[dict], fixes: list[dict] | None = None, seeded: dict | None = None) -> int:
    """Smallest free id >= SEED_ID_BASE that is above every id seen so far (base tracks, seeded tracks, ids named by fixes)."""
    seen = [SEED_ID_BASE - 1]
    seen += [int(t["track_id"]) for t in tracks if _int(t.get("track_id"))]
    seen += [int(k) for k in (seeded or {}).get("tracks", {}) if str(k).lstrip("-").isdigit()]
    for f in fixes or []:
        for k in ("track_id", "new_id"):
            if _int(f.get(k)):
                seen.append(int(f[k]))
    nid = (seeded or {}).get("next_id")
    if _int(nid):
        seen.append(int(nid) - 1)
    return max(seen) + 1


def load_seeded(edit_dir: Path | str | None) -> dict:
    """edit\\seeded_tracks.json = {"next_id": N, "tracks": {"1001": track}} (tracks made by POST .../tracks/seed). Missing / unreadable = empty."""
    if edit_dir is None:
        return {"next_id": SEED_ID_BASE, "tracks": {}}
    p = Path(edit_dir) / SEEDED_FILE
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(d, dict) and isinstance(d.get("tracks"), dict):
            d.setdefault("next_id", SEED_ID_BASE)
            return d
    except (OSError, ValueError):
        pass
    return {"next_id": SEED_ID_BASE, "tracks": {}}


def save_seeded(edit_dir: Path | str, data: dict) -> None:
    p = Path(edit_dir) / SEEDED_FILE
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)


# ------------------------------------------------------------------ pure core
def _union_samples(a: list[dict], b: list[dict]) -> list[dict]:
    out: list[dict] = []
    for s in sorted(list(a) + list(b), key=lambda s: float(s["t"])):
        if out and abs(float(s["t"]) - float(out[-1]["t"])) < 0.04 - EPS:
            if float(s.get("conf", 0)) > float(out[-1].get("conf", 0)):
                out[-1] = s
            continue
        out.append(s)
    return out


def _resolve(alias: dict, tid):
    seen = set()
    while tid in alias and tid not in seen:
        seen.add(tid)
        tid = alias[tid]
    return tid


class _Problem(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


def apply_fixes(tracks: list[dict], people: list[dict] | None, fixes: list[dict] | None, seeded: dict | None = None,
                strict: list | None = None) -> dict:
    """Apply `fixes` in order. Nothing is mutated. A fix that cannot be applied is skipped and reported in `warnings` (render must never fail because of a stale fix);
    with `strict` (a list) the same problem is appended there as {"index","code","message"} instead - the validator uses that to answer 400."""
    trs: dict[int, dict] = {int(t["track_id"]): copy.deepcopy(t) for t in tracks}
    ppl: dict[str, dict] = {p["pid"]: copy.deepcopy(p) for p in (people or [])}
    order = [p["pid"] for p in (people or [])]
    alias: dict[int, int] = {}
    warnings: list[dict] = []
    seeded_tracks = (seeded or {}).get("tracks", {})
    extra_n = 0

    def problem(i: int, code: str, msg: str):
        w = {"index": i, "code": code, "message": msg}
        (strict if strict is not None else warnings).append(w)

    def need(i: int, tid, label="track"):
        if not _int(tid):
            raise _Problem("bad_track", f"{label} harus nomor track")
        r = _resolve(alias, int(tid))
        if r not in trs:
            raise _Problem("unknown_track", f"{label} {tid} tidak ada (sudah digabung / belum dibuat)")
        return r

    for i, fx in enumerate(fixes or []):
        try:
            op = fx.get("op") if isinstance(fx, dict) else None
            if op == "add_person":
                tid = fx.get("track_id")
                if not _int(tid):
                    raise _Problem("bad_track", "add_person butuh track_id (hasil POST .../edit/tracks/seed)")
                tid = _resolve(alias, int(tid))
                if tid in trs and str(tid) not in seeded_tracks:
                    tr = trs[tid]                                   # PROMOTE an existing (automatic) track: a silent person becomes a framing target, no new samples
                else:
                    src = seeded_tracks.get(str(tid))
                    if not src or not src.get("samples"):
                        raise _Problem("seed_missing", f"track {tid} belum ada: panggil POST /api/clips/<id>/edit/tracks/seed dulu (atau pakai nomor track yang sudah terdeteksi)")
                    tr = copy.deepcopy(src)
                    tr.update({"track_id": tid, "kind": tr.get("kind") or "face", "pid": tr.get("pid"), "manual": True, "seed": {"t": fx.get("t"), "box": fx.get("box")}})
                    trs[tid] = tr
                pid = f"x{tid}"
                nm = str(fx.get("name") or "").strip()
                if pid in ppl:                                      # already a person (made automatically at prepare time, or by an earlier fix): keep it, maybe rename
                    if nm:
                        ppl[pid]["name"] = nm[:40]
                    ppl[pid].update(track_id=tid, visual=ppl[pid].get("visual") or tr.get("kind") or "face")
                else:
                    extra_n += 1
                    order.append(pid)
                    n_extra = sum(1 for o in ppl.values() if o.get("extra")) + 1
                    ppl[pid] = {"pid": pid, "name": (nm or f"Orang {n_extra}")[:40], "talent_id": None, "color": None, "track_id": tid, "visual": tr.get("kind") or "face",
                                "seconds": 0.0, "extra": True, "claimed_by": None}
            elif op == "merge":
                a, b = need(i, fx.get("a"), "a"), need(i, fx.get("b"), "b")
                if a == b:
                    raise _Problem("merge_same", f"track {fx.get('a')} dan {fx.get('b')} sudah satu track")
                ta, tb = trs[a], trs.pop(b)
                ta["samples"] = _union_samples(ta.get("samples", []), tb.get("samples", []))
                ta["merged_from"] = sorted(set(ta.get("merged_from", [])) | {b} | set(tb.get("merged_from", [])))
                ta["n_tracklets"] = int(ta.get("n_tracklets") or 1) + int(tb.get("n_tracklets") or 1)
                ta["minor"] = bool(ta.get("minor")) and bool(tb.get("minor"))
                ta["manual"] = bool(ta.get("manual") or tb.get("manual"))
                if ta.get("pid") is None and tb.get("pid") is not None:
                    ta["pid"] = tb["pid"]
                if not ta.get("thumb") and tb.get("thumb"):
                    ta["thumb"] = tb["thumb"]
                alias[b] = a
                for p in ppl.values():
                    if p.get("track_id") == b:
                        p["track_id"] = a
            elif op == "split":
                tid = need(i, fx.get("track"), "track")
                if not _num(fx.get("t")):
                    raise _Problem("bad_time", "split butuh t (detik klip)")
                t = float(fx["t"])
                sm = trs[tid].get("samples", [])
                before = [s for s in sm if float(s["t"]) < t - EPS]
                after = [s for s in sm if float(s["t"]) >= t - EPS]
                if not before or not after:
                    raise _Problem("split_empty", f"split di {t:g} dtk meninggalkan salah satu sisi kosong (track {tid} ada di {sm[0]['t'] if sm else '-'}..{sm[-1]['t'] if sm else '-'} dtk)")
                nid = fx.get("new_id") if _int(fx.get("new_id")) else next_track_id(list(trs.values()), None, {"tracks": {k: 1 for k in seeded_tracks}, "next_id": (seeded or {}).get("next_id")})
                nid = int(nid)
                if nid in trs:
                    raise _Problem("track_exists", f"new_id {nid} sudah dipakai")
                new = {k: copy.deepcopy(v) for k, v in trs[tid].items() if k not in ("samples", "thumb", "pid", "merged_from", "manual", "seed")}
                new.update({"track_id": nid, "pid": None, "thumb": None, "samples": after, "split_from": tid, "manual": True, "n_tracklets": 1})
                trs[tid]["samples"] = before
                trs[tid]["split_into"] = sorted(set(trs[tid].get("split_into", [])) | {nid})
                trs[nid] = new
            elif op == "assign_speaker":
                tid = need(i, fx.get("track"), "track")
                spk = fx.get("speaker")
                if spk not in ppl:
                    raise _Problem("unknown_pid", f"speaker {spk!r} tidak ada di klip ini")
                p = ppl[spk]
                if p.get("extra"):
                    raise _Problem("bad_speaker", f"{spk} adalah orang tambahan tanpa suara; pilih speaker suara (p0, p1, ...)")
                holder = next((o for o in ppl.values() if o is not p and o.get("track_id") == tid and o.get("visual")), None)
                vis = trs[tid].get("kind") or (holder or {}).get("visual") or "face"          # tracks of older faces.json have no kind: the face / avatar / tile of whoever held it
                for o in ppl.values():
                    if o is not p and o.get("track_id") == tid and not o.get("extra"):
                        o["track_id"], o["visual"] = None, None           # a face belongs to one voice only
                for t in trs.values():
                    if t.get("pid") == spk:
                        t["pid"] = None
                p["track_id"], p["visual"] = tid, vis
                trs[tid]["pid"] = spk
            else:
                raise _Problem("bad_fix_op", f"op {op!r} tidak dikenal (yang boleh: {', '.join(OPS)})")
        except _Problem as pb:
            problem(i, pb.code, pb.message)
    # extra people whose face now belongs to a voice are flagged, not deleted (framing blocks may still point at them)
    voice_track = {p.get("track_id"): p["pid"] for p in ppl.values() if not p.get("extra") and p.get("track_id") is not None}
    for p in ppl.values():
        if p.get("extra"):
            p["claimed_by"] = voice_track.get(p.get("track_id"))
    out_tracks = sorted(trs.values(), key=lambda t: int(t["track_id"]))
    out_people = [ppl[k] for k in order if k in ppl]
    return {"tracks": out_tracks, "people": out_people, "extra_people": [p for p in out_people if p.get("extra")], "alias": {str(k): v for k, v in alias.items()},
            "warnings": warnings}


def apply_track_fixes(tracks: list[dict], fixes: list[dict] | None, seeded: dict | None = None) -> list[dict]:
    """The pure function: effective tracks = tracks + fixes (people are handled by apply_fixes)."""
    return apply_fixes(tracks, [], fixes, seeded)["tracks"]


# ------------------------------------------------------------------ validation (strict, 25 fps rounding)
def normalize_fixes(fixes, tracks: list[dict], people: list[dict], seeded: dict | None, duration: float, src_wh: tuple | None,
                    rounded: list, errors: list) -> list[dict]:
    """Strict validation of the draft's track_fixes. Appends to `errors` ({code,path,message}, path = track_fixes[i].field) and `rounded` (times moved to the 25 fps grid).
    Returns the clean list (only the fixes that are fine; the caller refuses the draft when `errors` is not empty). `new_id` of a split is filled in here."""
    if fixes in (None, []):
        return []
    if not isinstance(fixes, list):
        errors.append({"code": "wrong_type", "path": "track_fixes", "message": "track_fixes harus list"})
        return []
    if len(fixes) > MAX_FIXES:
        errors.append({"code": "too_many_fixes", "path": "track_fixes", "message": f"maksimal {MAX_FIXES} perbaikan track per draft"})
        return []
    clean: list[dict] = []
    seeded_tracks = (seeded or {}).get("tracks", {})
    bad_idx: set[int] = set()
    for i, fx in enumerate(fixes):
        p = f"track_fixes[{i}]"
        if not isinstance(fx, dict) or fx.get("op") not in OPS:
            errors.append({"code": "bad_fix_op", "path": p + ".op", "message": f"op harus salah satu dari {list(OPS)}"})
            bad_idx.add(i)
            continue
        op = fx["op"]
        item: dict = {"op": op}
        if op == "add_person":
            if not _int(fx.get("track_id")):
                errors.append({"code": "bad_track", "path": p + ".track_id", "message": "add_person butuh track_id dari POST .../edit/tracks/seed"})
                bad_idx.add(i)
                continue
            item["track_id"] = int(fx["track_id"])                  # seeded track or an existing one: the semantic pass below says which (seed_missing / unknown)
            if _num(fx.get("t")):
                if fx["t"] < -EPS or fx["t"] > duration + 0.04:
                    errors.append({"code": "out_of_range", "path": p + ".t", "message": f"t={fx['t']} di luar durasi klip (0..{duration:g} dtk)"})
                    bad_idx.add(i)
                    continue
                r = min(r25(max(0.0, fx["t"])), r25(duration))
                if abs(r - fx["t"]) > 1e-6:
                    rounded.append({"path": p + ".t", "from": fx["t"], "to": r})
                item["t"] = r
            if "box" in fx and fx["box"] is not None:
                b = fx["box"]
                if not (isinstance(b, list) and len(b) == 4 and all(_num(v) for v in b)):
                    errors.append({"code": "bad_box", "path": p + ".box", "message": "box harus [x, y, w, h] angka (piksel sumber)"})
                    bad_idx.add(i)
                    continue
                x, y, w, h = [float(v) for v in b]
                if w <= 4 or h <= 4 or x < -EPS or y < -EPS or (src_wh and src_wh[0] and x + w > src_wh[0] + 1) or (src_wh and src_wh[1] and y + h > src_wh[1] + 1):
                    errors.append({"code": "bad_box", "path": p + ".box", "message": "kotak wajah di luar frame sumber atau terlalu kecil"})
                    bad_idx.add(i)
                    continue
                item["box"] = [round(x, 1), round(y, 1), round(w, 1), round(h, 1)]
            if fx.get("name") is not None:
                nm = str(fx["name"]).strip()
                if not nm or len(nm) > 40:
                    errors.append({"code": "bad_name", "path": p + ".name", "message": "nama 1-40 karakter"})
                    bad_idx.add(i)
                    continue
                item["name"] = nm
        elif op == "merge":
            for k in ("a", "b"):
                if not _int(fx.get(k)):
                    errors.append({"code": "bad_track", "path": f"{p}.{k}", "message": f"{k} harus nomor track"})
                    bad_idx.add(i)
            if i in bad_idx:
                continue
            item.update(a=int(fx["a"]), b=int(fx["b"]))
        elif op == "split":
            if not _int(fx.get("track")):
                errors.append({"code": "bad_track", "path": p + ".track", "message": "track harus nomor track"})
                bad_idx.add(i)
                continue
            if not _num(fx.get("t")) or fx["t"] < -EPS or fx["t"] > duration + 0.04:
                errors.append({"code": "out_of_range", "path": p + ".t", "message": f"t harus detik di dalam klip (0..{duration:g})"})
                bad_idx.add(i)
                continue
            r = min(r25(max(0.0, fx["t"])), r25(duration))
            if abs(r - fx["t"]) > 1e-6:
                rounded.append({"path": p + ".t", "from": fx["t"], "to": r})
            item.update(track=int(fx["track"]), t=r)
            if _int(fx.get("new_id")):
                item["new_id"] = int(fx["new_id"])
        else:  # assign_speaker
            if not _int(fx.get("track")) or not isinstance(fx.get("speaker"), str) or not fx.get("speaker"):
                errors.append({"code": "bad_fix", "path": p, "message": "assign_speaker butuh track (nomor) dan speaker (pid suara, mis. p0)"})
                bad_idx.add(i)
                continue
            item.update(track=int(fx["track"]), speaker=fx["speaker"])
        clean.append(item)
    if errors:
        return clean
    # semantic pass in the evolving id space: the same code path as the render, but problems are errors here
    probs: list = []
    # fill new_id of splits deterministically (stable after the first normalisation)
    state_tracks = tracks
    used = list(clean)
    filled: list[dict] = []
    running_ids = [t for t in tracks]
    for it in used:
        if it["op"] == "split" and "new_id" not in it:
            it = {**it, "new_id": next_track_id(running_ids, filled, seeded)}
        filled.append(it)
        if it["op"] == "split":
            running_ids = running_ids + [{"track_id": it["new_id"]}]
    res = apply_fixes(state_tracks, people, filled, seeded, strict=probs)
    for pb in probs:
        i = pb["index"]
        errors.append({"code": pb["code"], "path": f"track_fixes[{i}]", "message": pb["message"]})
    return filled


def merge_suggestions(tracks: list[dict], embs: dict, lo: float = 0.28, hi: float = 0.40, max_overlap_s: float = 0.2, limit: int = 8) -> list[dict]:
    """Pairs of SOLID tracks that are probably one person but fell just under the automatic merge threshold (a profile view, glasses off, another light):
    cosine in [lo, hi), never on screen together. [{"a","b","cos"}], best first. The editor offers them as "mungkin orang yang sama?" (op merge); nothing is applied."""
    import numpy as np
    out = []
    solid = [t for t in tracks if not t.get("minor") and t.get("samples")]
    times = {int(t["track_id"]): {round(float(s["t"]) / 0.04) for s in t["samples"]} for t in solid}
    for i, a in enumerate(solid):
        for b in solid[i + 1:]:
            ea, eb = embs.get(str(a["track_id"]), embs.get(a["track_id"])), embs.get(str(b["track_id"]), embs.get(b["track_id"]))
            if ea is None or eb is None:
                continue
            cs = float(np.dot(np.asarray(ea, np.float32), np.asarray(eb, np.float32)))
            if not (lo <= cs < hi):
                continue
            if len(times[int(a["track_id"])] & times[int(b["track_id"])]) * 0.04 > max_overlap_s:
                continue
            out.append({"a": int(a["track_id"]), "b": int(b["track_id"]), "cos": round(cs, 3)})
    out.sort(key=lambda d: -d["cos"])
    return out[:limit]


# ------------------------------------------------------------------ the effective view (what the editor shows and the renderer uses)
def shots_of(samples: list[dict], shots: list[dict]) -> list[int]:
    """Ids of the shots (faces.json `shots` table, clip seconds) a track has samples in."""
    out = set()
    for s in samples:
        t = float(s["t"])
        for sh in shots:
            if sh["s"] - EPS <= t <= sh["e"] + EPS:
                out.add(sh["id"])
                break
    return sorted(out)


def effective(faces: dict | list | None, people: list[dict] | None, fixes: list[dict] | None, edit_dir: Path | str | None = None,
              seeded: dict | None = None) -> dict:
    """faces.json content (+ seeded tracks of the edit dir) + draft fixes -> {"tracks","people","extra_people","alias","warnings","base_ids"}.
    `people` = the people list the renderer would use without fixes (auto people with the draft's `people` overrides)."""
    tracks = (faces.get("tracks", []) if isinstance(faces, dict) else (faces or []))
    sd = seeded if seeded is not None else load_seeded(edit_dir)
    res = apply_fixes(tracks, people or [], fixes or [], sd)
    shots = (faces.get("shots") if isinstance(faces, dict) else None) or []
    if shots:
        for t in res["tracks"]:
            t["shots"] = shots_of(t.get("samples", []), shots)
            t["n_shots"] = len(t["shots"])
    res["base_ids"] = [int(t["track_id"]) for t in tracks]
    return res


# ------------------------------------------------------------------ seeding: the lightweight tracker run from one clicked box (GPU)
def _box_iou(a, b) -> float:
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = a[2] * a[3] + b[2] * b[3] - inter
    return inter / u if u > 0 else 0.0


def _pseudo_landmarks(box) -> list[float]:
    """5 landmarks (SCRFD order) guessed from a face box, for a click on a face the detector never found (ArcFace on a template-aligned crop: weaker, still usable)."""
    x, y, w, h = box
    return [x + 0.32 * w, y + 0.40 * h, x + 0.68 * w, y + 0.40 * h, x + 0.50 * w, y + 0.60 * h, x + 0.35 * w, y + 0.78 * h, x + 0.65 * w, y + 0.78 * h]


def _grab_clip_frame(ctx: dict, t: float, w: int, h: int):
    """The frame of the clip at clip time t (jump cuts honoured through the pieces), decoded from the source at w x h."""
    import subprocess

    import numpy as np
    f = t * FPS
    off = 0
    src_t = None
    for a, b in ctx["pieces"]:
        if off <= f < off + (b - a) or (a, b) == ctx["pieces"][-1]:
            src_t = float(ctx["start"]) + (a + min(max(0.0, f - off), (b - a) - 1)) / FPS
            break
        off += b - a
    if src_t is None:
        raise ValueError("t outside the clip")
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-ss", f"{src_t:.3f}", "-i", str(ctx["source"]), "-frames:v", "1",
           "-vf", f"scale={w}:{h}:flags=area", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    raw = subprocess.run(cmd, capture_output=True, timeout=120).stdout
    if len(raw) < w * h * 3:
        raise ValueError("could not decode the frame at that time")
    return np.frombuffer(raw, np.uint8).reshape(h, w, 3).copy()


def _seed_row(det, fr, click) -> tuple:
    """Face row [x,y,w,h, 10 landmarks, score] of the clicked face: best detection overlapping the click, else an upscaled retry on a window around the click,
    else a pseudo row built from the click itself. Returns (row, how)."""
    import cv2
    import numpy as np
    import track_detect as TD
    rows = TD.detect_rows(det, fr, {**TD.CFG, "det_thresh": 0.15, "start_score": 0.0, "skin_min_weak": 0.0})
    cand = sorted(rows, key=lambda r: -_box_iou(r[:4], click))
    if cand and _box_iou(cand[0][:4], click) >= 0.2:
        return cand[0], "detected"
    x0, y0 = max(0, int(click[0] - click[2])), max(0, int(click[1] - click[3]))
    x1, y1 = min(fr.shape[1], int(click[0] + 2 * click[2])), min(fr.shape[0], int(click[1] + 2 * click[3]))
    roi = fr[y0:y1, x0:x1]
    if roi.size:
        up_s = max(1.0, 320.0 / max(roi.shape[:2]))
        up = cv2.resize(roi, None, fx=up_s, fy=up_s, interpolation=cv2.INTER_CUBIC)
        rr = det.detect(up, 0.15, (int(math.ceil(up.shape[1] / 32) * 32), int(math.ceil(up.shape[0] / 32) * 32)))
        best, bi = None, 0.0
        for r in rr:
            bx = [r[0] / up_s + x0, r[1] / up_s + y0, r[2] / up_s, r[3] / up_s]
            io = _box_iou(bx, click)
            if io > bi:
                lm = []
                for q in range(5):
                    lm += [r[5 + 2 * q] / up_s + x0, r[6 + 2 * q] / up_s + y0]
                best, bi = np.array(bx + lm + [float(r[4])], np.float32), io
        if best is not None and bi >= 0.2:
            return best, "upscaled"
    return np.array(list(click) + _pseudo_landmarks(click) + [0.30], np.float32), "pseudo"


def seed_track(ctx: dict, t: float, box_src: list[float], *, track_id: int, name: str | None = None, base_embeddings: dict | None = None,
               progress=lambda p, m="": None, cfg: dict | None = None, detector=None, embedder=None) -> dict:
    """Follow the face the user clicked through the WHOLE clip, forward and backward from the click.

    ctx = edit_prepare.clip_context(row) (+ "src_w","src_h"): {"source","start","pieces"}.  t = clip seconds of the click, box_src = [x,y,w,h] in SOURCE pixels.
    Method = re-detect-and-match with a KCF/CSRT bridge for detector misses:
      1. the clicked face gives the reference embedding (ArcFace on its SCRFD-aligned crop)
      2. every frame of the clip (12.5 fps, 1280x720, in time order, so BOTH directions from the click are covered) goes through SCRFD (floor 0.20) + ArcFace; the detection whose
         embedding is closest to the reference (cosine >= `seed_thr`, relaxed to `seed_thr_near` when it also overlaps where the face was a moment ago) becomes the sample.
         Accepted good embeddings extend the reference, so a turned head is still followed; it re-finds the person after a cut.
      3. a frame without a match, inside the shot, is bridged by OpenCV CSRT (KCF when CSRT is missing) from the last real match, forward, plus a backward bridge from the click
         inside the click's own shot; at most `bridge_max` frames per gap, conf 0.30.
    Returns {"track": faces.json-style track, "fix": the draft entry, "stats", "suggest_merge": [{"track_id","cos"}], "thumb_crop", "embedding"}.
    """
    import cv2
    import numpy as np

    import face_models as FM
    import track_detect as TD
    c = {"seed_thr": 0.35, "seed_thr_near": 0.22, "bridge_max": 10, "det_thresh": 0.20, "ref_max": 24, "min_px": 12.0, **(cfg or {})}
    det = detector or FM.detector()
    rec = embedder or FM.embedder()
    embed = TD.make_embed_fn(rec)
    src, start, pieces = Path(ctx["source"]), float(ctx["start"]), ctx["pieces"]
    sw = int(ctx.get("src_w") or 1920)
    k = TD.DET_W / float(sw)                                   # source px -> detection-frame px
    click = [box_src[0] * k, box_src[1] * k, box_src[2] * k, box_src[3] * k]
    stats = {"frames": 0, "detections": 0, "matched": 0, "bridged": 0, "seed": None}

    # 1. reference from the clicked face
    seed_fr = _grab_clip_frame(ctx, float(t), TD.DET_W, TD.DET_H)
    seed_row, how = _seed_row(det, seed_fr, click)
    stats["seed"] = how
    ref: list = [embed(seed_fr, [seed_row])[0]]
    thumb = (float(seed_row[3]) * max(0.5, float(seed_row[14])), TD._crop_region(seed_fr, seed_row[:4]), TD._box_in_region(seed_fr, seed_row[:4]))

    def new_tracker(img_gray, box):
        x, y, w, h = [int(round(v / 2.0)) for v in box]        # 1280x720 -> 640x360
        if w < 8 or h < 8:
            return None
        mk = getattr(cv2, "TrackerCSRT_create", None) or getattr(cv2, "TrackerKCF_create", None)
        if mk is None and hasattr(cv2, "legacy"):
            mk = getattr(cv2.legacy, "TrackerCSRT_create", None) or getattr(cv2.legacy, "TrackerKCF_create", None)
        if mk is None:
            return None
        try:
            tr = mk()
            tr.init(cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR), (x, y, w, h))
            return tr
        except Exception:  # noqa: BLE001
            return None

    # 2. all frames, in time order
    times: list[float] = []
    samples: dict[int, dict] = {}
    gray_small: dict[int, np.ndarray] = {}
    cutter = TD.ShotCutter()
    shot_start = 0
    shot_of: list[int] = []
    last = None                                                # (frame idx, box) of the last REAL match
    tracker = None
    n = 0
    piece_off = 0
    for pi, (a, b) in enumerate(pieces):
        dur = (b - a) / FPS
        if dur <= 0.05:
            piece_off += b - a
            continue
        for kk, fr in TD.decode_frames(src, start + a / FPS, dur):
            idx = n
            n += 1
            times.append((piece_off + 2 * kk) / FPS)
            cut = cutter.feed(idx, fr)
            if cut and idx > 0:
                shot_start, last, tracker = idx, None, None
            shot_of.append(shot_start)
            small = cv2.cvtColor(cv2.resize(fr, (640, 360), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            gray_small[idx] = small
            if len(gray_small) > 1000:
                gray_small.pop(min(gray_small))
            rows = [r for r in TD.detect_rows(det, fr, {**TD.CFG, "det_thresh": c["det_thresh"], "start_score": 0.0, "skin_min_weak": 0.0}) if r[3] >= c["min_px"]]
            stats["frames"] += 1
            stats["detections"] += len(rows)
            if rows:
                embs = embed(fr, rows)
                sims = [max(float(e @ r_) for r_ in ref) for e in embs]
                pred = last[1] if (last and idx - last[0] <= 4) else None
                bj, bs = None, -1.0
                for j, (r, sim) in enumerate(zip(rows, sims)):
                    near = pred is not None and _box_iou(r[:4], pred) >= 0.25
                    if sim >= (c["seed_thr_near"] if near else c["seed_thr"]) and sim > bs:
                        bj, bs = j, sim
                if bj is not None:
                    r = rows[bj]
                    samples[idx] = {"box": [float(v) for v in r[:4]], "conf": float(min(1.0, 0.45 + 0.55 * bs)), "src": "match"}
                    last, tracker = (idx, [float(v) for v in r[:4]]), None
                    stats["matched"] += 1
                    if bs >= 0.5 and len(ref) < c["ref_max"] and TD.emb_quality(r) >= 0.45:
                        ref.append(embs[bj])
                    sc = float(r[3]) * float(r[14]) * (0.4 + 0.6 * TD.frontality(r))
                    if sc > thumb[0]:
                        thumb = (sc, TD._crop_region(fr, r[:4]), TD._box_in_region(fr, r[:4]))
                    continue
            if abs(times[idx] - float(t)) <= 0.04 + 1e-6:      # the click frame itself is ground truth: when no detection matched there (tiny / blurred / odd face) the clicked box becomes the sample
                samples[idx] = {"box": [float(v) for v in seed_row[:4]], "conf": 0.5, "src": "click"}
                last, tracker = (idx, [float(v) for v in seed_row[:4]]), None
                continue
            if last and idx - last[0] <= c["bridge_max"]:      # bridge the miss inside the shot (a cut resets `last`)
                if tracker is None and last[0] in gray_small and idx == last[0] + 1:
                    tracker = new_tracker(gray_small[last[0]], last[1])
                if tracker is not None:
                    ok, bb = tracker.update(cv2.cvtColor(small, cv2.COLOR_GRAY2BGR))
                    if ok and bb[2] > 6 and bb[3] > 6:
                        samples[idx] = {"box": [float(bb[0] * 2), float(bb[1] * 2), float(bb[2] * 2), float(bb[3] * 2)], "conf": 0.30, "src": "bridge"}
                        stats["bridged"] += 1
                        continue
                    tracker = None
        piece_off += b - a
        progress(10 + 70 * (pi + 1) / max(1, len(pieces)), f"seed piece {pi + 1}/{len(pieces)}")
    if not times:
        raise ValueError("clip has no decodable frames")
    seed_idx = int(np.argmin([abs(x - t) for x in times]))
    # backward bridge from the click inside its own shot (frames before the click that the detector missed)
    if seed_idx in samples:
        s0 = shot_of[seed_idx]
        anchor = seed_idx
        tr = None
        miss = 0
        for idx in range(seed_idx - 1, s0 - 1, -1):
            if idx in samples and samples[idx]["src"] in ("match", "click"):
                anchor, tr, miss = idx, None, 0
                continue
            if idx in samples:
                continue
            miss += 1
            if miss > c["bridge_max"] or idx not in gray_small or anchor not in gray_small:
                continue
            if tr is None:
                tr = new_tracker(gray_small[anchor], samples[anchor]["box"])
                if tr is None:
                    break
            ok, bb = tr.update(cv2.cvtColor(gray_small[idx], cv2.COLOR_GRAY2BGR))
            if ok and bb[2] > 6 and bb[3] > 6:
                samples[idx] = {"box": [float(bb[0] * 2), float(bb[1] * 2), float(bb[2] * 2), float(bb[3] * 2)], "conf": 0.30, "src": "bridge-back"}
                stats["bridged"] += 1
            else:
                tr = None
    out_samples = []
    for idx in sorted(samples):
        bx = samples[idx]["box"]
        out_samples.append({"t": round(float(times[idx]), 3), "box": [round(bx[0] / k, 1), round(bx[1] / k, 1), round(bx[2] / k, 1), round(bx[3] / k, 1)],
                            "conf": round(samples[idx]["conf"], 3)})
    emb = np.mean(ref, 0)
    emb = emb / (np.linalg.norm(emb) + 1e-9)
    suggest = []
    for tid, e in (base_embeddings or {}).items():
        cs = float(np.dot(emb, np.asarray(e, np.float32)))
        if cs >= 0.45:
            suggest.append({"track_id": int(tid), "cos": round(cs, 3)})
    suggest.sort(key=lambda d: -d["cos"])
    conf = [s["conf"] for s in out_samples]
    track = {"track_id": int(track_id), "pid": None, "kind": "face", "thumb": None, "samples": out_samples, "manual": True, "n_tracklets": 1, "minor": len(out_samples) < 5,
             "mean_conf": round(float(np.mean(conf)), 3) if conf else 0.0, "n_shots": 0, "shots": [], "seed": {"t": round(float(times[seed_idx]), 3), "box": [round(float(v), 1) for v in box_src]}}
    fix = {"op": "add_person", "track_id": int(track_id), "t": round(float(times[seed_idx]), 2), "box": [round(float(v), 1) for v in box_src]}
    if name:
        fix["name"] = str(name)[:40]
    stats["samples"] = len(out_samples)
    stats["visible_s"] = round(len(out_samples) / TD.FPS_A, 1)
    return {"track": track, "fix": fix, "stats": stats, "suggest_merge": suggest, "thumb_crop": (thumb[1], thumb[2]), "embedding": [round(float(v), 4) for v in emb]}
