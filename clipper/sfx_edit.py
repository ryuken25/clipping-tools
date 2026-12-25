"""sfx_edit: the SFX layer of the editor (drag / move / delete / add sounds).  Pure functions + the catalogue view the API serves.  No Flask, no audio rendering
(that is edit_audio.py).

Time base of everything here = OUTPUT clip seconds on the 25 fps grid.

    auto_events_for_dir(render_dir, lite)     -> [{id:'a0', t, role, variant, variant_n, level_lu, lift_db, auto:True, ...}]   from <slug>-sfx-report.json
    library()                                 -> [{role, label, licence_class, upload_ok, beat_types, variants:[{n, duration_s, preview_url}]}]
    validate_sfx(raw, ctx, rounded, errors)   -> clean {"deleted": [...], "items": [...]}  (empty dict when there is nothing)
    merge_events(auto, sfx)                   -> final event list (auto minus deleted, with moves, plus user items); everything the user touched is PINNED
    licence_problems(events)                  -> roles / variants that are NOT licence-clear (final / upload renders must reject them)
    refill_sfx(beats, pairs, auto, sfx, dur)  -> {"deleted","items"} suggestions for "Isi ulang SFX+VFX" (items src "refill", pinned events kept; `pairs` is ignored: no SFX comes from a VFX)

edits_json.sfx = {"deleted": ["a2"], "items": [{"id": "a1", "t": 12.4, "role": "bonk", "level_lu": -3.0}, {"id": "u1", "t": 30.2, "role": "boing"}]}
  * an item whose id is an auto event id MOVES / changes that event (only the keys present replace the auto values);
  * ids starting with 'u' are new events (role + t required); `deleted` hides auto events; at most MAX_ITEMS items;
  * optional "variant" on an item: the recording, as the file name ('boing_01.wav', 'pack/boing_02.wav') or its 1-based number `n` in the library.
  * P3 D: optional "fade_in_ms" (0..300) / "fade_out_ms" (0..800) per block (what the editor's fade handles write; edit_audio applies them) and "src": "user" | "refill".
    src "refill" = a suggestion of "Isi ulang SFX+VFX": NOT pinned (the next refill may replace it); every other touched item stays pinned.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import edit_core as EC

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
MAX_ITEMS = 24
LEVEL_MIN, LEVEL_MAX = -12.0, 0.0
FADE_IN_MAX_MS, FADE_OUT_MAX_MS = 300, 800
SRC_VALUES = ("user", "refill")
DEFAULT_LEVEL_LU = {"sting": -3.0, "meme": -3.0, "whoosh": -6.0, "ambient": -10.0}
AUTO_ID = re.compile(r"^a\d+$")
USER_PREFIX = "u"
CLASS_RANK = {"cc0": 0, "permissive": 1, "unverified-meme": 2}
CAT_LAUGH = {"role": "cat_laugh", "files": [("cat_laugh_short.wav", "short"), ("cat_laugh_medium.wav", "medium"), ("cat_laugh_full.wav", "full")], "licence_class": "unverified-meme"}


# ------------------------------------------------------------------ catalogue view
def _vibes():
    import sfx_vibes as V
    return V


def _bank_name(fkey: str) -> str:
    """name the sfx_library bank uses for a catalogue file key ('sfx_real/boing_01.wav' -> 'boing_01.wav', 'sfx_user/pack/x.wav' -> 'pack/x.wav')."""
    if fkey.startswith("sfx_synth/"):                  # P2 (B): own synthesis, bank name 'synth/<kind>_<seed>.wav'
        return "synth/" + Path(fkey).name
    return Path(fkey).name if fkey.startswith("sfx_real/") else "pack/" + Path(fkey).name


def catalogue() -> dict[str, list[dict]]:
    """role -> variants in bank order: [{n (1-based), name, key, licence_class, duration_s, path}] (catalogue files, then the user's cat laugh)."""
    V = _vibes()
    out: dict[str, list[dict]] = {}
    for fkey, e in sorted(V.load_catalog()["files"].items()):
        p = ASSETS / fkey
        if not p.is_file():
            continue
        lst = out.setdefault(e["role"], [])
        lst.append({"n": len(lst) + 1, "name": _bank_name(fkey), "key": fkey, "licence_class": e.get("licence_class", "cc0"),
                    "duration_s": round(float(e.get("duration") or 0.0), 2), "path": p})
    cl = []
    for fn, label in CAT_LAUGH["files"]:
        p = ASSETS / "sfx_user" / fn
        if p.is_file():
            try:
                import soundfile as sf
                dur = round(float(sf.info(str(p)).duration), 2)
            except Exception:  # noqa: BLE001
                dur = 0.0
            cl.append({"n": len(cl) + 1, "name": fn, "key": "sfx_user/" + fn, "licence_class": CAT_LAUGH["licence_class"], "duration_s": dur, "path": p, "label": label})
    if cl:
        out[CAT_LAUGH["role"]] = cl
    try:                                                  # P3: the user's own sounds (sfx_user_lib): one role each, `usr_<hash>`
        import sfx_user_lib as UL
        out.update(UL.catalogue_entries())
    except Exception:  # noqa: BLE001 - a broken user library must never hide the built-in catalogue
        pass
    return out


def role_licence(variants: list[dict]) -> str:
    """best licence class among a role's recordings (cc0 > permissive > unverified-meme)."""
    return min((v["licence_class"] for v in variants), key=lambda c: CLASS_RANK.get(c, 9)) if variants else "unverified-meme"


def role_upload_ok(variants: list[dict]) -> bool:
    """an upload render may use the role without a specific variant: it has at least one CC0 recording (the renderer then only picks CC0 ones)."""
    return any(v.get("upload_ok", v["licence_class"] == "cc0") for v in variants)


def library() -> list[dict]:
    V = _vibes()
    beat_map = V.DEFAULT_BEAT_MAP
    roles = []
    for role, vs in sorted(catalogue().items()):
        info = V.ROLE_INFO.get(role) or {}
        row = {"role": role, "label": role.replace("_", " ").capitalize(), "meaning": info.get("meaning", ""), "licence_class": role_licence(vs),
               "upload_ok": role_upload_ok(vs), "category": V.category_of(role), "comedy": bool(info.get("comedy")),
               "beat_types": [b for b, rs in beat_map.items() if role in rs], "vibes": list(info.get("vibes") or []),
               "variants": [{"n": v["n"], "duration_s": v["duration_s"], "licence_class": v["licence_class"], "upload_ok": v.get("upload_ok", v["licence_class"] == "cc0"),
                             "preview_url": f"/api/sfx/sample?role={role}&n={v['n']}"} for v in vs]}
        if vs and vs[0].get("user"):                      # P3: user sound = name, user category / beats / licence / attribution / favorite on top of the generic row
            try:
                import sfx_user_lib as UL
                row.update(UL.library_fields(role))
            except Exception:  # noqa: BLE001
                pass
        roles.append(row)
    mine = sorted((r for r in roles if r.get("user")), key=lambda r: r.get("created_at") or "", reverse=True)      # P3: the user's own sounds after the built-ins, newest first
    return [r for r in roles if not r.get("user")] + mine


def resolve_variant(role: str, variant=None, cat: dict | None = None) -> dict | None:
    """catalogue entry of `variant` (file name or 1-based n) for `role`, or None when the role / variant is unknown."""
    vs = (cat if cat is not None else catalogue()).get(role) or []
    if variant is None:
        return None
    if isinstance(variant, bool):
        return None
    if isinstance(variant, int):
        return next((v for v in vs if v["n"] == variant), None)
    s = str(variant)
    return next((v for v in vs if v["name"] == s or Path(v["name"]).name == s), None)


def default_variant(role: str, event_id: str, cat: dict | None = None) -> dict | None:
    """The recording an event without an explicit choice gets: a stable pick among the role's CC0 recordings (all of them if the role has none),
    seeded by the event id so it does not change when other events change."""
    import zlib
    vs = (cat if cat is not None else catalogue()).get(role) or []
    pool = [v for v in vs if v["licence_class"] == "cc0"] or vs
    if not pool:
        return None
    return pool[zlib.crc32(f"{role}|{event_id}".encode("utf-8")) % len(pool)]


def build_bank() -> dict:
    """role -> [(name, mono float64 @48k)] with EVERY recording (all licence classes; licences are judged per event) + the user's cat laugh."""
    import sfx_library as lib
    import soundfile as sf
    bank = {r: list(v) for r, v in lib.load_real_bank(allow_meme=True, allow_attrib=True, include_blocked=True).items()}   # include retired / own synthesis: a pinned variant must resolve
    for v in catalogue().get(CAT_LAUGH["role"], []):
        x, sr = sf.read(str(v["path"]), dtype="float64", always_2d=True)
        x = x.mean(axis=1)
        if sr != lib.SAMPLE_RATE:
            from scipy.signal import resample_poly
            from math import gcd
            g = gcd(int(sr), lib.SAMPLE_RATE)
            x = resample_poly(x, lib.SAMPLE_RATE // g, int(sr) // g)
        bank.setdefault(CAT_LAUGH["role"], []).append((v["name"], x))
    return bank


# ------------------------------------------------------------------ auto events (from the render's sfx report)
def find_report(render_dir: Path) -> Path | None:
    d = Path(render_dir)
    exact = d / f"{d.name}-sfx-report.json"
    if exact.is_file():
        return exact
    c = sorted(d.glob("*-sfx-report.json"))
    return c[0] if c else None


def _level_lu(e: dict, policy: dict) -> float:
    try:
        if e.get("target_lu") is not None and e.get("base_lu") is not None:
            return round(float(e["target_lu"]) - float(e["base_lu"]), 1)
    except (TypeError, ValueError):
        pass
    lv = (policy or {}).get("level_lu") or {}
    cat = e.get("category") or "sting"
    return round(float(lv.get(cat, DEFAULT_LEVEL_LU.get(cat, -3.0))), 1)


def auto_events_for_dir(render_dir: Path, lite: bool = False) -> list[dict]:
    """The events the pipeline placed, as the editor sees them: ids a0, a1, ... in report order.  `t` = where the sound starts (output seconds).
    Lite clips (composed / freeze: made outside the pipeline) carry the report of the clip they were built from: those sounds are BAKED into the audio
    (baked: true) and cannot be moved or removed; only new events can be added on top."""
    p = find_report(render_dir)
    if p is None:
        return []
    rep = EC.read_json(p, None)
    if not isinstance(rep, dict):
        return []
    cat = None
    out = []
    for i, e in enumerate(rep.get("events") or []):
        if not isinstance(e, dict) or e.get("t") is None:
            continue
        role = str(e.get("role") or e.get("kind") or "")
        if cat is None:
            cat = catalogue()
        var = resolve_variant(role, str(e.get("variant") or ""), cat)
        lift = e.get("final_lift_db", e.get("pred_diff_db"))
        out.append({"id": f"a{i}", "t": EC.r25(float(e["t"])), "role": role, "variant": e.get("variant"), "variant_n": var["n"] if var else None,
                    "level_lu": _level_lu(e, rep.get("policy") or {}), "lift_db": None if lift is None else round(float(lift), 1), "auto": True,
                    "pinned": bool(e.get("pinned")), "dur_s": e.get("dur_s"), "licence_class": e.get("licence_class") or (var or {}).get("licence_class"),
                    "baked": bool(lite)})
    return out


# ------------------------------------------------------------------ validation
def _err(errors, code, path, message):
    errors.append({"code": code, "path": path, "message": message})


def validate_sfx(raw, ctx: dict, rounded: list, errors: list) -> dict:
    """Normalise edits_json.sfx.  ctx: {"duration", "auto_sfx_ids": [...]} (+ "lite": bool).  Errors are appended (codes: bad_shape, bad_sfx_id,
    duplicate_id, unknown_sfx_id, out_of_range/bad_time, unknown_role, unknown_variant, bad_level, too_many_sfx).  Returns {} when there is nothing."""
    if raw in (None, {}, []):
        return {}
    if not isinstance(raw, dict):
        _err(errors, "bad_shape", "sfx", "sfx harus object {deleted, items}")
        return {}
    dur = float(ctx["duration"])
    auto_ids = set(ctx.get("auto_sfx_ids") or [])
    cat = catalogue()
    deleted: list[str] = []
    for i, d in enumerate(raw.get("deleted") or []):
        if not isinstance(d, str) or not d:
            _err(errors, "bad_shape", f"sfx.deleted[{i}]", "id harus string")
        elif d not in auto_ids:
            _err(errors, "unknown_sfx_id", f"sfx.deleted[{i}]", f"{d!r} bukan SFX otomatis klip ini")
        elif d not in deleted:
            deleted.append(d)
    items_in = raw.get("items") or []
    if not isinstance(items_in, list):
        _err(errors, "bad_shape", "sfx.items", "items harus list")
        items_in = []
    if len(items_in) > MAX_ITEMS:
        _err(errors, "too_many_sfx", "sfx.items", f"maksimal {MAX_ITEMS} SFX yang diubah / ditambah (ada {len(items_in)})")
        items_in = items_in[:MAX_ITEMS]
    items, seen = [], set()
    for i, it in enumerate(items_in):
        p = f"sfx.items[{i}]"
        if not isinstance(it, dict) or not isinstance(it.get("id"), str) or not it["id"]:
            _err(errors, "bad_sfx_id", p, "item butuh id (string)")
            continue
        sid = it["id"]
        is_auto = sid in auto_ids
        if not is_auto and not (sid.startswith(USER_PREFIX) and len(sid) <= 24 and re.match(r"^u[A-Za-z0-9_-]*$", sid)):
            _err(errors, "bad_sfx_id" if not AUTO_ID.match(sid) else "unknown_sfx_id", p + ".id",
                 f"id {sid!r}: SFX baru harus berawalan 'u' (u1, u2, ...); id otomatis (a0, a1, ...) harus ada di klip ini")
            continue
        if sid in seen:
            _err(errors, "duplicate_id", p + ".id", f"id SFX ganda: {sid}")
            continue
        seen.add(sid)
        clean: dict = {"id": sid}
        box = {"t": it.get("t")}
        if "t" in it or not is_auto:
            t = EC._round_time(box, "t", p, rounded, errors, dur)
            if t is None:
                continue
            clean["t"] = t
        role = it.get("role")
        if role is not None or not is_auto:
            if not isinstance(role, str) or role not in cat:
                _err(errors, "unknown_role", p + ".role", f"role {role!r} tidak ada di katalog SFX (GET /api/sfx/library)")
                continue
            clean["role"] = role
        lv = it.get("level_lu")
        if lv is not None:
            if not EC._num(lv) or lv < LEVEL_MIN - 1e-9 or lv > LEVEL_MAX + 1e-9:
                _err(errors, "bad_level", p + ".level_lu", f"level_lu harus antara {LEVEL_MIN:g} dan {LEVEL_MAX:g} LU (relatif ke ucapan)")
                continue
            clean["level_lu"] = round(float(lv), 1)
        bad_fade = False
        for fk, fmax in (("fade_in_ms", FADE_IN_MAX_MS), ("fade_out_ms", FADE_OUT_MAX_MS)):
            fv = it.get(fk)
            if fv is None:
                continue
            if not EC._num(fv) or isinstance(fv, bool) or fv != int(fv) or fv < 0 or fv > fmax:
                _err(errors, "bad_fade", f"{p}.{fk}", f"{fk} harus bilangan bulat 0..{fmax} (milidetik)")
                bad_fade = True
                break
            clean[fk] = int(fv)
        if bad_fade:
            continue
        if it.get("src") is not None:
            if it["src"] not in SRC_VALUES:
                _err(errors, "bad_src", p + ".src", f"src harus {' atau '.join(SRC_VALUES)}")
                continue
            clean["src"] = it["src"]
        if it.get("variant") is not None:
            eff_role = clean.get("role")
            if eff_role is None:                               # a moved auto event keeps its role: check against that one at merge time
                clean["variant"] = it["variant"]
            else:
                v = resolve_variant(eff_role, it["variant"], cat)
                if v is None:
                    _err(errors, "unknown_variant", p + ".variant", f"variant {it['variant']!r} tidak ada untuk role {eff_role!r}")
                    continue
                clean["variant"] = v["name"]
        items.append(clean)
    out: dict = {}
    keep_deleted = [d for d in deleted]
    items = [x for x in items if x["id"] not in keep_deleted]       # deleting wins over a stale move of the same event
    if keep_deleted:
        out["deleted"] = keep_deleted
    if items:
        out["items"] = items
    if out:
        out.setdefault("deleted", [])
        out.setdefault("items", [])
    return out


def is_empty(sfx) -> bool:
    return not (isinstance(sfx, dict) and (sfx.get("deleted") or sfx.get("items")))


# ------------------------------------------------------------------ merge
def merge_events(auto: list[dict], sfx: dict | None) -> list[dict]:
    """Final event list: auto events minus `deleted`, moved / changed by the items, plus the user's new items, sorted by t.
    Every event the user touched (moved, changed or added) is pinned: no spacing / density rule may drop it.  Each result: {id, t, role, variant, level_lu,
    auto, pinned, edited, baked?} (variant = recording name or None = the renderer picks a stable one)."""
    sfx = sfx or {}
    deleted = set(sfx.get("deleted") or [])
    items = {x["id"]: x for x in (sfx.get("items") or [])}
    auto_ids = {a["id"] for a in auto}
    out = []
    for a in auto:
        if a["id"] in deleted:
            continue
        ev = {k: a.get(k) for k in ("id", "t", "role", "variant", "level_lu", "auto", "baked", "licence_class", "dur_s")}
        ev["pinned"] = bool(a.get("pinned"))
        ev["edited"] = False
        it = items.get(a["id"])
        if it:
            for k in ("t", "role", "level_lu"):
                if k in it:
                    ev[k] = it[k]
            if "role" in it and it["role"] != a.get("role"):
                ev["variant"] = None                                 # another sound: the old recording does not exist for the new role
            if "variant" in it:
                v = resolve_variant(ev["role"], it["variant"])
                ev["variant"] = v["name"] if v else None
            for k in ("fade_in_ms", "fade_out_ms", "src"):
                if k in it:
                    ev[k] = it[k]
            ev["pinned"], ev["edited"] = it.get("src") != "refill", True
        out.append(ev)
    for sid, it in items.items():
        if sid in auto_ids or sid in deleted:
            continue
        ev = {"id": sid, "t": it["t"], "role": it["role"], "variant": it.get("variant"), "level_lu": it.get("level_lu"), "auto": False, "pinned": it.get("src") != "refill",
              "edited": True, "baked": False}
        for k in ("fade_in_ms", "fade_out_ms", "src"):
            if k in it:
                ev[k] = it[k]
        out.append(ev)
    out.sort(key=lambda e: (e["t"], e["id"]))
    return out


def touches_baked(auto: list[dict], sfx: dict | None) -> list[str]:
    """ids of baked (lite) auto events the user tried to delete or change (not possible: the sound is part of the clip's audio)."""
    baked = {a["id"] for a in auto if a.get("baked")}
    sfx = sfx or {}
    return sorted((baked & set(sfx.get("deleted") or [])) | {x["id"] for x in (sfx.get("items") or []) if x["id"] in baked})


# ------------------------------------------------------------------ licences
def licence_problems(events: list[dict]) -> list[dict]:
    """Events that are not licence-clear for an upload render: [{id, role, variant, licence_class, reason}].  A recording is clear when it is CC0.
    Auto events keep the licence_class the original render recorded; an event without a chosen recording is clear when its role has a CC0 recording
    (the renderer then only picks CC0 ones); a chosen recording is judged by its own class."""
    cat = catalogue()
    out = []
    for e in events:
        role = e.get("role")
        vs = cat.get(role) or []
        if vs and vs[0].get("user"):                      # P3: a user sound is judged by its own licence (unknown = preview only; cc_by needs its attribution text)
            if not vs[0].get("upload_ok"):
                out.append({"id": e.get("id"), "role": role, "variant": e.get("variant"), "licence_class": vs[0]["licence_class"], "name": _user_name(vs[0]),
                            "reason": vs[0].get("reason") or "lisensi suara milikmu belum jelas"})
            continue
        v = resolve_variant(role, e.get("variant"), cat) if e.get("variant") else None
        if v is not None:
            cls = v["licence_class"]
        elif e.get("variant") is None and role_upload_ok(vs):
            cls = "cc0"
        elif e.get("licence_class") and e.get("variant"):
            cls = e["licence_class"]
        else:
            cls = role_licence(vs)
        if cls not in ("cc0", "procedural"):
            out.append({"id": e.get("id"), "role": role, "variant": e.get("variant"), "licence_class": cls,
                        "reason": "tanpa lisensi jelas (paket meme)" if cls == "unverified-meme" else "wajib atribusi (CC BY): tidak dipakai di render upload"})
    return out


def _user_name(variant: dict) -> str:
    try:
        import sfx_user_lib as UL
        e = UL.get_sound(variant.get("sound_id"))
        return e["name"] if e else ""
    except Exception:  # noqa: BLE001
        return ""


def licence_message(problems: list[dict]) -> str:
    roles = sorted({p.get("name") or p["role"] for p in problems})
    return ("SFX tanpa lisensi jelas tidak boleh masuk render final / upload: " + ", ".join(roles)
            + ". Ganti dengan role berlisensi CC0 (upload_ok: true di /api/sfx/library) atau pakai preview.")


# ------------------------------------------------------------------ refill ("Isi ulang SFX+VFX dari beat")
# editor beat role -> the beat type of the template's sfx.beat_map (sfx_vibes.DEFAULT_BEAT_MAP keys).  Roles not listed get no sound of their own (hook / setup / build /
# emosional / transisi: no sound.  KUALITAS WP5: a VFX never brings a sound of its own).
BEAT_TO_SFX = {"final_punchline": "final_punchline", "punchline": "final_punchline", "kaget": "surprise", "reveal": "surprise", "canggung": "awkward", "fail": "awkward"}
BEAT_PRIO = ["final_punchline", "punchline", "reveal", "kaget", "fail", "canggung"]
REFILL_TAIL_S = 0.3                       # a suggested sound must start at least this long before the end of the clip
PAIR_GAP_S = 0.35                         # (legacy, unused since KUALITAS WP5: VFX pairs no longer create sounds)


def auto_report_policy(render_dir: Path) -> dict | None:
    """The `policy` the original render recorded in its sfx report (None when there is none): the level / spacing rules the clip was rendered with."""
    p = find_report(render_dir)
    rep = EC.read_json(p, {}) if p else {}
    pol = (rep or {}).get("policy") if isinstance(rep, dict) else None
    return {k: v for k, v in pol.items() if k in ("min_gap_s", "density", "level_lu", "level_gap_lu", "layering", "audible_db", "duck_db", "max_lift_db", "beat_map", "snap_s")} if isinstance(pol, dict) else None


def refill_sfx(beats: list[dict], pairs: list[dict], auto: list[dict], sfx: dict | None, duration: float, policy: dict | None = None, cat: dict | None = None) -> dict:
    """Suggest sounds for "Isi ulang": one per punchline-like beat at most (role from the template's beat map via sfx_vibes.pick_beat_role; when the beat carries an
    `intent`, the role must be compatible with it, e.g. no suspense on a joke), placed just after the END of the beat.  KUALITAS WP5: `pairs` (the sound the VFX selector
    paired with each effect) is IGNORED: no sound is created from a VFX, and the density cap is an upper bound, nothing tops the clip up to it.  Everything pinned stays:
    the user's own items, the auto events the plan pinned (end sting, swipe whoosh), baked ones.  The other auto events are deleted, but only when at least one new
    suggestion exists (no suggestion = nothing is taken away).  Spacing: no two sounds closer than MIN_GAP_S and the policy's min gap between sounds of the same category.
    Returns {"deleted": [...], "items": [{id 'ur<N>', t, role, src 'refill'}], "kept_pinned": n}."""
    import sfx_vibes as V
    cat = cat if cat is not None else catalogue()
    pol = V.resolve_policy(policy)
    merged = merge_events(auto, sfx)
    keep = [e for e in merged if e["pinned"] or e.get("baked")]
    already_deleted = set((sfx or {}).get("deleted") or [])
    kept_ids = {e["id"] for e in keep}
    drop = [e["id"] for e in merged if e.get("auto") and e["id"] not in kept_ids]
    placed = [(float(e["t"]), V.category_of(e["role"])) for e in keep]
    cap = max(0, V.density_cap(pol["density"], duration) - sum(1 for e in keep if not e.get("pinned")) )
    used = {x["id"] for x in (sfx or {}).get("items", [])} | {a["id"] for a in auto}
    items: list[dict] = []

    def clash(t: float, c: str, gap_cat: bool) -> bool:
        for pt, pc in placed:
            if abs(pt - t) < V.MIN_GAP_S or (gap_cat and pc == c and abs(pt - t) < pol["min_gap_s"].get(c, 2.5)):
                return True
        return False

    def add(t: float, role: str, c: str) -> None:
        n = len(items) + 1
        while f"ur{n}" in used:
            n += 1
        used.add(f"ur{n}")
        items.append({"id": f"ur{n}", "t": EC.r25(t), "role": role, "src": "refill"})
        placed.append((float(t), c))

    beat_map = pol.get("beat_map")
    order = sorted((b for b in beats if b.get("role") in BEAT_TO_SFX), key=lambda b: (BEAT_PRIO.index(b["role"]), -int(b.get("intensity") or 2), b["t"]))
    for b in order:
        if len(items) >= cap:                                                       # density cap of the template: an upper bound
            break
        role = V.pick_beat_role(BEAT_TO_SFX[b["role"]], beat_map, allow_meme=True, allow_attrib=False, seed=f"{b.get('id')}|{b['t']}")
        if not role or role not in cat:
            continue
        if b.get("intent") and not V.intent_ok(role, str(b["intent"]).lower(), bool(b.get("laugh_after")))[0]:
            continue                                                              # e.g. suspense on a joke: no sound is better than a wrong one
        t = float(b["end"]) + 0.05
        c = V.category_of(role)
        if not 0.0 <= t <= duration - REFILL_TAIL_S or clash(t, c, True):
            continue
        add(t, role, c)
    if not items:
        return {"deleted": [], "items": [], "kept_pinned": len(keep)}
    return {"deleted": [d for d in drop if d not in already_deleted], "items": sorted(items, key=lambda x: x["t"]), "kept_pinned": len(keep)}
