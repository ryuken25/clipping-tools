"""sfx_prefs: the user's taste per SFX (thumbs up / down, favourite, manual retire) from the listening page.  P2 (A).  No Flask.

Table `sfx_prefs` (migration 0015_sfx_prefs.sql).  sfx_id = the catalogue key relative to assets\\ ("sfx_real/boing_01.wav", "sfx_synth/boing_1003.wav",
"sfx_user/pack/oof_01.wav") or "usr:<id>" for the user's own sounds (sfx_user_lib).  The id is stable across normalisation (it is `file`, never `norm_file`).

Interface for the selection stage (pipeline / sfx_library / sfx_vibes call these; nothing here imports them):

    snapshot()                      -> {"version": int, "items": {sfx_id: {"rating": -1|0|1, "favorite": bool, "retired": bool | None}}}
                                       cached by (DB file, COUNT(*), MAX(updated_at)); read only; {"version": 0, "items": {}} on any DB error (CLI-safe, never raises).
                                       `version` changes whenever any row changed: use it in a bank cache key.
    weight(sfx_id)                  -> float   0.0 when retired (manual) or rating == -1;  FAVORITE_WEIGHT (3.0) favourite;  THUMB_UP_WEIGHT (1.5) rating 1;  else 1.0
    effective_status(sfx_id, catalogue_status) -> "active" | "review" | "retired" | "qa_failed"
                                       manual retired=1 -> retired;  retired=0 forces active over a catalogue retired / review (not over qa_failed);  None = follow the catalogue
    is_blocked(sfx_id, catalogue_status="active") -> bool   True when the automatic picker must skip it (weight 0 or status retired / qa_failed)
    set_pref(sfx_id, rating=None, favorite=None, retired=None, reason=None, known=None) -> dict   upsert; only the given fields change;
                                       `retired=None` leaves it alone, use UNSET_RETIRED (the string "follow") to clear back to the catalogue status
    pick_weights(names_to_ids)      -> list[float]   convenience: weights for a list of sfx_ids (all 1.0 = the caller may keep rng.choice for identical draws)

A thumbs-down file stays selectable by hand in the editor (a pinned `variant` is resolved against the full bank); only the AUTOMATIC pick skips it.
Favourite of a user sound ("usr:") is kept in sfx_user_lib's manifest by the API layer, rating / retired live here.
"""
from __future__ import annotations

import threading

import db

FAVORITE_WEIGHT = 3.0
THUMB_UP_WEIGHT = 1.5
UNSET_RETIRED = "follow"
STATUSES = ("active", "review", "retired", "qa_failed")
_LOCK = threading.RLock()
_CACHE: dict = {}
_VERSION = [0]


class PrefError(ValueError):
    def __init__(self, code: str, message: str, http: int = 400):
        super().__init__(message)
        self.code, self.http = code, http


def _sig(con) -> tuple:
    r = con.execute("SELECT COUNT(*), COALESCE(MAX(updated_at), ''), COALESCE(SUM(rating), 0) * 7 + COALESCE(SUM(favorite), 0) * 3 + COALESCE(SUM(COALESCE(retired, 2)), 0) FROM sfx_prefs").fetchone()
    return (str(db.db_path()), r[0], r[1], r[2])


def snapshot() -> dict:
    try:
        con = db.connect()
        try:
            sig = _sig(con)
            with _LOCK:
                if _CACHE.get("sig") == sig:
                    return _CACHE["val"]
                items = {}
                for r in con.execute("SELECT sfx_id, rating, favorite, retired FROM sfx_prefs"):
                    items[r["sfx_id"]] = {"rating": int(r["rating"]), "favorite": bool(r["favorite"]), "retired": None if r["retired"] is None else bool(r["retired"])}
                _VERSION[0] += 1
                val = {"version": _VERSION[0], "items": items}
                _CACHE["sig"], _CACHE["val"] = sig, val
                return val
        finally:
            con.close()
    except Exception:  # noqa: BLE001 - a DB problem must never stop a render: no preferences = neutral
        return {"version": 0, "items": {}}


def get(sfx_id: str) -> dict:
    return dict(snapshot()["items"].get(sfx_id) or {"rating": 0, "favorite": False, "retired": None})


def weight(sfx_id: str) -> float:
    p = snapshot()["items"].get(sfx_id)
    if not p:
        return 1.0
    if p["retired"] is True or p["rating"] == -1:
        return 0.0
    if p["favorite"]:
        return FAVORITE_WEIGHT
    return THUMB_UP_WEIGHT if p["rating"] == 1 else 1.0


def effective_status(sfx_id: str, catalogue_status: str = "active") -> str:
    st = catalogue_status if catalogue_status in STATUSES else "active"
    p = snapshot()["items"].get(sfx_id)
    if not p or p["retired"] is None:
        return st
    if p["retired"]:
        return "retired"
    return st if st == "qa_failed" else "active"


def is_blocked(sfx_id: str, catalogue_status: str = "active") -> bool:
    return effective_status(sfx_id, catalogue_status) in ("retired", "qa_failed") or weight(sfx_id) <= 0.0


def pick_weights(sfx_ids) -> list[float]:
    return [weight(i) for i in sfx_ids]


def known_id(sfx_id: str) -> bool:
    """catalogue key (v2 or v1) or an existing user sound."""
    if not isinstance(sfx_id, str) or not sfx_id or len(sfx_id) > 200:
        return False
    if sfx_id.startswith("usr:"):
        try:
            import sfx_user_lib as UL
            return UL.get_sound(sfx_id[4:]) is not None
        except Exception:  # noqa: BLE001
            return False
    try:
        import sfx_catalog as C
        if sfx_id in C.load()["files"]:
            return True
    except Exception:  # noqa: BLE001
        pass
    try:
        import sfx_vibes as V
        return sfx_id in V.load_catalog()["files"]
    except Exception:  # noqa: BLE001
        return False


def set_pref(sfx_id: str, rating=None, favorite=None, retired=None, reason=None, known=None) -> dict:
    """upsert; only fields that are not None change.  `known` overrides the id check (tests / the API already validated).  Returns the stored preference."""
    if not (known if known is not None else known_id(sfx_id)):
        raise PrefError("unknown_sfx", "SFX tidak dikenal.", 404)
    if rating is not None and (isinstance(rating, bool) or rating not in (-1, 0, 1)):
        raise PrefError("bad_request", "rating harus -1, 0, atau 1.")
    if favorite is not None and not isinstance(favorite, bool):
        raise PrefError("bad_request", "favorite harus true atau false.")
    if retired is not None and retired != UNSET_RETIRED and not isinstance(retired, bool):
        raise PrefError("bad_request", "retired harus true, false, atau 'follow'.")
    if reason is not None and (not isinstance(reason, str) or len(reason) > 200):
        raise PrefError("bad_request", "alasan maksimal 200 karakter.")
    con = db.connect()
    try:
        with _LOCK:
            cur = con.execute("SELECT rating, favorite, retired, retired_reason FROM sfx_prefs WHERE sfx_id = ?", (sfx_id,)).fetchone()
            r, f, rt, rr = (cur["rating"], cur["favorite"], cur["retired"], cur["retired_reason"]) if cur else (0, 0, None, None)
            if rating is not None:
                r = int(rating)
            if favorite is not None:
                f = 1 if favorite else 0
            if retired == UNSET_RETIRED:
                rt, rr = None, None
            elif retired is not None:
                rt, rr = (1 if retired else 0), (reason if reason is not None else rr)
            elif reason is not None:
                rr = reason
            con.execute("INSERT INTO sfx_prefs(sfx_id, rating, favorite, retired, retired_reason, updated_at) VALUES(?,?,?,?,?, strftime('%Y-%m-%dT%H:%M:%f', 'now', 'localtime')) "
                        "ON CONFLICT(sfx_id) DO UPDATE SET rating=excluded.rating, favorite=excluded.favorite, retired=excluded.retired, "
                        "retired_reason=excluded.retired_reason, updated_at=excluded.updated_at", (sfx_id, r, f, rt, rr))
            con.commit()
            _CACHE.clear()
    finally:
        con.close()
    return {"rating": int(r), "favorite": bool(f), "retired": None if rt is None else bool(rt), "retired_reason": rr}
