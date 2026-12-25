"""sfx_user_lib: the user's OWN sound effects.  No Flask here (api_sfx_user.py is the HTTP layer).

What a user sound is
    * a mono 48 kHz 24-bit wav in assets\\sfx_user\\u_<sha16>.wav (content-hash name; sha256 of the UPLOADED bytes, so the same file twice = one sound),
      decoded with ffmpeg, leading / trailing silence trimmed, loudness set to TARGET_LUFS (the engine's own measure, loudness_tools.event_lufs) with a
      sample-peak ceiling of PEAK_CEIL_DBFS (never clipped: when the ceiling bites the sound ends up quieter than the target and `loudness_limited` is true);
    * one entry in assets\\sfx_user\\manifest.json under the key "sounds" (the older keys of that file, "audio" / "sticker" / ... = the cat laugh pack, are left
      untouched).  The manifest is written atomically (temp file + os.replace, backup `manifest.json.bak-p3sfx` before the first write) and validated on every
      read and write; a corrupt manifest is never overwritten.
    * a ROLE of its own, `usr_<sha10>` (one recording per role), which the rest of the engine sees like a built-in role: it is in sfx_edit.catalogue()
      (so GET /api/sfx/library, GET /api/sfx/sample and the editor's validate_sfx know it), in sfx_vibes.ROLE_INFO (category / comedy / vibes / level offset)
      and in sfx_library's bank (so the renderer can play it).  sync_roles() keeps those registries in step with the manifest.

Metadata (editable later): name, category sting|whoosh|ambient|meme|reaction, beats (punchline|surprise|awkward|fail = the Director's beat types
final_punchline|surprise|awkward|mental_hit), licence own_work|cc0|cc_by|licensed|unknown, attribution text, favorite, dramatic.

Licence rule (same behaviour and error code `sfx_licence` as the meme pack):
    own_work / cc0 / licensed -> clear;  cc_by -> clear WHEN it has an attribution text (the line is added to the video description automatically);
    unknown -> PREVIEW renders only (engine class "unverified-meme": the bank only holds it when allow_meme is on), final renders and uploads are refused.

Director: sounds whose beats match a beat type join the template's beat_map candidates (sfx_vibes.pick_beat_role) with weight USER_WEIGHT, favourites
FAVORITE_WEIGHT, the template's own first usable role BUILTIN_WEIGHT; seeded, so a re-render picks the same.  Every other safety rule stays where it is
(serious topic drops non-pinned SFX, comedy caps / spacing / density, level policy per category).  A sound the user flagged `dramatic` obeys the template's
`allowed_roles` list like a built-in dramatic role; the others skip that list (the user chose their beats on purpose).  No beats = manual use only.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
SR = 48000
MAX_SECONDS = 10.0
DURATION_SLACK_S = 0.25           # a MediaRecorder blob of a 10 s recording is a few hundred ms over: trimmed to MAX_SECONDS, not refused
MAX_BYTES = 10 * 1024 * 1024
MAX_SOUNDS = 300
TARGET_LUFS = -18.0               # short effects: the engine's momentary-max measure (loudness_tools.event_lufs)
PEAK_CEIL_DBFS = -1.5             # = sfx_library.SFX_PEAK_DB
MIN_SECONDS = 0.05
PAD_LEAD_S, PAD_TAIL_S = 0.010, 0.040
FADE_IN_S, FADE_OUT_S = 0.002, 0.030

CATEGORIES = ("sting", "whoosh", "ambient", "meme", "reaction")
BEATS = ("punchline", "surprise", "awkward", "fail")
BEAT_ALIASES = {"kaget": "surprise", "canggung": "awkward", "gagal": "fail", "shock": "surprise", "cringe": "awkward", "final_punchline": "punchline",
                "mental_hit": "fail"}
BEAT_TO_MAP = {"punchline": "final_punchline", "surprise": "surprise", "awkward": "awkward", "fail": "mental_hit"}     # user beat -> sfx.beat_map key
MAP_TO_BEAT = {v: k for k, v in BEAT_TO_MAP.items()}
BEAT_VIBES = {"punchline": "punchline", "surprise": "shock", "awkward": "awkward", "fail": "fail"}
LICENCES = ("own_work", "cc0", "cc_by", "licensed", "unknown")
CLEAR_LICENCES = ("own_work", "cc0", "licensed")
ALLOWED_EXT = (".wav", ".mp3", ".ogg")
SOURCES = ("upload", "mic")
FIELDS = ("name", "category", "beats", "licence", "attribution", "favorite", "dramatic")
VOCAB = {
    "categories": {"sting": "Sting (aksen pendek)", "whoosh": "Whoosh (transisi)", "ambient": "Ambient (latar)", "meme": "Meme", "reaction": "Reaksi (suara orang)"},
    "beats": {"punchline": "Punchline", "surprise": "Kaget", "awkward": "Canggung", "fail": "Gagal"},
    "licences": {"own_work": "Karya sendiri", "cc0": "CC0 (domain publik)", "cc_by": "CC BY (wajib atribusi)", "licensed": "Berlisensi (beli / izin tertulis)",
                 "unknown": "Tidak diketahui (hanya preview)"},
}
USER_WEIGHT, FAVORITE_WEIGHT, BUILTIN_WEIGHT = 1.0, 3.0, 1.0
ROLE_PREFIX = "usr_"
ATTRIB_PREFIX = "Suara: "

_LOCK = threading.RLock()


class SfxUserError(Exception):
    """.code is the machine-readable error code, .http the status the API answers with."""

    def __init__(self, code: str, message: str, http: int = 400, **extra):
        super().__init__(message)
        self.code, self.http, self.extra = code, http, extra


# ------------------------------------------------------------------ paths + manifest
def user_dir() -> Path:
    """assets\\sfx_user (env CLIPPER_SFX_USER_DIR overrides it: tests and throwaway instances never touch the real library)."""
    return Path(os.environ.get("CLIPPER_SFX_USER_DIR") or (ASSETS / "sfx_user"))


def manifest_path() -> Path:
    return user_dir() / "manifest.json"


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _stat_key(p: Path):
    try:
        st = p.stat()
        return (str(p), st.st_mtime_ns, st.st_size)
    except OSError:
        return (str(p), 0, 0)


_CACHE: dict = {"key": None, "raw": None, "sounds": None}


def _read_raw(strict: bool = False) -> dict:
    """the whole manifest object.  A missing file = {}.  Unreadable JSON: strict (writers) raises, readers get {} (and the library is simply empty)."""
    p = manifest_path()
    try:
        txt = p.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except OSError as exc:
        if strict:
            raise SfxUserError("manifest_unreadable", f"manifest.json tidak bisa dibaca: {exc}", 500) from None
        return {}
    try:
        raw = json.loads(txt)
        if not isinstance(raw, dict):
            raise ValueError("not an object")
        return raw
    except ValueError as exc:
        if strict:
            raise SfxUserError("manifest_corrupt", f"manifest.json rusak ({exc}); tidak ditimpa. Perbaiki atau pulihkan dari manifest.json.bak-p3sfx.", 500) from None
        return {}


def _valid_entry(e) -> bool:
    try:
        return (isinstance(e, dict) and re.fullmatch(r"u_[0-9a-f]{16,40}", str(e["id"])) is not None and str(e["file"]) == f"{e['id']}.wav"
                and re.fullmatch(r"[0-9a-f]{64}", str(e["sha256"])) is not None and e["category"] in CATEGORIES and e["licence"] in LICENCES
                and isinstance(e["beats"], list) and all(b in BEATS for b in e["beats"]) and str(e["name"]).strip() != ""
                and isinstance(e.get("favorite", False), bool) and float(e["duration_s"]) > 0)
    except (KeyError, TypeError, ValueError):
        return False


def _load() -> dict:
    """{raw, sounds{id: entry}} (cached by file stamp).  Invalid entries are skipped, never repaired in place."""
    p = manifest_path()
    key = _stat_key(p)
    with _LOCK:
        if _CACHE["key"] == key and _CACHE["raw"] is not None:
            return _CACHE
        raw = _read_raw()
        sounds = {}
        for sid, e in (raw.get("sounds") or {}).items() if isinstance(raw.get("sounds"), dict) else []:
            if _valid_entry(e) and e["id"] == sid:
                sounds[sid] = e
        _CACHE.update(key=key, raw=raw, sounds=sounds)
        return _CACHE


def version() -> int:
    """changes whenever the manifest changes (bank cache key)."""
    return _stat_key(manifest_path())[1]


def _write_raw(raw: dict) -> None:
    p = manifest_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    bak = p.with_name(p.name + ".bak-p3sfx")
    if p.is_file() and not bak.exists():
        try:
            shutil.copyfile(p, bak)
        except OSError:
            pass
    fd, tmp = tempfile.mkstemp(prefix=".manifest-", suffix=".tmp", dir=str(p.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(raw, f, indent=1, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        for i in range(8):                        # Windows: os.replace fails while a reader has the file open for a moment
            try:
                os.replace(tmp, p)
                break
            except PermissionError:
                if i == 7:
                    raise
                time.sleep(0.05 * (i + 1))
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    _CACHE["key"] = None


def _mutate(fn):
    """read-modify-write of raw['sounds'] under the lock; fn(sounds_dict) edits in place and returns a value."""
    with _LOCK:
        raw = _read_raw(strict=True)
        sounds = raw.get("sounds")
        if not isinstance(sounds, dict):
            sounds = {}
        out = fn(sounds)
        raw["sounds"] = sounds
        _write_raw(raw)
    sync_roles()
    return out


def list_sounds(include_deleted: bool = False) -> list[dict]:
    """validated entries, newest first."""
    es = [e for e in _load()["sounds"].values() if include_deleted or not e.get("deleted")]
    return sorted(es, key=lambda e: (e.get("created_at") or "", e["id"]), reverse=True)


def get_sound(sound_id: str, include_deleted: bool = False) -> dict | None:
    e = _load()["sounds"].get(str(sound_id))
    return e if e and (include_deleted or not e.get("deleted")) else None


# ------------------------------------------------------------------ licence + role mapping
def role_for(e: dict) -> str:
    return ROLE_PREFIX + e["sha256"][:10]


def is_user_role(role) -> bool:
    return isinstance(role, str) and role.startswith(ROLE_PREFIX) and entry_for_role(role) is not None


def entry_for_role(role: str) -> dict | None:
    if not isinstance(role, str) or not role.startswith(ROLE_PREFIX):
        return None
    return next((e for e in list_sounds() if role_for(e) == role), None)


def engine_class(e: dict) -> str:
    """the engine's licence vocabulary: cc0 | permissive | unverified-meme."""
    lic = e["licence"]
    return "cc0" if lic in CLEAR_LICENCES else ("permissive" if lic == "cc_by" else "unverified-meme")


def upload_ok(e: dict) -> bool:
    """usable in a final / upload render."""
    lic = e["licence"]
    return lic in CLEAR_LICENCES or (lic == "cc_by" and bool(str(e.get("attribution") or "").strip()))


def reason(e: dict) -> str:
    if upload_ok(e):
        return ""
    if e["licence"] == "cc_by":
        return "CC BY tanpa teks atribusi: isi atribusinya dulu"
    return "lisensi 'unknown': hanya draft dan preview, ganti lisensinya (own_work, cc0, cc_by, licensed) untuk render final / upload"


def engine_category(e: dict) -> str:
    return "sting" if e["category"] == "reaction" else e["category"]


def is_comedy(e: dict) -> bool:
    return e["category"] in ("sting", "meme", "reaction")


def role_licence_clear(role: str) -> bool:
    e = entry_for_role(role)
    return bool(e and upload_ok(e))


def file_meta(name: str) -> dict:
    """sfx_library.file_meta for a bank name 'user/u_<hash>.wav'."""
    fn = str(name)[5:] if str(name).startswith("user/") else str(name)
    e = next((x for x in list_sounds(include_deleted=True) if x["file"] == fn), None)
    if e is None:
        return {}
    return {"role": role_for(e), "licence_class": engine_class(e), "licence": e["licence"], "vibes": _vibes(e), "user": True, "sound_id": e["id"]}


def _vibes(e: dict) -> list[str]:
    return [BEAT_VIBES[b] for b in e["beats"]]          # no beats = no vibes: a manual-only sound is never drawn for a `vibe:<name>` event


def _beat_types(e: dict) -> list[str]:
    return [BEAT_TO_MAP[b] for b in e["beats"]]


# ------------------------------------------------------------------ registries (sfx_vibes / sfx_library / sfx_edit)
_REGISTERED: set = set()
_SYNC_KEY = [None]


def _register(V, role: str, e: dict) -> None:
    cat = e["category"]
    comedy = is_comedy(e)
    off = -14.0 if comedy else -18.0
    info = V._r(f"{e['name']} (suara milikmu, {VOCAB['categories'][cat].split(' (')[0].lower()})", _vibes(e), comedy, off, pre=False,
                max_len=MAX_SECONDS, tail=0.15, noisy=True)
    info["user"] = True
    info["dramatic"] = bool(e.get("dramatic"))
    V.ROLE_INFO[role] = info
    for name, members in (("MEME_ROLES", cat == "meme"), ("WHOOSH_ROLES", cat == "whoosh"), ("AMBIENT_ROLES", cat == "ambient")):
        s = getattr(V, name)
        (s.add if members else s.discard)(role)
    (V.COMEDY_ROLES.add if comedy else V.COMEDY_ROLES.discard)(role)


def _unregister(V, role: str) -> None:
    V.ROLE_INFO.pop(role, None)
    for name in ("MEME_ROLES", "WHOOSH_ROLES", "AMBIENT_ROLES", "COMEDY_ROLES"):
        getattr(V, name).discard(role)


def sync_roles(force: bool = False) -> int:
    """Make sfx_vibes.ROLE_INFO (+ category / comedy sets) and, when loaded, sfx_library's tables agree with the manifest.  Idempotent, cheap when nothing
    changed (manifest stamp).  Returns the number of user roles."""
    key = _stat_key(manifest_path())
    with _LOCK:
        if not force and _SYNC_KEY[0] == key:
            return len(_REGISTERED)
        import sfx_vibes as V
        roles = {role_for(e): e for e in list_sounds()}
        for r in list(_REGISTERED):
            if r not in roles:
                _unregister(V, r)
        for r, e in roles.items():
            _register(V, r, e)
        _REGISTERED.clear()
        _REGISTERED.update(roles)
        lib = sys.modules.get("sfx_library")
        if lib is not None and all(hasattr(lib, a) for a in ("LEGACY_KIND", "ROLE_OFFSET_DB", "KIND_PRIORITY")):     # (sfx_library may still be half-imported)
            for r in roles:
                lib.LEGACY_KIND.setdefault(r, r)
                lib.ROLE_OFFSET_DB.setdefault(r, V.level_offset(r))
                lib.KIND_PRIORITY[r] = 5 if V.is_comedy(r) else 3
        _SYNC_KEY[0] = key
        return len(roles)


def ensure_synced() -> None:
    try:
        sync_roles()
    except Exception:  # noqa: BLE001 - a broken user library must never take the engine down
        pass


def catalogue_entries() -> dict[str, list[dict]]:
    """role -> [variant] in sfx_edit.catalogue()'s shape (one variant per user role)."""
    ensure_synced()
    out: dict = {}
    d = user_dir()
    for e in list_sounds():
        p = d / e["file"]
        if not p.is_file():
            continue
        out[role_for(e)] = [{"n": 1, "name": "user/" + e["file"], "key": "sfx_user/" + e["file"], "licence_class": engine_class(e), "duration_s": round(float(e["duration_s"]), 2),
                             "path": p, "upload_ok": upload_ok(e), "user": True, "sound_id": e["id"], "reason": reason(e)}]
    return out


_WAV_CACHE: dict = {}


def _read_wav(p: Path):
    import soundfile as sf
    st = _stat_key(p)
    hit = _WAV_CACHE.get(str(p))
    if hit and hit[0] == st:
        return hit[1]
    x, sr = sf.read(str(p), dtype="float64", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(int(sr), SR)
        x = resample_poly(x, SR // g, int(sr) // g)
    if len(_WAV_CACHE) > 64:
        _WAV_CACHE.clear()
    _WAV_CACHE[str(p)] = (st, x)
    return x


def bank_items(allow_meme: bool = False) -> list[tuple[str, str, object]]:
    """[(role, 'user/<file>', mono float64 @48k)] for sfx_library.load_real_bank: licence-clear sounds always, 'unknown' ones only with allow_meme (preview)."""
    ensure_synced()
    out = []
    d = user_dir()
    for e in sorted(list_sounds(), key=lambda e: e["id"]):
        if not (upload_ok(e) or (allow_meme and e["licence"] == "unknown")):
            continue
        p = d / e["file"]
        if not p.is_file():
            continue
        try:
            out.append((role_for(e), "user/" + e["file"], _read_wav(p)))
        except Exception:  # noqa: BLE001
            continue
    return out


def library_fields(role: str) -> dict:
    """extra keys of a user role in GET /api/sfx/library (SE.library merges them over the generic row)."""
    e = entry_for_role(role)
    if e is None:
        return {}
    return {"user": True, "sound_id": e["id"], "label": e["name"], "name": e["name"], "category": e["category"], "engine_category": engine_category(e),
            "beats": list(e["beats"]), "beat_types": _beat_types(e), "user_licence": e["licence"], "attribution": e.get("attribution") or "", "favorite": bool(e.get("favorite")),
            "dramatic": bool(e.get("dramatic")), "source": e.get("source") or "upload", "created_at": e.get("created_at"), "peak_dbfs": e.get("peak_dbfs"), "lufs": e.get("lufs"),
            "comedy": is_comedy(e), "vibes": _vibes(e), "meaning": f"{e['name']} (suara milikmu)", "licence_class": engine_class(e), "upload_ok": upload_ok(e),
            "upload_reason": reason(e)}


def available_counts(allow_meme: bool = False) -> dict:
    """role -> 1 for the user sounds a render with these flags may use (merged into sfx_vibes.available_roles)."""
    ensure_synced()
    return {role_for(e): 1 for e in list_sounds() if upload_ok(e) or (allow_meme and e["licence"] == "unknown")}


# ------------------------------------------------------------------ Director weighting
def bypass_allowlist(role: str) -> bool:
    """a user sound the Director may place even when the template has an `allowed_roles` list: it has beats and is not flagged dramatic."""
    e = entry_for_role(role)
    return bool(e and e["beats"] and not e.get("dramatic"))


def director_candidates(beat_key: str, allow_meme: bool = False, exclude=()) -> list[tuple[str, float]]:
    """[(role, weight)] of the user sounds tagged for the template beat type `beat_key` (final_punchline|surprise|awkward|mental_hit|...), licence-usable under the
    flags.  Favourites weigh FAVORITE_WEIGHT, the others USER_WEIGHT.  Stable order: favourites first, then by name."""
    ensure_synced()
    ub = MAP_TO_BEAT.get(str(beat_key))
    if ub is None:
        return []
    out = []
    for e in list_sounds():
        if ub not in e["beats"] or not (upload_ok(e) or (allow_meme and e["licence"] == "unknown")):
            continue
        r = role_for(e)
        if r in exclude or not (user_dir() / e["file"]).is_file():
            continue
        out.append((0 if e.get("favorite") else 1, e["name"].lower(), r, FAVORITE_WEIGHT if e.get("favorite") else USER_WEIGHT))
    out.sort()
    return [(r, w) for _, _, r, w in out]


def weighted_choice(pool, seed=None):
    """pool [(item, weight)].  seed None -> the first item (the built-in default: legacy, deterministic); else a seeded weighted draw (a re-render repeats it)."""
    pool = [(r, float(w)) for r, w in pool if r is not None and float(w) > 0]
    if not pool:
        return None
    if seed is None:
        return pool[0][0]
    rng = random.Random(zlib.crc32(repr(seed).encode("utf-8")))
    x = rng.random() * sum(w for _, w in pool)
    acc = 0.0
    for r, w in pool:
        acc += w
        if x < acc:
            return r
    return pool[-1][0]


def pick_end_sting(default_kind: str, seed=None, allow_meme: bool = False, beat_map: dict | None = None) -> str:
    """The closing sound after the final punchline: the template's own kind (weight BUILTIN_WEIGHT) or a user sound tagged 'punchline' (favourites weigh more).
    No matching user sound = `default_kind` unchanged."""
    if beat_map is not None and not (isinstance(beat_map, dict) and beat_map.get("final_punchline")):
        return default_kind
    users = director_candidates("final_punchline", allow_meme)
    if not users:
        return default_kind
    return weighted_choice([(default_kind, BUILTIN_WEIGHT)] + users, seed) or default_kind


# ------------------------------------------------------------------ metadata validation
def _truthy(v) -> bool | None:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)) and v in (0, 1):
        return bool(v)
    if isinstance(v, str) and v.strip().lower() in ("1", "true", "ya", "on", "yes"):
        return True
    if isinstance(v, str) and v.strip().lower() in ("0", "false", "tidak", "off", "no", ""):
        return False
    return None


def _clean_text(s, limit: int) -> str:
    s = re.sub(r"[\x00-\x1f\x7f]+", " ", str(s or ""))
    return re.sub(r"\s+", " ", s).strip()[:limit]


def parse_beats(v) -> list[str] | None:
    """list or comma-separated string -> canonical beats (aliases: kaget, canggung, gagal); None when something is not a beat."""
    if v is None:
        return []
    items = v if isinstance(v, (list, tuple)) else [x for x in re.split(r"[,;\s]+", str(v)) if x]
    out = []
    for x in items:
        k = str(x).strip().lower()
        k = BEAT_ALIASES.get(k, k)
        if k not in BEATS:
            return None
        if k not in out:
            out.append(k)
    return out


def validate_meta(raw: dict, current: dict | None = None) -> dict:
    """Clean metadata fields from `raw` (only the keys present are returned).  Unknown keys and bad values -> SfxUserError('invalid_metadata', errors=[{field, message}]).
    `current` (an entry) lets a PATCH check the combination (cc_by needs an attribution)."""
    errors: list[dict] = []
    out: dict = {}
    if not isinstance(raw, dict):
        raise SfxUserError("invalid_metadata", "Metadata harus object.", 400, errors=[{"field": "*", "message": "bukan object"}])
    for k in raw:
        if k not in FIELDS:
            errors.append({"field": k, "message": f"field tidak dikenal: {k}"})
    if "name" in raw:
        n = _clean_text(raw["name"], 60)
        if not n:
            errors.append({"field": "name", "message": "Nama tidak boleh kosong (maks 60 huruf)."})
        else:
            out["name"] = n
    if "category" in raw:
        c = str(raw["category"] or "").strip().lower()
        if c not in CATEGORIES:
            errors.append({"field": "category", "message": "Kategori harus salah satu: " + ", ".join(CATEGORIES)})
        else:
            out["category"] = c
    if "beats" in raw:
        b = parse_beats(raw["beats"])
        if b is None:
            errors.append({"field": "beats", "message": "Peran beat harus dari: " + ", ".join(BEATS) + " (kaget, canggung, gagal juga diterima)"})
        else:
            out["beats"] = b
    if "licence" in raw:
        lic = str(raw["licence"] or "").strip().lower()
        if lic not in LICENCES:
            errors.append({"field": "licence", "message": "Lisensi harus salah satu: " + ", ".join(LICENCES)})
        else:
            out["licence"] = lic
    if "attribution" in raw:
        out["attribution"] = _clean_text(raw["attribution"], 300)
    for k in ("favorite", "dramatic"):
        if k in raw:
            b = _truthy(raw[k])
            if b is None:
                errors.append({"field": k, "message": f"{k} harus true / false"})
            else:
                out[k] = b
    lic = out.get("licence", (current or {}).get("licence"))
    att = out["attribution"] if "attribution" in out else (current or {}).get("attribution", "")
    if lic == "cc_by" and not str(att or "").strip() and not errors:
        errors.append({"field": "attribution", "message": "Lisensi CC BY wajib punya teks atribusi (nama pembuat, judul, lisensi, link) untuk baris deskripsi video."})
    if errors:
        code = "attribution_required" if errors[0]["field"] == "attribution" and len(errors) == 1 else "invalid_metadata"
        raise SfxUserError(code, errors[0]["message"], 400, errors=errors)
    return out


# ------------------------------------------------------------------ audio processing
def sniff(data: bytes) -> str | None:
    h = data[:16]
    if h[:4] == b"RIFF" and h[8:12] == b"WAVE":
        return "wav"
    if h[:4] == b"OggS":
        return "ogg"
    if h[:3] == b"ID3" or (len(h) >= 2 and h[0] == 0xFF and (h[1] & 0xE0) == 0xE0):
        return "mp3"
    if h[:4] == b"\x1a\x45\xdf\xa3":
        return "webm"
    if h[4:8] == b"ftyp":
        return "mp4"
    return None


def check_type(data: bytes, filename: str, source: str) -> str:
    ext = Path(str(filename or "")).suffix.lower()
    kind = sniff(data)
    if source == "mic":                                   # a MediaRecorder blob (webm / ogg / mp4 / wav): any real audio container
        if kind in ("wav", "ogg", "webm", "mp4", "mp3"):
            return kind
        raise SfxUserError("bad_type", "Rekaman mic tidak bisa dibaca (bukan audio).", 415)
    if ext not in ALLOWED_EXT or kind not in ("wav", "mp3", "ogg"):
        raise SfxUserError("bad_type", "Format harus WAV, MP3, atau OGG" + (f" (file ini: {ext or 'tanpa ekstensi'})" if ext not in ALLOWED_EXT else " (isi file bukan audio WAV / MP3 / OGG)") + ".", 415)
    return kind


def _ffmpeg_decode(data: bytes, ext_hint: str) -> "object":
    """mono float32 @48 kHz via ffmpeg (first audio stream, at most 30 s decoded: longer than the limit is refused anyway)."""
    import numpy as np
    with tempfile.TemporaryDirectory(prefix="sfxu-") as td:
        src = Path(td) / ("in" + (ext_hint if re.fullmatch(r"\.[a-z0-9]{2,5}", ext_hint or "") else ".bin"))
        src.write_bytes(data)
        try:
            r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(src), "-vn", "-map", "0:a:0", "-t", "30", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                               capture_output=True, timeout=90)
        except FileNotFoundError:
            raise SfxUserError("ffmpeg_missing", "ffmpeg tidak ditemukan di PATH.", 500) from None
        except subprocess.TimeoutExpired:
            raise SfxUserError("decode_failed", "Decode audio terlalu lama.", 422) from None
    if r.returncode != 0 or not r.stdout:
        raise SfxUserError("decode_failed", "File ini tidak bisa di-decode sebagai audio: " + r.stderr.decode("utf-8", "replace").strip()[-160:], 422)
    return np.frombuffer(r.stdout, dtype="<f4").astype("float64")


def _db(x: float) -> float:
    return 20.0 * math.log10(max(float(x), 1e-9))


def trim_silence(x):
    """(trimmed copy, lead_s, tail_s): frames of 5 ms whose RMS is below peak-40 dB (clamped to -70..-35 dBFS) at the start / end go, 10 ms / 40 ms of pad stay."""
    import numpy as np
    x = x - float(np.mean(x))
    peak = float(np.abs(x).max()) if len(x) else 0.0
    if peak < 1e-4:
        raise SfxUserError("silent", "Suara ini kosong (hening seluruhnya).", 422)
    thr = min(-35.0, max(-70.0, _db(peak) - 40.0))
    w = int(0.005 * SR)
    n = len(x) // w
    if n == 0:
        return x, 0.0, 0.0
    rms = np.sqrt((x[: n * w].reshape(n, w) ** 2).mean(axis=1))
    act = np.nonzero(20 * np.log10(rms + 1e-9) > thr)[0]
    if act.size == 0:
        raise SfxUserError("silent", "Suara ini kosong (hening seluruhnya).", 422)
    a = max(0, int(act[0]) * w - int(PAD_LEAD_S * SR))
    b = min(len(x), (int(act[-1]) + 1) * w + int(PAD_TAIL_S * SR))
    return x[a:b], a / SR, (len(x) - b) / SR


def process_audio(data: bytes, filename: str = "", source: str = "upload") -> dict:
    """Validate, decode, trim, normalise.  Returns {samples (float64 mono 48k), duration_s, peak_dbfs, lufs, lufs_in, gain_db, loudness_limited, trim_lead_s, trim_tail_s,
    src_duration_s, kind}.  Raises SfxUserError: empty, too_large, bad_type, decode_failed, too_long, silent, too_short."""
    import numpy as np
    import loudness_tools as LT
    if not data:
        raise SfxUserError("empty", "File kosong.", 400)
    if len(data) > MAX_BYTES:
        raise SfxUserError("too_large", f"File terlalu besar (maks {MAX_BYTES // (1024 * 1024)} MB).", 413)
    kind = check_type(data, filename, source)
    x = _ffmpeg_decode(data, Path(str(filename or "")).suffix.lower() or "." + kind)
    src_dur = len(x) / SR
    if src_dur > MAX_SECONDS + DURATION_SLACK_S:
        raise SfxUserError("too_long", f"Suara terlalu panjang: {src_dur:.1f} dtk (maks {MAX_SECONDS:g} dtk).", 422, duration_s=round(src_dur, 2), max_s=MAX_SECONDS)
    y, lead, tail = trim_silence(x)
    if len(y) > int(MAX_SECONDS * SR):
        y = y[: int(MAX_SECONDS * SR)]
    if len(y) / SR < MIN_SECONDS:
        raise SfxUserError("too_short", f"Suara terlalu pendek setelah hening dibuang ({len(y) / SR * 1000:.0f} ms, minimal {MIN_SECONDS * 1000:.0f} ms).", 422)
    fi = max(1, int(FADE_IN_S * SR))
    fo = max(2, min(int(FADE_OUT_S * SR), len(y) // 4))
    y = y.copy()
    y[:fi] *= np.linspace(0.0, 1.0, fi)
    y[-fo:] *= np.linspace(1.0, 0.0, fo)
    lufs_in = LT.event_lufs(y)
    if lufs_in <= LT.FLOOR_LU + 1:
        raise SfxUserError("silent", "Suara ini terlalu pelan untuk dinormalisasi.", 422)
    peak_in = float(np.abs(y).max())
    want = TARGET_LUFS - lufs_in
    ceil_gain = PEAK_CEIL_DBFS - _db(peak_in)
    gain = min(want, ceil_gain, 40.0)
    limited = want > ceil_gain + 0.05
    y = y * (10.0 ** (gain / 20.0))
    peak = float(np.abs(y).max())
    return {"samples": y, "duration_s": round(len(y) / SR, 3), "peak_dbfs": round(_db(peak), 2), "lufs": round(float(LT.event_lufs(y)), 2), "lufs_in": round(float(lufs_in), 2),
            "gain_db": round(float(gain), 2), "loudness_limited": bool(limited), "trim_lead_s": round(lead, 3), "trim_tail_s": round(tail, 3), "src_duration_s": round(src_dur, 3), "kind": kind}


def measure_ebur128(path) -> dict:
    """ffmpeg ebur128 on a file: {integrated (LUFS|None), momentary_max (LUFS|None), true_peak (dBFS|None)} (used for the stored `lufs_integrated` and by the tests)."""
    try:
        r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-nostdin", "-i", str(path), "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=90)
    except (OSError, subprocess.TimeoutExpired):
        return {"integrated": None, "momentary_max": None, "true_peak": None}
    err = r.stderr or ""

    def num(rx):
        m = re.search(rx, err, re.S)
        try:
            return float(m.group(1)) if m else None
        except ValueError:
            return None
    ms = [float(v) for v in re.findall(r"\bM:\s*(-?\d+(?:\.\d+)?)", err)]
    return {"integrated": num(r"Integrated loudness:\s*I:\s*(-?\d+(?:\.\d+)?)\s*LUFS"), "momentary_max": max(ms) if ms else None,
            "true_peak": num(r"True peak:\s*Peak:\s*(-?\d+(?:\.\d+)?)\s*dBFS")}


# ------------------------------------------------------------------ public CRUD
def _unique_name(name: str, taken: set, keep: str | None = None) -> str:
    low = {t.lower() for t in taken}
    if name.lower() not in low:
        return name
    i = 2
    while f"{name[:54]} ({i})".lower() in low:
        i += 1
    return f"{name[:54]} ({i})"


def _names(except_id: str | None = None) -> set:
    return {e["name"] for e in list_sounds() if e["id"] != except_id}


def add_sound(data: bytes, filename: str, meta: dict | None = None, source: str = "upload") -> tuple[dict, bool]:
    """Process and store an upload.  Returns (entry, duplicate).  duplicate=True: the same bytes are already in the library (nothing written, existing entry returned).
    source 'mic' forces licence own_work and a default category 'reaction'."""
    if source not in SOURCES:
        raise SfxUserError("invalid_metadata", "source harus upload atau mic.", 400, errors=[{"field": "source", "message": "upload | mic"}])
    meta = dict(meta or {})
    if source == "mic":
        meta["licence"] = "own_work"
        meta.setdefault("category", "reaction")
    base = _clean_text(Path(str(filename or "")).stem, 60) if filename else ""
    meta.setdefault("name", base or ("Rekaman mic " + time.strftime("%H.%M.%S") if source == "mic" else "Suara baru"))
    meta.setdefault("category", "sting")
    meta.setdefault("licence", "unknown")
    clean = validate_meta(meta)
    if not data:
        raise SfxUserError("empty", "File kosong.", 400)
    if len(data) > MAX_BYTES:
        raise SfxUserError("too_large", f"File terlalu besar (maks {MAX_BYTES // (1024 * 1024)} MB).", 413)
    check_type(data, filename, source)                       # the type is judged before the duplicate check (a webm that was stored from the mic is still a bad upload)
    sha = hashlib.sha256(data).hexdigest()
    with _LOCK:
        dup = next((e for e in list_sounds() if e["sha256"] == sha), None)
        if dup is not None:
            return dup, True
        if len(list_sounds()) >= MAX_SOUNDS:
            raise SfxUserError("library_full", f"Perpustakaan penuh (maks {MAX_SOUNDS} suara). Hapus yang tidak dipakai.", 409)
    res = process_audio(data, filename, source)                 # ffmpeg decode + trim + normalise: outside the lock (other requests keep reading the library meanwhile)
    sid = "u_" + sha[:16]
    fname = f"{sid}.wav"
    d = user_dir()
    d.mkdir(parents=True, exist_ok=True)
    import soundfile as sf
    fd, tmp = tempfile.mkstemp(prefix=".snd-", suffix=".wav", dir=str(d))
    os.close(fd)
    try:
        sf.write(tmp, res["samples"].astype("float32"), SR, subtype="PCM_24", format="WAV")
        os.replace(tmp, d / fname)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    em = measure_ebur128(d / fname)
    with _LOCK:
        dup = next((e for e in list_sounds() if e["sha256"] == sha), None)
        if dup is not None:                                      # an identical upload finished first
            return dup, True
        entry = {"id": sid, "file": fname, "sha256": sha, "name": _unique_name(clean["name"], _names()), "category": clean["category"], "beats": clean.get("beats", []),
                 "licence": clean["licence"], "attribution": clean.get("attribution", ""), "favorite": bool(clean.get("favorite", False)), "dramatic": bool(clean.get("dramatic", False)),
                 "source": source, "orig_name": _clean_text(filename, 120), "orig_type": res["kind"], "duration_s": res["duration_s"], "src_duration_s": res["src_duration_s"],
                 "peak_dbfs": res["peak_dbfs"], "lufs": res["lufs"], "lufs_integrated": em.get("integrated"), "lufs_in": res["lufs_in"], "gain_db": res["gain_db"],
                 "loudness_limited": res["loudness_limited"], "trim_lead_s": res["trim_lead_s"], "trim_tail_s": res["trim_tail_s"], "sr": SR, "channels": 1,
                 "created_at": _now(), "updated_at": _now(), "deleted": False}
        if not _valid_entry(entry):
            raise SfxUserError("invalid_metadata", "Entri suara tidak valid setelah diproses.", 500)

        def put(sounds):
            sounds[sid] = entry
        _mutate(put)
    return entry, False


def update_sound(sound_id: str, patch: dict) -> dict:
    cur = get_sound(sound_id)
    if cur is None:
        raise SfxUserError("not_found", "Suara tidak ada di perpustakaan.", 404)
    clean = validate_meta(patch, cur)
    if "name" in clean and clean["name"].lower() != cur["name"].lower() and clean["name"].lower() in {n.lower() for n in _names(cur["id"])}:
        raise SfxUserError("name_taken", f"Nama '{clean['name']}' sudah dipakai suara lain.", 409)

    def upd(sounds):
        e = sounds.get(cur["id"])
        if not isinstance(e, dict):
            raise SfxUserError("not_found", "Suara tidak ada di perpustakaan.", 404)
        e.update(clean)
        e["updated_at"] = _now()
        if not _valid_entry(e):
            raise SfxUserError("invalid_metadata", "Hasil perubahan tidak valid.", 400)
        return dict(e)
    return _mutate(upd)


def usage(role: str) -> list[dict]:
    """[{clip_id, version}] of every saved draft (version 0) / render version that mentions the role (clip_edits.edits_json)."""
    try:
        import db
        con = db.connect()
        try:
            rows = con.execute("SELECT clip_id, version, is_active FROM clip_edits WHERE edits_json LIKE ?", (f"%{role}%",)).fetchall()
        finally:
            con.close()
        return [{"clip_id": r[0], "version": r[1], "active": bool(r[2])} for r in rows]
    except Exception:  # noqa: BLE001
        return []


def usage_counts() -> dict:
    """role -> number of saved drafts / versions that mention it (one DB query)."""
    try:
        import db
        con = db.connect()
        try:
            rows = con.execute("SELECT edits_json FROM clip_edits WHERE edits_json LIKE ?", (f"%{ROLE_PREFIX}%",)).fetchall()
        finally:
            con.close()
    except Exception:  # noqa: BLE001
        return {}
    out: dict = {}
    for (js,) in rows:
        for r in set(re.findall(r"usr_[0-9a-f]{10}", js or "")):
            out[r] = out.get(r, 0) + 1
    return out


def delete_sound(sound_id: str, force: bool = False) -> dict:
    """Soft delete: the wav goes to _trash\\, the manifest entry stays (deleted: true) so videos already rendered with it can still be credited / checked.
    A sound that saved drafts or versions use is refused (409 in_use) unless force."""
    cur = get_sound(sound_id)
    if cur is None:
        raise SfxUserError("not_found", "Suara tidak ada di perpustakaan.", 404)
    uses = usage(role_for(cur))
    if uses and not force:
        raise SfxUserError("in_use", f"Suara '{cur['name']}' dipakai di {len(uses)} draft / versi klip. Hapus juga dari klip itu, atau hapus paksa.", 409, uses=uses[:20], count=len(uses))
    d = user_dir()
    src = d / cur["file"]
    if src.is_file():
        tr = d / "_trash"
        tr.mkdir(parents=True, exist_ok=True)
        try:
            os.replace(src, tr / f"{cur['id']}-{int(time.time())}.wav")
        except OSError:
            pass

    def mark(sounds):
        e = sounds.get(cur["id"])
        if isinstance(e, dict):
            e["deleted"] = True
            e["deleted_at"] = _now()
            e["favorite"] = False
    _mutate(mark)
    return {"deleted": cur["id"], "role": role_for(cur), "uses": uses[:20], "forced": bool(uses and force)}


def public(e: dict, counts: dict | None = None) -> dict:
    r = role_for(e)
    keys = ("id", "name", "category", "beats", "licence", "attribution", "favorite", "dramatic", "source", "orig_name", "duration_s", "peak_dbfs", "lufs", "lufs_integrated", "gain_db",
            "loudness_limited", "trim_lead_s", "trim_tail_s", "created_at", "updated_at")
    out = {k: e.get(k) for k in keys}
    out.update(role=r, upload_ok=upload_ok(e), licence_class=engine_class(e), upload_reason=reason(e), preview_url=f"/api/sfx/sample?role={r}&n=1",
               beat_types=_beat_types(e), engine_category=engine_category(e), used_in=(counts or {}).get(r, 0))
    return out


# ------------------------------------------------------------------ licence gate + description attribution (videos)
def _report_for(video: Path, fallback_dir: Path | None = None) -> dict | None:
    for d in (video.parent, fallback_dir):
        if d is None:
            continue
        try:
            rep = next(iter(sorted(Path(d).glob("*-sfx-report.json"))), None)
        except OSError:
            rep = None
        if rep is not None:
            try:
                j = json.loads(rep.read_text(encoding="utf-8"))
                return j if isinstance(j, dict) else None
            except (OSError, ValueError):
                return None
    return None


def sounds_in_video(video_path, fallback_dir=None) -> list[dict]:
    """the user sounds a rendered video carries, from the `*-sfx-report.json` next to it (else in fallback_dir): [manifest entry].  Deleted sounds are included."""
    if not video_path:
        return []
    rep = _report_for(Path(video_path), Path(fallback_dir) if fallback_dir else None)
    if not rep:
        return []
    files = {e["file"]: e for e in list_sounds(include_deleted=True)}
    out, seen = [], set()
    for ev in rep.get("events") or []:
        v = str((ev or {}).get("variant") or "")
        if v.startswith("user/") and v[5:] in files and v[5:] not in seen:
            seen.add(v[5:])
            out.append(files[v[5:]])
    return out


def _clip_videos(clip: dict) -> list[tuple[Path, Path | None]]:
    """(video, report fallback dir) pairs a clip may be published with: its own render, and its active edit version."""
    out = []
    fp = clip.get("file_path")
    rdir = Path(fp).parent if fp else None
    if fp:
        out.append((Path(fp), None))
    try:
        import edit_store as ES
        cid = clip.get("id")
        act = ES.active_version(int(cid)) if cid is not None else None
        if act and act.get("rendered_path"):
            out.append((Path(act["rendered_path"]), rdir))
    except Exception:  # noqa: BLE001
        pass
    return out


def attribution_line(e: dict) -> str:
    t = str(e.get("attribution") or "").strip()
    return t if t.lower().startswith("suara:") else ATTRIB_PREFIX + t


def attribution_for_video(video_path, fallback_dir=None) -> list[str]:
    """credit lines (CC BY sounds with an attribution text) for one video."""
    lines = []
    for e in sounds_in_video(video_path, fallback_dir):
        if e["licence"] == "cc_by" and str(e.get("attribution") or "").strip():
            ln = attribution_line(e)
            if ln not in lines:
                lines.append(ln)
    return lines


def attribution_for_clip(clip: dict, video_path=None) -> list[str]:
    """credit lines for a clip's description.  video_path given = that file only (an edit version being uploaded); else the clip's own render and its active version."""
    pairs = [(Path(video_path), Path(clip["file_path"]).parent if clip.get("file_path") else None)] if video_path else _clip_videos(clip)
    lines: list[str] = []
    for v, fb in pairs:
        for ln in attribution_for_video(v, fb):
            if ln not in lines:
                lines.append(ln)
    return lines


def upload_problems(clip: dict, video_path=None) -> list[dict]:
    """user sounds in the video(s) that are NOT licence-clear right now: [{role, name, licence, reason}].  An upload must be refused while this is not empty."""
    pairs = [(Path(video_path), Path(clip["file_path"]).parent if clip.get("file_path") else None)] if video_path else _clip_videos(clip)
    out, seen = [], set()
    for v, fb in pairs:
        for e in sounds_in_video(v, fb):
            if e["id"] in seen:
                continue
            seen.add(e["id"])
            if not upload_ok(e):
                out.append({"role": role_for(e), "name": e["name"], "licence": e["licence"], "reason": reason(e)})
    return out


def upload_message(problems: list[dict]) -> str:
    names = ", ".join(sorted({p["name"] for p in problems}))
    return ("Klip ini memakai suara milikmu yang lisensinya belum jelas: " + names + ". Ganti lisensinya di Settings / perpustakaan SFX (own_work, cc0, cc_by + atribusi, licensed), "
            "atau ganti suaranya lalu render final ulang.")
