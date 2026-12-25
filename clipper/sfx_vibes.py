"""SFX role catalogue + vibe tags + usage policy for Clipping Tools (additive module; sfx_library.py imports it).

Single source of truth for: which roles exist, what they mean, which vibes they fit, per-role level offsets,
which roles count as "comedy stings" (capped), and the catalogue loader (assets/sfx_catalog.json).

Licence classes in the catalogue:
  cc0              CC0 / public domain / own procedural synthesis      -> ON by default
  permissive       CC-BY style (attribution REQUIRED, see LICENSES.md)  -> needs allow_attrib_sfx
  unverified-meme  internet meme staples, licence unknown, personal use -> needs allow_meme_sfx (opt-in, not redistributable)
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
CATALOG_PATH = ASSETS / "sfx_catalog.json"
_V1_DEFAULT = CATALOG_PATH

# ---- usage policy (numbers) -------------------------------------------------------------------------------------
MEME_MAX_PER_CLIP = 2        # comedy stings per clip
MEME_MIN_GAP_S = 6.0         # between two comedy stings
MAX_SFX_PER_SEC = 1 / 2.5    # overall density (existing cap, unchanged)
MIN_GAP_S = 0.40             # between any two SFX starts (existing)
MEME_GAP_SEARCH_S = 1.0      # a comedy sting that would land on speech may slide up to this far LATER to find a gap
MEME_GAP_MAX_SPEECH_DB = -16.0   # "gap" = 50 ms speech RMS below (speech ref - 16 dB) for the first 0.15 s of the sting (tight edits leave ~0.3 s gaps)
POLICY = {"allow_meme": False, "allow_attrib": False, "serious": False}   # process-wide defaults (pipeline sets from plan flags)

# ---- spacing / density / level policy per CATEGORY.  The numbers live in the template (`sfx.min_gap_s`,
# `sfx.density`, `sfx.level_lu`, `sfx.audible_db`); these are the defaults for callers without a template.  The old rule "two comedy stings
# within 6 s" (MEME_MIN_GAP_S) is only kept for legacy callers that pass no policy at all (see sfx_library.plan_events).
# beat type -> roles, first usable one wins (licence flags decide what is usable).  The Director labels a BEAT, the template decides the sound.
DEFAULT_BEAT_MAP = {"final_punchline": ["boing", "rimshot"], "surprise": ["gasp", "swoosh_short"], "awkward": ["crickets", "record_scratch"],
                    "mental_hit": ["bonk"], "tease": ["ooh"]}
SFX_CATEGORIES = ("sting", "whoosh", "ambient", "meme")
DEFAULT_SFX_POLICY = {
    "min_gap_s": {"sting": 2.5, "whoosh": 0.8, "ambient": 4.0, "meme": 2.0},   # anchor-to-anchor, same category (comedy categories also keep the smaller of sting/meme between each other)
    "density": "high",                                                        # low | normal | high
    # P2 (B): the level is measured on the SAME window the QA gate uses ([t, t + win] of the dialogue, win = clamp(sound length, 0.25, 0.8)).  Over speech the
    # sound must sit between -3.8 LU (lift >= 1.5 dB) and +0.5 LU (not louder than the dialogue), so the numbers below are the lowest ones with some margin:
    # sting / meme -2.5, whoosh / ambient -3.0 (the old -6 / -10 could never lift the window by 1.5 dB over speech).  In a gap the reference is the speech level
    # (level_gap_lu), so a whoosh may stay quieter there.
    "level_lu": {"sting": -2.5, "meme": -2.5, "whoosh": -3.0, "ambient": -3.0},
    "level_gap_lu": {"sting": -2.0, "meme": -2.0, "whoosh": -6.0, "ambient": -8.0},
    "layering": {"enabled": False, "max_per_clip": 2, "min_gap_s": 6.0},      # impact / punchline stack (transient + body + tail from different files), template `sfx.layering`
    "audible_db": {"sting": 1.5, "meme": 1.5, "whoosh": 1.5, "ambient": 1.5},      # QA range gate, lower bound: lift over the no-SFX twin (over speech); in a gap: short-term >= -30 LUFS
    "max_lift_db": 6.0,                                                       # QA range gate, upper bound: more lift than this over speech = too loud = FAIL (in a gap: louder than the average speech level)
    "duck_db": 0.0,                                                           # max dialogue duck while a sting/meme/pinned event overlaps speech
    "beat_map": DEFAULT_BEAT_MAP,
    "snap_s": 0.6,                                                            # collision: slide the event to a pause within this many seconds before dropping it
}
# TUNTAS2: comedy podcast = FUNNY roles only.  Dramatic / stressful roles only when the USER pins them.
FUNNY_ROLES = {"boing", "slide_whistle", "bonk", "rimshot", "ta_da", "wow", "sheesh", "oof", "sus", "bruh", "ding_pos", "sticker_pop", "whoosh", "swoosh_short",
               "cartoon_fall", "paper_rip", "tape_slowdown", "chime_sparkle", "comic_stab"}
DRAMATIC_ROLES = {"suspense_hit", "dramatic_sting", "record_scratch", "gasp", "riser", "fail_trombone", "sad_violin", "vine_boom", "crowd_boo", "glass_break",
                  "boom_thud", "drumroll", "heartbeat", "oh_no", "error_buzzer", "faaah", "emotional_damage", "airhorn"}
# KUALITAS WP5: density is an UPPER bound, never a target.  One event per AT LEAST this many seconds: cap = ceil(duration / spacing).  Nothing may fill up to the cap.
DENSITY_MAX_SPACING_S = {"low": 12.0, "normal": 8.0, "high": 5.5}
DENSITY_SPACING_S = DENSITY_MAX_SPACING_S                                      # old name, kept for importers
MEME_ROLES = {"cat_laugh", "vine_boom", "bruh", "airhorn", "faaah", "emotional_damage", "sheesh", "sus", "oof", "wolf_whistle", "kiss", "ta_da", "crowd_boo"}
WHOOSH_ROLES = {"whoosh", "swoosh_short", "whoosh_long", "sticker_pop", "button_click", "camera_shutter", "paper_rip"}
AMBIENT_ROLES = {"riser", "riser_short", "drumroll", "heartbeat", "clock_tick", "crickets", "keyboard_typing", "door_knock", "sigh", "yawn"}


def category_of(role: str) -> str:
    """sting | whoosh | ambient | meme for a role name (role = the resolved library role, e.g. KIND_ROLE[kind])."""
    if role in MEME_ROLES:
        return "meme"
    if role in WHOOSH_ROLES:
        return "whoosh"
    if role in AMBIENT_ROLES:
        return "ambient"
    return "sting"


def resolve_policy(policy: dict | None) -> dict:
    """defaults + the template's `sfx` block (only the policy keys are read; wrong types fall back to the defaults)."""
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULT_SFX_POLICY.items()}
    for k, v in (policy or {}).items():
        if k in ("min_gap_s", "level_lu", "level_gap_lu", "audible_db") and isinstance(v, dict):
            for c, x in v.items():
                if c in SFX_CATEGORIES and isinstance(x, (int, float)) and not isinstance(x, bool):
                    out[k][c] = float(x)
        elif k == "layering" and isinstance(v, dict):
            out[k] = {"enabled": bool(v.get("enabled", False)), "max_per_clip": max(0, int(v.get("max_per_clip", 2) or 0)), "min_gap_s": max(0.0, float(v.get("min_gap_s", 6.0)))}
        elif k == "density" and v in DENSITY_MAX_SPACING_S:
            out[k] = v
        elif k == "beat_map" and isinstance(v, dict):
            out[k] = {str(b): [str(r) for r in rs] for b, rs in v.items() if isinstance(rs, list)}
        elif k in ("duck_db", "snap_s", "max_lift_db") and isinstance(v, (int, float)) and not isinstance(v, bool):
            out[k] = float(v)
    return out


def density_cap(density: str, duration: float) -> int:
    """UPPER bound of NON-pinned events a clip of `duration` s may carry (about one per 5.5 / 8 / 12 s).  Not a target: a clip with no justified beat gets none."""
    import math
    return max(1, int(math.ceil(float(duration) / DENSITY_MAX_SPACING_S.get(density, 5.5))))

# ---- KUALITAS WP5: the sound is chosen from the beat INTENT (what the sentence means / how the room reacts), never from a key word ------------------------
# intent -> beat_map keys, first usable wins.  No entry (haru, serius, pamer, unknown) = no automatic sound.  tegang / misteri only reach a sound when the template's
# beat_map lists a "tension" entry (default: none, a comedy podcast does not add suspense by itself).
INTENT_BEAT_KEYS = {"bercanda": ["mental_hit", "tease"], "ejekan": ["tease"], "kaget": ["surprise"], "canggung": ["awkward"], "gagal": ["mental_hit", "awkward"],
                    "tegang": ["tension"], "misteri": ["tension"]}
_SUSPENSE_ROLES = {"suspense_hit", "dramatic_sting", "heartbeat", "drumroll", "riser", "riser_short", "clock_tick"}


def fx_category(role: str) -> str:
    """fx_justify's category of a ROLE: suspense | whoosh | comedy_sting | other.  Explicit, so 'crickets' on an awkward beat is a comedy sting, not suspense."""
    if role in _SUSPENSE_ROLES:
        return "suspense"
    if role in WHOOSH_ROLES:
        return "whoosh"
    return "comedy_sting" if (role in COMEDY_ROLES or role in MEME_ROLES) else "other"


def intent_ok(role: str, intent: str, laugh_after: bool = False, extra_blocks=None) -> tuple[bool, str]:
    """(ok, why) the compatibility of a sound ROLE with the beat intent (fx_justify.intent_compatible); extra_blocks = feedback_store.learned_blocks()."""
    try:
        import fx_justify as FJ
    except ImportError:
        return True, ""
    return FJ.intent_compatible(fx_category(role), intent, laugh_after, extra_blocks=extra_blocks)


VIBES = ["awkward", "shock", "punchline", "fail", "win", "tension", "cringe", "transition", "emphasis", "sarcasm", "bro-moment", "cute"]

# role -> meaning, vibes, comedy (counts toward the comedy-sting caps), offset_db (below speech reference, rms50 max),
#         pre (lead-in: ends at the event time, e.g. riser before a reveal), proc: processing limits for the builder
def _r(meaning, vibes, comedy, off, pre=False, max_len=2.5, tail=0.15, noisy=False, keep_gaps=False, maxnat=None, minnat=0.0, hp=60):
    return dict(meaning=meaning, vibes=vibes, comedy=comedy, offset_db=off, pre=pre, max_len=max_len, tail=tail,
                noisy=noisy, keep_gaps=keep_gaps, maxnat=maxnat, minnat=minnat, hp=hp)

ROLE_INFO = {
    # --- existing CC0 roles (unchanged behaviour) ---
    "sticker_pop": _r("tiny pop when a sticker appears", ["cute", "emphasis"], False, -16.0),
    "punch_hit": _r("short thud on the punchline zoom", ["punchline", "emphasis"], False, -14.0),
    "ding_pos": _r("clean positive ding / payoff accent", ["win", "emphasis"], False, -16.0),
    "whoosh": _r("medium whoosh for cuts and zooms", ["transition"], False, -18.0),
    # --- comedy stings (capped: max 2 / clip, 6 s apart, never over speech) ---
    "vine_boom": _r("deep boom thud, the classic 'wait, WHAT' hit", ["shock", "punchline", "emphasis"], True, -12.0, max_len=1.8, tail=0.3, noisy=True),
    "boom_thud": _r("sub-bass drop hit (own synth): boom for shock or a punchline", ["shock", "punchline", "emphasis"], True, -12.0, max_len=1.6, tail=0.3, noisy=True),
    "bruh": _r("flat 'bruh' reaction to something dumb", ["cringe", "awkward", "sarcasm"], True, -12.0, max_len=1.6),
    "record_scratch": _r("record scratch stop: 'wait, hold on, freeze'", ["awkward", "shock", "sarcasm"], True, -14.0, max_len=1.8),
    "rimshot": _r("ba-dum-tss after a joke", ["punchline", "sarcasm"], True, -14.0, max_len=2.0),
    "sad_violin": _r("sad violin for a pathetic fail", ["fail", "sarcasm", "cringe"], True, -16.0, max_len=2.5, tail=0.5, noisy=True),
    "airhorn": _r("short air horn hype blast", ["win", "bro-moment", "emphasis"], True, -16.0, max_len=1.4, noisy=True),
    "crickets": _r("crickets for dead silence after a joke that died", ["awkward", "sarcasm", "cringe"], True, -16.0, max_len=2.5, noisy=True, keep_gaps=True),
    "fail_trombone": _r("wah-wah-wah-wahhh sad trombone", ["fail", "sarcasm"], True, -14.0, max_len=2.5, tail=0.3, noisy=True),
    "fail_blip": _r("descending game 'fail' blip (soft wah-wah)", ["fail", "cringe", "cute"], True, -16.0, max_len=1.5, noisy=True),
    "dramatic_sting": _r("dun-dun dramatic sting", ["tension", "shock", "punchline"], True, -14.0, max_len=2.5, tail=0.4, noisy=True),
    "oh_no": _r("'oh no' comedic doom sting", ["fail", "shock", "cringe"], True, -14.0, max_len=2.0, noisy=True),
    "wow": _r("'wow' amazed reaction", ["shock", "win", "emphasis"], True, -14.0, max_len=1.8, noisy=True),
    "gasp": _r("short audience gasp", ["shock", "tension"], True, -14.0, max_len=1.5, noisy=True),
    "ooh": _r("crowd 'oooh' (that was awkward / burn)", ["awkward", "cringe", "bro-moment"], True, -14.0, max_len=2.5, noisy=True),
    "applause": _r("short applause burst (<= 1.5 s)", ["win", "emphasis"], True, -14.0, max_len=1.5, noisy=True, tail=0.3),
    "crowd_laugh": _r("short audience laugh (<= 1.5 s)", ["punchline"], True, -14.0, max_len=1.5, noisy=True, tail=0.3),
    "crowd_boo": _r("short crowd boo", ["fail", "cringe"], True, -14.0, max_len=2.5, noisy=True, tail=0.3),
    "error_ping": _r("system error / notification ping", ["cringe", "fail", "sarcasm"], True, -16.0, max_len=1.2),
    "error_buzzer": _r("wrong-answer buzzer", ["fail", "cringe"], True, -14.0, max_len=1.2, noisy=True),
    "cash_register": _r("cash register 'ka-ching'", ["win", "bro-moment"], True, -16.0, max_len=1.8),
    "bonk": _r("hollow 'bonk' hit", ["punchline", "cute", "sarcasm"], True, -14.0, max_len=0.8),
    "boing": _r("cartoon spring boing", ["cute", "punchline"], True, -16.0, max_len=1.2),
    "slide_whistle": _r("slide whistle up/down", ["cute", "fail", "awkward"], True, -16.0, max_len=1.5, noisy=True),
    "gong": _r("gong hit for a pompous or sarcastic moment", ["sarcasm", "emphasis", "awkward"], True, -14.0, max_len=2.5, tail=0.5),
    "cymbal_crash": _r("cymbal crash accent", ["punchline", "emphasis"], True, -16.0, max_len=1.8, tail=0.4),
    "wolf_whistle": _r("wolf whistle", ["bro-moment", "cute"], True, -16.0, max_len=1.5),
    "slap": _r("slap / smack", ["shock", "punchline"], True, -14.0, max_len=0.8),
    "sigh": _r("tired sigh", ["fail", "awkward"], True, -18.0, max_len=2.0, noisy=True),
    "yawn": _r("yawn for boring or slow", ["awkward", "sarcasm"], True, -18.0, max_len=2.5, noisy=True),
    "kiss": _r("kiss smack", ["cute"], True, -16.0, max_len=0.8),
    "glass_break": _r("glass shatter (short)", ["shock", "fail"], True, -14.0, max_len=1.8, noisy=True),
    "oof": _r("'oof' hurt reaction", ["fail", "cringe"], True, -14.0, max_len=1.0),
    "faaah": _r("'faaah' meme wail for an unbelievably bad moment", ["cringe", "fail"], True, -14.0, max_len=2.0),
    "emotional_damage": _r("'emotional damage' meme line", ["sarcasm", "fail"], True, -14.0, max_len=2.5),
    "sheesh": _r("'sheesh' impressed bro reaction", ["bro-moment", "win"], True, -14.0, max_len=1.5),
    "sus": _r("suspicious 'sus' sting", ["awkward", "sarcasm", "tension"], True, -14.0, max_len=2.0),
    "ta_da": _r("ta-da reveal fanfare", ["win", "tension"], True, -14.0, max_len=2.0),
    # --- user-supplied meme laugh (assets/sfx_user/cat_laugh_*.wav, NOT in the catalogue; only the SFX editor places it, never the Director) ---
    "cat_laugh": _r("laughing cat meme (user pack): short / medium / full", ["punchline"], True, -14.0, max_len=3.4, noisy=True, tail=0.3),
    # --- utility roles (not capped as comedy stings, CC0 by default) ---
    "swoosh_short": _r("very short swish for a quick cut or punch-in", ["transition"], False, -18.0, max_len=0.5, maxnat=0.5),
    "whoosh_long": _r("long whoosh for a big scene change", ["transition"], False, -17.0, max_len=1.6, minnat=0.55, tail=0.3, noisy=True),
    "riser": _r("tension riser that ENDS at the reveal (placed before the event time)", ["tension"], False, -18.0, pre=True, max_len=3.0, tail=0.02, noisy=True),
    "drumroll": _r("drum roll build-up before a reveal", ["tension"], False, -18.0, pre=True, max_len=3.0, noisy=True, tail=0.05),
    "heartbeat": _r("heartbeat thump pair for nervous tension", ["tension", "awkward"], False, -18.0, max_len=2.5, keep_gaps=True),
    "suspense_hit": _r("low suspense hit right on the reveal", ["tension", "shock", "emphasis"], False, -14.0, max_len=2.2, tail=0.4, noisy=True),
    "clock_tick": _r("clock ticks for awkward waiting", ["awkward", "tension"], False, -18.0, max_len=2.5, keep_gaps=True, noisy=True),
    "camera_shutter": _r("camera shutter click (caught on camera)", ["emphasis", "cute", "bro-moment"], False, -16.0, max_len=0.8),
    "button_click": _r("UI button click", ["emphasis", "transition"], False, -18.0, max_len=0.3),
    "keyboard_typing": _r("short keyboard typing burst", ["awkward", "emphasis"], False, -18.0, max_len=1.5, noisy=True, keep_gaps=True),
    "door_knock": _r("knock-knock on a door", ["awkward", "punchline"], False, -16.0, max_len=1.6, keep_gaps=True),
    "level_up": _r("game level-up / coin jingle", ["win", "cute"], False, -16.0, max_len=1.5),
    "coin_clink": _r("coin clink", ["win", "bro-moment"], False, -16.0, max_len=1.2),
    "bloop": _r("round playful bloop", ["cute", "emphasis"], False, -16.0, max_len=0.6),
    # --- P2 (B): own synthesis only (sfx_synth.py), no recording in the v1 catalogue ---
    "glitch": _r("digital glitch stutter for a shock or a hard transition", ["shock", "transition"], False, -16.0, max_len=0.6),
    "cartoon_fall": _r("cartoon falling whistle for a fail", ["fail", "cute"], True, -16.0, max_len=1.5),
    # --- tegas lucu (data/style_refs/STYLE_CARD.md + data/comedy_playbook.json): own synthesis (sfx_synth.py) ---
    "paper_rip": _r("paper crumple / tear: hook card out, scene change", ["transition", "cute"], False, -18.0, max_len=0.6),
    "tape_slowdown": _r("tape-stop: the moment dies / something fails", ["fail", "awkward"], True, -16.0, max_len=1.0),
    "chime_sparkle": _r("rising bell sparkle for a sweet / wholesome beat", ["win", "cute"], True, -16.0, max_len=1.6, tail=0.3),
    "comic_stab": _r("short brassy chord stab on an absurd punchline or reveal", ["punchline", "emphasis"], True, -14.0, max_len=1.2, tail=0.2),
}

# fallbacks when a role has no recording: policy still applies
COMEDY_ROLES = {r for r, i in ROLE_INFO.items() if i["comedy"]}
PRE_ROLES = {r for r, i in ROLE_INFO.items() if i["pre"]}


def level_offset(role: str, default: float = -16.0) -> float:
    return ROLE_INFO.get(role, {}).get("offset_db", default)


def is_comedy(role: str) -> bool:
    return role in COMEDY_ROLES


def roles_for_vibe(vibe: str) -> list[str]:
    vibe = str(vibe).lower().strip()
    return [r for r, i in ROLE_INFO.items() if vibe in i["vibes"]]


# ---- catalogue -----------------------------------------------------------------------------------------------------
_CAT_CACHE: dict = {}


CATALOG_V2_PATH = ASSETS / "sfx_catalog_v2.json"
AUTO_BLOCKED = ("retired", "qa_failed")


def catalog_version() -> int:
    """2 when load_catalog() reads assets/sfx_catalog_v2.json (default when the file exists), 1 otherwise.  Env CLIPPER_SFX_CATALOG=v1 forces the old file."""
    import os
    if os.environ.get("CLIPPER_SFX_CATALOG", "").strip().lower() == "v1" or CATALOG_PATH != _V1_DEFAULT:    # a redirected v1 path (tests, a scratch library) stays v1
        return 1
    return 2 if CATALOG_V2_PATH.is_file() else 1


def auto_ok(e: dict, fkey: str | None = None, snap: dict | None = None) -> bool:
    """True when the automatic picker may use this catalogue entry: its (effective) status is not retired / qa_failed and it is not a thumbs-down.  An entry the
    user or a saved draft pins by name is resolved elsewhere (sfx_edit.resolve_variant) and never goes through this filter."""
    st = str(e.get("status") or "active")
    p = (prefs_items() if snap is None else snap).get(fkey or e.get("file") or "")
    if p:
        if p.get("retired") is True or int(p.get("rating") or 0) == -1:
            return False
        if p.get("retired") is False and st != "qa_failed":
            st = "active"
    return st not in AUTO_BLOCKED


def prefs_items() -> dict:
    """{sfx_id: {rating, favorite, retired}} of the listening page (sfx_prefs.snapshot), {} when there is no DB / no table: no preferences = neutral."""
    try:
        import sfx_prefs as _P
        return _P.snapshot().get("items") or {}
    except Exception:  # noqa: BLE001
        return {}


def prefs_version() -> int:
    try:
        import sfx_prefs as _P
        return int(_P.snapshot().get("version") or 0)
    except Exception:  # noqa: BLE001
        return 0


def pref_weight(fkey: str, snap: dict | None = None) -> float:
    """weight of a catalogue file for the automatic pick: 0 retired / thumbs-down, 3.0 favourite, 1.5 thumbs-up, else 1.0 (same numbers as sfx_prefs.weight)."""
    p = (prefs_items() if snap is None else snap).get(fkey)
    if not p:
        return 1.0
    if p.get("retired") is True or int(p.get("rating") or 0) == -1:
        return 0.0
    if p.get("favorite"):
        return 3.0
    return 1.5 if int(p.get("rating") or 0) == 1 else 1.0


def load_catalog(path: Path | None = None, refresh: bool = False) -> dict:
    """{"files": {key: entry}, ...}; key = path relative to assets/ (e.g. 'sfx_real/rimshot_01.wav').  path None = the v2 catalogue when it exists (P2: status,
    norm_file, beat_roles, own synthesis), else the v1 file; an explicit path is read as it is."""
    if path is None:
        path = CATALOG_V2_PATH if catalog_version() == 2 else CATALOG_PATH
    path = Path(path)
    key = str(path)
    if refresh or key not in _CAT_CACHE:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            files = {e["file"]: e for e in raw.get("files", [])}
        except Exception:
            raw, files = {}, {}
        _CAT_CACHE[key] = {"raw": raw, "files": files}
    return _CAT_CACHE[key]


def class_allowed(cls: str, allow_meme: bool, allow_attrib: bool) -> bool:
    return cls == "cc0" or (cls == "permissive" and allow_attrib) or (cls == "unverified-meme" and allow_meme)


def is_synth(e: dict) -> bool:
    """own synthesis from sfx_synth.py (assets/sfx_synth/*): the source of roles that have no recording, a fallback for the others."""
    return str(e.get("file", "")).startswith("sfx_synth/")


def entries(role: str | None = None, allow_meme=False, allow_attrib=False, vibe: str | None = None) -> list[dict]:
    """catalogue entries the AUTOMATIC picker may use under the licence flags: not retired / qa_failed / thumbs-down (auto_ok), and own synthesis only for a role that
    has no other usable recording (so a catalogue without synth entries, or a role with recordings, behaves exactly as before)."""
    ok, synth = [], []
    snap = prefs_items()
    for fk, e in load_catalog()["files"].items():
        if role and e["role"] != role:
            continue
        if not class_allowed(e.get("licence_class", "cc0"), allow_meme, allow_attrib):
            continue
        if vibe and vibe not in e.get("vibes", []):
            continue
        if not auto_ok(e, fk, snap):
            continue
        (synth if is_synth(e) else ok).append(e)
    if not synth:
        return ok
    have = {e["role"] for fk, e in load_catalog()["files"].items() if not is_synth(e) and class_allowed(e.get("licence_class", "cc0"), allow_meme, allow_attrib)
            and auto_ok(e, fk, snap)}
    return ok + [e for e in synth if e["role"] not in have]


def available_roles(allow_meme=False, allow_attrib=False) -> dict:
    """role -> number of usable variants under these flags."""
    res: dict = {}
    for e in entries(allow_meme=allow_meme, allow_attrib=allow_attrib):
        res[e["role"]] = res.get(e["role"], 0) + 1
    try:                                              # P3: the user's own sounds (sfx_user_lib): licence-clear ones, 'unknown' only with allow_meme (preview)
        import sfx_user_lib as _UL
        for r, n in _UL.available_counts(allow_meme).items():
            res[r] = res.get(r, 0) + n
    except Exception:  # noqa: BLE001
        pass
    return res


def all_kinds() -> list[str]:
    """every role name accepted as an edit_plan sfx `kind` (the catalogue roles, regardless of flags)."""
    return sorted(set(ROLE_INFO) | {e["role"] for e in load_catalog()["files"].values()})


def prompt_role_list(allow_meme=False, allow_attrib=False, only: set | None = None) -> str:
    """one line per role that is actually usable with these flags: `name [vibes] meaning (n variants)`."""
    avail = available_roles(allow_meme, allow_attrib)
    lines = []
    for role, n in sorted(avail.items(), key=lambda kv: kv[0]):
        info = ROLE_INFO.get(role)
        if not info or info.get("user") or role in ("sticker_pop", "punch_hit", "ding_pos", "whoosh", "button_click") or (only is not None and role not in only):
            continue
        tag = " COMEDY-STING" if info["comedy"] else ""
        lines.append(f'- {role} [{", ".join(info["vibes"])}]{tag}: {info["meaning"]} ({n} variants)')
    return "\n".join(lines)


# ---- licences (TUNTAS2): viral meme sounds can trigger Content ID, so an UPLOADABLE render only uses roles that have a CC0 recording --------------
def licence_clear(role: str) -> bool:
    """True when the role has at least one CC0 file in the catalogue (usable in an upload render with allow_meme=False)."""
    if any(e.get("licence_class", "cc0") == "cc0" for e in entries(role=role, allow_meme=False, allow_attrib=False)) or role in ("comic_boing", "riser_short"):
        return True
    try:                                              # P3: a user sound is clear when its licence is (own_work / cc0 / licensed, or cc_by with an attribution text)
        import sfx_user_lib as _UL
        return _UL.role_licence_clear(role)
    except Exception:  # noqa: BLE001
        return False


def pick_beat_role(beat: str, beat_map: dict | None, allow_meme: bool = False, allow_attrib: bool = False, seed=None, exclude=()) -> str | None:
    """first role of beat_map[beat] that has a usable recording under the licence flags; None = no sound for this beat.
    P3: the user's own sounds tagged for this beat type (sfx_user_lib) join the candidates.  Weights: the template's first usable role BUILTIN_WEIGHT (1), a user
    sound USER_WEIGHT (1), a favourite FAVORITE_WEIGHT (3); the draw is seeded (`seed`, e.g. the clip range + beat time) so a re-render repeats it.  Without `seed`
    (legacy callers) or without any matching user sound the answer is exactly the old one.  `exclude` = user roles already used in this clip (not drawn twice).
    A beat the template lists with NO role stays silent (the user sounds do not revive it)."""
    avail = available_roles(allow_meme=allow_meme, allow_attrib=allow_attrib)
    bm = beat_map or DEFAULT_BEAT_MAP
    listed = bm.get(str(beat), [])
    builtin = next((r for r in listed if r in avail), None)
    if not listed or seed is None:
        return builtin
    try:
        import sfx_user_lib as _UL
        users = _UL.director_candidates(str(beat), allow_meme, exclude)
        if not users:
            return builtin
        return _UL.weighted_choice(([(builtin, _UL.BUILTIN_WEIGHT)] if builtin else []) + users, seed)
    except Exception:  # noqa: BLE001
        return builtin


def user_role_ok(role: str) -> bool:
    """True for a user sound the Director may place although the template has an `allowed_roles` list (it has beats and is not flagged dramatic)."""
    try:
        import sfx_user_lib as _UL
        return _UL.bypass_allowlist(role)
    except Exception:  # noqa: BLE001
        return False


# ---- P3: the user's own sounds become roles (sfx_user_lib registers them in ROLE_INFO / category sets; idempotent, a broken library never blocks the import) -----
try:
    import sfx_user_lib as _UL0
    _UL0.sync_roles()
except Exception:  # noqa: BLE001
    pass
