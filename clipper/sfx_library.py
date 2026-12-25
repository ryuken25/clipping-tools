"""Procedurally synthesized, original sound-effect templates for Clipping Tools."""
from __future__ import annotations

import math
import random
import struct
import wave
from pathlib import Path


SAMPLE_RATE = 48_000
LIBRARY = [
    {"id": "soft_pop", "name": "Soft pop", "duration": 0.28, "use": "Light emphasis on a reveal or word."},
    {"id": "whoosh", "name": "Whoosh", "duration": 0.72, "use": "Short transition or shift in the story."},
    {"id": "ding", "name": "Warm ding", "duration": 0.85, "use": "A clear but gentle payoff accent."},
    {"id": "cash_chime", "name": "Cash chime", "duration": 0.68, "use": "A short, soft payment-arrival chime for a Super Chat or donation card."},
    {"id": "impact", "name": "Low impact", "duration": 0.48, "use": "A restrained hit for a strong beat."},
    {"id": "sparkle", "name": "Sparkle", "duration": 0.76, "use": "A playful, bright reaction."},
    {"id": "riser", "name": "Short riser", "duration": 1.05, "use": "Build anticipation before a punchline."},
    {"id": "click", "name": "Click", "duration": 0.12, "use": "A tiny punctuation sound."},
    {"id": "swoosh", "name": "Swoosh", "duration": 0.22, "use": "Very short air swish on a punch-in zoom or jump cut."},
    {"id": "pop", "name": "Sticker pop", "duration": 0.14, "use": "Tiny bubble pop when a sticker appears."},
    {"id": "tape_stop", "name": "Tape stop", "duration": 0.43, "use": "A quick comedic stop or reversal."},
]


def _envelope(t: float, duration: float, attack: float = 0.008, decay: float = 4.0) -> float:
    if t < attack:
        return max(0.0, t / max(attack, 1e-6))
    return math.exp(-decay * (t - attack) / max(duration, 1e-6))


def _sample(effect: str, t: float, duration: float, rng: random.Random, state: dict) -> float:
    phase = 2 * math.pi
    noise = rng.uniform(-1.0, 1.0)
    if effect == "soft_pop":
        return 0.56 * math.sin(phase * (170 * t - 55 * t * t)) * _envelope(t, duration, decay=9) + 0.08 * noise * _envelope(t, duration, decay=16)
    if effect == "whoosh":
        state["noise"] = state.get("noise", 0.0) * 0.78 + noise * 0.22
        envelope = math.sin(math.pi * min(0.999, max(0.0, t / duration))) ** 1.5
        return state["noise"] * envelope * 0.72
    if effect == "ding":
        return sum(0.24 * math.sin(phase * hz * t) * math.exp(-decay * t) for hz, decay in ((880, 4.2), (1320, 5.3), (1760, 6.2)))
    if effect == "cash_chime":
        value = 0.0
        for delay, hz in ((0.00, 987.77), (0.13, 1318.51), (0.29, 1760.00)):
            elapsed = t - delay
            if elapsed >= 0:
                envelope = math.exp(-8.5 * elapsed) * min(1.0, elapsed / 0.006)
                value += (0.24 * math.sin(phase * hz * elapsed)
                          + 0.08 * math.sin(phase * hz * 2.76 * elapsed)) * envelope
        value += 0.07 * noise * math.exp(-82 * t)
        return value
    if effect == "impact":
        return 0.72 * math.sin(phase * (105 * t - 80 * t * t)) * _envelope(t, duration, decay=11) + 0.18 * noise * math.exp(-32 * t)
    if effect == "sparkle":
        value = 0.0
        for delay, hz in ((0.00, 1480), (0.13, 1860), (0.27, 2217), (0.41, 1661)):
            if t >= delay:
                value += 0.29 * math.sin(phase * hz * (t - delay)) * math.exp(-9 * (t - delay))
        return value
    if effect == "riser":
        sweep = 160 + 580 * (t / duration) ** 1.4
        state["noise"] = state.get("noise", 0.0) * 0.88 + noise * 0.12
        return 0.24 * (t / duration) * math.sin(phase * sweep * t) + 0.17 * state["noise"] * (t / duration)
    if effect == "swoosh":
        state["noise"] = state.get("noise", 0.0) * 0.55 + noise * 0.45
        x = min(0.999, max(0.0, t / duration))
        return state["noise"] * (math.sin(math.pi * x) ** 2) * 0.85 * (0.35 + 0.65 * x)
    if effect == "pop":
        return 0.7 * math.sin(phase * (380 * t + 1500 * t * t)) * _envelope(t, duration, attack=0.002, decay=10) + 0.05 * noise * math.exp(-60 * t)
    if effect == "click":
        return 0.75 * noise * math.exp(-72 * t)
    if effect == "tape_stop":
        return 0.55 * math.sin(phase * (240 * t - 235 * t * t)) * _envelope(t, duration, decay=5) + 0.10 * noise * math.exp(-12 * t)
    return 0.0


def ensure_library(directory: Path) -> dict[str, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    result = {}
    for effect in LIBRARY:
        dest = directory / f"{effect['id']}.wav"
        if not dest.exists():
            duration = float(effect["duration"])
            rng = random.Random(effect["id"])
            state = {}
            frames = bytearray()
            for index in range(round(duration * SAMPLE_RATE)):
                t = index / SAMPLE_RATE
                value = _sample(effect["id"], t, duration, rng, state)
                value = max(-0.80, min(0.80, value))
                packed = struct.pack("<h", round(value * 32767))
                frames.extend(packed + packed)
            with wave.open(str(dest), "wb") as wav:
                wav.setnchannels(2)
                wav.setsampwidth(2)
                wav.setframerate(SAMPLE_RATE)
                wav.writeframes(frames)
        result[effect["id"]] = dest
    return result


def public_library() -> list[dict]:
    return [dict(item, license="Original procedural sound; no third-party recording.") for item in LIBRARY]


# ===========================================================================
# REAL-SAMPLE ENGINE (sfx_engine = "real").  The procedural LIBRARY above is
# kept untouched for sfx_engine = "procedural" and for the dashboard (app.py).
# Samples: assets/sfx_real/<role>_<nn>.wav (CC0, see LICENSES.md, manifest.json).
# ===========================================================================
import zlib as _zlib

REAL_DIR = Path(__file__).resolve().parent / "assets" / "sfx_real"
# level below the speech reference (P95 of the 50 ms RMS of the dialogue), dB
ROLE_OFFSET_DB = {"sticker_pop": -16.0, "punch_hit": -14.0, "ding_pos": -16.0, "comic_boing": -16.0,
                  "whoosh": -18.0, "riser_short": -18.0}
# punchline hit > sticker pop > zoom whoosh > cut whoosh
KIND_PRIORITY = {"punch": 4, "sticker": 3, "ding": 3, "comic": 3, "zoom": 2, "riser": 2, "cut": 1}
KIND_ROLE = {"punch": "punch_hit", "sticker": "sticker_pop", "ding": "ding_pos", "comic": "comic_boing",
             "zoom": "whoosh", "cut": "whoosh", "riser": "riser_short"}
LEGACY_KIND = {"pop": "sticker", "soft_pop": "sticker", "click": "sticker", "swoosh": "zoom", "whoosh": "zoom",
               "impact": "punch", "ding": "ding", "sparkle": "ding", "cash_chime": "ding", "tape_stop": "comic",
               "riser": "riser", "punch": "punch", "boing": "comic"}   # NOTE: pipeline maps plan kind "boing" to the catalogue role "boing" when it has recordings (fallback: this procedural comic boing)
# ---- vibe catalogue extension (additive; see sfx_vibes.py, assets/sfx_catalog.json) --------------------------------
import sfx_vibes as _V
import sfx_mix as _SM
POLICY = _V.POLICY      # {"allow_meme": False, "allow_attrib": False, "serious": False}: process-wide defaults, set per clip by the caller
KIND_ROLE["riser"] = "riser"                    # catalogue riser (ends at the event time); procedural fallback if no recording
ROLE_OFFSET_DB["riser"] = -18.0
for _role in _V.ROLE_INFO:                      # every catalogue role is a valid edit_plan sfx `kind`
    LEGACY_KIND.setdefault(_role, _role)
    ROLE_OFFSET_DB.setdefault(_role, _V.level_offset(_role))
    KIND_PRIORITY.setdefault(_role, 5 if _V.is_comedy(_role) else (2 if _role in _V.PRE_ROLES else 3))
KIND_PRIORITY["riser"] = 2
MIN_GAP = 0.40          # s between any two SFX starts
MAX_PER_SEC = 1 / 2.5   # average density cap
_BANK_CACHE: dict = {}


def _np():
    import numpy as np
    return np


def _rms50_max_db(x) -> float:
    np = _np()
    w = 2400
    if len(x) < w:
        return float(20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9))
    c = np.cumsum(np.concatenate([[0.0], x ** 2]))
    hi = c[w::480]
    lo = c[: len(hi) * 480: 480][: len(hi)]
    r = np.sqrt((hi - lo) / w)
    return float(20 * np.log10(r.max() + 1e-9))


def _proc_riser(rng, sr=SAMPLE_RATE):
    """layered fallback: band-swept noise + gliding tone with a rising envelope (not a plain sine)."""
    np = _np()
    from scipy.signal import butter, sosfilt
    n = int(0.7 * sr); t = np.arange(n) / sr; x = np.zeros(n)
    noise = rng.standard_normal(n); chunk = n // 28
    for i in range(28):
        a, b = i * chunk, ((i + 1) * chunk if i < 27 else n)
        fc = 300 + 5200 * (i / 27) ** 2
        sos = butter(2, [fc * 0.7, min(fc * 1.4, 20000)], "bp", fs=sr, output="sos")
        x[a:b] = sosfilt(sos, noise[a:b])
    x /= np.abs(x).max() + 1e-9
    tone = np.sin(2 * np.pi * np.cumsum(300 * (1 + 2.0 * (t / 0.7) ** 1.5)) / sr) * 0.35
    env = (t / 0.7) ** 1.6 * np.minimum(1.0, (0.7 - t) / 0.03)
    return (x * 0.8 + tone) * env


def _proc_boing(rng, sr=SAMPLE_RATE):
    np = _np()
    n = int(0.45 * sr); t = np.arange(n) / sr
    f = (260 + rng.uniform(-30, 30)) * (1 + 0.55 * np.exp(-t * 7) * np.sin(2 * np.pi * 11 * t + 0.6))
    ph = 2 * np.pi * np.cumsum(f) / sr
    x = (np.sin(ph) + 0.35 * np.sin(2 * ph) + 0.15 * np.sin(3 * ph)) * np.exp(-t * 7.5) * np.minimum(1, t / 0.004)
    return x * 0.7


_NAME_KEY: dict = {}      # bank name -> catalogue file key ('pack/x.wav' -> 'sfx_user/pack/x.wav'), filled by load_real_bank
_NAME_WEIGHT: dict = {}   # bank name -> weight of the automatic pick (listening-page favourites 3.0, thumbs-up 1.5, neutral 1.0), filled by load_real_bank


def bank_name(fkey: str) -> str:
    """name a catalogue file has in the bank: 'boing_01.wav' (sfx_real), 'pack/x.wav' (sfx_user/pack), 'synth/x.wav' (sfx_synth)."""
    n = Path(fkey).name
    return n if fkey.startswith("sfx_real/") else ("synth/" + n if fkey.startswith("sfx_synth/") else "pack/" + n)


def _cat_stamp() -> tuple:
    """(catalogue version, mtime) of the catalogue file the loader reads: a rebuilt catalogue refreshes the cached bank."""
    try:
        p = _V.CATALOG_V2_PATH if _V.catalog_version() == 2 else _V.CATALOG_PATH
        return (_V.catalog_version(), p.stat().st_mtime_ns)
    except OSError:
        return (0, 0)


def load_real_bank(directory=None, allow_meme=None, allow_attrib=None, include_blocked: bool = False) -> dict:
    """role -> [(file name, mono float64 array @48k)].  Empty dict if the library is missing.
    directory=None: use the catalogue (assets/sfx_catalog_v2.json when it exists, else sfx_catalog.json; sfx_real/ + sfx_user/pack/ + sfx_synth/), keeping only licence classes allowed by the flags
    (default: CC0 only; allow_meme adds the unverified-meme pack, allow_attrib adds CC-BY files).  Pack file names are 'pack/<role>_nn.wav', own synthesis 'synth/<kind>_<seed>.wav'.
    The normalised copy (`norm_file`) is read when the entry has one.  Entries that are retired / qa_failed / thumbs-down are NOT in the bank, and own synthesis only
    fills a role that has no other usable recording (include_blocked=True = the editor's bank: everything, so a recording a saved draft pinned still resolves).
    An explicit directory keeps the old behaviour (plain glob, no class filtering)."""
    allow_meme = POLICY["allow_meme"] if allow_meme is None else bool(allow_meme)
    allow_attrib = POLICY["allow_attrib"] if allow_attrib is None else bool(allow_attrib)
    use_cat = directory is None and bool(_V.load_catalog()["files"])
    directory = Path(directory or REAL_DIR)
    key = (str(directory), use_cat, allow_meme, allow_attrib, _user_stamp() if use_cat else 0, _cat_stamp() if use_cat else 0,
           (_V.prefs_version() if not include_blocked else -1) if use_cat else 0, bool(include_blocked))
    if key in _BANK_CACHE:
        return _BANK_CACHE[key]
    bank: dict = {}
    try:
        import soundfile as sf
        if use_cat:
            snap = _V.prefs_items()
            if include_blocked:
                use = [(fk, e) for fk, e in sorted(_V.load_catalog()["files"].items()) if _V.class_allowed(e.get("licence_class", "cc0"), allow_meme, allow_attrib)]
            else:
                keep = {id(e) for e in _V.entries(allow_meme=allow_meme, allow_attrib=allow_attrib)}
                use = [(fk, e) for fk, e in sorted(_V.load_catalog()["files"].items()) if id(e) in keep]
            for fkey, e in use:
                f = _V.ASSETS / fkey
                nf = e.get("norm_file")
                if nf and (_V.ASSETS / nf).is_file():           # the normalised copy (onset <= 5 ms, TP <= -1 dBTP), the name stays the original's
                    f = _V.ASSETS / nf
                if not f.is_file():
                    continue
                x, sr = sf.read(str(f), dtype="float64", always_2d=True)
                if sr == SAMPLE_RATE:
                    name = bank_name(fkey)
                    bank.setdefault(e["role"], []).append((name, x.mean(axis=1)))
                    _NAME_KEY[name] = fkey
                    _NAME_WEIGHT[name] = _V.pref_weight(fkey, snap)
            try:                                   # P3: the user's own sounds (assets/sfx_user/u_<hash>.wav): licence-clear always, 'unknown' only with allow_meme (preview)
                import sfx_user_lib as _UL
                for urole, uname, ux in _UL.bank_items(allow_meme=allow_meme):
                    bank.setdefault(urole, []).append((uname, ux))
            except Exception:  # noqa: BLE001
                pass
        else:
            for f in sorted(directory.glob("*_[0-9][0-9].wav")):
                role = f.stem.rsplit("_", 1)[0]
                x, sr = sf.read(str(f), dtype="float64", always_2d=True)
                if sr == SAMPLE_RATE:
                    bank.setdefault(role, []).append((f.name, x.mean(axis=1)))
    except Exception:
        bank = {}
    _BANK_CACHE[key] = bank
    return bank


def _user_stamp() -> int:
    try:
        import sfx_user_lib as _UL
        return _UL.version()
    except Exception:  # noqa: BLE001
        return 0


def file_meta(name: str) -> dict:
    """catalogue entry for a bank file name ('whoosh_01.wav', 'pack/rimshot_01.wav' or the user's 'user/u_<hash>.wav'); {} if unknown."""
    if name.startswith("user/"):
        try:
            import sfx_user_lib as _UL
            return _UL.file_meta(name)
        except Exception:  # noqa: BLE001
            return {}
    fkey = ("sfx_user/" + name) if name.startswith("pack/") else ("sfx_synth/" + name[6:] if name.startswith("synth/") else "sfx_real/" + name)
    return _V.load_catalog()["files"].get(fkey, {})


class SfxPicker:
    """Random variant per hit, never the same variant twice in a row for a role; seeded for reproducibility."""

    def __init__(self, bank: dict, seed):
        self.bank, self.rng, self.last = bank, random.Random(seed), {}

    def pick(self, role):
        return pick(role, self.rng, self.bank, self.last)


def pick(role: str, rng, bank: dict | None = None, last: dict | None = None, vibe: str | None = None, used: set | None = None):
    """pick(role, rng) -> (variant name, mono samples).  `last` remembers the previous variant per role.
    Roles without recordings (riser_short, comic_boing, riser) use the layered procedural fallback.
    vibe: prefer files tagged with this vibe.  used: set of file names already used in this clip (comedy roles: no repeats; None = repeats allowed)."""
    bank = load_real_bank() if bank is None else bank
    last = {} if last is None else last
    options = bank.get(role) or []
    if not options:
        gen = {"riser_short": _proc_riser, "riser": _proc_riser, "comic_boing": _proc_boing}.get(role)
        if gen is None:
            return None, None
        return f"{role}_procedural", gen(_np().random.default_rng(rng.randrange(1 << 30)))
    pool = [o for o in options if o[0] != last.get(role)] or options
    if used is not None:                 # never repeat the same file within a clip (comedy stings)
        pool = [o for o in options if o[0] not in used and o[0] != last.get(role)] or [o for o in options if o[0] not in used]
        if not pool:
            return None, None
    if vibe:                             # prefer variants tagged with the vibe
        tagged = [o for o in pool if vibe in (file_meta(o[0]).get("vibes") or [])]
        pool = tagged or pool
    ws = [float(_NAME_WEIGHT.get(o[0], 1.0)) for o in pool]
    if any(w != 1.0 for w in ws) and sum(w for w in ws if w > 0) > 0:      # P2: favourites / thumbs-up of the listening page weigh more; all 1.0 = rng.choice, the old draw exactly
        choice = rng.choices(pool, weights=[max(0.0, w) for w in ws])[0]
    else:
        choice = rng.choice(pool)
    last[role] = choice[0]
    if used is not None:
        used.add(choice[0])
    return choice


def seed_for(name: str) -> int:
    return _zlib.crc32(str(name).encode("utf-8"))


def pause_beats(env_db, ref: float, anchor: float, radius: float, thr_db: float = 14.0, min_len_s: float = 0.08) -> list:
    """Centres (s) of speech pauses within +-radius of `anchor`: runs >= min_len_s where the 50 ms dialogue RMS (100 Hz track `env_db`)
    sits `thr_db` below the speech reference `ref`.  A pause is a word gap or a sentence end; sorted by distance to the anchor."""
    if env_db is None or len(env_db) == 0:
        return []
    np = _np()
    a = max(0, int((anchor - radius) * 100))
    b = min(len(env_db), int((anchor + radius) * 100) + 1)
    seg = np.asarray(env_db[a:b]) < (ref - thr_db)
    out, i, n = [], 0, len(seg)
    need = max(1, int(round(min_len_s * 100)))
    while i < n:
        if seg[i]:
            j = i
            while j < n and seg[j]:
                j += 1
            if j - i >= need:
                out.append(((a + (i + j) / 2.0) / 100.0))
            i = j
        else:
            i += 1
    return sorted(out, key=lambda t: abs(t - anchor))


def plan_events(events: list, duration: float, rng, serious: bool = False, avail=None, policy: dict | None = None,
                env_db=None, ref: float | None = None) -> tuple:
    """Spacing, density and priorities.  events: [{t, kind, side?, pinned?}] with kind in KIND_PRIORITY / a vibe role.
    Whooshes get an anticipation lead of 40-80 ms (their start precedes the picture event).
    policy: the template's `sfx` block (min_gap_s per category, density, snap_s ...); None = LEGACY rules ("two comedy stings within 6 s",
    max 2 comedy stings per clip) for callers that predate the templates (remix_sfx, previews).
    PINNED events (user / --sfx-json / editor / template end_sting) are exempt from every spacing, density and cap rule and are never moved
    or dropped here (only a role without any sample can fail, and that is reported).  A non-pinned event that collides is first slid to the
    nearest speech pause within +-snap_s (needs env_db + ref), and only dropped when no such pause fits.
    Returns (accepted sorted by start, dropped with reason)."""
    legacy = policy is None
    pol = _V.resolve_policy(policy)
    cand = []
    for e in events:
        kind = e.get("kind")
        if kind not in KIND_PRIORITY and kind not in _V.ROLE_INFO:
            continue
        lead = rng.uniform(0.04, 0.08) if kind in ("zoom", "cut") else 0.0
        start = max(0.0, float(e["t"]) - lead)
        if start > duration - 0.05:
            continue
        cand.append({**e, "anchor": float(e["t"]), "lead": lead, "start": start, "prio": KIND_PRIORITY.get(kind, 3), "pinned": bool(e.get("pinned"))})
    cap_hard = max(1, int(duration * MAX_PER_SEC))
    cap_density = _V.density_cap(pol["density"], duration)
    gap_cat = pol["min_gap_s"]
    comedy_cross = min(gap_cat["sting"], gap_cat["meme"])

    def role_of(c):
        return KIND_ROLE.get(c["kind"], c["kind"])

    def conflict(c, accepted):
        """(reason, snappable) or None."""
        cat = _V.category_of(role_of(c))
        comedy = _V.is_comedy(role_of(c))
        n_np = sum(1 for a in accepted if not a.get("pinned"))
        if legacy:
            if comedy and sum(1 for a in accepted if _V.is_comedy(role_of(a))) >= _V.MEME_MAX_PER_CLIP:
                return f"comedy-sting cap ({_V.MEME_MAX_PER_CLIP} per clip)", False
            if comedy and any(_V.is_comedy(role_of(a)) and abs(c["anchor"] - a["anchor"]) < _V.MEME_MIN_GAP_S for a in accepted):
                return f"two comedy stings within {_V.MEME_MIN_GAP_S:.0f} s", True
        else:
            if n_np >= cap_density:
                return f"density cap ({cap_density} events per {duration:.1f}s at density {pol['density']})", False
            for a in accepted:
                acat = _V.category_of(role_of(a))
                need = gap_cat[cat] if acat == cat else (comedy_cross if (comedy and _V.is_comedy(role_of(a))) else 0.0)
                if need and abs(c["anchor"] - a["anchor"]) < need:
                    return f"{cat} gap < {need:g} s (vs {a['kind']} at {a['anchor']:.1f}s)", True
        if any(abs(c["start"] - a["start"]) < MIN_GAP + 0.02 for a in accepted):
            return "within 400 ms of a higher-priority SFX", True
        if len(accepted) >= cap_hard:
            return f"density cap ({cap_hard} per {duration:.1f}s)", False
        return None

    accepted, dropped = [], []
    for c in sorted(cand, key=lambda c: (not c["pinned"], -c["prio"], c["start"])):
        role_ = role_of(c)
        comedy = _V.is_comedy(role_)
        if avail is not None and role_ not in avail and role_ not in ("riser", "riser_short", "comic_boing"):
            dropped.append({**c, "why": f"no usable samples for {role_} (licence class not enabled or role missing)"})
            continue
        if c["pinned"]:
            accepted.append(c)                       # pinned: no spacing, density, serious-topic or cap rule applies
            continue
        if comedy and serious:
            dropped.append({**c, "why": "serious topic: no comedy stings"})
            continue
        why = conflict(c, accepted)
        if why is None:
            accepted.append(c)
            continue
        reason, snappable = why
        if snappable and env_db is not None and ref is not None and not legacy:
            moved = False
            for beat in pause_beats(env_db, ref, c["anchor"], float(pol["snap_s"])):
                if abs(beat - c["anchor"]) < 0.05:
                    continue
                c2 = dict(c, anchor=beat, start=max(0.0, beat - c["lead"]), snapped_from=c["anchor"])
                if c2["start"] > duration - 0.05:
                    continue
                if conflict(c2, accepted) is None:
                    accepted.append(c2)
                    moved = True
                    break
            if moved:
                continue
            reason += f"; no free speech pause within {pol['snap_s']:g} s"
        dropped.append({**c, "why": reason})
    return sorted(accepted, key=lambda c: c["start"]), dropped


def dialogue_env(dialogue):
    """100 Hz 50 ms-RMS envelope (dBFS) and the speech reference (P95 of active frames)."""
    np = _np()
    d = np.asarray(dialogue, dtype=np.float64)
    if d.ndim > 1:
        d = d.mean(axis=1)
    w = 2400
    c = np.cumsum(np.concatenate([[0.0], d ** 2]))
    centers = np.arange(0, len(d), 480)
    lo = np.clip(centers - w // 2, 0, len(d)); hi = np.clip(centers + w // 2, 0, len(d))
    rms = np.sqrt((c[hi] - c[lo]) / np.maximum(hi - lo, 1))
    db = 20 * np.log10(rms + 1e-9)
    active = db[db > db.max() - 40]
    ref = float(np.percentile(active, 95)) if len(active) else -20.0
    return db, ref


def _pan_gains(p):
    np = _np()
    a = (np.clip(p, -1, 1) + 1) * np.pi / 4
    return np.cos(a) * np.sqrt(2), np.sin(a) * np.sqrt(2)


def _legacy_sample(kind: str):
    """procedural engine: the original synthesized template for this event kind (fixed shape, no variety)."""
    np = _np()
    eff = {"sticker": "pop", "zoom": "swoosh", "cut": "swoosh", "punch": "impact", "ding": "ding", "comic": "tape_stop", "riser": "riser"}[kind]
    item = next(i for i in LIBRARY if i["id"] == eff)
    d = float(item["duration"]); r = random.Random(eff); st = {}
    x = np.array([_sample(eff, i / SAMPLE_RATE, d, r, st) for i in range(round(d * SAMPLE_RATE))])
    return eff, np.clip(x, -0.8, 0.8)


GAP_FLOOR_LU = 0.0          # an event in a dialogue gap is levelled against (speech reference - 2 LU), not against the near-silent gap itself
CAP_OVER_LU = {"sting": -2.0, "meme": -2.0, "whoosh": -5.0, "ambient": -8.0}   # the audibility floor may raise an event up to this far above the dialogue around it
REPICK_MARGIN_DB = 0.2     # a pick whose predicted lift is under the gate's requirement + this is re-drawn (render_stem)
REPICK_TRIES = 6
SFX_PEAK_DB = -1.5          # sample peak of a placed event (dBFS in the stem)


def lu_level(x, start: float, n: int, sr: int, dlg_cum, speech_lu, level_lu, cat: str, pinned: bool, pol: dict, g_h: float = 0.0) -> tuple:
    """The LU-mode level rule of one event (extracted from render_stem, behaviour unchanged): -> (gain_db, info_lu).
    x = the event sample (mono float64), start = its start on the output timeline (s), n = length of the output in samples, dlg_cum = loudness_tools.power_cumsum of the
    K-weighted dialogue (None = no dialogue), speech_lu = speech reference LUFS, level_lu = the event's own LU relative to the dialogue (None = the policy's per-category
    level), pol = sfx_vibes.resolve_policy(...), g_h = the humanise gain.  info_lu carries pred_diff_db = predicted lift (dB) of the event over the dialogue around it."""
    np = _np()
    import loudness_tools as LT
    # P2 (B): the level is set on the SAME window the QA gate judges ([start, start + win] of the dialogue, win = clamp(sound length, 0.25, 0.8) s) and the sound is
    # measured over that window too (zero-padded when shorter).  Over speech: target = dialogue of the window + level_lu[cat] (never above it); in a gap (window more
    # than 15 LU under the speech reference): target = speech reference + level_gap_lu[cat].
    win = min(0.8, max(0.25, len(x) / sr))
    s_lu = LT.window_lufs_of(x, win, sr)
    in_gap = False
    if dlg_cum is not None:
        d_local = LT.window_lufs(dlg_cum, start, start + win, sr)
        in_gap = d_local < speech_lu - LT.GAP_BELOW_SPEECH_LU
        base = speech_lu - GAP_FLOOR_LU if in_gap else d_local
    else:
        d_local, base = None, -23.0
    if level_lu is not None:                                  # an editor event carries its own LU (never above the dialogue)
        rel_lu = min(0.0, float(level_lu))
    elif in_gap:
        rel_lu = float(pol["level_gap_lu"][cat])
    else:
        rel_lu = float(pol["level_lu"][cat])
    target = base + (rel_lu if in_gap else min(rel_lu, 0.0))
    gain_db = target - s_lu + g_h
    peak_limited = max(0.0, gain_db - (SFX_PEAK_DB - 20 * np.log10(np.abs(x).max() + 1e-9)))
    gain_db -= peak_limited                                   # the sample peak stays <= SFX_PEAK_DB BEFORE the lift is predicted (the report must show what is rendered)
    duck = 0.0
    pred = None
    if dlg_cum is not None:
        kx = LT.kweight(x, sr)
        nw = max(16, int(win * sr))
        s_pow = float(np.sum(kx[:nw] ** 2) / nw) if len(kx) else 1e-12      # zero-padded to the judge window, like loudness_tools.window_lufs_of (a 0.1 s click is judged over 0.25 s)
        a_, b_ = int(max(0, start) * sr), int(min(n, (start + win) * sr))
        d_pow = float((dlg_cum[min(b_, len(dlg_cum) - 1)] - dlg_cum[min(a_, len(dlg_cum) - 1)]) / max(1, b_ - a_))
        d_win_lu = LT.window_lufs(dlg_cum, start, start + win, sr)
        speech_here = d_win_lu > speech_lu - 18.0
        if speech_here and (cat in ("sting", "meme") or pinned):
            duck = float(pol["duck_db"])
        dlin = 10 ** (-duck / 10.0)
        req = float(pol["audible_db"][cat])
        s_now = s_pow * 10 ** (gain_db / 10.0)
        need = d_pow * (10 ** ((req + 0.4) / 10.0) - dlin)
        raised = 0.0
        if d_pow > 1e-10 and s_now < need and bool(pol.get("floor_raise", False)):     # TUNTAS2: off by default, the level is level_lu and nothing else; the closed loop corrects at most +3 dB
            want = 10 * np.log10(need / max(s_now, 1e-14))
            room_ = (max(base, d_win_lu) + CAP_OVER_LU[cat]) - (s_lu + gain_db)      # never louder than the cap above the dialogue around the event
            raised = float(max(0.0, min(want, room_)))
            gain_db += raised
        s_now = s_pow * 10 ** (gain_db / 10.0)
        pred = float(10 * np.log10((d_pow * dlin + s_now) / max(d_pow, 1e-12))) if d_pow > 1e-10 else 99.0
        info_lu = {"dlg_lu_local": round(d_local, 1), "dead_air": bool(d_local < speech_lu - 30.0), "base_lu": round(base, 1), "target_lu": round(target, 1), "sfx_lu": round(s_lu + gain_db, 1),
                   "raised_db": round(raised, 1), "pred_diff_db": round(min(pred, 99.0), 1), "req_diff_db": req, "win_s": round(win, 2), "in_gap": bool(in_gap),
                   "peak_limited_db": round(float(peak_limited), 1)}
    else:
        info_lu = {"base_lu": round(base, 1), "target_lu": round(target, 1)}
    gain_db = min(gain_db, SFX_PEAK_DB - 20 * np.log10(np.abs(x).max() + 1e-9))   # sample peak stays <= SFX_PEAK_DB
    info_lu["duck_db"] = duck
    return gain_db, info_lu


def audible_filter(events: list, mix, dry, *, sr: int = SAMPLE_RATE, min_lift_db: float = 1.5) -> tuple:
    """KUALITAS WP5: the closed-loop audibility rule on the FINAL render.  events = the sfx report rows (`t` = output seconds, `pinned`), mix = final mix, dry = the same
    mix without the SFX stem.  Every NON-pinned event whose lift over `dry` is under `min_lift_db` (sfx_mix.audible_gain_check) is DROPPED with the reason; a pinned
    one (user / editor) is kept but marked `audible: False` so the report never says "ok" for a sound nobody hears.
    -> (kept, dropped): copies of the rows, each with "audible", "audible_lift_db" and, for the dropped, "status": "drop", "reject": "tak_terdengar", "reject_detail"."""
    kept, dropped = [], []
    for ev in events or []:
        r = _SM.audible_gain_check(mix, dry, float(ev["t"]), sr=sr, min_lift_db=min_lift_db)
        row = {**ev, "audible": r["audible"], "audible_lift_db": r["lift_db"]}
        if r["audible"]:
            row["status"] = "ok"
            kept.append(row)
        elif ev.get("pinned"):
            row["status"] = "inaudible_pinned"
            row["audible_why"] = r["why"]
            kept.append(row)
        else:
            row.update({"status": "drop", "reject": "tak_terdengar", "reject_detail": r["why"]})
            dropped.append(row)
    return kept, dropped


def prepare_dialogue(dlg_out, sr: int = SAMPLE_RATE) -> tuple:
    """(dlg_cum, speech_lu) of a dialogue array (mono / stereo float, the no-SFX twin of the clip): the expensive part of predict_lift, computed once per clip."""
    np = _np()
    import loudness_tools as LT
    d = np.asarray(dlg_out, dtype=np.float64)
    d = d.mean(axis=1) if d.ndim > 1 else d
    if d.size == 0:
        return None, None
    return LT.power_cumsum(LT.kweight(d, sr)), LT.speech_reference_lufs(d, sr)


def predict_lift(dlg_out, t: float, sample, level_lu=None, policy: dict | None = None, *, category: str = "sting", pinned: bool = True, sr: int = SAMPLE_RATE) -> dict:
    """Pure prediction of how much an SFX placed at `t` lifts the dialogue around it (what render_stem reports as pred_diff_db), without rendering anything.
    dlg_out = the dialogue (array) or prepare_dialogue(...) (tuple, to reuse it for many events); sample = mono float64 recording; level_lu = the event's LU relative
    to the dialogue (None = the policy level of its category); policy = the template's `sfx` block.
    -> {"lift_db": float|None, "rel_lu": float|None, "gain_db", "req_db", "max_db", "status": "ok"|"low"|"high"|"unknown", "info"}.  low = below the audible floor
    (audible_db), high = above max_lift_db (the QA gate's too-loud bound).  lift_db None / status unknown = there is no dialogue to compare with."""
    np = _np()
    pol = _V.resolve_policy(policy)
    cat = category if category in pol["level_lu"] else "sting"
    dlg_cum, speech_lu = dlg_out if isinstance(dlg_out, tuple) else prepare_dialogue(dlg_out, sr)
    x = np.asarray(sample, dtype=np.float64)
    x = x.mean(axis=1) if x.ndim > 1 else x
    n = len(dlg_cum) - 1 if dlg_cum is not None else int(max(0.0, float(t)) * sr + len(x))
    gain_db, info = lu_level(x, float(t), n, sr, dlg_cum, speech_lu, level_lu, cat, bool(pinned), pol, 0.0)
    lift = info.get("pred_diff_db")
    req, mx = float(pol["audible_db"][cat]), float(pol.get("max_lift_db", 6.0))
    status = "unknown" if lift is None else "low" if lift < req else "high" if lift > mx else "ok"
    rel = None if info.get("sfx_lu") is None else round(float(info["sfx_lu"]) - float(info["base_lu"]), 1)
    return {"lift_db": lift, "rel_lu": rel, "gain_db": round(float(gain_db), 2), "req_db": req, "max_db": mx, "status": status, "info": info}


def _read_catalogue_file(e: dict):
    """mono float64 @48k of a catalogue entry (normalised copy when it has one), None when unreadable / another sample rate."""
    try:
        import soundfile as sf
        for k in ("norm_file", "file"):
            v = e.get(k)
            if v and (_V.ASSETS / v).is_file():
                x, sr = sf.read(str(_V.ASSETS / v), dtype="float64", always_2d=True)
                return x.mean(axis=1) if sr == SAMPLE_RATE else None
    except Exception:  # noqa: BLE001
        pass
    return None


def _pinned_recording(role: str, variant: str):
    """(name, samples) of a recording a draft / the editor pinned by name although the automatic pool does not hold it (retired, thumbs-down, own synthesis of a role
    that has recordings).  The catalogue entry must be of that role; None when it is unknown."""
    name = str(variant)
    fk = _NAME_KEY.get(name)
    e = _V.load_catalog()["files"].get(fk) if fk else None
    if e is None:
        for k_, e_ in _V.load_catalog()["files"].items():
            if e_.get("role") == role and bank_name(k_) == name:
                fk, e = k_, e_
                break
    if e is None or e.get("role") != role:
        return None
    x = _read_catalogue_file(e)
    return (name, x) if x is not None else None


TRANSIENT_ROLES = ("camera_shutter", "button_click", "sticker_pop")
TAIL_ROLES = ("cymbal_crash",)


def _layer_parts(bank: dict, rng, body_name: str, body_x):
    """Stack a transient + the body + a tail taken from DIFFERENT files (DESIGN_P2_sfx.md 5.4): -> {"x", "name": 'layer:<t>+<b>+<tail>', "layers": [names]} or None
    when no second layer is available.  The transient comes from the pools camera_shutter / button_click / sticker_pop (else own synthesis `pop`), the tail from
    cymbal_crash (else the reversed own `reverse_cymbal`, i.e. a cymbal decay); every file already passed the licence flags of the bank (own synthesis is cc0)."""
    np = _np()
    layers = {"body": np.asarray(body_x, dtype=np.float64)}
    names = {"body": body_name}
    tr_pool = [o for r_ in TRANSIENT_ROLES for o in (bank.get(r_) or []) if o[0] != body_name]
    if not tr_pool:
        tr_pool = _synth_pool("pop")
    if tr_pool:
        nm, xx = tr_pool[rng.randrange(len(tr_pool))]
        layers["transient"], names["transient"] = xx, nm
    tl_pool = [o for r_ in TAIL_ROLES for o in (bank.get(r_) or []) if o[0] != body_name]
    if tl_pool:
        nm, xx = tl_pool[rng.randrange(len(tl_pool))]
        layers["tail"], names["tail"] = np.asarray(xx, dtype=np.float64)[: int(0.6 * SAMPLE_RATE)], nm
    else:
        sp = _synth_pool("reverse_cymbal")
        if sp:
            nm, xx = sp[rng.randrange(len(sp))]
            layers["tail"], names["tail"] = np.asarray(xx, dtype=np.float64)[::-1][: int(0.6 * SAMPLE_RATE)].copy(), nm + "[rev]"
    if len(layers) < 2:
        return None
    x = _SM.layer_stack(layers)
    nm = "layer:" + "+".join(names[k] for k in ("transient", "body", "tail") if k in names)
    return {"x": x, "name": nm, "layers": [names[k] for k in ("transient", "body", "tail") if k in names]}


def _synth_pool(kind: str) -> list:
    """own-synthesis recordings of one sfx_synth kind: [(bank name, samples)] (cc0, never needs a licence flag)."""
    out = []
    for k_, e_ in sorted(_V.load_catalog()["files"].items()):
        if _V.is_synth(e_) and e_.get("kind") == kind and str(e_.get("status") or "active") not in _V.AUTO_BLOCKED:
            x = _read_catalogue_file(e_)
            if x is not None:
                out.append((bank_name(k_), x))
    return out


def render_stem(events: list, duration: float, dialogue=None, seed=0, bank: dict | None = None,
                engine: str = "real", room: bool = True, duck_db: float = 3.0,
                allow_meme: bool | None = None, allow_attrib: bool | None = None, serious: bool | None = None,
                policy: dict | None = None) -> tuple:
    """Build the SFX stem (float64 [n,2] @48k, exactly `duration` long) and a per-hit report.
    events: [{t, kind: punch|sticker|zoom|cut|ding|comic|riser|<role>|vibe:<name>, side?: left|right, pinned?: bool}] on the OUTPUT timeline.
    dialogue: mono/stereo float array of the output-timeline dialogue (level policy, ducking, masking nudges).
    engine "procedural": old synthesized templates (kept for compatibility); no humanisation/variants.
    policy = the template's `sfx` block (sfx_vibes.resolve_policy): spacing per category, density, LEVELS IN LU RELATIVE TO THE DIALOGUE AROUND
    EACH EVENT (K-weighted, +-0.4 s window; floor = speech reference - 2 LU), an audibility floor (the event must lift the window by
    audible_db[category]) and a dialogue duck (<= duck_db, only returned as report["duck"], the renderer applies it to the dialogue, the stem
    itself is never ducked).  policy None = LEGACY level rule (speech P95 rms - 14..-18 dB) and the old 6 s comedy gap."""
    np = _np()
    from scipy.signal import resample_poly, butter, sosfilt, fftconvolve
    import loudness_tools as LT
    rng = random.Random(seed)
    sr = SAMPLE_RATE
    n = int(round(duration * sr))
    real = engine == "real"
    lu_mode = policy is not None and real
    pol = _V.resolve_policy(policy)
    allow_meme = POLICY["allow_meme"] if allow_meme is None else bool(allow_meme)
    allow_attrib = POLICY["allow_attrib"] if allow_attrib is None else bool(allow_attrib)
    serious = POLICY["serious"] if serious is None else bool(serious)
    bank = (load_real_bank(allow_meme=allow_meme, allow_attrib=allow_attrib) if bank is None else bank) if real else {}
    events = [dict(e) for e in events]
    for e in events:                    # kind "vibe:<name>": pick a usable role for that vibe (seeded)
        if str(e.get("kind", "")).startswith("vibe:"):
            cands_ = [r for r in _V.roles_for_vibe(e["kind"][5:]) if r in bank and (not serious or not _V.is_comedy(r))]
            e["vibe"] = e["kind"][5:]
            e["kind"] = rng.choice(sorted(cands_)) if cands_ else "none"
    have_dlg = dialogue is not None and len(dialogue) > 0
    env_db, ref = dialogue_env(dialogue) if have_dlg else (None, -20.0)
    loud_thr = ref - 12.0
    accepted, dropped = plan_events(events, duration, rng, serious=serious, avail=set(bank) if real else None,
                                    policy=policy if lu_mode else None, env_db=env_db, ref=ref if have_dlg else None)
    dlg_cum, speech_lu = None, None
    if lu_mode and have_dlg:
        dmono = np.asarray(dialogue, dtype=np.float64)
        dmono = dmono.mean(axis=1) if dmono.ndim > 1 else dmono
        dlg_cum = LT.power_cumsum(LT.kweight(dmono, sr))
        speech_lu = LT.speech_reference_lufs(dmono, sr)

    def env_at(t0, t1):
        if env_db is None:
            return -99.0
        a, b = int(max(0, t0) * 100), int(max(0, t1) * 100) + 1
        seg = env_db[a:b] if a < len(env_db) else env_db[-1:]
        return float(seg.mean()) if len(seg) else -99.0

    last: dict = {}
    placed = []
    used_files: set = set()
    last_comedy = None
    rng_main = rng
    for ev in accepted:
        rng = rng_main
        role = KIND_ROLE.get(ev["kind"], ev["kind"])
        comedy = real and _V.is_comedy(role)
        cat = _V.category_of(role)
        pinned = bool(ev.get("pinned"))
        layered, relocated_ = None, None
        if ev.get("eid") is not None:        # SFX editor events: their own random stream (per event id), so changing / moving / deleting another event never re-rolls this one
            rng = random.Random(_zlib.crc32(f"{seed}|{ev['eid']}".encode("utf-8")))
        if real:
            fixed = next((o for o in (bank.get(role) or []) if o[0] == ev.get("variant")), None) if ev.get("variant") else None
            if fixed is None and ev.get("variant"):          # a recording the automatic pool no longer holds (retired, thumbs-down, own synthesis) but a draft / the editor pinned
                fixed = _pinned_recording(role, ev["variant"])
            if fixed is not None:            # the editor pinned a specific recording (user choice, or the one the original render used)
                name, x = fixed
                last[role] = name
            else:
                name, x = pick(role, rng, bank, last, vibe=ev.get("vibe"), used=used_files if (comedy and not pinned) else None)
                if x is not None and lu_mode and not pinned and _SM.layer_wanted(role, ev.get("beat"), ev.get("intensity", 2), pol.get("layering"),
                                                                                placed_layers=sum(1 for p_ in placed if p_.get("layers")),
                                                                                last_layer_t=max([p_["start"] for p_ in placed if p_.get("layers")], default=None), t=ev["start"]):
                    layered = _layer_parts(bank, rng, name, x)
                    if layered is not None:
                        x, name = layered["x"], layered["name"]
            if x is None:
                dropped.append({**ev, "why": f"no samples for role {role}" + (" (all variants already used in this clip)" if comedy and role in bank else "")})
                continue
        else:
            name, x = _legacy_sample(ev["kind"])
        x = np.array(x, dtype=np.float64)
        speed, g_h = 1.0, 0.0
        if real:    # humanise: pitch/speed +-3 %, gain +-1.5 dB (+-0.5 dB in LU mode so the level policy stays predictable), 2 ms fade-in, fade-out
            speed = 1.0 + rng.uniform(-0.03, 0.03)
            x = resample_poly(x, 200, int(round(200 * speed)))
            g_h = rng.uniform(-0.5, 0.5) if lu_mode else rng.uniform(-1.5, 1.5)
            fi = max(1, int(0.002 * sr)); x[:fi] *= np.linspace(0, 1, fi)
            fo = max(2, min(int(0.04 * sr), len(x) // 4)); x[-fo:] *= np.linspace(1, 0, fo) ** 1.5
        start = ev["start"] + (rng.uniform(-0.015, 0.015) if real and ev["kind"] not in ("zoom", "cut") and not pinned else 0.0)
        if real and role in _V.PRE_ROLES and not ev.get("exact"):          # lead-in roles END at the event time (an editor event with "exact" starts where it is placed)
            lead_len = len(x) / sr
            if ev["anchor"] < lead_len:                                     # not enough room before the event: keep the end of the sound
                keep = int(max(0.25, ev["anchor"]) * sr)
                x = x[-keep:].copy(); fi_ = int(0.03 * sr); x[:fi_] *= np.linspace(0, 1, fi_)
                lead_len = len(x) / sr
            start = max(0.0, ev["anchor"] - lead_len)
        nudge = 0.0
        if env_db is not None and not pinned and env_at(start, start + 0.06) > ref - 6.0:   # speech very loud at the hit: slide to a quieter spot within +-60 ms
            here = env_at(start, start + 0.06)
            best, best_cost = 0.0, here
            for s_ in range(-12, 13):       # cost = speech level + 0.08 dB per ms moved (hits prefer to stay on the picture event)
                cost = env_at(start + s_ * 0.005, start + s_ * 0.005 + 0.06) + 0.08 * abs(s_ * 5)
                if cost < best_cost - 4.0:
                    best, best_cost = s_ * 0.005, cost
            nudge = best
            start += nudge
        if comedy and env_db is not None and not pinned:   # comedy stings never sit on speech: first quiet spot within +1.0 s after the event
            w_ = min(len(x) / sr, 0.15)

            def _speech_in(st, w_=w_):
                a_, b_ = int(max(0, st) * 100), int(max(0, st + w_) * 100) + 1
                seg_ = env_db[a_:b_] if a_ < len(env_db) else env_db[-1:]
                return float(seg_.max()) if len(seg_) else -99.0
            if _speech_in(start) > ref + _V.MEME_GAP_MAX_SPEECH_DB:
                found = None
                if lu_mode and dlg_cum is not None and speech_lu is not None:
                    # P2 (B): look for a REAL dialogue gap (the same definition as the QA gate: > 15 LU under the speech reference) within +-1.2 s, earlier slots cost more
                    slots_ = _SM.relocate_slots(start, len(x) / sr, dlg_cum, speech_lu, [{"t": p_["start"], "role": p_["role"]} for p_ in placed], cat, pol, duration)
                    if slots_:
                        found = slots_[0][1] - start
                    else:
                        dropped.append({**ev, "why": f"over speech; no audible dialogue gap within +-1.2 s ({int(round(2 * 1.2 / 0.02)) + 1} slots tried)"})
                        used_files.discard(name)
                        continue
                    relocated_ = {"relocated_from": round(start, 3), "relocated_by_s": round(found, 3), "relocate_stage": "stem"}
                else:                       # legacy: nearest quiet spot, up to 0.25 s earlier or MEME_GAP_SEARCH_S later (10 ms steps, later preferred)
                    offs = sorted([k_ * 0.01 for k_ in range(-25, int(_V.MEME_GAP_SEARCH_S / 0.01) + 1) if k_ != 0], key=lambda o: abs(o) * (1.6 if o < 0 else 1.0))
                    for o_ in offs:
                        if start + o_ >= 0 and _speech_in(start + o_) <= ref + _V.MEME_GAP_MAX_SPEECH_DB:
                            found = o_
                            break
                    if found is None:
                        dropped.append({**ev, "why": f"over speech, no gap within {_V.MEME_GAP_SEARCH_S:.1f} s"})
                        used_files.discard(name)
                        continue
                start += found
                nudge += found
            if not lu_mode:
                if last_comedy is not None and start - last_comedy < _V.MEME_MIN_GAP_S:
                    dropped.append({**ev, "why": f"two comedy stings within {_V.MEME_MIN_GAP_S:.0f} s after gap placement"})
                    used_files.discard(name)
                    continue
                last_comedy = start
            else:                           # LU mode: the category gap must also hold after the slide to a gap
                clash = next((p for p in placed if _V.category_of(p["role"]) == cat and abs(start - p["start"]) < pol["min_gap_s"][cat]), None)
                if clash is not None:
                    dropped.append({**ev, "why": f"{cat} gap < {pol['min_gap_s'][cat]:g} s after gap placement (vs {clash['role']})"})
                    used_files.discard(name)
                    continue
        info_lu: dict = {}
        if lu_mode:
            gain_db, info_lu = lu_level(x, start, n, sr, dlg_cum, speech_lu, ev.get("level_lu"), cat, pinned, pol, g_h)
            if (not pinned and fixed is None and layered is None and role not in _V.PRE_ROLES and info_lu.get("pred_diff_db") is not None
                    and info_lu["pred_diff_db"] < info_lu["req_diff_db"] + REPICK_MARGIN_DB and info_lu.get("peak_limited_db", 0.0) > 0.3):
                # P5 gate fix: this recording cannot reach the gate's lift at its PEAK-CAP (a short click-like "whoosh" judged over a 0.25 s window): draw other
                # recordings of the role (own seeded stream, the main rng sequence is untouched) and keep the first that can, else the strongest.
                rr = random.Random(_zlib.crc32(f"{seed}|audible|{start:.3f}|{role}".encode("utf-8")))
                best = (info_lu["pred_diff_db"], name, x, gain_db, info_lu, speed)
                for _try in range(REPICK_TRIES):
                    name2, x2 = pick(role, rr, bank, {role: best[1]}, vibe=ev.get("vibe"))
                    if x2 is None or name2 == name:
                        continue
                    x2 = np.array(x2, dtype=np.float64)
                    sp2 = 1.0 + rr.uniform(-0.03, 0.03)
                    x2 = resample_poly(x2, 200, int(round(200 * sp2)))
                    gh2 = rr.uniform(-0.5, 0.5)
                    fi2 = max(1, int(0.002 * sr)); x2[:fi2] *= np.linspace(0, 1, fi2)
                    fo2 = max(2, min(int(0.04 * sr), len(x2) // 4)); x2[-fo2:] *= np.linspace(1, 0, fo2) ** 1.5
                    g2, i2 = lu_level(x2, start, n, sr, dlg_cum, speech_lu, ev.get("level_lu"), cat, pinned, pol, gh2)
                    if i2.get("pred_diff_db") is not None and i2["pred_diff_db"] > best[0]:
                        best = (i2["pred_diff_db"], name2, x2, g2, i2, sp2)
                        if i2["pred_diff_db"] >= info_lu["req_diff_db"] + REPICK_MARGIN_DB:
                            break
                if best[1] != name:
                    best[4]["repicked_from"] = name
                    _, name, x, gain_db, info_lu, speed = best
                    last[role] = name
        else:
            gain_db = ref + ROLE_OFFSET_DB.get(role, _V.level_offset(role)) - _rms50_max_db(x) + g_h
            gain_db = min(gain_db, -3.0 - 20 * np.log10(np.abs(x).max() + 1e-9))   # sample peak stays <= -3 dBFS
        placed.append({"ev": ev, "role": role, "name": name, "x": x * 10 ** (gain_db / 20), "start": max(0.0, start),
                       "nudge": nudge, "gain_db": gain_db, "speed": speed, "cat": cat, "pinned": pinned, "lu": info_lu, "relocated": relocated_,
                       "layers": (layered or {}).get("layers")})
    rng = rng_main
    placed.sort(key=lambda p: p["start"])
    for i in range(1, len(placed)):     # >= 400 ms between starts even after humanisation (a pinned event never moves)
        if placed[i]["start"] - placed[i - 1]["start"] < MIN_GAP and not placed[i]["pinned"]:
            placed[i]["start"] = placed[i - 1]["start"] + MIN_GAP
    L = np.zeros(n + sr); R = np.zeros(n + sr)
    report = []
    duck_windows = []
    for p in placed:
        x, ev = p["x"], p["ev"]
        i0 = int(round(p["start"] * sr)); m = len(x)
        if i0 >= n:
            continue
        if ev["kind"] in ("zoom", "cut"):      # small L->R sweep; pan automation smoothed over 15 ms (no Haas delay)
            lo_, hi_ = (-0.35, 0.35) if real else (0.0, 0.0)
            pan = np.linspace(lo_, hi_, m)
            k = max(1, int(0.015 * sr))
            pan = np.convolve(np.pad(pan, (k, k), mode="edge"), np.ones(k) / k, mode="same")[k:-k]
        elif ev["kind"] == "sticker" and real:
            side = ev.get("side")
            base = -0.5 if side == "left" else 0.5 if side == "right" else 0.0
            pan = np.full(m, base + (rng.uniform(-0.05, 0.05) if base else 0.0))
        else:
            pan = np.zeros(m)
        gl, gr = _pan_gains(pan)
        end = min(n + sr, i0 + m)
        L[i0:end] += (x * gl)[: end - i0]
        R[i0:end] += (x * gr)[: end - i0]
        lvl = env_at(p["start"], p["start"] + 0.06)
        row = {"t": round(p["start"], 3), "anchor": round(ev["anchor"], 3), "kind": ev["kind"], "role": p["role"],
               "variant": p["name"], "gain_db": round(p["gain_db"], 2), "nudge_ms": round(p["nudge"] * 1000),
               "speed": round(p["speed"], 3), "pan": round(float(pan.mean()), 2),
               "sfx_rms50_vs_speech_db": round(_rms50_max_db(x) - ref, 1),
               "speech_at_hit_db": round(lvl - ref, 1) if env_db is not None else None,
               "speech_loud": bool(env_db is not None and lvl > loud_thr),
               "licence_class": file_meta(p["name"]).get("licence_class", "procedural" if "procedural" in str(p["name"]) else "cc0"),
               "comedy": _V.is_comedy(p["role"]), "vibe": ev.get("vibe"), "category": p["cat"], "pinned": bool(p["pinned"]),
               "dur_s": round(m / sr, 3)}
        if ev.get("snapped_from") is not None:
            row["snapped_from"] = round(float(ev["snapped_from"]), 3)
        if p.get("relocated"):
            row.update(p["relocated"])
        if p.get("layers"):
            row["layers"] = list(p["layers"])
        for k_ in ("beat", "intensity", "pair"):
            if ev.get(k_) is not None:
                row[k_] = ev[k_]
        row.update(p["lu"])
        report.append(row)
        if p["lu"].get("duck_db"):
            duck_windows.append({"t0": round(max(0.0, p["start"] - 0.03), 3), "t1": round(min(duration, p["start"] + min(m / sr, 1.2) + 0.05), 3),
                                 "db": float(p["lu"]["duck_db"])})
    out = np.stack([L, R], axis=1)
    if room and report and real:               # short high-passed room send: 8 % wet, 0.25 s tail
        nr = np.random.default_rng(seed & 0xFFFFFFFF)
        t_ir = np.arange(int(0.25 * sr)) / sr
        decay = np.exp(-t_ir * np.log(1000) / 0.25)
        hp = butter(2, 400, "hp", fs=sr, output="sos")
        irs = [sosfilt(hp, nr.standard_normal(len(t_ir)) * decay) for _ in range(2)]
        irs = [ir / np.sqrt((ir ** 2).sum()) for ir in irs]
        pre = int(0.008 * sr)
        wet = np.stack([np.concatenate([np.zeros(pre), fftconvolve(out[:, c], irs[c])[: len(out)]])[: len(out)] for c in range(2)], axis=1)
        out = out + 0.08 * wet
    out = out[:n]
    if env_db is not None and duck_db > 0 and real and not lu_mode:   # LEGACY: the stem itself is attenuated <= duck_db under loud speech (50 ms attack / 150 ms release)
        target = np.clip((env_db - (ref - 20.0)) / 10.0, 0.0, 1.0) * duck_db
        ctl = np.zeros_like(target); cur = 0.0
        a_c = 1 - np.exp(-0.01 / 0.05); r_c = 1 - np.exp(-0.01 / 0.15)
        for i, tv in enumerate(target):
            cur += (a_c if tv > cur else r_c) * (tv - cur)
            ctl[i] = cur
        g = 10 ** (-np.interp(np.arange(n) / sr, np.arange(len(ctl)) / 100.0, ctl) / 20.0)
        out = out * g[:, None]
    peak = float(np.abs(out).max()) if out.size else 0.0
    ceil_ = 0.95 if lu_mode else 0.5          # LEGACY rescaled the whole stem above -6 dBFS (which silently lowered every event); LU mode only protects against digital overs
    if peak > ceil_:
        out = out * (ceil_ / peak)
    drops = [{"anchor": round(d["anchor"], 3), "kind": d["kind"], "why": d["why"], "pinned": bool(d.get("pinned"))} for d in dropped]
    rep = {"events": report, "dropped": drops, "speech_ref_db": round(ref, 2),
           "loud_threshold_db": round(loud_thr, 2), "engine": engine, "seed": seed}
    if lu_mode:
        rep.update({"speech_ref_lu": None if speech_lu is None else round(float(speech_lu), 1), "duck": duck_windows,
                    "policy": {k: pol[k] for k in ("min_gap_s", "density", "level_lu", "level_gap_lu", "audible_db", "duck_db", "max_lift_db", "beat_map", "layering")},
                    "relocated": [{k_: r_.get(k_) for k_ in ("t", "role", "relocated_from", "relocated_by_s", "relocate_stage")} for r_ in report if r_.get("relocated_from") is not None],
                    "planned_events": len(events), "pinned_planned": sum(1 for e in events if e.get("pinned")),
                    "pinned_placed": sum(1 for r in report if r.get("pinned"))})
    return out, rep


def write_stem(path, stem):
    import soundfile as sf
    sf.write(str(path), stem, SAMPLE_RATE, subtype="PCM_24")
    return Path(path)


def build_events(zooms: list, stickers: list, cut_times: list, duration: float, cut_whoosh_max: int = 2,
                 punch_index: int | None = None, extra: list | None = None) -> list:
    """Map the edit (OUTPUT-timeline seconds) to SFX events.
    zooms: [{t, amount?, why?}] (t = start of the zoom ramp), stickers: [{t, side?|x?}], cut_times: shot-change times.
    The punchline zoom (why == "punchline", else the strongest/latest) gets a punch_hit instead of a whoosh.
    Up to `cut_whoosh_max` of the best-isolated cuts get a (lowest priority) whoosh."""
    events = []
    if zooms:
        if punch_index is None:
            pl = [i for i, z in enumerate(zooms) if str(z.get("why", "")) == "punchline"]
            punch_index = pl[-1] if pl else max(range(len(zooms)), key=lambda i: (float(zooms[i].get("amount", 0.12)), zooms[i]["t"]))
        for i, z in enumerate(zooms):
            events.append({"t": float(z["t"]), "kind": "punch" if i == punch_index else "zoom"})
    for s in stickers or []:
        side = s.get("side") or ("right" if float(s.get("x", 540)) > 540 else "left")
        events.append({"t": float(s["t"]), "kind": "sticker", "side": side})
    for e in extra or []:
        events.append(dict(e))
    taken = []
    anchors = [e["t"] for e in events]
    cuts = [c for c in cut_times if 0.8 < c < duration - 0.8]
    for _ in range(max(0, int(cut_whoosh_max))):
        best = max(cuts, key=lambda c: min([abs(c - a) for a in anchors + taken] or [9.0]), default=None)
        if best is None or min([abs(best - a) for a in anchors + taken] or [9.0]) < 1.2:
            break
        taken.append(best)
        events.append({"t": float(best), "kind": "cut"})
    return events
