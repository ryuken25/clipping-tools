"""Clipping Tools template system: a template is ONE json file (dashboard/templates/<id>.json) that controls the whole look of a clip.

    load_template(name_or_dict)  -> validated template dict (bad fields fall back to defaults, never raises)
    list_templates()             -> [{id, name, description, engine, preview}]
    to_v2_options(tpl)           -> flat pipeline.V2_DEFAULTS overrides (+ options["tpl"] = the template itself)
    detect_template(transcript, title, channel, frames=None) -> {template, confidence, why}   (user choice always wins)
    director_fragment(tpl, kind) -> persona text appended to the ai_director prompts ("scan" | "hook" | "plan" | "safety")

Schema, defaults and how to add a template: TEMPLATES.md.  The DEFAULTS below ARE the podcast (v33) look, so a template json only
has to list what differs; "extends": "<id>" starts from another template instead.
"""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEMPLATE_DIR = HERE / "templates"
PREVIEW_DIR = TEMPLATE_DIR / "previews"
SCHEMA_VERSION = 1
ENGINES = ("speaker_crop", "vtuber", "talking_head_chart")
BUILTIN = ("podcast", "vtuber", "finance")

# ---------------------------------------------------------------------------------------------------------------------------------
# defaults = today's podcast look (v33).  Every leaf is typed by its default: a wrong type/range in a json falls back to this.
# ---------------------------------------------------------------------------------------------------------------------------------
DEFAULTS: dict = {
    "schema": SCHEMA_VERSION,
    "id": "podcast", "name": "Podcast", "description": "", "extends": "", "style_id": "",      # style_id: the look pack name stamped into render reports (podcast: gofar_v1)
    "layout": {
        "engine": "speaker_crop",              # speaker_crop | vtuber (vtuber_layout.py) | talking_head_chart
        "target_face_ratio": 0.26,             # face height / crop height of the close crops
        "face_avoid": True,                    # captions are pushed off detected faces (False = captions may sit on the avatar)
        "face_ypos": [0.46, 0.50, 0.54],       # face position in the crop tried (headroom for the hook title), best first
        "vtuber": {"stack_on_react": True, "avatar_full": True, "min_cut_s": 1.6, "cutaway_layout": "stacked"},
    },
    "captions": {
        "enabled": True,
        "font": {"family": "Arial Black", "file": "ariblk.ttf", "bold": False, "axes": [], "size": 96, "min_size": 80},
        "case": "upper",                       # upper | as_spoken
        "fill": "#FFFFFF", "highlight": "#FFD700",
        "outline_w": 8, "outline_color": "#000000",
        "outer_outline_w": 0,                  # extra thick outline in the speaker colour (comic look), 0 = none
        "shadow": 0,
        "speaker_colors": [],                  # per-speaker outer outline colours (needs outer_outline_w > 0)
        "words_per_card": 3,
        "y_frac": 0.72, "y_closeup": 0.74, "y_max": 0.78,
        "pop": {"scale": 95, "alpha": 70},
        "number_highlight": False,             # numbers / % / currency / tickers coloured (finance)
        "pos_color": "#22C55E", "neg_color": "#EF4444", "neutral_num_color": "#9AD7FF",
        "language": {"mode": "orig", "target": "en"},     # orig | translate_en | both   (target = the other language: en | id)
    },
    "hook": {
        "enabled": True,
        "style": "title",                      # title (v33 white title) | opening_caption (first caption IS the hook, vtuber) | number_card (finance)
        "top_frac": 0.085, "min_size": 64, "seconds": 2.6,
        "numbers_must_be_in_transcript": False,
        "accent": "#E0A34A",
        "titles": [],                          # ["en", "id"]: also write both YouTube titles to <slug>-meta.json
        # P1.2: persistent_top = the title stays at the top for the WHOLE clip (fade-in 0.25 s, no fade-out, no big opening hook);
        # intro = the old opening hook title (first `seconds` s); none = no title overlay.  Only used by style "title" (opening_caption / number_card ignore it).
        "mode": "persistent_top",              # persistent_top | intro | none
        "fade_in_s": 0.25,
        "panel": {"mode": "auto",              # auto = dark panel only when the zone behind the title is busy / low-contrast; always | never
                  "opacity": 0.55, "pad": 26, "radius": 30, "edge_thr": 0.10, "min_contrast": 4.5},
    },
    "intro": {"mode": "none", "hold_s": 0.0,   # none = no cold open, no muted frame, no big title at the start (P1.1); cold_open = plan flash-forward allowed; hold = muted first frame for hold_s;
                                               # teaser (2026-10-05) = a ~3 s flash of the hook scene (WITH its own sound since 2026-10-05; mute:true makes it silent) + kinetic headline, then a branded swipe (whoosh) into the real start
              "teaser": {"seconds": 3.0, "swipe_s": 0.34, "mute": False, "whoosh": True, "motion_blur": True, "blur_sigma": 10.0, "min_clip_s": 9.0,
                         "top_frac": 0.145, "max_size": 118, "min_size": 76, "accent": "#FFD23F", "emph_words": 2}},
    "badge": {"enabled": True, "style": "minimal", "text": "", "mark": "default", "scale": 1.0},
    "stickers": {
        "enabled": True, "max": 10,
        "mode": "corner",                      # corner (v33 corner pop) | cutaway (photo card in the open space above the head)
        "style": "auto",                       # auto | photo | illustration | meme   (sticker_gen)
        "burst": False,                        # comic burst lines behind a cutaway
        "no_people": False, "no_logos": False,
        "size": 330, "card_w": 700, "card_h": 420, "card_y_frac": 0.115,
        "chart_cards": False,                  # procedural up/down chart card (no figures) when the plan asks {"chart": "up|down"}
    },
    "sfx": {
        "enabled": True, "allowed_roles": [], "blocked_roles": [],     # allowed_roles empty = every role the clip's policy permits
        "allow_meme": False, "max_per_clip": 0, "riser": True, "cut_whoosh": 2,
        # P0.2 / P0.3: spacing per category (anchor to anchor, seconds), density, level relative to the dialogue around each event,
        # audibility threshold of the QA gate, dialogue duck.  Pinned events (user / --sfx-json / editor / end_sting) ignore spacing and density.
        "min_gap_s": {"sting": 2.5, "whoosh": 0.8, "ambient": 4.0, "meme": 2.0},
        "density": "normal",                                            # low | normal | high  (about 1 event per 12 / 8 / 5.5 s; TUNTAS2: fewer, better = 3-6 per 45 s)
        # P2 (B): measured on the QA gate's own window; over speech the gate wants -3.8 LU (lift 1.5 dB) .. +0.5 LU, so -2.5 / -3.0; in a gap relative to the speech level (level_gap_lu)
        "level_lu": {"sting": -2.5, "meme": -2.5, "whoosh": -3.0, "ambient": -3.0},
        "level_gap_lu": {"sting": -2.0, "meme": -2.0, "whoosh": -6.0, "ambient": -8.0},
        "layering": {"enabled": False, "max_per_clip": 2, "min_gap_s": 6.0},               # impact / punchline stack of 3 files (transient + body + tail), one event for the level rule
        "audible_db": {"sting": 1.5, "meme": 1.5, "whoosh": 1.5, "ambient": 1.5},       # QA range gate lower bound (dB lift over the no-SFX twin)
        "max_lift_db": 6.0,                                                              # QA range gate upper bound
        "duck_db": 0.0, "snap_s": 0.6,
        # one role per BEAT TYPE: the Director labels the beat, this table picks the sound (first usable role under the licence flags)
        "beat_map": {"final_punchline": ["boing", "rimshot"], "surprise": ["gasp", "swoosh_short"], "awkward": ["crickets", "record_scratch"], "mental_hit": ["bonk"], "tease": ["ooh"]},
        # a pinned sound right after the last word of the final punchline (before the laugh tail dies)
        "end_sting": {"enabled": True, "kind": "boing", "min_offset_s": 0.1, "max_offset_s": 0.3},
        # P1 (beat_fx): beat ROLE -> beat_map key ("hook_whoosh" = whoosh category, no beat_map entry; None = this role makes no sound)
        "beat_roles": {"reveal": "surprise", "kaget": "surprise", "canggung": "awkward", "fail": "mental_hit", "punchline": "tease",
                       "hook": "hook_whoosh", "final_punchline": None, "build": None, "setup": None, "emosional": None, "transisi": None},
    },
    "rhythm": {
        "sub_min_piece": 2.2, "sub_spacing": 4.0, "max_reactions": 2, "reaction_min": 1.2,
        "min_cut_s": 0.0,                      # 0 = calm-rhythm numbers above; > 0 (vtuber) = minimum length of any cut
        "jump_cuts": True, "pingpong_ban": True,
        "keep_action": True,                   # a silent gap that shows an ACTION (eating, pouring, demonstrating) is kept, not cut
        "action_keep_max": 3.2,                # ... up to this long (s)
    },
    "zoom": {"enabled": True, "amount": 0.12, "max": 3, "cap": 0.10, "spacing": 4.0},
    "grade": {"preset": "none", "saturation": 1.0, "contrast": 1.0, "brightness": 0.0, "gamma": 1.0, "warmth": 0.0, "vignette": 0.0},
    # P3 VFX engine (vfx/): enabled False = no VFX block, the render graph is byte-identical to a template without this block.  Sentinel values
    # (intensity 0, budget / no_vfx_first_s < 0, max_per_clip 0, empty lists, hook_interrupt "auto") mean "take the value of the pack" (vfx/packs.py).
    "vfx": {"enabled": False, "pack": "clean", "intensity": 0, "budget_heavy_per_10s": -1.0, "no_vfx_first_s": -1.0, "hook_interrupt": "auto",
            "max_per_clip": 0, "allowed": [], "banned": [],
            "max_per_10s": -1.0, "mandatory": True},   # KUALITAS WP6: CEILING of effects in any 10 s window (-1 = the pack's: hype / komik 2, clean / cinematic 1; mandatory + kinetic count), there is no minimum; mandatory = word slam + final impact pinned
    "lower_third": {"enabled": False, "style": "ticker", "text": "", "y_frac": 0.715, "from_topic": True, "start_s": 0.9,
                    "accent": "#10B981", "bg": "#0B1B2E", "show_direction": True},
    "footer": {"enabled": False, "text_id": "Bukan saran keuangan", "text_en": "Not financial advice", "language": "id",
               "y_frac": 0.772, "size": 28, "color": "#C7D2E0", "bg": "#0B1B2E"},
    "end_card": {"enabled": False, "seconds": 1.4, "text": "", "sub": ""},
    "tail_extend_s": 5.0,                     # fallback tail when no semantic ending is found
    "ending": {"mode": "semantic", "max_tail_s": 10.0, "window_s": 12.0,   # semantic | fixed | punchline; the search window after the punchline
               "max_clip_s": 120.0,                                      # hard cap of the whole clip (the last punchline of the topic must fit)
               "min_after_word_s": 0.25,                                 # the cut never lands closer than this after the last spoken word (or earlier than the laugh falling off)
               "laugh_fall_db": 12.0},                                   # laugh tail: audio energy must have dropped this far below the laugh peak (or 1.5 s at most) before the cut
    "description_rules": {"banned": [], "disclaimer": ""},   # YouTube description linter (smart_desc.py): banned phrases + per-template disclaimer
    "framing": {                              # multi-speaker auto framing (framing_policy.py; spec)
        "two_up": "off",                      # auto = stacked two-person layout while two people talk to each other (two_up.py) | off = single crop only
        "multi": {
            "min_turn_s": 1.0, "rapid_turn_max_s": 3.0, "rapid_gap_max_s": 0.8,
            "duo_layout": "stacked",           # stacked (top/bottom with a thin divider)
            "group_layout": "grid",            # grid (2 columns, max 6)
            "group_min_people": 3, "min_block_s": 1.2,
            "offscreen_policy": "hold",        # hold (keep the previous framing) | wide
            "max_people_grid": 6,
        },
    },
    "loudness": {"target_lufs": -14.0, "true_peak": -1.5},
    # Thumbnail of the clip drawer (thumbs.py / thumbnail_gen.compose_v2).  A template without this block gets exactly these safe defaults.
    "thumbnail": {
        "template": "legacy",                  # split_band = the 2-panel + hook band template (auto_clip --upload too) | legacy = thumbnail_gen
        "layout": "face_big_text_top",         # face_big_text_top (face large, big text above it)
        "font": "Arial Black",                 # Arial Black | Bangers | Anton | Bowlby One | Lilita One | Luckiest Guy
        "text_color": "#FFFFFF", "highlight_color": "#FFD400",
        "stroke": 10,                          # outline width in px of the 1080x1920 master
        "max_words": 5,
        "badge": True,
        "prop": "auto",                        # auto (only when the transcript has a clear key object) | always | never
        "grade": "punchy",                     # none | punchy | warm | cool
        "safe_zone_16x9": True,                # face and text inside the centre band that survives a 16:9 crop
        "outline_speaker": False,              # comic look: extra outer outline in the speaker / avatar colour (vtuber)
    },
    "director": {
        "persona": "", "moment_prompt": "", "hook_prompt": "", "plan_prompt": "", "safety_rules": [],
        "hook_max_words": 6, "hook_lang": "same",         # same | en | id | both
        "headline_max_words": 9,                          # the longer context headline of the opening teaser ("Momen Kiki CJR bikin satu studio panik")
        # P1 hook engine v2: v1 = today's prompts and paths byte-identical
        "engine": "v2", "teaser_margin": 1.0, "teaser_payoff_max_s": 10.0, "move_start_window_s": 6.0,
        # clip duration rules (ai_director.MIN_CLIP_S / TARGET_MIN_S / TARGET_MAX_S are the defaults, a template may override; singing clips keep 40 s - 2 min)
        "min_clip_s": 35.0, "target_min_s": 38.0, "target_max_s": 50.0,
        # Story4 (DESIGN_STORY4): off = the composer is never called (vtuber, finance), auto = used when it is confident, story4 = always when it has valid spans
        "structure": "off",
        "story4": {"samples": 2, "window_pre_s": 45.0, "window_post_s": 180.0, "target_s": [45.0, 90.0], "teaser": "auto", "min_confidence": 0.7},
    },
}

_HEX = re.compile(r"^#[0-9a-fA-F]{6}$")
_ENUMS = {
    ("layout", "engine"): ENGINES, ("captions", "case"): ("upper", "as_spoken"),
    ("captions", "language", "mode"): ("orig", "translate_en", "both"), ("captions", "language", "target"): ("en", "id"),
    ("hook", "style"): ("title", "opening_caption", "number_card"), ("hook", "mode"): ("persistent_top", "intro", "none"), ("hook", "panel", "mode"): ("auto", "always", "never"),
    ("intro", "mode"): ("none", "cold_open", "hold", "teaser"), ("sfx", "density"): ("low", "normal", "high"), ("badge", "style"): ("minimal", "pill", "tag", "legacy"),
    ("stickers", "mode"): ("corner", "cutaway"), ("stickers", "style"): ("auto", "photo", "illustration", "meme"),
    ("grade", "preset"): ("none", "cool_clean", "vivid", "warm"), ("lower_third", "style"): ("ticker",),
    ("footer", "language"): ("id", "en"), ("ending", "mode"): ("semantic", "fixed", "punchline"), ("director", "hook_lang"): ("same", "en", "id", "both"),
    ("director", "engine"): ("v1", "v2"), ("director", "structure"): ("story4", "auto", "off"), ("director", "story4", "teaser"): ("auto", "off"),
    ("thumbnail", "template"): ("split_band", "legacy"),
    ("vfx", "pack"): ("off", "clean", "hype", "komik", "cinematic"), ("vfx", "hook_interrupt"): ("auto", "none", "punch_in", "word_slam"),
    ("thumbnail", "layout"): ("face_big_text_top",), ("thumbnail", "prop"): ("auto", "always", "never"), ("thumbnail", "grade"): ("none", "punchy", "warm", "cool"),
    ("thumbnail", "font"): ("Arial Black", "Bangers", "Anton", "Bowlby One", "Lilita One", "Luckiest Guy"),
    ("framing", "two_up"): ("auto", "off"), ("framing", "multi", "duo_layout"): ("stacked",), ("framing", "multi", "group_layout"): ("grid",), ("framing", "multi", "offscreen_policy"): ("hold", "wide"),
}
_RANGES = {
    ("layout", "target_face_ratio"): (0.12, 0.5), ("captions", "font", "size"): (40, 160), ("captions", "font", "min_size"): (30, 140),
    ("captions", "outline_w"): (0, 30), ("captions", "outer_outline_w"): (0, 40), ("captions", "shadow"): (0, 12),
    ("captions", "words_per_card"): (1, 6), 
    ("captions", "y_frac"): (0.05, 0.9), ("captions", "y_closeup"): (0.05, 0.9), ("captions", "y_max"): (0.2, 0.9),
    ("captions", "pop", "scale"): (50, 130), ("captions", "pop", "alpha"): (0, 100),
    ("hook", "top_frac"): (0.0, 0.5), ("hook", "min_size"): (30, 140), ("hook", "seconds"): (0.5, 6.0),
    ("badge", "scale"): (0.6, 1.6), ("stickers", "max"): (0, 10), ("stickers", "size"): (120, 700),
    ("stickers", "card_w"): (300, 1000), ("stickers", "card_h"): (200, 700), ("stickers", "card_y_frac"): (0.02, 0.5),
    ("sfx", "max_per_clip"): (0, 40), ("sfx", "cut_whoosh"): (0, 8), ("sfx", "duck_db"): (0.0, 6.0), ("sfx", "max_lift_db"): (1.5, 20.0), ("sfx", "snap_s"): (0.0, 2.0),
    ("sfx", "min_gap_s", "sting"): (0.0, 12.0), ("sfx", "min_gap_s", "whoosh"): (0.0, 12.0), ("sfx", "min_gap_s", "ambient"): (0.0, 12.0), ("sfx", "min_gap_s", "meme"): (0.0, 12.0),
    ("sfx", "level_lu", "sting"): (-24.0, 6.0), ("sfx", "level_lu", "whoosh"): (-24.0, 6.0), ("sfx", "level_lu", "ambient"): (-24.0, 6.0), ("sfx", "level_lu", "meme"): (-24.0, 6.0),
    ("sfx", "audible_db", "sting"): (0.0, 12.0), ("sfx", "audible_db", "whoosh"): (0.0, 12.0), ("sfx", "audible_db", "ambient"): (0.0, 12.0), ("sfx", "audible_db", "meme"): (0.0, 12.0),
    ("sfx", "end_sting", "min_offset_s"): (0.0, 1.0), ("sfx", "end_sting", "max_offset_s"): (0.0, 1.5),
    ("intro", "hold_s"): (0.0, 3.0), ("intro", "teaser", "seconds"): (1.5, 4.0), ("intro", "teaser", "swipe_s"): (0.15, 0.8), ("intro", "teaser", "blur_sigma"): (2.0, 30.0), ("intro", "teaser", "min_clip_s"): (5.0, 30.0),
    ("intro", "teaser", "top_frac"): (0.06, 0.35), ("intro", "teaser", "max_size"): (60, 150), ("intro", "teaser", "min_size"): (48, 120), ("intro", "teaser", "emph_words"): (0, 4), ("hook", "fade_in_s"): (0.0, 2.0), ("hook", "panel", "opacity"): (0.0, 1.0), ("hook", "panel", "pad"): (0, 80), ("hook", "panel", "radius"): (0, 80),
    ("hook", "panel", "edge_thr"): (0.0, 1.0), ("hook", "panel", "min_contrast"): (1.0, 21.0),
    ("ending", "max_clip_s"): (20.0, 120.0), ("ending", "min_after_word_s"): (0.0, 1.5), ("ending", "laugh_fall_db"): (3.0, 30.0),
    ("rhythm", "sub_min_piece"): (0.8, 6.0), ("rhythm", "sub_spacing"): (1.0, 12.0), ("rhythm", "max_reactions"): (0, 8),
    ("rhythm", "reaction_min"): (0.4, 4.0), ("rhythm", "min_cut_s"): (0.0, 6.0), ("rhythm", "action_keep_max"): (0.5, 8.0),
    ("zoom", "amount"): (0.0, 0.3), ("zoom", "max"): (0, 10), ("zoom", "cap"): (0.0, 0.3), ("zoom", "spacing"): (1.0, 12.0),
    ("grade", "saturation"): (0.5, 1.6), ("grade", "contrast"): (0.7, 1.4), ("grade", "brightness"): (-0.2, 0.2),
    ("grade", "gamma"): (0.7, 1.4), ("grade", "warmth"): (-0.3, 0.3), ("grade", "vignette"): (0.0, 1.0),
    ("lower_third", "y_frac"): (0.3, 0.85), ("lower_third", "start_s"): (0.0, 10.0),
    ("footer", "y_frac"): (0.3, 0.9), ("footer", "size"): (16, 60), ("end_card", "seconds"): (0.5, 4.0),
    ("tail_extend_s",): (0.0, 8.0), ("loudness", "target_lufs"): (-24.0, -8.0), ("loudness", "true_peak"): (-6.0, 0.0),
    ("framing", "multi", "min_turn_s"): (0.2, 5.0), ("framing", "multi", "rapid_turn_max_s"): (1.0, 8.0), ("framing", "multi", "rapid_gap_max_s"): (0.1, 3.0),
    ("framing", "multi", "group_min_people"): (3, 6), ("framing", "multi", "min_block_s"): (0.4, 4.0), ("framing", "multi", "max_people_grid"): (2, 6),
    ("thumbnail", "stroke"): (0, 24), ("thumbnail", "max_words"): (2, 8),
    ("director", "teaser_margin"): (0.5, 2.5), ("director", "teaser_payoff_max_s"): (4.0, 20.0), ("director", "move_start_window_s"): (0.0, 12.0),
    ("director", "story4", "samples"): (1, 3), ("director", "story4", "window_pre_s"): (0.0, 90.0), ("director", "story4", "window_post_s"): (60.0, 240.0),
    ("director", "story4", "min_confidence"): (0.0, 1.0),
    ("director", "min_clip_s"): (10.0, 120.0), ("director", "target_min_s"): (10.0, 120.0), ("director", "target_max_s"): (15.0, 120.0),
    ("vfx", "intensity"): (0, 3), ("vfx", "budget_heavy_per_10s"): (-1.0, 4.0), ("vfx", "no_vfx_first_s"): (-1.0, 5.0), ("vfx", "max_per_clip"): (0, 30), ("vfx", "max_per_10s"): (-1.0, 6.0),
    ("director", "hook_max_words"): (2, 12),("director", "headline_max_words"): (3, 14), ("ending", "max_tail_s"): (2.0, 20.0), ("ending", "window_s"): (4.0, 20.0),
}

PRESET_GRADES = {      # applied when grade.preset != none; explicit numeric fields are added on top
    "none": dict(saturation=1.0, contrast=1.0, brightness=0.0, gamma=1.0, warmth=0.0, vignette=0.0),
    "cool_clean": dict(saturation=0.94, contrast=1.06, brightness=0.0, gamma=0.98, warmth=-0.06, vignette=0.0),
    "vivid": dict(saturation=1.12, contrast=1.03, brightness=0.005, gamma=1.0, warmth=0.015, vignette=0.0),
    "warm": dict(saturation=1.04, contrast=1.02, brightness=0.0, gamma=1.0, warmth=0.05, vignette=0.0),
}


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _coerce(default, value, path: tuple, warns: list):
    """Return value coerced to the type of `default`, or default (+ warning) when it is wrong."""
    key = ".".join(path)
    if isinstance(default, bool):
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)) and value in (0, 1):
            return bool(value)
        if isinstance(value, str) and value.lower() in ("true", "false", "1", "0", "yes", "no"):
            return value.lower() in ("true", "1", "yes")
        warns.append(f"{key}: expected bool, got {value!r} -> default {default!r}")
        return default
    if _is_num(default):
        try:
            v = float(value) if not isinstance(value, bool) else None
            if v is None or v != v or v in (float("inf"), float("-inf")):
                raise ValueError
        except (TypeError, ValueError):
            warns.append(f"{key}: expected number, got {value!r} -> default {default!r}")
            return default
        lo, hi = _RANGES.get(path, (None, None))
        if lo is not None and not lo <= v <= hi:
            v2 = min(hi, max(lo, v))
            warns.append(f"{key}: {v} outside [{lo}, {hi}] -> clamped to {v2}")
            v = v2
        return int(round(v)) if isinstance(default, int) else float(v)
    if isinstance(default, str):
        if not isinstance(value, str):
            warns.append(f"{key}: expected string, got {value!r} -> default {default!r}")
            return default
        if _HEX.match(default) and not _HEX.match(value):
            warns.append(f"{key}: bad colour {value!r} -> default {default!r}")
            return default
        enum = _ENUMS.get(path)
        if enum and value not in enum:
            warns.append(f"{key}: {value!r} not in {list(enum)} -> default {default!r}")
            return default
        return value
    if isinstance(default, list):
        if not isinstance(value, list):
            warns.append(f"{key}: expected list, got {value!r} -> default")
            return list(default)
        if path[-1] == "speaker_colors":
            good = [c for c in value if isinstance(c, str) and _HEX.match(c)]
            if len(good) != len(value):
                warns.append(f"{key}: dropped invalid colours")
            return good
        if path[-1] == "face_ypos":
            good = [float(x) for x in value if _is_num(x) and 0.3 <= float(x) <= 0.7]
            return good or list(default)
        if path[-1] == "axes":
            return [float(x) for x in value if _is_num(x)][:4]
        return [x for x in value if isinstance(x, (str, int, float)) and not isinstance(x, bool)]
    return value


def _merge(default: dict, raw, path: tuple, warns: list):
    out = {}
    if not isinstance(raw, dict):
        if raw is not None:
            warns.append(f"{'.'.join(path) or '<root>'}: expected object -> defaults")
        raw = {}
    for k, dv in default.items():
        if k not in raw:
            out[k] = copy.deepcopy(dv)
        elif path == ("sfx", "beat_roles"):          # beat role -> beat_map key; null silences that role
            if raw[k] is None or isinstance(raw[k], str):
                out[k] = raw[k]
            else:
                warns.append(f"sfx.beat_roles.{k}: expected string or null, got {raw[k]!r} -> default {dv!r}")
                out[k] = dv
        elif isinstance(dv, dict):
            out[k] = _merge(dv, raw[k], path + (k,), warns)
        else:
            out[k] = _coerce(dv, raw[k], path + (k,), warns)
    for k in raw:
        if str(k).startswith("_"):
            continue
        if k not in default and path != ():
            warns.append(f"{'.'.join(path + (k,))}: unknown field ignored")
        elif k not in default and k not in ("_comment", "_notes"):
            warns.append(f"{k}: unknown field ignored")
    return out


def _check_vfx_ids(tpl: dict, warns: list) -> None:
    """vfx.allowed / vfx.banned: ids that are not a known VFX preset are dropped with a warning (list left alone when the vfx package cannot load)."""
    try:
        from vfx import presets as _vp
        known = set(_vp.ids()) | set(_vp.ALIASES)
    except Exception:  # noqa: BLE001 - the template system must work without the vfx package
        return
    for key in ("allowed", "banned"):
        keep = []
        for pid in tpl["vfx"][key]:
            if pid in known:
                keep.append(_vp.canonical(pid))
            else:
                warns.append(f"vfx.{key}: unknown preset {pid!r} ignored")
        tpl["vfx"][key] = keep


def _legacy_vfx(raw, warns: list) -> dict:
    """An old template that still writes `vfx.min_per_10s` (the density minimum of the VFX-wajib addendum, removed in KUALITAS WP6) is read as `vfx.max_per_10s` (a ceiling)
    with a warning; 0 / -1 meant "no minimum / the pack's" and become the pack's ceiling.  The input is not modified."""
    if not isinstance(raw, dict) or not isinstance(raw.get("vfx"), dict) or "min_per_10s" not in raw["vfx"]:
        return raw
    blk = dict(raw["vfx"])
    old = blk.pop("min_per_10s")
    if "max_per_10s" not in blk:
        blk["max_per_10s"] = float(old) if isinstance(old, (int, float)) and not isinstance(old, bool) and old > 0 else -1.0
    warns.append(f"vfx.min_per_10s ({old!r}) no longer exists (no density minimum, K4): read as vfx.max_per_10s = {blk['max_per_10s']!r}")
    return {**raw, "vfx": blk}


def validate_template(raw) -> tuple[dict, list[str]]:
    """Schema validation with defaults.  Returns (template, warnings).  Never raises."""
    warns: list[str] = []
    raw = _legacy_vfx(raw, warns)
    try:
        tpl = _merge(DEFAULTS, raw if isinstance(raw, dict) else {}, (), warns)
    except Exception as exc:  # noqa: BLE001 - a broken template must never break a render
        warns.append(f"validation crashed ({type(exc).__name__}: {exc}) -> podcast defaults")
        tpl = copy.deepcopy(DEFAULTS)
    if not re.fullmatch(r"[a-z0-9][a-z0-9_\-]{0,30}", str(tpl["id"])):
        warns.append(f"id {tpl['id']!r} invalid -> 'custom'")
        tpl["id"] = "custom"
    if tpl["captions"]["font"]["min_size"] > tpl["captions"]["font"]["size"]:
        tpl["captions"]["font"]["min_size"] = tpl["captions"]["font"]["size"]
    _check_vfx_ids(tpl, warns)
    g = tpl["grade"]
    base = PRESET_GRADES.get(g["preset"], PRESET_GRADES["none"])
    tpl["grade"]["_effective"] = {k: round(g[k] if g[k] != PRESET_GRADES["none"][k] else base[k], 4) for k in base}
    return tpl, warns


def _deep_update(a: dict, b: dict) -> dict:
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            _deep_update(a[k], v)
        else:
            a[k] = copy.deepcopy(v)
    return a


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def load_template(spec=None, *, warnings: list | None = None) -> dict:
    """spec: template id ('podcast' | 'vtuber' | 'finance' | custom), a dict (same schema, may use "extends"), a path to a json, or None
    (= podcast).  Unknown id / unreadable file / invalid fields fall back to defaults with a warning; never raises."""
    ws = warnings if warnings is not None else []
    raw = None
    if isinstance(spec, dict):
        raw = spec
    elif isinstance(spec, (str, Path)) and str(spec).strip():
        s = str(spec).strip()
        p = Path(s)
        if p.suffix.lower() == ".json" and p.is_file():
            raw = _read_json(p)
        else:
            raw = _read_json(TEMPLATE_DIR / f"{re.sub(r'[^a-z0-9_-]', '', s.lower())}.json")
        if raw is None:
            ws.append(f"template {s!r} not found/readable -> podcast defaults")
    if raw is None:
        raw = {"id": "podcast"} if spec is None or isinstance(spec, (str, Path)) else {}
    # "extends": start from another template
    parent = str(raw.get("extends") or "").strip() if isinstance(raw, dict) else ""
    if parent and parent != raw.get("id"):
        base_raw = _read_json(TEMPLATE_DIR / f"{re.sub(r'[^a-z0-9_-]', '', parent.lower())}.json") or {}
        raw = _deep_update(copy.deepcopy(base_raw), raw)
    tpl, w = validate_template(raw)
    ws.extend(w)
    return tpl


def list_templates() -> list[dict]:
    out = []
    for p in sorted(TEMPLATE_DIR.glob("*.json")):
        raw = _read_json(p)
        if not isinstance(raw, dict):
            continue
        t = load_template(p.stem)
        prev = PREVIEW_DIR / f"{p.stem}.png"
        out.append({"id": t["id"], "name": t["name"], "description": t["description"], "engine": t["layout"]["engine"],
                    "preview": f"/api/templates/{t['id']}/preview" if prev.is_file() else "", "builtin": p.stem in BUILTIN})
    order = {k: i for i, k in enumerate(BUILTIN)}
    return sorted(out, key=lambda x: (order.get(x["id"], 99), x["id"]))


def resolve_choice(value, project: dict | None = None, candidate: dict | None = None):
    """User choice always wins: candidate['template'] > project['template'] > value.  'auto'/''/None -> None (caller detects or default)."""
    for src in (candidate or {}, project or {}):
        v = src.get("template")
        if v and str(v) != "auto":
            return v
    return None if (not value or value == "auto") else value


# ---------------------------------------------------------------------------------------------------------------------------------
# template -> flat pipeline options
# ---------------------------------------------------------------------------------------------------------------------------------
def _vfx_pack(tpl: dict):
    """Effective VFX pack of a template (vfx.packs.resolve) or None = no VFX block in the render graph."""
    blk = tpl.get("vfx") or {}
    if not blk.get("enabled") or blk.get("pack") == "off":
        return None
    try:
        from vfx import packs as _packs
        return _packs.resolve(blk)
    except Exception:  # noqa: BLE001 - a broken vfx package must never break a render: no VFX
        return None


def to_v2_options(tpl: dict) -> dict:
    """Flat overrides for pipeline.V2_DEFAULTS.  The template itself rides along as options['tpl'] for the style code."""
    c, h, z, r, s, sf = tpl["captions"], tpl["hook"], tpl["zoom"], tpl["rhythm"], tpl["stickers"], tpl["sfx"]
    min_piece = max(r["sub_min_piece"], r["min_cut_s"]) if r["min_cut_s"] else r["sub_min_piece"]
    o = {
        "tpl": tpl,
        "target_face_ratio": tpl["layout"]["target_face_ratio"],
        "captions": bool(c["enabled"]),
        "caption_size": c["font"]["size"], "caption_min_size": c["font"]["min_size"],
        "caption_y": c["y_frac"], "caption_y_closeup": c["y_closeup"], "caption_y_max": c["y_max"],
        "caption_pop_scale": c["pop"]["scale"], "caption_pop_alpha": c["pop"]["alpha"],
        "big_hook": bool(h["enabled"]) and h["style"] != "opening_caption" and not (h["style"] == "title" and h["mode"] == "none"),
        "hook_persistent": bool(h["enabled"]) and h["style"] == "title" and h["mode"] == "persistent_top",
        "hook_fade_in_s": h["fade_in_s"], "hook_panel": dict(h["panel"]),
        "intro_mode": tpl["intro"]["mode"], "intro_hold_s": float(tpl["intro"]["hold_s"]) if tpl["intro"]["mode"] == "hold" else 0.0,
        "teaser": dict(tpl["intro"]["teaser"]) if tpl["intro"]["mode"] == "teaser" else None,
        "headline_max_words": int(tpl["director"]["headline_max_words"]),
        "hook_top_frac": h["top_frac"], "hook_min_size": h["min_size"],
        "stickers": bool(s["enabled"]) and s["max"] > 0, "max_stickers": s["max"],
        "sfx": bool(sf["enabled"]), "sfx_cut_whoosh": sf["cut_whoosh"], "sfx_policy": copy.deepcopy(sf),
        "sub_min_piece": min_piece, "sub_spacing": r["sub_spacing"], "max_reactions": r["max_reactions"], "reaction_min": r["reaction_min"],
        "jump_cuts": bool(r["jump_cuts"]), "keep_action": bool(r["keep_action"]), "action_keep_max": r["action_keep_max"],
        "punch_zoom": bool(z["enabled"]), "zoom_amount": z["amount"], "zoom_max": z["max"], "zoom_cap": z["cap"], "zoom_spacing_auto": z["spacing"],
        "tail_extend_s": tpl["tail_extend_s"], "ending_mode": tpl["ending"]["mode"], "max_tail_extend_s": tpl["ending"]["max_tail_s"],
        "ending_window_s": tpl["ending"]["window_s"], "ending_max_clip_s": tpl["ending"]["max_clip_s"], "end_min_after_word_s": tpl["ending"]["min_after_word_s"],
        "end_laugh_fall_db": tpl["ending"]["laugh_fall_db"],
        "target_lufs": tpl["loudness"]["target_lufs"], "true_peak": tpl["loudness"]["true_peak"],
    }
    o["two_up"] = str((tpl.get("framing") or {}).get("two_up", "off"))
    o["vfx"] = _vfx_pack(tpl)
    return o


# ---------------------------------------------------------------------------------------------------------------------------------
# helpers shared by the renderer / previews: fonts, numbers, direction, topic
# ---------------------------------------------------------------------------------------------------------------------------------
def font_file(tpl: dict) -> Path | None:
    import os
    win = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    name = tpl["captions"]["font"]["file"]
    for cand in (HERE / "assets" / "fonts" / name, win / name, win / "arialbd.ttf"):
        if cand.is_file():
            return cand
    return None


def pil_font(tpl: dict, size: int):
    """The PIL font that measures like the ASS font (variable fonts get their axes set)."""
    from PIL import ImageFont
    f = font_file(tpl)
    if f is None:
        return ImageFont.load_default()
    font = ImageFont.truetype(str(f), int(size))
    axes = tpl["captions"]["font"]["axes"]
    if axes:
        try:
            font.set_variation_by_axes(axes)
        except Exception:  # noqa: BLE001
            pass
    return font


POS_WORDS = {"naik", "menguat", "melonjak", "meroket", "untung", "laba", "cuan", "profit", "gain", "gains", "up", "rise", "rises", "rose", "surge",
             "surged", "growth", "tumbuh", "positif", "hijau", "bullish", "rally", "bertambah", "meningkat"}
NEG_WORDS = {"turun", "melemah", "anjlok", "rugi", "kerugian", "loss", "losses", "jatuh", "merosot", "down", "drop", "dropped", "fall", "fell", "minus",
             "negatif", "merah", "boncos", "bearish", "crash", "berkurang", "menurun", "susut", "defisit"}
CURRENCY = {"rp", "rupiah", "idr", "usd", "dolar", "dollar", "euro", "eur", "yen", "jpy", "sgd", "ribu", "rb", "juta", "jt", "miliar", "milyar", "triliun", "persen",
            "percent", "btc", "eth", "ihsg", "ojk", "bi", "sbn", "ori", "reksadana", "saham", "kurs", "inflasi", "bunga", "gaji", "dividen", "obligasi", "emas",
            "bitcoin", "ethereum", "lq45", "ipo", "etf", "kpr", "cicilan", "pajak", "tabungan", "deposito"}
TICKER_STOP = {"AKU", "KAMU", "YANG", "DAN", "ITU", "INI", "TAPI", "KAN", "SIH", "DONG", "DEH", "NIH", "TUH", "AJA", "YA", "OK", "OKE", "ITU", "SAMA", "BISA",
               "GAK", "UDAH", "MAU", "BUAT", "JADI", "THE", "AND", "FOR", "YOU", "NOT", "BUT", "WAS", "ARE", "HAS", "HOW", "WHY", "WHAT", "LU", "GUE", "GUA"}
NUM_RE = re.compile(r"^[+\-]?\$?(rp\.?)?\d[\d.,]*[%]?(rb|jt|k|m|b|t)?$", re.I)
_UNITS = {"nol": 0, "kosong": 0, "satu": 1, "dua": 2, "tiga": 3, "empat": 4, "lima": 5, "enam": 6, "tujuh": 7, "delapan": 8, "sembilan": 9, "sepuluh": 10,
          "sebelas": 11, "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
          "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
          "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}


def is_numeric_token(raw: str) -> bool:
    t = raw.strip().strip(".,;:!?()\"'")
    return bool(t) and bool(NUM_RE.match(t))


def is_money_or_ticker(raw: str, shown: str) -> bool:
    low = re.sub(r"[^\w]", "", raw).lower()
    if low in CURRENCY:
        return low in ("rp", "rupiah", "idr", "usd", "dolar", "dollar", "euro", "persen", "percent", "ribu", "juta", "miliar", "milyar", "triliun", "btc", "eth", "ihsg", "lq45")
    core = re.sub(r"[^\w]", "", raw)
    return 3 <= len(core) <= 5 and core.isupper() and core.isalpha() and core not in TICKER_STOP


def direction_of(tokens: list[str]) -> int:
    """+1 / -1 / 0 from the words around a number."""
    pos = neg = 0
    for t in tokens:
        low = re.sub(r"[^\w+\-]", "", t.lower())
        if low.startswith("+") or low in POS_WORDS:
            pos += 1
        if (low.startswith("-") and len(low) > 1 and low[1:2].isdigit()) or low in NEG_WORDS:
            neg += 1
    return 1 if pos > neg else (-1 if neg > pos else 0)


def numbers_in(text: str) -> list[str]:
    """Digit groups in a string, normalised (1.250,5 -> 12505 is NOT attempted: we compare digit runs only)."""
    return re.findall(r"\d+(?:[.,]\d+)?", text or "")


def words_to_digits(words: list[str]) -> set[str]:
    """Spoken numbers (ID/EN) -> digit strings, enough to check a hook number against a transcript ('empat puluh delapan' -> 48)."""
    out, cur, total, have = set(), 0, 0, False
    for w in [re.sub(r"[^\w]", "", x.lower()) for x in words] + [""]:
        if w in _UNITS:
            cur += _UNITS[w]
            have = True
        elif w in ("puluh", "ratus", "ribu", "juta", "miliar", "belas", "hundred", "thousand", "million", "billion") and have:
            mult = {"puluh": 10, "belas": 1, "ratus": 100, "ribu": 1000, "juta": 10 ** 6, "miliar": 10 ** 9, "hundred": 100, "thousand": 1000,
                    "million": 10 ** 6, "billion": 10 ** 9}[w]
            if w == "belas":
                cur += 10
            elif mult >= 1000:
                total += (cur or 1) * mult
                cur = 0
            else:
                cur = (cur or 1) * mult
        elif w in ("se",):
            pass
        else:
            if have:
                n = total + cur
                out.add(str(n))
                if n >= 10:
                    out.add(str(n))
            cur, total, have = 0, 0, False
    return out


def numbers_traceable(text: str, transcript_words: list[str]) -> tuple[bool, list[str]]:
    """Every number in `text` must be spoken in the transcript (as digits or as number words).  Returns (ok, missing)."""
    spoken_txt = " ".join(transcript_words)
    spoken_digits = {re.sub(r"[.,]", "", n) for n in numbers_in(spoken_txt)}
    spoken_digits |= {n.replace(".", "").replace(",", "") for n in numbers_in(spoken_txt)}
    spoken_digits |= words_to_digits(transcript_words)
    spoken_decimals = set(numbers_in(spoken_txt))
    missing = []
    for n in numbers_in(text):
        flat = re.sub(r"[.,]", "", n)
        if n in spoken_decimals or flat in spoken_digits:
            continue
        missing.append(n)
    return (not missing), missing


def topic_keyword(words: list[dict], title: str = "") -> str:
    """Most informative single word of the clip (finance ticker strip).  Never invents: it is a spoken word."""
    from collections import Counter
    stop = set("yang dan di ke dari ini itu aku kamu lu lo gue gua kita kami kalian dia mereka saya untuk dengan pada atau juga bisa jadi tapi karena kalau "
               "kalo ada tidak enggak nggak gak ga bukan sama buat udah sudah belum lagi mau harus akan nanti banget sekali gitu gini terus terus kan sih dong "
               "yaitu lebih paling masih tetap orang the and for that this with you are was have not but what how why".split())
    cnt: Counter = Counter()
    for w in words:
        t = re.sub(r"[^\w]", "", str(w.get("text") or w.get("t") or ""))
        if len(t) < 4 or t.lower() in stop or t.isdigit() or str(w.get("text", "")).startswith("["):
            continue
        weight = 1.0 + (1.5 if t.lower() in CURRENCY else 0) + (0.8 if t[:1].isupper() else 0) + min(1.0, len(t) / 10)
        cnt[t.upper()] += weight
    return cnt.most_common(1)[0][0] if cnt else ""


# ---------------------------------------------------------------------------------------------------------------------------------
# director persona text (appended to ai_director prompts)
# ---------------------------------------------------------------------------------------------------------------------------------
def director_fragment(tpl: dict, kind: str) -> str:
    """kind: scan | hook | plan.  Empty for podcast (so the podcast prompts stay byte-identical)."""
    d = tpl["director"]
    parts = []
    if d["persona"]:
        parts.append(d["persona"].strip())
    frag = {"scan": d["moment_prompt"], "hook": d["hook_prompt"], "plan": d["plan_prompt"]}.get(kind, "")
    if frag:
        parts.append(frag.strip())
    if d["safety_rules"]:
        parts.append("SAFETY RULES (hard): " + " ".join(f"({i}) {r.strip()}" for i, r in enumerate(d["safety_rules"], 1)))
    return ("\n\nTEMPLATE: " + tpl["name"].upper() + "\n" + "\n".join(parts) + "\n") if parts else ""


# ---------------------------------------------------------------------------------------------------------------------------------
# auto detection
# ---------------------------------------------------------------------------------------------------------------------------------
_FIN_RE = re.compile(r"\b(saham|ihsg|reksadana|reksa dana|obligasi|inflasi|suku bunga|bunga bank|dividen|investasi|investor|ekonomi|rupiah|dolar|kurs|"
                     r"bitcoin|crypto|kripto|trading|cuan|portofolio|kpr|cicilan|deposito|tabungan|gaji|pajak|bursa|laba|rugi|stock|stocks|market|invest|"
                     r"inflation|interest rate|earnings|portfolio|dividend|bond|etf|fed|gdp|revenue|valuation|dana darurat)\b", re.I)
_VT_RE = re.compile(r"\b(vtuber|hololive|nijisanji|holo|chat|chuu|superchat|super chat|stream|streaming|oshi|kawaii|senpai|avatar|live2d|model 3d|"
                    r"debut|3d live|karaoke|subathon|membership|gen \d|kobo|moona|iofi|reine|risu|ollie|anya|kaela|zeta|ame|gura|calli|kiara|ina|mori)\b", re.I)


def detect_template(transcript, title: str = "", channel: str = "", frames=None, *, use_llm: bool = True) -> dict:
    """-> {template, confidence 0-1, why, method}.  Keyword score first; when it is not decisive the router's text chain (llm_json) decides
    from the transcript head + title + channel (+ frame hint).  Sample frames (paths) only feed a cheap heuristic: lots of flat-coloured,
    face-less anime-style images are not decided here (frames are accepted so a vision pass can be added)."""
    if isinstance(transcript, list):
        text = " ".join(str(w.get("text") or w.get("t") or w) if isinstance(w, dict) else str(w) for w in transcript)
    else:
        text = str(transcript or "")
    text = text[:12000]
    blob = f"{title} {channel} {text}"
    fin = len(_FIN_RE.findall(blob))
    vt = len(_VT_RE.findall(blob))
    nums = len(re.findall(r"\b\d[\d.,]*\s?(%|persen|rb|ribu|juta|miliar|triliun|rp)\b", blob, re.I))
    n_words = max(60, len(text.split()))
    fin_s = (fin + nums * 0.7) / (n_words / 100.0)
    vt_s = vt / (n_words / 100.0) + (3.0 if re.search(r"vtuber|hololive|nijisanji|live2d", f"{title} {channel}", re.I) else 0.0)
    why = f"keywords: finance {fin} (+{nums} figures), vtuber {vt}"
    heur = ("finance", min(0.95, 0.5 + fin_s * 0.12)) if fin_s >= 1.2 and fin_s > vt_s * 1.5 else \
           ("vtuber", min(0.95, 0.5 + vt_s * 0.12)) if vt_s >= 1.2 and vt_s > fin_s * 1.5 else None
    if heur and heur[1] >= 0.8:
        return {"template": heur[0], "confidence": round(heur[1], 2), "why": why, "method": "keywords"}
    if use_llm and text.strip():
        try:
            import ai_director as ad
            avail = ", ".join(f"{t['id']} ({t['description'][:70]})" for t in list_templates())
            system = ("You pick the Short-form video template for a YouTube source. Templates: " + avail +
                      ". podcast = talk/comedy podcasts and interviews; vtuber = virtual-YouTuber / anime-avatar streams and collabs; "
                      "finance = money, investing, economy explainers. Reply JSON {\"template\":\"<id>\",\"confidence\":0-1,\"why\":\"one sentence\"}. "
                      "If unsure choose podcast with low confidence.")
            user = f"Title: {title}\nChannel: {channel}\nFrames: {len(frames or [])} sample frames provided\nTranscript head:\n{text[:3500]}"
            res, _meta = ad.llm_json("template_detect", system, user, max_tokens=300, temperature=0.1)
            tid = str(res.get("template", "")).lower()
            if tid in {t["id"] for t in list_templates()}:
                conf = float(res.get("confidence", 0.6) or 0.6)
                return {"template": tid, "confidence": round(max(0.0, min(1.0, conf)), 2), "why": f"{why}; LLM: {str(res.get('why', ''))[:160]}", "method": "llm"}
        except Exception as exc:  # noqa: BLE001
            why += f"; LLM unavailable ({type(exc).__name__})"
    if heur:
        return {"template": heur[0], "confidence": round(heur[1], 2), "why": why, "method": "keywords"}
    return {"template": "podcast", "confidence": 0.5, "why": why + "; default", "method": "default"}


def meta_titles(hook: str, title_en: str = "", title_id: str = "") -> dict:
    return {"hook": hook, "title_en": title_en, "title_id": title_id}


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "validate":
        for t in list_templates():
            ws: list[str] = []
            load_template(t["id"], warnings=ws)
            print(t["id"], "OK" if not ws else ws)
    else:
        print(json.dumps(list_templates(), indent=1))
