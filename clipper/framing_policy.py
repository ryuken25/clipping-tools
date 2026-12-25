"""framing_policy: who-is-talking -> framing blocks.  PURE functions (no I/O, no model, no clock), so they are easy to unit test.

    auto_framing(turns, people, duration, cfg=None, s=0.0, e=None) -> [{"s","e","target","zoom"}]     (framing_auto.json)
    apply_speaker_fixes(turns, fixes)                              -> turns with the user's "actually X is talking here" applied
    word_pids(words, turns)                                        -> pid per word (nearest / largest-overlap turn)
    scale_of(target)                                               -> "close" | "duo" | "wide"   (calm-rhythm scale classes)
    rhythm_warnings(blocks, min_block_s, min_scale_gap_s)          -> indexes of blocks that break the calm rhythm (UI helper)
    DEFAULT_MULTI                                                   -> the framing.multi defaults (same keys as templates\\*.json)

Inputs
    turns   [{"s","e","pid","conf"?,"backchannel"?,"overlap"?}]  clip-relative seconds
    people  [{"pid","visual"}]  visual None/"null" = nobody to show on screen (guest on Discord, off-screen) -> offscreen_policy
Targets (the exact JSON of framing_auto.json):
    {"type":"face","pid":"p2"} | {"type":"duo","pids":["p0","p3"]} | {"type":"grid","pids":[...]} | {"type":"wide"} | {"type":"manual","box":[x,y,w,h]}

Algorithm: drop backchannel and turns < min_turn_s; a long single turn = close-up; a rapid exchange
(every turn < rapid_turn_max_s, gaps < rapid_gap_max_s) between exactly 2 people = 2-up; 3+ people, or >= 3 people talking at once = grid
(max_people_grid, more = wide); an off-screen speaker follows offscreen_policy (hold | wide); blocks < min_block_s are merged into the
previous one; calm rhythm = at most one scale change (close <-> 2-up <-> wide/grid) per 4 s, otherwise the old scale is kept and only
the target inside that scale changes.
"""
from __future__ import annotations

import copy
from typing import Iterable

DEFAULT_MULTI: dict = {
    "min_turn_s": 1.0,
    "rapid_turn_max_s": 3.0,
    "rapid_gap_max_s": 0.8,
    "duo_layout": "stacked",
    "group_layout": "grid",
    "group_min_people": 3,
    "min_block_s": 1.2,
    "offscreen_policy": "hold",
    "max_people_grid": 6,
}
MIN_SCALE_GAP_S = 4.0          # calm rhythm: max 1 scale change per 4 s
SAME_PERSON_GAP_S = 1.0        # two turns of the same person closer than this are one turn
EPS = 1e-6


def multi_cfg(cfg: dict | None = None) -> dict:
    """Template `framing.multi` (or the whole template / the `framing` block) over the defaults; bad values fall back."""
    out = copy.deepcopy(DEFAULT_MULTI)
    src = cfg or {}
    if isinstance(src.get("framing"), dict):
        src = src["framing"]
    if isinstance(src.get("multi"), dict):
        src = src["multi"]
    for k, dv in DEFAULT_MULTI.items():
        v = src.get(k, dv)
        if isinstance(dv, bool) or v is None:
            continue
        if isinstance(dv, (int, float)):
            try:
                v = float(v) if isinstance(dv, float) else int(v)
            except (TypeError, ValueError):
                v = dv
            if v < 0:
                v = dv
        elif isinstance(dv, str):
            v = str(v)
        out[k] = v
    if out["offscreen_policy"] not in ("hold", "wide"):
        out["offscreen_policy"] = "hold"
    out["max_people_grid"] = max(2, min(6, int(out["max_people_grid"])))
    out["group_min_people"] = max(3, int(out["group_min_people"]))
    return out


# ------------------------------------------------------------------ targets
def face(pid: str) -> dict:
    return {"type": "face", "pid": pid}


def _pid_key(pid: str):
    s = str(pid)
    return (0, int(s[1:])) if s[:1] == "p" and s[1:].isdigit() else (1, s)


def duo(pids: Iterable[str]) -> dict:
    return {"type": "duo", "pids": sorted(dict.fromkeys(pids), key=_pid_key)}


def grid(pids: Iterable[str]) -> dict:
    return {"type": "grid", "pids": sorted(dict.fromkeys(pids), key=_pid_key)}


WIDE = {"type": "wide"}


def scale_of(target: dict) -> str:
    t = (target or {}).get("type")
    return "close" if t in ("face", "manual") else "duo" if t == "duo" else "wide"


def same_target(a: dict, b: dict) -> bool:
    return a == b


# ------------------------------------------------------------------ turns
def _visible(people: list[dict]) -> set[str]:
    return {p["pid"] for p in people if p.get("visual") not in (None, "null", "")}


def apply_speaker_fixes(turns: list[dict], fixes: list[dict] | None) -> list[dict]:
    """The user said "in s..e the speaker is actually pid": carve that range out of every turn and insert the fixed turn.
    Later fixes win over earlier ones. Returns new, time-sorted turns (inputs are not mutated)."""
    out = [dict(t) for t in turns]
    for fx in fixes or []:
        fs, fe, pid = float(fx["s"]), float(fx["e"]), fx["pid"]
        if fe - fs <= EPS:
            continue
        nxt = []
        for t in out:
            if t["e"] <= fs + EPS or t["s"] >= fe - EPS:
                nxt.append(t)
                continue
            if t["s"] < fs - EPS:
                nxt.append({**t, "e": fs})
            if t["e"] > fe + EPS:
                nxt.append({**t, "s": fe})
        nxt.append({"s": fs, "e": fe, "pid": pid, "conf": 1.0, "backchannel": False, "overlap": False, "fixed": True})
        out = nxt
    out.sort(key=lambda t: (t["s"], t["e"]))
    return out


def word_pids(words: list[dict], turns: list[dict], max_gap_s: float = 0.4) -> list[str | None]:
    """pid for each word {"s","e"} (clip time): the turn with the largest overlap; else the nearest turn within max_gap_s; else None."""
    res: list[str | None] = []
    for w in words:
        ws, we = float(w["s"]), float(w["e"])
        best, bo = None, 0.0
        near, nd = None, 1e9
        for t in turns:
            ov = min(we, t["e"]) - max(ws, t["s"])
            if ov > bo:
                best, bo = t["pid"], ov
            d = 0.0 if ov > 0 else min(abs(ws - t["e"]), abs(t["s"] - we))
            if d < nd:
                near, nd = t["pid"], d
        res.append(best if best is not None else (near if nd <= max_gap_s else None))
    return res


def mark_backchannel(turns: list[dict], min_turn_s: float) -> list[dict]:
    """backchannel = a turn shorter than min_turn_s (hmm, short laugh, "iya iya"). Existing flags are kept."""
    out = []
    for t in turns:
        t = dict(t)
        t["backchannel"] = bool(t.get("backchannel")) or (t["e"] - t["s"]) < min_turn_s - EPS
        t["overlap"] = bool(t.get("overlap"))
        out.append(t)
    return out


def _clean_turns(turns: list[dict], cfg: dict, s0: float, e0: float) -> list[dict]:
    """Drop backchannels / short turns, clip to [s0,e0], glue same-person turns separated by < SAME_PERSON_GAP_S."""
    keep = []
    for t in sorted(turns, key=lambda x: (x["s"], x["e"])):
        if t.get("backchannel") or (t["e"] - t["s"]) < cfg["min_turn_s"] - EPS:
            continue
        a, b = max(t["s"], s0), min(t["e"], e0)
        if b - a <= EPS:
            continue
        keep.append({"s": a, "e": b, "pid": t["pid"], "dur": t["e"] - t["s"]})
    merged: list[dict] = []
    for t in keep:
        p = merged[-1] if merged else None
        if p and p["pid"] == t["pid"] and t["s"] - p["e"] < SAME_PERSON_GAP_S:
            p["e"] = max(p["e"], t["e"])
            p["dur"] = p["dur"] + t["dur"] + max(0.0, t["s"] - p["e"])
            p["merged"] = True
        else:
            merged.append(dict(t))
    return merged


def _max_simultaneous(turns: list[dict], a: float, b: float) -> set[str]:
    """The largest set of different people talking at the same moment inside [a,b] (non-backchannel turns, raw timing)."""
    ev = []
    for t in turns:
        if t.get("backchannel"):
            continue
        x, y = max(t["s"], a), min(t["e"], b)
        if y - x > 0.25:
            ev.append((x, 1, t["pid"]))
            ev.append((y, -1, t["pid"]))
    ev.sort(key=lambda z: (z[0], z[1]))
    active: dict[str, int] = {}
    best: set[str] = set()
    for _, d, pid in ev:
        active[pid] = active.get(pid, 0) + d
        cur = {p for p, c in active.items() if c > 0}
        if len(cur) > len(best):
            best = cur
    return best


# ------------------------------------------------------------------ core
def _group_target(pids: list[str], visible: set[str], cfg: dict):
    """Target for a set of people that all matter in one block, after dropping off-screen ones. None = nobody visible."""
    vis = [p for p in pids if p in visible]
    n_all = len(set(pids))
    if n_all > cfg["max_people_grid"]:
        return WIDE
    if len(vis) == 0:
        return None
    if len(vis) == 1:
        return face(vis[0])
    if len(vis) == 2 and n_all == 2:
        return duo(vis)
    if len(vis) >= cfg["group_min_people"]:
        return grid(vis)
    return duo(vis[:2])


def _raw_blocks(turns: list[dict], all_turns: list[dict], visible: set[str], cfg: dict) -> list[dict]:
    """Per turn / rapid exchange -> {"s","e","target"|None,"people":set} (None = off-screen, resolved later)."""
    blocks: list[dict] = []
    i = 0
    n = len(turns)
    while i < n:
        j = i
        ppl = [turns[i]["pid"]]
        while (j + 1 < n and turns[j + 1]["s"] - turns[j]["e"] < cfg["rapid_gap_max_s"]
               and (turns[j]["e"] - turns[j]["s"]) < cfg["rapid_turn_max_s"] and (turns[j + 1]["e"] - turns[j + 1]["s"]) < cfg["rapid_turn_max_s"]
               and turns[j + 1]["pid"] != turns[j]["pid"]):
            j += 1
            ppl.append(turns[j]["pid"])
        uniq = list(dict.fromkeys(ppl))
        a, b = turns[i]["s"], turns[j]["e"]
        simul = _max_simultaneous(all_turns, a, b)
        if j > i and len(uniq) >= 2:
            who = uniq
            if len(simul) >= 3 and len(simul) > len(uniq):
                who = list(dict.fromkeys(uniq + sorted(simul, key=_pid_key)))
            tgt = _group_target(who, visible, cfg)
            blocks.append({"s": a, "e": b, "target": tgt, "who": who, "offscreen": tgt is None})
        else:
            pid = uniq[0]
            who = [pid]
            if len(simul) >= 3:                     # 3+ people talking over each other, even though one turn "won"
                who = sorted(simul, key=_pid_key)
                tgt = _group_target(who, visible, cfg)
            else:
                tgt = face(pid) if pid in visible else None
            blocks.append({"s": a, "e": b, "target": tgt, "who": who, "offscreen": tgt is None})
        i = j + 1
    return blocks


def _fill_and_resolve(blocks: list[dict], s0: float, e0: float, cfg: dict) -> list[dict]:
    """Close the gaps between blocks (hold the earlier one until the next turn starts) and resolve off-screen blocks with offscreen_policy."""
    if not blocks:
        return [{"s": s0, "e": e0, "target": copy.deepcopy(WIDE)}]
    blocks[0]["s"] = s0
    for k in range(len(blocks) - 1):
        blocks[k]["e"] = blocks[k + 1]["s"]
    blocks[-1]["e"] = e0
    prev = None
    out = []
    for b in blocks:
        tgt = b["target"]
        if tgt is None:
            tgt = copy.deepcopy(prev) if (cfg["offscreen_policy"] == "hold" and prev is not None) else copy.deepcopy(WIDE)
        out.append({"s": b["s"], "e": b["e"], "target": tgt, "who": b.get("who", [])})
        prev = tgt
    return out


def _merge_same(blocks: list[dict]) -> list[dict]:
    out: list[dict] = []
    for b in blocks:
        if out and out[-1]["target"] == b["target"]:
            out[-1]["e"] = b["e"]
            out[-1]["who"] = list(dict.fromkeys(out[-1].get("who", []) + b.get("who", [])))
        else:
            out.append(dict(b))
    return out


def _absorb_short(blocks: list[dict], min_block_s: float) -> list[dict]:
    """A block shorter than min_block_s is merged into the previous block (the first one into the next)."""
    changed = True
    blocks = [dict(b) for b in blocks]
    while changed and len(blocks) > 1:
        changed = False
        for k, b in enumerate(blocks):
            if b["e"] - b["s"] < min_block_s - EPS:
                if k > 0:
                    blocks[k - 1]["e"] = b["e"]
                else:
                    blocks[1]["s"] = b["s"]
                del blocks[k]
                changed = True
                break
    return _merge_same(blocks)


def _retarget_in_scale(old: dict, want: dict, who: list[str], visible: set[str], cfg: dict) -> dict:
    """The new block wants another scale but the calm rhythm forbids it: keep old scale, move the target inside it."""
    sc = scale_of(old)
    if sc == "wide":
        return old                                              # grid / wide already show everybody
    focus = [p for p in who if p in visible]
    if sc == "close":
        if want.get("type") == "face":
            return want
        if focus:
            return face(focus[0])
        return old
    # duo kept: make sure the new speaker is on screen, replace the other one by the person he talks with
    pair = list(old.get("pids", []))
    want_p = [p for p in focus if p in pair]
    if len(want_p) == len(set(focus)) or not focus:
        return old
    newp = [p for p in focus if p not in pair]
    keep = [p for p in pair if p in focus] or pair[:1]
    return duo((newp[:1] + keep)[:2]) if newp else old


def _enforce_rhythm(blocks: list[dict], visible: set[str], cfg: dict, s0: float) -> list[dict]:
    out: list[dict] = []
    last_change = -1e9
    for b in blocks:
        b = dict(b)
        if out:
            prev = out[-1]["target"]
            if scale_of(b["target"]) != scale_of(prev):
                if b["s"] - last_change < MIN_SCALE_GAP_S - EPS:
                    b["target"] = _retarget_in_scale(prev, b["target"], b.get("who", []), visible, cfg)
                else:
                    last_change = b["s"]
        out.append(b)
    return _merge_same(out)


def auto_framing(turns: list[dict], people: list[dict], duration: float, cfg: dict | None = None, s: float = 0.0, e: float | None = None) -> list[dict]:
    """The full policy. Returns blocks covering exactly [s, e] (default 0..duration), sorted, no gaps, adjacent blocks never equal."""
    c = multi_cfg(cfg)
    s0 = float(s)
    e0 = float(duration if e is None else e)
    if e0 - s0 <= EPS:
        return []
    visible = _visible(people)
    all_turns = [dict(t) for t in turns if t["e"] > s0 and t["s"] < e0]
    clean = _clean_turns(all_turns, c, s0, e0)
    raw = _raw_blocks(clean, all_turns, visible, c)
    blocks = _fill_and_resolve(raw, s0, e0, c)
    blocks = _merge_same(blocks)
    for _ in range(3):
        before = [(b["s"], b["e"], b["target"]) for b in blocks]
        blocks = _absorb_short(blocks, c["min_block_s"])
        blocks = _enforce_rhythm(blocks, visible, c, s0)
        blocks = _absorb_short(blocks, c["min_block_s"])
        if [(b["s"], b["e"], b["target"]) for b in blocks] == before:
            break
    return [{"s": round(b["s"], 3), "e": round(b["e"], 3), "target": b["target"], "zoom": 1.0} for b in blocks]


def rhythm_warnings(blocks: list[dict], min_block_s: float = 1.2, min_scale_gap_s: float = MIN_SCALE_GAP_S) -> list[dict]:
    """Calm-rhythm violations (not blocking): scale change < min_scale_gap_s after the previous scale change, or a block < min_block_s."""
    out = []
    last = -1e9
    for i, b in enumerate(blocks):
        if i and scale_of(b["target"]) != scale_of(blocks[i - 1]["target"]):
            if b["s"] - last < min_scale_gap_s - EPS:
                out.append({"index": i, "s": b["s"], "code": "scale_change_too_soon", "message": f"Perubahan skala kurang dari {min_scale_gap_s:g} dtk dari perubahan sebelumnya."})
            last = b["s"]
        if b["e"] - b["s"] < min_block_s - EPS:
            out.append({"index": i, "s": b["s"], "code": "block_too_short", "message": f"Blok kurang dari {min_block_s:g} dtk."})
    return out


def speaking_time(turns: list[dict], s: float, e: float) -> dict[str, float]:
    """Seconds spoken per pid inside [s,e] (backchannels count; used to pick the dominant person)."""
    acc: dict[str, float] = {}
    for t in turns:
        ov = min(e, t["e"]) - max(s, t["s"])
        if ov > 0:
            acc[t["pid"]] = acc.get(t["pid"], 0.0) + ov
    return acc
