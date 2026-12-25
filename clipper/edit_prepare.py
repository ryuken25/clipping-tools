"""edit_prepare: build renders\\<name>\\edit\\ for a clip (FASE 3).  Also the clip -> source time mapping (jump cuts!) every other part uses.

    prepare_edit(clip_id, progress=..., force=False) -> summary dict   (used by POST /api/clips/<id>/prepare-edit as a job)
    python edit_prepare.py <clip_id> [--force]

Files written in <render dir>\\edit\\ :
    speakers.json       {"people":[{pid,name,talent_id,color,track_id,visual}], "turns":[{s,e,pid,conf,backchannel,overlap}], "words":[{w,s,e,pid}], "meta":{...}}
    faces.json          {"kind","tracks":[{track_id,pid,kind,thumb,samples:[{t,box:[x,y,w,h],conf}], + P1 metadata: shots,n_shots,n_tracklets,mean_conf,median_h_px,emb_quality,
                         rel_h,static_range,minor,minor_reason,emb_id}], "tracker":{...}, "shots":[{id,s,e,cam}], "merge_suggestions":[{a,b,cos}]}   (samples every 0.08 s; box in SOURCE pixels)
    track_embeddings.json  {"<track_id>":[512 floats]}  ArcFace identity of each track (P1)
    framing_auto.json   [{s,e,target,zoom}]
    captions_auto.json  [{id,s,e,pid,words:[{w,s,e,kw}]}]
    proxy.mp4           full source frame, 540p, the same timeline as the clip (jump cuts applied), audio of the final clip
    meta.json           source mapping: source_id, start, pieces [[a,b]...] (source frames relative to start, in output order), fps, src size, timings
    thumbs\\t<track_id>.jpg
Everything times is clip-relative seconds (0 = first frame of the rendered mp4). No LLM is called; the speaker analysis comes from the per-source cache.
"""
from __future__ import annotations

import difflib
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

import clipdata
import db
import edit_core as EC
import framing_policy as FP
import speakers as SP

HERE = Path(__file__).resolve().parent
FPS = 25
PREP_VERSION = 2


class PrepareError(Exception):
    def __init__(self, code: str, message: str, http: int = 400):
        super().__init__(message)
        self.code, self.http = code, http


# ------------------------------------------------------------------ source mapping
def parse_pieces(filter_txt: str) -> list[tuple[int, int]]:
    """Source frame ranges (relative to the render's source start) of the main video chain, in OUTPUT order."""
    head = filter_txt.split(";\n", 1)[0] if filter_txt.lstrip().startswith("[0:v]") else filter_txt
    pieces = [(int(a), int(b)) for a, b in re.findall(r"trim=start_frame=(\d+):end_frame=(\d+)", filter_txt)]
    # the chain of the video concat is the first block; later blocks (brand, stickers) never use start_frame trims
    return [p for p in pieces if p[1] > p[0]]


def piece_table(pieces: list[tuple[int, int]]) -> list[tuple[int, int, int]]:
    out, off = [], 0
    for a, b in pieces:
        out.append((a, b, off))
        off += b - a
    return out


def total_frames(pieces) -> int:
    return sum(b - a for a, b in pieces)


def src_to_clip(s_abs: float, e_abs: float, pieces, start: float) -> list[tuple[float, float]]:
    """Source interval (absolute seconds) -> list of clip intervals (a source stretch can appear twice: cold open + later)."""
    out = []
    ra, rb = (s_abs - start) * FPS, (e_abs - start) * FPS
    for a, b, off in piece_table(pieces):
        lo, hi = max(a, ra), min(b, rb)
        if hi - lo > 1e-6:
            out.append(((off + lo - a) / FPS, (off + hi - a) / FPS))
    return out


def clip_to_src(c0: float, c1: float, pieces, start: float) -> list[tuple[float, float]]:
    """Clip interval (seconds) -> list of absolute source intervals (one per piece it touches)."""
    out = []
    f0, f1 = c0 * FPS, c1 * FPS
    for a, b, off in piece_table(pieces):
        lo, hi = max(off, f0), min(off + (b - a), f1)
        if hi - lo > 1e-6:
            out.append((start + (a + lo - off) / FPS, start + (a + hi - off) / FPS))
    return out


def snapped_start(start: float) -> float:
    return math.ceil(start * FPS - 1e-6) / FPS


_AC = db._AC


def source_id_of_clip(row) -> str | None:
    m = _AC.match(row["slug"] or "")
    if m:
        return m["vid"]
    m = re.search(r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})", row["source_url"] or "")
    return m.group(1) if m else None


def source_start_of_clip(row) -> float | None:
    if row["source_start_s"] is not None:
        return float(row["source_start_s"])
    m = _AC.match(row["slug"] or "")
    if not m:
        return None
    rep = db._ac_report(m["vid"], m["stamp"])
    for c in (rep or {}).get("clips", []):
        if c.get("index") == int(m["idx"]) and c.get("source_start") is not None:
            return float(c["source_start"])
    return None


def find_filter(d: Path) -> Path | None:
    exact = d / f"{d.name}-filter.txt"
    if exact.is_file():
        return exact
    c = sorted(d.glob("*-filter.txt"))
    return c[0] if c else None


def clip_context(row) -> dict:
    d = Path(row["file_path"]).parent
    sid = source_id_of_clip(row)
    if not sid:
        raise PrepareError("no_source", "Klip ini tidak punya video sumber yang dikenal (render manual); Edit Video belum bisa.", 422)
    src = HERE / "sources" / sid / "source.mp4"
    if not src.is_file():
        raise PrepareError("source_missing", f"File sumber tidak ada: sources\\{sid}\\source.mp4", 422)
    start = source_start_of_clip(row)
    flt = find_filter(d)
    if start is None or flt is None:
        raise PrepareError("no_mapping", "Tidak ada peta waktu klip -> sumber (filter graph atau source_start hilang).", 422)
    pieces = parse_pieces(flt.read_text(encoding="utf-8", errors="replace"))
    if not pieces:
        raise PrepareError("no_mapping", "Filter graph klip tidak berisi potongan video yang bisa dibaca.", 422)
    dur = total_frames(pieces) / FPS
    return {"dir": d, "source_id": sid, "source": src, "start": snapped_start(start), "pieces": pieces, "duration": round(dur, 2),
            "template": row["template"] or "podcast", "slug": row["slug"], "mp4": Path(row["file_path"]), "channel": row["channel"]}


# ------------------------------------------------------------------ transcript words
def load_source_words(source_id: str) -> list[dict]:
    p = HERE / "sources" / source_id / "transcript-segments.json"
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    out = []
    for seg in (data if isinstance(data, list) else data.get("segments", [])):
        for w in seg.get("words", []):
            t = str(w.get("text", "")).strip()
            if t:
                out.append({"w": t, "s": float(w["start"]), "e": float(w["end"])})
    return out


def map_words(words: list[dict], pieces, start: float) -> list[dict]:
    """Source words -> clip words (a word inside the cold open appears twice). Sorted by clip time."""
    out = []
    lo = start - 1.0
    hi = start + total_span(pieces) / FPS + 1.0
    for w in words:
        if w["e"] < lo or w["s"] > hi:
            continue
        best = None
        for (cs, ce) in src_to_clip(w["s"], w["e"], pieces, start):
            if best is None or (ce - cs) > (best[1] - best[0]):
                best = (cs, ce)
        # a word cut in half by a jump cut: both halves map, keep every mapped stretch with >= 40 ms of the word
        for (cs, ce) in src_to_clip(w["s"], w["e"], pieces, start):
            if ce - cs >= 0.04 or (best and (cs, ce) == best):
                out.append({"w": w["w"], "s": round(cs, 3), "e": round(ce, 3)})
    out.sort(key=lambda x: (x["s"], x["e"]))
    return out


def total_span(pieces) -> int:
    return max((b for a, b in pieces), default=0)


def teaser_seconds(rdir) -> float:
    """Length of the muted opening teaser (intro.mode teaser) from the render's -meta.json, 0.0 when there is none.  Its words are not captioned."""
    try:
        for f in Path(rdir).glob("*-meta.json"):
            tm = (EC.read_json(f, {}) or {}).get("teaser") or {}
            if tm.get("on"):
                return float(tm.get("seconds") or 0.0)
    except Exception:  # noqa: BLE001
        pass
    return 0.0


def drop_teaser_words(cwords: list[dict], seconds: float) -> list[dict]:
    return [w for w in cwords if w["s"] >= seconds - 0.02] if seconds > 0 else cwords


# ------------------------------------------------------------------ turns
def build_turns(diar: dict, pieces, start: float, min_turn_s: float) -> list[dict]:
    segs = []
    for sg in diar.get("segments", []):
        pid = "p" + sg["speaker"].split("_")[1]
        for cs, ce in src_to_clip(sg["s"], sg["e"], pieces, start):
            if ce - cs > 0.04:
                segs.append({"s": cs, "e": ce, "pid": pid, "conf": sg.get("conf", 0.7), "overlap": bool(sg.get("overlap"))})
    segs.sort(key=lambda x: (x["s"], x["e"]))
    merged: list[dict] = []
    for t in segs:
        p = merged[-1] if merged else None
        if p and p["pid"] == t["pid"] and t["s"] - p["e"] < 0.06:
            p["e"] = max(p["e"], t["e"])
            p["conf"] = round((p["conf"] + t["conf"]) / 2, 3)
            p["overlap"] = p["overlap"] or t["overlap"]
        else:
            merged.append(dict(t))
    marked = FP.mark_backchannel(merged, min_turn_s)
    return [{"s": r25(t["s"]), "e": r25(t["e"]), "pid": t["pid"], "conf": round(float(t.get("conf", 0.7)), 3), "backchannel": t["backchannel"], "overlap": t["overlap"]}
            for t in marked if r25(t["e"]) - r25(t["s"]) >= 0.04]


def r25(t):
    return EC.r25(t)


# ------------------------------------------------------------------ captions
def parse_srt(text: str) -> list[dict]:
    out = []
    for blk in re.split(r"\n\s*\n", text.strip().replace("\r\n", "\n")):
        lines = [l for l in blk.split("\n") if l.strip()]
        if len(lines) < 2:
            continue
        m = re.search(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)", " ".join(lines[:2]))
        if not m:
            continue
        g = [int(x) for x in m.groups()]
        s = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000
        e = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000
        txt = " ".join(lines[2:] if re.match(r"^\d+$", lines[0]) else lines[1:])
        out.append({"s": s, "e": e, "text": re.sub(r"\s+", " ", txt).strip()})
    return out


def _ass_ts(x: str) -> float:
    h, m, s = x.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def parse_ass_kw(text: str) -> list[dict]:
    """Per Dialogue event of the 'Cap' (podcast) style: [{"s","e","tokens":[(word, colour)]}]. Comic (vtuber) captions have no keyword colour."""
    ev = []
    for line in text.splitlines():
        if not line.startswith("Dialogue:"):
            continue
        parts = line.split(",", 9)
        if len(parts) < 10 or parts[3].strip() != "Cap":
            continue
        body = parts[9]
        col = "FFFFFF"
        toks = []
        pos = 0
        for m in re.finditer(r"\{[^}]*\}", body):
            chunk = body[pos:m.start()]
            for w in re.split(r"\s+|\\N", chunk):
                if w.strip():
                    toks.append((w.strip(), col))
            c = re.search(r"\\1c&H([0-9A-Fa-f]{6})&", m.group(0))
            if c:
                col = c.group(1).upper()
            pos = m.end()
        for w in re.split(r"\s+|\\N", body[pos:]):
            if w.strip():
                toks.append((w.strip(), col))
        try:
            ev.append({"s": _ass_ts(parts[1]), "e": _ass_ts(parts[2]), "tokens": toks})
        except ValueError:
            continue
    return ev


def _norm(w: str) -> str:
    return re.sub(r"[^0-9a-z]", "", w.lower())


def align_tokens(tokens: list[str], s: float, e: float, cwords: list[dict]) -> list[dict]:
    """Word timing of a caption card: tokens matched in order against the mapped transcript words near s..e (equal / similar text);
    unmatched tokens are interpolated by character length between their neighbours."""
    cand = [w for w in cwords if w["e"] > s - 0.25 and w["s"] < e + 0.25]
    res: list[dict | None] = [None] * len(tokens)
    j = 0
    for i, tk in enumerate(tokens):
        nt = _norm(tk)
        if not nt:
            continue
        for k in range(j, min(len(cand), j + 6)):
            nc = _norm(cand[k]["w"])
            if nc and (nc == nt or difflib.SequenceMatcher(None, nc, nt).ratio() >= 0.75):
                res[i] = (max(s, cand[k]["s"]), min(e, cand[k]["e"]))
                j = k + 1
                break
    # monotonic fix + interpolation of the gaps (KUALITAS WP9: such a word is MARKED `interp`, never passed off as measured; clips with a captions sidecar do not come here)
    out = []
    interp: list[bool] = []
    i = 0
    n = len(tokens)
    prev_end = s
    while i < n:
        if res[i] is not None:
            a, b = res[i]
            a = max(a, prev_end)
            b = max(b, a + 0.04)
            out.append((a, b))
            interp.append(False)
            prev_end = b
            i += 1
            continue
        k = i
        while k < n and res[k] is None:
            k += 1
        nxt = res[k][0] if k < n else e
        nxt = max(nxt, prev_end + 0.04 * (k - i))
        weights = [max(1, len(_norm(tokens[x]))) for x in range(i, k)]
        tot = sum(weights)
        t0 = prev_end
        for idx, x in enumerate(range(i, k)):
            t1 = t0 + (nxt - prev_end) * weights[idx] / tot
            out.append((t0, t1))
            interp.append(True)
            t0 = t1
        prev_end = nxt
        i = k
    return [{"s": r25(a), "e": max(r25(b), r25(a) + 0.04), **({"interp": True} if ip else {})} for (a, b), ip in zip(out, interp)]


def load_caption_sidecar(d: Path, slug: str | None = None) -> list[dict]:
    """`<slug>-captions.json` of the render (KUALITAS WP1/WP3): the shown words in OUTPUT seconds with ts_src / ragu / alt.  [] when the render has none (older clips)."""
    d = Path(d)
    p = d / f"{slug}-captions.json" if slug else next(iter(sorted(d.glob("*-captions.json"))), None)
    if p is None or not p.is_file():
        return []
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    ws = [w for w in (doc.get("words") or []) if isinstance(w, dict) and w.get("s") is not None and w.get("e") is not None and str(w.get("t", "")).strip()]
    return sorted(ws, key=lambda w: float(w["s"]))


def _side_meta(sw: dict) -> dict:
    """The part of a sidecar word the editor needs: where its timing came from, why it is doubtful, what else it could be."""
    out = {}
    if sw.get("ts_src"):
        out["ts_src"] = str(sw["ts_src"])
    ragu = [str(x) for x in (sw.get("ragu") or [])] if isinstance(sw.get("ragu"), list) else (["ragu"] if sw.get("ragu") else [])
    if ragu:
        out["ragu"] = ragu
    if sw.get("alt"):
        out["alt"] = [str(x) for x in sw["alt"]][:3]
    if sw.get("ragu_timing"):
        out["ragu_timing"] = True
    said = str(sw.get("said") or "")
    if said and _norm(said) != _norm(str(sw.get("t", ""))):
        out["said"] = said
    return out


def build_captions(ctx: dict, cwords: list[dict], turns: list[dict]) -> list[dict]:
    d = ctx["dir"]
    srt = next(iter(sorted(d.glob("*.srt"))), None)
    cues = parse_srt(srt.read_text(encoding="utf-8", errors="replace")) if srt else []
    ass = next(iter(sorted(d.glob("*.ass"))), None)
    ev = parse_ass_kw(ass.read_text(encoding="utf-8", errors="replace")) if ass else []
    if not cues:                                               # no srt: 3-word cards from the mapped words
        cues, buf = [], []
        for w in cwords:
            if buf and (len(buf) >= 3 or w["s"] - buf[-1]["e"] > 0.7):
                cues.append({"s": buf[0]["s"], "e": buf[-1]["e"], "text": " ".join(x["w"] for x in buf)})
                buf = []
            buf.append(w)
        if buf:
            cues.append({"s": buf[0]["s"], "e": buf[-1]["e"], "text": " ".join(x["w"] for x in buf)})
    caps = []
    dur = ctx["duration"]
    side_w = load_caption_sidecar(d, ctx.get("slug"))
    for i, c in enumerate(cues):
        s, e = r25(max(0.0, c["s"])), r25(min(dur, c["e"]))
        if e - s < 0.04:
            continue
        toks = c["text"].split()
        if not toks:
            continue
        evs_t = [x for x in ev if x["s"] >= c["s"] - 0.06 and x["e"] <= c["e"] + 0.06 and len(x["tokens"]) == len(toks)]
        evs_t.sort(key=lambda x: x["s"])
        sw = [w for w in side_w if s - 0.08 <= float(w["s"]) < e + 0.08]
        side_ok = len(sw) == len(toks) and all(_norm(a_["t"]) == _norm(b_) or difflib.SequenceMatcher(None, _norm(a_["t"]), _norm(b_)).ratio() >= 0.75 for a_, b_ in zip(sw, toks))
        if side_ok:                                              # WP9: measured word times + ts_src / ragu / alt of the render's own captions sidecar, no spreading
            tms = [{"s": r25(w["s"]), "e": max(r25(w["e"]), r25(w["s"]) + 0.04), "meta": _side_meta(w)} for w in sw]
        elif ev and len(evs_t) == len(toks):                       # the burned ASS has one event per word: that IS the on-screen word timing
            tms = [{"s": r25(x["s"]), "e": max(r25(x["e"]), r25(x["s"]) + 0.04)} for x in evs_t]
        else:
            tms = align_tokens(toks, s, e, cwords)
        kws = [False] * len(toks)
        evs = [x for x in ev if x["s"] >= c["s"] - 0.06 and x["e"] <= c["e"] + 0.06 and len(x["tokens"]) == len(toks)]
        for x in evs:
            for k, (_, col) in enumerate(x["tokens"]):
                if col not in ("FFFFFF", "000000"):
                    kws[k] = True
        pid = EC._dominant_pid(turns, s, e)
        caps.append({"id": f"c{len(caps) + 1:02d}", "s": s, "e": e, "pid": pid,
                     "words": [{"w": t, "s": tm["s"], "e": min(tm["e"], e), "kw": kws[k], **tm.get("meta", {}), **({"ts_src": "interpolated"} if tm.get("interp") else {})}
                               for k, (t, tm) in enumerate(zip(toks, tms))]})
    # cards must not overlap (the srt of this pipeline overlaps by a few ms): trim the earlier card
    for a, b in zip(caps, caps[1:]):
        if a["e"] > b["s"]:
            a["e"] = max(a["s"] + 0.04, b["s"])
            for w in a["words"]:
                w["e"] = min(w["e"], a["e"])
                w["s"] = min(w["s"], a["e"] - 0.04) if w["s"] >= a["e"] else w["s"]
    return caps


def alignment_score(cues: list[dict], cwords: list[dict]) -> float:
    hit = tot = 0
    for c in cues:
        toks = [_norm(t) for t in c["text"].split() if _norm(t)]
        near = {_norm(w["w"]) for w in cwords if w["e"] > c["s"] - 0.5 and w["s"] < c["e"] + 0.5}
        for t in toks:
            tot += 1
            hit += t in near
    return hit / tot if tot else 1.0


# ------------------------------------------------------------------ proxy
def make_proxy(ctx: dict, dest: Path, progress=lambda p, m="": None, height: int = 540) -> dict:
    """The full source frame at `height` p on the clip's timeline (jump cuts applied), audio of the final clip.  540 = proxy.mp4 (editor player + 540p preview),
    720 = proxy720.mp4 (built lazily by edit_render.ensure_proxy720 for the 'Preview 720p' toggle)."""
    pieces = ctx["pieces"]
    n = len(pieces)
    last = total_span(pieces)
    chain = ["[0:v]scale=-2:%d:flags=area,fps=25,setsar=1,split=%d%s" % (int(height), n, "".join(f"[s{i}]" for i in range(n)))]
    for i, (a, b) in enumerate(pieces):
        chain.append(f"[s{i}]trim=start_frame={a}:end_frame={b},setpts=PTS-STARTPTS[p{i}]")
    chain.append("".join(f"[p{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=0[v]")
    import os as _os
    tmp = dest.with_name(f"{dest.stem}.{_os.getpid()}-{int(time.time() * 1000) % 10 ** 8}.tmp.mp4")     # unique per builder: two builders of the same proxy (auto prepare + a click, two processes) never write one file
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-nostdin", "-ss", f"{ctx['start']:.3f}", "-t", f"{last / FPS + 0.2:.3f}", "-i", str(ctx["source"]),
           "-i", str(ctx["mp4"]), "-filter_complex", ";".join(chain), "-map", "[v]", "-map", "1:a:0?", "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
           "-pix_fmt", "yuv420p", "-r", "25", "-c:a", "aac", "-b:a", "96k", "-shortest", "-movflags", "+faststart", str(tmp)]
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    if r.returncode != 0 or not tmp.is_file():
        tmp.unlink(missing_ok=True)
        raise PrepareError("proxy_failed", f"ffmpeg gagal membuat {dest.name}: " + (r.stderr or "")[-300:], 500)
    tmp.replace(dest)
    return {"proxy_s": round(time.time() - t0, 1)}


# ------------------------------------------------------------------ lite mode (derived clips)
def is_lite(row) -> bool:
    """Clips made OUTSIDE the pipeline (compose_balmond_card.py / end_freeze.py outputs registered by register_derived.py): their picture is a concatenation of other
    renders, so the source-based mapping cannot work.  They get LITE edit data: proxy of the clip itself, captions from its srt/ass, no speakers / faces / framing,
    SFX editing on top of the clip's own audio."""
    try:
        import clip_versions
        return clip_versions.derived_info(row["slug"] or "", row["file_path"]) is not None
    except Exception:  # noqa: BLE001
        return False


def _probe_video(p: Path) -> dict:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,duration:format=duration", "-of", "json", str(p)],
                       capture_output=True, text=True)
    try:
        j = json.loads(r.stdout)
        st = (j.get("streams") or [{}])[0]
        dur = float(st.get("duration") or (j.get("format") or {}).get("duration") or 0)
        return {"w": int(st.get("width") or 1080), "h": int(st.get("height") or 1920), "duration": dur}
    except (ValueError, KeyError, TypeError):
        return {"w": 1080, "h": 1920, "duration": 0.0}


def prepare_lite(row, progress=lambda pct, msg="": None, force: bool = False) -> dict:
    mp4 = Path(row["file_path"])
    if not mp4.is_file():
        raise PrepareError("file_missing", "File mp4 klip tidak ada.", 404)
    d = mp4.parent
    edir = d / "edit"
    t_all = time.time()
    side = [p for p in sorted(d.glob("*.srt")) + sorted(d.glob("*.ass"))]
    sig = json.dumps([PREP_VERSION, "lite", mp4.stat().st_mtime, mp4.stat().st_size, [p.stat().st_mtime for p in side]])
    meta_old = EC.read_json(edir / "meta.json", {})
    if not force and meta_old.get("sig") == sig and all((edir / f).is_file() for f in ("speakers.json", "faces.json", "framing_auto.json", "captions_auto.json", "proxy.mp4")):
        return {"cached": True, "lite": True, "edit_dir": str(edir), **{k: meta_old.get(k) for k in ("duration", "n_people", "kind", "timings")}}
    progress(5, "lite: baca klip")
    pv = _probe_video(mp4)
    dur = round(float(row["duration_s"] or pv["duration"] or 0), 2) if (row["duration_s"] or pv["duration"]) else 0.0
    if pv["duration"] and abs(pv["duration"] - dur) > 0.5:
        dur = round(pv["duration"], 2)
    ctx = {"dir": d, "duration": dur}
    caps = build_captions(ctx, [], [])
    edir.mkdir(parents=True, exist_ok=True)
    progress(30, "lite: proxy.mp4 540p (dari klip itu sendiri, audio ikut)")
    t0 = time.time()
    tmp = edir / "proxy.tmp.mp4"
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-nostdin", "-i", str(mp4), "-vf", "scale=-2:540:flags=area,fps=25,setsar=1", "-c:v", "libx264",
           "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p", "-r", "25", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(tmp)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    if r.returncode != 0 or not tmp.is_file():
        raise PrepareError("proxy_failed", "ffmpeg gagal membuat proxy.mp4: " + (r.stderr or "")[-300:], 500)
    tmp.replace(edir / "proxy.mp4")
    proxy_s = round(time.time() - t0, 1)
    EC.write_json(edir / "speakers.json", {"people": [], "turns": [], "words": [],
                                           "meta": {"lite": True, "note": "klip turunan: tidak ada analisis pembicara / wajah; hanya SFX yang bisa diedit"}})
    EC.write_json(edir / "faces.json", {"kind": None, "fps": 12.5, "tracks": []})
    EC.write_json(edir / "framing_auto.json", [])
    EC.write_json(edir / "captions_auto.json", caps)
    timings = {"proxy_s": proxy_s, "total_s": round(time.time() - t_all, 1)}
    EC.write_json(edir / "meta.json", {"version": PREP_VERSION, "sig": sig, "clip_id": row["id"], "lite": True, "source_id": None, "start": None, "pieces": [], "fps": FPS,
                                       "duration": dur, "src_w": pv["w"], "src_h": pv["h"], "template": row["template"], "kind": None, "n_people": 0, "timings": timings,
                                       "speaker_backend": None, "mapping_note": "lite: klip turunan (komposisi / freeze), tanpa peta ke sumber", "created_at": db.now_iso()})
    progress(100, "selesai (lite)")
    return {"cached": False, "lite": True, "edit_dir": str(edir), "duration": dur, "n_people": 0, "kind": None, "timings": timings, "captions": len(caps)}


# ------------------------------------------------------------------ main
def _inputs_sig(ctx: dict, diar: dict) -> str:
    flt = find_filter(ctx["dir"])
    return json.dumps([PREP_VERSION, ctx["start"], ctx["pieces"], diar.get("created_at"), diar.get("backend"), flt.stat().st_mtime if flt else 0,
                       ctx["mp4"].stat().st_mtime])


def prepare_edit(clip_id: int, progress=lambda pct, msg="": None, force: bool = False) -> dict:
    row = clipdata.raw_row(clip_id)
    if not row:
        raise PrepareError("not_found", "Klip tidak ditemukan.", 404)
    if is_lite(row):
        return prepare_lite(row, progress, force)
    t_all = time.time()
    timings: dict = {}
    ctx = clip_context(row)
    edir = ctx["dir"] / "edit"
    cfg = SP.load_config()
    progress(3, "analisis speaker sumber (cache)")
    t0 = time.time()
    diar = SP.analyze_source(ctx["source_id"], progress=lambda p, m="": progress(3 + p * 0.25, m))
    if not diar.get("ok"):
        raise PrepareError("speaker_analysis_failed", "Analisis speaker gagal: " + str(diar.get("error")), 500)
    timings["source_speakers_s"] = round(time.time() - t0, 1)
    timings["source_speakers_cached"] = bool(diar.get("cached"))
    sig = _inputs_sig(ctx, diar)
    meta_old = EC.read_json(edir / "meta.json", {})
    if not force and meta_old.get("sig") == sig and all((edir / f).is_file() for f in ("speakers.json", "faces.json", "framing_auto.json", "captions_auto.json", "proxy.mp4")):
        return {"cached": True, "edit_dir": str(edir), **{k: meta_old.get(k) for k in ("duration", "n_people", "kind", "timings")}}

    people_src = SP.people_for_source(diar)
    progress(30, "peta waktu klip -> sumber, turn per orang")
    sw = load_source_words(ctx["source_id"])
    tz_s = teaser_seconds(ctx["dir"])
    cwords = drop_teaser_words(map_words(sw, ctx["pieces"], ctx["start"]), tz_s)
    turns = build_turns(diar, ctx["pieces"], ctx["start"], cfg["min_turn_s"])
    # sanity check of the mapping against the burned captions: shift the source start if the words do not line up
    srt = next(iter(sorted(ctx["dir"].glob("*.srt"))), None)
    mapping_note = ""
    if srt and sw:
        cues = parse_srt(srt.read_text(encoding="utf-8", errors="replace"))
        sc0 = alignment_score(cues, cwords)
        if sc0 < 0.6:
            best = (sc0, 0.0)
            for k in range(-50, 51, 2):
                if k == 0:
                    continue
                st = ctx["start"] + k * 0.04
                sc = alignment_score(cues, drop_teaser_words(map_words(sw, ctx["pieces"], st), tz_s))
                if sc > best[0] + 0.1:
                    best = (sc, k * 0.04)
            if best[1] != 0.0:
                ctx["start"] = round(ctx["start"] + best[1], 3)
                cwords = drop_teaser_words(map_words(sw, ctx["pieces"], ctx["start"]), tz_s)
                turns = build_turns(diar, ctx["pieces"], ctx["start"], cfg["min_turn_s"])
                mapping_note = f"source start shifted {best[1]:+.2f}s by caption alignment ({sc0:.2f} -> {best[0]:.2f})"
        timings["caption_alignment"] = round(alignment_score(cues, cwords), 3)
    spoken = FP.speaking_time([t for t in turns if not t["backchannel"]], 0, ctx["duration"])
    people = []
    for p in people_src:
        if spoken.get(p["pid"], 0.0) >= 0.8:
            people.append({"pid": p["pid"], "name": p["name"], "talent_id": p["talent_id"], "color": p["color"], "track_id": None, "visual": None,
                           "seconds": round(spoken[p["pid"]], 1)})
    people.sort(key=lambda p: int(p["pid"][1:]))
    keep = {p["pid"] for p in people}
    turns = [t for t in turns if t["pid"] in keep]

    # visual: face / avatar / tile tracks and the voice -> track association
    progress(35, "wajah / avatar dan korelasi gerak bibir")
    t0 = time.time()
    visual = {"kind": None, "tracks": [], "assignment": {}}
    try:
        import speaker_visual as SV
        kind = "avatar" if ctx["template"] == "vtuber" else "face"
        wav_cache: dict = {}

        def wav_fn(t0_, dur_):
            key = (round(t0_, 3), round(dur_, 3))
            if key not in wav_cache:
                wav_cache[key] = SP.decode_audio(ctx["source"], ctx["start"] + t0_, dur_)
            return wav_cache[key]
        visual = SV.analyze_clip_visual(ctx["source"], ctx["pieces"], ctx["start"], FPS, kind, wav_fn, [t for t in turns if not t["backchannel"]],
                                        [p["pid"] for p in people], progress=lambda p, m="": progress(35 + p * 0.4, m))
        if kind == "face" and not visual.get("tracks"):
            visual = SV.analyze_clip_visual(ctx["source"], ctx["pieces"], ctx["start"], FPS, "avatar", wav_fn, [t for t in turns if not t["backchannel"]],
                                            [p["pid"] for p in people], progress=lambda p, m="": progress(35 + p * 0.4, m))
        if kind == "avatar" and not visual.get("tracks"):
            visual = SV.analyze_clip_visual(ctx["source"], ctx["pieces"], ctx["start"], FPS, "face", wav_fn, [t for t in turns if not t["backchannel"]],
                                            [p["pid"] for p in people], progress=lambda p, m="": progress(35 + p * 0.4, m))
    except Exception as exc:  # noqa: BLE001 - visual analysis must never kill the prepare: people without a visual -> wide/hold
        visual = {"kind": None, "tracks": [], "assignment": {}, "error": f"{type(exc).__name__}: {str(exc)[:160]}"}
    timings["visual_s"] = round(time.time() - t0, 1)
    assign = visual.get("assignment") or {}
    assoc_scope = "clip"
    assoc_info = None
    gid_of: dict = {}                                          # local track id -> source-level identity id (track metadata `emb_id`)
    if visual.get("tracks"):                                   # the matrix over the WHOLE source beats the 20-30 s of one clip
        try:
            t1 = time.time()
            progress(76, "asosiasi suara -> wajah di seluruh sumber (cache per sumber)")
            assoc = source_assoc(ctx, diar, visual.get("kind") or "face", progress=lambda p, m="": progress(76 + p * 0.02, m))
            if assoc and any(v is not None for v in (assoc.get("assignment") or {}).values()):
                import speaker_visual as SVa
                ap = SVa.apply_source_association(visual, assoc, [p["pid"] for p in people])
                assign = ap["assignment"]
                gid_of = ap.get("gid_of_track") or {}
                assoc_scope = "source"
                assoc_info = {"windows": assoc.get("windows"), "frames": assoc.get("frames"), "matrix": assoc.get("matrix")}
            timings["source_association_s"] = round(time.time() - t1, 1)
        except Exception as exc:  # noqa: BLE001
            assoc_info = {"error": f"{type(exc).__name__}: {str(exc)[:160]}"}
    for p in people:
        tid = assign.get(p["pid"])
        if tid is not None:
            p["track_id"] = int(tid)
            p["visual"] = visual.get("kind") or "face"

    # faces.json + thumbs
    progress(78, "faces.json dan thumbnail")
    import speaker_visual as SV2
    (edir / "thumbs").mkdir(parents=True, exist_ok=True)
    tracks_out = []
    pid_of_track = {v: k for k, v in assign.items() if v is not None}
    for tr in visual.get("tracks", []):
        thumb_rel = None
        if tr.get("thumb") and tr["thumb"][0] is not None:
            frame, box, _ = tr["thumb"]
            if tr.get("kind") == "avatar":
                x, y, w, h = box
            else:
                x, y, w, h = box
            if SV2.crop_thumb(frame, [x, y, w, h], edir / "thumbs" / f"t{tr['track_id']}.jpg"):
                thumb_rel = f"thumbs/t{tr['track_id']}.jpg"
        tracks_out.append({"track_id": tr["track_id"], "pid": pid_of_track.get(tr["track_id"]), "kind": tr["kind"], "thumb": thumb_rel,
                           **({"emb_id": gid_of.get(tr["track_id"])} if gid_of else {}), **(tr.get("extra") or {}),          # P1 metadata: shots seen, quality, minor flag
                           "samples": tr["samples"]})
    framing = FP.auto_framing(turns, people, ctx["duration"], _tpl_multi(ctx["template"]))
    caps = build_captions(ctx, cwords, turns)
    # P1: every solid track that no voice owns becomes a SILENT person x<track_id> (a listener, a 4th guest who never spoke in this clip, an avatar the voice association could not pair), so the
    # editor lists them and framing can target them. Only the new tracker marks tracks `minor`; with the legacy engine nothing is added (its tracks carry no quality flags).
    people_out = list(people) + (silent_people(tracks_out, people, visual.get("kind") or "face") if visual.get("tracker") else [])

    # words with pid (Whisper words get the pid of the turn that covers them)
    pids = FP.word_pids([{"s": w["s"], "e": w["e"]} for w in cwords], turns)
    words_out = [{"w": w["w"], "s": w["s"], "e": w["e"], "pid": p} for w, p in zip(cwords, pids)]

    EC.write_json(edir / "speakers.json", {"people": people_out, "turns": turns, "words": words_out,
                                           "meta": {"backend": diar.get("backend"), "source_id": ctx["source_id"], "n_voices": len(diar.get("speakers", [])),
                                                    "visual_kind": visual.get("kind"), "association": visual.get("matrix"), "association_scope": assoc_scope, "source_association": assoc_info,
                                                    "visual_error": visual.get("error"),
                                                    "note": "visual = lip-motion correlation heuristic (not TalkNet); see qa_calibration.md"}})
    faces_doc = {"kind": visual.get("kind"), "fps": 12.5, "tracks": tracks_out}
    trk = visual.get("tracker")
    if trk:                                                    # P1: tracker block + shot table in CLIP seconds (the editor draws shots and track_fixes.shots_of uses it)
        times = (visual.get("raw") or {}).get("times")
        shots_s = []
        if times is not None and len(times):
            sl = trk.get("shots", [])
            for k, sh in enumerate(sl):
                i0 = min(int(sh["start_idx"]), len(times) - 1)
                e_ = round(float(times[min(int(sl[k + 1]["start_idx"]), len(times) - 1)]), 3) if k + 1 < len(sl) else round(float(times[-1]) + 0.08, 3)      # contiguous: a shot ends where the next starts
                shots_s.append({"id": sh["id"], "s": round(float(times[i0]), 3), "e": e_, "cam": sh.get("cam")})
        faces_doc["tracker"] = {k: trk.get(k) for k in ("engine", "version", "n_frames", "n_shots", "n_tracklets", "merge_thr", "merge_thr_weak")}
        faces_doc["shots"] = shots_s
        embs = (visual.get("raw") or {}).get("emb") or {}
        if embs:
            EC.write_json(edir / "track_embeddings.json", {str(k): [round(float(x), 3) for x in v] for k, v in embs.items()})
            import track_fixes as _TF
            faces_doc["merge_suggestions"] = _TF.merge_suggestions(tracks_out, embs)
    EC.write_json(edir / "faces.json", faces_doc)
    EC.write_json(edir / "framing_auto.json", framing)
    EC.write_json(edir / "captions_auto.json", caps)
    progress(82, "proxy.mp4 540p")
    t0 = time.time()
    make_proxy(ctx, edir / "proxy.mp4")
    timings["proxy_s"] = round(time.time() - t0, 1)
    try:
        import edit_live
        edit_live.ensure_m4a(clipdata.raw_row(clip_id))      # live SFX base track; failure is harmless (editor falls back)
    except Exception:  # noqa: BLE001
        pass
    timings["total_s"] = round(time.time() - t_all, 1)
    from speaker_visual import _src_wh
    W, H = _src_wh(ctx["source"])
    EC.write_json(edir / "meta.json", {"version": PREP_VERSION, "sig": sig, "clip_id": clip_id, "source_id": ctx["source_id"], "start": ctx["start"],
                                       "pieces": [list(p) for p in ctx["pieces"]], "fps": FPS, "duration": ctx["duration"], "src_w": W, "src_h": H,
                                       "template": ctx["template"], "kind": visual.get("kind"), "n_people": len(people), "timings": timings,
                                       "speaker_backend": diar.get("backend"), "mapping_note": mapping_note,
                                       "created_at": db.now_iso()})
    progress(100, "selesai")
    return {"cached": False, "edit_dir": str(edir), "duration": ctx["duration"], "n_people": len(people), "kind": visual.get("kind"), "timings": timings,
            "mapping_note": mapping_note}


def silent_people(tracks_out: list[dict], people: list[dict], kind: str = "face") -> list[dict]:
    """P1: every SOLID track (not `minor`: short / weak / poster) that no voice owns becomes an extra person x<track_id> (silent: a listener, a guest who did not speak in this
    clip, an avatar the voice association could not pair), so the editor lists it and framing can target it. Named left to right: Orang 1.. / Avatar 1.."""
    import statistics
    claimed = {p["track_id"] for p in people if p.get("track_id") is not None}
    solid = [t for t in tracks_out if t["track_id"] not in claimed and not t.get("minor") and t.get("samples")]
    solid.sort(key=lambda t: statistics.median(s["box"][0] for s in t["samples"]))
    return [{"pid": f"x{t['track_id']}", "name": f"{'Avatar' if kind == 'avatar' else 'Orang'} {k}", "talent_id": None, "color": None, "track_id": t["track_id"],
             "visual": kind, "seconds": 0.0, "extra": True, "silent": True, "claimed_by": None} for k, t in enumerate(solid, 1)]


def source_assoc(ctx: dict, diar: dict, kind: str, progress=lambda p, m="": None) -> dict | None:
    """Source-level voice -> face/avatar association, cached in sources\\<id>\\speakers_visual_<kind>.json (one analysis per source)."""
    import speaker_visual as SV
    path = HERE / "sources" / ctx["source_id"] / SV.assoc_cache_name(kind)          # v3 (ArcFace) and legacy (SFace) keep separate cache files
    cached = EC.read_json(path, None)
    if cached and cached.get("version") == SV.assoc_version(kind) and cached.get("diar_created_at") == diar.get("created_at"):
        return cached
    segs = [{"s": sg["s"], "e": sg["e"], "pid": "p" + sg["speaker"].split("_")[1]} for sg in diar.get("segments", []) if not sg.get("overlap") and sg["e"] - sg["s"] >= 1.0]
    pids = ["p" + sp["speaker"].split("_")[1] for sp in diar.get("speakers", [])]
    res = SV.source_association(ctx["source"], segs, pids, float(diar.get("audio_s") or 0), kind, progress=progress)
    res["diar_created_at"] = diar.get("created_at")
    res["created_at"] = db.now_iso()
    EC.write_json(path, res)
    return res


def _tpl_multi(template: str) -> dict:
    try:
        import templates
        return templates.load_template(template).get("framing", {}).get("multi", {}) or {}
    except Exception:  # noqa: BLE001
        return {}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("clip_id", type=int)
    ap.add_argument("--force", action="store_true")
    ns = ap.parse_args()
    print(json.dumps(prepare_edit(ns.clip_id, lambda p, m="": print(f"[{int(p)}%] {m}", flush=True), ns.force), indent=1))
