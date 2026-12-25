"""Plans: "pilih momen & hook sebelum render" (Flask blueprint, registered by api_v2.init_app).  Envelope {ok, data, error}.

    GET    /api/plans?status=awaiting_choice,expired    short rows (+ awaiting count)
    GET    /api/plans/<id>                              the whole plan: candidates (effective range, hooks, lint, warnings), proxy window per candidate
    PATCH  /api/plans/<id>/candidates/<cid>             save one choice (selected, range, hook, own hook text, teaser/title text, link, template)
    POST   /api/plans/<id>/candidates/<cid>/hooks       "Opsi hook lain": 4 more hooks different from the existing ones (costs one model call), each with its consistency
    GET    /api/plans/<id>/candidates/<cid>/story       Story4 of one candidate: the four parts with source + output seconds, the cuts (+ index), the teaser, duration vs target, confidence
                                                                (`?full=1` = the whole stored document).  Change it with PATCH {story_mode: auto|story4|off} or {story_edit: {segments, restore_cut, drop, teaser_off}}
    POST   /api/plans/<id>/candidates/<cid>/story/recompose   "Susun ulang": one composer run (model calls, no GPU) as a light job, one at a time per plan -> {job_id}
    GET    /api/plans/<id>/candidates/<cid>/director    Director v2 of one candidate: decision + reason, openers ranked with the rubric, hooks, beat sheet (`?full=1` = the whole document)
                                                                + `quality_warnings` [{code, level, text}] (ragu / title_unclear / hook_incomplete; also on every candidate of GET /api/plans/<id>)
    POST   /api/plans/<id>/candidates/<cid>/opening     re-pick the opening: {teaser_opener: "o3"} | {start_opener: "o2"} | {no_teaser: true} | {auto: true}
    DELETE /api/plans/<id>/candidates/<cid>             remove an own moment
    GET    /api/plans/<id>/candidates/<cid>/words       words (with speaker) around the candidate, for the transcript and the handles
    GET    /api/plans/<id>/candidates/<cid>/proxy       the 360p CPU proxy of the source slice (made on first use, cached)
    GET    /api/plans/<id>/search?q=                    search the whole source transcript (to add an own moment)
    POST   /api/plans/<id>/moments                      {start, end}: an own moment (the Director makes its hooks)
    POST   /api/plans/<id>/render                       {max_fix?}: one GPU-queue job per chosen candidate
    GET    /api/plans/<id>/estimate                     {n, per_clip_s, total_s}
    POST   /api/plans/<id>/cancel | /resume
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
from pathlib import Path

from flask import Blueprint, jsonify, request, send_file

import db
import jobs
import plan_store as PS

APP_DIR = Path(__file__).resolve().parent
PROXY_DIR = APP_DIR / "data" / "plans"
CONTEXT_S = 30.0                        # source seconds kept around a candidate in its proxy
DEFAULT_PER_CLIP_S = 480
bp = Blueprint("api_plans", __name__)
_proxy_lock = threading.Lock()


def ok(data=None, http: int = 200):
    return jsonify({"ok": True, "data": data, "error": None}), http


def err(code: str, message: str, http: int = 400, **extra):
    return jsonify({"ok": False, "data": None, "error": message, "code": code, **extra}), http


@bp.errorhandler(PS.PlanError)
def _plan_error(e: PS.PlanError):
    return err(e.code, str(e), e.http, **e.extra)


def _body() -> dict:
    b = request.get_json(silent=True)
    return b if isinstance(b, dict) else {}


def _plan_or_404(plan_id: int) -> dict:
    p = PS.get_plan(plan_id)
    if p is None:
        raise PS.PlanError("not_found", "Plan tidak ditemukan.", 404)
    return p


def _cand_or_404(plan_id: int, cid: int) -> tuple[dict, dict]:
    p = _plan_or_404(plan_id)
    c = next((x for x in p["candidates"] if x["id"] == cid), None)
    if c is None:
        raise PS.PlanError("not_found", "Kandidat tidak ditemukan.", 404)
    return p, c


def window_of(plan: dict, c: dict) -> tuple[float, float]:
    """The slice of the source that the candidate's proxy covers: the Director's range +- CONTEXT_S (the handles live inside it).  A Story4 candidate: the whole
    composer window (the raw 2-5 min the story was cut from) so every part, cut and the detours between them can be previewed."""
    dur = plan.get("source_duration_s") or 0.0
    a = max(0.0, min(c["start_s"], c["eff_start"]) - CONTEXT_S)
    b = max(c["end_s"], c["eff_end"]) + CONTEXT_S
    sw = (c.get("story") or {}).get("window")
    if sw and (c.get("story") or {}).get("status") == "ok":
        a, b = min(a, float(sw[0])), max(b, float(sw[1]))
    if dur:
        b = min(b, dur)
    return round(a, 1), round(b, 1)


def _public(plan: dict) -> dict:
    out = dict(plan)
    out["candidates"] = []
    for c in plan["candidates"]:
        a, b = window_of(plan, c)
        out["candidates"].append({**c, "proxy": {"start": a, "end": b, "url": f"/api/plans/{plan['id']}/candidates/{c['id']}/proxy"}})
    hc = (plan.get("meta") or {}).get("hook_call_cost_usd")
    out["hook_more_cost_usd"] = hc
    out["review_url"] = f"#review/{plan['id']}"
    try:                                  # for the page's live linter (the template's banned phrases + the owner's extra ones)
        import smart_desc as SD
        out["banned"] = {t: SD.rules(t)["banned"] for t in ("podcast", "vtuber", "finance")}
    except Exception:  # noqa: BLE001
        out["banned"] = {}
    return out


# ------------------------------------------------------------------ read
@bp.get("/api/plans")
def api_list():
    st = tuple(x for x in request.args.get("status", "").split(",") if x) or None
    rows = PS.list_plans(st, limit=min(100, int(request.args.get("limit", 30) or 30)))
    return ok({"plans": rows, "awaiting": sum(1 for r in rows if r["status"] == "awaiting_choice") if not st else PS.awaiting_count()})


@bp.get("/api/plans/<int:plan_id>")
def api_get(plan_id: int):
    return ok(_public(_plan_or_404(plan_id)))


@bp.get("/api/plans/<int:plan_id>/estimate")
def api_estimate(plan_id: int):
    p = _plan_or_404(plan_id)
    return ok(estimate(p))


def estimate(plan: dict) -> dict:
    n = sum(1 for c in plan["candidates"] if c["selected"])
    per = DEFAULT_PER_CLIP_S
    try:
        durs = []
        for j in jobs.recent(40, kind="plan_render"):
            if j.get("status") == "done" and j.get("started_at") and j.get("finished_at"):
                from datetime import datetime
                durs.append((datetime.fromisoformat(j["finished_at"]) - datetime.fromisoformat(j["started_at"])).total_seconds())
        if durs:
            durs.sort()
            per = int(durs[len(durs) // 2])
    except Exception:  # noqa: BLE001 - the estimate is a hint only
        pass
    return {"n": n, "per_clip_s": per, "total_s": per * n, "from_history": per != DEFAULT_PER_CLIP_S}


# ------------------------------------------------------------------ change
@bp.patch("/api/plans/<int:plan_id>/candidates/<int:cid>")
def api_patch(plan_id: int, cid: int):
    c = PS.patch_candidate(plan_id, cid, _body())
    p = PS.plan_brief(plan_id)                       # not the whole plan again: autosave answers must be quick
    a, b = window_of(p, c)
    return ok({**c, "proxy": {"start": a, "end": b, "url": f"/api/plans/{plan_id}/candidates/{cid}/proxy"}, "expires_in_s": p["expires_in_s"], "status": p["status"]})


def _key() -> None:
    import model_router
    if not model_router._load_key():
        raise PS.PlanError("no_key", "AI belum diatur. Isi base URL, API key dan model di Pengaturan AI.", 400)


def _cand_for_director(plan: dict, c: dict) -> dict:
    return {"id": c["key"], "title": c["title_hint"], "source_start": c["eff_start"], "source_end": c["eff_end"], "ai": {"source_id": plan["source_id"]}}


@bp.post("/api/plans/<int:plan_id>/candidates/<int:cid>/hooks")
def api_more_hooks(plan_id: int, cid: int):
    p, c = _cand_or_404(plan_id, cid)
    if p["status"] not in ("awaiting_choice", "expired"):
        raise PS.PlanError("not_editable", f"Plan berstatus {p['status']}.", 409)
    _key()
    import ai_director as ad
    words = PS.source_words(p["source_id"])
    c0 = len(ad.CALLS)
    res = ad.hook_options(_cand_for_director(p, c), words, 4, avoid=[h["text"] for h in c["hooks"]], source_id=p["source_id"], template=c["template"] or p["template"])
    doc = PS.get_director(cid)
    new = PS.add_hooks(cid, PS.annotate_hooks(res["hooks"], doc) if doc else res["hooks"])
    cost = ad.cost_summary(ad.CALLS[c0:])["cost"]
    PS.set_meta(plan_id, cost_more_hooks_usd=round(float((p.get("meta") or {}).get("cost_more_hooks_usd") or 0) + cost, 5))
    c2 = PS.get_candidate(plan_id, cid)
    return ok({"candidate": c2, "added": len(new), "cost_usd": cost})


@bp.get("/api/plans/<int:plan_id>/candidates/<int:cid>/story")
def api_story(plan_id: int, cid: int):
    """Story4 of one candidate (None for a plan made before it, or a source whose template has structure off)."""
    _p, c = _cand_or_404(plan_id, cid)
    out = {"candidate_id": cid, "story": c.get("story"), "story_mode": c.get("story_mode"), "seed": c.get("seed"), "duration": c.get("duration"), "raw_duration": c.get("raw_duration")}
    if request.args.get("full") in ("1", "true"):
        out["document"] = PS.get_story(cid)
    return ok(out)


_recompose_lock = threading.Lock()
_recomposing: set[int] = set()


@bp.post("/api/plans/<int:plan_id>/candidates/<int:cid>/story/recompose")
def api_story_recompose(plan_id: int, cid: int):
    """"Susun ulang": the composer runs again on the candidate's seed range (2 samples, model calls only, never the GPU queue).  One at a time per plan."""
    p, c = _cand_or_404(plan_id, cid)
    if p["status"] not in ("awaiting_choice", "expired"):
        raise PS.PlanError("not_editable", f"Plan berstatus {p['status']}.", 409)
    if not c.get("seed") and not PS.get_story(cid):
        raise PS.PlanError("no_story", "Kandidat ini tidak punya rentang awal untuk disusun ulang (momen tambahan sendiri).", 409)
    _key()
    with _recompose_lock:
        if plan_id in _recomposing:
            raise PS.PlanError("busy", "Susun ulang untuk plan ini masih berjalan. Tunggu sebentar.", 409)
        _recomposing.add(plan_id)

    def work(job):
        try:
            import ai_director as ad
            import templates as T
            tpl = T.load_template(c["template"] or p["template"] or "podcast")
            seed = c.get("seed") or [c["start_s"], c["end_s"]]
            words = PS.source_words(p["source_id"])
            cand = {"id": c["key"], "title": c["title_hint"], "source_start": float(seed[0]), "source_end": float(seed[1]), "ai": {"source_id": p["source_id"]}}
            job.log(f"susun ulang cerita {seed[0]:.1f}-{seed[1]:.1f}s")
            st = ad.compose_story(cand, words, source_id=p["source_id"], template=tpl, duration=p.get("source_duration_s") or None, speakers=PS.speaker_segments(p["source_id"]) or None,
                                  log=job.log, use_cache=False)
            used = bool(ad.story_use(st, "story4" if request_force else None, tpl)[0])
            st["used"] = used
            PS.apply_recomposed(plan_id, cid, st, used=used)
            return {"plan_id": plan_id, "candidate_id": cid, "status": st.get("status"), "used": used, "out_s": st.get("out_s"), "reason": st.get("fallback_reason")}
        finally:
            with _recompose_lock:
                _recomposing.discard(plan_id)
    request_force = bool(_body().get("force"))
    jid = jobs.run("story_recompose", {"plan_id": plan_id, "candidate_id": cid}, work, gpu=False)
    return ok({"job_id": jid}, 202)


@bp.get("/api/plans/<int:plan_id>/candidates/<int:cid>/director")
def api_director(plan_id: int, cid: int):
    """Director v2 of one candidate (None for a plan made before it).  `heard` = the line the viewer hears first, to compare with the title."""
    _p, c = _cand_or_404(plan_id, cid)
    out = {"candidate_id": cid, "director": c.get("director"), "opening_pick": c.get("opening_pick"), "teaser_off": c["teaser_off"],
           "auto_teaser_off": PS.auto_teaser_off(PS.get_director(cid)) if c.get("director") else None,
           "hooks": [{"id": h["id"], "text": h["text"], "angle": h["angle"], "meta": h.get("meta")} for h in c["hooks"]],
           "quality_warnings": c.get("quality_warnings") or []}              # KUALITAS WP7: doubtful words / unclear title / incomplete hook (empty when the document has no such data)
    if request.args.get("full") in ("1", "true"):
        out["document"] = PS.get_director(cid)
    return ok(out)


@bp.post("/api/plans/<int:plan_id>/candidates/<int:cid>/opening")
def api_opening(plan_id: int, cid: int):
    """Re-pick the opening of a candidate without a model call.  teaser_opener: that line becomes the teaser (checked: whole sentence 1.5-4 s, after the start);
    start_opener: the clip starts on that line (moves the left handle, the decision is redone); no_teaser: the clip starts straight on its first sentence;
    auto: back to what the Director decided."""
    p, c = _cand_or_404(plan_id, cid)
    if p["status"] not in ("awaiting_choice", "expired"):
        raise PS.PlanError("not_editable", f"Plan berstatus {p['status']}.", 409)
    doc = PS.get_director(cid)
    if not doc:
        raise PS.PlanError("no_director", "Kandidat ini dibuat sebelum Director v2: tidak ada penilaian pembuka.", 409)
    b = _body()
    words = PS.source_words(p["source_id"])
    preview = None
    if b.get("teaser_opener"):
        preview = PS.teaser_preview(doc, words, str(b["teaser_opener"]))
        if not preview["ok"]:
            raise PS.PlanError("bad_opener", preview.get("why") or "Kalimat itu tidak bisa jadi teaser.", 400)
        PS.set_opening_pick(plan_id, cid, {"teaser_opener": str(b["teaser_opener"])}, teaser_off=False)
    elif b.get("start_opener"):
        op = next((o for o in doc["openers"] if o["id"] == str(b["start_opener"])), None)
        if op is None or op.get("sung"):
            raise PS.PlanError("bad_opener", "Kalimat itu tidak bisa jadi awal klip.", 400)
        PS.set_opening_pick(plan_id, cid, None)
        PS.patch_candidate(plan_id, cid, {"user_start_s": round(max(0.0, float(op["s"]) - 0.08), 3), "snap": False})
    elif b.get("no_teaser"):
        PS.set_opening_pick(plan_id, cid, None, teaser_off=True)
    elif b.get("auto"):
        PS.set_opening_pick(plan_id, cid, None, teaser_off=PS.auto_teaser_off(doc))
    else:
        raise PS.PlanError("bad_request", "Isi teaser_opener, start_opener, no_teaser, atau auto.", 400)
    c2 = PS.get_candidate(plan_id, cid)
    return ok({"candidate": c2, "preview": preview})


@bp.delete("/api/plans/<int:plan_id>/candidates/<int:cid>")
def api_delete(plan_id: int, cid: int):
    PS.delete_candidate(plan_id, cid)
    return ok({"deleted": cid})


@bp.post("/api/plans/<int:plan_id>/cancel")
def api_cancel(plan_id: int):
    return ok(PS.cancel_plan(plan_id))


@bp.post("/api/plans/<int:plan_id>/resume")
def api_resume(plan_id: int):
    if any(j["kind"] == "plan_render" and j["args"].get("plan_id") == plan_id for j in jobs.recent(50, active=True)):
        raise PS.PlanError("still_rendering", "Masih ada clip yang sedang dirender. Tunggu selesai atau batalkan dulu.", 409)
    return ok(_public(PS.resume_plan(plan_id)))


# ------------------------------------------------------------------ transcript
def _speaker_label(spk: str | None) -> str | None:
    return None if spk is None else "P" + str(spk).split("_")[-1]


@bp.get("/api/plans/<int:plan_id>/candidates/<int:cid>/words")
def api_words(plan_id: int, cid: int):
    p, c = _cand_or_404(plan_id, cid)
    a, b = window_of(p, c)
    segs = PS.speaker_segments(p["source_id"])
    words = [{"s": w["s"], "e": w["e"], "t": w["t"], "spk": _speaker_label(PS.speaker_at(segs, (w["s"] + w["e"]) / 2))} for w in PS.words_in(PS.source_words(p["source_id"]), a, b)]
    return ok({"start": a, "end": b, "words": words, "speakers": sorted({w["spk"] for w in words if w["spk"]})})


@bp.get("/api/plans/<int:plan_id>/search")
def api_search(plan_id: int):
    p = _plan_or_404(plan_id)
    q = " ".join(str(request.args.get("q", "")).lower().split())
    if len(q) < 2:
        return ok({"matches": []})
    import ai_director as ad
    lines = ad.make_lines(PS.source_words(p["source_id"]), max_words=18)
    out = []
    for ln in lines:
        if q in ln["text"].lower():
            out.append({"s": round(ln["s"], 2), "e": round(ln["e"], 2), "text": ln["text"]})
            if len(out) >= 40:
                break
    return ok({"matches": out, "duration_s": p["source_duration_s"]})


@bp.post("/api/plans/<int:plan_id>/moments")
def api_add_moment(plan_id: int):
    p = _plan_or_404(plan_id)
    if p["status"] not in ("awaiting_choice", "expired"):
        raise PS.PlanError("not_editable", f"Plan berstatus {p['status']}.", 409)
    b = _body()
    try:
        s, e = float(b["start"]), float(b["end"])
    except (KeyError, TypeError, ValueError):
        raise PS.PlanError("bad_range", "Isi start dan end (detik).", 400) from None
    words = PS.source_words(p["source_id"])
    dur = p["source_duration_s"]
    if s < 0 or e <= s or (dur and e > dur + 0.01):
        raise PS.PlanError("bad_range", "Rentang tidak valid untuk sumber ini.", 400)
    s, e = PS.snap_range(words, s, e)
    if e - s < PS.MIN_CLIP_S:
        raise PS.PlanError("bad_range", f"Klip minimal {PS.MIN_CLIP_S:.0f} detik.", 400)
    _key()
    import ai_director as ad
    segs = PS.speaker_segments(p["source_id"])
    cand = {"id": f"custom-{int(s * 10)}-{int(e * 10)}", "title": "", "source_start": s, "source_end": e, "ai": {"source_id": p["source_id"]}}
    cid = PS.add_candidate(plan_id, idx=PS.next_idx(plan_id), key=cand["id"], start_s=s, end_s=e, score=None, reason="Momen tambahan dari kamu.", title_hint="",
                           excerpt=PS.excerpt_of(words, s, e), speakers=sorted({x["speaker"] for x in segs if x["e"] > s and x["s"] < e}), risk_flags=[],
                           duration_ok=ad.duration_rules(p.get("template"))["min"] <= e - s <= ad.duration_rules(p.get("template"))["max"], selected=True, custom=True)
    c0 = len(ad.CALLS)
    try:
        res = ad.hook_options(cand, words, 4, source_id=p["source_id"], template=p["template"])
        PS.add_hooks(cid, res["hooks"])
        PS.set_default_hook(cid)
    except Exception as exc:  # noqa: BLE001 - the moment stays; the owner can write the hook or press "Opsi hook lain"
        return ok({"candidate": PS.get_candidate(plan_id, cid), "warning": f"Opsi hook gagal dibuat ({type(exc).__name__}). Tulis sendiri atau coba lagi."}, 201)
    return ok({"candidate": PS.get_candidate(plan_id, cid), "cost_usd": ad.cost_summary(ad.CALLS[c0:])["cost"]}, 201)


# ------------------------------------------------------------------ proxy
def make_proxy(source_id: str, a: float, b: float) -> Path:
    """CPU-only 360p slice of the downloaded source (never the GPU queue, never NVENC): libx264 veryfast, small audio.  Cached by window."""
    src = APP_DIR / "sources" / source_id / "source.mp4"
    if not src.is_file():
        raise PS.PlanError("no_source", "File sumber tidak ada (sudah dihapus?).", 404)
    out_dir = PROXY_DIR / source_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"proxy-{int(a * 10)}-{int(b * 10)}.mp4"
    with _proxy_lock:
        if out.is_file() and out.stat().st_size > 1000:
            return out
        tmp = out.with_suffix(".part.mp4")
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{a:.2f}", "-i", str(src), "-t", f"{b - a:.2f}", "-vf", "scale=-2:360,fps=25",
               "-threads", "2", "-c:v", "libx264", "-preset", "veryfast", "-crf", "30", "-g", "25", "-c:a", "aac", "-b:a", "64k", "-ac", "1", "-movflags", "+faststart", str(tmp)]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600, creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))      # the dashboard stays responsive while previews are made
        if r.returncode != 0 or not tmp.is_file():
            tmp.unlink(missing_ok=True)
            raise PS.PlanError("proxy_failed", "Proxy pratinjau gagal dibuat: " + (r.stderr or "")[-160:], 500)
        os.replace(tmp, out)
    return out


@bp.get("/api/plans/<int:plan_id>/candidates/<int:cid>/proxy")
def api_proxy(plan_id: int, cid: int):
    p, c = _cand_or_404(plan_id, cid)
    a, b = window_of(p, c)
    path = make_proxy(p["source_id"], a, b)
    return send_file(str(path), mimetype="video/mp4", conditional=True, max_age=3600)


# ------------------------------------------------------------------ render
def _spawn_render(plan: dict, cand: dict, max_fix: int) -> str:
    def work(job):
        _key()                                           # the render child needs the model key too (it plans the edit); load it from the usual place
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONWARNINGS="ignore", CLIPPER_GPU_JOB=job.id)
        env.pop("AI_MODEL", None)
        cmd = [sys.executable, "-u", str(APP_DIR / "auto_clip.py"), plan["source_id"], "--stage", "render", "--plan", str(plan["id"]), "--cand", str(cand["id"]), "--max-fix", str(max_fix)]
        job.log(f"run: auto_clip.py {plan['source_id']} --stage render --plan {plan['id']} --cand {cand['id']}")
        import re
        pct = re.compile(r"^\[\s*(\d+)%\]\s*(.*)$")
        proc = subprocess.Popen(cmd, cwd=str(APP_DIR), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                                creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
        job.set_pid(proc.pid)
        for line in proc.stdout:
            line = line.rstrip()
            m = pct.match(line)
            if m:
                job.progress(min(99, int(m.group(1))), m.group(2))
            elif line:
                job.log(line)
        rc = proc.wait()
        why = f"auto_clip keluar dengan kode {rc}"
        try:
            job.check_cancel()
        except BaseException:
            why = "dibatalkan"
            raise
        finally:
            if rc != 0:                      # the child could not record its own failure: do it here so the plan can still finish
                PS.set_render_result(plan["id"], cand["id"], status="error", error=why)
                if PS.maybe_finish(plan["id"]):
                    try:
                        import notify
                        notify.render_done(plan["id"])
                    except Exception:  # noqa: BLE001
                        pass
        if rc != 0:
            raise RuntimeError(f"auto_clip.py --stage render keluar dengan kode {rc}; lihat log.")
        return {"plan_id": plan["id"], "candidate_id": cand["id"]}
    return jobs.run("plan_render", {"plan_id": plan["id"], "candidate_id": cand["id"], "title": cand["title_text"]}, work, gpu=True)


@bp.post("/api/plans/<int:plan_id>/render")
def api_render(plan_id: int):
    p = _plan_or_404(plan_id)
    if p["status"] not in ("awaiting_choice", "expired"):
        raise PS.PlanError("not_editable", f"Plan berstatus {p['status']}.", 409)
    chosen = [c for c in p["candidates"] if c["selected"]]
    if not chosen:
        raise PS.PlanError("nothing_selected", "Pilih minimal satu momen untuk dirender.", 400)
    empty = [c for c in chosen if not (c["title_text"] or "").strip()]
    if empty:
        raise PS.PlanError("no_title", f"{len(empty)} momen terpilih belum punya judul atas. Pilih hook atau tulis sendiri.", 400, candidates=[c["id"] for c in empty])
    try:
        max_fix = max(0, min(4, int(_body().get("max_fix", 2))))
    except (TypeError, ValueError):
        max_fix = 2
    for c in chosen:
        PS.set_render_result(plan_id, c["id"], status="queued")
    PS.set_status(plan_id, "rendering")
    ids = []
    for c in chosen:
        ids.append(_spawn_render(p, c, max_fix))
    PS.set_status(plan_id, "rendering", render_job_id=",".join(ids))
    return ok({"plan_id": plan_id, "job_ids": ids, "n": len(ids), "estimate": estimate(p)}, 202)


@bp.get("/api/plans/for-clip/<int:clip_id>")
def api_for_clip(clip_id: int):
    """The plan a clip was rendered from (the drawer's link back), or null."""
    con = db.connect()
    try:
        r = con.execute("SELECT plan_id FROM plan_candidates WHERE clip_id=? ORDER BY id DESC LIMIT 1", (clip_id,)).fetchone()
    finally:
        con.close()
    if r is None:
        return ok(None)
    p = PS.get_plan(r[0], with_words=False)
    return ok({"plan_id": r[0], "source_title": p["source_title"], "status": p["status"]} if p else None)


def init_app(app) -> None:
    if "api_plans" not in app.blueprints:
        app.register_blueprint(bp)
