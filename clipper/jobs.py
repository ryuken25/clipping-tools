"""Background jobs persisted in the `jobs` table (upload, signals polling, scrape, generate, edit render, ...).

A job = row + log file (data\\jobs\\<id>.log).  GET /api/jobs/<id> returns status, progress 0-100 and a log tail.
status: queued | running | done | error | interrupted | cancelled
GPU kinds (gpu_lock.GPU_KINDS: generate, edit_render, prepare_edit, auto_clip, ...) wait in FIFO order and run ONE at a time (gpu_lock.py).
Cancel: `jobs.cancel(id)` / POST /api/jobs/<id>/cancel / `python jobs.py cancel <id>` (kills the process tree, status 'cancelled').
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

import db
import gpu_lock

LOG_DIR = Path(os.environ.get("CLIPPER_JOBS_DIR") or (db.APP_DIR / "data" / "jobs"))
_lock = threading.Lock()


def _redact(s: str) -> str:
    import re
    s = re.sub(r"ya29\.[\w\-.]+", "[token]", str(s))
    key = os.environ.get("AI_API_KEY", "").strip()
    if key and len(key) > 8:
        s = s.replace(key, "[key]")
    return s


class Job:
    def __init__(self, job_id: str):
        self.id = job_id
        self.log_path = LOG_DIR / f"{job_id}.log"

    def log(self, msg: str) -> None:
        with _lock:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(f"{db.now_iso()[11:19]} {_redact(msg)}\n")

    def progress(self, pct: float, msg: str | None = None) -> None:
        """Update progress; raises gpu_lock.Cancelled when the job was cancelled (in-process jobs stop at their next progress() call)."""
        con = db.connect()
        try:
            con.execute("UPDATE jobs SET progress=? WHERE id=? AND status NOT IN ('cancelled','done','error','interrupted')", (max(0, min(100, int(pct))), self.id))
            con.commit()
            r = con.execute("SELECT status, cancel_requested FROM jobs WHERE id=?", (self.id,)).fetchone()
        finally:
            con.close()
        if msg:
            self.log(msg)
        if r and (r["cancel_requested"] or r["status"] == "cancelled"):
            raise gpu_lock.Cancelled("dibatalkan")

    def cancelled(self) -> bool:
        return gpu_lock._Ctx(self.id).cancelled()

    def check_cancel(self) -> None:
        gpu_lock._Ctx(self.id).check_cancel()

    def set_pid(self, pid: int | None) -> None:
        """Record the child process this job started (cancel kills this PID's tree)."""
        gpu_lock._Ctx(self.id).set_pid(pid)

    def finish(self, result=None) -> None:
        self._end("done", result=result)

    def fail(self, message: str, code: str = "error") -> None:
        self._end("error", error=_redact(message)[:500], code=code)

    def _end(self, status: str, result=None, error: str | None = None, code: str | None = None) -> None:
        con = db.connect()
        try:
            # a cancelled job stays cancelled (the killed child makes fn() fail right after the cancel)
            con.execute("UPDATE jobs SET status=?, finished_at=?, result_json=?, error=?, error_code=?, progress=CASE WHEN ?='done' THEN 100 ELSE progress END WHERE id=? AND status!='cancelled'",
                        (status, db.now_iso(), json.dumps(result, ensure_ascii=False, default=str) if result is not None else None, error, code, status, self.id))
            con.commit()
        finally:
            con.close()
        if error:
            self.log("ERROR: " + error)


def create(kind: str, args: dict | None = None, *, status: str = "running", gpu: bool = False, pid: int | None = None) -> Job:
    job_id = uuid.uuid4().hex[:12]
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    con = db.connect()
    try:
        con.execute("INSERT INTO jobs(id, kind, args_json, status, log_path, started_at, progress, gpu, owner_pid, pid, run_started_at) VALUES(?,?,?,?,?,?,0,?,?,?,?)",
                    (job_id, kind, json.dumps(args or {}, ensure_ascii=False, default=str), status, str(LOG_DIR / f"{job_id}.log"), db.now_iso(),
                     1 if gpu else 0, os.getpid(), pid, db.now_iso() if status == "running" else None))
        con.commit()
    finally:
        con.close()
    return Job(job_id)


def run(kind: str, args: dict, fn, *, sync: bool = False, gpu: bool | None = None) -> str:
    """Create a job and run fn(job) in a daemon thread (or inline when sync=True, for tests). Exceptions end the job as 'error'
    with error_code = exc.code when present. fn's return value becomes result_json.
    GPU kinds (default: kind in gpu_lock.GPU_KINDS) start as 'queued' and wait for their FIFO turn on the single GPU lock."""
    gpu = (kind in gpu_lock.GPU_KINDS) if gpu is None else gpu
    job = create(kind, args, status="queued" if gpu else "running", gpu=gpu)

    def body():
        handle = None
        try:
            if gpu:
                job.log("antre GPU")
                last = [0]

                def waiting(pos):
                    if pos != last[0]:
                        last[0] = pos
                        job.log(f"antre GPU, posisi {pos}")
                handle = gpu_lock.acquire(job.id, on_wait=waiting)
                job.log("giliran GPU didapat")
            res = fn(job)
            job.finish(res)
        except gpu_lock.Cancelled:
            job.log("dibatalkan")
        except Exception as exc:  # noqa: BLE001
            ui = getattr(exc, "ui", None)          # edit_errors.UiError: one readable sentence (+ technical detail) instead of "RuntimeError: ..."
            if isinstance(ui, dict) and ui.get("message"):
                job.fail(ui["message"], ui.get("code") or getattr(exc, "code", "error"))
                con = db.connect()
                try:
                    con.execute("UPDATE jobs SET result_json=? WHERE id=?", (json.dumps({**(getattr(exc, "extra", None) or {}), "code": ui.get("code"), "error": ui["message"], "message": ui["message"],
                                                                                         "detail": ui.get("detail") or "", "mapped": True}, ensure_ascii=False, default=str), job.id))
                    con.commit()
                finally:
                    con.close()
                return
            job.fail(f"{type(exc).__name__}: {exc}", getattr(exc, "code", "error"))
            extra = {k: getattr(exc, k) for k in ("studio_url", "video_id") if getattr(exc, k, None)}
            if extra:
                con = db.connect()
                try:
                    con.execute("UPDATE jobs SET result_json=? WHERE id=?", (json.dumps(extra), job.id))
                    con.commit()
                finally:
                    con.close()
        finally:
            gpu_lock.release(handle)

    if sync:
        body()
    else:
        threading.Thread(target=body, daemon=True, name=f"job-{kind}-{job.id}").start()
    return job.id


def cancel(job_id: str) -> dict:
    """Cancel a queued or running job: status 'cancelled', process tree killed. Returns {ok, status, killed, message}."""
    con = db.connect()
    try:
        r = con.execute("SELECT id, status, pid, owner_pid, gpu, run_started_at FROM jobs WHERE id=?", (job_id,)).fetchone()
        if not r:
            return {"ok": False, "code": "not_found", "message": "Job tidak ditemukan."}
        if r["status"] in gpu_lock.FINISHED:
            return {"ok": False, "code": "finished", "status": r["status"], "message": f"Job sudah selesai ({r['status']})."}
        was = r["status"]
        con.execute("UPDATE jobs SET status='cancelled', cancel_requested=1, finished_at=?, error='dibatalkan' WHERE id=?", (db.now_iso(), job_id))
        con.commit()
    finally:
        con.close()
    killed: list = []
    pid = r["pid"]
    if pid and int(pid) != os.getpid():
        killed.append({"pid": int(pid), "gone": gpu_lock.kill_tree(pid)})
    elif was == "running" and r["owner_pid"] == os.getpid():      # in-process job: kill the children it spawned
        try:
            t0 = datetime.fromisoformat(r["run_started_at"]).timestamp() if r["run_started_at"] else time.time() - 3600
        except ValueError:
            t0 = time.time() - 3600
        killed += [{"pid": p, "gone": True} for p in gpu_lock.kill_descendants_since(t0)]
    Job(job_id).log("DIBATALKAN oleh user" + (f"; proses dimatikan: {[k['pid'] for k in killed]}" if killed else ""))
    return {"ok": True, "status": "cancelled", "was": was, "killed": killed, "message": "Job dibatalkan."}


def tail(job_id: str, n: int = 40) -> list[str]:
    p = LOG_DIR / f"{job_id}.log"
    try:
        return p.read_text(encoding="utf-8", errors="replace").splitlines()[-n:]
    except OSError:
        return []


def get(job_id: str, tail_lines: int = 40) -> dict | None:
    con = db.connect()
    try:
        r = con.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
    finally:
        con.close()
    if not r:
        return None
    res = None
    try:
        res = json.loads(r["result_json"]) if r["result_json"] else None
    except ValueError:
        pass
    lines = tail(job_id, tail_lines)
    return {"id": r["id"], "kind": r["kind"], "status": r["status"], "progress": r["progress"] or 0, "error": r["error"], "error_code": r["error_code"],
            "result": res, "started_at": r["started_at"], "finished_at": r["finished_at"], "log": lines, "log_tail": "\n".join(lines),
            "args": json.loads(r["args_json"] or "{}"), "gpu": bool(r["gpu"]), "pid": r["pid"], "owner_pid": r["owner_pid"],
            "queue_pos": gpu_lock.queue_position(job_id) if r["status"] == "queued" and r["gpu"] else None}


def recent(limit: int = 20, kind: str | None = None, active: bool = False) -> list[dict]:
    """Newest first. active=True: only queued/running jobs, in queue order (oldest first)."""
    con = db.connect()
    try:
        where = [w for w, on in (("kind=?", bool(kind)), ("status IN ('queued','running')", active)) if on]
        q = "SELECT id FROM jobs" + (" WHERE " + " AND ".join(where) if where else "") + (" ORDER BY rowid ASC" if active else " ORDER BY rowid DESC") + " LIMIT ?"
        ids = [r[0] for r in con.execute(q, ((kind, limit) if kind else (limit,)))]
    finally:
        con.close()
    return [j for j in (get(i, 5) for i in ids) if j]


def mark_interrupted() -> int:
    """At server start: jobs still 'running' belong to a dead process. A GPU row whose owner process (e.g. a command-line run) is still alive is kept."""
    con = db.connect()
    try:
        n = 0
        for r in con.execute("SELECT id, gpu, owner_pid FROM jobs WHERE status IN ('running','queued')").fetchall():
            if r["gpu"] and r["owner_pid"] and r["owner_pid"] != os.getpid() and gpu_lock.pid_alive(r["owner_pid"]):
                continue
            con.execute("UPDATE jobs SET status='interrupted', finished_at=?, error='server restarted' WHERE id=?", (db.now_iso(), r["id"]))
            n += 1
        con.commit()
        return n
    finally:
        con.close()


def main(argv=None) -> int:
    a = list(argv if argv is not None else sys.argv[1:])
    if len(a) == 2 and a[0] == "cancel":
        res = cancel(a[1])
        print(json.dumps(res, ensure_ascii=False))
        return 0 if res["ok"] else 1
    if a and a[0] == "list":
        for j in recent(30):
            print(f"{j['id']}  {j['status']:11s} {j['kind']:16s} pid={j['pid']} pos={j['queue_pos']} {j['progress']}%")
        return 0
    print("usage: python jobs.py cancel <job_id> | list")
    return 2


if __name__ == "__main__":
    sys.exit(main())
