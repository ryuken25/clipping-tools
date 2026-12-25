"""One GPU at a time: a cross-process lock + FIFO queue stored in the `jobs` table.

Every render / separation / speaker-analysis job takes this lock.  Dashboard jobs get it through `jobs.run()` (kinds in GPU_KINDS) and
`app._job()`; command-line runs take it cooperatively with ONE line at the top of main():

    import gpu_lock; gpu_lock.acquire_cli("auto_clip")        # blocks until it is this run's turn; released at process exit

or, with exact status handling:

    with gpu_lock.hold("rerender_extended", {"source": sid}):  # same queue, released when the block ends
        ...

How it works
  * The lock itself is an OS byte-range lock on data\\gpu.lock (msvcrt on Windows, flock elsewhere): it dies with its owner process, so a
    crashed run can never leave the GPU locked.
  * Waiting is FIFO: each waiter has a `jobs` row (status 'queued', gpu=1, owner_pid).  Only the oldest row whose owner is still alive may try
    the lock.  Rows of dead owners are marked 'interrupted'.
  * The row stores `pid` (the process to kill on cancel; CLI runs store their own PID, the dashboard's generate job stores the auto_clip.py child)
    and `owner_pid` (the process that waits / holds the lock).
  * Cancel (jobs.cancel, POST /api/jobs/<id>/cancel, `python jobs.py cancel <id>`) sets status 'cancelled' and kills the tree
    (Windows: taskkill /T /F /PID).  In-process dashboard jobs have no PID of their own: their child processes (ffmpeg, python, ...) spawned since the
    job started are killed and the thread stops at its next progress() call.
Environment: CLIPPER_GPU_LOCK=<path> moves the lock file; CLIPPER_NO_GPU_LOCK=1 disables the CLI lock (emergency only).
A child started BY a queued dashboard job gets CLIPPER_GPU_JOB=<job id> and skips its own acquire (it inherits the parent's turn).
"""
from __future__ import annotations

import atexit
import contextlib
import os
import subprocess
import sys
import time
from pathlib import Path

import db

GPU_KINDS = {"generate", "edit_render", "prepare_edit", "auto_clip", "render", "batch_render", "speaker_track", "separation", "speaker_analysis", "cli"}
FINISHED = ("done", "error", "cancelled", "interrupted")


class Cancelled(Exception):
    code = "cancelled"


class Handle:
    def __init__(self, job_id: str, fd: int):
        self.job_id, self.fd = job_id, fd


def lock_path() -> Path:
    return Path(os.environ.get("CLIPPER_GPU_LOCK") or (db.APP_DIR / "data" / "gpu.lock"))


# ------------------------------------------------------------------ OS lock
def _os_lock(fd: int, lock: bool) -> bool:
    try:
        if os.name == "nt":
            import msvcrt
            os.lseek(fd, 0, 0)
            msvcrt.locking(fd, msvcrt.LK_NBLCK if lock else msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, (fcntl.LOCK_EX | fcntl.LOCK_NB) if lock else fcntl.LOCK_UN)
        return True
    except OSError:
        return False


def _open_lockfile() -> int:
    p = lock_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(p), os.O_RDWR | os.O_CREAT)
    if os.fstat(fd).st_size == 0:
        os.write(fd, b"\0")
    return fd


# ------------------------------------------------------------------ process helpers
def pid_alive(pid) -> bool:
    if not pid:
        return False
    try:
        import psutil
        if not psutil.pid_exists(int(pid)):
            return False
        return psutil.Process(int(pid)).status() != psutil.STATUS_ZOMBIE
    except Exception:  # noqa: BLE001
        return False


def kill_tree(pid) -> bool:
    """Kill pid and all its descendants. True when the process is gone afterwards. Never kills the current process."""
    if not pid or int(pid) == os.getpid():
        return False
    pid = int(pid)
    import psutil
    try:
        proc = psutil.Process(pid)
        family = proc.children(recursive=True) + [proc]
    except psutil.NoSuchProcess:
        return True
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True)
    for p in family:                                  # anything taskkill missed (or non-Windows)
        with contextlib.suppress(Exception):
            p.kill()
    gone, alive = psutil.wait_procs(family, timeout=5)
    return not alive


def kill_descendants_since(t0: float) -> list[int]:
    """Kill every child (recursive) of THIS process created at/after t0 - 2 s. For in-process dashboard jobs that have no PID of their own."""
    import psutil
    out = []
    me = psutil.Process()
    kids = [c for c in me.children(recursive=True) if c.create_time() >= t0 - 2]
    for c in kids:
        out.append(c.pid)
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(c.pid)], capture_output=True)
        with contextlib.suppress(Exception):
            c.kill()
    psutil.wait_procs(kids, timeout=5)
    return out


# ------------------------------------------------------------------ queue
def _live_queue(con) -> list[str]:
    """Ids of queued GPU rows whose owner is alive, oldest first. Dead owners' rows are marked interrupted."""
    ids = []
    for r in con.execute("SELECT id, owner_pid FROM jobs WHERE gpu=1 AND status='queued' ORDER BY rowid").fetchall():
        if r["owner_pid"] and not pid_alive(r["owner_pid"]):
            con.execute("UPDATE jobs SET status='interrupted', finished_at=?, error='pemilik proses sudah mati' WHERE id=? AND status='queued'", (db.now_iso(), r["id"]))
        else:
            ids.append(r["id"])
    return ids


def _reap_dead_runners(con) -> None:
    for r in con.execute("SELECT id, owner_pid FROM jobs WHERE gpu=1 AND status='running'").fetchall():
        if r["owner_pid"] and r["owner_pid"] != os.getpid() and not pid_alive(r["owner_pid"]):
            con.execute("UPDATE jobs SET status='interrupted', finished_at=?, error='pemilik proses sudah mati' WHERE id=? AND status='running'", (db.now_iso(), r["id"]))
    con.commit()


def queue_position(job_id: str) -> int | None:
    """1 = next in line (or first waiting); None when the job is not queued."""
    con = db.connect()
    try:
        ids = [r[0] for r in con.execute("SELECT id FROM jobs WHERE gpu=1 AND status='queued' ORDER BY rowid")]
    finally:
        con.close()
    return ids.index(job_id) + 1 if job_id in ids else None


def acquire(job_id: str, *, poll: float = 0.4, on_wait=None, timeout: float | None = None) -> Handle:
    """Block until job_id (an existing 'queued' gpu row) is first in line AND the OS lock is free. Raises Cancelled if the row gets cancelled."""
    t0 = time.time()
    while True:
        con = db.connect()
        try:
            row = con.execute("SELECT status FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is None or row["status"] != "queued":
                raise Cancelled(f"job {job_id} tidak lagi antre ({row['status'] if row else 'hilang'})")
            live = _live_queue(con)
            con.commit()
            pos = live.index(job_id) + 1 if job_id in live else 1
            if pos == 1:
                fd = _open_lockfile()
                if _os_lock(fd, True):
                    cur = con.execute("UPDATE jobs SET status='running', run_started_at=?, owner_pid=? WHERE id=? AND status='queued'", (db.now_iso(), os.getpid(), job_id))
                    con.commit()
                    if cur.rowcount == 0:
                        _os_lock(fd, False)
                        os.close(fd)
                        raise Cancelled("dibatalkan saat antre")
                    return Handle(job_id, fd)
                os.close(fd)
                _reap_dead_runners(con)
            if on_wait:
                with contextlib.suppress(Exception):
                    on_wait(pos)
        finally:
            con.close()
        if timeout is not None and time.time() - t0 > timeout:
            raise TimeoutError("GPU lock timeout")
        time.sleep(poll)


def release(h: Handle | None) -> None:
    if h is None:
        return
    with contextlib.suppress(Exception):
        _os_lock(h.fd, False)
    with contextlib.suppress(Exception):
        os.close(h.fd)


def _end_row(job_id: str, status: str, error: str | None = None) -> None:
    con = db.connect()
    try:
        con.execute("UPDATE jobs SET status=?, finished_at=?, error=COALESCE(?, error), progress=CASE WHEN ?='done' THEN 100 ELSE progress END WHERE id=? AND status NOT IN ('cancelled','done','error','interrupted')",
                    (status, db.now_iso(), error, status, job_id))
        con.commit()
    finally:
        con.close()


def _enqueue(kind: str, args: dict | None, pid: int | None) -> str:
    import jobs
    job = jobs.create(kind, args, status="queued", gpu=True, pid=pid)
    return job.id


class _Ctx:
    """What hold() yields: the job id plus cancel helpers."""
    def __init__(self, job_id: str):
        self.id = job_id

    def cancelled(self) -> bool:
        con = db.connect()
        try:
            r = con.execute("SELECT status, cancel_requested FROM jobs WHERE id=?", (self.id,)).fetchone()
        finally:
            con.close()
        return bool(r and (r["cancel_requested"] or r["status"] == "cancelled"))

    def check_cancel(self) -> None:
        if self.cancelled():
            raise Cancelled("dibatalkan")

    def set_pid(self, pid: int | None) -> None:
        con = db.connect()
        try:
            con.execute("UPDATE jobs SET pid=? WHERE id=?", (pid, self.id))
            con.commit()
        finally:
            con.close()


@contextlib.contextmanager
def hold(kind: str, args: dict | None = None, *, pid: int | None = None, on_wait=None, poll: float = 0.4):
    """Queue + lock for the duration of the block. `pid` defaults to the current process (cancel kills this process tree).
    In-process dashboard threads pass pid=0 (no PID; cancel kills their children instead)."""
    job_id = _enqueue(kind, args, os.getpid() if pid is None else (pid or None))
    h = None
    try:
        h = acquire(job_id, poll=poll, on_wait=on_wait)
        yield _Ctx(job_id)
        _end_row(job_id, "done")
    except Cancelled:
        raise
    except BaseException as exc:
        _end_row(job_id, "error", f"{type(exc).__name__}: {exc}"[:300])
        raise
    finally:
        release(h)


_cli_state: dict = {}


def acquire_cli(kind: str, args: dict | None = None, announce=print):
    """One-liner for command-line scripts: wait for the GPU turn, hold the lock until the process exits. Returns the job id (None when skipped)."""
    if os.environ.get("CLIPPER_NO_GPU_LOCK") == "1" or os.environ.get("CLIPPER_GPU_JOB"):
        return None                                       # disabled, or we are a child of a queued dashboard job (parent holds the turn)
    if _cli_state.get("job"):
        return _cli_state["job"]
    job_id = _enqueue(kind, dict(args or {}, argv=sys.argv[1:6]), os.getpid())

    def waiting(pos):
        if announce and _cli_state.get("last") != pos:
            _cli_state["last"] = pos
            announce(f"[gpu_lock] antre GPU, posisi {pos} (job {job_id}); batalkan: python jobs.py cancel {job_id}")
    h = acquire(job_id, on_wait=waiting)
    _cli_state.update(job=job_id, handle=h, failed=False)
    prev = sys.excepthook

    def hook(et, ev, tb):
        _cli_state["failed"] = True
        _cli_state["err"] = f"{et.__name__}: {ev}"[:300]
        prev(et, ev, tb)
    sys.excepthook = hook

    def done():
        _end_row(job_id, "error" if _cli_state.get("failed") else "done", _cli_state.get("err"))
        release(h)
    atexit.register(done)
    if announce:
        announce(f"[gpu_lock] giliran GPU didapat (job {job_id})")
    return job_id


def mark_cli_failed(msg: str = "gagal") -> None:
    """Optional: call before returning a non-zero exit code so the job row ends as 'error' instead of 'done'."""
    _cli_state["failed"] = True
    _cli_state["err"] = msg
