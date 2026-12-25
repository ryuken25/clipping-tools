r"""Optional Telegram notice: when a plan is ready to choose from and when its render is done.

Reads %LOCALAPPDATA%\clipping-tools\telegram.json  {"token": "...", "chat_id": "..."}  (optional "base_url" for the review link, default http://127.0.0.1:8765).
Without that file (or with it incomplete) every function does nothing and returns False.  The token lives only in that file: never in the repo, never logged.
"""
from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from pathlib import Path

CONFIG = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "clipping-tools" / "telegram.json"


def config() -> dict | None:
    try:
        d = json.loads(CONFIG.read_text(encoding="utf-8"))
        if str(d.get("token", "")).strip() and str(d.get("chat_id", "")).strip():
            return d
    except (OSError, ValueError):
        pass
    return None


def send(text: str) -> bool:
    cfg = config()
    if cfg is None:
        return False
    url = f"https://api.telegram.org/bot{cfg['token'].strip()}/sendMessage"
    data = urllib.parse.urlencode({"chat_id": str(cfg["chat_id"]).strip(), "text": text, "disable_web_page_preview": "true"}).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=15) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001 - never raise, never echo the url (it contains the token)
        return False


def review_link(plan_id: int) -> str:
    base = str((config() or {}).get("base_url") or "http://127.0.0.1:8765").rstrip("/")
    return f"{base}/#review/{plan_id}"


def plan_ready(plan_id: int) -> bool:
    import plan_store as PS
    p = PS.get_plan(plan_id, with_words=False)
    if p is None or config() is None:
        return False
    return send(f"Plan siap dipilih: {p['source_title']}\n{len(p['candidates'])} kandidat momen.\nPilih di sini: {review_link(plan_id)}")


def render_done(plan_id: int) -> bool:
    import plan_store as PS
    p = PS.get_plan(plan_id, with_words=False)
    if p is None or config() is None:
        return False
    ok = sum(1 for c in p["candidates"] if c["selected"] and c["render_status"] == "done")
    bad = sum(1 for c in p["candidates"] if c["selected"] and c["render_status"] == "error")
    return send(f"Render selesai: {p['source_title']}\n{ok} klip jadi" + (f", {bad} gagal" if bad else "") + f".\n{review_link(plan_id)}")
