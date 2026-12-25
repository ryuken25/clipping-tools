"""feedback_store.py: Helper for review_notes database table & automated regression mapping.
Fase 9 Bagian D: Belajar dari koreksi.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def get_db():
    import db
    return db.connect()


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def record_note(
    clip_id: str,
    issue: str,
    category: str,
    timestamp: float | None = None,
    action_taken: str | None = None,
) -> int:
    """Record a review note / correction into review_notes."""
    con = get_db()
    now = now_iso()
    cur = con.execute(
        """
        INSERT INTO review_notes (clip_id, timestamp, issue, category, action_taken, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (clip_id, timestamp, issue, category, action_taken or "", now, now),
    )
    con.commit()
    return cur.lastrowid


def list_notes(clip_id: str | None = None, category: str | None = None) -> list[dict]:
    """Retrieve review notes with optional filters."""
    con = get_db()
    query = "SELECT * FROM review_notes WHERE 1=1"
    params = []
    if clip_id:
        query += " AND clip_id = ?"
        params.append(clip_id)
    if category:
        query += " AND category = ?"
        params.append(category)
    query += " ORDER BY id ASC"
    rows = con.execute(query, params).fetchall()
    return [dict(r) for r in rows]


def seed_initial_feedback():
    """Populate database with past user feedback corrections."""
    notes = [
        {
            "clip_id": "jirayut-f6-02",
            "timestamp": 1497.5,
            "issue": "yang pensil jumbo harusnya pensil di arahin",
            "category": "framing",
            "action_taken": "Subject-aware framing via YOLO-World open-vocab detector; test_pensil_jumbo.py",
        },
        {
            "clip_id": "podhub-001",
            "timestamp": 201.6,
            "issue": "kesetingan split view gitu gk enak juga",
            "category": "split",
            "action_taken": "Ganti split-view dengan full frame + PiP bubble & reaction cutaway; test_reactions.py",
        },
        {
            "clip_id": "fase8-general",
            "timestamp": 0.0,
            "issue": "Edge-TTS di 3 detik pertama terkesan bot, ganti cold open asli narasumber",
            "category": "audio",
            "action_taken": "Default cold_open asli narasumber, Edge-TTS dilarang di 3 detik pertama oleh linter",
        },
        {
            "clip_id": "fase8-loop",
            "timestamp": 0.0,
            "issue": "Jangan longgarkan QA untuk loop, snap ke batas kata bukan tengah kata",
            "category": "timing",
            "action_taken": "Word timestamp snap + 80ms/30ms micro-fade; audio.speech_cut_end HARD FAIL",
        },
        {
            "clip_id": "fase8-pacing",
            "timestamp": 0.0,
            "issue": "Jangan semua jeda dipangkas, jeda sebelum punchline dipertahankan",
            "category": "pacing",
            "action_taken": "Pengecualian auto-tighten silence untuk pause <= 1.5s sebelum punchline",
        },
    ]
    con = get_db()
    for n in notes:
        existing = con.execute("SELECT id FROM review_notes WHERE clip_id = ? AND issue = ?", (n["clip_id"], n["issue"])).fetchone()
        if not existing:
            record_note(n["clip_id"], n["issue"], n["category"], n["timestamp"], n["action_taken"])


if __name__ == "__main__":
    seed_initial_feedback()
    print("Seed feedback notes:", len(list_notes()))
    for r in list_notes():
        print(f"[{r['category'].upper()}] {r['clip_id']}: {r['issue']} -> {r['action_taken']}")
