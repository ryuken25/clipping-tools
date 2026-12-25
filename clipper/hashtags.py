"""Hashtag rules shared by the uploader, smart_desc and the API.

YouTube ignores ALL hashtags of a video when it has more than 15, so more than 15 is a HARD block (never silently trimmed).
Normalised: one '#', no spaces, only letters/digits/underscore, case-insensitive dedupe, '#Shorts' always present (and last).
The first 3 hashtags are shown above the title, so core tags come first and user tags follow in the order given.
"""
from __future__ import annotations

import re

MAX_HASHTAGS = 15
SHORTS = "#Shorts"
DEFAULT_CORE = {
    "vtuber": ["#vtuber", "#hololive", "#vtuberclips"],
    "momen": ["#podcast", "#podcastindonesia", "#clippodcast"],
    "kas": [],
}


class HashtagLimitError(ValueError):
    def __init__(self, n: int):
        super().__init__(f"{n} hashtag (maks {MAX_HASHTAGS} termasuk #Shorts). Lebih dari {MAX_HASHTAGS} membuat YouTube mengabaikan semua hashtag.")
        self.count = n


def normalize_tag(raw) -> str:
    s = re.sub(r"[^\w]", "", str(raw or "").strip().lstrip("#"), flags=re.UNICODE)
    s = s[:60]
    if not s or s.isdigit():          # YouTube ignores all-digit tags
        return ""
    return "#" + s


def normalize_list(tags) -> list[str]:
    seen, out = set(), []
    items = tags if not isinstance(tags, str) else re.split(r"[\s,]+", tags)
    for t in items or []:
        n = normalize_tag(t)
        if n and n.lower() not in seen:
            seen.add(n.lower())
            out.append(n)
    return out


def build(core, user=()) -> list[str]:
    """core + user (+ #Shorts last). Raises HashtagLimitError when the total exceeds 15."""
    tags = [t for t in normalize_list(list(core or []) + list(user or [])) if t.lower() != SHORTS.lower()]
    tags.append(SHORTS)
    if len(tags) > MAX_HASHTAGS:
        raise HashtagLimitError(len(tags))
    return tags


def status(core, user=()) -> dict:
    """For the UI counter: {tags, count, max, ok}. Never raises."""
    tags = [t for t in normalize_list(list(core or []) + list(user or [])) if t.lower() != SHORTS.lower()] + [SHORTS]
    return {"tags": tags, "count": len(tags), "max": MAX_HASHTAGS, "ok": len(tags) <= MAX_HASHTAGS}
