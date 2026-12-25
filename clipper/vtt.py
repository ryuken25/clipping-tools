"""WebVTT reader (YouTube subtitles, keeps the word times)."""
from __future__ import annotations

import html
import re
from pathlib import Path


def _timestamp(value: str) -> float:
    value = value.strip().replace(",", ".")
    pieces = value.split(":")
    if len(pieces) == 2:
        return int(pieces[0]) * 60 + float(pieces[1])
    if len(pieces) == 3:
        return int(pieces[0]) * 3600 + int(pieces[1]) * 60 + float(pieces[2])
    raise ValueError(value)


def _parse_vtt(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    rows = []
    for block in re.split(r"\n\s*\n", text):
        lines = block.splitlines()
        timing = next((line for line in lines if "-->" in line), None)
        if not timing:
            continue
        start_stamp, end_stamp = [part.strip().split()[0] for part in timing.split("-->")]
        start, end = _timestamp(start_stamp), _timestamp(end_stamp)
        raw_body = " ".join(line.strip() for line in lines[lines.index(timing) + 1:] if line.strip())
        time_tags = list(re.finditer(r"<(\d{2}:\d{2}:\d{2}[.,]\d{3})>", raw_body))
        spaced_body = re.sub(r"</(?:c|v)>", " ", raw_body, flags=re.IGNORECASE)
        body = html.unescape(re.sub(r"<[^>]+>", "", spaced_body)).strip()
        if body:
            row = {"start": start, "end": end, "text": body}
            if time_tags:
                # YouTube's inline WebVTT timestamps are word-boundary marks.
                # Keep them so caption cleanup can remove repeated rolling
                # context without shifting the new words late.
                words = []
                cursor = 0
                word_start = start
                timed = False
                spans = [(match.start(), match.end(), _timestamp(match.group(1))) for match in time_tags]
                for tag_start, tag_end, tag_time in spans + [(len(raw_body), len(raw_body), end)]:
                    chunk = html.unescape(re.sub(r"<[^>]+>", "", raw_body[cursor:tag_start])).strip()
                    tokens = re.findall(r"\S+", chunk)
                    word_end = max(word_start, min(end, tag_time))
                    weights = [max(1, len(re.sub(r"\W", "", token))) for token in tokens]
                    total = sum(weights) or 1
                    elapsed = 0
                    for token, weight in zip(tokens, weights):
                        token_start = word_start + (word_end - word_start) * elapsed / total
                        elapsed += weight
                        token_end = word_start + (word_end - word_start) * elapsed / total
                        if token_end <= token_start:
                            token_end = min(end, token_start + 0.04)
                        words.append({"start": round(token_start, 3), "end": round(token_end, 3),
                                      "text": token, "timed": timed})
                    cursor = tag_end
                    word_start = word_end
                    timed = True
                if words:
                    row["words"] = words
            rows.append(row)
    # YouTube auto captions may repeat the previous phrase. Merge exact adjacent duplicates.
    deduped = []
    seen = set()
    for row in rows:
        key = (round(row["start"], 1), row["text"].lower())
        if key in seen:
            continue
        seen.add(key)
        deduped.append(row)
    return deduped
