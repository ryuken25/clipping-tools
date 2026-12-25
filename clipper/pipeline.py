from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from bisect import bisect_left
from pathlib import Path
from typing import Callable

from sfx_library import LIBRARY, ensure_library
import sfx_library as _sfxlib
import sfx_mix as _SM


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(__file__).resolve().parent / "data"
PILOT_DIR = ROOT / "test-output" / "UoxCRLAx_uQ"
WEIGHTS = {"hook": 0.25, "context": 0.25, "payoff": 0.25, "pacing": 0.15, "visual": 0.10}
VIRAL_WEIGHTS = {"hook": 0.30, "pacing": 0.20, "context": 0.15, "payoff": 0.15, "share": 0.10, "visual": 0.10}
FPS_DEFAULT = 50
SAMPLE_RATE = 48_000
AUDIO_DEFAULTS = {
    "eq_low_db": -1.0,
    "eq_presence_db": 1.5,
    "eq_air_db": 0.5,
    "compressor_threshold_db": -20.0,
    "compressor_ratio": 2.5,
}
MUSIC_CREDIT = (
    '"Airport Lounge - Disco Ultralounge" by Kevin MacLeod (incompetech.com). '
    "Licensed under Creative Commons Attribution 4.0 International (CC BY 4.0): "
    "https://creativecommons.org/licenses/by/4.0/ Source: "
    "https://www.youtube.com/watch?v=VtEYvt8IMaE. Edited: trimmed, equalized, faded, and ducked under dialogue."
)


def normalize_audio_settings(value: dict | None) -> dict:
    """Clamp the small set of voice-processing controls exposed by Clipping Tools."""
    value = value if isinstance(value, dict) else {}
    return {
        "eq_low_db": round(max(-6.0, min(6.0, float(value.get("eq_low_db", AUDIO_DEFAULTS["eq_low_db"])))), 1),
        "eq_presence_db": round(max(-6.0, min(6.0, float(value.get("eq_presence_db", AUDIO_DEFAULTS["eq_presence_db"])))), 1),
        "eq_air_db": round(max(-6.0, min(6.0, float(value.get("eq_air_db", AUDIO_DEFAULTS["eq_air_db"])))), 1),
        "compressor_threshold_db": round(max(-30.0, min(-8.0, float(value.get("compressor_threshold_db", AUDIO_DEFAULTS["compressor_threshold_db"])))), 1),
        "compressor_ratio": round(max(1.0, min(4.0, float(value.get("compressor_ratio", AUDIO_DEFAULTS["compressor_ratio"])))), 1),
    }


_FF_WHY = re.compile(r"error|invalid|no such|unable|failed|cannot|could not|not found|unconnected|unrecognized|does not|matches no|permission|denied", re.I)


def _ffmpeg_failure(code, lines: list[str]) -> str:
    """'Media processing failed with exit code N.' + the lines that say WHY + the last 14 lines.  ffmpeg dumps the whole filter graph after an error, which pushes the
    reason ("No such filter: 'x'") out of a plain tail; the editor shows this text behind "Lihat detail"."""
    tail = lines[-14:]
    why = [ln for ln in lines[:-14] if _FF_WHY.search(ln) and len(ln) < 400][-8:]
    return f"Media processing failed with exit code {code}." + chr(10) + chr(10).join(why + (["..."] if why else []) + tail)


def _run(args: list[str], cwd: Path | None = None, progress: Callable[[float, str], None] | None = None) -> None:
    if progress is None:
        done = subprocess.run(args, cwd=cwd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
                              creationflags=_LOW_PRIORITY)
        if done.returncode:   # keep ffmpeg's own message (it used to be lost behind CalledProcessError)
            raise RuntimeError(_ffmpeg_failure(done.returncode, (done.stderr or "").splitlines()))
        return
    args = [args[0], "-progress", "pipe:1", "-nostats", *args[1:]]
    proc = subprocess.Popen(args, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    assert proc.stdout is not None
    tail: list[str] = []
    for line in proc.stdout:
        tail.append(line.rstrip())
        if len(tail) > 300:
            tail.pop(0)
        m = re.search(r"out_time_ms=(\d+)", line)
        if m:
            progress(float(m.group(1)) / 1000.0, line.strip())
    code = proc.wait()
    if code:
        raise RuntimeError(_ffmpeg_failure(code, [ln for ln in tail if not ln.startswith(("out_time", "progress=", "frame=", "fps=", "bitrate=", "total_size=", "speed=", "dup_frames=", "drop_frames=", "stream_"))]))


def parse_srt(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8-sig")
    blocks = re.split(r"\n\s*\n", text.strip())
    cues = []
    for block in blocks:
        lines = block.splitlines()
        time_line = next((line for line in lines if "-->" in line), None)
        if not time_line:
            continue
        left, right = [part.strip().split()[0] for part in time_line.split("-->")]
        content = lines[lines.index(time_line) + 1 :]
        cues.append({"start": _parse_stamp(left), "end": _parse_stamp(right), "text": "\n".join(content).strip()})
    return cues


def _parse_stamp(value: str) -> float:
    h, m, tail = value.replace(",", ".").split(":")
    return int(h) * 3600 + int(m) * 60 + float(tail)


def _stamp(seconds: float, comma: bool = True) -> str:
    seconds = max(0.0, seconds)
    ms_total = round(seconds * 1000)
    h, remainder = divmod(ms_total, 3_600_000)
    m, remainder = divmod(remainder, 60_000)
    s, ms = divmod(remainder, 1000)
    sep = "," if comma else "."
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def cues_from_asr(asr_path: Path, start: float, end: float, clip_start: float) -> list[dict]:
    data = json.loads(asr_path.read_text(encoding="utf-8"))
    words = []
    for segment_index, segment in enumerate(data.get("segments", [])):
        for word in segment.get("words", []):
            ws, we = float(word.get("start", segment["start"])), float(word.get("end", segment["end"]))
            if we <= start or ws >= end:
                continue
            token = str(word.get("text", "")).strip()
            if token:
                words.append({"start": max(start, ws) - clip_start, "end": min(end, max(ws + 0.08, we)) - clip_start,
                              "text": token, "segment": segment_index})
    if not words:
        for segment_index, segment in enumerate(data.get("segments", [])):
            if segment["end"] <= start or segment["start"] >= end:
                continue
            words.append({"start": max(start, segment["start"]) - clip_start,
                          "end": min(end, segment["end"]) - clip_start,
                          "text": segment["text"].strip(), "segment": segment_index})
    return _group_words(words)


def _group_words(words: list[dict], max_words: int = 7, max_seconds: float = 3.4) -> list[dict]:
    cues = []
    current = []
    for word in words:
        segment_changed = (current and "segment" in word and "segment" in current[-1]
                           and word["segment"] != current[-1]["segment"])
        if current and (segment_changed or len(current) >= max_words
                        or word["end"] - current[0]["start"] > max_seconds
                        or word["start"] - current[-1]["end"] > 0.7):
            cues.append(_cue_from_words(current))
            current = []
        current.append(word)
        if re.search(r"[.!?…]$", word["text"]) and len(current) >= 3:
            cues.append(_cue_from_words(current))
            current = []
    if current:
        cues.append(_cue_from_words(current))
    return cues


def _cue_from_words(words: list[dict]) -> dict:
    text = " ".join(w["text"] for w in words)
    if len(words) >= 5:
        split = (len(words) + 1) // 2
        text = " ".join(w["text"] for w in words[:split]) + "\n" + " ".join(w["text"] for w in words[split:])
    return {
        "start": max(0.0, words[0]["start"]),
        "end": max(words[-1]["end"], words[0]["start"] + 0.25),
        "text": text,
        "word_timings": [{"start": float(word["start"]), "end": float(word["end"]),
                          "text": str(word["text"]).strip()} for word in words],
    }


def _merge_short_boundary_fragments(cues: list[dict]) -> list[dict]:
    """Join short, unfinished captions to the next phrase when the pause is tiny."""
    merged = []
    index = 0
    while index < len(cues):
        cue = dict(cues[index])
        while index + 1 < len(cues):
            following = cues[index + 1]
            left_words = re.findall(r"\S+", str(cue.get("text", "")))
            right_words = re.findall(r"\S+", str(following.get("text", "")))
            gap = float(following.get("start", 0)) - float(cue.get("end", 0))
            elapsed = float(following.get("end", 0)) - float(cue.get("start", 0))
            terminal = bool(left_words and re.search(r"[.!?…]$", left_words[-1])
                            and not (left_words[-1].startswith("[") and left_words[-1].endswith("]")))
            same_lane = (cue.get("speaker", "") == following.get("speaker", "") and
                         cue.get("speaker_color", "") == following.get("speaker_color", ""))
            if (not left_words or not right_words or len(left_words) > 2 or terminal or not same_lane or
                    "[" in str(cue.get("text", "")) or not -0.25 <= gap <= 0.55 or
                    len(left_words) + len(right_words) > 8 or elapsed > 4.0):
                break
            left_timings = cue.get("word_timings", [])
            right_timings = following.get("word_timings", [])
            cue = {
                **cue,
                "end": following["end"],
                "text": f"{str(cue['text']).replace(chr(10), ' ').strip()} {str(following['text']).replace(chr(10), ' ').strip()}",
                "word_timings": left_timings + right_timings if len(left_timings) == len(left_words)
                and len(right_timings) == len(right_words) else [],
            }
            index += 1
        merged.append(cue)
        index += 1
    # VTT cue boundaries often drift by a frame. Two adjacent captions from
    # the same speaker must not be visible at once, which otherwise flashes
    # the prior line underneath the next one during playback.
    for previous, following in zip(merged, merged[1:]):
        same_lane = (previous.get("speaker", "") == following.get("speaker", "") and
                     previous.get("speaker_color", "") == following.get("speaker_color", ""))
        overlap = float(previous.get("end", 0)) - float(following.get("start", 0))
        if same_lane and 0 < overlap <= 0.08:
            boundary = float(following["start"])
            previous["end"] = boundary
            for timing in previous.get("word_timings", []):
                timing["end"] = min(float(timing.get("end", boundary)), boundary)
    return merged


def _transcript_overlap_adjustments(segments: list[dict]) -> tuple[set[int], dict[int, int]]:
    """Find provisional ASR snapshots and repeated rolling-text prefixes.

    Some subtitle/transcript sources emit a 10 ms partial result at a cue
    boundary, then repeat that text at the start of the finalized result. When
    the partial is also the previous cue's ending words, it is strong evidence
    that the next finalized cue is a rolling update, not a second delivery of
    the same phrase. Keep ordinary repeated dialogue when that marker is
    absent.
    """
    ordered = sorted(enumerate(segments), key=lambda item: (float(item[1].get("start", 0)),
                                                             float(item[1].get("end", 0))))
    drop: set[int] = set()
    trim_prefix: dict[int, int] = {}

    def tokens(segment: dict) -> list[str]:
        return re.findall(r"\S+", str(segment.get("text", "")).strip())

    def normalized(values: list[str]) -> list[str]:
        return [re.sub(r"[^\w]", "", value, flags=re.UNICODE).casefold() for value in values]

    for position, (marker_index, marker) in enumerate(ordered):
        try:
            marker_start, marker_end = float(marker["start"]), float(marker["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if marker_end - marker_start > 0.05:
            continue
        marker_words = tokens(marker)
        marker_norm = normalized(marker_words)
        if not marker_norm or any(not token for token in marker_norm):
            continue

        next_pos = next((p for p in range(position + 1, len(ordered))
                         if float(ordered[p][1].get("end", 0)) - float(ordered[p][1].get("start", 0)) > 0.05), None)
        if next_pos is None:
            continue
        next_index, following = ordered[next_pos]
        try:
            next_start = float(following["start"])
        except (KeyError, TypeError, ValueError):
            continue
        following_norm = normalized(tokens(following))
        if (next_start - marker_end > 0.08 or len(following_norm) < len(marker_norm) or
                following_norm[:len(marker_norm)] != marker_norm):
            continue

        # The marker itself is an obsolete partial cue; the finalized cue
        # carries its text and should be the only visible version.
        drop.add(marker_index)

        previous_pos = next((p for p in range(position - 1, -1, -1)
                             if float(ordered[p][1].get("end", 0)) - float(ordered[p][1].get("start", 0)) > 0.05), None)
        if previous_pos is None:
            continue
        previous_index, previous = ordered[previous_pos]
        try:
            previous_end = float(previous["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if marker_start - previous_end > 0.08:
            continue
        previous_norm = normalized(tokens(previous))
        if len(previous_norm) < len(marker_norm) or previous_norm[-len(marker_norm):] != marker_norm:
            continue

        overlap = min(len(previous_norm), len(following_norm))
        while overlap and previous_norm[-overlap:] != following_norm[:overlap]:
            overlap -= 1
        if overlap >= len(marker_norm):
            trim_prefix[next_index] = max(trim_prefix.get(next_index, 0), overlap)
    return drop, trim_prefix


def load_candidate_cues(candidate: dict, root: Path = ROOT) -> list[dict]:
    start, end = float(candidate["source_start"]), float(candidate["source_end"])
    clip_file = candidate.get("caption_file")
    if clip_file:
        cues = parse_srt(PILOT_DIR / clip_file)
        if cues:
            return cues
    asr_file = candidate.get("asr_file")
    if asr_file and (PILOT_DIR / asr_file).exists():
        return cues_from_asr(PILOT_DIR / asr_file, start, end, start)
    transcript_rel = candidate.get("transcript_path")
    transcript_path = (root / transcript_rel) if transcript_rel else None
    if transcript_path and transcript_path.is_file():
        data = json.loads(transcript_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = data.get("segments", [])
        dropped_segments, trimmed_prefixes = _transcript_overlap_adjustments(data)
        words = []
        for segment_index, seg in enumerate(data):
            if segment_index in dropped_segments:
                continue
            if seg["end"] <= start or seg["start"] >= end:
                continue
            if seg.get("words"):
                trim_count = min(len(seg["words"]), trimmed_prefixes.get(segment_index, 0))
                for word_index, word in enumerate(seg["words"]):
                    if word_index < trim_count:
                        continue
                    word_start, word_end = float(word.get("start", seg["start"])), float(word.get("end", seg["end"]))
                    if (trim_count and word_index == trim_count and word.get("timed") is False):
                        # Untagged text before the first inline VTT marker can
                        # include rolling context; after trimming it, the first
                        # new token begins with the finalized cue itself.
                        word_start = float(seg["start"])
                    if word_end <= start or word_start >= end:
                        continue
                    token = str(word.get("text", "")).strip()
                    if token:
                        words.append({"start": max(start, word_start) - start,
                                      "end": min(end, word_end) - start,
                                      "text": token, "segment": segment_index})
            else:
                tokens = re.findall(r"\S+", str(seg.get("text", "")).strip())
                trim_count = min(len(tokens), trimmed_prefixes.get(segment_index, 0))
                if trim_count:
                    # A VTT rolling cue starts when its new suffix arrives;
                    # the repeated prefix is stale context, not elapsed speech.
                    # Redistribute the retained suffix over that cue's interval.
                    tokens = tokens[trim_count:]
                    weights = [max(1, len(re.sub(r"\W", "", token))) for token in tokens]
                    total_weight = sum(weights) or 1
                    elapsed_weight = 0
                    for token_index, (token, weight) in enumerate(zip(tokens, weights)):
                        token_start = float(seg["start"]) + (float(seg["end"]) - float(seg["start"])) * elapsed_weight / total_weight
                        elapsed_weight += weight
                        token_end = float(seg["start"]) + (float(seg["end"]) - float(seg["start"])) * elapsed_weight / total_weight
                        if token_end <= start or token_start >= end:
                            continue
                        words.append({"start": max(start, token_start) - start,
                                      "end": min(end, max(token_start + 0.04, token_end)) - start,
                                      "text": token, "segment": segment_index})
                else:
                    words.append({"start": max(start, seg["start"]) - start,
                                  "end": min(end, seg["end"]) - start,
                                  "text": " ".join(tokens), "segment": segment_index})
        return _merge_short_boundary_fragments(_group_words(words, max_words=8, max_seconds=4.0))
    return []


def serialize_cues(cues: list[dict]) -> list[dict]:
    clean = []
    for cue in cues:
        text = str(cue.get("text", "")).strip()[:240]
        if not text:
            continue
        start = max(0.0, float(cue.get("start", 0)))
        end = max(start + 0.05, float(cue.get("end", start + 1)))
        speaker = str(cue.get("speaker", "")).strip()[:40]
        raw_color = str(cue.get("speaker_color", "")).strip()
        color = raw_color.upper() if re.fullmatch(r"#[0-9a-fA-F]{6}", raw_color) else ""
        tokens = re.findall(r"\S+", text)
        timings = cue.get("word_timings", [])
        normalized_timings = []
        if isinstance(timings, list) and len(timings) == len(tokens):
            for token, timing in zip(tokens, timings):
                try:
                    # Keep Whisper's word-level timings when the editor changes
                    # only letter case (the default SRT export is uppercase).
                    # This is important for karaoke highlighting: an unchanged
                    # all-caps SRT must not degrade back to proportional timing.
                    if str(timing.get("text", token)).casefold() != token.casefold():
                        normalized_timings = []
                        break
                    word_start = max(start, float(timing["start"]))
                    word_end = min(end, float(timing["end"]))
                except (KeyError, TypeError, ValueError):
                    normalized_timings = []
                    break
                if word_end <= word_start:
                    normalized_timings = []
                    break
                normalized_timings.append({"start": round(word_start, 3), "end": round(word_end, 3),
                                           "text": token})
        if len(normalized_timings) != len(tokens):
            # Edited or manually-created captions still get a usable word-follow
            # preview; ASR-backed timings replace this approximation when present.
            weights = [max(1, len(re.sub(r"\W", "", token))) for token in tokens]
            total_weight = sum(weights) or 1
            cursor = start
            for index, (token, weight) in enumerate(zip(tokens, weights)):
                word_end = end if index == len(tokens) - 1 else start + (end - start) * sum(weights[:index + 1]) / total_weight
                normalized_timings.append({"start": round(cursor, 3), "end": round(max(cursor + 0.01, word_end), 3),
                                           "text": token})
                cursor = word_end
        clean.append({"start": round(start, 3), "end": round(end, 3), "text": text,
                      "speaker": speaker, "speaker_color": color, "word_timings": normalized_timings})
    clean.sort(key=lambda c: (c["start"], c["end"], c["speaker"].casefold()))
    # Remove short ASR/editor fragments that repeat the beginning of a longer
    # cue at nearly the same time (for example 0.00–0.25s "hello" followed by
    # 0.01–1.40s "hello there"). Keep simultaneous speakers and color tracks.
    duplicate_indexes = set()
    for short_index, short in enumerate(clean):
        short_words = re.findall(r"\w+", short["text"].casefold())
        if not short_words:
            continue
        for long_index, long in enumerate(clean):
            if short_index == long_index:
                continue
            if (short["speaker"].casefold() != long["speaker"].casefold() or
                    short["speaker_color"] != long["speaker_color"]):
                continue
            if abs(short["start"] - long["start"]) > 0.16 or long["end"] < short["end"] - 0.05:
                continue
            long_words = re.findall(r"\w+", long["text"].casefold())
            if len(long_words) <= len(short_words):
                continue
            if long_words[:len(short_words)] == short_words and short["end"] <= long["start"] + 0.5:
                duplicate_indexes.add(short_index)
                break
    # Overlapping ASR windows can also emit the last word of a complete cue
    # again as a tiny cue immediately after it. Drop only when aligned word
    # timing proves the repeated token lasts <60 ms; a real emphasized repeat
    # or a word after a pause remains visible.
    for short_index, short in enumerate(clean):
        short_words = re.findall(r"\w+", short["text"].casefold())
        short_timings = short.get("word_timings", [])
        if len(short_words) != 1 or len(short_timings) != 1:
            continue
        try:
            if float(short_timings[0]["end"]) - float(short_timings[0]["start"]) >= 0.06:
                continue
        except (KeyError, TypeError, ValueError):
            continue
        for long_index, long in enumerate(clean):
            if short_index == long_index:
                continue
            if (short["speaker"].casefold() != long["speaker"].casefold() or
                    short["speaker_color"] != long["speaker_color"] or
                    long["start"] >= short["start"]):
                continue
            boundary_gap = short["start"] - long["end"]
            if not -0.08 <= boundary_gap <= 0.16:
                continue
            long_words = re.findall(r"\w+", long["text"].casefold())
            long_timings = long.get("word_timings", [])
            if not long_words or long_words[-1:] != short_words or not long_timings:
                continue
            try:
                same_token = re.sub(r"\W", "", str(long_timings[-1]["text"])).casefold() == short_words[0]
                adjacent = abs(float(short_timings[0]["start"]) - float(long_timings[-1]["end"])) <= 0.04
            except (KeyError, TypeError, ValueError):
                continue
            if same_token and adjacent:
                duplicate_indexes.add(short_index)
                break
    return [cue for index, cue in enumerate(clean) if index not in duplicate_indexes]


def attach_word_timings(cues: list[dict], candidate: dict, root: Path = ROOT) -> list[dict]:
    """Align caption words to the transcript's local ASR word timestamps."""
    provided_timing_cues = set()
    for cue in cues:
        tokens = re.findall(r"\S+", str(cue.get("text", "")).strip())
        timings = cue.get("word_timings", [])
        if not tokens or not isinstance(timings, list) or len(timings) != len(tokens):
            continue
        valid = True
        for token, timing in zip(tokens, timings):
            try:
                valid = (valid and str(timing.get("text", token)).casefold() == token.casefold()
                         and float(timing["end"]) > float(timing["start"]))
            except (KeyError, TypeError, ValueError):
                valid = False
                break
        if valid:
            provided_timing_cues.add((round(float(cue.get("start", 0)), 3),
                                      round(float(cue.get("end", 0)), 3),
                                      str(cue.get("text", "")).casefold()))
    clean = serialize_cues(cues)
    transcript_rel = candidate.get("transcript_path")
    transcript_path = (root / transcript_rel) if transcript_rel else None
    if not transcript_path or not transcript_path.is_file():
        return clean
    try:
        data = json.loads(transcript_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return clean
    segments = data.get("segments", []) if isinstance(data, dict) else data
    clip_start = float(candidate.get("source_start", 0))
    clip_end = float(candidate.get("source_end", clip_start))
    asr_words = []
    for segment in segments:
        for word in segment.get("words", []):
            try:
                source_start = float(word.get("start", segment["start"]))
                source_end = float(word.get("end", segment["end"]))
            except (KeyError, TypeError, ValueError):
                continue
            start = max(clip_start, source_start) - clip_start
            end = min(clip_end, max(source_start + 0.04, source_end)) - clip_start
            token = str(word.get("text", "")).strip()
            if token and end > start:
                asr_words.append({"start": start, "end": end, "text": token})
    if not asr_words:
        return clean

    for cue in clean:
        key = (round(cue["start"], 3), round(cue["end"], 3), cue["text"].casefold())
        if key in provided_timing_cues:
            continue
        display_tokens = re.findall(r"\S+", cue["text"])
        candidates = [word for word in asr_words
                      if word["end"] > cue["start"] and word["start"] < cue["end"]]
        aligned = []
        index = 0
        for token in display_tokens:
            target = re.sub(r"[^\w]", "", token, flags=re.UNICODE).casefold()
            if not target:
                aligned = []
                break
            combined = ""
            first = index
            match = None
            while index < len(candidates) and index - first < 4:
                current = re.sub(r"[^\w]", "", candidates[index]["text"], flags=re.UNICODE).casefold()
                if not current:
                    index += 1
                    continue
                combined += current
                index += 1
                if combined == target:
                    match = candidates[first:index]
                    break
                if not target.startswith(combined):
                    break
            if not match:
                aligned = []
                break
            aligned.append({"start": round(match[0]["start"], 3),
                            "end": round(match[-1]["end"], 3), "text": token})
        if len(aligned) == len(display_tokens):
            cue["word_timings"] = aligned
    return serialize_cues(clean)


def write_srt(cues: list[dict], dest: Path) -> None:
    blocks = []
    for index, cue in enumerate(serialize_cues(cues), 1):
        blocks.append(f"{index}\n{_stamp(cue['start'])} --> {_stamp(cue['end'])}\n{cue['text'].upper()}")
    dest.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")


def write_ass(cues: list[dict], dest: Path, title: str, style: dict | None = None) -> None:
    style = style or {}
    size = int(style.get("size", 62))
    animation = str(style.get("animation", "fade"))
    if animation not in ("none", "fade", "rise", "micro_pop"):
        animation = "fade"
    accent = str(style.get("accent", "#F2BE5A")).lstrip("#")
    rr, gg, bb = accent[0:2], accent[2:4], accent[4:6]
    # ASS stores colors in BGR order and includes alpha first.
    ass_accent = f"&H00{bb}{gg}{rr}&"
    margin_v = 380 if style.get("position", "lower") == "lower" else 570
    font_name = str(style.get("font", "Bahnschrift")).replace(",", " ").replace("\n", " ")[:40]
    clean_cues = serialize_cues(cues)
    speaker_styles = {}
    style_lines = []
    for cue in clean_cues:
        if not cue["speaker"]:
            continue
        color = cue["speaker_color"] or "#F2BE5A"
        key = (cue["speaker"].casefold(), color)
        if key in speaker_styles:
            continue
        style_name = f"Speaker{len(speaker_styles) + 1:03d}"
        speaker_styles[key] = style_name
        sr, sg, sb = color[1:3], color[3:5], color[5:7]
        style_lines.append(
            f"Style: {style_name},{font_name},{size},&H00{sb}{sg}{sr}&,&H00{sb}{sg}{sr}&,&H0016110D,&H0016110D,-1,0,0,0,100,100,0,0,1,3.8,1.4,2,96,96,{margin_v},1"
        )
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 0
ScaledBorderAndShadow: yes
[V4+ Styles]
Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding
Style: Caption,{font_name},{size},&H00F4F1EA,&H00F4F1EA,&H0016110D,&H0016110D,-1,0,0,0,100,100,0,0,1,3.8,1.4,2,96,96,{margin_v},1
{chr(10).join(style_lines)}
[Events]
Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text
"""
    def ass_clock(seconds: float) -> str:
        centiseconds = max(0, int(round(seconds * 100)))
        hours, remainder = divmod(centiseconds, 360_000)
        minutes, remainder = divmod(remainder, 6_000)
        whole_seconds, cs = divmod(remainder, 100)
        return f"{hours}:{minutes:02d}:{whole_seconds:02d}.{cs:02d}"

    def ass_color(value: str) -> str:
        value = value.lstrip("#")
        return f"&H00{value[4:6]}{value[2:4]}{value[0:2]}&"

    def cue_text(cue: dict, active_word: int, previous_word: int,
                 style_name: str, active_color: str) -> str:
        parts = re.findall(r"\s+|\S+", cue["text"])
        rendered = []
        word_index = 0
        for part in parts:
            if part.isspace():
                rendered.append(part.replace("\n", r"\N"))
                continue
            token = part.upper().replace("{", "(").replace("}", ")").replace("\\", "＼")
            color = active_color if word_index == active_word else "#F4F1EA"
            previous_color = active_color if word_index == previous_word else "#F4F1EA"
            if animation == "fade" and color != previous_color:
                color_tags = ("{\\1c" + ass_color(previous_color)
                              + "\\t(0,80,\\1c" + ass_color(color) + ")}")
            else:
                color_tags = "{\\1c" + ass_color(color) + "}"
            rendered.append(color_tags + token)
            word_index += 1
        return "".join(rendered)

    # Keep the whole phrase visible while coloring only the word that is
    # actually being spoken; pauses between ASR words return the phrase to white.
    events = []
    for cue in clean_cues:
        timings = cue["word_timings"]
        active_cues = [other for other in clean_cues
                       if other["start"] < cue["end"] and other["end"] > cue["start"]]
        rank = next((rank for rank, other in enumerate(active_cues) if other is cue), 0)
        style_name = (speaker_styles.get((cue["speaker"].casefold(), cue["speaker_color"] or "#F2BE5A"), "Caption")
                      if cue["speaker"] else "Caption")
        active_color = cue["speaker_color"] or f"#{rr}{gg}{bb}"
        cue_start, cue_end = float(cue["start"]), float(cue["end"])
        boundaries = {cue_start, cue_end}
        for timing in timings:
            boundaries.add(max(cue_start, min(cue_end, float(timing["start"]))))
            boundaries.add(max(cue_start, min(cue_end, float(timing["end"]))))
        boundaries = sorted(boundaries)
        previous_word = -1
        for interval_index, (event_start, event_end) in enumerate(zip(boundaries, boundaries[1:])):
            if event_end - event_start < 0.005:
                continue
            midpoint = (event_start + event_end) / 2
            active_word = next((index for index, timing in enumerate(timings)
                                if float(timing["start"]) <= midpoint < float(timing["end"])), -1)
            tags = []
            if len(active_cues) > 1:
                base_y = 960 if style.get("position") == "mid" else 1920 - margin_v
                y = base_y - rank * int(size * 1.28)
                tags.extend((r"\an5", f"\\pos(540,{y})"))
            elif style.get("position") == "mid":
                tags.extend((r"\an5", r"\pos(540,960)"))
            elif animation == "rise":
                if interval_index == 0:
                    tags.extend((r"\an2", f"\\move(540,{1920 - margin_v + 14},540,{1920 - margin_v},0,180)"))
                else:
                    tags.extend((r"\an2", f"\\pos(540,{1920 - margin_v})"))
            if interval_index == 0:
                if animation == "micro_pop":
                    tags.extend((r"\fscx96\fscy96", r"\t(0,150,\fscx100\fscy100)"))
            motion = "{" + "".join(tags) + "}" if tags else ""
            text = cue_text(cue, active_word, previous_word, style_name, active_color)
            events.append((event_start,
                           f"Dialogue: 1,{ass_clock(event_start)},{ass_clock(event_end)},{style_name},,0,0,0,,{motion}{text}"))
            previous_word = active_word
    dest.write_text(header + "\n".join(line for _, line in sorted(events, key=lambda event: event[0])) + "\n",
                    encoding="utf-8")


def _source_info(path: Path) -> dict:
    raw = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration", "-show_entries",
        "stream=codec_type,width,height,r_frame_rate,sample_rate,channels", "-of", "json", str(path),
    ], text=True)
    info = json.loads(raw)
    video = next(s for s in info["streams"] if s["codec_type"] == "video")
    n, d = video["r_frame_rate"].split("/")
    return {"duration": float(info["format"]["duration"]), "width": int(video["width"]), "height": int(video["height"]), "fps": float(n) / float(d)}


def _crop_geometry(info: dict) -> tuple[int, int, int]:
    if info["width"] / info["height"] > 9 / 16:
        crop_h = info["height"]
        crop_w = int(round(crop_h * 9 / 16))
    else:
        crop_w = info["width"]
        crop_h = int(round(crop_w * 16 / 9))
    return crop_w, crop_h, max(0, info["width"] - crop_w)


def _base_crop_points(candidate: dict, info: dict, crop_mode: str, crop_x: int,
                      crop_w: int, max_x: int) -> list[tuple[float, int]]:
    default_x = max(0, min(max_x, int(round(crop_x))))
    speaker_track = candidate.get("speaker_track") or {}
    speaker_keys = speaker_track.get("keyframes", [])
    if crop_mode == "auto" and speaker_keys:
        selected = _stabilize_speaker_track(speaker_keys, crop_w, max_x)
        selected.sort()
        if selected:
            return selected
    if crop_mode == "auto" and candidate.get("id") == "anniversary":
        reframes = json.loads((PILOT_DIR / "reframe-map.json").read_text(encoding="utf-8"))["keyframes"]
        keys = [(float(k["source_seconds"]), int(k["crop_x"])) for k in reframes]
        start = float(candidate["source_start"])
        selected = [(max(0.0, when - start), max(0, min(max_x, x))) for when, x in keys if when < float(candidate["source_end"])]
        if selected:
            selected.sort()
            return selected
    if crop_mode == "center":
        default_x = max_x // 2
    duration = max(0.0, float(candidate.get("source_end", 0)) - float(candidate.get("source_start", 0)))
    return [(0.0, default_x), (duration, default_x)] if duration > 0 else [(0.0, default_x)]


def _stabilize_speaker_track(keys: list[dict], crop_w: int, max_x: int) -> list[tuple[float, int]]:
    """Turn noisy face detections into restrained, editorial camera moves.

    The tracker samples every half-second. A short median rejects one-off face
    swaps, while a deadband and velocity limit prevent head motion from making
    the portrait crop wobble. Sustained speaker changes still pan to the new
    position, but do so as a deliberate move over several seconds.
    """
    raw: list[tuple[float, int, float]] = []
    for key in keys:
        try:
            when = max(0.0, float(key["time"]))
            left = max(0, min(max_x, int(key["crop_x"])))
            confidence = max(0.0, min(1.0, float(key.get("confidence", 1.0))))
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        raw.append((when, left, confidence))
    raw.sort(key=lambda item: item[0])
    if len(raw) < 2:
        return [(when, left) for when, left, _ in raw]

    # A five-sample median is about a 2.5 s window at the tracker cadence.
    # It rejects short detector jumps without flattening a sustained reframe.
    targets: list[tuple[float, int]] = []
    radius = 2
    for index, (when, left, confidence) in enumerate(raw):
        window = raw[max(0, index - radius):min(len(raw), index + radius + 1)]
        dependable = [value for _, value, score in window if score >= 0.30]
        if dependable:
            dependable.sort()
            middle = len(dependable) // 2
            target = (dependable[middle] if len(dependable) % 2
                      else round((dependable[middle - 1] + dependable[middle]) / 2))
        else:
            target = left
        targets.append((when, target))

    # Keep the opening composition as the anchor; filtering should never make
    # the crop jump before the first analyzed frame.
    stable: list[tuple[float, int]] = [(raw[0][0], raw[0][1])]
    deadband = max(10, round(crop_w * 0.025))
    max_speed = max(1.0, crop_w * 0.075)  # crop widths per second
    for when, target in targets[1:]:
        previous_time, previous_left = stable[-1]
        dt = max(0.0, when - previous_time)
        delta = target - previous_left
        if abs(delta) <= deadband:
            next_left = previous_left
        else:
            max_step = max(1, round(max_speed * dt))
            next_left = previous_left + max(-max_step, min(max_step, delta))
        stable.append((when, max(0, min(max_x, next_left))))
    return stable


def _crop_expr(candidate: dict, info: dict, crop_mode: str, crop_x: int) -> tuple[int, int, str]:
    crop_w, crop_h, max_x = _crop_geometry(info)
    points = _base_crop_points(candidate, info, crop_mode, crop_x, crop_w, max_x)
    return crop_w, crop_h, _crop_curve_expr(points)


def _crop_plan(candidate: dict, info: dict, crop_mode: str, crop_x: int,
               duration: float, fps: int = FPS_DEFAULT) -> tuple[int, int, str, str, bool]:
    """Combine speaker tracking with user framing keyframes for crop and zoom."""
    crop_w, crop_h, max_x = _crop_geometry(info)
    baseline = _base_crop_points(candidate, info, crop_mode, crop_x, crop_w, max_x)
    # Add clip endpoints so a manual correction eases into and out of the
    # underlying track instead of being held across the whole clip.
    baseline = sorted(baseline)
    if baseline:
        if baseline[0][0] > 0:
            baseline.insert(0, (0.0, baseline[0][1]))
        if baseline[-1][0] < duration:
            baseline.append((duration, baseline[-1][1]))
    if not baseline:
        baseline = [(0.0, max_x // 2), (duration, max_x // 2)]

    nodes: dict[float, tuple[int, float]] = {
        float(when): (int(left), 1.0) for when, left in baseline
    }
    for key in candidate.get("crop_keyframes", []):
        try:
            when = max(0.0, min(duration, float(key["time"])))
            pan = max(0.0, min(1.0, float(key["x"])))
            zoom = max(1.0, min(2.0, float(key.get("zoom", 1.0))))
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        left = int(round(pan * max_x))
        nodes[when] = (left, zoom)

    points = sorted((when, values[0]) for when, values in nodes.items())
    zoom_points = sorted((when, values[1]) for when, values in nodes.items())
    crop_expr = _crop_curve_expr(points)
    zoom_expr = _crop_curve_expr(zoom_points, time_var="on/" + str(max(1, int(fps))))
    has_zoom = any(zoom > 1.0001 for _, zoom in zoom_points)
    return crop_w, crop_h, crop_expr, zoom_expr, has_zoom


def _square_crop_plan(candidate: dict, info: dict, crop_mode: str, crop_x: int,
                      duration: float, fps: int = FPS_DEFAULT) -> tuple[int, str, str, bool]:
    """Build a square foreground crop, translating portrait face tracks to square framing."""
    crop_w = min(int(info["width"]), int(info["height"]))
    max_x = max(0, int(info["width"]) - crop_w)
    portrait_w, _, portrait_max_x = _crop_geometry(info)
    try:
        default_x = round(max_x * max(0.0, min(1.0, float(crop_x) / max(1, portrait_max_x))))
    except (TypeError, ValueError, OverflowError):
        default_x = max_x // 2
    if crop_mode == "center":
        default_x = max_x // 2

    baseline: list[tuple[float, int]] = []
    track = (candidate.get("speaker_track") or {}).get("keyframes", [])
    if crop_mode == "auto" and track:
        projected = []
        for key in track:
            try:
                face_center = float(key["crop_x"]) + portrait_w / 2
                left = max(0, min(max_x, round(face_center - crop_w / 2)))
                projected.append({"time": float(key["time"]), "crop_x": left,
                                  "confidence": float(key.get("confidence", 1.0))})
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
        if projected:
            baseline = _stabilize_speaker_track(projected, crop_w, max_x)

    if not baseline:
        clip_duration = max(0.0, float(candidate.get("source_end", 0)) - float(candidate.get("source_start", 0)))
        baseline = [(0.0, default_x), (clip_duration, default_x)] if clip_duration else [(0.0, default_x)]
    baseline.sort()
    if baseline[0][0] > 0:
        baseline.insert(0, (0.0, baseline[0][1]))
    if baseline[-1][0] < duration:
        baseline.append((duration, baseline[-1][1]))

    nodes: dict[float, tuple[int, float]] = {float(when): (int(left), 1.0) for when, left in baseline}
    for key in candidate.get("crop_keyframes", []):
        try:
            when = max(0.0, min(duration, float(key["time"])))
            pan = max(0.0, min(1.0, float(key["x"])))
            zoom = max(1.0, min(2.0, float(key.get("zoom", 1.0))))
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        nodes[when] = (round(pan * max_x), zoom)
    points = sorted((when, values[0]) for when, values in nodes.items())
    zoom_points = sorted((when, values[1]) for when, values in nodes.items())
    return (crop_w, _crop_curve_expr(points),
            _crop_curve_expr(zoom_points, time_var="on/" + str(max(1, int(fps)))),
            any(zoom > 1.0001 for _, zoom in zoom_points))


def _crop_curve_expr(points: list[tuple[float, float | int]], time_var: str = "t") -> str:
    """Build an interpolated crop expression without deep condition nesting.

    FFmpeg evaluates crop coordinates per frame, but deeply nested ``if``
    expressions fail on longer clips. A balanced decision tree keeps the
    expression depth logarithmic while preserving every tracking keyframe.
    """
    points = sorted(points)
    if len(points) == 1:
        return str(points[0][1])

    def interval(lo: int, hi: int) -> str:
        if hi - lo == 1:
            previous_t, previous_x = points[lo]
            when, x = points[hi]
            span = max(0.001, when - previous_t)
            left = f"{previous_x:g}" if isinstance(previous_x, float) else str(previous_x)
            right = f"{x:g}" if isinstance(x, float) else str(x)
            return f"{left}+({right}-{left})*({time_var}-{previous_t:.3f})/{span:.3f}"
        mid = (lo + hi) // 2
        return f"if(lt({time_var},{points[mid][0]:.3f}),{interval(lo, mid)},{interval(mid, hi)})"

    first_t, first_x = points[0]
    last_t, last_x = points[-1]
    first_value = f"{first_x:g}" if isinstance(first_x, float) else str(first_x)
    last_value = f"{last_x:g}" if isinstance(last_x, float) else str(last_x)
    return (f"if(lt({time_var},{first_t:.3f}),{first_value},"
            f"if(lt({time_var},{last_t:.3f}),{interval(0, len(points) - 1)},{last_value}))")


OPENING_HOOK_SECONDS = 2.6


def _brand_font(size: int, bold: bool = False):
    from PIL import ImageFont

    candidates = []
    windows = Path(__import__("os").environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    candidates.extend(windows / name for name in (("seguisb.ttf", "arialbd.ttf") if bold else ("segoeui.ttf", "arial.ttf")))
    candidates.extend((Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),))
    for path in candidates:
        try:
            if path.is_file():
                return ImageFont.truetype(str(path), size)
        except OSError:
            continue
    return ImageFont.load_default()


def _wrap_brand_title(text: str, draw, font, max_width: int, max_lines: int = 3) -> list[str]:
    words = re.sub(r"\s+", " ", str(text)).strip().split(" ")
    lines: list[str] = []
    line = ""
    for word in words:
        trial = f"{line} {word}".strip()
        if line and draw.textlength(trial, font=font) > max_width:
            lines.append(line)
            line = word
        else:
            line = trial
    if line:
        lines.append(line)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        while lines[-1] and draw.textlength(lines[-1] + "…", font=font) > max_width:
            lines[-1] = lines[-1][:-1]
        lines[-1] = lines[-1].rstrip() + "…"
    return lines


def _make_brand_overlays(project: dict, candidate: dict, outdir: Path, tpl: dict | None = None) -> tuple[Path | None, Path | None]:
    """Create full-frame transparent PNGs for the channel mark and opening hook.  `tpl` (templates.py) supplies badge text / mark / style."""
    from PIL import Image, ImageDraw

    brand_path = None
    _badge = {}
    if tpl:
        import template_render as _TR
        _badge = _TR.badge_args(tpl, Path(__file__).resolve().parent)
    if project.get("branding_enabled", True) and _badge.get("enabled", True):
        brand_path = outdir / "brand-overlay.png"
        # new badge (brand_badge.py): cropped mark, Bahnschrift label, near-solid box. style: minimal (default, the owner's pick) | pill | tag | legacy
        style = str(candidate.get("brand_style") or project.get("brand_style") or _badge.get("style") or "minimal").lower()
        if style != "legacy":
            try:
                import importlib.util as _ilu
                _spec = _ilu.spec_from_file_location("brand_badge", str(Path(__file__).with_name("brand_badge.py")))
                _bb = _ilu.module_from_spec(_spec)
                _spec.loader.exec_module(_bb)
                _scale = float(candidate.get("brand_scale") or project.get("brand_scale") or _badge.get("scale") or 1.0)
                if _badge:
                    _bb.render_badge(style, _scale, text=_badge.get("text"), mark_path=_badge.get("mark_path")).save(brand_path, optimize=True)
                else:
                    _bb.render_badge(style, _scale).save(brand_path, optimize=True)
            except Exception:  # noqa: BLE001 - a badge problem must never break a render: fall back to the old drawing
                style = "legacy"
        if style == "legacy":
            canvas = Image.new("RGBA", (1080, 1920), (0, 0, 0, 0))
            draw = ImageDraw.Draw(canvas)
            draw.rounded_rectangle((44, 38, 388, 134), radius=30,
                                   fill=(7, 9, 8, 184), outline=(244, 239, 225, 34), width=1)
            icon_path = ROOT / "clipper" / "static" / "assets" / "brand-mark.png"
            if icon_path.is_file():
                with Image.open(icon_path) as source_icon:
                    icon = source_icon.convert("RGBA")
                    icon.thumbnail((52, 66), Image.Resampling.LANCZOS)
                    canvas.alpha_composite(icon, (58, 52 + (70 - icon.height) // 2))
            draw.text((124, 67), "", font=_brand_font(24, True), fill=(246, 241, 229, 245),
                      stroke_width=1, stroke_fill=(0, 0, 0, 105))
            canvas.save(brand_path, optimize=True)

    hook_path = None
    hook = str(candidate.get("hook") or "").strip()
    if project.get("opening_hook_enabled", True) and hook:
        hook_path = outdir / "opening-hook-overlay.png"
        canvas = Image.new("RGBA", (1080, 1920), (0, 0, 0, 0))
        draw = ImageDraw.Draw(canvas)
        font_size = 58
        font = _brand_font(font_size, True)
        lines = _wrap_brand_title(hook, draw, font, 900)
        while len(lines) > 3 and font_size > 42:
            font_size -= 4
            font = _brand_font(font_size, True)
            lines = _wrap_brand_title(hook, draw, font, 900)
        line_height = font_size + 11
        try:
            top = max(150, min(1000, int(candidate.get("hook_top_px", 210))))
        except (TypeError, ValueError, OverflowError):
            top = 210
        bottom = top + len(lines) * line_height - 6
        draw.rounded_rectangle((52, top - 12, 60, bottom + 8), radius=4, fill=(224, 163, 74, 255))
        for index, line in enumerate(lines):
            y = top + index * line_height
            draw.text((83, y + 3), line, font=font, fill=(0, 0, 0, 140), stroke_width=2,
                      stroke_fill=(0, 0, 0, 140))
            draw.text((80, y), line, font=font, fill=(248, 245, 237, 255), stroke_width=1,
                      stroke_fill=(20, 19, 16, 180))
        canvas.save(hook_path, optimize=True)
    return brand_path, hook_path


def _blur_fill_graph(background_src: str, foreground_src: str,
                     prefix: str = "wide", fg_h: int = 608) -> str:
    """Keep the source frame whole and soften its boundary into a blurred duplicate."""
    return (
        f"[{background_src}]scale=540:960:force_original_aspect_ratio=increase,crop=540:960,"
        f"boxblur=30:2,eq=brightness=-0.02:saturation=0.90,"
        f"scale=1080:1920:flags=lanczos[{prefix}_bg];"
        "nullsrc=size=270x152,format=gray,"
        "geq=lum='255*clip(min(Y/22,(H-1-Y)/22),0,1)',"
        f"scale=1080:{fg_h}:flags=bilinear[{prefix}_mask];"
        f"[{foreground_src}]scale=1080:{fg_h}:flags=lanczos,"
        f"format=rgb24[{prefix}_rgb];"
        f"[{prefix}_rgb][{prefix}_mask]alphamerge[{prefix}_fg];"
        f"[{prefix}_bg][{prefix}_fg]overlay=(W-w)/2:(H-h)/2:shortest=1,setsar=1[{prefix}]"
    )


def _blur_fill_layout_intervals(candidate: dict, duration: float) -> list[tuple[float, float]]:
    intervals = []
    for override in candidate.get("layout_overrides", []):
        if not isinstance(override, dict) or override.get("mode") != "blur_fill":
            continue
        try:
            start = max(0.0, min(duration, float(override["start"])))
            end = max(0.0, min(duration, float(override["end"])))
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if end - start >= 0.05:
            intervals.append((start, end))
    return sorted(intervals)


def _create_vertical_base(project: dict, candidate: dict, source: Path, dest: Path,
                          progress: Callable[[float, str], None] | None = None) -> None:
    info = _source_info(source)
    duration = float(candidate["source_end"]) - float(candidate["source_start"])
    fps = int(project.get("output_fps", FPS_DEFAULT))
    layout_mode = project.get("layout_mode", "blur_fill")
    if project.get("layout_mode", "blur_fill") == "blur_fill":
        filter_complex = f"[0:v]fps={fps},split=2[bgsrc][fgsrc];{_blur_fill_graph('bgsrc', 'fgsrc', 'v')}"
        args = ["ffmpeg", "-hide_banner", "-loglevel", "warning", "-y", "-ss", f"{float(candidate['source_start']):.3f}",
                "-t", f"{duration:.3f}", "-i", str(source), "-filter_complex", filter_complex,
                "-map", "[v]", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "19",
                "-movflags", "+faststart", "-t", f"{duration:.3f}", str(dest)]
        report = (lambda ms, _line: progress(5 + 45 * min(1.0, ms / max(1.0, duration * 1000)),
                                              f"Blur-fill 9:16 base {ms/1000:.0f}/{duration:.0f} sec")) if progress else None
        _run(args, cwd=dest.parent, progress=report)
        return

    if layout_mode == "panel_focus":
        panel = candidate.get("panel_crop") if isinstance(candidate.get("panel_crop"), dict) else {}
        panel_w = max(180, min(info["width"], int(panel.get("width", 420))))
        panel_x = max(0, min(info["width"] - panel_w, int(panel.get("x", 0))))
        panel_y = max(0, min(info["height"] - 2, int(panel.get("y", 0))))
        panel_h = max(180, min(info["height"] - panel_y,
                               int(panel.get("height", info["height"] - panel_y))))
        panel_w = min(panel_w, info["width"] - panel_x)
        foreground_w = max(2, int((panel_w * 1920 / panel_h) // 2) * 2)
        filter_complex = (
            f"[0:v]fps={fps},split=2[panel_bg_src][panel_fg_src];"
            f"[panel_bg_src]crop={panel_w}:{panel_h}:{panel_x}:{panel_y},"
            "scale=540:960:force_original_aspect_ratio=increase,crop=540:960,"
            "boxblur=30:2,eq=brightness=-0.12:saturation=0.82,"
            "scale=1080:1920:flags=lanczos[panel_bg];"
            f"[panel_fg_src]crop={panel_w}:{panel_h}:{panel_x}:{panel_y},"
            f"scale={foreground_w}:1920:flags=lanczos,setsar=1,format=rgb24[panel_rgb];"
            "nullsrc=size=270x960,format=gray,"
            "geq=lum='255*clip(min(X/12,(W-1-X)/12),0,1)',"
            f"scale={foreground_w}:1920:flags=bilinear[panel_mask];"
            "[panel_rgb][panel_mask]alphamerge[panel_fg];"
            "[panel_bg][panel_fg]overlay=(W-w)/2:0:shortest=1,setsar=1[v]"
        )
        args = ["ffmpeg", "-hide_banner", "-loglevel", "warning", "-y", "-ss",
                f"{float(candidate['source_start']):.3f}", "-t", f"{duration:.3f}", "-i", str(source),
                "-filter_complex", filter_complex, "-map", "[v]", "-an", "-c:v", "libx264",
                "-preset", "fast", "-crf", "19", "-movflags", "+faststart", "-t", f"{duration:.3f}", str(dest)]
        report = (lambda ms, _line: progress(5 + 45 * min(1.0, ms / max(1.0, duration * 1000)),
                                              f"Kobo panel focus 9:16 {ms/1000:.0f}/{duration:.0f} sec")) if progress else None
        _run(args, cwd=dest.parent, progress=report)
        return

    if layout_mode == "square_blur_fill_tracked":
        square_w, crop_x, zoom, has_zoom = _square_crop_plan(
            candidate, info, project.get("crop_mode", "auto"), int(project.get("crop_x", 438)), duration, fps)
        layout_overrides = _blur_fill_layout_intervals(candidate, duration)
        split_count = 4 if layout_overrides else 2
        split_labels = ("[bgsrc][square_src][wide_bg_src][wide_fg_src]" if layout_overrides
                        else "[bgsrc][square_src]")
        if has_zoom:
            square_fg = (f"crop={square_w}:{square_w}:x='{crop_x}':y=0,"
                         f"zoompan=z='{zoom}':x='(iw-iw/zoom)/2':y='(ih-ih/zoom)/2':"
                         f"d=1:s=1080x1080:fps={fps},setsar=1")
        else:
            square_fg = (f"crop={square_w}:{square_w}:x='{crop_x}':y=0,"
                         "scale=1080:1080:flags=lanczos,setsar=1")
        filter_complex = (
            f"[0:v]fps={fps},split={split_count}{split_labels};"
            "[bgsrc]scale=270:480:force_original_aspect_ratio=increase,crop=270:480,"
            "boxblur=18:4,eq=brightness=-0.24:saturation=0.78,"
            "scale=1080:1920:flags=bilinear[square_bg];"
            f"[square_src]{square_fg},format=rgb24[square_rgb];"
            "nullsrc=size=270x270,format=gray,"
            "geq=lum='255*clip(min(min(X/10,(W-1-X)/10),min(Y/10,(H-1-Y)/10)),0,1)',"
            "scale=1080:1080:flags=bilinear[square_mask];"
            "[square_rgb][square_mask]alphamerge[square_alpha];"
            "[square_bg][square_alpha]overlay=(W-w)/2:(H-h)/2:shortest=1,setsar=1[square_layout]"
        )
        if layout_overrides:
            wide_graph = _blur_fill_graph("wide_bg_src", "wide_fg_src", "wide")
            enabled = "+".join(f"between(t,{start:.3f},{end:.3f})" for start, end in layout_overrides)
            filter_complex += (";" + wide_graph + ";"
                               f"[square_layout][wide]overlay=0:0:shortest=1:enable='{enabled}',setsar=1[v]")
        else:
            filter_complex += ";[square_layout]null[v]"
        args = ["ffmpeg", "-hide_banner", "-loglevel", "warning", "-y", "-ss",
                f"{float(candidate['source_start']):.3f}", "-t", f"{duration:.3f}", "-i", str(source),
                "-filter_complex", filter_complex, "-map", "[v]", "-an", "-c:v", "libx264",
                "-preset", "fast", "-crf", "19", "-movflags", "+faststart", "-t", f"{duration:.3f}", str(dest)]
        report = (lambda ms, _line: progress(5 + 45 * min(1.0, ms / max(1.0, duration * 1000)),
                                              f"Square 1:1 · vertical 9:16 {ms/1000:.0f}/{duration:.0f} sec")) if progress else None
        _run(args, cwd=dest.parent, progress=report)
        return

    crop_w, crop_h, crop_x, zoom, has_zoom = _crop_plan(
        candidate, info, project.get("crop_mode", "auto"), int(project.get("crop_x", 438)), duration, fps)
    if crop_w > info["width"] or crop_h > info["height"]:
        crop_w, crop_h, crop_x = info["width"], info["height"], "0"
    crop_filter = f"fps={fps},crop={crop_w}:{crop_h}:x='{crop_x}':y=0"
    if has_zoom:
        vf = (f"{crop_filter},zoompan=z='{zoom}':x='(iw-iw/zoom)/2':y='(ih-ih/zoom)/2':"
              f"d=1:s=1080x1920:fps={fps},setsar=1")
    else:
        vf = f"{crop_filter},scale=1080:1920:flags=lanczos,setsar=1"
    if layout_mode == "blur_fill_tracked":
        foreground_filter = (f"{crop_filter},zoompan=z='{zoom}':x='(iw-iw/zoom)/2':y='(ih-ih/zoom)/2':"
                             f"d=1:s=1080x1920:fps={fps},setsar=1" if has_zoom
                             else f"{crop_filter},scale=1080:1920:flags=lanczos,setsar=1")
        layout_overrides = _blur_fill_layout_intervals(candidate, duration)
        split_count = 4 if layout_overrides else 2
        output_labels = "[bgsrc][fgsrc][wide_bg_src][wide_fg_src]" if layout_overrides else "[bgsrc][fgsrc]"
        filter_complex = (
            f"[0:v]fps={fps},split={split_count}{output_labels};"
            "[bgsrc]scale=270:480:force_original_aspect_ratio=increase,crop=270:480,"
            "boxblur=18:4,eq=brightness=-0.24:saturation=0.78,"
            "scale=1080:1920:flags=bilinear[bg];"
            f"[fgsrc]{foreground_filter}[fg];"
            "[bg][fg]overlay=0:0:shortest=1,setsar=1[tracked];"
        )
        if layout_overrides:
            wide_graph = _blur_fill_graph("wide_bg_src", "wide_fg_src", "wide")
            enabled = "+".join(f"between(t,{start:.3f},{end:.3f})" for start, end in layout_overrides)
            filter_complex += (wide_graph + ";"
                               f"[tracked][wide]overlay=0:0:shortest=1:enable='{enabled}',setsar=1[v]")
        else:
            filter_complex += "[tracked]null[v]"
        args = ["ffmpeg", "-hide_banner", "-loglevel", "warning", "-y", "-ss", f"{float(candidate['source_start']):.3f}",
                "-t", f"{duration:.3f}", "-i", str(source), "-filter_complex", filter_complex,
                "-map", "[v]", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "19",
                "-movflags", "+faststart", "-t", f"{duration:.3f}", str(dest)]
        label = "Tracked with full-scene blur-fill shots" if layout_overrides else "Tracked blur-fill"
    else:
        args = ["ffmpeg", "-hide_banner", "-loglevel", "warning", "-y", "-ss", f"{float(candidate['source_start']):.3f}",
                "-t", f"{duration:.3f}", "-i", str(source), "-vf", vf, "-an", "-c:v", "libx264", "-preset", "fast",
                "-crf", "19", "-movflags", "+faststart", "-t", f"{duration:.3f}", str(dest)]
        label = "Crop 9:16"
    report = (lambda ms, _line: progress(5 + 45 * min(1.0, ms / max(1.0, duration * 1000)), f"{label} clean base {ms/1000:.0f}/{duration:.0f} sec")) if progress else None
    _run(args, cwd=dest.parent, progress=report)


def _vertical_base_signature(project: dict, candidate: dict, source: Path) -> str:
    stat = source.stat()
    inputs = {"source": str(source.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
              "start": float(candidate["source_start"]), "end": float(candidate["source_end"]),
              "layout_mode": project.get("layout_mode", "blur_fill"),
              "layout_overrides": candidate.get("layout_overrides", []),
              "vertical_base_filter_revision": 7,
              "panel_crop": candidate.get("panel_crop", {}),
              "crop_mode": project.get("crop_mode", "auto"), "crop_x": int(project.get("crop_x", 438)),
              "crop_motion_stabilizer": 2,
              "fps": int(project.get("output_fps", FPS_DEFAULT)),
              "speaker_track": candidate.get("speaker_track", {}).get("keyframes", []),
              "crop_keyframes": candidate.get("crop_keyframes", [])}
    if project.get("crop_mode", "auto") == "auto" and candidate.get("id") == "anniversary":
        reframes = PILOT_DIR / "reframe-map.json"
        if reframes.exists():
            inputs["reframe_map_mtime"] = reframes.stat().st_mtime_ns
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode("utf-8")).hexdigest()


def track_active_speaker(source: Path, candidate: dict,
                         progress: Callable[[float, str], None] | None = None,
                         speech_spans: list[tuple[float, float]] | None = None) -> dict:
    """Estimate the active talker's face from local mouth motion, then make smooth crop keyframes."""
    try:
        import cv2
    except Exception as exc:
        raise RuntimeError(f"OpenCV untuk face tracking tidak tersedia: {exc}") from exc
    info = _source_info(source)
    source_w, source_h = info["width"], info["height"]
    crop_w = int(round(source_h * 9 / 16)) if source_w / source_h > 9 / 16 else source_w
    max_x = max(0, source_w - crop_w)
    start, end = float(candidate["source_start"]), float(candidate["source_end"])
    sample_step = 0.25
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError("Video sumber tidak bisa dibuka untuk face tracking.")
    capture.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    cascades = Path(cv2.data.haarcascades)
    frontal = cv2.CascadeClassifier(str(cascades / "haarcascade_frontalface_default.xml"))
    frontal_alt = cv2.CascadeClassifier(str(cascades / "haarcascade_frontalface_alt.xml"))
    frontal_alt2 = cv2.CascadeClassifier(str(cascades / "haarcascade_frontalface_alt2.xml"))
    profile = cv2.CascadeClassifier(str(cascades / "haarcascade_profileface.xml"))
    scale = min(1.0, 900 / source_w)
    previous = []
    next_track_id = 0
    score_history: dict[int, list[float]] = {}
    active_track_id = None
    previous_hist = None
    active_tracker = None
    samples = []
    last_crop_x = max_x // 2
    next_sample_time = start
    frames_seen = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            source_time = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if source_time < start - 0.04:
                continue
            if source_time > end + 0.04:
                break
            if source_time + 0.01 < next_sample_time:
                continue
            next_sample_time = source_time + sample_step
            frames_seen += 1
            transcript_speech = (not speech_spans or any(a - 0.15 <= source_time <= b + 0.15 for a, b in speech_spans))
            small = cv2.resize(frame, (max(2, round(source_w * scale)), max(2, round(source_h * scale))))
            gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
            hist = cv2.calcHist([gray], [0], None, [32], [0, 256])
            cv2.normalize(hist, hist)
            scene_cut = previous_hist is not None and cv2.compareHist(previous_hist, hist, cv2.HISTCMP_BHATTACHARYYA) > 0.36
            previous_hist = hist
            tracked_box = None
            if scene_cut:
                active_tracker = None
            elif active_tracker is not None:
                ok_track, box = active_tracker.update(small)
                if ok_track:
                    tracked_box = tuple(round(value) for value in box)
                else:
                    active_tracker = None
            detections = []
            min_face = max(36, round(64 * scale))
            for detector in (frontal, frontal_alt, frontal_alt2, profile):
                found = detector.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=4,
                                                  minSize=(min_face, min_face))
                detections.extend(tuple(int(v) for v in box) for box in found)
            flipped = cv2.flip(gray, 1)
            found = profile.detectMultiScale(flipped, scaleFactor=1.08, minNeighbors=4, minSize=(min_face, min_face))
            detections.extend((gray.shape[1] - int(x) - int(w), int(y), int(w), int(h)) for x, y, w, h in found)
            # Keep one detection for overlapping frontal/profile matches.
            faces = []
            for box in sorted(detections, key=lambda b: b[2] * b[3], reverse=True):
                x, y, w, h = box
                if any(max(0, min(x + w, fx + fw) - max(x, fx)) * max(0, min(y + h, fy + fh) - max(y, fy))
                       / max(1, min(w * h, fw * fh)) > 0.55 for fx, fy, fw, fh, *_ in faces):
                    continue
                faces.append([x, y, w, h, -1, 0.0, None, None])
            used = set()
            for face in faces:
                x, y, w, h = face[:4]
                best = None
                for old_i, old in enumerate(previous):
                    if old_i in used:
                        continue
                    ox, oy, ow, oh = old["box"]
                    distance = math.hypot((x + w / 2) - (ox + ow / 2), (y + h / 2) - (oy + oh / 2))
                    size_ratio = min(w * h, ow * oh) / max(1, w * h, ow * oh)
                    if distance < max(28, 0.18 * math.hypot(w, h)) and size_ratio > 0.48:
                        candidate_match = (distance / max(1, math.hypot(w, h)), old_i, old)
                        if best is None or candidate_match[0] < best[0]:
                            best = candidate_match
                if best:
                    _, old_i, old = best
                    used.add(old_i)
                    track_id = old["id"]
                    mouth = gray[y + round(h * 0.56):y + round(h * 0.91), x + round(w * 0.23):x + round(w * 0.77)]
                    cheek_parts = [gray[y + round(h * 0.60):y + round(h * 0.90), x + round(w * 0.05):x + round(w * 0.22)],
                                   gray[y + round(h * 0.60):y + round(h * 0.90), x + round(w * 0.78):x + round(w * 0.95)]]
                    score = 0.0
                    if old.get("mouth") is not None and mouth.size:
                        norm_mouth = cv2.resize(mouth, (48, 28))
                        movement = float(cv2.absdiff(norm_mouth, old["mouth"]).mean()) / 255.0
                        norm_cheeks = [cv2.resize(part, (16, 24)) for part in cheek_parts if part.size]
                        cheek_motion = float(cv2.absdiff(cv2.hconcat(norm_cheeks), old["cheeks"]).mean()) / 255.0 if len(norm_cheeks) == 2 and old.get("cheeks") is not None else 0.0
                        score = max(0.0, movement - cheek_motion * 0.40)
                    face[4] = track_id
                    face[5] = score
                    face[6] = cv2.resize(mouth, (48, 28)) if mouth.size else None
                    face[7] = cv2.hconcat([cv2.resize(part, (16, 24)) for part in cheek_parts]) if all(part.size for part in cheek_parts) else None
                else:
                    face[4] = next_track_id
                    next_track_id += 1
                    face[5] = 0.0
                    face[6] = None
                    face[7] = None
            # Smooth the motion score over recent samples so a single blink or cut cannot take over.
            scores = {}
            for face in faces:
                history = score_history.setdefault(face[4], [])
                history.append(float(face[5]))
                del history[:-4]
                scores.setdefault(face[4], []).append(sum(history) / len(history))
            largest = max((face[2] * face[3] for face in faces), default=1)
            rank_score = lambda face: max(scores[face[4]]) + 0.035 * math.sqrt((face[2] * face[3]) / largest)
            scored = sorted(faces, key=lambda f: (rank_score(f), f[2] * f[3]), reverse=True)
            active = scored[0] if scored else None
            if active and active_track_id is not None and active[4] != active_track_id and not scene_cut:
                previous_active = next((face for face in scored if face[4] == active_track_id), None)
                if previous_active and rank_score(active) - rank_score(previous_active) < 0.035:
                    active = previous_active
            if active:
                x, y, w, h = active[:4]
                face_center_x = (x + w / 2) / scale
                target_x = int(max(0, min(max_x, round(face_center_x - crop_w / 2))))
                if len(scored) == 1 and w / scale >= 85:
                    confidence = min(0.82, 0.55 + active[5] * 10)
                else:
                    confidence = min(0.90, max(0.12, active[5] * 14))
                if len(scored) > 1:
                    gap = rank_score(active) - rank_score(scored[1])
                    confidence = min(1.0, max(0.1, 0.20 + gap * 10 + max(scores[active[4]]) * 3))
                    if (w * h > scored[1][2] * scored[1][3] * 1.65 and active[5] > 0.01):
                        confidence = max(confidence, 0.42)
                if not transcript_speech:
                    confidence = min(confidence, 0.25)
                # Hold the previous crop when several faces are present but mouth motion
                # cannot distinguish a speaker; this avoids jumping to a poster or listener.
                if confidence >= 0.35 and w / scale >= 48:
                    if scene_cut:
                        smoothed = target_x
                    else:
                        max_step = max(1, round(crop_w * 0.20))
                        delta = max(-max_step, min(max_step, target_x - last_crop_x))
                        smoothed = last_crop_x + delta
                    last_crop_x = max(0, min(max_x, smoothed))
                    active_track_id = active[4]
                    tracker_factory = getattr(cv2, "TrackerCSRT_create", None) or getattr(getattr(cv2, "legacy", None), "TrackerCSRT_create", None)
                    if tracker_factory:
                        active_tracker = tracker_factory()
                        active_tracker.init(small, tuple(int(v) for v in active[:4]))
                    tracked_box = tuple(int(v) for v in active[:4])
                keyframe = {"time": round(source_time - start, 3), "source_seconds": round(source_time, 3),
                            "crop_x": int(last_crop_x), "confidence": round(confidence, 2)}
            else:
                if tracked_box and transcript_speech:
                    tx, ty, tw, th = tracked_box
                    face_center_x = (tx + tw / 2) / scale
                    target_x = int(max(0, min(max_x, round(face_center_x - crop_w / 2))))
                    delta = max(-max(1, round(crop_w * 0.20)), min(max(1, round(crop_w * 0.20)), target_x - last_crop_x))
                    last_crop_x = max(0, min(max_x, last_crop_x + delta))
                    confidence = 0.32
                else:
                    confidence = 0.0
                keyframe = {"time": round(source_time - start, 3), "source_seconds": round(source_time, 3),
                            "crop_x": int(last_crop_x), "confidence": confidence}
            samples.append(keyframe)
            previous = [{"id": f[4], "box": tuple(f[:4]), "mouth": f[6], "cheeks": f[7]} for f in faces]
            if progress and frames_seen % 12 == 0:
                progress(min(92, 5 + (source_time - start) / max(0.1, end - start) * 85),
                         f"Mengecek wajah dan gerak bibir {source_time-start:.0f}/{end-start:.0f} detik…")
    finally:
        capture.release()
    if not samples:
        raise RuntimeError("Tidak ada frame yang bisa dianalisis pada rentang ini.")
    # Deliver at two keyframes per second for a manageable Resolve crop curve.
    reduced = []
    step = max(1, round(0.5 / sample_step))
    for index in range(0, len(samples), step):
        window = samples[max(0, index - 1):min(len(samples), index + 2)]
        chosen = sorted(window, key=lambda item: item["confidence"])[len(window) // 2]
        item = dict(chosen)
        item["time"] = round(min(end - start, index * sample_step), 3)
        reduced.append(item)
    if reduced[-1]["time"] < end - start:
        reduced.append({**reduced[-1], "time": round(end - start, 3), "source_seconds": round(end, 3)})
    return {"method": "opencv-haar-multicascade-mouth-motion-v2", "source_start": start, "source_end": end,
            "keyframes": reduced, "sample_count": len(samples), "detected_faces": sum(1 for item in samples if item["confidence"] >= 0.3),
            "generated_at": __import__("time").time()}


def export_xml(candidate: dict, project: dict, source: Path, dest: Path, music: Path | None, sfx: Path | None,
               visual_source: Path | None = None, dialogue_source: Path | None = None,
               sfx_cues: list[dict] | None = None, sfx_assets: dict[str, Path] | None = None,
               asset_cues: list[dict] | None = None, overlay_assets: dict[str, Path] | None = None,
               brand_overlay: Path | None = None, hook_overlay: Path | None = None) -> None:
    info = _source_info(source)
    source_rate = max(1, round(info["fps"]))
    visual = visual_source or source
    visual_info = _source_info(visual) if visual_source else info
    visual_rate = max(1, round(visual_info["fps"]))
    frames = max(1, round((float(candidate["source_end"]) - float(candidate["source_start"])) * FPS_DEFAULT))
    src_in, src_out = round(float(candidate["source_start"]) * source_rate), round(float(candidate["source_end"]) * source_rate)
    video_in, video_out = (0, round(visual_info["duration"] * visual_rate)) if visual_source else (src_in, src_out)
    root = ET.Element("xmeml", {"version": "5"})
    sequence = ET.SubElement(root, "sequence", {"id": "clip-lab-sequence"})
    ET.SubElement(sequence, "name").text = f"Clipping Tools - {candidate['title']} - 9x16"
    ET.SubElement(sequence, "duration").text = str(frames)
    rate = ET.SubElement(sequence, "rate")
    ET.SubElement(rate, "timebase").text = str(FPS_DEFAULT)
    ET.SubElement(rate, "ntsc").text = "FALSE"
    tc = ET.SubElement(sequence, "timecode")
    tc_rate = ET.SubElement(tc, "rate")
    ET.SubElement(tc_rate, "timebase").text = str(FPS_DEFAULT)
    ET.SubElement(tc_rate, "ntsc").text = "FALSE"
    ET.SubElement(tc, "string").text = "00:00:00:00"
    ET.SubElement(tc, "frame").text = "0"
    ET.SubElement(tc, "displayformat").text = "NDF"
    media = ET.SubElement(sequence, "media")
    video = ET.SubElement(media, "video")
    fmt = ET.SubElement(video, "format")
    sample = ET.SubElement(fmt, "samplecharacteristics")
    sr = ET.SubElement(sample, "rate")
    ET.SubElement(sr, "timebase").text = str(FPS_DEFAULT)
    ET.SubElement(sr, "ntsc").text = "FALSE"
    ET.SubElement(sample, "width").text = "1080"
    ET.SubElement(sample, "height").text = "1920"
    ET.SubElement(sample, "anamorphic").text = "FALSE"
    ET.SubElement(sample, "pixelaspectratio").text = "square"
    ET.SubElement(sample, "fielddominance").text = "none"
    video_track = ET.SubElement(video, "track")
    vclip = ET.SubElement(video_track, "clipitem", {"id": "clip-video"})
    ET.SubElement(vclip, "name").text = candidate["title"]
    ET.SubElement(vclip, "duration").text = str(round(visual_info["duration"] * visual_rate))
    v_rate = ET.SubElement(vclip, "rate")
    ET.SubElement(v_rate, "timebase").text = str(visual_rate)
    ET.SubElement(v_rate, "ntsc").text = "FALSE"
    for tag, value in (("start", 0), ("end", frames), ("in", video_in), ("out", video_out), ("enabled", "TRUE")):
        ET.SubElement(vclip, tag).text = str(value)
    file_node = ET.SubElement(vclip, "file", {"id": "source-video"})
    ET.SubElement(file_node, "name").text = visual.name
    ET.SubElement(file_node, "pathurl").text = visual.resolve().as_uri()
    file_rate = ET.SubElement(file_node, "rate")
    ET.SubElement(file_rate, "timebase").text = str(visual_rate)
    ET.SubElement(file_rate, "ntsc").text = "FALSE"
    ET.SubElement(file_node, "duration").text = str(round(visual_info["duration"] * visual_rate))
    file_media = ET.SubElement(file_node, "media")
    file_video = ET.SubElement(file_media, "video")
    file_sample = ET.SubElement(file_video, "samplecharacteristics")
    file_sample_rate = ET.SubElement(file_sample, "rate")
    ET.SubElement(file_sample_rate, "timebase").text = str(visual_rate)
    ET.SubElement(file_sample_rate, "ntsc").text = "FALSE"
    ET.SubElement(file_sample, "width").text = str(visual_info["width"])
    ET.SubElement(file_sample, "height").text = str(visual_info["height"])
    ET.SubElement(file_sample, "anamorphic").text = "FALSE"
    ET.SubElement(file_sample, "pixelaspectratio").text = "square"
    ET.SubElement(file_sample, "fielddominance").text = "none"
    source_track = ET.SubElement(vclip, "sourcetrack")
    ET.SubElement(source_track, "mediatype").text = "video"
    ET.SubElement(source_track, "trackindex").text = "1"
    dialogue_refs = (("clip-dialogue", "audio", 1),) if dialogue_source else (
        ("clip-dialogue-l", "audio", 1), ("clip-dialogue-r", "audio", 2))
    for clip_ref, media_type, track_index in (("clip-video", "video", 1), *dialogue_refs):
        link = ET.SubElement(vclip, "link")
        ET.SubElement(link, "linkclipref").text = clip_ref
        ET.SubElement(link, "mediatype").text = media_type
        ET.SubElement(link, "trackindex").text = str(track_index)
        ET.SubElement(link, "clipindex").text = "1"

    def add_still_lane(name: str, asset_path: Path | None, start_frame: int, end_frame: int, clip_id: str) -> None:
        if not asset_path or not asset_path.is_file() or end_frame <= start_frame:
            return
        lane = ET.SubElement(video, "track")
        ET.SubElement(lane, "name").text = name
        clip_length = end_frame - start_frame
        clip = ET.SubElement(lane, "clipitem", {"id": clip_id})
        ET.SubElement(clip, "name").text = name
        ET.SubElement(clip, "duration").text = str(clip_length)
        clip_rate = ET.SubElement(clip, "rate")
        ET.SubElement(clip_rate, "timebase").text = str(FPS_DEFAULT)
        ET.SubElement(clip_rate, "ntsc").text = "FALSE"
        for tag, value in (("start", start_frame), ("end", end_frame), ("in", 0), ("out", clip_length), ("enabled", "TRUE")):
            ET.SubElement(clip, tag).text = str(value)
        file_el = ET.SubElement(clip, "file", {"id": clip_id + "-file"})
        ET.SubElement(file_el, "name").text = asset_path.name
        ET.SubElement(file_el, "pathurl").text = asset_path.resolve().as_uri()
        file_rate = ET.SubElement(file_el, "rate")
        ET.SubElement(file_rate, "timebase").text = str(FPS_DEFAULT)
        ET.SubElement(file_rate, "ntsc").text = "FALSE"
        ET.SubElement(file_el, "duration").text = str(clip_length)
        file_media = ET.SubElement(file_el, "media")
        file_video = ET.SubElement(file_media, "video")
        sample = ET.SubElement(file_video, "samplecharacteristics")
        sample_rate = ET.SubElement(sample, "rate")
        ET.SubElement(sample_rate, "timebase").text = str(FPS_DEFAULT)
        ET.SubElement(sample_rate, "ntsc").text = "FALSE"
        try:
            from PIL import Image
            with Image.open(asset_path) as still:
                image_width, image_height = still.size
        except Exception:
            image_width, image_height = 1080, 1920
        ET.SubElement(sample, "width").text = str(image_width)
        ET.SubElement(sample, "height").text = str(image_height)
        ET.SubElement(sample, "anamorphic").text = "FALSE"
        ET.SubElement(sample, "pixelaspectratio").text = "square"
        ET.SubElement(sample, "fielddominance").text = "none"

    add_still_lane("Channel logo", brand_overlay, 0, frames, "clip-channel-logo")
    hook_frames = min(frames, round(OPENING_HOOK_SECONDS * FPS_DEFAULT))
    add_still_lane("Opening hook · editable in Clipping Tools", hook_overlay, 0, hook_frames, "clip-opening-hook")

    for index, cue in enumerate(asset_cues or [], 1):
        asset_path = (overlay_assets or {}).get(str(cue.get("asset_id", "")))
        if not asset_path or not asset_path.is_file():
            continue
        start_frame = max(0, min(frames - 1, round(float(cue.get("start", 0)) * FPS_DEFAULT)))
        end_frame = max(start_frame + 1, min(frames, round(float(cue.get("end", 0)) * FPS_DEFAULT)))
        clip_length = end_frame - start_frame
        lane = ET.SubElement(video, "track")
        track_name = f"Visual insert {index:02d} - {str(cue.get('name') or asset_path.stem)[:64]}"
        ET.SubElement(lane, "name").text = track_name
        clip_id = f"clip-asset-{index}"
        clip = ET.SubElement(lane, "clipitem", {"id": clip_id})
        ET.SubElement(clip, "name").text = track_name
        ET.SubElement(clip, "duration").text = str(clip_length)
        cr = ET.SubElement(clip, "rate")
        ET.SubElement(cr, "timebase").text = str(FPS_DEFAULT)
        ET.SubElement(cr, "ntsc").text = "FALSE"
        for tag, value in (("start", start_frame), ("end", end_frame), ("in", 0), ("out", clip_length), ("enabled", "TRUE")):
            ET.SubElement(clip, tag).text = str(value)
        file_id = f"{clip_id}-file"
        file_el = ET.SubElement(clip, "file", {"id": file_id})
        ET.SubElement(file_el, "name").text = asset_path.name
        ET.SubElement(file_el, "pathurl").text = asset_path.resolve().as_uri()
        fr = ET.SubElement(file_el, "rate")
        ET.SubElement(fr, "timebase").text = str(FPS_DEFAULT)
        ET.SubElement(fr, "ntsc").text = "FALSE"
        ET.SubElement(file_el, "duration").text = str(clip_length)
        file_media = ET.SubElement(file_el, "media")
        file_video = ET.SubElement(file_media, "video")
        file_sample = ET.SubElement(file_video, "samplecharacteristics")
        file_sample_rate = ET.SubElement(file_sample, "rate")
        ET.SubElement(file_sample_rate, "timebase").text = str(FPS_DEFAULT)
        ET.SubElement(file_sample_rate, "ntsc").text = "FALSE"
        try:
            from PIL import Image
            with Image.open(asset_path) as still:
                asset_width, asset_height = still.size
        except Exception:
            asset_width, asset_height = 1080, 1080
        ET.SubElement(file_sample, "width").text = str(asset_width)
        ET.SubElement(file_sample, "height").text = str(asset_height)
        ET.SubElement(file_sample, "anamorphic").text = "FALSE"
        ET.SubElement(file_sample, "pixelaspectratio").text = "square"
        ET.SubElement(file_sample, "fielddominance").text = "none"

    audio = ET.SubElement(media, "audio")
    ET.SubElement(audio, "numOutputChannels").text = "2"

    def add_audio_track(name: str, asset: Path, clip_id: str, track_index: int = 1,
                        media_in: int = 0, media_out: int | None = None,
                        media_rate: int = FPS_DEFAULT, source_duration: int | None = None,
                        link_dialogue: bool = False, enabled: bool = True) -> None:
        if media_out is None:
            media_out = frames
        if source_duration is None:
            source_duration = frames
        track = ET.SubElement(audio, "track")
        ET.SubElement(track, "name").text = name
        clip = ET.SubElement(track, "clipitem", {"id": clip_id})
        ET.SubElement(clip, "name").text = name
        ET.SubElement(clip, "duration").text = str(source_duration)
        cr = ET.SubElement(clip, "rate")
        ET.SubElement(cr, "timebase").text = str(FPS_DEFAULT)
        ET.SubElement(cr, "ntsc").text = "FALSE"
        for tag, value in (("start", 0), ("end", frames), ("in", media_in), ("out", media_out), ("enabled", "TRUE" if enabled else "FALSE")):
            ET.SubElement(clip, tag).text = str(value)
        file_el = ET.SubElement(clip, "file", {"id": clip_id + "-file"})
        ET.SubElement(file_el, "name").text = asset.name
        ET.SubElement(file_el, "pathurl").text = asset.resolve().as_uri()
        fr = ET.SubElement(file_el, "rate")
        ET.SubElement(fr, "timebase").text = str(media_rate)
        ET.SubElement(fr, "ntsc").text = "FALSE"
        ET.SubElement(file_el, "duration").text = str(source_duration)
        fm = ET.SubElement(file_el, "media")
        fa = ET.SubElement(fm, "audio")
        fs = ET.SubElement(fa, "samplecharacteristics")
        ET.SubElement(fs, "depth").text = "24"
        ET.SubElement(fs, "samplerate").text = str(SAMPLE_RATE)
        ET.SubElement(fa, "channelcount").text = "2"
        st = ET.SubElement(clip, "sourcetrack")
        ET.SubElement(st, "mediatype").text = "audio"
        ET.SubElement(st, "trackindex").text = str(track_index)
        if link_dialogue:
            linked_audio = (("clip-dialogue", "audio", 1),) if clip_id == "clip-dialogue" else (
                ("clip-dialogue-l", "audio", 1), ("clip-dialogue-r", "audio", 2))
            for ref, media_type, track in (("clip-video", "video", 1), *linked_audio):
                link = ET.SubElement(clip, "link")
                ET.SubElement(link, "linkclipref").text = ref
                ET.SubElement(link, "mediatype").text = media_type
                ET.SubElement(link, "trackindex").text = str(track)
                ET.SubElement(link, "clipindex").text = "1"

    # Use treated dialogue as the audible lane and retain muted source channels for A/B and re-editing.
    source_frames = round(info["duration"] * source_rate)
    if dialogue_source:
        add_audio_track("Dialogue - EQ + compressor", dialogue_source, "clip-dialogue", 1, 0, frames, FPS_DEFAULT, frames, True)
        add_audio_track("Original dialogue L - muted reference", source, "clip-dialogue-l", 1, src_in, src_out, source_rate, source_frames, False, False)
        add_audio_track("Original dialogue R - muted reference", source, "clip-dialogue-r", 2, src_in, src_out, source_rate, source_frames, False, False)
    else:
        add_audio_track("Dialogue L - source", source, "clip-dialogue-l", 1, src_in, src_out, source_rate, source_frames, True)
        add_audio_track("Dialogue R - source", source, "clip-dialogue-r", 2, src_in, src_out, source_rate, source_frames, True)
    if music and project.get("music_enabled"):
        add_audio_track("Music - licensed bed", music, "clip-music")
    if project.get("sfx_enabled") and sfx_cues and sfx_assets:
        library = {item["id"]: item for item in LIBRARY}
        clip_duration = float(candidate["source_end"]) - float(candidate["source_start"])
        for index, cue in enumerate(sfx_cues, 1):
            effect = library.get(str(cue.get("effect", "")))
            asset = sfx_assets.get(str(cue.get("effect", "")))
            if not effect or not asset or not asset.exists():
                continue
            length = min(float(effect["duration"]), max(0.04, float(cue.get("duration", effect["duration"]))))
            at = max(0.0, min(clip_duration, float(cue.get("start", 0))))
            clip_start = round(at * FPS_DEFAULT)
            clip_end = min(frames, clip_start + max(1, round(length * FPS_DEFAULT)))
            if clip_end <= clip_start:
                continue
            media_frames = max(1, round(float(effect["duration"]) * FPS_DEFAULT))
            lane = ET.SubElement(audio, "track")
            track_name = f"SFX {index:02d} - {effect['name']}"
            ET.SubElement(lane, "name").text = track_name
            clip_id = f"clip-sfx-{index}"
            clip = ET.SubElement(lane, "clipitem", {"id": clip_id})
            ET.SubElement(clip, "name").text = str(cue.get("label") or effect["name"])
            ET.SubElement(clip, "duration").text = str(media_frames)
            cr = ET.SubElement(clip, "rate")
            ET.SubElement(cr, "timebase").text = str(FPS_DEFAULT)
            ET.SubElement(cr, "ntsc").text = "FALSE"
            for tag, value in (("start", clip_start), ("end", clip_end), ("in", 0), ("out", clip_end - clip_start), ("enabled", "TRUE")):
                ET.SubElement(clip, tag).text = str(value)
            file_el = ET.SubElement(clip, "file", {"id": clip_id + "-file"})
            ET.SubElement(file_el, "name").text = asset.name
            ET.SubElement(file_el, "pathurl").text = asset.resolve().as_uri()
            fr = ET.SubElement(file_el, "rate")
            ET.SubElement(fr, "timebase").text = str(FPS_DEFAULT)
            ET.SubElement(fr, "ntsc").text = "FALSE"
            ET.SubElement(file_el, "duration").text = str(media_frames)
            fm = ET.SubElement(file_el, "media")
            fa = ET.SubElement(fm, "audio")
            fs = ET.SubElement(fa, "samplecharacteristics")
            ET.SubElement(fs, "depth").text = "16"
            ET.SubElement(fs, "samplerate").text = str(SAMPLE_RATE)
            ET.SubElement(fa, "channelcount").text = "2"
            st = ET.SubElement(clip, "sourcetrack")
            ET.SubElement(st, "mediatype").text = "audio"
            ET.SubElement(st, "trackindex").text = "1"
            volume = ET.SubElement(clip, "filter")
            effect_el = ET.SubElement(volume, "effect")
            ET.SubElement(effect_el, "name").text = "Volume"
            ET.SubElement(effect_el, "effectid").text = "audiolevels"
            params = ET.SubElement(effect_el, "parameter")
            ET.SubElement(params, "parameterid").text = "level"
            gain = max(-36.0, min(3.0, float(cue.get("gain_db", -18.0))))
            ET.SubElement(params, "value").text = str(round(10 ** (gain / 20), 5))
    elif sfx and project.get("sfx_enabled"):
        add_audio_track("SFX - reference stem", sfx, "clip-sfx")
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(dest, encoding="utf-8", xml_declaration=True)


def _create_bed(music_source: Path, dest: Path, duration: float, gain_db: float) -> None:
    if not music_source.exists():
        raise FileNotFoundError("Music source is missing. Turn music off or download the licensed track first.")
    gain = 10 ** (gain_db / 20)
    out_fade = max(0.25, min(2.1, duration / 6))
    filter_arg = (
        f"atrim=start=0:duration={duration:.3f},asetpts=PTS-STARTPTS,"
        "highpass=f=105,lowpass=f=10000,equalizer=f=2800:t=q:w=1.2:g=-1.5,"
        f"volume={gain:.7f},afade=t=in:st=0:d=1.0,afade=t=out:st={max(0,duration-out_fade):.3f}:d={out_fade:.3f}"
    )
    _run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(music_source), "-vn", "-af", filter_arg,
          "-ar", str(SAMPLE_RATE), "-ac", "2", "-c:a", "pcm_s24le", "-t", f"{duration:.3f}", str(dest)])


def _create_dialogue_stem(source: Path, dest: Path, start: float, duration: float, settings: dict) -> None:
    audio = normalize_audio_settings(settings)
    threshold = 10 ** (audio["compressor_threshold_db"] / 20)
    filters = [
        "highpass=f=80:p=2",
        f"equalizer=f=150:t=q:w=0.8:g={audio['eq_low_db']:.1f}",
        f"equalizer=f=3200:t=q:w=1.0:g={audio['eq_presence_db']:.1f}",
        f"equalizer=f=8500:t=q:w=0.8:g={audio['eq_air_db']:.1f}",
    ]
    if audio["compressor_ratio"] > 1.0:
        filters.append(
            f"acompressor=threshold={threshold:.7f}:ratio={audio['compressor_ratio']:.1f}:"
            "attack=15:release=220:makeup=1.12:knee=2.5:link=average:detection=rms"
        )
    filters.append("alimiter=limit=0.891251:attack=5:release=80:level=0")
    _run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{start:.3f}", "-t", f"{duration:.3f}",
        "-i", str(source), "-vn", "-af", ",".join(filters), "-ar", str(SAMPLE_RATE), "-ac", "2",
        "-c:a", "pcm_s24le", "-t", f"{duration:.3f}", str(dest),
    ])


def _create_sfx_stem(cues: list[dict], assets: dict[str, Path], dest: Path, duration: float,
                     engine: str = "procedural", events: list[dict] | None = None, dialogue=None,
                     seed: int = 0, report: dict | None = None, policy: dict | None = None) -> Path | None:
    """engine="procedural": old fixed-gain template mix from `cues` (default, keeps callers such as export_bundle unchanged).
    engine="real": `events` ([{t, kind, side}] on the output timeline) are rendered by sfx_library.render_stem
    (random variants, humanisation, level policy vs `dialogue`, ducking, panning, room send, density cap).
    `report` (dict) receives the per-hit report."""
    if engine == "real" and events is not None:
        if _sfxlib.load_real_bank():
            pol = policy or {}
            stem, rep = _sfxlib.render_stem(events, duration, dialogue=dialogue, seed=seed, engine="real",
                                            allow_meme=bool(pol.get("allow_meme", False)), allow_attrib=bool(pol.get("allow_attrib", False)),
                                            serious=bool(pol.get("serious", False)), policy=pol.get("sfx_policy"))
            if report is not None:
                report.update(rep)
            if not rep["events"]:
                return None
            return _sfxlib.write_stem(dest, stem)
    library = {item["id"]: item for item in LIBRARY}
    selected = []
    for cue in cues:
        effect_id = str(cue.get("effect", ""))
        if effect_id not in library or effect_id not in assets:
            continue
        at = max(0.0, min(max(0.0, duration - 0.04), float(cue.get("start", 0))))
        length = min(float(library[effect_id]["duration"]), max(0.04, float(cue.get("duration", library[effect_id]["duration"]))))
        selected.append((cue, effect_id, at, length))
    if not selected:
        return None
    args = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    for _, effect_id, _, _ in selected:
        args += ["-i", str(assets[effect_id])]
    filters = []
    for index, (cue, _, at, length) in enumerate(selected):
        delay = max(0, round(at * 1000))
        gain = 10 ** (max(-36.0, min(3.0, float(cue.get("gain_db", -18.0)))) / 20)
        filters.append(f"[{index}:a]atrim=duration={length:.3f},asetpts=PTS-STARTPTS,volume={gain:.7f},adelay={delay}|{delay}[s{index}]")
    labels = "".join(f"[s{i}]" for i in range(len(selected)))
    filters.append(f"{labels}amix=inputs={len(selected)}:duration=longest:dropout_transition=0:normalize=0,apad,atrim=duration={duration:.3f},alimiter=limit=0.251189[aout]")
    args += ["-filter_complex", ";".join(filters), "-map", "[aout]", "-ar", str(SAMPLE_RATE), "-ac", "2",
             "-c:a", "pcm_s24le", "-t", f"{duration:.3f}", str(dest)]
    _run(args, cwd=dest.parent)
    return dest


def export_bundle(project: dict, candidate: dict, cues: list[dict], root: Path = ROOT,
                  progress: Callable[[float, str], None] | None = None,
                  asset_cues: list[dict] | None = None,
                  overlay_assets: dict[str, Path] | None = None) -> dict:
    duration = float(candidate["source_end"]) - float(candidate["source_start"])
    slug = re.sub(r"[^a-z0-9]+", "-", candidate["id"].lower()).strip("-")[:48] or "clip"
    outdir = Path(root).resolve() / "clipper" / "renders" / slug
    outdir.mkdir(parents=True, exist_ok=True)
    srt = outdir / f"{slug}.srt"
    ass = outdir / f"{slug}.ass"
    bed = outdir / f"{slug}-music-bed.wav"
    sfx = outdir / f"{slug}-sfx.wav"
    dialogue = outdir / f"{slug}-dialogue-processed.wav"
    xml = outdir / f"{slug}-resolve.xml"
    base = outdir / f"{slug}-vertical-clean.mp4"
    base_meta = outdir / f"{slug}-vertical-clean.meta.json"
    brand_overlay, hook_overlay = _make_brand_overlays(project, candidate, outdir)
    write_srt(cues, srt)
    write_ass(cues, ass, candidate.get("title", slug), project.get("subtitle_style"))
    source = (root / project["source_path"]).resolve()
    _create_dialogue_stem(source, dialogue, float(candidate["source_start"]), duration,
                          project.get("audio_processing", {}))
    signature = _vertical_base_signature(project, candidate, source)
    meta = json.loads(base_meta.read_text(encoding="utf-8")) if base_meta.exists() else {}
    if not base.exists() or meta.get("signature") != signature:
        _create_vertical_base(project, candidate, source, base, progress)
        base_meta.write_text(json.dumps({"signature": signature}, indent=2) + "\n", encoding="utf-8")
    elif progress:
        progress(50, "Clean 9:16 base unchanged; reusing the existing render.")
    music_source = (root / "test-output" / "UoxCRLAx_uQ" / "audio-assets" / "airport-lounge-source.webm").resolve()
    if project.get("music_enabled"):
        _create_bed(music_source, bed, duration, float(project.get("music_gain_db", -12.5)))
    else:
        bed = None
    sfx_assets = ensure_library(Path(root).resolve() / "clipper" / "assets" / "sfx")
    sfx_cues = candidate.get("sfx_cues", []) if project.get("sfx_enabled") else []
    sfx = _create_sfx_stem(sfx_cues, sfx_assets, sfx, duration) if sfx_cues else None
    export_xml(candidate, project, source, xml, bed, None, visual_source=base, dialogue_source=dialogue,
               sfx_cues=sfx_cues, sfx_assets=sfx_assets, asset_cues=asset_cues,
               overlay_assets=overlay_assets, brand_overlay=brand_overlay, hook_overlay=hook_overlay)
    credit = outdir / f"{slug}-music-attribution.txt"
    if project.get("music_enabled"):
        credit.write_text(MUSIC_CREDIT + "\n", encoding="utf-8")
    else:
        credit = None
    asset_outputs = {
        "asset_" + re.sub(r"[^a-z0-9_-]+", "-", str(asset_id).lower()).strip("-")[:40]: str(path)
        for asset_id, path in (overlay_assets or {}).items() if path and Path(path).is_file()
    }
    return {"directory": str(outdir), "srt": str(srt), "ass": str(ass), "xml": str(xml), "base": str(base),
            "brand_overlay": str(brand_overlay) if brand_overlay else None,
            "hook_overlay": str(hook_overlay) if hook_overlay else None,
            "dialogue": str(dialogue),
            "music": str(bed) if bed else None, "sfx": str(sfx) if sfx else None,
            "credit": str(credit) if credit else None, **asset_outputs}


def render_clip(project: dict, candidate: dict, cues: list[dict], root: Path = ROOT,
                progress: Callable[[float, str], None] | None = None,
                asset_cues: list[dict] | None = None,
                overlay_assets: dict[str, Path] | None = None) -> dict:
    source = (root / project["source_path"]).resolve()
    if not source.exists():
        raise FileNotFoundError(f"Source video not found: {source}")
    duration = float(candidate["source_end"]) - float(candidate["source_start"])
    if duration <= 0 or duration > 180:
        raise ValueError("Clip duration must be between 0 and 180 seconds.")
    slug = re.sub(r"[^a-z0-9]+", "-", candidate["id"].lower()).strip("-")[:48] or "clip"
    outdir = Path(root).resolve() / "clipper" / "renders" / slug
    outdir.mkdir(parents=True, exist_ok=True)
    ass = outdir / f"{slug}.ass"
    video = outdir / f"{slug}-vertical.mp4"
    output_fps = int(project.get("output_fps", FPS_DEFAULT))
    start = float(candidate["source_start"])
    write_ass(cues, ass, candidate.get("title", slug), project.get("subtitle_style"))
    bundle = export_bundle(project, candidate, cues, root, progress, asset_cues=asset_cues,
                           overlay_assets=overlay_assets)
    base = Path(bundle["base"])
    bed = Path(bundle["music"]) if bundle.get("music") else None
    sfx = Path(bundle["sfx"]) if bundle.get("sfx") else None
    dialogue = Path(bundle["dialogue"])
    brand_overlay = Path(bundle["brand_overlay"]) if bundle.get("brand_overlay") else None
    hook_overlay = Path(bundle["hook_overlay"]) if bundle.get("hook_overlay") else None
    args = ["ffmpeg", "-hide_banner", "-loglevel", "warning", "-y", "-i", str(base), "-i", str(dialogue)]
    if bed:
        args += ["-i", str(bed)]
    if sfx:
        args += ["-i", str(sfx)]
    filters = [f"[0:v]fps={output_fps}[vbase]", "[1:a]asetpts=PTS-STARTPTS[dialog]"]
    video_label = "vbase"
    if bed:
        filters[1] = "[1:a]asetpts=PTS-STARTPTS,asplit=2[dialog][dialog-key]"
        filters.append("[2:a]asetpts=PTS-STARTPTS[music]")
        filters.append("[music][dialog-key]sidechaincompress=threshold=0.32:ratio=3.5:attack=100:release=500:makeup=1.0[ducked]")
        mix_inputs = "[dialog][ducked]"
    else:
        mix_inputs = "[dialog]"
    if sfx:
        sfx_index = 3 if bed else 2
        filters.append(f"[{sfx_index}:a]asetpts=PTS-STARTPTS[sfx]")
        mix_inputs += "[sfx]"
    mix_count = 2 + int(bool(sfx)) if bed else 1 + int(bool(sfx))
    next_input = 2 + int(bool(bed)) + int(bool(sfx))
    if brand_overlay and brand_overlay.is_file():
        args += ["-loop", "1", "-framerate", str(output_fps), "-t", f"{duration:.3f}", "-i", str(brand_overlay)]
        filters.append(f"[{next_input}:v]format=rgba,colorchannelmixer=aa=0.96[brand]")
        filters.append(f"[{video_label}][brand]overlay=0:0:format=auto:eof_action=pass:shortest=1[vbrand]")
        video_label = "vbrand"
        next_input += 1
    if hook_overlay and hook_overlay.is_file():
        args += ["-loop", "1", "-framerate", str(output_fps), "-t", f"{duration:.3f}", "-i", str(hook_overlay)]
        filters.append(f"[{next_input}:v]format=rgba,fade=t=in:st=0:d=0.18:alpha=1,"
                       f"fade=t=out:st={max(0.0, OPENING_HOOK_SECONDS-0.36):.3f}:d=0.28:alpha=1[openinghook]")
        filters.append(f"[{video_label}][openinghook]overlay=0:0:format=auto:eof_action=pass:shortest=1:"
                       f"enable='between(t,0,{OPENING_HOOK_SECONDS:.3f})'[vhook]")
        video_label = "vhook"
        next_input += 1
    filters.append(f"[{video_label}]ass={ass.name}[captioned]")
    video_label = "captioned"
    overlay_assets = overlay_assets or {}
    valid_asset_cues = [(cue, overlay_assets[str(cue.get("asset_id", ""))])
                        for cue in (asset_cues or [])
                        if str(cue.get("asset_id", "")) in overlay_assets
                        and overlay_assets[str(cue.get("asset_id", ""))].is_file()]
    asset_input_start = next_input
    for index, (cue, asset_path) in enumerate(valid_asset_cues):
        asset_duration = max(0.04, min(duration, float(cue["end"]) - float(cue["start"])))
        args += ["-loop", "1", "-framerate", str(output_fps), "-t", f"{asset_duration:.3f}", "-i", str(asset_path)]
        asset_index = asset_input_start + index
        asset_label = f"asset{index}"
        cue_start = max(0.0, min(duration, float(cue["start"])))
        cue_end = max(cue_start + 0.04, min(duration, float(cue["end"])))
        cue_width = max(0.08, min(0.75, float(cue.get("width", 0.28))))
        from PIL import Image
        with Image.open(asset_path) as still:
            asset_width, asset_height = still.size
        scale = min(1080 * cue_width / max(1, asset_width), 1920 * 0.72 / max(1, asset_height))
        scaled_width = max(2, int(asset_width * scale) // 2 * 2)
        scaled_height = max(2, int(asset_height * scale) // 2 * 2)
        opacity = max(0.1, min(1.0, float(cue.get("opacity", 1.0))))
        fade_in = min(0.16, asset_duration / 3)
        fade_out_start = max(0.0, asset_duration - min(0.16, asset_duration / 3))
        asset_filter = (f"[{asset_index}:v]scale={scaled_width}:{scaled_height}:flags=lanczos,format=rgba,"
                        f"colorchannelmixer=aa={opacity:.4f},fade=t=in:st=0:d={fade_in:.3f}:alpha=1,"
                        f"fade=t=out:st={fade_out_start:.3f}:d={max(0.02,asset_duration-fade_out_start):.3f}:alpha=1,"
                        f"setpts=PTS-STARTPTS+{cue_start:.3f}/TB[{asset_label}]")
        filters.append(asset_filter)
        x_pos = max(0.0, min(1.0 - scaled_width / 1080, float(cue.get("x", 0.64))))
        y_pos = max(0.0, min(1.0 - scaled_height / 1920, float(cue.get("y", 0.28))))
        x_expr = f"W*{x_pos:.5f}"
        y_expr = f"H*{y_pos:.5f}"
        if cue.get("animation") == "rise":
            y_expr = f"H*{y_pos:.5f}+if(lt(t,{cue_start+0.18:.3f}),12*(1-(t-{cue_start:.3f})/0.18),0)"
        elif cue.get("animation") == "slide_in":
            # Discord-like notification entrance: a short, restrained move from the right.
            x_expr = f"W*{x_pos:.5f}+if(lt(t,{cue_start+0.22:.3f}),30*(1-(t-{cue_start:.3f})/0.22),0)"
        next_label = f"vasset{index}"
        filters.append(f"[{video_label}][{asset_label}]overlay=x='{x_expr}':y='{y_expr}':eof_action=pass:enable='between(t,{cue_start:.3f},{cue_end:.3f})'[{next_label}]")
        video_label = next_label
    filters.append(f"{mix_inputs}amix=inputs={mix_count}:duration=first:dropout_transition=0:normalize=0,loudnorm=I=-16:TP=-1.5:LRA=11:linear=true,alimiter=limit=0.841395:attack=5:release=80:level=0[aout]")
    args += ["-filter_complex", ";".join(filters), "-map", f"[{video_label}]", "-map", "[aout]", "-c:v", "libx264", "-preset", "fast", "-crf", "19", "-c:a", "aac", "-b:a", "256k", "-ar", str(SAMPLE_RATE), "-movflags", "+faststart", "-shortest", str(video)]
    if progress:
        def report(elapsed_ms: float, line: str) -> None:
            pct = 55 + 43 * min(1.0, max(0.0, elapsed_ms / (duration * 1000)))
            progress(pct, f"Render {elapsed_ms / 1000:.0f}/{duration:.0f} detik")
    else:
        report = None
    _run(args, cwd=outdir, progress=report)
    bundle["video"] = str(video)
    return bundle


def score_candidate(candidate: dict) -> float:
    scores = candidate.get("scores", {})
    return round(sum(float(scores.get(key, 0)) * weight for key, weight in WEIGHTS.items()) * 20, 1)


def score_viral_potential(candidate: dict) -> float:
    """Qualitative pre-release score, deliberately not a probability of going viral."""
    scores = candidate.get("scores", {})
    if "share" not in scores:
        scores["share"] = 3.0
    return round(sum(float(scores.get(key, 0)) * weight for key, weight in VIRAL_WEIGHTS.items()) * 20, 1)


def analyze_windows(segments: list[dict], video_duration: float, limit: int = 12) -> list[dict]:
    """Transparent transcript heuristics; suggestions are review prompts, never virality predictions."""
    segments = sorted((s for s in segments if str(s.get("text", "")).strip()), key=lambda s: float(s["start"]))
    if not segments:
        return []
    markers = {
        "hook": ("tahu nggak", "serius", "kok", "kenapa", "gimana", "masa", "bayangin", "pernah", "ceritanya", "ternyata"),
        "payoff": ("ternyata", "tiba-tiba", "eh", "akhirnya", "rupanya", "maksudnya", "[tertawa]", "[ketawa]"),
        "context": ("waktu itu", "kemarin", "istrinya", "suaminya", "temannya", "dia bilang", "jadi", "cerita"),
    }
    starts = [float(s["start"]) for s in segments]
    suggestions = []
    next_start = -1.0
    for i, seg in enumerate(segments):
        start = starts[i]
        if start < next_start:
            continue
        next_start = start + 10.0
        if start + 20 > video_duration:
            break
        # Test a few story lengths, aligning the end to a nearby sentence/segment boundary.
        for ideal in (30, 45, 60, 75):
            if start + ideal > video_duration:
                continue
            target = start + ideal
            j = min(len(segments) - 1, bisect_left(starts, target, i + 1))
            end = float(segments[j]["end"])
            if end - start < 20 or end - start > 82:
                continue
            chunk = segments[i : j + 1]
            text = " ".join(str(s["text"]) for s in chunk).lower()
            opening = " ".join(str(s["text"]) for s in chunk[:2]).lower()
            ending = " ".join(str(s["text"]) for s in chunk[-4:]).lower()
            word_count = sum(len(re.findall(r"\w+", str(s["text"]))) for s in chunk)
            wpm = word_count * 60 / (end - start)
            hook = min(5.0, 1.7 + 1.0 * sum(m in opening for m in markers["hook"]) + (0.8 if "?" in opening else 0.0) + (0.5 if len(chunk) > 4 else 0.0))
            context = min(5.0, 2.5 + 0.65 * sum(m in text for m in markers["context"]) + (0.5 if word_count > 75 else 0.0))
            payoff = min(5.0, 1.8 + 1.0 * sum(m in ending for m in markers["payoff"]) + (0.55 if any(p in text for p in ("tapi", "padahal", "malah")) else 0.0))
            pacing = max(0.5, 5.0 - abs(wpm - 145) / 60)
            share = min(5.0, 2.4 + (0.8 if any(m in text for m in ("[tertawa]", "[ketawa]", "lucu", "gila")) else 0.0)
                        + (0.6 if any(m in text for m in ("menurut", "setuju", "kalian", "komentar")) else 0.0)
                        + (0.5 if any(m in text for m in ("ternyata", "malah", "padahal")) else 0.0))
            visual = 3.0  # neutral until the editor reviews framing and cut rhythm.
            candidate = {
                "id": f"auto-{int(start * 10):07d}-{int(end * 10):07d}",
                "title": " ".join(str(s["text"]) for s in chunk[:2]).strip()[:72] or f"Momen {int(start // 60):02d}:{int(start % 60):02d}",
                "hook": " ".join(str(s["text"]) for s in chunk[:2]).strip()[:150],
                "source_start": round(start, 2), "source_end": round(end, 2),
                "scores": {"hook": round(hook, 1), "context": round(context, 1), "payoff": round(payoff, 1), "pacing": round(pacing, 1), "visual": visual, "share": round(share, 1)},
                "note": f"Saran heuristik, bukan penilaian viral. {word_count} kata, sekitar {wpm:.0f} kata/menit.",
                "review": "Dengarkan konteks awal/akhir dan periksa crop sebelum render.", "status": "heuristic",
            }
            candidate["score"] = score_candidate(candidate)
            candidate["viral_score"] = score_viral_potential(candidate)
            suggestions.append(candidate)
    suggestions.sort(key=lambda item: item["score"], reverse=True)
    selected = []
    for candidate in suggestions:
        span = candidate["source_end"] - candidate["source_start"]
        if any(min(candidate["source_end"], old["source_end"]) - max(candidate["source_start"], old["source_start"]) > 0.55 * min(span, old["source_end"] - old["source_start"]) for old in selected):
            continue
        selected.append(candidate)
        if len(selected) >= limit:
            break
    return selected


# ---------------------------------------------------------------------------
# CLIP LAB V2 - viral-style edit (framing, jump-cuts, punch-in zoom, captions,
# stickers, SFX).  Every feature is switchable through V2_DEFAULTS / the
# project["v2"] and candidate["v2"] dicts (all default ON).
# ---------------------------------------------------------------------------
V2_DEFAULTS = {
    "framing": True,         # per-shot face-aware punch-in crop (blur-fill only when no face)
    "jump_cuts": True,       # collapse dead air
    "jump_min_gap": 0.40,    # seconds of word gap before a cut is considered
    "jump_keep": 0.12,       # seconds of pause that remain after a cut
    "hook_persistent": False,  # True: the title stays at the top for the whole clip (fade-in 0.25 s, no fade-out) instead of an opening hook
    "intro_hold_s": 0.0,     # >0: the output starts with a muted still of frame 0 (added after the render); the hook title is then fully visible on frame 0 and leaves fast
    "keep_action": True,     # do not jump over a silent gap that shows an action (eating, demonstrating)
    "action_motion_thr": 2.0,  # mean frame diff (0-255) that counts as motion
    "action_mean_thr": 2.6,  # mean frame diff over the gap that marks an action (eating measured 4.3, a still face 0.3, talking 1.4-2.0)
    "action_frac": 0.5,      # or: share of the gap that must be moving
    "action_keep_max": 3.2,  # s: longer silent gaps are still trimmed
    "punch_zoom": True,      # 1.0 -> 1.12x punch-ins
    "zoom_amount": 0.12,
    "zoom_min_spacing": 2.5,
    "captions": True,        # bold yellow-keyword 3-word pop captions
    "caption_y": 0.65,       # centre of captions, fraction of frame height
    "stickers": True,
    "max_stickers": 10,
    "sfx": True,             # real-sample SFX (see sfx_library.py)
    "sfx_engine": "real",    # "real" (CC0 recordings, humanised, ducked) | "procedural" (old synthesized templates)
    "sfx_cut_whoosh": 2,     # max low-priority whooshes on shot changes (real engine)
    "smart_end": True,       # end right after the last punchline laugh
    "end_tail": 0.35,
    "big_hook": True,
    "fps": 25,               # output fps. 25 = the source cadence (1:1 frames, no pulldown); 30 would repeat every 6th frame
    "caption_bridge": 0.30,  # s: a gap shorter than this between two caption cards is closed (previous card held to the next start)
    "caption_pop_scale": 95, # % scale of a word on its first frame (was 85); alpha starts at caption_pop_alpha
    "caption_pop_alpha": 70, # % opacity of a word on its first frame (was 100 with 85% scale = a flash), ramps to 100 in 100 ms
    "zoom_ease": True,       # smoothstep ease-in/out on punch zooms (no first-frame scale jump)
    "fade_frames": 3,        # sticker fade-in frames (the sticker fade-out is built into its PNG sequence)
    "frame_exact_cuts": True,  # cuts on the output frame grid, leading/trailing frames of another shot are held, start snapped to a source frame
    "denoise": True,         # light hqdn3d on the crop before the (single) upscale
    "sharpen": 0.4,          # unsharp amount after the upscale (0 = off)
    "crf": 16, "preset": "slow", "maxrate": "10M", "bufsize": "20M",
    "max_mb": 0,             # 0 = no size cap: encode ONCE at the chosen quality (set a number to re-encode with a higher CRF until the file fits)
    "target_face_ratio": 0.22,
    "target_lufs": -14.0,    # loudnorm integrated target
    "true_peak": -1.5,
    "crop_max_y": 0,         # px; crop windows never reach below this source row (burned-in timecode / lower third). 0 = off
    "hook_top_frac": 0.085,  # hook title never starts above this fraction of the height (Shorts UI safe zone)
    "tpl": None,             # resolved template dict (templates.py); None = the engine defaults (= the podcast template)
    "ending_mode": "semantic",   # semantic (finish the story: director/pause heuristic) | fixed (tail_extend_s) | punchline (end right after the punchline)
    "max_tail_extend_s": 10.0,   # semantic: the ending is searched in [punchline end, + this]; hard cap
    "ending_window_s": 12.0,     # semantic: transcript window after the punchline shown to the director
    "ending_max_clip_s": 120.0,  # the clip never gets longer than this (2 min, tegas lucu 3)
    # spec/P1 (the template block overrides these; callers without a template keep the legacy behaviour)
    "intro_mode": "cold_open",   # none (no flash-forward / muted frame / big title at the start) | cold_open (the plan's flash-forward is allowed) | hold
    "teaser": None,              # intro.mode "teaser": the template's intro.teaser block (muted ~3 s flash of the hook scene + kinetic headline + branded swipe), else None
    "headline_max_words": 9,     # director.headline_max_words (the teaser headline)
    "hook_fade_in_s": 0.25,      # persistent title fade-in
    "hook_panel": {"mode": "auto", "opacity": 0.55, "pad": 26, "radius": 30, "edge_thr": 0.10, "min_contrast": 4.5},
    "sfx_policy": None,          # the template's `sfx` block (spacing per category, density, level_lu, audible_db, end_sting); None = sfx_vibes.DEFAULT_SFX_POLICY
    "end_min_after_word_s": 0.25,   # the cut is never closer than this after the last spoken word
    "end_laugh_fall_db": 12.0,
    "range_locked": False,       # a range chosen by the user: no ending decision, no tail extension
    "sfx_seed": None,            # P5: seed key of the SFX variants + end sting (default: the render slug), so two renders of one range can share the same sounds
    "preview_meme": False,       # True = PREVIEW render: the unverified-licence meme SFX pack may be used (never for an upload)
    "sfx_boost_db": 0.0,         # fix loop: raise every SFX level_lu by this much (gate 'sfx.audible' failed)
    "vfx": None,                 # P3: effective VFX pack (vfx.packs.resolve of the template's `vfx` block); None = no VFX block, the graph is the old one byte for byte
    "vfx_pack": None,            # per-clip override of the pack: "hype" / "komik" / ... (or a dict for packs.resolve); candidate["v2"]["vfx_pack"]
    # KUALITAS WP3.  render_clip_v2 (the production entry) switches the quality block ON (QUALITY_ON below); a direct _render_clip_v2_impl call keeps the legacy behaviour
    # unless the caller sets these.
    "quality_mode": False,       # review sheet + quality sidecar + NEEDS_REVIEW verdict (always written when True)
    "caption_asr": False,        # captions come from caption_asr.transcribe_range (re-ASR of the clip range, 2 passes, aligned), never from the full transcript / gap fill
    "caption_proof_llm": True,   # proofread_guard may ask the LLM for spelling / punctuation fixes (code validates every one)
    "cut_guard": False,          # no jump cut inside a word, the comedic gap after a punchline keeps >= 0.7 s, the first sentence is never jump-cut
    "sfx_justify": False,        # an SFX needs a complete justification (fx_justify.validate_sfx) + the audible gate; no automatic whoosh / pop / pair / density fill
    "fx_judge": False,           # fx_judge listens to / reads each SFX before the mix (fail closed)
    "fx_judge_audio": True,      # the judge may listen (audio_listen); False = text judge only
    "fx_judge_budget_usd": 0.02,
    "vfx_judge": False,          # optional VFX (not the two mandatory ones) must pass the text judge, and may not sit on a cut
    "source_overlay": False,     # the source's static overlay (timer / watermark) is detected (vfx.overlay) as INFO only: it is never covered, captions may step aside
    "overlay_detect_n": 40,
    "sfx_audible_min_db": 1.5,   # mix-final minus the no-SFX twin around each SFX, K-weighted: below this the SFX is removed (K0)
    "vfx_visible": False,        # WP3b: after the final encode vfx.visible.measure compares the video with its no-effects twin; rows + verdict go to the vfx sidecar and the gate vfx.visible
    "title_judge": True,         # WP3b: a title with no judge verdict from the plan goes through ai_director.check_clip_title (T1-T4 + the second model; heuristic when it fails)
}
# what render_clip_v2 sets (unless the caller says otherwise)
QUALITY_ON = {"quality_mode": True, "caption_asr": True, "cut_guard": True, "sfx_justify": True, "fx_judge": True, "vfx_judge": True, "source_overlay": True, "vfx_visible": True}
V2_FONT = "Arial Black"
V2_KEYWORD_COLOR = "#FFD700"
_ID_STOP = set("""ya yg yang dan di ke dari ini itu aku kamu lu lo gue gua gw kita kami kalian dia mereka saya anda
tuh sih dong deh kok lah nih aja aj kan kah pun mau udah sudah belum lagi juga jadi tapi karena kalau kalo
bisa boleh harus akan ada tidak enggak nggak gak ga bukan sama dengan untuk buat pada oleh atau eh ee ah oh aduh
hmm kak mas mbak bang om ayo ayok yuk sekali banget amat lebih paling sangat masih tetap tetep ntar nanti tadi
sini situ sana gini gitu begini begitu apa siapa kenapa gimana bagaimana kapan dimana mana ih wah maaf orang""".split())
_ID_EMOTION = {"lupa", "salah", "sumpah", "viral", "tenar", "setenar", "bahlul", "gila", "marah", "emosi", "malu",
               "takut", "kaget", "bohong", "hotel", "sedih", "bangga", "benci", "cinta"}


def v2_template(project: dict | None = None, candidate: dict | None = None, spec=None, log: Callable[[str], None] | None = None) -> dict | None:
    """The template for this render: candidate["template"] > project["template"] > spec.  None when nothing is chosen ('auto' is resolved by the
    caller with templates.detect_template).  Never raises: a bad spec -> podcast defaults + a warning."""
    chosen = None
    for src in (candidate or {}, project or {}):
        v = src.get("template")
        if v and v != "auto":
            chosen = v
            break
    if chosen is None and spec and spec != "auto":
        chosen = spec
    if chosen is None:
        return None
    if isinstance(chosen, dict) and "captions" in chosen and "_effective" in chosen.get("grade", {}):
        return chosen                      # already resolved
    try:
        import templates as _T
        warns: list[str] = []
        tpl = _T.load_template(chosen, warnings=warns)
        for w_ in warns:
            (log or print)(f"template warning: {w_}")
        return tpl
    except Exception as exc:  # noqa: BLE001
        (log or print)(f"template load failed ({type(exc).__name__}: {exc}); using the engine defaults")
        return None


def v2_options(project: dict | None = None, candidate: dict | None = None) -> dict:
    options = dict(V2_DEFAULTS)
    tpl_ = v2_template(project, candidate)
    if tpl_ is not None:
        import templates as _T
        options.update({k: v for k, v in _T.to_v2_options(tpl_).items() if k in V2_DEFAULTS})
    for source in (project or {}, candidate or {}):
        extra = source.get("v2")
        if isinstance(extra, dict):
            options.update({k: v for k, v in extra.items() if k in V2_DEFAULTS})
    if options.get("vfx_pack"):                  # P3: per-clip pack override on top of the template's block (an unknown name falls back to clean, "off" = none)
        try:
            from vfx import packs as _vp
            ov = options["vfx_pack"] if isinstance(options["vfx_pack"], dict) else {"pack": str(options["vfx_pack"])}
            options["vfx"] = _vp.resolve(dict((tpl_ or {}).get("vfx") or {}), ov)
        except Exception:  # noqa: BLE001 - a broken vfx package must never break a render: no VFX
            options["vfx"] = None
    return options


def _v2_font_path() -> Path:
    windows = Path(__import__("os").environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    for file in ("ariblk.ttf", "bahnschrift.ttf", "arialbd.ttf"):
        if (windows / file).is_file():
            return windows / file
    return windows / "arial.ttf"


def v2_transcribe_words(source: Path, start: float, duration: float, cache: Path,
                        model: str = "medium", prompt: str = "", device: str | None = None) -> list[dict]:
    """Accurate word timings for the clip range (clip-relative seconds), cached as JSON."""
    if cache.is_file():
        return json.loads(cache.read_text(encoding="utf-8"))
    wav = cache.with_suffix(".16k.wav")
    _run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{start:.3f}", "-t", f"{duration:.3f}",
          "-i", str(source), "-vn", "-ac", "1", "-ar", "16000", str(wav)])
    from faster_whisper import WhisperModel
    try:  # GPU when available (large-v3 is only practical there), else CPU int8; device="cpu" for short windows on a busy GPU
        if device == "cpu":
            raise RuntimeError("cpu requested")
        engine = WhisperModel(model, device="cuda", compute_type="float16")
    except Exception:
        engine = WhisperModel(model, device="cpu", compute_type="int8", cpu_threads=6)
    def _asr(initial_prompt):
        segs, _i = engine.transcribe(str(wav), language=(None if os.environ.get("CLIPPER_LANG") == "auto" else os.environ.get("CLIPPER_LANG") or "id"), word_timestamps=True, beam_size=5, initial_prompt=initial_prompt,
                                     condition_on_previous_text=False)
        return [{"start": round(w.start, 3), "end": round(w.end, 3), "text": w.word.strip(), "nsp": round(float(getattr(segment, "no_speech_prob", 0.0) or 0.0), 3)}
                for segment in segs for w in (segment.words or []) if w.word.strip()]

    def _broken(ws):   # Whisper sometimes stalls: a word stretched over seconds / far too few words for the length
        return bool(ws) and (max(w["end"] - w["start"] for w in ws) > 3.0 or (duration > 8 and len(ws) / duration < 0.9))
    words = _asr(prompt or None)
    if _broken(words):   # retry without the prompt (the prompt can derail it) and keep the saner result
        retry = _asr(None)
        if len(retry) > len(words) and not _broken(retry):
            words = retry
    cache.write_text(json.dumps(words, ensure_ascii=False, indent=0), encoding="utf-8")
    return words


def v2_db_envelope(wav: Path, hop: float = 0.02) -> list[float]:
    import numpy as np
    raw = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(wav), "-vn", "-ac", "1", "-ar", "16000",
                          "-f", "s16le", "-"], capture_output=True, check=True).stdout
    samples = np.frombuffer(raw, dtype=np.int16).astype(float) / 32768
    size = max(1, int(16000 * hop))
    frames = samples[:len(samples) // size * size].reshape(-1, size)
    return (20 * np.log10(np.sqrt((frames ** 2).mean(1)) + 1e-6)).tolist()


def v2_detect_shots(source: Path, start: float, duration: float, threshold: float = 0.25) -> list[float]:
    """Return shot boundaries in clip seconds, including 0 and duration."""
    proc = subprocess.run(["ffmpeg", "-hide_banner", "-y", "-ss", f"{start:.3f}", "-t", f"{duration:.3f}",
                           "-i", str(source), "-an", "-vf", f"scale=320:-1,select='gt(scene,{threshold})',showinfo",
                           "-f", "null", "-"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    cuts = sorted(float(m) for m in re.findall(r"pts_time:([0-9.]+)", proc.stderr))
    bounds = [0.0]
    for cut in cuts:
        if cut - bounds[-1] >= 0.3 and duration - cut >= 0.2:
            bounds.append(cut)
    bounds.append(duration)
    return bounds


def v2_motion_profile(source: Path, start: float, duration: float, hop: float = 0.08) -> tuple[list[float], float]:
    """Mean absolute frame difference (0-255) of a 96x54 gray proxy every `hop` s; scene-cut spikes are zeroed.  Used to tell a silent gap that
    only shows nothing (a still face) from one that shows an ACTION (eating, pouring, demonstrating)."""
    import numpy as np
    fps = 1.0 / hop
    proc = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", str(source), "-an",
                           "-vf", f"fps={fps:.4f},scale=96:54,format=gray", "-f", "rawvideo", "-"], capture_output=True)
    raw = np.frombuffer(proc.stdout, dtype=np.uint8)
    n = raw.size // (96 * 54)
    if n < 3:
        return [], hop
    fr = raw[: n * 96 * 54].reshape(n, 54, 96).astype(np.float32)
    d = np.abs(np.diff(fr, axis=0)).mean(axis=(1, 2))
    d[d > 40.0] = 0.0                                  # a camera cut, not motion
    return [0.0] + [float(x) for x in d], hop


def v2_frame_cuts(source: Path, start: float, duration: float, fps: float = 25.0, thr: float = 25.0) -> list[int]:
    """Frame indices (clip time * fps) of the FIRST frame of every hard cut in the range, from a frame-by-frame luma
    difference on the native frame grid. Unlike v2_detect_shots it keeps cuts closer than 0.3 s to each other / to the clip edge."""
    import numpy as np
    w, h = 160, 90
    p = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", f"{start:.3f}", "-t", f"{duration:.3f}",
                        "-i", str(source), "-an", "-vf", f"scale={w}:{h}:flags=area,format=gray", "-f", "rawvideo", "-"],
                       capture_output=True)
    a = np.frombuffer(p.stdout, np.uint8)
    n = a.size // (w * h)
    if n < 3:
        return []
    a = a[: n * w * h].reshape(n, h, w).astype(np.float32)
    d = np.abs(np.diff(a, axis=0)).mean(axis=(1, 2))
    return [i + 1 for i in range(len(d)) if d[i] > thr and d[i] >= 1.8 * max(d[i - 1] if i else 0, d[i + 1] if i + 1 < len(d) else 0)]


def v2_analyze_framing(source: Path, start: float, bounds: list[float], audio_db: list[float] | None = None,
                       hop: float = 0.02) -> list[dict | None]:
    """Per shot: find the active speaker's face. Score = mouth motion, plus the correlation between the mouth motion and the
    dialogue loudness (`audio_db`, clip-relative, `hop` s per value): a laughing neighbour moves the mouth but not with the speech.
    Haar hits with almost no skin colour (vinyl records, speaker grilles) are dropped. None when no face is found."""
    import cv2
    import numpy as np
    info = _source_info(source)
    scale = min(1.0, 960 / info["width"])
    cascades = Path(cv2.data.haarcascades)
    load = lambda n: cv2.CascadeClassifier(str(cascades / n))
    frontal, alt2, profile = load("haarcascade_frontalface_default.xml"), load("haarcascade_frontalface_alt2.xml"), load("haarcascade_profileface.xml")
    capture = cv2.VideoCapture(str(source))
    results: list[dict | None] = []
    for a, b in zip(bounds, bounds[1:]):
        tracks: list[dict] = []
        times = list(np.arange(a + 0.12, b - 0.04, 0.2)) or [(a + b) / 2]
        for t in times[:45]:
            capture.set(cv2.CAP_PROP_POS_MSEC, (start + t) * 1000)
            ok, frame = capture.read()
            if not ok:
                continue
            small = cv2.resize(frame, (round(info["width"] * scale), round(info["height"] * scale)))
            gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
            min_face = 36
            dets = []
            for det in (frontal, alt2):
                dets += [tuple(int(v) for v in box) for box in det.detectMultiScale(gray, 1.1, 5, minSize=(min_face, min_face))]
            dets += [tuple(int(v) for v in box) for box in profile.detectMultiScale(gray, 1.1, 5, minSize=(min_face, min_face))]
            flipped = profile.detectMultiScale(cv2.flip(gray, 1), 1.1, 5, minSize=(min_face, min_face))
            dets += [(gray.shape[1] - int(x) - int(w), int(y), int(w), int(h)) for x, y, w, h in flipped]
            faces = []
            for box in sorted(dets, key=lambda d: d[2] * d[3], reverse=True):
                x, y, w, h = box
                if any(max(0, min(x + w, fx + fw) - max(x, fx)) * max(0, min(y + h, fy + fh) - max(y, fy))
                       / max(1, min(w * h, fw * fh)) > 0.4 for fx, fy, fw, fh in faces):
                    continue
                faces.append(box)
            for x, y, w, h in faces:
                cx, cy = x + w / 2, y + h / 2
                if cy > 0.72 * gray.shape[0]:
                    continue  # logos / table graphics, not a face
                ycc = cv2.cvtColor(small[y:y + h, x:x + w], cv2.COLOR_BGR2YCrCb)
                skin = cv2.inRange(ycc, (0, 133, 77), (255, 173, 127))
                if ycc.size and float((skin > 0).mean()) < 0.22:
                    continue  # no skin tone in the box: a record / speaker / logo, not a face
                mouth = gray[y + round(h * 0.56):y + round(h * 0.91), x + round(w * 0.23):x + round(w * 0.77)]
                mouth = cv2.resize(mouth, (48, 28)) if mouth.size else None
                track = next((tr for tr in tracks if math.hypot(cx - tr["cx"], cy - tr["cy"]) < max(w, tr["w"]) * 0.8), None)
                if track is None:
                    track = {"cx": cx, "cy": cy, "w": w, "n": 0, "motion": [], "mouth": None, "hist": []}
                    tracks.append(track)
                if track["mouth"] is not None and mouth is not None:
                    mv = float(cv2.absdiff(mouth, track["mouth"]).mean()) / 255.0
                    track["motion"].append(mv)
                    track.setdefault("mt", []).append((float(t), mv))
                track["mouth"] = mouth
                track["cx"], track["cy"], track["w"] = cx, cy, w
                track["n"] += 1
                track["hist"].append((cx, cy, h))
                track.setdefault("times", []).append(float(t) - a)
        if not tracks:
            results.append(None)
            continue
        top_n = max(tr["n"] for tr in tracks)
        valid = [tr for tr in tracks if tr["n"] >= max(2, 0.3 * top_n)] or tracks

        def score(tr):
            motion = sum(tr["motion"]) / len(tr["motion"]) if tr["motion"] else 0.0
            median_h = float(np.median([h for _, _, h in tr["hist"]]))
            corr = 0.0
            if audio_db and len(tr.get("mt", [])) >= 4:
                amp = []
                for tt, _ in tr["mt"]:
                    seg = audio_db[max(0, int((tt - 0.1) / hop)):int((tt + 0.1) / hop) + 1] or [-90.0]
                    amp.append(10 ** (max(seg) / 20))
                mv = [m for _, m in tr["mt"]]
                if np.std(amp) > 1e-9 and np.std(mv) > 1e-9:
                    corr = float(np.corrcoef(amp, mv)[0, 1])
            tr["corr"] = corr
            return motion * 8.0 * math.sqrt(tr["n"]) + 0.002 * median_h + 0.02 * tr["n"] / top_n + 0.8 * max(0.0, corr)
        best = max(valid, key=score)
        results.append({"cx": float(np.median([c for c, _, _ in best["hist"]])) / scale,
                        "cy": float(np.median([c for _, c, _ in best["hist"]])) / scale,
                        "fh": float(np.median([h for _, _, h in best["hist"]])) / scale,
                        "n": best["n"], "faces_in_shot": len(valid), "corr": round(best.get("corr", 0.0), 2),
                        "track": [(round(tt, 2), float(c) / scale) for tt, (c, _, _) in zip(best.get("times", []), best["hist"])]})
    capture.release()
    return results


def v2_crop_window(face: dict, info: dict, ratio: float = 0.22, min_h: int = 600, tighten: float = 1.0,
                   tight_floor: int | None = None) -> tuple[int, int, int, int]:
    """9:16 crop window (w, h, x0, y0) in source pixels around the face. `face["tile"]` (split-screen tile) and
    info crop_min_y / crop_max_y (burned-in strip) bound the window; `face["ypos"]` = where the face centre sits (default 0.46)."""
    tile = face.get("tile")
    ty0, ty1 = int(info.get("crop_min_y") or 0), int(info.get("crop_max_y") or info["height"])
    tx0, tx1 = 0, int(info["width"])
    if tile:
        tx0, tx1 = max(0, int(tile[0])), min(int(info["width"]), int(tile[2]))
        ty0, ty1 = max(ty0, int(tile[1])), min(ty1, int(tile[3]))
    full_h = ty1 - ty0
    min_h = int(face.get("min_h", min_h))
    if tighten < 1.0 and tight_floor:
        min_h = min(min_h, int(tight_floor))
    crop_h = max(min_h, min(full_h, round(face["fh"] / ratio)))
    if face.get("crop_h"):
        crop_h = int(face["crop_h"])
    crop_h = max(min_h, round(crop_h * tighten))
    crop_h = min(full_h, crop_h) // 2 * 2
    crop_w = round(crop_h * 9 / 16) // 2 * 2
    if crop_w > tx1 - tx0:
        crop_w = (tx1 - tx0) // 2 * 2
        crop_h = round(crop_w * 16 / 9) // 2 * 2
    x0 = int(max(tx0, min(tx1 - crop_w, round(face["cx"] - crop_w / 2))))
    y0 = int(max(ty0, min(ty1 - crop_h, round(face["cy"] - float(face.get("ypos", 0.46)) * crop_h))))
    return crop_w, crop_h, x0, y0


def v2_plan_cuts(duration: float, end: float, speech: list[tuple[float, float]], db: list[float],
                 options: dict, hop: float = 0.02, protect: list[float] | None = None,
                 begin: float = 0.0, keep_pauses: list[float] | None = None,
                 motion: tuple[list[float], float] | None = None, comedy_gaps: list[float] | None = None,
                 comedy_keep: float = 0.7, protect_ranges: list[tuple[float, float]] | None = None) -> list[tuple[int, int]]:
    """Kept segments as (start_frame, end_frame) on the output fps grid.
    comedy_gaps (clip seconds, KUALITAS K0 item 6): the end of a trigger word that carries an SFX / impact.  The pause right after such a word is the comedic gap:
    a jump cut there keeps at least `comedy_keep` s of it (not the usual `jump_keep`), and a gap too short to cut that much stays whole.
    protect_ranges (clip seconds, KUALITAS WP3b): [(s, e)] spans in which NO jump cut may remove anything (plan["opening"]["protect"] = the first sentence of the clip): a gap that
    starts inside a span (or straddles its start) is kept whole; the gap right after the span's last word is an ordinary pause."""
    fps = int(options["fps"])
    segments = [(begin, end)]
    if options["jump_cuts"]:
        merged: list[list[float]] = []
        for s, e in sorted(speech):
            if merged and s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        removals = []
        keep = float(options["jump_keep"])
        for (_, g0), (g1, _) in zip(merged, merged[1:]):
            if g1 - g0 < float(options["jump_min_gap"]) or g1 > end:
                continue
            if any(g0 - 0.1 <= p <= max(g0 + 0.6, g1) for p in (protect or [])):
                continue      # a laugh starts inside this pause (however late): the laughter gap stays whole
            if any(g0 - 0.2 <= p <= g1 + 0.1 for p in (keep_pauses or [])):
                continue  # dramatic pause requested by the edit plan
            if any(g0 < float(pe) - 0.02 and g1 > float(ps) for ps, pe in (protect_ranges or [])):
                continue  # inside the protected first sentence: it is never jump-cut
            chunk = sorted(db[int(g0 / hop):int(g1 / hop)])
            if not chunk or chunk[len(chunk) // 4] > -30.0:
                continue  # loud pause = laughter / crosstalk, keep it
            if motion and motion[0] and options.get("keep_action", True):
                m, mh = motion
                seg = m[max(0, int(g0 / mh)):min(len(m), int(g1 / mh) + 1)]
                active = sum(1 for x in seg if x >= float(options.get("action_motion_thr", 2.0)))
                busy = seg and (sum(seg) / len(seg) >= float(options.get("action_mean_thr", 2.6)) or active / len(seg) >= float(options.get("action_frac", 0.5)))
                if busy and (g1 - g0) <= float(options.get("action_keep_max", 3.2)):
                    continue  # silent but busy (eating / demonstrating): show it, do not jump over it
            keep_here = keep
            if comedy_gaps and any(g0 - 0.15 <= p <= g0 + 0.25 for p in comedy_gaps):
                keep_here = max(keep, float(comedy_keep))
                if g1 - g0 <= keep_here + 0.1:
                    continue      # nothing worth removing is left of this gap: it stays whole
            removals.append((g0 + keep_here / 2, g1 - keep_here / 2))
        cursor = begin
        segments = []
        for r0, r1 in removals:
            segments.append((cursor, r0))
            cursor = r1
        segments.append((cursor, end))
    frames = []
    for s, e in segments:
        a, b = round(s * fps), round(e * fps)
        if b - a >= 3:
            frames.append((a, b))
    return frames


def v2_remap(t: float, frames: list[tuple[int, int]], fps: int) -> float | None:
    """Clip time -> output time (None if the instant was cut away)."""
    offset = 0.0
    for a, b in frames:
        sa, sb = a / fps, b / fps
        if sa - 1e-6 <= t <= sb + 1e-6:
            return offset + (t - sa)
        offset += sb - sa
    return None


def v2_remap_soft(t: float, frames: list[tuple[int, int]], fps: int) -> float:
    offset = 0.0
    for a, b in frames:
        sa, sb = a / fps, b / fps
        if t < sa:
            return offset
        if t <= sb:
            return offset + (t - sa)
        offset += sb - sa
    return offset


def _v2_clean_token(text: str, symbols: bool = False) -> str:
    if symbols:     # finance: keep % + $ and the . , inside numbers (48%, +3,5, 1.250.000)
        return re.sub(r"[^\w?!'\-%+$.,]", "", text, flags=re.UNICODE).strip(".,").upper()
    return re.sub(r"[^\w?!'\-.]|(?<!\d)\.|\.(?!\d)", "", text, flags=re.UNICODE).upper()      # a dot between digits stays ("5.30"), other dots go


def v2_build_cards(words: list[dict], max_words: int = 3, symbols: bool = False) -> list[dict]:
    """words: clip-time dicts {start,end,text}. Cards of <=3 words, no tiny fragments."""
    tokens = []
    for w in words:
        if w["text"].startswith("["):
            continue
        shown = _v2_clean_token(w["text"], symbols)
        if shown:
            tokens.append({**w, "shown": shown, "raw": w["text"], "sentence_end": bool(re.search(r"[.?!]$", w["text"]))})
    cards: list[list[dict]] = []
    for token in tokens:
        if cards:
            cur = cards[-1]
            gap = token["start"] - cur[-1]["end"]
            if len(cur) >= max_words or gap > 0.5 or cur[-1]["sentence_end"]:
                cards.append([])
        else:
            cards.append([])
        cards[-1].append(token)

    def tiny(card):
        if len(card) != 1:
            return False
        core = card[0]["shown"].strip("?!")
        return len(core) <= 2 or (len(core) <= 3 and not card[0]["sentence_end"])

    changed = True
    while changed:
        changed = False
        for i, card in enumerate(cards):
            if not tiny(card):
                continue
            nxt = cards[i + 1] if i + 1 < len(cards) else None
            prv = cards[i - 1] if i > 0 else None
            if nxt and len(card) + len(nxt) <= max_words and nxt[0]["start"] - card[-1]["end"] < 0.6:
                cards[i + 1] = card + nxt
                del cards[i]
                changed = True
                break
            if prv and len(prv) + len(card) <= max_words and card[0]["start"] - prv[-1]["end"] < 0.6 and not prv[-1]["sentence_end"]:
                prv.extend(card)
                del cards[i]
                changed = True
                break
    return [{"words": card, "keyword": v2_pick_keyword(card), "start": card[0]["start"], "end": card[-1]["end"]}
            for card in cards]


def v2_pick_keyword(card: list[dict]) -> int | None:
    best, best_score = None, 0.0
    for i, w in enumerate(card):
        base = w["shown"].strip("?!'-").lower()
        raw = w["raw"].strip()
        if base in _ID_STOP or len(base) < 3:
            continue
        score = 0.0
        if raw[:1].isupper():
            score += 3.0   # proper noun / name (whisper capitalises names)
        if base in _ID_EMOTION:
            score += 2.5
        if re.search(r"[?!]", raw):
            score += 1.5
        score += min(1.5, len(base) / 6.0)
        if score > best_score:
            best, best_score = i, score
    return best if best_score >= 2.0 else None


def _v2_ass_color(hex_color: str) -> str:
    v = hex_color.lstrip("#")
    return f"&H{v[4:6]}{v[2:4]}{v[0:2]}&"


def v2_write_ass(cards: list[dict], dest: Path, options: dict) -> None:
    """cards in OUTPUT time. Word-by-word pop-in, yellow keyword, lower-centre."""
    from PIL import ImageFont
    import template_render as _TR
    font_file = str(_v2_font_path())
    tpl = _TR.tpl_of(options)
    cs = tpl["captions"] if tpl else None
    cap_family = cs["font"]["family"] if cs else V2_FONT
    cap_bold = "-1" if (cs and cs["font"]["bold"]) else "0"
    cap_outline = cs["outline_w"] if cs else 8
    cap_shadow = cs["shadow"] if cs else 0
    cap_fill = cs["fill"] if cs else "#FFFFFF"
    cap_hl = cs["highlight"] if cs else V2_KEYWORD_COLOR
    cap_oc = _v2_ass_color(cs["outline_color"]).strip("&H").strip("&") if cs else "000000"
    outer_w = cs["outer_outline_w"] if cs else 0
    spk_cols = cs["speaker_colors"] if cs else []
    as_spoken = bool(cs and cs["case"] == "as_spoken")
    if tpl is not None and tpl["layout"]["engine"] == "vtuber" and _TR.write_vtuber_ass(cards, dest, options):
        options["_vt_ass"] = True
        return
    y = round(1920 * float(options["caption_y"]))
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes
[V4+ Styles]
Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding
Style: Cap,{cap_family},84,&H00FFFFFF&,&H00FFFFFF&,&H00{cap_oc}&,&H80000000&,{cap_bold},0,0,0,100,100,0,0,1,{cap_outline},{cap_shadow},5,60,60,0,1
[Events]
Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text
"""

    def clock(sec: float) -> str:
        cs = max(0, int(round(sec * 100)))
        h, rem = divmod(cs, 360000)
        m, rem = divmod(rem, 6000)
        s, c = divmod(rem, 100)
        return f"{h}:{m:02d}:{s:02d}.{c:02d}"

    lines = []
    for ci, card in enumerate(cards):
        shown = [w["shown"] for w in card["words"]]
        if card.get("lines"):          # v4 layout: size / wrap decided by v4_layout_cards (min font size, 2 lines instead of shrinking)
            size = int(card["size"])
            breaks = {ln[-1] for ln in card["lines"][:-1]}
            wrapped = bool(breaks)
        else:
            size = 108
            while size > 60:
                font = _TR.cap_font(options, size, lambda sz: ImageFont.truetype(font_file, sz))
                if font.getlength(" ".join(shown)) <= 960:
                    break
                size -= 4
            wrapped = font.getlength(" ".join(shown)) > 960 and len(shown) > 1
            breaks = {len(shown) - 2} if wrapped else set()
        card_y = int(card.get("y") or y)
        next_start = cards[ci + 1]["words"][0]["start_out"] if ci + 1 < len(cards) else None
        last_end = card["words"][-1]["end_out"]
        card_end = last_end + 0.18
        if next_start is not None:
            card_end = min(card_end, next_start)
            # bridge: never leave a 1-6 frame hole between two cards of continuous speech
            if 0 <= next_start - card_end < float(options.get("caption_bridge", 0.30)):
                card_end = next_start   # the visible hole (after the 0.18 s hold) would be < bridge: hold the card to the next start
        events = []  # [start, end, k]
        for k, word in enumerate(card["words"]):
            ev_start = word["start_out"]
            ev_end = card["words"][k + 1]["start_out"] if k + 1 < len(card["words"]) else card_end
            if ev_end - ev_start < 0.03:  # too short to render: keep the previous word state up to this end (no hole)
                if events:
                    events[-1][1] = max(events[-1][1], ev_end)
                continue
            events.append([ev_start, ev_end, k])
        pop_s = int(options.get("caption_pop_scale", 95))
        pop_a = max(0, min(100, int(options.get("caption_pop_alpha", 70))))
        a_hex = "%02X" % round(255 * (100 - pop_a) / 100)
        import anim_presets as _AP
        _an = _AP.normalise({"caption": options.get("caption_anim")})["caption"]     # word / card in / card out presets (default = the pop this function always drew)
        _word_alpha, _word_pop = (None, None) if _an["word"] == "pop" else _AP.caption_word_tags(_an["word"])
        spk = card.get("speaker")
        spk_color = spk_cols[int(spk) % len(spk_cols)] if (spk_cols and spk is not None) else (spk_cols[0] if spk_cols else None)
        wcol = card.get("wcolor") or {}
        for ev_start, ev_end, k in events:
            parts = []
            outer_parts = []
            for j, w in enumerate(card["words"]):
                color = cap_hl if j in card.get("keywords", {card["keyword"]}) else cap_fill
                if j in wcol:
                    color = wcol[j]
                if j < k:
                    alpha = r"\alpha&H00&"
                elif j == k:
                    alpha = (r"\alpha&H" + a_hex + r"&\t(0,100,\alpha&H00&)") if _word_alpha is None else _word_alpha
                else:
                    alpha = r"\alpha&HFF&"
                pop = ((r"\fscx%d\fscy%d\t(0,100,\fscx100\fscy100)" % (pop_s, pop_s)) if _word_pop is None else _word_pop) if j == k else r"\fscx100\fscy100"
                if j == k and j in (card.get("kinetic") or {}):      # P3: kinetic_keyword replaces the normal pop of that word
                    pop = card["kinetic"][j]
                sep = ""
                if j:
                    sep = r"\N" if (wrapped and (j - 1) in breaks) else " "
                disp = (re.sub(r"[^\w?!'\-%+$.,]", "", str(w.get("raw", w["shown"])), flags=re.UNICODE).strip(".,") or w["shown"]) if as_spoken else w["shown"]
                parts.append(sep + "{" + alpha + r"\1c" + _v2_ass_color(color) + pop + "}"
                             + disp.replace("{", "(").replace("}", ")"))
                if outer_w and spk_color:
                    outer_parts.append(sep + "{" + alpha + r"\1c" + _v2_ass_color(spk_color) + pop + "}"
                                       + disp.replace("{", "(").replace("}", ")"))
            if outer_w and spk_color:     # comic look: thick outline in the speaker colour = a lower layer drawn with the wide border
                lines.append((ev_start, f"Dialogue: 0,{clock(ev_start)},{clock(ev_end)},Cap,,0,0,0,,"
                              + "{\\an5\\pos(540," + str(card_y) + ")\\fs" + str(size) + "\\bord" + str(int(cap_outline + outer_w))
                              + "\\3c" + _v2_ass_color(spk_color) + "}" + "".join(outer_parts)))
            _first, _last = ev_start == events[0][0], ev_end == events[-1][1]
            _card_tags = _AP.card_fade_tag(_an["in"], _an["out"], _first, _last) + _AP.card_shrink_tag(_an["out"], _last, int(round((ev_end - ev_start) * 1000)))
            lines.append((ev_start, f"Dialogue: 1,{clock(ev_start)},{clock(ev_end)},Cap,,0,0,0,,"
                          + "{\\an5\\pos(540," + str(card_y) + ")\\fs" + str(size) + _card_tags + "}" + "".join(parts)))
        if card.get("sub"):           # bilingual: translation as a smaller second line under the card, whole card duration
            sub_size = max(34, int(size * 0.52))
            n_lines = len(card.get("lines") or [0]) if card.get("lines") else 1
            sub_y = int(card_y + size * 1.12 * n_lines / 2 + sub_size * 0.80)
            sub_col = _v2_ass_color(spk_color) if (spk_color and outer_w) else _v2_ass_color(cap_hl)
            e0, e1 = events[0][0], events[-1][1]
            lines.append((e0, f"Dialogue: 2,{clock(e0)},{clock(e1)},Cap,,0,0,0,,"
                          + "{\\an5\\pos(540," + str(sub_y) + ")\\fs" + str(sub_size) + "\\bord" + str(max(4, int(cap_outline * 0.7)))
                          + "\\1c" + _v2_ass_color(cap_fill) + "\\fad(90,60)}" + card["sub"]))
    dest.write_text(header + "\n".join(l for _, l in sorted(lines, key=lambda x: x[0])) + "\n", encoding="utf-8")


def v2_write_srt(cards: list[dict], dest: Path) -> None:
    blocks = []
    for i, card in enumerate(cards, 1):
        text = " ".join(w["shown"] for w in card["words"])
        blocks.append(f"{i}\n{_stamp(card['words'][0]['start_out'])} --> {_stamp(card['words'][-1]['end_out'] + 0.15)}\n{text}")
    dest.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")


def teaser_opts(options: dict) -> dict | None:
    """The opening-teaser options of this render: the template's intro.teaser block, with `mute` forced on when the run was started with the
    'teaser tanpa suara' checkbox (env CLIPPER_TEASER_MUTE=1 set by POST /api/generate).  None when the render has no teaser block."""
    t = options.get("teaser") if isinstance(options.get("teaser"), dict) else None
    if t is not None and os.environ.get("CLIPPER_TEASER_MUTE") == "1":
        t = dict(t, mute=True)
    return t


def v2_make_hook_png(text: str, dest: Path, top: int | None = None, bottom: int | None = None, min_size: int = 52, panel: dict | None = None) -> dict:
    """Hook title, max 2 lines. `top`/`bottom` (px of the 1080x1920 frame) bound the text block; the font shrinks
    until the block fits. `panel` ({opacity, pad, radius}): a thin dark rounded panel behind the title (the zone behind it is busy / bright).
    Returns {top, bottom, size, lines, panel, text_bbox}."""
    from PIL import Image, ImageDraw, ImageFont
    words = text.upper().split()
    if len(words) >= 2:
        best = min(range(1, len(words)), key=lambda i: abs(len(" ".join(words[:i])) - len(" ".join(words[i:]))))
        lines = [" ".join(words[:best]), " ".join(words[best:])]
    else:
        lines = words
    top = 165 if top is None else int(top)
    pad = int(panel.get("pad", 26)) if panel else 0
    size = 112
    while size > min_size:
        font = ImageFont.truetype(str(_v2_font_path()), size)
        fits_w = max(font.getlength(l) for l in lines) <= (940 - 2 * pad)
        block = int(size * 1.12) * (len(lines) - 1) + int(size * 1.0) + 18 + 2 * pad  # incl. outline (+ panel padding)
        if fits_w and (bottom is None or top + block <= bottom):
            break
        size -= 4
    canvas = Image.new("RGBA", (1080, 1920), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    line_h = int(size * 1.12)
    ttop = top + pad
    if panel:
        wmax = max(font.getlength(l) for l in lines)
        x0, x1 = int((1080 - wmax) / 2 - pad - 9), int((1080 + wmax) / 2 + pad + 9)
        y1 = ttop + line_h * (len(lines) - 1) + int(size * 1.0) + 18 + pad
        draw.rounded_rectangle([max(8, x0), top, min(1072, x1), y1], radius=int(panel.get("radius", 30)),
                               fill=(0, 0, 0, int(255 * float(panel.get("opacity", 0.55)))))
    for i, line in enumerate(lines):
        w = font.getlength(line)
        draw.text(((1080 - w) / 2, ttop + i * line_h), line, font=font, fill=(255, 255, 255, 255),
                  stroke_width=9, stroke_fill=(0, 0, 0, 255))
    canvas.save(dest, optimize=True)
    bbox = canvas.getbbox() or (0, top, 1080, top)
    solid = canvas.getchannel("A").point(lambda v: 255 if v >= 250 else 0).getbbox() or bbox     # glyphs + outline only (the panel is translucent)
    return {"top": bbox[1], "bottom": bbox[3], "size": size, "lines": lines, "panel": bool(panel), "text_bbox": list(solid)}


def v2_make_sticker(emoji: str, outdir: Path, name: str, fps: int = 30, duration: float = 0.9, canvas_size: int = 440,
                    fade_in_frames: int = 3, image: Path | None = None, image_w: int = 330) -> Path:
    """PNG sequence with a pop animation; returns the ffmpeg input pattern."""
    from PIL import Image, ImageDraw, ImageFilter, ImageFont
    windows = Path(__import__("os").environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    if image is not None:    # ready-made sticker image (already has its own white outline): scale + soft shadow only
        glyph = Image.open(image).convert("RGBA")
        glyph = glyph.resize((image_w, round(image_w * glyph.height / glyph.width)), Image.Resampling.LANCZOS)
        pad = 24
        base = Image.new("RGBA", (glyph.width + pad * 2, glyph.height + pad * 2), (0, 0, 0, 0))
        base.alpha_composite(glyph, (pad, pad))
        sil = base.getchannel("A")
        shadow = Image.new("RGBA", base.size, (0, 0, 0, 120))
        shadow.putalpha(sil.filter(ImageFilter.GaussianBlur(7)).point(lambda v: int(v * 0.5)))
        sticker = Image.new("RGBA", (base.width + 20, base.height + 20), (0, 0, 0, 0))
        sticker.alpha_composite(shadow, (10, 16))
        sticker.alpha_composite(base, (10, 10))
    else:
        font = ImageFont.truetype(str(windows / "seguiemj.ttf"), 109)
        glyph = Image.new("RGBA", (180, 180), (0, 0, 0, 0))
        ImageDraw.Draw(glyph).text((20, 12), emoji, font=font, embedded_color=True)
        glyph = glyph.crop(glyph.getbbox())
        target = 250
        glyph = glyph.resize((target, round(target * glyph.height / glyph.width)), Image.Resampling.LANCZOS)
        pad = 26
        base = Image.new("RGBA", (glyph.width + pad * 2, glyph.height + pad * 2), (0, 0, 0, 0))
        base.alpha_composite(glyph, (pad, pad))
        sil = base.getchannel("A").filter(ImageFilter.MaxFilter(21)).filter(ImageFilter.GaussianBlur(1.2))
        white = Image.new("RGBA", base.size, (255, 255, 255, 255))
        white.putalpha(sil)
        shadow = Image.new("RGBA", base.size, (0, 0, 0, 120))
        shadow.putalpha(sil.filter(ImageFilter.GaussianBlur(7)).point(lambda v: int(v * 0.5)))
        sticker = Image.new("RGBA", (base.width + 20, base.height + 20), (0, 0, 0, 0))
        sticker.alpha_composite(shadow, (10, 16))
        sticker.alpha_composite(white, (10, 10))
        sticker.alpha_composite(base, (10, 10))
    count = max(2, round(duration * fps)) + 1   # last frame is at t = duration with alpha 0 (fades fully out, no pop-off)
    for i in range(count):
        t = i / fps
        if t < 0.14:
            s = 1.18 * (t / 0.14) ** 0.7
        elif t < 0.26:
            s = 1.18 - 0.18 * ((t - 0.14) / 0.12)
        else:
            s = 1.0 + 0.015 * math.sin((t - 0.26) * 14)
        alpha = min(1.0, (i + 1) / max(1, fade_in_frames))
        if t > duration - 0.14:
            k = max(0.0, (duration - t) / 0.14)
            alpha = min(alpha, k)
            s *= 0.85 + 0.15 * k
        angle = 7 * math.sin(t * 9) * math.exp(-3 * t)
        frame = sticker.resize((max(2, round(sticker.width * s)), max(2, round(sticker.height * s))), Image.Resampling.LANCZOS)
        frame = frame.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)
        canvas = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
        if alpha < 1.0:
            frame.putalpha(frame.getchannel("A").point(lambda v: int(v * alpha)))
        canvas.alpha_composite(frame, ((canvas_size - frame.width) // 2, (canvas_size - frame.height) // 2))
        canvas.save(outdir / f"{name}_{i:03d}.png")
    return outdir / f"{name}_%03d.png"


def v2_plan_stickers(cards: list[dict], laugh_out: list[float], options: dict, total: float) -> list[dict]:
    """Up to max_stickers emoji pops: laughter onsets, a question, and a key noun."""
    nouns = {"hotel": "\U0001F3E8", "viral": "\U0001F525", "tenar": "\U0001F31F", "setenar": "\U0001F31F",
             "lupa": "\U0001F914", "sumpah": "\U0001F64F", "salah": "\U0001F937"}
    picks = [{"t": t, "emoji": "\U0001F602", "prio": 3, "why": "laughter"} for t in laugh_out]
    for card in cards:
        for w in card["words"]:
            base = w["shown"].strip("?!").lower()
            if "?" in w["shown"]:
                picks.append({"t": w["start_out"], "emoji": "\u2753", "prio": 2, "why": "question:" + w["shown"]})
            if base in nouns:
                picks.append({"t": w["start_out"], "emoji": nouns[base], "prio": 2, "why": "noun:" + base})
    picks.sort(key=lambda p: (-p["prio"], p["t"]))
    chosen: list[dict] = []
    for p in picks:
        if len(chosen) >= int(options["max_stickers"]):
            break
        if p["t"] < 0.8 or p["t"] > total - 1.0:
            continue
        if any(abs(p["t"] - c["t"]) < 2.0 for c in chosen):
            continue
        chosen.append(p)
    chosen.sort(key=lambda p: p["t"])
    for i, p in enumerate(chosen):
        p["x"] = 880 if i % 2 == 0 else 200
        p["y"] = 1600
    return chosen


def v2_plan_zooms(cards: list[dict], punch_out: list[float], cut_times: list[float], options: dict, total: float) -> list[dict]:
    spacing = float(options["zoom_min_spacing"])
    candidates = [{"t": t, "why": "punchline", "prio": 2} for t in punch_out]
    for card in cards:
        marked = sorted(card.get("keywords", set())) or ([card["keyword"]] if card["keyword"] is not None else [])
        if marked:
            candidates.append({"t": card["words"][0]["start_out"], "why": "keyword:" + card["words"][marked[0]]["shown"], "prio": 1})
    candidates.sort(key=lambda c: (-c["prio"], c["t"]))
    chosen: list[dict] = []
    for c in candidates:
        if c["t"] < 0.3 or c["t"] > total - 0.9:
            continue
        if any(abs(c["t"] - k["t"]) < spacing for k in chosen):
            continue
        chosen.append(c)
    chosen.sort(key=lambda c: c["t"])
    for c in chosen:
        nxt = min((x for x in cut_times if x > c["t"] + 0.12), default=total)
        c["end"] = min(c["t"] + 1.15, nxt)
    return chosen


def _v2_zoom_expr(zooms: list[dict], amount: float, ease: bool = False, var: str = "it", t_off: float = 0.0) -> str:
    """Zoom factor as an ffmpeg expression of time `var` (+t_off = output time of the piece start).
    ease=True: smoothstep up/down (zero slope at both ends, no first-frame jump); False: legacy ease-out / linear."""
    if not zooms:
        return "1"
    T = f"({var}+{t_off:.4f})" if t_off else var
    terms = []
    for z in zooms:
        t0, end = z["t"], z["end"]
        up, hold_end = t0 + 0.3, min(t0 + 1.0, end)
        if ease:
            x = f"clip(({T}-{t0:.3f})/0.3,0,1)"
            y = f"clip(({T}-{hold_end:.3f})/{max(0.02, end - hold_end):.3f},0,1)"
            if z.get("hold"):   # calm rhythm: ease in, then hold the scale until the next real cut (no ease-back)
                terms.append(f"gte({T},{t0:.3f})*lt({T},{end:.3f})*({x}*{x}*(3-2*{x}))")
            else:
                terms.append(f"gte({T},{t0:.3f})*lt({T},{end:.3f})*({x}*{x}*(3-2*{x}))*(1-{y}*{y}*(3-2*{y}))")
            continue
        terms.append(
            f"gte({T},{t0:.3f})*lt({T},{up:.3f})*(1-pow(1-({T}-{t0:.3f})/0.3,2))"
            f"+gte({T},{up:.3f})*lt({T},{hold_end:.3f})"
            f"+gte({T},{hold_end:.3f})*lt({T},{end:.3f})*(1-({T}-{hold_end:.3f})/{max(0.02, end - hold_end):.3f})")
    return "1+" + "+".join(f"{float(z.get('amount', amount)):.3f}*({t})" for z, t in zip(zooms, terms))


V2_SFX_KINDS = {"pop", "swoosh", "whoosh", "soft_pop", "click", "impact", "ding", "sparkle", "tape_stop", "riser", "punch", "boing",
                "meme_laugh"}   # meme_laugh = user-supplied cat laugh (assets/sfx_user), opt-in, max 1 per clip
V2_IMAGE_STICKERS = {"cat_laugh": "cat_laugh_sticker.png"}


def _v4_sfx_kind_ok(kind: str) -> bool:
    """Old kinds, the vibe-pack roles (sfx_vibes.all_kinds()) and the vibe:<name> form."""
    if kind in V2_SFX_KINDS:
        return True
    if kind.startswith("vibe:"):
        return True
    try:
        import sfx_vibes
        return kind in set(sfx_vibes.all_kinds())
    except Exception:
        return False


def _sfx_role_needs_meme(kind: str) -> bool:
    """True when `kind` only exists in the unverified-meme pack (a clip that pins it switches the pack on)."""
    try:
        import sfx_vibes as V
        role = kind if kind in V.ROLE_INFO else _sfxlib.KIND_ROLE.get(_sfxlib.LEGACY_KIND.get(kind, kind), kind)
        return bool(V.entries(role=role, allow_meme=True)) and not V.entries(role=role, allow_meme=False)
    except Exception:  # noqa: BLE001
        return False


def _v_comedy(role: str) -> bool:
    try:
        import sfx_vibes as V
        return V.is_comedy(role)
    except Exception:  # noqa: BLE001
        return False


def _duck_expr(ducks: list[dict]) -> str:
    """ffmpeg volume expression (eval=frame): 1 - the strongest of the smooth duck windows (30 ms in, 120 ms out)."""
    terms = [f"clip(min((t-{d['t0']:.3f})/0.03,({d['t1']:.3f}-t)/0.12),0,1)*{1.0 - 10 ** (-float(d['db']) / 20.0):.4f}" for d in ducks]
    expr = terms[0]
    for t_ in terms[1:]:
        expr = f"max({expr},{t_})"
    return f"1-({expr})"


CL_JUDGE_MARGIN_DB = 0.15     # the closed loop wants the gate's lift requirement plus this
TITLE_RING_MARGIN = 0.4      # the pre-render ring check wants the gate's 4.5:1 plus this (the VFX zoom is not simulated)


def v6_title_zone_stats(source: Path, start: float, pieces: list, pf: list, info: dict, options: dict, out_starts: list[float], fps: int, out_total: float,
                        y0: int, y1: int, tight_k: float, tight_floor: int | None, n: int = 8, log: Callable[[str], None] = print,
                        ring_png: Path | None = None, times=None) -> dict:
    """How busy / bright is the output zone [y0, y1) (1080x1920 rows) where the persistent title will sit?  Samples n frames across the clip, maps each
    through the SAME crop window as the render (face pieces) or the blurred backdrop (wide pieces), and returns the mean Canny edge density,
    the contrast of white title text against the 85th-percentile background luminance, and a verdict.  Approximation: ignores the punch-in zoom."""
    import cv2
    import numpy as np
    edges, contrasts = [], []
    ring = None
    if ring_png is not None:          # P5 gate fix: judge the ring around the REAL title glyphs on the gate's own sample times (clip_qa.gate_title), not the whole zone
        ov = cv2.imread(str(ring_png), cv2.IMREAD_UNCHANGED)
        if ov is not None and ov.ndim == 3 and ov.shape[2] == 4 and ov.shape[:2] == (1920, 1080):
            solid = (ov[..., 3] >= 250).astype(np.uint8)
            kk = lambda r_: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_ + 1, 2 * r_ + 1))
            ring = ((cv2.dilate(solid, kk(26)) > 0) & ~(cv2.dilate(solid, kk(5)) > 0))[y0:y1]
            if not ring.any():
                ring = None
    for t in (list(times) if times is not None else np.linspace(0.5, max(0.6, out_total - 0.5), n)):
        i = max([k for k in range(len(pieces)) if out_starts[k] <= t + 1e-6] or [0])
        pa = pieces[i][0]
        ts = start + (pa + (float(t) - out_starts[i]) * fps) / fps
        r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{ts:.3f}", "-i", str(source), "-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "-"],
                           capture_output=True, timeout=60)
        fr = cv2.imdecode(np.frombuffer(r.stdout, np.uint8), cv2.IMREAD_COLOR) if r.stdout else None
        if fr is None:
            continue
        H, W = fr.shape[:2]
        face = pf[i]
        if face is not None:
            cw, ch, x0, yc = v2_crop_window(face, info, float(options["target_face_ratio"]), tighten=tight_k if pieces[i][3] else 1.0, tight_floor=tight_floor)
            sc = 1920.0 / ch
            ry0, ry1 = int(max(0, yc + y0 / sc)), int(min(H, yc + y1 / sc))
            rx0, rx1 = int(max(0, x0)), int(min(W, x0 + cw))
            if ry1 - ry0 < 8 or rx1 - rx0 < 8:
                continue
            zone = cv2.resize(fr[ry0:ry1, rx0:rx1], (1080, y1 - y0), interpolation=cv2.INTER_AREA)
        else:                                     # wide piece: the title sits on the blurred backdrop
            k = max(1080.0 / W, 1920.0 / H)
            big = cv2.resize(fr, (int(W * k) + 1, int(H * k) + 1), interpolation=cv2.INTER_AREA)
            ox, oy = (big.shape[1] - 1080) // 2, (big.shape[0] - 1920) // 2
            zone = cv2.GaussianBlur(big[oy:oy + 1920, ox:ox + 1080], (0, 0), 28)[y0:y1]
        g = cv2.cvtColor(cv2.resize(zone, (540, max(8, (y1 - y0) // 2)), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        edges.append(float((cv2.Canny(g, 60, 160) > 0).mean()))
        lin = np.where(zone / 255.0 <= 0.04045, zone / 255.0 / 12.92, ((zone / 255.0 + 0.055) / 1.055) ** 2.4)
        lum = 0.2126 * lin[..., 2] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 0]
        contrasts.append(float(1.05 / (np.percentile(lum[ring] if ring is not None else lum, 85) + 0.05)))
    if not edges:
        return {"n": 0, "busy": False, "why": "no sample frames"}
    thr = float((options.get("hook_panel") or {}).get("edge_thr", 0.10))
    mc = float((options.get("hook_panel") or {}).get("min_contrast", 4.5))
    e_mean, c_min = float(np.mean(edges)), float(np.min(contrasts))
    why = []
    if e_mean >= thr:
        why.append(f"edge density {e_mean:.3f} >= {thr}")
    if c_min < mc:
        why.append(f"contrast {c_min:.2f} < {mc}")
    return {"n": len(edges), "edge_mean": round(e_mean, 4), "edge_max": round(float(np.max(edges)), 4), "contrast_min": round(c_min, 2),
            "contrast_median": round(float(np.median(contrasts)), 2), "busy": bool(why), "why": "; ".join(why)}


def _opening_of(edit_plan):
    """plan["opening"] (the director's opening record: first sentence, start, words cut before the start; DESIGN_P1 4.2) for the render meta, None when the plan has none.
    The hook QA gates read it from <slug>-meta.json (a clip rendered before it existed has no `opening` and the gates skip)."""
    try:
        p = json.loads(edit_plan) if isinstance(edit_plan, str) else edit_plan
        o = p.get("opening") if isinstance(p, dict) else None
        return o if isinstance(o, dict) else None
    except Exception:  # noqa: BLE001
        return None


def v6_closed_loop_mix(nosfx_master: Path, sfx_stem: Path, report: dict, ducks: list[dict], outdir: Path, slug: str, t_i: float, t_tp: float,
                       fade_start: float, end_fade: float, limiter: str, log: Callable[[str], None] = print, max_iter: int = 3, max_lift: float = 6.0, max_boost_db: float = 3.0,
                       min_lift_db: float | None = None) -> dict | None:
    """P0.3 / P0.4: make the SFX actually audible AFTER the final loudness chain.  The final chain (gain to the loudness target + fade + peak limiter) lowers
    the peaks of dialogue + SFX together, so a level that looked fine in the stem can lift its window by only 1-2 dB in the end.  Here the audio (only the
    audio: seconds, no video) is mixed again from its parts -- raw dialogue (nosfx master), the ducked dialogue, the SFX stem -- and measured the way the QA gate
    does (K-weighted window of the event: final vs. the same chain without SFX).  Events outside the RANGE (loudness_tools.judge_event: over speech lift 1.5..6 dB and not louder than the dialogue; in a gap -30 LUFS up to the average speech level) are
    corrected: too quiet = +gain but never more than +3 dB in total and never past (dialogue level - 2 LU), too loud = -gain; the mix is repeated at most `max_iter` times.  A NON-pinned event that still cannot be heard (typically a whoosh under loud speech)
    is removed from the mix and logged; a pinned one is never removed (KUALITAS: unless `min_lift_db` is given: then ANY event, pinned or not, whose final-vs-no-SFX lift is under it is removed, a
    user's own SFX excepted: the K0 gate sfx.audible, +1.5 dB).
    One fixed linear gain is used (not loudnorm, which silently switches to a dynamic mode when the peaks do not fit, and then the file and its no-SFX twin get different gains).
    Returns {mix, nosfx, rows, iterations, boosts, removed, kept} or None when it cannot run."""
    import numpy as np
    import soundfile as sf
    import loudness_tools as LT
    sr = SAMPLE_RATE
    events = list(report.get("events") or [])
    if not events or not nosfx_master.is_file() or not sfx_stem.is_file():
        return None
    dlg, _ = sf.read(str(nosfx_master), dtype="float64", always_2d=True)
    stem, _ = sf.read(str(sfx_stem), dtype="float64", always_2d=True)
    n = min(len(dlg), len(stem))
    dlg, stem = dlg[:n], stem[:n]
    tt = np.arange(n) / sr
    g = np.ones(n)
    for d in ducks or []:                      # the same smooth duck as the ffmpeg expression in the graph
        amt = 1.0 - 10 ** (-float(d["db"]) / 20.0)
        g = np.minimum(g, 1.0 - np.clip(np.minimum((tt - d["t0"]) / 0.03, (d["t1"] - tt) / 0.12), 0.0, 1.0) * amt)
    ducked = dlg * g[:, None]
    ceil_ = 10 ** (-1.5 / 20)
    tmp_mix = outdir / f"{slug}-mix-tmp.wav"
    final_mix = outdir / f"{slug}-mix-final.wav"
    nosfx_final = outdir / f"{slug}-nosfx.wav"

    def span(e):
        return int(max(0, e["t"] - 0.01) * sr), int(min(n, (e["t"] + float(e.get("dur_s", 0.5)) + 0.2) * sr))

    ctx: dict = {}

    def one_pass(evs, boosts):
        s2 = stem.copy()
        for e, b in zip(evs, boosts):
            if b != 0:
                a0, a1 = span(e)
                if a1 - a0 < 16:
                    continue
                ramp = np.ones(a1 - a0)
                k = min(len(ramp) // 2, int(0.01 * sr))
                if k > 1:
                    ramp[:k] = np.linspace(0, 1, k)
                    ramp[-k:] = np.linspace(1, 0, k)
                s2[a0:a1] *= (1.0 + (10 ** (b / 20.0) - 1.0) * ramp)[:, None]
                if b > 0:
                    s2[a0:a1] = ceil_ * np.tanh(s2[a0:a1] / ceil_)         # soft limit: a boosted event keeps its peaks under -1.5 dBFS
        sf.write(str(tmp_mix), ducked + s2, sr, subtype="FLOAT")
        lm = v4_measure_loudness(tmp_mix, t_i, t_tp)
        gain = (t_i - float(lm["input_i"])) if lm and lm.get("input_i") not in (None, float("-inf")) else 0.0
        for _k in range(3):
            af = f"volume={gain:.3f}dB,afade=t=out:st={fade_start:.3f}:d={end_fade:.3f},{limiter}"
            _run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(tmp_mix), "-af", af, "-c:a", "pcm_s24le", "-ar", str(sr), str(final_mix)], cwd=outdir)
            got = v4_measure_loudness(final_mix, t_i, t_tp)
            if not got or abs(float(got["input_i"]) - t_i) <= 0.25:        # the limiter shaves the peaks, so integrate again until the result sits on the target
                break
            gain += t_i - float(got["input_i"])
        _run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(nosfx_master), "-af", af, "-c:a", "pcm_s24le", "-ar", str(sr), str(nosfx_final)], cwd=outdir)
        fa, _ = sf.read(str(final_mix), dtype="float64", always_2d=True)
        fb, _ = sf.read(str(nosfx_final), dtype="float64", always_2d=True)
        ca, cb = LT.power_cumsum(LT.kweight(fa)), LT.power_cumsum(LT.kweight(fb))
        speech_ref = LT.speech_reference_lufs(fb)
        ctx.update(cb=cb, speech_ref=speech_ref, dur=len(fb) / sr)            # kept for the relocation of an event that stays inaudible
        rows = []
        for e, b in zip(evs, boosts):
            aud_ = {}
            if min_lift_db is not None:       # KUALITAS WP5: the energy check of sfx_library.audible_filter on the real final mix vs its no-SFX twin (non-pinned and inaudible = dropped)
                _k_, _d_ = _sfxlib.audible_filter([{"t": float(e["t"]), "pinned": bool(e.get("pinned"))}], fa, fb, sr=sr, min_lift_db=float(min_lift_db))
                r0_ = (_k_ or _d_)[0]
                aud_ = {"audible": bool(r0_["audible"]), "audible_lift_db": r0_["audible_lift_db"], "audible_status": r0_["status"],
                        "audible_why": r0_.get("reject_detail") or r0_.get("audible_why") or ""}
            win = float(e.get("win_s") or min(0.8, max(0.25, float(e.get("dur_s", 0.4)))))
            m = LT.event_metrics(ca, cb, e["t"], win)
            req = float(e.get("req_diff_db") or 1.5)
            status, gap = LT.judge_event(m, speech_ref, req + CL_JUDGE_MARGIN_DB, max_lift)     # P5: a lift of exactly 1.5 dB here measured 1.49 in the QA gate after the last removal changed the loudness gain
            rows.append({"t": e["t"], "lift_db": round(m["lift"], 1), "req_db": req, "boost_db": round(b, 1), "pinned": bool(e.get("pinned")), "status": status, "gap": gap,
                         "lufs": round(m["lf"], 1), "sfx_lu": round(m["sfx_lu"], 1), "dlg_lu": round(m["lb"], 1), "speech_ref": round(speech_ref, 1),
                         "rel_lu": round(m["sfx_lu"] - m["lb"], 1) if not gap else round(m["lf"] - speech_ref, 1), **aud_})
        return rows

    boosts = [0.0] * len(events)
    rows: list[dict] = []
    it = 0
    for it in range(max_iter + 1):
        rows = one_pass(events, boosts)
        todo = []
        for i, r in enumerate(rows):
            e = events[i]
            room = (float(e.get("base_lu", -23.0)) - 0.5) - (float(e.get("sfx_lu", -30.0)) + boosts[i])      # never past (dialogue level - 0.5 LU): the gate allows +0.5 LU above the dialogue
            if r["status"] == "low" and boosts[i] < max_boost_db and room > 0.2:
                need = (r["req_db"] + 0.3 - r["lift_db"]) if not r["gap"] else (LT.gap_floor(r["speech_ref"]) + 1.5 - r["lufs"])
                todo.append((i, min(max(need, 0.5), max_boost_db - boosts[i], room)))
            elif r["status"] == "high":
                over = max(r["lift_db"] - max_lift, r["rel_lu"] - LT.OVER_SPEECH_MAX_REL_LU) if not r["gap"] else (r["lufs"] - r["speech_ref"])
                todo.append((i, -max(1.0, min(over + 0.5, 9.0 + boosts[i]))))
        log(f"closed-loop mix pass {it}: lifts {[r['lift_db'] for r in rows]} status {[r['status'] for r in rows]}, {len(todo)} to adjust")
        if not todo or it == max_iter:
            break
        for i, d in todo:
            boosts[i] = max(-9.0, min(max_boost_db, boosts[i] + d))
    removed: list[dict] = []
    relocated: list[dict] = []
    gone = [i for i, r in enumerate(rows) if r["status"] == "low" and not r["pinned"]]
    if gone and ctx.get("cb") is not None:     # P2 (B): before dropping an inaudible event try a real dialogue gap near it (|shift| <= 1.2 s, <= 0.15 s when tied to a cut / VFX), one move per event
        import sfx_mix as _SMix
        import sfx_vibes as _Vib
        pol_ = _Vib.resolve_policy(report.get("policy"))

        def _try_slots(i, slots, over_speech):
            """Move event i to the first of `slots` (<= 3) that makes it audible and improves the pass.  Gap slots use the gap level rule, over-speech slots the
            over-speech rule (dialogue window + level_lu, never above -2 LU under it so the lift lands inside the gate's 1.5 - 6 dB).  True when moved."""
            nonlocal rows
            e = events[i]
            a0, a1 = span(e)
            seg = stem[a0:a1].copy()
            cat = e.get("category") or "whoosh"
            ok_before = sum(1 for r in rows if r["status"] == "ok")
            for _cost, s_new, lb_, win_ in slots[:3]:
                stem_keep, t_old, boost_old = stem.copy(), float(e["t"]), boosts[i]
                body = seg[int(0.01 * sr):]
                if over_speech:
                    want = float(lb_) + min(float(pol_["level_lu"][cat]), -3.5)
                else:
                    want = float(ctx["speech_ref"]) + float(pol_["level_gap_lu"][cat])
                g_db = want - LT.window_lufs_of(body, win_, sr)
                g_db = min(g_db, -1.5 - 20 * float(np.log10(np.abs(seg).max() + 1e-9)))
                stem[a0:a1] = 0.0
                b0 = int(max(0.0, s_new - 0.01) * sr)
                b1 = min(n, b0 + len(seg))
                stem[b0:b1] += (seg * 10 ** (g_db / 20.0))[: b1 - b0]
                e["t"], boosts[i] = round(s_new, 3), 0.0
                rows_try = one_pass(events, boosts)
                if rows_try[i]["status"] == "ok" and sum(1 for r in rows_try if r["status"] == "ok") >= ok_before + 1:
                    stage = "closed_loop_speech" if over_speech else "closed_loop"
                    e["relocated_from"], e["relocated_by_s"], e["relocate_stage"] = round(t_old, 3), round(s_new - t_old, 3), stage
                    e["base_lu"], e["sfx_lu"] = round(float(lb_) if over_speech else float(ctx["speech_ref"]), 1), round(want, 1)
                    rows = rows_try
                    relocated.append({"t": e["t"], "role": e.get("role"), "relocated_from": e["relocated_from"], "relocated_by_s": e["relocated_by_s"], "relocate_stage": stage})
                    log(f"closed-loop mix: {e.get('role')} {t_old:.2f} -> {s_new:.2f} s ({'quietest dialogue window' if over_speech else 'dialogue gap'}), lift {rows[i]['lift_db']} dB, {rows[i]['lufs']} LUFS")
                    return True
                log(f"closed-loop mix: {e.get('role')} -> {s_new:.2f} s tried ({'quietest window' if over_speech else 'gap'}): lift {rows_try[i]['lift_db']} dB, status {rows_try[i]['status']}")
                stem[:] = stem_keep
                e["t"], boosts[i] = t_old, boost_old
            return False

        def _try_variants(i):
            """Swap an inaudible NON-comedy event (whoosh / ambient) for another recording of the same role at the same time: the final chain's peak limiter eats
            the short, spiky recordings (high crest), so the candidates are tried flattest first (<= 4, deterministic).  True when swapped and audible."""
            nonlocal rows
            e = events[i]
            role, cat = e.get("role"), e.get("category") or "whoosh"
            if not role or e.get("pinned") or _Vib.is_comedy(role):
                return False
            import sfx_library as _SL
            bank = _SL.load_real_bank()
            cands = []
            for name_, x_ in (bank.get(role) or []):
                if name_ == e.get("variant"):
                    continue
                xm = np.asarray(x_, dtype=np.float64)
                xm = xm.mean(axis=1) if xm.ndim > 1 else xm
                if len(xm) < int(0.05 * sr):
                    continue
                w_ = min(0.8, max(0.25, len(xm) / sr))
                cands.append((20 * float(np.log10(np.abs(xm).max() + 1e-9)) - LT.window_lufs_of(xm, w_, sr), name_, xm))
            cands.sort(key=lambda c: (c[0], c[1]))
            ok_before = sum(1 for r in rows if r["status"] == "ok")
            a0, a1 = span(e)
            old_seg = stem[a0:a1].copy()
            keep = {k_: e.get(k_) for k_ in ("variant", "dur_s", "win_s", "base_lu", "sfx_lu")}
            for _crest, name_, xm in cands[:4]:
                win_ = min(0.8, max(0.25, len(xm) / sr))
                lb_ = LT.window_lufs(ctx["cb"], float(e["t"]), float(e["t"]) + win_, sr)
                gap_ = lb_ < float(ctx["speech_ref"]) - 15.0
                want = (float(ctx["speech_ref"]) + float(pol_["level_gap_lu"][cat])) if gap_ else float(lb_) + min(float(pol_["level_lu"][cat]), -3.5)
                body = xm[int(0.01 * sr):]
                g_db = min(want - LT.window_lufs_of(body, win_, sr), -1.5 - 20 * float(np.log10(np.abs(xm).max() + 1e-9)))
                new = np.repeat((xm * 10 ** (g_db / 20.0))[:, None], 2, axis=1)
                stem_keep = stem.copy()
                stem[a0:a1] = 0.0
                b0 = int(max(0.0, float(e["t"]) - 0.01) * sr)
                b1 = min(n, b0 + len(new))
                stem[b0:b1] += new[: b1 - b0]
                e["variant"], e["dur_s"], e["win_s"] = name_, round(len(xm) / sr, 3), round(win_, 2)
                e["base_lu"], e["sfx_lu"] = round(float(lb_) if not gap_ else float(ctx["speech_ref"]), 1), round(want, 1)
                boost_old = boosts[i]
                boosts[i] = 0.0
                rows_try = one_pass(events, boosts)
                if rows_try[i]["status"] == "ok" and sum(1 for r in rows_try if r["status"] == "ok") >= ok_before + 1:
                    e["repicked_from"] = keep["variant"]
                    e["relocate_stage"] = "closed_loop_variant"
                    rows = rows_try
                    relocated.append({"t": e["t"], "role": role, "relocated_from": e["t"], "relocated_by_s": 0.0, "relocate_stage": "closed_loop_variant"})
                    log(f"closed-loop mix: {role} {keep['variant']} -> {name_} (flatter recording), lift {rows[i]['lift_db']} dB, {rows[i]['lufs']} LUFS")
                    return True
                log(f"closed-loop mix: {role} variant {name_} tried: lift {rows_try[i]['lift_db']} dB, status {rows_try[i]['status']}")
                stem[:] = stem_keep
                for k_, v_ in keep.items():
                    e[k_] = v_
                boosts[i] = boost_old
            rows = one_pass(events, boosts)
            return False

        for i in list(gone):
            e = events[i]
            a0, a1 = span(e)
            if a1 - a0 < 64:
                continue
            paired = bool(e.get("pair"))
            tied = e.get("kind") in ("zoom", "cut") or paired
            cat = e.get("category") or "whoosh"
            others = [{"t": o["t"], "role": o["role"]} for j, o in enumerate(events) if j != i]
            args = (float(e["t"]), float(e.get("dur_s", 0.4)), ctx["cb"], ctx["speech_ref"], others, cat, pol_, float(ctx["dur"]))
            slots = _SMix.relocate_slots(*args, max_shift=_SMix.TIED_MAX_SHIFT_S if tied else None)
            moved = _try_slots(i, slots, False)
            if not moved:
                if slots:
                    rows = one_pass(events, boosts)
                moved = _try_variants(i)
            if not moved:
                # No usable gap (dense monologue): the quietest dialogue windows nearby.  A VFX-paired event stays within 0.15 s, a plan zoom / cut sound
                # without a paired VFX item within 0.6 s, the rest within 1.2 s.  Pinned events never get here.
                ms = _SMix.TIED_MAX_SHIFT_S if paired else (_SMix.SOFT_TIED_MAX_SHIFT_S if tied else None)
                sp = _SMix.speech_slots(*args, max_shift=ms)
                if sp and _try_slots(i, sp, True):
                    moved = True
                elif sp:
                    rows = one_pass(events, boosts)
        gone = [i for i, r in enumerate(rows) if r["status"] == "low" and not r["pinned"]]
    for round_ in range(3):
        # KUALITAS (K0 gate sfx.audible): whatever the status, an SFX whose window is not at least `min_lift_db` louder in the final mix than in its no-SFX twin is not heard:
        # it goes, pinned or not (the atfa bonk measured 0 dB and was kept as "ok"), unless the user placed it himself.
        weak = ([i for i, r in enumerate(rows) if i not in gone and str(events[i].get("src") or "") != "user"
                 and (float(r["lift_db"]) + 1e-9 < float(min_lift_db) or (not r["pinned"] and r.get("audible") is False))]
                if min_lift_db is not None else [])
        todo = list(gone) + weak
        if not todo:
            break
        for i in todo:
            a0, a1 = span(events[i])
            stem[a0:a1] = 0.0
            if i in weak:
                removed.append({**events[i], "why": (f"not audible: mix-final minus no-SFX = {rows[i]['lift_db']} dB < {min_lift_db:g} dB around the event (gate sfx.audible), removed"
                                                     if float(rows[i]["lift_db"]) + 1e-9 < float(min_lift_db) else f"not audible (audible_filter): {rows[i].get('audible_why')}; removed"),
                                "audible_lift_db": rows[i].get("audible_lift_db")})
            else:                                  # inaudible even with +9 dB: it only adds clutter, take it out of the mix (never a pinned one)
                removed.append({**events[i], "why": f"inaudible after the final loudness chain (lift {rows[i]['lift_db']} dB, {rows[i]['lufs']} LUFS, boost +{boosts[i]:.1f} dB, cap {max_boost_db} dB): removed"})
        drop_set = set(todo)
        events = [e for i, e in enumerate(events) if i not in drop_set]
        boosts = [b for i, b in enumerate(boosts) if i not in drop_set]
        rows = one_pass(events, boosts)
        gone = []
        log(f"closed-loop mix: removed {[(r['t'], r['role']) for r in removed]}; final lifts {[r['lift_db'] for r in rows]}")
    try:
        tmp_mix.unlink()
    except OSError:
        pass
    return {"mix": final_mix, "nosfx": nosfx_final, "rows": rows, "iterations": it + 1, "boosts": boosts, "removed": removed, "kept": events, "relocated": relocated}


def v6_tighten_stretched_words(words: list[dict], db: list[float], log: Callable[[str], None] = print, hop: float = 0.02) -> list[dict]:
    """Whisper sometimes stretches one word over a silent stretch ('satanik' 1.2 s, 'Legend' 1 s), which hides the pause from the jump-cut planner and leaves 1.8 s of
    dead air at the start of the Balmond clip.  A word longer than 0.7 s is shrunk to its voiced part (frames within 24 dB of the word's peak, +-0.04 s); only the
    word times change (the audio is untouched), so the silent stretch becomes a normal gap that the pause cutter and the action check handle."""
    out = []
    n = len(db)
    changed = []
    for w in words:
        s0, e0 = float(w["start"]), float(w["end"])
        if str(w.get("text", "")).startswith("[") or e0 - s0 <= 0.7 or n == 0:
            out.append(w)
            continue
        a, b = max(0, int(s0 / hop)), min(n, int(e0 / hop) + 1)
        seg = db[a:b]
        if len(seg) < 10:
            out.append(w)
            continue
        thr = max(seg) - 24.0
        voiced = [i for i, v in enumerate(seg) if v > thr]
        ns, ne = max(s0, (a + voiced[0]) * hop - 0.04), min(e0, (a + voiced[-1] + 1) * hop + 0.04)
        if ne - ns < (e0 - s0) - 0.25:
            changed.append((w.get("text"), round(s0, 2), round(e0, 2), round(ns, 2), round(ne, 2)))
            w = dict(w, start=round(ns, 3), end=round(ne, 3))
        out.append(w)
    if changed:
        log(f"stretched words tightened to their voiced part: {changed}")
    return out


def v2_load_plan(edit_plan) -> dict:
    """Accept a dict, a JSON string or a path to a JSON file. Never raises."""
    try:
        if isinstance(edit_plan, (str, Path)):
            text = str(edit_plan)
            edit_plan = json.loads(text) if text.lstrip().startswith("{") else json.loads(Path(text).read_text(encoding="utf-8"))
        return edit_plan if isinstance(edit_plan, dict) else {}
    except Exception:
        return {}


def v2_validate_plan(plan, source_start: float, full: float, log: Callable[[str], None] = print) -> dict:
    """Clamp an LLM edit plan into the candidate range and convert source seconds -> clip-relative seconds.

    Only keys that survive validation are returned; everything else falls back to the heuristics."""
    plan = v2_load_plan(plan)
    out: dict = {}

    def num(value, default=None):
        try:
            v = float(value)
            return v if math.isfinite(v) else default
        except (TypeError, ValueError):
            return default

    def rel(t):
        t = num(t)
        if t is None:
            return None
        t -= source_start
        return t if -0.01 <= t <= full + 0.01 else None

    def items(key):
        value = plan.get(key)
        return [i for i in value if isinstance(i, dict)] if isinstance(value, list) else None

    hook = plan.get("hook_title")
    if isinstance(hook, str) and hook.strip():
        out["hook_title"] = " ".join(hook.upper().split()[:6])
    s0, e0 = num(plan.get("start_s")), num(plan.get("end_s"))
    if s0 is not None and 0 <= s0 - source_start < full - 1.0:
        out["begin"] = max(0.0, s0 - source_start)
    if e0 is not None and 1.0 < e0 - source_start <= full + 0.01:
        out["end_punch"] = min(full, e0 - source_start)
    if "begin" in out and "end_punch" in out and out["end_punch"] - out["begin"] < 4.0:
        out.pop("begin")
        out.pop("end_punch")
    en_ = plan.get("ending")
    if isinstance(en_, dict) and en_.get("end_s") is not None:
        ee = num(en_.get("end_s"))
        if ee is not None and 1.0 < ee - source_start <= full + 0.01:
            out["ending"] = {"end_rel": ee - source_start, "complete": bool(en_.get("complete")), "why": str(en_.get("why", ""))[:240],
                             "mode": str(en_.get("mode", "semantic"))[:16]}
            le_ = num(en_.get("laugh_end_s"))
            if le_ is not None and 0 < le_ - source_start <= full + 0.01:
                out["ending"]["laugh_end_rel"] = le_ - source_start
    cold = plan.get("cold_open")
    if isinstance(cold, dict):
        a, b = rel(cold.get("from_s")), rel(cold.get("to_s"))
        if a is not None and b is not None and 0.4 <= b - a <= 3.0:
            out["cold_open"] = (max(0.0, a), min(full, b))
    tz_ = plan.get("teaser")
    if isinstance(tz_, dict):                                     # opening teaser (intro.mode teaser): muted flash of the hook scene, 1.5-4 s
        a, b = rel(tz_.get("from_s")), rel(tz_.get("to_s"))
        if a is not None and b is not None and 1.5 <= b - a <= 4.0:
            out["teaser"] = (max(0.0, a), min(full, b))
    oh_ = plan.get("opening_hook")
    if isinstance(oh_, str) and oh_.strip():
        out["opening_hook"] = " ".join(oh_.upper().split()[:14])
    if isinstance(plan.get("opening_emph"), list):
        out["opening_emph"] = [str(x).upper() for x in plan["opening_emph"] if str(x).strip()][:4]
    kws = plan.get("highlight_keywords")
    if isinstance(kws, list):
        keyset = set()
        for k in kws:  # multi-word keyword: highlight its content words (stopwords like "paling", "lu" are skipped)
            toks = [re.sub(r"[^\w]", "", t, flags=re.UNICODE).lower() for t in str(k).split()]
            toks = [t for t in toks if t]
            if len(toks) > 1:
                toks = [t for t in toks if t not in _ID_STOP] or toks
            keyset.update(toks)
        out["keywords"] = keyset - {""}
    zoom_items = items("zoom_points")
    if zoom_items is not None:
        zs = []
        for item in sorted(zoom_items, key=lambda i: num(i.get("t"), 0.0)):
            t = rel(item.get("t"))
            if t is None:
                continue
            strength = num(item.get("strength"), 1.12) or 1.12
            # accept both a multiplier (1.12) and the additive form ai_director writes (0.12)
            amount = max(0.04, min(0.25, strength if strength < 1.0 else strength - 1.0))
            if all(abs(t - z["t"]) >= 2.4 for z in zs):
                zs.append({"t": max(0.0, t), "amount": amount, "why": "plan"})
        out["zoom_points"] = zs
    sticker_items = items("stickers")
    if sticker_items is not None:
        ss = []
        for item in sorted(sticker_items, key=lambda i: num(i.get("t"), 0.0)):
            t = rel(item.get("t"))
            img_val = str(item.get("image") or "").strip()
            png = ""
            if img_val and img_val not in V2_IMAGE_STICKERS and Path(img_val).is_file():
                emoji, png = "img", img_val                 # generated sticker image (transparent PNG)
            elif item.get("gen"):
                continue                                    # an unresolved {"gen": ..} item: no generator result = no sticker (never an emoji)
            else:
                emoji = str(item.get("emoji") or img_val or "").strip()
            is_img = emoji in V2_IMAGE_STICKERS
            if is_img and any(x["emoji"] in V2_IMAGE_STICKERS for x in ss):
                continue          # max one image (meme) sticker per clip
            if t is None or not emoji or (len(emoji) > 8 and not is_img) or len(ss) >= 10 or any(abs(t - x["t"]) < 1.2 for x in ss):
                continue
            side = str(item.get("side", "")).lower()
            ss.append({"t": max(0.0, t), "emoji": emoji, "dur": max(0.5, min(1.4, num(item.get("dur"), 0.9) or 0.9)),
                       "side": side if side in ("left", "right") else "", "why": "plan", **({"_png": png} if png else {})})
        out["stickers"] = ss
    sfx_items = items("sfx")
    if sfx_items is not None:
        def _sfx_extra(i):
            """KUALITAS: what an SFX needs to be justified survives validation (id, src, beat, justify with its trigger word in SOURCE seconds, t_src)."""
            ex = {"t_src": num(i.get("t"))}
            for k_ in ("id", "src", "beat_id", "category"):
                if i.get(k_) not in (None, ""):
                    ex[k_] = str(i[k_])
            if isinstance(i.get("justify"), dict):
                ex["justify"] = json.loads(json.dumps(i["justify"], default=str))
            beat_ = (i.get("justify") or {}).get("beat_role") if isinstance(i.get("justify"), dict) else None
            if beat_:
                ex["beat_role"] = str(beat_)
            if num(i.get("rank")) is not None:
                ex["rank"] = num(i.get("rank"))
            return ex
        sfx_list = [{"t": max(0.0, rel(i.get("t"))), "kind": str(i.get("kind", "")).lower(),
                     "variant": str(i.get("variant", "short")).lower(), **({"pinned": True} if i.get("pinned") else {}), **_sfx_extra(i)} for i in sfx_items
                    if rel(i.get("t")) is not None and _v4_sfx_kind_ok(str(i.get("kind", "")).lower())]
        rejected_ = []
        for i in sfx_items:
            why_ = "di luar rentang klip (awal / akhir klip bergeser)" if rel(i.get("t")) is None else (None if _v4_sfx_kind_ok(str(i.get("kind", "")).lower()) else "jenis SFX tidak dikenal")
            if why_:
                rejected_.append({"anchor": i.get("t"), "kind": i.get("kind"), "why": why_, "pinned": bool(i.get("pinned")), "stage": "plan"})
        if rejected_:
            out["sfx_rejected"] = rejected_
            log(f"WARNING {len(rejected_)} SFX of the plan cannot be placed: {[(r_['anchor'], r_['kind'], r_['why']) for r_ in rejected_]}")
        lost_ = [i for i in sfx_items if i.get("pinned") and (rel(i.get("t")) is None or not _v4_sfx_kind_ok(str(i.get("kind", "")).lower()))]
        if lost_:
            log(f"WARNING pinned sfx rejected (outside the clip or unknown kind): {[(i.get('t'), i.get('kind')) for i in lost_]}")
            out["pinned_rejected"] = [{"t": i.get("t"), "kind": i.get("kind")} for i in lost_]
        memes = [x for x in sfx_list if x["kind"] == "meme_laugh"][:1]
        plain = [x for x in sfx_list if x["kind"] != "meme_laugh"]
        pin_ = [x for x in plain if x.get("pinned")]
        out["sfx"] = sorted(pin_ + [x for x in plain if not x.get("pinned")][:max(0, 16 - len(pin_))] + memes, key=lambda x: x["t"])   # pinned events never fall off the cap
    beat_items = items("beats")
    if beat_items is not None:                                        # P3: the beat sheet (source seconds -> clip seconds), nothing dropped silently
        try:
            from vfx.select import BEAT_ROLES as _BR
        except Exception:  # noqa: BLE001
            _BR = ("hook", "setup", "build", "reveal", "punchline", "final_punchline", "kaget", "canggung", "fail", "emosional", "transisi")
        bs_, brej_ = [], []
        for i_, b_ in enumerate(beat_items):
            t_, e_ = rel(b_.get("t")), rel(b_.get("end"))
            role_ = str(b_.get("role", "")).lower()
            if t_ is None or e_ is None or e_ <= t_ or role_ not in _BR:
                brej_.append({"t": b_.get("t"), "role": role_, "why": "di luar rentang klip / peran tidak dikenal"})
                continue
            bs_.append({"id": str(b_.get("id") or f"b{i_}"), "t": max(0.0, t_), "end": e_, "role": role_, "intensity": int(max(1, min(3, num(b_.get("intensity"), 2) or 2))),
                        "words": str(b_.get("words") or "")[:200], "speaker": b_.get("speaker"),
                        **{k_: b_[k_] for k_ in ("intent", "laugh_after", "trigger_quote", "sfx_reason") if b_.get(k_) not in (None, "")}})      # KUALITAS: the director's reading of the beat
        out["beats"] = bs_
        if brej_:
            out["beats_rejected"] = brej_
            log(f"WARNING {len(brej_)} beats of the plan cannot be used: {brej_}")
    vfx_items = items("vfx")
    if vfx_items is not None:                                         # P3: {"t","preset","intensity","beat_role","beat_id"?,"dur"?,"pinned"?,"params"?}
        try:
            from vfx import presets as _vpr
        except Exception:  # noqa: BLE001
            _vpr = None
        vs_, vrej_ = [], []
        for i_ in vfx_items:
            pid_ = str(i_.get("preset", "")).strip().lower()
            if _vpr is not None:
                pid_ = _vpr.canonical(pid_)
            t_ = rel(i_.get("t"))
            why_ = "di luar rentang klip (awal / akhir klip bergeser)" if t_ is None else (None if (_vpr is None or _vpr.get(pid_) is not None) else "preset VFX tidak dikenal")
            if why_:
                vrej_.append({"anchor": i_.get("t"), "preset": i_.get("preset"), "why": why_, "pinned": bool(i_.get("pinned")), "stage": "plan"})
                continue
            row_ = {"t": max(0.0, t_), "preset": pid_, "intensity": int(max(1, min(3, num(i_.get("intensity"), 2) or 2))), "beat_role": i_.get("beat_role"),
                    **({"beat_id": str(i_["beat_id"])} if i_.get("beat_id") else {}), **({"pinned": True} if i_.get("pinned") else {}),
                    **({"dur": num(i_.get("dur"))} if num(i_.get("dur")) else {}), **({"params": dict(i_["params"])} if isinstance(i_.get("params"), dict) else {})}
            vs_.append(row_)
        out["vfx"] = sorted(vs_, key=lambda x: x["t"])
        out["vfx_raw_n"] = len(vfx_items)                            # VFX wajib: how many items the plan had before validation (the sidecar's stage table)
        if vrej_:
            out["vfx_rejected"] = vrej_
            log(f"WARNING {len(vrej_)} VFX of the plan cannot be placed: {[(r_['anchor'], r_['preset'], r_['why']) for r_ in vrej_]}")
    if isinstance(plan.get("vfx_boost"), dict):                       # VFX wajib: the fix loop's intensity corrections per preset (vfx.visible +1, vfx.flash_safety -1)
        out["vfx_boost"] = {str(k_): int(v_) for k_, v_ in plan["vfx_boost"].items() if isinstance(v_, (int, float)) and not isinstance(v_, bool)}
    for flag in ("allow_meme_sfx", "allow_attrib", "serious"):       # per-clip SFX policy flags (default False)
        out[flag] = bool(plan.get(flag, False))
    if "end_sting" in plan:                                           # False = no template end sting for this clip
        out["end_sting"] = bool(plan["end_sting"])
    if isinstance(plan.get("cuts"), list):                            # source spans the edit removes (Gofar-Charly plan): clip seconds, sorted, validated upstream (auto_clip.validate_ext_cuts)
        cs_ = []
        for c_ in plan["cuts"]:
            if isinstance(c_, (list, tuple)) and len(c_) == 2 and num(c_[0]) is not None and num(c_[1]) is not None:
                a_, b_ = num(c_[0]) - source_start, num(c_[1]) - source_start
                if b_ > a_ and b_ > 0 and a_ < full:
                    cs_.append((max(0.0, a_), min(full, b_)))
        if cs_:
            out["cuts"] = sorted(cs_)
    if isinstance(plan.get("keep_pauses_at"), list):
        out["keep_pauses"] = [r for r in (rel(t) for t in plan["keep_pauses_at"]) if r is not None]
    log(f"edit_plan accepted keys: {sorted(out)}")
    return out


def _vfx_ass_filter(ass, options: dict) -> str | None:
    try:
        return _TR.ass_filter_for(Path(ass), options) if ass else None
    except Exception:  # noqa: BLE001 - documentation of the render, never a reason to fail it
        return None


def v7_vfx_select(plan: dict, options: dict, *, remap: Callable[[float], float], out_total: float, offset: float, fps: int, cut_times, same_cuts, cards, piece_geo,
                  zooms, punch_out, hook_text: str, hook_top: int, hook_until: float, word_slam_ok: bool, sfx_events=(), sfx_policy: dict | None = None,
                  ragu_ranges=(), sfx_rejected=(), title_png=None, energy=(), log: Callable[[str], None] = print):
    """P3: choose the VFX of a render from the plan (output time).  Returns (Selection, scene, beats_out) or (None, None, []) when the template has no VFX pack.

    * the plan holds `vfx` (the director's items, also an empty list) -> they are placed as they are, the selector does not guess more;
    * else the plan's `beats` go through vfx.select (role table, pack, budget, rhythm gates);
    * else heuristic beats (laughs = punchlines, first keywords = reveals).
    A pack whose `ambient` list is empty and nothing selected gives an empty Selection: the graph then stays the old one."""
    pack = options.get("vfx")
    if not pack:
        return None, None, []
    import vfx as _V
    from vfx.select import Selection
    tpl_id = ((options.get("tpl") or {}).get("id")) if isinstance(options.get("tpl"), dict) else None
    presets = _V.load_presets(tpl_id)
    sfx_pol = sfx_policy or {}
    scene = _V.scene_from_render(out_total=out_total, offset=offset, cut_times=cut_times, same_cuts=same_cuts, cards=cards, piece_geo=piece_geo,
                                 title_zone=([hook_top, hook_top + 300] if hook_text and options.get("big_hook") else None),
                                 title_until=(hook_until if hook_text and options.get("big_hook") else 0.0), legacy_zooms=zooms, sfx_events=sfx_events,
                                 word_slam_ok=word_slam_ok, sfx_allowed_roles=sfx_pol.get("allowed_roles") or (), sfx_blocked_roles=sfx_pol.get("blocked_roles") or (),
                                 ragu_ranges=ragu_ranges, sfx_rejected=sfx_rejected, title_png=title_png)

    def to_out(t: float) -> float:
        return remap(float(t))

    beats_out = [{**b, "t": to_out(b["t"]), "end": to_out(b["end"]), "src": "director"} for b in (plan.get("beats") or [])]
    plan_vfx = plan.get("vfx")
    pinned = []
    for v in plan_vfx or []:
        t_o = to_out(v["t"])
        row = {"t": t_o, "preset": v["preset"], "intensity": v.get("intensity", 2), "beat_role": v.get("beat_role"), "beat_id": v.get("beat_id"),
               "pinned": bool(v.get("pinned")), "params": v.get("params") or {}}
        if v.get("mandatory"):
            row["mandatory"] = True
        if v.get("dur"):
            row["end"] = t_o + float(v["dur"])
        pinned.append(row)
    if plan_vfx is not None:
        use_beats = []                                                # the director already derived its effects from its beats
    elif beats_out:
        use_beats = beats_out
    else:
        use_beats = [dict(b, src="heuristic") for b in _V.heuristic_beats(punch_out, cards, scene)]
        beats_out = use_beats
    # VFX wajib (addendum): the plan's own list is never the whole story.  A plan with `vfx: []` used to mean ZERO effects, a word slam at 1.4 s hid the title for 1.4 s, intensity-1 effects
    # lasted 4 frames.  The template's two effects (word slam in the first second, impact frame on the final punchline) are pinned here, and `min_per_10s` of the pack is filled afterwards.
    from vfx import guarantee as _G
    fx_beats = beats_out or [dict(b, src="heuristic") for b in _V.heuristic_beats(punch_out, cards, scene)]
    n_plan = len(plan_vfx or [])
    rows, minfo = _G.apply_mandatory(pinned, fx_beats, pack, presets, dict(scene, energy=[list(e_) for e_ in (energy or [])]), word_slam_ok=word_slam_ok)
    boost = {str(k_): int(v_) for k_, v_ in (plan.get("vfx_boost") or {}).items() if isinstance(v_, (int, float))}      # fix loop: vfx.visible +1 / vfx.flash_safety -1 per preset
    for r_ in rows:
        if boost.get(r_["preset"]):
            r_["intensity"] = max(1, min(3, int(r_.get("intensity") or 2) + boost[r_["preset"]]))
            r_.pop("end", None)
    for a_ in minfo.get("adjusted") or []:
        log(f"vfx mandatory: {a_}")
    sel = _V.select(use_beats, pack, presets, rows, scene)
    n_selected = len(sel.items)
    dinfo = {"disabled": True, "why": "KUALITAS K4: min_per_10s no longer exists, nothing is added to fill a density (the pack's max_per_10s is a ceiling)", "need": 0,
             "have_after": len(sel.items)}      # guarantee.fill_density is out of the render path: an effect that is only there to meet a quota is the wrong effect
    for r_ in plan.get("vfx_rejected") or []:
        sel.rejected.append({"beat_id": None, "preset": r_.get("preset"), "why": r_.get("why"), "stage": "plan", "t": r_.get("anchor"), "pinned": bool(r_.get("pinned"))})
    sel.notes = {"mandatory": {k_: minfo.get(k_) for k_ in ("word_slam", "impact") if minfo.get(k_)}, "adjusted": minfo.get("adjusted") or [], "density": dinfo,
                 "plan_count": n_plan, "plan_raw_count": int(plan.get("vfx_raw_n", n_plan)), "beats_count": len(plan.get("beats") or []), "selected_count": n_selected}
    sel.dropped = _G.dropped_rows(sel.rejected)
    log(f"vfx: pack {pack.get('pack')}, {len(sel.items)} items {[(round(i['t'], 2), i['preset']) for i in sel.items]}, {len(sel.rejected)} rejected, pairs {len(sel.pairs)}, "
        f"mandatory {sel.notes['mandatory']}, density need {dinfo.get('need')} have {dinfo.get('have_after')}")
    return sel, scene, beats_out


def v7_vfx_zoom_items(zooms, sel, pack) -> tuple[list, list, bool]:
    """Legacy zooms as punch_in items of the VFX chain (so one geometric stage draws every zoom).  Returns (items, dropped, active): a legacy zoom that starts within
    `vfx.select.LEGACY_NEAR_S` of a selector scale item is DROPPED (the selector's item is the zoom; TIKUS v4 had both at 0.12 s and 6.4 s = 0.127 total zoom) and listed
    in `dropped`; the kept ones carry zoom_legacy=True (also in the sidecar).  active False = the legacy zooms stay in the old chain (no effect of its own / punch_in banned)."""
    import vfx as _V
    if sel is None:
        return [], [], False
    z_items, dropped, active = _V.split_zooms(zooms, sel.items, pack, _V.select.LEGACY_NEAR_S)
    used = {i["id"] for i in sel.items}
    n = 0
    for z in z_items:
        while f"v{n}" in used:
            n += 1
        z["id"] = f"v{n}"
        used.add(z["id"])
    return z_items, dropped, active


def v7_vfx_title_rewrite(graph_text: str, title: dict, hook_cy: float) -> tuple[str, dict | None]:
    """Word slam: the hook title statements of the graph (`[N:v]..[hk]` + `[x][hk]overlay=..[y]`) become vfx.title_lines.  The title's own fade-in is replaced by the slam,
    a fade-OUT of the original statement is kept.  Returns (graph text, {"orig": [hk, overlay], "cy", "fade_out"}) or (unchanged, None) when the graph has no title."""
    import vfx as _V
    stmts = graph_text.split(";\n")
    hi = next((i for i, st in enumerate(stmts) if st.endswith("[hk]") and re.match(r"^\[\d+:v\]", st)), None)
    oi = next((i for i, st in enumerate(stmts) if "[hk]overlay=" in st), None)
    if hi is None or oi is None:
        return graph_text, None
    old_hk, old_ov = stmts[hi], stmts[oi]
    fades = re.findall(r"fade=t=out:[^,\[\]]+", old_hk)
    new_text = _V.title_rewrite(graph_text, title, {"cy": float(hook_cy)})
    if new_text == graph_text:
        return graph_text, None
    n_hk = re.match(r"^\[(\d+):v\]", old_hk).group(1)
    if fades:
        new_text = new_text.replace(f"[{n_hk}:v]format=rgba,setpts=", f"[{n_hk}:v]format=rgba,{','.join(fades)},setpts=", 1)
    return new_text, {"orig": [old_hk, old_ov], "cy": float(hook_cy), "fade_out": fades}


def v7_vfx_attach(graph: list, args: list, n_in: int, inputs: list) -> tuple[list, list, int, int]:
    """Append the VFX inputs LAST to the ffmpeg arguments and substitute their `{IN<k>}` placeholders.  Returns (graph, args, n_in, first_input)."""
    import vfx as _V
    first = n_in
    args = list(args)
    for a in inputs:
        args += a
    graph = [_V.substitute_inputs(ln, first) for ln in graph]
    _V.assert_no_placeholders(";\n".join(graph))
    return graph, args, n_in + len(inputs), first


# ===========================================================================
# KUALITAS WP3: the caption words come from a per-range re-ASR (caption_asr), a cut never lands inside a word, an SFX / VFX only exists when it can be
# justified with an aligned word and a time, the source's static overlay (timer / watermark) is covered, and every clip leaves a review sheet.
# Everything here is pure or takes its I/O as arguments; _render_clip_v2_impl calls it when options["quality_mode"] / the matching switch is on.
# ===========================================================================
Q_AUDIBLE_MIN_DB = 1.5          # an SFX must lift mix-final over the no-SFX twin by this much around itself (K0 gate sfx.audible)
Q_COMEDY_GAP_KEEP_S = 0.7       # a jump cut keeps at least this much of the gap after a trigger word that carries an SFX / impact (K0 item 6: >= 0.6 s)
Q_CUT_PRE_S = 0.08              # a cut that would land inside a word moves back to this long before its onset ...
Q_CUT_POST_S = 0.04             # ... or forward to this long after the word end
Q_WORD_TOL_S = 0.03             # a cut closer than this to a word edge is on the edge, not inside the word
Q_VFX_CUT_GUARD_S = 0.12        # a geometric effect starts at least this long after a cut and never straddles one
Q_OK_TS = ("aligned_w2v", "whisper_dtw", "user_aligned")      # measured word timings (caption_asr.OK_TS); everything else is banned in a final clip


def v8_source_id(project: dict, source: Path) -> str:
    sid = str(project.get("project_id") or "").strip()
    return sid or Path(source).parent.name


def v8_is_aligned(words: list[dict]) -> bool:
    """True when every SPOKEN word carries a measured timing source (aligned_w2v / whisper_dtw / user_aligned)."""
    spoken = [w for w in words or [] if not str(w.get("text", w.get("t", ""))).startswith("[")]
    return bool(spoken) and all(str(w.get("ts_src")) in Q_OK_TS for w in spoken)


def v8_asr_to_clip_words(asr_words: list[dict], clip_start: float, legacy_words: list[dict] | None = None) -> list[dict]:
    """caption_asr words (SOURCE seconds, keys t/s/e/ts_src/ragu/...) -> the clip-relative shape of the render ({start,end,text} + every caption_asr key, s/e in clip
    seconds, src_s/src_e = the source time).  Laughter markers of the legacy words (tokens without a letter, never shown) are kept for the laughter detector.
    No timing is invented: a word keeps the time caption_asr measured (caption_asr.to_clip only subtracts the clip start)."""
    import caption_asr as _CA
    out = []
    for w in _CA.to_clip([dict(w) for w in asr_words or []], float(clip_start)):
        txt = str(w.get("t", ""))
        if not txt.strip():
            continue
        n = dict(w)
        n["text"], n["start"], n["end"] = txt, float(w["s"]), float(w["e"])
        out.append(n)
    for w in legacy_words or []:
        txt = str(w.get("text", ""))
        if (txt.startswith("[") or not re.search(r"\w", txt)) and not any(o["start"] < float(w["end"]) and o["end"] > float(w["start"]) for o in out):
            out.append(dict(w))
    out.sort(key=lambda w: (float(w["start"]), float(w["end"])))
    return out


def v8_caption_prepare(project: dict, candidate: dict, root: Path, legacy_words: list[dict] | None, options: dict, log: Callable[[str], None] = print) -> dict:
    """The word source of a render (KUALITAS K1): caption_asr.transcribe_range over [source_start, source_end] (two large-v3 passes + forced alignment, cached),
    or the sidecar the caller already made (`candidate["captions_sidecar"]`: a dict / a path to a JSON in the AsrResult shape, source seconds; with
    "proof_log" present it counts as proofread already) -> proofread_guard.proof (spelling / punctuation only, every change logged) -> clip words.
    Never fills a gap from the full transcript.  When the ASR cannot run the legacy words stay, flagged (`status` "legacy"), and the render is NEEDS_REVIEW.
    Returns {"status": "asr"|"sidecar"|"legacy", "words", "asr", "proof_log", "glossary", "error"}."""
    out: dict = {"status": "legacy", "words": list(legacy_words or []), "asr": None, "proof_log": [], "glossary": None, "error": None}
    source = (Path(root) / project["source_path"]).resolve()
    s0, s1 = float(candidate["source_start"]), float(candidate["source_end"])
    g = None
    try:
        import glossary as _G
        g = _G.load(v8_source_id(project, source))
    except Exception as exc:  # noqa: BLE001 - no glossary = names are simply unverified
        log(f"glossary unavailable ({type(exc).__name__}): names stay unverified")
    out["glossary"] = g
    asr, proofed = None, False
    side = candidate.get("captions_sidecar")
    try:
        if isinstance(side, (str, Path)):
            side = json.loads(Path(side).read_text(encoding="utf-8"))
        if isinstance(side, dict) and side.get("words") is not None:
            asr, proofed = side, bool(side.get("proof_log") is not None and side.get("proofed", True))
            out["status"] = "sidecar"
    except (OSError, ValueError) as exc:
        log(f"captions sidecar unreadable ({type(exc).__name__}); re-ASR of the range instead")
    if asr is None:
        try:
            import caption_asr as _CA
            # P5 v4: ONE source of truth for the words of a range (caption_asr.words_for_range): a cached transcription that covers the range is reused (the plan inputs and the
            # Director read the same one), else one new transcription on the canonical (grid-snapped) range; the ragu calibration runs on the cut result
            asr = _CA.words_for_range(source, s0, s1, glossary=g, vtt_words=candidate.get("vtt_words") or None, log=log)
            out["status"] = "asr"
        except Exception as exc:  # noqa: BLE001 - the legacy words stay, the verdict says so
            out["error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
            log(f"caption_asr failed ({out['error']}): legacy words kept, the clip will be NEEDS_REVIEW")
            return out
    words_src = [dict(w) for w in asr.get("words") or []]
    plog: list[dict] = list(asr.get("proof_log") or [])
    if not proofed and words_src:
        try:
            import proofread_guard as _PG
            words_src, plog = _PG.proof(words_src, g, passb=asr.get("pass_b"), use_llm=bool(options.get("caption_proof_llm", True)))
        except Exception as exc:  # noqa: BLE001 - an unproofed (but aligned, never rewritten) caption beats none
            plog = [{"i": -1, "t": None, "old": None, "new": None, "op": "proof", "rule": "proof_error", "accepted": False, "why": f"{type(exc).__name__}: {str(exc)[:100]}"}]
            log(f"proofread_guard failed ({type(exc).__name__}); captions keep the ASR spelling")
    out["words"] = v8_asr_to_clip_words(words_src, s0, legacy_words)
    out["asr"], out["proof_log"] = asr, plog
    n_ragu = sum(1 for w in out["words"] if w.get("ragu"))
    log(f"captions: {len(out['words'])} words from {out['status']} ({n_ragu} ragu), {sum(1 for p in plog if p.get('accepted'))} proofread change(s), "
        f"{len(asr.get('dropped') or [])} dropped by the language / hallucination filter, {len(asr.get('unheard_spans') or [])} unheard span(s)")
    return out


def _v8_frame_in(lo: float, hi: float, target: float, fps: int) -> int:
    """The frame nearest `target` whose time lies in [lo, hi] (falls back to the nearest frame when the window holds none)."""
    f = round(target * fps)
    if lo - 1e-9 <= f / fps <= hi + 1e-9:
        return f
    for c in (math.floor(target * fps), math.ceil(target * fps)):
        if lo - 1e-9 <= c / fps <= hi + 1e-9:
            return c
    return f


def v8_guard_cuts(segments: list[tuple[int, int]], words: list[dict], fps: int, *, pre_s: float = Q_CUT_PRE_S, post_s: float = Q_CUT_POST_S,
                  tol: float = Q_WORD_TOL_S) -> tuple[list[tuple[int, int]], list[dict]]:
    """No jump cut lands inside a word (K0 item 7: "Ingat" cut at 4488.08).  A segment START inside a word moves back to `pre_s` before the word's onset (but not into
    the previous word), or past the word when there is no room; a segment END inside a word moves to `post_s` after the word (not into the next word; merging with the
    next segment when that reaches it).  Pure.  Returns (segments, moves)."""
    spoken = sorted((float(w["start"]), float(w["end"])) for w in words or [] if not str(w.get("text", w.get("t", ""))).startswith("["))
    frame = 1.0 / fps

    def inside(t: float):
        for s, e in spoken:
            if s + tol < t < e - tol:
                return s, e
        return None
    segs = [list(map(int, s)) for s in segments]
    moves: list[dict] = []
    i = 0
    while i < len(segs):
        a, b = segs[i]
        w = inside(a / fps)
        if w is not None:
            s, e = w
            prev_end = max([ee for ss, ee in spoken if ee <= s + 1e-6] or [0.0])
            lo = max(prev_end + 0.01, (segs[i - 1][1] / fps + frame) if i else 0.0)
            hi = s - 0.005
            if lo <= hi:
                na = _v8_frame_in(lo, hi, max(lo, min(hi, s - pre_s)), fps)
            else:                                                     # no room before the word: start right after it
                na = _v8_frame_in(e, e + post_s + frame, e + post_s, fps)
            moves.append({"kind": "start", "from": round(a / fps, 3), "to": round(na / fps, 3), "word": [round(s, 3), round(e, 3)]})
            segs[i][0] = na
        w = inside(b / fps)
        if w is not None:
            s, e = w
            nxt_s = min([ss for ss, ee in spoken if ss >= e - 1e-6] or [1e9])
            hi = max(e, min(e + post_s, nxt_s - 0.005))               # touching words: the cut sits exactly on their boundary
            nb = _v8_frame_in(e, hi + frame * 0.5, min(hi, e + post_s), fps)
            moves.append({"kind": "end", "from": round(b / fps, 3), "to": round(nb / fps, 3), "word": [round(s, 3), round(e, 3)]})
            segs[i][1] = nb
            if i + 1 < len(segs) and nb >= segs[i + 1][0] - 1:        # reached the next segment: they are one piece now
                segs[i][1] = max(nb, segs[i + 1][1])
                del segs[i + 1]
                continue
        i += 1
    segs = [(a, b) for a, b in segs if b - a >= 3]
    return segs, moves


def v8_apply_plan_cuts(segments: list[tuple[int, int]], cuts: list[tuple[float, float]], words: list[dict], fps: int, *, snap_s: float = 0.15,
                       protect: list[tuple[float, float]] | None = None) -> tuple[list[tuple[int, int]], list[dict]]:
    """Plan `cuts` (clip seconds: spans the edit plan removes) subtracted from the kept `segments` (frames).  A cut edge that falls inside a word moves to the nearest word
    boundary when that is <= `snap_s` away (the cut start to the word end, the cut end to the word start); v8_guard_cuts handles what is left.  A cut never removes a
    `protect` span (the opening sentence): it is trimmed around it.  Pure.  Returns (segments, report rows {cut, used, moved})."""
    spoken = sorted((float(w["start"]), float(w["end"])) for w in words or [] if not str(w.get("text", w.get("t", ""))).startswith("["))
    tol = 0.02
    rows: list[dict] = []
    todo: list[tuple[float, float]] = []
    for a, b in sorted((float(x), float(y)) for x, y in cuts):
        a0, b0 = a, b
        for ws, we in spoken:
            if ws + tol < a < we - tol and we - a <= snap_s:
                a = we
            if ws + tol < b < we - tol and b - ws <= snap_s:
                b = ws
        pieces = [(a, b)]
        for ps, pe in protect or []:
            nxt = []
            for x, y in pieces:
                if y <= ps or x >= pe:
                    nxt.append((x, y))
                else:
                    if x < ps:
                        nxt.append((x, ps))
                    if y > pe:
                        nxt.append((pe, y))
            pieces = nxt
        todo += [(x, y) for x, y in pieces if y - x > 0.02]
        rows.append({"cut": [round(a0, 3), round(b0, 3)], "used": [round(a, 3), round(b, 3)], "moved": abs(a - a0) > 1e-6 or abs(b - b0) > 1e-6})
    out = [list(map(int, sg)) for sg in segments]
    for a, b in todo:
        fa, fb = round(a * fps), round(b * fps)
        nxt = []
        for sa, sb in out:
            if fb <= sa or fa >= sb:
                nxt.append([sa, sb])
                continue
            if sa < fa:
                nxt.append([sa, fa])
            if sb > fb:
                nxt.append([fb, sb])
        out = nxt
    return [(a, b) for a, b in out if b - a >= 3], rows


def v8_restore_pauses(segments: list[tuple[int, int]], need_s: float, fps: int, *, prio_times: list[float] | None = None, prio_window_s: float = 0.35
                      ) -> tuple[list[tuple[int, int]], dict]:
    """P5 v4 (C): pause tightening may not push the OUTPUT under the minimum duration.  `segments` are the kept (start_frame, end_frame) pieces; the gaps between them are the
    pauses the jump cuts removed.  When the kept total is under `need_s`, part of those pauses is given back: FIRST the pauses next to a punchline / laugh (`prio_times`, clip
    seconds: comedy gaps + laugh starts, within `prio_window_s`), whole, nearest first; then the REST proportionally (every remaining pause gets back the same share, split evenly on
    both sides, so no single pause grows into dead air and none is restored in full unless it must be).  Restored frames always lie inside a removed pause (silence), never in
    a word.  A pause that is left with < 3 frames is closed (the neighbours merge).  Returns (segments, info); info = {need_s, before_s, after_s, removed_s, restored_s,
    prio_restored, short_by_s}.  `short_by_s` > 0 means the range itself is too short: only a longer range (extend_to_min) can fix that."""
    segs = [[int(a), int(b)] for a, b in segments]
    total = sum(b - a for a, b in segs) / fps
    gaps = [(segs[i][1], segs[i + 1][0]) for i in range(len(segs) - 1)]
    removed = sum(a1 - b0 for b0, a1 in gaps) / fps
    info = {"need_s": round(float(need_s), 2), "before_s": round(total, 2), "after_s": round(total, 2), "removed_s": round(removed, 2), "restored_s": 0.0, "prio_restored": [],
            "short_by_s": 0.0}
    deficit = float(need_s) - total
    if deficit <= 1e-6 or not gaps:
        return [(a, b) for a, b in segs], info
    give = [0] * len(gaps)                               # frames given back per gap
    left = int(math.ceil(deficit * fps))
    pt = sorted(float(x) for x in (prio_times or []))
    order = sorted(range(len(gaps)), key=lambda i: min([abs(gaps[i][0] / fps - t) for t in pt] or [1e9]))
    for i in order:
        if left <= 0:
            break
        b0, a1 = gaps[i]
        if pt and min(abs(b0 / fps - t) for t in pt) <= prio_window_s:
            g = min(a1 - b0, left)
            give[i], left = g, left - g
            info["prio_restored"].append(round(b0 / fps, 2))
    rest = [i for i in range(len(gaps)) if give[i] == 0 and gaps[i][1] - gaps[i][0] > 0]
    pool = sum(gaps[i][1] - gaps[i][0] for i in rest)
    if left > 0 and pool > 0:
        share = min(1.0, left / pool)
        for i in rest:
            give[i] = int(math.ceil((gaps[i][1] - gaps[i][0]) * share - 1e-9))
        left = max(0, left - sum(give[i] for i in rest))
    out: list[list[int]] = [list(segs[0])]
    for i, (b0, a1) in enumerate(gaps):
        g = min(give[i], a1 - b0)
        out[-1][1] = b0 + (g + 1) // 2
        nxt = [a1 - g // 2, segs[i + 1][1]]
        if nxt[0] - out[-1][1] < 3:                      # the rest of the pause is too short to be a cut: one piece
            out[-1][1] = nxt[1]
        else:
            out.append(nxt)
    res = [(a, b) for a, b in out]
    after = sum(b - a for a, b in res) / fps
    info.update(after_s=round(after, 2), restored_s=round(after - total, 2), short_by_s=round(max(0.0, float(need_s) - after), 2))
    return res, info


def v8_cuts_out(segments: list[tuple[int, int]], fps: int, full: float) -> list[tuple[float, float]]:
    """The clip intervals (clip seconds) that the jump-cut plan removes: before the first segment, between segments, after the last."""
    out: list[tuple[float, float]] = []
    prev = 0.0
    for a, b in segments:
        if a / fps - prev > 1e-3:
            out.append((round(prev, 3), round(a / fps, 3)))
        prev = b / fps
    if full - prev > 1e-3:
        out.append((round(prev, 3), round(full, 3)))
    return out


def v8_out_to_clip(t_out: float, segments: list[tuple[int, int]], fps: int, offset: float = 0.0) -> float:
    """Output seconds -> clip seconds through the kept segments (the inverse of v2_remap_soft)."""
    t = float(t_out) - offset
    acc = 0.0
    for a, b in segments:
        length = (b - a) / fps
        if t <= acc + length + 1e-6:
            return a / fps + max(0.0, t - acc)
        acc += length
    return (segments[-1][1] / fps) if segments else max(0.0, t)


def v8_comedy_gap_times(plan: dict, start: float) -> list[float]:
    """Clip seconds of the end of every trigger word that carries a planned SFX plus the end of every (final) punchline beat: the pause after them is the comedic gap."""
    ts: list[float] = []
    for f in plan.get("sfx") or []:
        e = (((f.get("justify") or {}).get("trigger")) or {}).get("e") if isinstance(f, dict) else None
        try:
            if e is not None:
                ts.append(float(e) - start)
        except (TypeError, ValueError):
            pass
    for b in plan.get("beats") or []:
        if str(b.get("role")) in ("punchline", "final_punchline"):
            ts.append(float(b["end"]))
    return sorted(ts)


def v8_opening_protect(raw_plan: dict, start: float, full: float) -> list[tuple[float, float]]:
    """plan["opening"]["protect"] ([s, e] in SOURCE seconds, hook_engine / ai_director) -> [(s, e)] in clip seconds clamped to the clip; [] when the plan has none or the span
    is not inside the clip (a teaser sentence lives in the teaser range, not in the main cuts).  A malformed value is ignored."""
    try:
        op = raw_plan.get("opening") if isinstance(raw_plan, dict) else None
        pr = (op or {}).get("protect")
        if not (isinstance(pr, (list, tuple)) and len(pr) == 2):
            return []
        a, b = float(pr[0]) - float(start), float(pr[1]) - float(start)
        if b <= a or b <= 0.0 or a >= float(full):
            return []
        return [(max(0.0, a), min(float(full), b))]
    except (TypeError, ValueError):
        return []


def v8_first_sentence_protect(words: list[dict], begin: float) -> list[float]:
    """Clip seconds of every word end but the last in the first spoken sentence from `begin`: handed to v2_plan_cuts as keep_pauses so the hook sentence is never jump-cut."""
    try:
        import hook_engine as _HE
        ws = [{"t": str(w.get("text", "")), "s": float(w["start"]), "e": float(w["end"])} for w in words if not str(w.get("text", "")).startswith("[")]
        end = _HE.first_sentence_end(ws, begin)
    except Exception:  # noqa: BLE001
        return []
    if end is None:
        return []
    ends = [round(w["e"], 3) for w in ws if begin - 0.02 <= w["s"] and w["e"] <= end + 1e-3]
    return ends[:-1]          # the pauses INSIDE the sentence; the one after its last word is an ordinary pause


def _v8_drop(item: dict, code: str, detail: str, typ: str, t_out=None) -> dict:
    d = {k: v for k, v in item.items() if k not in ("status",)}
    d.update({"status": "drop", "reject": code, "reject_detail": detail, "_type": typ})
    if t_out is not None:
        d["t_out"] = round(float(t_out), 3)
    return d


def v8_words_src(words: list[dict], start: float, src_start: float) -> list[dict]:
    """The spoken words in SOURCE seconds ({text, t, s, e, ts_src, ragu}): the clock of the plan, the validator and the judge.  A caption_asr word keeps the source time
    it was measured at (src_s / src_e); a legacy word is shifted by the clip start."""
    out = []
    for w in words:
        if str(w.get("text", "")).startswith("["):
            continue
        s = w.get("src_s") if w.get("src_s") is not None else float(w["start"]) + src_start
        e = w.get("src_e") if w.get("src_e") is not None else float(w["end"]) + src_start
        out.append({"text": str(w.get("text", "")), "t": str(w.get("text", "")), "s": float(s), "e": float(e), "ts_src": w.get("ts_src"), "ragu": bool(w.get("ragu"))})
    return out


def v8_sfx_check(plan_sfx: list[dict], words: list[dict], beats: list[dict], segments: list[tuple[int, int]], fps: int, start: float, src_start: float, full: float, *,
                 required: bool, to_out: Callable[[float], float]) -> tuple[list[dict], list[dict]]:
    """KUALITAS K3: the plan's SFX through fx_justify.validate_sfx on SOURCE seconds (items, beats, cuts, aligned words).  `required` False = the legacy behaviour (all
    pass).  Returns (kept, dropped); kept items carry t_src and the located trigger; dropped carry reject / reject_detail / t_out (_type "sfx")."""
    items = []
    for f in plan_sfx or []:
        it = dict(f)
        it["t"] = float(f.get("t_src") if f.get("t_src") is not None else float(f["t"]) + start)
        it.setdefault("src", "director")
        items.append(it)
    if not required:
        return [dict(it, t_src=it["t"]) for it in items], []
    import fx_justify as _FJ
    wsrc = v8_words_src(words, start, src_start)
    beats_src = [dict(b, t=float(b["t"]) + start, end=float(b["end"]) + start) for b in beats or []]
    cuts_src = [(a + start, b + start) for a, b in v8_cuts_out(segments, fps, full)]
    keep, dropped = _FJ.validate_sfx(items, wsrc, beats_src, cuts_src)
    out_d = []
    for d in dropped:
        d = dict(d)
        d["_type"] = "sfx"
        if d.get("reject") == "tanpa_justifikasi":       # an older Claude / P5 plan: say what is missing and what to add, not just "justify hilang"
            d["reject_detail"] = (f"plan lama tanpa justifikasi ({d.get('reject_detail')}; src={d.get('src') or '?'}): SFX hanya dipasang bila plan memuat `justify` "
                                  "(peran beat, kata pemicu ter-align + waktu, alasan, deskripsi bunyi)")
        d["t_out"] = round(float(to_out(float(d["t"]) - start)), 3)
        out_d.append(d)
    out_k = []
    for k in keep:
        k = dict(k)
        k["t_src"] = float(k["t"])
        out_k.append(k)
    return out_k, out_d


def v8_sfx_out_time(item: dict, start: float, main_segments: list[tuple[int, int]], fps: int, offset: float) -> float | None:
    """Where a justified SFX sounds in the OUTPUT: the end of its trigger word mapped through the kept segments (never through a removed gap, which would collapse it
    onto the cut seam: K0 case 1) + the offset the validator measured.  None = the trigger word is not in the output.  An item without a trigger (user) maps its own time."""
    j = item.get("justify") if isinstance(item.get("justify"), dict) else None
    trig_e = ((j or {}).get("trigger") or {}).get("e")
    if trig_e is None:
        return v2_remap_soft(float(item["t_src"]) - start, main_segments, fps) + offset
    mapped = v2_remap(float(trig_e) - start, main_segments, fps)
    if mapped is None:
        return None
    return mapped + offset + (float(item["t_src"]) - float(trig_e))


def v8_end_sting_item(last_word: dict | None, beats: list[dict], laugh_near_end: bool, kind: str, start: float, src_start: float) -> tuple[dict | None, str]:
    """The template's end sting needs the same justification as a beat sound: the last spoken word is measured (not ragu), and the final beat reads as comedy
    (intent bercanda / ejekan / gagal / canggung / kaget, or a laugh within 3 s of the end).  Returns (item | None, why-not)."""
    import fx_justify as _FJ
    if last_word is None:
        return None, "no spoken word at the end"
    if last_word.get("ragu") or str(last_word.get("ts_src")) not in Q_OK_TS:
        return None, f"the last word '{last_word.get('text')}' is not verified (ragu / timing not measured)"
    fin = None
    cand = [b for b in beats or [] if str(b.get("role")) in ("final_punchline", "punchline")]
    if cand:
        fin = sorted(cand, key=lambda b: (b["role"] != "final_punchline", -float(b["t"])))[0]
    intent = str((fin or {}).get("intent") or ("bercanda" if laugh_near_end else "")).lower()
    laugh_after = bool((fin or {}).get("laugh_after", laugh_near_end))
    ok, why = _FJ.intent_compatible("comedy_sting", intent, laugh_after)
    if not ok:
        return None, why
    ws = float(last_word["src_s"]) if last_word.get("src_s") is not None else float(last_word["start"]) + src_start
    we = float(last_word["src_e"]) if last_word.get("src_e") is not None else float(last_word["end"]) + src_start
    return {"id": "end_sting", "kind": kind, "src": "template", "pinned": True, "end_sting": True, "beat_id": (fin or {}).get("id") or "end",
            "justify": {"beat_role": (fin or {}).get("role") or "final_punchline", "intent": intent, "laugh_after": laugh_after,
                        "trigger": {"text": str(last_word.get("text")), "s": ws, "e": we, "ts_src": str(last_word.get("ts_src")), "ragu": []},
                        "reason": "the template's closing sting right after the last word of the final punchline", "sound_desc": kind}}, ""


def v8_sfx_audio_provider(dry_wav: Path, with_dir: Path, stem_path: Path, dlg_mono, rows_by_id: dict, sr: int):
    """provider(item) -> (with, dry) 3 s wavs for fx_judge: `dry` = the dialogue of the output, `with` = the dialogue + ONLY this item's sound of the stem (the stem is
    gated to the event's own window, so a neighbouring SFX never confuses the judge)."""
    import numpy as np
    import soundfile as sf
    import fx_judge as _FJd
    stem, _sr = sf.read(str(stem_path), dtype="float64", always_2d=True)
    stem = stem.mean(axis=1)
    n = min(len(stem), len(dlg_mono))
    with_dir.mkdir(parents=True, exist_ok=True)

    def provider(item: dict):
        row = rows_by_id[str(item["id"])]
        a = int(max(0.0, float(row["t"]) - 0.05) * sr)
        b = int(min(n, (float(row["t"]) + float(row.get("dur_s", 0.5)) + 0.25) * sr))
        gated = np.zeros(n)
        gated[a:b] = stem[a:b]
        key = re.sub(r"[^A-Za-z0-9_.-]", "_", str(item["id"]))
        full = with_dir / f"{key}_full.wav"
        sf.write(str(full), np.clip(dlg_mono[:n] + gated, -1.0, 1.0), sr, subtype="PCM_16")
        t_c = float(row["t"]) + min(0.25, float(row.get("dur_s", 0.5)) / 2)
        return _FJd.cut_wav(full, t_c, with_dir / f"{key}_with.wav"), _FJd.cut_wav(dry_wav, t_c, with_dir / f"{key}_dry.wav")
    return provider


def v8_merge_judge_stats(a: dict | None, b: dict | None) -> dict:
    """Sum the per-call statistics of the two judge calls of a render (VFX before the captions are written, SFX before the mix) into one clip record."""
    a, b = dict(a or {}), dict(b or {})
    if not a:
        return b
    if not b:
        return a
    out = dict(a)
    for k in ("n_proposed", "n_proposed_sfx", "n_proposed_vfx", "n_kept", "n_dropped_judge", "n_dropped_rules", "calls", "cached"):
        out[k] = int(a.get(k) or 0) + int(b.get(k) or 0)
    out["cost_usd"] = round(float(a.get("cost_usd") or 0) + float(b.get("cost_usd") or 0), 6)
    out["wall_s"] = round(float(a.get("wall_s") or 0) + float(b.get("wall_s") or 0), 1)
    out["unreliable"] = bool(a.get("unreliable") or b.get("unreliable"))
    for k in ("heard_ok_rate", "discard_rate_sfx_audio", "discard_rate_sfx_text"):
        out[k] = a.get(k) if a.get(k) is not None else b.get(k)
    out["discard_rate_sfx"] = a.get("discard_rate_sfx") if a.get("discard_rate_sfx") is not None else b.get("discard_rate_sfx")
    out["discard_rate_vfx"] = a.get("discard_rate_vfx") if a.get("discard_rate_vfx") is not None else b.get("discard_rate_vfx")
    tot = (out["n_proposed_sfx"] + out["n_proposed_vfx"] + out["n_dropped_rules"])
    out["rule_drop_rate"] = (out["n_dropped_rules"] / tot) if tot else None
    return out


def v8_vfx_is_mandatory(it) -> bool:
    return bool(it.get("mandatory")) or str(it.get("origin")) == "mandatory" or (bool(it.get("pinned")) and str(it.get("preset")) in ("word_slam", "impact_flash") and it.get("origin") in (None, "mandatory"))


def v8_vfx_cut_guard(items: list, cut_times: list[float], out_total: float, fps: int, *, guard_s: float = Q_VFX_CUT_GUARD_S) -> tuple[list, list[dict], list[dict]]:
    """No effect falls on a cut (K0: impact_flash 10.64-10.96 straddled the cut at 10.72, the flash was swallowed by the picture change).  An effect whose first
    0.6 s straddles a cut, or that starts less than `guard_s` after one, is dropped when optional and shifted to `cut + guard_s` when mandatory (when it still fits
    before the end).  Items made for a cut (at_cut / role transisi) and legacy zooms are left alone.  Returns (items, dropped, moved)."""
    kept, dropped, moved = [], [], []
    for it in items:
        if it.get("zoom_legacy") or it.get("at_cut") or str(it.get("beat_role")) == "transisi" or it.get("preset") == "ambient":
            kept.append(it)
            continue
        t = float(it["t"])
        end = float(it.get("end", t + 0.3))
        core_end = min(end, t + 0.6)
        bad = [c for c in cut_times if (t + 1e-3 < c < core_end - 1e-3) or (0.0 <= t - c < guard_s)]
        if not bad:
            kept.append(it)
            continue
        c = max(bad)
        if v8_vfx_is_mandatory(it):
            new_t = round((c + guard_s) * fps) / fps
            dur = end - t
            if new_t + dur <= out_total - 0.09:
                d = new_t - t
                for k in ("t", "end", "t0", "t1"):
                    if it.get(k) is not None:
                        it[k] = round(float(it[k]) + d, 4)
                moved.append({"preset": it.get("preset"), "from": round(t, 3), "to": round(new_t, 3), "cut": round(c, 3)})
                kept.append(it)
                continue
            moved.append({"preset": it.get("preset"), "from": round(t, 3), "to": None, "cut": round(c, 3), "why": "no room before the end, kept on the cut"})
            kept.append(it)
            continue
        dropped.append({"preset": it.get("preset"), "t": round(t, 3), "why": f"jatuh di potongan ({c:.2f} dtk)", "stage": "kualitas", "pinned": bool(it.get("pinned")), "beat_id": it.get("beat_id")})
    return kept, dropped, moved


def v8_title_check(hook: str, words_out: list[dict], words_clip: list[dict], *, source: str, glossary: dict | None, cut_times: list[float], out_total: float, judge: dict | None = None) -> dict:
    """The title / hook through hook_engine (WP4): validate_title (T1-T4) and the first-sentence gate.  words_out = shown words in OUTPUT seconds {t, s, e, ragu}.
    {"text", "source", "ok", "codes", "detail", "hard", "t1", "first_sentence_end", "sentence": {...}|None, "judge"}; a hook_engine problem never raises."""
    res: dict = {"text": hook, "source": source, "ok": True, "codes": [], "detail": {}, "hard": [], "t1": False, "first_sentence_end": None, "sentence": None, "judge": judge}
    try:
        import hook_engine as _HE
    except Exception as exc:  # noqa: BLE001
        res["error"] = f"hook_engine unavailable ({type(exc).__name__})"
        return res
    if hook:
        try:
            v = _HE.validate_title(hook, words_clip, glossary=glossary, source=source)
            res.update(ok=bool(v.get("ok")), codes=list(v.get("codes") or []), detail=dict(v.get("detail") or {}), hard=list(v.get("hard") or []), t1=bool(v.get("t1")),
                       level=v.get("level"))
        except Exception as exc:  # noqa: BLE001
            res["error"] = f"validate_title failed ({type(exc).__name__}: {str(exc)[:80]})"
    try:
        ws = [w for w in words_out if not str(w.get("t", "")).startswith("[")]
        if ws:
            start = min(float(w["s"]) for w in ws)
            end = _HE.first_sentence_end(ws, start)
            res["first_sentence_end"] = None if end is None else round(float(end), 3)
            res["sentence"] = _HE.sentence_complete(end, list(cut_times), (0.0, float(out_total)), start_s=start)
    except Exception as exc:  # noqa: BLE001
        res["error"] = (res.get("error") or "") + f" sentence_complete failed ({type(exc).__name__})"
    return res


def v8_overlay_prepare(source: Path, info: dict, piece_geo: list[dict], options: dict, log: Callable[[str], None] = print) -> dict:
    """vfx.overlay.detect as INFO only (tegas lucu 3): the source's static overlay (timer / watermark) stays visible - nothing is delogo'd, blurred or inpainted.
    The boxes are only turned into per-piece `timer_y` ranges (output px) so a caption can step aside.  Returns {"boxes", "applied": [], "method": "none", "chain": "", "error"}."""
    out = {"boxes": [], "applied": [], "method": "none", "chain": "", "error": None, "enabled": bool(options.get("source_overlay"))}
    if not options.get("source_overlay"):
        return out
    try:
        import vfx.overlay as _OV
        det = _OV.detect(source, n=int(options.get("overlay_detect_n", 40)))
        out["boxes"] = list(det.get("boxes") or [])
        sh = float(info["height"])
        for g in piece_geo:                       # face layouts only: output = crop scaled to 1920 px high
            cr = g.get("crop")
            if not cr or not g.get("box"):            # wide layouts (no face box) are drawn at another scale: nothing to dodge there
                continue
            s_ = 1920.0 / float(cr[3])
            ys = [((float(b["y"]) * sh - cr[1]) * s_, ((float(b["y"]) + float(b["h"])) * sh - cr[1]) * s_) for b in out["boxes"]
                  if float(b["x"]) * float(info["width"]) < cr[0] + cr[2] and (float(b["x"]) + float(b["w"])) * float(info["width"]) > cr[0]]
            ys = [(max(0.0, a), min(1920.0, e)) for a, e in ys if e > 0 and a < 1920]
            if ys:
                g["timer_y"] = ys
        log(f"source overlay: {len(out['boxes'])} box(es) detected, left visible (info only)")
    except Exception as exc:  # noqa: BLE001 - info only, never a reason to fail a render
        out["error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
        log(f"source overlay detection failed ({out['error']}); nothing to avoid")
    return out


def v8_retag_chain(chain: str, tag: str = "tv") -> str:
    """The same overlay chain for a second decoder of the source (the teaser input): label names must be unique in one graph."""
    return re.sub(r"\[ov([ABC])(\d+)\]", lambda m: f"[{tag}{m.group(1)}{m.group(2)}]", chain)


def v8_caption_sidecar(cards: list[dict], asr: dict | None, proof_log: list[dict], status: str, *, slug: str, clip_start: float, shift_s: float, error: str | None = None,
                       to_out_src: Callable[[float], float] | None = None) -> dict:
    """`<slug>-captions.json` (DESIGN a.1): the shown words in OUTPUT seconds with where their text and timing came from, the cards, the proofread log, the unheard spans."""
    words, cds = [], []
    for c in cards or []:
        ws = c.get("words") or []
        cw = []
        for w in ws:
            so, eo = w.get("start_out"), w.get("end_out")
            if so is None:
                continue
            row = {"t": str(w.get("text", w.get("raw", ""))), "s": round(float(so) + shift_s, 3), "e": round(float(eo) + shift_s, 3), "ts_src": w.get("ts_src"),
                   "ragu": list(w.get("reasons") or []) if w.get("ragu") else [], "p": w.get("p"), "align_score": w.get("align_score"), "ragu_timing": bool(w.get("ragu_timing")),
                   "src_s": w.get("src_s"), "src_e": w.get("src_e"), "said": str(w.get("changed_from") or w.get("text", w.get("raw", ""))), "alt": list(w.get("alt") or [])}
            if w.get("changed_from"):
                row["changed_from"] = w["changed_from"]
            cw.append(row)
            words.append(row)
        if cw:
            cds.append({"s": cw[0]["s"], "e": cw[-1]["e"], "text": " ".join(str(w.get("shown", "")) for w in ws), "said": " ".join(x["said"] for x in cw),
                        "ts_src": sorted({str(x["ts_src"]) for x in cw if x["ts_src"]}), "ragu": [x["t"] for x in cw if x["ragu"]], "y": c.get("y"), "size": c.get("size")})
    asr = asr or {}
    ts = {}
    for w in words:
        ts[str(w["ts_src"])] = ts.get(str(w["ts_src"]), 0) + 1
    meta = dict(asr.get("meta") or {})
    meta.update({"status": status, "clip_start_src": clip_start, "caption_shift_s": shift_s, "error": error, "ts_src_counts": ts})
    return {"version": 1, "slug": slug, "words": words, "cards": cds, "proof_log": proof_log, "unheard_spans": list(asr.get("unheard_spans") or []),
            "dropped": list(asr.get("dropped") or []), "uncertain": list(asr.get("uncertain") or []), "b_only": list(asr.get("b_only") or []), "meta": meta}


def v8_judge_fx(sfx_items: list[dict], vfx_items: list[dict], *, words_src: list[dict], beats_src: list[dict], options: dict, audio_provider=None, trap_provider=None,
                laugh_marks=None, n_rule_dropped: int = 0, log: Callable[[str], None] = print) -> dict:
    """fx_judge.judge_clip with the feedback rules / negative examples, fail closed: an exception or an exhausted budget = every non-user item is dropped (the caller
    applies the result with fx_judge.apply_results).  Returns the judge_clip dict (results, keep_ids, drop_ids, unreliable, trap, stats)."""
    ids = [str(i.get("id")) for i in list(sfx_items) + list(vfx_items)]
    empty = {"results": {}, "keep_ids": [], "drop_ids": ids, "unreliable": False, "trap": {"ran": False}, "stats": {}}
    if not ids:
        return empty
    try:
        import fx_judge as _FJd
    except Exception as exc:  # noqa: BLE001
        log(f"fx_judge unavailable ({type(exc).__name__}): every optional SFX / VFX is dropped (fail closed)")
        empty["stats"] = {"error": f"fx_judge unavailable: {type(exc).__name__}"}
        return empty
    rules_text, examples_text = "", ""
    try:
        import feedback_store as _FS
        rules_text = _FS.rules_text()
        examples_text = _FS.examples_block({"item_kind": "sfx" if sfx_items else "vfx", "words": " ".join(str(w.get("text", "")) for w in words_src)[:400]}, 10)
    except Exception:  # noqa: BLE001 - the feedback store is optional context
        pass
    try:
        return _FJd.judge_clip(sfx_items, vfx_items, words_clip=words_src, beats=beats_src, audio_provider=audio_provider, trap_provider=trap_provider, laugh_marks=laugh_marks,
                               rules_text=rules_text, examples_text=examples_text, budget_usd=float(options.get("fx_judge_budget_usd", 0.02)),
                               use_audio=bool(options.get("fx_judge_audio", True)) and audio_provider is not None, n_rule_dropped=int(n_rule_dropped))
    except Exception as exc:  # noqa: BLE001
        log(f"fx_judge failed ({type(exc).__name__}: {str(exc)[:120]}): every optional SFX / VFX is dropped (fail closed)")
        empty["stats"] = {"error": f"{type(exc).__name__}: {str(exc)[:120]}"}
        return empty


def v8_review_record(*, slug: str, clip_id, duration: float, gates: list[dict], title: dict, cards: list[dict], proof_log: list[dict], t_of_src, sfx_events: list[dict],
                     vfx_items: list[dict], dropped: list[dict], overlay: dict, judge_stats: dict, limits: dict, beats: list[dict] | None = None, story: dict | None = None) -> dict:
    """The `rec` that review_sheet.build / write / handover_ok read (DESIGN f.1).  Times in OUTPUT seconds.  `beats` = plan["beats"]: each SFX / VFX row gets the `mood` and
    `combo_id` of its beat (tegas lucu 3) when the row has none."""
    meta = {str(b.get("id")): b for b in beats or [] if isinstance(b, dict)}
    for rows_ in (sfx_events, vfx_items):
        for r_ in rows_ or []:
            bm = meta.get(str(r_.get("beat_id"))) if isinstance(r_, dict) else None
            if bm:
                for k_ in ("mood", "combo_id"):
                    if r_.get(k_) is None and bm.get(k_):
                        r_[k_] = bm[k_]
    caption_cards = []
    for c in cards or []:
        ws = [w for w in c.get("words") or [] if w.get("start_out") is not None]
        if not ws:
            continue
        caption_cards.append({"s": float(ws[0]["start_out"]), "e": float(ws[-1]["end_out"]), "said": " ".join(str(w.get("changed_from") or w.get("text", "")) for w in ws),
                              "text": " ".join(str(w.get("shown", "")) for w in ws), "ts_src": ",".join(sorted({str(w.get("ts_src")) for w in ws if w.get("ts_src")})),
                              "ragu": [str(w.get("text")) for w in ws if w.get("ragu")]})
    ragu = []
    for c in cards or []:
        for w in c.get("words") or []:
            if w.get("ragu") and w.get("start_out") is not None:
                ragu.append({"t": round(float(w["start_out"]), 3), "word": str(w.get("text")), "reason": ",".join(w.get("reasons") or []) or "ragu", "pass_b": w.get("b") or "",
                             "glossary": ""})
    changes = [{"t": round(float(t_of_src(p["t"])), 3), "old": p.get("old"), "new": p.get("new"), "rule": p.get("rule")} for p in proof_log or []
               if p.get("accepted") and p.get("t") is not None]
    return {"clip_id": clip_id, "slug": slug, "duration": duration, "gates": gates, "title": title, "captions": {"cards": caption_cards, "changes": changes, "ragu": ragu},
            "sfx": sfx_events, "vfx": vfx_items, "dropped": dropped, "overlay": {k: overlay.get(k) for k in ("boxes", "applied", "method")}, "judge_stats": judge_stats,
            "limits": limits, "agent_checked_at": None, "story": story}


# ===========================================================================
def v8_in_cuts(t, cuts) -> bool:
    """True when source second `t` lies inside one of the plan's removed spans [(a, b)] (source seconds)."""
    try:
        t = float(t)
    except (TypeError, ValueError):
        return False
    return any(float(a) - 1e-6 <= t <= float(b) + 1e-6 for a, b in cuts or ())


def v8_kept_words(words: list[dict], cuts, *, s_key: str = "s", e_key: str = "e") -> list[dict]:
    """Story4 / WP8: the words that are still in the clip.  A word spoken inside a span the plan removed (`cuts`, source seconds) is not counted by the caption gates
    (ragu share, drift against pass A): the viewer never sees or hears it.  Words without a time are kept."""
    if not cuts:
        return list(words)
    out = []
    for w in words:
        try:
            mid = (float(w[s_key]) + float(w[e_key])) / 2.0
        except (KeyError, TypeError, ValueError):
            out.append(w)
            continue
        if not v8_in_cuts(mid, cuts):
            out.append(w)
    return out


def v8_sentence_cuts(pieces: list[tuple], fps: float, offset: float, teaser_on: bool) -> list[float]:
    """Output seconds of the CONTENT cuts between render pieces: a boundary where the next piece does not continue the same source frames (a jump cut or a plan cut).  A
    boundary inside a continuous stretch is only the camera changing shot (speaker crop, sub-shot, reaction) and is no cut in the sentence the viewer hears.  The teaser
    seam is left out like in `cut_times`."""
    out, acc = [], 0.0
    for k in range(len(pieces) - 1):
        pa, pb = pieces[k][0], pieces[k][1]
        acc += (pb - pa) / fps
        if teaser_on and abs(acc - offset) < 0.05:
            continue
        if pieces[k + 1][0] != pb:
            out.append(acc)
    return out


def v8_finish_quality(*, slug: str, outdir: Path, clip_id, duration: float, cards: list[dict], shift_s: float, q_in: dict, clip_start: float, hook: str, hook_source: str,
                      title_judge: dict | None, words_clip: list[dict], cut_times: list[float], out_total: float, sfx_rows: list[dict], vfx_items: list[dict],
                      dropped: list[dict], overlay: dict, judge_stats: dict, limits: dict, closed_loop_ran: bool, min_lift_db: float, cut_moves: list[dict],
                      t_of_src: Callable[[float], float], log: Callable[[str], None] = print, source_id: str = "", plan_opening: dict | None = None,
                      words_src: list[dict] | None = None, src_range: tuple[float, float] | None = None, teaser_src: dict | None = None, check_title: bool = False,
                      plan_cuts=None, sentence_cuts: list[float] | None = None, story: dict | None = None,
                      visible: dict | None = None, warnings: list[str] | None = None, beats: list[dict] | None = None) -> dict:
    """KUALITAS: the clip's quality record.  WP3b extras: `plan_opening` (the director's plan["opening"]: its title_check / sentence_complete are copied into `title`),
    `words_src` + `src_range` + `source_id` (a title without a judge verdict goes through ai_director.check_clip_title with the caption words and the glossary when `check_title`),
    `visible` (vfx.visible.measure result: gate vfx.visible).  Writes `<slug>-captions.json`, `<slug>-review.json` + `.md` (review_sheet) and `<slug>-quality.json`, returns
    {"status": "OK"|"NEEDS_REVIEW", "reasons", "gates", "captions", "title", "judge_stats", "overlay", "dropped", "review", "handover"}.  Never raises: a failure is a reason."""
    outdir = Path(outdir)
    q: dict = {"status": "OK", "reasons": [], "gates": [], "captions": {}, "title": {}, "judge_stats": judge_stats, "overlay": {k: overlay.get(k) for k in ("boxes", "applied", "method", "error")},
               "dropped": dropped, "review": {}, "handover": {}, "cut_moves": cut_moves}
    reasons: list[str] = q["reasons"]
    gates: list[dict] = q["gates"]

    def gate(gid: str, status: str, detail: str = "", hard: bool = True) -> None:
        gates.append({"id": gid, "status": status, "hard": hard, "detail": detail})
    try:
        import caption_asr as _CA
        asr = q_in.get("asr") or {}
        side = v8_caption_sidecar(cards, asr, q_in.get("proof_log") or [], str(q_in.get("status") or "legacy"), slug=slug, clip_start=clip_start, shift_s=shift_s, error=q_in.get("error"))
        words_out = [{"t": w["t"], "s": w["s"], "e": w["e"], "ts_src": w["ts_src"], "ragu": bool(w["ragu"]), "ragu_timing": bool(w.get("ragu_timing")), "src_s": w.get("src_s")}
                     for w in side["words"] if not (plan_cuts and w.get("src_s") is not None and v8_in_cuts(w["src_s"], plan_cuts))]       # Story4: a word inside a removed span is not in the clip
        (outdir / f"{slug}-captions.json").write_text(json.dumps(side, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        ref = [str(w.get("changed_from") or w.get("t") or "") for w in v8_kept_words(asr.get("words") or [], plan_cuts)]       # the pass-A text of the KEPT stretches only
        g1 = _CA.gate_timing_source(words_out)
        gate(g1["id"], g1["status"], g1["detail"])
        g2 = _CA.gate_accuracy(words_out, title=hook, ref_words=ref or None)
        gate(g2["id"], g2["status"], g2["detail"])
        n_timing = sum(1 for w in words_out if w["ragu_timing"])
        gate("captions.timing_confidence", "WARN" if words_out and n_timing / len(words_out) > 0.10 else ("PASS" if words_out else "SKIP"),
             f"{n_timing}/{len(words_out)} words with a doubtful timing", hard=False)
        if q_in.get("error"):
            reasons.append(f"caption_asr tidak jalan ({q_in['error']}): kata dari sumber lama, waktunya tidak terukur")
        for g in (g1, g2):
            if g["status"] == "FAIL":
                reasons.append(f"{g['id']}: {g['detail']}")
        q["captions"] = {"n_words": len(words_out), "n_ragu": sum(1 for w in words_out if w["ragu"]), "ragu_words": [{"t": w["s"], "word": w["t"], "reasons": w["ragu"]} for w in side["words"] if w["ragu"]],
                         "ts_src": side["meta"].get("ts_src_counts"), "status": q_in.get("status"), "proof_changes": sum(1 for p in (q_in.get("proof_log") or []) if p.get("accepted")),
                         "proof_rejected": sum(1 for p in (q_in.get("proof_log") or []) if not p.get("accepted")), "dropped_by_filter": len(asr.get("dropped") or []),
                         "unheard_spans": list(asr.get("unheard_spans") or []), "sidecar": f"{slug}-captions.json"}
        # ---- title / hook (hook_engine, WP4) -----------------------------------------------------------------------------------------------------------------
        wc = [{"t": str(w.get("text", "")), "s": float(w["start"]), "e": float(w["end"]), "ragu": bool(w.get("ragu"))} for w in words_clip if not str(w.get("text", "")).startswith("[")]
        pre = [str(w.get("t")) for w in (asr.get("pass_a") or []) if clip_start - 3.0 <= float(w.get("s", 1e9)) < clip_start]
        title = {"text": hook, "source": hook_source, "codes": [], "judge": title_judge}
        tc: dict = {}
        _HE = None
        try:
            import hook_engine as _HE
            tc = v8_title_check(hook, [{"t": w["t"], "s": w["s"], "e": w["e"]} for w in words_out], wc, source=hook_source, glossary=q_in.get("glossary"),
                                cut_times=cut_times if sentence_cuts is None else sentence_cuts, out_total=out_total,
                                judge=title_judge)
            if hook:
                v = _HE.validate_title(hook, wc, glossary=q_in.get("glossary"), ragu_tokens=[w["t"] for w in words_out if w["ragu"]], source=hook_source, pre_cut=pre)
                tc.update(ok=bool(v.get("ok")), codes=list(v.get("codes") or []), detail=dict(v.get("detail") or {}), hard=list(v.get("hard") or []), t1=bool(v.get("t1")))
        except Exception as exc:  # noqa: BLE001
            tc = {"error": f"{type(exc).__name__}: {str(exc)[:100]}"}
        if hook and check_title and words_src and src_range and not (isinstance(title_judge, dict) and "jelas" in title_judge):
            try:       # a Claude / P5 / owner plan has no director verdict: the same T1-T4 + second-model check the director runs (caption `ragu` words and the glossary included)
                import ai_director as _AD
                dchk = _AD.check_clip_title(hook, words_src, float(src_range[0]), float(src_range[1]), source_id=source_id, caption_words=asr.get("words") or [],
                                            glossary=q_in.get("glossary"), source=hook_source, teaser=teaser_src, use_judge=True)   # P5 v3 fix: always judge (was T1 only), the hook.title_clear gate fails an AI title without a verdict
                title["director_check"] = {k_: dchk.get(k_) for k_ in ("ok", "level", "codes", "mode", "why", "model", "cost")}
                if isinstance(dchk.get("judge"), dict) and "jelas" in dchk["judge"]:
                    title_judge = dchk["judge"]
                    title["judge"] = title_judge
                for c_ in dchk.get("codes") or []:
                    if c_ not in (tc.get("codes") or []):
                        tc.setdefault("codes", []).append(c_)
                        tc.setdefault("detail", {})[c_] = (dchk.get("detail") or {}).get(c_, "")
            except Exception as exc:  # noqa: BLE001 - the rules above already ran; the extra check is a refinement
                title["director_check"] = {"error": f"{type(exc).__name__}: {str(exc)[:100]}"}
        if isinstance(plan_opening, dict):
            title["plan_title_check"] = plan_opening.get("title_check")
            title["plan_sentence_complete"] = plan_opening.get("sentence_complete")
            psc = plan_opening.get("sentence_complete")
            if isinstance(psc, dict):
                gate("hook.sentence_plan", "PASS" if psc.get("ok") else "WARN",
                     str(psc.get("detail") or psc.get("reason") or "kalimat pertama utuh di rencana") + (f" (protect {plan_opening.get('protect')})" if plan_opening.get("protect") else ""), hard=False)
        title["codes"] = list(tc.get("codes") or [])
        title["detail"] = tc.get("detail") or {}
        sent = tc.get("sentence")
        if sent is not None:
            fs = [w["t"] for w in words_out if tc.get("first_sentence_end") is not None and w["e"] <= float(tc["first_sentence_end"]) + 1e-3]
            title["first_sentence"] = " ".join(fs)
            gate("hook.sentence_complete", "PASS" if sent.get("ok") else "FAIL", str(sent.get("detail") or sent.get("reason") or ""))
            if not sent.get("ok"):
                reasons.append(f"hook.sentence_complete: {sent.get('detail') or sent.get('reason')}")
        else:
            gate("hook.sentence_complete", "SKIP", "kalimat pertama tidak bisa dinilai")
        if hook:
            verdict = None
            if _HE is not None and isinstance(title_judge, dict) and "jelas" in title_judge:
                try:
                    verdict = _HE.judge_verdict(title_judge, t1=bool(tc.get("t1")))
                except Exception:  # noqa: BLE001
                    verdict = None
            hard_codes = [c for c in title["codes"] if c != "awal_menggantung"]
            owner = str(hook_source).lower() == "owner"
            if hard_codes:
                gate("hook.title_clear", "WARN" if owner else "FAIL", "; ".join(f"{c}: {title['detail'].get(c, '')}" for c in hard_codes), hard=not owner)
                if not owner:
                    reasons.append("judul: " + ", ".join(hard_codes))
            elif verdict is not None:
                gate("hook.title_clear", "PASS" if verdict["ok"] else ("WARN" if owner else "FAIL"), verdict["why"], hard=not owner)
                if not verdict["ok"] and not owner:
                    reasons.append(f"judul tidak lolos juri: {verdict['why']}")
            elif tc.get("t1") and not owner:
                gate("hook.title_clear", "FAIL", "judul diawali kata sambung dan belum ada putusan juri yang menyatakan lengkap")
                reasons.append("judul diawali kata sambung tanpa putusan juri")
            else:
                gate("hook.title_clear", "SKIP", "tidak ada putusan juri judul (aturan T1-T4 lolos)")
        q["title"] = title
        # ---- overlay / sfx ----------------------------------------------------------------------------------------------------------------------------------
        gate("frame.source_overlay", "SKIP", "timer sumber dibiarkan")        # the source timer is never covered (tegas lucu 3): nothing to judge, nothing depends on it
        if closed_loop_ran:
            low = [r for r in sfx_rows if r.get("final_lift_db") is not None and float(r["final_lift_db"]) + 1e-9 < min_lift_db and str(r.get("src")) != "user"]
            gate("sfx.audible", "FAIL" if low else "PASS", f"{len(sfx_rows)} SFX, lift minimum {min([float(r['final_lift_db']) for r in sfx_rows if r.get('final_lift_db') is not None] or [0]):.1f} dB (batas {min_lift_db:g})")
            if low:
                reasons.append(f"sfx.audible: {len(low)} SFX di bawah +{min_lift_db:g} dB")
        else:
            gate("sfx.audible", "SKIP", "tidak ada SFX / loudness loop tidak jalan")
        if visible is None:
            gate("vfx.visible", "SKIP", "pengukuran persepsi tidak dijalankan")
        elif visible.get("ok") is None:
            gate("vfx.visible", "SKIP", f"tidak terukur: {visible.get('skipped') or visible.get('error')}")
        else:
            vd = visible.get("verdict") or {}
            mand = [r for r in visible.get("rows") or [] if r.get("level") == "hard"]
            det = "; ".join(f"{r.get('preset')}@{r.get('t')}: vis_s {r.get('vis_s')} presence {r.get('presence')} b05 {r.get('b05')} s3 {r.get('s3')}" for r in mand)
            gate("vfx.visible", "PASS" if vd.get("ok") else "FAIL", det or f"{vd.get('n_visible')}/{vd.get('n')} efek terlihat")
            if not vd.get("ok"):
                reasons.append("vfx.visible: efek wajib tidak cukup terlihat (" + ", ".join(f"{r.get('preset')}@{r.get('t')}" for r in vd.get("hard_fail") or []) + ")")
            q["vfx_visible"] = {"verdict": {k_: vd.get(k_) for k_ in ("ok", "n", "n_visible", "n_mandatory")}, "rows": visible.get("rows"), "noise": visible.get("noise")}
        if judge_stats.get("unjudged"):
            reasons.append("SFX/VFX belum dinilai juri (juri mati): klip ditandai unjudged")
        if judge_stats.get("unreliable"):
            reasons.append("juri audio tidak bisa dipercaya di klip ini (perangkap dry-vs-dry): SFX dinilai juri teks")
        # ---- review sheet -------------------------------------------------------------------------------------------------------------------------------------
        import review_sheet as _RS
        rec = v8_review_record(slug=slug, clip_id=clip_id, duration=duration, gates=gates, title=title, cards=cards, proof_log=q_in.get("proof_log") or [], t_of_src=t_of_src,
                               sfx_events=sfx_rows, vfx_items=vfx_items, dropped=dropped, overlay=overlay, judge_stats=judge_stats, limits=limits, beats=beats, story=story)
        rec["warnings"] = list(warnings or [])                      # hard warnings of the review sheet (ending_incomplete ...)
        for w_ in rec["warnings"]:
            reasons.append(w_)
        rv = _RS.write(rec, outdir / f"{slug}-review.json", outdir / f"{slug}-review.md")
        q["review"] = {"json": f"{slug}-review.json", "md": f"{slug}-review.md", "lint": rv.get("lint"), "dropped_summary": rv.get("dropped_summary")}
        q["handover"] = rv.get("handover") or {}
        for f in rv.get("lint") or []:
            if f.get("code") == "ragu_awal":
                reasons.append(f"kata ragu di 3 dtk pertama: {f.get('detail')}")
    except Exception as exc:  # noqa: BLE001 - the quality record is documentation + a verdict, never a reason to lose the render
        reasons.append(f"catatan kualitas gagal ditulis ({type(exc).__name__}: {str(exc)[:100]})")
        log(f"quality record failed ({type(exc).__name__}: {str(exc)[:160]})")
    reasons[:] = list(dict.fromkeys(reasons))
    if reasons:
        q["status"] = "NEEDS_REVIEW"
    try:
        (outdir / f"{slug}-quality.json").write_text(json.dumps(q, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    except OSError:
        pass
    log(f"quality: {q['status']}" + (f" ({'; '.join(reasons)[:300]})" if reasons else ""))
    return q


def _render_clip_v2_impl(project: dict, candidate: dict, words: list[dict], root: Path = ROOT,
                   out_name: str | None = None, laugh_marks: list[float] | None = None,
                   framing_overrides: dict | None = None, edit_plan=None,
                   log: Callable[[str], None] = print) -> dict:
    """Render the improved vertical clip. `words` = accurate clip-relative word dicts (already corrected)."""
    import template_render as _TR
    options = v2_options(project, candidate)
    tpl = _TR.tpl_of(options)
    if tpl is not None:
        log(f"template: {tpl['id']} (engine {tpl['layout']['engine']})")
        if tpl["layout"]["engine"] == "vtuber":
            _vt = _TR.vtuber_module()
            log("vtuber_layout.py found: " + ", ".join(n for n in ("plan_layout", "render_comic_captions", "make_cutaway") if hasattr(_vt, n))
                if _vt is not None else "vtuber_layout.py not found: speaker_crop fallback (comic captions / cutaways of the template still apply)")
    fps = int(options["fps"])
    source = (Path(root) / project["source_path"]).resolve()
    start = float(candidate["source_start"])
    info = dict(_source_info(source))
    src_fps = float(info.get("fps") or 25.0)
    if options.get("frame_exact_cuts", True) and abs(src_fps - fps) < 0.01:
        # snap the clip start to the first source frame at/after it: output frame n == source frame (k + n), no phase offset,
        # so a cut on the source frame grid is a cut on the output frame grid (shift <= 1 frame, audio uses the same start)
        start = math.ceil(start * src_fps - 1e-6) / src_fps
    full = float(candidate["source_end"]) - start
    if options.get("auto_burnin") and keeps_source_timer(tpl):
        log("auto_burnin: podcast template keeps the source timer visible, no crop around the timecode strip")
    elif options.get("auto_burnin") and not int(options.get("crop_max_y") or 0) and not int(options.get("crop_min_y") or 0):
        strip = v4_detect_burnin(source, source.parent / "burnin.json", log=log)
        if strip.get("crop_max_y"):
            options["crop_max_y"] = int(strip["crop_max_y"])
        if strip.get("crop_min_y"):
            options["crop_min_y"] = int(strip["crop_min_y"])
    if int(options.get("crop_max_y") or 0) > 0:
        info["crop_max_y"] = int(options["crop_max_y"])
    if int(options.get("crop_min_y") or 0) > 0:
        info["crop_min_y"] = int(options["crop_min_y"])
    auto_any = any(options.get(k) for k in V4_AUTO_ON)
    q_in = candidate.get("_q") if isinstance(candidate.get("_q"), dict) else {}       # KUALITAS: what render_clip_v2 prepared (caption source, proofread log, glossary)
    q_on = bool(options.get("quality_mode"))
    q_aligned = v8_is_aligned(words)                                                  # every spoken word carries a measured timing (caption_asr): nothing may re-time them
    q_glossary = q_in.get("glossary")
    q_dropped: list[dict] = []              # every SFX / VFX the render refused, with the reason (review sheet: "yang kubuang dan kenapa")
    q_judge_stats: dict = {}
    for d_ in ((q_in.get("asr") or {}).get("dropped") or []):          # words the language / hallucination filter threw out of the captions
        q_dropped.append({"_type": "caption", "kind": "caption", "reject": str(d_.get("reason")), "reject_detail": f"kata '{d_.get('t')}' dibuang dari caption ({d_.get('reason')})",
                          "t": d_.get("s"), "t_out": max(0.0, float(d_.get("s") or 0.0) - float(candidate["source_start"]))})
    if auto_any:   # Whisper writes laughter as emoji / punctuation-only tokens: they are not speech
        words = [dict(w, text="[tertawa]") if not re.search(r"\w", w["text"]) else w for w in words]
    slug = out_name or ("v2-" + re.sub(r"[^a-z0-9]+", "-", candidate["id"].lower()).strip("-")[:48])
    seed_key = str(options.get("sfx_seed") or slug)         # P5: --sfx-seed makes the SFX variants / end sting independent of the slug
    outdir = Path(root).resolve() / "clipper" / "renders" / slug
    outdir.mkdir(parents=True, exist_ok=True)
    work = outdir / "work"
    work.mkdir(exist_ok=True)
    if candidate.get("_whisper_filter") is not None:       # words removed by the hallucination filter -> QA log (clip_qa prints them)
        try:
            (outdir / f"{slug}-whisper-filter.json").write_text(json.dumps(candidate["_whisper_filter"], ensure_ascii=False, indent=1), encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    raw_plan = v2_load_plan(edit_plan if edit_plan is not None else candidate.get("edit_plan"))
    plan_topic = str(raw_plan.get("topic") or "")
    plan_titles = {k: str(raw_plan.get(k) or "") for k in ("title_en", "title_id")}
    if tpl is not None:
        try:
            raw_plan = _TR.prepare_plan_stickers(raw_plan, tpl, work, words, log)
        except Exception as exc:  # noqa: BLE001
            log(f"template sticker prep failed ({type(exc).__name__}: {exc})")
    if any(isinstance(x, dict) and x.get("gen") for x in (raw_plan.get("stickers") or [])):
        try:
            import sticker_gen
            raw_plan = sticker_gen.resolve_plan_stickers(raw_plan, log=log)
        except Exception as exc:  # noqa: BLE001
            log(f"sticker_gen unavailable ({type(exc).__name__}): generated stickers dropped")
    plan = v2_validate_plan(raw_plan, start, full, log)
    if str(options.get("intro_mode", "cold_open")) != "cold_open" and plan.get("cold_open"):
        log(f"intro.mode={options.get('intro_mode')}: the plan's cold open is ignored (no flash-forward)")
        plan.pop("cold_open")
    if str(options.get("intro_mode", "cold_open")) != "teaser" and plan.get("teaser"):
        log(f"intro.mode={options.get('intro_mode')}: the plan's teaser is ignored")
        plan.pop("teaser")
    begin = float(plan.get("begin", 0.0))

    dialogue = outdir / f"{slug}-dialogue-processed.wav"
    _create_dialogue_stem(source, dialogue, start, full, project.get("audio_processing", {}))
    db = v2_db_envelope(dialogue)
    if auto_any and not q_aligned:      # (aligned words are measured: shrinking them would be an invented timing)
        words = v6_tighten_stretched_words(words, db, log)

    # ---- range / end ------------------------------------------------------
    laugh = sorted(laugh_marks or [])
    laugh_spans: list[tuple[float, float]] = []
    if auto_any:
        laugh_spans = v4_detect_laughs(words, db, laugh, full)
        onsets = []
        for mark in laugh:      # a laugh cannot start before the sentence that triggered it is finished
            spoken = [w for w in words if w["start"] < mark + 0.1 and not w["text"].startswith("[")]
            onsets.append(max(mark, spoken[-1]["end"] if spoken and spoken[-1]["end"] - mark < 0.7 else mark))
        for ls_, _le in laugh_spans:
            if all(abs(ls_ - o) > 0.6 for o in onsets):
                onsets.append(ls_)
        laugh = sorted(onsets)
        log("laughter spans: " + ", ".join(f"{a:.2f}-{b:.2f}" for a, b in laugh_spans))
    end = full
    if "end_punch" in plan:
        ep = plan["end_punch"]
        end = ep + float(options["end_tail"])
        following = [w["start"] for w in words if w["start"] > ep + 0.15 and w["start"] - 0.05 < end]
        if following:
            end = min(end, min(following) - 0.05)
        end = min(full, max(ep + 0.2, min(full, end)))     # never past the range: a locked range ends at its own end (the dialogue stem has exactly `full` seconds)
    elif options["smart_end"] and laugh:
        last = laugh[-1]
        floor = sorted(db)[int(len(db) * 0.35)]
        k = int(last / 0.02)
        while k < len(db) and db[k] > floor + 3 and (k * 0.02 - last) < 2.5:
            k += 1
        end = k * 0.02 + float(options["end_tail"])
        following = [w["start"] for w in words if w["start"] > last + 0.3 and w["start"] - 0.05 < end]
        if following:
            end = min(end, min(following) - 0.05)
        end = max(last + 0.5, min(full, max(end, last + 0.9)))
        following = [w["start"] for w in words if w["start"] > last + 0.3 and w["start"] - 0.05 < end]
        if following:
            end = min(end, min(following) - 0.05)
    tail_done = False
    ending_mode = str(options.get("ending_mode", "semantic"))
    ending_info: dict = {"mode": ending_mode, "method": "punchline" if ending_mode == "punchline" else None}
    can_tail = "end_punch" in plan or bool(options["smart_end"] and laugh)
    if ending_mode == "semantic" and can_tail:
        base_s = plan.get("end_punch", end)
        sem_end, sinfo = v5_semantic_end(words, base_s, options, full, begin, plan.get("ending"), laugh_spans, log)
        ending_info.update(sinfo)
        ending_info["punchline_clip_s"] = round(base_s, 2)
        if sem_end is not None:
            end, tail_done = sem_end, True
            log(f"semantic ending ({sinfo.get('method')}): punchline {base_s:.2f} -> end {end:.2f} (+{end - base_s:.1f} s) complete={sinfo.get('complete')} {sinfo.get('why', '')[:120]}")
    if not tail_done and ending_mode != "punchline" and float(options.get("tail_extend_s", 0)) > 0 and can_tail:
        base = plan.get("end_punch", end)
        chosen = v4_tail_end(words, base, options, full)
        if chosen is not None:
            nxt_w = [w["start"] for w in words if w["start"] > chosen + 0.02 and not w["text"].startswith("[")]
            tail = min(0.35, max(0.1, (nxt_w[0] - chosen - 0.05) if nxt_w else 0.35))
            log(f"tail_extend: punchline end {base:.2f} -> last phrase ends {chosen:.2f} (+{chosen - base:.1f} s), tail {tail:.2f} s")
            end, tail_done = min(full, chosen + tail), True
            ending_info["method"] = ending_info.get("method") or ("tail_extend_s fallback" if ending_mode == "semantic" else "fixed tail")
    ending_info["end_clip_s"] = round(end, 2)
    ending_info["end_source_s"] = round(start + end, 2)
    if (options.get("auto_reaction") or options.get("laugh_trim")) and not tail_done:
        near_end = [(a, b) for a, b in laugh_spans if end - 3.0 <= a < end]
        if near_end:
            la, lb = near_end[-1]
            cap_end = min(lb, la + 1.4) + float(options.get("end_after_laugh_max", 0.5))
            if cap_end < end and cap_end > la + 0.5:
                log(f"end capped: last laugh {la:.2f}-{lb:.2f} + {options.get('end_after_laugh_max', 0.5)} s tail: {end:.2f} -> {cap_end:.2f}")
                end = cap_end
    # P1.4: the cut lands at least end_min_after_word_s after the last spoken word that starts before it (no cut into a word, no clipped breath/laugh onset)
    spoken_ = sorted((w for w in words if not str(w["text"]).startswith("[")), key=lambda w: w["start"])
    min_after_ = float(options.get("end_min_after_word_s", 0.25))
    for _k in range(12):
        lw_ = [w for w in spoken_ if w["start"] < end - 0.001]
        if not lw_:
            break
        lw_ = lw_[-1]
        if lw_["end"] + min_after_ <= end + 1e-6:
            break
        new_end_ = min(full, lw_["end"] + min_after_)
        if new_end_ <= end + 1e-6:
            break
        log(f"end guard: last word '{lw_['text']}' ends {lw_['end']:.2f}, cut moved {end:.2f} -> {new_end_:.2f} (>= {min_after_:.2f} s after the word)")
        end = new_end_
        ending_info["end_guard"] = round(end, 2)
    ending_info["end_clip_s"] = round(end, 2)
    ending_info["end_source_s"] = round(start + end, 2)
    log(f"end at clip t={end:.2f}s (source {start + end:.2f})")

    # ---- cuts --------------------------------------------------------------
    speech = [(w["start"], w["end"]) for w in words if not w["text"].startswith("[")]
    for extra in (candidate.get("speech_hints") or []):
        speech.append((float(extra[0]), float(extra[1])))
    motion = None
    if options.get("jump_cuts") and options.get("keep_action", True):
        try:
            motion = v2_motion_profile(source, start, full)
        except Exception as exc:  # noqa: BLE001 - motion is an optimisation, never a reason to fail a render
            log(f"motion profile skipped: {exc}")
    keep_pauses_ = list(plan.get("keep_pauses") or [])
    comedy_gaps = None
    if options.get("cut_guard"):       # KUALITAS: the comedic gap after a trigger word stays >= 0.7 s, the first sentence is never jump-cut
        comedy_gaps = v8_comedy_gap_times(plan, start)
        protect_rng_ = v8_opening_protect(raw_plan, start, full)       # the director's own span of the first sentence (WP4) wins over the words-derived pauses
        if not protect_rng_:
            keep_pauses_ += v8_first_sentence_protect(words, begin)
        else:
            log(f"first sentence protected from jump cuts: clip {protect_rng_[0][0]:.2f}-{protect_rng_[0][1]:.2f} s (plan opening.protect)")
    else:
        protect_rng_ = []
    segments = v2_plan_cuts(full, end, speech, db, options, protect=laugh, begin=begin,
                            keep_pauses=keep_pauses_ or plan.get("keep_pauses"), motion=motion, comedy_gaps=comedy_gaps, comedy_keep=Q_COMEDY_GAP_KEEP_S,
                            protect_ranges=protect_rng_)
    plan_cut_rows: list[dict] = []
    if plan.get("cuts"):       # the plan's own cuts (source spans it removes) are subtracted from the kept segments; word-edge snap, then the usual cut guard
        segments, plan_cut_rows = v8_apply_plan_cuts(segments, plan["cuts"], words, fps, protect=protect_rng_)
        log(f"plan cuts: {len(plan['cuts'])} spans removed, kept {sum(b - a for a, b in segments) / fps:.2f} s of {end - begin:.2f} s in {len(segments)} segments; snapped: "
            f"{[r_['cut'] + r_['used'] for r_ in plan_cut_rows if r_['moved']]}")
    laugh_report: list[dict] = []
    if options.get("laugh_trim") and laugh_spans:
        segments, laugh_report = v4_trim_laugh_gaps(segments, laugh_spans, words, db, fps, begin=begin)
        for r_ in laugh_report:
            log(f"laugh_trim: laugh {r_['laugh']} removed clip {r_['removed']} (flat={r_['flat']} quiet={r_['quiet']})")
    cut_moves: list[dict] = []
    if options.get("cut_guard"):       # KUALITAS K0 item 7: a jump cut never lands inside a word (the 'Ingat' cut at 4488.08)
        segments, cut_moves = v8_guard_cuts(segments, words, fps)
        for m_ in cut_moves:
            log(f"cut guard: {m_['kind']} of a segment moved {m_['from']:.3f} -> {m_['to']:.3f} s (it was inside the word {m_['word']})")
    min_out_info: dict | None = None
    if options.get("jump_cuts") and options.get("min_out_enforce", True) and len(segments) > 1 and not plan_cut_rows:
        # P5 v4 (C): the OUTPUT (what duration.min measures, teaser and end hold excluded) is at least the minimum: pauses are given back before the clip falls short
        need_out_ = float(options.get("min_out_s") or (40.0 if candidate.get("singing") else 35.0)) + 0.1
        prio_ = list(comedy_gaps or []) + [float(a_) for a_, _b in laugh_spans]
        segments, min_out_info = v8_restore_pauses(segments, need_out_, fps, prio_times=prio_)
        if min_out_info["restored_s"] > 0 or min_out_info["short_by_s"] > 0:
            log(f"min output duration: kept {min_out_info['before_s']:.2f} s < {need_out_:.2f} s -> gave back {min_out_info['restored_s']:.2f} s of the {min_out_info['removed_s']:.2f} s of removed pauses "
                f"(next to punchlines / laughs first: {min_out_info['prio_restored']}), output {min_out_info['after_s']:.2f} s"
                + (f"; STILL {min_out_info['short_by_s']:.2f} s short: the range itself is too short" if min_out_info["short_by_s"] > 0 else ""))
    main_segments = list(segments)
    tz_opts = teaser_opts(options)
    teaser_text = str(plan.get("opening_hook") or plan.get("hook_title") or candidate.get("hook") or "").strip()
    teaser_rng = plan.get("teaser") if (str(options.get("intro_mode")) == "teaser" and tz_opts and teaser_text) else None
    teaser_on = bool(teaser_rng)
    cold = teaser_rng or plan.get("cold_open")
    offset = 0.0
    cold_frames = None
    if cold:
        cold_frames = (round(cold[0] * fps), round(cold[1] * fps))
        if options.get("cut_guard"):       # the flash-forward / teaser range starts and ends on a word edge too
            g_cold, mv_cold = v8_guard_cuts([cold_frames], words, fps)
            if g_cold:
                cold_frames = tuple(g_cold[0])
                cut_moves += [dict(m_, cold=True) for m_ in mv_cold]
                for m_ in mv_cold:
                    log(f"cut guard: the cold open / teaser {m_['kind']} moved {m_['from']:.3f} -> {m_['to']:.3f} s (inside the word {m_['word']})")
        segments = [cold_frames] + main_segments
        offset = (cold_frames[1] - cold_frames[0]) / fps
    out_total = sum(b - a for a, b in segments) / fps
    log(f"segments (frames @{fps}): {segments}  -> {out_total:.2f}s")
    sfx_raw_n = len(plan.get("sfx") or [])
    if options.get("sfx_justify") and "sfx" in plan:
        # KUALITAS K3: every SFX of the plan needs a justification (beat role, an aligned trigger word + time, why this sound) and must fit the REAL cut plan: validated on the
        # source clock against the aligned words, the beats and the intervals the jump cuts remove.  The rest is dropped here with its reason (review sheet).
        kept_s, dropped_s = v8_sfx_check(plan["sfx"], words, plan.get("beats") or [], main_segments, fps, start, float(candidate["source_start"]), full, required=True,
                                         to_out=lambda tc: v2_remap_soft(tc, main_segments, fps) + offset)
        plan["sfx"] = [dict(k_, t=float(k_["t_src"]) - start) for k_ in kept_s]
        q_dropped += dropped_s
        for d_ in dropped_s:
            log(f"sfx dropped: {d_.get('kind')} at {d_['t_out']:.2f} s ({d_['reject']}: {d_['reject_detail']})")

    # ---- shots / framing --------------------------------------------------
    bounds = v2_detect_shots(source, start, full)
    framing = [None] * (len(bounds) - 1)
    shot_notes: list[dict] = []
    if options["framing"] and options.get("auto_framing"):
        framing, shot_notes = v4_analyze_shots(source, start, bounds, audio_db=db, info=info, options=options, log=log)
        for n_ in shot_notes:
            if n_.get("reason") or n_.get("conf") is not None:
                log(f"shot {n_['a']:.2f}-{n_['b']:.2f}: conf {n_.get('conf')} {n_.get('reason', '')} {('tiles ' + str(n_['tiles'])) if n_.get('tiles') else ''}")
    elif options["framing"]:
        framing = v2_analyze_framing(source, start, bounds, audio_db=db)
    for idx, override in {**(candidate.get('framing_overrides') or {}), **(framing_overrides or {})}.items():
        framing[int(idx)] = override
    true_cuts: list[int] = []
    if options.get("frame_exact_cuts", True) and abs(src_fps - fps) < 0.01:
        true_cuts = v2_frame_cuts(source, start, full, fps)
        snapped = [bounds[0]]
        for x in bounds[1:-1]:
            f0 = round(x * fps)
            near = [c for c in true_cuts if abs(c - f0) <= 2]
            snapped.append((min(near, key=lambda c: abs(c - f0)) if near else f0) / fps)
        snapped.append(bounds[-1])
        bounds = snapped
    log("shots: " + "; ".join(f"{a:.2f}-{b:.2f}:{'blur' if f is None else 'cx%d cy%d fh%d' % (f['cx'], f['cy'], f['fh'])}"
                              for (a, b), f in zip(zip(bounds, bounds[1:]), framing)))

    def shot_of(frame: int) -> int:
        for i, (s0, s1) in enumerate(zip(bounds, bounds[1:])):
            if round(s0 * fps) <= frame < round(s1 * fps):
                return i
        return len(bounds) - 2

    pieces = []  # (a_frame, b_frame, shot_index, tight)
    tight = False
    for a, b in segments:
        cuts = [round(x * fps) for x in bounds[1:-1] if a < round(x * fps) < b]
        edges = [a] + cuts + [b]
        for j, (pa, pb) in enumerate(zip(edges, edges[1:])):
            shot = shot_of(pa)
            if j == 0 and pieces and pieces[-1][2] == shot:
                tight = tight if options.get("auto_subshots") else not tight  # jump cut inside one shot: alternate tighter framing (legacy)
            else:
                tight = False
            pieces.append((pa, pb, shot, tight))
    pf = [framing[sh] for _a, _b, sh, _t in pieces]      # face dict (or None = wide layout) of every piece
    react_flags = [False] * len(pieces)
    reactions: list[dict] = []
    tight_k = 0.87 if options.get("auto_subshots") else 0.9
    tight_floor = 500 if options.get("auto_subshots") else None
    # ---- reaction cuts first (calm rhythm: to a DIFFERENT person only, <= max_reactions, >= reaction_min s, they replace sub-shot cuts)
    if options.get("auto_reaction") and laugh_spans:
        det_r = v4_yunet(info["width"], info["height"])
        last_r = -99.0
        min_piece_f = round(float(options["sub_min_piece"]) * fps)
        for ls_, le_ in laugh_spans:
            if len(reactions) >= int(options.get("max_reactions", 2)) or ls_ - last_r < 4.0 or ls_ < begin + 1.5 or le_ - ls_ < 0.6:
                continue
            r0 = round((ls_ + 0.10) * fps)
            r1 = r0 + round(max(float(options["reaction_min"]), min(1.6, le_ - ls_)) * fps)
            idx = next((i for i, (pa, pb, _s, _t) in enumerate(pieces) if pa <= r0 < pb and not react_flags[i]), None)
            if idx is None or pf[idx] is None or int(pf[idx].get("faces_in_shot", 1)) < 2 or pf[idx].get("tile"):
                continue
            pa, pb, shot, tg = pieces[idx]
            if 0 < r0 - pa < min_piece_f:
                continue          # would leave a sliver of the speaker in front of the reaction
            r1 = min(r1, pb)
            if pb - r1 < min_piece_f:
                r1 = pb
            if r1 - r0 < round(float(options["reaction_min"]) * fps):
                continue
            react = v4_pick_reaction(source, start, r0 / fps, r1 / fps, pf[idx], info, det_r)
            if react is None:
                continue
            parts = []
            if r0 > pa:
                parts.append(((pa, r0, shot, tg), pf[idx], False))
            parts.append(((r0, r1, shot, False), react, True))
            if r1 < pb:
                parts.append(((r1, pb, shot, tg), pf[idx], False))
            pieces[idx:idx + 1] = [p_ for p_, _f, _r in parts]
            pf[idx:idx + 1] = [f_ for _p, f_, _r in parts]
            react_flags[idx:idx + 1] = [r_ for _p, _f, r_ in parts]
            reactions.append({"t": round(r0 / fps, 2), "end": round(r1 / fps, 2), "cx": round(react["cx"]), "cy": round(react["cy"]), "score": react.get("reaction")})
            last_r = ls_
            log(f"reaction cut at clip {r0 / fps:.2f}-{r1 / fps:.2f} -> face ({react['cx']:.0f},{react['cy']:.0f}) fh {react['fh']:.0f}")
    # ---- calm scale schedule: <= 1 scale change per shot (one-way push-in), never back, >= sub_min_piece per piece, on phrase boundaries
    if options.get("auto_subshots"):
        word_frames = sorted({round(w["start"] * fps) for w in words if not w["text"].startswith("[")})
        pieces, pf, react_flags, sched = v4_schedule_scales(pieces, pf, react_flags, word_frames, fps,
                                                           float(options["sub_min_piece"]), float(options["sub_spacing"]))
        for line_ in sched:
            log("auto_subshots: " + line_)
    # ---- two_up: stacked two-person layout while two people talk to each other (two_up.py).  Off / thin evidence = the old framing, untouched.
    import two_up as _TU
    tu_cfg = _TU.cfg_of(options)
    tu_geo: dict[int, dict] = {}
    tu_report: dict = {"mode": tu_cfg["mode"], "pieces": [], "shots": {}}
    if tu_cfg["mode"] == "auto" and options.get("framing") and options.get("auto_framing") and shot_notes:
        _bak = (list(pieces), list(pf), list(react_flags))
        try:
            diar_ = None
            try:
                diar_ = json.loads((Path(source).parent / "speakers_diar.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                diar_ = None
            hook_txt_ = str(plan.get("hook_title") or candidate.get("hook") or "").strip()
            title_est_ = (max(int(1920 * float(options["hook_top_frac"])) + 4, 160) + 240) if (options.get("big_hook") and hook_txt_) else None
            tu_shots = _TU.analyze_shots(source, start, bounds, shot_notes, [(pa / fps, pb / fps) for pa, pb, _s, _t in pieces], info, tu_cfg, diar_, title_est_, log)
            if tu_shots:
                pieces, origin_ = _TU.split_at_runs(pieces, tu_shots, fps, tu_cfg, db)
                pf = [pf[o_] for o_ in origin_]
                react_flags = [react_flags[o_] for o_ in origin_]
                o_acc, pcs_ = 0.0, []
                for i_, (pa, pb, shot_, _t) in enumerate(pieces):
                    pcs_.append({"t0": pa / fps, "t1": pb / fps, "o0": o_acc, "o1": o_acc + (pb - pa) / fps, "shot": shot_, "react": bool(react_flags[i_]),
                                 "fixed": bool(teaser_on and o_acc < offset - 1e-6)})
                    o_acc += (pb - pa) / fps
                tu_plan = _TU.plan_pieces(pcs_, tu_shots, tu_cfg)
                for i_, q_ in enumerate(tu_plan):
                    shot_ = pieces[i_][2]
                    sh_ = tu_shots.get(shot_) or {}
                    if q_["mode"] == "two" and sh_.get("pair"):
                        pr_ = sh_["pair"]
                        tu_geo[i_] = {"top": q_["top"], "bottom": q_["bottom"], "ct": pr_["crops"][(q_["top"], "top")], "cb": pr_["crops"][(q_["bottom"], "bottom")],
                                      "face_top": pr_[q_["top"]], "face_bottom": pr_[q_["bottom"]]}
                    elif q_["mode"] == "group" and sh_.get("people"):
                        gf_ = _TU.group_face(sh_["people"], info)
                        if gf_ is not None and pf[i_] is not None:
                            if pf[i_].get("track"):        # a handheld wide shot drifts: the group crop follows the old pick's track, shifted onto the middle of the two people
                                dx_ = gf_["cx"] - float(pf[i_]["cx"])
                                gf_ = dict(gf_, track=[(tt_, c_ + dx_) for tt_, c_ in pf[i_]["track"]], static=False)
                            pf[i_] = gf_
                    elif q_["mode"] == "single" and q_.get("pick") and sh_.get("pair") and pf[i_] is not None:
                        who_ = sh_["pair"][q_["pick"]]
                        if math.hypot(who_["cx"] - pf[i_]["cx"], who_["cy"] - pf[i_]["cy"]) > 0.8 * max(who_["fh"], pf[i_]["fh"]):
                            pf[i_] = {k_: v_ for k_, v_ in dict(pf[i_], cx=who_["cx"], cy=who_["cy"], fh=who_["fh"], n=who_["n"], static=True,
                                                                fallback="two_up pick", conf=max(0.6, float(pf[i_].get("conf", 0.6)))).items() if k_ not in ("track",)}
                    tu_report["pieces"].append({"i": i_, "src": [round(pieces[i_][0] / fps, 2), round(pieces[i_][1] / fps, 2)], "mode": q_["mode"], "top": q_.get("top"),
                                                "pick": q_.get("pick"), "why": q_["why"]})
                tu_report["shots"] = {str(k_): {"kind": v_["kind"], "runs": [{**r_, "s": round(r_["s"], 2), "e": round(r_["e"], 2)} for r_ in v_["runs"]],
                                                "map_conf": v_["map_conf"], "mapping": v_["mapping"]} for k_, v_ in tu_shots.items()}
                log(f"two_up: {len(tu_geo)} of {len(pieces)} pieces stacked " + "; ".join(f"{r_['src'][0]:.1f}-{r_['src'][1]:.1f} {r_['mode']}" for r_ in tu_report["pieces"]))
        except Exception as exc:  # noqa: BLE001 - the layout is an extra: any failure keeps the old framing
            log(f"two_up failed ({type(exc).__name__}: {str(exc)[:160]}); the old framing stays")
            pieces, pf, react_flags = _bak
            tu_geo = {}
    out_starts_early, acc_e = [], 0
    for pa, pb, _, _ in pieces:
        out_starts_early.append(acc_e / fps)
        acc_e += pb - pa
    # frames of another (sub-0.3 s, undetected) shot at a piece edge: hold the neighbouring good frame instead of showing them
    holds = [(0, 0)] * len(pieces)
    if true_cuts:
        bound_frames = {round(x * fps) for x in bounds[1:-1]}
        extra = [c for c in true_cuts if c not in bound_frames]
        for i, (pa, pb, _sh, _t) in enumerate(pieces):
            lead = tail = 0
            for c in extra:
                if pa < c < pb:
                    if c - pa <= 8:
                        lead = max(lead, c - pa)
                    elif pb - c <= 5:
                        tail = max(tail, pb - c)
            holds[i] = (lead, tail)
        if any(h != (0, 0) for h in holds):
            log("held frames (undetected sub-shot at a piece edge): " + str([(i, h) for i, h in enumerate(holds) if h != (0, 0)]))
    cut_times, acc = [], 0.0
    for pa, pb, _, _ in pieces[:-1]:
        acc += (pb - pa) / fps
        if not (teaser_on and abs(acc - offset) < 0.05):
            cut_times.append(acc)

    # ---- captions / zooms / stickers (output time) ------------------------
    plan_keys = plan.get("keywords")

    def finish_card(card):
        card["keyword"] = v2_pick_keyword(card["words"])
        if plan_keys is not None:
            marked = {j for j, w in enumerate(card["words"]) if w["shown"].strip("?!'-").lower() in plan_keys}
            card["keywords"] = marked
            card["keyword"] = min(marked) if marked else None
        else:
            card["keywords"] = {card["keyword"]} if card["keyword"] is not None else set()
        return card

    def retime(card_list, to_out, hard_end):
        kept_cards = []
        for card in card_list:
            nw = []
            for cw in card["words"]:
                s_out, e_out = to_out(cw["start"]), to_out(cw["end"])
                if cw["start"] >= hard_end[1] or cw["start"] < hard_end[0] or s_out >= out_total - 0.05:
                    continue
                nw.append({**cw, "start_out": s_out, "end_out": max(s_out + 0.06, min(e_out, out_total))})
            if nw:
                if len(nw) != len(card["words"]):      # a word fell off the card (cut away): the line breaks measured for the whole card no longer fit
                    for k_ in ("lines", "size", "seg"):
                        card.pop(k_, None)
                card["words"] = nw
                kept_cards.append(finish_card(card))
        return kept_cards

    if plan.get("cuts"):      # words spoken inside a span the plan removed are not in the output: no caption (they would collapse into one flash card at the seam)
        words_cap = [w for w in words if v2_remap((float(w["start"]) + float(w["end"])) / 2, main_segments, fps) is not None or str(w["text"]).startswith("[")]
    else:
        words_cap = words
    cap_words = int(tpl["captions"]["words_per_card"]) if tpl else 3
    cap_symbols = bool(tpl and tpl["captions"]["number_highlight"])
    if q_aligned:      # KUALITAS K1.8: phrase segmentation (negation / "yang" / names / number + unit stay together, <= 2 lines, no overlap, no card > 0.10 s before its word)
        import caption_segment as _CS
        seg_words = [{**w, "t": str(w["text"]), "s": float(w["start"]), "e": float(w["end"])} for w in words_cap if not str(w["text"]).startswith("[")]
        raw_cards = _CS.segment(seg_words, max_words=cap_words, glossary=q_glossary, symbols=cap_symbols, keyword_fn=v2_pick_keyword, fps=float(fps),
                                size=int(options.get("caption_size", 96)), min_size=int(options.get("caption_min_size", 80)))
        for c_ in raw_cards:
            c_["seg"] = True
    else:
        raw_cards = v2_build_cards(words_cap, cap_words, cap_symbols)
    cards = retime(raw_cards, lambda t: v2_remap_soft(t, main_segments, fps) + offset, (begin - 0.02, end))
    if cold and not teaser_on:
        cold_words = [w for w in words if cold[0] - 0.02 <= w["start"] and w["end"] <= cold[1] + 0.05]
        cards = retime(v2_build_cards(cold_words, cap_words, cap_symbols), lambda t: max(0.0, t - cold[0]), (cold[0] - 0.05, cold[1] + 0.1))[:] + cards
        cards.sort(key=lambda c: c["words"][0]["start_out"])
    ass = outdir / f"{slug}.ass"
    srt = outdir / f"{slug}.srt"

    def burst(t):
        seg = db[int(t / 0.02):int((t + 0.8) / 0.02)]
        return sum(seg) / max(1, len(seg))
    laugh_in = [t for t in laugh if begin <= t < end]
    ranked = sorted(laugh_in, key=burst, reverse=True)
    punch_clip = sorted(ranked[:2])
    log("laugh bursts: " + ", ".join(f"{t:.2f}:{burst(t):.1f}dB" for t in laugh_in))
    punch_out = [v2_remap_soft(t, main_segments, fps) + offset for t in punch_clip]
    if "zoom_points" in plan:
        zooms = []
        for z in plan["zoom_points"]:
            t_out = v2_remap_soft(z["t"], main_segments, fps) + offset
            if 0.1 <= t_out <= out_total - 0.6:
                nxt = min((x for x in cut_times if x > t_out + 0.12), default=out_total)
                zooms.append({**z, "t": t_out, "end": min(t_out + 1.15, nxt)})
        zooms = zooms if options["punch_zoom"] else []
    else:
        zooms = (v2_plan_zooms(cards, [max(0.0, p - 0.05) for p in punch_out], cut_times, options, out_total)
                 if options["punch_zoom"] else [])
    meme = None
    meme_req = next((f for f in plan.get("sfx", []) if f.get("kind") == "meme_laugh"), None) if options["sfx"] else None
    if meme_req:
        speech_out = [(w["start_out"], w["end_out"]) for c_ in cards for w in c_["words"]]
        meme = v4_place_meme(v2_remap_soft(meme_req["t"], main_segments, fps) + offset, meme_req.get("variant", "short"), speech_out, out_total)
        log(f"meme_laugh: requested clip t={meme_req['t']:.2f} -> " + (json.dumps(meme) if meme else "no speech-free gap, skipped"))
    if "stickers" in plan:
        stickers = []
        for i, st in enumerate(plan["stickers"]):
            t_out = v2_remap_soft(st["t"], main_segments, fps) + offset
            if st.get("emoji") in V2_IMAGE_STICKERS:      # the meme sticker follows the sound (or is dropped when the sound is)
                if not meme:
                    continue
                t_out = meme["t"]
                st = {**st, "dur": min(1.6, meme["length"] + 0.2)}
            if 0.2 <= t_out <= out_total - 0.5:
                side = st["side"] or ("right" if i % 2 == 0 else "left")
                stickers.append({**st, "t": t_out, "x": 880 if side == "right" else 200, "y": 1600})
        stickers = stickers if options["stickers"] else []
    else:
        stickers = v2_plan_stickers(cards, punch_out, options, out_total) if (options["stickers"] and options.get("emoji_stickers")) else []
    if options.get("auto_subshots") and zooms:
        zooms = v4_calm_zooms(zooms, pieces, react_flags, out_starts_early, out_total, options, fps)
    if tu_geo:      # a punch-in on a stacked layout would crop both faces: no zoom inside a two-up piece
        tu_spans_ = [(out_starts_early[i_], out_starts_early[i_] + (pieces[i_][1] - pieces[i_][0]) / fps) for i_ in tu_geo]
        zooms = [z for z in zooms if not any(z["t"] < b_ and z["end"] > a_ for a_, b_ in tu_spans_)]
    log(f"zooms: {[(round(z['t'], 2), z['why']) for z in zooms]}")
    dropped_emoji = []
    if not options.get("emoji_stickers"):
        dropped_emoji = [s_ for s_ in stickers if s_.get("emoji") not in V2_IMAGE_STICKERS and s_.get("emoji") != "img"]
        if dropped_emoji:
            log(f"emoji stickers are off (emoji_stickers=False): dropped {[(round(s_['t'], 2), s_['emoji']) for s_ in dropped_emoji]}")
        stickers = [s_ for s_ in stickers if s_ not in dropped_emoji]
    hook_secs = float(tpl["hook"]["seconds"]) if tpl else OPENING_HOOK_SECONDS
    if tpl is not None:
        try:
            stickers = stickers[: int(options.get("max_stickers", 10))]
            stickers = _TR.build_cutaways(stickers, tpl, work, hook_secs,
                                          bool(options["big_hook"] and (plan.get("hook_title") or candidate.get("hook"))), out_total, log)
            options["_cut_spans"] = [(round(s_["t"], 2), round(s_["t"] + float(s_.get("dur", 1.4)), 2)) for s_ in stickers if s_.get("_png")]
        except Exception as exc:  # noqa: BLE001
            log(f"template cutaways failed ({type(exc).__name__}: {exc}); corner stickers kept")
    log(f"stickers: {[(round(s['t'], 2), s['why']) for s in stickers]}")

    # ---- caption layout (size / lines / y per card, face avoidance) and files ---------------------------
    if tpl is not None and cards:
        try:
            if tpl["captions"]["language"]["mode"] != "orig":
                if _TR.translate_cards(cards, tpl, log, source_id=str(project.get("project_id", ""))):
                    options["auto_sync"] = False       # the sync check compares ASR words with the card words: meaningless after a translation
            _TR.assign_speakers(cards, pieces, pf, out_starts_early, fps, int(info["width"]))
            n_col = _TR.colour_words(cards, tpl)
            if n_col:
                log(f"number highlight: {n_col} words coloured")
        except Exception as exc:  # noqa: BLE001
            log(f"template caption prep failed ({type(exc).__name__}: {exc})")
    piece_geo: list[dict] = []
    for i_, (pa, pb, shot, tg) in enumerate(pieces):
        face_ = pf[i_]
        t0_, t1_ = out_starts_early[i_], out_starts_early[i_] + (pb - pa) / fps
        g_ = {"t0": t0_, "t1": t1_, "box": None, "closeup": False}
        if i_ in tu_geo:        # stacked layout: two face boxes (top panel, bottom panel) in output px; captions sit on the seam
            tg_ = tu_geo[i_]
            fb_t, fb_b = tg_["ct"]["fbox"], tg_["cb"]["fbox"]
            g_["boxes"] = [(fb_t[1], fb_t[3]), (_TU.PANEL_H + fb_b[1], _TU.PANEL_H + fb_b[3])]
            g_["two_up"] = True
            g_["fbox"] = (fb_t[0], fb_t[1], fb_t[2], fb_t[3])
            g_["crop"] = (0, 0, int(info["width"]), int(info["height"]))
            g_["face_src"] = _TU.face_box(tg_["face_top"])
        elif face_ is not None:
            cw_, ch_, x0_, y0_ = v2_crop_window(face_, info, float(options["target_face_ratio"]),
                                                tighten=tight_k if tg else 1.0, tight_floor=tight_floor)
            s_ = 1920.0 / ch_
            zs_ = [z for z in zooms if z["t"] < t1_ and z["end"] > t0_]
            zf_ = 1.0 + max([float(z.get("amount", options["zoom_amount"])) for z in zs_] or [0.0])
            yz = lambda y: 1920 * 0.46 + (y - 1920 * 0.46) * zf_
            g_["box"] = (yz((face_["cy"] - 0.62 * face_["fh"] - y0_) * s_), yz((face_["cy"] + 0.66 * face_["fh"] - y0_) * s_))
            g_["closeup"] = face_["fh"] / ch_ > 0.33
            fh_o_ = face_["fh"] * s_ * zf_                                   # P3: face box in output px for the VFX footprints (x follows the zoom about the centre)
            cx_o_ = 540.0 + ((face_["cx"] - x0_) * s_ - 540.0) * zf_
            g_["fbox"] = (cx_o_ - 0.45 * fh_o_, g_["box"][0], cx_o_ + 0.45 * fh_o_, g_["box"][1])
            # KUALITAS: the same window and face in SOURCE pixels (vfx.overlay.mitigation decides delogo / blur / nothing per box from these)
            g_["crop"] = (int(x0_), int(y0_), int(cw_), int(ch_))
            g_["face_src"] = (float(face_["cx"] - 0.45 * face_["fh"]), float(face_["cy"] - 0.62 * face_["fh"]), float(face_["cx"] + 0.45 * face_["fh"]), float(face_["cy"] + 0.66 * face_["fh"]))
        else:       # wide layout: the whole frame (minus a burned-in strip) is on screen
            cmin_w, cmax_w = int(info.get("crop_min_y") or 0), int(info.get("crop_max_y") or info["height"])
            g_["crop"] = (0, cmin_w, int(info["width"]), max(1, cmax_w - cmin_w))
            g_["face_src"] = None
        piece_geo.append(g_)
    overlay_info = v8_overlay_prepare(source, info, piece_geo, options, log)       # the source timer stays visible: detect = info only (captions step aside)
    ov_chain = ""                                       # no delogo / inpaint (tegas lucu 3): the graph never touches the source overlay
    src_in, ss_in = source, start
    if options.get("auto_captions"):
        v4_layout_cards(cards, piece_geo, options)
        small = [c_["size"] for c_ in cards if c_["size"] < int(options.get("caption_min_size", 80))]
        log(f"captions: {len(cards)} cards, sizes {sorted(set(c_['size'] for c_ in cards))}, below-min {len(small)}, "
            f"overlap-unavoidable {sum(1 for c_ in cards if c_.get('overlap'))}")
    # ---- P3 VFX: choose the effects (output time) before the ASS is written (kinetic keywords are ASS tags) -------------------------------------------
    vfx_sel, vfx_scene, vfx_beats, vfx_zoom_items = None, None, [], []
    vfx_zoom_dropped, zooms_active = [], False
    _VSEL = importlib.import_module("vfx.select")        # (the package re-exports the function `select`; the module is needed for apply_judge)
    vfx_hook_text = str(plan.get("hook_title") or candidate.get("hook") or "").strip()
    if options.get("vfx"):
        try:
            _persist_ = bool(options.get("hook_persistent")) and not (tpl is not None and tpl["hook"]["style"] in ("number_card", "opening_caption"))
            energy_out_: list = []          # P5 v4 (E): loudness every 0.1 s in OUTPUT seconds, the last-resort anchor of the final impact (the loudest point of its beat)
            try:
                for k_ in range(0, int(full / 0.1)):
                    o_ = v2_remap(k_ * 0.1, main_segments, fps)
                    i_ = int(k_ * 0.1 / 0.02)
                    if o_ is not None and i_ < len(db):
                        energy_out_.append([round(o_ + offset, 3), round(float(max(db[i_:i_ + 5])), 1)])
            except Exception:  # noqa: BLE001
                energy_out_ = []
            vfx_sel, vfx_scene, vfx_beats = v7_vfx_select(
                plan, options, remap=lambda t_: v2_remap_soft(t_, main_segments, fps) + offset, out_total=out_total, offset=offset, fps=fps, cut_times=cut_times,
                same_cuts=[out_starts_early[k_ + 1] for k_ in range(len(pieces) - 1)
                           if pieces[k_][2] == pieces[k_ + 1][2] and not react_flags[k_] and not react_flags[k_ + 1]],
                cards=cards, piece_geo=piece_geo, zooms=zooms, punch_out=punch_out, hook_text=vfx_hook_text,
                hook_top=max(int(1920 * float(options["hook_top_frac"])) + 4, 160), hook_until=(out_total if _persist_ else hook_secs),
                word_slam_ok=bool(vfx_hook_text and options.get("big_hook") and not (tpl is not None and tpl["hook"]["style"] in ("number_card", "opening_caption"))),
                sfx_events=[{"t": v2_remap_soft(f_["t"], main_segments, fps) + offset, "kind": f_["kind"]} for f_ in (plan.get("sfx") or [])],
                sfx_policy=(tpl.get("sfx") if tpl is not None and isinstance(tpl.get("sfx"), dict) else None),
                ragu_ranges=[(v2_remap_soft(float(x_["s"]) - start, main_segments, fps) + offset, v2_remap_soft(float(x_["e"]) - start, main_segments, fps) + offset)
                             for x_ in ((q_in.get("asr") or {}).get("b_only") or []) if x_.get("s") is not None and x_.get("e") is not None],      # words only pass B heard (not shown): doubtful
                sfx_rejected=[float(d_["t_out"]) for d_ in q_dropped if d_.get("_type") == "sfx" and d_.get("t_out") is not None]
                             + [float(r_["anchor"]) for r_ in (plan.get("sfx_rejected") or []) if isinstance(r_.get("anchor"), (int, float))],
                energy=energy_out_, log=log)
            if vfx_sel is not None and vfx_sel.items and options.get("cut_guard"):       # KUALITAS K4: no effect falls on a cut
                vfx_sel.items, d_cut_, vfx_cut_moved = v8_vfx_cut_guard(list(vfx_sel.items), cut_times, out_total, fps)
                for m_ in vfx_cut_moved:
                    log(f"vfx cut guard: mandatory {m_['preset']} moved {m_['from']} -> {m_['to']} s (cut at {m_['cut']})" + (f" [{m_['why']}]" if m_.get("why") else ""))
                for d_ in d_cut_:
                    q_dropped.append({**d_, "_type": "vfx", "reject": "melintasi_potongan", "reject_detail": d_["why"], "t_out": d_["t"], "kind": d_["preset"]})
                    log(f"vfx dropped: {d_['preset']} at {d_['t']} s {d_['why']}")
                vfx_sel.dropped = list(getattr(vfx_sel, "dropped", None) or []) + d_cut_
            if vfx_sel is not None and vfx_sel.items and options.get("vfx_judge"):       # KUALITAS K4: only the two mandatory effects + what the judge passes
                ragu_out_ = [float(w["start_out"]) for c_ in cards for w in c_["words"] if w.get("ragu") and w.get("start_out") is not None]
                ragu_se_ = [(float(w["start_out"]), float(w.get("end_out", w["start_out"]))) for c_ in cards for w in c_["words"] if w.get("ragu") and w.get("start_out") is not None]
                beat_rng_ = {str(b_["id"]): (v2_remap_soft(b_["t"], main_segments, fps) + offset, v2_remap_soft(b_["end"], main_segments, fps) + offset) for b_ in (plan.get("beats") or [])}
                cand_v_, keep_v_ = [], []
                for it_ in vfx_sel.items:
                    if v8_vfx_is_mandatory(it_) or it_.get("zoom_legacy") or (it_.get("params") or {}).get("src") == "user":
                        keep_v_.append(it_)
                        continue
                    b0_, b1_ = beat_rng_.get(str(it_.get("beat_id")), (float(it_["t"]) - 0.3, float(it_.get("end", it_["t"])) + 0.3))
                    # P5 v3 fix: also test the effect's own span with the same overlap rule the vfx.justified gate uses (a long punch_in used to outrun its beat)
                    e0_, e1_ = float(it_["t"]), float(it_.get("end", it_["t"]))
                    if any(b0_ - 0.1 <= r_ <= b1_ + 0.3 for r_ in ragu_out_) or any(rs_ - 0.3 <= e1_ and re_ + 0.3 >= e0_ for rs_, re_ in ragu_se_):
                        it_["warn_ragu"] = True        # tegas lucu 3: a doubtful caption word on the beat is a warning for the review sheet, never a reason to drop the effect
                        log(f"vfx kept with a warning: {it_.get('preset')} at {it_['t']:.2f} s (a caption word of its beat is ragu)")
                    cand_v_.append(it_)
                vfx_sel.items = sorted(keep_v_ + cand_v_, key=lambda i_: (i_["t"], str(i_.get("preset"))))
                if cand_v_:
                    w_src_ = v8_words_src(words, start, float(candidate["source_start"]))
                    jit_ = []
                    for k_, it_ in enumerate(cand_v_):
                        it_.setdefault("id", f"vq{k_}")
                        jit_.append({"id": str(it_["id"]), "t": start + v8_out_to_clip(it_["t"], main_segments, fps, offset), "t_out": float(it_["t"]),
                                     "kind": it_.get("preset"), "preset": it_.get("preset"), "beat_role": it_.get("beat_role"), "intensity": it_.get("intensity")})
                    beats_src_ = [dict(b_, t=float(b_["t"]) + start, end=float(b_["end"]) + start) for b_ in (plan.get("beats") or [])]
                    res_v_ = v8_judge_fx([], jit_, words_src=w_src_, beats_src=beats_src_, options=options, log=log)
                    q_judge_stats = v8_merge_judge_stats(q_judge_stats, res_v_.get("stats"))
                    results_v_ = dict(res_v_.get("results") or {})
                    for ji_ in jit_:                           # fail closed: an optional effect the judge did not rate does not stay
                        results_v_.setdefault(ji_["id"], {"verdict": "gagal", "reason": "juri tidak menilai (gagal tertutup)"})
                    n_rej_ = len(vfx_sel.rejected)
                    _VSEL.apply_judge(vfx_sel, results_v_, protect=tuple(str(i_["id"]) for i_ in keep_v_ if i_.get("id") is not None))      # WP6: mandatory / user / protect never drop
                    for rj_ in vfx_sel.rejected[n_rej_:]:
                        j_ = results_v_.get(next((str(i_["id"]) for i_ in cand_v_ if i_.get("preset") == rj_["preset"] and abs(float(i_["t"]) - float(rj_["t"])) < 0.01), ""))
                        why_ = f"juri {str((j_ or {}).get('verdict'))}: {(j_ or {}).get('reason', '')}"
                        q_dropped.append({"_type": "vfx", "reject": str(rj_["why"]), "reject_detail": why_, "t_out": rj_["t"], "t": rj_["t"], "preset": rj_["preset"], "kind": rj_["preset"],
                                          "beat_id": rj_.get("beat_id"), "judge": j_})
                        vfx_sel.dropped = list(getattr(vfx_sel, "dropped", None) or []) + [{"preset": rj_["preset"], "t": rj_["t"], "why": why_[:120], "stage": "juri",
                                                                                           "pinned": bool(rj_.get("pinned")), "beat_id": rj_.get("beat_id")}]
                        log(f"vfx dropped by the judge: {rj_['preset']} at {rj_['t']:.2f} s ({why_[:100]})")
            if vfx_sel is not None and vfx_sel.items:
                vfx_zoom_items, vfx_zoom_dropped, zooms_active = v7_vfx_zoom_items(zooms, vfx_sel, options["vfx"])
                if vfx_zoom_dropped:
                    log(f"vfx: {len(vfx_zoom_dropped)} legacy zoom(s) skipped, the selector's punch_in is the zoom: " + "; ".join(f"{d_['t']} s ({d_['why']})" for d_ in vfx_zoom_dropped))
                import vfx as _VFXm
                _VFXm.build_chain(sorted(list(vfx_sel.items) + vfx_zoom_items, key=lambda i_: (i_["t"], i_["preset"])), vfx_scene, W=1080, H=1920, label_in="vz",
                                  work=work / "vfx")                 # dry run: a chain the engine refuses is found HERE, before any zoom moves out of the old chain
                _VFXm.mark_cards(cards, vfx_sel.items)
        except Exception as exc:  # noqa: BLE001 - VFX are an addition: a failure here must never fail the render, the old graph is used
            log(f"vfx selection failed ({type(exc).__name__}: {str(exc)[:160]}); rendering without VFX")
            vfx_sel, vfx_scene, vfx_beats, vfx_zoom_items = None, None, [], []
            vfx_zoom_dropped, zooms_active = [], False
            for c_ in cards:
                c_.pop("kinetic", None)
    zooms_in_vfx = bool(zooms_active)                  # True: finish_chain draws no zoom, the VFX geometric stage draws all of them
    shifted = v4_shift_cards(cards, float(options.get("caption_shift_ms", 0)) / 1000.0)
    v2_write_ass(shifted, ass, options)
    v2_write_srt(shifted, srt)

    # ---- sfx ---------------------------------------------------------------
    sfx_path = None
    sfx_report: dict = {}
    nosfx_master = None
    sfx_pol = options.get("sfx_policy") if isinstance(options.get("sfx_policy"), dict) else dict(_sfxlib._V.DEFAULT_SFX_POLICY)
    if float(options.get("sfx_boost_db") or 0.0):
        sfx_pol = dict(sfx_pol)
        sfx_pol["level_lu"] = {k_: float(v_) + float(options["sfx_boost_db"]) for k_, v_ in (sfx_pol.get("level_lu") or _sfxlib._V.DEFAULT_SFX_POLICY["level_lu"]).items()}
    es_cfg = dict(sfx_pol.get("end_sting") or {}) if isinstance(sfx_pol.get("end_sting"), dict) else {}
    es_on = bool(es_cfg.get("enabled", False)) and tpl is not None and plan.get("end_sting", True) is not False
    last_end_out = None
    try:
        _ends = [float(w["end_out"]) for c_ in cards for w in c_["words"] if w.get("end_out") is not None]
        last_end_out = max(_ends) if _ends else None
    except Exception:  # noqa: BLE001
        last_end_out = None
    swipe_whoosh = bool(teaser_on and options["sfx"] and tz_opts.get("whoosh", True))
    # KUALITAS WP3b: a final impact that starts < 1 s before the end needs its tail (guarantee.tail_hold_s = 0.6 s = 15 frames at 25 fps): the last frame, with the impact still on it, is held
    # (end_hold_frames) and every full-length input (brand / title / layers: -t out_final) and the dialogue pad follow it, because out_final includes the hold.
    vfx_tail_s = 0.0
    if vfx_sel is not None and vfx_sel.items:
        try:
            from vfx import guarantee as _GT
            vfx_tail_s = float(_GT.tail_hold_s(vfx_sel.items))
        except Exception as exc:  # noqa: BLE001
            log(f"vfx tail hold unavailable ({type(exc).__name__}): none")
    hold_frames = int(round(vfx_tail_s * fps))
    hold_s = hold_frames / float(fps)
    out_final = out_total + hold_s                           # P2 (B): a locked range that ends on its last word gets a held last frame so the end sting has room (out_final = out_total + hold_s)
    if hold_frames:
        log(f"vfx tail: the final impact needs {vfx_tail_s:.2f} s after the last frame -> hold {hold_frames} frames, clip {out_total:.2f} -> {out_final:.2f} s")
    if options["sfx"] and (zooms or stickers or plan.get("sfx") or es_on or swipe_whoosh):
        engine = str(options.get("sfx_engine", "real"))
        if engine == "real" and _sfxlib.load_real_bank():
            import numpy as np
            import soundfile as _sf
            dlg, _dsr = _sf.read(str(dialogue), dtype="float64", always_2d=True)
            dlg = dlg.mean(axis=1)
            dlg_out = np.concatenate([dlg[a * 48000 // fps: b * 48000 // fps] for a, b in segments]) if segments else dlg
            preview_meme = bool(options.get("preview_meme"))     # TUNTAS2: the unverified-licence meme pack is for PREVIEW renders only (Content ID risk)
            rej_ = [f for f in (plan.get("sfx") or []) if f.get("pinned") and not preview_meme and _sfx_role_needs_meme(f["kind"])]
            if rej_:
                log(f"WARNING pinned sfx REJECTED: meme-pack only, not licence-clear, this is an upload render (use preview_meme / --preview-meme for a preview): {[(f['t'], f['kind']) for f in rej_]}")
                plan["sfx"] = [f for f in plan["sfx"] if f not in rej_]
                plan["pinned_rejected_meme"] = [{"t": f["t"], "kind": f["kind"]} for f in rej_]
            need_meme = False
            bank_ = _sfxlib.load_real_bank(allow_meme=preview_meme,
                                           allow_attrib=bool(plan.get("allow_attrib", False)))
            q_sfx = bool(options.get("sfx_justify"))
            # KUALITAS K3: without a justification there is no sound.  The automatic events (a whoosh on every zoom / cut, a pop on every sticker) and the sound each VFX
            # "asks for" (Selection.pairs) are gone in the quality mode: an SFX comes from the beat sheet (validated in the plan above), from the user, or is the template's end sting.
            events = [] if q_sfx else _sfxlib.build_events(zooms, [s_ for s_ in stickers if s_.get("emoji") not in V2_IMAGE_STICKERS], cut_times, out_total,
                                                           cut_whoosh_max=int(options.get("sfx_cut_whoosh", 2)))
            sfx_refused_n = 0
            sfx_items_ev: list[dict] = []        # the justified items that became events: {..plan item.., "id", "t_out", "_ev"}
            if "sfx" in plan:   # explicit edit_plan sfx list replaces the automatic events
                events = []
                for f in plan["sfx"]:
                    kind = _sfxlib.LEGACY_KIND.get(f["kind"])
                    if f["kind"] == "boing" and "boing" in bank_:
                        kind = "boing"                          # the catalogue recording, the procedural comic boing only as a fallback
                    if kind is None and f["kind"] not in V2_SFX_KINDS and _v4_sfx_kind_ok(f["kind"]):
                        kind = f["kind"]                        # a vibe-pack role / vibe:<name>
                    if kind:
                        if q_sfx and isinstance(f.get("justify"), dict):
                            # the level and the place come from where the trigger word really is in the OUTPUT (K0 case 1: mapping the planned time through a removed gap put the bonk on the cut seam)
                            t_ev = v8_sfx_out_time(f, start, main_segments, fps, offset)
                            if t_ev is None:
                                q_dropped.append(_v8_drop(f, "di_potongan", "the trigger word is not in the output", "sfx", v2_remap_soft(f["t"], main_segments, fps) + offset))
                                continue
                        else:
                            t_ev = v2_remap_soft(f["t"], main_segments, fps) + offset
                        if kind == "sticker" and not f.get("pinned") and not any(abs(t_ev - s_["t"]) < 0.35 for s_ in stickers):
                            continue      # pop only when there is a visible sticker
                        ev_ = {"t": t_ev, "kind": kind, **({"pinned": True} if f.get("pinned") else {}),
                               **({"beat": f["beat"]} if f.get("beat") else {}), **({"intensity": int(f["intensity"])} if f.get("intensity") else {})}
                        if q_sfx:
                            sid_ = str(f.get("id") or f"s{len(sfx_items_ev)}")
                            ev_["sid"] = sid_
                            sfx_items_ev.append({**f, "id": sid_, "t_out": round(t_ev, 3), "_ev": ev_})
                        events.append(ev_)
                    elif q_sfx:
                        q_dropped.append(_v8_drop(f, "kind_tidak_dikenal", f"jenis SFX '{f['kind']}' tidak ada di perpustakaan", "sfx", v2_remap_soft(f["t"], main_segments, fps) + offset))
            if swipe_whoosh:                              # the branded swipe over the cut: one pinned whoosh just before the picture changes
                events.append({"t": max(0.0, offset - 0.12), "kind": "cut", "pinned": True, "teaser": True})
            es_info: dict = {"enabled": es_on}
            es_item, es_note = None, ""
            es_active = bool(es_on and last_end_out is not None)
            if q_sfx and es_active:      # KUALITAS (design c.2): the end sting is justified like a beat sound: the last word is measured, the final beat reads as comedy
                last_w_ = None
                for c_ in cards:
                    for w_ in c_["words"]:
                        if w_.get("end_out") is not None and (last_w_ is None or w_["end_out"] > last_w_["end_out"]):
                            last_w_ = w_
                es_item, es_note = v8_end_sting_item(last_w_, plan.get("beats") or [], any(b_ >= end - 3.0 for _a, b_ in laugh_spans), str(es_cfg.get("kind", "boing")),
                                                     start, float(candidate["source_start"]))
                es_active = es_item is not None
            if es_active:      # P0.3: a pinned sound right after the last word of the final punchline, before the laugh tail dies
                lo_o, hi_o = float(es_cfg.get("min_offset_s", 0.1)), float(es_cfg.get("max_offset_s", 0.3))
                es_t = last_end_out + max(lo_o, min(hi_o, 0.2))
                dup = [e_ for e_ in events if e_.get("pinned") and last_end_out - 0.4 <= e_["t"] <= last_end_out + 1.5
                       and _v_comedy(_sfxlib.KIND_ROLE.get(e_["kind"], e_["kind"]))]
                tail_ = _SM.end_tail_plan(last_end_out, out_total, float(es_cfg.get("body_s", 0.45)), min_offset_s=lo_o, range_locked=bool(options.get("range_locked")))
                if dup:
                    es_info.update(skipped="a pinned sting already sits right after the last word", at=round(dup[0]["t"], 2))
                elif tail_["mode"] == "hold":                # P2 (B): a locked range ends on the last word: freeze the last frame and pad the dialogue with silence so the sting has its room
                    hold_frames, hold_s = max(hold_frames, int(tail_["hold_frames"])), max(hold_s, float(tail_["hold_s"]))      # (the impact tail and the sting share one freeze)
                    out_final = out_total + hold_s
                    es_info.update(tail_plan={k_: tail_[k_] for k_ in ("mode", "need_s", "room_s", "hold_s", "hold_frames", "why")})
                    log(f"end sting: {tail_['why']} -> hold {hold_frames} frames ({hold_s:.2f} s), clip {out_total:.2f} -> {out_final:.2f} s")
                    es_t = last_end_out + lo_o                      # the plan counted min_offset + sting body + closing fade: start the sting as early as the plan allows
                elif min(es_t, out_total - 0.12) < last_end_out + lo_o:
                    es_info.update(skipped=f"no room before the end (last word ends {last_end_out:.2f}, clip {out_total:.2f}): {tail_['why']}")
                else:
                    es_t = min(es_t, out_total - 0.12)
                if not dup and not es_info.get("skipped"):
                    ek = str(es_cfg.get("kind", "boing"))
                    try:                                # P3: a user sound tagged 'punchline' may close the clip instead of the template's own sound (favourites weigh more, seeded by the slug)
                        import sfx_user_lib as _UL
                        ek = _UL.pick_end_sting(ek, seed=("end_sting", seed_key), allow_meme=preview_meme, beat_map=sfx_pol.get("beat_map"))
                    except Exception:  # noqa: BLE001
                        pass
                    kind_ = "boing" if (ek == "boing" and "boing" in bank_) else _sfxlib.LEGACY_KIND.get(ek, ek)
                    ev_es = {"t": es_t, "kind": kind_, "pinned": True, "end_sting": True}
                    if q_sfx and es_item is not None:
                        off_es = es_t - last_end_out
                        es_item["kind"] = kind_
                        es_item["t"] = es_item["t_src"] = float(es_item["justify"]["trigger"]["e"]) + off_es
                        es_item["justify"]["offset_s"] = round(off_es, 3)
                        ev_es["sid"] = "end_sting"
                        sfx_items_ev.append({**es_item, "t_out": round(es_t, 3), "_ev": ev_es})
                    events.append(ev_es)
                    es_info.update(t=round(es_t, 3), kind=kind_, last_word_end=round(last_end_out, 3))
            if q_sfx and es_on and last_end_out is not None and es_item is None:
                es_info.update(skipped=f"tanpa justifikasi: {es_note}")
                q_dropped.append({"_type": "sfx", "id": "end_sting", "kind": str(es_cfg.get("kind", "boing")), "src": "template", "reject": "tanpa_justifikasi", "reject_detail": es_note,
                                  "t": round(last_end_out, 3), "t_out": round(last_end_out, 3)})
                log(f"end sting not placed: {es_note}")
            if tpl is not None:
                n_ev_ = len(events)
                events = _TR.sfx_filter(events, tpl, lambda k_: _sfxlib.KIND_ROLE.get(k_, k_), log)
                sfx_refused_n = n_ev_ - len(events)
                for it_ in list(sfx_items_ev):
                    if not any(e_ is it_["_ev"] for e_ in events):         # the template's own policy refused it
                        q_dropped.append(_v8_drop({k_: v_ for k_, v_ in it_.items() if k_ != "_ev"}, "template_policy", "the template's sfx policy does not allow this role", "sfx", it_["t_out"]))
                        sfx_items_ev.remove(it_)
            if hold_s > 0:                                  # the dialogue of the held tail is silence
                dlg_out = np.concatenate([dlg_out, np.zeros(int(round(hold_s * 48000)))])

            def make_stem(evs):
                sfx_report.clear()
                return _create_sfx_stem([], {}, outdir / f"{slug}-sfx.wav", out_final, engine="real", events=evs,
                                        dialogue=dlg_out, seed=_sfxlib.seed_for(seed_key), report=sfx_report,
                                        policy={"allow_meme": preview_meme,
                                                "allow_attrib": plan.get("allow_attrib", False), "serious": plan.get("serious", False), "sfx_policy": sfx_pol})
            sfx_path = make_stem(events)

            def join_rows():
                """report rows <-> justified items, by the anchor time (render_stem keeps the event time as `anchor`); returns {item id: row}."""
                got: dict = {}
                for it_ in sfx_items_ev:
                    row_ = min((r_ for r_ in sfx_report.get("events", []) if abs(float(r_.get("anchor", -9)) - float(it_["t_out"])) < 0.02 and r_["kind"] == it_["_ev"]["kind"]),
                               key=lambda r_: abs(float(r_["anchor"]) - float(it_["t_out"])), default=None)
                    if row_ is not None:
                        for k_ in ("id", "src", "justify", "beat_id", "judge", "mood", "combo_id", "warn"):
                            if it_.get(k_) is not None:
                                row_[k_] = it_[k_]
                        # P5 v3 fix: the justify category (suspense / whoosh / comedy_sting / other) must not overwrite the render category (sting / meme / whoosh / ambient)
                        # that the loudness policy keys on, else v6_closed_loop_mix raised KeyError('other') and dropped the closed-loop mix
                        if it_.get("category") is not None:
                            row_["fx_category"] = it_["category"]
                        row_["sid"] = it_["id"]
                        got[str(it_["id"])] = row_
                return got
            rows_by_id: dict = {}
            if q_sfx and sfx_items_ev:
                rows_by_id = join_rows()
                for it_ in list(sfx_items_ev):                           # sounds render_stem itself refused (over speech, no gap, ...): the reason is in sfx_report["dropped"]
                    if str(it_["id"]) not in rows_by_id:
                        why_ = next((d_.get("why") for d_ in sfx_report.get("dropped", []) if abs(float(d_.get("anchor", -9)) - float(it_["t_out"])) < 0.02), "not placed by the stem renderer")
                        q_dropped.append(_v8_drop({k_: v_ for k_, v_ in it_.items() if k_ != "_ev"}, "tidak_terpasang", str(why_), "sfx", it_["t_out"]))
                        sfx_items_ev.remove(it_)
            if q_sfx and sfx_items_ev and options.get("fx_judge") and sfx_path:
                # the judge hears (or, when it cannot, reads) every AI sound BEFORE it is mixed: dry = the dialogue of the output, with = dry + only this sound
                # P5 v4: the judge reads the transcript window around item["t"] in the clock of its words (SOURCE seconds).  item["t"] is clip time here; handing it over as is gave the text judge
                # a transcript of nothing but the effect marker ("Transkrip hanya memuat penanda efek") and dropped a justified SFX whenever the audio judge could not hear it
                judge_items = [{**{k_: v_ for k_, v_ in it_.items() if k_ != "_ev"}, "t": float(it_["t_src"]) if it_.get("t_src") is not None else float(it_["t"]) + start} for it_ in sfx_items_ev]
                import soundfile as _sfj
                jdir = work / "judge"
                jdir.mkdir(exist_ok=True)
                dry_wav = jdir / "dry_full.wav"
                _sfj.write(str(dry_wav), np.clip(dlg_out, -1.0, 1.0), 48000, subtype="PCM_16")
                provider = trap = None
                if options.get("fx_judge_audio", True):
                    provider = v8_sfx_audio_provider(dry_wav, jdir, Path(sfx_path), dlg_out, rows_by_id, 48000)
                    first_t = float(rows_by_id[str(judge_items[0]["id"])]["t"])
                    import fx_judge as _FJt
                    trap = _FJt.dry_pair_trap(dry_wav, first_t, jdir)
                w_src_s = v8_words_src(words, start, float(candidate["source_start"]))
                beats_src_s = [dict(b_, t=float(b_["t"]) + start, end=float(b_["end"]) + start) for b_ in (plan.get("beats") or [])]
                n_rule_ = sum(1 for d_ in q_dropped if d_.get("_type") == "sfx")
                res_s = v8_judge_fx(judge_items, [], words_src=w_src_s, beats_src=beats_src_s, options=options, audio_provider=provider, trap_provider=trap,
                                    laugh_marks=[(a_ + start, b_ + start) for a_, b_ in laugh_spans], n_rule_dropped=n_rule_, log=log)
                q_judge_stats = v8_merge_judge_stats(q_judge_stats, res_s.get("stats"))
                drop_ids: set = set()
                for it_ in list(sfx_items_ev):
                    j_ = (res_s.get("results") or {}).get(str(it_["id"]))
                    if j_ and j_.get("verdict") in ("cocok", "netral"):
                        it_["judge"] = j_
                        rows_by_id[str(it_["id"])]["judge"] = j_
                        continue
                    why_ = (f"juri {j_.get('verdict')}: {j_.get('reason', '')}" if j_ else "juri tidak menilai (gagal tertutup)")
                    q_dropped.append({**_v8_drop({k_: v_ for k_, v_ in it_.items() if k_ != "_ev"}, f"juri_{(j_ or {}).get('verdict', 'gagal')}", why_, "sfx", it_["t_out"]), "judge": j_})
                    drop_ids.add(str(it_["id"]))
                    sfx_items_ev.remove(it_)
                    log(f"sfx dropped by the judge: {it_['kind']} at {it_['t_out']:.2f} s ({why_[:120]})")
                if drop_ids:
                    events = [e_ for e_ in events if str(e_.get("sid")) not in drop_ids]
                    sfx_path = make_stem(events) if events else None
                    if sfx_path is None:
                        sfx_report.clear()
                    else:
                        rows_by_id = join_rows()
            elif q_sfx and sfx_items_ev and not options.get("fx_judge"):
                q_judge_stats["unjudged"] = True
            if sfx_report is not None and sfx_report:
                if plan.get("sfx_rejected"):                                           # reported, never silent: they join the dropped list with their reason
                    sfx_report.setdefault("dropped", []).extend(plan["sfx_rejected"])
                    sfx_report["rejected_by_plan"] = len(plan["sfx_rejected"])
                sfx_report["plan_sfx"] = max(0, len(plan.get("sfx") or []) - sfx_refused_n)       # sounds the template does not allow are not missing
                sfx_report["plan_sfx_raw"] = sfx_raw_n
                sfx_report["plan_pinned"] = sum(1 for f in (plan.get("sfx") or []) if f.get("pinned"))
                sfx_report["end_sting"] = es_info
                (outdir / f"{slug}-sfx-report.json").write_text(json.dumps(sfx_report, indent=1, default=str), encoding="utf-8")
                log(f"sfx(real): {[(e['t'], e['role'], e['variant']) for e in sfx_report.get('events', [])]}, dropped {sfx_report.get('dropped')}")
                if sfx_report.get("plan_pinned", 0) > sfx_report.get("pinned_placed", 0):
                    log(f"WARNING pinned sfx missing in the stem: planned {sfx_report.get('plan_pinned')}, placed {sfx_report.get('pinned_placed')}")
        else:
            assets = ensure_library(Path(root).resolve() / "clipper" / "assets" / "sfx")
            cues = [{"effect": "swoosh", "start": max(0.0, z["t"] - 0.04), "gain_db": -18, "duration": 0.22} for z in zooms]
            cues += [{"effect": "pop", "start": s["t"], "gain_db": -18, "duration": 0.14} for s in stickers]
            if "sfx" in plan:
                cues = [{"effect": f["kind"], "start": v2_remap_soft(f["t"], main_segments, fps) + offset,
                         "gain_db": -18, "duration": 0.3} for f in plan["sfx"] if f["kind"] != "meme_laugh"]
            if swipe_whoosh:
                cues.append({"effect": "whoosh", "start": max(0.0, offset - 0.12), "gain_db": -16, "duration": 0.5})
            sfx_path = _create_sfx_stem(cues, assets, outdir / f"{slug}-sfx.wav", out_total)

    if meme:
        dlg_arr = None
        try:
            import numpy as np
            import soundfile as _sf2
            d_, _sr = _sf2.read(str(dialogue), dtype="float64", always_2d=True)
            dlg_arr = np.concatenate([d_.mean(axis=1)[a * 48000 // fps: b * 48000 // fps] for a, b in segments]) if segments else d_.mean(axis=1)
        except Exception:
            pass
        sfx_path = v4_mix_meme(meme, dlg_arr, out_final, sfx_path, outdir / f"{slug}-sfx-meme.wav", seed=_sfxlib.seed_for(seed_key))
        sfx_report["meme_laugh"] = meme
        if sfx_report:
            (outdir / f"{slug}-sfx-report.json").write_text(json.dumps(sfx_report, indent=1), encoding="utf-8")

    # KUALITAS K4.3: an optional effect never sits on a beat whose SFX the rules or the judge refused for its meaning (the sound did not fit the beat, neither does the effect)
    if vfx_sel is not None and options.get("vfx_judge") and vfx_sel.items:
        bad_beats = {str(d_.get("beat_id")) for d_ in q_dropped if d_.get("_type") == "sfx" and d_.get("beat_id")
                     and (str(d_.get("reject")) in ("pemicu_tidak_ditemukan", "intent_tidak_cocok") or str(d_.get("reject")).startswith("juri_"))}
        kept2_ = []
        for it_ in vfx_sel.items:
            if bad_beats and not v8_vfx_is_mandatory(it_) and not it_.get("zoom_legacy") and str(it_.get("beat_id")) in bad_beats:
                q_dropped.append({"_type": "vfx", "reject": "beat_ditolak", "reject_detail": f"SFX beat {it_.get('beat_id')} ditolak (aturan / juri): efeknya ikut dibuang",
                                  "t_out": round(float(it_["t"]), 3), "t": round(float(it_["t"]), 3), "preset": it_.get("preset"), "kind": it_.get("preset"), "beat_id": it_.get("beat_id")})
                vfx_sel.dropped = list(getattr(vfx_sel, "dropped", None) or []) + [{"preset": it_.get("preset"), "t": round(float(it_["t"]), 3), "why": "beat_ditolak", "stage": "kualitas",
                                                                                   "pinned": bool(it_.get("pinned")), "beat_id": it_.get("beat_id")}]
                log(f"vfx dropped: {it_.get('preset')} at {it_['t']:.2f} s (the SFX of its beat was refused)")
            else:
                kept2_.append(it_)
        if len(kept2_) != len(vfx_sel.items):
            vfx_sel.items = kept2_
            for c_ in cards:
                c_.pop("kinetic", None)
            import vfx as _VFXk
            _VFXk.mark_cards(cards, kept2_)
            shifted = v4_shift_cards(cards, float(options.get("caption_shift_ms", 0)) / 1000.0)
            v2_write_ass(shifted, ass, options)
            v2_write_srt(shifted, srt)

    # ---- overlays ----------------------------------------------------------
    brand_overlay, old_hook = _make_brand_overlays(project, candidate, work, tpl)
    if tpl is not None and tpl["hook"]["style"] == "opening_caption":
        old_hook = None               # the first caption IS the hook (VTuber): no separate title overlay
    hook_png = None
    hook = str(plan.get("hook_title") or candidate.get("hook") or "").strip()
    persistent = bool(options.get("hook_persistent")) and not (tpl is not None and tpl["hook"]["style"] in ("number_card", "opening_caption"))
    hook_span = out_total if persistent else hook_secs      # P1.2: the persistent title is on screen for the whole clip, so the headroom check covers every piece
    title_panel_on, zone_stats = False, None
    if options["big_hook"] and hook:
        hook_png = work / "hook-v2.png"
        hook_top = max(int(1920 * float(options["hook_top_frac"])) + 4, 160)
        hook_bottom = None
        zmax = 1.0 + max([z.get("amount", z.get("strength", 0.12)) if isinstance(z, dict) else 0.0
                          for z in zooms if z["t"] < hook_span] or [0.0])
        hook_idx, acc_t = [], 0.0
        for i_, (pa, pb, shot, tight_flag) in enumerate(pieces):  # pieces visible while the title is on screen
            if acc_t >= hook_span:
                break
            acc_t += (pb - pa) / fps
            if pf[i_] is not None and i_ not in tu_geo:
                hook_idx.append(i_)

        def head_limit(i_, face_):
            tight_flag = pieces[i_][3]
            _cw, ch_, _x0, y0_ = v2_crop_window(face_, info, float(options["target_face_ratio"]),
                                               tighten=tight_k if tight_flag else 1.0, tight_floor=tight_floor)
            head = face_["cy"] - 0.80 * face_["fh"]  # forehead + hair above the face box
            y_out = (head - y0_) * 1920 / ch_
            y_out = zmax * y_out - (zmax - 1.0) * 0.46 * 1920
            return int(y_out) - 24
        if options.get("auto_captions") and hook_idx:
            # headroom first, font size last: put the faces lower in the crop until a >= 96 px title fits above the head tops
            n_lines = 2 if len(hook.split()) >= 2 else 1
            ypos_c = tuple(tpl["layout"]["face_ypos"]) if tpl else (0.46, 0.50, 0.54)
            nc_style = bool(tpl and tpl["hook"]["style"] == "number_card")
            chosen_y = ypos_c[0]
            for size_ in (96, int(options.get("hook_min_size", 64))):       # a good-size title first, the minimum size second
                need = hook_top + int(size_ * 1.12) * (n_lines - 1) + size_ + 18
                if nc_style:
                    need = hook_top + (290 if size_ == 96 else 215)
                found = next((y_ for y_ in ypos_c
                              if all(head_limit(i_, dict(pf[i_], ypos=y_)) >= need for i_ in hook_idx)), None)
                if found is not None:
                    chosen_y = found
                    break
            if chosen_y != 0.46:
                for i_ in hook_idx:
                    pf[i_] = dict(pf[i_], ypos=chosen_y)
                log(f"hook headroom: face placed at {chosen_y:.2f} of the crop height for the opening shots")
        for i_ in hook_idx:
            lim = head_limit(i_, pf[i_])
            hook_bottom = lim if hook_bottom is None else min(hook_bottom, lim)
        if tpl is not None and tpl["hook"]["style"] == "number_card":
            hook_use = hook
            if tpl["hook"]["numbers_must_be_in_transcript"]:
                hook_use, removed_nums = _TR.scrub_hook_numbers(hook, words)
                if removed_nums:
                    log(f"hook numbers not spoken in the clip removed: {removed_nums} -> {hook_use!r}")
            if hook_use:
                import template_overlays as _TO
                hook_info = _TO.number_card_png(tpl, hook_use, _TR.clip_direction(words, hook_secs + 6.0), hook_png, top=hook_top, bottom=hook_bottom)
            else:
                hook_png, hook_info = None, {"dropped": "empty after number check"}
        else:
            panel_cfg = dict(options.get("hook_panel") or {})
            if persistent:
                pm = str(panel_cfg.get("mode", "auto"))
                if pm == "always":
                    title_panel_on = True
                elif pm == "auto" and tu_geo:
                    title_panel_on = True            # stacked layout: the title band always gets its dark panel (legible over any panel picture)
                    log("title panel ON (two-up layout in the clip)")
                elif pm == "auto":
                    try:
                        zone_stats = v6_title_zone_stats(source, start, pieces, pf, info, options, out_starts_early, fps, out_total, hook_top, hook_top + 300,
                                                         tight_k, tight_floor, log=log)
                        title_panel_on = bool(zone_stats.get("busy"))
                        log(f"title zone check: {zone_stats} -> panel {'ON' if title_panel_on else 'off'}")
                    except Exception as exc:  # noqa: BLE001 - when the check fails keep the panel on: the readable title beats a clean one
                        title_panel_on = True
                        log(f"title zone check failed ({type(exc).__name__}: {exc}); panel ON as a precaution")
            hook_info = v2_make_hook_png(hook, hook_png, top=hook_top, bottom=hook_bottom,
                                         min_size=int(options.get('hook_min_size', 52)) if options.get('auto_captions') else 52,
                                         panel=panel_cfg if title_panel_on else None)
            if persistent and not title_panel_on and str(panel_cfg.get("mode", "auto")) == "auto" and zone_stats is not None and not zone_stats.get("busy"):
                # P5 gate fix: the whole-zone check above passed, but the QA gate (clip_qa.gate_title) measures the ring of background around the glyphs at 6 times.
                # Run that same measurement on the real glyph mask before the render, with a margin (VFX zoom is not simulated); under it the panel goes on.
                try:
                    tb_ = hook_info.get("text_bbox") or [0, hook_top, 1080, hook_top + 300]
                    ry0_, ry1_ = max(0, int(tb_[1]) - 40), min(1920, int(tb_[3]) + 40)
                    import numpy as _npr
                    ring_ts = [float(v_) for v_ in _npr.linspace(0.6, max(0.8, out_total - 0.5), 6)]
                    rz_ = v6_title_zone_stats(source, start, pieces, pf, info, options, out_starts_early, fps, out_total, ry0_, ry1_, tight_k, tight_floor,
                                              log=log, ring_png=hook_png, times=ring_ts)
                    need_c = float(panel_cfg.get("min_contrast", 4.5)) + TITLE_RING_MARGIN
                    if rz_.get("contrast_min", 99.0) < need_c:
                        title_panel_on = True
                        zone_stats = dict(zone_stats, ring_contrast_min=rz_.get("contrast_min"), busy=True, why=f"ring contrast {rz_.get('contrast_min')} < {need_c:.2f}")
                        log(f"title ring check: {rz_} -> panel ON")
                        hook_info = v2_make_hook_png(hook, hook_png, top=hook_top, bottom=hook_bottom,
                                                     min_size=int(options.get('hook_min_size', 52)) if options.get('auto_captions') else 52, panel=panel_cfg)
                    else:
                        zone_stats = dict(zone_stats, ring_contrast_min=rz_.get("contrast_min"))
                        log(f"title ring check: {rz_} -> panel off")
                except Exception as exc:  # noqa: BLE001 - the whole-zone verdict stands
                    log(f"title ring check failed ({type(exc).__name__}: {exc}); whole-zone verdict kept")
            if zone_stats is not None:
                hook_info["zone"] = zone_stats
        log(f"hook title: {hook_info} (limit {hook_bottom}, top margin {hook_top})")
    elif old_hook:
        hook_png = old_hook
    if vfx_scene is not None and options["big_hook"] and hook and hook_png and Path(hook_png).is_file() and Path(hook_png).name == "hook-v2.png":
        vfx_scene["title_png"] = Path(hook_png).as_posix()        # WP6: the word slam draws the title's two lines from the very picture the pipeline overlays ("seq" mode)
    tpl_layers: list[tuple[Path, str, float]] = []
    if tpl is not None:
        try:
            import templates as _T
            import template_overlays as _TO
            if tpl["lower_third"]["enabled"]:
                topic_ = plan_topic or tpl["lower_third"]["text"] or _T.topic_keyword(words, str(project.get("title", "")))
                dir_all = _TR.clip_direction(words)
                if _TO.ticker_png(tpl, topic_, dir_all, work / "tpl-ticker.png"):
                    tpl_layers.append((work / "tpl-ticker.png", "ticker", float(tpl["lower_third"]["start_s"])))
                    log(f"ticker strip: {topic_!r} direction {dir_all:+d}")
            if tpl["footer"]["enabled"]:
                _TO.footer_png(tpl, work / "tpl-footer.png")
                tpl_layers.append((work / "tpl-footer.png", "footer", 0.3))
            if tpl["end_card"]["enabled"]:
                _TO.end_card_png(tpl, work / "tpl-end.png")
                tpl_layers.append((work / "tpl-end.png", "end", max(0.0, out_total - float(tpl["end_card"]["seconds"]))))
        except Exception as exc:  # noqa: BLE001
            log(f"template overlays failed ({type(exc).__name__}: {exc})")
    for s_ in stickers:
        s_["t"] = round(s_["t"] * fps) / fps   # sticker starts on an output frame
    sticker_patterns = [v2_make_sticker(s["emoji"], work, f"stk{i}", fps, float(s.get("dur", 0.9)),
                                        canvas_size=int(s.get("canvas", 440)), image_w=int(s.get("card_w", 330)),
                                        fade_in_frames=int(options.get("fade_frames", 3)),
                                        image=Path(s["_png"]) if s.get("_png") else ((USER_SFX_DIR / V2_IMAGE_STICKERS[s["emoji"]]) if s["emoji"] in V2_IMAGE_STICKERS else None))
                        for i, s in enumerate(stickers)]

    # ---- filter graph ------------------------------------------------------
    nth = str(int(options.get("ffmpeg_threads", 6)))
    args = ["ffmpeg", "-hide_banner", "-loglevel", "warning", "-y", "-filter_threads", "4", "-filter_complex_threads", "4",
            "-ss", f"{ss_in:.3f}", "-t", f"{full + 0.6:.3f}", "-i", str(src_in),   # +0.6: end_punch tails may run past source_end
            "-i", str(dialogue)]
    n_in = 2
    sfx_idx = None
    if sfx_path:
        args += ["-i", str(sfx_path)]
        sfx_idx = n_in
        n_in += 1
    out_starts = list(out_starts_early)
    zease = bool(options.get("zoom_ease", True))
    chain_tail = []
    if float(options.get("sharpen", 0) or 0) > 0:
        chain_tail.append(f"unsharp=5:5:{float(options['sharpen']):.2f}:5:5:0.0")
    chain_tail.append("setsar=1")
    scale_flags = "lanczos+accurate_rnd"

    def finish_chain(i: int, denoise: bool) -> str:
        """ONE resample from the source crop (or the blur-fill canvas) to 1080x1920 (x zoom), then an integer crop for the zoom."""
        t0o, t1o = out_starts[i], out_starts[i] + (pieces[i][1] - pieces[i][0]) / fps
        zs = [] if zooms_in_vfx else [z for z in zooms if z["t"] < t1o and z["end"] > t0o]
        parts = []
        if denoise and options.get("denoise", True):
            parts.append("hqdn3d=1.2:1.0:2.5:2.5")
        if zs:
            ze = _v2_zoom_expr(zs, float(options["zoom_amount"]), ease=zease, var="t", t_off=t0o)
            parts.append(f"scale=w='trunc(1080*({ze})/2)*2':h='trunc(1920*({ze})/2)*2':eval=frame:flags={scale_flags}")
            parts.append("crop=1080:1920:x='(iw-1080)/2':y='(ih-1920)*0.46'")
        else:
            parts.append(f"scale=1080:1920:flags={scale_flags}")
        return ",".join(parts + chain_tail)

    # The teaser shows frames from LATE in the clip at the very start of the output.  Splitting one decoder into all pieces would make ffmpeg hold every frame
    # before that scene in memory until the first piece asks for them ("Cannot allocate memory" on a 40 s AV1 source), so the teaser pieces read their own
    # input (opened at the clip start like input 0, so the trim frame numbers stay the MAIN numbering that edit_render reads back from the saved graph).
    tz_idx = [i_ for i_ in range(len(pieces)) if teaser_on and out_starts[i_] < offset - 1e-6]
    main_idx = [i_ for i_ in range(len(pieces)) if i_ not in tz_idx]
    tu_main = [i_ for i_ in main_idx if i_ in tu_geo]          # stacked pieces read the decoder twice (one branch per panel)
    graph = [f"[0:v]{ov_chain + ',' if ov_chain else ''}fps={fps},split={len(main_idx) + len(tu_main)}" + "".join(f"[s{i}]" + (f"[s{i}b]" if i in tu_geo else "") for i in main_idx)]
    if tz_idx:
        args += ["-ss", f"{ss_in:.3f}", "-t", f"{cold_frames[1] / fps + 0.6:.3f}", "-i", str(src_in)]
        _ov_tz = v8_retag_chain(ov_chain) if ov_chain else ""
        graph.append(f"[{n_in}:v]{_ov_tz + ',' if _ov_tz else ''}fps={fps},split={len(tz_idx)}" + "".join(f"[s{i}]" for i in tz_idx))
        n_in += 1
    for i, (pa, pb, shot, tight_flag) in enumerate(pieces):
        lead, tail_h = holds[i]
        trim = f"trim=start_frame={pa + lead}:end_frame={pb - tail_h},setpts=PTS-STARTPTS"
        if lead or tail_h:
            trim += f",tpad=start_mode=clone:start={lead}:stop_mode=clone:stop={tail_h},setpts=N/({fps}*TB)"  # renumber: the pad frames get negative pts otherwise and concat drops them
        face = pf[i]
        if i in tu_geo:           # two-up: panel A (top) and B (bottom), each a 1080x960 face crop, stacked; no zoom (zooms inside two-up pieces were dropped)
            tg = tu_geo[i]
            for lab_, br_, c_, out_ in (("s%d" % i, "", tg["ct"], "tu%dt" % i), ("s%db" % i, "b", tg["cb"], "tu%du" % i)):
                chain_ = ([",hqdn3d=1.2:1.0:2.5:2.5"] if options.get("denoise", True) else []) + [f",scale=1080:960:flags={scale_flags}"] + [f",{t_}" for t_ in chain_tail]
                graph.append(f"[{lab_}]{trim},crop={c_['cw']}:{c_['ch']}:x={c_['x0']}:y={c_['y0']}{''.join(chain_)}[{out_}]")
            graph.append(f"[tu{i}t][tu{i}u]vstack=inputs=2,drawbox=x=0:y=957:w=1080:h=6:color=0x101014:t=fill,setsar=1[p{i}]")
            continue
        if face is None:
            wide_crop = ""
            wide_fg_h = 608
            if info.get("crop_max_y") or info.get("crop_min_y"):   # keep a burned-in strip out of the wide layout too
                cmin_, cmax_ = int(info.get("crop_min_y") or 0), int(info.get("crop_max_y") or info["height"])
                wide_crop = f",crop=iw:{cmax_ - cmin_}:0:{cmin_}"
                wide_fg_h = round(1080 * (cmax_ - cmin_) / info["width"])
            graph.append(f"[s{i}]{trim}{wide_crop},split=2[bg{i}][fg{i}]")
            graph.append(_blur_fill_graph(f"bg{i}", f"fg{i}", f"w{i}", wide_fg_h))
            graph.append(f"[w{i}]{finish_chain(i, False)}[p{i}]")
        else:
            cw, ch, x0, y0 = v2_crop_window(face, info, float(options["target_face_ratio"]),
                                            tighten=tight_k if tight_flag else 1.0, tight_floor=tight_floor)
            x_expr = str(x0)
            tile_ = face.get("tile")
            lo_x, hi_x = (int(tile_[0]), int(tile_[2])) if tile_ else (0, int(info["width"]))
            track = face.get("track") or []
            if len(track) >= 3 and not face.get("static"):
                shot_start = bounds[shot]
                shift = pa / fps - shot_start
                xs = [c for _, c in track]
                smooth = [sorted(xs[max(0, k - 1):k + 2])[len(xs[max(0, k - 1):k + 2]) // 2] for k in range(len(xs))]
                pts = [(tt - shift, int(max(lo_x, min(hi_x - cw, round(c - cw / 2))))) for (tt, _), c in zip(track, smooth)]
                if max(x for _, x in pts) - min(x for _, x in pts) > 6:
                    x_expr = _crop_curve_expr(pts, "t")
            graph.append(f"[s{i}]{trim},crop={cw}:{ch}:x='{x_expr}':y={y0},{finish_chain(i, True)}[p{i}]")
    graph.append("".join(f"[p{i}]" for i in range(len(pieces))) + f"concat=n={len(pieces)}:v=1:a=0[vz]")
    label = "vz"
    if tpl is not None:
        try:
            import template_overlays as _TO2
            grade_f = _TO2.grade_filter(tpl)
            if grade_f:
                graph.append(f"[vz]{grade_f}[vg]")
                label = "vg"
                log(f"colour grade ({tpl['grade']['preset']}): {grade_f}")
        except Exception as exc:  # noqa: BLE001
            log(f"grade failed ({type(exc).__name__}: {exc})")
    vfx_label_in, vfx_inputs, vfx_rep = label, [], None
    vfx_label_out = label
    if vfx_sel is not None:                                # P3: ONE block between the grade ([vg] / [vz]) and the brand overlay, its inputs are appended LAST
        try:
            import vfx as _VFX
            vfx_all = sorted(list(vfx_sel.items) + list(vfx_zoom_items), key=lambda i_: (i_["t"], i_["preset"]))
            vlines, vfx_inputs, label, vfx_rep = _VFX.build_chain(vfx_all, vfx_scene, W=1080, H=1920, label_in=label, work=work / "vfx")
            graph += vlines
            vfx_sel.items = vfx_all
            vfx_label_out = label
        except Exception as exc:  # noqa: BLE001 - never fail the render for an effect: drop the whole block
            log(f"vfx chain failed ({type(exc).__name__}: {str(exc)[:200]}); rendering without VFX")
            label, vfx_inputs, vfx_rep, vfx_zoom_items = vfx_label_in, [], None, []   # (zooms_in_vfx raises below)
            vfx_label_out = vfx_label_in
            vfx_sel.items = []
            if zooms_in_vfx:
                raise RuntimeError("vfx chain failed after the legacy zooms were moved into it") from exc
    audio_labels = []
    for i, (a, b) in enumerate(segments):
        length = (b - a) / fps
        mute_ = ",volume=0" if (teaser_on and i == 0 and tz_opts.get("mute", False)) else ""      # muted ONLY when asked (template intro.teaser.mute, or the "teaser tanpa suara" checkbox of Generate klip)
        graph.append(f"[1:a]atrim=start_sample={a * 48000 // fps}:end_sample={b * 48000 // fps},asetpts=PTS-STARTPTS,"
                     f"afade=t=in:st=0:d=0.006,afade=t=out:st={max(0.0, length - 0.006):.4f}:d=0.006{mute_}[a{i}]")
        audio_labels.append(f"[a{i}]")
    ducks = (sfx_report.get("duck") or []) if sfx_path else []
    apad_ = f",apad=pad_dur={hold_s:.3f}" if hold_s > 0 else ""          # P2 (B): the held tail has silent dialogue
    if sfx_path and options.get("auto_loudness"):      # the comparison track for the QA gate 'SFX terdengar': the dialogue before ducking and without any SFX
        graph.append("".join(audio_labels) + f"concat=n={len(segments)}:v=0:a=1{apad_}[acat0]")
        graph.append("[acat0]asplit=2[acatd][acatraw]")
        nosfx_master = work / f"{slug}-nosfx-master.wav"
    else:
        graph.append("".join(audio_labels) + f"concat=n={len(segments)}:v=0:a=1{apad_}[acatd]")
    if ducks:      # P0.3: the dialogue is ducked <= duck_db while a sting / pinned event overlaps speech, so the SFX is heard without covering words
        graph.append(f"[acatd]volume=volume='{_duck_expr(ducks)}':eval=frame[acat]")
    else:
        graph.append("[acatd]anull[acat]")
    mix = "[acat]"
    if sfx_idx is not None:
        graph.append(f"[{sfx_idx}:a]asetpts=PTS-STARTPTS[sfxin]")
        mix = "[acat][sfxin]"
    mix_n = 2 if sfx_idx is not None else 1
    end_fade = max(0.02, float(options.get("end_fade_s", 0.12)))
    fade_start = max(0.0, out_final - end_fade)
    limiter = f"alimiter=limit={10 ** ((float(options['true_peak']) - 0.3) / 20):.3f}:attack=5:release=80:level=0"
    if options.get("auto_loudness"):   # loudness is measured on the float master and corrected in the final encode (two-pass loudnorm)
        graph.append(f"{mix}amix=inputs={mix_n}:duration=first:dropout_transition=0:normalize=0[aout]")
    else:
        graph.append(f"{mix}amix=inputs={mix_n}:duration=first:dropout_transition=0:normalize=0,"
                     f"loudnorm=I={float(options['target_lufs']):g}:TP={float(options['true_peak']):g}:LRA=11:linear=true,"
                     f"afade=t=out:st={fade_start:.3f}:d={end_fade:.3f},{limiter}[aout]")
    if brand_overlay and Path(brand_overlay).is_file():
        args += ["-loop", "1", "-framerate", str(fps), "-t", f"{out_final:.3f}", "-i", str(brand_overlay)]
        graph.append(f"[{n_in}:v]format=rgba[brand]")
        graph.append(f"[{label}][brand]overlay=0:0:format=auto:eof_action=pass:shortest=1[vb]")
        label, n_in = "vb", n_in + 1
    if hook_png and Path(hook_png).is_file():
        args += ["-loop", "1", "-framerate", str(fps), "-t", f"{out_final:.3f}", "-i", str(hook_png)]
        if options.get("hook_persistent") or teaser_on:       # (a title mode 'intro' + teaser: the compact title simply waits for the swipe too)
            t0h = offset if teaser_on else 0.0           # with a teaser the compact title fades in right after the swipe, not under the headline
            graph.append(f"[{n_in}:v]format=rgba,fade=t=in:st={t0h:.3f}:d={max(0.04, float(options.get('hook_fade_in_s', 0.25))):.2f}:alpha=1[hk]")
            graph.append(f"[{label}][hk]overlay=0:0:format=auto:eof_action=pass:shortest=1" + (f":enable='gte(t,{t0h:.3f})'" if teaser_on else "") + "[vh]")
        elif float(options.get("intro_hold_s") or 0) > 0:
            # the first frame is held muted for the intro: the title is fully visible from frame 0 (no fade-in), then leaves quickly so it never sits on top of the captions
            graph.append(f"[{n_in}:v]format=rgba,fade=t=out:st=0.10:d=0.45:alpha=1[hk]")
            graph.append(f"[{label}][hk]overlay=0:0:format=auto:eof_action=pass:shortest=1:enable='between(t,0,0.6)'[vh]")
        else:
            graph.append(f"[{n_in}:v]format=rgba,fade=t=in:st=0:d=0.15:alpha=1,fade=t=out:st={hook_secs-0.3:.2f}:d=0.3:alpha=1[hk]")
            graph.append(f"[{label}][hk]overlay=0:0:format=auto:eof_action=pass:shortest=1:enable='between(t,0,{hook_secs})'[vh]")
        label, n_in = "vh", n_in + 1
    teaser_meta = None
    if teaser_on:
        import teaser as _TZ
        import brand_badge as _bb2
        tz_dir = work / "teaser"
        face_idx = [i_ for i_ in range(len(pieces)) if out_starts_early[i_] < offset - 0.01 and pf[i_] is not None]
        zmax_o = 1.0 + max([z.get("amount", z.get("strength", 0.12)) if isinstance(z, dict) else 0.0 for z in zooms if z["t"] < offset] or [0.0])
        open_bottom = None
        for i_ in face_idx:                                # the headline must stay above the heads of the people shown during the teaser
            _cw, ch_, _x0, y0_ = v2_crop_window(pf[i_], info, float(options["target_face_ratio"]),
                                               tighten=tight_k if pieces[i_][3] else 1.0, tight_floor=tight_floor)
            y_out = (pf[i_]["cy"] - 0.80 * pf[i_]["fh"] - y0_) * 1920 / ch_
            y_out = zmax_o * y_out - (zmax_o - 1.0) * 0.46 * 1920
            lim_ = int(y_out) - 24
            open_bottom = lim_ if open_bottom is None else min(open_bottom, lim_)
        emph_ = plan.get("opening_emph") or _TZ.pick_emph(teaser_text, None, int(tz_opts.get("emph_words", 2)))
        open_info = _TZ.make_opening_frames(teaser_text, tz_dir, font_path=_v2_font_path(), emph=emph_, accent=str(tz_opts.get("accent", "#FFD23F")),
                                            top=int(1920 * float(tz_opts.get("top_frac", 0.145))), bottom=open_bottom,
                                            max_size=int(tz_opts.get("max_size", 118)), min_size=int(tz_opts.get("min_size", 76)), fps=fps)
        badge_ = {}
        if tpl is not None:
            import template_render as _TRb
            badge_ = _TRb.badge_args(tpl, Path(__file__).resolve().parent)
        sw_png = work / "teaser-swipe.png"
        sw_info = _TZ.make_swipe_png(sw_png, label=str(badge_.get("text") or ""), mark=_bb2._mark(220, path=badge_.get("mark_path")), font=_bb2._font(92),
                                     accent=str(tpl["hook"]["accent"]) if tpl is not None else "#E0A34A")
        t_args, t_graph, label, n_in = _TZ.overlay_graph(label, n_in, fps=fps, offset=offset, swipe_s=float(tz_opts.get("swipe_s", 0.34)), open_info=open_info,
                                                         swipe_png=sw_png, total_s=out_total, motion_blur=bool(tz_opts.get("motion_blur", True)),
                                                         blur_sigma=float(tz_opts.get("blur_sigma", 10.0)))
        args += t_args
        graph += t_graph
        teaser_meta = {"on": True, "seconds": round(offset, 3), "from_s": round(teaser_rng[0], 3), "to_s": round(teaser_rng[1], 3), "text": teaser_text,
                       "emph": open_info.get("emph"), "lines": open_info.get("lines"), "size": open_info.get("size"), "top": open_info.get("top"),
                       "bottom": open_info.get("bottom"), "head_limit": open_bottom, "swipe_s": float(tz_opts.get("swipe_s", 0.34)), "muted": bool(tz_opts.get("mute", False)), "motion_blur": bool(tz_opts.get("motion_blur", True)),
                       "whoosh": swipe_whoosh, "swipe_png": str(sw_png)}
        log(f"teaser: {teaser_meta}")
    for li, (lpng, lkind, lstart) in enumerate(tpl_layers):
        args += ["-loop", "1", "-framerate", str(fps), "-t", f"{out_final:.3f}", "-i", str(lpng)]
        if lkind == "ticker":
            graph.append(f"[{n_in}:v]format=rgba[tl{li}]")
            graph.append(f"[{label}][tl{li}]overlay=x='-w*(1-min(1,max(0,(t-{lstart:.2f})/0.35)))':y=0:format=auto:eof_action=pass:shortest=1:enable='gte(t,{lstart:.2f})'[vt{li}]")
        elif lkind == "end":
            graph.append(f"[{n_in}:v]format=rgba,fade=t=in:st={lstart:.2f}:d=0.25:alpha=1[tl{li}]")
            graph.append(f"[{label}][tl{li}]overlay=0:0:format=auto:eof_action=pass:shortest=1:enable='gte(t,{lstart:.2f})'[vt{li}]")
        else:
            graph.append(f"[{n_in}:v]format=rgba,fade=t=in:st={lstart:.2f}:d=0.4:alpha=1[tl{li}]")
            graph.append(f"[{label}][tl{li}]overlay=0:0:format=auto:eof_action=pass:shortest=1[vt{li}]")
        label, n_in = f"vt{li}", n_in + 1
    for i, (pattern, s) in enumerate(zip(sticker_patterns, stickers)):
        args += ["-framerate", str(fps), "-start_number", "0", "-i", str(pattern)]
        graph.append(f"[{n_in}:v]format=rgba,setpts=PTS-STARTPTS+{s['t']:.3f}/TB[sk{i}]")
        graph.append(f"[{label}][sk{i}]overlay=x={s['x'] - int(s.get('canvas', 440)) // 2}:y={s['y'] - int(s.get('canvas', 440)) // 2}:format=auto:eof_action=pass[vs{i}]")
        label, n_in = f"vs{i}", n_in + 1
    burn_later = bool(options.get("auto_sync") and options["captions"])
    if options["captions"] and not burn_later:
        graph.append(f"[{label}]{_TR.ass_filter_for(ass, options)}[vcap]")
        label = "vcap"
    vfx_report = None
    first_vfx_in = n_in
    if vfx_sel is not None:
        graph, args, n_in, first_vfx_in = v7_vfx_attach(graph, args, n_in, vfx_inputs)
    if hold_frames > 0:                                       # P2 (B): freeze the last frame (the last word's caption stays on it) while the closing sting plays
        graph.append(f"[{label}]tpad=stop_mode=clone:stop={hold_frames},setpts=N/({fps}*TB)[vhold]")      # renumber: without it the cloned frames share one pts and the cfr output drops them (measured: +1 frame instead of +17)
        label = "vhold"
    graph_text = ";\n".join(graph)
    vfx_title_info = None
    if vfx_rep is not None and vfx_rep.get("title") and hook_png:
        cy_ = ((float(hook_info["top"]) + float(hook_info["bottom"])) / 2.0) if isinstance(locals().get("hook_info"), dict) and hook_info.get("top") is not None else 1920 * 0.17
        graph_text, vfx_title_info = v7_vfx_title_rewrite(graph_text, vfx_rep["title"], cy_)
        if vfx_title_info:
            vfx_rep["title"] = {**vfx_rep["title"], **vfx_title_info}
        else:
            vfx_rep["title"] = None
            vfx_rep.setdefault("rejected", []).append({"preset": "word_slam", "why": "no_title_in_graph"})
    elif vfx_rep is not None and vfx_rep.get("title"):
        vfx_rep["title"] = None
        vfx_rep.setdefault("rejected", []).append({"preset": "word_slam", "why": "no_title_in_graph"})
    if vfx_sel is not None:
        try:
            import vfx as _VFX2
            if vfx_rep is None:
                vfx_rep = {"items": [], "title": None, "ass": [], "rejected": [], "label_out": vfx_label_in}
            from vfx import guarantee as _G2
            notes_ = dict(getattr(vfx_sel, "notes", None) or {})
            try:
                ass_txt_ = Path(ass).read_text(encoding="utf-8") if ass and Path(ass).is_file() else ""
            except OSError:
                ass_txt_ = ""
            side_ = _VFX2.report.write(outdir / f"{slug}-vfx.json", vfx_sel, vfx_scene, vfx_rep, label_in=vfx_label_in, first_input=first_vfx_in,
                                       n_inputs=len(vfx_inputs), pack=options["vfx"], W=1080, H=1920, fps=fps, legacy_dropped=vfx_zoom_dropped,
                                       notes=notes_, dropped=list(getattr(vfx_sel, "dropped", None) or []))
            pres_ = _G2.graph_presence(graph_text, side_, ass_txt_)
            side_["stages"] = {"beats": notes_.get("beats_count"), "plan_raw": notes_.get("plan_raw_count"), "plan_validated": notes_.get("plan_count"),
                               "selected": notes_.get("selected_count"), "final_items": len(side_.get("items", [])), "in_graph": sum(1 for v_ in pres_.values() if v_)}
            (outdir / f"{slug}-vfx.json").write_text(json.dumps(side_, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
            vfx_sel.dropped = side_.get("dropped", [])
            if vfx_beats:
                (outdir / f"{slug}-beats.json").write_text(json.dumps(
                    [{"id": str(b_.get("id")), "t": round(float(b_["t"]), 3), "end": round(float(b_["end"]), 3), "role": b_["role"], "intensity": b_.get("intensity", 2),
                      "words": b_.get("words", ""), "speaker": b_.get("speaker"), "src": b_.get("src", "director")} for b_ in vfx_beats], ensure_ascii=False, indent=1), encoding="utf-8")
            vfx_report = {"sidecar": f"{slug}-vfx.json", "pack": (options["vfx"] or {}).get("pack"), "label_in": vfx_label_in, "label_out": vfx_label_out, "first_input": first_vfx_in,
                          "n_inputs": len(vfx_inputs), "n_items": len(side_.get("items", [])), "zooms_in_vfx": zooms_in_vfx, "rejected": len(side_.get("rejected", [])),
                          "pairs": [dict(p_) for p_ in vfx_sel.pairs], "title": bool(vfx_rep.get("title")), "kinetic": sum(len(c_.get("kinetic") or {}) for c_ in cards),
                          "dropped": len(side_.get("dropped", [])), "stages": side_.get("stages"), "mandatory": (side_.get("notes") or {}).get("mandatory")}
        except Exception as exc:  # noqa: BLE001 - the sidecar is documentation of the render, never a reason to fail it
            log(f"vfx sidecar failed ({type(exc).__name__}: {str(exc)[:160]})")
    script = outdir / f"{slug}-filter.txt"
    script.write_text(graph_text, encoding="utf-8")
    try:    # Edit Video: sidecar with the exact ffmpeg inputs + timeline, so edit_render.py can replay this graph (no effect on the render)
        (outdir / f"{slug}-timeline.json").write_text(json.dumps({
            "slug": slug, "start": start, "fps": fps, "source": str(source), "out_total": out_total, "args": args,
            "end_hold_frames": int(hold_frames), "end_extend_s": 0.0,      # P2 (B): the filter graph holds the last frame / pads the dialogue by this much; a replay must do the same
            "out_final": out_final, "ass_filter": _vfx_ass_filter(ass, options),     # VFX wajib: vfx.visible burns the same captions on its no-effects reference render
            "pieces": [[int(pa), int(pb)] for pa, pb, _s, _t in pieces], "segments": [[int(a), int(b)] for a, b in segments],
            **({"two_up": tu_report} if tu_report.get("pieces") else {}),
            **({"vfx_report": vfx_report} if vfx_report else {})}), encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    video = outdir / f"{slug}-vertical.mp4"
    master = work / f"{slug}-master.mkv"   # near-lossless graph output (video crf 10 + PCM audio), final encode is made from it
    args += ["-filter_complex_script", str(script), "-map", f"[{label}]", "-map", "[aout]",
             "-t", f"{out_final:.3f}", "-threads", nth, "-c:v", "libx264", "-preset", "veryfast", "-crf", "10", "-pix_fmt", "yuv420p",
             "-r", str(fps), "-c:a", "pcm_f32le" if options.get("auto_loudness") else "pcm_s16le", "-ar", str(SAMPLE_RATE), str(master)]
    if nosfx_master is not None:
        args += ["-map", "[acatraw]", "-t", f"{out_final:.3f}", "-c:a", "pcm_f32le", "-ar", str(SAMPLE_RATE), str(nosfx_master)]
    try:      # a long source range (plan cuts) makes ffmpeg commit ~19 GB: give back the ASR / alignment models of this process first ("Cannot allocate memory")
        import caption_asr as _CA
        _CA.unload_models()
        import gc
        gc.collect()
    except Exception:  # noqa: BLE001 - memory relief only
        pass
    _run(args, cwd=outdir)
    # ---- second pass: caption sync from a re-ASR of the OUTPUT audio, loudness measure-and-correct --------------------------
    sync_info: dict = {}
    loud_info: dict = {}
    if options.get("auto_sync") and options["captions"] and cards:
        try:
            sync_info = v4_measure_caption_sync(master, cards, model="base", log=log)
        except Exception as exc:  # noqa: BLE001
            log(f"caption sync measurement failed ({type(exc).__name__}: {exc})")
        if sync_info:
            shift_ms = max(-150.0, min(150.0, sync_info["median_ms"]))
            if abs(shift_ms) < 15.0:
                shift_ms = 0.0
            options["caption_shift_ms"] = round(shift_ms)
            sync_info["applied_shift_ms"] = options["caption_shift_ms"]
            shifted = v4_shift_cards(cards, options["caption_shift_ms"] / 1000.0)
            v2_write_ass(shifted, ass, options)
            v2_write_srt(shifted, srt)
            log(f"caption sync: re-ASR({sync_info['model']}) median {sync_info['median_ms']:.0f} ms, p95 {sync_info['p95_ms']:.0f} ms "
                f"over {sync_info['n']} words -> caption_shift_ms {options['caption_shift_ms']}")
        else:
            log("caption sync: too few matching words, no shift applied")
    if options.get("auto_captions") and burn_later and cards:
        try:
            moved = v4_refine_caption_y(master, cards, options, log=log)
            if moved:
                shifted = v4_shift_cards(cards, float(options.get("caption_shift_ms", 0)) / 1000.0)
                v2_write_ass(shifted, ass, options)
                v2_write_srt(shifted, srt)
        except Exception as exc:  # noqa: BLE001
            log(f"caption y refinement failed ({type(exc).__name__}: {exc})")
    vf_args = ["-vf", _TR.ass_filter_for(ass, options)] if burn_later else []
    af_args = []
    mix_wav = None
    closed_loop = None
    if options.get("auto_loudness"):
        t_i, t_tp = float(options["target_lufs"]), float(options["true_peak"])
        lm = v4_measure_loudness(master, t_i, t_tp)
        loud_info["master"] = lm
        if sfx_path and nosfx_master is not None and (sfx_report or {}).get("events"):
            try:
                closed_loop = v6_closed_loop_mix(nosfx_master, Path(sfx_path), sfx_report, sfx_report.get("duck") or [], outdir, slug, t_i, t_tp, fade_start, end_fade, limiter, log=log,
                                                 max_lift=float((sfx_pol or {}).get("max_lift_db", 6.0)),
                                                 min_lift_db=(float(options.get("sfx_audible_min_db", Q_AUDIBLE_MIN_DB)) if options.get("sfx_justify") else None))
            except Exception as exc:  # noqa: BLE001 - the plain master audio is still a valid result
                log(f"closed-loop SFX mix failed ({type(exc).__name__}: {str(exc)[:160]}); using the plain master audio")
            if closed_loop:
                mix_wav = closed_loop["mix"]
                kept_ = closed_loop["kept"]
                for e_, r_ in zip(kept_, closed_loop["rows"]):
                    e_["boost_db"], e_["final_lift_db"], e_["final_status"], e_["rel_lu"] = r_["boost_db"], r_["lift_db"], r_["status"], r_["rel_lu"]
                    if "audible" in r_:
                        e_["audible"], e_["audible_lift_db"] = r_["audible"], r_["audible_lift_db"]
                        if r_.get("audible_status") == "inaudible_pinned":
                            e_["audible_status"], e_["audible_why"] = "inaudible_pinned", r_.get("audible_why")
                if closed_loop["removed"]:
                    sfx_report["events"] = kept_
                    sfx_report["dropped"] = list(sfx_report.get("dropped") or []) + [{"anchor": r_["anchor"], "kind": r_["kind"], "why": r_["why"], "pinned": bool(r_.get("pinned"))} for r_ in closed_loop["removed"]]
                    log(f"closed-loop: {len(closed_loop['removed'])} event(s) removed as inaudible: {[(r_['t'], r_['role']) for r_ in closed_loop['removed']]}")
                    for r_ in closed_loop["removed"]:        # KUALITAS: an SFX nobody hears is thrown away AND written down with the measured reason (review sheet)
                        q_dropped.append({"_type": "sfx", "id": r_.get("id") or r_.get("sid"), "kind": r_.get("kind"), "src": r_.get("src") or "director", "beat_id": r_.get("beat_id"),
                                          "justify": r_.get("justify"), "reject": "tidak_terdengar", "reject_detail": r_["why"], "t": r_.get("anchor"), "t_out": r_.get("t"), "pinned": bool(r_.get("pinned"))})
                sfx_report["closed_loop"] = {"iterations": closed_loop["iterations"], "lifts": [r_["lift_db"] for r_ in closed_loop["rows"]]}
                if closed_loop.get("relocated"):
                    sfx_report["relocated"] = list(sfx_report.get("relocated") or []) + list(closed_loop["relocated"])
                    sfx_report["closed_loop"]["relocated"] = len(closed_loop["relocated"])
                    sfx_report["events"] = sorted(sfx_report.get("events") or [], key=lambda e_: e_["t"])
                try:
                    (outdir / f"{slug}-sfx-report.json").write_text(json.dumps(sfx_report, indent=1), encoding="utf-8")
                except OSError:
                    pass
        if lm:
            chain = (f"loudnorm=I={t_i:g}:TP={t_tp:g}:LRA=11:measured_I={lm['input_i']:.2f}:measured_LRA={lm['input_lra']:.2f}:"
                     f"measured_TP={lm['input_tp']:.2f}:measured_thresh={lm['input_thresh']:.2f}:offset={lm['target_offset']:.2f}:linear=true")
        else:
            chain = f"loudnorm=I={t_i:g}:TP={t_tp:g}:LRA=11:linear=true"
        af_args = ["-af", f"{chain},afade=t=out:st={fade_start:.3f}:d={end_fade:.3f},{limiter}"]
        if mix_wav is not None:
            af_args = []         # the audio of the final file is the closed-loop mix (already normalised, faded, limited)
    use_nv = v4_nvenc_wanted(options)
    crf = int(options.get("nvenc_cq", 23)) if use_nv else int(options.get("crf", 16))
    size_mb = 0.0
    while True:
        tmp = outdir / f"{slug}-vertical.tmp.mp4"
        if use_nv:
            venc = ["-c:v", "h264_nvenc", "-preset", "p7", "-tune", "hq", "-rc", "vbr", "-cq", str(crf), "-spatial-aq", "1", "-temporal-aq", "1",
                    "-rc-lookahead", "32", "-b:v", "0", "-maxrate", "9M", "-bufsize", "18M", "-profile:v", "high"]
        else:
            venc = ["-c:v", "libx264", "-preset", str(options.get("preset", "slow")), "-crf", str(crf), "-profile:v", "high",
                    "-maxrate", str(options.get("maxrate", "10M")), "-bufsize", str(options.get("bufsize", "20M")), "-threads", nth]
        try:
            _run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(master), *(["-i", str(mix_wav), "-map", "0:v:0", "-map", "1:a:0"] if mix_wav is not None else []), *vf_args, *af_args, *venc,
                  "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
                  "-r", str(fps), "-c:a", "aac", "-b:a", "192k", "-ar", str(SAMPLE_RATE), "-movflags", "+faststart", str(tmp)], cwd=outdir)
        except RuntimeError as exc:
            if use_nv:     # NVENC failed on this machine/clip: x264 for the rest of this render
                log(f"NVENC failed ({str(exc)[:120]!r}); falling back to x264")
                use_nv, crf = False, int(options.get("crf", 16))
                continue
            raise
        size_mb = tmp.stat().st_size / 1e6
        tmp.replace(video)
        log(f"final encode {'nvenc cq' if use_nv else 'x264 crf'} {crf}: {size_mb:.1f} MB")
        cap_mb = float(options.get("max_mb") or 0)
        if cap_mb <= 0 or size_mb <= cap_mb or crf >= (36 if use_nv else 26):
            break
        crf += 1
    options["encoder_used"] = "h264_nvenc" if use_nv else "libx264"
    options["crf_used"] = crf
    nosfx_wav = (outdir / f"{slug}-nosfx.wav") if (closed_loop and (outdir / f"{slug}-nosfx.wav").is_file()) else None
    if nosfx_wav is None and nosfx_master is not None and nosfx_master.is_file() and af_args:     # the same loudness gain / fade / limiter as the final, without the SFX (QA gate 'SFX terdengar')
        try:
            nosfx_wav = outdir / f"{slug}-nosfx.wav"
            _run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(nosfx_master), *af_args, "-c:a", "pcm_s24le", "-ar", str(SAMPLE_RATE), str(nosfx_wav)], cwd=outdir)
        except Exception as exc:  # noqa: BLE001
            nosfx_wav = None
            log(f"no-SFX comparison track failed ({type(exc).__name__}: {str(exc)[:120]})")
    if options.get("auto_loudness"):
        fin = v4_measure_loudness(video, float(options["target_lufs"]), float(options["true_peak"]))
        loud_info["final"] = {"lufs": fin.get("input_i"), "true_peak": fin.get("input_tp"), "lra": fin.get("input_lra")}
        log(f"loudness: master {loud_info.get('master', {}).get('input_i')} LUFS -> final {fin.get('input_i')} LUFS, TP {fin.get('input_tp')} dBTP "
            f"(target {options['target_lufs']} / {options['true_peak']})")
    # ---- KUALITAS WP3b: vfx.visible v2 on the finished file (reference render of the same graph without the effect block) -> rows + verdict in the vfx sidecar ------------
    visible_res = None
    if options.get("vfx_visible") and vfx_sel is not None and vfx_sel.items and vfx_report:
        try:
            from vfx import visible as _VV
            visible_res = _VV.measure(outdir, slug, video, log=log)
            side_v = json.loads((outdir / f"{slug}-vfx.json").read_text(encoding="utf-8"))
            side_v["visible"] = {k_: visible_res.get(k_) for k_ in ("ok", "rows", "noise", "verdict", "frames", "error", "skipped")}
            (outdir / f"{slug}-vfx.json").write_text(json.dumps(side_v, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
            vfx_report["visible"] = {"ok": visible_res.get("ok"), "verdict": {k_: (visible_res.get("verdict") or {}).get(k_) for k_ in ("ok", "n", "n_visible", "n_mandatory")}}
            log(f"vfx.visible: {vfx_report['visible']}")
        except Exception as exc:  # noqa: BLE001 - a measurement, never a reason to lose the render
            visible_res = {"ok": None, "error": f"{type(exc).__name__}: {str(exc)[:120]}", "rows": []}
            log(f"vfx.visible measurement failed ({visible_res['error']})")
    # ---- KUALITAS: the caption sidecar, the gates, the review sheet and the verdict (NEEDS_REVIEW) -------------------------------------------------------------------
    q_result: dict = {}
    if q_on:
        sfx_rows_q = [dict(r_, t_out=r_.get("t")) for r_ in (sfx_report.get("events") or [])] if sfx_report else []
        vfx_rows_q = []
        if vfx_sel is not None:
            for i_ in vfx_sel.items:
                if i_.get("zoom_legacy"):          # the old calm-rhythm punch zooms are not AI-placed effects: they stay out of the judge / the lint
                    continue
                vfx_rows_q.append({"id": i_.get("id"), "t": float(i_["t"]), "t_out": float(i_["t"]), "preset": i_.get("preset"), "intensity": i_.get("intensity"), "beat_role": i_.get("beat_role"),
                                   "beat_id": i_.get("beat_id"), "wajib": v8_vfx_is_mandatory(i_), "judge": i_.get("judge"), "status": "keep", "src": "director",
                                   "reason": str(i_.get("origin") or "")})
            for d_ in getattr(vfx_sel, "dropped", None) or []:
                if str(d_.get("stage")) not in ("kualitas", "juri", "zoom_stack"):            # what the selector refused itself (our own refusals are in q_dropped already)
                    q_dropped.append({"_type": "vfx", "preset": d_.get("preset"), "kind": d_.get("preset"), "t": d_.get("t"), "t_out": d_.get("t"), "reject": str(d_.get("why") or "select"),
                                      "reject_detail": f"stage {d_.get('stage')}", "beat_id": d_.get("beat_id")})
        q_pack = options.get("vfx") or {}
        q_result = v8_finish_quality(
            slug=slug, outdir=outdir, clip_id=candidate.get("clip_id"), duration=out_final, cards=cards, shift_s=float(options.get("caption_shift_ms", 0)) / 1000.0, q_in=q_in,
            clip_start=float(candidate["source_start"]), hook=hook, hook_source=str(raw_plan.get("title_source") or candidate.get("hook_source") or "ai"),
            title_judge=(_opening_of(edit_plan if edit_plan is not None else candidate.get("edit_plan")) or {}).get("title_judge"), words_clip=words, cut_times=cut_times,
            out_total=out_total, sfx_rows=sfx_rows_q, vfx_items=vfx_rows_q, dropped=q_dropped, overlay=overlay_info, judge_stats=q_judge_stats,
            limits={"max_vfx_per_10s": q_pack.get("max_per_10s")} if q_pack.get("max_per_10s") is not None else {}, closed_loop_ran=bool(closed_loop),
            min_lift_db=float(options.get("sfx_audible_min_db", Q_AUDIBLE_MIN_DB)), cut_moves=cut_moves,
            t_of_src=lambda ts: v2_remap_soft(float(ts) - float(candidate["source_start"]), main_segments, fps) + offset, log=log,
            source_id=v8_source_id(project, source), plan_opening=_opening_of(edit_plan if edit_plan is not None else candidate.get("edit_plan")),
            words_src=v8_words_src(words, start, float(candidate["source_start"])), src_range=(float(candidate["source_start"]), float(candidate["source_start"]) + float(full)),
            teaser_src=({"from_s": start + float(teaser_rng[0]), "to_s": start + float(teaser_rng[1])} if teaser_on else None),
            check_title=bool(options.get("title_judge", True)), visible=visible_res, beats=list(plan.get("beats") or []),
            plan_cuts=[(float(a_), float(b_)) for a_, b_ in (raw_plan.get("cuts") or []) if isinstance(a_, (int, float)) and isinstance(b_, (int, float))] or None,       # source seconds
            story=raw_plan.get("story") if isinstance(raw_plan.get("story"), dict) else None,
            sentence_cuts=v8_sentence_cuts(pieces, fps, offset, teaser_on),
            warnings=(["ending_incomplete: akhir klip belum tuntas dalam batas 2 menit (kalimat / ide belum selesai), tidak diberi filler"] if candidate.get("ending_incomplete") else []))
    if tpl is not None:
        try:
            first_cap = " ".join(w["shown"] for w in cards[0]["words"]) if cards else ""
            meta = {"template": tpl["id"], "engine": tpl["layout"]["engine"], "hook": hook if options["big_hook"] else first_cap,
                    "hook_style": tpl["hook"]["style"], "first_caption": first_cap, "title_en": plan_titles["title_en"],
                    "title_id": plan_titles["title_id"], "topic": plan_topic, "hook_persistent": bool(persistent and options["big_hook"] and hook),
                    "hook_layout": ({k_: v_ for k_, v_ in hook_info.items() if k_ in ("top", "bottom", "size", "lines", "panel", "text_bbox", "zone")} if isinstance(locals().get("hook_info"), dict) else None),
                    "hook_png": str(hook_png) if hook_png else None, "hook_seconds": hook_secs, "title_panel": title_panel_on, "teaser": teaser_meta, "disclaimer": tpl["footer"]["text_id" if tpl["footer"]["language"] == "id" else "text_en"] if tpl["footer"]["enabled"] else "",
                    "end_hold_frames": int(hold_frames), "opening": _opening_of(edit_plan if edit_plan is not None else candidate.get("edit_plan")),
                    **({"quality": {"status": q_result.get("status"), "reasons": q_result.get("reasons"), "captions": q_result.get("captions"), "judge_stats": q_result.get("judge_stats"),
                                    "overlay": q_result.get("overlay"), "dropped": q_result.get("dropped"), "title": q_result.get("title"),
                                    "vfx_visible": q_result.get("vfx_visible"), "gates": q_result.get("gates")}} if q_result else {})}
            (outdir / f"{slug}-meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            log(f"meta write failed ({type(exc).__name__}: {exc})")
    return {"template": tpl["id"] if tpl else None, "ending": ending_info, "video": str(video), "ass": str(ass), "srt": str(srt), "duration": out_final, "segments": segments,
            "pieces": pieces, "zooms": zooms, "stickers": stickers, "cards": cards, "bounds": bounds,
            "framing": framing, "holds": holds, "cut_times": cut_times, "end": end, "options": options, "outdir": str(outdir),
            "hook_info": locals().get("hook_info"), "hook_bottom": locals().get("hook_bottom"), "crop_info": info,
            "piece_faces": pf, "two_up": tu_report, "shot_notes": shot_notes, "laugh_spans": laugh_spans, "laugh_trim": laugh_report,
            "reactions": reactions, "sync": sync_info, "loudness": loud_info, "piece_geo": piece_geo,
            "sfx_report": sfx_report, "nosfx_wav": str(nosfx_wav) if nosfx_wav else None, "whisper_filter": candidate.get("_whisper_filter"),
            "title_panel": title_panel_on, "title_zone": zone_stats, "teaser": teaser_meta, "vfx_report": vfx_report,
            # KUALITAS WP3: what the review sheet / auto_clip / the dashboard read
            "quality": q_result, "vfx_visible": visible_res, "needs_review": {"status": q_result.get("status", "OK"), "reasons": q_result.get("reasons", [])} if q_result else None,
            "captions": q_result.get("captions"), "judge_stats": q_result.get("judge_stats", q_judge_stats), "overlay": q_result.get("overlay"), "dropped": q_dropped,
            "cut_moves": cut_moves, "min_out": min_out_info, "plan_cuts": plan_cut_rows}


# ===========================================================================
# CLIP LAB V4 AUTO - the hand tricks of the v3 clips, done automatically.
# Everything below is switched on by render_clip_auto() (or the matching V2_DEFAULTS keys);
# render_clip_v2() with the default options behaves as before.  No module-level mutable state is written
# during a render, so several renders can run in parallel threads/processes.
# ===========================================================================
import os as _os

if _os.environ.get("CLIPLAB_DATA_DIR"):
    DATA_DIR = Path(_os.environ["CLIPLAB_DATA_DIR"])

V4_AUTO_ON = {
    "auto_burnin": True,          # detect a burned-in timecode/watermark strip, keep every crop clear of it
    "auto_tiles": True,           # split-screen seam detection, crops stay inside the speaker's tile
    "two_up": "off",              # auto = stacked two-person layout while two people talk to each other (two_up.py; template framing.two_up, CLI --two-up); off = single crop only
    "auto_framing": True,         # YuNet faces + mouth/speech correlation + confidence, wide fallback when unsure
    "auto_subshots": True,        # long source shots -> alternating loose/tight sub-shots on phrase boundaries
    "auto_reaction": True,        # cut to a laughing non-speaker on laughter (max 3)
    "laugh_trim": True,           # dead part of a laughter gap -> <= 0.8 s
    "closeup_caption_y": True,    # captions 0.74 on close-ups (0.72 otherwise)
    "static_face_override": True, # a barely moving face gets a static crop (no pan jitter)
    "auto_captions": True,        # min font size, 2 lines instead of shrinking, face-overlap avoidance
    "auto_sync": True,            # re-ASR of the output audio -> caption_shift_ms in a second (cheap) pass
    "auto_loudness": True,        # measure-and-correct to target_lufs (two-pass loudnorm)
}
V2_DEFAULTS.update({k: False for k in V4_AUTO_ON})
V2_DEFAULTS.update({
    "crop_min_y": 0,              # px; crop windows never start above this source row (top watermark). 0 = off
    "caption_shift_ms": 0,        # added to every caption time (auto_sync sets it)
    "caption_size": 96,           # base caption font size (px at 1080 wide)
    "caption_min_size": 80,       # a card never goes below this (it wraps to 2 lines instead)
    "caption_y_closeup": 0.74,    # caption centre when the face fills > 33% of the crop
    "caption_y_max": 0.78,        # caption bottom never below this fraction of the height (bottom-22% UI zone)
    "hook_min_size": 64,
    "end_fade_s": 0.12,           # fade-out length of the last frames/audio (auto mode: 0.25)
    "end_after_laugh_max": 0.5,   # s: tail after the last laugh ends (auto mode)
    "sub_min_piece": 2.2,         # s: calm rhythm: a scale change never makes a piece shorter than this
    "sub_spacing": 4.0,           # s: at most one scale change per this many seconds on the same person, never back to the old scale
    "zoom_max": 3,                # calm rhythm: punch-in zooms per clip
    "zoom_spacing_auto": 4.0,     # s between punch-in zooms
    "zoom_cap": 0.10,             # strength cap of an automatic punch-in
    "zoom_cut_guard": 0.6,        # s: no zoom starts this close to a sub-shot / jump cut of the same person
    "max_reactions": 2,
    "reaction_min": 1.2,          # s
    "tail_extend_s": 5.0,         # the clip continues ~5 s after the last punchline (plan end_s = punchline end), snapped to a sentence/phrase
                                  # end 4.0-6.0 s after it, never mid-word; a long pause (new topic) ends it earlier; 0 = old behaviour
    "tail_min": 4.0, "tail_max": 6.0,
    "emoji_stickers": False,      # OFF: plan {"emoji": ..} stickers and the heuristic emoji auto-stickers are dropped (stickers = generated images
                                  # {"gen": noun} via sticker_gen, or the opt-in cat_laugh image); True brings the old emoji pops back
    "gpu_encode": "auto",         # "auto" = h264_nvenc when it works (self-test), True = force (x264 on error), False = x264 only
    "nvenc_cq": 23,               # tuned on a 8 s sample: cq 23 ~ x264 slow crf 16 in size and SSIM, 3.4x faster
    "ffmpeg_threads": 6,          # per ffmpeg process (the machine is shared); pipeline subprocesses run at BELOW_NORMAL priority
    "conf_min": 0.45,             # speaker confidence below this -> wide/group/last-speaker fallback
})

_YUNET_PATH = Path(__file__).resolve().parent / "assets" / "models" / "yunet.onnx"


def v4_yunet(width: int, height: int, score: float = 0.8):
    """New detector per call (the OpenCV object is not thread-safe). None when the model file is missing."""
    import cv2
    if not _YUNET_PATH.is_file() or not hasattr(cv2, "FaceDetectorYN"):
        return None
    return cv2.FaceDetectorYN.create(str(_YUNET_PATH), "", (width, height), score, 0.3, 5000)


def v4_detect_faces(det, frame, work_w: int = 1280, min_score: float = 0.82) -> list[dict]:
    """Faces in source pixels: {x,y,w,h,score,cx,cy,fh,lm(5x2)}. Non-face rejection: score, size relative to the biggest
    face in the frame, aspect ratio, a little skin tone."""
    import cv2
    H, W = frame.shape[:2]
    sc = min(1.0, work_w / W)
    small = cv2.resize(frame, (round(W * sc), round(H * sc)), interpolation=cv2.INTER_AREA) if sc < 1 else frame
    det.setInputSize((small.shape[1], small.shape[0]))
    _, raw = det.detect(small)
    faces = []
    if raw is None:
        return faces
    for r in raw:
        x, y, w, h, s = [float(v) for v in (r[0], r[1], r[2], r[3], r[-1])]
        if s < min_score or w < 8 or h < 8 or not (0.55 <= w / h <= 1.25):
            continue
        lm = [(float(r[4 + 2 * k]) / sc, float(r[5 + 2 * k]) / sc) for k in range(5)]
        x, y, w, h = x / sc, y / sc, w / sc, h / sc
        x0, y0, x1, y1 = max(0, int(x)), max(0, int(y)), min(W, int(x + w)), min(H, int(y + h))
        if x1 - x0 < 6 or y1 - y0 < 6:
            continue
        ycc = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2YCrCb)
        skin = float((cv2.inRange(ycc, (0, 130, 74), (255, 177, 132)) > 0).mean())
        if skin < 0.10:
            continue
        faces.append({"x": x, "y": y, "w": w, "h": h, "score": s, "cx": x + w / 2, "cy": y + h / 2 + 0.04 * h,
                      "fh": h * 1.08, "lm": lm, "skin": skin})
    if faces:
        top = max(f["h"] for f in faces)
        faces = [f for f in faces if f["h"] >= 0.30 * top and f["h"] >= 0.030 * H]
    return faces


def _v4_group(vals, gap):
    """Consecutive integer runs -> [(start, end)]"""
    out = []
    for v in vals:
        if out and v - out[-1][1] <= gap:
            out[-1][1] = v
        else:
            out.append([v, v])
    return [tuple(x) for x in out]


def v4_find_tiles(gray, min_frac: float = 0.05, max_depth: int = 3) -> list[tuple[int, int, int, int]]:
    """Split-screen / inset detector on one gray frame. Seams are straight lines that span (almost) the whole region:
    a thin dark band (digital black separator, brighter content on both sides) or a one-pixel luminance step.
    Recursive guillotine split; returns tile rectangles (x0, y0, x1, y1), a single full rect when nothing is split."""
    import numpy as np
    H, W = gray.shape
    g = gray.astype(np.int16)

    def seam_lines(x0, y0, x1, y1, horizontal: bool):
        reg = g[y0:y1, x0:x1]
        if not horizontal:
            reg = reg.T
        n, m = reg.shape
        if n < 60 or m < 60:
            return []
        dark = (reg < 42).mean(axis=1)
        cand = [int(i) for i in np.where(dark > 0.93)[0] if 0.06 * n < i < 0.94 * n]
        lines = []
        for a, b in _v4_group(cand, 1):
            if not (2 <= b - a + 1 <= 16):
                continue
            above = reg[max(0, a - 22):max(1, a - 5)]
            below = reg[b + 6:min(n, b + 23)]
            if above.size == 0 or below.size == 0:
                continue
            band = float(reg[a:b + 1].mean())
            if float(above.mean()) - band > 16 and float(below.mean()) - band > 16 and float(above.mean()) > 25 and float(below.mean()) > 25:
                lines.append(((a + b) // 2, a, b))
        # one pixel luminance step spanning the region (no dark border)
        step = (np.abs(reg[1:] - reg[:-1]) > 40).mean(axis=1)
        for i in np.where(step > 0.97)[0]:
            i = int(i)
            if 0.12 * n < i < 0.88 * n and all(abs(i - c) > 8 for c, _, _ in lines):
                near = reg[max(0, i - 12):i - 1], reg[i + 2:i + 13]
                if all(x.size and x.mean() > 22 for x in near):   # not a letterbox edge
                    lines.append((i, i, i + 1))
        return lines

    def split(x0, y0, x1, y1, depth):
        if depth >= max_depth:
            return [(x0, y0, x1, y1)]
        best = None
        for horizontal in (True, False):
            for c, a, b in seam_lines(x0, y0, x1, y1, horizontal):
                n = (y1 - y0) if horizontal else (x1 - x0)
                share = min(c, n - c) / n
                if best is None or share > best[0]:
                    best = (share, horizontal, c, a, b)
        if best is None:
            return [(x0, y0, x1, y1)]
        _, horizontal, c, a, b = best
        if horizontal:
            parts = [(x0, y0, x1, y0 + a), (x0, y0 + b + 1, x1, y1)]
        else:
            parts = [(x0, y0, x0 + a, y1), (x0 + b + 1, y0, x1, y1)]
        out = []
        for p in parts:
            out += split(*p, depth + 1)
        return out

    tiles = [t for t in split(0, 0, W, H, 0) if (t[2] - t[0]) * (t[3] - t[1]) >= min_frac * W * H]
    return tiles or [(0, 0, W, H)]


def v4_shot_tiles(frames) -> list[tuple[int, int, int, int]]:
    """Tiles of a shot from several frames: a layout is accepted when >= 2/3 of the frames agree on it (same seams +-6 px)."""
    import cv2
    sets = [v4_find_tiles(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)) for f in frames]
    if not sets:
        return []
    best, best_hits = sets[0], 0
    for s in sets:
        hits = sum(1 for o in sets if len(o) == len(s) and all(any(max(abs(a - b) for a, b in zip(t, u)) <= 6 for u in o) for t in s))
        if hits > best_hits:
            best, best_hits = s, hits
    if best_hits * 3 >= 2 * len(sets):
        return best
    full = [s for s in sets if len(s) == 1]
    return full[0] if full else best


KEEP_SOURCE_TIMER_TEMPLATES = ("podcast",)       # templates whose source shows a podcast timer / timestamp strip: the viewer keeps seeing it


def keeps_source_timer(tpl_or_id) -> bool:
    """True for podcast templates: the burned-in timecode of the source is kept (user rule "timeframe tetap kelihatan"), so auto_burnin must NOT
    turn it into a crop limit that cuts the strip out of the picture.  Accepts a template dict, its id, or None (-> False)."""
    tid = str((tpl_or_id or {}).get("id") if isinstance(tpl_or_id, dict) else tpl_or_id or "").lower()
    return any(tid == t or tid.startswith(t + "_") or tid.startswith(t + "-") for t in KEEP_SOURCE_TIMER_TEMPLATES)


def v4_detect_burnin(source: Path, cache: Path | None = None, samples: int = 56, log: Callable[[str], None] = print) -> dict:
    """Persistent static text strip (burned-in timecode / watermark) in the top or bottom 2-10% of the picture.
    A pixel is 'text-like' when it is a bright thin stroke; a strip is a row band where such pixels sit at the same place in
    most frames sampled over the whole source (different shots, so furniture does not persist).
    Returns {} or {"strip": [x0,y0,x1,y1], "where": "bottom"|"top", "crop_max_y"|"crop_min_y": px, "persistence": p}."""
    import cv2
    import numpy as np
    if cache is not None and cache.is_file():
        try:
            return json.loads(cache.read_text(encoding="utf-8"))
        except Exception:
            pass
    info = _source_info(source)
    W, H, dur = info["width"], info["height"], info["duration"]
    sw = 960
    sh = round(H * sw / W)
    cap = cv2.VideoCapture(str(source))
    acc = np.zeros((sh, sw), np.float32)
    n = 0
    for k in range(samples):
        t = dur * (0.03 + 0.94 * (k + 0.5) / samples)
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, fr = cap.read()
        if not ok:
            continue
        g = cv2.cvtColor(cv2.resize(fr, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
        local = cv2.GaussianBlur(g, (0, 0), 4)
        thin = cv2.GaussianBlur(g, (0, 0), 0.8) - local        # bright thin strokes (text), not large bright areas
        acc += ((thin > 14) & (g > 120)).astype(np.float32)
        n += 1
    cap.release()
    result: dict = {}
    if n >= 12:
        pers = cv2.dilate(acc / n, np.ones((3, 3), np.float32))      # tolerate 1 px jitter
        hot = pers > 0.55
        for where, (r0, r1) in (("bottom", (int(sh * 0.90), sh)), ("top", (0, int(sh * 0.10)))):
            band = hot[r0:r1]
            ys, xs = np.where(band)
            if len(xs) < 40:
                continue
            ys = ys + r0
            x0, x1 = int(xs.min()), int(xs.max())
            y0, y1 = int(ys.min()), int(ys.max())
            width, height = (x1 - x0 + 1) / sw, (y1 - y0 + 1) / sh
            density = float(band[:, x0:x1 + 1].mean())
            if 0.03 <= width <= 0.5 and 0.012 <= height <= 0.08 and density > 0.06:
                sc = W / sw
                strip = [int(x0 * sc), int(y0 * sc), int((x1 + 1) * sc), int((y1 + 1) * sc)]
                margin = int(0.012 * H)
                result = {"strip": strip, "where": where, "persistence": round(density, 3), "samples": n}
                if where == "bottom":
                    result["crop_max_y"] = max(int(0.5 * H), strip[1] - margin) // 2 * 2
                else:
                    result["crop_min_y"] = min(int(0.5 * H), strip[3] + margin) // 2 * 2
                break
    if cache is not None:
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_suffix(f".{_os.getpid()}.tmp")
            tmp.write_text(json.dumps(result), encoding="utf-8")
            tmp.replace(cache)
        except Exception:
            pass
    log("burn-in strip: " + (json.dumps(result) if result else "none found"))
    return result


# ---------------------------------------------------------------------------
# V4 framing: YuNet faces, mouth motion x speech loudness, tiles, per-shot confidence
# ---------------------------------------------------------------------------
def _v4_mouth_patch(gray, f):
    """48x24 gray patch of the mouth (from the YuNet landmarks), None if it falls outside the frame."""
    import cv2
    (rx, ry), (lx, ly) = f["lm"][3], f["lm"][4]
    mx, my = (rx + lx) / 2, (ry + ly) / 2
    mw = max(6.0, abs(lx - rx))
    x0, x1, y0, y1 = int(mx - 0.85 * mw), int(mx + 0.85 * mw), int(my - 0.55 * mw), int(my + 0.65 * mw)
    H, W = gray.shape
    if x0 < 0 or y0 < 0 or x1 > W or y1 > H or x1 - x0 < 6 or y1 - y0 < 4:
        return None
    return cv2.resize(gray[y0:y1, x0:x1], (48, 24), interpolation=cv2.INTER_AREA)


def _v4_tile_of(tiles, cx, cy):
    for t in tiles:
        if t[0] <= cx < t[2] and t[1] <= cy < t[3]:
            return t
    return min(tiles, key=lambda t: abs((t[0] + t[2]) / 2 - cx) + abs((t[1] + t[3]) / 2 - cy)) if tiles else None


def _v4_refine_speaker(source: Path, start: float, a: float, b: float, tracks: list[dict], audio_db: list[float], det,
                       W: int, H: int, hop: float = 0.02, fps: float = 12.5) -> dict:
    """Second look at an unsure multi-face shot: decode just this shot at 12.5 fps and correlate each face's mouth motion with the
    dialogue loudness over the SAME frame intervals (the 5 fps first pass is too coarse for that). {id(track): (corr, motion, n)}."""
    import cv2
    import numpy as np
    proc = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", f"{start + a:.3f}", "-t", f"{b - a:.3f}",
                             "-i", str(source), "-an", "-vf", f"fps={fps:g}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=_LOW_PRIORITY, bufsize=W * H * 3 * 2)
    meds = []
    for tr in tracks:
        meds.append((float(np.median([h[0] for h in tr["hist"]])), float(np.median([h[1] for h in tr["hist"]])), tr["mh"]))
    prev = [None] * len(tracks)
    mot = [[] for _ in tracks]
    amp = [[] for _ in tracks]
    k = 0
    try:
        while True:
            raw = proc.stdout.read(W * H * 3)
            if len(raw) < W * H * 3:
                break
            frame = np.frombuffer(raw, np.uint8).reshape(H, W, 3)
            t = a + k / fps
            k += 1
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = v4_detect_faces(det, frame, min_score=0.7)
            lo, hi = int((t - 1.0 / fps) / hop), int(t / hop) + 1
            seg = audio_db[max(0, lo):hi] or [-90.0]
            level = 10 ** (float(np.mean(seg)) / 20)
            for i, (mx, my, mh) in enumerate(meds):
                near = [f for f in faces if math.hypot(f["cx"] - mx, f["cy"] - my) < 0.7 * mh]
                patch = _v4_mouth_patch(gray, min(near, key=lambda f: math.hypot(f["cx"] - mx, f["cy"] - my))) if near else None
                if patch is not None and prev[i] is not None:
                    mot[i].append(float(cv2.absdiff(patch, prev[i]).mean()) / 255.0)
                    amp[i].append(level)
                prev[i] = patch
    finally:
        try:
            proc.stdout.close()
            proc.kill()
        except Exception:
            pass
    out = {}
    for i, tr in enumerate(tracks):
        corr = 0.0
        if len(mot[i]) >= 8 and np.std(mot[i]) > 1e-9 and np.std(amp[i]) > 1e-9:
            corr = float(np.corrcoef(amp[i], mot[i])[0, 1])
        out[id(tr)] = (corr, float(np.mean(mot[i])) if mot[i] else 0.0, len(mot[i]))
    return out


def v4_analyze_shots(source: Path, start: float, bounds: list[float], audio_db: list[float] | None = None,
                     info: dict | None = None, options: dict | None = None, hop: float = 0.02,
                     log: Callable[[str], None] = print) -> tuple[list[dict | None], list[dict]]:
    """Per shot: the active speaker's face (or a fallback) + a confidence in [0, 1] + the split-screen tile it lives in.
    Returns (framing, notes); framing[i] is None when the shot should be shown wide (blur-fill): no face, tile too small,
    or an unsure speaker in a group that does not fit one 9:16 crop. notes[i] explains every fallback."""
    import cv2
    import numpy as np
    options = options or V2_DEFAULTS
    info = dict(info or _source_info(source))
    W, H = info["width"], info["height"]
    cmax, cmin = int(info.get("crop_max_y") or H), int(info.get("crop_min_y") or 0)
    det = v4_yunet(W, H)
    if det is None:
        log("YuNet model missing: falling back to the Haar analysis")
        old = v2_analyze_framing(source, start, bounds, audio_db=audio_db)
        return old, [{"a": a, "b": b, "reason": "haar"} for a, b in zip(bounds, bounds[1:])]
    min_tile_h = int(options.get("min_tile_h", 600))
    conf_min = float(options.get("conf_min", 0.45))
    framing: list[dict | None] = []
    notes: list[dict] = []
    last_conf = None
    # ---- ONE sequential decode (5 fps, full resolution) instead of ~500 seeks into an AV1 file
    n_shots = len(bounds) - 1
    sample_fps = 5.0
    shot_of_k: dict[int, int] = {}
    for si, (a, b) in enumerate(zip(bounds, bounds[1:])):
        for k in range(int(math.floor((a + 0.06) * sample_fps)), int(math.ceil((b - 0.04) * sample_fps)) + 1):
            if a + 0.08 <= k / sample_fps < b - 0.04:
                shot_of_k[k] = si
        if not any(v == si for v in range(0)):
            pass
    ks_by_shot: dict[int, list[int]] = {}
    for k, si in sorted(shot_of_k.items()):
        ks_by_shot.setdefault(si, []).append(k)
    for si, (a, b) in enumerate(zip(bounds, bounds[1:])):   # a shot too short for a sample still gets its middle frame
        if si not in ks_by_shot:
            k = int(round((a + b) / 2 * sample_fps))
            shot_of_k.setdefault(k, si)
            ks_by_shot[si] = [k]
    keep_tile = {}
    for si, ks in ks_by_shot.items():
        for q in (0.2, 0.5, 0.8):
            keep_tile.setdefault(ks[min(len(ks) - 1, int(q * len(ks)))], set()).add(si)
    shot_data = [{"tracks": [], "tile_frames": []} for _ in range(n_shots)]
    last_k = max(shot_of_k) if shot_of_k else -1
    proc = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", f"{start:.3f}", "-t", f"{bounds[-1] + 0.3:.3f}",
                             "-i", str(source), "-an", "-vf", f"fps={sample_fps:g}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=_LOW_PRIORITY, bufsize=W * H * 3 * 2)
    k = -1
    try:
        while k < last_k:
            raw = proc.stdout.read(W * H * 3)
            if len(raw) < W * H * 3:
                break
            k += 1
            si = shot_of_k.get(k)
            if si is None:
                continue
            frame = np.frombuffer(raw, np.uint8).reshape(H, W, 3)
            t = k / sample_fps
            a = bounds[si]
            tracks = shot_data[si]["tracks"]
            if si in keep_tile.get(k, ()) and len(shot_data[si]["tile_frames"]) < 3:
                shot_data[si]["tile_frames"].append(frame.copy())
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            for f in v4_detect_faces(det, frame):
                if f["cy"] > 0.92 * H:
                    continue
                tr = next((x for x in tracks if math.hypot(f["cx"] - x["cx"], f["cy"] - x["cy"]) < max(f["fh"], x["fh"]) * 0.8), None)
                if tr is None:
                    tr = {"cx": f["cx"], "cy": f["cy"], "fh": f["fh"], "n": 0, "motion": [], "mt": [], "mouth": None, "hist": [],
                          "times": [], "smile": [], "score": []}
                    tracks.append(tr)
                patch = _v4_mouth_patch(gray, f)
                if patch is not None and tr["mouth"] is not None:
                    mv = float(cv2.absdiff(patch, tr["mouth"]).mean()) / 255.0
                    tr["motion"].append(mv)
                    tr["mt"].append((float(t), mv))
                tr["mouth"] = patch
                (rx, ry), (lx, ly) = f["lm"][3], f["lm"][4]
                tr["smile"].append(abs(lx - rx) / max(1.0, f["w"]))
                tr["cx"], tr["cy"], tr["fh"] = f["cx"], f["cy"], f["fh"]
                tr["n"] += 1
                tr["hist"].append((f["cx"], f["cy"], f["fh"]))
                tr["times"].append(float(t) - a)
                tr["score"].append(f["score"])
    finally:
        try:
            proc.stdout.close()
            proc.kill()
        except Exception:
            pass
    for si, (a, b) in enumerate(zip(bounds, bounds[1:])):
        note: dict = {"a": round(a, 3), "b": round(b, 3)}
        tracks, tile_frames = shot_data[si]["tracks"], shot_data[si]["tile_frames"]
        tiles = [(0, 0, W, H)]
        if options.get("auto_tiles", True) and tile_frames:
            tiles = v4_shot_tiles(tile_frames)
        multi = len(tiles) > 1
        note["tiles"] = [list(t) for t in tiles] if multi else []
        if not tracks:
            framing.append(None)
            note["reason"] = "no face"
            notes.append(note)
            continue
        top_n = max(tr["n"] for tr in tracks)
        valid = [tr for tr in tracks if tr["n"] >= max(2, 0.3 * top_n)] or tracks
        for tr in valid:
            tr["tile"] = _v4_tile_of(tiles, float(np.median([c for c, _, _ in tr["hist"]])), float(np.median([c for _, c, _ in tr["hist"]])))
            tr["mh"] = float(np.median([h for _, _, h in tr["hist"]]))
        # every usable face of the shot (median position / size): the two_up planner picks its two people from this list
        note["people"] = [{"cx": float(np.median([c for c, _, _ in tr["hist"]])), "cy": float(np.median([c for _, c, _ in tr["hist"]])),
                           "fh": tr["mh"], "n": tr["n"], "cx_lo": float(np.percentile([c for c, _, _ in tr["hist"]], 5)),
                           "cx_hi": float(np.percentile([c for c, _, _ in tr["hist"]], 95))} for tr in valid]

        def score(tr):
            motion = sum(tr["motion"]) / len(tr["motion"]) if tr["motion"] else 0.0
            corr = 0.0
            if audio_db and len(tr["mt"]) >= 4:
                amp = []
                for tt, _ in tr["mt"]:
                    seg = audio_db[max(0, int((tt - 0.1) / hop)):int((tt + 0.1) / hop) + 1] or [-90.0]
                    amp.append(10 ** (max(seg) / 20))
                mv = [m for _, m in tr["mt"]]
                if np.std(amp) > 1e-9 and np.std(mv) > 1e-9:
                    corr = float(np.corrcoef(amp, mv)[0, 1])
            tr["corr"], tr["mot"] = corr, motion
            return motion * 8.0 * math.sqrt(tr["n"]) + 0.002 * tr["mh"] + 0.02 * tr["n"] / top_n + 0.8 * max(0.0, corr)
        ranked = sorted(valid, key=score, reverse=True)
        best = ranked[0]
        s1 = score(best)
        s2 = score(ranked[1]) if len(ranked) > 1 else 0.0
        if len(valid) == 1:
            conf = 0.9
        else:
            margin = (s1 - s2) / max(s1, 1e-6)
            conf = float(np.clip(0.30 + 0.85 * margin + 0.35 * max(0.0, best["corr"]), 0.0, 1.0))
            biggest = max(valid, key=lambda x: x["mh"])
            others_h = max(x["mh"] for x in valid if x is not biggest)
            if best is biggest and biggest["mh"] >= 1.5 * others_h:
                conf = max(conf, 0.82)      # the editor cut to this person: the dominant face is the speaker
                note["dominant"] = True
        if len(valid) >= 2 and conf < 0.6 and audio_db and (b - a) >= 1.0 and not note.get("dominant"):
            try:
                ref = _v4_refine_speaker(source, start, a, b, valid, audio_db, det, W, H, hop)
                good = {k_: v_ for k_, v_ in ref.items() if v_[2] >= 8}
                if len(good) >= 2:
                    def score2(tr):
                        c2, m2, _n = ref[id(tr)]
                        return 1.2 * max(0.0, c2) + 6.0 * m2 + 0.0005 * tr["mh"]
                    ranked = sorted(valid, key=score2, reverse=True)
                    best = ranked[0]
                    s1, s2 = score2(best), score2(ranked[1])
                    best["corr"] = ref[id(best)][0]
                    margin = (s1 - s2) / max(s1, 1e-6)
                    conf = float(np.clip(0.30 + 0.85 * margin + 0.35 * max(0.0, best["corr"]), 0.0, 1.0))
                    note["refined"] = True
            except Exception as exc:  # noqa: BLE001
                note["refine_error"] = str(exc)[:80]
        note.update(conf=round(conf, 2), faces=len(valid), corr=round(best["corr"], 2))
        face = {"cx": float(np.median([c for c, _, _ in best["hist"]])), "cy": float(np.median([c for _, c, _ in best["hist"]])),
                "fh": best["mh"], "n": best["n"], "faces_in_shot": len(valid), "corr": round(best["corr"], 2),
                "min_h": int(min(600, max(440, best["mh"] / 0.17))),   # a tiny face gets a tighter crop (face >= 0.14 of the crop height)
                "conf": round(conf, 2), "tile": best["tile"] if multi else None,
                "track": [(round(tt, 2), float(c)) for tt, (c, _, _) in zip(best["times"], best["hist"])],
                "others": [{"cx": float(np.median([c for c, _, _ in x["hist"]])), "cy": float(np.median([c for _, c, _ in x["hist"]])),
                            "fh": x["mh"], "n": x["n"], "smile": float(np.mean(x["smile"]))} for x in valid if x is not best]}
        # ---- split-screen: crop must stay inside one tile; a tile that is too small -> wide layout instead
        if multi:
            tile = best["tile"]
            note["tile"] = list(tile)
            if (tile[3] - tile[1]) < min_tile_h:
                framing.append(None)
                note["reason"] = f"split-screen, tile {tile[2] - tile[0]}x{tile[3] - tile[1]} too small -> wide layout"
                notes.append(note)
                continue
        # ---- unsure speaker: last confident speaker (same camera position) / group crop / wide layout
        if conf < conf_min and len(valid) > 1:
            carried = None
            if last_conf is not None:
                for tr in valid:
                    if math.hypot(np.median([c for c, _, _ in tr["hist"]]) - last_conf["cx"], np.median([c for _, c, _ in tr["hist"]]) - last_conf["cy"]) < 0.8 * max(tr["mh"], last_conf["fh"]):
                        carried = tr
                        break
            if carried is not None:
                face.update(cx=float(np.median([c for c, _, _ in carried["hist"]])), cy=float(np.median([c for _, c, _ in carried["hist"]])),
                            fh=carried["mh"], n=carried["n"], track=[(round(tt, 2), float(c)) for tt, (c, _, _) in zip(carried["times"], carried["hist"])],
                            conf=0.5, fallback="last speaker")
                face["others"] = [o for o in face["others"]]
                note["reason"] = "low confidence -> last confident speaker (same camera position)"
            else:
                xs0 = min(float(np.median([c for c, _, _ in tr["hist"]])) - 0.75 * tr["mh"] for tr in valid)
                xs1 = max(float(np.median([c for c, _, _ in tr["hist"]])) + 0.75 * tr["mh"] for tr in valid)
                gw = xs1 - xs0
                crop_h_need = gw * 1.12 * 16 / 9
                if crop_h_need <= (cmax - cmin) and crop_h_need <= 0.95 * (cmax - cmin):
                    gcx = (xs0 + xs1) / 2
                    gcy = float(np.median([c for tr in valid for _, c, _ in tr["hist"]]))
                    face = {"cx": gcx, "cy": gcy, "fh": best["mh"], "crop_h": int(max(600, crop_h_need)), "min_h": 300, "n": best["n"],
                            "faces_in_shot": len(valid), "conf": round(conf, 2), "fallback": "group", "tile": face["tile"], "others": []}
                    note["reason"] = "low confidence -> group framing"
                else:
                    framing.append(None)
                    note["reason"] = f"low confidence ({conf:.2f}) in a wide group -> wide layout"
                    notes.append(note)
                    continue
        if conf >= conf_min or face.get("fallback") == "last speaker":
            last_conf = {"cx": face["cx"], "cy": face["cy"], "fh": face["fh"]}
        # ---- a barely moving face gets a static crop (no pan jitter from detector noise)
        if options.get("static_face_override") and "track" in face and face.get("fallback") != "group":
            xr = (max(h[0] for h in best["hist"]) - min(h[0] for h in best["hist"]))
            yr = (max(h[1] for h in best["hist"]) - min(h[1] for h in best["hist"]))
            if xr <= 0.45 * best["mh"] and yr <= 0.45 * best["mh"]:
                face["static"] = True
        framing.append(face)
        notes.append(note)
    return framing, notes


def v4_pick_reaction(source: Path, start: float, t0: float, t1: float, speaker: dict, info: dict, det=None,
                     step: float = 0.12) -> dict | None:
    """A visible non-speaker in the same wide shot during [t0, t1] (clip seconds) who is laughing: widest mouth (smile) plus mouth
    motion. Returns a static face dict or None."""
    import cv2
    import numpy as np
    W, H = info["width"], info["height"]
    det = det or v4_yunet(W, H)
    if det is None:
        return None
    cap = cv2.VideoCapture(str(source))
    cands: list[dict] = []
    tile = speaker.get("tile")
    t = t0
    while t <= t1:
        cap.set(cv2.CAP_PROP_POS_MSEC, (start + t) * 1000)
        ok, frame = cap.read()
        t += step
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        for f in v4_detect_faces(det, frame):
            if math.hypot(f["cx"] - speaker["cx"], f["cy"] - speaker["cy"]) < 0.6 * max(f["fh"], speaker["fh"]):
                continue    # the speaker himself
            if tile and not (tile[0] <= f["cx"] < tile[2] and tile[1] <= f["cy"] < tile[3]):
                continue
            if f["fh"] < 0.55 * speaker["fh"]:
                continue    # a distant bystander
            tr = next((c for c in cands if math.hypot(f["cx"] - c["cx"], f["cy"] - c["cy"]) < 0.7 * c["fh"]), None)
            if tr is None:
                tr = {"cx": f["cx"], "cy": f["cy"], "fh": f["fh"], "hist": [], "mouth": None, "motion": [], "smile": []}
                cands.append(tr)
            patch = _v4_mouth_patch(gray, f)
            if patch is not None and tr["mouth"] is not None:
                tr["motion"].append(float(cv2.absdiff(patch, tr["mouth"]).mean()) / 255.0)
            tr["mouth"] = patch
            (rx, ry), (lx, ly) = f["lm"][3], f["lm"][4]
            tr["smile"].append(abs(lx - rx) / max(1.0, f["w"]))
            tr["hist"].append((f["cx"], f["cy"], f["fh"]))
            tr["cx"], tr["cy"] = f["cx"], f["cy"]
    cap.release()
    cands = [c for c in cands if len(c["hist"]) >= 2]
    if not cands:
        return None

    def laugh_score(c):
        return 2.0 * float(np.mean(c["smile"])) + 6.0 * (float(np.mean(c["motion"])) if c["motion"] else 0.0)
    c = max(cands, key=laugh_score)
    return {"cx": float(np.median([h[0] for h in c["hist"]])), "cy": float(np.median([h[1] for h in c["hist"]])),
            "fh": float(np.median([h[2] for h in c["hist"]])), "n": len(c["hist"]), "faces_in_shot": len(cands) + 1, "static": True,
            "tile": speaker.get("tile"), "reaction": round(laugh_score(c), 3)}


def v4_detect_laughs(words: list[dict], db: list[float], marks: list[float] | None, total: float, hop: float = 0.02) -> list[tuple[float, float]]:
    """Laughter spans (clip seconds): [tertawa] marks (caption tokens) and loud non-speech stretches in the dialogue stem
    (>= 0.35 s with no ASR word and level within 9 dB of the speech median). Each mark extends while the level stays up."""
    import numpy as np
    n = len(db)
    if not n:
        return []
    arr = np.asarray(db, dtype=float)
    covered = np.zeros(n, bool)
    for w in words:
        if w["text"].startswith("["):
            continue
        covered[max(0, int((w["start"] - 0.06) / hop)):min(n, int((w["end"] + 0.06) / hop) + 1)] = True
    speech_db = float(np.median(arr[covered])) if covered.any() else float(np.percentile(arr, 70))
    floor = float(np.percentile(arr, 5))
    thr = max(speech_db - 8.0, floor + 6.0)
    loud = (~covered) & (arr > thr)
    spans = []
    i = 0
    while i < n:
        if loud[i]:
            j = i
            gap = 0
            k = i
            while k < n and gap <= int(0.15 / hop):
                if loud[k]:
                    j, gap = k, 0
                else:
                    gap += 1
                k += 1
            if (j - i) * hop >= 0.40 and float(arr[i:j + 1].mean()) >= speech_db - 6.0:
                spans.append([i * hop, (j + 1) * hop])
            i = j + 1
        else:
            i += 1
    for m in marks or []:
        k = int(m / hop)
        if k >= n:
            continue
        j = k
        while j < n and arr[j] > floor + 6.0 and (j - k) * hop < 2.5:
            j += 1
        spans.append([m, max(m + 0.4, j * hop)])
    spans.sort()
    merged: list[list[float]] = []
    for s, e in spans:
        if merged and s <= merged[-1][1] + 0.3:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(round(s, 3), round(min(e, total), 3)) for s, e in merged]


LAUGH_GAP_KEEP_S = 3.3        # style card (Ebc5zN0-ZIQ): laughter / reaction gaps up to 3.26 s are left whole; only a longer gap is trimmed


def v4_trim_laugh_gaps(segments: list[tuple[int, int]], laughs: list[tuple[float, float]], words: list[dict], db: list[float],
                       fps: int, max_gap: float = LAUGH_GAP_KEEP_S, hop: float = 0.02, begin: float = 0.0) -> tuple[list[tuple[int, int]], list[dict]]:
    """Cut the dead tail out of a laughter gap that is longer than `max_gap` seconds (A/V cut on the same frame grid, segments are shared by audio and
    video).  A gap of up to 3.3 s is never touched.  Only QUIET material AFTER the detected laugh is removed: the first 0.45 s (the laugh attack),
    the audible laugh itself and the last 0.30 s before the next word are always kept, and the cut points sit on local level minima.
    (Tegas lucu hook: the old rule also removed a merely FLAT stretch, but sustained laughter is flat: 0.56 s of a 1.36 s laugh was cut out of k94dc5.)"""
    import numpy as np
    arr = np.asarray(db, dtype=float)
    spoken = sorted((w["start"], w["end"]) for w in words if not w["text"].startswith("["))
    report = []
    out = list(segments)
    for ls, le in laughs:
        prev_end = max([e for s, e in spoken if e <= ls + 0.25] or [begin])
        following = [s for s, e in spoken if s >= le - 0.25]
        if not following:
            continue          # the last laugh of the clip is handled by the end logic
        next_start = min(following)
        g0, g1 = max(prev_end, ls - 0.1), next_start
        if g1 - g0 <= max_gap + 0.35:
            continue
        r0 = ls + 0.45
        r1 = g1 - 0.30 - 0.0
        r0 = max(r0, g0 + 0.45, le)                  # never inside the audible laugh
        if r1 - r0 < 0.25:
            continue
        # shorten the removal if the gap is only slightly too long
        excess = (g1 - g0) - max_gap
        r1 = min(r1, r0 + excess)
        if r1 - r0 < 0.25:
            continue

        def snap(t, lo, hi):
            a, b = int(lo / hop), int(hi / hop)
            seg = arr[a:b + 1]
            return (a + int(seg.argmin())) * hop if len(seg) else t
        r0 = snap(r0, r0 - 0.08, r0 + 0.08)
        r1 = snap(r1, r1 - 0.08, r1 + 0.08)
        r0 = max(r0, le)                             # the snap must not pull the cut back into the laugh
        region = arr[int(r0 / hop):int(r1 / hop)]
        if len(region) < 5:
            continue
        flat = float(np.std(region)) < 4.0
        quiet = float(np.percentile(region, 75)) < float(np.percentile(arr, 25)) + 4.0
        if not quiet:                                # flat but loud = a sustained laugh / crosstalk, not dead air
            continue
        fa, fb = round(r0 * fps), round(r1 * fps)
        if fb - fa < 6:
            continue
        nxt = []
        hit = False
        for a, b in out:
            if b <= fa or a >= fb:
                nxt.append((a, b))
                continue
            hit = True
            if a < fa and fa - a >= 3:
                nxt.append((a, fa))
            if b > fb and b - fb >= 3:
                nxt.append((fb, b))
        if hit:
            out = nxt
            report.append({"laugh": [ls, le], "removed": [round(fa / fps, 2), round(fb / fps, 2)], "flat": flat, "quiet": quiet})
    return out, report


def v4_split_piece(pa: int, pb: int, word_frames: list[int], fps: int, target: float, min_part: float = 0.8) -> list[int]:
    """Frame-exact split points for one long piece: nearest phrase boundary (word start after a pause or a word start) to the
    equal division, each part >= min_part s."""
    length = (pb - pa) / fps
    n = max(2, round(length / target))
    cuts: list[int] = []
    lo_gap = round(min_part * fps)
    for j in range(1, n):
        ideal = pa + (pb - pa) * j / n
        cand = [f for f in word_frames if abs(f - ideal) <= 0.55 * fps and f - (cuts[-1] if cuts else pa) >= lo_gap and pb - f >= lo_gap]
        f = min(cand, key=lambda x: abs(x - ideal)) if cand else round(ideal)
        if f - (cuts[-1] if cuts else pa) >= lo_gap and pb - f >= lo_gap:
            cuts.append(int(f))
    return cuts


# ---------------------------------------------------------------------------
# V4 captions: size / wrap / position per card, face-overlap avoidance
# ---------------------------------------------------------------------------
def _v4_balanced_lines(shown: list[str], font) -> list[list[int]]:
    """Best 2-line split (indices) minimising the widest line; one line when there is a single word."""
    if len(shown) < 2:
        return [list(range(len(shown)))]
    best, best_w = None, 1e9
    for k in range(1, len(shown)):
        w = max(font.getlength(" ".join(shown[:k])), font.getlength(" ".join(shown[k:])))
        if w < best_w:
            best, best_w = [list(range(k)), list(range(k, len(shown)))], w
    return best


def v4_layout_cards(cards: list[dict], piece_geo: list[dict], options: dict) -> list[dict]:
    """Per card: font size (never below caption_min_size unless a single word cannot fit), 1-2 lines, and the y of its centre.
    y = caption_y (0.72), caption_y_closeup (0.74) when the face fills > 33% of the crop, pushed down (never below caption_y_max)
    until it clears the detected face box of every shot visible while the card is on screen."""
    from PIL import ImageFont
    import template_render as _TR
    font_file = str(_v2_font_path())
    _tpl = _TR.tpl_of(options)
    _face_avoid = bool(_tpl["layout"]["face_avoid"]) if _tpl else True

    def _mf(sz):
        return _TR.cap_font(options, sz, lambda s_: ImageFont.truetype(font_file, s_))
    base, mn = int(options.get("caption_size", 96)), int(options.get("caption_min_size", 80))
    width_limit = 960
    H = 1920
    bottom_lim = H * float(options.get("caption_y_max", 0.78))
    log_rows = []
    for ci, card in enumerate(cards):
        shown = [w["shown"] for w in card["words"]]
        size, lines = base, [list(range(len(shown)))]
        font = _mf(size)
        if card.get("seg") and card.get("lines") and card.get("size"):      # caption_segment already measured this card (phrase-safe line breaks): keep its size / lines, place it
            size, lines = int(card["size"]), [list(ln) for ln in card["lines"]]
        elif font.getlength(" ".join(shown)) > width_limit:
            fitted = False
            for size in range(base, 63, -4):
                font = _mf(size)
                lines = _v4_balanced_lines(shown, font)
                if max(font.getlength(" ".join(shown[i] for i in ln)) for ln in lines) <= width_limit:
                    fitted = True
                    break
                if size <= mn and len(shown) > 1 and size < mn + 1:
                    pass
            if not fitted:
                size = 64
        card["size"], card["lines"] = size, lines
        t0 = card["words"][0]["start_out"]
        t1 = card["words"][-1]["end_out"] + 0.18
        vis = [g for g in piece_geo if g["t1"] > t0 + 0.02 and g["t0"] < t1 - 0.02]
        closeup = any(g.get("closeup") for g in vis)
        base_y = H * float(options["caption_y"])
        if closeup and options.get("closeup_caption_y", True):
            base_y = max(base_y, H * float(options.get("caption_y_closeup", 0.74)))
        hc = size * 1.12 * len(lines) + 20
        boxes = [g["box"] for g in vis if g.get("box")] if _face_avoid else []
        if any(g.get("two_up") for g in vis):        # stacked two-up: the caption sits on the seam between the panels, away from both faces
            base_y = H * 0.5
            boxes += [bx for g in vis for bx in (g.get("boxes") or [])]
        boxes += [tb for g in vis for tb in (g.get("timer_y") or [])]        # the source timer stays visible: the caption steps aside (never covers it, never hides it)
        y = base_y
        max_center = bottom_lim - hc / 2
        y = min(y, max_center)
        if boxes:
            def clash(yc):
                a, b = yc - hc / 2, yc + hc / 2
                return any(a < bb and b > ba for ba, bb in boxes)
            if clash(y):
                cand = y
                while cand + 8 <= max_center and clash(cand):
                    cand += 8
                if not clash(cand):
                    y = cand
                else:
                    y = max_center     # cannot clear the chin inside the safe zone: lowest legal position
                    card["overlap"] = True
        card["y"] = int(round(y))
        log_rows.append((ci, size, len(lines), card["y"]))
    return cards


# ---------------------------------------------------------------------------
# V4 names / spelling / words
# ---------------------------------------------------------------------------
_V4_NAME_STOP = set("""the and for with this that from your video podcast episode live official full part new best top how what when why who
yang dan di ke dari ini itu untuk dengan pada oleh atau juga bisa jadi tapi karena kalau ada kita kami kalian dia mereka saya anda
youtube channel subscribe like share komentar follow instagram tiktok twitter facebook spotify website email contact bisnis business
inquiries inquiry join member membership link bio download tonton nonton episode eps ep indonesia indonesian hari tanggal menit jam""".split())


def v4_known_names(source: Path, extra: list[str] | None = None, strong_only: bool = False) -> list[str]:
    """Proper names for the caption proofreader and Whisper prompt: yt-dlp info.json (title, description head, channel, tags,
    @mentions, #hashtags) + a per-source learned list (sources/<id>/names.json). No show-specific lists live in code.
    `strong_only=True` keeps only the safe ones to force-capitalise in captions: ALL-CAPS words in the title, two or more
    consecutive Capitalised words ("Deddy Corbuzier"), @handles, learned names. Single Title-Case words stay "weak"
    (they are often ordinary words of a headline) and are only given to Whisper / the proofreader as hints."""
    src_dir = Path(source).resolve().parent
    names: dict[str, bool] = {}

    def add(n: str, strong: bool):
        n = n.strip(" ,.;:!?()[]\"'")
        if len(n) >= 3 and n.lower() not in _V4_NAME_STOP:
            key = n.lower()
            names[key] = names.get(key, False) or strong
            names.setdefault("_disp_" + key, n)  # type: ignore[arg-type]
    try:
        info = json.loads((src_dir / "source.info.json").read_text(encoding="utf-8"))
    except Exception:
        info = {}
    head = " ".join(str(info.get(k) or "") for k in ("title", "channel", "uploader", "artist", "creator"))
    desc = str(info.get("description") or "")[:1500]
    for blob, is_title in ((head, True), (desc, False)):
        for m in re.finditer(r"@([A-Za-z0-9_.]{3,})", blob):
            add(m.group(1), True)
        for m in re.finditer(r"(?<![\w#@])([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,}){0,2}|[A-Z]{3,})(?![\w])", blob):
            tok = m.group(1)
            if tok.isupper():
                if is_title:
                    add(tok.title(), True)
                continue
            parts = tok.split()
            for part in parts:
                add(part, len(parts) >= 2)
    for t in (info.get("tags") or [])[:20]:
        for part in str(t).split():
            if part[:1].isupper():
                add(part, False)
    try:
        learned = json.loads((src_dir / "names.json").read_text(encoding="utf-8"))
        for n in learned.get("names", []):
            add(str(n), True)
    except Exception:
        pass
    for n in extra or []:
        add(str(n), True)
    out = [names["_disp_" + k] for k, v in names.items() if not k.startswith("_disp_") and (v or not strong_only)]
    return out[:60]


def v4_learn_names(source: Path, changes: list[dict]) -> list[str]:
    """DISABLED (KUALITAS WP3, DESIGN F9).  It used to learn names from the capitalised words of accepted proofreader corrections, which turned sentence-initial words
    ("Kan", "Akhirnya") into 'names' in names.json.  Names now live in glossary.py (verified = the owner's title / tags / the user's corrections, everything else only
    flags a word for review).  Kept as a no-op so the callers that still invoke it keep working; names.json is never written."""
    return []


_V4_SPELL_PAIRS = [("lo", "lu"), ("gue", "gua"), ("kalo", "kalau"), ("nggak", "enggak"), ("tetep", "tetap"), ("gimana", "bagaimana")]


def v4_detect_spelling(source: Path) -> dict:
    """Spelling variants of the show (lo/lu, gue/gua ...): follow the dominant form in the show's own captions
    (transcript-segments.json). {} when the captions are too short to decide."""
    src_dir = Path(source).resolve().parent
    try:
        data = json.loads((src_dir / "transcript-segments.json").read_text(encoding="utf-8"))
        segs = data.get("segments", []) if isinstance(data, dict) else data
        text = " ".join(str(s.get("text", "")) for s in segs).lower()
    except Exception:
        return {}
    toks = re.findall(r"[a-z']+", text)
    from collections import Counter
    cnt = Counter(toks)
    out = {}
    for a, b in _V4_SPELL_PAIRS:
        ca, cb = cnt.get(a, 0), cnt.get(b, 0)
        if cb >= 5 and cb >= 2 * ca:
            out[a] = b
        elif ca >= 5 and ca >= 2 * cb:
            out[b] = a
    return out


def v4_clean_words(raw: list[dict], names: list[str] | None = None, spelling: dict | None = None,
                   fixes: dict | None = None) -> list[dict]:
    """Generic word clean-up: "-apa" continuation tokens glued to the previous word, spelling variants of the show, known names
    capitalised. Timings are untouched. (Replaces the show-specific clean_words/KNOWN_NAMES of the hand drivers.)"""
    name_map = {re.sub(r"[^\w]", "", n).lower(): n for n in (names or []) if n}
    spelling = spelling or {}
    words: list[dict] = []
    for w in raw:
        text = w["text"]
        core = re.sub(r"[^\w]", "", text).lower()
        if text.startswith("-") and words:
            words[-1]["text"] = words[-1]["text"].rstrip(".,?!") + text
            words[-1]["end"] = w["end"]
            continue
        punct = re.search(r"\W*$", text).group(0)
        if core in spelling:
            text = spelling[core] + punct
        if core in name_map:
            text = name_map[core] + punct
        words.append({"start": w["start"], "end": w["end"], "text": text})
    if fixes:
        fixed = []
        for w in words:
            key = re.sub(r"[^\w]", "", w["text"]).lower()
            if key in fixes:
                if not fixes[key]:
                    continue
                w = dict(w, text=fixes[key] + re.search(r"\W*$", w["text"]).group(0))
            fixed.append(w)
        words = fixed
    return words


# ---------------------------------------------------------------------------
# V4 caption sync (re-ASR of the OUTPUT audio) and loudness (measure -> correct)
# ---------------------------------------------------------------------------
def v4_measure_caption_sync(audio: Path, cards: list[dict], model: str = "base", log: Callable[[str], None] = print) -> dict:
    """Median/p95 of (re-ASR word onset - caption word onset) in ms on the output audio; a different (smaller) model than clip_qa's
    `small` so the QA stays an independent check. Returns {} when too few words match."""
    import difflib
    import numpy as np
    wav = Path(audio).with_suffix(".sync16k.wav")
    _run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(audio), "-vn", "-ac", "1", "-ar", "16000", str(wav)])
    from faster_whisper import WhisperModel
    # the small `base` model on the CPU (int8): a 30 s clip takes seconds and it never competes with other jobs for VRAM
    engine = WhisperModel(model, device="cpu", compute_type="int8", cpu_threads=4)
    segments, _ = engine.transcribe(str(wav), language=(None if os.environ.get("CLIPPER_LANG") == "auto" else os.environ.get("CLIPPER_LANG") or "id"), word_timestamps=True, beam_size=5, vad_filter=False,
                                    condition_on_previous_text=False)
    asr = [(re.sub(r"[^0-9a-z]", "", w.word.lower()), float(w.start)) for s in segments for w in (s.words or [])]
    asr = [(t, s) for t, s in asr if t]
    cap = [(re.sub(r"[^0-9a-z]", "", w["shown"].lower()), float(w["start_out"])) for c in cards for w in c["words"]]
    cap = [(t, s) for t, s in cap if t]
    try:
        wav.unlink()
    except OSError:
        pass
    if len(asr) < 6 or len(cap) < 6:
        return {}
    sm = difflib.SequenceMatcher(None, [t for t, _ in cap], [t for t, _ in asr], autojunk=False)
    diffs = []
    for blk in sm.get_matching_blocks():
        for k in range(blk.size):
            if len(cap[blk.a + k][0]) >= 3:
                diffs.append((asr[blk.b + k][1] - cap[blk.a + k][1]) * 1000.0)
    if len(diffs) < 6:
        return {}
    d = np.asarray(diffs)
    return {"n": len(diffs), "median_ms": float(np.median(d)), "p95_ms": float(np.percentile(np.abs(d), 95)), "model": model}


def v4_measure_loudness(media: Path, target: float, tp: float) -> dict:
    """ffmpeg loudnorm analysis pass (BS.1770 integrated LUFS, true peak, LRA, threshold, offset)."""
    p = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(media), "-vn", "-af",
                        f"loudnorm=I={target:g}:TP={tp:g}:LRA=11:print_format=json", "-f", "null", "-"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=_LOW_PRIORITY)
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", p.stderr, re.S)
    if not m:
        return {}
    try:
        return {k: float(v) for k, v in json.loads(m.group(0)).items() if k != "normalization_type"}
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# V4 entry points used by auto_clip.py
# ---------------------------------------------------------------------------
V4_AUTO_DEFAULTS = {"target_face_ratio": 0.26, "caption_y": 0.72, "end_fade_s": 0.25, "end_tail": 0.35}


def v2_auto_hints(project: dict, candidate: dict, words: list[dict], source: Path, plan: dict | None = None,
                  log: Callable[[str], None] = print) -> dict:
    """Source-level facts that need no per-clip work: burned-in strip (cached next to the source), known names, show spelling.
    Returns {"options": {...v2 options...}, "kwargs": {...}}."""
    options: dict = {}
    source = Path(source)
    try:
        if keeps_source_timer(v2_template(project, candidate)):          # podcast: the timer stays in the picture, so no burn-in crop is derived
            return {"options": options, "kwargs": {}}
        strip = v4_detect_burnin(source, source.parent / "burnin.json", log=log)
        if strip.get("crop_max_y"):
            options["crop_max_y"] = int(strip["crop_max_y"])
        if strip.get("crop_min_y"):
            options["crop_min_y"] = int(strip["crop_min_y"])
    except Exception as exc:  # noqa: BLE001
        log(f"burn-in detection failed ({type(exc).__name__}: {exc}); continuing without")
    return {"options": options, "kwargs": {}}


def render_clip_auto(project: dict, candidate: dict, words: list[dict], root: Path = ROOT, out_name: str | None = None,
                     laugh_marks: list[float] | None = None, framing_overrides: dict | None = None, edit_plan=None,
                     log: Callable[[str], None] = print, tail_checker: Callable[[str], object] | None = None, template=None) -> dict:
    """render_clip_v2 with every automatic trick switched on and no per-clip tuning. Option precedence:
    V4 auto defaults < template < source hints < candidate["v2"] / project["v2"] (auto_clip's fix loop writes there)."""
    cand = dict(candidate)
    if template is not None:
        cand["template"] = template
    tpl_ = v2_template(project, cand, log=log)
    tpl_opts: dict = {}
    if tpl_ is not None:
        import templates as _T
        cand["template"] = tpl_
        tpl_opts = {k: v for k, v in _T.to_v2_options(tpl_).items() if k in V2_DEFAULTS}
    source = (Path(root) / project["source_path"]).resolve()
    hints = v2_auto_hints(project, cand, words, source, None, log).get("options", {})
    cand["v2"] = {**V4_AUTO_ON, **V4_AUTO_DEFAULTS, **tpl_opts, **hints, **(cand.get("v2") or {})}
    opts_ = v2_options(project, cand)
    if float(opts_.get("tail_extend_s", 0) or 0) > 0:
        slug_ = out_name or ("v2-" + re.sub(r"[^a-z0-9]+", "-", cand["id"].lower()).strip("-")[:48])
        cand, words = v4_extend_range(project, cand, words, edit_plan, root, opts_, slug_, tail_checker, log)
    return render_clip_v2(project, cand, words, root, out_name=out_name, laugh_marks=laugh_marks,
                          framing_overrides=framing_overrides, edit_plan=edit_plan, log=log)


def v4_shift_cards(cards: list[dict], shift: float) -> list[dict]:
    """Copy of the cards with every word time moved by `shift` seconds (caption_shift_ms)."""
    if not shift:
        return cards
    import copy
    out = copy.deepcopy(cards)
    for c in out:
        for w in c["words"]:
            w["start_out"] += shift
            w["end_out"] += shift
    return out


# ---------------------------------------------------------------------------
# Opt-in meme laugh (user-supplied cat laugh, assets/sfx_user; NOT part of the CC0 library)
# ---------------------------------------------------------------------------
USER_SFX_DIR = Path(__file__).resolve().parent / "assets" / "sfx_user"
MEME_VARIANTS = {"short": ("cat_laugh_short.wav", 1.2), "medium": ("cat_laugh_medium.wav", 2.0), "full": ("cat_laugh_full.wav", 3.3)}


def v4_place_meme(t_out: float, variant: str, speech_out: list[tuple[float, float]], total: float) -> dict | None:
    """Where the meme laugh may play (OUTPUT seconds): never over speech. Start = the requested time (the punchline), nudged forward up
    to +0.4 s to the start with the longest speech-free run; if there is none >= 0.5 s, the first speech-free run >= 0.6 s up to +2.0 s;
    otherwise None. The sound is shortened (next variant down, then cut with a 120 ms fade) to end 50 ms before the next word."""
    variant = variant if variant in MEME_VARIANTS else "short"
    spans = sorted(speech_out)

    def free_run(t0: float) -> float:
        for a, b in spans:
            if a - 0.02 <= t0 < b + 0.02:
                return 0.0          # inside speech
        nxt = min([a for a, _ in spans if a > t0] or [total])
        return max(0.0, min(nxt - 0.05, total - 0.05) - t0)
    cand = [round(t_out + k * 0.02, 3) for k in range(0, 21)]
    best = max(cand, key=lambda t0: (min(free_run(t0), MEME_VARIANTS[variant][1]), -t0))
    if free_run(best) < 0.5:
        later = [round(t_out + 0.4 + k * 0.02, 3) for k in range(0, 81)]
        best = next((t0 for t0 in later if free_run(t0) >= 0.6), None)
        if best is None:
            return None
    avail = free_run(best)
    name = variant
    for v in ("full", "medium", "short"):          # downgrade until it fits
        if v == name or list(MEME_VARIANTS).index(v) > list(MEME_VARIANTS).index(name):
            pass
    order = ["full", "medium", "short"]
    for v in order[order.index(variant):]:
        if MEME_VARIANTS[v][1] <= avail:
            name = v
            break
    else:
        name = "short"
    length = min(MEME_VARIANTS[name][1], avail)
    return {"t": round(best, 3), "variant": name, "requested": variant, "length": round(length, 3), "sound_len": MEME_VARIANTS[name][1],
            "nudged_ms": round((best - t_out) * 1000), "speech_free_run": round(avail, 3)}


def v4_mix_meme(meme: dict, dialogue_out, total: float, sfx_path: Path | None, dest: Path, seed: int = 0) -> Path:
    """Meme wav (no pitch shift, +-1 dB humanisation, 120 ms fade-out, level = speech RMS - 10 dB, peak <= -3 dBFS) added to the SFX stem."""
    import random
    import numpy as np
    import soundfile as sf
    sr = 48000
    wav, wsr = sf.read(str(USER_SFX_DIR / MEME_VARIANTS[meme["variant"]][0]), dtype="float64", always_2d=True)
    wav = wav.mean(axis=1)
    if wsr != sr:
        raise RuntimeError(f"meme asset must be 48 kHz, got {wsr}")
    wav = wav[: int(meme["length"] * sr)].copy()
    fade = min(len(wav), int(0.12 * sr))
    wav[-fade:] *= np.linspace(1.0, 0.0, fade)
    speech_db = -20.0
    if dialogue_out is not None and len(dialogue_out) > sr:
        frames = dialogue_out[: len(dialogue_out) // 2400 * 2400].reshape(-1, 2400)
        rms = np.sqrt((frames ** 2).mean(axis=1) + 1e-12)
        active = rms[rms > 10 ** (-45 / 20)]
        if active.size:
            speech_db = 20 * math.log10(float(np.sqrt((active ** 2).mean())) + 1e-12)
    cur = 20 * math.log10(float(np.sqrt((wav ** 2).mean())) + 1e-12)
    gain_db = speech_db - 10.0 - cur + random.Random(seed).uniform(-1.0, 1.0)
    wav *= 10 ** (gain_db / 20)
    peak = float(np.abs(wav).max()) or 1.0
    if peak > 10 ** (-3 / 20):
        wav *= 10 ** (-3 / 20) / peak
    n = int(total * sr) + sr
    stem = np.zeros((n, 2))
    a = int(meme["t"] * sr)
    seg = wav[: max(0, n - a)]
    stem[a:a + len(seg), 0] = seg
    stem[a:a + len(seg), 1] = seg
    if sfx_path and Path(sfx_path).is_file():
        old, osr = sf.read(str(sfx_path), dtype="float64", always_2d=True)
        if old.shape[1] == 1:
            old = np.repeat(old, 2, axis=1)
        m = min(len(old), n)
        stem[:m] += old[:m, :2]
    meme["gain_db"] = round(gain_db, 2)
    meme["speech_rms_db"] = round(speech_db, 1)
    sf.write(str(dest), stem, sr, subtype="PCM_24")
    return dest


def v4_haar_face_boxes(video: Path, fps: float = 8.0) -> list[tuple[float, list[tuple[int, int, int, int]]]]:
    """(t, boxes in 1080x1920 px) of OpenCV Haar detections (frontal, alt2, profile + flipped profile; 540x960, min 36 px) on the
    real picture, the same family of detectors the QA uses. Includes the false positives a viewer never sees (microphones, pillows,
    blurred backdrops): that is the point, they count against the caption just the same."""
    import cv2
    import numpy as np
    base = Path(cv2.data.haarcascades)
    cascades = [cv2.CascadeClassifier(str(base / n)) for n in ("haarcascade_frontalface_default.xml", "haarcascade_frontalface_alt2.xml",
                                                              "haarcascade_profileface.xml")]
    W, H = 540, 960
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(video), "-an", "-vf", f"fps={fps:g},scale={W}:{H}:flags=area",
                             "-pix_fmt", "bgr24", "-f", "rawvideo", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=_LOW_PRIORITY, bufsize=W * H * 3 * 4)
    out = []
    k = 0
    try:
        while True:
            buf = proc.stdout.read(W * H * 3)
            if len(buf) < W * H * 3:
                break
            gray = cv2.equalizeHist(cv2.cvtColor(np.frombuffer(buf, np.uint8).reshape(H, W, 3), cv2.COLOR_BGR2GRAY))
            dets = []
            for c in cascades:
                dets += [tuple(int(v) for v in b) for b in c.detectMultiScale(gray, 1.1, 5, minSize=(36, 36))]
            for x, y, w, h in cascades[-1].detectMultiScale(cv2.flip(gray, 1), 1.1, 5, minSize=(36, 36)):
                dets.append((W - int(x) - int(w), int(y), int(w), int(h)))
            if any(max(w, h) > 0.2 * H for _x, _y, w, h in dets):
                dets += [(x * 2, y * 2, w * 2, h * 2) for x, y, w, h in
                         [tuple(int(v) for v in b) for b in cascades[0].detectMultiScale(cv2.resize(gray, (W // 2, H // 2)), 1.1, 5, minSize=(20, 20))]]
            out.append((k / fps, [(x * 2, y * 2, w * 2, h * 2) for x, y, w, h in dets]))
            k += 1
    finally:
        try:
            proc.stdout.close()
            proc.kill()
        except Exception:
            pass
    return out


def v4_refine_caption_y(master: Path, cards: list[dict], options: dict, log: Callable[[str], None] = print) -> int:
    """Second look at the caption position on the real master picture: every card whose text box would cover a detected face (true
    or the detector's false positive) moves to the nearest vertical position that does not, inside [0.58, caption_y_max] of the height.
    Returns the number of cards moved."""
    from PIL import ImageFont
    import template_render as _TR
    _tpl = _TR.tpl_of(options)
    if _tpl is not None and not _tpl["layout"]["face_avoid"]:
        return 0
    boxes = v4_haar_face_boxes(master)
    if not boxes:
        return 0
    font_file = str(_v2_font_path())
    H = 1920
    bottom_lim = H * float(options.get("caption_y_max", 0.78))
    moved = 0

    def overlap(yc, hc, wc, frames) -> float:
        a, b = yc - hc / 2, yc + hc / 2
        l, r = 540 - wc / 2, 540 + wc / 2
        score = 0.0
        for _t, fb in frames:
            for x, y, w, h in fb:
                ix = max(0.0, min(r, x + w) - max(l, x))
                iy = max(0.0, min(b, y + h) - max(a, y))
                if ix * iy > 0.10 * w * h:
                    score += 1.0
                    break
        return score
    for card in cards:
        t0 = card["words"][0]["start_out"]
        t1 = card["words"][-1]["end_out"] + 0.18
        frames = [fb for fb in boxes if t0 - 0.05 <= fb[0] <= t1]
        if not frames:
            continue
        size = int(card.get("size", options.get("caption_size", 96)))
        font = _TR.cap_font(options, size, lambda s_: ImageFont.truetype(font_file, s_))
        shown = [w["shown"] for w in card["words"]]
        lines = card.get("lines") or [list(range(len(shown)))]
        wc = max(font.getlength(" ".join(shown[i] for i in ln)) for ln in lines) + 60
        hc = size * 1.15 * (len(lines) - 1) + size * 0.80 + 70      # safety margin: the detector's boxes jitter from frame to frame
        y0 = float(card.get("y") or H * float(options["caption_y"]))
        if overlap(y0, hc, wc, frames) == 0:
            continue
        max_center = bottom_lim - hc / 2
        best, best_cost = y0, overlap(y0, hc, wc, frames) * 1000
        for k in range(-8, 13):
            yc = y0 + 16 * k
            if yc < H * 0.58 or yc > max_center:
                continue
            cost = overlap(yc, hc, wc, frames) * 1000 + abs(yc - y0)
            if cost < best_cost:
                best, best_cost = yc, cost
        if abs(best - y0) >= 8:
            card["y"] = int(round(best))
            moved += 1
    log(f"caption y refinement (Haar on the master): {moved} of {len(cards)} cards moved")
    return moved


def v4_schedule_scales(pieces: list, pf: list, react: list, word_frames: list[int], fps: int, min_piece: float = 2.2,
                       spacing: float = 4.0) -> tuple[list, list, list, list]:
    """Calm rhythm for the SAME person: per camera shot at most ONE scale change (loose -> tight, a one-way push-in), never back to the
    old scale, at least `min_piece` s on both sides, preferably hidden in an existing jump cut, otherwise on the first phrase boundary
    that leaves >= min_piece on both sides. Reaction pieces (a different person) do not touch the state of the speaker's shot.
    Returns (pieces, pf, react, log lines)."""
    out_p, out_f, out_r, notes = [], [], [], []
    state: dict[int, dict] = {}
    t = 0.0
    mp = round(min_piece * fps)
    for (pa, pb, shot, _tg), face, rc in zip(pieces, pf, react):
        L = (pb - pa) / fps
        if face is None or rc:
            out_p.append((pa, pb, shot, False))
            out_f.append(face)
            out_r.append(rc)
            t += L
            continue
        st = state.setdefault(shot, {"tight": False, "changed": False, "start": t, "last": None})
        first_of_shot = t == st["start"]
        if not first_of_shot and not st["changed"] and (t - st["start"]) >= min_piece and L >= min_piece:
            st["tight"], st["changed"], st["last"] = True, True, t     # push-in hidden in the jump cut that is already here
            notes.append(f"shot {shot}: push-in at the existing cut t={t:.2f}s")
        cur = pa
        cur_t = t
        if not st["changed"] and (pb - pa) >= 2 * mp:
            lo = pa + max(mp, round((st["start"] + min_piece - t) * fps))
            cands = [f for f in word_frames if lo <= f <= pb - mp]
            if cands:
                f = cands[0]
                out_p.append((pa, f, shot, st["tight"]))
                out_f.append(face)
                out_r.append(False)
                cur = f
                cur_t = t + (f - pa) / fps
                st["tight"], st["changed"], st["last"] = True, True, cur_t
                notes.append(f"shot {shot}: push-in cut at frame {f} (t={cur_t:.2f}s) inside a {L:.1f}s piece")
        out_p.append((cur, pb, shot, st["tight"]))
        out_f.append(face)
        out_r.append(False)
        t += L
    return out_p, out_f, out_r, notes


def v4_calm_zooms(zooms: list[dict], pieces: list, react: list, out_starts: list[float], total: float, options: dict, fps: int) -> list[dict]:
    """Calm punch-ins: <= zoom_max per clip, >= zoom_spacing_auto s apart, strength <= zoom_cap, never starting within zoom_cut_guard s of a
    sub-shot / jump cut of the same person, eased in then HELD until the next real cut (camera cut or reaction cut)."""
    guard = float(options.get("zoom_cut_guard", 0.6))
    same_cuts, real_cuts = [], []
    for i in range(1, len(pieces)):
        b = out_starts[i]
        if pieces[i][2] != pieces[i - 1][2] or react[i] != react[i - 1]:
            real_cuts.append(b)
        else:
            same_cuts.append(b)
    ranked = sorted(zooms, key=lambda z: (0 if str(z.get("why", "")).startswith("punch") else 1, -float(z.get("amount", options["zoom_amount"])), z["t"]))
    kept: list[dict] = []
    for z in ranked:
        t = float(z["t"])
        for b in sorted(same_cuts):
            if b - guard < t < b + guard:
                t = b + guard
        if t > total - 0.9:
            continue
        if any(abs(t - k["t"]) < float(options.get("zoom_spacing_auto", 4.0)) for k in kept):
            continue
        end = min([c for c in real_cuts if c > t + 0.3] + [total])
        if end - t < 0.5:
            continue
        kept.append({**z, "t": t, "end": end, "amount": min(float(z.get("amount", options["zoom_amount"])), float(options.get("zoom_cap", 0.10))), "hold": True})
        if len(kept) >= int(options.get("zoom_max", 3)):
            break
    return sorted(kept, key=lambda z: z["t"])


_V5_UNIT_WORDS = {"persen", "percent", "juta", "ribu", "miliar", "milyar", "triliun", "rupiah", "rb", "jt", "kali", "tahun", "bulan", "hari", "dolar", "dollar"}


def _v5_end_ok(sp: list[dict], i: int) -> bool:
    """Word i of the speech list is a place where a clip may stop: sentence punctuation or a pause >= 0.25 s after it; never between a number
    and its unit (finance: '48' | 'persen')."""
    w = sp[i]
    nxt = sp[i + 1] if i + 1 < len(sp) else None
    raw = str(w["text"]).strip()
    gap = (nxt["start"] - w["end"]) if nxt else 9.0
    if nxt is not None and re.search(r"\d", raw) and re.sub(r"[^\w]", "", str(nxt["text"]).lower()) in _V5_UNIT_WORDS and gap < 0.6:
        return False
    return bool(re.search(r"[.?!\u2026]$", raw)) or gap >= 0.25


def v5_semantic_end(words: list[dict], base: float, options: dict, full: float, begin: float, ending_hint: dict | None,
                    laugh_spans: list[tuple[float, float]], log: Callable[[str], None] = print) -> tuple[float | None, dict]:
    """Semantic ending: where does the story FINISH after the planned punchline `base` (clip seconds)?
    1. the director's decision (plan["ending"], validated: the word exists, ends within the cap and lands on a sentence/phrase end),
    2. the audio pause heuristic (first pause >= 0.7 s after >= 3 s of continuous speech counted from the punchline, within the cap),
    3. None -> the caller falls back to the fixed tail (tail_extend_s).
    The end is that word's end + a 0.4-0.6 s tail (extended to a laugh that starts right after it, <= 1.5 s), never into the next word.
    Returns (end_clip_s | None, info)."""
    sp = sorted((w for w in words if not str(w["text"]).startswith("[")), key=lambda w: w["start"])
    cap_end = min(base + float(options.get("max_tail_extend_s", 10.0)), full - 0.05, begin + float(options.get("ending_max_clip_s", 55.0)) - 0.6)
    info: dict = {"method": None, "complete": None, "why": "", "cap_clip_s": round(cap_end, 2)}
    chosen = None
    if isinstance(ending_hint, dict) and ending_hint.get("end_rel") is not None:
        t = float(ending_hint["end_rel"])
        near = [i for i, w in enumerate(sp) if abs(w["end"] - t) <= 0.4 and w["end"] <= cap_end + 0.05 and w["start"] >= base - 1.0]
        if near:
            i0 = min(near, key=lambda i: abs(sp[i]["end"] - t))
            for i in range(i0, min(len(sp), i0 + 4)):          # the model may point one word early: walk to the next legal stop
                if sp[i]["end"] <= cap_end + 0.05 and _v5_end_ok(sp, i):
                    chosen = sp[i]
                    info.update(method="director", complete=ending_hint.get("complete"), why=str(ending_hint.get("why", "")))
                    break
        if chosen is None:
            info["why"] = "director ending invalid (word not found / not a phrase end / beyond the cap)"
    if chosen is None:
        run_t0 = None
        prev = None
        for i, w in enumerate(sp):
            if w["end"] < base - 0.05:
                continue
            if w["start"] > cap_end:
                break
            if run_t0 is None:
                run_t0 = max(base, w["start"]) if prev is None else w["start"]
            gap = (sp[i + 1]["start"] - w["end"]) if i + 1 < len(sp) else 9.0
            if gap >= 0.7:
                if w["end"] - run_t0 >= 3.0 and w["end"] <= cap_end + 0.05 and _v5_end_ok(sp, i):
                    chosen = w
                    info.update(method="pause heuristic", complete=None, why=(info["why"] + " pause >= 0.7 s after >= 3 s of speech").strip())
                    break
                run_t0 = None
            prev = w
    if chosen is None:
        return None, info
    wend = float(chosen["end"])
    nxt = next((w["start"] for w in sp if w["start"] > wend + 0.01), None)
    end = wend + 0.5
    for a, b in laugh_spans or []:
        if wend - 0.1 <= a <= wend + 0.6:
            end = max(end, min(b, wend + 1.5) + 0.1)
    if isinstance(ending_hint, dict) and ending_hint.get("laugh_end_rel") is not None and abs(float(ending_hint.get("end_rel", wend)) - wend) < 0.6:
        le_ = float(ending_hint["laugh_end_rel"])
        if wend - 0.1 <= le_ <= wend + 3.0:        # the Director's laugh detector: cut after the laugh has fallen off (end_laugh_fall_db), not in the middle of it
            end = max(end, min(le_, wend + 2.5) + 0.1)
    end = max(wend + max(0.4, float(options.get("end_min_after_word_s", 0.25))), end)
    if nxt is not None:
        end = min(end, nxt - 0.05) if nxt - wend > 0.45 else wend + 0.3
    end = min(end, full, cap_end + 0.6)
    info["end_word"] = str(chosen["text"]).strip()
    return end, info


def v4_drop_hallucinated_tail(words: list[dict], isolated: bool = True) -> list[dict]:
    """Compat wrapper: Whisper invents stock outros ('sampai jumpa di video selanjutnya') on laughter or silence.  The rules and the phrase list live
    in whisper_guard.py + data/whisper_hallucinations.json (stock phrases, letters+digits, low no_speech_prob, one short isolated word in the tail)."""
    try:
        import whisper_guard
        kept, _dropped = whisper_guard.filter_words(list(words or []), spans=None)
        return kept
    except Exception:  # noqa: BLE001
        return list(words or [])


def v6_filter_hallucinations(project: dict, candidate: dict, words: list[dict], root: Path, log: Callable[[str], None] = print) -> tuple[list[dict], dict]:
    """The Whisper hallucination filter for the whole clip, in every render path.  Adds the VAD rule (word centre outside the Silero speech spans
    +- pad) when the source audio can be read.  Returns (kept words, {dropped: [...], n_in, n_kept, vad})."""
    try:
        import whisper_guard
    except Exception as exc:  # noqa: BLE001
        log(f"whisper_guard unavailable ({type(exc).__name__}); old fallback filter")
        return list(words), {"dropped": [], "n_in": len(words), "n_kept": len(words), "vad": False, "error": str(exc)[:100]}
    rules = whisper_guard.load_rules()
    spans = None
    dur = float(candidate["source_end"]) - float(candidate["source_start"])
    if words and rules.get("vad", {}).get("enabled", True):
        try:
            spans = whisper_guard.vad_spans((Path(root) / project["source_path"]).resolve(), float(candidate["source_start"]), dur)
        except Exception:  # noqa: BLE001
            spans = None
    kept, dropped = whisper_guard.filter_words(list(words), spans=spans, rules=rules, clip_len=dur)
    for d in dropped:
        log(f"whisper filter dropped {d['text']!r} at {d['start']}-{d['end']} s ({d['rule']}: {d['why']})")
    return kept, {"dropped": dropped, "n_in": len(words), "n_kept": len(kept), "vad": spans is not None}


def v4_tail_end(words: list[dict], base: float, options: dict, full: float) -> float | None:
    """End (clip seconds) of the last spoken phrase of the tail that continues after the punchline (`base`): a word end 4-6 s after it
    (tail_min / tail_max around tail_extend_s) that closes a sentence (.?!) or is followed by a pause >= 0.45 s, never mid-word.
    A long pause (>= 1.2 s, i.e. the talk moves on) after base + 1.5 s ends the clip earlier, at that pause. None = no usable
    words (the old 'end right after the punchline' rule stays)."""
    tmin, tmax, target = float(options.get("tail_min", 4.0)), float(options.get("tail_max", 6.0)), float(options.get("tail_extend_s", 5.0))
    spoken = [w for w in words if not w["text"].startswith("[") and w["end"] > base - 0.01 and w["end"] <= full + 0.01]
    if len(spoken) < 2:
        return None
    for a, b in zip(spoken, spoken[1:]):
        if a["end"] >= base + 1.5 and b["start"] - a["end"] >= 1.2 and a["end"] < base + tmin:
            return a["end"]                   # new topic / long silence before the window: stop here
    cands = []
    for i, w in enumerate(spoken):
        e = w["end"]
        if not (base + tmin <= e <= base + tmax):
            continue
        gap = (spoken[i + 1]["start"] - e) if i + 1 < len(spoken) else 9.0
        sent = bool(re.search(r"[.?!]$", w["text"]))
        if sent or gap >= 0.45:
            cands.append((0 if sent else 1, abs(e - (base + target)), e))
    if cands:
        return min(cands)[2]
    loose = [(abs(w["end"] - (base + target)), w["end"]) for i, w in enumerate(spoken)
             if base + 2.0 <= w["end"] <= base + tmax and (i + 1 >= len(spoken) or spoken[i + 1]["start"] - w["end"] >= 0.3)]
    return min(loose)[1] if loose else None


def v4_extend_range(project: dict, candidate: dict, words: list[dict], plan: dict | None, root: Path, options: dict, slug: str,
                    tail_checker: Callable[[str], object] | None, log: Callable[[str], None] = print) -> tuple[dict, list[dict]]:
    """tail_extend needs words (and picture) after the candidate range: extend source_end to plan end_s + tail_max + 1 s and transcribe
    that extra window (faster-whisper medium, cached in the render's work dir). `tail_checker(text) -> bool|dict` is the SFW check of the
    added text (auto_clip passes the AI judge); unsafe -> no tail. Returns (candidate, words)."""
    plan = v2_load_plan(plan) if plan is not None else v2_load_plan(candidate.get("edit_plan"))
    end_s = plan.get("end_s")
    tail = float(options.get("tail_extend_s", 0) or 0)
    if str(options.get("ending_mode", "semantic")) == "punchline" or not tail or end_s is None:
        return candidate, words
    source = (Path(root) / project["source_path"]).resolve()
    start = float(candidate["source_start"])
    start = math.ceil(start * 25 - 1e-6) / 25 if False else start
    old_end = float(candidate["source_end"])
    need = float(end_s) + float(options.get("tail_max", 6.0)) + 1.0
    if str(options.get("ending_mode", "semantic")) == "semantic":
        need = max(need, float(end_s) + float(options.get("max_tail_extend_s", 10.0)) + 1.0)
    dur = _source_info(source)["duration"]
    need = min(need, dur - 0.3)
    if need <= old_end + 0.05:
        return candidate, words
    work = Path(root).resolve() / "clipper" / "renders" / slug / "work"
    work.mkdir(parents=True, exist_ok=True)
    w0 = max(start, old_end - 1.0)
    try:
        raw = v2_transcribe_words(source, w0, need - w0, work / "tailwords.json", prompt=str(project.get("title", ""))[:120], device="cpu")
    except Exception as exc:  # noqa: BLE001
        log(f"tail_extend: tail transcription failed ({type(exc).__name__}); no tail")
        return candidate, words
    names = v4_known_names(source, strong_only=True)
    raw = v4_clean_words(raw, names, v4_detect_spelling(source))
    raw = v4_drop_hallucinated_tail(raw)
    off = w0 - start
    last_old = max([w["end"] for w in words] or [0.0])
    extra = [dict(w, start=round(w["start"] + off, 3), end=round(w["end"] + off, 3)) for w in raw if w["start"] + off >= last_old - 0.05]
    text = " ".join(w["text"] for w in extra if w["start"] >= float(end_s) - start - 0.1)
    if tail_checker is not None and text.strip():
        try:
            verdict = tail_checker(text)
            ok = bool(verdict.get("safe", True)) if isinstance(verdict, dict) else bool(verdict)
        except Exception as exc:  # noqa: BLE001
            log(f"tail_extend: SFW check failed ({type(exc).__name__}); no tail (not verified)")
            ok = False
        if not ok:
            log(f"tail_extend: the added text did not pass the SFW check ({text[:80]!r}); no tail")
            return candidate, words
    log(f"tail_extend: range {old_end:.1f} -> {need:.1f} s, {len(extra)} extra words")
    cand = dict(candidate, source_end=need)
    return cand, list(words) + extra


# ---------------------------------------------------------------------------
# Machine politeness: BELOW_NORMAL priority, <= CLIPLAB_MAX_RENDERS (default 2) renders at once (file slots shared by all processes), NVENC check
# ---------------------------------------------------------------------------
_NVENC_STATE: dict = {}


def v4_nvenc_wanted(options: dict) -> bool:
    mode = options.get("gpu_encode", "auto")
    if mode in (False, "off", "false", "0", 0):
        return False
    if "ok" not in _NVENC_STATE:
        try:
            r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=black:s=640x360:d=0.2:r=25",
                                "-c:v", "h264_nvenc", "-preset", "p7", "-tune", "hq", "-f", "null", "-"], capture_output=True, text=True,
                               creationflags=_LOW_PRIORITY, timeout=60)
            _NVENC_STATE["ok"] = (r.returncode == 0)
        except Exception:
            _NVENC_STATE["ok"] = False
    return bool(_NVENC_STATE["ok"])


def _pid_alive(pid: int) -> bool:
    if _os.name == "nt":
        import ctypes
        h = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))   # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(h)
        return bool(ok) and code.value == 259    # STILL_ACTIVE
    try:
        _os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def _acquire_render_slot(maxn: int, log: Callable[[str], None], timeout: float = 3600.0):
    import tempfile
    import time
    d = Path(tempfile.gettempdir()) / "cliplab_render_slots"
    d.mkdir(parents=True, exist_ok=True)
    t0, announced = time.time(), False
    while True:
        for i in range(maxn):
            f = d / f"slot{i}.lock"
            try:
                fd = _os.open(str(f), _os.O_CREAT | _os.O_EXCL | _os.O_WRONLY)
                _os.write(fd, str(_os.getpid()).encode())
                _os.close(fd)
                return f
            except FileExistsError:
                try:
                    if not _pid_alive(int(f.read_text() or 0)):
                        f.unlink()           # stale slot of a dead render
                except Exception:
                    pass
        if not announced:
            log(f"waiting for a render slot (max {maxn} parallel renders)")
            announced = True
        if time.time() - t0 > timeout:
            return None
        time.sleep(1.0)


def render_clip_v2(project: dict, candidate: dict, words: list[dict], root: Path = ROOT,
                   out_name: str | None = None, laugh_marks: list[float] | None = None,
                   framing_overrides: dict | None = None, edit_plan=None,
                   log: Callable[[str], None] = print, template=None) -> dict:
    """Render the vertical clip (see _render_clip_v2_impl). `template`: id / dict of templates.py (None = engine defaults = podcast look;
    candidate["template"] / project["template"] also work). At most CLIPLAB_MAX_RENDERS (default 2) renders run at once across all
    processes; the calling thread runs at BELOW_NORMAL priority and so do the ffmpeg children."""
    if template is not None:
        candidate = dict(candidate, template=template)
    # KUALITAS WP3: the production entry renders in the quality mode (re-ASR captions, cut guard, justified SFX + judge, optional VFX judge, overlay cover, review sheet) unless the
    # caller (project["v2"] / candidate["v2"]) says otherwise.  A direct _render_clip_v2_impl call keeps the legacy behaviour.
    explicit_ = {**(project.get("v2") or {}), **(candidate.get("v2") or {})}
    v2_ = dict(candidate.get("v2") or {})
    for k_, v_ in QUALITY_ON.items():
        if k_ not in explicit_:
            v2_[k_] = v_
    candidate = dict(candidate, v2=v2_)
    opts_ = v2_options(project, candidate)
    q_in: dict = {}
    if opts_.get("caption_asr"):
        # the caption words come from a re-ASR of THIS range (caption_asr: two large-v3 passes + forced alignment, proofread_guard for spelling only), never from the full
        # transcript and never gap-filled (v4_fill_asr_gaps is gone: filled words had a timing nobody measured)
        q_in = v8_caption_prepare(project, candidate, root, list(words or []), opts_, log)
        words = q_in["words"]
        asr_ = q_in.get("asr") or {}
        if q_in["status"] == "legacy":          # the ASR could not run: the old words go through the old hallucination filter, and the verdict says NEEDS_REVIEW
            words, wf_ = v6_filter_hallucinations(project, candidate, list(words or []), root, log)
        else:
            wf_ = {"dropped": [{"text": d_.get("t"), "start": d_.get("s"), "end": d_.get("e"), "rule": d_.get("reason"), "why": "caption_asr"} for d_ in (asr_.get("dropped") or [])],
                   "n_in": len(asr_.get("words") or []), "n_kept": len(words), "vad": False, "source": "caption_asr"}
    else:
        words, wf_ = v6_filter_hallucinations(project, candidate, list(words or []), root, log)   # Whisper stock outros / letter+digit blips / low-confidence words, in EVERY path
    candidate = dict(candidate, _whisper_filter=wf_, _q=q_in)
    slot = _acquire_render_slot(int(_os.environ.get("CLIPLAB_MAX_RENDERS", "2") or 2), log)
    old_prio = None
    try:
        if _os.name == "nt":
            import ctypes
            k = ctypes.windll.kernel32
            th = k.GetCurrentThread()
            old_prio = k.GetThreadPriority(th)
            k.SetThreadPriority(th, -1)       # THREAD_PRIORITY_BELOW_NORMAL
        return _render_clip_v2_impl(project, candidate, words, root, out_name=out_name, laugh_marks=laugh_marks,
                                    framing_overrides=framing_overrides, edit_plan=edit_plan, log=log)
    finally:
        if old_prio is not None:
            import ctypes
            ctypes.windll.kernel32.SetThreadPriority(ctypes.windll.kernel32.GetCurrentThread(), old_prio)
        if slot is not None:
            try:
                slot.unlink()
            except OSError:
                pass


_LOW_PRIORITY = 0x00004000 if _os.name == "nt" else 0     # BELOW_NORMAL_PRIORITY_CLASS for subprocesses
