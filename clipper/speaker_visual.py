"""speaker_visual: which on-screen face / avatar / tile is the person behind a voice (FASE 1.3-1.4).

This is a LIP-MOTION CORRELATION HEURISTIC, not TalkNet / LoCoNet (no ASD weights are available offline):
  * real faces : (P1, default) track_detect.py: per-shot InsightFace SCRFD + ArcFace, tracklets merged across shots by face re-ID, then the same mouth-patch / camera-cue correlation below;
                 (legacy, env CLIPPER_TRACKER=legacy or no model files) OpenCV YuNet boxes + 5 landmarks, mouth patch (from the landmarks, so head motion mostly cancels)
                 frame-difference, SFace embeddings to give the same person one track id across camera cuts;
  * avatars    : vtuber_layout.detect_avatars boxes; the avatars of a collab stand in STATIC places, so detections are clustered by
                 position into fixed "cameras" (tile boxes) and the motion of the lower face region (minus the upper-face motion
                 = idle bobbing / blinking) is measured on those fixed boxes;
  * tiles      : straight seams (split-screen) give fixed tile rectangles; each tile is one "camera" with a fixed track id.
Association = Pearson correlation of every track's mouth-motion series with every voice's energy envelope (voice active x RMS) on the frames
where the track is visible, then Hungarian assignment (scipy).  A voice without a convincing track gets visual = None (off-screen / Discord).

    analyze_clip_visual(source, pieces, start, turns_clip, wav_by_piece_fn, kind, ...) -> {"tracks", "kind", "assignment", "matrix"}
Pure helpers (unit tested): motion_series, voice_envelope, correlation_matrix, assign_tracks, cluster_static_boxes, detect_grid_tiles.
"""
from __future__ import annotations

import math
import subprocess
from bisect import bisect_right
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODELS = HERE / "assets" / "models"
YUNET = MODELS / "yunet.onnx"
SFACE = MODELS / "sface.onnx"
FPS_A = 12.5                       # analysis fps (every 2nd source frame of a 25 fps source)
WORK_W, WORK_H = 960, 540


# ------------------------------------------------------------------ pure helpers
def voice_envelope(wav: np.ndarray, sr: int, n_frames: int, fps: float = FPS_A) -> np.ndarray:
    """RMS of the audio around every analysis frame (window = 1 frame interval), normalised by its 95th percentile."""
    hop = sr / fps
    out = np.zeros(n_frames, np.float32)
    for i in range(n_frames):
        a, b = int(i * hop), int((i + 1) * hop)
        seg = wav[a:b]
        out[i] = float(np.sqrt(np.mean(seg * seg))) if len(seg) else 0.0
    p = float(np.percentile(out, 95)) if n_frames else 0.0
    return out / p if p > 1e-9 else out


def activity_series(turns: list[dict], pid: str, times: np.ndarray) -> np.ndarray:
    """1.0 where `pid` has a (non-overlap-excluded) turn at the given times (clip seconds)."""
    act = np.zeros(len(times), np.float32)
    for t in turns:
        if t["pid"] != pid:
            continue
        act[(times >= t["s"]) & (times < t["e"])] = 1.0
    return act


def motion_series(patches: list, valid: list[bool] | None = None) -> np.ndarray:
    """Mean abs frame difference of consecutive equal-size gray patches; NaN where a patch is missing (track not visible)."""
    n = len(patches)
    m = np.full(n, np.nan, np.float32)
    for i in range(1, n):
        a, b = patches[i - 1], patches[i]
        if a is not None and b is not None and a.shape == b.shape:
            m[i] = float(np.mean(np.abs(a.astype(np.int16) - b.astype(np.int16)))) / 255.0
    return m


def _smooth(x: np.ndarray, k: int = 3) -> np.ndarray:
    y = x.copy()
    for i in range(len(x)):
        w = x[max(0, i - k // 2): i + k // 2 + 1]
        w = w[~np.isnan(w)]
        y[i] = np.median(w) if len(w) and not np.isnan(x[i]) else np.nan
    return y


def correlation_matrix(voice_env: dict[str, np.ndarray], voice_act: dict[str, np.ndarray], motions: dict[int, np.ndarray],
                       min_samples: int = 20) -> tuple[list[str], list[int], np.ndarray, np.ndarray]:
    """Rows = voices (pid), cols = tracks. Entry = Pearson r between the voice's envelope (active x RMS) and the track's mouth motion on the
    frames where the track is visible. Also returns the sample counts. NaN-safe: too few samples / flat series -> 0."""
    pids = sorted(voice_env)
    tids = sorted(motions)
    R = np.zeros((len(pids), len(tids)), np.float32)
    N = np.zeros_like(R)
    for j, tid in enumerate(tids):
        m = _smooth(motions[tid])
        for i, pid in enumerate(pids):
            env = voice_env[pid] * (0.5 + 0.5 * voice_act[pid])
            env = env * voice_act[pid]
            n = min(len(env), len(m))
            ok = np.isfinite(m[:n]) & np.isfinite(env[:n])
            x, y = env[:n][ok], m[:n][ok]
            N[i, j] = ok.sum()
            if ok.sum() >= min_samples and np.std(x) > 1e-6 and np.std(y) > 1e-9:
                r = float(np.corrcoef(x, y)[0, 1])
                R[i, j] = r if math.isfinite(r) else 0.0
    return pids, tids, R, N


def assign_tracks(pids: list[str], tids: list[int], R: np.ndarray, min_r: float = 0.10) -> dict[str, int | None]:
    """Hungarian assignment voice -> track maximising total correlation; a pair below min_r is rejected (voice stays off-screen)."""
    out: dict[str, int | None] = {p: None for p in pids}
    if not pids or not tids:
        return out
    from scipy.optimize import linear_sum_assignment
    ri, ci = linear_sum_assignment(-np.nan_to_num(R))
    for i, j in zip(ri, ci):
        if R[i, j] >= min_r:
            out[pids[i]] = tids[j]
    return out


def camera_matrix(voice_act: dict[str, np.ndarray], prom: dict[int, np.ndarray], min_samples: int = 40) -> tuple[list[str], list[int], np.ndarray]:
    """Camera cue (multi-camera edits cut to whoever talks): Pearson r between "voice is active" and "this face is the biggest one on screen"
    (prominence; 0 when the face is not in the shot) over ALL frames. On the measured podcasts this is far more discriminative than lip motion."""
    pids = sorted(voice_act)
    tids = sorted(prom)
    R = np.zeros((len(pids), len(tids)), np.float32)
    for j, t in enumerate(tids):
        y = np.nan_to_num(prom[t], nan=0.0)
        for i, p in enumerate(pids):
            x = voice_act[p][:len(y)]
            yy = y[:len(x)]
            if len(x) >= min_samples and np.std(x) > 1e-6 and np.std(yy) > 1e-9:
                r = float(np.corrcoef(x, yy)[0, 1])
                R[i, j] = r if math.isfinite(r) else 0.0
    return pids, tids, R


def combine_scores(R_lip: np.ndarray, R_cam: np.ndarray | None, lip_weight: float = 0.5) -> np.ndarray:
    """Association score = camera cue + lip_weight x lip-motion correlation (the lip term can only help when positive)."""
    if R_cam is None:
        return R_lip
    return R_cam + lip_weight * np.maximum(R_lip, 0.0)


def cluster_static_boxes(boxes: list[tuple[float, float, float, float]], tol: float = 0.5) -> list[dict]:
    """Greedy position clustering of detections (x,y,w,h): avatars of a collab stand in fixed places. Returns
    [{"box": median box, "n": count}] sorted by x. tol = centre distance as a fraction of the mean width."""
    cl: list[dict] = []
    for b in boxes:
        cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
        best, bd = None, 1e18
        for c in cl:
            ccx, ccy = c["cx"], c["cy"]
            d = math.hypot(cx - ccx, cy - ccy)
            if d < tol * (b[2] + c["w"]) / 2 and d < bd:
                best, bd = c, d
        if best is None:
            cl.append({"cx": cx, "cy": cy, "w": b[2], "members": [b]})
        else:
            best["members"].append(b)
            best["cx"] = float(np.median([m[0] + m[2] / 2 for m in best["members"]]))
            best["cy"] = float(np.median([m[1] + m[3] / 2 for m in best["members"]]))
            best["w"] = float(np.median([m[2] for m in best["members"]]))
    out = []
    for c in cl:
        med = [float(np.median([m[k] for m in c["members"]])) for k in range(4)]
        out.append({"box": med, "n": len(c["members"])})
    out.sort(key=lambda c: c["box"][0])
    return out


def merge_overlapping_clusters(cl: list[dict], iou_thr: float = 0.25) -> list[dict]:
    """Static-tile clusters ({"box","n"}) that are the same avatar: boxes overlap (IoU >= iou_thr), or one centre sits inside the other box and the heights are comparable.
    Every box the cluster was made of is remembered (`parts`), so a chain A~B~C of jittering head boxes becomes ONE tile even when A and C do not touch.
    The merged tile keeps the box of the heaviest part, n adds up. Sorted left to right."""
    def same_box(a, b) -> bool:
        ax, ay, aw, ah = a
        bx, by, bw, bh = b
        ix, iy = max(0.0, min(ax + aw, bx + bw) - max(ax, bx)), max(0.0, min(ay + ah, by + bh) - max(ay, by))
        inter = ix * iy
        den = aw * ah + bw * bh - inter
        if (inter / den if den > 0 else 0.0) >= iou_thr:
            return True
        acx, acy, bcx, bcy = ax + aw / 2, ay + ah / 2, bx + bw / 2, by + bh / 2
        inside = (bx <= acx <= bx + bw and by <= acy <= by + bh) or (ax <= bcx <= ax + aw and ay <= bcy <= ay + ah)
        return inside and min(ah, bh) / max(ah, bh, 1e-6) > 0.45
    cl = [{"box": list(c["box"]), "n": c["n"], "parts": [(list(c["box"]), c["n"])]} for c in cl]
    changed = True
    while changed:
        changed = False
        for i in range(len(cl)):
            for j in range(i + 1, len(cl)):
                if any(same_box(pa, pb) for pa, _ in cl[i]["parts"] for pb, _ in cl[j]["parts"]):
                    parts = cl[i]["parts"] + cl[j]["parts"]
                    heavy = max(parts, key=lambda p: p[1])
                    cl[i] = {"box": list(heavy[0]), "n": cl[i]["n"] + cl[j]["n"], "parts": parts}
                    del cl[j]
                    changed = True
                    break
            if changed:
                break
    out = [{"box": c["box"], "n": c["n"]} for c in cl]
    out.sort(key=lambda c: c["box"][0])
    return out


def detect_grid_tiles(gray: np.ndarray, min_frac: float = 0.15) -> list[tuple[int, int, int, int]]:
    """Split-screen seams on one gray frame: a straight vertical/horizontal line across (almost) the whole frame where the luminance
    steps or a thin dark band sits. One level (2x1, 1x2, 2x2). Returns tile rects (x0,y0,x1,y1) or [] when the frame is not split."""
    g = gray.astype(np.float32)
    H, W = g.shape

    def seams(axis: int) -> list[int]:
        prof = np.abs(np.diff(g, axis=axis))                 # step across the seam
        line = prof.mean(axis=1 - axis)                       # per column (axis=1) / per row
        other = np.abs(np.diff(g, axis=1 - axis))
        straight = (prof > 28).mean(axis=1 - axis)            # fraction of the seam length with a strong step
        n = line.shape[0]
        cand = [i for i in range(int(n * min_frac), int(n * (1 - min_frac))) if straight[i] > 0.85]
        out: list[int] = []
        for i in cand:
            if not out or i - out[-1] > 3:
                out.append(i)
        return out[:1]                                         # one seam per axis keeps it robust

    vx, hy = seams(1), seams(0)
    xs = [0] + [x + 1 for x in vx] + [W]
    ys = [0] + [y + 1 for y in hy] + [H]
    tiles = [(xs[i], ys[j], xs[i + 1], ys[j + 1]) for j in range(len(ys) - 1) for i in range(len(xs) - 1)]
    return tiles if len(tiles) >= 2 else []


# ------------------------------------------------------------------ video
def _frames(src: Path, t0: float, dur: float, fps: float = FPS_A):
    """Yield (k, bgr frame 960x540) decoded with ffmpeg (AV1 safe, no cv2 decoder needed)."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-ss", f"{t0:.3f}", "-t", f"{dur:.3f}", "-i", str(src), "-an",
           "-vf", f"fps={fps:g},scale={WORK_W}:{WORK_H}:flags=area", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=WORK_W * WORK_H * 3 * 4)
    size = WORK_W * WORK_H * 3
    k = 0
    try:
        while True:
            raw = p.stdout.read(size)
            if len(raw) < size:
                break
            yield k, np.frombuffer(raw, np.uint8).reshape(WORK_H, WORK_W, 3).copy()
            k += 1
    finally:
        try:
            p.stdout.close()
            p.kill()
        except Exception:  # noqa: BLE001
            pass


def _yunet(score: float = 0.7):
    import cv2
    if not YUNET.is_file() or not hasattr(cv2, "FaceDetectorYN"):
        return None
    return cv2.FaceDetectorYN.create(str(YUNET), "", (WORK_W, WORK_H), score, 0.3, 500)


def _sface():
    import cv2
    if not SFACE.is_file() or not hasattr(cv2, "FaceRecognizerSF"):
        return None
    try:
        return cv2.FaceRecognizerSF.create(str(SFACE), "")
    except Exception:  # noqa: BLE001
        return None


def detect_faces(det, frame, min_score: float = 0.82) -> list[np.ndarray]:
    """YuNet rows (x,y,w,h, 5 landmarks, score) in WORK_W x WORK_H pixels. Non-faces (microphones, guitars, logos) are rejected the way
    pipeline.v4_detect_faces does: score, aspect ratio, size relative to the biggest face, and a little skin tone inside the box."""
    import cv2
    _, raw = det.detect(frame)
    if raw is None:
        return []
    rows = []
    for r in raw:
        if r[-1] < min_score or r[2] < 0.035 * WORK_H or r[3] < 0.035 * WORK_H or not 0.55 <= r[2] / max(1e-6, r[3]) <= 1.3:
            continue
        x0, y0, x1, y1 = max(0, int(r[0])), max(0, int(r[1])), min(WORK_W, int(r[0] + r[2])), min(WORK_H, int(r[1] + r[3]))
        if x1 - x0 < 6 or y1 - y0 < 6:
            continue
        ycc = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2YCrCb)
        if float((cv2.inRange(ycc, (0, 130, 74), (255, 177, 132)) > 0).mean()) < 0.12:
            continue
        rows.append(r)
    if rows:
        top = max(r[3] for r in rows)
        rows = [r for r in rows if r[3] >= 0.3 * top]
    return rows


def mouth_patch(gray: np.ndarray, row) -> np.ndarray | None:
    import cv2
    (rx, ry), (lx, ly) = (row[10], row[11]), (row[12], row[13])
    mx, my = (rx + lx) / 2, (ry + ly) / 2
    mw = max(6.0, abs(lx - rx))
    x0, x1, y0, y1 = int(mx - 0.85 * mw), int(mx + 0.85 * mw), int(my - 0.55 * mw), int(my + 0.65 * mw)
    if x0 < 0 or y0 < 0 or x1 > gray.shape[1] or y1 > gray.shape[0] or x1 - x0 < 6 or y1 - y0 < 4:
        return None
    return cv2.resize(gray[y0:y1, x0:x1], (48, 24), interpolation=cv2.INTER_AREA)


def region_patch(gray: np.ndarray, box, part: str) -> np.ndarray | None:
    """Fixed-box regions of an avatar: part 'mouth' = lower 38% centre 60%, 'upper' = eyes/hair band."""
    import cv2
    x, y, w, h = box
    if part == "mouth":
        x0, x1, y0, y1 = x + 0.2 * w, x + 0.8 * w, y + 0.60 * h, y + 0.98 * h
    else:
        x0, x1, y0, y1 = x + 0.2 * w, x + 0.8 * w, y + 0.15 * h, y + 0.50 * h
    x0, y0, x1, y1 = int(max(0, x0)), int(max(0, y0)), int(min(gray.shape[1], x1)), int(min(gray.shape[0], y1))
    if x1 - x0 < 6 or y1 - y0 < 4:
        return None
    return cv2.resize(gray[y0:y1, x0:x1], (48, 24), interpolation=cv2.INTER_AREA)


def face_thumb_from_video(video: Path, t: float, out_jpg: Path, size: int = 160) -> str | None:
    """Crop of the biggest face at time t (for the talent registry). None when no face."""
    import cv2
    det = _yunet(0.75)
    if det is None:
        return None
    for _, fr in _frames(video, t, 0.5, 2.0):
        rows = detect_faces(det, fr)
        if rows:
            r = max(rows, key=lambda x: x[2] * x[3])
            return crop_thumb(fr, r[:4], out_jpg, size)
    return None


def crop_thumb(frame: np.ndarray, box, out_jpg: Path, size: int = 160, pad: float = 0.45) -> str | None:
    import cv2
    x, y, w, h = [float(v) for v in box]
    cx, cy, s = x + w / 2, y + h / 2, max(w, h) * (1 + pad)
    x0, y0 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
    x1, y1 = int(min(frame.shape[1], cx + s / 2)), int(min(frame.shape[0], cy + s / 2))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    crop = cv2.resize(frame[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_AREA)
    Path(out_jpg).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_jpg), crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return str(out_jpg)


# ------------------------------------------------------------------ analysis of one clip
class _Track:
    def __init__(self, tid: int, piece: int):
        self.id, self.piece = tid, piece
        self.samples: dict[int, dict] = {}          # frame index in the clip analysis axis -> {box, conf}
        self.patches: dict[int, np.ndarray] = {}
        self.emb: list[np.ndarray] = []
        self.last = -99
        self.thumb_frame = None
        self.thumb_score = -1.0
        self.extra: dict = {}                       # track_detect metadata: shots seen, quality flags, ...


def analyze_clip_visual(source: Path, pieces: list[tuple[int, int]], start: float, fps_src: float, kind: str,
                        voice_wav_fn, turns: list[dict], pids: list[str], progress=lambda p, m="": None, max_frames: int = 1600,
                        engine: str = "auto") -> dict:
    """Run the visual analysis on the kept pieces of a clip.
      pieces      [(a, b)] source frame ranges relative to `start` (from the render's filter graph), in output order
      voice_wav_fn(t0, dur) -> float32 16 kHz mono wav of the source at start+t0 (used for the voice envelopes)
      turns       clip-time turns [{"s","e","pid"}]
    Returns {"kind","tracks":[{"track_id","kind","box_median","samples":[{"t","box":[x,y,w,h],"conf"}], "thumb"(image array),"embedding"}],
             "assignment": {pid: track_id|None}, "matrix": {...}, "frames": n}.  Boxes are in SOURCE pixels (1920x1080 etc.)."""
    import cv2
    W0, H0 = _src_wh(source)
    sx, sy = W0 / WORK_W, H0 / WORK_H
    if engine == "auto":
        engine = tracker_engine()
    if kind != "avatar" and engine != "legacy":
        # P1 tracker (track_detect.py): per-shot SCRFD + ArcFace re-ID across shots.  engine="legacy" keeps the YuNet / SFace code below (used for the before/after numbers).
        v3 = _analyze_faces_v3(source, pieces, start, fps_src, voice_wav_fn, turns, pids, progress, sx, sy)
        if v3 is not None:
            return v3
    out_t = []                                  # clip time of each analysed frame
    gray_frames: list[np.ndarray] = []
    color_keep: dict[int, np.ndarray] = {}
    det = _yunet() if kind != "avatar" else None
    sface = _sface() if kind != "avatar" else None
    tracks: list[_Track] = []
    piece_off = 0
    n_frames = 0
    detections_per_frame: list[list] = []        # avatar path: boxes per frame (every 4th frame)
    shot_starts: set[int] = set()
    cutter = None
    if kind == "avatar" and engine != "legacy":
        try:
            import track_detect as _TD
            cutter = _TD.ShotCutter()
        except Exception:  # noqa: BLE001 - scenedetect missing: the legacy difference test alone
            cutter = None
    prev_small = None
    face_hits = 0
    mid_frame = None
    for pi, (a, b) in enumerate(pieces):
        dur = (b - a) / fps_src
        if dur <= 0.05:
            piece_off += b - a
            continue
        active: list[_Track] = []
        for k, fr in _frames(source, start + a / fps_src, dur, FPS_A):
            if n_frames >= max_frames:
                break
            idx = n_frames
            n_frames += 1
            out_t.append((piece_off + 2 * k) / fps_src)
            gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, (48, 27), interpolation=cv2.INTER_AREA)
            ps_cut = cutter.feed(idx, fr) if cutter is not None else False          # PySceneDetect ContentDetector (P1); the legacy thumbnail difference stays as a second opinion
            if prev_small is not None and float(np.mean(np.abs(small.astype(np.int16) - prev_small.astype(np.int16)))) > 22 or k == 0 or ps_cut:
                shot_starts.add(idx)
                active = []
            prev_small = small
            if kind == "avatar":
                gray_frames.append(gray)
                if idx == 8 or (mid_frame is None and idx == n_frames - 1):
                    mid_frame = fr.copy()
                if idx % 4 == 0:
                    detections_per_frame.append((idx, _avatar_boxes(fr)))
                continue
            rows = detect_faces(det, fr) if det is not None else []
            face_hits += bool(rows)
            used = set()
            for r in sorted(rows, key=lambda x: -x[-1]):
                cx, cy = r[0] + r[2] / 2, r[1] + r[3] / 2
                tr_best, bd = None, 1e18
                for tr in active:
                    if id(tr) in used or idx - tr.last > 5:
                        continue
                    ob = tr.samples[tr.last]["box"]
                    d = math.hypot(cx - (ob[0] + ob[2] / 2), cy - (ob[1] + ob[3] / 2))
                    if d < 0.7 * max(r[2], ob[2]) and d < bd:
                        tr_best, bd = tr, d
                if tr_best is None:
                    tr_best = _Track(len(tracks), pi)
                    tracks.append(tr_best)
                    active.append(tr_best)
                used.add(id(tr_best))
                tr_best.last = idx
                tr_best.samples[idx] = {"box": [float(r[0]), float(r[1]), float(r[2]), float(r[3])], "conf": float(r[-1])}
                p = mouth_patch(gray, r)
                if p is not None:
                    tr_best.patches[idx] = p
                if sface is not None and len(tr_best.emb) < 12 and idx % 3 == 0:
                    try:
                        al = sface.alignCrop(fr, r.reshape(1, -1).astype(np.float32))
                        e = sface.feature(al).flatten()
                        tr_best.emb.append(e / (np.linalg.norm(e) + 1e-9))
                    except Exception:  # noqa: BLE001
                        pass
                sc = float(r[-1]) * r[2] * r[3]
                if sc > tr_best.thumb_score:
                    tr_best.thumb_score = sc
                    tr_best.thumb_frame = (fr.copy(), [float(v) for v in r[:4]])
        piece_off += b - a
        progress(10 + 60 * (pi + 1) / max(1, len(pieces)), f"visual piece {pi + 1}/{len(pieces)}")
    times = np.array(out_t, np.float32)
    if kind == "avatar":
        return _finish_avatar(source, times, gray_frames, detections_per_frame, shot_starts, voice_wav_fn, turns, pids, sx, sy, fps_src, pieces, mid_frame)
    if face_hits < max(3, 0.05 * n_frames):
        return {"kind": "face", "tracks": [], "assignment": {p: None for p in pids}, "matrix": {}, "frames": n_frames, "note": "no faces found"}
    tracks = [t for t in tracks if len(t.samples) >= 6]
    if not tracks:
        return {"kind": "face", "tracks": [], "assignment": {p: None for p in pids}, "matrix": {}, "frames": n_frames, "note": "no stable faces"}
    ident = _merge_identities(tracks)
    return _finish_faces(tracks, ident, times, voice_wav_fn, turns, pids, sx, sy, n_frames, fps_src, pieces)


def _analyze_faces_v3(source, pieces, start, fps_src, voice_wav_fn, turns, pids, progress, sx, sy) -> dict | None:
    """New face path. None = the engine is unavailable / failed (models missing, onnxruntime error) -> the caller falls back to the legacy YuNet path."""
    try:
        import track_detect as TD
        if not TD.enabled():
            return None
        fa = TD.analyze_clip_faces(source, pieces, start, fps_src, progress=progress)
    except Exception as exc:  # noqa: BLE001 - never kill a prepare because of the new tracker
        print(f"[speaker_visual] track_detect failed ({type(exc).__name__}: {str(exc)[:120]}); legacy YuNet path", flush=True)
        return None
    if fa.face_hits < max(3, 0.05 * fa.n_frames) or not fa.tracks:
        return {"kind": "face", "tracks": [], "assignment": {p: None for p in pids}, "matrix": {}, "frames": fa.n_frames, "note": "no faces found", "tracker": fa.meta}
    ident = {t.id: t.id for t in fa.tracks}
    res = _finish_faces(fa.tracks, ident, fa.times, voice_wav_fn, turns, pids, sx, sy, fa.n_frames, fps_src, pieces)
    res["tracker"] = fa.meta
    return res


def _src_wh(source: Path) -> tuple[int, int]:
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", str(source)],
                             capture_output=True, text=True, timeout=30).stdout.strip().split(",")
        return int(out[0]), int(out[1])
    except Exception:  # noqa: BLE001
        return 1920, 1080


def _avatar_boxes(frame_bgr) -> list[tuple[float, float, float, float]]:
    import vtuber_layout as VL
    try:
        return [tuple(float(v) for v in a["face"]) for a in VL.detect_avatars(frame_bgr, group=False, fallback=False, min_conf=0.5, max_n=6)]
    except Exception:  # noqa: BLE001
        return []


def _merge_identities(tracks: list[_Track], thr: float = 0.33) -> dict[int, int]:
    """Track -> identity id. SFace cosine merges tracks of the same person across camera cuts; tracks that are on screen at the same
    time can never be the same person. Tracks without an embedding stay separate."""
    ids: list[dict] = []
    mapping: dict[int, int] = {}
    order = sorted(tracks, key=lambda t: -len(t.samples))
    for tr in order:
        if not tr.emb:
            ids.append({"emb": None, "frames": set(tr.samples), "tracks": [tr.id]})
            mapping[tr.id] = len(ids) - 1
            continue
        e = np.mean(tr.emb, 0)
        e /= np.linalg.norm(e) + 1e-9
        best, bs = None, thr
        for k, idn in enumerate(ids):
            if idn["emb"] is None or (idn["frames"] & set(tr.samples)):
                continue
            s = float(e @ idn["emb"])
            if s >= bs:
                best, bs = k, s
        if best is None:
            ids.append({"emb": e, "frames": set(tr.samples), "tracks": [tr.id], "n": 1})
            mapping[tr.id] = len(ids) - 1
        else:
            idn = ids[best]
            idn["emb"] = (idn["emb"] * idn["n"] + e) / (idn["n"] + 1)
            idn["emb"] /= np.linalg.norm(idn["emb"]) + 1e-9
            idn["n"] += 1
            idn["frames"] |= set(tr.samples)
            idn["tracks"].append(tr.id)
            mapping[tr.id] = best
    return mapping


def _voice_data(times: np.ndarray, turns, pids, voice_wav_fn, pieces, fps_src, n_frames):
    """Per voice: activity (turns) and envelope (RMS from the source audio mapped through the pieces), on the analysis frames."""
    env_all = np.zeros(n_frames, np.float32)
    k = 0
    off = 0
    for (a, b) in pieces:
        dur = (b - a) / fps_src
        nf = int(round(dur * FPS_A))
        if dur <= 0.05:
            off += b - a
            continue
        wav = voice_wav_fn(a / fps_src, dur)
        e = voice_envelope(wav, 16000, nf)
        m = min(nf, n_frames - k)
        if m > 0:
            env_all[k:k + m] = e[:m]
        k += nf
        off += b - a
        if k >= n_frames:
            break
    act = {p: activity_series(turns, p, times) for p in pids}
    env = {p: env_all * act[p] for p in pids}
    return env, act


def _finish_faces(tracks, ident, times, voice_wav_fn, turns, pids, sx, sy, n_frames, fps_src, pieces) -> dict:
    env, act = _voice_data(times, turns, pids, voice_wav_fn, pieces, fps_src, n_frames)
    by_id_all: dict[int, list[_Track]] = {}
    for tr in tracks:
        by_id_all.setdefault(ident[tr.id], []).append(tr)
    # a face printed on a poster / a figurine (track_detect: minor_reason static_small) is a track but never a person a voice can belong to
    by_id = {iid: trs for iid, trs in by_id_all.items() if not any("static_small" in (getattr(t, "extra", None) or {}).get("minor_reason", []) for t in trs)}
    motions = {}
    for iid, trs in by_id.items():
        m = np.full(n_frames, np.nan, np.float32)
        for tr in trs:
            idxs = sorted(tr.patches)
            for i0, i1 in zip(idxs, idxs[1:]):
                if i1 == i0 + 1:
                    m[i1] = float(np.mean(np.abs(tr.patches[i1].astype(np.int16) - tr.patches[i0].astype(np.int16)))) / 255.0
        motions[iid] = m
    # camera cue: editors cut to the person who talks, so "this face is the biggest one on screen" is evidence too
    prom = {iid: np.zeros(n_frames, np.float32) for iid in by_id}
    frame_best: dict[int, float] = {}
    for iid, trs in by_id.items():
        for tr in trs:
            for idx, smp in tr.samples.items():
                frame_best[idx] = max(frame_best.get(idx, 0.0), smp["box"][3])
    for iid, trs in by_id.items():
        for tr in trs:
            for idx, smp in tr.samples.items():
                h = smp["box"][3]
                prom[iid][idx] = (h / WORK_H) * (1.0 if h >= 0.85 * frame_best[idx] else 0.3)
    pidl, tidl, R_lip, N = correlation_matrix(env, act, motions)
    _, _, R_cam = camera_matrix(act, prom, min_samples=40)
    R = combine_scores(R_lip, R_cam)
    assign = assign_tracks(pidl, tidl, R, min_r=0.12)
    out_tracks = []
    for iid, trs in sorted(by_id_all.items()):
        samples = {}
        thumb = None
        for tr in trs:
            for idx, s in tr.samples.items():
                samples[idx] = s
            if tr.thumb_frame is not None and (thumb is None or tr.thumb_score > thumb[2]):
                thumb = (tr.thumb_frame[0], tr.thumb_frame[1], tr.thumb_score)
        sm = [{"t": round(float(times[i]), 3), "box": [round(s["box"][0] * sx, 1), round(s["box"][1] * sy, 1), round(s["box"][2] * sx, 1), round(s["box"][3] * sy, 1)],
               "conf": round(s["conf"], 3)} for i, s in sorted(samples.items())]
        ex = dict(trs[0].extra) if len(trs) == 1 and getattr(trs[0], "extra", None) else {}
        if ex and sm:
            ex["median_h_px"] = round(float(np.median([q["box"][3] for q in sm])), 1)          # median face height in SOURCE pixels
        out_tracks.append({"track_id": iid, "kind": "face", "samples": sm, "thumb": thumb, "n_samples": len(sm), **({"extra": ex} if ex else {})})
    emb_by_id = {}
    for iid, trs in by_id.items():
        es = [e for tr in trs for e in tr.emb]
        if es:
            m = np.mean(es, 0)
            emb_by_id[iid] = m / (np.linalg.norm(m) + 1e-9)
    return {"kind": "face", "tracks": out_tracks, "assignment": assign, "frames": n_frames,
            "matrix": {"pids": pidl, "track_ids": tidl, "r": np.round(R, 3).tolist(), "r_lip": np.round(R_lip, 3).tolist(), "r_cam": np.round(R_cam, 3).tolist(), "n": N.astype(int).tolist()},
            "raw": {"motions": motions, "env": env, "act": act, "emb": emb_by_id, "prom": prom, "times": times, "n_frames": n_frames}}


def _finish_avatar(source, times, gray_frames, det_frames, shot_starts, voice_wav_fn, turns, pids, sx, sy, fps_src, pieces, mid_frame=None) -> dict:
    n_frames = len(gray_frames)
    boxes = [b for _, bl in det_frames for b in bl]
    # a "static tile" needs to be seen in >= 25% of the detection frames
    cl = [c for c in cluster_static_boxes(boxes, 0.5) if c["n"] >= max(3, 0.25 * max(1, len(det_frames)))]
    cl = merge_overlapping_clusters(cl)[:8]                  # P1: one avatar whose head box jitters / changes size was split into several tiles
    if not cl:
        return {"kind": "avatar", "tracks": [], "assignment": {p: None for p in pids}, "matrix": {}, "frames": n_frames, "note": "no static avatar boxes"}
    top_h = max(c["box"][3] for c in cl)
    top_n = max(c["n"] for c in cl)
    starts = sorted(shot_starts)
    shot_of = lambda i: max(0, bisect_right(starts, i) - 1)          # noqa: E731  shot id of an analysis frame
    seen: dict[int, set] = {k: set() for k in range(len(cl))}
    for fi, bl in det_frames:
        for b in bl:
            cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
            for k, c in enumerate(cl):
                cb = c["box"]
                if abs(cx - (cb[0] + cb[2] / 2)) < 0.6 * cb[2] and abs(cy - (cb[1] + cb[3] / 2)) < 0.6 * cb[3]:
                    seen[k].add(shot_of(fi))
                    break
    env, act = _voice_data(times, turns, pids, voice_wav_fn, pieces, fps_src, n_frames)
    motions, out_tracks = {}, []
    for tid, c in enumerate(cl):
        box = c["box"]
        mouth = [region_patch(g, box, "mouth") for g in gray_frames]
        upper = [region_patch(g, box, "upper") for g in gray_frames]
        mm, um = motion_series(mouth), motion_series(upper)
        for i in shot_starts:                       # scene cut: the diff across the cut is not motion
            if i < len(mm):
                mm[i] = np.nan
        m = mm - 0.6 * np.nan_to_num(um, nan=0.0)
        motions[tid] = np.where(np.isnan(mm), np.nan, np.maximum(m, 0))
        sm = [{"t": round(float(times[i]), 3), "box": [round(box[0] * sx, 1), round(box[1] * sy, 1), round(box[2] * sx, 1), round(box[3] * sy, 1)], "conf": round(min(1.0, c["n"] / max(1, len(det_frames))), 3)}
              for i in range(n_frames)]
        persist = c["n"] / max(1, len(det_frames))
        out_tracks.append({"track_id": tid, "kind": "avatar", "samples": sm, "thumb": (mid_frame, box, 1.0) if mid_frame is not None else None, "n_samples": len(sm), "box": box,
                           "extra": {"shots": sorted(seen.get(tid, [])), "n_shots": len(seen.get(tid, [])), "n_tracklets": 1, "mean_conf": round(min(1.0, persist), 3),
                                     "median_h_px": round(box[3] * sy, 1), "persistence": round(persist, 3),
                                     "minor": bool(box[3] < 0.4 * top_h or c["n"] < 0.4 * top_n)}})            # a tiny / rare tile next to big avatars = UI icon, in-game character: kept, flagged
    pidl, tidl, R, N = correlation_matrix(env, act, motions)
    assign = assign_tracks(pidl, tidl, R, min_r=0.25)      # avatar lip motion is weak (measured r < 0.25): no guess is better than a wrong one
    shots_meta = [{"id": k, "start_idx": a, "end_idx": (starts[k + 1] - 1 if k + 1 < len(starts) else n_frames - 1), "cam": None} for k, a in enumerate(starts)] or [{"id": 0, "start_idx": 0, "end_idx": n_frames - 1, "cam": None}]
    return {"kind": "avatar", "tracks": out_tracks, "assignment": assign, "frames": n_frames,
            "tracker": {"engine": "avatar: LBP anime cascade + YuNet static tiles (merged, shot-aware)", "version": 3, "n_frames": n_frames, "n_shots": len(shots_meta), "shots": shots_meta,
                        "n_tracklets": len(out_tracks), "merge_thr": None, "merge_thr_weak": None},
            "matrix": {"pids": pidl, "track_ids": tidl, "r": np.round(R, 3).tolist(), "n": N.astype(int).tolist()},
            "raw": {"motions": motions, "env": env, "act": act, "boxes": {i: c["box"] for i, c in enumerate(cl)}, "times": times, "n_frames": n_frames}}


# ------------------------------------------------------------------ source-level association (the matrix over the WHOLE source)
ASSOC_VERSION = 3                  # 3 = ArcFace (512-d) identities from track_detect; 2 = SFace (128-d, legacy YuNet path, also every avatar analysis)
ASSOC_VERSION_LEGACY = 2


def tracker_engine() -> str:
    """"v3" (track_detect: SCRFD + ArcFace, per-shot) or "legacy" (YuNet + SFace). Env CLIPPER_TRACKER=legacy is the emergency switch; v3 also needs its model files."""
    import os
    want = os.environ.get("CLIPPER_TRACKER", "v3").lower()
    if want == "legacy":
        return "legacy"
    try:
        import track_detect
        return "v3" if track_detect.enabled() else "legacy"
    except Exception:  # noqa: BLE001
        return "legacy"


def assoc_cache_name(kind: str, engine: str | None = None) -> str:
    """Face associations of the two engines are different files (different embedding spaces), so switching engines never reads the wrong cache."""
    eng = engine or tracker_engine()
    return f"speakers_visual_{kind}.json" if (kind == "avatar" or eng == "legacy") else f"speakers_visual_{kind}_v3.json"


def assoc_version(kind: str, engine: str | None = None) -> int:
    eng = engine or tracker_engine()
    return ASSOC_VERSION_LEGACY if (kind == "avatar" or eng == "legacy") else ASSOC_VERSION
EMB_THR = {128: 0.33, 512: 0.40}   # gallery matching threshold by embedding size (SFace / ArcFace); ArcFace value calibrated in qa_calibration.md
APPLY_THR = {128: 0.30, 512: 0.38}


def pick_windows(segments: list[dict], duration: float, n: int = 24, win_s: float = 14.0) -> list[float]:
    """Start times (s) of n windows spread over the source, in each bin the window with the most speech (so every voice gets evidence)."""
    bins = np.linspace(0, max(win_s, duration - win_s), n + 1)
    out = []
    for i in range(n):
        lo, hi = bins[i], bins[i + 1]
        best, bs = None, -1.0
        for t in np.arange(lo, max(lo + 1e-3, hi), 4.0):
            sc = sum(max(0.0, min(t + win_s, sg["e"]) - max(t, sg["s"])) for sg in segments if sg["e"] > t and sg["s"] < t + win_s)
            if sc > bs:
                best, bs = float(t), sc
        if best is not None and bs > win_s * 0.4:
            out.append(round(best, 2))
    return out


def _znorm(m: np.ndarray) -> np.ndarray:
    ok = ~np.isnan(m)
    if ok.sum() < 5:
        return np.full_like(m, np.nan)
    mu, sd = float(np.mean(m[ok])), float(np.std(m[ok]))
    out = np.full_like(m, np.nan)
    out[ok] = (m[ok] - mu) / (sd if sd > 1e-9 else 1.0)
    return out


def source_association(source: Path, diar_segments: list[dict], pids: list[str], duration: float, kind: str, progress=lambda p, m="": None,
                       n_windows: int = 24, win_s: float = 14.0) -> dict:
    """Visual identities of a source + which voice is which, from ~n_windows x win_s of the source (lip-motion correlation, Hungarian).
    {"kind","gallery":[{"gid","emb"}],"tiles":[{"gid","box"}],"assignment":{pid:gid|None},"matrix":{...},"windows":n,"frames":n}
    diar_segments: [{"s","e","pid"}] in source seconds."""
    import speakers as SP
    wins = pick_windows(diar_segments, duration, n_windows, win_s)
    gallery: list[dict] = []            # faces: {"gid","emb","n"}
    tiles: list[dict] = []              # avatars: {"gid","box","n"}
    per_win = []                        # [(env{pid}, act{pid}, motions{gid}, n_frames)]
    W0, H0 = _src_wh(source)
    sx, sy = W0 / WORK_W, H0 / WORK_H
    frames = 0
    for wi, t0 in enumerate(wins):
        turns = []
        for sg in diar_segments:
            if sg["e"] > t0 and sg["s"] < t0 + win_s:
                turns.append({"s": max(0.0, sg["s"] - t0), "e": min(win_s, sg["e"] - t0), "pid": sg["pid"]})
        res = analyze_clip_visual(source, [(0, int(win_s * 25))], t0, 25.0, kind, lambda a, b, _t0=t0: SP.decode_audio(source, _t0 + a, b), turns, pids)
        raw = res.get("raw")
        progress(100 * (wi + 1) / max(1, len(wins)), f"source association window {wi + 1}/{len(wins)}")
        if not raw:
            continue
        n_f = raw["n_frames"]
        frames += n_f
        mapped = {}
        for lid in raw["motions"]:
            if res["kind"] == "avatar":
                gid = _match_tile(tiles, raw["boxes"][lid])
            else:
                gid = _match_gallery(gallery, raw["emb"].get(lid), set(mapped.values()))
            if gid is not None:
                mapped[lid] = gid
        per_win.append((raw["env"], raw["act"], {mapped[l]: _znorm(raw["motions"][l]) for l in mapped}, n_f, {mapped[l]: raw["prom"][l] for l in mapped if "prom" in raw and l in raw["prom"]}))
    gids = sorted({g for w in per_win for g in w[2]})
    env_cat = {p: np.concatenate([w[0].get(p, np.zeros(w[3], np.float32)) for w in per_win] or [np.zeros(0, np.float32)]) for p in pids}
    act_cat = {p: np.concatenate([w[1].get(p, np.zeros(w[3], np.float32)) for w in per_win] or [np.zeros(0, np.float32)]) for p in pids}
    mot_cat = {g: np.concatenate([w[2].get(g, np.full(w[3], np.nan, np.float32)) for w in per_win] or [np.zeros(0, np.float32)]) for g in gids}
    pidl, gl, R_lip, N = correlation_matrix(env_cat, act_cat, mot_cat, min_samples=40)
    R_cam = None
    if kind != "avatar" and any(w[4] for w in per_win):
        prom_cat = {g: np.concatenate([w[4].get(g, np.zeros(w[3], np.float32)) for w in per_win]) for g in gids}
        _, _, R_cam = camera_matrix(act_cat, prom_cat)
    R = combine_scores(R_lip, R_cam)
    support = {g: sum(1 for w in per_win if g in w[2]) for g in gids}              # in how many windows each identity was seen
    need = max(3, int(0.25 * len(per_win)))
    for j, g in enumerate(gl):
        if support.get(g, 0) < need:
            R[:, j] = -1.0                                                             # a face seen in a handful of windows is a false positive, never a person
    assign = assign_tracks(pidl, gl, R, min_r=0.08 if R_cam is None else 0.12)
    return {"version": assoc_version(kind), "kind": kind, "windows": len(wins), "frames": frames, "engine": "legacy" if assoc_version(kind) == ASSOC_VERSION_LEGACY else "v3",
            "gallery": [{"gid": g["gid"], "emb": [round(float(v), 4) for v in g["emb"]], "n": g["n"]} for g in gallery],
            "tiles": [{"gid": t["gid"], "box_work": [round(float(v), 1) for v in t["box"]], "n": t["n"]} for t in tiles],
            "assignment": assign, "support": {str(k): v for k, v in support.items()},
            "matrix": {"pids": pidl, "gids": gl, "r": np.round(R, 3).tolist(), "r_lip": np.round(R_lip, 3).tolist(),
                       "r_cam": np.round(R_cam, 3).tolist() if R_cam is not None else None, "n": N.astype(int).tolist()}}


def _match_gallery(gallery: list[dict], emb, taken: set, thr: float | None = None):
    if emb is None:
        return None
    if thr is None:
        thr = EMB_THR.get(len(emb), 0.33)
    best, bs = None, thr
    for g in gallery:
        if g["gid"] in taken:
            continue
        sc = float(np.dot(g["emb"], emb))
        if sc >= bs:
            best, bs = g, sc
    if best is None:
        gid = len(gallery)
        gallery.append({"gid": gid, "emb": np.asarray(emb, np.float32), "n": 1})
        return gid
    best["emb"] = (best["emb"] * best["n"] + emb) / (best["n"] + 1)
    best["emb"] = best["emb"] / (np.linalg.norm(best["emb"]) + 1e-9)
    best["n"] += 1
    return best["gid"]


def _match_tile(tiles: list[dict], box, tol: float = 0.45):
    cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
    best, bd = None, 1e18
    for t in tiles:
        tx, ty = t["box"][0] + t["box"][2] / 2, t["box"][1] + t["box"][3] / 2
        d = math.hypot(cx - tx, cy - ty)
        if d < tol * (box[2] + t["box"][2]) / 2 and d < bd:
            best, bd = t, d
    if best is None:
        tiles.append({"gid": len(tiles), "box": list(box), "n": 1})
        return len(tiles) - 1
    best["n"] += 1
    return best["gid"]


def apply_source_association(res: dict, assoc: dict, pids: list[str], min_cos: float | None = None) -> dict:
    """Relabel this clip's local identities with the source-level ones and pick each voice's track from the source-level assignment.
    Returns {"assignment": {pid: local track id | None}, "gid_of_track": {local: gid}}."""
    raw = res.get("raw") or {}
    gid_of: dict[int, int] = {}
    if res.get("kind") == "face" and raw.get("emb") and assoc.get("gallery"):
        if min_cos is None:
            min_cos = APPLY_THR.get(len(next(iter(raw["emb"].values()))), 0.30)
        pairs = []
        for lid, e in raw["emb"].items():
            for g in assoc["gallery"]:
                pairs.append((float(np.dot(np.asarray(g["emb"], np.float32), e)), lid, g["gid"]))
        pairs.sort(reverse=True)
        used_l, used_g = set(), set()
        for sc, lid, gid in pairs:
            if sc >= min_cos and lid not in used_l and gid not in used_g:
                gid_of[lid] = gid
                used_l.add(lid)
                used_g.add(gid)
    elif res.get("kind") == "avatar" and raw.get("boxes") and assoc.get("tiles"):
        for lid, b in raw["boxes"].items():
            cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
            best, bd = None, 1e18
            for t in assoc["tiles"]:
                tb = t["box_work"]
                d = math.hypot(cx - (tb[0] + tb[2] / 2), cy - (tb[1] + tb[3] / 2))
                if d < 0.6 * (b[2] + tb[2]) / 2 and d < bd:
                    best, bd = t["gid"], d
            if best is not None:
                gid_of[lid] = best
    by_gid = {g: l for l, g in gid_of.items()}
    out = {}
    for p in pids:
        gid = (assoc.get("assignment") or {}).get(p)
        out[p] = by_gid.get(gid) if gid is not None else None
    return {"assignment": out, "gid_of_track": gid_of}
