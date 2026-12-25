"""track_detect: every person on screen becomes a track.  Per-SHOT face detection, tracklets inside each shot,
tracklets merged ACROSS shots by face re-ID embeddings, so a person who only shows up in some shots is still one track.

Pipeline for one clip (all times = OUTPUT clip seconds, boxes = pixels of the frame they were found in; the caller scales to SOURCE pixels):
  1. decode the kept pieces of the source at 12.5 fps / 1280x720 (ffmpeg, AV1 safe)
  2. shot boundaries: PySceneDetect ContentDetector fed frame by frame (the jump cuts of the clip are part of that stream)
  3. InsightFace SCRFD-10G (face_models.py) on EVERY analysed frame, 5 landmarks per face; score floor 0.30 (YuNet used 0.82), faces down to 14 px (at 720p)
  4. tracklets inside a shot: Hungarian association on predicted position / size, gap <= 5 frames, a tracklet may START only from a detection >= 0.50 (hysteresis)
  5. ArcFace (w600k_r50) embedding on every 3rd frame of a tracklet (up to 14, weighted by face size x frontality)
  6. cross-shot merge: agglomerative clustering of the tracklet embeddings (cosine, threshold calibrated on real data, see qa_calibration.md) under a
     cannot-link rule: two tracklets visible in the SAME frames are two different people
  7. tracks = clusters; each carries shots_seen, n_tracklets, quality flags (`minor`) and a stable embedding

Pure / unit-tested: IoU, associate(), cluster_tracklets(), TrackBuilder (fed with fake detections and a fake embedder).
Everything model-related is injected (`TrackBuilder(embed_fn=...)`), so tests need no GPU.

    analyze_clip_faces(source, pieces, start, fps_src, progress=...) -> FaceAnalysis      (used by speaker_visual.analyze_clip_visual, kind == "face")
    decode_frames / ShotCutter / detect_rows / make_embed_fn                                (the I/O pieces track_fixes.seed_track reuses to follow a clicked face)
Thresholds old vs new are listed in THRESHOLDS_OLD / CFG and in qa_calibration.md.
"""
from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FPS_A = 12.5
DET_W, DET_H = 1280, 720

# What the legacy path (speaker_visual.analyze_clip_visual, YuNet + SFace) used - kept here only so the numbers can be printed side by side.
THRESHOLDS_OLD = {
    "detector": "OpenCV YuNet @960x540, create score 0.7",
    "min_score": 0.82,
    "min_face_px_540p": 0.035 * 540,            # 18.9 px at 540p = 37.8 px at 1080p (both w and h)
    "aspect_w_over_h": (0.55, 1.3),
    "skin_fraction_min": 0.12,
    "relative_to_biggest_face_in_frame": 0.30,  # faces smaller than 30 % of the biggest face of the SAME frame were dropped
    "min_track_samples": 6,                     # 6 frames at 12.5 fps = 0.48 s
    "max_gap_frames": 5,
    "identity_cosine_sface": 0.33,
    "max_frames": 1600,
    "shots": "mean abs diff of 48x27 thumbnails > 22, only used to reset tracking",
}

CFG: dict = {
    "detector": "InsightFace SCRFD-10GF (det_10g.onnx) @1280x720",
    "det_thresh": 0.30,             # raw SCRFD score floor
    "start_score": 0.50,            # a tracklet must contain at least one detection >= this
    "min_face_px": 14.0,            # min face HEIGHT in 720p px (= 21 px at 1080p); old 37.8 px at 1080p
    "aspect": (0.50, 1.40),         # w/h of a face box
    "skin_min_weak": 0.06,          # skin-tone check only for weak (< start_score) detections; old applied 0.12 to everything
    "shot_rel_h": 0.15,             # a tracklet whose median height < 15 % of its shot's biggest tracklet AND < 34 px is background junk (figurines, posters)
    "shot_rel_h_px": 34.0,
    "max_gap": 5,                   # frames
    "assoc_dist": 0.9,              # max predicted-centre distance, in face widths (+0.15 per missed frame)
    "min_tracklet": 2,              # frames (old: 6)
    "solid_frames": 5,              # a track with fewer visible frames is flagged `minor` (kept, not dropped)
    "static_range": 0.04,           # face centre range / face width over >= 8 frames at or below this ...
    "static_rel_h": 0.6,            # ... and a height below 60 % of the biggest face in the same frames = poster / figurine (flag `minor`, reason static_small). Measured: posters 0.01-0.02, people >= 0.11
    "split_cos": 0.20,              # a new embedding this far from the tracklet's own mean = the box was taken over by another face (dissolve, crossing): split. 3 of 443 real tracklets had halves < 0.55
    "emb_every": 3,
    "emb_max": 14,
    "emb_min_px": 18.0,
    "merge_thr": 0.40,              # cosine of tracklet embeddings. Calibrated on 5 real podcasts, 42 windows x 14 s (qa_calibration.md): different people on screen at the same time
                                    # max 0.30 / p99 0.24; one tracklet's two halves p1 0.66; 2711 cross-shot pairs are bimodal, valley 0.30-0.50 holds 0.55 % of them
    "merge_thr_weak": 0.44,         # slightly stricter when either side is a small / low-quality face (q < weak_q)
    "weak_q": 0.45,
    "cut_threshold": 27.0,          # PySceneDetect ContentDetector (library default)
    "min_scene_frames": 2,
    "cam_sim": 0.90,                # shots with a thumbnail correlation above this are the same camera set-up
    "prior_iou": 0.45,
    "prior_bonus": 0.10,
    "max_frames": 2600,
}


# ------------------------------------------------------------------ pure geometry
def iou(a, b) -> float:
    ax, ay, aw, ah = a[:4]
    bx, by, bw, bh = b[:4]
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    u = aw * ah + bw * bh - inter
    return inter / u if u > 0 else 0.0


def frontality(row) -> float:
    """1 = frontal, 0 = profile. From the 5 landmarks: horizontal offset of the nose from the eye midpoint relative to the eye distance."""
    le, re, nose = (row[4], row[5]), (row[6], row[7]), (row[8], row[9])
    ed = math.hypot(re[0] - le[0], re[1] - le[1])
    if ed < 1e-6:
        return 0.0
    yaw = abs(nose[0] - (le[0] + re[0]) / 2) / ed
    return float(max(0.0, 1.0 - yaw / 0.75))


def emb_quality(row) -> float:
    """Weight of one embedding: face height (small faces give blurry embeddings) x frontality x detector score."""
    h = float(row[3])
    return float(min(1.0, h / 70.0) * (0.35 + 0.65 * frontality(row)) * min(1.0, float(row[14]) / 0.8))


# ------------------------------------------------------------------ tracklets
class Tracklet:
    def __init__(self, tid: int, shot: int):
        self.id, self.shot = tid, shot
        self.dets: dict[int, np.ndarray] = {}      # frame idx -> row [x,y,w,h, 10 landmarks, score] (frame pixels)
        self.last = -99
        self.embs: list[tuple[int, np.ndarray, float]] = []
        self.patches: dict[int, np.ndarray] = {}
        self.best: tuple[float, int, np.ndarray, list[float]] | None = None   # (score, idx, crop, box in crop)
        self.emb = None                             # weighted mean, unit
        self.emb_w = 0.0

    def box(self, idx: int | None = None):
        r = self.dets[self.last if idx is None else idx]
        return r[:4]

    def predicted_center(self, idx: int) -> tuple[float, float]:
        keys = sorted(self.dets)[-3:]
        r = self.dets[keys[-1]]
        cx, cy = r[0] + r[2] / 2, r[1] + r[3] / 2
        if len(keys) >= 2:
            r0 = self.dets[keys[0]]
            dt = max(1, keys[-1] - keys[0])
            vx = ((r[0] + r[2] / 2) - (r0[0] + r0[2] / 2)) / dt
            vy = ((r[1] + r[3] / 2) - (r0[1] + r0[3] / 2)) / dt
            gap = idx - keys[-1]
            cx, cy = cx + vx * min(gap, 3), cy + vy * min(gap, 3)
        return cx, cy

    @property
    def n(self) -> int:
        return len(self.dets)

    def median_h(self) -> float:
        return float(np.median([r[3] for r in self.dets.values()]))

    def mean_score(self) -> float:
        return float(np.mean([r[14] for r in self.dets.values()]))

    def finalize_embedding(self) -> None:
        if not self.embs:
            self.emb, self.emb_w = None, 0.0
            return
        w = np.array([max(1e-3, q) for _, _, q in self.embs], np.float32)
        e = (np.stack([e for _, e, _ in self.embs]) * w[:, None]).sum(0)
        self.emb = e / (np.linalg.norm(e) + 1e-9)
        self.emb_w = float(w.mean())            # mean quality, 0..1

    def quality(self) -> float:
        return self.emb_w


def associate(active: list[Tracklet], rows: list[np.ndarray], idx: int, cfg: dict) -> list[int | None]:
    """Hungarian association of this frame's detections with the live tracklets. Returns, per row, the index in `active` or None."""
    if not active or not rows:
        return [None] * len(rows)
    from scipy.optimize import linear_sum_assignment
    big = 1e6
    cost = np.full((len(active), len(rows)), big)
    for i, tr in enumerate(active):
        lb = tr.box()
        pcx, pcy = tr.predicted_center(idx)
        gap = idx - tr.last
        for j, r in enumerate(rows):
            if max(r[3], lb[3]) / max(1e-6, min(r[3], lb[3])) > 1.9:
                continue
            d = math.hypot(r[0] + r[2] / 2 - pcx, r[1] + r[3] / 2 - pcy) / max(r[2], lb[2])
            ov = iou(lb, r)
            if d < cfg["assoc_dist"] + 0.15 * max(0, gap - 1) or ov > 0.2:
                cost[i, j] = d - ov + 0.3 * (max(r[3], lb[3]) / min(r[3], lb[3]) - 1.0)
    ri, ci = linear_sum_assignment(cost)
    out: list[int | None] = [None] * len(rows)
    for i, j in zip(ri, ci):
        if cost[i, j] < big / 2:
            out[j] = int(i)
    return out


# ------------------------------------------------------------------ clustering across shots
@dataclass
class Cluster:
    members: list[Tracklet] = field(default_factory=list)
    frames: set = field(default_factory=set)
    emb: np.ndarray | None = None
    w: float = 0.0
    q: float = 0.0
    shots: set = field(default_factory=set)


def _cluster_of(tr: Tracklet) -> Cluster:
    c = Cluster([tr], set(tr.dets), tr.emb, max(tr.emb_w, 1e-3) * (1 + math.log1p(len(tr.embs))), tr.emb_w, {tr.shot})
    return c


def _merge_clusters(a: Cluster, b: Cluster) -> Cluster:
    emb = None
    if a.emb is not None and b.emb is not None:
        emb = a.emb * a.w + b.emb * b.w
        emb = emb / (np.linalg.norm(emb) + 1e-9)
    else:
        emb = a.emb if a.emb is not None else b.emb
    return Cluster(a.members + b.members, a.frames | b.frames, emb, a.w + b.w, max(a.q, b.q), a.shots | b.shots)


def cluster_tracklets(tls: list[Tracklet], cfg: dict, cam_of_shot: dict[int, int] | None = None) -> list[Cluster]:
    """Agglomerative (centroid cosine) clustering with a cannot-link constraint: clusters that share more than 1 frame are different people.
    Threshold `merge_thr`, stricter (`merge_thr_weak`) when either cluster is low quality. A positional prior (same camera set-up, same seat) adds a small bonus,
    only used for pairs where at least one side is a small face (the case where the embedding is weakest). Pair scores are cached, so a merge only recomputes the new cluster."""
    cam = cam_of_shot or {}
    clusters: dict[int, Cluster] = {k: _cluster_of(t) for k, t in enumerate(tls)}
    nxt = len(clusters)

    def prior(a: Cluster, b: Cluster) -> float:
        for ta in a.members:
            for tb in b.members:
                if cam.get(ta.shot) is None or cam.get(ta.shot) != cam.get(tb.shot) or ta.shot == tb.shot:
                    continue
                ba = np.median(np.stack([r[:4] for r in ta.dets.values()]), 0)
                bb = np.median(np.stack([r[:4] for r in tb.dets.values()]), 0)
                if iou(ba, bb) >= cfg["prior_iou"]:
                    return cfg["prior_bonus"]
        return 0.0

    def score(a: Cluster, b: Cluster) -> float | None:
        """Effective similarity when the pair may merge (enough evidence and above its threshold), else None."""
        if a.emb is None or b.emb is None or len(a.frames & b.frames) > 1:
            return None
        sim = float(a.emb @ b.emb)
        weak = min(a.q, b.q) < cfg["weak_q"]
        if weak:
            sim += prior(a, b)
        return sim if sim >= (cfg["merge_thr_weak"] if weak else cfg["merge_thr"]) else None

    pairs: dict[tuple[int, int], float] = {}
    ids = list(clusters)
    for x, i in enumerate(ids):
        for j in ids[x + 1:]:
            sc = score(clusters[i], clusters[j])
            if sc is not None:
                pairs[(i, j)] = sc
    while pairs:
        (i, j), _ = max(pairs.items(), key=lambda kv: kv[1])
        m = _merge_clusters(clusters.pop(i), clusters.pop(j))
        pairs = {k: v for k, v in pairs.items() if i not in k and j not in k}
        for o, c in clusters.items():
            sc = score(m, c)
            if sc is not None:
                pairs[(o, nxt) if o < nxt else (nxt, o)] = sc
        clusters[nxt] = m
        nxt += 1
    out = list(clusters.values())
    out.sort(key=lambda c: min(min(t.dets) for t in c.members))
    return out


# ------------------------------------------------------------------ the builder
class TrackBuilder:
    """Collects detections frame by frame. Shots are announced with `cut()`; a tracklet never crosses a cut."""

    def __init__(self, cfg: dict | None = None, embed_fn=None, patch_fn=None):
        self.cfg = {**CFG, **(cfg or {})}
        self.embed_fn = embed_fn                  # (frame_bgr, [rows]) -> [unit vector]  (None = no re-ID: tracklets stay separate)
        self.patch_fn = patch_fn                  # (frame_bgr/gray, row) -> 48x24 patch
        self.tracklets: list[Tracklet] = []
        self.active: list[Tracklet] = []
        self.shot = 0
        self.shots: list[dict] = [{"id": 0, "start_idx": 0, "end_idx": None, "cam": None, "sig": None}]
        self._next = 0
        self.n_frames = 0
        self.face_frames = 0

    # -- shots
    def cut(self, idx: int) -> None:
        if idx <= self.shots[-1]["start_idx"]:
            return
        self._close_active()
        self.shots[-1]["end_idx"] = idx - 1
        self.shot += 1
        self.shots.append({"id": self.shot, "start_idx": idx, "end_idx": None, "cam": None, "sig": None})

    def set_signature(self, sig: np.ndarray | None) -> None:
        s = self.shots[-1]
        if s["sig"] is None and sig is not None:
            s["sig"] = sig

    def _close_active(self) -> None:
        self.active = []

    # -- frames
    def add_frame(self, idx: int, rows: list[np.ndarray], frame=None, gray=None) -> None:
        cfg = self.cfg
        self.n_frames = max(self.n_frames, idx + 1)
        rows = [r for r in rows if self._ok(r)]
        if rows:
            self.face_frames += 1
        self.active = [t for t in self.active if idx - t.last <= cfg["max_gap"]]
        m = associate(self.active, rows, idx, cfg)
        todo: list[tuple[Tracklet, np.ndarray]] = []
        for r, k in zip(rows, m):
            if k is None:
                if r[14] < cfg["start_score"]:
                    continue
                tr = Tracklet(self._next, self.shot)
                self._next += 1
                self.tracklets.append(tr)
                self.active.append(tr)
            else:
                tr = self.active[k]
            tr.dets[idx] = r
            tr.last = idx
            if self.patch_fn is not None and gray is not None:
                p = self.patch_fn(gray, r)
                if p is not None:
                    tr.patches[idx] = p
            if frame is not None:
                sc = float(r[14]) * float(r[3]) * (0.4 + 0.6 * frontality(r))
                if tr.best is None or sc > tr.best[0]:
                    tr.best = (sc, idx, _crop_region(frame, r[:4]), _box_in_region(frame, r[:4]))
            if (tr.n % cfg["emb_every"] == 1 or len(tr.embs) < 2) and len(tr.embs) < cfg["emb_max"] and r[3] >= cfg["emb_min_px"]:
                todo.append((tr, r))
        if todo and self.embed_fn is not None and frame is not None:
            embs = self.embed_fn(frame, [r for _, r in todo])
            for (tr, r), e in zip(todo, embs):
                if e is None:
                    continue
                e = np.asarray(e, np.float32)
                if len(tr.embs) >= 2 and self._swapped(tr, e):                 # a dissolve / crossing: the box now holds somebody else -> new tracklet from here
                    tr = self._split_at(tr, idx, r)
                tr.embs.append((idx, e, emb_quality(r)))

    def _swapped(self, tr: Tracklet, e: np.ndarray) -> bool:
        m = np.mean([x for _, x, _ in tr.embs], 0)
        m = m / (np.linalg.norm(m) + 1e-9)
        return float(e @ m) < self.cfg["split_cos"]

    def _split_at(self, tr: Tracklet, idx: int, r: np.ndarray) -> Tracklet:
        new = Tracklet(self._next, tr.shot)
        self._next += 1
        tr.dets.pop(idx, None)
        tr.patches.pop(idx, None)
        tr.last = max(tr.dets) if tr.dets else tr.last
        new.dets[idx] = r
        new.last = idx
        if idx in tr.patches:
            new.patches[idx] = tr.patches.pop(idx)
        self.tracklets.append(new)
        self.active = [t for t in self.active if t is not tr] + [new]
        self.splits = getattr(self, "splits", 0) + 1
        return new

    def _ok(self, r) -> bool:
        cfg = self.cfg
        w, h = float(r[2]), float(r[3])
        if h < cfg["min_face_px"] or w < 0.5 * cfg["min_face_px"] or h <= 0:
            return False
        a = w / h
        return cfg["aspect"][0] <= a <= cfg["aspect"][1]

    # -- result
    def finish(self) -> list[Tracklet]:
        cfg = self.cfg
        self.shots[-1]["end_idx"] = max(self.n_frames - 1, self.shots[-1]["start_idx"])
        tls = [t for t in self.tracklets if t.n >= cfg["min_tracklet"]]
        # background junk: tiny next to the biggest face of the same shot (figurines, posters, reflections)
        by_shot: dict[int, list[Tracklet]] = {}
        for t in tls:
            by_shot.setdefault(t.shot, []).append(t)
        keep = []
        for sid, ts in by_shot.items():
            top = max(t.median_h() for t in ts)
            for t in ts:
                if t.median_h() < cfg["shot_rel_h"] * top and t.median_h() < cfg["shot_rel_h_px"]:
                    continue
                keep.append(t)
        for t in keep:
            t.finalize_embedding()
        keep.sort(key=lambda t: (min(t.dets), t.id))
        # shot signatures -> camera ids
        self._assign_cameras()
        return keep

    def _assign_cameras(self) -> None:
        cams: list[np.ndarray] = []
        for s in self.shots:
            sig = s.get("sig")
            if sig is None:
                continue
            for k, c in enumerate(cams):
                if _corr(sig, c) >= self.cfg["cam_sim"]:
                    s["cam"] = k
                    break
            else:
                cams.append(sig)
                s["cam"] = len(cams) - 1

    def cam_of_shot(self) -> dict[int, int]:
        return {s["id"]: s["cam"] for s in self.shots if s.get("cam") is not None}


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float32).ravel()
    b = b.astype(np.float32).ravel()
    a, b = a - a.mean(), b - b.mean()
    d = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / d) if d > 1e-6 else 0.0


def _crop_region(frame: np.ndarray, box, pad: float = 0.8) -> np.ndarray:
    x, y, w, h = [float(v) for v in box]
    cx, cy, s = x + w / 2, y + h / 2, max(w, h) * (1 + pad)
    x0, y0 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
    x1, y1 = int(min(frame.shape[1], cx + s / 2)), int(min(frame.shape[0], cy + s / 2))
    return frame[y0:y1, x0:x1].copy()


def _box_in_region(frame: np.ndarray, box, pad: float = 0.8) -> list[float]:
    x, y, w, h = [float(v) for v in box]
    cx, cy, s = x + w / 2, y + h / 2, max(w, h) * (1 + pad)
    x0, y0 = max(0, cx - s / 2), max(0, cy - s / 2)
    return [x - int(x0), y - int(y0), w, h]


# ------------------------------------------------------------------ decoding + models (the I/O half)
def decode_frames(src: Path, t0: float, dur: float, fps: float = FPS_A, w: int = DET_W, h: int = DET_H):
    """Yield (k, bgr frame w x h) decoded with ffmpeg (AV1 safe, any source fps)."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-ss", f"{t0:.3f}", "-t", f"{dur:.3f}", "-i", str(src), "-an",
           "-vf", f"fps={fps:g},scale={w}:{h}:flags=area", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=w * h * 3 * 4)
    size = w * h * 3
    k = 0
    try:
        while True:
            raw = p.stdout.read(size)
            if len(raw) < size:
                break
            yield k, np.frombuffer(raw, np.uint8).reshape(h, w, 3).copy()
            k += 1
    finally:
        try:
            p.stdout.close()
            p.kill()
        except Exception:  # noqa: BLE001
            pass


class ShotCutter:
    """PySceneDetect ContentDetector fed with consecutive frames (the stream of the clip, jump cuts included)."""

    def __init__(self, fps: float = FPS_A, threshold: float = CFG["cut_threshold"], min_scene_frames: int = CFG["min_scene_frames"]):
        from scenedetect.common import FrameTimecode
        from scenedetect.detectors import ContentDetector
        self._FT = FrameTimecode
        self.fps = fps
        self.det = ContentDetector(threshold=threshold, min_scene_len=min_scene_frames)

    def feed(self, idx: int, frame_bgr: np.ndarray) -> bool:
        import cv2
        small = cv2.resize(frame_bgr, (320, 180), interpolation=cv2.INTER_AREA)
        cuts = self.det.process_frame(self._FT(timecode=int(idx), fps=self.fps), small)
        return bool(cuts)                       # measured on a real clip: the detector reports a hard cut on the very frame it happens (score ~70 vs < 15 elsewhere)


def signature(frame_bgr: np.ndarray) -> np.ndarray:
    import cv2
    g = cv2.cvtColor(cv2.resize(frame_bgr, (64, 36), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(g, (5, 5), 0)


def detect_rows(det, frame_bgr: np.ndarray, cfg: dict) -> list[np.ndarray]:
    """SCRFD rows in the layout speaker_visual.mouth_patch expects: [x,y,w,h, le, re, nose, lm, rm (10), score]."""
    import cv2
    d = det.detect(frame_bgr, cfg["det_thresh"], (frame_bgr.shape[1], int(math.ceil(frame_bgr.shape[0] / 32) * 32)))
    rows = []
    for r in d:
        row = np.concatenate([r[:4], r[5:15], r[4:5]]).astype(np.float32)
        if row[14] < cfg["start_score"]:                      # weak detections must at least look like skin (YuNet-era check, softer threshold)
            x0, y0, x1, y1 = max(0, int(row[0])), max(0, int(row[1])), min(frame_bgr.shape[1], int(row[0] + row[2])), min(frame_bgr.shape[0], int(row[1] + row[3]))
            if x1 - x0 < 6 or y1 - y0 < 6:
                continue
            ycc = cv2.cvtColor(frame_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2YCrCb)
            if float((cv2.inRange(ycc, (0, 130, 74), (255, 177, 132)) > 0).mean()) < cfg["skin_min_weak"]:
                continue
        rows.append(row)
    return rows


def make_embed_fn(rec):
    from face_models import norm_crop

    def fn(frame, rows):
        crops = [norm_crop(frame, np.asarray(r[4:14], np.float32).reshape(5, 2)) for r in rows]
        return list(rec.embed_crops(crops))
    return fn


@dataclass
class FaceAnalysis:
    tracks: list            # speaker_visual._Track (boxes in the 960x540 work space, the legacy contract of _finish_faces)
    times: np.ndarray
    n_frames: int
    face_hits: int
    meta: dict
    scale_to_work: float = 0.75


def enabled() -> bool:
    """The v3 tracker needs the two model files, onnxruntime and scenedetect; anything missing = the caller uses the legacy YuNet path."""
    try:
        import importlib.util

        import face_models
        return face_models.available() and importlib.util.find_spec("onnxruntime") is not None and importlib.util.find_spec("scenedetect") is not None
    except Exception:  # noqa: BLE001
        return False


def analyze_clip_faces(source: Path, pieces: list[tuple[int, int]], start: float, fps_src: float, progress=lambda p, m="": None,
                       cfg: dict | None = None, detector=None, embedder=None) -> FaceAnalysis:
    """Run the per-shot tracker over the kept pieces of a clip. Returns tracks as speaker_visual._Track objects ready for speaker_visual._finish_faces."""
    import cv2
    import face_models as FM
    import speaker_visual as SV
    c = {**CFG, **(cfg or {})}
    det = detector or FM.detector()
    rec = embedder or FM.embedder()
    tb = TrackBuilder(c, make_embed_fn(rec), SV.mouth_patch)
    cutter = ShotCutter(FPS_A, c["cut_threshold"], c["min_scene_frames"])
    out_t: list[float] = []
    n = 0
    piece_off = 0
    for pi, (a, b) in enumerate(pieces):
        dur = (b - a) / fps_src
        if dur <= 0.05:
            piece_off += b - a
            continue
        for k, fr in decode_frames(source, start + a / fps_src, dur):
            if n >= c["max_frames"]:
                break
            idx = n
            n += 1
            out_t.append((piece_off + 2 * k) / fps_src)
            if idx > 0 and cutter.feed(idx, fr):
                tb.cut(idx)
            elif idx == 0:
                cutter.feed(0, fr)
            if tb.shots[-1]["sig"] is None and idx - tb.shots[-1]["start_idx"] >= 1:
                tb.set_signature(signature(fr))
            gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            tb.add_frame(idx, detect_rows(det, fr, c), fr, gray)
        piece_off += b - a
        progress(10 + 60 * (pi + 1) / max(1, len(pieces)), f"faces piece {pi + 1}/{len(pieces)} ({tb.shot + 1} shots)")
    tls = tb.finish()
    times = np.array(out_t, np.float32)
    return build_tracks(tb, tls, times, c)


def static_range(members: list, cfg: dict) -> float | None:
    """Largest (over the runs of >= 8 consecutive frames) range of the face centre, in face widths. None = no run long enough to tell.
    Real people drift by >= 0.1 face width within a second or two; a poster / figurine face stays within ~0.02."""
    best = None
    for m in members:
        idxs = sorted(m.dets)
        runs, cur = [], [idxs[0]]
        for a, b in zip(idxs, idxs[1:]):
            if b - a > 3:
                runs.append(cur)
                cur = []
            cur.append(b)
        runs.append(cur)
        for r in runs:
            if len(r) < 8:
                continue
            cx = np.array([m.dets[i][0] + m.dets[i][2] / 2 for i in r])
            cy = np.array([m.dets[i][1] + m.dets[i][3] / 2 for i in r])
            w = float(np.median([m.dets[i][2] for i in r]))
            v = max(float(np.ptp(cx)), float(np.ptp(cy))) / max(1e-6, w)
            best = v if best is None else max(best, v)
    return best


def build_tracks(tb: TrackBuilder, tls: list[Tracklet], times: np.ndarray, cfg: dict, scale: float = 0.75) -> FaceAnalysis:
    """Cluster the tracklets into persons and wrap each as a speaker_visual._Track (boxes scaled by `scale` into the 960x540 work space)."""
    import speaker_visual as SV
    cl = cluster_tracklets(tls, cfg, tb.cam_of_shot())
    frame_max: dict[int, float] = {}                              # biggest face height per analysed frame, over every cluster (for rel_h)
    for c in cl:
        for m in c.members:
            for idx, r in m.dets.items():
                frame_max[idx] = max(frame_max.get(idx, 0.0), float(r[3]))
    tracks = []
    for tid, c in enumerate(cl):
        tr = SV._Track(tid, c.members[0].shot)
        embs, best = [], None
        det_scores = []
        heights = []
        for m in c.members:
            for idx, r in m.dets.items():
                box = [float(r[0]) * scale, float(r[1]) * scale, float(r[2]) * scale, float(r[3]) * scale]
                tr.samples[idx] = {"box": box, "conf": float(r[14])}
                det_scores.append(float(r[14]))
                heights.append(float(r[3]))
            tr.patches.update(m.patches)
            embs += [e for _, e, _ in sorted(m.embs, key=lambda z: -z[2])[:6]]
            if m.best is not None and (best is None or m.best[0] > best[0]):
                best = m.best
        tr.emb = embs[:12]
        if best is not None:
            crop, box = best[2], best[3]
            tr.thumb_frame = (crop, list(box))
            tr.thumb_score = best[0]
        shots_seen = sorted({m.shot for m in c.members})
        idxs = sorted(tr.samples)
        n_vis = len(idxs)
        rel_h = float(np.median([float(r[3]) / max(1e-6, frame_max[i]) for m in c.members for i, r in m.dets.items()]))
        static = static_range(c.members, cfg)
        reasons = []
        if n_vis < cfg["solid_frames"]:
            reasons.append("short")
        if float(np.mean(det_scores)) < 0.5 and n_vis < 3 * cfg["solid_frames"]:
            reasons.append("weak")
        if static is not None and static <= cfg["static_range"] and rel_h < cfg["static_rel_h"]:
            reasons.append("static_small")                          # a face printed on a poster / a figurine: never moves, and is small next to the real people in the same frames
        tr.extra = {
            "shots": shots_seen, "n_shots": len(shots_seen), "n_tracklets": len(c.members),
            "mean_conf": round(float(np.mean(det_scores)), 3),
            "emb_quality": round(float(c.q), 3), "has_embedding": c.emb is not None,
            "rel_h": round(rel_h, 2), "static_range": None if static is None else round(static, 3),
            "minor": bool(reasons), "minor_reason": reasons,
        }
        tr._emb_vec = c.emb
        tracks.append(tr)
    meta = {"engine": cfg.get("detector"), "version": 3, "n_frames": tb.n_frames, "n_shots": len(tb.shots),
            "shots": [{"id": s["id"], "start_idx": s["start_idx"], "end_idx": s["end_idx"], "cam": s.get("cam")} for s in tb.shots],
            "n_tracklets": len(tls), "merge_thr": cfg["merge_thr"], "merge_thr_weak": cfg["merge_thr_weak"]}
    return FaceAnalysis(tracks, times, tb.n_frames, tb.face_frames, meta, scale)
