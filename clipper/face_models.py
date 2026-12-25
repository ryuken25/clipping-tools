"""face_models: InsightFace SCRFD (detector, 5 landmarks) + ArcFace (w600k_r50 embedding) run straight on onnxruntime, no `insightface` package.

Why not `pip install insightface`: the package ships only as an sdist with a Cython extension (needs MSVC on Windows) and drags in half of scikit-image / albumentations.
The two ONNX files of the public `buffalo_l` pack (det_10g.onnx = SCRFD-10GF, w600k_r50.onnx = ArcFace R50 trained on WebFace600K) are all that is needed, and the
pre/post-processing is ~80 lines (distance2bbox / distance2kps / NMS / similarity-transform alignment), copied in behaviour from insightface/model_zoo/scrfd.py + face_align.py.

    detector() / embedder()                    cached singletons (CUDA when onnxruntime has it, else CPU)
    available()                                True when both model files exist
    Scrfd.detect(bgr, thresh, det_size)        -> [[x, y, w, h, score, k0x, k0y, ... k4x, k4y]]   boxes + 5 landmarks in the pixels of `bgr`
    ArcFace.embed_aligned(bgr, kps5)           -> unit vector (512,)    (kps5 = 5x2 landmarks; image-left eye first, as SCRFD / YuNet return them)
Model files: assets\\models\\insightface\\{det_10g,w600k_r50}.onnx   (download: github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip, 280 MB;
`python face_models.py --download` fetches and extracts the two files).  If they are missing the callers fall back to OpenCV YuNet + SFace (speaker_visual.py).
"""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / "assets" / "models" / "insightface"
DET_PATH = MODEL_DIR / "det_10g.onnx"
REC_PATH = MODEL_DIR / "w600k_r50.onnx"
PACK_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"

# ArcFace 112x112 template (insightface.utils.face_align.arcface_dst)
ARCFACE_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)
_lock = threading.Lock()
_cache: dict = {}


def available() -> bool:
    return DET_PATH.is_file() and REC_PATH.is_file()


def _prepare_cuda() -> None:
    """onnxruntime-gpu 1.2x needs cuDNN 9 / CUDA 12 DLLs on the search path; this machine only has them inside torch/lib (torch 2.5.1+cu121).
    Importing torch first and putting its lib dir on PATH / the DLL search path makes the CUDA provider load (measured: otherwise 'cudnn64_9.dll missing', CPU only)."""
    if _cache.get("cuda_prepared"):
        return
    _cache["cuda_prepared"] = True
    import os
    try:
        import torch
        tl = os.path.join(os.path.dirname(torch.__file__), "lib")
        if os.path.isdir(tl):
            os.environ["PATH"] = tl + os.pathsep + os.environ.get("PATH", "")
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(tl)
    except Exception:  # noqa: BLE001 - no torch: the CUDA provider may still work from nvidia-* wheels, else CPU
        pass


def providers() -> list:
    _prepare_cuda()
    import onnxruntime as ort
    have = ort.get_available_providers()
    out = []
    if "CUDAExecutionProvider" in have:
        out.append(("CUDAExecutionProvider", {"device_id": 0, "arena_extend_strategy": "kSameAsRequested"}))
    out.append("CPUExecutionProvider")
    return out


def _session(path: Path):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    return ort.InferenceSession(str(path), sess_options=so, providers=providers())


def _distance2bbox(points, distance):
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    return np.stack([x1, y1, x2, y2], axis=-1)


def _distance2kps(points, distance):
    preds = []
    for i in range(0, distance.shape[1], 2):
        preds.append(points[:, i % 2] + distance[:, i])
        preds.append(points[:, i % 2 + 1] + distance[:, i + 1])
    return np.stack(preds, axis=-1)


def _nms(dets: np.ndarray, thresh: float) -> list[int]:
    x1, y1, x2, y2, scores = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1 + 1) * np.maximum(0.0, yy2 - yy1 + 1)
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[np.where(ovr <= thresh)[0] + 1]
    return keep


class Scrfd:
    STRIDES = (8, 16, 32)
    ANCHORS = 2

    def __init__(self, path: Path = DET_PATH):
        self.sess = _session(path)
        self.input_name = self.sess.get_inputs()[0].name
        self.out_names = [o.name for o in self.sess.get_outputs()]
        self._anchor_cache: dict = {}

    def _anchors(self, h: int, w: int, stride: int) -> np.ndarray:
        key = (h, w, stride)
        a = self._anchor_cache.get(key)
        if a is None:
            c = np.stack(np.mgrid[:h, :w][::-1], axis=-1).astype(np.float32)
            c = (c * stride).reshape((-1, 2))
            a = np.stack([c] * self.ANCHORS, axis=1).reshape((-1, 2))
            self._anchor_cache[key] = a
        return a

    def detect(self, bgr: np.ndarray, thresh: float = 0.3, det_size: tuple[int, int] | None = None, nms: float = 0.4) -> np.ndarray:
        """Rows [x, y, w, h, score, 10 landmark coords] in the pixels of `bgr`. det_size = network input (w, h), multiples of 32; the image is resized to fit
        (aspect kept) and padded bottom / right. Default = the image size rounded UP to 32."""
        import cv2
        H, W = bgr.shape[:2]
        if det_size is None:
            det_size = (int(np.ceil(W / 32) * 32), int(np.ceil(H / 32) * 32))
        iw, ih = det_size
        im_ratio, model_ratio = H / W, ih / iw
        if im_ratio > model_ratio:
            nh, nw = ih, int(ih / im_ratio)
        else:
            nw, nh = iw, int(iw * im_ratio)
        scale = nh / H
        det_img = np.zeros((ih, iw, 3), np.uint8)
        det_img[:nh, :nw] = cv2.resize(bgr, (nw, nh)) if (nw, nh) != (W, H) else bgr
        blob = cv2.dnn.blobFromImage(det_img, 1.0 / 128, (iw, ih), (127.5, 127.5, 127.5), swapRB=True)
        outs = self.sess.run(self.out_names, {self.input_name: blob})
        scores_l, boxes_l, kps_l = [], [], []
        fmc = len(self.STRIDES)
        for idx, stride in enumerate(self.STRIDES):
            sc = outs[idx].reshape(-1)
            bb = outs[idx + fmc].reshape(-1, 4) * stride
            kp = outs[idx + fmc * 2].reshape(-1, 10) * stride
            anchors = self._anchors(ih // stride, iw // stride, stride)
            pos = np.where(sc >= thresh)[0]
            if not len(pos):
                continue
            scores_l.append(sc[pos])
            boxes_l.append(_distance2bbox(anchors, bb)[pos])
            kps_l.append(_distance2kps(anchors, kp)[pos])
        if not scores_l:
            return np.zeros((0, 15), np.float32)
        scores = np.concatenate(scores_l)
        boxes = np.concatenate(boxes_l) / scale
        kps = np.concatenate(kps_l) / scale
        dets = np.hstack([boxes, scores[:, None]]).astype(np.float32)
        keep = _nms(dets, nms)
        dets, kps = dets[keep], kps[keep]
        out = np.zeros((len(keep), 15), np.float32)
        out[:, 0] = dets[:, 0]
        out[:, 1] = dets[:, 1]
        out[:, 2] = dets[:, 2] - dets[:, 0]
        out[:, 3] = dets[:, 3] - dets[:, 1]
        out[:, 4] = dets[:, 4]
        out[:, 5:] = kps
        return out


def estimate_norm(kps5: np.ndarray, size: int = 112) -> np.ndarray:
    """2x3 similarity transform that maps the 5 landmarks to the ArcFace template (least squares, like skimage SimilarityTransform)."""
    import cv2
    m, _ = cv2.estimateAffinePartial2D(np.asarray(kps5, np.float32).reshape(5, 2), ARCFACE_DST * (size / 112.0), method=cv2.LMEDS)
    if m is None:
        m = cv2.getAffineTransform(np.asarray(kps5, np.float32).reshape(5, 2)[:3], (ARCFACE_DST * (size / 112.0))[:3])
    return m


def norm_crop(bgr: np.ndarray, kps5: np.ndarray, size: int = 112) -> np.ndarray:
    import cv2
    return cv2.warpAffine(bgr, estimate_norm(kps5, size), (size, size), borderValue=0.0)


class ArcFace:
    def __init__(self, path: Path = REC_PATH):
        self.sess = _session(path)
        self.input_name = self.sess.get_inputs()[0].name

    def embed_crops(self, crops: list[np.ndarray]) -> np.ndarray:
        """Aligned 112x112 BGR crops -> (n, 512) unit vectors."""
        import cv2
        if not crops:
            return np.zeros((0, 512), np.float32)
        blob = cv2.dnn.blobFromImages(crops, 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
        try:
            out = self.sess.run(None, {self.input_name: blob})[0]
        except Exception:  # noqa: BLE001 - a fixed batch-1 export: one by one
            out = np.concatenate([self.sess.run(None, {self.input_name: blob[i:i + 1]})[0] for i in range(len(blob))])
        out = np.asarray(out, np.float32)
        return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)

    def embed_aligned(self, bgr: np.ndarray, kps5: np.ndarray) -> np.ndarray:
        return self.embed_crops([norm_crop(bgr, kps5)])[0]


def detector() -> Scrfd:
    with _lock:
        if "det" not in _cache:
            _cache["det"] = Scrfd()
        return _cache["det"]


def embedder() -> ArcFace:
    with _lock:
        if "rec" not in _cache:
            _cache["rec"] = ArcFace()
        return _cache["rec"]


def download(dest: Path = MODEL_DIR) -> None:
    """Fetch buffalo_l.zip (280 MB) and keep only the two models used here."""
    import io
    import urllib.request
    import zipfile
    dest.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(PACK_URL, timeout=120) as r:                      # noqa: S310 - fixed https URL
        data = r.read()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for n in ("det_10g.onnx", "w600k_r50.onnx"):
            z.extract(n, str(dest))


if __name__ == "__main__":
    import sys
    if "--download" in sys.argv:
        download()
    print("models available:", available(), "| providers:", [p if isinstance(p, str) else p[0] for p in providers()])
