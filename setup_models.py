"""Optional face models that make the crop follow the person who is speaking.  The app works without them (detection only).

  python setup_models.py                 SFace, 37 MB, Apache-2.0 (OpenCV Zoo)
  python setup_models.py --align         tighter word timing for Indonesian captions, 1.26 GB, Apache-2.0 (needs: pip install whisperx)
  python setup_models.py --insightface   more accurate, 280 MB, free for NON-COMMERCIAL research use only (see the InsightFace licence)
"""
import argparse
import os
import sys
import urllib.request
from pathlib import Path

MODELS = Path(__file__).resolve().parent / "clipper" / "assets" / "models"
SFACE = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--insightface", action="store_true")
    ap.add_argument("--align", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, str(MODELS.parent.parent))
    dst = MODELS / "sface.onnx"
    if not dst.is_file():
        tmp = dst.with_suffix(".part")
        print("mengunduh SFace...")
        urllib.request.urlretrieve(SFACE, tmp)
        if tmp.stat().st_size < 30_000_000:
            tmp.unlink()
            print("Unduhan tidak lengkap.")
            return 1
        os.replace(tmp, dst)
    print("SFace siap")
    if a.align:
        import caption_asr
        print("model perapat kata:", "siap" if caption_asr.ensure_safetensors() else "gagal")
    if a.insightface:
        import face_models
        face_models.download()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
