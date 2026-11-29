"""
download_models.py - fetch the face models into ./models (or $ATT_MODEL_DIR) and verify them.

    python download_models.py

Files and licenses (OpenCV Model Zoo, https://github.com/opencv/opencv_zoo):
  face_detection_yunet_2026may.onnx    YuNet  - MIT License         (~230 KB)
  face_recognition_sface_2021dec.onnx  SFace  - Apache License 2.0  (~37 MB)

Offline machines: download the two files elsewhere, copy them into ./models, and run this
script once - it only checks the SHA-256 hashes when the files are already present.
"""
import logging

from face_engine import MODEL_FILES, ensure_models

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    d = ensure_models()
    for name in MODEL_FILES:
        print(f"OK  {d / name}")
