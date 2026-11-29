# Third-party software and models

This product includes the following third-party components. Their license texts are in this
folder or at the linked source. The product's own code is separate from these components.

## Face models (shipped in `models/`, not modified)
| Component | File | License | Copyright / source |
|---|---|---|---|
| YuNet face detector | `face_detection_yunet_2026may.onnx` | MIT - `YuNet-MIT.txt` | Copyright (c) 2020 Shiqi Yu. https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet |
| SFace face recognizer | `face_recognition_sface_2021dec.onnx` | Apache-2.0 - `SFace-Apache-2.0.txt` | OpenCV Model Zoo. https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface |

The model files are used unmodified (verified by SHA-256 in `face_engine.py`).

## Python packages (backend)
| Package | License | Source |
|---|---|---|
| onnxruntime | MIT | https://onnxruntime.ai |
| opencv-python-headless | Apache-2.0 (OpenCV), plus bundled third-party libs listed in its wheel | https://github.com/opencv/opencv-python |
| numpy | BSD-3-Clause (with bundled 0BSD, MIT, Zlib, CC0-1.0 parts) | https://numpy.org |
| scipy | BSD-3-Clause | https://scipy.org |
| pandas | BSD-3-Clause | https://pandas.pydata.org |
| openpyxl | MIT | https://openpyxl.readthedocs.io |
| Pillow | MIT-CMU | https://python-pillow.org |
| gdown | MIT | https://github.com/wkentaro/gdown |
| requests | Apache-2.0 | https://github.com/psf/requests |
| tqdm | MPL-2.0 AND MIT | https://tqdm.github.io |
| fastapi | MIT | https://github.com/fastapi/fastapi |
| uvicorn | BSD-3-Clause | https://uvicorn.dev |
| python-multipart | Apache-2.0 | https://github.com/Kludex/python-multipart |
| itsdangerous | BSD-3-Clause | https://github.com/pallets/itsdangerous |

## JavaScript packages (frontend, bundled into the built app)
| Package | License |
|---|---|
| react, react-dom | MIT |
| react-router-dom | MIT |

Regenerate the dependency tables before each release:
    pip install pip-licenses && pip-licenses --format=markdown --with-urls
    cd frontend && npx license-checker --production --summary
