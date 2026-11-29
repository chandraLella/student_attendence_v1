"""
face_engine.py - shared detection / alignment / recognition / quality utilities.

Models (both permissively licensed, from the OpenCV Model Zoo, run with ONNX Runtime):
  * Detection  : YuNet (face_detection_yunet_2026may.onnx, MIT)  -> box + 5 landmarks
  * Recognition: SFace (face_recognition_sface_2021dec.onnx, Apache-2.0, MobileFaceNet)
                 -> 128-d embedding
No InsightFace code or weights are used. Model files live in ./models (override with
ATT_MODEL_DIR) and are downloaded + SHA-256 verified on first use (see download_models.py).
"""
from __future__ import annotations

import hashlib
import logging
import os
import threading
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

try:  # iPhone photos are often HEIC
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:
    pass

log = logging.getLogger("face_engine")

VIEWS = ("front", "left45", "right45")


# ----------------------------------------------------------------------------- I/O
def load_image(path: str, max_side: int | None = None) -> np.ndarray:
    """Load jpg/png/webp/heic as BGR. Applies EXIF rotation - phone photos are often
    stored sideways with a rotation flag, and an un-rotated face is a common cause of
    'no face detected'."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        if max_side and max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.LANCZOS)
        arr = np.asarray(im)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def save_jpg(path: str, img: np.ndarray, quality: int = 92) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return path


def crop_with_margin(img: np.ndarray, bbox, margin: float = 0.3) -> np.ndarray:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = bbox[:4]
    bw, bh = x2 - x1, y2 - y1
    x1 = int(max(0, x1 - margin * bw)); y1 = int(max(0, y1 - margin * bh))
    x2 = int(min(w, x2 + margin * bw)); y2 = int(min(h, y2 + margin * bh))
    return img[y1:y2, x1:x2].copy()


# ------------------------------------------------------------------------- quality
def blur_score(aligned: np.ndarray) -> float:
    """Variance of Laplacian on the 112x112 aligned crop. Because every face is resampled
    to the same size, this captures both motion/focus blur AND low resolution (a 20px face
    upsampled to 112px is smooth -> low score)."""
    gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def yaw_ratio(kps: np.ndarray) -> float:
    """Heuristic yaw from 5 landmarks: horizontal nose offset from eye midpoint, divided by
    eye distance. ~0 frontal, ~0.3-0.5 at 45 deg, >0.8 near profile (rough, uncalibrated)."""
    le, re, nose = kps[0], kps[1], kps[2]
    eye_dist = max(np.linalg.norm(re - le), 1.0)
    return float(abs(nose[0] - (le[0] + re[0]) / 2.0) / eye_dist)


def head_pose(kps: np.ndarray) -> tuple[float, float, float]:
    """(signed_yaw, pitch_ratio, roll_deg) from 5 landmarks in the *unmirrored* camera frame.
    signed_yaw: nose offset from the eye midpoint / eye distance; < 0 = nose towards image-left
                (the person turned to their right, left cheek towards camera), > 0 = the opposite.
    pitch_ratio: (nose_y - eye_y) / (mouth_y - eye_y); ~0.55 level, lower = chin up, higher = chin down.
    roll_deg: tilt of the eye line."""
    le, re, nose, lm, rm = kps
    eye_dist = max(float(np.linalg.norm(re - le)), 1.0)
    yaw = float((nose[0] - (le[0] + re[0]) / 2.0) / eye_dist)
    ey, my = (le[1] + re[1]) / 2.0, (lm[1] + rm[1]) / 2.0
    pitch = float((nose[1] - ey) / max(my - ey, 1.0))
    roll = float(np.degrees(np.arctan2(re[1] - le[1], re[0] - le[0])))
    return yaw, pitch, roll


@dataclass
class QualityConfig:
    min_face_px: int = 24        # min(bbox w, h) in original pixels
    min_blur: float = 25.0       # Laplacian variance on aligned crop
    min_det_score: float = 0.5
    max_yaw: float = 0.9         # yaw_ratio above this ~ profile face
    min_feat_norm: float = 0.0   # raw embedding norm (low norm ~ low quality); 0 = disabled


@dataclass(eq=False)
class Face:
    bbox: np.ndarray
    score: float
    kps: np.ndarray
    aligned: np.ndarray | None = None
    embedding: np.ndarray | None = None
    feat_norm: float = 0.0
    face_px: int = 0
    blur: float = 0.0
    yaw: float = 0.0
    reject_reasons: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.reject_reasons


def assess(face: Face, q: QualityConfig) -> None:
    r = face.reject_reasons
    if face.face_px < q.min_face_px: r.append(f"small({face.face_px}px)")
    if face.blur < q.min_blur: r.append(f"blurry({face.blur:.0f})")
    if face.score < q.min_det_score: r.append(f"low_det({face.score:.2f})")
    if face.yaw > q.max_yaw: r.append(f"profile({face.yaw:.2f})")
    if q.min_feat_norm and face.feat_norm < q.min_feat_norm:
        r.append(f"low_norm({face.feat_norm:.1f})")


# ----------------------------------------------------------------------------- NMS
def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.4) -> list[int]:
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]; keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]]); yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]]); yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thr]
    return keep


# --------------------------------------------------------------------------- models
MODEL_NAME = "yunet_sface"
# Enrollment photos are sharp, classroom faces are ~25-60 px. Each enroll view also gets
# templates made from a copy shrunk to these face widths, so the gallery contains what a
# back-row face actually looks like (benchmark: top-1 0.979 -> 0.992 on real class photos).
ENROLL_LOWRES = (32, 48)
MODEL_DIR = Path(os.environ.get("ATT_MODEL_DIR", Path(__file__).resolve().parent / "models"))
_ZOO = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models"
MODEL_FILES = {   # name -> (url, sha256). Pinned hashes: a changed file is refused, not loaded.
    "face_detection_yunet_2026may.onnx": (
        f"{_ZOO}/face_detection_yunet/face_detection_yunet_2026may.onnx",
        "ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0"),
    "face_recognition_sface_2021dec.onnx": (
        f"{_ZOO}/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"),
}
_dl_lock = threading.Lock()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_models(model_dir: Path | str = MODEL_DIR, download: bool = True) -> Path:
    """Make sure every model file exists with the pinned hash; download missing ones."""
    model_dir = Path(model_dir).expanduser()
    with _dl_lock:
        model_dir.mkdir(parents=True, exist_ok=True)
        for name, (url, sha) in MODEL_FILES.items():
            path = model_dir / name
            if path.exists() and _sha256(path) == sha:
                continue
            if not download:
                raise FileNotFoundError(f"Missing/corrupt model {path}. Run: python download_models.py")
            log.info("Downloading %s", name)
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(url, tmp)
            got = _sha256(tmp)
            if got != sha:
                tmp.unlink(missing_ok=True)
                raise RuntimeError(f"Checksum mismatch for {name}: got {got}, expected {sha}")
            tmp.replace(path)
    return model_dir


def _session(path: Path, use_gpu: bool) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.log_severity_level = 3          # silence harmless 'initializer in graph inputs' warnings
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    avail = ort.get_available_providers()
    providers = (["CUDAExecutionProvider"] if use_gpu and "CUDAExecutionProvider" in avail else []) \
        + ["CPUExecutionProvider"]
    if use_gpu and providers[0] != "CUDAExecutionProvider":
        log.warning("GPU requested but onnxruntime has no CUDA provider; using CPU")
    return ort.InferenceSession(str(path), so, providers=providers)


class YuNet:
    """YuNet face detector on ONNX Runtime. Re-implements cv2.FaceDetectorYN post-processing
    (verified identical boxes/landmarks), so it does not depend on the OpenCV version."""

    def __init__(self, path: Path, use_gpu: bool = False, det_thresh: float = 0.5,
                 nms_thresh: float = 0.3):
        self.sess = _session(path, use_gpu)
        self.out_names = [o.name for o in self.sess.get_outputs()]
        self.det_thresh, self.nms_thresh = det_thresh, nms_thresh

    def _run(self, img: np.ndarray, thresh: float):
        H, W = img.shape[:2]
        ph, pw = (H + 31) // 32 * 32, (W + 31) // 32 * 32
        pad = np.zeros((ph, pw, 3), np.uint8)
        pad[:H, :W] = img
        blob = pad.transpose(2, 0, 1)[None].astype(np.float32)          # BGR, 0..255
        out = dict(zip(self.out_names, self.sess.run(self.out_names, {"input": blob})))
        boxes, kpss = [], []
        for st in (8, 16, 32):
            cols = pw // st
            sc = np.sqrt(np.clip(out[f"cls_{st}"][0, :, 0], 0, 1) * np.clip(out[f"obj_{st}"][0, :, 0], 0, 1))
            idx = np.nonzero(sc >= thresh)[0]
            if not len(idx):
                continue
            r = (idx // cols).astype(np.float32)
            c = (idx % cols).astype(np.float32)
            bb = out[f"bbox_{st}"][0, idx]
            cx, cy = (c + bb[:, 0]) * st, (r + bb[:, 1]) * st
            w, h = np.exp(bb[:, 2]) * st, np.exp(bb[:, 3]) * st
            boxes.append(np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, sc[idx]], 1))
            k = out[f"kps_{st}"][0, idx].reshape(-1, 5, 2).copy()
            k[:, :, 0] = (k[:, :, 0] + c[:, None]) * st
            k[:, :, 1] = (k[:, :, 1] + r[:, None]) * st
            kpss.append(k)
        if not boxes:
            return np.zeros((0, 5), np.float32), np.zeros((0, 5, 2), np.float32)
        boxes, kpss = np.concatenate(boxes), np.concatenate(kpss)
        keep = nms(boxes[:, :4], boxes[:, 4], self.nms_thresh)
        return boxes[keep].astype(np.float32), kpss[keep].astype(np.float32)

    def detect(self, img: np.ndarray, input_size=(640, 640), max_num: int = 0, thresh=None):
        """Same contract as InsightFace SCRFD.detect: the image is resized (keeping aspect
        ratio) to fit input_size, results are returned in original-image pixels."""
        H, W = img.shape[:2]
        scale = min(input_size[0] / W, input_size[1] / H)
        work = img if abs(scale - 1) < 1e-3 else cv2.resize(
            img, (max(32, int(round(W * scale))), max(32, int(round(H * scale)))),
            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        sx, sy = W / work.shape[1], H / work.shape[0]
        boxes, kps = self._run(work, self.det_thresh if thresh is None else thresh)
        boxes[:, [0, 2]] *= sx; boxes[:, [1, 3]] *= sy
        kps[:, :, 0] *= sx; kps[:, :, 1] *= sy
        if max_num and len(boxes) > max_num:
            order = boxes[:, 4].argsort()[::-1][:max_num]
            boxes, kps = boxes[order], kps[order]
        return boxes, kps


class SFace:
    """SFace (MobileFaceNet) recognizer on ONNX Runtime. Input: 112x112 aligned BGR crop.
    Preprocessing matches cv2.FaceRecognizerSF (RGB, 0..255) - verified cosine 1.000."""
    dim = 128

    def __init__(self, path: Path, use_gpu: bool = False):
        self.sess = _session(path, use_gpu)
        self.inp = self.sess.get_inputs()[0].name

    def get_feat(self, imgs: list[np.ndarray]) -> np.ndarray:
        if not imgs:
            return np.zeros((0, self.dim), np.float32)
        x = np.stack([a[:, :, ::-1] for a in imgs]).transpose(0, 3, 1, 2).astype(np.float32)
        # exported graph has a fixed batch of 1
        return np.concatenate([self.sess.run(None, {self.inp: x[i:i + 1]})[0] for i in range(len(x))])


EMBED_DIM = SFace.dim

ARCFACE_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                        [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)


def _similarity(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares similarity transform (Umeyama), same as skimage/OpenCV alignCrop."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s, d = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(d.T @ s / len(src))
    D = np.eye(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[1, 1] = -1
    R = U @ D @ Vt
    c = np.trace(np.diag(S) @ D) / ((s ** 2).sum() / len(src))
    M = np.zeros((2, 3), np.float32)
    M[:, :2] = c * R
    M[:, 2] = mu_d - c * R @ mu_s
    return M


def norm_crop(img: np.ndarray, kps: np.ndarray, size: int = 112) -> np.ndarray:
    return cv2.warpAffine(img, _similarity(kps.astype(np.float32), ARCFACE_DST), (size, size),
                          borderValue=0.0)


# --------------------------------------------------------------------------- engine
class FaceEngine:
    def __init__(self, model_pack: str = MODEL_NAME, det_size: int = 640,
                 det_thresh: float = 0.5, use_gpu: bool = False,
                 model_root: str | Path = MODEL_DIR):
        if model_pack not in (MODEL_NAME, "default"):
            raise ValueError(
                f"Embeddings/config refer to face model '{model_pack}', but this build only ships "
                f"'{MODEL_NAME}' (YuNet + SFace). Re-run enrollment so embeddings come from the "
                f"current model (web app: python -m webapp.reembed).")
        mdir = ensure_models(model_root)
        self.det = YuNet(mdir / "face_detection_yunet_2026may.onnx", use_gpu, det_thresh)
        self.rec = SFace(mdir / "face_recognition_sface_2021dec.onnx", use_gpu)
        self.dim = self.rec.dim
        self.det_size = det_size
        self.model_pack = MODEL_NAME
        log.info("Loaded %s (det_size=%d, providers=%s)", MODEL_NAME, det_size,
                 self.rec.sess.get_providers())

    # -- detection -----------------------------------------------------------------
    def _detect_once(self, img, size):
        size = int(round(size / 32) * 32)
        return self.det.detect(img, input_size=(size, size), max_num=0)

    def detect(self, img: np.ndarray, det_size: int | None = None, tiles: int = 1,
               tile_overlap: float = 0.25) -> list[Face]:
        """Full-image pass + optional tiles x tiles overlapping grid pass, merged by NMS.
        Root cause it fixes: SCRFD resizes the whole photo to det_size, so a 40px face
        in a 4000px class photo shrinks to ~13px at 1280 and gets missed. Tiles keep
        each crop closer to native resolution."""
        size = det_size or self.det_size
        all_b, all_k = [], []
        b, k = self._detect_once(img, size)
        all_b.append(b); all_k.append(k)

        if tiles > 1:
            H, W = img.shape[:2]
            th = int(min(H, H / tiles * (1 + tile_overlap)))
            tw = int(min(W, W / tiles * (1 + tile_overlap)))
            ys = np.linspace(0, H - th, tiles).astype(int)
            xs = np.linspace(0, W - tw, tiles).astype(int)
            for y0 in ys:
                for x0 in xs:
                    tb, tk = self._detect_once(img[y0:y0 + th, x0:x0 + tw], size)
                    if not len(tb):
                        continue
                    # drop faces cut by an *inner* tile border (partial faces)
                    m = np.ones(len(tb), bool)
                    if x0 > 0: m &= tb[:, 0] > 2
                    if y0 > 0: m &= tb[:, 1] > 2
                    if x0 + tw < W: m &= tb[:, 2] < tw - 2
                    if y0 + th < H: m &= tb[:, 3] < th - 2
                    tb, tk = tb[m].copy(), tk[m].copy()
                    tb[:, [0, 2]] += x0; tb[:, [1, 3]] += y0
                    tk[:, :, 0] += x0; tk[:, :, 1] += y0
                    all_b.append(tb); all_k.append(tk)

        boxes = np.concatenate(all_b) if all_b else np.zeros((0, 5))
        kpss = np.concatenate(all_k) if all_k else np.zeros((0, 5, 2))
        if not len(boxes):
            return []
        keep = nms(boxes[:, :4], boxes[:, 4]) if tiles > 1 else range(len(boxes))
        faces = []
        for i in keep:
            bb = boxes[i]
            faces.append(Face(bbox=bb[:4].astype(np.float32), score=float(bb[4]),
                              kps=kpss[i].astype(np.float32),
                              face_px=int(min(bb[2] - bb[0], bb[3] - bb[1]))))
        return faces

    # -- alignment + quality ---------------------------------------------------------
    def align(self, img: np.ndarray, faces: list[Face]) -> None:
        for f in faces:
            f.aligned = norm_crop(img, f.kps)
            f.blur = blur_score(f.aligned)
            f.yaw = yaw_ratio(f.kps)

    # -- recognition -----------------------------------------------------------------
    def embed(self, faces: list[Face], flip_tta: bool = True, batch: int = 64) -> None:
        """Batch SFace. flip_tta averages the embedding of the crop and its mirror,
        which makes side faces more stable (a 45-deg-left face looks like 45-deg-right)."""
        todo = [f for f in faces if f.aligned is not None]
        for s in range(0, len(todo), batch):
            chunk = todo[s:s + batch]
            imgs = [f.aligned for f in chunk]
            if flip_tta:
                imgs += [cv2.flip(a, 1) for a in imgs]
            feats = self.rec.get_feat(imgs)
            n = len(chunk)
            raw = feats[:n] + feats[n:] if flip_tta else feats
            norms = np.linalg.norm(feats[:n], axis=1)
            emb = raw / np.linalg.norm(raw, axis=1, keepdims=True)
            for f, e, nm in zip(chunk, emb, norms):
                f.embedding = e.astype(np.float32)
                f.feat_norm = float(nm)


    def enroll_templates(self, face: Face, flip_tta: bool = True) -> np.ndarray:
        """(1 + len(ENROLL_LOWRES), dim): row 0 = the face's own embedding (call embed first),
        then one template per simulated low resolution of the same aligned crop."""
        rows = [face.embedding]
        if face.aligned is not None and ENROLL_LOWRES:
            lows = [cv2.resize(cv2.resize(face.aligned, (px, px), interpolation=cv2.INTER_AREA),
                               (112, 112), interpolation=cv2.INTER_LINEAR) for px in ENROLL_LOWRES]
            tmp = [Face(bbox=face.bbox, score=face.score, kps=face.kps, aligned=a) for a in lows]
            self.embed(tmp, flip_tta=flip_tta)
            rows += [t.embedding for t in tmp]
        return np.stack(rows).astype(np.float32)


# ------------------------------------------------------------------------ excel util
def make_thumb(src: str | np.ndarray, dst: str, max_px: int = 110) -> str:
    img = load_image(src) if isinstance(src, str) else src
    h, w = img.shape[:2]
    s = max_px / max(h, w)
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return save_jpg(dst, img, 85)


def write_sheet(ws, headers, rows, image_cols=(), row_height=88, col_width=16):
    """Write a table; columns listed in image_cols hold a thumbnail path that is
    embedded as a picture instead of text."""
    from openpyxl.drawing.image import Image as XLImage
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    ws.append(headers)
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="305496")
        c.alignment = Alignment(wrap_text=True, vertical="center")
    img_idx = {headers.index(h) for h in image_cols}
    for r, row in enumerate(rows, start=2):
        for ci, val in enumerate(row):
            letter = get_column_letter(ci + 1)
            if ci in img_idx:
                if val and os.path.exists(val):
                    ws.add_image(XLImage(val), f"{letter}{r}")
                continue
            ws[f"{letter}{r}"] = val
            ws[f"{letter}{r}"].alignment = Alignment(vertical="center", wrap_text=True)
        if img_idx:
            ws.row_dimensions[r].height = row_height
    for ci, h in enumerate(headers):
        ws.column_dimensions[get_column_letter(ci + 1)].width = 17 if ci in img_idx else col_width
    ws.freeze_panes = "A2"
