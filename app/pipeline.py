"""
Face pipeline: detect (YuNet) → quality gate → 5-point ArcFace alignment + 512-d template (AuraFace)
→ passive PAD (MiniFASNet).
AuraFace v1 (fal, Apache-2.0, ResNet100 / ArcFace loss) replaced SFace (2021, 128-d): it is far more
robust to glasses, pose and lighting. Templates of the two models are not comparable.

All models are licence-clean (MIT / Apache-2.0, see docs/biometrics/models.md) and run on CPU.
"""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field

import cv2
import numpy as np
import onnxruntime as ort

MODEL_VERSION = "yunet2023mar+auraface-v1+minifasnet-v2v1se/1"
TEMPLATE_DIM = 512
RECOGNIZER_FILE = "auraface/model.onnx"  # weights stored as fp16, computed in fp32 (convert/auraface_fp16_weights.py)
# ArcFace reference landmarks for a 112x112 crop: image-left eye, image-right eye, nose, mouth corners.
# YuNet returns its 5 points in the same order.
ARCFACE_DST = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32
)

# Quality thresholds (tuned conservatively; recalibrate in Task 11)
MIN_FACE_PX = int(os.getenv("FACE_MIN_SIZE_PX", "80"))          # shorter side of the face box
MIN_SHARPNESS = float(os.getenv("FACE_MIN_SHARPNESS", "40"))    # variance of Laplacian on the aligned crop
MAX_YAW_RATIO = float(os.getenv("FACE_MAX_YAW_RATIO", "0.35"))  # |nose offset| / eye distance
MIN_DET_SCORE = float(os.getenv("FACE_MIN_DET_SCORE", "0.80"))
PAD_REAL_THRESHOLD = float(os.getenv("FACE_PAD_REAL_THRESHOLD", "0.60"))

PAD_MODELS = [
    # (file, crop scale) — scale is encoded in the upstream file name
    ("2.7_80x80_MiniFASNetV2.onnx", 2.7),
    ("4_0_0_80x80_MiniFASNetV1SE.onnx", 4.0),
]


@dataclass
class Quality:
    face_px: int
    sharpness: float
    yaw_ratio: float
    det_score: float
    passed: bool
    reasons: list[str] = field(default_factory=list)
    # Signed head turn, same measure as yaw_ratio. Positive = the subject turned to their own LEFT
    # (nose toward the right edge of the unmirrored image). Lets the platform check the
    # enrollment challenge side; yaw_ratio stays unsigned for compatibility.
    yaw_signed: float = 0.0

    @property
    def score(self) -> float:
        """0..1 summary used for ranking captures (not for pass/fail)."""
        size = min(1.0, self.face_px / (MIN_FACE_PX * 2))
        sharp = min(1.0, self.sharpness / (MIN_SHARPNESS * 4))
        pose = max(0.0, 1.0 - self.yaw_ratio / max(MAX_YAW_RATIO, 1e-6))
        return round(float(0.4 * size + 0.3 * sharp + 0.2 * pose + 0.1 * self.det_score), 4)


@dataclass
class PadResult:
    real_score: float
    passed: bool


@dataclass
class TemplateResult:
    faces_detected: int
    template: list[float] | None
    quality: Quality | None
    pad: PadResult | None
    bbox: list[int] | None
    model_version: str = MODEL_VERSION

    @property
    def accepted(self) -> bool:
        return bool(self.template and self.quality and self.quality.passed and self.pad and self.pad.passed)

    @property
    def rejection_reasons(self) -> list[str]:
        if self.faces_detected == 0:
            return ["NO_FACE"]
        reasons = list(self.quality.reasons) if self.quality else []
        if self.pad and not self.pad.passed:
            reasons.append("PRESENTATION_ATTACK_SUSPECTED")
        return reasons


class FacePipeline:
    def __init__(self, models_dir: str):
        self._lock = threading.Lock()  # cv2 DNN objects are not thread-safe
        self.detector = cv2.FaceDetectorYN.create(
            os.path.join(models_dir, "face_detection_yunet_2023mar.onnx"), "", (320, 320),
            score_threshold=0.6, nms_threshold=0.3, top_k=50,
        )
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        rec_opts = ort.SessionOptions()
        rec_opts.intra_op_num_threads = int(os.getenv("FACE_REC_THREADS", "2"))
        self.recognizer = ort.InferenceSession(os.path.join(models_dir, RECOGNIZER_FILE), rec_opts, providers=["CPUExecutionProvider"])
        self._rec_input = self.recognizer.get_inputs()[0].name
        self.pad_sessions = [
            (ort.InferenceSession(os.path.join(models_dir, f), opts, providers=["CPUExecutionProvider"]), scale)
            for f, scale in PAD_MODELS
        ]

    # ── alignment + embedding (AuraFace / ArcFace convention) ─────────────
    @staticmethod
    def align(img: np.ndarray, face: np.ndarray) -> np.ndarray:
        """Similarity transform of the 5 YuNet landmarks onto the ArcFace template → 112x112 BGR crop."""
        src = np.asarray(face[4:14], dtype=np.float32).reshape(5, 2)
        m, _ = cv2.estimateAffinePartial2D(src, ARCFACE_DST, method=cv2.LMEDS)
        if m is None:
            x, y, w, h = [float(v) for v in face[:4]]
            return cv2.resize(img[max(0, int(y)): int(y + h), max(0, int(x)): int(x + w)], (112, 112))
        return cv2.warpAffine(img, m, (112, 112), borderMode=cv2.BORDER_REPLICATE)

    def embed(self, aligned_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
        x = ((rgb - 127.5) / 127.5).transpose(2, 0, 1)[None]
        return self.recognizer.run(None, {self._rec_input: x})[0][0].astype(np.float64)

    # ── detection ─────────────────────────────────────────────────────────
    def detect(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        with self._lock:
            self.detector.setInputSize((w, h))
            _, faces = self.detector.detect(img)
        return faces if faces is not None else np.zeros((0, 15), dtype=np.float32)

    # ── quality ───────────────────────────────────────────────────────────
    @staticmethod
    def _quality(face: np.ndarray, aligned: np.ndarray) -> Quality:
        x, y, fw, fh = face[:4]
        rx, ry, lx, ly, nx, ny = face[4:10]  # right eye, left eye, nose
        eye_dist = max(1e-6, float(np.hypot(lx - rx, ly - ry)))
        yaw_signed = (float(nx) - (float(rx) + float(lx)) / 2) / eye_dist
        yaw_ratio = abs(yaw_signed)
        sharp = float(cv2.Laplacian(cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
        face_px = int(min(fw, fh))
        det = float(face[14])
        reasons = []
        if face_px < MIN_FACE_PX:
            reasons.append("FACE_TOO_SMALL")
        if sharp < MIN_SHARPNESS:
            reasons.append("TOO_BLURRY")
        if yaw_ratio > MAX_YAW_RATIO:
            reasons.append("FACE_NOT_FRONTAL")
        if det < MIN_DET_SCORE:
            reasons.append("LOW_DETECTION_CONFIDENCE")
        return Quality(face_px, round(sharp, 2), round(yaw_ratio, 4), round(det, 4), not reasons, reasons, round(yaw_signed, 4))

    # ── presentation attack detection ────────────────────────────────────
    @staticmethod
    def _pad_crop(img: np.ndarray, bbox: tuple[float, float, float, float], scale: float) -> np.ndarray:
        """Upstream CropImage._get_new_box: expand box by scale, keep inside the image, resize to 80x80."""
        src_h, src_w = img.shape[:2]
        x, y, bw, bh = bbox
        scale = min((src_h - 1) / bh, min((src_w - 1) / bw, scale))
        nw, nh = bw * scale, bh * scale
        cx, cy = bw / 2 + x, bh / 2 + y
        x1, y1, x2, y2 = cx - nw / 2, cy - nh / 2, cx + nw / 2, cy + nh / 2
        if x1 < 0:
            x2 -= x1; x1 = 0
        if y1 < 0:
            y2 -= y1; y1 = 0
        if x2 > src_w - 1:
            x1 -= x2 - src_w + 1; x2 = src_w - 1
        if y2 > src_h - 1:
            y1 -= y2 - src_h + 1; y2 = src_h - 1
        crop = img[int(y1): int(y2) + 1, int(x1): int(x2) + 1]
        return cv2.resize(crop, (80, 80))

    def pad(self, img: np.ndarray, bbox: tuple[float, float, float, float]) -> PadResult:
        total = np.zeros(3, dtype=np.float64)
        for sess, scale in self.pad_sessions:
            crop = self._pad_crop(img, bbox, scale).astype(np.float32)  # raw BGR pixels, no /255 (as upstream)
            logits = sess.run(None, {"input": crop.transpose(2, 0, 1)[None]})[0][0]
            e = np.exp(logits - logits.max())
            total += e / e.sum()
        real = float(total[1] / len(self.pad_sessions))
        return PadResult(round(real, 4), real >= PAD_REAL_THRESHOLD)

    # ── full pipeline ─────────────────────────────────────────────────────
    def template(self, img: np.ndarray, run_pad: bool = True) -> TemplateResult:
        faces = self.detect(img)
        if len(faces) == 0:
            return TemplateResult(0, None, None, None, None)
        # Largest face = the person at the door / in front of the enrollment camera
        face = max(faces, key=lambda f: f[2] * f[3])
        aligned = self.align(img, face)
        feat = self.embed(aligned)
        norm = np.linalg.norm(feat)
        template = (feat / norm).round(6).tolist() if norm > 1e-9 else None
        quality = self._quality(face, aligned)
        bbox = tuple(float(v) for v in face[:4])
        pad = self.pad(img, bbox) if run_pad else PadResult(1.0, True)
        return TemplateResult(len(faces), template, quality, pad, [int(v) for v in bbox])


TS_PACKET = 188
#: Frames read from a video segment when looking for the sharpest one (a 3 s part at 15-25 fps).
MAX_VIDEO_FRAMES = 30


def is_mpegts(data: bytes) -> bool:
    """MPEG-TS (a bus recorder HLS part): sync byte 0x47 every 188 bytes."""
    return len(data) >= TS_PACKET * 3 and all(data[i * TS_PACKET] == 0x47 for i in range(3))


def _sharpness(img: np.ndarray) -> float:
    return float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def best_frame_from_ts(data: bytes, max_frames: int = MAX_VIDEO_FRAMES) -> np.ndarray:
    """
    Sharpest frame of a short MPEG-TS video part (H.264 or H.265, decoded by OpenCV's bundled FFmpeg).
    A moving bus blurs many frames, so the sharpest of the first `max_frames` is used. Every 3rd frame is
    scored to keep the work small. The file lives in a private temp file only while it is decoded.
    """
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".ts", delete=True) as f:
        f.write(data)
        f.flush()
        cap = cv2.VideoCapture(f.name, cv2.CAP_FFMPEG)
        try:
            best, best_score = None, -1.0
            for i in range(max_frames):
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if i % 3:
                    continue
                score = _sharpness(frame)
                if score > best_score:
                    best, best_score = frame, score
        finally:
            cap.release()
    if best is None:
        raise ValueError("Unsupported or corrupt video")
    return best


def decode_image(data: bytes) -> np.ndarray:
    """JPEG/PNG picture, or a short MPEG-TS video part from a bus recorder (its sharpest frame is used)."""
    # Pictures are capped at 1280 px. Recorder video keeps up to 1920 px: faces in a bus cabin are small
    # (about 45 px on the 720×576 sub-stream), and 1080p is what makes them large enough to match.
    limit = 1280
    if is_mpegts(data):
        img = best_frame_from_ts(data)
        limit = 1920
    else:
        arr = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Unsupported or corrupt image")
    h, w = img.shape[:2]
    if max(h, w) > limit:
        s = limit / max(h, w)
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return img


def cosine_distance(a: list[float], b: list[float]) -> float:
    return float(1.0 - np.dot(np.asarray(a), np.asarray(b)))


# ── all faces in a picture (bus cabin camera: several riders at once) ────
@dataclass
class FaceEntry:
    bbox: list[int]
    template: list[float] | None
    quality: Quality
    pad: PadResult | None


def analyze_faces(pipe: "FacePipeline", img: np.ndarray, run_pad: bool, max_faces: int) -> tuple[int, list[FaceEntry]]:
    """Every detected face (largest first, up to max_faces) with template, quality and optional PAD."""
    faces = pipe.detect(img)
    ordered = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)[:max_faces]
    out: list[FaceEntry] = []
    for face in ordered:
        aligned = pipe.align(img, face)
        feat = pipe.embed(aligned)
        norm = np.linalg.norm(feat)
        bbox = tuple(float(v) for v in face[:4])
        out.append(
            FaceEntry(
                [int(v) for v in bbox],
                (feat / norm).round(6).tolist() if norm > 1e-9 else None,
                pipe._quality(face, aligned),
                pipe.pad(img, bbox) if run_pad else None,
            )
        )
    return len(faces), out
