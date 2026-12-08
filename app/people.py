"""
People detector for head counts: YOLOX-s (COCO, class 0 = person) from OpenCV Zoo, Apache-2.0
(models/person_detection_yolox_s_2022nov.onnx; see MODELS.md). Pre/post-processing follows the upstream
opencv_zoo wrapper: letterbox to 640x640 with grey 114 padding, raw BGR float pixels, decode the 8400 anchor
grid (strides 8/16/32), score = objectness x class, NMS.
"""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass

import cv2
import numpy as np
import onnxruntime as ort

PEOPLE_MODEL_FILE = "person_detection_yolox_s_2022nov.onnx"
PEOPLE_MODEL_VERSION = "yolox-s-2022nov/1"
INPUT = 640
PERSON_CLASS = 0
MIN_PERSON_SCORE = float(os.getenv("PEOPLE_MIN_SCORE", "0.35"))
NMS_IOU = float(os.getenv("PEOPLE_NMS_IOU", "0.5"))
MIN_PERSON_PX = int(os.getenv("PEOPLE_MIN_BOX_PX", "12"))  # ignore specks smaller than this (shorter side)


@dataclass
class PeopleResult:
    count: int
    boxes: list[list[int]]  # x, y, w, h in the original image
    scores: list[float]


def _grid() -> tuple[np.ndarray, np.ndarray]:
    grids, strides = [], []
    for s in (8, 16, 32):
        n = INPUT // s
        xv, yv = np.meshgrid(np.arange(n), np.arange(n))
        g = np.stack((xv, yv), 2).reshape(-1, 2)
        grids.append(g)
        strides.append(np.full((g.shape[0], 1), s))
    return np.concatenate(grids).astype(np.float32), np.concatenate(strides).astype(np.float32)


class PeopleDetector:
    def __init__(self, models_dir: str):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.getenv("PEOPLE_THREADS", "2"))
        self.session = ort.InferenceSession(os.path.join(models_dir, PEOPLE_MODEL_FILE), opts, providers=["CPUExecutionProvider"])
        self._input = self.session.get_inputs()[0].name
        self._grid, self._strides = _grid()
        self._lock = threading.Lock()

    @staticmethod
    def letterbox(img: np.ndarray) -> tuple[np.ndarray, float]:
        h, w = img.shape[:2]
        ratio = min(INPUT / h, INPUT / w)
        resized = cv2.resize(img, (int(w * ratio), int(h * ratio)), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        padded = np.full((INPUT, INPUT, 3), 114.0, dtype=np.float32)
        padded[: resized.shape[0], : resized.shape[1]] = resized
        return padded, ratio

    def detect(self, img: np.ndarray) -> PeopleResult:
        padded, ratio = self.letterbox(img)
        blob = padded.transpose(2, 0, 1)[None]
        with self._lock:
            out = self.session.run(None, {self._input: blob})[0][0]
        xy = (out[:, :2] + self._grid) * self._strides
        wh = np.exp(out[:, 2:4]) * self._strides
        score = out[:, 4] * out[:, 5 + PERSON_CLASS]
        keep = score >= MIN_PERSON_SCORE
        if not keep.any():
            return PeopleResult(0, [], [])
        xy, wh, score = xy[keep], wh[keep], score[keep]
        boxes = np.concatenate([xy - wh / 2, wh], axis=1) / ratio  # back to original pixels
        idx = cv2.dnn.NMSBoxes(boxes.tolist(), score.tolist(), MIN_PERSON_SCORE, NMS_IOU)
        idx = np.array(idx).reshape(-1) if len(idx) else np.array([], dtype=int)
        h, w = img.shape[:2]
        out_boxes, out_scores = [], []
        for i in idx:
            x, y, bw, bh = boxes[i]
            x, y = max(0.0, x), max(0.0, y)
            bw, bh = min(bw, w - x), min(bh, h - y)
            if min(bw, bh) < MIN_PERSON_PX:
                continue
            out_boxes.append([int(x), int(y), int(bw), int(bh)])
            out_scores.append(round(float(score[i]), 4))
        return PeopleResult(len(out_boxes), out_boxes, out_scores)
