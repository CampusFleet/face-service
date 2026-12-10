"""
Crowd people detector for bus cabin head counts: D-FINE-S Crowd (obendidi/dfine-s-crowd-ONNX, Apache-2.0,
trained only on commercially usable data: COCO 2017 + Open Images V6, no CrowdHuman). See MODELS.md.

Model I/O (model card): input `pixel_values` float32 [1, 3, 640, 960] RGB in [0, 1], no mean/std;
outputs `logits` [1, 300, 1] (sigmoid → person score) and `pred_boxes` [1, 300, 4] normalised cx, cy, w, h.
D-FINE is a DETR-style detector: one box per person, no NMS needed (a light NMS still removes the rare
duplicate when tiles are merged).

Why tiles: the back rows of a bus are small (faces 30-45 px in 1080p) and partly hidden by the seats in
front. Besides the whole frame, the far half of the cabin (the top of the picture) is run again, magnified,
as overlapping tiles. Detections from all passes are merged with NMS.
"""
from __future__ import annotations
import os
import threading
from dataclasses import dataclass
import cv2
import numpy as np
import onnxruntime as ort
CROWD_MODEL_FILE = "people_dfine_s_crowd.onnx"
CROWD_MODEL_VERSION = "dfine-s-crowd/1"
IN_H, IN_W = 640, 960
MIN_SCORE = float(os.getenv("CROWD_MIN_SCORE", "0.5"))  # model card: 0.50 for dense crowds
MERGE_IOU = float(os.getenv("CROWD_MERGE_IOU", "0.5"))
#: A tile cuts people at its edge; the cut part is the same person when most of it lies inside a kept box.
MERGE_CONTAIN = float(os.getenv("CROWD_MERGE_CONTAIN", "0.7"))
MIN_BOX_PX = int(os.getenv("CROWD_MIN_BOX_PX", "12"))


def _merge(boxes: np.ndarray, scores: np.ndarray) -> list[int]:
    """Greedy merge, best score first: drop a box that overlaps a kept one (IoU) or lies mostly inside it."""
    order = np.argsort(-scores)
    kept: list[int] = []
    for i in order:
        x, y, w, h = boxes[i]
        a = max(w * h, 1e-6)
        dup = False
        for k in kept:
            kx, ky, kw, kh = boxes[k]
            iw = max(0.0, min(x + w, kx + kw) - max(x, kx))
            ih = max(0.0, min(y + h, ky + kh) - max(y, ky))
            inter = iw * ih
            if inter / (a + kw * kh - inter) >= MERGE_IOU or inter / min(a, max(kw * kh, 1e-6)) >= MERGE_CONTAIN:
                dup = True
                break
        if not dup:
            kept.append(int(i))
    return kept


@dataclass
class CrowdResult:
    count: int
    boxes: list[list[int]]  # x, y, w, h in the original image
    scores: list[float]


class CrowdDetector:
    def __init__(self, models_dir: str):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.getenv("CROWD_THREADS", "2"))
        self.session = ort.InferenceSession(os.path.join(models_dir, CROWD_MODEL_FILE), opts, providers=["CPUExecutionProvider"])
        self._input = self.session.get_inputs()[0].name
        self._lock = threading.Lock()

    def _run(self, img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """One pass on a BGR crop: letterbox to 960×640, return boxes (x, y, w, h in crop pixels) and scores."""
        h, w = img.shape[:2]
        r = min(IN_W / w, IN_H / h)
        nw, nh = int(round(w * r)), int(round(h * r))
        canvas = np.zeros((IN_H, IN_W, 3), dtype=np.float32)
        canvas[:nh, :nw] = cv2.cvtColor(cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = canvas.transpose(2, 0, 1)[None]
        with self._lock:
            outs = self.session.run(None, {self._input: blob})
        named = {o.name: v for o, v in zip(self.session.get_outputs(), outs)}
        logits, boxes = named["logits"][0][:, 0], named["pred_boxes"][0]
        score = 1.0 / (1.0 + np.exp(-logits))
        keep = score >= MIN_SCORE
        b = boxes[keep] * np.array([IN_W, IN_H, IN_W, IN_H], dtype=np.float32)
        xywh = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 2], b[:, 3]], axis=1) / r
        return xywh, score[keep]

    def detect(self, img: np.ndarray, tiles: bool = True) -> CrowdResult:
        H, W = img.shape[:2]
        all_boxes, all_scores = [], []
        passes = [(0, 0, W, H)]
        if tiles:
            # Far half of the cabin, magnified: 3 overlapping tiles across the top 60 % of the frame.
            th, tw = int(H * 0.6), int(W * 0.45)
            for x in (0, (W - tw) // 2, W - tw):
                passes.append((x, 0, tw, th))
        for x, y, w, h in passes:
            b, s = self._run(img[y : y + h, x : x + w])
            if len(b):
                b[:, 0] += x
                b[:, 1] += y
                all_boxes.append(b)
                all_scores.append(s)
        if not all_boxes:
            return CrowdResult(0, [], [])
        boxes = np.concatenate(all_boxes)
        scores = np.concatenate(all_scores)
        idx = _merge(boxes, scores)
        out_b, out_s = [], []
        for i in idx:
            x, y, bw, bh = boxes[i]
            x, y = max(0.0, float(x)), max(0.0, float(y))
            bw, bh = min(float(bw), W - x), min(float(bh), H - y)
            if min(bw, bh) < MIN_BOX_PX:
                continue
            out_b.append([int(x), int(y), int(bw), int(bh)])
            out_s.append(round(float(scores[i]), 4))
        return CrowdResult(len(out_b), out_b, out_s)
