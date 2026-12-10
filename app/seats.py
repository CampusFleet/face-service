"""
Seat check for bus cabin cameras: how likely each marked seat is occupied (0-1), or hidden.

Two signals per seat, fused (tested on Bus 4 CH1, Dec 2026; see the platform's docs/CODEMAP.md):
1. Change from the empty seat: similarity of the seat's backrest (CLAHE grey + edge strength, 32×32) to the
   same seat in the closest empty-bus reference picture. Several references cover changing light (morning
   sun stripes, afternoon, night infrared). Colour alone is not used: school blazers are the seat's navy blue.
2. A person's head on that seat: crowd detector boxes, head point at 12 % of the box height, matched to the
   nearest seat anchor (a seated rider's head shows about a quarter of the way down their own backrest when
   the camera is at the front).
A seat mostly covered by someone sitting in a seat nearer the camera is "hidden" (no score): change there
does not mean the seat is taken.
Camera moved: the fixed parts of the bus (windows, poles, roof) are compared with the references; if they no
longer line up (the camera was knocked or turned), no seat is scored.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import cv2
import numpy as np
PATCH = 32
#: Edge correlation of the whole frame with the best reference below this = camera moved (measured: moved
#: 0.08-0.16, normal ~0.48).
MOVED_BELOW = 0.25
#: Similarity of an empty seat to a good reference is ~0.7 (5th percentile ~0.33); a covered seat 0.05-0.5.
SIM_EMPTY, SIM_FULL = 0.65, 0.2
HEAD_MAX_DIST = 0.75  # in seat widths
HIDDEN_COVER = 0.55
_clahe = cv2.createCLAHE(2.0, (8, 8))


#: Seats smaller than this share of the picture height are too far away to judge (rows 4+ on Bus 4 CH1).
FAR_BELOW = 0.13


@dataclass
class SeatResult:
    code: str
    score: float | None  # 0-1 occupied; None = hidden
    change: float
    head: bool
    hidden: bool
    far: bool = False


@dataclass
class SeatCheck:
    camera_moved: bool
    alignment: float
    seats: list[SeatResult] = field(default_factory=list)
    people: int = 0
    not_on_seat: int = 0


def _prep(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    g = _clahe.apply(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return g.astype(np.float32), cv2.magnitude(gx, gy)


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))


def _layout_edges(img: np.ndarray) -> np.ndarray:
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (480, 270))
    g[:40] = 0  # on-screen date / channel text
    g[240:] = 0  # GPS text
    return cv2.GaussianBlur(cv2.Canny(cv2.GaussianBlur(g, (5, 5), 0), 40, 120).astype(np.float32), (9, 9), 0)


def _row(code: str) -> int:
    digits = "".join(ch for ch in code if ch.isdigit())
    return int(digits) if digits else 0


def _boxes_px(seats: dict[str, list[float]], w: int, h: int) -> dict[str, tuple[int, int, int, int]]:
    out = {}
    for k, (x1, y1, x2, y2) in seats.items():
        a, b, c, d = int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h)
        if c - a >= 4 and d - b >= 4:
            out[k] = (max(0, a), max(0, b), min(w, c), min(h, d))
    return out


def check_seats(img: np.ndarray, seats: dict[str, list[float]], references: list[np.ndarray], people_boxes: list[list[int]], cabin: list[float] | None = None) -> SeatCheck:
    """`seats` and `cabin` (x1, y1, x2, y2) are fractions of the picture size; references are empty-bus pictures."""
    h, w = img.shape[:2]
    refs = [r if r.shape[:2] == (h, w) else cv2.resize(r, (w, h)) for r in references]
    if not refs:
        raise ValueError("At least one empty-bus reference picture is needed")
    E = _layout_edges(img)
    align = [_ncc(E, _layout_edges(r)) for r in refs]
    best = float(max(align))
    if best < MOVED_BELOW:
        return SeatCheck(camera_moved=True, alignment=round(best, 3))
    # Light: compare with the references that line up best (closest light and position).
    order = np.argsort(align)[::-1][: max(3, len(refs) // 2)]
    B = _boxes_px(seats, w, h)
    cur = _prep(img)
    rp = [_prep(refs[i]) for i in order]

    def patch(p, box):
        x1, y1, x2, y2 = box
        return cv2.resize(p[0][y1:y2, x1:x2], (PATCH, PATCH)), cv2.resize(p[1][y1:y2, x1:x2], (PATCH, PATCH))

    # People inside the cabin only (the camera also sees the road through windows and the door).
    if cabin:
        cx1, cy1, cx2, cy2 = cabin[0] * w, cabin[1] * h, cabin[2] * w, cabin[3] * h
        people_boxes = [b for b in people_boxes if cx1 <= b[0] + b[2] / 2 <= cx2 and cy1 <= b[1] + 0.12 * b[3] <= cy2]
    heads = [(b[0] + b[2] / 2, b[1] + 0.12 * b[3]) for b in people_boxes]
    anchors = {k: ((x1 + x2) / 2, y1 + 0.25 * (y2 - y1), max(1, x2 - x1)) for k, (x1, y1, x2, y2) in B.items()}
    pairs = sorted(
        (float(np.hypot((hx - ax) / sw, (hy - ay) / sw)), i, k)
        for i, (hx, hy) in enumerate(heads)
        for k, (ax, ay, sw) in anchors.items()
    )
    seat_of: dict[int, str] = {}
    head_on: dict[str, int] = {}
    for d, i, k in pairs:
        if d > HEAD_MAX_DIST or i in seat_of or k in head_on:
            continue
        seat_of[i] = k
        head_on[k] = i
    result = SeatCheck(camera_moved=False, alignment=round(best, 3), people=len(heads), not_on_seat=len(heads) - len(seat_of))
    for k, box in B.items():
        x1, y1, x2, y2 = box
        area = (x2 - x1) * (y2 - y1)
        # Mostly covered by a person: hidden if that person sits in a seat nearer the camera (lower row number);
        # if the person was not matched to any seat, they are sitting in this one (head not found, e.g. hood).
        hidden = False
        covered_by_unmatched = False
        if k not in head_on:
            for i, pb in enumerate(people_boxes):
                if seat_of.get(i) == k:
                    continue
                ix = max(0, min(x2, pb[0] + pb[2]) - max(x1, pb[0]))
                iy = max(0, min(y2, pb[1] + pb[3]) - max(y1, pb[1]))
                if pb[1] + pb[3] > y2 and ix * iy / max(area, 1) >= HIDDEN_COVER:
                    other = seat_of.get(i)
                    if other is None:
                        covered_by_unmatched = True
                    elif _row(other) < _row(k):
                        hidden = True
                        break
        c = patch(cur, box)
        sim = max(0.5 * _ncc(c[0], patch(r, box)[0]) + 0.5 * _ncc(c[1], patch(r, box)[1]) for r in rp)
        change = float(np.clip((SIM_EMPTY - sim) / (SIM_EMPTY - SIM_FULL), 0, 1))
        head = k in head_on or (covered_by_unmatched and not hidden)
        far = (y2 - y1) / h < FAR_BELOW
        if hidden:
            result.seats.append(SeatResult(k, None, round(change, 3), False, True, far))
            continue
        # A head on the seat is enough (0.7 = the warning line); change from the empty seat adds to it.
        # Change alone stays below the line: light and people in front change seats too.
        score = 0.7 + 0.3 * change if head else 0.6 * change
        result.seats.append(SeatResult(k, round(float(score), 3), round(change, 3), head, False, far))
    return result
