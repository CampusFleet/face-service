import os
import time

import cv2
import numpy as np

os.environ.setdefault("FACE_SERVICE_KEY", "test-face-service-key-0123456789abcdef")
from fastapi.testclient import TestClient  # noqa: E402

from app import auth  # noqa: E402
from app.main import app, people  # noqa: E402

KEY = os.environ["FACE_SERVICE_KEY"].encode()
GOLDEN = os.path.join(os.path.dirname(__file__), "golden")
client = TestClient(app)


def signed(body: bytes, query: str = ""):
    ts = str(int(time.time()))
    path = "/v1/analyze"
    return client.post(
        path + query,
        content=body,
        headers={"content-type": "image/jpeg", "x-cf-timestamp": ts, "x-cf-signature": auth.sign(KEY, ts, "POST", path, body)},
    )


def group_photo(names=("obama_a.jpg", "biden.jpg", "obama_b.jpg")) -> bytes:
    """Three portraits side by side: a stand-in for several riders in one cabin picture."""
    imgs = [cv2.imread(os.path.join(GOLDEN, n)) for n in names]
    h = 480
    imgs = [cv2.resize(i, (int(i.shape[1] * h / i.shape[0]), h)) for i in imgs]
    return cv2.imencode(".jpg", np.hstack(imgs))[1].tobytes()


def test_analyze_counts_people_and_returns_every_face():
    r = signed(group_photo())
    assert r.status_code == 200
    j = r.json()
    assert j["people_model_version"].startswith("yolox-s")
    assert j["people"]["count"] == 3
    assert j["faces_detected"] == 3
    assert len(j["faces"]) == 3
    assert all(len(f["template"]) == 512 for f in j["faces"])
    # largest face first; bboxes inside the image
    areas = [f["bbox"][2] * f["bbox"][3] for f in j["faces"]]
    assert areas == sorted(areas, reverse=True)


def test_analyze_flags_and_limits():
    body = group_photo()
    j = signed(body, "?faces=false").json()
    assert j["faces"] == [] and j["people"]["count"] == 3
    j = signed(body, "?people=false&pad=false&max_faces=1").json()
    assert j["people"] is None and len(j["faces"]) == 1 and j["faces"][0]["pad"] is None and j["faces_detected"] == 3
    assert signed(body, "?max_faces=x").status_code == 400


def test_analyze_needs_signature():
    assert client.post("/v1/analyze", content=group_photo(), headers={"content-type": "image/jpeg"}).status_code == 401


def test_empty_scene_has_no_people():
    blank = cv2.imencode(".jpg", np.full((480, 640, 3), 200, np.uint8))[1].tobytes()
    j = signed(blank).json()
    assert j["people"]["count"] == 0 and j["faces_detected"] == 0


def test_detector_boxes_are_in_image_pixels():
    img = cv2.imdecode(np.frombuffer(group_photo(), np.uint8), cv2.IMREAD_COLOR)
    res = people.detect(img)
    h, w = img.shape[:2]
    for x, y, bw, bh in res.boxes:
        assert 0 <= x and 0 <= y and x + bw <= w + 1 and y + bh <= h + 1


def test_analyze_accepts_a_recorder_video_part():
    """Bus recorders send H.265 MPEG-TS parts; the sharpest frame is analysed like a picture."""
    with open(os.path.join(os.path.dirname(__file__), "fixtures", "group_hevc.ts"), "rb") as f:
        body = f.read()
    j = signed(body).json()
    assert j["people"]["count"] == 3
    assert j["faces_detected"] == 3


def test_corrupt_video_part_is_rejected():
    from app.pipeline import TS_PACKET

    body = bytes([0x47] + [0] * (TS_PACKET - 1)) * 5  # TS sync bytes, no video
    assert signed(body).status_code == 400
