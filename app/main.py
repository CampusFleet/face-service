"""
Campus Fleet face service.

POST /v1/template   body: raw image bytes (image/jpeg or image/png), max 4 MB
                    query: pad=true|false (default true)
                    → { model_version, faces_detected, accepted, rejection_reasons,
                        template[128] | null, quality{...}, pad{...}, bbox }
POST /v1/analyze    body: raw image bytes, or one MPEG-TS video part from a bus recorder (video/mp2t; the
                    sharpest of its first frames is used), max 4 MB. For bus cabin cameras (several people in view).
                    query: people=true|false (default true), faces=true|false (default true),
                           pad=true|false (default true), max_faces=1..30 (default 20)
                    → { model_version, people_model_version, people{count, boxes, scores} | null,
                        faces_detected, faces[{bbox, template, quality, pad}], elapsed_ms }
GET  /healthz       → { ok, model_version }   (unauthenticated, no data)

The service is stateless: it never stores images or templates.
"""
from __future__ import annotations

import logging
import os
import sys
import time
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from . import auth
from .pipeline import MODEL_VERSION, FacePipeline, analyze_faces, decode_image
from .people import PEOPLE_MODEL_VERSION, PeopleDetector

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from verify_models import verify as verify_models  # noqa: E402

MODELS_DIR = os.getenv("FACE_MODELS_DIR", os.path.join(os.path.dirname(__file__), "..", "models"))
MAX_BYTES = 4 * 1024 * 1024

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("face-service")

_errors = verify_models(MODELS_DIR, required_only=True)
if _errors:
    raise RuntimeError(f"Model verification failed: {_errors}")

pipeline = FacePipeline(MODELS_DIR)
people = PeopleDetector(MODELS_DIR)
app = FastAPI(title="Campus Fleet Face Service", version=MODEL_VERSION, docs_url=None, redoc_url=None)


@app.get("/healthz")
def healthz():
    return {"ok": True, "model_version": MODEL_VERSION}


@app.post("/v1/template")
async def template(request: Request):
    request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
    body = await request.body()
    if len(body) > MAX_BYTES:
        raise HTTPException(413, "Image too large")

    err = auth.verify(
        auth.get_key(),
        request.headers.get("x-cf-timestamp"),
        request.headers.get("x-cf-signature"),
        request.method,
        request.url.path,
        body,
    )
    if err:
        log.warning("auth rejected request_id=%s reason=%s", request_id, err)
        raise HTTPException(401, "Unauthorized")

    try:
        img = decode_image(body)
    except ValueError as e:
        raise HTTPException(400, str(e))

    run_pad = request.query_params.get("pad", "true").lower() != "false"
    t0 = time.perf_counter()
    # CPU-bound ONNX/OpenCV work runs in a worker thread so other requests are not blocked.
    result = await run_in_threadpool(pipeline.template, img, run_pad)
    ms = round((time.perf_counter() - t0) * 1000, 1)
    log.info(
        "template request_id=%s faces=%d accepted=%s reasons=%s ms=%s",
        request_id, result.faces_detected, result.accepted, result.rejection_reasons, ms,
    )

    q, p = result.quality, result.pad
    return JSONResponse(
        {
            "model_version": result.model_version,
            "faces_detected": result.faces_detected,
            "accepted": result.accepted,
            "rejection_reasons": result.rejection_reasons,
            "template": result.template,
            "quality": None if q is None else {
                "score": q.score, "face_px": q.face_px, "sharpness": q.sharpness,
                "yaw_ratio": q.yaw_ratio, "yaw_signed": q.yaw_signed, "det_score": q.det_score, "passed": q.passed,
            },
            "pad": None if p is None else {"real_score": p.real_score, "passed": p.passed},
            "bbox": result.bbox,
            "elapsed_ms": ms,
        },
        headers={"x-request-id": request_id, "cache-control": "no-store"},
    )


def _flag(request: Request, name: str, default: bool) -> bool:
    v = request.query_params.get(name)
    return default if v is None else v.lower() != "false"


@app.post("/v1/analyze")
async def analyze(request: Request):
    """People count and every face in one picture. Stateless: nothing is stored."""
    request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
    body = await request.body()
    if len(body) > MAX_BYTES:
        raise HTTPException(413, "Image too large")
    err = auth.verify(auth.get_key(), request.headers.get("x-cf-timestamp"), request.headers.get("x-cf-signature"), request.method, request.url.path, body)
    if err:
        log.warning("auth rejected request_id=%s reason=%s", request_id, err)
        raise HTTPException(401, "Unauthorized")
    try:
        img = decode_image(body)
    except ValueError as e:
        raise HTTPException(400, str(e))
    want_people, want_faces, run_pad = _flag(request, "people", True), _flag(request, "faces", True), _flag(request, "pad", True)
    try:
        max_faces = max(1, min(30, int(request.query_params.get("max_faces", "20"))))
    except ValueError:
        raise HTTPException(400, "max_faces must be a number")
    t0 = time.perf_counter()
    people_res = await run_in_threadpool(people.detect, img) if want_people else None
    detected, faces = (await run_in_threadpool(analyze_faces, pipeline, img, run_pad, max_faces)) if want_faces else (0, [])
    ms = round((time.perf_counter() - t0) * 1000, 1)
    log.info("analyze request_id=%s people=%s faces=%d ms=%s", request_id, None if people_res is None else people_res.count, detected, ms)
    return JSONResponse(
        {
            "model_version": MODEL_VERSION,
            "people_model_version": PEOPLE_MODEL_VERSION,
            "people": None if people_res is None else {"count": people_res.count, "boxes": people_res.boxes, "scores": people_res.scores},
            "faces_detected": detected,
            "faces": [
                {
                    "bbox": f.bbox,
                    "template": f.template,
                    "quality": {"score": f.quality.score, "face_px": f.quality.face_px, "sharpness": f.quality.sharpness, "yaw_ratio": f.quality.yaw_ratio, "yaw_signed": f.quality.yaw_signed, "det_score": f.quality.det_score, "passed": f.quality.passed, "reasons": f.quality.reasons},
                    "pad": None if f.pad is None else {"real_score": f.pad.real_score, "passed": f.pad.passed},
                }
                for f in faces
            ],
            "elapsed_ms": ms,
        },
        headers={"x-request-id": request_id, "cache-control": "no-store"},
    )
