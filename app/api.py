"""FastAPI surface with video upload and pipeline execution.

    uvicorn app.api:app --reload

POST /upload accepts a video file, runs the detection pipeline, logs violations,
and returns summary and alerts.
"""

from __future__ import annotations

import csv
import gc
import io
import json
import math
import os
import re
import sqlite3
import sys
import threading
import time
import urllib.request
import uuid
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gopetrol.config import load_classes, load_config, load_rules, resolve_path  # noqa: E402
from gopetrol.inference.detector import build_detector  # noqa: E402
from gopetrol.inference.pipeline import (  # noqa: E402
    VideoPipeline,
    ensure_browser_playable,
    fit_size,
    is_remote_source,
    open_capture,
    redact_source,
)
from gopetrol.inference.tracker import IoUTracker  # noqa: E402
from gopetrol.rules.engine import RulesEngine  # noqa: E402
from gopetrol.station import apply_station, load_station  # noqa: E402
from gopetrol.storage.events import CSV_FIELDS, ensure_schema, update_review  # noqa: E402
from gopetrol.vlm import VLMError, build_verifier, pick_evidence  # noqa: E402

@asynccontextmanager
async def _lifespan(_app: FastAPI):
    _start_self_ping()
    yield


app = FastAPI(
    title="Petroleum Station SOP Monitor",
    version="0.3.0",
    lifespan=_lifespan,
)

# Active run directory state
_ACTIVE_RUN = resolve_path("runs/demo")


def _run_dir() -> Path:
    return _ACTIVE_RUN


@app.get("/health")
def health() -> dict[str, object]:
    run = _run_dir()
    return {
        "status": "ok",
        "run": str(run),
        "has_summary": (run / "summary.json").is_file(),
        "has_events": (run / "events.db").is_file(),
    }


@app.get("/summary")
def summary() -> dict:
    path = _run_dir() / "summary.json"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="summary.json not found")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/alerts")
def alerts(limit: int = 100, severity: str | None = None) -> list[dict]:
    db = _run_dir() / "events.db"
    if not db.is_file():
        raise HTTPException(status_code=404, detail="events.db not found")
    ensure_schema(db)
    query = "SELECT * FROM alerts"
    params: list[object] = []
    if severity:
        query += " WHERE severity = ?"
        params.append(severity)
    query += " ORDER BY timestamp DESC LIMIT ?"
    params.append(max(1, min(limit, 1000)))
    with sqlite3.connect(db) as conn:
        conn.row_factory = sqlite3.Row
        rows = [dict(r) for r in conn.execute(query, params)]
    for row in rows:
        row["states"] = json.loads(row["states"])
    return rows


@app.patch("/alerts/{alert_id}/review")
def review_alert(alert_id: int, status: str, note: str = "") -> dict:
    db = _run_dir() / "events.db"
    if not db.is_file():
        raise HTTPException(status_code=404, detail="events.db not found")
    try:
        update_review(db, alert_id, status, note)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"status": "ok", "alert_id": alert_id, "review_status": status}


@app.post("/alerts/{alert_id}/verify")
def verify_alert(alert_id: int, apply: bool = False) -> dict:
    db = _run_dir() / "events.db"
    if not db.is_file():
        raise HTTPException(status_code=404, detail="events.db not found")
    ensure_schema(db)
    with sqlite3.connect(db) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM alerts WHERE id = ?", (alert_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="alert not found")
    alert = dict(row)

    image = pick_evidence(alert)
    if image is None:
        raise HTTPException(status_code=404, detail="no evidence image for this alert")

    try:
        verifier = build_verifier(load_config().get("vlm", {}))
    except VLMError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if verifier is None:
        raise HTTPException(status_code=503, detail="VLM verifier is disabled")

    try:
        verdict = verifier.verify(image)
    except VLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    suggestion = verdict.suggested_review
    applied = False
    if apply and suggestion != "pending":
        existing_note = str(alert.get("review_note") or "").strip()
        note = f"{existing_note}\n{verdict.summary()}".strip()
        update_review(db, alert_id, suggestion, note)
        applied = True

    return {
        "status": "ok",
        "alert_id": alert_id,
        "evidence": str(image),
        "verdict": {
            "clamp": verdict.clamp,
            "confidence": verdict.confidence,
            "reason": verdict.reason,
            "model": verdict.model,
            "latency_s": round(verdict.latency_s, 3),
        },
        "suggested_review": suggestion,
        "applied": applied,
    }


@app.get("/alerts.csv")
def alerts_csv() -> StreamingResponse:
    db = _run_dir() / "events.db"
    if not db.is_file():
        raise HTTPException(status_code=404, detail="events.db not found")
    ensure_schema(db)
    with sqlite3.connect(db) as conn:
        conn.row_factory = sqlite3.Row
        rows = [dict(row) for row in conn.execute("SELECT * FROM alerts ORDER BY timestamp")]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=CSV_FIELDS, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return StreamingResponse(
        iter([buffer.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="violations.csv"'},
    )


@app.post("/upload")
async def upload_video(file: UploadFile = File(...)) -> dict:
    global _ACTIVE_RUN
    uploads_dir = resolve_path("runs/uploads")
    uploads_dir.mkdir(parents=True, exist_ok=True)
    video_path = uploads_dir / file.filename

    with video_path.open("wb") as buffer:
        content = await file.read()
        buffer.write(content)

    out_dir = resolve_path(f"runs/upload_{file.filename.split('.')[0]}")

    # Set up pipeline components
    classes = load_classes()
    allowed = set(classes.get("names", {}).values())
    station = load_station("configs/stations/example.yaml")
    rules_doc = apply_station(load_rules(), station)
    engine = RulesEngine(rules_doc, classes)

    # Choose detector: YOLO if weights exist and ultralytics installed, else scripted fixture fallback
    cfg = load_config()
    inf = cfg.get("inference", {})
    weights_path = resolve_path(inf.get("weights", "models/sop_yolo_best_v4.pt"))
    script_path = resolve_path("runs/mock_dets.json")

    has_ultralytics = False
    try:
        import ultralytics  # noqa: F401
        has_ultralytics = True
    except ImportError:
        pass
    sahi = inf.get("sahi", {})
    tile_size = int(sahi.get("slice", 0)) if sahi.get("enabled") else 0

    if has_ultralytics and weights_path.is_file():
        detector = build_detector(
            "yolo",
            weights=weights_path,
            allowed_labels=allowed,
            imgsz=int(inf.get("imgsz", 960)),
            conf=float(inf.get("conf", 0.30)),
            iou=float(inf.get("iou", 0.50)),
            device=str(inf.get("device", "cpu")),
            half=bool(inf.get("half", False)),
            tile_size=tile_size or None,
            tile_overlap=float(sahi.get("overlap", 0.2)),
        )
    elif script_path.is_file():
        detector = build_detector("scripted", script=script_path, allowed_labels=allowed)
    else:
        raise HTTPException(status_code=500, detail="No model weights or scripted detection fixture available")

    tracker = IoUTracker()
    pipeline = VideoPipeline(
        detector=detector,
        engine=engine,
        station=station,
        tracker=tracker,
        sample_interval_s=0.5,
        draw=True,
    )

    try:
        summary_res = pipeline.run(video_path, out_dir)
        _ACTIVE_RUN = out_dir
        return {
            "status": "success",
            "summary": summary_res.to_dict(),
            "alerts_url": f"http://127.0.0.1:8000/alerts",
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ---------------------------------------------------------------------------
# Demo site: upload -> background job -> annotated video + violation log
# ---------------------------------------------------------------------------

STATIC_DIR = ROOT / "app" / "static"
JOBS_DIR = ROOT / "runs" / "jobs"
ALLOWED_UPLOAD_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".mpeg", ".mpg"}
MAX_UPLOAD_MB = int(os.environ.get("GOPETROL_MAX_UPLOAD_MB", "250"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
DEMO_MAX_SECONDS = float(os.environ.get("GOPETROL_DEMO_MAX_SECONDS", "0"))
DEMO_SAMPLE_INTERVAL_S = float(os.environ.get("GOPETROL_DEMO_SAMPLE_INTERVAL_S", "0.5"))
DEMO_IMGSZ = int(os.environ.get("GOPETROL_DEMO_IMGSZ", "640"))
DEMO_MAX_SIDE = int(os.environ.get("GOPETROL_DEMO_MAX_SIDE", "640"))
DEMO_STREAM_SECONDS = float(os.environ.get("GOPETROL_DEMO_STREAM_SECONDS", "10"))
MAX_STREAM_SECONDS = max(1.0, float(os.environ.get("GOPETROL_MAX_STREAM_SECONDS", "20")))
ALERT_WEBHOOK_URL = os.environ.get("GOPETROL_ALERT_WEBHOOK_URL", "").strip()
ALLOWED_STREAM_SCHEMES = {"rtsp", "rtsps", "http", "https"}
SELF_PING_URL = os.environ.get("GOPETROL_SELF_PING_URL", "").strip() or (
    f"{os.environ['RENDER_EXTERNAL_URL'].rstrip('/')}/health"
    if os.environ.get("RENDER_EXTERNAL_URL")
    else ""
)
SELF_PING_INTERVAL_S = max(60, int(os.environ.get("GOPETROL_SELF_PING_INTERVAL_S", "300")))
JOB_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{5,60}$")
UPLOAD_ZONE_NAMES = ("restricted_zone", "pump_zone")

_JOBS: dict[str, dict] = {}
_JOBS_LOCK = threading.Lock()
_JOB_SEM = threading.Semaphore(1)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


_self_ping_started = False


def _start_self_ping() -> None:
    """Ping our own /health so a free Render web service does not idle out."""
    global _self_ping_started
    if _self_ping_started or not SELF_PING_URL:
        return
    _self_ping_started = True

    def loop() -> None:
        while True:
            time.sleep(SELF_PING_INTERVAL_S)
            try:
                with urllib.request.urlopen(SELF_PING_URL, timeout=30) as response:
                    response.read(1)
            except Exception:  # noqa: BLE001 - keepalive must never crash the server
                pass

    threading.Thread(target=loop, daemon=True, name="render-self-ping").start()


def _parse_upload_zones(raw: str) -> dict[str, tuple[tuple[float, float], ...]]:
    if not raw or not raw.strip():
        return {}
    try:
        doc = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="zones must be valid JSON") from exc
    if not isinstance(doc, dict):
        raise HTTPException(status_code=400, detail="zones must be an object of name -> polygon")
    zones: dict[str, tuple[tuple[float, float], ...]] = {}
    for name, points in doc.items():
        if name not in UPLOAD_ZONE_NAMES:
            raise HTTPException(
                status_code=400,
                detail=f"unknown zone '{name}' (allowed: {', '.join(UPLOAD_ZONE_NAMES)})",
            )
        if not isinstance(points, (list, tuple)) or not 3 <= len(points) <= 64:
            raise HTTPException(status_code=400, detail=f"zone '{name}' needs 3 to 64 points")
        parsed: list[tuple[float, float]] = []
        for point in points:
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                raise HTTPException(status_code=400, detail=f"zone '{name}': each point must be [x, y]")
            try:
                x, y = float(point[0]), float(point[1])
            except (TypeError, ValueError) as exc:
                raise HTTPException(status_code=400, detail=f"zone '{name}': points must be numbers") from exc
            if not (math.isfinite(x) and math.isfinite(y) and 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise HTTPException(
                    status_code=400,
                    detail=f"zone '{name}': normalized points must be between 0 and 1",
                )
            parsed.append((x, y))
        zones[str(name)] = tuple(parsed)
    return zones


def _scale_zones(
    zones: dict[str, tuple[tuple[float, float], ...]], width: int, height: int
) -> dict[str, tuple[tuple[float, float], ...]]:
    if width <= 0 or height <= 0:
        return {}
    return {
        name: tuple((x * width, y * height) for x, y in points)
        for name, points in zones.items()
    }


def _analyzed_seconds(duration_s: float) -> float:
    duration_s = max(0.0, duration_s)
    if DEMO_MAX_SECONDS <= 0:
        return duration_s
    return min(duration_s, DEMO_MAX_SECONDS)


def _inference_backend(weights: Path) -> str:
    if os.environ.get("GOPETROL_INFERENCE_BACKEND", "yolo").strip().lower() != "onnx":
        return "yolo"
    if weights.with_suffix(".onnx").is_file():
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            return "yolo"
        return "onnx"
    return "yolo"


def _job_dir(job_id: str) -> Path:
    if not JOB_ID_RE.match(job_id or ""):
        raise HTTPException(status_code=400, detail="invalid job id")
    return JOBS_DIR / job_id


def _save_job(job: dict) -> None:
    run_dir = Path(job["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    tmp = run_dir / "job.json.tmp"
    tmp.write_text(json.dumps(job, indent=2), encoding="utf-8")
    tmp.replace(run_dir / "job.json")


def _update_job(job_id: str, **changes: object) -> dict | None:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            return None
        job.update(changes)
        snapshot = dict(job)
    try:
        _save_job(snapshot)
    except OSError:
        pass
    return snapshot


def _get_job(job_id: str, *, include_secret: bool = False) -> dict:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is not None:
            snapshot = dict(job)
            return snapshot if include_secret else {k: v for k, v in snapshot.items() if k != "stream_url"}
    run_dir = _job_dir(job_id)
    meta = run_dir / "job.json"
    if not meta.is_file():
        raise HTTPException(status_code=404, detail="job not found")
    snapshot = json.loads(meta.read_text(encoding="utf-8"))
    return snapshot if include_secret else {k: v for k, v in snapshot.items() if k != "stream_url"}


def _probe_video(path: str | Path) -> dict | None:
    import cv2

    remote = is_remote_source(path)
    source = str(path)
    cap = open_capture(source, remote)
    try:
        if not cap.isOpened():
            return None
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not fps or fps != fps or fps <= 0:
            fps = 25.0
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        cap.release()
    duration = frames / fps if frames > 0 else 0.0
    return {
        "fps": round(fps, 3),
        "frames": frames,
        "width": width,
        "height": height,
        "duration_s": round(duration, 2),
    }


def _validate_stream_url(raw: str) -> str:
    value = (raw or "").strip()
    if not value:
        raise HTTPException(status_code=400, detail="stream URL is required")
    if len(value) > 2048:
        raise HTTPException(status_code=400, detail="stream URL is too long")
    parts = urlsplit(value)
    if parts.scheme.lower() not in ALLOWED_STREAM_SCHEMES:
        raise HTTPException(
            status_code=400,
            detail=f"unsupported stream scheme '{parts.scheme or 'missing'}' (allowed: rtsp, rtsps, http, https)",
        )
    if not parts.hostname:
        raise HTTPException(status_code=400, detail="stream URL must include a host")
    return value


def _stream_display_name(url: str) -> str:
    return f"Stream {redact_source(url)}"[:160]


def _webhook_target() -> str:
    return ALERT_WEBHOOK_URL or os.environ.get("GOPETROL_ALERT_WEBHOOK_URL", "").strip()


def _telegram_target() -> tuple[str, str]:
    token = os.environ.get("GOPETROL_TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("GOPETROL_TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return "", ""
    return token, chat_id


def _post_alert_webhook(payload: dict) -> None:
    url = _webhook_target()
    if not url:
        return
    try:
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "User-Agent": "Petroleum-SOP-Monitor/0.3",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            response.read(1)
    except Exception:  # noqa: BLE001 - alert delivery must never stop the pipeline
        pass


def _telegram_text(payload: dict) -> str:
    severity = str(payload.get("severity") or "alert").upper()
    rule = str(payload.get("rule_name") or payload.get("rule_id") or "SOP violation")
    lines = [f"[{severity}] {rule}"]
    source = payload.get("source")
    if source:
        lines.append(f"Source: {source}")
    confidence = payload.get("confidence")
    if isinstance(confidence, (int, float)):
        lines.append(f"Confidence: {confidence:.0%}")
    timestamp = payload.get("timestamp")
    if isinstance(timestamp, (int, float)):
        lines.append(f"Video time: {timestamp:.1f}s")
    job_id = payload.get("job_id")
    if job_id:
        lines.append(f"Job: {job_id}")
    states = payload.get("states")
    if isinstance(states, dict) and states:
        state_text = ", ".join(
            f"{key}={'yes' if value else 'no'}"
            for key, value in sorted(states.items())
            if isinstance(value, bool)
        )
        lines.append(f"States: {state_text or json.dumps(states, sort_keys=True)}")
    screenshot = payload.get("screenshot_url")
    if screenshot:
        lines.append(f"Evidence: {screenshot}")
    return "\n".join(lines)[:4000]


def _post_alert_telegram(payload: dict) -> None:
    token, chat_id = _telegram_target()
    if not token or not chat_id:
        return
    try:
        request = urllib.request.Request(
            f"https://api.telegram.org/bot{token}/sendMessage",
            data=json.dumps(
                {
                    "chat_id": chat_id,
                    "text": _telegram_text(payload),
                    "disable_web_page_preview": True,
                }
            ).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "User-Agent": "Petroleum-SOP-Monitor/0.3",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            response.read(1)
    except Exception:  # noqa: BLE001 - alert delivery must never stop the pipeline
        pass


def _notify_alert(payload: dict) -> None:
    if _webhook_target():
        threading.Thread(
            target=_post_alert_webhook,
            args=(payload,),
            daemon=True,
            name="alert-webhook",
        ).start()
    if all(_telegram_target()):
        threading.Thread(
            target=_post_alert_telegram,
            args=(payload,),
            daemon=True,
            name="alert-telegram",
        ).start()


class _ProgressDetector:
    """Counts predicted frames so the browser can show live progress."""

    def __init__(self, inner: object, on_frame: object) -> None:
        self.inner = inner
        self.names = inner.names  # type: ignore[attr-defined]
        self._on_frame = on_frame

    def predict(self, frame: object, frame_index: int) -> list:
        out = self.inner.predict(frame, frame_index)  # type: ignore[attr-defined]
        self._on_frame()
        return out


def _run_job(job_id: str) -> None:
    with _JOB_SEM:
        try:
            meta = _get_job(job_id, include_secret=True)
        except HTTPException:
            return
        run_dir = Path(meta["run_dir"])
        stream_url = str(meta.get("stream_url") or "").strip()
        input_source: str | Path = stream_url if stream_url else Path(meta["input_path"])
        _update_job(job_id, status="processing", started_at=_now_iso(), error=None)
        processed = 0
        processed_lock = threading.Lock()

        def on_frame() -> None:
            nonlocal processed
            with processed_lock:
                processed += 1
                with _JOBS_LOCK:
                    job = _JOBS.get(job_id)
                    if job is not None:
                        job["processed"] = processed

        try:
            cfg = load_config()
            inf = cfg.get("inference", {})
            classes = load_classes()
            allowed = set(classes.get("names", {}).values())
            station = load_station("configs/stations/upload_demo.yaml")
            probe = dict(meta.get("probe") or {})
            if stream_url and (
                not probe.get("width") or not probe.get("height") or not probe.get("fps")
            ):
                probed = _probe_video(stream_url)
                if probed:
                    probed["stream"] = True
                    probe = {**probe, **probed}
                    meta["probe"] = probe
                    _update_job(job_id, probe=probe)
            probe_w = int(probe.get("width") or 0)
            probe_h = int(probe.get("height") or 0)
            if probe_w > 0 and probe_h > 0:
                work_w, work_h = fit_size(probe_w, probe_h, DEMO_MAX_SIDE)
            else:
                work_w, work_h = 0, 0
            scaled_zones = _scale_zones(meta.get("zones") or {}, work_w, work_h)
            if scaled_zones:
                station = replace(station, zones=scaled_zones)
            rules_doc = apply_station(load_rules(), station)
            engine = RulesEngine(rules_doc, classes)
            weights = resolve_path(inf.get("weights", "models/sop_yolo_best_v4.pt"))
            backend = _inference_backend(weights)
            effective_weights = weights.with_suffix(".onnx") if backend == "onnx" else weights
            if not effective_weights.is_file():
                raise RuntimeError(f"model weights not found: {effective_weights}")

            if backend == "onnx":
                base_detector = build_detector(
                    "onnx",
                    weights=weights.with_suffix(".onnx"),
                    names=classes.get("names", {}),
                    allowed_labels=allowed,
                    imgsz=DEMO_IMGSZ,
                    conf=float(inf.get("conf", 0.30)),
                    iou=float(inf.get("iou", 0.50)),
                )
            else:
                base_detector = build_detector(
                    "yolo",
                    weights=weights,
                    allowed_labels=allowed,
                    imgsz=DEMO_IMGSZ,
                    conf=float(inf.get("conf", 0.30)),
                    iou=float(inf.get("iou", 0.50)),
                    device="cpu",
                    half=False,
                )
            detector = _ProgressDetector(base_detector, on_frame)
            tracker = IoUTracker(
                iou_threshold=0.30,
                max_age_frames=30,
                move_norm_threshold=0.05,
                move_window_frames=30,
            )
            fps = float(probe.get("fps") or 0.0) or 25.0
            duration = float(probe.get("duration_s") or 0.0)
            max_frames = None
            if stream_url:
                stream_seconds = max(1.0, float(meta.get("analyzed_s") or DEMO_STREAM_SECONDS))
                max_frames = max(1, int(round(stream_seconds * fps)))
            elif DEMO_MAX_SECONDS > 0 and duration > 0 and duration > DEMO_MAX_SECONDS:
                max_frames = max(1, int(round(DEMO_MAX_SECONDS * fps)))

            public_base = (
                os.environ.get("GOPETROL_PUBLIC_URL", "").strip()
                or os.environ.get("RENDER_EXTERNAL_URL", "").strip()
            ).rstrip("/")

            def notify_alert(alert: object, row: dict[str, Any]) -> None:
                shot = str(row.get("screenshot") or "")
                screenshot_url = f"/api/jobs/{job_id}/screenshot/{Path(shot).name}" if shot else None
                if screenshot_url and public_base:
                    screenshot_url = f"{public_base}{screenshot_url}"
                _notify_alert(
                    {
                        "job_id": job_id,
                        "source": meta.get("filename"),
                        "alert_id": int(row.get("id") or 0),
                        "site_id": getattr(alert, "site_id", ""),
                        "timestamp": getattr(alert, "timestamp", 0.0),
                        "rule_id": getattr(alert, "rule_id", ""),
                        "rule_name": getattr(alert, "name", ""),
                        "severity": getattr(alert, "severity", ""),
                        "confidence": getattr(alert, "confidence", 0.0),
                        "states": getattr(alert, "states", {}),
                        "frame_id": getattr(alert, "frame_id", ""),
                        "screenshot_url": screenshot_url,
                        "created_at": _now_iso(),
                    }
                )

            pipeline = VideoPipeline(
                detector=detector,  # type: ignore[arg-type]
                engine=engine,
                station=station,
                tracker=tracker,
                sample_interval_s=DEMO_SAMPLE_INTERVAL_S,
                draw=True,
                model_version="yolo11m-v4-8class",
                max_frames=max_frames,
                max_side=DEMO_MAX_SIDE,
                on_alert=notify_alert,
            )
            summary = pipeline.run(input_source, run_dir, encode_browser=False)
            if summary.output_video and Path(summary.output_video).is_file():
                base_detector = None
                detector = None
                pipeline = None
                gc.collect()
                ensure_browser_playable(Path(summary.output_video))
            _update_job(
                job_id,
                status="done",
                finished_at=_now_iso(),
                processed=processed,
                summary=summary.to_dict(),
                alerts_by_rule=summary.alerts_by_rule,
                model_version="yolo11m-v4-8class",
                inference_backend=backend,
            )
        except Exception as exc:  # noqa: BLE001 - surface job failure to the UI
            _update_job(
                job_id,
                status="error",
                finished_at=_now_iso(),
                error=f"{type(exc).__name__}: {exc}",
                processed=processed,
            )


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    path = STATIC_DIR / "index.html"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="site not built")
    return FileResponse(path, media_type="text/html; charset=utf-8")


@app.get("/api/info")
def demo_info() -> dict:
    cfg = load_config()
    classes = load_classes()
    weights_path = resolve_path(cfg.get("inference", {}).get("weights", "models/sop_yolo_best_v4.pt"))
    return {
        "model": "YOLO11m",
        "weights": str(Path(cfg.get("inference", {}).get("weights", "")).name),
        "inference_backend": _inference_backend(weights_path),
        "classes": list(classes.get("names", {}).values()),
        "max_upload_mb": MAX_UPLOAD_MB,
        "demo_max_seconds": DEMO_MAX_SECONDS,
        "full_length": DEMO_MAX_SECONDS <= 0,
        "upload_zones": True,
        "storage": "ephemeral",
        "keepalive": bool(SELF_PING_URL),
        "sample_interval_s": DEMO_SAMPLE_INTERVAL_S,
        "imgsz": DEMO_IMGSZ,
        "max_side": DEMO_MAX_SIDE,
        "stream_seconds": DEMO_STREAM_SECONDS,
        "max_stream_seconds": MAX_STREAM_SECONDS,
        "alert_webhook": bool(_webhook_target()),
        "telegram_alerts": all(_telegram_target()),
        "extensions": sorted(ALLOWED_UPLOAD_EXT),
    }


@app.post("/api/jobs")
async def create_job(file: UploadFile = File(...), zones: str = Form("")) -> dict:
    original = Path(file.filename or "upload.mp4").name
    upload_zones = _parse_upload_zones(zones)
    ext = Path(original).suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXT:
        raise HTTPException(
            status_code=400,
            detail=f"unsupported video type '{ext or 'unknown'}' (allowed: {', '.join(sorted(ALLOWED_UPLOAD_EXT))})",
        )
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    job_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    run_dir = JOBS_DIR / job_id
    run_dir.mkdir(parents=True, exist_ok=False)
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(original).stem)[:60] or "upload"
    input_path = run_dir / f"input_{safe_stem}{ext}"

    size = 0
    try:
        with input_path.open("wb") as fh:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"file larger than {MAX_UPLOAD_MB} MB limit",
                    )
                fh.write(chunk)
    except HTTPException:
        input_path.unlink(missing_ok=True)
        raise
    finally:
        await file.close()

    if size == 0:
        input_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="uploaded file is empty")

    probe = _probe_video(input_path)
    if probe is None:
        input_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="could not open this file as a video")

    fps = float(probe["fps"])
    step = max(1, int(round(fps * DEMO_SAMPLE_INTERVAL_S)))
    duration_s = float(probe["duration_s"] or 0.0)
    analyzed_s = _analyzed_seconds(duration_s)
    est_frames = max(1, int(round(analyzed_s * fps)))
    estimated = max(1, math.ceil(est_frames / step))
    job = {
        "id": job_id,
        "filename": original,
        "source_type": "file",
        "size_bytes": size,
        "status": "queued",
        "created_at": _now_iso(),
        "started_at": None,
        "finished_at": None,
        "error": None,
        "processed": 0,
        "estimated": estimated,
        "probe": probe,
        "analyzed_s": round(analyzed_s, 2),
        "trimmed": bool(
            DEMO_MAX_SECONDS > 0 and duration_s > 0 and duration_s > DEMO_MAX_SECONDS + 0.05
        ),
        "zones": upload_zones,
        "zone_count": len(upload_zones),
        "settings": {
            "imgsz": DEMO_IMGSZ,
            "max_side": DEMO_MAX_SIDE,
            "sample_interval_s": DEMO_SAMPLE_INTERVAL_S,
            "demo_max_seconds": DEMO_MAX_SECONDS,
            "zones": list(upload_zones),
        },
        "run_dir": str(run_dir),
        "input_path": str(input_path),
    }
    with _JOBS_LOCK:
        _JOBS[job_id] = dict(job)
    _save_job(job)
    threading.Thread(target=_run_job, args=(job_id,), daemon=True).start()
    return {"id": job_id, "status": job["status"], "job": job}


@app.post("/api/jobs/stream")
def create_stream_job(
    url: str = Form(...),
    zones: str = Form(""),
    seconds: float | None = Form(None),
) -> dict:
    stream_url = _validate_stream_url(url)
    upload_zones = _parse_upload_zones(zones)
    window_s = DEMO_STREAM_SECONDS if seconds is None else float(seconds)
    window_s = min(max(1.0, window_s), MAX_STREAM_SECONDS)
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    job_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    run_dir = JOBS_DIR / job_id
    run_dir.mkdir(parents=True, exist_ok=False)
    estimated = max(1, math.ceil(window_s / max(0.1, DEMO_SAMPLE_INTERVAL_S)))
    job = {
        "id": job_id,
        "filename": _stream_display_name(stream_url),
        "source_type": "stream",
        "size_bytes": 0,
        "status": "queued",
        "created_at": _now_iso(),
        "started_at": None,
        "finished_at": None,
        "error": None,
        "processed": 0,
        "estimated": estimated,
        "probe": {
            "fps": 25.0,
            "frames": 0,
            "width": 0,
            "height": 0,
            "duration_s": 0.0,
            "stream": True,
        },
        "analyzed_s": round(window_s, 2),
        "trimmed": False,
        "zones": upload_zones,
        "zone_count": len(upload_zones),
        "settings": {
            "imgsz": DEMO_IMGSZ,
            "max_side": DEMO_MAX_SIDE,
            "sample_interval_s": DEMO_SAMPLE_INTERVAL_S,
            "demo_max_seconds": DEMO_MAX_SECONDS,
            "stream_seconds": round(window_s, 2),
            "zones": list(upload_zones),
        },
        "run_dir": str(run_dir),
        "input_path": "",
        "stream_url": stream_url,
    }
    with _JOBS_LOCK:
        _JOBS[job_id] = dict(job)
    _save_job(job)
    threading.Thread(target=_run_job, args=(job_id,), daemon=True).start()
    public_job = {k: v for k, v in job.items() if k != "stream_url"}
    return {"id": job_id, "status": job["status"], "job": public_job}


@app.get("/api/jobs")
def list_jobs(limit: int = 8) -> list[dict]:
    items: list[dict] = []
    if JOBS_DIR.is_dir():
        for meta in sorted(JOBS_DIR.glob("*/job.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                job = json.loads(meta.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            items.append(
                {
                    "id": job.get("id"),
                    "filename": job.get("filename"),
                    "status": job.get("status"),
                    "created_at": job.get("created_at"),
                    "alerts": (job.get("summary") or {}).get("alerts", 0),
                    "analyzed_s": job.get("analyzed_s"),
                }
            )
            if len(items) >= max(1, min(limit, 30)):
                break
    return items


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    return _get_job(job_id)


def _alerts_for(run_dir: Path, job_id: str) -> list[dict]:
    db = run_dir / "events.db"
    if not db.is_file():
        return []
    ensure_schema(db)
    with sqlite3.connect(db) as conn:
        conn.row_factory = sqlite3.Row
        rows = [dict(r) for r in conn.execute("SELECT * FROM alerts ORDER BY timestamp")]
    for row in rows:
        try:
            row["states"] = json.loads(row.get("states") or "{}")
        except json.JSONDecodeError:
            row["states"] = {}
        shot = row.get("screenshot") or ""
        row["screenshot_url"] = (
            f"/api/jobs/{job_id}/screenshot/{Path(shot).name}" if shot else None
        )
        crop = row.get("crop") or ""
        row["crop_url"] = f"/api/jobs/{job_id}/crop/{Path(crop).name}" if crop else None
    return rows


@app.get("/api/jobs/{job_id}/alerts")
def job_alerts(job_id: str) -> list[dict]:
    job = _get_job(job_id)
    return _alerts_for(Path(job["run_dir"]), job_id)


@app.patch("/api/jobs/{job_id}/alerts/{alert_id}/review")
def job_review_alert(job_id: str, alert_id: int, status: str, note: str = "") -> dict:
    job = _get_job(job_id)
    db = Path(job["run_dir"]) / "events.db"
    if not db.is_file():
        raise HTTPException(status_code=404, detail="events.db not found")
    try:
        update_review(db, alert_id, status, note)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"status": "ok", "alert_id": alert_id, "review_status": status}


@app.post("/api/jobs/{job_id}/alerts/{alert_id}/verify")
def job_verify_alert(job_id: str, alert_id: int, apply: bool = False) -> dict:
    job = _get_job(job_id)
    run_dir = Path(job["run_dir"])
    db = run_dir / "events.db"
    if not db.is_file():
        raise HTTPException(status_code=404, detail="events.db not found")
    ensure_schema(db)
    with sqlite3.connect(db) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM alerts WHERE id = ?", (alert_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="alert not found")
    alert = dict(row)
    image = pick_evidence(alert)
    if image is None:
        raise HTTPException(status_code=404, detail="no evidence image for this alert")
    try:
        verifier = build_verifier(load_config().get("vlm", {}))
    except VLMError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if verifier is None:
        raise HTTPException(status_code=503, detail="VLM verifier is disabled")
    try:
        verdict = verifier.verify(image)
    except VLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    suggestion = verdict.suggested_review
    applied = False
    if apply and suggestion != "pending":
        existing_note = str(alert.get("review_note") or "").strip()
        note = f"{existing_note}\n{verdict.summary()}".strip()
        update_review(db, alert_id, suggestion, note)
        applied = True
    return {
        "status": "ok",
        "alert_id": alert_id,
        "verdict": {
            "clamp": verdict.clamp,
            "confidence": verdict.confidence,
            "reason": verdict.reason,
            "model": verdict.model,
            "latency_s": round(verdict.latency_s, 3),
        },
        "suggested_review": suggestion,
        "applied": applied,
    }


@app.get("/api/jobs/{job_id}/video")
def job_video(job_id: str) -> FileResponse:
    job = _get_job(job_id)
    path = Path(job["run_dir"]) / "annotated.mp4"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="annotated video not ready")
    return FileResponse(path, media_type="video/mp4")


@app.get("/api/jobs/{job_id}/events.csv")
def job_csv(job_id: str) -> FileResponse:
    job = _get_job(job_id)
    path = Path(job["run_dir"]) / "events.csv"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="violation log not ready")
    return FileResponse(path, media_type="text/csv", filename=f"{job_id}_violations.csv")


def _job_media(job_id: str, folder: str, name: str) -> FileResponse:
    if Path(name).name != name:
        raise HTTPException(status_code=400, detail="invalid file name")
    job = _get_job(job_id)
    path = Path(job["run_dir"]) / folder / name
    if not path.is_file():
        raise HTTPException(status_code=404, detail="file not found")
    return FileResponse(path, media_type="image/jpeg")


@app.get("/api/jobs/{job_id}/screenshot/{name}")
def job_screenshot(job_id: str, name: str) -> FileResponse:
    return _job_media(job_id, "screenshots", name)


@app.get("/api/jobs/{job_id}/crop/{name}")
def job_crop_file(job_id: str, name: str) -> FileResponse:
    return _job_media(job_id, "crops", name)


app.mount("/assets", StaticFiles(directory=STATIC_DIR / "assets"), name="assets")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
