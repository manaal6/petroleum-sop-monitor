from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path

import cv2
import numpy as np
import pytest

from gopetrol.inference.detector import ScriptedDetector
from gopetrol.inference.pipeline import VideoPipeline, fit_size, redact_source
from gopetrol.inference.tracker import IoUTracker
from gopetrol.rules.engine import RulesEngine
from gopetrol.station import StationConfig

ZONE = ((120.0, 50.0), (300.0, 50.0), (300.0, 220.0), (120.0, 220.0))


def _write_clip(path: Path, frames: int = 60, fps: int = 10) -> None:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), float(fps), (320, 240)
    )
    assert writer.isOpened()
    for _ in range(frames):
        writer.write(np.full((240, 320, 3), 40, dtype=np.uint8))
    writer.release()


def _write_script(path: Path, frames: int) -> None:
    payload = {}
    for i in range(frames):
        payload[str(i)] = [
            {"label": "tanker", "confidence": 0.9, "box": [10, 10, 110, 110]},
            {"label": "discharge_hose", "confidence": 0.8, "box": [100, 60, 120, 80]},
            {"label": "person", "confidence": 0.9, "box": [150, 100, 170, 160]},
        ]
    path.write_text(json.dumps({"frames": payload}), encoding="utf-8")


def _write_fine_script(path: Path, frames: int) -> None:
    payload = {}
    for i in range(frames):
        payload[str(i)] = [
            {"label": "tanker_stopped_true", "confidence": 0.9, "box": [10, 10, 110, 110]},
            {"label": "discharge_connected", "confidence": 0.8, "box": [100, 60, 120, 80]},
            {"label": "staff_standing", "confidence": 0.9, "box": [150, 100, 170, 160]},
        ]
    path.write_text(json.dumps({"frames": payload}), encoding="utf-8")


def _engine() -> RulesEngine:
    rules = {
        "geometry": {"hose_to_tanker_max": 0.5},
        "smoothing": {
            "window_frames": 5,
            "presence_min_hits": 1,
            "min_consecutive_frames": 2,
            "min_duration_s": 0.0,
        },
        "sparse_mode": {"enabled": False},
        "rules": [
            {
                "id": "grounding_missing",
                "name": "Grounding",
                "severity": "critical",
                "sustain_s": 0.4,
                "cooldown_s": 0.0,
                "when": {"all": ["unloading_active"], "none": ["clamp_connected"]},
            },
            {
                "id": "restricted_zone_intrusion",
                "name": "Zone",
                "severity": "critical",
                "sustain_s": 0.0,
                "cooldown_s": 0.0,
                "when": {
                    "all": ["unloading_active"],
                    "any": ["person_in_restricted_zone"],
                },
            },
        ],
    }
    return RulesEngine(rules, {"steps": {}})


def test_pipeline_runs_end_to_end_and_writes_outputs(tmp_path: Path) -> None:
    video = tmp_path / "clip.avi"
    script = tmp_path / "dets.json"
    _write_clip(video)
    _write_script(script, 60)

    station = StationConfig(site_id="test_site", zones={"restricted_zone": ZONE})
    notified: list[tuple[str, str]] = []
    pipeline = VideoPipeline(
        detector=ScriptedDetector(script),
        engine=_engine(),
        station=station,
        tracker=IoUTracker(),
        sample_interval_s=0.5,
        model_version="test",
        on_alert=lambda alert, row: notified.append((alert.rule_id, row["id"])),
    )
    out = tmp_path / "run"
    summary = pipeline.run(video, out)

    assert summary.frames_processed == 12
    assert len(notified) == summary.alerts
    assert notified
    assert summary.alerts >= 2
    assert summary.alerts_by_rule.get("grounding_missing", 0) >= 1
    assert summary.alerts_by_rule.get("restricted_zone_intrusion", 0) >= 1
    assert (out / "events.csv").is_file()
    assert (out / "events.db").is_file()
    assert (out / "summary.json").is_file()
    assert (out / "annotated.mp4").stat().st_size > 0
    assert list((out / "screenshots").glob("*.jpg"))
    assert (out / "crops").is_dir()

    with (out / "events.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == summary.alerts
    assert all(float(r["confidence"]) > 0 for r in rows)

    with sqlite3.connect(out / "events.db") as conn:
        count = conn.execute("SELECT COUNT(*) FROM alerts").fetchone()[0]
    assert count == summary.alerts


def test_pipeline_maps_fine_labels_to_coarse_objects(tmp_path: Path) -> None:
    video = tmp_path / "clip.avi"
    script = tmp_path / "fine_dets.json"
    _write_clip(video)
    _write_fine_script(script, 60)

    station = StationConfig(site_id="test_site", zones={})
    pipeline = VideoPipeline(
        detector=ScriptedDetector(script),
        engine=_engine(),
        station=station,
        tracker=IoUTracker(),
        sample_interval_s=0.5,
        draw=False,
        model_version="test",
    )
    summary = pipeline.run(video, tmp_path / "fine_run")

    assert summary.alerts_by_rule.get("grounding_missing", 0) >= 1


def test_fit_size_preserves_aspect_ratio() -> None:
    assert fit_size(1920, 1080, 960) == (960, 540)
    assert fit_size(1080, 1920, 960) == (540, 960)
    assert fit_size(640, 360, 960) == (640, 360)
    assert fit_size(1920, 1080, 0) == (1920, 1080)


def test_redact_source_hides_stream_credentials() -> None:
    assert redact_source("rtsp://user:secret@camera.local/stream") == "rtsp://***@camera.local/stream"
    assert redact_source("rtsp://camera.local/stream") == "rtsp://camera.local/stream"
    assert redact_source("clip.mp4") == "clip.mp4"


def test_pipeline_caps_output_resolution(tmp_path: Path) -> None:
    video = tmp_path / "clip.avi"
    script = tmp_path / "dets.json"
    _write_clip(video, frames=10)
    _write_script(script, 10)

    station = StationConfig(site_id="test_site", zones={})
    pipeline = VideoPipeline(
        detector=ScriptedDetector(script),
        engine=_engine(),
        station=station,
        sample_interval_s=0.5,
        draw=True,
        model_version="test",
        max_side=160,
    )
    out = tmp_path / "capped"
    pipeline.run(video, out)

    cap = cv2.VideoCapture(str(out / "annotated.mp4"))
    try:
        assert cap.isOpened()
        assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 160
        assert int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 120
    finally:
        cap.release()


def test_scripted_detector_rejects_unknown_labels(tmp_path: Path) -> None:
    script = tmp_path / "dets.json"
    script.write_text(
        json.dumps({"frames": {"0": [{"label": "unicorn", "confidence": 1, "box": [0, 0, 1, 1]}]}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown labels"):
        ScriptedDetector(script, allowed_labels={"person"})
