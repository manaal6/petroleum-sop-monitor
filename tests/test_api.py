"""API tests for the review workflow."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

import app.api as api
from gopetrol.rules.types import Alert
from gopetrol.storage.events import EventStore
from gopetrol.vlm import VLMVerdict


def make_alert() -> Alert:
    return Alert(
        rule_id="grounding_unverified",
        name="Grounding state unverified",
        severity="warning",
        site_id="site1",
        timestamp=3.0,
        started_at=1.0,
        states={"unloading_active": True},
        frame_id="30",
        confidence=0.6,
    )


def test_alerts_endpoint_and_review_workflow(tmp_path: Path, monkeypatch) -> None:
    store = EventStore(tmp_path, "site1")
    row = store.add(make_alert(), np.zeros((40, 80, 3), dtype=np.uint8), ())
    store.close()

    monkeypatch.setattr(api, "_ACTIVE_RUN", tmp_path)
    client = TestClient(api.app)

    response = client.get("/alerts")
    assert response.status_code == 200
    alerts = response.json()
    assert len(alerts) == 1
    assert alerts[0]["review_status"] == "pending"

    response = client.patch(
        f"/alerts/{row['id']}/review",
        params={"status": "confirmed", "note": "operator confirmed"},
    )
    assert response.status_code == 200
    assert response.json()["review_status"] == "confirmed"

    response = client.get("/alerts.csv")
    assert response.status_code == 200
    assert "confirmed" in response.text
    assert "operator confirmed" in response.text


def test_verify_endpoint_applies_suggestion(tmp_path: Path, monkeypatch) -> None:
    store = EventStore(tmp_path, "site1")
    row = store.add(make_alert(), np.zeros((40, 80, 3), dtype=np.uint8), ())
    store.close()

    class FakeVerifier:
        def verify(self, image_path):  # noqa: ANN001, ANN202
            assert Path(image_path).is_file()
            return VLMVerdict(
                clamp="disconnected",
                confidence=0.87,
                reason="clip hanging",
                model="fake-vlm",
            )

    monkeypatch.setattr(api, "_ACTIVE_RUN", tmp_path)
    monkeypatch.setattr(api, "build_verifier", lambda config: FakeVerifier())
    client = TestClient(api.app)

    response = client.post(f"/alerts/{row['id']}/verify?apply=true")
    assert response.status_code == 200
    body = response.json()
    assert body["verdict"]["clamp"] == "disconnected"
    assert body["suggested_review"] == "confirmed"
    assert body["applied"] is True

    alerts = client.get("/alerts").json()
    assert alerts[0]["review_status"] == "confirmed"
    assert "VLM: clamp disconnected" in alerts[0]["review_note"]


def test_verify_endpoint_returns_503_when_disabled(tmp_path: Path, monkeypatch) -> None:
    store = EventStore(tmp_path, "site1")
    row = store.add(make_alert(), np.zeros((40, 80, 3), dtype=np.uint8), ())
    store.close()

    monkeypatch.setattr(api, "_ACTIVE_RUN", tmp_path)
    monkeypatch.setattr(api, "build_verifier", lambda config: None)
    client = TestClient(api.app)
    response = client.post(f"/alerts/{row['id']}/verify")
    assert response.status_code == 503


def test_review_endpoint_rejects_invalid_status(tmp_path: Path, monkeypatch) -> None:
    store = EventStore(tmp_path, "site1")
    row = store.add(make_alert(), np.zeros((40, 80, 3), dtype=np.uint8), ())
    store.close()

    monkeypatch.setattr(api, "_ACTIVE_RUN", tmp_path)
    client = TestClient(api.app)
    response = client.patch(
        f"/alerts/{row['id']}/review",
        params={"status": "maybe"},
    )
    assert response.status_code == 400


def test_upload_site_and_info_are_served() -> None:
    client = TestClient(api.app)
    page = client.get("/")
    assert page.status_code == 200
    assert "Petroleum Station SOP Monitor" in page.text
    info = client.get("/api/info")
    assert info.status_code == 200
    body = info.json()
    assert body["weights"]
    assert body["sample_interval_s"] > 0
    assert "tanker" in body["classes"]
    assert body["upload_zones"] is True
    assert body["full_length"] is True
    assert body["demo_max_seconds"] == 0


def test_upload_zone_validation_and_scaling() -> None:
    raw = '{"restricted_zone": [[0.1, 0.2], [0.5, 0.2], [0.5, 0.8]], "pump_zone": [[0, 0], [1, 0], [0.5, 1]]}'
    zones = api._parse_upload_zones(raw)
    assert set(zones) == {"restricted_zone", "pump_zone"}
    scaled = api._scale_zones(zones, 1280, 720)
    assert scaled["restricted_zone"][0] == (128.0, 144.0)
    assert scaled["pump_zone"][2] == (640.0, 720.0)
    assert api._parse_upload_zones("") == {}


def test_upload_zone_rejects_bad_payloads() -> None:
    import pytest
    from fastapi import HTTPException

    for bad in (
        "{",
        "[]",
        '{"other_zone": [[0, 0], [1, 0], [0, 1]]}',
        '{"pump_zone": [[0, 0], [1, 0]]}',
        '{"pump_zone": [[0, 0], [1, 0], [2, 0]]}',
    ):
        with pytest.raises(HTTPException) as exc:
            api._parse_upload_zones(bad)
        assert exc.value.status_code == 400


def test_analyzed_seconds_respects_optional_cap(monkeypatch) -> None:
    monkeypatch.setattr(api, "DEMO_MAX_SECONDS", 0.0)
    assert api._analyzed_seconds(180.0) == 180.0
    monkeypatch.setattr(api, "DEMO_MAX_SECONDS", 45.0)
    assert api._analyzed_seconds(180.0) == 45.0
    assert api._analyzed_seconds(12.0) == 12.0


def test_stream_job_creation_hides_credentials(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(api, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(api, "_run_job", lambda job_id: None)
    client = TestClient(api.app)

    response = client.post(
        "/api/jobs/stream",
        data={"url": "rtsp://user:secret@camera.local/live", "seconds": "5"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["job"]["source_type"] == "stream"
    assert payload["job"]["analyzed_s"] == 5.0
    assert payload["job"]["filename"] == "Stream rtsp://***@camera.local/live"
    assert "stream_url" not in payload["job"]

    fetched = client.get(f"/api/jobs/{payload['id']}")
    assert fetched.status_code == 200
    assert "stream_url" not in fetched.json()

    bad = client.post("/api/jobs/stream", data={"url": "ftp://camera.local/live"})
    assert bad.status_code == 400


def test_webhook_posts_alert_json(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class FakeResponse:
        def read(self, amount: int = 1) -> bytes:
            return b"ok"

        def __enter__(self) -> "FakeResponse":
            return self

        def __exit__(self, *exc: object) -> bool:
            return False

    def fake_urlopen(request, timeout=10):  # noqa: ANN001, ANN202
        captured["url"] = request.full_url
        captured["body"] = json.loads(request.data.decode("utf-8"))
        captured["content_type"] = request.get_header("Content-type")
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr(api, "ALERT_WEBHOOK_URL", "https://alerts.example/hook")
    monkeypatch.setattr(api.urllib.request, "urlopen", fake_urlopen)
    api._post_alert_webhook({"job_id": "job1", "rule_id": "no_extinguisher"})

    assert captured["url"] == "https://alerts.example/hook"
    assert captured["body"] == {"job_id": "job1", "rule_id": "no_extinguisher"}
    assert captured["content_type"] == "application/json"
    assert captured["timeout"] == 10


def test_telegram_posts_alert_message(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class FakeResponse:
        def read(self, amount: int = 1) -> bytes:
            return b'{"ok":true}'

        def __enter__(self) -> "FakeResponse":
            return self

        def __exit__(self, *exc: object) -> bool:
            return False

    def fake_urlopen(request, timeout=10):  # noqa: ANN001, ANN202
        captured["url"] = request.full_url
        captured["body"] = json.loads(request.data.decode("utf-8"))
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setenv("GOPETROL_TELEGRAM_BOT_TOKEN", "123:abc")
    monkeypatch.setenv("GOPETROL_TELEGRAM_CHAT_ID", "999")
    monkeypatch.setattr(api.urllib.request, "urlopen", fake_urlopen)
    api._post_alert_telegram(
        {
            "job_id": "job1",
            "source": "clip.mp4",
            "rule_id": "grounding_missing",
            "rule_name": "Grounding clamp not connected",
            "severity": "high",
            "confidence": 0.82,
            "timestamp": 12.0,
            "states": {"clamp_connected": False, "hose_connected": True},
            "screenshot_url": "https://example.test/shot.jpg",
        }
    )

    assert captured["url"] == "https://api.telegram.org/bot123:abc/sendMessage"
    assert captured["timeout"] == 10
    body = captured["body"]
    assert body["chat_id"] == "999"
    assert body["disable_web_page_preview"] is True
    assert "[HIGH] Grounding clamp not connected" in body["text"]
    assert "Confidence: 82%" in body["text"]
    assert "hose_connected=yes" in body["text"]
    assert "clamp_connected=no" in body["text"]
    assert "https://example.test/shot.jpg" in body["text"]
