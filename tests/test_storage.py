"""Storage tests: evidence crops and pending/confirmed/dismissed review state."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np

from gopetrol.rules.types import Alert, Detection
from gopetrol.storage.events import (
    REVIEW_STATUSES,
    EventStore,
    ensure_schema,
    load_alerts,
    update_review,
)


def make_alert() -> Alert:
    return Alert(
        rule_id="grounding_unverified",
        name="Grounding state unverified",
        severity="warning",
        site_id="site1",
        timestamp=12.5,
        started_at=2.0,
        states={"unloading_active": True, "clamp_visible": False},
        frame_id="250",
        confidence=0.75,
    )


def test_store_writes_evidence_crops_and_review_columns(tmp_path: Path) -> None:
    frame = np.zeros((120, 240, 3), dtype=np.uint8)
    detections = (
        Detection("tanker", 0.9, (20.0, 20.0, 180.0, 110.0)),
        Detection(
            "grounding_clamp",
            0.8,
            (90.0, 60.0, 104.0, 74.0),
            fine_label="clamp_disconnected",
        ),
    )
    store = EventStore(tmp_path, "site1", model_version="test", detector="scripted")
    row = store.add(make_alert(), frame, detections)
    store.close()

    assert row["review_status"] == "pending"
    assert Path(row["screenshot"]).is_file()
    assert Path(row["crop"]).is_file()
    assert Path(row["clamp_crop"]).is_file()
    assert (tmp_path / "crops").is_dir()

    with sqlite3.connect(tmp_path / "events.db") as conn:
        columns = {r[1] for r in conn.execute("PRAGMA table_info(alerts)")}
    assert {"crop", "clamp_crop", "review_status", "review_note", "reviewed_at"} <= columns

    rows = load_alerts(tmp_path / "events.db")
    assert len(rows) == 1
    assert rows[0]["review_status"] == "pending"
    assert rows[0]["rule_id"] == "grounding_unverified"


def test_update_review_persists_status_and_note(tmp_path: Path) -> None:
    store = EventStore(tmp_path, "site1")
    row = store.add(make_alert(), np.zeros((20, 20, 3), dtype=np.uint8), ())
    store.close()

    update_review(tmp_path / "events.db", int(row["id"]), "confirmed", "operator saw clamp")
    rows = load_alerts(tmp_path / "events.db")
    assert rows[0]["review_status"] == "confirmed"
    assert rows[0]["review_note"] == "operator saw clamp"
    assert rows[0]["reviewed_at"]


def test_invalid_review_status_is_rejected(tmp_path: Path) -> None:
    store = EventStore(tmp_path, "site1")
    row = store.add(make_alert(), np.zeros((20, 20, 3), dtype=np.uint8), ())
    store.close()

    try:
        update_review(tmp_path / "events.db", int(row["id"]), "maybe")
    except ValueError as exc:
        assert "review status" in str(exc)
    else:
        raise AssertionError("invalid review status was accepted")

    assert set(REVIEW_STATUSES) == {"pending", "confirmed", "dismissed"}


def test_old_database_is_migrated_in_place(tmp_path: Path) -> None:
    db = tmp_path / "events.db"
    with sqlite3.connect(db) as conn:
        conn.execute(
            """CREATE TABLE alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL,
                site_id TEXT NOT NULL,
                rule_id TEXT NOT NULL,
                rule_name TEXT NOT NULL,
                severity TEXT NOT NULL,
                confidence REAL NOT NULL,
                states TEXT NOT NULL,
                screenshot TEXT,
                frame_id TEXT,
                model_version TEXT,
                detector TEXT,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            )"""
        )
        conn.execute(
            """INSERT INTO alerts
               (timestamp, site_id, rule_id, rule_name, severity, confidence, states)
               VALUES (1.0, 'site1', 'grounding_missing', 'old', 'critical', 0.5, '{}')"""
        )
        conn.commit()

    ensure_schema(db)
    update_review(db, 1, "dismissed", "false alarm")
    rows = load_alerts(db)
    assert rows[0]["review_status"] == "dismissed"
    assert rows[0]["review_note"] == "false alarm"
