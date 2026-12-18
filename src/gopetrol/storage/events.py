"""Violation log: SQLite + CSV + screenshot/evidence crops per alert.

Three outputs on purpose: SQLite for the dashboard/API, CSV for the client's
spreadsheet, JPEGs for evidence. Screenshots are the raw frame at alert time;
crops zoom the tanker and clamp so a reviewer can confirm or dismiss quickly.
"""

from __future__ import annotations

import csv
import json
import re
import sqlite3
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from gopetrol.rules.types import Alert, Detection

REVIEW_STATUSES = ("pending", "confirmed", "dismissed")

SCHEMA = """
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp REAL NOT NULL,
    site_id TEXT NOT NULL,
    rule_id TEXT NOT NULL,
    rule_name TEXT NOT NULL,
    severity TEXT NOT NULL,
    confidence REAL NOT NULL,
    states TEXT NOT NULL,
    screenshot TEXT,
    crop TEXT,
    clamp_crop TEXT,
    frame_id TEXT,
    model_version TEXT,
    detector TEXT,
    review_status TEXT NOT NULL DEFAULT 'pending',
    review_note TEXT NOT NULL DEFAULT '',
    reviewed_at TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_alerts_ts ON alerts(timestamp);
"""

# Columns added after the first schema version. Keep this idempotent so old run
# databases can still be reviewed in the dashboard.
MIGRATIONS: dict[str, str] = {
    "crop": "TEXT",
    "clamp_crop": "TEXT",
    "review_status": "TEXT NOT NULL DEFAULT 'pending'",
    "review_note": "TEXT NOT NULL DEFAULT ''",
    "reviewed_at": "TEXT",
}

CSV_FIELDS = [
    "id",
    "timestamp",
    "site_id",
    "rule_id",
    "rule_name",
    "severity",
    "confidence",
    "states",
    "screenshot",
    "crop",
    "clamp_crop",
    "frame_id",
    "model_version",
    "detector",
    "review_status",
    "review_note",
    "reviewed_at",
]


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def _union_box(
    boxes: Sequence[tuple[float, float, float, float]],
) -> tuple[float, float, float, float] | None:
    if not boxes:
        return None
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def _expand_box(
    box: tuple[float, float, float, float],
    frame: np.ndarray,
    fraction: float,
    min_pad: float = 0.0,
) -> tuple[int, int, int, int]:
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = box
    pad = max((x2 - x1) * fraction, (y2 - y1) * fraction, min_pad)
    return (
        max(0, int(x1 - pad)),
        max(0, int(y1 - pad)),
        min(width, int(x2 + pad + 0.5)),
        min(height, int(y2 + pad + 0.5)),
    )


def _crop(frame: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray | None:
    x1, y1, x2, y2 = box
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return frame[y1:y2, x1:x2]


def _evidence_crops(
    frame: np.ndarray,
    detections: Sequence[Detection],
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return (tanker context crop, clamp close-up crop)."""
    tanker_boxes = [d.box for d in detections if d.label == "tanker"]
    tanker_crop = None
    tanker_union = _union_box(tanker_boxes)
    if tanker_union is not None:
        tanker_crop = _crop(frame, _expand_box(tanker_union, frame, 0.15, 12))

    clamp_boxes = [
        d.box
        for d in detections
        if "clamp" in d.label
        or (d.fine_label is not None and "clamp" in d.fine_label)
    ]
    clamp_crop = None
    clamp_union = _union_box(clamp_boxes)
    if clamp_union is not None:
        # A close-up: expand by 2x the clamp box, with at least 32 px of context.
        clamp_crop = _crop(frame, _expand_box(clamp_union, frame, 2.0, 32))
    return tanker_crop, clamp_crop


def ensure_schema(db_path: str | Path) -> None:
    """Add review/evidence columns to old run databases in place."""
    path = Path(db_path)
    if not path.is_file():
        return
    with sqlite3.connect(path) as conn:
        existing = {row[1] for row in conn.execute("PRAGMA table_info(alerts)")}
        for name, ddl in MIGRATIONS.items():
            if name not in existing:
                conn.execute(f"ALTER TABLE alerts ADD COLUMN {name} {ddl}")
        conn.commit()


def update_review(
    db_path: str | Path,
    alert_id: int,
    status: str,
    note: str = "",
) -> None:
    """Set an alert's review status. Only the three product states are allowed."""
    if status not in REVIEW_STATUSES:
        raise ValueError(f"review status must be one of {REVIEW_STATUSES}")
    ensure_schema(db_path)
    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute(
            "UPDATE alerts SET review_status = ?, review_note = ?, "
            "reviewed_at = datetime('now') WHERE id = ?",
            (status, note, int(alert_id)),
        )
        if cursor.rowcount == 0:
            raise KeyError(f"alert not found: {alert_id}")
        conn.commit()


def load_alerts(db_path: str | Path) -> list[dict]:
    ensure_schema(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(row) for row in conn.execute("SELECT * FROM alerts ORDER BY timestamp")]


class EventStore:
    def __init__(
        self,
        out_dir: str | Path,
        site_id: str,
        model_version: str = "",
        detector: str = "",
    ) -> None:
        self.out_dir = Path(out_dir).resolve()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.screenshots_dir = self.out_dir / "screenshots"
        self.screenshots_dir.mkdir(exist_ok=True)
        self.crops_dir = self.out_dir / "crops"
        self.crops_dir.mkdir(exist_ok=True)
        for stale in self.screenshots_dir.glob("*.jpg"):
            stale.unlink()
        for stale in self.crops_dir.glob("*.jpg"):
            stale.unlink()
        self.db_path = self.out_dir / "events.db"
        self.csv_path = self.out_dir / "events.csv"
        self.site_id = site_id
        self.model_version = model_version
        self.detector = detector
        self._conn = sqlite3.connect(self.db_path)
        self._conn.execute("DROP TABLE IF EXISTS alerts")
        self._conn.executescript(SCHEMA)
        self._conn.commit()
        self._csv_file = self.csv_path.open("w", newline="", encoding="utf-8")
        self._csv = csv.DictWriter(self._csv_file, fieldnames=CSV_FIELDS)
        self._csv.writeheader()
        self._csv_file.flush()

    def add(
        self,
        alert: Alert,
        frame: np.ndarray | None = None,
        detections: Sequence[Detection] | None = None,
    ) -> dict[str, str]:
        screenshot = ""
        crop_path = ""
        clamp_crop_path = ""
        if frame is not None:
            name = f"{alert.timestamp:010.2f}_{_safe(alert.rule_id)}.jpg"
            path = self.screenshots_dir / name
            cv2.imwrite(str(path), frame)
            screenshot = str(path)

            tanker_crop, clamp_crop = _evidence_crops(frame, detections or ())
            if tanker_crop is not None:
                crop_file = self.crops_dir / f"{alert.timestamp:010.2f}_{_safe(alert.rule_id)}_context.jpg"
                cv2.imwrite(str(crop_file), tanker_crop)
                crop_path = str(crop_file)
            if clamp_crop is not None:
                clamp_file = self.crops_dir / f"{alert.timestamp:010.2f}_{_safe(alert.rule_id)}_clamp.jpg"
                cv2.imwrite(str(clamp_file), clamp_crop)
                clamp_crop_path = str(clamp_file)

        states = json.dumps(dict(sorted(alert.states.items())), separators=(",", ":"))
        cursor = self._conn.execute(
            """INSERT INTO alerts
               (timestamp, site_id, rule_id, rule_name, severity, confidence,
                states, screenshot, crop, clamp_crop, frame_id, model_version,
                detector)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                alert.timestamp,
                alert.site_id,
                alert.rule_id,
                alert.name,
                alert.severity,
                alert.confidence,
                states,
                screenshot,
                crop_path,
                clamp_crop_path,
                alert.frame_id,
                self.model_version,
                self.detector,
            ),
        )
        alert_id = int(cursor.lastrowid)
        self._conn.commit()
        row = {
            "id": str(alert_id),
            "timestamp": f"{alert.timestamp:.3f}",
            "site_id": alert.site_id,
            "rule_id": alert.rule_id,
            "rule_name": alert.name,
            "severity": alert.severity,
            "confidence": f"{alert.confidence:.4f}",
            "states": states,
            "screenshot": screenshot,
            "crop": crop_path,
            "clamp_crop": clamp_crop_path,
            "frame_id": alert.frame_id or "",
            "model_version": self.model_version,
            "detector": self.detector,
            "review_status": "pending",
            "review_note": "",
            "reviewed_at": "",
        }
        self._csv.writerow(row)
        self._csv_file.flush()
        return row

    def close(self) -> None:
        self._conn.close()
        self._csv_file.close()

    def __enter__(self) -> "EventStore":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
