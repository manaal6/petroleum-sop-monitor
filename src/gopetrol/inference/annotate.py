"""Draw boxes, active states, current step and alert banner on a frame."""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

import cv2
import numpy as np

from gopetrol.rules.types import Alert, Detection

COLORS: dict[str, tuple[int, int, int]] = {
    "tanker": (0, 140, 255),
    "person": (0, 200, 0),
    "grounding_clamp": (255, 0, 255),
    "fire_extinguisher": (0, 0, 255),
    "discharge_hose": (255, 200, 0),
    "fire": (0, 0, 255),
    "smoke": (150, 150, 150),
    "nozzle": (0, 255, 255),
}
DEFAULT_COLOR = (210, 210, 210)
SEVERITY_COLOR = {"critical": (0, 0, 255), "warning": (0, 165, 255), "info": (0, 200, 0)}
SHOW_STATES = (
    "unloading_active",
    "clamp_connected",
    "hose_connected",
    "extinguisher_deployed",
    "personnel_present",
    "tanker_moving",
)


def _text(frame: np.ndarray, text: str, org: tuple[int, int], color: tuple[int, int, int], scale: float = 0.55) -> None:
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def annotate(
    frame: np.ndarray,
    detections: Sequence[Detection],
    states: Mapping[str, bool] | None = None,
    step: str | None = None,
    alerts: Iterable[Alert] = (),
) -> np.ndarray:
    """Draw in place and return the frame (no copy, for throughput)."""
    for det in detections:
        x1, y1, x2, y2 = (int(round(v)) for v in det.box)
        color = COLORS.get(det.label, DEFAULT_COLOR)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        tag = f"{det.fine_label or det.label} {det.confidence:.2f}"
        if det.track_id is not None:
            tag += f" #{det.track_id}"
        _text(frame, tag, (x1, max(14, y1 - 6)), color)

    states = states or {}
    active = [name for name in SHOW_STATES if states.get(name)]
    for i, name in enumerate(active[:6]):
        _text(frame, name, (12, 24 + i * 20), (0, 220, 0))
    if step:
        _text(frame, f"step: {step}", (12, 24 + len(active[:6]) * 20), (0, 220, 220))

    last = None
    for alert in alerts:
        last = alert
    if last is not None:
        color = SEVERITY_COLOR.get(last.severity, (0, 0, 255))
        banner = f"{last.severity.upper()}: {last.name}"
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, h - 34), (w, h), color, -1)
        _text(frame, banner, (12, h - 12), (255, 255, 255), scale=0.6)
    return frame
