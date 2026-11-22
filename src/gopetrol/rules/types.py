"""Shared types for the rules layer.

Deliberately independent of the detector: a tracker/annotator converts model
output into Detection/Observation, and the rules engine consumes only these.
That is what makes the rules testable without a model or a GPU.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
    track_id: int | None = None


@dataclass(frozen=True)
class Observation:
    timestamp: float  # seconds
    site_id: str
    detections: tuple[Detection, ...] = ()
    step: str | None = None  # macro SOP step from the step classifier, if any
    tanker_moving: bool = False  # computed by the tracker from displacement
    frame_id: str | None = None


@dataclass(frozen=True)
class Alert:
    rule_id: str
    name: str
    severity: str
    site_id: str
    timestamp: float
    started_at: float
    states: dict[str, bool]
    frame_id: str | None = None
