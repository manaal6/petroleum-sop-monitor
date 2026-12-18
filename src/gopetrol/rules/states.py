"""Derive relational states from detector boxes.

A box can hold a `grounding_clamp`; it cannot hold "connected". Connection is a
relation between a clamp and a tanker, so it is computed here from normalised
distance, then smoothed over time by the engine.
"""

from __future__ import annotations

import math
from typing import Mapping

from gopetrol.rules.labels import FINE_STATE_VALUES, coarse_label
from gopetrol.rules.types import Detection, Observation

# state -> (detector class that evidences it, geometry threshold key)
PRESENCE_STATES: dict[str, tuple[str, str]] = {
    "clamp_connected": ("grounding_clamp", "clamp_to_tanker_max"),
    "hose_connected": ("discharge_hose", "hose_to_tanker_max"),
    "extinguisher_deployed": ("fire_extinguisher", "extinguisher_to_tanker_max"),
    "personnel_present": ("person", "person_to_tanker_max"),
}


def center(box: tuple[float, float, float, float]) -> tuple[float, float]:
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def diagonal(box: tuple[float, float, float, float]) -> float:
    x1, y1, x2, y2 = box
    return math.hypot(max(x2 - x1, 0.0), max(y2 - y1, 0.0))


def normalized_distance(a: Detection, b: Detection) -> float:
    """Centre distance divided by the reference box diagonal.

    Scale-free: the same threshold works near and far from the camera.
    """
    ref = diagonal(b.box)
    if ref <= 0:
        return math.inf
    ax, ay = center(a.box)
    bx, by = center(b.box)
    return math.hypot(ax - bx, ay - by) / ref


def derive_states(obs: Observation, geometry: Mapping[str, float]) -> dict[str, bool]:
    states: dict[str, bool] = {
        "clamp_connected": False,
        "clamp_visible": False,
        "clamp_disconnected_visible": False,
        "hose_connected": False,
        "extinguisher_deployed": False,
        "personnel_present": False,
        "tanker_moving": bool(obs.tanker_moving),
    }
    detections: list[Detection] = []
    explicit: set[str] = set()

    for det in obs.detections:
        fine = det.fine_label or det.label
        detections.append(
            Detection(
                label=coarse_label(fine),
                confidence=det.confidence,
                box=det.box,
                track_id=det.track_id,
                fine_label=fine,
            )
        )
        if det.label == "grounding_clamp" or fine in {
            "clamp_connected",
            "clamp_disconnected",
            "clamp_floating",
            "clamp_not_connected",
        }:
            states["clamp_visible"] = True
        if fine in {"clamp_disconnected", "clamp_floating", "clamp_not_connected"}:
            states["clamp_disconnected_visible"] = True
        for state, value in FINE_STATE_VALUES.get(fine, {}).items():
            states[state] = bool(states.get(state)) or value
            explicit.add(state)

    tankers = [d for d in detections if d.label == "tanker"]

    if not tankers:
        # No tanker in view: relations are unknowable. Personnel falls back to
        # "any person", which only matters when a step label says unloading.
        states["personnel_present"] = any(d.label == "person" for d in detections)
        return states

    for state, (label, key) in PRESENCE_STATES.items():
        if state in explicit:
            continue
        threshold = float(geometry.get(key, 0.0))
        for det in detections:
            if det.label != label:
                continue
            if min(normalized_distance(det, t) for t in tankers) <= threshold:
                states[state] = True
                break
    return states
