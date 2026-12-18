"""Translate fine detector labels into coarse objects and direct states.

The trained detector emits operational labels such as ``clamp_connected`` or
``staff_operating``. Geometry, zones and tracking need stable object classes
(``grounding_clamp``, ``person``). This module is the single mapping between the
two vocabularies.
"""

from __future__ import annotations

from gopetrol.rules.types import Detection

COARSE_LABELS: dict[str, str] = {
    "tanker": "tanker",
    "tanker_moving_true": "tanker",
    "tanker_moving_false": "tanker",
    "tanker_stopped_true": "tanker",
    "tanker_stopped_false": "tanker",
    "person": "person",
    "staff_standing": "person",
    "staff_bending": "person",
    "staff_walking": "person",
    "staff_operating": "person",
    "grounding_clamp": "grounding_clamp",
    "clamp_connected": "grounding_clamp",
    "clamp_disconnected": "grounding_clamp",
    "clamp_floating": "grounding_clamp",
    "clamp_not_connected": "grounding_clamp",
    "fire_extinguisher": "fire_extinguisher",
    "extinguisher_deployed": "fire_extinguisher",
    "extinguisher_carried": "fire_extinguisher",
    "discharge_hose": "discharge_hose",
    "discharge_connected": "discharge_hose",
    "discharge_disconnected": "discharge_hose",
}

# Fine labels that already answer a state question directly. A false value is
# authoritative: do not let geometry turn a detected disconnected clamp into a
# connected one just because its box is near the tanker.
FINE_STATE_VALUES: dict[str, dict[str, bool]] = {
    "clamp_connected": {"clamp_connected": True},
    "clamp_disconnected": {"clamp_connected": False},
    "clamp_floating": {"clamp_connected": False},
    "clamp_not_connected": {"clamp_connected": False},
    "discharge_connected": {"hose_connected": True},
    "discharge_disconnected": {"hose_connected": False},
    "extinguisher_deployed": {"extinguisher_deployed": True},
    "extinguisher_carried": {"extinguisher_deployed": False},
    "tanker_moving_true": {"tanker_moving": True},
}


def coarse_label(label: str) -> str:
    return COARSE_LABELS.get(label, label)


def detection_coarse_label(det: Detection) -> str:
    return coarse_label(det.fine_label or det.label)
