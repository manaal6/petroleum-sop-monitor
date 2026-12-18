"""Per-station configuration: identity, camera, zones, enabled rules, thresholds.

A station file is the onboarding artifact (plan v2, section 4). The rules engine
never reads it directly; the pipeline merges it into the rules document so all
rule logic still lives in rules.yaml.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from gopetrol.config import load_yaml

Point = tuple[float, float]


@dataclass(frozen=True)
class StationConfig:
    site_id: str
    zones: dict[str, tuple[Point, ...]] = field(default_factory=dict)
    enabled_rules: tuple[str, ...] | None = None
    thresholds: dict[str, float] = field(default_factory=dict)
    camera: dict[str, Any] = field(default_factory=dict)
    source: str | None = None


def _parse_zones(raw: Any) -> dict[str, tuple[Point, ...]]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError("station.zones must be a mapping of name -> polygon")
    zones: dict[str, tuple[Point, ...]] = {}
    for name, poly in raw.items():
        if not isinstance(poly, (list, tuple)) or len(poly) < 3:
            raise ValueError(f"zone {name!r} needs at least 3 points")
        points: list[Point] = []
        for point in poly:
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                raise ValueError(f"zone {name!r}: each point must be [x, y]")
            points.append((float(point[0]), float(point[1])))
        zones[str(name)] = tuple(points)
    return zones


def parse_station(doc: Mapping[str, Any]) -> StationConfig:
    site_id = str(doc.get("site_id") or "").strip()
    if not site_id:
        raise ValueError("station.site_id is required")
    enabled = doc.get("enabled_rules")
    if enabled is not None:
        if not isinstance(enabled, (list, tuple)):
            raise ValueError("station.enabled_rules must be a list or null")
        enabled = tuple(str(r) for r in enabled)
    thresholds = {
        str(k): float(v) for k, v in (doc.get("thresholds") or {}).items()
    }
    camera = dict(doc.get("camera") or {})
    source = camera.get("source")
    return StationConfig(
        site_id=site_id,
        zones=_parse_zones(doc.get("zones")),
        enabled_rules=enabled,
        thresholds=thresholds,
        camera=camera,
        source=str(source) if source else None,
    )


def load_station(path: str | Path) -> StationConfig:
    return parse_station(load_yaml(path))


def apply_station(rules_doc: Mapping[str, Any], station: StationConfig) -> dict[str, Any]:
    """Return a rules document scoped to one station.

    - thresholds override rules.yaml geometry
    - enabled_rules filters the rule list (unknown ids are ignored, which lets a
      station file stay valid when a rule is renamed)
    """
    doc = copy.deepcopy(dict(rules_doc))
    geometry = dict(doc.get("geometry") or {})
    geometry.update(station.thresholds)
    doc["geometry"] = geometry
    if station.enabled_rules is not None:
        wanted = set(station.enabled_rules)
        doc["rules"] = [r for r in doc.get("rules", []) if str(r.get("id")) in wanted]
    return doc
