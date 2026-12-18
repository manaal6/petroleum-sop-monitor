"""Zone membership as boolean states.

For every configured zone and every detection label whose centre falls inside
it, emit `<label>_in_<zone>` (e.g. person_in_restricted_zone). Rules reference
those names; nothing about a specific station is hardcoded here.

Pure Python ray casting keeps this testable without OpenCV.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

from gopetrol.rules.labels import detection_coarse_label
from gopetrol.rules.types import Detection

Point = tuple[float, float]


def point_in_polygon(x: float, y: float, polygon: Sequence[Point]) -> bool:
    """Ray casting. Boundary counts as inside."""
    inside = False
    n = len(polygon)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if (yi > y) != (yj > y):
            x_cross = (xj - xi) * (y - yi) / (yj - yi) + xi
            if x < x_cross:
                inside = not inside
        j = i
    return inside


def center(box: tuple[float, float, float, float]) -> Point:
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def zone_flags(
    detections: Iterable[Detection],
    zones: Mapping[str, Sequence[Point]],
) -> dict[str, bool]:
    flags: dict[str, bool] = {}
    for zone_name, polygon in zones.items():
        for det in detections:
            cx, cy = center(det.box)
            if point_in_polygon(cx, cy, polygon):
                flags[f"{detection_coarse_label(det)}_in_{zone_name}"] = True
    return flags
