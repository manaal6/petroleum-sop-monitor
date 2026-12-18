from __future__ import annotations

from gopetrol.rules.types import Detection
from gopetrol.station import apply_station, parse_station
from gopetrol.zones import point_in_polygon, zone_flags

SQUARE = ((0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0))


def test_point_in_polygon_inside_outside() -> None:
    assert point_in_polygon(50, 50, SQUARE)
    assert not point_in_polygon(150, 50, SQUARE)
    assert not point_in_polygon(50, -1, SQUARE)


def test_zone_flags_per_label() -> None:
    dets = [
        Detection("person", 0.9, (10, 10, 30, 30)),
        Detection("tanker", 0.9, (200, 200, 400, 400)),
    ]
    flags = zone_flags(dets, {"restricted_zone": SQUARE})
    assert flags == {"person_in_restricted_zone": True}


def test_zone_flags_map_fine_labels_to_coarse_objects() -> None:
    dets = [Detection("staff_standing", 0.9, (10, 10, 30, 30))]
    flags = zone_flags(dets, {"restricted_zone": SQUARE})
    assert flags == {"person_in_restricted_zone": True}


def test_station_thresholds_override_geometry_and_filter_rules() -> None:
    station = parse_station(
        {
            "site_id": "s1",
            "enabled_rules": ["grounding_missing"],
            "thresholds": {"clamp_to_tanker_max": 0.9},
        }
    )
    doc = apply_station(
        {
            "geometry": {"clamp_to_tanker_max": 0.35},
            "rules": [
                {"id": "grounding_missing", "when": {"all": ["unloading_active"]}},
                {"id": "no_extinguisher", "when": {"all": ["unloading_active"]}},
            ],
        },
        station,
    )
    assert doc["geometry"]["clamp_to_tanker_max"] == 0.9
    assert [r["id"] for r in doc["rules"]] == ["grounding_missing"]


def test_station_rejects_bad_zone() -> None:
    try:
        parse_station({"site_id": "s", "zones": {"bad": [[0, 0], [1, 1]]}})
    except ValueError as exc:
        assert "3 points" in str(exc)
    else:
        raise AssertionError("expected ValueError")
