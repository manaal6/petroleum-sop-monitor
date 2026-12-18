"""Rules-engine tests driven by synthetic detections, no model required.

Timings below follow configs/rules.yaml: 10 consecutive frames before a state
counts, then the rule's own sustain window.
"""

from __future__ import annotations

from gopetrol.config import load_classes, load_rules
from gopetrol.rules.engine import RulesEngine
from gopetrol.rules.states import derive_states
from gopetrol.rules.types import Detection, Observation

TANKER = Detection("tanker", 0.9, (0.0, 0.0, 200.0, 100.0))
CLAMP = Detection("grounding_clamp", 0.9, (90.0, 40.0, 110.0, 60.0))
HOSE = Detection("discharge_hose", 0.9, (100.0, 45.0, 130.0, 65.0))
EXT = Detection("fire_extinguisher", 0.9, (220.0, 40.0, 260.0, 80.0))
PERSON = Detection("person", 0.9, (90.0, 60.0, 130.0, 160.0))


def make_engine(sparse: bool | None = None) -> RulesEngine:
    rules = load_rules()
    if sparse is not None:
        rules["sparse_mode"]["enabled"] = sparse
    return RulesEngine(rules, load_classes())


def detections(*, tanker: bool = True, clamp: bool = False, hose: bool = False,
               ext: bool = False, person: bool = False) -> tuple[Detection, ...]:
    out = []
    if tanker:
        out.append(TANKER)
    if clamp:
        out.append(CLAMP)
    if hose:
        out.append(HOSE)
    if ext:
        out.append(EXT)
    if person:
        out.append(PERSON)
    return tuple(out)


def feed(eng: RulesEngine, n: int, *, site: str = "s1", start: float = 0.0,
         dt: float = 1.0, step: str | None = None, moving: bool = False,
         **flags: bool):
    alerts = []
    for i in range(n):
        obs = Observation(
            timestamp=start + i * dt,
            site_id=site,
            detections=detections(**flags),
            step=step,
            tanker_moving=moving,
            frame_id=f"f{i}",
        )
        alerts.extend(eng.update(obs))
    return alerts


def of(alerts, rule_id: str):
    return [a for a in alerts if a.rule_id == rule_id]


GEOMETRY = {
    "clamp_to_tanker_max": 0.35,
    "hose_to_tanker_max": 0.45,
    "extinguisher_to_tanker_max": 1.50,
    "person_to_tanker_max": 1.50,
}


def test_fine_connected_labels_set_states_directly() -> None:
    obs = Observation(
        0.0,
        "s1",
        (
            Detection("tanker_moving_false", 0.9, (0.0, 0.0, 200.0, 100.0)),
            Detection("clamp_connected", 0.9, (90.0, 40.0, 110.0, 60.0)),
            Detection("discharge_connected", 0.9, (100.0, 45.0, 130.0, 65.0)),
            Detection("extinguisher_deployed", 0.9, (220.0, 40.0, 260.0, 80.0)),
            Detection("staff_operating", 0.9, (90.0, 60.0, 130.0, 160.0)),
        ),
    )
    states = derive_states(obs, GEOMETRY)
    assert states["clamp_connected"] is True
    assert states["hose_connected"] is True
    assert states["extinguisher_deployed"] is True
    assert states["personnel_present"] is True


def test_fine_disconnected_clamp_overrides_geometry() -> None:
    obs = Observation(
        0.0,
        "s1",
        (
            Detection("tanker_stopped_true", 0.9, (0.0, 0.0, 200.0, 100.0)),
            Detection("clamp_disconnected", 0.9, (90.0, 40.0, 110.0, 60.0)),
            Detection("discharge_connected", 0.9, (100.0, 45.0, 130.0, 65.0)),
        ),
    )
    states = derive_states(obs, GEOMETRY)
    assert states["clamp_connected"] is False
    assert states["hose_connected"] is True


def test_fine_moving_label_sets_tanker_moving_without_tracker() -> None:
    obs = Observation(
        0.0,
        "s1",
        (Detection("tanker_moving_true", 0.9, (0.0, 0.0, 200.0, 100.0)),),
    )
    assert derive_states(obs, GEOMETRY)["tanker_moving"] is True


def test_fine_labels_fire_unverified_alert_end_to_end() -> None:
    engine = make_engine(sparse=False)
    alerts = []
    for i in range(20):
        obs = Observation(
            timestamp=float(i),
            site_id="s1",
            detections=(
                Detection("tanker_stopped_true", 0.9, (0.0, 0.0, 200.0, 100.0)),
                Detection("discharge_connected", 0.9, (100.0, 45.0, 130.0, 65.0)),
                Detection("staff_standing", 0.9, (90.0, 60.0, 130.0, 160.0)),
            ),
            frame_id=f"f{i}",
        )
        alerts.extend(engine.update(obs))
    assert of(alerts, "grounding_unverified")
    assert of(alerts, "grounding_missing") == []


def test_grounding_missing_fires_when_disconnected_clamp_is_visible() -> None:
    engine = make_engine(sparse=False)
    alerts = []
    for i in range(20):
        obs = Observation(
            timestamp=float(i),
            site_id="s1",
            detections=(
                Detection("tanker_stopped_true", 0.9, (0.0, 0.0, 200.0, 100.0)),
                Detection("clamp_disconnected", 0.9, (90.0, 40.0, 110.0, 60.0)),
                Detection("discharge_connected", 0.9, (100.0, 45.0, 130.0, 65.0)),
            ),
            frame_id=f"f{i}",
        )
        alerts.extend(engine.update(obs))
    hits = of(alerts, "grounding_missing")
    assert len(hits) == 1
    assert hits[0].severity == "critical"
    assert hits[0].states["clamp_visible"] is True
    assert hits[0].states["clamp_disconnected_visible"] is True
    assert hits[0].states["clamp_connected"] is False


def test_generic_clamp_box_is_unverified_not_critical() -> None:
    engine = make_engine(sparse=False)
    alerts = []
    for i in range(20):
        obs = Observation(
            timestamp=float(i),
            site_id="s1",
            detections=(
                Detection("tanker_stopped_true", 0.9, (0.0, 0.0, 200.0, 100.0)),
                Detection("grounding_clamp", 0.9, (400.0, 400.0, 420.0, 420.0)),
                Detection("discharge_connected", 0.9, (100.0, 45.0, 130.0, 65.0)),
            ),
            frame_id=f"f{i}",
        )
        alerts.extend(engine.update(obs))
    assert of(alerts, "grounding_missing") == []
    assert of(alerts, "grounding_unverified")


def test_grounding_unverified_fires_after_sustain_when_no_clamp_is_seen() -> None:
    alerts = feed(make_engine(), 20, hose=True, person=True)
    hits = of(alerts, "grounding_unverified")
    assert len(hits) == 1
    assert 18 <= hits[0].timestamp <= 20
    assert hits[0].severity == "warning"
    assert hits[0].states["unloading_active"] is True
    assert hits[0].states["clamp_visible"] is False
    assert of(alerts, "grounding_missing") == []


def test_grounding_does_not_fire_when_clamp_is_connected() -> None:
    alerts = feed(make_engine(), 25, clamp=True, hose=True, person=True)
    assert of(alerts, "grounding_missing") == []


def test_missing_extinguisher_fires_after_ten_seconds() -> None:
    alerts = feed(make_engine(), 30, clamp=True, hose=True, person=True)
    hits = of(alerts, "no_extinguisher")
    assert len(hits) == 1
    assert 18 <= hits[0].timestamp <= 20


def test_tanker_moving_while_unloading() -> None:
    alerts = feed(make_engine(), 15, clamp=True, hose=True, person=True, ext=True, moving=True)
    hits = of(alerts, "tanker_moving_while_unloading")
    assert len(hits) == 1
    assert 10 <= hits[0].timestamp <= 12


def test_unattended_transfer_needs_a_full_minute() -> None:
    alerts = feed(make_engine(), 75, clamp=True, hose=True, ext=True, person=False)
    hits = of(alerts, "unattended_transfer")
    assert len(hits) == 1
    assert 68 <= hits[0].timestamp <= 70


def test_unloading_without_safety_protection_is_out_of_order() -> None:
    alerts = feed(make_engine(), 1, hose=True, step="oil_unloading")
    hits = of(alerts, "step_out_of_order")
    assert len(hits) == 1
    assert hits[0].timestamp == 0
    assert hits[0].states["safety_protection_skipped"] is True


def test_correct_step_order_does_not_flag_sequence() -> None:
    eng = make_engine()
    alerts = []
    for i, step in enumerate(["entry", "safety_protection", "safety_check",
                              "pre_unload_confirm", "oil_unloading"]):
        alerts += eng.update(Observation(float(i), "s1", detections(hose=True), step=step))
    assert of(alerts, "step_out_of_order") == []


def test_alert_cooldown_prevents_spam() -> None:
    alerts = feed(make_engine(), 40, hose=True, person=True)
    assert len(of(alerts, "grounding_unverified")) == 1


def test_sparse_mode_carries_protective_state_over_a_gap() -> None:
    eng = make_engine(sparse=True)
    feed(eng, 10, clamp=True, hose=True, person=True)
    alerts = feed(eng, 10, start=20.0, hose=True, person=True)  # clamp not visible
    assert of(alerts, "grounding_missing") == []


def test_carry_over_expires() -> None:
    eng = make_engine(sparse=True)
    feed(eng, 10, clamp=True, hose=True, person=True)
    feed(eng, 10, start=20.0, hose=True, person=True)
    alerts = feed(eng, 15, start=200.0, hose=True, person=True)
    assert of(alerts, "grounding_unverified")


def test_sparse_disabled_does_not_carry_state() -> None:
    eng = make_engine(sparse=False)
    feed(eng, 10, clamp=True, hose=True, person=True)
    alerts = feed(eng, 20, start=20.0, hose=True, person=True)
    assert of(alerts, "grounding_unverified")


def test_sites_do_not_share_state() -> None:
    eng = make_engine()
    feed(eng, 20, site="violating", hose=True, person=True)
    clean = feed(eng, 20, site="clean", clamp=True, hose=True, person=True, ext=True)
    assert of(clean, "grounding_missing") == []


def test_reset_clears_site_state() -> None:
    eng = make_engine()
    feed(eng, 20, hose=True, person=True)
    eng.reset("s1")
    alerts = feed(eng, 20, hose=True, person=True)
    assert of(alerts, "grounding_unverified")
