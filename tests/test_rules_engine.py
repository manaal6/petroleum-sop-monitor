"""Rules-engine tests driven by synthetic detections, no model required.

Timings below follow configs/rules.yaml: 10 consecutive frames before a state
counts, then the rule's own sustain window.
"""

from __future__ import annotations

from gopetrol.config import load_classes, load_rules
from gopetrol.rules.engine import RulesEngine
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


def test_grounding_violation_fires_after_sustain() -> None:
    alerts = feed(make_engine(), 20, hose=True, person=True)
    hits = of(alerts, "grounding_missing")
    assert len(hits) == 1
    assert 14 <= hits[0].timestamp <= 16
    assert hits[0].severity == "critical"
    assert hits[0].states["unloading_active"] is True
    assert hits[0].states["clamp_connected"] is False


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
    assert len(of(alerts, "grounding_missing")) == 1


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
    assert of(alerts, "grounding_missing")


def test_sparse_disabled_does_not_carry_state() -> None:
    eng = make_engine(sparse=False)
    feed(eng, 10, clamp=True, hose=True, person=True)
    alerts = feed(eng, 20, start=20.0, hose=True, person=True)
    assert of(alerts, "grounding_missing")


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
    assert of(alerts, "grounding_missing")
