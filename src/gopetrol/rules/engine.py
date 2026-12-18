"""Rules engine: derive states, smooth them, evaluate rules.yaml, emit alerts.

Nothing here is hardcoded to a rule. Adding or changing a rule is a YAML edit.
Per-site state survives sparse visits (state TTL) so a camera that sees a site
for a few seconds still accumulates evidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from gopetrol.logging_utils import get_logger
from gopetrol.rules.labels import detection_coarse_label
from gopetrol.rules.smoothing import Smoother
from gopetrol.rules.states import derive_states
from gopetrol.rules.steps import StepMachine
from gopetrol.rules.types import Alert, Observation

log = get_logger("rules.engine")

# States that may be carried over a gap when the camera cannot see the object.
# hose_connected is deliberately excluded: assuming a hose is still connected
# would suppress unloading logic instead of protecting against a miss.
CARRY_STATES: dict[str, str] = {
    "clamp_connected": "grounding_clamp",
    "extinguisher_deployed": "fire_extinguisher",
    "personnel_present": "person",
}


@dataclass(frozen=True)
class Rule:
    id: str
    name: str
    severity: str
    sustain_s: float
    cooldown_s: float
    when: dict[str, list[str]]
    module: str = ""
    vlm_question: str | None = None


def parse_rules(doc: Mapping[str, Any], default_sustain: float = 0.0) -> list[Rule]:
    rules: list[Rule] = []
    for raw in doc.get("rules", []):
        if not raw.get("enabled", True):
            continue
        rules.append(
            Rule(
                id=str(raw["id"]),
                name=str(raw.get("name", raw["id"])),
                severity=str(raw.get("severity", "warning")),
                sustain_s=float(raw.get("sustain_s", default_sustain)),
                cooldown_s=float(raw.get("cooldown_s", 0.0)),
                when={k: list(v) for k, v in raw.get("when", {}).items()},
                module=str(raw.get("module", "")),
                vlm_question=raw.get("vlm_question"),
            )
        )
    return rules


@dataclass
class SiteState:
    smoother: Smoother
    steps: StepMachine
    rule_start: dict[str, float] = field(default_factory=dict)
    last_alert: dict[str, float] = field(default_factory=dict)
    last_true_ts: dict[str, float] = field(default_factory=dict)
    last_ts: float | None = None
    last_states: dict[str, bool] = field(default_factory=dict)

    def reset_runtime(self) -> None:
        self.smoother.reset()
        self.steps.reset()
        self.rule_start.clear()
        self.last_true_ts.clear()


class RulesEngine:
    def __init__(self, rules_doc: Mapping[str, Any], classes_doc: Mapping[str, Any]) -> None:
        self.geometry = dict(rules_doc.get("geometry", {}))
        smoothing = rules_doc.get("smoothing", {})
        self._smoother_kwargs = {
            "window_frames": int(smoothing.get("window_frames", 15)),
            "min_consecutive_frames": int(smoothing.get("min_consecutive_frames", 10)),
            "presence_min_hits": int(smoothing.get("presence_min_hits", 3)),
        }
        sparse = rules_doc.get("sparse_mode", {})
        self.sparse_enabled = bool(sparse.get("enabled", True))
        self.state_ttl_s = float(sparse.get("state_ttl_s", 900))
        self.carry_over_s = float(sparse.get("carry_over_s", 120))
        self.rules = parse_rules(rules_doc, float(smoothing.get("min_duration_s", 0.0)))
        self.steps_def = {int(k): str(v) for k, v in classes_doc.get("steps", {}).items()}
        self._sites: dict[str, SiteState] = {}

    def _site(self, site_id: str, now: float) -> SiteState:
        site = self._sites.get(site_id)
        if site is None:
            site = SiteState(Smoother(**self._smoother_kwargs), StepMachine(self.steps_def))
            self._sites[site_id] = site
        elif site.last_ts is not None and (
            now - site.last_ts > self.state_ttl_s or now < site.last_ts - 1.0
        ):
            site.reset_runtime()
            site.last_alert.clear()
        return site

    def _apply_carry(self, site: SiteState, raw: dict[str, bool], obs: Observation, now: float) -> dict[str, bool]:
        if not self.sparse_enabled:
            return raw
        present = {detection_coarse_label(d) for d in obs.detections}
        for state, label in CARRY_STATES.items():
            if raw.get(state):
                continue
            last_true = site.last_true_ts.get(state)
            if last_true is not None and now - last_true <= self.carry_over_s and label not in present:
                raw[state] = True
        return raw

    @staticmethod
    def _condition(when: Mapping[str, list[str]], states: Mapping[str, bool]) -> bool:
        for name in when.get("all", []):
            if not states.get(name, False):
                return False
        any_names = when.get("any", [])
        if any_names and not any(states.get(n, False) for n in any_names):
            return False
        for name in when.get("none", []):
            if states.get(name, False):
                return False
        return True

    def update(self, obs: Observation) -> list[Alert]:
        now = float(obs.timestamp)
        site = self._site(obs.site_id, now)

        raw = derive_states(obs, self.geometry)
        raw.update({k: bool(v) for k, v in obs.flags.items()})
        raw = self._apply_carry(site, raw, obs, now)
        smoothed = site.smoother.update(raw)
        for state in CARRY_STATES:
            if smoothed.get(state):
                site.last_true_ts[state] = now

        flags = site.steps.update(obs.step)
        states: dict[str, bool] = dict(smoothed)
        states["unloading_active"] = bool(
            smoothed.get("hose_connected") or obs.step == "oil_unloading"
        )
        states.update(flags)

        confidence = (
            sum(d.confidence for d in obs.detections) / len(obs.detections)
            if obs.detections
            else 0.0
        )

        alerts: list[Alert] = []
        for rule in self.rules:
            if not self._condition(rule.when, states):
                site.rule_start.pop(rule.id, None)
                continue
            started = site.rule_start.setdefault(rule.id, now)
            sustained = now - started
            last = site.last_alert.get(rule.id)
            if sustained >= rule.sustain_s and (last is None or now - last >= rule.cooldown_s):
                alert = Alert(
                    rule_id=rule.id,
                    name=rule.name,
                    severity=rule.severity,
                    site_id=obs.site_id,
                    timestamp=now,
                    started_at=started,
                    states=dict(states),
                    frame_id=obs.frame_id,
                    confidence=round(confidence, 4),
                )
                alerts.append(alert)
                site.last_alert[rule.id] = now
                log.info("alert %s at %s (sustained %.1fs)", rule.id, obs.site_id, sustained)

        site.last_ts = now
        site.last_states = dict(states)
        return alerts

    def current_states(self, site_id: str) -> dict[str, bool]:
        site = self._sites.get(site_id)
        return dict(site.last_states) if site else {}

    def current_step(self, site_id: str) -> str | None:
        site = self._sites.get(site_id)
        return site.steps.current if site else None

    def reset(self, site_id: str | None = None) -> None:
        if site_id is None:
            self._sites.clear()
        else:
            self._sites.pop(site_id, None)
