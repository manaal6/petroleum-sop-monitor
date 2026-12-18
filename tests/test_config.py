from __future__ import annotations

import os

import pytest
import yaml

from gopetrol.config import (
    PROJECT_ROOT,
    class_names,
    load_classes,
    load_config,
    load_rules,
    load_yaml,
    resolve_path,
)
from gopetrol.rules.labels import coarse_label


def test_load_config_has_required_sections() -> None:
    cfg = load_config()
    for key in ("project", "paths", "video", "inference", "rules", "dashboard"):
        assert key in cfg
    assert cfg["project"]["seed"] == 42
    assert cfg["inference"]["device"] in {"cpu", "cuda", "0"}


def test_env_expansion_with_default(tmp_path, monkeypatch) -> None:
    p = tmp_path / "c.yaml"
    p.write_text(
        "a: ${GOPETROL_TEST_VAR:-fallback}\nb: ${GOPETROL_TEST_VAR}\nc:\n  d: x-${GOPETROL_TEST_VAR:-fb}\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("GOPETROL_TEST_VAR", raising=False)
    data = load_yaml(p)
    assert data["a"] == "fallback"
    assert data["b"] == ""
    assert data["c"]["d"] == "x-fb"

    monkeypatch.setenv("GOPETROL_TEST_VAR", "set")
    data = load_yaml(p)
    assert data["a"] == "set"
    assert data["b"] == "set"


def test_missing_config_raises(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        load_yaml(tmp_path / "nope.yaml")


def test_resolve_path_relative_to_project_root() -> None:
    assert resolve_path("data/raw") == PROJECT_ROOT / "data" / "raw"
    abs_path = str(PROJECT_ROOT / "configs")
    assert resolve_path(abs_path) == PROJECT_ROOT / "configs"


def test_data_root_env_override(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("GOPETROL_DATA_ROOT", str(tmp_path / "bigdisk"))
    cfg = load_config()
    assert cfg["paths"]["raw"].startswith(str(tmp_path / "bigdisk"))
    assert os.path.isdir(tmp_path)


def test_class_names_are_contiguous_from_zero() -> None:
    names = class_names()
    assert names, "classes.yaml has no names"
    assert sorted(names) == list(range(len(names)))


def test_core_and_coarse_classes_are_defined() -> None:
    doc = load_classes()
    names = doc["names"]
    defined = set(names.values())
    assert set(doc["core_state_classes"]) <= defined
    coarse = doc["coarse_objects"]
    assert set(coarse) == {"tanker", "person", "grounding_clamp", "fire_extinguisher", "discharge_hose"}
    all_ids = []
    for name, ids in coarse.items():
        assert ids, f"{name} has no class ids"
        assert all(i in names for i in ids), f"{name} references unknown ids"
        all_ids.extend(ids)
    assert sorted(all_ids) == sorted(names), "coarse_objects must cover every class id exactly once"


def test_every_fine_label_maps_to_its_coarse_object() -> None:
    doc = load_classes()
    names = {int(k): str(v) for k, v in doc["names"].items()}
    for coarse, ids in doc["coarse_objects"].items():
        for class_id in ids:
            assert coarse_label(names[class_id]) == coarse


def test_steps_match_product_spec() -> None:
    steps = load_classes()["steps"]
    assert len(steps) == 9
    assert steps[0] == "idle"
    assert steps[5] == "oil_unloading"


def test_rules_are_well_formed() -> None:
    doc = load_rules()
    states = set(load_classes()["derived_states"])
    ids = [r["id"] for r in doc["rules"]]
    assert len(ids) == len(set(ids)), "duplicate rule ids"
    for rule in doc["rules"]:
        assert rule["severity"] in {"info", "warning", "critical"}
        assert rule["sustain_s"] >= 0
        assert rule["cooldown_s"] >= 0
        when = rule["when"]
        assert set(when) <= {"all", "any", "none"}
        referenced = {s for key in ("all", "any", "none") for s in when.get(key, [])}
        assert referenced, f"rule {rule['id']} has no conditions"
        unknown = referenced - states
        assert not unknown, f"rule {rule['id']} references unknown states: {unknown}"


def test_expected_violation_rules_exist() -> None:
    ids = {r["id"] for r in load_rules()["rules"]}
    assert {"grounding_missing", "tanker_moving_while_unloading", "no_extinguisher"} <= ids


def test_yaml_roundtrip_of_shipped_configs() -> None:
    for name in ("default.yaml", "classes.yaml", "rules.yaml"):
        text = (PROJECT_ROOT / "configs" / name).read_text(encoding="utf-8")
        assert isinstance(yaml.safe_load(text), dict)
