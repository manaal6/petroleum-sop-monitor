"""YOLO dataset helpers: label validation and dataset.yaml writing."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import yaml


def validate_label_file(path: str | Path, num_classes: int) -> list[str]:
    """Return a list of human-readable problems; empty means valid."""
    errors: list[str] = []
    p = Path(path)
    for lineno, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            errors.append(f"{p.name}:{lineno} expected 5 fields, got {len(parts)}")
            continue
        try:
            cls = int(parts[0])
            coords = [float(v) for v in parts[1:]]
        except ValueError:
            errors.append(f"{p.name}:{lineno} non-numeric value")
            continue
        if not 0 <= cls < num_classes:
            errors.append(f"{p.name}:{lineno} class {cls} outside 0..{num_classes - 1}")
        if any(v < 0.0 or v > 1.0 for v in coords):
            errors.append(f"{p.name}:{lineno} coordinates outside [0, 1]")
        if coords[2] <= 0 or coords[3] <= 0:
            errors.append(f"{p.name}:{lineno} zero-area box")
    return errors


def write_dataset_yaml(
    out_path: str | Path,
    root: str | Path,
    train: str = "images/train",
    val: str = "images/val",
    names: Mapping[int, str] | None = None,
) -> Path:
    """Write an Ultralytics-compatible dataset.yaml."""
    out_path = Path(out_path)
    payload: dict[str, object] = {"path": str(root), "train": train, "val": val}
    if names is not None:
        payload["names"] = {int(k): str(v) for k, v in names.items()}
        payload["nc"] = len(names)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return out_path
