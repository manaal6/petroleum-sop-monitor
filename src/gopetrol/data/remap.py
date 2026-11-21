"""Remap YOLO label files from a source taxonomy to the canonical class list.

Nothing is silently discarded: every unmapped or malformed line is counted and
reported so the mapping can be fixed before training.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from gopetrol.logging_utils import get_logger

log = get_logger("data.remap")


@dataclass
class RemapStats:
    kept_lines: int = 0
    dropped_unmapped: int = 0
    dropped_explicit: int = 0
    dropped_malformed: int = 0
    per_class: dict[str, int] = field(default_factory=dict)
    unmapped: dict[str, int] = field(default_factory=dict)

    @property
    def total_seen(self) -> int:
        return self.kept_lines + self.dropped_unmapped + self.dropped_explicit + self.dropped_malformed


def _name_to_index(names: Mapping[int, str]) -> dict[str, int]:
    return {name: int(idx) for idx, name in names.items()}


def remap_labels(
    src: str | Path,
    dst: str | Path,
    source_map: Mapping[str, str | None],
    target_names: Mapping[int, str],
) -> RemapStats:
    """Remap one label file. `source_map` maps source label -> canonical name or None."""
    src, dst = Path(src), Path(dst)
    name_to_idx = _name_to_index(target_names)
    stats = RemapStats()
    out_lines: list[str] = []

    for raw in src.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            stats.dropped_malformed += 1
            continue
        try:
            coords = [float(v) for v in parts[1:]]
        except ValueError:
            stats.dropped_malformed += 1
            continue
        if any(v < 0.0 or v > 1.0 for v in coords):
            stats.dropped_malformed += 1
            continue

        source_label = parts[0]
        if source_label not in source_map:
            stats.unmapped[source_label] = stats.unmapped.get(source_label, 0) + 1
            stats.dropped_unmapped += 1
            continue
        target = source_map[source_label]
        if target is None:
            stats.dropped_explicit += 1
            continue
        if target not in name_to_idx:
            raise ValueError(f"source label '{source_label}' maps to unknown class '{target}'")

        out_lines.append(f"{name_to_idx[target]} " + " ".join(f"{v:.6f}" for v in coords))
        stats.per_class[target] = stats.per_class.get(target, 0) + 1
        stats.kept_lines += 1

    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")
    if stats.unmapped:
        log.warning("%s: unmapped source labels %s", src.name, stats.unmapped)
    return stats
