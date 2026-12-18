"""Audit the 8-class remap before spending GPU hours on training."""

from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "GSO-Net"
OUT = ROOT / "docs" / "BEST_FIRST_REMAP_AUDIT.json"

CLASS_NAMES = [
    "tanker",
    "person",
    "clamp_connected",
    "clamp_not_connected",
    "extinguisher_deployed",
    "extinguisher_carried",
    "discharge_connected",
    "discharge_disconnected",
]

OLD_NAMES = {
    0: "tanker_moving_true",
    1: "tanker_moving_false",
    2: "tanker_stopped_true",
    3: "tanker_stopped_false",
    4: "staff_standing",
    5: "staff_bending",
    6: "staff_walking",
    7: "staff_operating",
    8: "clamp_connected",
    9: "clamp_disconnected",
    10: "clamp_floating",
    11: "extinguisher_deployed",
    12: "extinguisher_carried",
    13: "discharge_connected",
    14: "discharge_disconnected",
}

CLASS_MAP = {
    0: 0,
    1: 0,
    2: 0,
    3: 0,
    4: 1,
    5: 1,
    6: 1,
    7: 1,
    8: 2,
    9: 3,
    10: 3,
    11: 4,
    12: 5,
    13: 6,
    14: 7,
}

VAL_STATIONS = {"02", "06", "07", "09", "15", "16", "18"}
TEST_STATIONS = {"35", "44", "48", "57", "62", "64"}


def audit_split(label_dir: Path) -> dict:
    boxes = Counter()
    images = defaultdict(int)
    old_boxes = Counter()
    sizes: dict[int, list[float]] = defaultdict(list)
    total_images = 0
    empty_images = 0
    for label_path in label_dir.glob("*.txt"):
        total_images += 1
        seen_new = set()
        found = False
        for raw in label_path.read_text(encoding="utf-8").splitlines():
            parts = raw.strip().split()
            if len(parts) != 5:
                continue
            try:
                old = int(float(parts[0]))
            except ValueError:
                continue
            if old not in CLASS_MAP:
                continue
            found = True
            old_boxes[OLD_NAMES[old]] += 1
            new = CLASS_MAP[old]
            boxes[new] += 1
            try:
                area = float(parts[3]) * float(parts[4])
            except ValueError:
                area = 0.0
            sizes[new].append(area)
            seen_new.add(new)
        if not found:
            empty_images += 1
        for new in seen_new:
            images[new] += 1
    size_stats = {}
    for new, values in sorted(sizes.items()):
        values = sorted(values)
        if not values:
            continue
        p10 = values[max(0, int(len(values) * 0.1) - 1)]
        p90 = values[min(len(values) - 1, int(len(values) * 0.9))]
        size_stats[CLASS_NAMES[new]] = {
            "median_area_pct": round(statistics.median(values) * 100, 4),
            "p10_area_pct": round(p10 * 100, 4),
            "p90_area_pct": round(p90 * 100, 4),
            "median_px_area_at_1280": round(statistics.median(values) * 1280 * 1280, 1),
        }
    return {
        "images": total_images,
        "empty_images": empty_images,
        "boxes": {CLASS_NAMES[k]: v for k, v in sorted(boxes.items())},
        "images_per_class": {CLASS_NAMES[k]: v for k, v in sorted(images.items())},
        "old_boxes": {k: v for k, v in sorted(old_boxes.items())},
        "box_size_stats": size_stats,
    }


def main() -> int:
    train = audit_split(RAW / "labels" / "train")
    val = audit_split(RAW / "labels" / "val")

    val_station_images = defaultdict(int)
    test_station_images = defaultdict(int)
    for label_path in (RAW / "labels" / "val").glob("*.txt"):
        station = label_path.stem.split("_")[0]
        if station in VAL_STATIONS:
            val_station_images[station] += 1
        elif station in TEST_STATIONS:
            test_station_images[station] += 1

    rare = {
        "clamp_not_connected": train["images_per_class"].get("clamp_not_connected", 0),
        "extinguisher_carried": train["images_per_class"].get("extinguisher_carried", 0),
        "discharge_disconnected": train["images_per_class"].get("discharge_disconnected", 0),
    }
    oversampled_images = (
        train["images"]
        + rare["clamp_not_connected"] * 3
        + rare["extinguisher_carried"] * 1
        + rare["discharge_disconnected"] * 1
    )

    report = {
        "source": str(RAW),
        "class_names": CLASS_NAMES,
        "train": train,
        "val_and_test": val,
        "val_station_images": dict(sorted(val_station_images.items())),
        "test_station_images": dict(sorted(test_station_images.items())),
        "oversample": {
            "clamp_not_connected_x4": True,
            "extinguisher_carried_x2": True,
            "discharge_disconnected_x2": True,
            "estimated_train_images_after_repeat": oversampled_images,
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
