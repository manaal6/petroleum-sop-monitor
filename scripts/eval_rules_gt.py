"""Run the rules engine on GSO-SOP ground-truth labels (no detector) for the 6 test stations."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import yaml

from gopetrol.rules.engine import RulesEngine
from gopetrol.rules.types import Detection, Observation

TEST_STATIONS = {"35", "44", "48", "57", "62", "64"}
LBL_DIR = Path("data/raw/GSO-Net/labels/val")
RULES_CFG = Path("configs/rules.yaml")

# Map GSO-Net micro-state IDs (0-14) to canonical state names
MICRO_MAP = {
    "0": "tanker_moving_true",
    "1": "tanker_moving_false",
    "2": "tanker_stopped_true",
    "3": "tanker_stopped_false",
    "4": "staff_standing",
    "5": "staff_bending",
    "6": "staff_walking",
    "7": "staff_operating",
    "8": "clamp_connected",
    "9": "clamp_disconnected",
    "10": "clamp_floating",
    "11": "extinguisher_deployed",
    "12": "extinguisher_carried",
    "13": "discharge_connected",
    "14": "discharge_disconnected",
}

STEP_MAP = {
    "15": "idle",
    "16": "entry",
    "17": "safety_protection",
    "18": "safety_check",
    "19": "pre_unload_confirm",
    "20": "oil_unloading",
    "21": "supervision",
    "22": "receipt_acceptance",
    "23": "post_processing",
}


def main() -> None:
    rules_doc = yaml.safe_load(RULES_CFG.read_text(encoding="utf-8"))
    classes_doc = yaml.safe_load(Path("configs/classes.yaml").read_text(encoding="utf-8"))
    engine = RulesEngine(rules_doc, classes_doc)

    # Group label files by station
    by_station: dict[str, list[Path]] = {st: [] for st in sorted(TEST_STATIONS)}
    for lf in sorted(LBL_DIR.glob("*.txt")):
        st = lf.stem.split("_")[0]
        if st in by_station:
            by_station[st].append(lf)

    alert_counts: Counter[str] = Counter()
    total_frames = 0

    for st, files in by_station.items():
        for idx, lf in enumerate(files):
            total_frames += 1
            dets: list[Detection] = []
            step_name: str | None = None
            tanker_moving = False

            for line in lf.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cls_id = parts[0]
                if cls_id in STEP_MAP:
                    step_name = STEP_MAP[cls_id]
                elif cls_id in MICRO_MAP:
                    label = MICRO_MAP[cls_id]
                    if label == "tanker_moving_true":
                        tanker_moving = True
                    cx, cy, w, h = (float(v) for v in parts[1:])
                    # Convert normalized xywh to 1920x1080 pixel xyxy
                    x1 = (cx - w / 2.0) * 1920.0
                    y1 = (cy - h / 2.0) * 1080.0
                    x2 = (cx + w / 2.0) * 1920.0
                    y2 = (cy + h / 2.0) * 1080.0
                    dets.append(Detection(label=label, confidence=1.0, box=(x1, y1, x2, y2)))

            obs = Observation(
                timestamp=float(idx * 2.0),  # 1 frame every 2s
                site_id=f"station_{st}",
                detections=tuple(dets),
                step=step_name,
                tanker_moving=tanker_moving,
                frame_id=lf.stem,
            )
            alerts = engine.update(obs)
            for a in alerts:
                alert_counts[a.rule_id] += 1

    print(f"=== Ground-Truth Rules Engine Check (6 Test Stations, {total_frames} frames) ===")
    if not alert_counts:
        print("0 alerts fired.")
    else:
        for rule_id, count in alert_counts.most_common():
            print(f"  {rule_id}: {count} alerts")


if __name__ == "__main__":
    main()
