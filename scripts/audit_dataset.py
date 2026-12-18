"""Fast GSO-Net audit from COCO annotations + file listings.

Split matches the Kaggle notebooks:
  train = GSO train split (all stations)
  val   = GSO val split, stations in VAL_STATIONS
  test  = GSO val split, stations in TEST_STATIONS

The slow path (reading all 50k label files) is replaced by COCO-derived counts
plus a 300-image label-vs-COCO sample check.
"""

from __future__ import annotations

import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

import yaml

DATA_RAW = Path("data/raw/GSO-Net")
CLASSES_CFG = Path("configs/classes.yaml")
REPORT_PATH = Path("docs/DATASET_REPORT.json")
SPLIT_PATH = Path("docs/SPLIT.json")

VAL_STATIONS = {"02", "06", "07", "09", "15", "16", "18"}
TEST_STATIONS = {"35", "44", "48", "57", "62", "64"}
STATE_IDS = {str(i) for i in range(15)}
STEP_IDS = {str(i) for i in range(15, 24)}


def station_of(name: str) -> str:
    return Path(name).stem.split("_")[0]


def load_split(split: str) -> tuple[dict, dict[int, list[dict]]]:
    path = DATA_RAW / "annotations" / f"instances_{split}2017.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    images = {i["id"]: i for i in data["images"]}
    anns: dict[int, list[dict]] = defaultdict(list)
    for a in data["annotations"]:
        anns[a["image_id"]].append(a)
    return images, anns


def summarize(name: str, image_ids: set[int], images: dict, anns: dict, id_to_name: dict[str, str]) -> dict:
    state_counts: Counter[str] = Counter()
    step_counts: Counter[str] = Counter()
    unmapped: Counter[str] = Counter()
    total_boxes = 0
    state_boxes = 0
    empty_after_filter = 0
    per_station = Counter()

    for image_id in image_ids:
        img = images[image_id]
        st = station_of(img["file_name"])
        per_station[st] += 1
        kept = 0
        for a in anns.get(image_id, []):
            cid = str(a["category_id"])
            total_boxes += 1
            if cid in STATE_IDS:
                state_counts[id_to_name[cid]] += 1
                state_boxes += 1
                kept += 1
            elif cid in STEP_IDS:
                step_counts[cid] += 1
            else:
                unmapped[cid] += 1
        if kept == 0:
            empty_after_filter += 1

    return {
        "name": name,
        "image_count": len(image_ids),
        "station_count": len(per_station),
        "stations": sorted(per_station),
        "images_per_station": dict(sorted(per_station.items())),
        "total_boxes": total_boxes,
        "state_boxes": state_boxes,
        "step_boxes_ignored": sum(step_counts.values()),
        "empty_labels_after_filter": empty_after_filter,
        "state_class_counts": dict(state_counts.most_common()),
        "step_class_counts": dict(sorted(step_counts.items(), key=lambda kv: int(kv[0]))),
        "unmapped_counts": dict(unmapped),
    }


def check_files(name: str, image_dir: Path, label_dir: Path) -> dict:
    image_stems = {e.name.rsplit(".", 1)[0] for e in os.scandir(image_dir) if e.is_file() and e.name.lower().endswith((".jpg", ".jpeg", ".png"))}
    label_stems = {e.name[:-4] for e in os.scandir(label_dir) if e.is_file() and e.name.endswith(".txt")}
    return {
        "image_files": len(image_stems),
        "label_files": len(label_stems),
        "missing_labels": len(image_stems - label_stems),
        "labels_without_images": len(label_stems - image_stems),
    }


def sample_label_check(images: dict, anns: dict, split: str, n: int = 300) -> dict:
    ids = list(images)
    rng = random.Random(42)
    sample = rng.sample(ids, min(n, len(ids)))
    checked = 0
    mismatches = []
    for image_id in sample:
        stem = Path(images[image_id]["file_name"]).stem
        lf = DATA_RAW / "labels" / split / f"{stem}.txt"
        if not lf.exists():
            mismatches.append({"image": stem, "error": "missing_label_file"})
            continue
        label_ids = Counter()
        for line in lf.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if parts:
                label_ids[parts[0]] += 1
        coco_ids = Counter(str(a["category_id"]) for a in anns.get(image_id, []))
        checked += 1
        if label_ids != coco_ids:
            mismatches.append({"image": stem, "labels": dict(label_ids), "coco": dict(coco_ids)})
    return {"checked": checked, "mismatches": len(mismatches), "examples": mismatches[:5]}


def run_audit() -> None:
    cfg = yaml.safe_load(CLASSES_CFG.read_text(encoding="utf-8"))
    id_to_name = {str(k): v for k, v in cfg["names"].items()}

    train_images, train_anns = load_split("train")
    val_images, val_anns = load_split("val")

    train_ids = set(train_images)
    val_ids = {i for i, img in val_images.items() if station_of(img["file_name"]) in VAL_STATIONS}
    test_ids = {i for i, img in val_images.items() if station_of(img["file_name"]) in TEST_STATIONS}
    unassigned = sorted({station_of(img["file_name"]) for img in val_images.values()} - VAL_STATIONS - TEST_STATIONS)

    train = summarize("train", train_ids, train_images, train_anns, id_to_name)
    val = summarize("val", val_ids, val_images, val_anns, id_to_name)
    test = summarize("test", test_ids, val_images, val_anns, id_to_name)

    train_st, val_st, test_st = set(train["stations"]), set(val["stations"]), set(test["stations"])
    leakage = {
        "train_val": sorted(train_st & val_st),
        "train_test": sorted(train_st & test_st),
        "val_test": sorted(val_st & test_st),
    }

    files = {
        "train": check_files("train", DATA_RAW / "images" / "train", DATA_RAW / "labels" / "train"),
        "val": check_files("val", DATA_RAW / "images" / "val", DATA_RAW / "labels" / "val"),
    }

    report = {
        "source": "data/raw/GSO-Net",
        "split_policy": {
            "train": "GSO train split, all stations",
            "val_stations": sorted(VAL_STATIONS),
            "test_stations": sorted(TEST_STATIONS),
            "note": "64 stations total: 51 train, 7 val, 6 test; zero station overlap.",
        },
        "train": train,
        "val": val,
        "test": test,
        "files": files,
        "unassigned_val_stations": unassigned,
        "leakage": leakage,
        "zero_leakage": not any(leakage.values()),
        "label_sample_check": {
            "train": sample_label_check(train_images, train_anns, "train"),
            "val": sample_label_check(val_images, val_anns, "val"),
        },
        "totals": {
            "images": train["image_count"] + val["image_count"] + test["image_count"],
            "state_boxes": train["state_boxes"] + val["state_boxes"] + test["state_boxes"],
        },
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    SPLIT_PATH.write_text(
        json.dumps(
            {
                "train_stations": sorted(train_st),
                "val_stations": sorted(val_st),
                "test_stations": sorted(test_st),
                "unassigned_val_stations": unassigned,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("=== GSO-Net audit (COCO-derived) ===")
    for split in (train, val, test):
        print(
            f"{split['name']:5s} images {split['image_count']:6,} stations {split['station_count']:2d} "
            f"state_boxes {split['state_boxes']:7,} step_boxes {split['step_boxes_ignored']:6,} "
            f"empty {split['empty_labels_after_filter']:5,}"
        )
    print(f"files={files}")
    print(f"leakage={leakage} zero_leakage={report['zero_leakage']}")
    print(f"unassigned_val_stations={unassigned}")
    print(f"label_sample_check={report['label_sample_check']}")
    print(f"wrote {REPORT_PATH} and {SPLIT_PATH}")


if __name__ == "__main__":
    run_audit()
