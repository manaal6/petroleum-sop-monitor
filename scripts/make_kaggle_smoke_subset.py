"""Build a small, uploadable Kaggle smoke subset from GSO-Net.

- 5% of the train split (seed 42, same as the notebook)
- 10% per station of the 7 validation stations
- the 6 test stations are excluded entirely

Images are hardlinked (fallback: copied); labels are filtered to classes 0-14.
"""

from __future__ import annotations

import json
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path

SRC = Path("data/raw/GSO-Net")
OUT = Path("runs/kaggle_smoke/GSO-Net")
VAL_STATIONS = {"02", "06", "07", "09", "15", "16", "18"}
TEST_STATIONS = {"35", "44", "48", "57", "62", "64"}
STATE_IDS = {str(i) for i in range(15)}


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def stage(label_file: Path, image_split: str, target: str) -> None:
    kept = []
    for line in label_file.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if parts and parts[0] in STATE_IDS:
            kept.append(line.strip())
    (OUT / "labels" / target / label_file.name).write_text("\n".join(kept), encoding="utf-8")
    img = SRC / "images" / image_split / (label_file.stem + ".jpg")
    if not img.exists():
        img = SRC / "images" / image_split / (label_file.stem + ".png")
    if not img.exists():
        raise FileNotFoundError(f"No image for {label_file.name}")
    link_or_copy(img, OUT / "images" / target / img.name)


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    for split in ["train", "val", "test"]:
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)

    train_labels = list((SRC / "labels" / "train").glob("*.txt"))
    random.seed(42)
    sample_train = random.sample(train_labels, max(1, int(len(train_labels) * 0.05)))
    for lf in sample_train:
        stage(lf, "train", "train")

    val_labels = list((SRC / "labels" / "val").glob("*.txt"))
    by_station = defaultdict(list)
    for lf in val_labels:
        by_station[lf.stem.split("_")[0]].append(lf)

    missing = VAL_STATIONS - set(by_station)
    assert not missing, f"Missing val stations: {sorted(missing)}"

    selected = []
    for st in sorted(VAL_STATIONS):
        files = by_station[st]
        k = max(1, int(round(len(files) * 0.10)))
        selected.extend(random.sample(files, k))
    for lf in selected:
        stage(lf, "val", "val")

    meta = {
        "source": str(SRC),
        "seed": 42,
        "train_fraction": 0.05,
        "val_fraction_per_station": 0.10,
        "val_stations": sorted(VAL_STATIONS),
        "excluded_test_stations": sorted(TEST_STATIONS),
        "train_images": len(sample_train),
        "val_images": len(selected),
    }
    (OUT / "SMOKE_PREBUILT").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (OUT / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "title": "GSO-Net Smoke Subset",
                "id": "YOUR_KAGGLE_USERNAME/gso-net-smoke",
                "licenses": [{"name": "CC-BY-NC-4.0"}],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"train images: {len(sample_train):,}")
    print(f"val images:   {len(selected):,}")
    print(f"output:       {OUT}")
    print("next: replace YOUR_KAGGLE_USERNAME in dataset-metadata.json")


if __name__ == "__main__":
    main()
