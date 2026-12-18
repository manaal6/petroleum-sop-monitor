"""Generate the Kaggle notebook for the stage-2 clamp ROI detector."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "train_clamp_roi_kaggle.ipynb"


def cell(kind: str, text: str) -> dict:
    return {
        "cell_type": kind,
        "metadata": {},
        "source": text.strip("\n").splitlines(keepends=True),
        **({"execution_count": None, "outputs": []} if kind == "code" else {}),
    }


cells = [
    cell(
        "markdown",
        r"""
# Petroleum Station SOP Monitor - Stage-2 Clamp ROI Detector on Kaggle 2x T4

This trains a dedicated clamp detector on **tanker ROI crops**. It is the second
stage after the full-frame tanker detector.

## Attach

A private Kaggle dataset named `petroleum-sop-monitor-clamp-roi` containing:

```text
dataset.yaml
images/train/*.jpg
labels/train/*.txt
images/val/*.jpg
labels/val/*.txt
```

The dataset was built from GSO-Net **train/val stations only**. The locked test
stations `35, 44, 48, 57, 62, 64` are excluded. This notebook merges the old
train and val splits, holds out sites `02` and `09` for early stopping, and
trains on every other non-test station.

## Kaggle settings

- Accelerator: **GPU T4 x2**
- Internet: **On**
- Persistence: **Files** (recommended)

## Expected time

- **5-8 hours** for 60 epochs at `imgsz=1280` on **2x T4** with the full
  17.5k-image train split. Early stopping may finish sooner.
- `save_period=10` snapshots the model during training.
- If CUDA runs out of memory, set `BATCH = 12` (6/GPU) and rerun.

## Output

`/kaggle/working/clamp_roi_output.zip` with `best.pt`, `last.pt`, `results.csv`,
validation plots, per-class metrics, and ONNX if export succeeds.
""",
    ),
    cell(
        "code",
        r"""
!nvidia-smi
import importlib.util
import subprocess
import sys

if importlib.util.find_spec("ultralytics") is None:
    print("Installing ultralytics...")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "ultralytics>=8.3.0", "pyyaml", "onnx", "onnxruntime"],
        check=True,
    )

import torch

print("CUDA:", torch.cuda.is_available(), "GPUs:", torch.cuda.device_count())
assert torch.cuda.is_available(), "Select Accelerator = GPU T4 x2 in the right sidebar."
for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    print(f"GPU {i}: {props.name} {props.total_memory / 1e9:.1f} GB")
""",
    ),
    cell(
        "code",
        r"""
from pathlib import Path
import os
import shutil
import yaml

patterns = ["*/dataset.yaml", "*/*/dataset.yaml"]
candidates = []
for pattern in patterns:
    for path in Path("/kaggle/input").glob(pattern):
        if "clamp_connected" in path.read_text(encoding="utf-8"):
            candidates.append(path)
assert candidates, "Attach the petroleum-sop-monitor-clamp-roi dataset first."
source_yaml = candidates[0]
source_root = source_yaml.parent

# Rebuild the split on Kaggle: every non-test station goes to train except two
# held-out sites used only for early stopping. This removes the old 7-station
# validation set from the training pool and merges it back in.
VAL_HOLDOUT = {"02", "09"}
target_root = Path("/kaggle/working/clamp_roi_all")
if target_root.exists():
    shutil.rmtree(target_root)
for split in ("train", "val"):
    (target_root / "images" / split).mkdir(parents=True, exist_ok=True)
    (target_root / "labels" / split).mkdir(parents=True, exist_ok=True)

def station_of(path: Path) -> str:
    return path.stem.split("_")[0]

counts = {"train": 0, "val": 0, "missing_labels": 0}
for source_split in ("train", "val"):
    image_dir = source_root / "images" / source_split
    for image_path in sorted(image_dir.glob("*.jpg")):
        target_split = "val" if station_of(image_path) in VAL_HOLDOUT else "train"
        label_path = source_root / "labels" / source_split / f"{image_path.stem}.txt"
        target_image = target_root / "images" / target_split / image_path.name
        target_label = target_root / "labels" / target_split / label_path.name
        os.symlink(image_path, target_image)
        if label_path.is_file():
            os.symlink(label_path, target_label)
        else:
            target_label.write_text("", encoding="utf-8")
            counts["missing_labels"] += 1
        counts[target_split] += 1

doc = yaml.safe_load(source_yaml.read_text(encoding="utf-8"))
doc["path"] = str(target_root)
data_yaml = Path("/kaggle/working/clamp_roi_all.yaml")
data_yaml.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")

print("source:", source_root)
print("new dataset:", target_root)
print("train images:", counts["train"])
print("val images:  ", counts["val"])
print("missing labels:", counts["missing_labels"])
print("names:", doc.get("names"))
""",
    ),
    cell(
        "code",
        r"""
from ultralytics import YOLO

IMGSZ = 1280
EPOCHS = 60
BATCH = 16  # 8 per GPU on 2x T4
WORKERS = 2
TRAIN_DEVICE = [0, 1]
VAL_DEVICE = 0
RUN_NAME = "clamp_roi_yolo11s_all"
PROJECT = "/kaggle/working/runs"

model = YOLO("yolo11s.pt")
results = model.train(
    data=str(data_yaml),
    imgsz=IMGSZ,
    epochs=EPOCHS,
    batch=BATCH,
    device=TRAIN_DEVICE,
    workers=WORKERS,
    patience=15,
    project=PROJECT,
    name=RUN_NAME,
    exist_ok=True,
    seed=42,
    deterministic=True,
    pretrained=True,
    optimizer="auto",
    cos_lr=True,
    amp=True,
    cache=False,
    plots=True,
    save=True,
    save_period=10,
    val=True,
    cls_pw=0.5,
    mosaic=0.3,
    close_mosaic=10,
    fliplr=0.0,
    degrees=5.0,
    translate=0.10,
    scale=0.30,
    hsv_h=0.015,
    hsv_s=0.5,
    hsv_v=0.4,
    mixup=0.0,
    erasing=0.0,
    verbose=True,
)
print(results)
""",
    ),
    cell(
        "code",
        r"""
from pathlib import Path
import json

run_dir = Path(PROJECT) / RUN_NAME
best_path = run_dir / "weights" / "best.pt"
last_path = run_dir / "weights" / "last.pt"
assert best_path.is_file(), f"best.pt missing: {best_path}"

model = YOLO(str(best_path))
metrics = model.val(
    data=str(data_yaml),
    imgsz=IMGSZ,
    batch=BATCH,
    device=VAL_DEVICE,
    plots=True,
    project=PROJECT,
    name="clamp_roi_val",
    exist_ok=True,
)

names = model.names
if isinstance(names, dict):
    names = [names[i] for i in sorted(names)]
ap50 = list(map(float, metrics.box.ap50))
ap = list(map(float, metrics.box.ap))
maps = list(map(float, metrics.box.maps))
per_class = {
    name: {"ap50": ap50[i], "ap50_95": maps[i]}
    for i, name in enumerate(names)
}
payload = {
    "imgsz": IMGSZ,
    "epochs": EPOCHS,
    "batch": BATCH,
    "map50": float(metrics.box.map50),
    "map50_95": float(metrics.box.map),
    "precision": float(metrics.box.mp),
    "recall": float(metrics.box.mr),
    "per_class": per_class,
    "best_path": str(best_path),
    "last_path": str(last_path),
}
metrics_path = Path("/kaggle/working/clamp_roi_metrics.json")
metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
print(json.dumps(payload, indent=2))
""",
    ),
    cell(
        "code",
        r"""
from pathlib import Path
import shutil
import zipfile

onnx_path = None
try:
    exported = model.export(format="onnx", imgsz=IMGSZ, opset=12, simplify=True, dynamic=False)
    onnx_path = Path(exported)
    print("ONNX:", onnx_path)
except Exception as exc:
    print("ONNX export failed; best.pt is still available:", exc)

run_dir = Path(PROJECT) / RUN_NAME
weights_dir = run_dir / "weights"
output_zip = Path("/kaggle/working/clamp_roi_output.zip")
with zipfile.ZipFile(output_zip, "w", zipfile.ZIP_DEFLATED) as zf:
    for path in [
        weights_dir / "best.pt",
        weights_dir / "last.pt",
        run_dir / "results.csv",
        run_dir / "args.yaml",
        Path("/kaggle/working/clamp_roi_metrics.json"),
        onnx_path,
    ]:
        if path is not None and Path(path).is_file():
            zf.write(path, arcname=Path(path).name)
    for path in run_dir.rglob("*.png"):
        zf.write(path, arcname=f"plots/{path.name}")

shutil.copy2(weights_dir / "best.pt", "/kaggle/working/clamp_roi_best.pt")
print("wrote", output_zip, f"{output_zip.stat().st_size / 1e6:.1f} MB")
print("wrote /kaggle/working/clamp_roi_best.pt")
""",
    ),
    cell(
        "markdown",
        r"""
## Next integration step

1. Download `clamp_roi_output.zip`.
2. Run stage 1: detect the tanker on the full frame.
3. Crop the tanker region with the same 15% margin used in training.
4. Run this clamp model on the crop at `imgsz=1280`.
5. Feed `clamp_connected` / `clamp_disconnected` / `clamp_floating` into the
   temporal rules engine; do not infer connection from geometry alone.

The locked test stations were never used for this training set.
""",
    ),
]


def main() -> None:
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
