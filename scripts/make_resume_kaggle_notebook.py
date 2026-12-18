from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "resume_kaggle_from_epoch5.ipynb"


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
# Resume or Fresh-Start Petroleum Station SOP Monitor YOLO11s on Kaggle 2x T4

## Before running

1. **Find the real 4-epoch checkpoint.** The file `E:\Petroleum Station SOP Monitor\runs\yolo11s.pt`
   is the official pretrained base model (`epoch=-1`), not the 4-epoch checkpoint.
   The real file must be `last.pt` (best) or `best.pt` from the 4-epoch run.
2. **If the old Kaggle session is still open**, download
   `/kaggle/working/runs/gso_yolo11s_prod/weights/last.pt` now. Do not close the
   session until that file is saved.
3. **Upload that checkpoint to Kaggle as a private dataset**, e.g.
   `gso-yolo11s-epoch4`, and attach it to this notebook.
4. Attach the existing datasets: `gso-net-train-a`, `gso-net-train-b`, `gso-net-val`.
5. Set **Accelerator = GPU T4 x2**, **Internet = On**, and preferably
   **Persistence = Files**.

This notebook first searches `/kaggle/working` and `/kaggle/input` for a
checkpoint. If it finds one, it continues from that checkpoint. If it finds no
checkpoint, it stops with an error because `ALLOW_FRESH_START = False` in cell 3.
Set that flag to `True` only if you deliberately want a fresh 15-epoch run from
`yolo11s.pt`.

Every epoch is snapshotted to `/kaggle/working/checkpoints/progress.zip`.
Download that zip after the first epoch and after every few epochs; do not rely on
Kaggle keeping `/kaggle/working` after the session ends.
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
assert torch.cuda.device_count() >= 2, "Select Accelerator = GPU T4 x2 in the right sidebar."
for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    print(f"GPU {i}: {props.name} {props.total_memory / 1e9:.1f} GB")
""",
    ),
    cell(
        "code",
        r"""
from pathlib import Path

import torch

MIN_COMPLETED_EPOCHS = 4
TOTAL_EPOCHS = 15
ALLOW_FRESH_START = False

search_roots = [Path("/kaggle/working"), Path("/kaggle/input")]
paths = []
for root in search_roots:
    if root.exists():
        paths.extend(root.rglob("*.pt"))
paths = sorted({p for p in paths if p.is_file()})

rows = []
for path in paths:
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        print(f"SKIP {path}: {exc}")
        continue
    if not isinstance(ckpt, dict):
        continue
    train_args = ckpt.get("train_args") or {}
    completed = int(ckpt.get("epoch", -1)) + 1
    total = int(train_args.get("epochs", TOTAL_EPOCHS))
    has_optimizer = bool(ckpt.get("optimizer"))
    has_ema = ckpt.get("ema") is not None
    rows.append(
        {
            "path": path,
            "completed": completed,
            "total": total,
            "has_optimizer": has_optimizer,
            "has_ema": has_ema,
            "project": train_args.get("project"),
            "name": train_args.get("name"),
        }
    )
    print(
        f"FOUND {path} | completed={completed}/{total} | "
        f"optimizer={has_optimizer} | ema={has_ema} | project={train_args.get('project')} | name={train_args.get('name')}"
    )

valid = [r for r in rows if r["completed"] >= MIN_COMPLETED_EPOCHS]
partial = [r for r in rows if r["completed"] > 0]
candidates = valid or partial

if candidates:
    exact = [r for r in candidates if r["has_optimizer"] and r["has_ema"]]
    choice = max(exact or candidates, key=lambda r: (r["completed"], r["has_optimizer"] and r["has_ema"]))
    CHECKPOINT_PATH = choice["path"]
    CKPT_COMPLETED = choice["completed"]
    CKPT_TOTAL = choice["total"]
    CKPT_HAS_OPTIMIZER = choice["has_optimizer"] and choice["has_ema"]
    RUN_MODE = "resume" if CKPT_COMPLETED >= MIN_COMPLETED_EPOCHS else "warm_partial"
    print("\nSELECTED:", CHECKPOINT_PATH)
    print(f"Completed epochs: {CKPT_COMPLETED}/{CKPT_TOTAL}")
    print(f"Exact resume possible: {CKPT_HAS_OPTIMIZER}")
    print(f"Will train to epoch: {TOTAL_EPOCHS}")
elif ALLOW_FRESH_START:
    CHECKPOINT_PATH = None
    CKPT_COMPLETED = 0
    CKPT_TOTAL = TOTAL_EPOCHS
    CKPT_HAS_OPTIMIZER = False
    RUN_MODE = "fresh"
    print("\n" + "!" * 72)
    print("WARNING: no usable training checkpoint was found.")
    print("Starting a FRESH 15-epoch run from pretrained yolo11s.pt.")
    print("The lost epochs cannot be recovered. Snapshots will start at epoch 1.")
    print("!" * 72)
else:
    raise FileNotFoundError(
        "\nNo usable checkpoint was found under /kaggle/working or /kaggle/input, "
        "and ALLOW_FRESH_START is False.\n"
        "Attach the real last.pt/best.pt or set ALLOW_FRESH_START = True.\n"
        f"Checkpoints inspected: {len(rows)}"
    )
""",
    ),
    cell(
        "code",
        r"""
import os
from pathlib import Path

from tqdm.auto import tqdm

PROCESSED_DIR = Path("/kaggle/working/gso_yolo")
DATA_YAML = PROCESSED_DIR / "data.yaml"
VAL_STATIONS = {"02", "06", "07", "09", "15", "16", "18"}
TEST_STATIONS = {"35", "44", "48", "57", "62", "64"}
VALID_CLASSES = {str(i) for i in range(15)}
MIN_TRAIN_LABELS = 40000

DATA_DIRS = sorted(
    p
    for p in Path("/kaggle/input").glob("*")
    if (p / "labels").is_dir()
    and "gso-net" in p.name.lower()
    and "smoke" not in p.name.lower()
)
if not DATA_DIRS:
    raise FileNotFoundError("Attach gso-net-train-a, gso-net-train-b, and gso-net-val.")
print("Using DATA_DIRS:", DATA_DIRS)

train_labels_dir = PROCESSED_DIR / "labels" / "train"
already_staged = DATA_YAML.exists() and train_labels_dir.is_dir() and len(list(train_labels_dir.glob("*.txt"))) >= MIN_TRAIN_LABELS

if already_staged:
    print("Dataset already staged at", PROCESSED_DIR)
else:
    for split in ("train", "val", "test"):
        (PROCESSED_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (PROCESSED_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    print("Staging train split...")
    train_lbls = sorted(
        {p.stem: p for d in DATA_DIRS for p in (d / "labels" / "train").glob("*.txt")}.values()
    )
    for lf in tqdm(train_lbls):
        out_lines = []
        try:
            for line in lf.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if parts and parts[0] in VALID_CLASSES:
                    out_lines.append(line.strip())
        except Exception:
            continue
        (PROCESSED_DIR / "labels" / "train" / lf.name).write_text("\n".join(out_lines), encoding="utf-8")
        img_path = lf.parents[2] / "images" / "train" / (lf.stem + ".jpg")
        if not img_path.exists():
            img_path = lf.parents[2] / "images" / "train" / (lf.stem + ".png")
        dst = PROCESSED_DIR / "images" / "train" / img_path.name
        if img_path.exists() and not dst.exists():
            try:
                os.symlink(img_path, dst)
            except Exception:
                pass

    print("Staging val/test splits...")
    val_lbls = sorted(
        {p.stem: p for d in DATA_DIRS for p in (d / "labels" / "val").glob("*.txt")}.values()
    )
    for lf in tqdm(val_lbls):
        station = lf.stem.split("_")[0]
        target_split = "val" if station in VAL_STATIONS else "test"
        out_lines = []
        try:
            for line in lf.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if parts and parts[0] in VALID_CLASSES:
                    out_lines.append(line.strip())
        except Exception:
            continue
        (PROCESSED_DIR / "labels" / target_split / lf.name).write_text("\n".join(out_lines), encoding="utf-8")
        img_path = lf.parents[2] / "images" / "val" / (lf.stem + ".jpg")
        if not img_path.exists():
            img_path = lf.parents[2] / "images" / "val" / (lf.stem + ".png")
        dst = PROCESSED_DIR / "images" / target_split / img_path.name
        if img_path.exists() and not dst.exists():
            try:
                os.symlink(img_path, dst)
            except Exception:
                pass

    DATA_YAML.write_text(
        '''path: /kaggle/working/gso_yolo
train: images/train
val: images/val
test: images/test

names:
  0: tanker_moving_true
  1: tanker_moving_false
  2: tanker_stopped_true
  3: tanker_stopped_false
  4: staff_standing
  5: staff_bending
  6: staff_walking
  7: staff_operating
  8: clamp_connected
  9: clamp_disconnected
  10: clamp_floating
  11: extinguisher_deployed
  12: extinguisher_carried
  13: discharge_connected
  14: discharge_disconnected
''',
        encoding="utf-8",
    )

counts = {
    split: len(list((PROCESSED_DIR / "labels" / split).glob("*.txt")))
    for split in ("train", "val", "test")
}
print("Label counts:", counts)
assert counts["train"] >= MIN_TRAIN_LABELS, f"Train split incomplete: {counts['train']} labels"
assert counts["val"] > 0, "Validation split is empty"
assert counts["test"] > 0, "Test split is empty"
print("Dataset ready at", DATA_YAML)
""",
    ),
    cell(
        "code",
        r"""
import os
import shutil
import zipfile
from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.utils import RANK

RUN_ROOT = Path("/kaggle/working/runs")
SNAPSHOT_DIR = Path("/kaggle/working/checkpoints")
SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)


def snapshot_progress(trainer):
    if RANK not in {-1, 0}:
        return
    try:
        src = Path(trainer.save_dir) / "weights" / "last.pt"
        if not src.exists():
            return
        epoch = int(getattr(trainer, "epoch", -1)) + 1
        shutil.copy2(src, SNAPSHOT_DIR / f"last_epoch{epoch:02d}.pt")
        shutil.copy2(src, SNAPSHOT_DIR / "last.pt")
        tmp = SNAPSHOT_DIR / f"progress.zip.tmp.{os.getpid()}"
        if tmp.exists():
            tmp.unlink()
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as zf:
            zf.write(SNAPSHOT_DIR / "last.pt", "last.pt")
            for name in ("results.csv", "args.yaml", "results.png"):
                p = Path(trainer.save_dir) / name
                if p.exists():
                    zf.write(p, name)
        tmp.replace(SNAPSHOT_DIR / "progress.zip")
        print(f"[snapshot] epoch {epoch:02d} saved to {SNAPSHOT_DIR}")
    except Exception as exc:
        print(f"[snapshot] skipped: {exc}")


FRESH_RUN_NAME = "gso_yolo11s_prod"
TRAIN_KWARGS = dict(
    imgsz=960,
    batch=32,
    device=[0, 1],
    workers=4,
    project=str(RUN_ROOT),
    save=True,
    save_period=1,
    exist_ok=True,
    amp=True,
    mosaic=1.0,
    mixup=0.1,
    degrees=5.0,
    scale=0.5,
    plots=True,
)

print("RUN_MODE:", RUN_MODE)

if CHECKPOINT_PATH is None:
    print("Starting FRESH training from yolo11s.pt...")
    model = YOLO("yolo11s.pt")
    if hasattr(model, "add_callback"):
        model.add_callback("on_train_epoch_end", snapshot_progress)
    model.train(
        data=str(DATA_YAML),
        epochs=TOTAL_EPOCHS,
        name=FRESH_RUN_NAME,
        **TRAIN_KWARGS,
    )
else:
    ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    train_args = dict(ckpt.get("train_args") or {})
    original_project = Path(train_args.get("project") or RUN_ROOT)
    if not original_project.is_absolute() or str(original_project).startswith("/kaggle/input"):
        original_project = RUN_ROOT
    original_name = train_args.get("name") or "gso_yolo11s_prod"

    target = original_project / original_name / "weights" / "last.pt"
    target.parent.mkdir(parents=True, exist_ok=True)
    if Path(CHECKPOINT_PATH) != target:
        shutil.copy2(CHECKPOINT_PATH, target)

    train_args.update(
        {
            "data": str(DATA_YAML),
            "epochs": TOTAL_EPOCHS,
            "project": str(original_project),
            "name": original_name,
            "save": True,
            "save_period": 1,
            "device": [0, 1],
            "workers": 4,
            "exist_ok": True,
        }
    )
    ckpt["train_args"] = train_args
    torch.save(ckpt, target)

    print(f"Checkpoint ready: {target}")
    print(f"Completed: {CKPT_COMPLETED}/{TOTAL_EPOCHS}; remaining: {max(0, TOTAL_EPOCHS - CKPT_COMPLETED)}")

    if CKPT_COMPLETED >= TOTAL_EPOCHS:
        print("Already at target epoch count; skipping training.")
        model = YOLO(str(target))
    elif CKPT_HAS_OPTIMIZER:
        print("Exact resume from optimizer checkpoint...")
        model = YOLO(str(target))
        if hasattr(model, "add_callback"):
            model.add_callback("on_train_epoch_end", snapshot_progress)
        model.train(resume=True)
    else:
        print("Warm start: no optimizer state; training only the remaining epochs.")
        model = YOLO(str(target))
        if hasattr(model, "add_callback"):
            model.add_callback("on_train_epoch_end", snapshot_progress)
        model.train(
            data=str(DATA_YAML),
            epochs=TOTAL_EPOCHS - CKPT_COMPLETED,
            name=f"{original_name}_warm",
            **TRAIN_KWARGS,
        )
""",
    ),
    cell(
        "code",
        r"""
import zipfile
from pathlib import Path

from ultralytics import YOLO

run_dir = Path(model.trainer.save_dir)
best = run_dir / "weights" / "best.pt"
last = run_dir / "weights" / "last.pt"
if not best.exists():
    best = last

eval_model = YOLO(str(best))
metrics = eval_model.val(data=str(DATA_YAML), split="test", imgsz=960, device=0)
print(f"Test mAP50: {metrics.box.map50:.4f}")
print(f"Test mAP50-95: {metrics.box.map:.4f}")

onnx_path = Path(str(eval_model.export(format="onnx", imgsz=960, dynamic=True, device=0)))

out_zip = Path("/kaggle/working/go_petroleum_resume_model.zip")
with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_STORED) as zf:
    for path, arcname in [
        (best, "best.pt"),
        (last, "last.pt"),
        (onnx_path, "best.onnx"),
        (run_dir / "results.csv", "results.csv"),
        (run_dir / "args.yaml", "args.yaml"),
        (run_dir / "confusion_matrix.png", "confusion_matrix.png"),
        (run_dir / "val_batch0_pred.jpg", "val_batch0_pred.jpg"),
        (Path("/kaggle/working/checkpoints/progress.zip"), "progress.zip"),
    ]:
        if path.exists():
            zf.write(path, arcname)

print("Download:", out_zip)
""",
    ),
    cell(
        "markdown",
        r"""
## Progress safety

- `save_period=1` saves every epoch.
- `snapshot_progress` copies each epoch to `/kaggle/working/checkpoints/`.
- `/kaggle/working/checkpoints/progress.zip` is rewritten atomically every epoch.
- **Download `progress.zip` after epoch 1 and after every few epochs.** Saving it
  only in Kaggle Output is not enough; this session already proved that.
- Final download: `/kaggle/working/go_petroleum_resume_model.zip`.
""",
    ),
]

notebook = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 2,
}

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"Wrote {OUT}")
