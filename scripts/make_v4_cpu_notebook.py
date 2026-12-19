"""Generate notebooks/train_v4_cpu.ipynb for Kaggle 2-CPU v4 training."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "train_v4_cpu.ipynb"


def cell(kind: str, source: str) -> dict:
    return {
        "cell_type": kind,
        "metadata": {},
        "source": source.strip("\n").splitlines(keepends=True),
        **({"execution_count": None, "outputs": []} if kind == "code" else {}),
    }


cells = [
    cell(
        "markdown",
        """# Petroleum Station SOP Monitor - v4 Dataset CPU Training (2 CPUs)

Fallback notebook for running v4 dataset training (`GSO-Net` + 23 public clamp
add-on images: 6 `clamp_connected`, 17 `clamp_not_connected`) on **2 CPUs** when
Kaggle's weekly GPU quota is exhausted.

Supports two input layouts automatically:
1. **Kaggle `gopetrol-clamp-fix-v1` + `gso-net-*`** (uses `train_best_first.py` with `--extra-yolo` and `--clamp-train-limit`).
2. **Pre-built v4 `data.yaml`** under `/kaggle/input` or local `runs/v4_with_clamp/data.yaml`.

### Measured CPU timing expectations (2-core i5-6300U baseline, `imgsz=320`, `batch=4`)
- `yolo11n.pt`: ~2.33 s/batch -> ~28.6 min/epoch on 2,756 train + 200 val images (~4.8 h for 10 epochs).
- `yolo11m.pt` / `sop_yolo_best_v4.pt`: ~35-60 s/batch -> ~7-11 h/epoch on 2,756 train images; use `--clamp-train-limit 120 --clamp-train-negatives 30` or wait for GPU quota reset for full 1280px fine-tuning.""",
    ),
    cell(
        "code",
        """!pip install -q "ultralytics>=8.3.0" pyyaml""",
    ),
    cell(
        "code",
        """import os
import shutil
from pathlib import Path
import yaml

print("CPU count:", os.cpu_count())

INPUT_ROOT = Path("/kaggle/input")
FIX_ROOTS = sorted(
    p for p in INPUT_ROOT.rglob("gopetrol-clamp-fix*") if p.is_dir()
)
GSO_PARTS = sorted(
    str(p)
    for p in INPUT_ROOT.rglob("gso-net*")
    if p.is_dir() and (p / "labels").is_dir() and "smoke" not in p.name.lower()
)
print("Fix roots (recursive):", FIX_ROOTS)
print("GSO parts (recursive):", GSO_PARTS)

PREBUILT_YAML = None
for root in (INPUT_ROOT, Path.cwd() / "runs" / "v4_with_clamp"):
    if not root.exists():
        continue
    for p in root.rglob("data.yaml"):
        try:
            doc = yaml.safe_load(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(doc, dict) or "train" not in doc or "val" not in doc:
            continue
        names = doc.get("names", {})
        vals = names.values() if isinstance(names, dict) else names
        if any("clamp_connected" in str(n) for n in vals):
            PREBUILT_YAML = p
            break
    if PREBUILT_YAML is not None:
        break

MODE = "kaggle_parts" if (FIX_ROOTS and GSO_PARTS) else ("prebuilt" if PREBUILT_YAML else None)
print("Detected mode:", MODE)
print("Fix roots:", FIX_ROOTS)
print("GSO parts:", GSO_PARTS)
print("Prebuilt data.yaml:", PREBUILT_YAML)
assert MODE is not None, 'Attach gopetrol-clamp-fix-v1 + gso-net-* or a pre-built v4 data.yaml.'""",
    ),
    cell(
        "code",
        """import subprocess
import sys
import time
from ultralytics import YOLO

# Use yolo11n.pt for feasible multi-epoch CPU runs, or set USE_V4_WEIGHTS = True
# with a small CLAMP_TRAIN_LIMIT for a slow yolo11m fine-tune smoke on 2 CPUs.
USE_V4_WEIGHTS = False
EPOCHS = 10
IMGSZ = 320
BATCH = 4
WORKERS = 2
CLAMP_TRAIN_LIMIT = 200
CLAMP_TRAIN_NEGATIVES = 50

t0 = time.time()
if MODE == "kaggle_parts":
    fix = FIX_ROOTS[0]
    repo_dir = Path("/kaggle/working/gopetrol")
    if not (repo_dir / "scripts" / "train_best_first.py").is_file():
        subprocess.run(
            [
                "git", "clone", "--depth", "1",
                "https://github.com/manaal6/petroleum-sop-monitor.git",
                str(repo_dir),
            ],
            check=True,
        )
    script_path = repo_dir / "scripts" / "train_best_first.py"
    addons = sorted(
        p.parent
        for p in fix.rglob("data.yaml")
        if (p.parent / "images" / "train").is_dir() and (p.parent / "labels" / "train").is_dir()
    )
    model_arg = "yolo11n.pt"
    cmd = [sys.executable, str(script_path)]
    for d in GSO_PARTS:
        cmd += ["--raw", d]
    for a in addons:
        cmd += ["--extra-yolo", str(a)]
    cmd += [
        "--out", "/kaggle/working/gso_v4_cpu_dataset",
        "--model", model_arg,
        "--clamp-train-limit", str(CLAMP_TRAIN_LIMIT),
        "--clamp-train-negatives", str(CLAMP_TRAIN_NEGATIVES),
        "--epochs", str(EPOCHS),
        "--imgsz", str(IMGSZ),
        "--batch", str(BATCH),
        "--device", "cpu",
        "--workers", str(WORKERS),
        "--oversample-clamp", "6",
        "--oversample-connected", "2",
        "--project", "/kaggle/working/runs",
        "--name", "v4_cpu",
        "--backup-dir", "/kaggle/working/checkpoints_cpu",
    ]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)
else:
    model_arg = "models/sop_yolo_best_v4.pt" if (USE_V4_WEIGHTS and Path("models/sop_yolo_best_v4.pt").is_file()) else "yolo11n.pt"
    model = YOLO(model_arg)
    results = model.train(
        data=str(PREBUILT_YAML),
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        device="cpu",
        workers=WORKERS,
        project="/kaggle/working/runs" if Path("/kaggle/working").exists() else "runs/best_first",
        name="v4_cpu",
        exist_ok=True,
        seed=42,
    )
    metrics = model.val(data=str(PREBUILT_YAML), imgsz=IMGSZ, batch=BATCH, device="cpu")
    print("mAP50:", float(metrics.box.map50))
    print("mAP50-95:", float(metrics.box.map))

print(f"Elapsed: {time.time() - t0:.1f} s")""",
    ),
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 2,
}


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    print(f"Wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
