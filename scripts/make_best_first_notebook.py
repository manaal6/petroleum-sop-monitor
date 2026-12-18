"""Generate the Kaggle best-first training notebook from the real script."""

from __future__ import annotations

import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "train_best_first.py"
NOTEBOOK = ROOT / "notebooks" / "train_best_first_kaggle.ipynb"


def cell(kind: str, source: str) -> dict:
    return {
        "cell_type": kind,
        "metadata": {},
        "source": source.splitlines(keepends=True),
        **({"execution_count": None, "outputs": []} if kind == "code" else {}),
    }


def main() -> int:
    b64 = base64.b64encode(SCRIPT.read_bytes()).decode("ascii")
    markdown = """# Petroleum Station SOP Monitor - Best First Model Training (Dual Tesla T4 DDP)

- **Architecture:** `yolo11m.pt` @ `imgsz=1280` with hierarchical 8-class remapping and rare-class oversampling.
- **Hardware:** 2x Tesla T4 GPUs via PyTorch DDP.
- **Dataset:** GSO-Net remapped to 8 classes.

**Stage 1** trains the 8-class base model. **Stage 2** (last cell) fine-tunes it
for the tiny clamp with `--clamp-focus` (`imgsz=1536`, lower LR, frozen
backbone, connected-clamp oversampling, copy-paste). Both stages reuse the
already-built dataset, so a dataset crash never repeats.
"""
    gpu = """!nvidia-smi
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"Device count: {torch.cuda.device_count()}")
assert torch.cuda.device_count() >= 2, "Please set Accelerator to 'GPU T4 x2' in the right sidebar!"
for i in range(torch.cuda.device_count()):
    print(f"GPU {i}: {torch.cuda.get_device_name(i)} ({torch.cuda.get_device_properties(i).total_memory / 1e9:.1f} GB VRAM)")
"""
    install = """!pip install -q "ultralytics>=8.4.236" pyyaml onnx onnxruntime
"""
    setup = f"""import base64
import os
from pathlib import Path

Path("scripts").mkdir(exist_ok=True)
b64_code = "{b64}"
Path("scripts/train_best_first.py").write_text(
    base64.b64decode(b64_code).decode("utf-8"),
    encoding="utf-8",
)
print("Wrote scripts/train_best_first.py")

SCRIPT_TEXT = Path("scripts/train_best_first.py").read_text(encoding="utf-8")
assert "decode_label_bytes" in SCRIPT_TEXT, (
    "STALE NOTEBOOK: this notebook embeds an old script. Re-download/upload the "
    "regenerated train_best_first_kaggle.ipynb before running."
)
assert "--reuse-data" in SCRIPT_TEXT, "STALE NOTEBOOK: missing --reuse-data support."
assert "2026-12-12b-clamp" in SCRIPT_TEXT, "STALE NOTEBOOK: old script version."
print(f"Script OK: {{len(SCRIPT_TEXT)}} bytes, contains decode_label_bytes + --reuse-data + clamp recipe")

INPUT_ROOT = Path("/kaggle/input")
CANDIDATES = list(INPUT_ROOT.glob("gso-net*"))
CANDIDATES += list((INPUT_ROOT / "datasets").glob("*/*"))
DATA_DIRS = sorted(
    str(p) for p in CANDIDATES
    if (p / "labels").is_dir()
    and "gso-net" in p.name.lower()
    and "smoke" not in p.name.lower()
)
print("Found GSO-Net parts:", DATA_DIRS)
assert DATA_DIRS, "No GSO-Net datasets found under /kaggle/input!"
"""
    restore = """# Optional resume. Set RESTORE = True only if you attached a checkpoint
# dataset and want to continue it (note: it keeps that checkpoint's epoch
# schedule). Leave False for a fresh run.
import shutil
from pathlib import Path

RESTORE = False
CKPT_DIR = Path("/kaggle/working/checkpoints")
CKPT_DIR.mkdir(parents=True, exist_ok=True)
found = [p for p in Path("/kaggle/input").rglob("last.pt")] if RESTORE else []
if found:
    shutil.copy(found[0], CKPT_DIR / "last.pt")
    size = (CKPT_DIR / "last.pt").stat().st_size
    print(f"Restored checkpoint: {found[0]} -> {CKPT_DIR / 'last.pt'} ({size} bytes)")
else:
    print("Starting fresh (no checkpoint restored)")
"""
    run = """backup = Path("/kaggle/working/checkpoints")
resume = f"--resume {backup / 'last.pt'}" if (backup / "last.pt").exists() else ""
print("Resume:", resume or "starting fresh")
raw_args = " ".join(f"--raw {d}" for d in DATA_DIRS)
cmd = (
    f"python scripts/train_best_first.py "
    f"{raw_args} "
    f"--out /kaggle/working/gso_v4_dataset "
    f"--model yolo11m.pt "
    f"--epochs 8 "
    f"--imgsz 1280 "
    f"--batch 8 "
    f"--device 0,1 "
    f"--workers 4 "
    f"--patience 10 "
    f"--oversample-clamp 4 "
    f"--oversample-carried 2 "
    f"--oversample-hose-disconnected 2 "
    f"--project /kaggle/working/runs "
    f"--name yolo11m_v4 "
    f"--backup-dir /kaggle/working/checkpoints "
    f"--reuse-data "
    f"{resume} "
    f"--export"
)
print("Running:", cmd)
!{cmd}
"""
    clamp = """# Stage 2: clamp-focused fine-tune from the Stage 1 base weights.
# Run this in a SEPARATE kernel run (Stage 1 + Stage 2 exceed one session).
RUN_CLAMP = False
base = Path("/kaggle/working/runs/yolo11m_v4/weights/best.pt")
print("Stage 2 enabled:", RUN_CLAMP, "| base weights:", base, "exists:", base.exists())
if RUN_CLAMP and base.exists():
    raw_args = " ".join(f"--raw {d}" for d in DATA_DIRS)
    cmd = (
        f"python scripts/train_best_first.py "
        f"{raw_args} "
        f"--out /kaggle/working/gso_v4_dataset "
        f"--model {base} "
        f"--clamp-focus "
        f"--epochs 4 "
        f"--batch 8 "
        f"--device 0,1 "
        f"--workers 4 "
        f"--project /kaggle/working/runs "
        f"--name yolo11m_v4_clamp "
        f"--backup-dir /kaggle/working/checkpoints_clamp "
        f"--reuse-data "
        f"--export"
    )
    print("Running:", cmd)
    !{cmd}
else:
    print("Skipping Stage 2: train Stage 1 first.")
"""
    notebook = {
        "cells": [
            cell("markdown", markdown),
            cell("code", gpu),
            cell("code", install),
            cell("code", setup),
            cell("code", restore),
            cell("code", run),
            cell("code", clamp),
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 2,
    }
    NOTEBOOK.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    print(f"Wrote {NOTEBOOK}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
