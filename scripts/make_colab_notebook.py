"""Generate notebooks/train_colab_drive.ipynb for Colab + Google Drive training."""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path("notebooks/train_colab_drive.ipynb")


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.strip("\n").splitlines(True),
    }


cells = [
    md(
        """
# Petroleum Station SOP Monitor — Colab + Google Drive training

Full-data YOLO11s training without uploading 22.5 GB to Kaggle.

- **Dataset:** `/content/drive/MyDrive/GSO-Net` (already in Google Drive).
- **Split:** 51 train stations / 7 val stations / 6 test stations, unchanged.
- **Hardware:** one Colab T4. Slower than 2x T4, but the dataset is already in Drive.
- **Checkpoints:** every epoch to `MyDrive/gso_runs/gso_yolo11s_colab/weights`.
- **Resume:** rerun cells 1–5 after a disconnect; `last.pt` is detected automatically.

Do not evaluate the 6 test stations until the final model is chosen.
"""
    ),
    code(
        """
from google.colab import drive
drive.mount('/content/drive')

import torch
print('CUDA available:', torch.cuda.is_available())
print('Device count:', torch.cuda.device_count())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
    print('VRAM GB:', round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1))
"""
    ),
    code(
        """
!pip install -q "ultralytics>=8.3.0" pyyaml onnx onnxruntime
"""
    ),
    code(
        """
import os
import random
import shutil
import json
from pathlib import Path
import time

import numpy as np
import torch
from tqdm.auto import tqdm

DATA_ROOT = Path('/content/drive/MyDrive/GSO-Net')
PROCESSED_DIR = Path('/content/gso_yolo')
COPY_IMAGES = True  # True = faster training; False = symlink and save disk/time

VAL_STATIONS = {'02', '06', '07', '09', '15', '16', '18'}
TEST_STATIONS = {'35', '44', '48', '57', '62', '64'}
VALID_CLASSES = set(str(i) for i in range(15))

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

assert (DATA_ROOT / 'annotations').is_dir(), f'Missing dataset annotations at {DATA_ROOT}'
for split in ['train', 'val', 'test']:
    (PROCESSED_DIR / 'images' / split).mkdir(parents=True, exist_ok=True)
    (PROCESSED_DIR / 'labels' / split).mkdir(parents=True, exist_ok=True)

def robust_copy(src: Path, dst: Path, retries=5) -> bool:
    for attempt in range(retries):
        try:
            if dst.exists() and dst.stat().st_size > 0:
                return True
            shutil.copy2(src, dst)
            return True
        except Exception:
            if attempt == retries - 1:
                return False
            time.sleep(1.5 ** attempt)
    return False

def stage(lf: Path, image_split: str, target: str) -> None:
    try:
        if not lf.exists():
            return
        kept = []
        for line in lf.read_text(encoding='utf-8').splitlines():
            p = line.strip().split()
            if p and p[0] in VALID_CLASSES:
                kept.append(line.strip())
        (PROCESSED_DIR / 'labels' / target / lf.name).write_text('\\n'.join(kept), encoding='utf-8')

        img_dir = DATA_ROOT / 'images' / image_split
        img = img_dir / (lf.stem + '.jpg')
        if not img.exists():
            img = img_dir / (lf.stem + '.png')
        if not img.exists():
            return

        dst = PROCESSED_DIR / 'images' / target / img.name
        if dst.exists() and dst.stat().st_size > 0:
            return

        if COPY_IMAGES:
            robust_copy(img, dst)
        else:
            if not dst.exists():
                os.symlink(img, dst)
    except Exception:
        pass

print('Loading train split from instances_train2017.json...')
train_json = json.loads((DATA_ROOT / 'annotations' / 'instances_train2017.json').read_text(encoding='utf-8'))
train_labels = [DATA_ROOT / 'labels' / 'train' / f"{Path(img['file_name']).stem}.txt" for img in train_json['images']]
print(f'Staging {len(train_labels):,} train images with exponential backoff (copy={COPY_IMAGES})...')
for lf in tqdm(train_labels):
    stage(lf, 'train', 'train')

print('Loading val/test split from instances_val2017.json...')
val_json = json.loads((DATA_ROOT / 'annotations' / 'instances_val2017.json').read_text(encoding='utf-8'))
val_labels = [DATA_ROOT / 'labels' / 'val' / f"{Path(img['file_name']).stem}.txt" for img in val_json['images']]
print(f'Staging {len(val_labels):,} val/test images...')
for lf in tqdm(val_labels):
    st = lf.stem.split('_')[0]
    stage(lf, 'val', 'val' if st in VAL_STATIONS else 'test')

print('train:', len(list((PROCESSED_DIR / 'labels' / 'train').glob('*.txt'))))
print('val:  ', len(list((PROCESSED_DIR / 'labels' / 'val').glob('*.txt'))))
print('test: ', len(list((PROCESSED_DIR / 'labels' / 'test').glob('*.txt'))))
"""
    ),
    code(
        """
data_yaml = '''
path: /content/gso_yolo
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
'''
(PROCESSED_DIR / 'data.yaml').write_text(data_yaml.strip(), encoding='utf-8')
print(PROCESSED_DIR / 'data.yaml')
"""
    ),
    code(
        """
from ultralytics import YOLO

RUN_DIR = Path('/content/drive/MyDrive/gso_runs')
RUN_NAME = 'gso_yolo11s_colab'
last_ckpt = RUN_DIR / RUN_NAME / 'weights' / 'last.pt'

if last_ckpt.exists():
    print('Resuming from', last_ckpt)
    model = YOLO(str(last_ckpt))
    results = model.train(resume=True)
else:
    print('Starting fresh run')
    model = YOLO('yolo11s.pt')
    results = model.train(
        data=str(PROCESSED_DIR / 'data.yaml'),
        epochs=15,
        imgsz=960,
        batch=16,
        device=0,
        workers=2,
        amp=True,
        patience=5,
        save=True,
        save_period=1,
        project=str(RUN_DIR),
        name=RUN_NAME,
        exist_ok=True,
        plots=True,
        seed=42,
        mosaic=1.0,
        mixup=0.1,
        degrees=5.0,
        scale=0.5,
    )

print('run dir:', RUN_DIR / RUN_NAME)
"""
    ),
    code(
        """
from ultralytics import YOLO

best = RUN_DIR / RUN_NAME / 'weights' / 'best.pt'
model = YOLO(str(best))
metrics = model.val(
    data=str(PROCESSED_DIR / 'data.yaml'),
    split='test',
    imgsz=960,
    device=0,
)
print('=== Final test metrics (6 held-out stations) ===')
print('mAP50:   ', round(metrics.box.map50, 4))
print('mAP50-95:', round(metrics.box.map, 4))
"""
    ),
    code(
        """
import shutil
from pathlib import Path

best = RUN_DIR / RUN_NAME / 'weights' / 'best.pt'
last = RUN_DIR / RUN_NAME / 'weights' / 'last.pt'
onnx_path = Path(model.export(format='onnx', imgsz=960, dynamic=True))

pkg = RUN_DIR / 'go_petroleum_colab_package'
pkg.mkdir(parents=True, exist_ok=True)
for f in [best, last, onnx_path, RUN_DIR / RUN_NAME / 'results.csv']:
    if f.exists():
        shutil.copy2(f, pkg / f.name)

archive = shutil.make_archive(str(RUN_DIR / 'go_petroleum_colab_model'), 'zip', str(pkg))
print('packaged:', archive)
"""
    ),
    md(
        """
## Notes

- If Colab disconnects or encounters a FUSE hiccup, simply re-run this cell. It skips already copied files automatically.
- Keep `COPY_IMAGES=True` for faster training; set it to `False` if `/content` is short on space.
- The smoke run showed clamps and hoses are the weak classes. Do not claim clamp/hose compliance from this model without a VLM close-up check.
- Test stations `35,44,48,57,62,64` stay untouched until this final evaluation.
"""
    ),
]

nb = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 2,
}

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(nb, indent=2), encoding="utf-8")
print(f"wrote {OUT}")
