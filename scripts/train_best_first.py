"""Build a hierarchical GSO dataset and train the best-first YOLO model.

The current 15-class model spends capacity on redundant states
(`tanker_moving_true` has 4 boxes, `staff_bending` has 427) while the rare
clamp states stay tiny. This script keeps the safety-critical states but
collapses object/posture classes:

    0 tanker
    1 person
    2 clamp_connected
    3 clamp_not_connected
    4 extinguisher_deployed
    5 extinguisher_carried
    6 discharge_connected
    7 discharge_disconnected

It writes a YOLO dataset with symlinked images (no 22 GB copy), optionally
oversamples rare clamp/hose/extinguisher images, trains YOLO11m at 1280, and
evaluates on the six locked test stations.

Run on Kaggle:
    python scripts/train_best_first.py \
        --raw /kaggle/input/gso-net-a --raw /kaggle/input/gso-net-b \
        --out /kaggle/working/gso_best --device 0,1

Smoke test:
    python scripts/train_best_first.py --smoke
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from collections import Counter
from pathlib import Path
from typing import Iterable

import yaml

SCRIPT_VERSION = "2026-12-12b-clamp"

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
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def station_of(stem: str) -> str:
    return stem.split("_")[0]


def find_images(directory: Path) -> dict[str, Path]:
    images: dict[str, Path] = {}
    if not directory.is_dir():
        return images
    for path in directory.iterdir():
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        try:
            if not path.is_file():
                continue
        except OSError:
            continue
        images[path.stem] = path
    return images


def decode_label_bytes(data: bytes) -> tuple[str, str]:
    """Decode a label file without assuming it is valid UTF-8.

    GSO-Net label files come from several export tools and a few are not
    UTF-8 (Windows-1252/latin-1, or UTF-16 with a BOM). One bad byte used to
    abort the whole dataset build, so fall back deterministically.
    """
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16"), "utf-16"
    try:
        return data.decode("utf-8-sig"), "utf-8"
    except UnicodeDecodeError:
        return data.decode("latin-1"), "latin-1"


def read_mapped_label(label_path: Path) -> tuple[list[str], Counter[int]]:
    lines: list[str] = []
    counts: Counter[int] = Counter()
    text, encoding = decode_label_bytes(label_path.read_bytes())
    if encoding != "utf-8":
        print(f"[labels] {label_path.name}: decoded as {encoding}")
    for raw in text.splitlines():
        parts = raw.strip().split()
        if len(parts) != 5:
            continue
        try:
            old = int(float(parts[0]))
        except ValueError:
            continue
        if old not in CLASS_MAP:
            continue
        new = CLASS_MAP[old]
        values = " ".join(parts[1:])
        lines.append(f"{new} {values}")
        counts[new] += 1
    return lines, counts


def read_direct_label(label_path: Path, num_classes: int) -> tuple[list[str], Counter[int]]:
    """Read an already 8-class YOLO label file (used for public add-on sets)."""
    lines: list[str] = []
    counts: Counter[int] = Counter()
    text, _ = decode_label_bytes(label_path.read_bytes())
    for raw in text.splitlines():
        parts = raw.strip().split()
        if len(parts) != 5:
            continue
        try:
            cid = int(float(parts[0]))
            values = [float(v) for v in parts[1:]]
        except ValueError:
            continue
        if not (0 <= cid < num_classes):
            continue
        if any(not (0.0 <= v <= 1.0) for v in values):
            continue
        lines.append(f"{cid} " + " ".join(parts[1:]))
        counts[cid] += 1
    return lines, counts


def load_extra_yolo(
    roots: list[str] | None,
    class_names: list[str],
) -> tuple[list[tuple[Path, list[str], str, str, Counter[int]]], list[dict]]:
    """Load optional 8-class YOLO datasets and return train records + stats."""
    records: list[tuple[Path, list[str], str, str, Counter[int]]] = []
    summaries: list[dict] = []
    for root_text in roots or []:
        root = Path(root_text)
        image_root = root / "images"
        if not image_root.is_dir():
            raise SystemExit(f"--extra-yolo root has no images/ directory: {root}")
        root_counts: Counter[int] = Counter()
        images_added = 0
        missing_labels = 0
        rel_prefix = "".join(ch if ch.isalnum() else "_" for ch in root.name)
        image_paths = sorted(
            p for p in image_root.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        )
        for index, image_path in enumerate(image_paths, 1):
            rel = image_path.relative_to(image_root)
            label_path = root / "labels" / rel.parent / f"{image_path.stem}.txt"
            if not label_path.is_file():
                missing_labels += 1
                continue
            lines, counts = read_direct_label(label_path, len(class_names))
            if not lines:
                continue
            stem = f"pub_{rel_prefix}_{index:04d}"
            records.append((image_path, lines, "train", stem, counts))
            root_counts.update(counts)
            images_added += 1
        summaries.append({
            "root": str(root),
            "images": images_added,
            "missing_labels": missing_labels,
            "boxes": {class_names[k]: v for k, v in sorted(root_counts.items())},
        })
        print(f"[extra] {root}: images={images_added} missing_labels={missing_labels} boxes={dict(root_counts)}")
    return records, summaries


def link_image(src: Path, dst: Path, mode: str) -> None:
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "symlink":
        os.symlink(src, dst)
    elif mode == "hardlink":
        os.link(src, dst)
    else:
        shutil.copy2(src, dst)


def write_record(
    image_src: Path,
    label_lines: Iterable[str],
    out_root: Path,
    split: str,
    stem: str,
    mode: str,
) -> None:
    image_dst = out_root / "images" / split / f"{stem}{image_src.suffix.lower()}"
    label_dst = out_root / "labels" / split / f"{stem}.txt"
    label_dst.parent.mkdir(parents=True, exist_ok=True)
    label_dst.write_text("\n".join(label_lines) + ("\n" if label_lines else ""), encoding="utf-8")
    link_image(image_src, image_dst, mode)


def parse_device(value: str) -> str | list[int]:
    if value == "cpu":
        return "cpu"
    parts = [p.strip() for p in value.split(",") if p.strip()]
    if len(parts) == 1:
        return int(parts[0])
    return [int(p) for p in parts]


def build_dataset(args: argparse.Namespace) -> Path:
    out_root = Path(args.out)
    for split in ("train", "val", "test"):
        (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    candidates: list[tuple[Path, Path, str, str]] = []
    seen: set[tuple[str, str]] = set()
    image_map: dict[str, Path] = {}
    print(f"[build] scanning raw parts: {args.raw}")
    for raw_text in args.raw:
        raw = Path(raw_text)
        if not raw.is_dir():
            continue
        for path in raw.rglob("*"):
            if path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            try:
                if not path.is_file():
                    continue
            except OSError:
                continue
            image_map.setdefault(path.stem, path)
    print(f"[build] indexed {len(image_map)} unique images")
    for raw_text in args.raw:
        raw = Path(raw_text)
        for source_split in ("train", "val"):
            label_dir = raw / "labels" / source_split
            if not label_dir.is_dir():
                continue
            for label_path in sorted(label_dir.glob("*.txt")):
                stem = label_path.stem
                if (source_split, stem) in seen:
                    continue
                image_path = image_map.get(stem)
                if image_path is None:
                    continue
                if source_split == "train":
                    target = "train"
                else:
                    station = station_of(stem)
                    target = "val" if station in VAL_STATIONS else "test"
                    if station not in VAL_STATIONS and station not in TEST_STATIONS:
                        continue
                candidates.append((image_path, label_path, target, stem))
                seen.add((source_split, stem))

    rng = random.Random(args.seed)
    train_candidates = [r for r in candidates if r[2] == "train"]
    if args.limit_train and len(train_candidates) > args.limit_train:
        train_candidates = rng.sample(train_candidates, args.limit_train)
    val_candidates = [r for r in candidates if r[2] == "val"]
    if args.limit_val and len(val_candidates) > args.limit_val:
        val_candidates = rng.sample(val_candidates, args.limit_val)
    test_candidates = [r for r in candidates if r[2] == "test"]
    if args.limit_test and len(test_candidates) > args.limit_test:
        test_candidates = rng.sample(test_candidates, args.limit_test)

    def materialize(items: list[tuple[Path, Path, str, str]]) -> list[tuple[Path, list[str], str, str, Counter[int]]]:
        output = []
        for index, (image_path, label_path, target, stem) in enumerate(items):
            try:
                lines, counts = read_mapped_label(label_path)
            except OSError as exc:
                print(f"[labels] skipping {label_path.name}: {exc}")
                continue
            output.append((image_path, lines, target, stem, counts))
            if (index + 1) % 5000 == 0:
                print(f"[labels] read {index + 1}/{len(items)} {target} labels")
        return output

    base_train_records = materialize(train_candidates)
    clamp_train_limit = int(getattr(args, "clamp_train_limit", 0) or 0)
    clamp_train_negatives = max(0, int(getattr(args, "clamp_train_negatives", 0) or 0))
    if clamp_train_limit > 0:
        rng_subset = random.Random(args.seed + 17)
        clamp_records = [
            r for r in base_train_records
            if r[4].get(2, 0) or r[4].get(3, 0)
        ]
        other_records = [
            r for r in base_train_records
            if not (r[4].get(2, 0) or r[4].get(3, 0))
        ]
        rng_subset.shuffle(clamp_records)
        rng_subset.shuffle(other_records)
        base_train_records = (
            clamp_records[:clamp_train_limit]
            + other_records[:clamp_train_negatives]
        )
        print(
            f"[subset] clamp-train={min(len(clamp_records), clamp_train_limit)} "
            f"negatives={min(len(other_records), clamp_train_negatives)} "
            f"from clamp_pool={len(clamp_records)} other_pool={len(other_records)}"
        )
    val_records = materialize(val_candidates)
    test_records = materialize(test_candidates)
    extra_records, extra_summaries = load_extra_yolo(
        getattr(args, "extra_yolo", None), CLASS_NAMES
    )
    train_records = base_train_records + extra_records

    base_counts: Counter[int] = Counter()
    for _, _, _, _, counts in train_records:
        base_counts.update(counts)

    train_output: list[tuple[Path, list[str], str, Counter[int]]] = []
    for image_path, lines, _, stem, counts in train_records:
        repeat = 1
        if counts.get(2, 0):
            repeat = max(repeat, args.oversample_connected)
        if counts.get(3, 0):
            repeat = max(repeat, args.oversample_clamp)
        if counts.get(5, 0):
            repeat = max(repeat, args.oversample_carried)
        if counts.get(7, 0):
            repeat = max(repeat, args.oversample_hose_disconnected)
        for copy in range(repeat):
            copy_stem = stem if copy == 0 else f"{stem}_os{copy}"
            train_output.append((image_path, lines, copy_stem, counts))

    written_counts: Counter[int] = Counter()
    for image_path, lines, stem, counts in train_output:
        write_record(image_path, lines, out_root, "train", stem, args.link_mode)
        written_counts.update(counts)
    for image_path, lines, _, stem, counts in val_records:
        write_record(image_path, lines, out_root, "val", stem, args.link_mode)
    for image_path, lines, _, stem, counts in test_records:
        write_record(image_path, lines, out_root, "test", stem, args.link_mode)

    data_yaml = out_root / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(out_root.resolve()),
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "names": {i: name for i, name in enumerate(CLASS_NAMES)},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    summary = {
        "out": str(out_root),
        "train_images_base": len(train_records) - len(extra_records),
        "train_images_written": len(train_output),
        "extra_train_images": len(extra_records),
        "extra_train_datasets": extra_summaries,
        "val_images": len(val_records),
        "test_images": len(test_records),
        "class_names": CLASS_NAMES,
        "base_train_boxes": {CLASS_NAMES[k]: v for k, v in sorted(base_counts.items())},
        "written_train_boxes": {CLASS_NAMES[k]: v for k, v in sorted(written_counts.items())},
    }
    (out_root / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return data_yaml


def training_kwargs(
    args: argparse.Namespace,
    data_yaml: Path,
    device: str | list[int],
    batch: int | None = None,
) -> dict:
    kwargs: dict = {
        "data": str(data_yaml),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch if batch is None else batch,
        "device": device,
        "workers": args.workers,
        "project": args.project,
        "name": args.name,
        "exist_ok": True,
        "resume": bool(args.resume),
        "pretrained": True,
        "optimizer": "auto",
        "patience": args.patience,
        "save_period": 1,
        "plots": True,
        "seed": args.seed,
        "cos_lr": True,
        "close_mosaic": args.close_mosaic,
        "mosaic": 1.0,
        "mixup": 0.1,
        "degrees": 5.0,
        "scale": 0.5,
        "hsv_h": 0.015,
        "hsv_s": 0.7,
        "hsv_v": 0.4,
        "fliplr": 0.5,
        "verbose": True,
    }
    if args.lr0 is not None:
        kwargs["lr0"] = args.lr0
    if args.freeze is not None:
        kwargs["freeze"] = args.freeze
    if args.multi_scale:
        kwargs["multi_scale"] = args.multi_scale
    if args.copy_paste:
        kwargs["copy_paste"] = args.copy_paste
    return kwargs


def fallback_plan(device: str | list[int], batch: int) -> list[tuple[str | list[int], int]]:
    """Ordered (device, batch) attempts: halve batch, then drop to one GPU."""
    plan: list[tuple[str | list[int], int]] = []
    seen: set[tuple[str, int]] = set()

    def add(dev: str | list[int], size: int) -> None:
        size = max(2, int(size))
        key = (str(dev), size)
        if key in seen:
            return
        seen.add(key)
        plan.append((dev, size))

    for size in (batch, batch // 2, batch // 4, 2):
        add(device, size)
    if isinstance(device, list) and len(device) > 1:
        for size in (batch, max(2, batch // 2), 2):
            add(device[0], size)
    return plan


def _train_once(args: argparse.Namespace, data_yaml: Path, device: str | list[int], batch: int):
    from ultralytics import YOLO

    model = YOLO(args.resume) if args.resume else YOLO(args.model)
    if args.backup_dir:
        backup_dir = Path(args.backup_dir)
        backup_dir.mkdir(parents=True, exist_ok=True)

        def _backup(trainer) -> None:
            weights = Path(trainer.save_dir) / "weights"
            for name in ("last.pt", "best.pt"):
                src = weights / name
                if src.exists():
                    shutil.copy2(src, backup_dir / name)

        model.add_callback("on_train_epoch_end", _backup)
    print(f"[train] batch={batch} device={device} imgsz={args.imgsz}")
    model.train(**training_kwargs(args, data_yaml, device, batch=batch))
    return model


def train_and_eval(args: argparse.Namespace, data_yaml: Path) -> None:
    from ultralytics import YOLO

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    device = parse_device(args.device)

    model = None
    used_device: str | list[int] = device
    used_batch = args.batch
    attempts = fallback_plan(device, args.batch)
    for index, (try_device, try_batch) in enumerate(attempts):
        try:
            model = _train_once(args, data_yaml, try_device, try_batch)
            used_device, used_batch = try_device, try_batch
            break
        except Exception as exc:  # OOM / DDP child failure / transient
            print(f"[train] attempt {index + 1}/{len(attempts)} failed: {exc}")
            if index + 1 == len(attempts):
                raise
            print("[train] retrying with smaller batch / fewer GPUs...")
    if model is None:
        raise SystemExit("training failed on every fallback attempt")

    best_path = Path(model.trainer.save_dir) / "weights" / "best.pt"
    best = YOLO(str(best_path))
    metrics = best.val(
        data=str(data_yaml),
        split="test",
        imgsz=args.imgsz,
        batch=used_batch,
        device=used_device,
        workers=args.workers,
        plots=True,
        project=args.project,
        name=f"{args.name}_test",
        exist_ok=True,
    )
    per_class: dict[str, dict[str, float]] = {}
    names = best.names
    for index, name in names.items():
        try:
            per_class[str(name)] = {
                "ap50": float(metrics.box.ap50[index]),
                "ap50_95": float(metrics.box.ap[index]),
            }
        except Exception:
            continue
    result = {
        "best": str(best_path),
        "results_dict": {k: float(v) for k, v in metrics.results_dict.items()},
        "per_class": per_class,
    }
    result_path = Path(args.project) / args.name / "best_first_metrics.json"
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if args.export:
        best.export(format="onnx", imgsz=args.imgsz, dynamic=True)


def apply_clamp_focus(args: argparse.Namespace) -> None:
    """Stage-2 fine-tune preset: push resolution/recall onto the tiny clamp.

    Start from the 8-class base weights (`--model runs/.../best.pt`), raise
    `imgsz`, lower the LR, freeze the backbone briefly, oversample connected
    clamps, and add copy-paste so clamp instances are seen more often and
    larger. Everything is overridable on the command line.
    """
    if args.imgsz == 1280:
        args.imgsz = 1536
    if args.lr0 is None:
        args.lr0 = 0.002
    if args.freeze is None:
        args.freeze = 10
    if args.multi_scale == 0.0:
        args.multi_scale = 0.30
    if args.copy_paste == 0.0:
        args.copy_paste = 0.30
    if args.close_mosaic == 10:
        args.close_mosaic = 15
    if args.oversample_connected == 1:
        args.oversample_connected = 3
    if args.oversample_clamp == 4:
        args.oversample_clamp = 6
    if args.name == "yolo11m_gso_v4":
        args.name = f"{args.name}_clamp"


def main() -> int:
    print(f"train_best_first.py version {SCRIPT_VERSION}")
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", action="append", default=None, help="GSO-Net root; repeat for multiple parts")
    parser.add_argument("--out", default="runs/gso_best")
    parser.add_argument("--model", default="yolo11m.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0,1")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--limit-val", type=int, default=None)
    parser.add_argument("--limit-test", type=int, default=None)
    parser.add_argument("--oversample-clamp", type=int, default=4)
    parser.add_argument("--oversample-connected", type=int, default=1)
    parser.add_argument("--oversample-carried", type=int, default=2)
    parser.add_argument("--oversample-hose-disconnected", type=int, default=2)
    parser.add_argument("--lr0", type=float, default=None, help="initial LR (default: ultralytics auto)")
    parser.add_argument("--freeze", type=int, default=None, help="freeze first N backbone layers")
    parser.add_argument("--multi-scale", type=float, default=0.0, help="multi-scale training jitter, e.g. 0.3")
    parser.add_argument("--copy-paste", type=float, default=0.0, help="copy-paste augmentation probability")
    parser.add_argument("--close-mosaic", type=int, default=10, help="disable mosaic for last N epochs")
    parser.add_argument("--clamp-focus", action="store_true", help="stage-2 high-res clamp fine-tune preset")
    parser.add_argument("--link-mode", choices=["symlink", "hardlink", "copy"], default="symlink")
    parser.add_argument(
        "--extra-yolo",
        action="append",
        default=None,
        help="extra 8-class YOLO dataset root (images/ + labels/); repeatable; merged into train only",
    )
    parser.add_argument(
        "--clamp-train-limit",
        type=int,
        default=0,
        help="if >0, keep only this many randomly sampled clamp-containing train images (plus add-on data)",
    )
    parser.add_argument(
        "--clamp-train-negatives",
        type=int,
        default=0,
        help="with --clamp-train-limit, keep this many non-clamp train images as negatives",
    )
    parser.add_argument("--project", default="runs/best_first")
    parser.add_argument("--name", default="yolo11m_gso_v4")
    parser.add_argument("--resume", default=None, help="checkpoint to resume from")
    parser.add_argument("--backup-dir", default="runs/checkpoints")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--no-train", action="store_true")
    parser.add_argument("--reuse-data", action="store_true", help="skip rebuild if data.yaml + summary exist")
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()

    if args.raw is None:
        args.raw = ["data/raw/GSO-Net"]
    if args.clamp_focus:
        apply_clamp_focus(args)
    if args.smoke:
        args.limit_train = args.limit_train or 2000
        args.limit_val = args.limit_val or 200
        args.limit_test = args.limit_test or 200
        args.epochs = min(args.epochs, 2)
        args.imgsz = 640
        args.batch = min(args.batch, 8)
        args.name = f"{args.name}_smoke"

    out_root = Path(args.out)
    data_yaml = out_root / "data.yaml"
    summary = out_root / "dataset_summary.json"
    if args.reuse_data and data_yaml.exists() and summary.exists():
        print(f"Reusing existing dataset: {data_yaml}")
    else:
        data_yaml = build_dataset(args)
    if not args.no_train:
        train_and_eval(args, data_yaml)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
