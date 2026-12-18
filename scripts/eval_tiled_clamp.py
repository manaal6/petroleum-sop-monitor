"""Compare full-frame and tiled inference on the locked clamp test stations.

This is an evaluation-only script. It never trains and never writes labels.
It measures AP50 for the three clamp classes on frames from stations that were
held out from training.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gopetrol.inference.detector import RawDetection, UltralyticsDetector  # noqa: E402

CLAMP_CLASSES = {8: "clamp_connected", 9: "clamp_disconnected", 10: "clamp_floating"}
CLAMP_LABELS = set(CLAMP_CLASSES.values())
TEST_STATIONS = {"35", "44", "48", "57", "62", "64"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default="models/sop_yolo_best.pt")
    parser.add_argument("--data-raw", default="data/raw/GSO-Net")
    parser.add_argument("--stations", default=",".join(sorted(TEST_STATIONS)))
    parser.add_argument("--limit", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--tile-size", type=int, default=960)
    parser.add_argument("--tile-overlap", type=float, default=0.20)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="runs/tiled_clamp_eval.json")
    return parser.parse_args()


def station_of(name: str) -> str:
    return Path(name).stem.split("_")[0]


def xywh_to_xyxy(box: Iterable[float]) -> tuple[float, float, float, float]:
    x, y, w, h = (float(v) for v in box)
    return x, y, x + w, y + h


def iou(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0.0, min(ay2, by2) - max(ay1, by1)
    )
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def average_precision(
    predictions: list[tuple[str, str, float, tuple[float, ...]]],
    ground_truth: dict[str, list[tuple[str, tuple[float, ...]]]],
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for class_name in sorted(CLAMP_LABELS):
        class_preds = sorted(
            (p for p in predictions if p[1] == class_name),
            key=lambda p: p[2],
            reverse=True,
        )
        n_gt = sum(
            1 for boxes in ground_truth.values() for name, _ in boxes if name == class_name
        )
        matched: dict[str, set[int]] = defaultdict(set)
        tp = 0
        fp = 0
        recalls: list[float] = []
        precisions: list[float] = []
        for image_name, _, _, box in class_preds:
            candidates = [
                (idx, iou(box, gt_box))
                for idx, (name, gt_box) in enumerate(ground_truth.get(image_name, []))
                if name == class_name and idx not in matched[image_name]
            ]
            best_idx, best_iou = (-1, 0.0)
            if candidates:
                best_idx, best_iou = max(candidates, key=lambda item: item[1])
            if best_iou >= iou_threshold:
                matched[image_name].add(best_idx)
                tp += 1
            else:
                fp += 1
            precisions.append(tp / max(tp + fp, 1))
            recalls.append(tp / max(n_gt, 1))
        ap = 0.0
        if n_gt:
            for threshold in np.linspace(0.0, 1.0, 101):
                candidates = [p for p, r in zip(precisions, recalls) if r >= threshold]
                ap += max(candidates, default=0.0) / 101.0
        results[class_name] = {
            "ap50": round(ap, 6),
            "gt": n_gt,
            "predictions": len(class_preds),
            "tp": tp,
            "fp": fp,
        }
    return results


def run_detector(
    detector: UltralyticsDetector,
    frames: list[tuple[str, np.ndarray]],
) -> list[tuple[str, str, float, tuple[float, ...]]]:
    out: list[tuple[str, str, float, tuple[float, ...]]] = []
    for image_name, frame in frames:
        for det in detector.predict(frame, 0):
            out.append((image_name, det.label, det.confidence, det.box))
    return out


def main() -> int:
    args = parse_args()
    raw = Path(args.data_raw)
    if not raw.is_absolute():
        raw = ROOT / raw
    stations = {s.strip() for s in args.stations.split(",") if s.strip()}

    annotations = json.loads(
        (raw / "annotations" / "instances_val2017.json").read_text(encoding="utf-8")
    )
    images = {int(image["id"]): image for image in annotations["images"]}
    per_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in annotations["annotations"]:
        per_image[int(ann["image_id"])].append(ann)

    candidates: list[tuple[str, int]] = []
    for image_id, image in images.items():
        name = str(image["file_name"])
        if station_of(name) not in stations:
            continue
        if not any(int(a["category_id"]) in CLAMP_CLASSES for a in per_image.get(image_id, [])):
            continue
        candidates.append((name, image_id))
    random.Random(args.seed).shuffle(candidates)
    selected = candidates[: max(1, args.limit)]

    frames: list[tuple[str, np.ndarray]] = []
    ground_truth: dict[str, list[tuple[str, tuple[float, ...]]]] = {}
    for name, image_id in selected:
        path = raw / "images" / "val" / name
        frame = cv2.imread(str(path))
        if frame is None:
            continue
        frames.append((name, frame))
        ground_truth[name] = [
            (CLAMP_CLASSES[int(a["category_id"])], xywh_to_xyxy(a["bbox"]))
            for a in per_image.get(image_id, [])
            if int(a["category_id"]) in CLAMP_CLASSES
        ]

    weights = Path(args.weights)
    if not weights.is_absolute():
        weights = ROOT / weights
    base = dict(
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        allowed_labels=CLAMP_LABELS,
    )
    full_detector = UltralyticsDetector(weights, **base)
    tiled_detector = UltralyticsDetector(
        weights,
        tile_size=args.tile_size,
        tile_overlap=args.tile_overlap,
        **base,
    )

    full_preds = run_detector(full_detector, frames)
    tiled_preds = run_detector(tiled_detector, frames)

    payload = {
        "weights": str(weights),
        "stations": sorted(stations),
        "images": len(frames),
        "imgsz": args.imgsz,
        "tile_size": args.tile_size,
        "tile_overlap": args.tile_overlap,
        "full": average_precision(full_preds, ground_truth),
        "tiled": average_precision(tiled_preds, ground_truth),
        "full_predictions": len(full_preds),
        "tiled_predictions": len(tiled_preds),
    }
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
