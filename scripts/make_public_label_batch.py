"""Build a pre-labelled review batch from the public-data harvest.

Runs the current detector at low confidence on a stratified frame sample,
copies frames, writes Label Studio tasks with YOLO pre-annotations, and saves
clamp/hose crops for VLM or manual review.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import cv2

from gopetrol.config import load_classes, load_config, resolve_path
from gopetrol.inference.detector import build_detector
from gopetrol.inference.tracker import IoUTracker

FOCUS = [
    "8A3CQu0k6zw", "BZ1JP2c6O70", "H-k_c2lwqow", "pYKMgdrZcpQ",
    "oKvK8p9ZHRc", "Bd5NHHfoxpk", "fL1Daxxlfp8", "KBx4Hjji3LE", "c0taO3BqtEs",
    "TgOceVirw0Q.f605", "uVJsFmy-lkE_720", "ijlsU6PrGHE_720", "Suko8TCkZUQ_720",
    "ZKsiFaQfPmU", "db-aGM-95xM", "CG55RTvcjXs", "bGkSIlhST14", "Me3zziX6lx0",
    "6GPixDDL2VE.f605", "L5TqbwKknqM", "fv4iggy2_WE", "-1XcvJ1Meus",
    "G3AlK6cPVdM_Go_Petroleum_Decantation_Process_Guideline_Videos_for_Drivers_Anayat",
]
FOCUS_CLASSES = {
    "clamp_connected", "clamp_not_connected",
    "discharge_connected", "discharge_disconnected",
}


def spaced(items: list[dict], count: int) -> list[dict]:
    if len(items) <= count:
        return list(items)
    step = (len(items) - 1) / max(1, count - 1)
    return [items[round(i * step)] for i in range(count)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", action="append", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--per-video", type=int, default=12)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.05)
    parser.add_argument("--summary", default=None)
    args = parser.parse_args()

    out = Path(args.out)
    images_dir = out / "images"
    pred_dir = out / "yolo_prelabels"
    crop_dir = out / "crops"
    for folder in (images_dir, pred_dir, crop_dir):
        folder.mkdir(parents=True, exist_ok=True)

    selected: list[tuple[str, dict]] = []
    for manifest in args.manifest:
        data = json.loads(Path(manifest).read_text(encoding="utf-8"))
        for res in data.get("results", []):
            stem = res.get("source_stem")
            if stem in FOCUS and res.get("frames"):
                for frame in spaced(res["frames"], args.per_video):
                    selected.append((stem, frame))

    cfg = load_config()
    inf = cfg.get("inference", {})
    classes = load_classes()
    names = {int(k): str(v) for k, v in classes.get("names", {}).items()}
    weights = resolve_path(inf.get("weights", "models/sop_yolo_best_v4.pt"))
    detector = build_detector(
        "yolo",
        weights=weights,
        allowed_labels=set(names.values()),
        imgsz=args.imgsz,
        conf=args.conf,
        iou=float(inf.get("iou", 0.50)),
        device="cpu",
        half=False,
    )
    tracker = IoUTracker(
        iou_threshold=0.30,
        max_age_frames=30,
        move_norm_threshold=0.05,
        move_window_frames=30,
    )

    tasks = []
    counts: Counter[str] = Counter()
    frame_rows = []
    crop_rows = []
    for index, (stem, frame_info) in enumerate(selected, 1):
        source = Path(frame_info["file"])
        image = cv2.imread(str(source))
        if image is None:
            continue
        height, width = image.shape[:2]
        raw = detector.predict(image, index)
        dets, _ = tracker.update(raw, index)
        safe = f"{index:04d}_{stem}_{frame_info['time_s']:.2f}".replace(".", "p")
        target = images_dir / f"{safe}.jpg"
        shutil.copy2(source, target)
        yolo_lines = []
        result = []
        for det in dets:
            label = det.label
            if label not in names.values():
                continue
            counts[label] += 1
            x1, y1, x2, y2 = det.box
            x1, x2 = max(0.0, min(width, x1)), max(0.0, min(width, x2))
            y1, y2 = max(0.0, min(height, y1)), max(0.0, min(height, y2))
            bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
            if bw <= 1 or bh <= 1:
                continue
            class_id = next(i for i, name in names.items() if name == label)
            yolo_lines.append(
                f"{class_id} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
                f"{bw / width:.6f} {bh / height:.6f} {det.confidence:.4f}"
            )
            result.append({
                "type": "rectanglelabels",
                "from_name": "label",
                "to_name": "image",
                "original_width": width,
                "original_height": height,
                "value": {
                    "x": x1 / width * 100.0,
                    "y": y1 / height * 100.0,
                    "width": bw / width * 100.0,
                    "height": bh / height * 100.0,
                    "rotation": 0,
                    "rectanglelabels": [label],
                },
                "score": det.confidence,
            })
            if label in FOCUS_CLASSES:
                pad_x, pad_y = bw * 0.25, bh * 0.25
                cx1, cy1 = max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y))
                cx2, cy2 = min(width, int(x2 + pad_x)), min(height, int(y2 + pad_y))
                if cx2 - cx1 >= 16 and cy2 - cy1 >= 16:
                    crop_name = f"{safe}_{label}_{len(crop_rows):04d}.jpg"
                    crop_path = crop_dir / crop_name
                    cv2.imwrite(str(crop_path), image[cy1:cy2, cx1:cx2], [cv2.IMWRITE_JPEG_QUALITY, 92])
                    crop_rows.append({
                        "file": str(crop_path),
                        "source_frame": str(target),
                        "video": stem,
                        "time_s": frame_info["time_s"],
                        "label": label,
                        "confidence": round(det.confidence, 4),
                        "box": [round(v, 1) for v in (x1, y1, x2, y2)],
                    })
        (pred_dir / f"{safe}.txt").write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")
        tasks.append({
            "data": {"image": str(target), "video": stem, "time_s": frame_info["time_s"]},
            "predictions": [{
                "model_version": "yolo11m-v4-prelabel-lowconf",
                "score": max((d.confidence for d in dets), default=0.0),
                "result": result,
            }],
        })
        frame_rows.append({
            "video": stem, "time_s": frame_info["time_s"], "file": str(target),
            "detections": len(dets), "focus_detections": sum(1 for d in dets if d.label in FOCUS_CLASSES),
        })
        if index % 20 == 0:
            print(f"[{index}/{len(selected)}] tasks={len(tasks)} focus_crops={len(crop_rows)}", flush=True)

    (out / "label_studio_tasks.json").write_text(json.dumps(tasks, indent=2), encoding="utf-8")
    summary = {
        "selected_frames": len(selected),
        "label_studio_tasks": len(tasks),
        "detections_by_class": dict(sorted(counts.items())),
        "focus_crops": len(crop_rows),
        "focus_crop_counts": dict(sorted(Counter(r["label"] for r in crop_rows).items())),
        "frames": len(frame_rows),
        "out": str(out),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "crops.json").write_text(json.dumps(crop_rows, indent=2), encoding="utf-8")
    if args.summary:
        Path(args.summary).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
