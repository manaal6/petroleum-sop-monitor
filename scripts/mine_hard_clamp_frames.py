"""List frames where ground truth has a clamp but the model predicts none.

Input is GSO-Net YOLO labels plus the saved predictions from a val/test run.
The output is a review list for clamp-focused labeling and hard-negative mining.
"""

from __future__ import annotations

import argparse
import csv
import zipfile
from collections import Counter
from pathlib import Path
from typing import Iterable

CLAMP_CLASS_ID = 8
FIELDS = [
    "station",
    "frame_id",
    "image",
    "gt_clamp_count",
    "gt_clamp_boxes",
    "pred_clamp_count",
    "max_pred_clamp_conf",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels-root", default="data/raw/GSO-Net/labels/val")
    parser.add_argument("--images-root", default="data/raw/GSO-Net/images/val")
    parser.add_argument(
        "--predictions",
        default="runs/go_petroleum_phase6_eval.zip",
        help="zip with saved val/test labels, or a directory of .txt predictions",
    )
    parser.add_argument("--pred-prefix", default="val/test/labels")
    parser.add_argument(
        "--stations",
        default="35,44,62,64",
        help="comma-separated station prefixes, or 'all'",
    )
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--out", default="runs/hard_clamp_frames.csv")
    parser.add_argument(
        "--keyframe-stride",
        type=int,
        default=10,
        help="also write every Nth hard frame per station; 0 disables",
    )
    return parser.parse_args()


def label_rows(text: str) -> Iterable[tuple[int, float, list[str]]]:
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            class_id = int(float(parts[0]))
            confidence = float(parts[5]) if len(parts) > 5 else 1.0
        except ValueError:
            continue
        yield class_id, confidence, parts[1:5]


def station_of(frame_id: str) -> str:
    return frame_id.split("_", 1)[0]


def find_image(images_root: Path, frame_id: str) -> Path:
    for suffix in (".jpg", ".jpeg", ".png", ".bmp"):
        path = images_root / f"{frame_id}{suffix}"
        if path.is_file():
            return path
    return images_root / f"{frame_id}.jpg"


def write_rows(out: Path, rows: list[dict[str, object]]) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    out.with_suffix(".txt").write_text(
        "\n".join(str(row["image"]) for row in rows) + "\n", encoding="utf-8"
    )


class Predictions:
    def __init__(self, path: Path, prefix: str) -> None:
        self.path = path
        self.prefix = prefix.strip("/")
        self._zip = zipfile.ZipFile(path) if path.suffix.lower() == ".zip" else None

    def read(self, frame_id: str) -> str | None:
        if self._zip is not None:
            name = f"{self.prefix}/{frame_id}.txt" if self.prefix else f"{frame_id}.txt"
            try:
                return self._zip.read(name).decode("utf-8")
            except KeyError:
                return None
        path = self.path / f"{frame_id}.txt"
        return path.read_text(encoding="utf-8") if path.is_file() else None

    def close(self) -> None:
        if self._zip is not None:
            self._zip.close()


def main() -> int:
    args = parse_args()
    labels_root = Path(args.labels_root)
    images_root = Path(args.images_root)
    predictions = Predictions(Path(args.predictions), args.pred_prefix)
    stations = None if args.stations.lower() == "all" else {
        s.strip() for s in args.stations.split(",") if s.strip()
    }

    rows: list[dict[str, object]] = []
    scanned = Counter()
    with_clamp = Counter()
    hard = Counter()

    try:
        for label_path in sorted(labels_root.glob("*.txt")):
            frame_id = label_path.stem
            station = station_of(frame_id)
            if stations is not None and station not in stations:
                continue
            scanned[station] += 1

            gt = list(label_rows(label_path.read_text(encoding="utf-8")))
            gt_clamps = [box for class_id, _, box in gt if class_id == CLAMP_CLASS_ID]
            if not gt_clamps:
                continue
            with_clamp[station] += 1

            pred_text = predictions.read(frame_id) or ""
            pred = list(label_rows(pred_text))
            pred_clamps = [
                (box, confidence)
                for class_id, confidence, box in pred
                if class_id == CLAMP_CLASS_ID and confidence >= args.conf
            ]
            if pred_clamps:
                continue

            hard[station] += 1
            max_conf = max(
                (confidence for class_id, confidence, _ in pred if class_id == CLAMP_CLASS_ID),
                default=0.0,
            )
            rows.append(
                {
                    "station": station,
                    "frame_id": frame_id,
                    "image": str(find_image(images_root, frame_id)),
                    "gt_clamp_count": len(gt_clamps),
                    "gt_clamp_boxes": "|".join(",".join(box) for box in gt_clamps),
                    "pred_clamp_count": len(pred_clamps),
                    "max_pred_clamp_conf": f"{max_conf:.4f}",
                }
            )
    finally:
        predictions.close()

    out = Path(args.out)
    write_rows(out, rows)
    print(f"hard clamp frames: {len(rows)} -> {out}")
    print(f"image path list: {out.with_suffix('.txt')}")

    if args.keyframe_stride > 0 and rows:
        by_station: dict[str, list[dict[str, object]]] = {}
        for row in rows:
            by_station.setdefault(str(row["station"]), []).append(row)
        keyframes: list[dict[str, object]] = []
        for station in sorted(by_station):
            station_rows = by_station[station]
            for index, row in enumerate(station_rows):
                if index % args.keyframe_stride == 0 or index == len(station_rows) - 1:
                    keyframes.append(row)
        key_out = out.with_name(f"{out.stem}_keyframes.csv")
        write_rows(key_out, keyframes)
        print(f"keyframe review set: {len(keyframes)} -> {key_out}")

    for station in sorted(scanned):
        print(
            f"  station {station}: scanned={scanned[station]} "
            f"gt_clamp={with_clamp[station]} hard={hard[station]}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
