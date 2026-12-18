"""Run the detector on external (non-GSO) videos for a domain-shift check.

These clips were never in training, so this measures generalisation, not site
accuracy. It samples one frame every ``--interval`` seconds, runs detection,
and reports per-class frame coverage/confidence plus a few annotated frames.

Usage:
    python scripts/eval_external_videos.py --weights "runs/kaggle train best/last.pt" \
        --video path\\to\\a.mp4 --video path\\to\\b.mp4 --out runs/external_shift
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="runs/kaggle train best/last.pt")
    parser.add_argument("--video", action="append", default=None, help="video path; repeat")
    parser.add_argument("--out", default="runs/external_shift")
    parser.add_argument("--interval", type=float, default=3.0, help="seconds between sampled frames")
    parser.add_argument("--max-frames", type=int, default=25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--save-top", type=int, default=3, help="annotated frames saved per video")
    return parser.parse_args()


def sample_frames(path: Path, interval: float, max_frames: int):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, int(round(fps * interval)))
    index = 0
    taken = 0
    while taken < max_frames:
        if total and index >= total:
            break
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        if not ok:
            break
        yield index / fps, frame
        taken += 1
        index += step
    cap.release()


def main() -> int:
    args = parse_args()
    from ultralytics import YOLO

    weights = Path(args.weights)
    if not weights.exists():
        raise SystemExit(f"weights not found: {weights}")
    videos = [Path(v) for v in (args.video or [])]
    if not videos:
        raise SystemExit("pass at least one --video")

    out_dir = Path(args.out)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(weights))
    names = model.names

    rows: list[dict] = []
    summary: dict = {
        "weights": str(weights),
        "imgsz": args.imgsz,
        "conf": args.conf,
        "interval_s": args.interval,
        "videos": {},
    }

    for video in videos:
        if not video.exists() or video.stat().st_size == 0:
            print(f"[skip] missing/empty: {video}")
            continue
        class_frames: Counter[str] = Counter()
        class_dets: Counter[str] = Counter()
        conf_sum: defaultdict[str, float] = defaultdict(float)
        conf_max: defaultdict[str, float] = defaultdict(float)
        frame_hits: list[tuple[int, object]] = []
        processed = 0

        for timestamp, frame in sample_frames(video, args.interval, args.max_frames):
            result = model.predict(frame, imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False)[0]
            processed += 1
            boxes = result.boxes
            hit = 0
            if boxes is not None:
                for cls_id, conf in zip(boxes.cls.tolist(), boxes.conf.tolist()):
                    name = str(names[int(cls_id)])
                    class_frames[name] += 1
                    class_dets[name] += 1
                    conf_sum[name] += float(conf)
                    conf_max[name] = max(conf_max[name], float(conf))
                    hit += 1
            frame_hits.append((hit, result.plot()))

        if processed == 0:
            print(f"[skip] no frames read: {video}")
            continue

        for hit, image in sorted(frame_hits, key=lambda item: item[0], reverse=True)[: args.save_top]:
            if hit == 0:
                continue
            target = frames_dir / f"{video.stem}_dets{hit}.jpg"
            cv2.imwrite(str(target), image)

        per_class = {}
        for name in sorted(class_frames):
            per_class[name] = {
                "frames_detected": class_frames[name],
                "detections": class_dets[name],
                "frame_coverage": round(class_frames[name] / processed, 3),
                "mean_conf": round(conf_sum[name] / class_dets[name], 3),
                "max_conf": round(conf_max[name], 3),
            }
            rows.append(
                {
                    "video": video.name,
                    "class": name,
                    "frames_detected": class_frames[name],
                    "detections": class_dets[name],
                    "frame_coverage": round(class_frames[name] / processed, 3),
                    "mean_conf": round(conf_sum[name] / class_dets[name], 3),
                    "max_conf": round(conf_max[name], 3),
                }
            )
        summary["videos"][video.name] = {"frames_processed": processed, "classes": per_class}
        print(f"[done] {video.name}: {processed} frames, {dict(per_class)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["video", "class", "frames_detected", "detections", "frame_coverage", "mean_conf", "max_conf"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out_dir / 'summary.json'} and summary.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
