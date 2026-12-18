"""Run the full Tier-1 pipeline on a video.

    python scripts/run_video.py --video clip.mp4 --script detections.json --detector scripted
    python scripts/run_video.py --video clip.mp4 --weights models/sop_yolo_best.pt --detector yolo

Writes annotated.mp4, events.db, events.csv, screenshots/ and summary.json into
--out. The scripted detector is a fixture for offline verification, not a model.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gopetrol.config import load_classes, load_config, load_rules  # noqa: E402
from gopetrol.inference.detector import build_detector  # noqa: E402
from gopetrol.inference.pipeline import VideoPipeline  # noqa: E402
from gopetrol.inference.tracker import IoUTracker  # noqa: E402
from gopetrol.rules.engine import RulesEngine  # noqa: E402
from gopetrol.station import apply_station, load_station  # noqa: E402


def main() -> int:
    cfg = load_config()
    inf = cfg.get("inference", {})
    sahi = inf.get("sahi", {})
    trk = cfg.get("tracking", {})

    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="runs/demo")
    ap.add_argument("--station", default=cfg.get("station", {}).get("config", "configs/stations/example.yaml"))
    ap.add_argument("--detector", choices=["scripted", "yolo"], default="scripted")
    ap.add_argument("--script", default=None, help="detections JSON for --detector scripted")
    ap.add_argument("--weights", default=inf.get("weights"))
    ap.add_argument("--device", default=inf.get("device", "cpu"))
    ap.add_argument("--imgsz", type=int, default=int(inf.get("imgsz", 960)))
    ap.add_argument("--conf", type=float, default=float(inf.get("conf", 0.30)))
    ap.add_argument("--iou", type=float, default=float(inf.get("iou", 0.50)))
    ap.add_argument("--sample-interval", type=float, default=float(inf.get("sample_interval_s", 0.5)))
    ap.add_argument(
        "--tile-size",
        type=int,
        default=int(sahi.get("slice", 0)) if sahi.get("enabled") else 0,
        help="run tiled inference with this slice size; 0 disables",
    )
    ap.add_argument("--tile-overlap", type=float, default=float(sahi.get("overlap", 0.2)))
    ap.add_argument("--no-video", action="store_true", help="skip the annotated output")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--model-version", default="")
    args = ap.parse_args()

    classes = load_classes()
    allowed = set(classes.get("names", {}).values())
    station = load_station(args.station)
    rules_doc = apply_station(load_rules(), station)
    engine = RulesEngine(rules_doc, classes)

    kwargs = {}
    if args.detector == "yolo":
        kwargs = dict(
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            device=args.device,
            half=bool(inf.get("half", False)),
            tile_size=args.tile_size or None,
            tile_overlap=args.tile_overlap,
        )
    detector = build_detector(
        args.detector,
        weights=args.weights,
        script=args.script,
        allowed_labels=allowed,
        **kwargs,
    )
    tracker = IoUTracker(
        iou_threshold=float(trk.get("iou_threshold", 0.30)),
        max_age_frames=int(trk.get("max_age_frames", 30)),
        move_norm_threshold=float(trk.get("move_norm_threshold", 0.05)),
        move_window_frames=int(trk.get("move_window_frames", 30)),
    )
    pipeline = VideoPipeline(
        detector=detector,
        engine=engine,
        station=station,
        tracker=tracker,
        sample_interval_s=args.sample_interval,
        draw=not args.no_video,
        model_version=args.model_version,
        max_frames=args.max_frames,
    )
    summary = pipeline.run(args.video, args.out)
    print(json.dumps(summary.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
