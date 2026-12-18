"""Render a synthetic clip plus matching scripted detections.

This is a pipeline fixture, NOT a model result. It exists so the full product
path (detector interface -> tracker -> zones -> rules -> log -> annotated video)
can be exercised on a machine with no GPU and no weights.

    python scripts/make_demo_clip.py --out runs/demo/clip.mp4 --script runs/demo/detections.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]


def person_box(t: float) -> tuple[int, int, int, int]:
    x = 960 - max(0.0, t - 12.0) * 15.0
    x = max(650.0, x)
    y = 250.0
    return int(x), int(y), int(x + 60), int(y + 160)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/demo/clip.mp4")
    ap.add_argument("--script", default="runs/demo/detections.json")
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    args = ap.parse_args()

    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    script = Path(args.script)
    if not script.is_absolute():
        script = ROOT / script
    out.parent.mkdir(parents=True, exist_ok=True)
    script.parent.mkdir(parents=True, exist_ok=True)

    frames = int(args.seconds * args.fps)
    writer = cv2.VideoWriter(
        str(out), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (args.width, args.height)
    )
    if not writer.isOpened():
        print(f"cannot open writer: {out}", file=sys.stderr)
        return 1

    detections: dict[str, list[dict[str, object]]] = {}
    tanker = (120, 220, 560, 520)
    hose = (520, 380, 590, 420)
    extinguisher = (470, 520, 540, 610)

    for i in range(frames):
        t = i / args.fps
        frame = cv2.UMat(args.height, args.width, cv2.CV_8UC3).get()
        frame[:] = (48, 48, 52)
        cv2.rectangle(frame, (40, 40), (600, 700), (90, 90, 90), 2)
        cv2.rectangle(frame, (660, 40), (1240, 700), (90, 90, 90), 2)
        cv2.rectangle(frame, (300, 300), (900, 700), (0, 0, 160), 1)

        px1, py1, px2, py2 = person_box(t)
        cv2.rectangle(frame, tanker[:2], tanker[2:], (140, 90, 40), -1)
        cv2.putText(frame, "TANKER", (150, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (230, 230, 230), 2)
        cv2.line(frame, (560, 400), (620, 460), (0, 200, 255), 6)
        cv2.rectangle(frame, extinguisher[:2], extinguisher[2:], (0, 0, 200), -1)
        cv2.rectangle(frame, (px1, py1), (px2, py2), (0, 170, 0), -1)
        cv2.putText(frame, f"t={t:04.1f}s", (20, 700), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 2)
        writer.write(frame)

        detections[str(i)] = [
            {"label": "tanker", "confidence": 0.93, "box": list(tanker)},
            {"label": "person", "confidence": 0.88, "box": [px1, py1, px2, py2]},
            {"label": "discharge_hose", "confidence": 0.71, "box": list(hose)},
            {"label": "fire_extinguisher", "confidence": 0.79, "box": list(extinguisher)},
        ]

    writer.release()
    script.write_text(json.dumps({"frames": detections}), encoding="utf-8")
    print(f"wrote {out} ({frames} frames) and {script}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
