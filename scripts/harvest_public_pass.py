"""Harvest deduplicated frames from rights-cleared public video sources.

Usage:
    python scripts/harvest_public_pass.py --out C:\\Users\\HP\\gopetrol_data\\external\\public_pass \
        --video-dir path1 --video-dir path2 --interval 1.0 --max-frames 180
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np

VIDEO_EXTS = {".mp4", ".webm", ".mkv", ".mov", ".avi", ".m4v"}


def dhash(gray: np.ndarray) -> np.ndarray:
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    return (small[:, 1:] > small[:, :-1]).reshape(-1)


def safe_stem(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")[:80] or "video"


def harvest_video(
    path: Path,
    out_root: Path,
    interval: float,
    max_frames: int,
    hash_distance: int,
) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {"source": str(path), "error": "could not open"}
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if not fps or fps != fps or fps <= 0:
        fps = 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total / fps if total > 0 else 0.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if duration > 0:
        effective_interval = max(interval, duration / max_frames)
    else:
        effective_interval = interval
    step = max(1, int(round(fps * effective_interval)))

    stem = safe_stem(path.stem)
    out_dir = out_root / "frames" / stem
    out_dir.mkdir(parents=True, exist_ok=True)
    kept: list[dict] = []
    last_hash: np.ndarray | None = None
    index = 0
    duplicate_skips = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if index % step == 0:
            ok, frame = cap.retrieve()
            if ok and frame is not None:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                current_hash = dhash(gray)
                if last_hash is not None and int(np.count_nonzero(current_hash != last_hash)) <= hash_distance:
                    duplicate_skips += 1
                else:
                    if frame.shape[1] > 960:
                        scale = 960.0 / frame.shape[1]
                        frame = cv2.resize(
                            frame,
                            (960, max(1, int(round(frame.shape[0] * scale)))),
                            interpolation=cv2.INTER_AREA,
                        )
                    time_s = round(index / fps, 2)
                    name = f"{stem}_{time_s:07.2f}.jpg"
                    target = out_dir / name
                    cv2.imwrite(str(target), frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
                    kept.append({"file": str(target), "time_s": time_s})
                    last_hash = current_hash
                    if len(kept) >= max_frames:
                        break
        index += 1
    cap.release()
    return {
        "source": str(path),
        "source_stem": stem,
        "fps": round(fps, 3),
        "duration_s": round(duration, 2),
        "width": width,
        "height": height,
        "frames_scanned": index,
        "frames_kept": len(kept),
        "duplicate_skips": duplicate_skips,
        "frames_dir": str(out_dir),
        "frames": kept,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--video-dir", action="append", required=True)
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--max-frames", type=int, default=180)
    parser.add_argument("--hash-distance", type=int, default=3)
    parser.add_argument("--manifest", default=None)
    args = parser.parse_args()

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    videos: list[Path] = []
    for raw in args.video_dir:
        root = Path(raw)
        if root.is_file():
            videos.append(root)
        elif root.is_dir():
            videos.extend(sorted(p for p in root.rglob("*") if p.suffix.lower() in VIDEO_EXTS))
    seen_sources: set[str] = set()
    unique_videos: list[Path] = []
    for video in videos:
        resolved = str(video.resolve()).lower()
        if resolved not in seen_sources and video.stat().st_size > 0:
            seen_sources.add(resolved)
            unique_videos.append(video)

    results = []
    for i, video in enumerate(unique_videos, 1):
        item = harvest_video(
            video,
            out_root,
            interval=args.interval,
            max_frames=args.max_frames,
            hash_distance=args.hash_distance,
        )
        results.append(item)
        print(
            f"[{i}/{len(unique_videos)}] {video.name}: kept {item.get('frames_kept', 0)} "
            f"from {item.get('frames_scanned', 0)} scanned ({item.get('error', 'ok')})"
        )

    summary = {
        "videos": len(results),
        "frames_kept": sum(int(r.get("frames_kept", 0)) for r in results),
        "videos_ok": sum(1 for r in results if "error" not in r),
        "results": results,
    }
    manifest_path = Path(args.manifest) if args.manifest else out_root / "manifest.json"
    manifest_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"TOTAL videos={summary['videos']} frames_kept={summary['frames_kept']} manifest={manifest_path}")


if __name__ == "__main__":
    main()
