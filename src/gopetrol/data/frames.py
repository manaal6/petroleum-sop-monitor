"""Video probing and frame harvesting.

One frame every N seconds, deduplicated by perceptual hash. Cameras are often
low-bitrate and static, so the dedupe step matters more than the sampling step.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2

from gopetrol.logging_utils import get_logger

log = get_logger("data.frames")


@dataclass(frozen=True)
class VideoInfo:
    path: Path
    fps: float
    frame_count: int
    width: int
    height: int

    @property
    def duration_s(self) -> float:
        return self.frame_count / self.fps if self.fps else 0.0


def probe_video(path: str | Path) -> VideoInfo:
    path = Path(path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"cannot open video: {path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        cap.release()
    if fps <= 0:
        raise ValueError(f"video reports no fps: {path}")
    return VideoInfo(path, fps, frames, width, height)


def extract_frames(
    video_path: str | Path,
    out_dir: str | Path,
    interval_s: float = 1.5,
    max_width: int = 1920,
    prefix: str | None = None,
    jpeg_quality: int = 92,
) -> list[Path]:
    """Write JPEG frames every `interval_s` seconds. Returns the written paths."""
    if interval_s <= 0:
        raise ValueError("interval_s must be > 0")
    info = probe_video(video_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = prefix or Path(video_path).stem
    step = max(1, int(round(info.fps * interval_s)))
    written: list[Path] = []
    cap = cv2.VideoCapture(str(info.path))
    try:
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                if frame.shape[1] > max_width:
                    scale = max_width / frame.shape[1]
                    frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                ts = idx / info.fps
                path = out_dir / f"{stem}_t{ts:08.2f}.jpg"
                if cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]):
                    written.append(path)
            idx += 1
    finally:
        cap.release()
    log.info("extracted %d frames from %s (fps=%.1f, step=%d)", len(written), info.path.name, info.fps, step)
    return written
