"""Video pipeline: frames -> detector -> tracker -> zones -> rules -> outputs.

Every frame is written to the annotated video; the detector/rules run every
`sample_interval_s` seconds so a CPU-only box can keep up. Timestamps are video
time, not wall time, so alerts line up with playback.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit, urlunsplit

import cv2

from gopetrol.config import resolve_path
from gopetrol.inference.annotate import annotate
from gopetrol.inference.detector import Detector
from gopetrol.inference.tracker import IoUTracker
from gopetrol.rules.engine import RulesEngine
from gopetrol.rules.types import Alert, Observation
from gopetrol.station import StationConfig
from gopetrol.storage.events import EventStore
from gopetrol.zones import zone_flags


def ensure_browser_playable(path: Path, timeout_s: int = 600) -> bool:
    """Re-encode an OpenCV mp4v file to H.264 so browsers can play it."""
    if not path.is_file():
        return False
    ffmpeg = None
    try:
        import imageio_ffmpeg

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001 - ffmpeg is an optional encoder
        ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    tmp = path.with_name(f"{path.stem}.web{path.suffix}")
    cmd = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(path),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-threads",
        "1",
        "-filter_threads",
        "1",
        "-x264-params",
        "threads=1:lookahead_threads=1:sliced_threads=1",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        str(tmp),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=timeout_s)
    except Exception:  # noqa: BLE001 - keep the OpenCV output as fallback
        tmp.unlink(missing_ok=True)
        return False
    if tmp.is_file() and tmp.stat().st_size > 0:
        tmp.replace(path)
        return True
    tmp.unlink(missing_ok=True)
    return False


@dataclass
class RunSummary:
    video: str
    site_id: str
    detector: str
    model_version: str
    frames_total: int
    frames_processed: int
    duration_s: float
    processing_s: float
    processed_fps: float
    alerts: int
    alerts_by_rule: dict[str, int] = field(default_factory=dict)
    output_video: str | None = None
    events_db: str = ""
    events_csv: str = ""
    screenshots: str = ""
    crops: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_remote_source(value: str | Path) -> bool:
    text = str(value)
    return text.lower().startswith(("rtsp://", "rtsps://", "http://", "https://"))


def redact_source(value: str | Path) -> str:
    """Hide credentials embedded in a stream URL before saving or showing it."""
    text = str(value)
    if not is_remote_source(text):
        return text
    parts = urlsplit(text)
    host = parts.hostname or ""
    if parts.port:
        host = f"{host}:{parts.port}"
    if parts.username or parts.password:
        return urlunsplit((parts.scheme, f"***@{host}", parts.path, parts.query, parts.fragment))
    return text


def open_capture(source: str, remote: bool) -> cv2.VideoCapture:
    if remote:
        params: list[int] = []
        open_timeout = getattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC", None)
        read_timeout = getattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC", None)
        if open_timeout is not None and read_timeout is not None:
            params = [open_timeout, 10000, read_timeout, 10000]
        if params:
            try:
                return cv2.VideoCapture(source, cv2.CAP_FFMPEG, params)
            except Exception:  # noqa: BLE001 - backend may not support timeout params
                pass
    return cv2.VideoCapture(source)


def fit_size(width: int, height: int, max_side: int | None) -> tuple[int, int]:
    """Scale a frame down to fit max_side, preserving aspect ratio."""
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    if not max_side or max_side <= 0 or max(width, height) <= max_side:
        return int(width), int(height)
    scale = float(max_side) / float(max(width, height))
    return max(1, int(round(width * scale))), max(1, int(round(height * scale)))


class VideoPipeline:
    def __init__(
        self,
        detector: Detector,
        engine: RulesEngine,
        station: StationConfig,
        tracker: IoUTracker | None = None,
        sample_interval_s: float = 0.5,
        draw: bool = True,
        model_version: str = "",
        max_frames: int | None = None,
        max_side: int | None = None,
        on_alert: Callable[[Alert, dict[str, Any]], None] | None = None,
    ) -> None:
        self.detector = detector
        self.engine = engine
        self.station = station
        self.tracker = tracker or IoUTracker()
        self.sample_interval_s = max(0.0, float(sample_interval_s))
        self.draw = draw
        self.model_version = model_version
        self.max_frames = max_frames
        self.max_side = int(max_side) if max_side and int(max_side) > 0 else None
        self.on_alert = on_alert

    def run(
        self,
        video_path: str | Path,
        out_dir: str | Path,
        *,
        encode_browser: bool = True,
    ) -> RunSummary:
        remote = is_remote_source(video_path)
        video: str | Path = str(video_path) if remote else resolve_path(video_path)
        if not remote and not Path(video).is_file():
            raise FileNotFoundError(f"video not found: {video}")
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        cap = open_capture(str(video), remote)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open video: {redact_source(video)}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not fps or fps != fps or fps <= 0:
            fps = 10.0
        step = max(1, int(round(fps * self.sample_interval_s)))
        total_hint = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        detector_name = type(self.detector).__name__
        store = EventStore(out, self.station.site_id, self.model_version, detector_name)
        writer: cv2.VideoWriter | None = None
        out_video = out / "annotated.mp4"

        last_dets = []
        last_states: dict[str, bool] = {}
        last_step: str | None = None
        last_alerts: list[Alert] = []
        rows: list[dict[str, str]] = []
        by_rule: Counter[str] = Counter()

        index = 0
        processed = 0
        processing_s = 0.0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if self.max_side:
                    height, width = frame.shape[:2]
                    target_w, target_h = fit_size(width, height, self.max_side)
                    if (width, height) != (target_w, target_h):
                        frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
                if index % step == 0:
                    t0 = time.perf_counter()
                    raw = self.detector.predict(frame, index)
                    dets, moving = self.tracker.update(raw, index)
                    flags = zone_flags(dets, self.station.zones)
                    obs = Observation(
                        timestamp=index / fps,
                        site_id=self.station.site_id,
                        detections=tuple(dets),
                        step=None,
                        tanker_moving=moving,
                        frame_id=str(index),
                        flags=flags,
                    )
                    alerts = self.engine.update(obs)
                    for alert in alerts:
                        row = store.add(alert, frame, dets)
                        rows.append(row)
                        by_rule[alert.rule_id] += 1
                        if self.on_alert is not None:
                            self.on_alert(alert, row)
                    last_dets = dets
                    last_alerts = alerts
                    last_states = self.engine.current_states(self.station.site_id)
                    last_step = self.engine.current_step(self.station.site_id)
                    processed += 1
                    processing_s += time.perf_counter() - t0

                if self.draw:
                    if writer is None:
                        h, w = frame.shape[:2]
                        writer = cv2.VideoWriter(
                            str(out_video),
                            cv2.VideoWriter_fourcc(*"mp4v"),
                            fps,
                            (w, h),
                        )
                    annotate(frame, last_dets, last_states, last_step, last_alerts)
                    writer.write(frame)

                index += 1
                if self.max_frames is not None and index >= self.max_frames:
                    break
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            store.close()

        if self.draw and encode_browser and out_video.is_file():
            ensure_browser_playable(out_video)

        frames_total = index
        if total_hint and self.max_frames is None:
            frames_total = total_hint
        summary = RunSummary(
            video=redact_source(video),
            site_id=self.station.site_id,
            detector=detector_name,
            model_version=self.model_version,
            frames_total=frames_total,
            frames_processed=processed,
            duration_s=round(index / fps, 3),
            processing_s=round(processing_s, 3),
            processed_fps=round(processed / processing_s, 2) if processing_s > 0 else 0.0,
            alerts=len(rows),
            alerts_by_rule=dict(sorted(by_rule.items())),
            output_video=str(out_video) if self.draw else None,
            events_db=str(store.db_path),
            events_csv=str(store.csv_path),
            screenshots=str(store.screenshots_dir),
            crops=str(store.crops_dir),
        )
        (out / "summary.json").write_text(
            json.dumps(summary.to_dict(), indent=2), encoding="utf-8"
        )
        return summary
