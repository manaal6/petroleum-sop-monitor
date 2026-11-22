"""Temporal smoothing: majority vote over a window plus a minimum run length.

One bad frame must not raise an alarm. A state is active only when it has been
seen at least `presence_min_hits` times in the window AND has held for
`min_consecutive_frames` consecutive observations.
"""

from __future__ import annotations

from collections import deque


class Smoother:
    def __init__(
        self,
        window_frames: int = 15,
        min_consecutive_frames: int = 10,
        presence_min_hits: int = 3,
    ) -> None:
        if window_frames < 1:
            raise ValueError("window_frames must be >= 1")
        self.window_frames = window_frames
        self.min_consecutive_frames = min(min_consecutive_frames, window_frames)
        self.presence_min_hits = min(presence_min_hits, window_frames)
        self._history: dict[str, deque[bool]] = {}
        self._run: dict[str, int] = {}

    def update(self, states: dict[str, bool]) -> dict[str, bool]:
        out: dict[str, bool] = {}
        for name, value in states.items():
            history = self._history.setdefault(name, deque(maxlen=self.window_frames))
            history.append(bool(value))
            run = self._run.get(name, 0) + 1 if value else 0
            self._run[name] = run
            out[name] = bool(sum(history) >= self.presence_min_hits and run >= self.min_consecutive_frames)
        return out

    def reset(self) -> None:
        self._history.clear()
        self._run.clear()
