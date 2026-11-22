"""Macro SOP step machine.

Only one sequence flag is needed today: unloading starting before safety
protection. The machine is per site and survives sparse visits until its TTL.
"""

from __future__ import annotations

from typing import Mapping


class StepMachine:
    def __init__(
        self,
        steps: Mapping[int, str],
        required_before: tuple[str, ...] = ("safety_protection", "safety_check"),
    ) -> None:
        self.order = [steps[k] for k in sorted(steps)]
        self.required_before = tuple(s for s in required_before if s in self.order)
        self.reset()

    def reset(self) -> None:
        self.visited: set[str] = set()
        self.current: str | None = None
        self.flags: dict[str, bool] = {"safety_protection_skipped": False}

    def update(self, step: str | None) -> dict[str, bool]:
        if step and step in self.order:
            index = self.order.index(step)
            self.current = step
            self.visited.add(step)
            for required in self.required_before:
                if required not in self.visited and self.order.index(required) < index:
                    self.flags["safety_protection_skipped"] = True
        return dict(self.flags)
