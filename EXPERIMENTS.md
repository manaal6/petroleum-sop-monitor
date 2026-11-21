# Experiments

Every training or evaluation run gets a row. Numbers are copied from the run's
own output files (`runs/.../results.csv`, `args.yaml`), never estimated.

No experiments have been run yet. Phase 3 starts this log.

## Template

| # | date | dataset ver | model | imgsz | epochs | batch | aug | mAP50 | mAP50-95 | small-obj AP | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  |  |  |  |  |  |  |  |  |  |  |  |

## Per-class AP (fill from `val` output)

| run | tanker | person | grounding_clamp | fire_extinguisher | discharge_hose |
| --- | --- | --- | --- | --- | --- |
|  |  |  |  |  |  |

## Known failure cases

- none recorded yet

## Decisions and why

- Baseline model family: YOLO nano first (CPU inference budget), then small if
  small-object AP on `grounding_clamp`/`discharge_hose` is inadequate.
- Small objects: escalate `imgsz` 640 -> 960 -> 1280 before adding SAHI, because
  SAHI multiplies CPU latency.
