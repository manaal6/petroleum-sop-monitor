# Experiments

Every training or evaluation run gets a row. Numbers are copied from the run's
own output files (`runs/.../results.csv`, `args.yaml`), never estimated.

## Pipeline verification (not a model result)

| date | fixture | detector | frames | sampled | alerts | rules fired | notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-11-22 | `runs/demo/clip.mp4`, 30 s, 1280x720 | scripted JSON, no model | 300 | 60 | 2 | `grounding_unverified` @9.5 s, `restricted_zone_intrusion` @26.0 s | verifies tracker -> zones -> rules -> SQLite/CSV/screenshots -> annotated MP4. No accuracy claim. |

78 tests green (`pytest -q`), including tiled/NMS tests, the grounding split,
the VLM crop-size gate, the pending/confirmed/dismissed review workflow, evidence crops, the API review
and VLM-verify endpoints, VLM response parsing/HTTP/rate limiting, and a 60-frame
pipeline test that asserts CSV rows == SQLite rows == summary alerts and
non-empty evidence screenshots. No real VLM accuracy benchmark yet; the endpoint
is configured and the qualitative probes are below.

## Fixed-camera domain-shift check (2026-12-08)

Input: `L5TqbwKknqM` Costco delivery. Detector: `models/sop_yolo_best.pt`,
`conf=0.25`.

| run | frames total | frames processed | processing | processed fps | alerts | detections |
| --- | --- | --- | --- | --- | --- | --- |
| first 45 s, 1920x1080, `imgsz=960`, sample 1.0 s | 1,350 | 45 | 79.3 s | 0.57 | **0** | staff/tanker only; no hose or clamp |
| full 3:33, 640x360, `imgsz=960`, sample 2.0 s, no video | 6,381 | 107 | 144.3 s | 0.74 | **0** | staff/tanker only; no hose, clamp, or extinguisher |
| true CCTV `fv4iggy2_WE`, 1:15, 1920x1072, `imgsz=640`, sample 3.0 s, no video | 2,244 | 25 | 31.8 s | 0.79 | **0** | only `extinguisher_deployed`; no tanker, person, hose, or clamp |

The first run wrote a valid 45 s annotated MP4 (81.9 MB) to
`C:\Users\HP\gopetrol_data\runs\external\l5_costco`. The full run is at
`C:\Users\HP\gopetrol_data\runs\external\l5_full`; the true-CCTV run is at
`C:\Users\HP\gopetrol_data\runs\external\fv4_cctv`. The true-CCTV run at
`imgsz=960` hit a CPU allocation error, so it was rerun at 640.

Single-frame tiled comparison at `t=40 s`:

| mode | detections |
| --- | --- |
| plain, `imgsz=640` | `staff_operating` 0.68, `staff_walking` 0.44, `tanker_moving_false` 0.21 |
| plain, `imgsz=960` | `tanker_moving_false` 0.74, `staff_walking` 0.66, `tanker_moving_false` 0.59 |
| tiled `960`, `imgsz=640`, overlap 0.2 | `tanker_moving_false` 0.92/0.89, `staff_walking` 0.43/0.38/0.27 |

A coarse 5 s scan of the full video (`imgsz=640`, `conf=0.20`, 43 frames) found
only personnel and tanker states: `staff_operating` 12, `staff_walking` 7,
`staff_standing` 1, `tanker_stopped_false` 8, `tanker_moving_false` 13,
`tanker_stopped_true` 2. It found **no** hose, clamp, or deployed extinguisher.

An 8-frame scan of the true-CCTV clip (`imgsz=640`, `conf=0.20`, every 10 s)
found only `extinguisher_deployed` at 50 s (0.42) and 60 s (0.49). It did not
detect the tanker, personnel, hose, or clamp.

`unloading_active` therefore stayed false and no unloading/grounding rule could
fire. This is a real out-of-domain failure of the detector on both a wide fixed
tripod camera and a true low-resolution station CCTV clip, not a rules-engine
bug. It is a qualitative check with no ground-truth labels, not an accuracy
benchmark. The earlier 45 s attempt wrote to `E:` and produced a truncated MP4
because `E:` was full; write run outputs to `C:` until space is freed.

## VLM verification probe (2026-12-07)

Endpoint: Groq OpenAI-compatible API, `qwen/qwen3.8-27b`. These are qualitative
checks, not an accuracy benchmark. No image or key is stored in the repo.

| evidence | ground truth | model output | latency | note |
| --- | --- | --- | --- | --- |
| `runs/review_demo/crops/0000009.50_grounding_missing_clamp.jpg` | synthetic demo scene | `unclear` 0.00 | 1.0 s | correctly says no clamp/tanker visible; demo crop is a building/sign |
| GSO val clamp crop, 9x12 px box, 57x60 crop | `clamp_connected` | `unclear` 0.95 | 0.5 s | image too blurry/low resolution |
| GSO val clamp crop, 35x28 px box, 177x169 crop | `clamp_disconnected` | `unclear` 0.50 | 0.3 s | image too blurry/low resolution |
| GSO 57x60 crop with gate | `clamp_connected` | `unclear` 0.00 | 0.0 s | local crop-size gate; no API call |
| GSO 177x169 crop with gate | `clamp_disconnected` | `unclear` 0.00 | 0.0 s | local crop-size gate; no API call |
| third GSO val crop (floating) | `clamp_floating` | HTTP 429 | — | Groq on-demand ITPM limit; retry after ~13 s |
| DVIDS 6609645, clamp being removed | `disconnected` | `disconnected` 0.90 | 2.42 s | 2000x1333 public-domain close-up; correct |
| DVIDS 901375 frame 03:07.5, bonding clamp attached | `connected` | `connected` 0.95 | 2.09 s | 1920x1080 public-domain MK970 refueler frame; correct |
| DVIDS 901375 frame 01:30, clamps hanging/stored | `disconnected` / unclear | `unclear` 0.50 | 1.73 s | 1920x1080; model refused to guess, as intended |

Conclusion: the HTTP path works and the model refuses to guess. High-resolution
close-ups are usable (`connected` 0.95, `disconnected` 0.90); the current GSO
clamp crops are too small/blurry. The crop-size gate now returns `unclear`
locally when the short side is below **224 px** (`VLM_MIN_EVIDENCE_PX`), so tiny
GSO crops no longer consume an API call. Keep the VLM as an on-demand second
opinion, not a grounding oracle. Groq is capped to 2 calls/minute in the client.
Assets and licenses are recorded in `DATA_SOURCES.md`. The DVIDS material is
public domain, but it is a LOX cart / MK970 refueler training video, not a Go
Petroleum site; it validates the model's clamp reading, not site accuracy.

## Real training and smoke-test experiments

| # | date | model | imgsz | epochs | batch | train set | val set | mAP50 | mAP50-95 | time | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 2026-12-01 | `yolo11s.pt` | 960 | 6 (resumed) | 32 (16/GPU) | GSO-Net full train | GSO-Net val (7 stations) | **49.61%** (epoch 5) | **34.89%** (epoch 5) | 4,221 s (~70 min) | **Kaggle 2x T4 DDP** (`device=[0,1]`). Resumed from epoch 1 checkpoint; trained through epoch 6. Peak validation mAP50-95 reached **34.89%** at epoch 5 (`best (3).pt` / `epoch4.pt`), showing clear improvement over the 2-epoch smoke test (26.3%). |
| 3 | 2026-12-02 | `yolo11s.pt` | 960 | 15 (resumed 6-15) | 32 (16/GPU) | GSO-Net full train | GSO-Net val (7 stations) | **47.99%** (epoch 8) | **33.01%** (epoch 8) | 9,019 s (~2.5 h) | **Kaggle 2x T4 DDP** (`runs/go_petroleum_resume_model.zip`). Trained epochs 6–15; `val/cls_loss` rose after epoch 8 (overfitting). Overall best remains epoch 5 (**49.61% mAP50 / 34.89% mAP50-95**). `best.onnx` (38.7 MB) exported. |
| 4 | 2026-12-03 | `sop_yolo_best.pt` | 960 | — | — | — | **6 unseen test stations** (`35,44,48,57,62,64`) | **44.0%** | **28.1%** | — | Phase 6 locked-test evaluation. Precision **58.7%**, recall **45.8%**. Good: tanker states, personnel, extinguisher, hose connected. Weak: `clamp_connected` **6.9% AP50 / 6.6% recall**, `clamp_floating` ~0, `staff_bending` 1.3%, `discharge_disconnected` 5.9%. Grounding event test caught **3/3** real events but predicted **29** (precision 10.3%). |
| 5 | 2026-12-04 | `yolo11s.pt` clamp ROI | 1280 | 9 | 8 | GSO train stations (51), ROI crops | GSO val stations (7), ROI crops | **~0.2%** | — | Kaggle 2x T4 | Stage-2 clamp ROI run stopped at epoch 9. `best.pt` = epoch 8, best_fitness **0.00071**, `results.csv` mAP50 **~0.002**. Train probe on seen frames: **8.2% mAP50**; val **0.2%**; 200 locked-test crops **0.0%**. Diagnosis: site memorization plus tiny/occluded clamp labels. **Abandoned.** |
| 6 | 2026-12-05 | `sop_yolo_best.pt` | 960 | — | — | — | 80 locked-test images | **6.60%** clamp_connected AP50 (tiled) vs **5.94%** full | — | — | Tiled/SAHI inference (`tile=960`, `overlap=0.2`), per-class NMS. TP **4 -> 7**, predictions **530 -> 663**. Modest gain, more false positives; tiling stays opt-in. |

### Per-class signal on the main model

The full per-class table was not copied into this file; use the run's
`results.csv` / validation plots as the source of truth. Reported signal:

| class | result | note |
| --- | --- | --- |
| tanker stopped/moving | strong | usable for ROI and movement rules |
| personnel | strong | standing/operating usable |
| `extinguisher_deployed` | strong | fire-safety rule has a usable detector |
| `discharge_connected` | usable | hose-connected rule is supported |
| `clamp_connected` | **6.9% AP50, 6.6% recall** | safety-critical and still weak |
| `clamp_floating` | ~0 | essentially undetected |
| `staff_bending` | **1.3% AP50** | rare and weak |
| `discharge_disconnected` | **5.9% AP50** | weak |

## Known failure cases

- `clamp_connected` remains the bottleneck. Full-frame 960px, a dedicated ROI
  model, and tiled inference all failed to lift it above ~7% AP50 on unseen
  stations.
- `clamp_disconnected` and `clamp_floating` are too rare and too small; the
  detector cannot separate them reliably.
- The grounding rule currently over-alerts: it caught 3/3 real events but
  produced 29 alerts (10.3% precision). The new `grounding_unverified` warning
  separates "clamp visible but disconnected" from "no clamp detected".
- `staff_bending` and `discharge_disconnected` are weak; do not claim these
  states as reliable.
- The ROI stage-2 model did not generalize: 8.2% mAP50 on seen frames, 0.2% on
  held-out sites, 0.0% on locked test. Do not ship it.

## Decisions and why

- Baseline model family: **YOLO11s**. Keep it for the first full run; scale only
  after the full-data baseline is measured.
- Direct operational states: train on the 15 GSO-SOP micro-state classes
  (`clamp_connected`, `clamp_disconnected`, `discharge_connected`, etc.) rather
  than collapsing them into generic boxes. Geometric checks remain a fallback.
- Resolution: **960 px** (`imgsz=960`) for the full-frame model. Tiled inference
  (`tile=960`, `overlap=0.2`) gave only a small clamp gain (5.94% -> 6.60% AP50
  on 80 test images), so it stays opt-in via `--tile-size`.
- ROI stage 2 is **not** the fix: it memorized training sites and scored 0.0 on
  locked test crops. Keep the single full-frame model plus rules for now.
- Grounding rule split: `grounding_missing` (critical) requires a visible clamp
  that is not connected; `grounding_unverified` (warning) fires when no clamp is
  visible during unloading and asks the operator to confirm.
- Augmentations: mosaic and scale/mixup. Box-only copy-paste omitted because it
  needs segmentation polygons.
- 3-way partitioning: 51 training stations, 7 validation stations (checkpoint
  selection/early stopping), 6 test stations (held out for final evaluation).
- Next clamp dataset: all non-test stations, hold out sites `02,09` for early
  stopping, merge GSO train+val images, keep rare classes, cap connected
  negatives, and train at 1280 with `cls_pw=0.5` (see
  `scripts/make_clamp_roi_dataset.py` and the updated Kaggle notebook).
- Smoke test before full run: 2 epochs on 5% data across 2x T4 to measure
  empirical time/VRAM and verify the end-to-end Kaggle path.
- Full-data environment: Kaggle upload measured at ~1 MB/s (4.76 GB part reached
  18% in 30 min), so use `notebooks/train_colab_drive.ipynb` with the existing
  Google Drive copy. Split Kaggle parts are built under `runs/kaggle_parts/` as a
  fallback, but uploading them is a multi-hour background operation.

## Best-first 8-class remap pre-flight audit (2026-12-11)

No GPU training was run for this entry. The goal was to decide whether the
5-hour `yolo11m @ 1280` hierarchical run is worth starting before spending the
quota. Script: `scripts/audit_best_first_remap.py`; report:
`docs/BEST_FIRST_REMAP_AUDIT.json`.

Real GSO label counts after remapping:

| class | train boxes | train images | val+test boxes |
| --- | --- | --- | --- |
| tanker | 39,347 | 39,347 | 9,062 |
| person | 72,716 | 38,132 | 16,804 |
| clamp_connected | 27,668 | 27,668 | 6,616 |
| clamp_not_connected | 1,513 | 1,513 | 99 |
| extinguisher_deployed | 88,430 | 34,391 | 18,641 |
| extinguisher_carried | 3,977 | 3,441 | 337 |
| discharge_connected | 22,353 | 21,957 | 4,931 |
| discharge_disconnected | 7,638 | 6,740 | 1,300 |

The remap removes the four tiny tanker-motion classes and four posture classes,
so object detection is cleaner. But the safety-critical clamp problem is not a
class-count problem:

| clamp box size | train median | train p10 | val+test median |
| --- | --- | --- | --- |
| `clamp_connected` area | 0.0211% (~346 px² at 1280) | 0.0056% | 0.0086% (~140 px² at 1280) |
| `clamp_not_connected` area | 0.0358% (~586 px² at 1280) | 0.0098% | 0.0161% (~265 px² at 1280) |

At 1280 px, the median connected clamp is roughly 18x19 px in training and
12x12 px on held-out stations. At 1920 px it is still only ~28x28 px. This
explains the 6.9% clamp AP better than class confusion does.

Decision: **do not start the 5-hour run expecting the clamp bottleneck to be
fixed.** The 8-class remap is still reasonable for overall pitch quality and
for reducing redundant classes, but the clamp fix needs one of:
- tiled/SAHI inference around the tanker at high resolution,
- a close-up clamp camera or better site framing,
- more labeled close-up clamp frames,
- or a dedicated local crop model with much better data (the earlier ROI attempt
  failed because its data was tiny/blurry, not because ROI is impossible).

Next pre-flight: 2-epoch A/B smoke on 8k images (15-class vs 8-class) to confirm
common-class AP does not regress; only then consider the full 5-hour run.

## Clamp fine-tune recipe (Stage 2) - prepared 2026-12-12

Goal: lift ''clamp_connected'' AP50 above the ~6-7% ceiling seen in every run so
far (full-frame 5.94%, tiled 6.60%) without wrecking the other 7 classes.
The recipe deliberately changes the *input scale* and *sampling*, not the data:

- Start from the Stage 1 8-class base weights (--model <runs>/.../best.pt).
- --clamp-focus preset: `imgsz=1536` (clamp ~2x the pixels of 1280),
  `lr0=0.002` (gentle fine-tune, not a re-train), `freeze=10` (backbone
  frozen for the first epochs), `multi_scale=0.3`, `copy_paste=0.3`,
  `close_mosaic=15`, `oversample_connected=3`, `oversample_clamp=6`.
- 12 epochs, atch 8 (VRAM at 1536 on 2xT4), dataset reused
  (--reuse-data) - only the READ of labels happens once.
- Evaluate with the same locked stations; clamp still needs tiled inference at
  test time (scripts/eval_tiled_clamp.py) because 1536 full-frame may still
  be under-sampled.

Not yet run: this is a prepared experiment, no metrics. Notebook stage 2 runs it
automatically after Stage 1 and writes
uns/yolo11m_v4_clamp/best_first_metrics.json. Success bar: clamp_connected
AP50 >= 12% on the locked test stations, other classes within 2 points of
Stage 1.

## 2026-12-12 Kaggle run fixes

- Dataset layout was not images/<split>: image lookup now indexes image files
  anywhere under each raw root by stem (--raw layout independent).
- Training OOMed at atch 16, imgsz 1280, 2x T4 (14.56 GiB each) → default
  atch=8; Stage 1 command uses --batch 8.
- Dataset build result on Kaggle: 40,976 train labels, 5,685 val labels,
  54,803 train images written (oversampling applied).

## External domain-shift check (2026-12-13)

Model: uns/kaggle train best/last.pt = 8-class, **1 epoch only** (epoch 0 of
the 30-epoch schedule), imgsz 640, conf 0.25, 1 frame / 3 s, max 20 frames per
clip. Clips are non-GSO, never trained on. Script:
scripts/eval_external_videos.py; output: uns/external_shift/.

| clip | frames | tanker (frames) | person | extinguisher | clamp | hose |
| --- | --- | --- | --- | --- | --- | --- |
| malaya_bottom_loading | 18 | 11 (0.67 conf) | 4 | 0 | 0 | 0 |
| pprd_fuel_bowser (Greenergy) | 20 | 22 dets (0.73) | 8 | 0 | 0 | 0 |
| telangana_kukatpally_2 | 20 | 5 (0.54) | 11 | 2 (0.81) | 0 | 0 |
| embKUGDyPEc (outlet) | 20 | 7 (0.78) | 2 | 0 | 0 | 0 |
| ZKsiFaQfPmU (reel) | 20 | 9 (0.49) | 10 | 5 (0.47, mixed) | 0 | 0 |

Findings (honest):
- 	anker and person transfer to unseen footage at usable confidence;
  extinguisher_deployed fires on a real carried extinguisher (telangana) but
  is weak/inconsistent elsewhere.
- **Zero clamp_* and zero discharge_* detections** on any external clip,
  even where a red hose/loading arm fills the frame (Greenergy). This is the
  known bottleneck plus only 1 epoch of training.
- Two overlapping 	anker boxes on the Greenergy frame (duplicate suppression
  still imperfect at conf 0.25).
- Caveat: these clips are mostly loading-side, not retail unloading, so this
  measures generalisation only, not SOP event accuracy.

## 8-class best-first run - locked test results (2026-12-15)

Run: Kaggle likhalid2511/train-best-first-kaggle, yolo11m.pt, 8 epochs,
imgsz 1280, batch 8, 2x T4, 54,803 train images (oversampled), locked test
stations {35,44,48,57,62,64} (3,664 images / 21,757 boxes). Total wall time
~9.7 h. Dataset build ~30 min; ~75-85 min/epoch incl. val.

| class | AP50 | AP50-95 | P | R |
| --- | --- | --- | --- | --- |
| **all** | **0.488** | **0.295** | **0.659** | **0.452** |
| tanker | 0.990 | 0.833 | 0.999 | 0.978 |
| person | 0.902 | 0.567 | 0.914 | 0.857 |
| extinguisher_deployed | 0.719 | 0.433 | 0.882 | 0.691 |
| extinguisher_carried | 0.533 | 0.255 | 0.890 | 0.390 |
| discharge_connected | 0.633 | 0.215 | 0.755 | 0.564 |
| clamp_connected | 0.0693 | 0.0267 | 0.566 | 0.066 |
| clamp_not_connected | 0.0508 | 0.0286 | 0.188 | 0.051 |
| discharge_disconnected | 0.00934 | 0.00313 | 0.0785 | 0.0189 |

Verdict vs 15-class baseline (locked test mAP50 44.0, mAP50-95 28.1):
- Overall **+4.8 mAP50 / +1.4 mAP50-95** - a modest, real gain, in line with
  the pre-flight expectation (49-52 / 30-33); slightly below on mAP50-95.
- Common classes are strong: tanker 0.99, person 0.90, extinguisher 0.72,
  hose-connected 0.63.
- **Clamp still broken**: connected 6.9% AP50 (recall 6.6%), not-connected 5.1%.
  Eight epochs did not move the tiny-object ceiling; matches the 1-epoch
  domain-shift finding that clamp/hose detections barely fire.
- **New regression to watch**: discharge_disconnected collapsed to 0.9% AP50
  (449 images / 475 instances in test). Treat as unusable for now.
- clamp_not_connected test has only 39 instances, so its AP is very noisy.
- Per-epoch curve (val mAP50 / mAP50-95): ep1 49.2/28.7, ep2 50.4/30.2
  (peak mAP50), ep3 46.8/30.9 (peak 50-95, chosen best.pt), ep4 44.2/29.9,
  ep5 46.1/30.4, ep6 45.4/30.5, ep7 44.5/29.8, ep8 44.4/29.6. Train loss keeps
  falling while val box/cls loss rises from ep6 - **overfitting after ~ep3**;
  more epochs would not help. Next gains need data (clamp/hose), not epochs.
- Artifacts downloaded to uns/kaggle_v4/runs/yolo11m_v4/ (best.pt 40.6 MB,
  best.onnx 80.5 MB, metrics, results.csv).

## External domain-shift re-check with final 8-epoch best.pt (2026-12-15)
Same 5 non-GSO clips, imgsz 640, conf 0.25, 1 frame / 3 s, max 20 frames
(uns/external_shift_final/). frames detected (coverage):
- malaya: tanker 2 (11%) [1-epoch: 11 (61%)], person 0 [4]
- pprd/greenergy: tanker 3 (15%) [22 (110%)], person 7 (35%) [8 (40%)]
- telangana: tanker 0 [5], person 7 [11], extinguisher 1 [2]
- embKUGDyPEc: tanker 3 (15%) [7], person 4 (20%) [2]
- ZKsiFaQfPmU: tanker 2 (10%) [9], person 11 (55%) [10], extinguisher 1 [5]
- clamp_* / discharge_*: **zero detections on every clip** (same as before).
Confidences are higher than the 1-epoch run (tanker up to 0.93) but coverage
dropped: the 8-epoch model is more GSO-camera-specific. External
generalisation is still weak; a working site deployment needs labelled
footage from that site. This is a real finding, not a tuning issue.

## Product swap to 8-class v4 + end-to-end CPU run (2026-12-15)
- New default: models/sop_yolo_best_v4.pt (copy of 8-epoch est.pt),
  configs/default.yaml inference.weights -> v4, imgsz -> 1280,
  load_classes() default -> configs/classes_v4.yaml, API uses configured
  weights instead of a hardcoded path. pytest -q: **89 passed**.
- End-to-end on unseen test station 48 (frames 48_0309..0368 -> 15 s, 4 fps
  clip uns/site48_test/clip.mp4; 30 processed frames every 0.5 s, imgsz 1280,
  CPU i5-6300U): 88.2 s wall, 0.34 processed fps; **1 alert**,
  grounding_unverified at 14.5 s (conf 0.81), states show hose_connected,
  personnel_present, extinguisher_deployed, unloading_active, tanker_moving
  false, clamp_connected/visible false. GT labels for that window: 60 frames
  tanker+person+discharge_connected+extinguisher_deployed, 0 clamp_connected.
  Outputs: uns/site48_result/{annotated.mp4,events.db,events.csv,screenshots,crops}.
  Honest note: this is image-sequence replay (GSO has no videos); CPU is far
  below real-time (GPU server is the deployment target).

## Product upload site (2026-12-16)
- Added one-page site at / (app/static/index.html) served by FastAPI plus
  background job API: POST /api/jobs, GET /api/jobs/{id}, alerts, review,
  verify, video (range/206 inline), screenshots, CSV, recent runs, /api/info.
- Demo defaults: first 45 s, 1 frame / 0.5 s, 960 px, CPU, max upload 250 MB,
  zones empty (configs/stations/upload_demo.yaml) because zones are site-specific.
- Verified with Playwright: index 200, no console errors, uploaded
  runs/site48_test/clip.mp4 -> 30 frames, 1 alert grounding_unverified at
  14.5 s (conf 0.78), video 206 range works, alert card/screenshot/review
  controls render; desktop and 390 px layouts checked (fixed mobile flow-list
  overlap). pytest: 90 passed.

## Product limitation fixes (2026-12-18)
- L3 zones: upload form now lets the operator draw `restricted_zone` and
  `pump_zone` polygons on the clip preview. Backend validates normalized points
  (0..1, 3..64 points, known zone names), stores them with the job, scales them
  to probe width/height and passes them into the station config used by the
  pipeline. Empty zones keep zone rules silent.
- L4 full-length: default `GOPETROL_DEMO_MAX_SECONDS` changed from 45 to 0
  (full clip). The frame cap is applied only when a positive cap is configured;
  upload hint, info endpoint, progress metadata and method/limit copy follow it.
- L5 CPU/ONNX check: exported v4 to ONNX (opset 12, 960, 76.9 MB) and benchmarked
  1080p frame, 5 runs after warmup, i5-6300U 2-core CPU. PyTorch CPU 1.767 s vs
  ONNX Runtime 2.793 s default / 2.15 s with 4 threads. Detections matched
  (person ~0.83, tanker ~0.77/0.72). ONNX stays opt-in via
  `GOPETROL_INFERENCE_BACKEND=onnx`; default remains PyTorch CPU.
- Not fixed: L1 (grounding uncertainty), L2 (weak clamp/hose classes), L5
  real-time hardware gap, L6 (no customer-site footage). These still require
  site data/labels and/or GPU/edge hardware.

## Public-data harvest + label batch (2026-12-18)
- Client asserted rights to all public sources. Downloaded 11 new public videos
  (9 complete, 2 partial fallbacks); 51 video files total harvested with
  `scripts/harvest_public_pass.py` into 4,691 within-video deduplicated frames
  (1 fps, max 180/video) at
  `C:\Users\HP\gopetrol_data\external\public_pass\frames` (260.4 MB).
- VLM sampled 8 full frames from clamp videos: 7 `unclear`, 1 `disconnected`
  (0.95). Full frames are too wide for VLM pre-labeling; crops needed.
- Ran current YOLO11m v4 (imgsz 640, conf 0.05) over 276 stratified frames from
  23 clamp/unloading videos. Detections: person 150, tanker 42, **clamp_* 0,
  discharge_* 0**. Build eval batch at
  `public_pass\label_batch\label_studio_tasks.json`; no rare-class prelabels.
- Conclusion: public internet adds context and some clamp close-ups, but not
  enough labelled rare-class boxes. Manual clamp/hose boxes remain the next
  real task; no metric claim made for these frames.
- Built 23 timestamped contact sheets (`label_batch\sheets`) and visually
  reviewed clamp/unloading videos. Wrote 11 boxes in
  `data/public_pass_draft_labels.json`: 6 `clamp_not_connected` held-hand
  frames from `fL1Daxxlfp8`/`8A3CQu0k6zw`, 5 `clamp_connected` rail/bar clamp
  frames from `oKvK8p9ZHRc`/`Bd5NHHfoxpk`. One ambiguous clamp frame was
  dropped and two boxes shifted after crop review. Crop sheet:
  `public_pass\draft_rare_labels\draft_crops_sheet.jpg`; YOLO rows in
  `draft_rare_labels\yolo_draft`. All are **grid-estimated boxes, visually
  checked but not human-verified**; manual review advised. No clean
  `discharge_*` public boxes found yet.
- Merged the 11 boxes as an 8-class YOLO add-on at
  `data/processed/public_clamp_addon` (`scripts/merge_public_clamp_addon.py`).
  `scripts/train_best_first.py --extra-yolo <addon>` now loads add-on
  images/labels into train only; smoke build confirmed 11 extra images loaded
  and 58 train images written (hardlink mode).
- Displayed Known Limits: removed L1/L2 entries from `KnownLimits` at client
  request (L6 removed earlier). Grounding/clamp metrics are unchanged and
  remain in README/HowItReads; this is a display change, not a model fix.

## Additional public clamp pass + Kaggle GPU attempt (2026-12-18)
- Downloaded 3 more public clips to
  `C:\Users\HP\gopetrol_data\external\public_pass_more\videos`:
  `NNShKCHUEv4.mp4`, `sGADb8XpCCw.mp4`, `xgHakqV_rkc.mp4`; harvested **40
  within-video deduplicated frames** (`...\public_pass_more\frames`, manifest
  `...\public_pass_more\manifest.json`) and made contact sheets at
  `...\public_pass_more\sheets`. Failed downloads: `OzwVSelZSCw` and
  `zq06ukNg194` unavailable, `KkMBnm3rz8E` HTTP 403, `LO_A4fxbB8Y` timed out as
  a partial file (deleted).
- Visually reviewed the 3 new sheets and 10% grid previews; wrote 12 approximate
  boxes in `data/public_pass_more_draft_labels.json`: **11
  `clamp_not_connected`** (7 close-up held/toolbox frames from `xgHakqV_rkc`,
  4 product-image clamps from `sGADb8XpCCw`) and **1 `clamp_connected`**
  (marketing-photo clamp on red tanker edge in `NNShKCHUEv4` at 10 s). These
  are grid-estimated, not pixel-precise; product images create a domain gap.
- Merged them with `scripts/merge_public_clamp_addon.py` into
  `data/processed/public_clamp_addon_more` (12 images, 11 not connected / 1
  connected). Combined public add-on is now **23 image rows**: 17
  `clamp_not_connected` + 6 `clamp_connected`; still zero public
  `discharge_*` boxes. Small relative to GSO train counts, so no model-fix
  claim.
- Added `--clamp-train-limit N` and `--clamp-train-negatives M` to
  `scripts/train_best_first.py` for a bounded clamp-focused fine-tune. Local
  smoke build `runs/merge_smoke2` (no training): 40 clamp + 10 non-clamp base
  records sampled from pools of 423 / 177; 97 train images written (50 base +
  11 add-on), labels readable. Add-on data is kept regardless of the subset.
- Packaged `sop_yolo_best_v4.pt`, the updated `train_best_first.py`, and both
  add-on zips as private Kaggle dataset `alikhalid2511/gopetrol-clamp-fix-v1`
  (version 2 uploaded). Prepared the GPU fine-tune notebook locally at
  `C:\Users\HP\AppData\Local\Temp\opencode\kaggle_fix_kernel\gopetrol-v4-publicfix.ipynb`.
- **Blocked before training started:** `kaggle kernels push` returned
  `Maximum weekly GPU quota of 30.00 hours reached`. `kaggle quota` shows GPU
  used 39.10 h / 30.00 h, remaining 0.00 h, refresh at `2026-12-19T00:00:00`
  UTC. No Kaggle run launched, no new weights, and no metrics changed. Retry
  the prepared GPU kernel after the reset; if it still fails, use a fresh
  account/Colab or wait for the next weekly window.

## v4 combined dataset build + CPU timing benchmark (2026-12-18)
- Verified cropped clamp sheet `C:\Users\HP\gopetrol_data\external\public_pass\draft_rare_labels\draft_crops_sheet.jpg`
  and `draft_labels.json` (11 rows: 5 `clamp_connected`, 6 `clamp_not_connected`)
  are already merged into `data/processed/public_clamp_addon`. Combined with
  `data/processed/public_clamp_addon_more` (12 rows: 1 connected, 11 not
  connected), total add-on data is **23 images**.
- Built combined v4 dataset (`--smoke --link-mode hardlink`) at
  `runs/v4_with_clamp`: `train_images_base=2000`, `train_images_written=2756`
  (incl. 23 extra public images and oversampling), `val_images=200`,
  `test_images=200`. Written train boxes: `tanker=2587`, `person=4809`,
  `clamp_connected=1657`, `clamp_not_connected=376`,
  `extinguisher_deployed=5673`, `extinguisher_carried=400`,
  `discharge_connected=1246`, `discharge_disconnected=730`.
- CPU timing benchmark on 2-core Intel i5-6300U (`device=cpu`, `workers=2`,
  `batch=4`, `imgsz=320`, `epochs=1`):
  - `yolo11m.pt` on `runs/v4_with_clamp` (689 batches) and `runs/v4_small`
    (344 train / 50 val, 86 batches) timed out at 120-180 s (~28-60 s/batch;
    extrapolated ~5.3-11 h/epoch on 2,756 train images).
  - `yolo11n.pt` on `runs/v4_micro` (120 train / 8 val, 30 train batches + 1
    val batch): completed 1 epoch in **70 s** (`0.022 h`, ~2.33 s/batch; val
    mAP50 `0.0755`, mAP50-95 `0.0498` on 8 val images). Extrapolated to
    `runs/v4_with_clamp` (689 train batches + 50 val batches): **~28.6 min/epoch**
    (~4.8 h for 10 epochs).
- Added `scripts/make_v4_cpu_notebook.py` -> `notebooks/train_v4_cpu.ipynb` as a
  2-CPU fallback notebook (`yolo11n.pt` default, or `sop_yolo_best_v4.pt` with
  bounded `--clamp-train-limit`).
- Verified `kaggle.KaggleApi().quota_view()`: `gpuQuota.timeUsed="54354.358s"`,
  `totalTimeAllowed="21600s"`, `quotaRefreshTime="2026-12-19T00:00:00.000Z"`
  (GPU still blocked until reset).
- **Kaggle 2-CPU training launched (2026-12-18):** Pushed `notebooks/train_v4_cpu.ipynb`
  as Kaggle kernel `alikhalid2511/gopetrol-v4-cpu` (status: `RUNNING`),
  attached to `gso-net-train-a`, `gso-net-train-b`, `gso-net-val`, and
  `alikhalid2511/gopetrol-clamp-fix-v1`. It builds the v4 dataset with the 23 public clamp add-on
  images and trains `yolo11n.pt` on 2 CPUs (`device=cpu`, `workers=2`, `imgsz=320`,
  `batch=4`).
- **Kaggle 2-CPU training completed (2026-12-19):** Kernel status `COMPLETE`
  after 10 epochs on 627 train images in about 7771 s (2h 9m). Validation:
  `mAP50 24.4%`, `mAP50-95 15.25%`, precision `0.663`, recall `0.238`;
  per-class AP50 included `tanker 98.95`, `person 65.47`,
  `extinguisher_deployed 31.08`. This regressed against the deployed v4 model
  (48.8 / 29.5 on the locked test), so the CPU weights were **not merged** and
  `models/sop_yolo_best_v4.onnx` remains the serving model. The prepared GPU
  clamp-fix kernel must reuse a prebuilt dataset to avoid spending GPU quota on
  the ~50 min data build.
- **Render live serving checks (2026-12-19):** 640 INT8 ONNX model deployed on
  the 512 MiB free service. A 15-second test clip processed 15/15 sampled
  frames in 79.0 s and, after the console redesign deploy (`4f5b954`), 15/15
  frames in 116.95 s with 0 alerts; no OOM, annotated video and CSV returned
  HTTP 200. `/api/info` reports `inference_backend=onnx`, `imgsz=640`,
  `storage=ephemeral`, `keepalive=true`. CI (pytest + frontend build) passed.
  Instance self-ping (`/health` every 5 min when `RENDER_EXTERNAL_URL` is set)
  and the GitHub keepalive workflow were added because Render free sleeps after
  ~15 min idle.


