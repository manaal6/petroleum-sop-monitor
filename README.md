# Petroleum Station SOP Monitor - SOP Violation Detection

Watches fuel-tanker unloading stations and forecourts on video/CCTV and flags
SOP and safety violations: missing grounding clamp, tanker movement during
transfer, no deployed fire extinguisher, unattended transfer, out-of-order
procedure steps, restricted-zone intrusion, and fire/smoke. Output is an
annotated video, a review dashboard, an API, and an exportable violation log
with timestamps, screenshots, and confidence.

Status: **Main detector is the 8-class `yolo11m @ 1280` (`models/sop_yolo_best_v4.pt`), evaluated on the locked 6-station test set: mAP50 48.8%, mAP50-95 29.5%, precision 65.9%, recall 45.2% (baseline 15-class was 44.0 / 28.1 / 58.7 / 45.8). Tanker (99.0 AP50), personnel (90.2), deployed extinguisher (71.9), carried extinguisher (53.3), and connected hose (63.3) are usable. Clamp detection is still the bottleneck (6.9% AP50 / 6.6% recall), so grounding uses a warning state (`grounding_unverified`) instead of treating every miss as a critical violation. `discharge_disconnected` is unreliable (0.9% AP50). External non-GSO clips are still weak, so a new site needs labelled footage before relying on alerts. Stage-2 clamp ROI was tested and abandoned (0.0 mAP50 on locked test crops); tiled inference gives a small opt-in gain.**

## The hard constraints on this machine

| | |
| --- | --- |
| OS / CPU | Windows 10 Pro, Intel i5-6300U, 2 cores |
| RAM | 7.9 GB |
| GPU | none (`torch 2.13.0+cpu`, CUDA unavailable) |
| Python | 3.13.5 system, 3.11 also installed |
| Disk | `E:` 31.3 GB free (after cleanup), `C:` 16.1 GB free |
| Already present | ffmpeg 9.0.2, yt-dlp 2026.10.26, opencv, fastapi, streamlit, torch CPU |

Consequences, accepted up front:

- **Training happens on Kaggle (2x Tesla T4)**: State detector (`notebooks/train_kaggle_2xgpu.ipynb`) trains on 15 direct operational state classes across 51 stations, tuned on 7 val stations, and evaluated on 6 unseen test stations.
- **Inference deployment target**: Production deployment targets GPU/accelerator hardware. On this 2-core laptop CPU, full-frame 960px inference is for offline verification and sanity runs (seconds per frame), not 15+ FPS live processing.
- **Strict 3-Way Zero-Leakage Split**: Evaluated on completely unseen stations (no camera or site overlap between train, val, and test).

## Quickstart

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts\check_env.py
pytest -q
```

`check_env.py` writes `docs/ENVIRONMENT.md` (machine-specific, gitignored) and
prints blockers/warnings. Add `--strict` to fail on blockers.

> This workstation cannot currently reach PyPI reliably (a 16 MB wheel stalls
> past 4 minutes). The `.venv` here was created with `--system-site-packages`
> so it inherits the already-installed numpy/opencv/pandas/scipy/torch stack;
> only `gdown` was added. On a normal network use a clean venv with
> `requirements.txt` and ignore this note.

Data is complete at `data/raw/GSO-Net` (set in `.env`, gitignored):
**50,325 images, 50,325 labels, 22.52 GB**, audited with **51 train / 7 val /
6 test stations, zero leakage** and 300-image label-vs-COCO samples clean.
`E:` has only **4.1 GB free**, so never copy or zip the dataset locally: use
hardlinks for conversion and train from a Drive-mounted cloud GPU (no upload).

Deep-learning extras (needed from Phase 3 onward, ~2.5 GB):

```powershell
pip install -r requirements-train.txt
```

## Full training (Colab + Google Drive)

The full dataset is already in Google Drive at `MyDrive/GSO-Net`. Open
`notebooks/train_colab_drive.ipynb` in Colab, select a **T4 GPU**, and run cells
1–7. Checkpoints go to `MyDrive/gso_runs/gso_yolo11s_colab`; rerun cells 1–5
after a disconnect to resume from `last.pt`. The final cell evaluates the 6
held-out test stations and packages the weights/ONNX/results.

Kaggle split parts can be uploaded without local bandwidth bottlenecks using
`notebooks/upload_parts_to_kaggle.ipynb` in Colab (cloud-to-cloud transfer),
enabling fast 2Ã—T4 training via `notebooks/train_kaggle_2xgpu.ipynb` (~7–9 hours
for 15 epochs). Alternatively, train directly in Colab via
`notebooks/train_colab_drive.ipynb`.

## Thin demo (no model or GPU needed)

Proves the full path: frames -> detector adapter -> tracker -> zones -> rules ->
annotated video + SQLite/CSV log + screenshots.

```powershell
python scripts\make_demo_clip.py --out runs\demo\clip.mp4 --script runs\demo\detections.json
python scripts\run_video.py --video runs\demo\clip.mp4 --script runs\demo\detections.json --detector scripted --out runs\demo
streamlit run app\dashboard.py
```

The demo uses **scripted detections, not a model**. It is a pipeline fixture and
claims no accuracy. On the 30 s fixture it logs two alerts:
`grounding_unverified` at 9.5 s and `restricted_zone_intrusion` at 26.0 s, with
screenshots. When a trained checkpoint exists, swap the detector:

```powershell
python scripts\run_video.py --video clip.mp4 --detector yolo --weights models\sop_yolo_best.pt --out runs\site1
# opt-in tiled inference; small clamp gain, more false positives
python scripts\run_video.py --video clip.mp4 --detector yolo --weights models\sop_yolo_best.pt --tile-size 960 --tile-overlap 0.2 --out runs\site1_tiled
uvicorn app.api:app --reload
```

## Review workflow

Every alert starts as `pending`. In the dashboard, filter the queue, open the
full frame / tanker context / clamp close-up, then set it to `confirmed` or
`dismissed` and save. Only confirmed events should be treated as violations.
Review state is stored in `events.db`; the CSV download includes it.

```powershell
streamlit run app\dashboard.py
# or from the API
curl -X PATCH "http://127.0.0.1:8000/alerts/1/review?status=confirmed&note=clamp%20attached"
```

## Product site (upload any video)

The one-page site is served by the same FastAPI app: drop a video, it runs the
detector + rules engine in a background job and returns annotated playback, a
violation log with screenshots, confirm/dismiss review buttons and CSV export.

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.api:app --host 127.0.0.1 --port 8000
# open http://127.0.0.1:8000
```

Uploads read the full clip by default (`GOPETROL_DEMO_MAX_SECONDS=0`; set a
positive value to cap analysis), one sampled frame every 0.5 s, 960 px, up to
250 MB (`GOPETROL_DEMO_SAMPLE_INTERVAL_S`, `GOPETROL_DEMO_IMGSZ`,
`GOPETROL_MAX_UPLOAD_MB`). The upload form includes optional bay-zone
calibration for `restricted_zone` and `pump_zone`; point-in-polygon zones are
scaled to the clip and passed to the rules engine. If no area is drawn, zone
rules stay silent. Blank uploads use `configs/stations/upload_demo.yaml`. Job
outputs go to `runs/jobs/<id>/`.

Inference runs on PyTorch CPU by default. An ONNX export hook exists
(`GOPETROL_INFERENCE_BACKEND=onnx` when `models/sop_yolo_best_v4.onnx` is
present), but local benchmarking showed ONNX Runtime slower than PyTorch CPU
(2.15 s vs 1.77 s/frame at 960 px), so ONNX is opt-in only. For a real
deployment use a GPU host with the trained 1280 px settings.

## Optional VLM second opinion

The verifier is off by default and is called only when an operator asks, never
per frame. It uses an OpenAI-compatible vision endpoint, so Ollama, vLLM, LM
Studio, or a hosted model all work.

```powershell
# .env
VLM_ENABLED=true
VLM_ENDPOINT=http://127.0.0.1:11434/v1/chat/completions
VLM_MODEL=qwen2.5vl:7b
VLM_API_KEY=
```

For xAI/Grok, use `VLM_PROVIDER=xai`,
`VLM_ENDPOINT=https://api.x.ai/v1/chat/completions`, and `VLM_MODEL=grok-4.7`;
the key can go in `VLM_API_KEY` or the normal `XAI_API_KEY`.
For Groq-hosted vision, use `VLM_PROVIDER=groq` and
`VLM_MODEL=qwen/qwen3.8-27b`; the key can go in `VLM_API_KEY` or `GROQ_API_KEY`.

Then use the dashboard button or the API:

```powershell
curl -X POST "http://127.0.0.1:8000/alerts/1/verify?apply=false"
```

`apply=false` returns the clamp verdict and suggested review only; `apply=true`
writes the suggestion and note to the alert. This hook has unit-tested plumbing
and **no production accuracy benchmark yet**. Public-domain 1080p close-ups gave
`connected` 0.95 and `disconnected` 0.90. Evidence below **224 px on the short
side** now returns `unclear` locally without an API call; override with
`VLM_MIN_EVIDENCE_PX`. Run it on labelled site clamps before trusting it.

## Phase plan

| Phase | Deliverable | Status |
| --- | --- | --- |
| 0 | Repo, git, configs, class list, env check, data-license register, **thin end-to-end demo** | **done** |
| 1 | Dataset download + frame harvesting, dedupe, unified classes, YOLO conversion, site-wise split, dataset report | **done** — 50,325 images audited; 51/7/6 stations, zero leakage; 15-state mapping; YOLO export runs in the Kaggle notebook |
| 2 | Model-assisted pre-labeling, CVAT/Label Studio export, rare-class focus | |
| 3 | Ultralytics training on Colab, `EXPERIMENTS.md` with real mAP and per-class AP | **done for the main detector** — YOLO11s at 960 on 51 stations; val mAP50 **49.6%**, mAP50-95 **34.9%**. Clamp classes remain weak. Stage-2 clamp ROI was tested and abandoned. |
| 4 | `rules.yaml` engine, step state machine, temporal smoothing, sparse-site memory, pytest | **done** — engine + grounding split (`grounding_missing` / `grounding_unverified`), 78 tests green |
| 5 | Product surface: pipeline, annotated playback, alerts, violation log, CSV export, dashboard, API | **in progress** — pipeline, SQLite/CSV, review workflow, evidence crops, Streamlit, FastAPI, and on-demand VLM verify built; live RTSP pending |
| 6 | Held-out-site evaluation, violation-level precision/recall, failure cases | **done for detector and grounding events** — locked 6-station test mAP50 **44.0%**, mAP50-95 **28.1%**; grounding caught 3/3 events but precision was 10.3% |
| 7 | Docker, compose, `.env`, README, demo script, limitations memo | **done** — Dockerfile, docker-compose.yml, API upload, and 78 tests green |

Each phase ends with something that runs and a git commit.

## Layout

```
configs/        default.yaml, classes.yaml, rules.yaml, stations/example.yaml
src/gopetrol/
  config.py     YAML loading, ${ENV} expansion, path resolution
  station.py    per-station identity, zones, enabled rules, thresholds
  zones.py      polygon membership -> <label>_in_<zone> states
  data/         download, frame extraction, dedupe, remap, YOLO export, split, report
  training/     train/eval wrappers (Colab-driven)
  inference/    detector adapters, IoU tracker, annotator, video pipeline
  rules/        rules engine + SOP step state machine
  storage/      SQLite + CSV + screenshots violation log
app/            dashboard.py (Streamlit), api.py (FastAPI)
scripts/        check_env.py, make_demo_clip.py, run_video.py
tests/          pytest: config, data, rules, zones, tracker, pipeline
notebooks/       smoke_test_kaggle.ipynb, train_kaggle_2xgpu.ipynb, train_colab_drive.ipynb, upload_parts_to_kaggle.ipynb, train_clamp_roi_kaggle.ipynb
data/           raw/ interim/ processed/  (gitignored)
models/ runs/ logs/                      (gitignored)
```

## Model strategy (plan v2: three tiers)

1. **Tier 1 - always on.** Detector + tracker + `rules.yaml` on every processed
   frame. This is built and runs today. Rules are the product: the detector
   reports things, config decides what is a violation.
2. **Tier 2 - VLM verifier, on demand.** For ambiguous geometry (clamp/hose
   connection) and open-ended hazards, crop the region and ask a vision-language
   model a question generated from the station's SOP. A new violation type can
   be added as a rule template plus an SOP question without retraining the
   detector. On-demand HTTP hook is implemented; the product still works
   without it.
3. **Tier 3 - supervisor feedback.** Confirm/reject alerts in the dashboard; the
   verdicts become labeled training data for the next model.

No off-the-shelf model does this job. GSO-SOP's own best baseline
(Relation-DETR-SwinL) reaches ~56% AP50 and fails on clamps. So: fine-tune a
pretrained YOLO (n/s first) on GSO-SOP + commercially licensed extinguisher/PPE
sets + client footage. Train on Colab/Kaggle; serve on CPU here, GPU at the
client.

**Licensing is resolved for this project.** GSO-SOP is CC BY-NC 4.0, but the
client holds written commercial permission from the authors by email. Keep that
email as the governing evidence; the license file is unchanged. Confirm it
covers commercial deployment, derivative model weights, and multi-site use.

## Design decisions that matter

- **Detector classes are things, states are relations.** A box can contain a
  `grounding_clamp`; it cannot contain "connected". `clamp_connected` is
  derived from clamp-to-coupling geometry plus temporal persistence, in the
  rules engine. See `configs/classes.yaml`.
- **Rules live in `configs/rules.yaml`**, not in Python. Adding a site-specific
  rule is a config edit. States are smoothed (majority vote over a window,
  minimum duration) so one bad frame cannot raise an alarm.
- **Sparse-site mode**: cameras that see a site for seconds keep per-site state
  with a TTL, so a violation is not missed between visits.
- **Splits are by site/video, never by random frame.** Random frame splits leak
  and produce fake metrics.
- **Metrics reported are the ones measured.** If a class has AP 0.12, that is
  what the report says.

## Licensing

GSO-SOP's repository license is **CC BY-NC 4.0**, but the client has obtained
**written commercial permission from the authors by email**. Keep that email as
the governing evidence; the license file itself is unchanged. Confirm the email
covers commercial deployment, derivative model weights, and multi-site use.
Attribution is still required. See [`DATA_SOURCES.md`](DATA_SOURCES.md).

## Commands

| Task | Command |
| --- | --- |
| Environment check | `python scripts\check_env.py` |
| Tests | `pytest -q` |
| Make demo fixture | `python scripts\make_demo_clip.py` |
| Run pipeline | `python scripts\run_video.py --video runs\demo\clip.mp4 --script runs\demo\detections.json --detector scripted --out runs\demo` |
| Dashboard | `streamlit run app\dashboard.py` |
| API | `uvicorn app.api:app --reload` |
| Config sanity | `python -c "from gopetrol.config import load_config;print(load_config()['inference'])"` |

`src/` is added to `sys.path` by `tests/conftest.py`; for ad-hoc scripts use
`$env:PYTHONPATH="src"` or install with `pip install -e .` (packaging lands in
Phase 7).




