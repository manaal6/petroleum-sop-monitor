# Petroleum Station SOP Monitor

Watches fuel-tanker unloading stations on video/CCTV and flags SOP and safety
violations that the MVP can read reliably: tanker movement during transfer, no
deployed fire extinguisher, unattended transfer, out-of-order procedure steps,
restricted-zone intrusion, and fire/smoke. Grounding clamp and hose-state
checks are a premium add-on, not part of the MVP. Output is an annotated
video, a review console, an API, and an exportable violation log with
timestamps, evidence frames, confidence and review status.

**Live demo:** <https://petroleum-sop-monitor.onrender.com/>

Status: **the deployed detector is a 640 px INT8 ONNX export
(`models/sop_yolo_best_v4.onnx`, 20.6 MB) served by ONNX Runtime on CPU.**
On the locked 6-station test set the source 8-class model scores **mAP50 48.8%,
mAP50-95 29.5%, precision 65.9%, recall 45.2%**. Tanker (99.0 AP50), personnel
(90.2), deployed extinguisher (71.9), carried extinguisher (53.3) and connected
hose (63.3) are usable for MVP rules. Grounding clamp and discharge
disconnected remain weak and are not part of the MVP; they require client
footage before verification. External non-GSO clips are weaker, so a new site
needs labelled footage before alerts are trusted.

## What works today

- **Upload console:** drag/drop or select one or many MP4, MOV, AVI, MKV, WEBM,
  M4V, MPEG or MPG files, choose a folder of clips, or enter an RTSP/RTSPS/HTTP/
  HTTPS stream URL for a bounded read window. Optional polygon calibration for
  `restricted_zone` and `pump_zone`.
- **Pipeline:** sampled frames -> detector -> IoU tracker -> state derivation ->
  configurable rules engine -> annotated video, SQLite/CSV log, screenshots.
  Live findings update in the findings column while a job is still reading.
- **Review console:** evidence frame, context crop, state snapshot at the flag,
  confirm/dismiss with a note, on-demand vision re-check, CSV export.
- **Rules are configurable in `configs/rules.yaml`**, not hardcoded. Temporal
  smoothing and minimum durations stop single-frame errors from raising alerts.
- **Optional alert webhook:** set `GOPETROL_ALERT_WEBHOOK_URL` to POST each new
  finding as JSON (job id, rule, severity, confidence, states, timestamp,
  optional screenshot URL). Nothing is sent when the variable is empty.
- **Optional Telegram alerts:** set `GOPETROL_TELEGRAM_BOT_TOKEN` and
  `GOPETROL_TELEGRAM_CHAT_ID` to send each new finding to a Telegram chat. Both
  channels can run at the same time; delivery is background and never stops a
  job.
- **Deployment:** FastAPI serves the API and the built React site from one
  process. The Docker image uses the lightweight ONNX serving stack.

## Live deployment

- **URL:** <https://petroleum-sop-monitor.onrender.com/>
- **Render service:** `srv-dcigcemgekts73ev5blg`, free plan, 512 MiB, deployed
  from `master` (trigger a Render deploy for the target commit if auto-deploy
  does not fire).
- **Runtime environment:** `GOPETROL_INFERENCE_BACKEND=onnx`,
  `GOPETROL_DEMO_IMGSZ=640`, `GOPETROL_DEMO_MAX_SIDE=640`,
  `GOPETROL_DEMO_MAX_SECONDS=10`, `GOPETROL_DEMO_SAMPLE_INTERVAL_S=1.0`,
  `GOPETROL_DEMO_STREAM_SECONDS=10`, `GOPETROL_MAX_STREAM_SECONDS=20`,
  `GOPETROL_MAX_UPLOAD_MB=100`,
  `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`.
- **Measured live runs:** earlier 15 s / 960 px runs completed 15/15 sampled
  frames in 79–117 s, but the 512 MiB instance later restarted during another
  15-frame job. With the revised 10 s / 640 px settings, a live upload completed
  10/10 frames in 94.8 s with zero polling errors, returned annotated video
  HTTP 200, and left the service running.
- **Free-tier behavior:** Render sleeps after about 15 minutes idle and the first
  request after sleep can take roughly 30 s. Two keepalive mechanisms exist:
  `.github/workflows/render-keepalive.yml` pings `/api/info`, and the app pings
  its own `/health` every 5 minutes when `RENDER_EXTERNAL_URL` is set. GitHub
  scheduled workflows are often delayed, so cold starts can still happen.
- **Storage is ephemeral.** Job folders, videos and review notes reset when the
  service restarts or redeploys. Download the CSV for records you need to keep.

## Product site

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.api:app --host 127.0.0.1 --port 8000
# open http://127.0.0.1:8000
```

To run the deployed configuration locally:

```powershell
$env:GOPETROL_INFERENCE_BACKEND="onnx"
$env:GOPETROL_DEMO_IMGSZ="640"
$env:GOPETROL_DEMO_MAX_SIDE="640"
$env:GOPETROL_DEMO_MAX_SECONDS="10"
$env:GOPETROL_DEMO_SAMPLE_INTERVAL_S="1.0"
$env:GOPETROL_DEMO_STREAM_SECONDS="10"
$env:GOPETROL_MAX_STREAM_SECONDS="20"
# optional free alert delivery: POST JSON to a webhook (Slack/Discord/your API)
$env:GOPETROL_ALERT_WEBHOOK_URL=""
# optional Telegram alerts (create a bot with @BotFather and get your chat id)
$env:GOPETROL_TELEGRAM_BOT_TOKEN=""
$env:GOPETROL_TELEGRAM_CHAT_ID=""
.\.venv\Scripts\python.exe -m uvicorn app.api:app --host 127.0.0.1 --port 8000
```

Defaults read the full clip (`GOPETROL_DEMO_MAX_SECONDS=0`), sample every
0.5 s, infer at 640 px, cap annotated output at 640 px on its longest side
(`GOPETROL_DEMO_MAX_SIDE=0` disables the cap), default streams to a 10 s window
(max 20 s), and allow 250 MB uploads. The API releases the ONNX session before
the H.264 browser encode and limits ffmpeg to one thread so the free 512 MiB
instance stays stable. Upload
job outputs go to `runs/jobs/<id>/`. If no bay zone is drawn, zone rules stay
silent. Blank uploads use `configs/stations/upload_demo.yaml`.

The frontend lives in `frontend/` (Vite + React). Build it into `app/static/`:

```powershell
cd frontend
npm install
npm run build
```

## API

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | service and run state |
| `GET /api/info` | model, backend, class list, upload limits, runtime flags |
| `POST /api/jobs` | upload a clip (`file`, optional `zones` form field) |
| `GET /api/jobs` | recent job register |
| `GET /api/jobs/{id}` | job status, probe and summary |
| `GET /api/jobs/{id}/alerts` | findings for the job |
| `PATCH /api/jobs/{id}/alerts/{alert_id}/review` | confirm/dismiss with note |
| `POST /api/jobs/{id}/alerts/{alert_id}/verify` | optional vision re-check |
| `GET /api/jobs/{id}/video` | annotated playback |
| `GET /api/jobs/{id}/events.csv` | CSV log |
| `POST /upload` | synchronous upload path used by scripts |

The optional vision verifier is off by default. Configure Ollama, a
self-hosted OpenAI-compatible endpoint, xAI or Groq through `.env`; see
`.env.example`. It is called only when an operator presses **Vision re-check**
and has no production accuracy benchmark yet.

## Quickstart (development)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts\check_env.py
pytest -q
```

This workstation has unreliable PyPI access, so the local `.venv` was created
with `--system-site-packages` to reuse the installed numpy, opencv, torch and
pandas stack. On a normal network use a clean venv.

Environment facts on this machine: Windows 10, i5-6300U (2 cores), 7.9 GB RAM,
no GPU, Python 3.13 system and 3.11 available. Training runs on Kaggle/Colab;
CPU inference is for offline verification and the small live demo.

## Thin demo (no model or GPU needed)

Proves the full path with scripted detections, not a model:

```powershell
python scripts\make_demo_clip.py --out runs\demo\clip.mp4 --script runs\demo\detections.json
python scripts\run_video.py --video runs\demo\clip.mp4 --script runs\demo\detections.json --detector scripted --out runs\demo
streamlit run app\dashboard.py
```

The 30 s fixture logs `restricted_zone_intrusion` at 26.0 s in the MVP
configuration. To run a trained checkpoint:

```powershell
python scripts\run_video.py --video clip.mp4 --detector yolo --weights models\sop_yolo_best_v4.pt --out runs\site1
python scripts\run_video.py --video clip.mp4 --detector yolo --weights models\sop_yolo_best_v4.pt --tile-size 960 --tile-overlap 0.2 --out runs\site1_tiled
```

Tiled inference is opt-in; it can improve small-object detection but with more false
positives.

## Training (Kaggle / Colab)

- Full dataset: `data/raw/GSO-Net` (gitignored, local root set in `.env`):
  **50,325 images, 50,325 labels, 22.52 GB**, split by **51 train / 7 val / 6
  test stations with zero site overlap**.
- Main notebooks: `notebooks/train_kaggle_2xgpu.ipynb`,
  `notebooks/train_colab_drive.ipynb`, `notebooks/train_best_first.py`.
- The v4 combined dataset build and metrics are in `EXPERIMENTS.md`. A CPU
  fallback run (`notebooks/train_v4_cpu.ipynb`, 10 epochs `yolo11n`, 320 px)
  completed with mAP50 24.4% / mAP50-95 15.25%, regressed against the deployed
  model and was **not merged**. The prepared GPU clamp-fix kernel must reuse a
  prebuilt Kaggle dataset instead of rebuilding the dataset on GPU time.

Experiment metrics are recorded in [`EXPERIMENTS.md`](EXPERIMENTS.md). Every
reported number comes from a real run.

## Repository layout

```text
app/
  api.py          FastAPI API, job runner, keepalive, static site
  dashboard.py    Streamlit review dashboard
  static/         built frontend served at /
frontend/         Vite + React product console
src/gopetrol/
  config.py       YAML loading, ${ENV} expansion, path resolution
  station.py      per-station identity, zones, enabled rules, thresholds
  zones.py        polygon membership -> zone states
  data/           download, frame extraction, dedupe, remap, YOLO export, split
  inference/      detector adapters (scripted/PyTorch/ONNX), tracker, annotator, pipeline
  rules/          rules engine + SOP step state machine
  storage/        SQLite + CSV + screenshots violation log
configs/          default.yaml, classes.yaml, rules.yaml, stations/
scripts/          environment check, data builds, training launchers, demo, deployment
tests/            pytest: config, data, rules, zones, tracker, pipeline, API
notebooks/        Kaggle/Colab training and data tooling
models/           tracked ONNX serving weight; local .pt weights gitignored
runs/, data/      gitignored outputs and datasets
```

## Phase status

| Phase | Deliverable | Status |
| --- | --- | --- |
| 0 | Repo, git, configs, class list, env check, data-license register | done |
| 1 | Datasets, frame harvest, dedupe, unified classes, YOLO export, site-wise split | done - 50,325 images, 51/7/6 stations, zero leakage |
| 2 | Model-assisted pre-labelling, CVAT/Label Studio export | tooling exists; manual export not completed |
| 3 | Training and evaluation | done for v4; CPU fallback regressed and was not merged |
| 4 | `rules.yaml`, step state machine, smoothing, sparse-site memory, tests | done |
| 5 | Product surface: pipeline, playback, alerts, review, CSV, dashboard, API | done for upload/folder/batch and bounded RTSP/HTTP stream; continuous multi-camera orchestration pending |
| 6 | Held-out-site evaluation, violation-level precision/recall, failure cases | done for detector and reliable SOP rules; see `EXPERIMENTS.md` |
| 7 | Docker, compose, `.env`, README, deploy, CI, limitations | done - Render deployment and GitHub Actions CI |

## Known limits

- Grounding clamp and `discharge_disconnected` are not part of the MVP.
  They require client footage before verification.
- The model was validated on six unseen stations from the source dataset.
  External clips are weaker; label local footage before trusting alerts.
- The free demo host reads only the first 10 seconds at 1 frame/s and takes
  roughly 5–15 seconds per sampled frame on shared CPU.
- The free demo resets stored jobs on restart/redeploy.
- Stream input is a bounded window (10 s by default, 20 s max), not a permanent
  24/7 recorder; RTSP-over-WebRTC browser preview and multi-camera station
  orchestration are not implemented.
- The free demo host is CPU-only. Webhook and Telegram delivery are disabled
  unless their environment variables are set; delivery is best-effort with no
  retry queue.

## Data licensing

- **GSO-SOP / GSO-Net:** repository license is CC BY-NC 4.0; the client holds
  written commercial permission from the authors by email. Keep that email as
  governing evidence and confirm it covers commercial deployment, derivative
  weights and multi-site use. Attribution is required.
- **Public clamp add-on:** sources and licenses are tracked in
  [`DATA_SOURCES.md`](DATA_SOURCES.md). It is not part of the MVP and is kept
  as research material; client footage is required before its boxes can be trusted.
- No source is scraped where it is forbidden, and raw data/videos are never
  committed.

## Commands

| Task | Command |
| --- | --- |
| Environment check | `python scripts\check_env.py` |
| Tests | `pytest -q` |
| Build frontend | `cd frontend && npm run build` |
| Make demo fixture | `python scripts\make_demo_clip.py` |
| Run pipeline | `python scripts\run_video.py --video runs\demo\clip.mp4 --script runs\demo\detections.json --detector scripted --out runs\demo` |
| Dashboard | `streamlit run app\dashboard.py` |
| API | `uvicorn app.api:app --reload` |
| Config sanity | `python -c "from gopetrol.config import load_config;print(load_config()['inference'])"` |
