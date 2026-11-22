# Go Petroleum - SOP Violation Detection

Watches fuel-tanker unloading stations on video/CCTV and flags SOP violations
in real time: missing grounding clamp, tanker movement during transfer, no
deployed fire extinguisher, unattended transfer, and out-of-order procedure
steps. Output is an annotated video, a live dashboard, and an exportable
violation log with timestamps, screenshots, and confidence.

Status: **Phase 0 (setup) complete. Phase 1 (data) next.**

## The hard constraints on this machine

| | |
| --- | --- |
| OS / CPU | Windows 10 Pro, Intel i5-6300U, 2 cores |
| RAM | 7.9 GB |
| GPU | none (`torch 2.13.0+cpu`, CUDA unavailable) |
| Python | 3.13.5 system, 3.11 also installed |
| Disk | `E:` 5.6 GB free, `C:` 18.2 GB free |
| Already present | ffmpeg 9.0.2, yt-dlp 2026.10.26, opencv, fastapi, streamlit, torch CPU |

Consequences, accepted up front:

- **Training happens on Colab/Kaggle**, not here. A notebook is generated in
  Phase 3. This laptop trains nothing heavier than a sanity run.
- **Inference is CPU-only.** YOLO nano/small at 640-960 px, SAHI tiling only if
  small-object AP demands it. No FP16, no TensorRT.
- **Disk is the binding constraint.** GSO-SOP alone is ~20 GB+. Set
  `GOPETROL_DATA_ROOT` to an external drive before Phase 1. The repo stays
  small; data is never committed.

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

Data location is set in `.env` (gitignored): `GOPETROL_DATA_ROOT=E:\datasets`
(31 GB free after cleanup). Bulk dataset download does not work on this
network; use `notebooks/01_download_convert_colab.ipynb` on Colab.

Deep-learning extras (needed from Phase 3 onward, ~2.5 GB):

```powershell
pip install -r requirements-train.txt
```

## Phase plan

| Phase | Deliverable | Status |
| --- | --- | --- |
| 0 | Repo, git, configs, class list, env check, data-license register | **done** |
| 1 | Dataset download + frame harvesting, dedupe, unified classes, YOLO conversion, site-wise split, dataset report | in progress — pipeline + Colab converter built; bulk download pending a usable network |
| 2 | Model-assisted pre-labeling, CVAT/Label Studio export, rare-class focus | |
| 3 | Ultralytics training on Colab, `EXPERIMENTS.md` with real mAP and per-class AP | |
| 4 | `rules.yaml` engine, step state machine, temporal smoothing, sparse-site memory, pytest | **in progress** — engine, smoothing, step machine, sparse state, 13 tests green; detector/tracker feed pending |
| 5 | FastAPI + Streamlit dashboard, annotated playback, alerts, violation log, CSV export | |
| 6 | Held-out-site evaluation, violation-level precision/recall, failure cases | |
| 7 | Docker, compose, `.env`, README, demo script, limitations memo | |

Each phase ends with something that runs and a git commit.

## Layout

```
configs/        default.yaml, classes.yaml, rules.yaml  (all behaviour is config)
src/gopetrol/
  config.py     YAML loading, ${ENV} expansion, path resolution
  data/         download, frame extraction, dedupe, remap, YOLO export, split, report
  training/     train/eval wrappers (Colab-driven)
  inference/    detector, tracker, annotator, sparse-frame handling
  rules/        rules engine + SOP step state machine
  app/          FastAPI backend, Streamlit dashboard
scripts/        check_env.py and other entry points
tests/          pytest: config now; rules engine and conversions from Phase 4/1
notebooks/      01_download_convert_colab.ipynb (Phase 1), train_colab.ipynb (Phase 3)
data/           raw/ interim/ processed/  (gitignored)
models/ runs/ logs/                      (gitignored)
```

## Model strategy

No off-the-shelf model does this job. GSO-SOP's own best baseline (Relation-DETR-SwinL) reaches ~56% AP50 and fails on clamps. So:

1. **Fine-tune a pretrained YOLO** (n/s first) on GSO-SOP + commercially licensed extinguisher/PPE sets + client footage. Train on Colab/Kaggle; serve on CPU.
2. **Rules are the product.** The detector reports things; `rules.yaml` decides what is a violation. This is built and tested already (`src/gopetrol/rules/`).
3. **VLM second stage for the hard case**: clamp/hose connection is a relation the detector is weakest at. When geometry is ambiguous, an optional verifier can crop the coupling region and ask a vision model "is the clamp attached?". It is a hook, not a dependency: the product must work with the detector alone.
4. **Licensing gates shipping.** GSO-SOP is CC BY-NC. R&D is fine; a paid deployment needs author permission or a model trained on commercial sources plus client footage.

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

GSO-SOP is **CC BY-NC 4.0 - non-commercial**. This is flagged in
[`DATA_SOURCES.md`](DATA_SOURCES.md) with options. It is fine for R&D; a
commercial deployment needs permission from the authors or a model trained on
commercially usable sources plus client footage.

## Commands

| Task | Command |
| --- | --- |
| Environment check | `python scripts\check_env.py` |
| Tests | `pytest -q` |
| Config sanity | `python -c "from gopetrol.config import load_config;print(load_config()['inference'])"` |

`src/` is added to `sys.path` by `tests/conftest.py`; for ad-hoc scripts use
`$env:PYTHONPATH="src"` or install with `pip install -e .` (packaging lands in
Phase 7).
