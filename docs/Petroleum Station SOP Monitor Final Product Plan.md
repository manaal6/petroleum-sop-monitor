# Petroleum Station SOP Monitor: Final Product Plan

Version 2, 2026-11-22. Replaces the Petroleum Station SOP Monitor draft. Scope: a general product for any petroleum station.

## 1. What the product is

A camera-fed system that watches a petroleum station, works out which stage of the procedure is happening, raises an alarm when a defined safety rule is broken, and keeps an evidence log that a supervisor can audit. Supervisors mark each alert as correct or false, and that feedback is used to improve the models.

It is built as two automatic checks plus a human loop:

- **Tier 1, always on:** object detector, tracker and rules engine. Fast, runs on every frame on the GPU.
- **Tier 2, on demand:** a vision-language model (VLM) double-checks uncertain or open-ended cases, using questions built from the station's SOP text.
- **Tier 3, human:** a supervisor confirms or rejects alerts. Those answers become new training data.

## 2. What it will do

**Will**

- Take a video file, a folder of videos or an RTSP/HTTP stream and show the current procedure step.
- Raise an alarm for every enabled rule, with timestamp, rule id, severity, confidence and screenshot.
- Scan for open-ended violations: the VLM checks flagged frames, and periodic frames, against the station's SOP text and a growing safety rulebook, so it can flag hazards that have no dedicated detector.
- Add a new violation type at any time as a rule template plus an SOP question, with no detector retraining.
- Let each station choose which rules apply and where the zones are.
- Send alerts automatically to the station's supervisor or manager through the dashboard and webhook.
- Run the detector and VLM on GPU for fast inference.
- Report measured accuracy per rule on stations not used in training, and improve it from supervisor feedback.

**How the hard parts are handled**

- Tiny or hidden objects (grounding clamp, hose): targeted data, larger input size, tiling and a VLM crop check, tracked as the priority accuracy target.
- New stations: the onboarding in section 4 fits zones and thresholds to each camera.
- Accuracy: measured per rule, then raised over time with supervisor feedback and more footage.
- Privacy and escalation: the system tracks objects and positions rather than identities, alerts go to the station's supervisor, and a person decides on any report to outside authorities.

## 3. Modules and rules

The product is modular. A station switches on the modules and rules it needs. Every rule is a template in `configs/rules.yaml` with: id, condition, severity, sustain seconds, cooldown, optional VLM question, and an enabled flag per station.

### Module A: tanker unloading

| Rule id | Condition | How it is detected | Severity | Status |
| --- | --- | --- | --- | --- |
| grounding\_missing | unloading active AND no clamp connected | detector + VLM crop check | critical | v1, weakest rule |
| tanker\_moving\_while\_unloading | unloading active AND tanker moving | detector + tracker | critical | v1 |
| no\_extinguisher | unloading active AND no extinguisher deployed | detector | critical | v1 |
| unattended\_transfer | unloading active AND no person present for N seconds | detector | warning | v1 |
| step\_out\_of\_order | unloading active AND safety steps skipped | state machine | warning | v1 |
| restricted\_zone\_intrusion | person or vehicle inside the unloading zone during transfer | detector + zone geometry | critical | v1 |

### Module B: forecourt (pump area)

| Rule id | Condition | How it is detected | Severity | Status |
| --- | --- | --- | --- | --- |
| fire\_or\_smoke | flame or smoke visible | detector (fire/smoke classes) | critical | v1 |
| extinguisher\_missing | no extinguisher visible in the pump zone for N minutes | detector, presence over time | warning | v1 |
| smoking\_or\_open\_flame | person with cigarette or flame in the pump zone | person detector, then VLM crop check | critical | v1 beta |
| phone\_use\_at\_pump | person using a phone in the pump zone | person detector, then VLM crop check | warning | v1 beta |
| spill\_or\_leak | liquid pool near pump or tanker | VLM check | warning | v2 |
| nozzle\_unattended | nozzle out of holster with no person nearby | nozzle detector + person absence | warning | v2 |

If the SOP document of a station has a clause that is not in this list, it is added as a new rule template plus a VLM question, without retraining the detector.

## 4. Station onboarding (how it works at a new station)

A general product must work on stations it has never seen. Each new station goes through these steps:

1. Add the camera (file path or stream URL) and record its resolution and frame rate.
2. Draw zones on a still frame: unloading zone, pump zone, restricted zone.
3. Switch rules on or off and enter the station's SOP clauses for the VLM questions.
4. Run a 10 to 15 minute calibration clip of normal operation. Tune thresholds until false alarms are acceptable.
5. When footage and labels are available, fine-tune the detector for that station. This is optional but improves accuracy the most.

The result is one station config file (YAML) with site id, zones, enabled rules, thresholds and camera metadata.

## 5. Architecture

```
camera / video file / RTSP
  -> frame reader (sparse or continuous, zone crop)
  -> detector (YOLO-family, fine-tuned)
  -> tracker (ByteTrack): ids, tanker and vehicle motion
  -> observation builder: derived states + current step
  -> rules engine: smoothing, sustain time, per-station memory, rules.yaml
        | rule about to fire, low confidence, or open-ended rule
        v
     VLM verifier (SOP-based questions on frame or crop)
  -> alert store (SQLite + screenshots) -> FastAPI -> dashboard + webhook
  -> supervisor feedback (correct / false alarm) -> retraining queue
```

Derived states such as clamp\_connected, hose\_connected, unloading\_active, tanker\_moving, personnel\_present are computed from boxes, geometry and time. A box cannot say connected on its own.

Why the second check exists: published work shows a fine-tuned VLM raised precision on a 31-category hazard task from 0.495 to 0.856, and a three-pass VLM check on top of YOLO/SAM output gained about 12% precision. VLMs alone are weak on the order of actions over time, so the state machine and rules keep that job.

## 6. Models and compute

| Layer | Choice | Notes |
| --- | --- | --- |
| Detector | YOLO26s as primary candidate, YOLO11s as fallback | YOLO26 label assignment guarantees positive coverage for small objects, which suits clamps. Compare against one permissively licensed alternative (for example RF-DETR; verify license and accuracy). |
| Input size | 640 baseline, 960 if clamp AP needs it | Tiling (SAHI) only if the measured gain justifies the latency. |
| Tracker | ByteTrack | Stable ids, tanker movement. |
| Auto-label teacher | SAM 3 and YOLOE-26 | Pseudo-labels for rare small classes. Output is a head start, not ground truth. |
| VLM verifier | Qwen-VL family, 8B class, zero-shot first, QLoRA fine-tune only if needed | Needs a GPU to run. See hosting decision in section 13. |
| Step model | State machine first, small CNN later if needed | Avoids a second failure point. |
| Export | PyTorch to ONNX or TensorRT | GPU inference for the detector and VLM. |

### Compute budget

| Resource | Use |
| --- | --- |
| Kaggle and Colab GPUs (Kaggle: 2 GPUs, 30 hours per week) | Detector training, auto-labeling, VLM QLoRA. Sessions are time-limited, so these are for training, not for hosting the live product. |
| GPU server or cloud GPU, T4 class or better | Runs the detector, VLM verifier, API and dashboard for live monitoring. Size it to the number of cameras. |

Planning guess for one Kaggle week, to be replaced by measured numbers: up to 3 hours of short smoke-test runs on a 10 to 20 percent data subset, up to 15 hours on the main detector run, up to 8 hours on VLM fine-tuning or auto-labeling, and about 4 hours kept in reserve. Save a checkpoint every epoch so a run can resume after a session ends.

## 7. Data plan

| Source | Role | License | Shippable in a product | Status |
| --- | --- | --- | --- | --- |
| GSO-SOP / GSO-Net (50,325 images, 64 sites) | Tanker unloading detection and step labels | CC BY-NC 4.0 | No | Prototype and research only |
| Internet CCTV, dashcam and station footage (CC-licensed YouTube, public video datasets) | Main source of extra data: training, evaluation, auto-labeling | Per video, each one recorded | Only openly licensed videos | Phase 1 to 2 |
| Roboflow Universe fire extinguisher sets | Extinguisher class | CC BY 4.0 on the sets reviewed; check each | Yes with attribution, verify | Not started |
| Fire and smoke datasets | fire\_or\_smoke class | To be found and checked | Verify | Not started |
| Person, vehicle, truck sets (for example Open Images subset) | Geometry anchors, pretraining | Verify per source | Verify | Not started |
| Own recorded clips or a partner station | Final testing and commercial-clean training | Owned or agreed in writing | Yes | Optional, improves accuracy |
| Auto-labeled public or licensed video | Top-up for clamp, hose, nozzle | Depends on source | Depends | Phase 2 |
| Synthetic augmentation (night, rain, blur, compression) | Robustness | Inherits source | Inherits | Phase 3 |

**Rules for the data**

- One unified class list in `configs/classes.yaml`. Every source is remapped and nothing is silently dropped.
- Split by site or video, never by random frame. Remove near-duplicate frames (dHash).
- Keep `DATA_SOURCES.md` with URL, license and commercial status for every source. A model trained on non-commercial data is marked prototype only.
- Internet video is a main data source: collect many hours of CCTV, dashcam and station footage across many stations, auto-label it, and review the labels. For a shipped model prefer videos with a CC BY or similar open license, record each URL and license in DATA\_SOURCES.md, and check each site's terms before downloading.

**Minimum labeled boxes for usable accuracy**

| Class | Minimum | Why hard |
| --- | --- | --- |
| grounding\_clamp | 1,000 to 2,000 across lighting and angles | Tiny, often occluded. The GSO-SOP baseline reportedly fails this class. |
| discharge\_hose | 1,500 to 3,000 | Long, thin, partly hidden. |
| fire\_extinguisher | 1,000 or more | Appearance varies a lot. |
| person, tanker | 5,000 or more each | Easy classes used as anchors. |
| fire/smoke, nozzle | To be sized after a pilot | Not yet measured. |

If clamp data stays short, the grounding rule is labeled best effort and the VLM check is relied on more. It is never presented as solved.

## 8. Outputs and product features

| Output | Format | Content |
| --- | --- | --- |
| Annotated video | MP4 | Boxes, derived states, current step, alert banner |
| Alert log | CSV and JSONL | timestamp, station, rule id, severity, confidence, states snapshot, screenshot path, model version, VLM answer if used |
| Screenshots | JPEG | Frame at alert start, optional pre-roll |
| Dashboard | Streamlit | Live frame, step, states, active alerts, history, zone editor, feedback buttons |
| REST API | FastAPI | upload, start and stop stream, query alerts, export CSV |
| Webhook | HTTP POST | Email, SMS or Telegram bridge |
| Run summary | JSON | frames processed, latency, alerts per rule, uptime |

## 9. Evaluation and acceptance

**Protocol**

- Test only on sites and videos not used in training.
- Score at the violation level, not only detector mAP: true positives, false positives and false negatives per rule against human labels on sample clips.
- Include a no-violation control clip to measure false alarms per hour.
- Test the rules engine on GSO-SOP ground-truth states, without the detector, to measure the best accuracy the rules could reach. This separates rule errors from detector errors.
- For each VLM rule, build a labeled frame set (a few hundred frames, sized after a pilot) and report precision and recall with and without the VLM check.
- No number is reported unless it comes from a real run.

**Acceptance criteria (proposal, to agree early)**

| Metric | Target |
| --- | --- |
| Detector mAP50, held-out sites | 0.55 or higher overall, per-class numbers published |
| Violation precision per rule | 0.80 or higher on held-out clips |
| Violation recall per rule | 0.70 or higher, real value reported |
| False alarms | 2 per hour or fewer on a no-violation control clip |
| Alert delay, detector-only rules | 10 seconds or less from violation start |
| Alert delay, VLM-confirmed rules | 30 seconds or less, depends on VLM hardware |
| Detector latency | 0.1 s per frame or less on a T4-class GPU, measured |

Clamp and hose rules may miss these targets at first. If so, the report says which rules passed and which did not.

## 10. Build phases and gates

Effort is engineering time and a rough guess, not a calendar promise. Each gate is something you approve.

| Phase | Deliverable | Effort | Gate |
| --- | --- | --- | --- |
| 0 Thin demo | Pretrained detector for person, truck and extinguisher + existing rules engine + annotated video + CSV log + simple Streamlit page | 3 to 5 days | Runs end to end on one clip |
| 1 Data and license | Download, convert, dedupe, site split, dataset report, DATA\_SOURCES.md | 3 to 5 days | Dataset report reviewed, license path chosen |
| 2 Auto-label and review | Pseudo-labels from SAM 3 and YOLOE, cleaned in CVAT, focus on clamp, hose, nozzle, fire | 4 to 7 days | Label spot-check passed |
| 3 Detector training | Baseline s model, then improvements, experiments log with real metrics | 4 to 6 days | Metrics accepted, clamp weakness acknowledged |
| 4 Rules and zones | Tracker adapter, zone logic, Module B templates, threshold tuning | 2 to 3 days | Rules behave on sample clips |
| 5 VLM verifier | SOP question templates, zero-shot baseline, QLoRA only if zero-shot precision is too low | 5 to 8 days | VLM improves precision on the held-out frame set |
| 6 Product | FastAPI, dashboard, zone editor, feedback buttons, webhook | 4 to 6 days | Demo on a new video |
| 7 Evaluation | Held-out violation precision and recall, failure case list | 3 to 5 days | Report accepted |
| 8 Packaging | Docker, compose, README, demo script, limitations memo | 2 to 3 days | Handover |

## 11. Risks

| Risk | Impact | Mitigation |
| --- | --- | --- |
| Clamp and hose accuracy too low | Grounding rule unreliable | Targeted labels, larger input size, tiling, VLM crop check, honest reporting |
| Station differs from training sites | Accuracy drops | Onboarding calibration, per-station fine-tune, VLM less tied to site look |
| Night, rain, glare | Missed detections | Augmentation, station fine-tune |
| One camera cannot see clamp and hose | State gaps | Camera placement guidance, multi-camera fusion later |
| VLM too slow or wrong | Late or false alerts | Run only on flagged frames, require agreement with the detector before critical alerts |
| VLM overconfidence | Plausible but unsupported violation reports | Pass detector evidence to the VLM and require it to point to visible evidence |
| Non-commercial data | Cannot ship | Section 12 |
| Many cameras on one GPU | Dropped frames | Size the GPU to the camera count, sample frames, batch the detector |
| Pseudo-label noise | Bad metrics | Spot-check, second reviewer on rare classes |
| False alarms | Staff ignore alerts | Sustain times, cooldowns, feedback loop, per-station tuning |


## 12. Decisions still open

1. First module to build: tanker unloading (default, data and rules already exist) or forecourt first.
2. Commercial data path: ask the GSO-SOP authors for permission, or rebuild from commercial-safe sources.
3. VLM hosting: a local GPU machine, or a hosted API with approval.
4. Alert delivery: dashboard only, or email, SMS, Telegram.
5. Acceptance numbers: agree the table in section 9.
6. Optional: a pilot station or partner for final testing with real footage, including night and at least one real or staged violation.

## 13. What exists today

| Item | State |
| --- | --- |
| Repo, configs, class list, license register, environment check | Done, 24 tests |
| Frame extraction, dedupe, class remap, group split, YOLO export | Done, tested |
| Colab download and convert notebook | Done, not yet run on the full data |
| Rules engine, smoothing, step machine, sparse state | Done, 13 tests |
| Detector, tracker, annotator, API, dashboard | Not started |
| VLM verifier, zone editor, feedback loop | Not started |
| Training | Not started |
| Evaluation on real sites | Not started |

## 14. How to describe it

This is a working prototype that watches petroleum stations and raises alarms for a defined set of safety rules, with measured accuracy per rule on stations it was not trained on. It improves with each station that is calibrated and with each alert that a supervisor confirms or rejects. It targets every violation that can be written as a rule or SOP question, plus open-ended hazard scanning, and reports measured accuracy for each.

## 15. Sources

- GSO-SOP repository: https://github.com/yuxieHarrison/GSO-SOP
- MonitorVLM, VLM safety violation detection: https://arxiv.org/abs/2510.03666
- Construction safety VLM verification with YOLO and SAM: https://arxiv.org/pdf/2605.19869
- SAM 3 pseudo-labels for YOLO training: https://arxiv.org/abs/2605.25860
- YOLO26 and YOLOE-26: https://arxiv.org/pdf/2606.03748
- Petroleum product filling compliance with YOLO (J. Imaging 2026): https://www.ncbi.nlm.nih.gov/pmc/articles/PMC13514764/
- Roboflow SOP compliance monitoring: https://roboflow.com/ai/sop-compliance-monitoring
- ADLINK tanker unloading hazard prevention: https://www.adlinktech.com/en/AI\_Vision\_Case\_Tanker\_Truck\_Unloading\_Hazard\_Prevention
