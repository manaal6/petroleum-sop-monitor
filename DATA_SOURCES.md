# Data sources and licenses

Every dataset, video, or image source we use must be listed here before it is
downloaded. If a license forbids commercial use, it is flagged and the client
decides. We do not scrape sources whose terms forbid it.

Last reviewed: 2026-12-12.

## Status legend

- **OK-COMMERCIAL** - license permits commercial use, conditions noted.
- **NC-FLAG** - non-commercial only. Usable for R&D/prototype, not for a paid
  production service without a separate license from the authors.
- **VERIFY** - license is per-item or unclear; must be checked before use.
- **BLOCKED** - terms forbid scraping/download for this use.

## Primary benchmark

| Source | URL | License | Commercial use | Notes |
| --- | --- | --- | --- | --- |
| GSO-SOP (repo, docs, annotations) | https://github.com/yuxieHarrison/GSO-SOP | CC BY-NC 4.0 + **written permission** | **YES - WRITTEN PERMISSION** | 50,325 images, 64 stations, 321,432 boxes, 9 macro steps + 15 micro states, cross-site split. Client obtained written commercial permission from the authors by email. The repository license file is unchanged; keep the email as the governing evidence. |
| GSO-Net (dataset download) | https://ieee-dataport.org/documents/gso-net | inherits CC BY-NC 4.0 + **written permission** | **YES - WRITTEN PERMISSION** | Full set downloaded: 50,325 images / 50,325 labels / 2 COCO JSONs, 22.52 GB, at `data/raw/GSO-Net`. Same email permission as above. A working copy is in Google Drive at `gdrive:GSO-Net` for Colab training. |

### License status: resolved

- **Written permission received by email from the authors** (client holds it).
- The dataset's own `LICENSE_DATA.md` remains CC BY-NC 4.0; the email is a
  separate grant. Archive the email with the project and keep it available for
  the client's legal review.
- Confirm the email covers: commercial deployment, model training, derivative
  weights, and multi-site use. If any of those is not explicit, ask the authors
  to confirm in writing before shipping.
- Attribution is still required: cite GSO-SOP (Yu Xie, Bangshu Xiong) in the
  product documentation and the limitations memo.

Nothing in the code assumes GSO-SOP; sources are pluggable via
`configs/classes.yaml -> source_maps`.

## Object/entity sources

| Source | URL | License | Commercial use | Notes |
| --- | --- | --- | --- | --- |
| Open Images V7 | https://storage.googleapis.com/openimages/web/index.html | annotations CC BY 4.0; images per-image CC licenses | VERIFY per image | Candidate classes: Truck, Person, Helmet. Check class availability and each image's license before shipping. Useful for pretraining only. |
| COCO 2017 | https://cocodataset.org | annotations CC BY 4.0; images Flickr terms | VERIFY per image | Person/Truck pretraining only. Not a safety-domain dataset. |
| Roboflow Universe (fire extinguisher, gas station, PPE, tanker projects) | https://universe.roboflow.com | per-project (CC BY 4.0 / MIT / Public Domain / custom) | VERIFY each project | Must record the project slug + license here before download. Do not assume a Universe-wide license. |
| Kaggle datasets (fire extinguisher, PPE, fuel station CCTV) | https://www.kaggle.com/datasets | per-dataset | VERIFY each dataset | Many are CC0/CC BY 4.0; some are scraped and carry no clear rights. Reject unclear ones. |
| Pexels / Pixabay stock clips | https://www.pexels.com , https://pixabay.com | Pexels/Pixabay license | OK-COMMERCIAL | Good for tanker, hose, extinguisher, industrial scenes. No attribution required; no identifiable-person misuse. |
| MaJia Construction Site Dataset (MJCSD) | https://github.com/MaJia-Cons/MaJia-Construction-Site-Dataset | AGPL-3.0 | **VERIFY / BLOCKED** | 10,000 gas-station-renovation CCTV images, 10 classes (`worker`, `helmet`, `truck`, `tanker`, `motorcycle`, `excavator`, `elevator`, `crane`, `extinguisher`, `roadblock`). **Not downloaded.** AGPL-3.0 and unclear commercial data-use rights; classes do not cover tanker unloading SOP. Use only after written permission or a legal decision. |

## Downloaded media (qualitative testing only)

These clips are for pipeline/visual sanity checks, not detector training labels.
All are Pexels-licensed; see https://www.pexels.com/license/.

| Source / ID | Local file | Size | Notes |
| --- | --- | --- | --- |
| Pexels video `3695938` — https://www.pexels.com/video/back-view-of-a-tanker-truck-3695938/ | `data/external/videos/pexels/pexels_3695938_tanker_at_station.mp4` | 5.05 MB | Tanker parked at a station with a worker visible. |
| Pexels video `39102373` — https://www.pexels.com/video/pumping-gas-at-a-new-zealand-petrol-station-39102373/ | `data/external/videos/pexels/pexels_39102373_pumping_gas_nz.mp4` | 7.21 MB | Close-up fuel pump / refuelling. |
| Pexels video `4092537` — https://www.pexels.com/video/fuel-pumps-in-a-self-service-gasoline-station-4092537/ | `data/external/videos/pexels/pexels_4092537_self_service_pumps.mp4` | 2.81 MB | Self-service pumps and gloves. |
| Pexels video `3978624` — https://www.pexels.com/video/refill-and-filling-oil-gas-fuel-at-gas-station-3978624/ | `data/external/videos/pexels/pexels_3978624_refill_station.mp4` | 12.19 MB | Refuelling activity at a station. |
| Pexels video `35355552` — https://www.pexels.com/video/yellow-tanker-truck-on-rainy-urban-street-35355552/ | `data/external/videos/pexels/pexels_35355552_tanker_rain.mp4` | 4.34 MB | Tanker in rain; useful for weather/blur checks. |

Pexels license: free for commercial use, no attribution required, but do not
misuse identifiable people or imply endorsement. Source pages verified
2026-11-27.

## DVIDS grounding-clamp media (public domain, qualitative testing only)

Used to test the on-demand VLM verifier and the grounding rule. These are not
detector-training sources and are not Petroleum Station SOP Monitor sites.

| Source / ID | URL | License | Commercial use | Local file | Notes |
| --- | --- | --- | --- | --- | --- |
| DVIDS image `6609645`, "Airmen upload LOX for Hawgsmoke 2021 [Image 8 of 8]" | https://www.dvidshub.net/image/6609645/airmen-upload-lox-hawgsmoke-2021 | Public domain (U.S. Air Force photo by SrA Hayden Legg) | OK-COMMERCIAL with DVIDS restrictions; do not imply DoD endorsement | `C:\Users\HP\AppData\Local\Temp\opencode\dvid_6609645_2000.jpg` (2000px wide, 424,603 bytes; original 6000x4000) | Close-up of a grounding clamp being removed from a LOX cart. Not a fuel tanker; use as a clear clamp reference. VLM probe: `disconnected` 0.90 in 2.42 s. |
| DVIDS video `901375`, "Loading Procedures on an MK970 Semi-Trailer Refueler" | https://www.dvidshub.net/video/901375/loading-procedures-mk970-semi-trailer-refueler | Public domain (U.S. Marine Corps video by Cpl. Josiah Johnson) | OK-COMMERCIAL with DVIDS restrictions; do not imply DoD endorsement | `C:\Users\HP\AppData\Local\Temp\opencode\dvids_901375_grounding_0030_0320.mp4` (00:30-03:20 segment, 1080p30, 136.12 MB) | Real MK970 refueler grounding/bonding procedure. The full video is 12:50, 608,758,278 bytes. Frames at `C:\Users\HP\AppData\Local\Temp\opencode\vlm_grounding\`. VLM probe: connected clamp at 03:07.5 -> `connected` 0.95; hanging clamps at 01:30 -> `unclear` 0.50. |

DVIDS content is public domain unless the item page says otherwise; the page
also imposes attribution/endorsement restrictions. Source pages verified
2026-12-07. The local copies are temporary because the project drive is full.

## Regulatory sources

Regulations are requirement evidence for `configs/rules.yaml`, not training data.
They are stored under `data/external/regulations/`. **This is not legal advice.**
Status is deliberately conservative until provenance and current legal effect are
confirmed.

| Source | Local file | License / status | Commercial use | Notes |
| --- | --- | --- | --- | --- |
| OGRA Technical Standards for Retail Outlets, 2009 | `OGRA_Technical_Standards_Retail_Outlets_2009.pdf` / `.txt` | public regulatory standard; **VERIFY current version** | reference use | 51 pages; text extracted. Covers retail forecourt fire control, extinguishers, signs, attendant supervision, unattended self-service. Chapter 18 excludes bulk plants/terminals, so use for Module B forecourt, not tanker unloading. |
| Pakistan Petroleum Rules, 1937 (secondary copy) | `Pakistan_Petroleum_Rules_1937_secondary.pdf` / `.txt` | secondary legal-repository copy; **VERIFY official text** | reference use | 76 pages; text extracted; marked “as amended upto 31-12-1989”; not the current official gazette. Contains Form Q vehicle-licence conditions and rule 73 unloading precautions. |
| Pakistan Petroleum Rules, 2025 draft | `Pakistan_Petroleum_Rules_2025_draft.pdf` / `.txt` | **DRAFT**; not final law | reference use | Text extracted. Rules 69–81 cover tanker extinguishers, attendance, earthing/bonding, engine stop/battery isolation, wheel securing, hose selection, night unloading, and fire/smoking. Do not present as current law. |
| Pakistan Petroleum Rules, 2026 revised | `Pakistan_Petroleum_Rules_2026_revised.pdf` | official-gazette candidate; **VERIFY / OCR pending** | reference use | 102 pages; scanned, no extractable text. OCR and legal-effect check required before relying on clause numbers. |
| Pakistan Oil Rules, 2016 | `Pakistan_Oil_Rules_2016.pdf` | **VERIFY / OCR pending** | reference use | PDF on file; extracted text is empty/insufficient. OCR required. |
| Pakistan Petroleum and Carbide Manual | `Pakistan_Petroleum_and_Carbide_Manual.pdf` | **VERIFY / OCR pending** | reference use | 196 pages; scanned, no extractable text. OCR required. |

Exact download URLs for the regulatory PDFs were not captured in the first pass.
Record them before redistribution or external citation. The 2025 draft is not a
substitute for the final gazette; the 1937 secondary copy is not an official
current-law source.

## Video / camera sources

| Source | URL | License | Commercial use | Notes |
| --- | --- | --- | --- | --- |
| Petroleum Station SOP Monitor station CCTV | client-provided | client-owned | OK-COMMERCIAL | Preferred source: real sites, real cameras, real SOP. Needed for Phase 6 held-out site evaluation. |
| YouTube / public CCTV footage | various | platform ToS + uploader rights | **CLIENT-AUTHORIZED (asserted)** | Client stated they hold the rights for the downloaded YouTube clips and told us not to gate research on permissions. Keep these as research/evaluation candidates, not redistribution assets. Do not ship raw clips to third parties. |
| Public YouTube footage without client authorization | various | platform ToS + uploader rights | **BLOCKED by default** | Do not download or use unless the client confirms rights in writing or the item's license explicitly permits the intended use. |

### External video candidate assessment (2026-12-08)

Client asserts rights to these YouTube downloads. They are research and
qualitative-evaluation candidates, not detector-training labels. Local root:
`C:\Users\HP\gopetrol_data\external\youtube\`. Verdicts reflect what was actually
inspected in the downloaded frames.

| ID / source | URL | Local sample | Format | What it shows | Verdict |
| --- | --- | --- | --- | --- | --- |
| `L5TqbwKknqM` | https://www.youtube.com/watch?v=L5TqbwKknqM | `samples\L5TqbwKknqM.webm`; `samples\L5_start_1080.mp4` | 1080p source, 3:33 | Fixed static view of a Costco fuel delivery: tanker arrival, worker at tank pad, hose connection, delivery, departure. | **BEST FIXED-CAMERA FULL CYCLE.** No CCTV overlay; no clear clamp close-up; no event labels. Full 3:33 run: detector saw only staff/tanker, no hose/clamp, 0 alerts. |
| `fv4iggy2_WE` | https://www.youtube.com/watch?v=fv4iggy2_WE | `samples\fv4iggy2_WE.webm` | 1920x1072, 1:15 | True petrol-bunk CCTV: fixed camera, timestamp, tanker at unloading point, worker moving around. | **PARTIAL FIXED CCTV.** Portrait crop, low detail, short; detector found only extinguisher, no tanker/person/hose/clamp; 0 alerts. |
| `G3AlK6cPVdM` | https://www.youtube.com/watch?v=G3AlK6cPVdM | `G3AlK6cPVdM_*` | 1280x720, 7:35 | Petroleum Station SOP Monitor-branded station and decantation SOP; tanker, staff, cones, extinguisher, hose, numbered steps. | **SOP REFERENCE.** Handheld, not CCTV; no clear grounding-clamp close-up. |
| `ZKsiFaQfPmU` | https://www.youtube.com/watch?v=ZKsiFaQfPmU | `samples\ZKsiFaQfPmU.webm` | 480p, 7:45 | HP petrol pump in Delhi; full transfer from tanker to underground tank; hose, manifold, extinguisher, staff. | **PROCESS REFERENCE.** Handheld; useful for hose/underground-tank classes and step order. |
| `y0DWhCepsYU` | https://www.youtube.com/watch?v=y0DWhCepsYU | `samples\y0DWhCepsYU.webm` | 480p, 11:16 | Duncan Oil DOT 406 loading/unloading training; close-ups of grounding cord, API connections, drop elbow, hose. | **PROCEDURE/CLOSE-UP REFERENCE.** Terminal loading plus station drop; professional, not CCTV. |
| `rUvLN0cxOdg` | https://www.youtube.com/watch?v=rUvLN0cxOdg | not downloaded | 1080p, 13:31 | OPW DOT 406 loading/unloading; explicit grounding-cord connection, vapor hose, product hose, station drop. | **PROCEDURE/CLOSE-UP REFERENCE.** Exact sequence; not a fixed station camera. |
| `07BUAJHLH7s` | https://www.youtube.com/watch?v=07BUAJHLH7s | `samples\07BUAJHLH7s.webm` | 480p, 4:43 | Fixed CCTV views at a Karnataka petrol pump; forecourt, dispenser area, tanker-area monitoring mentioned. | **CAMERA-ANGLE REFERENCE.** No tanker unloading cycle. |
| `vFQXDRRm9ws` | https://www.youtube.com/watch?v=vFQXDRRm9ws | `samples\vFQXDRRm9ws.webm` | 480p, 7:44 | Fixed Hikvision views at an Indian Oil petrol pump; tanker parked, forecourt and monitor views. | **CAMERA-ANGLE REFERENCE.** No full unloading cycle. |
| `bDv3MIJOdNA` | https://www.youtube.com/watch?v=bDv3MIJOdNA | `samples\bDv3MIJOdNA.webm` | 480p, 1:33 | Onboard fixed 4-camera MDVR recording of an offloading meter, hose area, and vehicle views. | **ONBOARD REFERENCE.** Not a station camera; useful for hose/meter examples. |
| `CJtLlpixWGU` | https://www.youtube.com/watch?v=CJtLlpixWGU | `samples\CJtLlpixWGU.webm` | 480p, 1:29 | South Africa diesel-depot monitoring center; a few seconds of fixed CCTV showing a tanker at a rack. | **REJECT FOR CYCLES.** Mostly talking head; not enough usable footage. |
| `wNTQXuWn6Qw` | https://www.youtube.com/watch?v=wNTQXuWn6Qw | `samples\wNTQXuWn6Qw.webm` | 480p, 4:32 | Gas-station security-camera explainer; one fixed night forecourt view; no tanker unloading. | **REJECT.** Camera-selection content, not station operation. |
| `aCSf72wj878` | https://www.youtube.com/watch?v=aCSf72wj878 | thumbnail only | 1080p, 1:45 | Camera-system product render of a fuel tanker. | **REJECT.** Product animation, not real footage. |
| `FbRSrehrMiA` | https://www.youtube.com/watch?v=FbRSrehrMiA | thumbnail only | 1080p, 1:32 | Gravity bleeding of a tanker; product hose and flow. | **HOSE/FLOW REFERENCE.** No station camera or clamp. |
| `t_j4kTAlHWM`, `WED8jOeVY6E`, `FgPZnxXe0uw` | https://www.youtube.com/watch?v=t_j4kTAlHWM ; https://www.youtube.com/watch?v=WED8jOeVY6E ; https://www.youtube.com/watch?v=FgPZnxXe0uw | not downloaded | CCTV clips | Diesel spill, tanker blast, and spill incident CCTV. | **NEGATIVE/EVENT REFERENCE.** Useful for fire/spill hard negatives; no full compliant cycle. |

**Research conclusion:** no public fixed-camera, multi-cycle, event-labeled
tanker-unloading dataset was found. `L5TqbwKknqM` is a fixed static camera and
the best fixed-camera full cycle; `fv4iggy2_WE` is true CCTV but short and
low-detail. Both were run through the detector: neither produced an unloading
alert, and neither yielded hose/clamp detections. Public fixed-camera full cycles
remain rare. Client site CCTV with event labels is still required for training
and held-out evaluation.

### Pilot and close-up collection (2026-12-12)

Client asserts rights to these YouTube downloads. Local root:
`C:\Users\HP\gopetrol_data\external\youtube\`. These are real pumping-site
references and clamp close-ups, not fixed-camera multi-cycle CCTV. None has
event-level labels; do not use them to claim violation precision/recall.

| ID / source | URL | Local file | Format | What it shows | Verdict |
| --- | --- | --- | --- | --- | --- |
| `uVJsFmy-lkE` | https://www.youtube.com/watch?v=uVJsFmy-lkE | `pilot_collection\uVJsFmy-lkE_720.mp4` | 1280x720, 50 fps, 6:33 | Nayara Energy retail outlet; real tanker unloading, attendant, hose, manifold, decantation, buckets, paperwork, close handling of an orange sampling kit and sample can. | **BEST REAL PILOT (one cycle).** Handheld/edited; no fixed camera; **no grounding-clamp close-up**; the orange object is a sampling kit, not a clamp. |
| `ijlsU6PrGHE` | https://www.youtube.com/watch?v=ijlsU6PrGHE | `pilot_collection\ijlsU6PrGHE_720.mp4` | 1280x720, 30 fps, 6:51 | Bharat Petroleum tanker; real unloading, hose connection, manifold close-up, product draining, staff. | **REAL PILOT (one cycle).** Handheld/vlog; no clear grounding clamp; no labels. |
| `Suko8TCkZUQ` | https://www.youtube.com/watch?v=Suko8TCkZUQ | `pilot_collection\Suko8TCkZUQ_720.mp4` | 640x360, 30 fps, 5:05 | IndianOil tanker delivery; top-hatch dipping, sample, extinguisher, paperwork, hose/ground area. | **REAL PILOT (one cycle, 360p).** Edited documentary; low resolution; no continuous clamp view. |
| `QD1DX8FXgSg` | https://www.youtube.com/watch?v=QD1DX8FXgSg | `pilot_collection\QD1DX8FXgSg_720.mp4` | 640x360, 24 fps, 11:29 | Nayara animated safety induction; SOP order, hazards, grounding/bonding explainer. | **SOP REFERENCE ONLY.** Animation; do not use its frames as real detector training data. |
| `ZKsiFaQfPmU` | https://www.youtube.com/watch?v=ZKsiFaQfPmU | `samples\ZKsiFaQfPmU.webm` | 640x360, 25 fps, 7:44 | HPCL Delhi full tanker-to-underground-tank transfer; grounding reel/indicator visible, hose, manifold, extinguisher, staff. | **PROCESS REFERENCE.** Real single cycle; good grounding-reel view; no fixed CCTV. |
| `BZ1JP2c6O70` | https://www.youtube.com/watch?v=BZ1JP2c6O70 | `clamp_collection\BZ1JP2c6O70.mp4` | 854x480, 30 fps, 1:10 | 3D animation of bonding/grounding clamp and tanker fire hazard. | **EXPLANATORY ONLY.** Not real footage; not training data. |
| `8A3CQu0k6zw` | https://www.youtube.com/watch?v=8A3CQu0k6zw | `clamp_collection\8A3CQu0k6zw.mp4` | 1280x720, 29.97 fps, ~0:44 | Real close-up of grounding clamp, cable, and grounding tester; tanker coupling nearby. | **CLAMP-APPEARANCE REFERENCE.** Different product; useful close-up examples, not pump SOP. |
| `pYKMgdrZcpQ` | https://www.youtube.com/watch?v=pYKMgdrZcpQ | `clamp_collection\pYKMgdrZcpQ.mp4` | 1280x720, 25 fps, 3:12 | Newson Gale Earth-Rite RTR grounding system; tanker, clamp, indicator, installation scenes. | **CLAMP/SYSTEM REFERENCE.** Mostly product/installation; not pump SOP. |
| `H-k_c2lwqow` | https://www.youtube.com/watch?v=H-k_c2lwqow | `clamp_collection\H-k_c2lwqow.mp4` | 1280x714, 30 fps, 4:31 | GYANSUBAH static-grounding explainer; real tanker grounding clamp/indicator shots, hazard demos. | **CLAMP/EDUCATION REFERENCE.** Mostly explainer; real clamp shots are useful reference. |
| `A-2MOoFMMLk` | https://www.youtube.com/watch?v=A-2MOoFMMLk | `pilot_collection\A-2MOoFMMLk_360.mp4` | 640x360, 7:44 | Same HPCL Delhi transfer as `ZKsiFaQfPmU`; grounding reel/indicator, hose, manifold, extinguisher, staff. | **DUPLICATE of `ZKsiFaQfPmU`.** Do not double-count. |
| `IR2Ft28h5wY` | https://www.youtube.com/watch?v=IR2Ft28h5wY | `pilot_collection\IR2Ft28h5wY.mp4` | 400x220, 2:51 | IndianOil safety film with reconstructed incidents; hose/manifold close-ups, fire, “VIOLATION 6”. | **NEGATIVE/EVENT REFERENCE.** Not real CCTV; no pump-mounted clamp connection; too low-res for training. |
| `e0PnQOZp9h4` | https://www.youtube.com/watch?v=e0PnQOZp9h4 | `pilot_collection\e0PnQOZp9h4_360.mp4` | 640x360, 1:43 | Truck-driving game/simulator footage; no real pump or clamp. | **REJECT.** Not real footage. |

**Pilot conclusion:** four real single-cycle pump videos are now on disk
(`uVJsFmy-lkE`, `ijlsU6PrGHE`, `Suko8TCkZUQ`, `ZKsiFaQfPmU`). **No real
pump-mounted grounding-clamp close-up was found in them.** `ZKsiFaQfPmU` shows a
grounding reel/indicator; the real clamp close-ups are product/educational
(`8A3CQu0k6zw`, `H-k_c2lwqow`) and DVIDS, not an Indian retail outlet. This is
enough for frame/domain inspection and manual labels, not for multi-cycle
event-level precision/recall or a reliable clamp model. A real fixed camera and a
close-up clamp shot at a client site are still needed.

Targeted clamp searches on 2026-12-12 (`tanker grounding clamp petrol pump`,
`tanker earthing clamp connection`, `fuel tanker static grounding clamp close up`)
returned product demos, explainers, a truck simulator (`e0PnQOZp9h4`), and
reconstructed safety films (`IR2Ft28h5wY`). None showed a real pump-mounted
grounding clamp being connected during an actual retail-outlet unload.

### Non-YouTube web search (2026-12-12)

Client asked for non-YouTube sites/search databases. Local root:
`C:\Users\HP\gopetrol_data\external\web_collection\`.

| Source | URL | Local file | Format | What it shows | Verdict |
| --- | --- | --- | --- | --- | --- |
| MDG Services (decantation) | https://mdgservices.in/videos/decantation?lang=en | `mdg_decantation_en_high.mp4` | 720x1280, 30 fps, 52.3 s, 1,477,176 B | Animated SOP explainer; "the crocodile clip and the fencing chain both go on"; dip/sample/papers order. | **SOP REFERENCE ONLY.** 2D motion graphics, not real footage; do not use frames as detector training data. |
| MDG Services (earthing/bonding) | https://mdgservices.in/petrol-pump/safety/earthing-and-bonding/ | page only | — | Petroleum Rules 2002: rule 108 earthing <=10 ohm (4 ohm electrical), bonding cable >=5 m, chassis bonded before transfer (Form XI cond. 4, 8); rules 127/128. | **RULES REFERENCE.** Page content, no video. |
| Pexels #3695938 | https://www.pexels.com/download/video/3695938/ | `pexels_3695938_tanker_worker.mp4` | 1920x1080, 24 fps, 12.0 s, 5,050,398 B | Worker walks past tanker rear; no hose/clamp operation. | **REJECT.** Generic stock, no SOP content. |

### Pakistan sources (2026-12-12)

| Source | URL | Local file | Format | What it shows | Verdict |
| --- | --- | --- | --- | --- | --- |
| PSO HSE video library | https://www.psopk.com/en/sustainability/hse/hse-library/hse-videos | thumbnails only | Vimeo embeds | 25 videos incl. `Logistics` (958 s) and `HSE video 1-11`; thumbnails show a PSO tanker at a gantry, hose reels/loading arms, and staff at valves. | **POTENTIALLY USEFUL, GATED.** Vimeo playback returns HTTP 401 (login/domain-locked); yt-dlp cannot fetch without a logged-in session. Thumbnails saved to `web_collection\contact_sheets\pso_hse_thumbs_sheet.jpg`. |
| Fossil Pakistan product-handling | https://fossilpk.com/wp-content/uploads/2023/08/Product-Handling-11-Dec2019-1.pdf | page only | PDF | Pakistan terminal/decantation procedure: seals, dips, water check, 20-30 min settle, static/earthing precautions, extinguisher placement, driver/supervisor presence. | **RULES REFERENCE.** No video. |
| PSO LinkedIn decantation post | https://www.linkedin.com/posts/abdul-mannan-khan_supervision-during-tank-lorry-decantation-activity-7221895940742258689-bC3v | page only | — | Photos/text of PSO service-station decantation supervision (dip, density, earthing wire). | **CONTEXT ONLY.** No downloadable video. |

### More non-YouTube finds (2026-12-12, second pass)

| Source | URL | Local file | Format | What it shows | Verdict |
| --- | --- | --- | --- | --- | --- |
| Univ. of Malaya, Bottom Loading of Tanker | https://spm.um.edu.my/wp-content/uploads/2022/06/Bottom-Loading-of-Tanker.mp4 | `malaya_bottom_loading.mp4` | 1280x720, 24 fps, 53.5 s, 8,624,290 B | Real tanker bottom loading at a gantry. Labels/tight shots of vapour hose, **ground monitor**, fuel hose, loading arms; animated process diagram. | **GOLD (loading-side).** Not retail unloading, but real close-up grounding/hose hardware. Direct MP4, no gate. |
| PSO HSE Vimeo library | https://www.psopk.com/en/sustainability/hse/hse-library/hse-videos | thumbnails only | Vimeo | 25 videos incl. `Logistics` (958 s) and `HSE video 1-11`; PSO tanker, gantry, hoses/loading arms, staff. | **GATED.** IDs listed below for manual download. |
| Greenergy "Behind the scenes: safe loading of a fuel tanker" | https://www.facebook.com/info.pprd/videos/fuel-bowser-handling-process/901944123672407/ | `pprd_fuel_bowser_901944123672407.mp4` | 1280x720, 25 fps, 138.8 s, VP9/AAC, 14,396,830 B | Real UK terminal loading: tanker at gantry, driver at control panel, loading arms + hoses, hi-vis staff operating valves, ACCULOAD grounding/monitoring system. (PPRD page shared the Greenergy clip; it is not Pakistan footage.) | **GOLD (loading-side).** Real close-ups of loading arms, hoses, panel; yt-dlp on public Facebook works. Contact sheet: `contact_sheets\pprd_fuel_bowser_sheet.jpg`. |
| Petrobras DOM discharge | https://brseguro.br-petrobras.com.br/wcm/connect/LIB_PortalConteudo/Home/Canal+de+Negocios/Revendedores+e+Franqueados/Descarga+operada+pelo+motorista/ | none | embedded video | Driver-operated discharge (DOM) at a station. | **GATED/PAGE 403.** Try in browser; Brazil, unloading-side candidate. |
| G1 Brasília tanker discharge | https://g1.globo.com/df/distrito-federal/noticia/g1-mostra-caminhao-tanque-escoltado-ate-posto-de-combustivel-veja-video.ghtml | none | news video | Tanker discharging 15,000 L at a station (30 min in report). | **NEWS VIDEO.** Direct MP4 token expired; try browser. |

PSO Vimeo IDs (manual download): `148337431` Logistics 958 s; `149251556` HSE 1 178 s; `149251560` HSE 2 250 s; `149251561` HSE 3 230 s; `149842096` HSE 4 165 s; `149251562` HSE 5 306 s; `149251565` HSE 6 189 s; `149251566` HSE 7 114 s; `149251567` HSE 8 224 s; `149251568` HSE 9 130 s; `149251559` HSE 10 115 s; `149842095` HSE 11 217 s; `148211897` Induction 647 s. Base URL: `https://vimeo.com/<id>`.

**Non-YouTube conclusion:** no real pump-mounted grounding-clamp footage found
from non-YouTube sources yet. MDG adds a real rule detail (fencing chain as well
as the crocodile clip) but its videos are animated. Pexels is generic stock.
Access failures blocked several targets: BPCL video gallery (CloudFront 403),
HPCL video gallery (Cloudflare 403), Wikimedia Commons API (TLS reset), Bhaskar
(connection reset), Dailymotion search (irrelevant), Internet Archive
(irrelevant), Facebook Nayara training video (removed/unavailable). Download
methods that work: `https://www.pexels.com/download/video/<id>/`; direct MDG
`/videos/media/<slug>/high.<hash>.mp4`; yt-dlp on public Facebook video
(worked for the Greenergy/PPRD clip). yt-dlp still fails on Pexels and Vimeo.

## Client-authorized public-data pass (2026-12-18)

Client asserted permission for the public sources listed below. All YouTube
downloads remain research/pre-label candidates until per-source rights are
archived; do not redistribute raw clips. Local output root:
`C:\Users\HP\gopetrol_data\external\public_pass` (videos 117.7 MB, frames
260.4 MB; kept outside the repo).

New public video IDs downloaded via yt-dlp (480p or lower):
`oKvK8p9ZHRc`, `Bd5NHHfoxpk`, `fL1Daxxlfp8`, `KBx4Hjji3LE`, `c0taO3BqtEs`,
`CG55RTvcjXs`, `db-aGM-95xM`, `bGkSIlhST14`, `Me3zziX6lx0`; partial/fallback
files `6GPixDDL2VE.f605.mp4`, `TgOceVirw0Q.f605.mp4`. Download failed:
`cWDunTDOEX8`, `TgOceVirw0Q` normal format (later partial), `6GPixDDL2VE`
normal format (later partial). The first five are clamp/grounding product or
awareness videos; the rest add tanker/unloading context. None is a fixed-camera
retail unloading cycle with verified event labels.

Roboflow Universe / Kaggle check: no usable event-labelled public clamp/hose
dataset found. `gs` (123 images, `tanker connection`) and `Tanker-Truck
Detection` (450 images, CC BY 4.0, tanker only) are sparse; `Fuel Filler (Wire
Clamp Full)` is automotive, not tanker grounding. The Scientific Reports SOU
dataset (900 images / 150 sequences with grounding clamps) is confidential,
non-commercial, available only on request from the authors.

Harvest script: `scripts/harvest_public_pass.py`. It processed **51 video
files** (40 existing + 11 new) into **4,691 deduplicated frames** at ~1 frame/s
(cap 180 frames/video; dHash distance <=3 dedupe is within-video only).
Manifests: `data/public_pass_manifest.json` (3,703 frames / 40 videos) and
`data/public_pass_new_manifest.json` (988 frames / 11 videos).

VLM pre-label sample (`data/public_pass_vlm_samples.json`): 8 full-frame probes
on clamp clips gave 7 `unclear` and 1 `disconnected` (0.95, `fL1Daxxlfp8` at
16.0 s). Finding: whole frames are too wide for reliable clamp pre-labelling;
crop/ROI pre-labelling is needed, and manual boxes for `clamp_not_connected`,
`discharge_disconnected` and event outcomes are still absent.

Label-batch builder: `scripts/make_public_label_batch.py`. On 276 stratified
frames from 23 clamp/unloading videos (12/video, 640 px, conf 0.05):
`person` 150 detections and `tanker` 42; **zero `clamp_*` and zero
`discharge_*` detections**. Output at
`C:\Users\HP\gopetrol_data\external\public_pass\label_batch`:
`label_studio_tasks.json` (276 tasks, tanker/person pre-annotations only),
`yolo_prelabels/*.txt`, `crops/` (empty), `summary.json`. This confirms the
current model cannot bootstrap the rare classes from public frames; those boxes
must be drawn manually before fine-tuning. Summary copied to
`data/public_pass_label_batch_summary.json`.

Draft rare-class boxes (2026-12-18): visually reviewed 23 contact sheets and
wrote 11 approximate boxes in `data/public_pass_draft_labels.json` — 6
`clamp_not_connected` (`fL1Daxxlfp8` 5 held-hand frames, `8A3CQu0k6zw` 1) and 5
`clamp_connected` (`oKvK8p9ZHRc` 4 rail/flat-bar frames, `Bd5NHHfoxpk` 1
close-up clamp frame). One ambiguous `oKvK8p9ZHRc` frame was dropped and two
`fL1Daxxlfp8` boxes were shifted left after checking the crop sheet.
Outputs: `public_pass\draft_rare_labels\crops`, `yolo_draft`, `draft_labels.json`,
`draft_crops_sheet.jpg`; `scripts/save_public_draft_labels.py`. **Status:
visually checked grid-estimated boxes; manual review still advised before
trusting localization.** Merged into 8-class add-on
`data/processed/public_clamp_addon` (11 images, 5 connected / 6 not connected,
`manifest.json`); `scripts/merge_public_clamp_addon.py` creates it and
`scripts/train_best_first.py --extra-yolo data/processed/public_clamp_addon`
includes it in train only. No `discharge_*` boxes added from public footage yet
(CG55/Me3zzi show fixed loading pipes/workers, not a clean hose-connection box).

## Additional public clamp pass (2026-12-18, second batch)

Client asserted permission for public sources; these clips are local
research/pre-label candidates only until source rights are archived. Do not
redistribute raw clips. Local root:
`C:\Users\HP\gopetrol_data\external\public_pass_more`.

| Source | URL | What it contributes | License / caveat |
|---|---|---|---|
| YouTube `xgHakqV_rkc` | https://www.youtube.com/watch?v=xgHakqV_rkc | Close-up silver grounding clamp held in hand over open red toolbox; 7 approximate `clamp_not_connected` boxes | Standard YouTube terms; original license not stated; client-authorized download only; not redistributable |
| YouTube `sGADb8XpCCw` | https://www.youtube.com/watch?v=sGADb8XpCCw | Static grounding-clamp product catalogue images; 4 approximate `clamp_not_connected` boxes at 5.28 s | Standard YouTube terms; original license not stated; product images create a domain gap; not redistributable |
| YouTube `NNShKCHUEv4` | https://www.youtube.com/watch?v=NNShKCHUEv4 | Marketing slide with clamp attached to red tanker edge; 1 approximate `clamp_connected` box at 10.0 s | Standard YouTube terms; original license not stated; marketing-photo domain gap; not redistributable |

- Harvest: 3 videos / 40 deduplicated frames, manifest
  `C:\Users\HP\gopetrol_data\external\public_pass_more\manifest.json`.
- Labels: `data/public_pass_more_draft_labels.json` (12 rows: 11
  `clamp_not_connected`, 1 `clamp_connected`), visually checked against 10%
  grid previews but not pixel-precise.
- Add-on: `data/processed/public_clamp_addon_more` (12 image rows; the
  four-box product frame is duplicated once per box). Combined with
  `public_clamp_addon`: 23 image rows (17 not connected / 6 connected).
- Failed downloads not retried: `OzwVSelZSCw`, `zq06ukNg194` (unavailable),
  `KkMBnm3rz8E` (403), `LO_A4fxbB8Y` (timeout, partial deleted).

## Candidate external dataset assessment (2026-12-18)

Evaluated before download per compliance rule 1. None of these datasets has
been downloaded into `data/raw/`.

| Source | Scale & classes | Mapping to `classes_v4.yaml` (0-7) | License / commercial status | Verdict |
|---|---|---|---|---|
| Suail `all` | 12,344 images, 18 classes, ~4.1 GB | Exact class list and clamp/hose granularity require per-class audit before remapping | **VERIFY** (license not yet confirmed on source page) | Hold pending license verification and class-map check |
| Roboflow Universe `pole-xbhlo/gs-yfoaq` | 123 images, 8 classes (`person`, `fire extinguisher`, `fuel truck`, `tanker connection`, `loading hose`, `dipstick`, `safety cone`, etc.) | Partial coarse overlap (`person`, `tanker`, `extinguisher_*`, `discharge_connected`); `tanker connection` / `loading hose` need visual check to confirm whether clamp state is annotated | **VERIFY** (check project page CC BY 4.0 / custom terms) | Small sample; verify license and inspect labels before downloading |
| Hugging Face `Chappieut/Industrial-Site-Safety-Detection-v1-DATASET` | 415 labels, ~1.36 GB (`backhoe`, `bucket`, `bulldozer`, `dump_truck`, `excavator`, `grader`, `person_ppe`, `person_no_ppe`, `road_roller`, `safety_barrel`, `safety_cone`, `trench`, `wheel_loader`) | Only `person_ppe` / `person_no_ppe` -> `person`; zero tanker, clamp, hose, or extinguisher classes | **VERIFY** | **Low priority / skip for clamp fix** (wrong domain: earthmoving/construction PPE) |
| Fire-ART | 2,626 images, 6,627 instances, 15 firefighting classes | Firefighting equipment/scenes only; no tanker grounding clamp or unloading hose state classes | **VERIFY** | **Skip for clamp fix** (does not address clamp/hose classes) |
| Scientific Reports SOU oil-tank dataset | 900 images (150 sequences), 4,521 equipment instances incl. grounding clamps | Direct clamp/equipment relevance, but **not a public download** | **NC-FLAG / CONFIDENTIAL** (author request only, non-commercial) | **Blocked** without written commercial permission |

## Compliance rules we follow

1. No source is downloaded until it appears in this table with a license.
2. NC-licensed data is never used to produce a model delivered for commercial
   operation without written permission. GSO-SOP permission is on file (client
   email); record the date and scope here when archived.
3. Attribution requirements are recorded in `docs/ATTRIBUTION.md` (Phase 7).
4. Per-project Roboflow/Kaggle licenses are copied into this table verbatim.
