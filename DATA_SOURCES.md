# Data sources and licenses

Every dataset, video, or image source we use must be listed here before it is
downloaded. If a license forbids commercial use, it is flagged and the client
decides. We do not scrape sources whose terms forbid it.

Last reviewed: 2026-11-21.

## Status legend

- **OK-COMMERCIAL** - license permits commercial use, conditions noted.
- **NC-FLAG** - non-commercial only. Usable for R&D/prototype, not for a paid
  production service without a separate license from the authors.
- **VERIFY** - license is per-item or unclear; must be checked before use.
- **BLOCKED** - terms forbid scraping/download for this use.

## Primary benchmark

| Source | URL | License | Commercial use | Notes |
| --- | --- | --- | --- | --- |
| GSO-SOP (repo, docs, annotations) | https://github.com/yuxieHarrison/GSO-SOP | CC BY-NC 4.0 | **NO - NC-FLAG** | 50,325 images, 64 stations, 321,432 boxes, 9 macro steps + 15 micro states, cross-site split. Commercial use requires permission from the authors (Yu Xie, Bangshu Xiong). |
| GSO-Net (dataset download) | https://ieee-dataport.org/documents/gso-net | inherits CC BY-NC 4.0 per repo | **NO - NC-FLAG** | Google Drive mirror: `drive.google.com/drive/folders/18IjAGfdUDqEp8LhFv1_KUjGrw4tJdg8G`. ~20 GB+ uncompressed. Confirm license text on the DataPort page before download. |

### Decision needed from client

GSO-SOP is the best-fit public benchmark but is **CC BY-NC 4.0**. Options:

1. Email the authors for a commercial license (recommended; it is the closest
   match to the Go Petroleum use case).
2. Use it for internal R&D only, and train the shipped model on commercially
   usable sources plus Go Petroleum's own station footage.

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

## Video / camera sources

| Source | URL | License | Commercial use | Notes |
| --- | --- | --- | --- | --- |
| Go Petroleum station CCTV | client-provided | client-owned | OK-COMMERCIAL | Preferred source: real sites, real cameras, real SOP. Needed for Phase 6 held-out site evaluation. |
| YouTube / public CCTV compilations | various | platform ToS + uploader rights | **BLOCKED by default** | Downloading generally violates YouTube ToS and we usually lack rights. Only use clips the client owns or has written permission for. `yt-dlp` is wired up for client-authorized URLs only. |

## Compliance rules we follow

1. No source is downloaded until it appears in this table with a license.
2. NC-licensed data is never used to produce a model delivered for commercial
   operation without written permission.
3. Attribution requirements are recorded in `docs/ATTRIBUTION.md` (Phase 7).
4. Per-project Roboflow/Kaggle licenses are copied into this table verbatim.
