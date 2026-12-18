# Client data request — CCTV and SOP material

**To:** Sir Awais / Petroleum Station SOP Monitor operations
**Purpose:** build and honestly evaluate the tanker-unloading and forecourt SOP
monitor on real sites. The public benchmark (GSO-Net) is useful for training,
but it cannot prove the product works at Petroleum Station SOP Monitor sites.

## What we need

Please provide **2–3 sites**, with **2–4 cameras per site**, covering:

1. The tanker unloading bay / gantry.
2. The grounding-clamp and hose connection area.
3. The fire-extinguisher location and the area where staff stand.
4. The forecourt pumps (for the separate forecourt module), if in scope.

For each site, **7–14 days of continuous raw video** is ideal. If that is too
much, send **10+ complete unloading events per site** (start to finish), plus
several normal/negative events. Keep the original files; do not re-encode,
crop, or send WhatsApp-compressed copies.

Also useful:

- Night, rain, and low-light footage if the site operates then.
- At least one camera angle that sees the clamp and hose coupling close enough
  to judge connection.
- The site's written SOP / unloading checklist, with step names and order.
- A simple camera layout sketch or screenshot showing which camera sees what.
- Incident reports or supervisor notes for known violations, if shareable.
- Site metadata: camera IDs, mounting height/angle, timezone, shift times.

## Why each item matters

| Item | Why we need it |
| --- | --- |
| Complete unloading events | The rules engine needs the full sequence, not isolated clips. |
| Negative/normal events | We need false-alarm testing, not only violations. |
| Close view of clamp/hose | These are the safety-critical small objects; wide shots are not enough. |
| Night/rain footage | The model must not fail silently in real conditions. |
| Written SOP | Step order and site-specific rules must come from the client, not guesses. |
| Incident notes | Gives us violation-level ground truth for evaluation. |
| Held-out site | At least one site must remain unseen for the final test. |

## Delivery format

- Prefer an **external SSD/HDD** or a cloud folder (Google Drive/OneDrive/S3)
  with the original files.
- Keep one folder per site and one subfolder per camera/date.
- Include a CSV or text index: `site, camera_id, start_time, end_time, event_type`.
- Do not rename files in a way that loses the timestamp.
- If upload is the only option, use a lossless or high-bitrate archive, not a
  messaging app.

## Privacy and use

- We will use the footage only to train, test, and demonstrate the SOP monitor
  for Petroleum Station SOP Monitor.
- We will not publish raw client footage or redistribute it.
- Faces and plates can be blurred in any demo/report.
- Please confirm in writing that Petroleum Station SOP Monitor has the right to use the footage
  for model development and that any required staff notice/consent is in place.
- We will record the footage in `DATA_SOURCES.md` as client-owned and keep it out
  of the public repository.

## Minimum acceptable first batch

If a full dataset is not ready, this unblocks the next step:

- 1 site
- 2 cameras (one wide bay view, one clamp/hose close-up)
- 5 complete unloading events
- 2 normal events
- The written SOP for that site

## Checklist

- [ ] Site name(s) and camera IDs
- [ ] Raw video files or cloud/SSD link
- [ ] Camera layout sketch or screenshots
- [ ] Written SOP / unloading checklist
- [ ] Event index (site, camera, time, event type)
- [ ] Night/rain footage, if available
- [ ] Incident/supervisor notes, if shareable
- [ ] Written permission for model development and demo use
- [ ] One site reserved as held-out test data

## What we will return

- A short data audit: hours, events, camera coverage, gaps, and class balance.
- A baseline detector and rules run on the provided footage.
- A violation log with timestamps and screenshots.
- An honest failure list: what the system misses and why.
- A recommendation for the next data collection batch.
