# Regulatory basis for the SOP rules

This note maps the current `configs/rules.yaml` rules to the Pakistani petroleum
regulations collected under `data/external/regulations/`. It is requirement
evidence and engineering guidance, **not legal advice**. The client's SOP and
legal counsel decide what is mandatory at each site.

Rules remain configurable in `configs/rules.yaml`; this document does not
hardcode law into the engine.

## Source status

| Source | Local file | Status | Use in this project |
| --- | --- | --- | --- |
| OGRA Technical Standards for Retail Outlets, 2009 | `OGRA_Technical_Standards_Retail_Outlets_2009.pdf` / `.txt` | Public standard; verify current version | Module B forecourt requirements: fire control, extinguishers, signs, attendant supervision, unattended self-service. Chapter 18 excludes bulk plants/terminals, so it is **not** the basis for tanker unloading. |
| Pakistan Petroleum Rules, 1937 (secondary copy) | `Pakistan_Petroleum_Rules_1937_secondary.pdf` / `.txt` | Secondary legal-repository copy; “as amended upto 31-12-1989”; verify official text | Historical/principle source for Form Q vehicle-licence conditions and rule 73 unloading precautions. Do not cite as current law without the official gazette. |
| Pakistan Petroleum Rules, 2025 draft | `Pakistan_Petroleum_Rules_2025_draft.pdf` / `.txt` | **Draft**, not final law | Best text-searchable source for modern tanker requirements (rules 69–81). Use to design rules; label as draft in client material. |
| Pakistan Petroleum Rules, 2026 revised | `Pakistan_Petroleum_Rules_2026_revised.pdf` | Scanned; OCR pending; legal effect unverified | Candidate current gazette. Do not rely on clause numbers until OCR and legal review. |
| Pakistan Oil Rules, 2016 | `Pakistan_Oil_Rules_2016.pdf` | Scanned/empty text; OCR pending | Background only until OCR. |
| Pakistan Petroleum and Carbide Manual | `Pakistan_Petroleum_and_Carbide_Manual.pdf` | Scanned; OCR pending | Background only until OCR. |

## Core requirements found

### Tanker unloading (Module A)

From the 1937 secondary copy, Form Q licence conditions:

- Before loading or unloading: stop the engine and isolate the battery.
- Electrically bond the vehicle chassis to the pipe with a cable.
- Select the correct filling/discharge hose and connect it oil-tight at both
  ends.
- Carry a portable extinguisher of at least 9 litres suitable for oil fires,
  kept unlocked and accessible.
- Carry an oil-tight, electrically continuous hose for each petroleum class.
- Carry a strong flexible bonding cable at least 5 metres long with clamps or
  clips at both ends.
- Use responsible persons familiar with the licence conditions; the vehicle must
  be attended.

From 1937 rule 73 (filling/emptying tank-wagons):

- Stop the engine while filling/discharging/emptying; do not restart until tanks
  and valves are closed.
- Prevent dangerous static charge.
- For animal-drawn wagons, remove the animals and scotch the wheels.
- Keep the vehicle constantly attended by a competent person.

From the 2025 draft:

| Draft rule | Requirement |
| --- | --- |
| 69 | At least 9 kg dry-chemical extinguisher mounted on each side of the tanker, accessible/detachable and away from discharge faucets; plus at least 2 kg in the driver's cabin. |
| 70 | Vehicle transporting petroleum must be constantly attended by at least one person familiar with the rules. |
| 73(2) | Tank vehicle must be attended while loading/unloading until valves, filling pipe and discharge faucets are closed. |
| 75 | Electrically continuous, earthed pipelines; earth boss with flexible cable and robust clamping device; electrically continuous hoses; bond tank/filling pipe/chassis to the earth boss; do not break bonding until loading is complete and pipes are closed. |
| 76 | Stop engine and isolate battery before loading/unloading; do not restart/reconnect until tanks and valves are securely closed. |
| 77 | Secure wheels with efficient brakes or scotching before loading/unloading. |
| 78 | Select the correct filling hose; prevent cross-class contamination. |
| 79 | Keep filling pipe, discharge faucet and dip pipe closed except during the operation. |
| 80 | Load/unload only between sunrise and sunset unless approved electric lighting is used. |
| 81 | No fire, naked light or smoking in the relevant area. |

### Forecourt (Module B)

From OGRA 2009:

- **17.2.4.1**: no smoking materials within 20 ft (6 m) of fuelling/servicing
  areas; shut off motors during fuelling (with limited exceptions).
- **17.2.4.2**: at least one extinguisher with minimum 40 B:C capability within
  100 ft (30 m) of each pump, tank fill opening, and service room.
- **17.2.4.3**: warning signs must include “No smoking / Switch-off Engine /
  Switch-off Mobile Phone”.
- **17.3 / 17.4.2**: an attendant or supervisor must be on duty; the attendant's
  primary function is to supervise, observe and control dispensing.
- **17.5**: unattended self-service has specific instructions, emergency
  controls and nozzle requirements.
- **Chapter 18** does not apply to bulk plants/terminals; do not use these
  forecourt clauses as the basis for tanker unloading.

## Rule-to-clause map

| Rule ID | Regulatory basis | Detector/state used | Notes |
| --- | --- | --- | --- |
| `grounding_missing` | 1937 Form Q 4(b), 5(c); 1937 rule 73(ii); 2025 draft 75(2),(4),(5) | `clamp_connected` / `clamp_disconnected`; geometry fallback | Safety-critical. Smoke model currently cannot detect clamps; do not claim compliance until the class works or a VLM close-up verifier is enabled. |
| `tanker_moving_while_unloading` | 1937 Form Q 4(a); 1937 rule 73(i); 2025 draft 76, 77 | `tanker_moving`; tracker displacement | Covers engine/vehicle movement and wheel security in principle. Wheel chocks are not a detector class yet. |
| `no_extinguisher` | 1937 Form Q 5(a); 2025 draft 69; OGRA 17.2.4.2 for forecourt | `extinguisher_deployed` | Camera cannot verify 9 L vs 40 B:C capacity or service status. Treat as “deployed extinguisher visible”, not “compliant extinguisher”. |
| `unattended_transfer` | 1937 Form Q 3; 1937 rule 73(iv); 2025 draft 70, 73(2); OGRA 17.3/17.4.2 for forecourt | `personnel_present` near tanker/zone | Presence is a proxy for attendance, not proof of attention. |
| `step_out_of_order` | 1937 Form Q 4(a)–(c), 5; 2025 draft 75–77; site SOP | `unloading_active`, `safety_protection_skipped` | Sequence is site-SOP-specific; keep configurable. |
| `restricted_zone_intrusion` | Derived from fire-safety separation, attendance and parking restrictions (1937 rule 63/91; 2025 draft 71); site zone config | `person_in_restricted_zone`, `tanker_in_restricted_zone` | Not a verbatim clause. Define the polygon per site and record the client's rule. |
| `fire_or_smoke` | 1937 rules 63/91; 2025 draft 81; OGRA 17.2.4.1 | `fire_or_smoke_visible` | VLM/visual check; keep critical. |
| `extinguisher_missing` | OGRA 17.2.4.2 | `fire_extinguisher_in_pump_zone` | Forecourt only. The 40 B:C rating cannot be read from video. |
| `smoking_or_open_flame` | 1937 rules 63/91; 2025 draft 81; OGRA 17.2.4.1 | VLM question | Tier 2; disabled until verifier is enabled. |
| `phone_use_at_pump` | OGRA 17.2.4.3 sign wording (“Switch-off Mobile Phone”) | VLM question | The standard requires a warning sign; it is not necessarily a direct phone-use prohibition. Client SOP decides. |
| `spill_or_leak` | 1937 rules 73/74; 2025 draft 74, 78; general fire/environmental safety | VLM question | Tier 2; visual spill detection is not reliable at distance. |
| `nozzle_unattended` | OGRA 17.2.3/17.4.3 (manual nozzle control/supervision) | `nozzle_out_of_holster`, `person_in_pump_zone` | Derived proxy; site SOP should define the timeout. |

## What the camera can and cannot prove

Can be checked from video with reasonable confidence:

- Tanker present/stopped/moving.
- Person present near the tanker or pump.
- Extinguisher visible/deployed (not its rating or service date).
- Hose/clamp objects visible (currently weak in the smoke model).
- Fire/smoke, spills, smoking, phone use (with VLM verification).
- Approximate sequence and duration of steps.

Cannot be proven from video alone:

- Engine stopped or battery isolated.
- Wheels scotched/brakes applied.
- Electrical continuity or resistance to earth.
- Hose coupling is oil-tight.
- Extinguisher capacity/rating/serviceability.
- Whether the attendant is actually paying attention.
- Night-work approval and lighting compliance.

For these, use the VLM close-up verifier, site metadata/telemetry, or a
supervisor confirmation. Do not silently turn a visual proxy into a legal
compliance claim.

## Open regulatory tasks

1. OCR the scanned 2026 revised gazette and the 2016/manual PDFs; verify which
   text is in force and record clause numbers.
2. Archive exact source URLs for every regulatory PDF in `DATA_SOURCES.md`.
3. Replace the 1937 secondary copy with an official current text if available.
4. Ask the client's legal/SOP owner to confirm which clauses are contractual at
   each site, especially phone use, restricted zones, and night unloading.
5. Add wheel-chock/scotch detection (or a VLM check) if the client enforces rule
   77 visually.
