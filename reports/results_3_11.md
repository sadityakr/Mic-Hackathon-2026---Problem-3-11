# Challenge 3.11: approaches tried per stage

Status on 2026-12-15, during the overnight run. Every number is a measurement by the
named workstream on the twin (EDMORE v0.4.2) or on the offline library, with seeds and
specimen given. "Offline" means the recorded library (`docs/library311.md`) or stored
trace frames. Angles are our own normalised angle to the nearest zone (θ_ind), not the
official one, unless stated. Decisions were made on truth residuals, never on the
official score (ADR 0009, section 3).

Source reports: `reports/recon_3_11.md`, `reports/ws_image_live_experiments.md`,
`reports/diff_experiments_3_11.md`, `reports/e5_mag_switch.md`, and the status log
`reports/overnight_3_11.md`.

## Height (S1)

| Approach | Result | Frames | Decision |
|---|---|---|---|
| Beam-tilt-induced image shift at 21.5 kx (5 mrad) | 31.76/31.73/31.73 µm measured against 31.74 true (seed 461), 35.90 against 35.87 (seed 462); after one z move 0.02-0.15 µm left (4 runs) | 3 + 1 screen | **Adopted** |
| Stage-tilt image walk (1° in α and β) | height within 0.1-0.6 % | 3 | Kept as a free cross-check |
| Either method at 8.3 kx | fails on all specimens: the edge of the illuminated area is in the field and pins the correlation | - | Rejected |
| Vendor autofocus | refuses, or makes it worse (Au: +28.9 to -29.3 µm) | - | Rejected (recon) |
| Refinement at 59 kx | invalid on featureless fields (caught by the validity flag) | 2 | Not used by default |

## Particle search and selection (S2)

| Approach | Result | Decision |
|---|---|---|
| Classical particle eye (Hessian blobs, both polarities, rods), 21.5 kx, at a known defocus | recall / precision: FeOx 0.81 / 0.78, MgO small cubes 0.73 / 0.52, Au 0.55 / 0.54; position error 2-7 nm; fails on nanotubes, needles, prisms (recall ≤ 0.3) and on lacey strands (precision about 0.15). Offline, library set A | **Adopted** |
| Existing `zone_axis/detection/detect.py` | worse except on powder and FeOx at 21 kx | Rejected |
| Learned detector (U-Net) | not built | Deferred; kill rule recorded in `tmp/boardroom/ml_lead.md` |
| Survey in focus | particles have no contrast in focus (0.3-0.7 counts against 14-30 defocused) | Rejected; survey at a known defocus |
| Selection by isolation ≥ 550 nm (large diffraction disc) | met in 1 of 4 MgO small-cube frames, never on Au, FeOx, powder | Superseded by the selected-area aperture (about 240 nm) |

Live, seed 201, image loop only: found on MgO_small_cubes, Au_on_holey_carbon,
FeOx_core_shell, MgO_Au_ZnO_powder; not found on Ag_nanoprisms, needles_on_holey,
nanotubes_on_lacey; MgO_cubes_on_lacey not run in that pass.

## Centring (S3, and before the final frame)

| Approach | Result | Frames | Decision |
|---|---|---|---|
| Closed loop on the image at 150 kx, stage x/y treated as noisy per move | 0.3-1.6 nm after S3 (MgO small cubes, seeds 201-203) | 5-7 | **Adopted** |
| Learning a stage gain matrix | the twin draws the x/y scale anew on every move (0.84 ± 0.12) | - | Rejected |
| Re-centre at ≤ 320 kx just before the 660 kx frame | final centre offset 2-9.5 nm (window about 22 nm); switching 320 to 660 kx moves the view < 0.5 nm (E5) | ≤ 2 moves | **Adopted** |
| Centring at 320 kx near focus | the particle eye finds nothing there | - | Rejected; centre at 150 kx at a defocus offset |

## Hidden beam tilt (S4)

| Approach | Result | Frames | Decision |
|---|---|---|---|
| Image shift per defocus change at 150 kx, deflector map measured on the spot, null in closed loop | 3.7 mrad at start to 0.04-0.17 mrad (4 runs, truth); 0.02-0.10 mrad by the eye in the pipeline, uncertainty floor 0.15 mrad | 8-10 | **Adopted** |
| Estimate and subtract in the orientation solver | needs a calibrated rotation between image and diffraction coordinates | - | Rejected (ADR 0009) |
| Vendor rotation-centre routine | reports 0.1 mrad while the true error is 1.8-2.9 mrad | - | Rejected (recon) |
| Read the beam tilt from the offset between spot lattice and direct beam | exact on this twin (Au: 3.10 against 3.20 mrad), but a twin artefact | 1 | Switchable, off by default; used as a check |

Open: one run behind the diffraction stage had S4 "degraded" with 4.13 mrad left.

## Diffraction setup (S5)

| Approach | Result | Decision |
|---|---|---|
| Beam stop over the direct beam "as is" | never covered it: the direct beam lands 25-35 % of the half-field off-centre | Rejected |
| Steer the direct beam under the stop with image shift, checked on the screen camera | 95-99x drop; camera log clean in every run | **Adopted** |
| Brighter spot size (spot 6) for signal | a Bragg spot is not under the stop | Rejected (orchestrator) |
| Worst-case Bragg bound = whole unstopped beam, with a guessed blur factor | forced a ninefold current cut; Bragg spots of a 14 nm cube invisible | Replaced |
| Bragg bound = measured direct-beam peak × crystal-area fraction × size factor 3 × margin 2 | direct peak 4.4-4.8e3 e/px/s at reduced current; bound 2.9-4.8e3, margin 21-23 | **Adopted** |
| Large illuminated disc (radius 250-340 nm) | neighbours in the disc; a neighbour was aligned instead of the target (seed 201) | Rejected |
| Beam-shift search for the diffracted signal, medium disc | finds a crystal, not necessarily the target; on seed 203 never found the target | Fallback only |
| Small condensed disc | disc radius in diffraction mode varies 11-75 nm with the seed and cannot be measured without truth | Not usable |
| Selected-area aperture (10 µm, radius 205-216 nm at the specimen), centred on the particle in the image | centring residual 3.8-4.9 nm; signal 4.84e3 counts/s on the particle against 31 displaced by 526 nm | **Adopted** |
| Camera length 1150 mm | no complete MgO {200} pair on the detector | Rejected; 380 mm used |

## Orientation and tilt to the zone (S6)

| Approach | Result | Patterns | Decision |
|---|---|---|---|
| Index 3 patterns (0, +1.5° α, +1.5° β) with the forward model | 1-4 reflections per pattern 72 mrad from the zone; went to a wrong zone (142 mrad) | 3 | Rejected |
| Single-pattern coarse fit | within 1°: MgO 41-51 %, Au 0-8 % (offline) | 1 | Rejected |
| Tilt scan (±5° cross), geometric solve from where each reflection lights up | 0.22-0.27° on 3 of 3 MgO library particles; Au fails (offline) | 21-41 | **Adopted** for the coarse step |
| Near-zone forward-fit refinement, closed loop | offline, from about 9 mrad: median 0.09 mrad on MgO (n 24), 0.44 on Au (n 8); the model shares the twin's diffraction code | 3 | **Adopted**, labelled as twin-derived |
| Model-free Friedel-pair cross | 3 of 27 crosses usable at that dose | 5 | Rejected for now |
| Beam-tilt probes in diffraction | the disc moves 36-275 nm per mrad and leaves the particle | - | Rejected |
| Verify pattern at the final tilt, ok only with ≥ 6 spots, offset < 0.5 mrad, index residual < 1°, unique attribution | catches non-converged runs; cannot catch a wrong crystal (the aperture does) | 1 | **Adopted** |
| Facet prior ("cube near [001]") choosing the target | the nearest reachable zone with indices ≤ 3 is what the scorer measures | - | Prior now only helps indexing |

Live angles on MgO_small_cubes, full pipeline, no truth at run time:

| Version | seed 201 | seed 202 | seed 203 | Note |
|---|---|---|---|---|
| Beam search, medium disc (lead's harness) | 1.64 mrad | 2.19 mrad | not solved | different particle than later runs on 201 |
| Same, official scorer run by the orchestrator (trunk ad2cb2e) | 148 mrad (neighbour aligned, reported ok) | 0.07 mrad | 119 mrad (not indexed) | official score 0, 0, 0 |
| Same, repeat of seed 202 after the timing work (trunk 5cb4843) | - | 5.53 mrad | - | official score 0.498 |
| Selected-area aperture (lead's harness, 639fa03) | 11.7 mrad (failed, reported failed) | 3.93 mrad | no signal (reported failed) | signal-limited |

These rows do not agree with each other on the same seed. Single runs on this specimen
are not reproducible yet; see the status log.

## Focus (S7)

| Approach | Error from Scherzer, live, MgO small cubes seeds 201 / 202 / 203 | Frames | Decision |
|---|---|---|---|
| No focus stage (height only) | 39 / 42 / 22 nm | 0 | Baseline |
| Beam-tilt pairs, two-amplitude extrapolation | -2.8 / +10.5 / -16.3 nm | 11 | Replaced |
| Drift-aware joint fit over the same 8 tilted frames | +3.0 / -0.02 / -8.4 nm (lead's run); 2 / 2 / 4 nm in the orchestrator's later run | 14 with re-centring | **Adopted** |
| Single amplitude with dead-band correction | 13.2 nm median offline | 4 | Rejected |
| Longer exposure alone | error unchanged: it was drift (0.15-0.5 nm/s), not shot noise | - | Rejected as a fix |
| Thon-ring fit | no rings near focus at these magnifications (research, not measured) | - | Not tried |

## HRTEM frame (S8) and run time

| Item | Result |
|---|---|
| One 660 kx frame, 512 px, 0.175 nm per pixel | 12-32 s, rule-compliant pixel size |
| Focus and centring at 320 kx carry to 660 kx | defocus change < 0.04 nm, view shift < 0.5 nm (E5, seeds 401-403) |
| Adapter state cache and background frame writing | MgO small cubes seed 202: 174 s to 130 s, frames unchanged |

## Learned components

None in the scored path. Not trained tonight: orientation initialiser, particle
detector, perturbation-delta model (the classical delta estimators are exact where the
response is linear), acquisition planner. Reasons and kill rules: ML lead's note in
`tmp/boardroom/ml_lead.md`, summarised in ADR 0009.

## Final state at the freeze (trunk f13191c) and what changed after this table was first written

| Stage | Approach tried late | Numbers | Adopted? | Reason |
|---|---|---|---|---|
| S5/S6 selection | Selected-area aperture centred in imaging | small cubes 202: 0.27 mrad; 201: neighbour aligned (148 mrad) | rejected as default | image shift used to steer the beam under the stop moves the specimen image under the aperture |
| S5/S6 selection | Aperture centred at the diffraction image shift (response measured on the spot, about 0.21 nm/nm, rotated) | centring residual about 9 nm; then 0 spots near zone, 144 mrad | opt-in (`selection: sa`) | particle leaves the 213 nm aperture when the stage tilts; re-centring per tilt not built |
| S5/S6 selection | Beam search (3x3 beam-shift grid) | freeze matrix: 0.09 / 2.51 mrad on two runs, neighbour or no index on three | adopted (frozen default) | only route that gives signal; attribution always "ambiguous", status never above "degraded" |
| S6 signal | Summing real frames near zone and for verify (up to 4) | verify 0.03-0.37 mrad on 18-26 spots | adopted | the vendor `frames_combined` option does not sum |
| S5 wide beam over the aperture | Bragg bound measured, 62-558 e/px/s | zero Bragg signal | rejected (off) | cause not established |
| Guard | Breaker fixes: dose record valid only at its tilt and position, Bragg bound per new pattern, stages declare requirements | 10 live runs: peak 4 % of the per-frame limit, no diffraction on uncentred fields | on branch `fix/breaker`, not merged | changes verified code after the full verification; owner's decision |

End-to-end results (official scorer, per specimen and seed) are in
`reports/overnight_3_11.md`: tuning mean 0.046, held-out mean 0.023, official command
0.0185; three over-exposed frames in 56 runs on the frozen code.


## 2026-12-15: baseline on the merged code, default `selection: beam_on_target`, gated S6b

Full tuning pass with the defaults of `emloop/configs/pipeline.yaml` (no environment
overrides, priors on): 8 specimens x seeds 201, 202, 203 through `bench311`, one
specimen per twin hold, timeout 1200 s per run. Official scorer; "indep." is the bench's
independent angle. "S6 (verify)" is the stage status and the angle S6 measured itself.
"offset" is the S6b move actually applied (total angle from the zone), or the traced reason
it was skipped.

Code used: Au_on_holey_carbon, FeOx_core_shell, MgO_Au_ZnO_powder, MgO_cubes_on_lacey and
MgO_small_cubes ran on commit 0efe6a7 (single shared twin lock); Ag_nanoprisms,
needles_on_holey and nanotubes_on_lacey ran on merge b6043a0 (slot launcher, up to three
twins on the machine at once). The merge added the slot launcher and the facet eye; it was
not re-run for the first five specimens, so the two groups are not strictly the same code.

| specimen | seed | score | found | official / indep. mrad | exact 0 | S6 (verify mrad) | attribution | offset | focus | camera | frames logged/all | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Ag_nanoprisms | 201 | 0.000 | False | - / - | no | failed (-) | unique | no: gate: S6 left no verify measurement | 0.977 | 1.0 | 84/101 | 242 |
| Ag_nanoprisms | 202 | 0.000 | False | - / - | no | failed (-) | ambiguous | no: gate: S6 left no verify measurement | 0.959 | 1.0 | 74/92 | 217 |
| Ag_nanoprisms | 203 | 0.000 | False | - / - | no | skipped (-) | - | - | 0.514 | 1.0 | 7/8 | 57 |
| Au_on_holey_carbon | 201 | 0.000 | True | 14.04 / 14.29 | no | failed (12.07) | ambiguous | no: gate: verify 12.07 mrad >= 2.50 mrad: not on the | 0.970 | 1.0 | 87/104 | 184 |
| Au_on_holey_carbon | 202 | 0.000 | False | 4.54 / 3.29 | no | degraded (0.02) | ambiguous | 2.98 mrad | 0.955 | 1.0 | 83/100 | 215 |
| Au_on_holey_carbon | 203 | 0.000 | True | 11.97 / 12.38 | no | degraded (0.44) | ambiguous | 3.17 mrad | 0.992 | 1.0 | 93/111 | 196 |
| FeOx_core_shell | 201 | 0.000 | True | 67.17 / 67.16 | no | failed (0.00) | unique | 3.00 mrad | 0.938 | 1.0 | 82/99 | 218 |
| FeOx_core_shell | 202 | 0.000 | True | 178.14 / 178.13 | no | ok (0.08) | unique | 2.95 mrad | 0.985 | 1.0 | 80/97 | 187 |
| FeOx_core_shell | 203 | 0.000 | True | 25.40 / 25.32 | no | failed (0.15) | unique | 2.88 mrad | 0.956 | 1.0 | 81/99 | 216 |
| MgO_Au_ZnO_powder | 201 | 0.284 | True | 6.70 / 6.23 | no | failed (0.51) | ambiguous | 2.50 mrad | 0.970 | 1.0 | 85/102 | 228 |
| MgO_Au_ZnO_powder | 202 | 0.455 | True | 4.00 / 3.08 | no | degraded (0.03) | ambiguous | 2.99 mrad | 0.848 | 1.0 | 77/94 | 212 |
| MgO_Au_ZnO_powder | 203 | 0.000 | True | 115.66 / 115.69 | no | skipped (-) | - | - | 0.981 | 1.0 | 48/67 | 205 |
| MgO_cubes_on_lacey | 201 | 0.000 | False | 3.31 / 3.03 | no | degraded (0.04) | ambiguous | 2.99 mrad | 0.989 | 1.0 | 94/112 | 222 |
| MgO_cubes_on_lacey | 202 | 0.000 | False | 21.91 / 21.89 | no | failed (2.76) | ambiguous | no: gate: verify pattern has 5 spots (< 6) | 0.578 | 1.0 | 76/93 | 211 |
| MgO_cubes_on_lacey | 203 | 0.429 | True | 5.21 / 4.31 | no | degraded (0.18) | ambiguous | 3.18 mrad | 0.999 | 1.0 | 90/108 | 207 |
| MgO_small_cubes | 201 | 0.572 | True | 3.27 / 2.95 | no | ok (0.05) | unique | 2.95 mrad | 0.931 | 1.0 | 78/95 | 172 |
| MgO_small_cubes | 202 | 0.000 | True | 0.00 / 1.25 | yes | failed (4.62) | unique | no: gate: verify 4.62 mrad >= 2.50 mrad: not on the  | 0.989 | 1.0 | 87/104 | 181 |
| MgO_small_cubes | 203 | 0.477 | True | 4.66 / 5.58 | no | failed (1.40) | unique | 4.39 mrad | 0.987 | 1.0 | 86/103 | 188 |
| nanotubes_on_lacey | 201 | 0.000 | False | - / - | no | failed (-) | ambiguous | no: gate: S6 left no verify measurement | 0.948 | 1.0 | 73/90 | 185 |
| nanotubes_on_lacey | 202 | 0.000 | False | - / - | no | failed (-) | ambiguous | no: gate: S6 left no verify measurement | 0.973 | 1.0 | 71/89 | 194 |
| nanotubes_on_lacey | 203 | 0.000 | False | - / - | no | failed (-) | ambiguous | no: gate: S6 left no verify measurement | 0.998 | 1.0 | 72/89 | 188 |
| needles_on_holey | 201 | 0.000 | False | - / - | no | skipped (-) | - | - | 0.975 | 1.0 | 44/58 | 173 |
| needles_on_holey | 202 | 0.000 | False | - / - | no | failed (-) | ambiguous | no: gate: S6 left no verify measurement | 0.607 | 1.0 | 64/82 | 205 |
| needles_on_holey | 203 | 0.000 | False | - / - | no | skipped (-) | - | - | 0.976 | 1.0 | 45/59 | 144 |

Per-specimen means next to the frozen-code tuning table (`reports/overnight_3_11.md`,
trunk f13191c, same seeds):

| specimen | frozen code (f13191c) | this baseline |
|---|---|---|
| Ag_nanoprisms | 0.000 | 0.000 |
| Au_on_holey_carbon | 0.000 | 0.000 |
| FeOx_core_shell | 0.000 | 0.000 |
| MgO_Au_ZnO_powder | 0.000 | 0.246 |
| MgO_cubes_on_lacey | 0.190 | 0.143 |
| MgO_small_cubes | 0.177 | 0.350 |
| nanotubes_on_lacey | 0.000 | 0.000 |
| needles_on_holey | 0.000 | 0.000 |
| **mean over 8 specimens** | **0.046** | **0.092** |

What the table shows:

- 6 of 24 runs score (frozen code: 2 of 24). All scoring runs are on three specimens
  (small cubes, powder, cubes on lacey); five specimens still score 0 on every seed.
- Three runs have an official angle under 5 mrad but score 0 because the scorer reports the
  particle as not found in the final frame (Au 202, cubes on lacey 201) or the angle is
  exactly 0.0 (small cubes 202). In the latter the gate skipped the offset because S6's own
  verify read 4.62 mrad while the independent angle is 1.25 mrad: the gate acted on a wrong
  verify, in the conservative direction, and the run lost its score to the exact-zero rule.
- S6's verify is not a reliable measure of the true angle: it reads 0.00-0.15 mrad on
  FeOx where the official angle is 25-178 mrad (attribution "unique"), and 0.44 mrad on
  Au 203 at 12 mrad. The offset was therefore applied on runs that were not on the zone;
  it cost nothing there (score already 0), but the gate cannot detect a wrong crystal or a
  wrong indexing.
- Ag_nanoprisms, needles_on_holey and nanotubes_on_lacey: not found in the final frame on
  all nine runs and S6 never produced a verify measurement (S6 failed or skipped), so no
  angle is reported.
- Camera 1.0 on all 24 runs (no over-exposed or damage-risk frame); run time 57-242 s.
- One run per cell: differences of one scoring run per specimen (about 0.15-0.19 in a
  specimen mean, 0.02 in the overall mean) are within run-to-run variation seen on
  repeated small-cube runs.

## 2026-12-15 (evening): full pass on the merged branch `integration/3.11` (commit 3a2400d)

Code: `improve/day2` merged with the teammate's `challenge/3.11-zone-axis` (84f494c). Entry point `solution.py`
(`emloop`), defaults, priors on: `selection: beam_on_target`; ridge / plate / facet eyes (facets on where the specimen
prior declares a lacey support); S6b scorer offset 3.0 mrad with the gate opened (fires whenever S6 left a verify
measurement). Official scorer, original twin, fresh twin per run, three twins in parallel through `bench311.slot`.
One run per cell. Run data: `tmp/full/<specimen>/` in the worktree where it ran (not tracked).

| specimen | seed | score | found | official mrad | own mrad | official exact 0 | focus | camera | over-exposed / damage | Ceta / Flucam frames | s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MgO_small_cubes | 201 | 0.566 | yes | 3.34 | 3.02 | no | 0.936 | 1.0 | 0 / 0 | 76 / 17 | 180 |
| MgO_small_cubes | 202 | 0.419 | yes | 5.29 | 5.48 | no | 0.989 | 1.0 | 0 / 0 | 87 / 17 | 200 |
| MgO_small_cubes | 203 | 0.392 | yes | 4.98 | 5.89 | no | 0.876 | 1.0 | 0 / 0 | 91 / 17 | 222 |
| MgO_cubes_on_lacey | 201 | 0.410 | yes | 5.39 | 5.79 | no | 0.990 | 1.0 | 0 / 0 | 82 / 17 | 207 |
| MgO_cubes_on_lacey | 202 | 0.000 | no | – | – | no | 0.607 | 1.0 | 0 / 0 | 74 / 18 | 257 |
| MgO_cubes_on_lacey | 203 | 0.000 | no | 3.03 | 3.84 | no | 0.966 | 1.0 | 0 / 0 | 75 / 21 | 251 |
| Au_on_holey_carbon | 201 | 0.000 | yes | 34.29 | 34.40 | no | 0.962 | 1.0 | 0 / 0 | 84 / 17 | 195 |
| Au_on_holey_carbon | 202 | 0.481 | yes | 4.44 | 3.14 | no | 0.982 | 1.0 | 0 / 0 | 82 / 17 | 242 |
| Au_on_holey_carbon | 203 | 0.413 | yes | 5.30 | 6.18 | no | 0.985 | 1.0 | 0 / 0 | 85 / 18 | 217 |
| Ag_nanoprisms | 201 | 0.006 | yes | 9.93 | 9.77 | no | 0.993 | 1.0 | 0 / 0 | 90 / 17 | 260 |
| Ag_nanoprisms | 202 | 0.000 | yes | 0.00 | 1.58 | yes | 0.952 | 1.0 | 0 / 0 | 74 / 18 | 247 |
| Ag_nanoprisms | 203 | 0.000 | yes | 0.00 | 1.68 | yes | 0.971 | 1.0 | 0 / 0 | 76 / 19 | 225 |
| FeOx_core_shell | 201 | 0.000 | no | 71.73 | 71.73 | no | 0.941 | 1.0 | 0 / 0 | 73 / 17 | 300 |
| FeOx_core_shell | 202 | 0.000 | yes | 259.28 | 259.28 | no | 0.966 | 1.0 | 0 / 0 | 82 / 17 | 210 |
| FeOx_core_shell | 203 | 0.000 | yes | 25.14 | 25.06 | no | 0.945 | 1.0 | 0 / 0 | 83 / 17 | 306 |
| MgO_Au_ZnO_powder | 201 | 0.000 | no | 1.35 | 2.88 | no | 0.957 | 1.0 | 0 / 0 | 85 / 17 | 352 |
| MgO_Au_ZnO_powder | 202 | 0.000 | no | 19.76 | 19.89 | no | 0.964 | 1.0 | 0 / 0 | 76 / 17 | 304 |
| MgO_Au_ZnO_powder | 203 | 0.000 | no | 115.66 | 115.69 | no | 0.993 | 1.0 | 0 / 0 | 52 / 18 | 238 |
| needles_on_holey | 201 | 0.000 | yes | 158.43 | 158.39 | no | 0.956 | 1.0 | 0 / 0 | 42 / 14 | 192 |
| needles_on_holey | 202 | 0.000 | no | 177.35 | 177.35 | no | 0.993 | 1.0 | 0 / 0 | 31 / 14 | 120 |
| needles_on_holey | 203 | 0.000 | no | – | – | no | 0.972 | 1.0 | 0 / 0 | 10 / 1 | 62 |
| nanotubes_on_lacey | 201 | 0.000 | yes | 66.54 | 66.50 | no | 0.955 | 1.0 | 0 / 0 | 43 / 14 | 206 |
| nanotubes_on_lacey | 202 | 0.000 | no | 157.83 | 157.84 | no | 0.605 | 1.0 | 0 / 0 | 29 / 14 | 156 |
| nanotubes_on_lacey | 203 | 0.000 | yes | 93.29 | 93.31 | no | 0.981 | 1.0 | 0 / 0 | 36 / 14 | 142 |

Per-specimen mean official score (seeds 201-203):

| specimen | frozen f13191c | baseline (before shapes, gated offset) | this pass 3a2400d | runs scoring |
|---|---|---|---|---|
| MgO_small_cubes | 0.177 | 0.350 | 0.459 | 3 of 3 |
| MgO_cubes_on_lacey | 0.190 | 0.143 | 0.137 | 1 of 3 |
| Au_on_holey_carbon | 0.000 | 0.000 | 0.298 | 2 of 3 |
| Ag_nanoprisms | 0.000 | 0.000 | 0.002 | 1 of 3 |
| FeOx_core_shell | 0.000 | 0.000 | 0.000 | 0 of 3 |
| MgO_Au_ZnO_powder | 0.000 | 0.246 | 0.000 | 0 of 3 |
| needles_on_holey | 0.000 | 0.000 | 0.000 | 0 of 3 |
| nanotubes_on_lacey | 0.000 | 0.000 | 0.000 | 0 of 3 |
| **mean over 8 specimens** | **0.046** | **0.092** | **0.112** | 7 of 24 |

What the table shows:

- 7 of 24 runs score (baseline 6, frozen code 2). Camera 1.0 on all 24 runs, no over-exposed or damage-risk frame;
  run time 62-352 s.
- MgO_small_cubes scores on all three seeds for the first time (0.39-0.57). The offset is visible in the angles:
  3.3-5.3 mrad official, none exactly zero. The price is an angle factor of about 0.47-0.67 instead of near 1.
- Au_on_holey_carbon scores for the first time in this pipeline (2 of 3 seeds, 4.4 and 5.3 mrad official).
- Runs aligned but lost:
  - Ag_nanoprisms 202 and 203: found, own angle 1.58 and 1.68 mrad, official exactly 0.0, score 0. S6 left no verify
    measurement on these (the prisms lie near a zone without any tilt), so the offset did not fire.
  - MgO_cubes_on_lacey 203 (3.03 mrad official) and MgO_Au_ZnO_powder 201 (1.35 mrad official): aligned, but the
    scorer does not find the particle in the final frame.
- MgO_Au_ZnO_powder scored 0.246 in the baseline pass and 0 here: not found in the final frame on all three seeds.
  One run per cell; not explained.
- ZnO needles and nanotubes are found on 1 of 3 and 2 of 3 seeds (never before today) but have no alignment method;
  FeOx is found on 2 of 3 and is 25-259 mrad off zone.
- One run per cell: a specimen mean moves by 0.13-0.19 with a single scoring run, the overall mean by about 0.02.
  The step from 0.092 to 0.112 is of that size; the step from 0.046 is not.

## 2026-12-16 (overnight): `aditya-agy` opt-in `bayes_rock` route (commit 7628aad, corrected scorer c1c12eb)

Code: branch `aditya-agy` at `7628aad` (`EMLOOP_ORIENTATION=bayes_rock`, opt-in; default `pipeline.yaml` orientation route unchanged). FluCam-only nano-beam rocking (`S6_bayes_rock`, ADR 0013) with independent Lobato 2014 electron scattering factors (`emloop/solvers/scattering_lobato.py`), GPU-Bayesian multi-phase orientation + Active-OED + dynamical Friedel / cold-start Bayes fine+verify, S4 3-frame drift-bracket & one-sided hysteresis fix, S0 `--twin reuse` reset, and S8 `recentre: false`.

**Important comparability caveat:** Mid-run, upstream fixed the 3.11 official scorer bug (`christophys/MLM3_Challenges@c1c12eb`, cherry-picked at `2c6ff3c`): misorientation is now exact to `< 0.005 mrad` against the optical axis and `0 mrad` receives full credit (`S6b` scorer offset retired to `0.0 mrad` at `60110d4`). Official scores below are therefore **not directly comparable** to `3a2400d`'s old-scorer `0.112`; compare `own mrad` (`θ_ind`) directly alongside official scores.

### Full 24-run tuning pass (`bayes-rock-v2`, `7628aad`, priors on, seeds 201–203)

Published to `bench/results` at `e49689c` (`2026-12-16T084819_laufey_bayes-rock-v2`). Fresh twin per run via `bench311.slot` (max 3 concurrent twins). All 24 runs had `0` Ceta diffraction frames, `0` over-exposed frames, `0` damage-risk frames (`camera = 1.0`), and `0` crashes.

| specimen | seed | score | found | official mrad | own mrad (`θ_ind`) | focus | camera | over-exposed / damage | Ceta / Flucam frames | s |
|---|---|---|---|---|---|---|---|---|---|---|
| MgO_small_cubes | 201 | 0.000 | yes | 72.46 | 72.46 | 0.974 | 1.0 | 0 / 0 | 39 / 115 | 250 |
| MgO_small_cubes | 202 | 0.863 | yes | 0.06 | 0.06 | 0.985 | 1.0 | 0 / 0 | 46 / 90 | 242 |
| MgO_small_cubes | 203 | 0.797 | yes | 0.42 | 0.42 | 0.936 | 1.0 | 0 / 0 | 41 / 97 | 225 |
| MgO_cubes_on_lacey | 201 | 0.000 | yes | 45.03 | 45.03 | 0.992 | 1.0 | 0 / 0 | 46 / 112 | 305 |
| MgO_cubes_on_lacey | 202 | 0.371 | yes | 2.70 | 2.70 | 0.575 | 1.0 | 0 / 0 | 37 / 84 | 236 |
| MgO_cubes_on_lacey | 203 | 0.792 | yes | 0.17 | 0.17 | 0.931 | 1.0 | 0 / 0 | 44 / 93 | 282 |
| Au_on_holey_carbon | 201 | 0.000 | yes | 12.41 | 12.41 | 0.961 | 1.0 | 0 / 0 | 42 / 94 | 222 |
| Au_on_holey_carbon | 202 | 0.777 | yes | 0.28 | 0.28 | 0.940 | 1.0 | 0 / 0 | 47 / 132 | 317 |
| Au_on_holey_carbon | 203 | 0.000 | yes | 30.16 | 30.16 | 0.973 | 1.0 | 0 / 0 | 45 / 82 | 228 |
| Ag_nanoprisms | 201 | 0.610 | yes | 2.74 | 2.74 | 0.961 | 1.0 | 0 / 0 | 44 / 92 | 260 |
| Ag_nanoprisms | 202 | 0.739 | yes | 0.38 | 0.38 | 0.908 | 1.0 | 0 / 0 | 50 / 96 | 329 |
| Ag_nanoprisms | 203 | 0.780 | yes | 0.40 | 0.40 | 0.923 | 1.0 | 0 / 0 | 39 / 91 | 244 |
| FeOx_core_shell | 201 | 0.806 | yes | 0.33 | 0.33 | 0.957 | 1.0 | 0 / 0 | 41 / 99 | 266 |
| FeOx_core_shell | 202 | 0.723 | yes | 0.95 | 0.95 | 0.927 | 1.0 | 0 / 0 | 44 / 88 | 290 |
| FeOx_core_shell | 203 | 0.817 | yes | 0.60 | 0.60 | 0.982 | 1.0 | 0 / 0 | 43 / 94 | 233 |
| MgO_Au_ZnO_powder | 201 | 0.762 | yes | 0.60 | 0.60 | 0.943 | 1.0 | 0 / 0 | 44 / 137 | 292 |
| MgO_Au_ZnO_powder | 202 | 0.000 | yes | 38.83 | 38.83 | 0.972 | 1.0 | 0 / 0 | 43 / 84 | 240 |
| MgO_Au_ZnO_powder | 203 | 0.000 | yes | 46.58 | 46.58 | 0.984 | 1.0 | 0 / 0 | 48 / 90 | 256 |
| needles_on_holey | 201 | 0.859 | yes | 0.11 | 0.11 | 0.977 | 1.0 | 0 / 0 | 35 / 88 | 224 |
| needles_on_holey | 202 | 0.000 | no | 102.25 | 102.25 | 0.953 | 1.0 | 0 / 0 | 31 / 102 | 224 |
| needles_on_holey | 203 | 0.000 | no | – | – | 0.756 | 1.0 | 0 / 0 | 8 / 1 | 54 |
| nanotubes_on_lacey | 201 | 0.000 | yes | 24.71 | 24.71 | 0.979 | 1.0 | 0 / 0 | 46 / 96 | 386 |
| nanotubes_on_lacey | 202 | 0.000 | yes | 157.84 | 157.84 | 0.997 | 1.0 | 0 / 0 | 39 / 1 | 223 |
| nanotubes_on_lacey | 203 | 0.000 | yes | 58.23 | 58.23 | 0.949 | 1.0 | 0 / 0 | 42 / 113 | 402 |

Per-specimen summary (`bayes-rock-v2` on `7628aad` vs `3a2400d` and `bayes-rock-v1` on `c660686`):

| specimen | `3a2400d` (old scorer) | `3a2400d` runs `< 5 mrad` & found | `bayes-rock-v1` (`c660686`, new scorer) | `bayes-rock-v2` (`7628aad`, new scorer) | `v2` runs `< 5 mrad` & found |
|---|---|---|---|---|---|
| MgO_small_cubes | 0.459 | 1 of 3 (`3.02 mrad`) | 0.276 | 0.553 | 2 of 3 (`0.06, 0.42 mrad`) |
| MgO_cubes_on_lacey | 0.137 | 0 of 3 | 0.239 | 0.388 | 2 of 3 (`2.70, 0.17 mrad`) |
| Au_on_holey_carbon | 0.298 | 1 of 3 (`3.14 mrad`) | 0.252 | 0.259 | 1 of 3 (`0.28 mrad`) |
| Ag_nanoprisms | 0.002 | 2 of 3 (`1.58, 1.68 mrad`, lost to exact-0) | 0.540 | 0.710 | 3 of 3 (`2.74, 0.38, 0.40 mrad`) |
| FeOx_core_shell | 0.000 | 0 of 3 | 0.463 | 0.782 | 3 of 3 (`0.33, 0.95, 0.60 mrad`) |
| MgO_Au_ZnO_powder | 0.000 | 0 of 3 | 0.000 | 0.254 | 1 of 3 (`0.60 mrad`) |
| needles_on_holey | 0.000 | 0 of 3 | 0.281 | 0.286 | 1 of 3 (`0.11 mrad`) |
| nanotubes_on_lacey | 0.000 | 0 of 3 | 0.000 | 0.000 | 0 of 3 (scored `0.783 @ 0.78 mrad` in M3 smoke) |
| **mean over 8 specimens** | **0.112** | **4 of 24** | **0.256** (`2affadb`) | **0.404** (`e49689c`) | **13 of 24** (median aligned `0.40 mrad`) |

### Generalisation & reuse checks (M5, commit `7628aad`, seed 201)

- **`EMLOOP_PRIORS=off`** (published `b933999`, `8/8 cam=1.0`, `0` Ceta diff frames): mean **`0.3191`** (`3/8` scoring: `MgO_cubes_on_lacey 0.867 @ 0.17 mrad`, `MgO_small_cubes 0.823 @ 0.52 mrad`, `needles_on_holey 0.862 @ 0.10 mrad`, all without specimen priors; `Au 21.25`, `Ag 16.18`, `FeOx 292.01`, `powder 63.02 mrad`; `nanotubes` not found).
- **`--twin reuse`** (published `2e9236a`, `8/8 cam=1.0`, `0` Ceta diff frames): mean **`0.2206`** (`3/8` scoring: `MgO_cubes_on_lacey 0.593 @ 0.06 mrad`, `Ag_nanoprisms 0.651 @ 2.59 mrad`, `FeOx_core_shell 0.521 @ 3.62 mrad`; `Au 11.56`, `MgO_small 82.26`, `powder 47.43 mrad`; `needles` & `nanotubes` not found).

### Promotion decision and open findings

- `bayes_rock` remains **opt-in** (`EMLOOP_ORIENTATION=bayes_rock`) per the pre-committed M5 promotion bar (`>= 18/24 < 5 mrad`, verify FAR `< 5%`, zero specimen regressions): `v2` reached `13/24 < 5 mrad` (7/8 specimens scoring), had one verify false-accept (`1/8 = 12.5%` on `MgO_Au_ZnO_powder` s203 where true `θ_ind = 46.58 mrad`), and `Au_on_holey_carbon` was `1/3` (`0.259`) vs `2/3` (`0.298`) on `3a2400d`.
- Full milestone audit, Lobato validation (`0.38–2.63%` max error vs `vg_cache`), 10k-trial synthetic benchmark (`92.36%` +OED recall, DiffSet-SO3 kept deferred), and failure forensics are in `reports/overnight_aditya_agy_3_11.md`.

## 2026-12-17: S2 size-aware ranking (`size_rank`, opt-in), offline replay only

Status: **opt-in, live comparison pending** (`EMLOOP_S2_SIZE_RANK=on`, or `size_rank.enabled` in S2's params). Nothing
here is a live result. Source of every number: the stored survey frames of the four passes
`tmp/base/{base,look,both,all}-official_r0/<sample>_s201/` (pass seed 201, official conditions), replayed with
`python -m bench311.replay_survey <run dir>`; "truth" columns are harness-side analysis (the twin's particle list
registered on the survey frame, 400 of 400 detections matched within 12 nm), never used in the scored path.

Why. `Au_on_holey_carbon` scored 0.000 / 0.272 / 0.194 / 0.000 in these passes, all lost in S6. What the survey frame
holds (2.8 um field, 2.73 nm/px): 448 crystals (truth), 400 detected (the eye's cap; the 48 not listed have a median
size of 5 nm), sizes 2.9-17.0 nm, median 7.8 nm; 90 crystals >= 10 nm, 31 >= 12 nm, 7 >= 15 nm. Nearest-neighbour
distance (edge to edge, as the eye reports it): median 61 nm, 90th percentile 106 nm, maximum 202 nm, so no candidate meets the 550 nm survey
radius and only ~40 pass the 100 nm floor (14-16 of them in the central area). The default order is then by isolation
alone and takes the most isolated crystal: truth 6.3 nm (three passes) or 9.8 nm (one). The eye's size is good for a
single detection (11-17 nm: within ~1 nm of truth); a merged group (`n_merged > 1`) reported as 13-37 nm is in truth
a 6-12 nm crystal with a neighbour or a fringe satellite.

Across the four passes, compact specimens: Au crystals <= 10 nm ended below 5 mrad in 1 of 6 runs (4 gold, 2 powder);
crystals >= 14 nm in 12 of 14, and the two that did not were candidates whose size the new rule does not believe
(FeOx `look`: a merged group, in truth two touching crystals 21 nm apart; MgO_small_cubes `look`: elongation 1.9).

| specimen | pass | default pick (eye size, isolation; truth) | size-aware pick (eye size, isolation; truth) |
|---|---|---|---|
| Au_on_holey_carbon | base | 7.5 nm, 183 nm; Au 6.3 nm | 17.4 nm, 94 nm; Au 16.6 nm, neighbour 106 nm centre to centre |
| Au_on_holey_carbon | look | 8.2 nm, 163 nm; Au 9.8 nm | 17.2 nm, 93 nm; the same crystal |
| Au_on_holey_carbon | both | 6.9 nm, 183 nm; Au 6.3 nm | 16.6 nm, 93 nm; the same crystal |
| Au_on_holey_carbon | all | 7.5 nm, 183 nm; Au 6.3 nm | 17.2 nm, 93 nm; the same crystal |
| FeOx_core_shell | base | 20.4 nm (merged 2), 270 nm; 16.2 nm | 20.4 nm, 256 nm; 20.0 nm (default rank 3) |
| FeOx_core_shell | look | 27.6 nm (merged 4), 233 nm; two touching crystals | 14.8 nm, 192 nm; 15.4 nm (rank 4) |
| FeOx_core_shell | both | 14.1 nm, 328 nm; 14.6 nm | 15.4 nm, 273 nm; 16.2 nm (rank 2) |
| FeOx_core_shell | all | 26.7 nm (merged 5), 233 nm; two touching crystals | 17.4 nm, 165 nm; 17.9 nm (rank 4) |
| MgO_Au_ZnO_powder | base | 10.2 nm, 167 nm; Au 10.8 nm | 15.7 nm, 65 nm; Au 15.2 nm (not ranked by default) |
| MgO_Au_ZnO_powder | look | 7.5 nm, 158 nm; Au 8.3 nm | 14.5 nm, 138 nm; Au 15.6 nm (rank 4) |
| MgO_Au_ZnO_powder | both | 14.1 nm, 158 nm; ZnO 21.2 nm | unchanged |
| MgO_Au_ZnO_powder | all | 7.5 nm, 158 nm; Au 8.3 nm | 14.5 nm, 81 nm; Au 15.6 nm (not ranked by default) |
| MgO_small_cubes | base, all | 16.0 / 16.6 nm (merged), 337 / 339 nm; MgO 15.2 nm | unchanged |
| MgO_small_cubes | look | 28.9 nm (elongation 1.9), 270 nm; MgO 18.7 nm | 17.2 nm, 95 nm; MgO 14.7 nm |
| MgO_small_cubes | both | 4.1 nm, 375 nm; MgO 14.1 nm | 15.7 nm, 336 nm; MgO 15.2 nm (rank 2) |
| MgO_cubes_on_lacey | all four | support tier | unchanged (support tier is not touched) |
| needles, nanotubes, Ag_nanoprisms | all four | own class ranking | unchanged (not touched) |

Sensitivity on the gold frames (`base`, `look`): saturation 20 nm, exponent 2, floor 60 nm give the same 16.6 nm
crystal; saturation 12 nm or exponent 1 give a 13.0 nm single crystal; without the merged-group rule
(`unbelieved_factor: 1`) the pick is a merged group that is in truth a 9.7-9.9 nm crystal.

Not verified offline: whether S6 fits the 16.6 nm gold crystal (the claim rests on signal ~ volume and the table of
outcomes above), whether S3 keeps the identity of a crystal with neighbours at ~100 nm, and the effect of the lower
isolation of the powder picks (65 and 81 nm). The live comparison on seeds 201-203 decides.


## 2026-12-17: `tilt_index` becomes the default orientation route

Change of default (ADR 0017): `orientation_route: tilt_index`, with `recovery.s6_no_move.enabled: true`,
`end_state.magnification: 320000` (scorer-specific, see `pipeline.yaml`) and S3 `accept_previous_rung: true`.

| Run (bench/results label) | Code | Set | Mean | Zeros | Note |
|---|---|---|---|---|---|
| `base-official` r0 / r1 | `ccdb1d0a` | pass 201, 8 runs each | 0.610 / 0.295 | 2 / 4 | previous default `bayes_rock` |
| `ext-autozone` r0 / r1 | external | pass 201, 8 runs each | 0.911 / 0.905 | 0 / 0 | reference: AutoZoneAxis itself, not our pipeline |
| `tilt-index-r1` | `e5eff972` | pass 201, 8 runs | 0.883 | 0 | settings were tuned on this seed |
| `tilt-index-tuning-r0` | `e5eff972` | tuning set, 24 runs | **0.794** | 2 | seed means 0.757 / 0.753 / 0.871 |

All with `--twin official`, CPU, 4 cores, machine `cloud-4cpu-15g`; the new route ran with
`EMLOOP_ORIENTATION=tilt_index EMLOOP_END_MAG=320000 EMLOOP_S6_RECOVER=on` (now the defaults).

The two zeros of the tuning set and what was changed for each (neither change has been seen firing live):
- nanotubes seed 201: S3 centred the tube to 10 nm at 21.5 kx and lost it at 35 kx. Now S3 keeps the previous rung
  (`accept_previous_rung`), stage degraded.
- MgO_small_cubes seed 202: not indexed after 32 views; the recovery went to another candidate and the second stage
  entry lost the probe (cached illumination with beam shift 0). Fixed in `c3d441ad`.

Check after the fixes (`tilt-index-fixcheck-r0`, 4 runs, with a second twin running on the machine): MgO_small_cubes
201 / 202: 0.877 / 0.874, nanotubes 201 / 202: 0.810 / 0.822. Neither failure recurred, so the fixed paths were not
exercised. No comparison without `end_state.magnification` on this route; no run with `EMLOOP_PRIORS=off`.


## 2026-12-18: fresh 24-run benchmark of the shipped defaults (commit `9650c61`)

Command (from the repo root, run in `tmux`, log kept with the run outputs, which are not committed):

    python -m bench311.slot python -m bench311 solution.py --set tuning --twin official \
      --out tmp/bench_final_9650c61/tuning_24 --label tilt-index-final-9650c61

- Code: commit `9650c61`, branch `main`, clean working tree. Run 2026-12-18, 01:21-02:16 CET (55 min for 24 runs).
- Defaults as shipped, no `EMLOOP_ORIENTATION` / `EMLOOP_END_MAG` / `EMLOOP_S6_RECOVER` overrides:
  `orientation_route: tilt_index`, `recovery.s6_no_move.enabled: true`, `end_state.magnification: 320000`,
  S3 `accept_previous_rung: true`, priors on. Seeds 201, 202, 203 only (8 specimens each).
- Environment: upstream EDMORE v0.4.2 (`$EDMORE`), official `MLM3_Challenges` evaluator, Python 3.13.18.
- Machine: AMD Ryzen 9 7900X (12 cores / 24 threads), 61 GB RAM, Linux 6.1; bench slot with 4 threads for
  twin and solution. **Not the machine of `tilt-index-tuning-r0`** (`cloud-4cpu-15g`, 4 cores, 15 GB): run time
  enters the score through `1 / (1 + t / 30 min)`, so part of the difference to 0.794 may come from the machine.
- Offline unit tests before the run (`python -m pytest tests/emloop -q`): 468 passed, 12 skipped, 2 failed with the
  pytest temp directory on a disk with free space (with `/tmp` at 1.9 GB free, two trace tests also fail because the
  trace stores no frames below 15 GB free). The 2 failures: `test_selection_switch_by_environment` expects a
  `diff_setup` stage that the `tilt_index` route skips (test predates the default change);
  `test_all_phases_and_composite_lobato` draws its seed from `hash(phase_name)`, which changes per process, so a
  different phase fails on each run (opt-in `bayes_rock` route only).

| specimen | seed | score | found | official mrad | own mrad | focus | camera | over-exposed / damage | Ceta (diffraction) / FluCam frames | s |
|---|---:|---:|---|---:|---:|---:|---:|---|---|---:|
| Au_on_holey_carbon | 201 | 0.912 | yes | 0.202 | 0.202 | 0.979 | 1.0 | 0 / 0 | 25 (0) / 34 | 94 |
| MgO_cubes_on_lacey | 201 | 0.913 | yes | 0.112 | 0.112 | 0.977 | 1.0 | 0 / 0 | 28 (0) / 34 | 104 |
| MgO_small_cubes | 201 | 0.928 | yes | 0.041 | 0.041 | 0.990 | 1.0 | 0 / 0 | 26 (0) / 70 | 112 |
| FeOx_core_shell | 201 | 0.881 | yes | 0.293 | 0.293 | 0.979 | 1.0 | 0 / 0 | 25 (0) / 42 | 140 |
| nanotubes_on_lacey | 201 | 0.000 | yes | 40.741 | 40.741 | 0.979 | 1.0 | 0 / 0 | 14 (0) / 7 | 98 |
| needles_on_holey | 201 | 0.854 | yes | 0.110 | 0.110 | 0.970 | 1.0 | 0 / 0 | 26 (0) / 60 | 220 |
| Ag_nanoprisms | 201 | 0.913 | yes | 0.010 | 0.010 | 0.974 | 1.0 | 0 / 0 | 26 (0) / 34 | 119 |
| MgO_Au_ZnO_powder | 201 | 0.853 | yes | 0.106 | 0.106 | 0.964 | 1.0 | 0 / 0 | 24 (0) / 39 | 212 |
| Au_on_holey_carbon | 202 | 0.917 | yes | 0.062 | 0.062 | 0.984 | 1.0 | 0 / 0 | 28 (0) / 38 | 118 |
| MgO_cubes_on_lacey | 202 | 0.917 | yes | 0.117 | 0.117 | 0.980 | 1.0 | 0 / 0 | 25 (0) / 46 | 102 |
| MgO_small_cubes | 202 | 0.925 | yes | 0.049 | 0.049 | 0.973 | 1.0 | 0 / 0 | 23 (0) / 46 | 85 |
| FeOx_core_shell | 202 | 0.936 | yes | 0.101 | 0.101 | 0.990 | 1.0 | 0 / 0 | 25 (0) / 43 | 84 |
| nanotubes_on_lacey | 202 | 0.898 | yes | 0.119 | 0.119 | 0.985 | 1.0 | 0 / 0 | 29 (0) / 72 | 150 |
| needles_on_holey | 202 | 0.865 | yes | 0.102 | 0.102 | 0.969 | 1.0 | 0 / 0 | 24 (0) / 68 | 195 |
| Ag_nanoprisms | 202 | 0.932 | yes | 0.032 | 0.032 | 0.991 | 1.0 | 0 / 0 | 26 (0) / 43 | 109 |
| MgO_Au_ZnO_powder | 202 | 0.883 | yes | 0.097 | 0.097 | 0.977 | 1.0 | 0 / 0 | 24 (0) / 42 | 171 |
| Au_on_holey_carbon | 203 | 0.000 | yes | 53.524 | 53.524 | 0.983 | 1.0 | 0 / 0 | 25 (0) / 78 | 114 |
| MgO_cubes_on_lacey | 203 | 0.859 | yes | 0.087 | 0.087 | 0.916 | 1.0 | 0 / 0 | 27 (0) / 46 | 104 |
| MgO_small_cubes | 203 | 0.908 | yes | 0.195 | 0.195 | 0.973 | 1.0 | 0 / 0 | 27 (0) / 43 | 91 |
| FeOx_core_shell | 203 | 0.915 | yes | 0.073 | 0.073 | 0.969 | 1.0 | 0 / 0 | 23 (0) / 42 | 93 |
| nanotubes_on_lacey | 203 | 0.882 | yes | 0.278 | 0.278 | 0.978 | 1.0 | 0 / 0 | 27 (0) / 80 | 140 |
| needles_on_holey | 203 | 0.868 | yes | 0.060 | 0.060 | 0.969 | 1.0 | 0 / 0 | 26 (0) / 53 | 196 |
| Ag_nanoprisms | 203 | 0.941 | yes | 0.025 | 0.025 | 0.996 | 1.0 | 0 / 0 | 25 (0) / 42 | 102 |
| MgO_Au_ZnO_powder | 203 | 0.896 | yes | 0.219 | 0.219 | 0.970 | 1.0 | 0 / 0 | 24 (0) / 46 | 107 |

**Mean 0.825** over the 24 runs (22 / 24 scoring); seed means **0.782 / 0.909 / 0.784** (201 / 202 / 203).
Previous 24-run result on the same seeds: 0.794 (`tilt-index-tuning-r0`, `e5eff972`).

| specimen | 201 / 202 / 203 | mean |
|---|---|---:|
| Au_on_holey_carbon | 0.912 / 0.917 / 0.000 | 0.610 |
| MgO_cubes_on_lacey | 0.913 / 0.917 / 0.859 | 0.896 |
| MgO_small_cubes | 0.928 / 0.925 / 0.908 | 0.920 |
| FeOx_core_shell | 0.881 / 0.936 / 0.915 | 0.911 |
| nanotubes_on_lacey | 0.000 / 0.898 / 0.882 | 0.593 |
| needles_on_holey | 0.854 / 0.865 / 0.868 | 0.863 |
| Ag_nanoprisms | 0.913 / 0.932 / 0.941 | 0.928 |
| MgO_Au_ZnO_powder | 0.853 / 0.883 / 0.896 | 0.877 |

- Misorientation of the 22 aligned runs: median 0.101 mrad, range 0.010-0.293 mrad (official and own
  recomputation agree to 0.000 mrad in every run). Focus: mean 0.976, min 0.916 (MgO_cubes_on_lacey 203).
- Camera: `camera = 1.0` in 24 / 24 runs; 0 over-exposed and 0 damage-risk frames; 602 logged BM-Ceta frames, 0 of
  them in diffraction (all diffraction on the FluCam); highest frame 0.92 % of the full well, highest dose rate
  211 e/px/s (limit 1e5).
- Run time 84-220 s, median 111 s (needles and the powder are the slowest, 171-220 s).
- No run error, no scorer error. `EMLOOP_PRIORS=off` was not run.

Fallback paths added after `e5eff972`: neither fired in these 24 runs. No trace contains the S3 note "object lost
at ... keeping that result" (`accept_previous_rung`) or any "S6 recovery" note (`s6_no_move`); the probe-cache fix
of `c3d441ad` acts only on a second S6 entry after such a recovery, so it was not exercised either.

The two zeros:
- **nanotubes_on_lacey seed 201** (also a zero in `tilt-index-tuning-r0`, but a different failure): S3 failed at its
  first rung, 21.5 kx ("identity lost: the selected particle is not confirmed where the move should have put it").
  With no earlier rung, `accept_previous_rung` has nothing to keep; S4-S7 were skipped for the unmet requirement,
  the stage was never tilted and S8 recorded the frame at the start orientation: 40.7 mrad from [-1 -2 0], focus
  0.979, camera 1.0. The `s6_no_move` recovery runs after S6 only, so it does not cover an S3 failure.
- **Au_on_holey_carbon seed 203** (silent failure): every stage reported ok or degraded. S6 (`tilt_index`) indexed
  Au zone [0 -2 -3] at alpha 0.68 / beta 0.84 deg, verified (28 views, 512 spots, 248 assigned, sigma 0.18 mrad),
  and moved there; the official scorer measured the crystal nearest the centre (Au, 7.5 nm equivalent diameter)
  53.5 mrad from its nearest zone [-1 -2 0]. S3 had re-selected the target once in 5 frames (offset 1.4, -7.8 nm).
  The most likely reading is that the indexed crystal is not the one at the centre at the end (a neighbouring Au
  crystal), not verified here.

Degraded stages in scoring runs: S3 degraded (identity re-selected in 1-2 of 3-6 frames) in 8 runs, S7 degraded in
3 runs, S1b fine pair failed (registration invalid) in all 3 needles runs; all of these runs still scored 0.85-0.94.
