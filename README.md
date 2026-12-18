# Autonomous TEM Nanoparticle Search & Zone-Axis Alignment (Challenge 3.11)

**`emloop`** is a modular, hardware-safe autonomous control pipeline for the EDMORE Talos 300 kV TEM digital twin (Challenge 3.11). Starting from an uncalibrated column with unknown specimen height (15–45 um), unknown beam tilt, and arbitrary crystal orientation across 8 nanoparticle specimens, `solution.py` autonomously locates an isolated crystal, centres it across magnifications, indexes its 3D orientation from stage-tilt diffraction, aligns the nearest low-index zone axis (`|u|, |v|, |w| <= 3`), focuses to Scherzer defocus while compensating specimen drift, and records an atomic-resolution HRTEM image.

**Headline results (`tilt_index` route, default; commit `9650c61`, `--twin official`, shipped defaults):**
- **0.825 mean official score** across the full 24-run tuning set (`tilt-index-final-9650c61`, 8 specimens x 3 seeds `201–203`; seed means `0.782 / 0.909 / 0.784`, 22 of 24 runs scoring; median misorientation `0.10 mrad` on aligned runs). Previous 24-run result: `0.794` (`e5eff972`), on a different machine.
- **0.883 mean official score** on the 8-specimen pass (`tilt-index-r1`, seed `201`, 0 zeros of 8; settings tuned on this seed).
- **Zero-damage camera operation:** strict `CameraGuard` dose accounting and FluCam-only diffraction achieved `camera = 1.0` with `0` over-exposed or damage-risk frames across all 136 post-breaker logged live runs (`0efe6a7`/`b6043a0`, `3a2400d`, `bayes-rock-v1`, `bayes-rock-v2`, priors-off / twin-reuse checks, and the 24 runs of `tilt-index-final-9650c61`).
- **Self-calibrated through the API:** 4 of 5 instrument constants used by `tilt_index` are measured directly through the vendor microscope API without reading twin ground truth ([`emloop/calibrate/`](emloop/calibrate/), [`reports/calibration_own_3_11.md`](reports/calibration_own_3_11.md)).

Score per run: `found x images x max(0, 1 - theta/10 mrad) x focus x camera / (1 + t/30 min)`; the challenge score is the mean over the 8 specimens. Entry point: [`solution.py`](solution.py) -> [`emloop/`](emloop/).

---

## Atomic-Resolution Showcase (Fully Autonomous, Zero Operator Input)

To demonstrate that the aligned, focused crystals yield genuine atomic-resolution images (beyond the low-dose 660 kx challenge frame), an optional post-run showcase stage condenses the beam onto the field (~36 nm radius), corrects objective astigmatism on adjacent amorphous carbon using Thon-ring FFT fits, and records a single 10 s, 1024 x 1024 px frame at **1,350,000x** (`0.0421 nm/px`, 43.1 nm field of view) without changing specimen tilt:

![MgO and carbon nanotube autonomous atomic-resolution HRTEM showcase](reports/showcase_3_11/panel_all.png)

*Left: full 43.1 nm frame with crop box. Middle: 5.4 nm native-resolution crop showing atomic lattice fringes. Right: full-frame FFT with Friedel-pair lattice spacings circled. Individual figures: [MgO cube](reports/showcase_3_11/mgo_small_cubes_s201.png) and [carbon nanotube](reports/showcase_3_11/nanotubes_s203.png). Full acquisition details: [`reports/showcase_hrtem_3_11.md`](reports/showcase_hrtem_3_11.md).*

- **MgO cube (`MgO_small_cubes`, seed 201):** aligned within **0.13 mrad** of the `[001]` zone axis; objective astigmatism reduced from **256 nm to 3 nm**; resolves MgO `{200}` (0.211 nm), `{220}` (0.149 nm), `{400}` (0.105 nm), and `{420}` (0.094 nm) at `942 e/A^2`.
- **Carbon nanotube (`nanotubes_on_lacey`, seed 203):** automatically locates a segment suspended over vacuum; objective astigmatism reduced from **272 nm to 4 nm**; resolves graphite `{002}` (0.335 nm), `{004}` (0.168 nm), and in-plane `{110}` (0.123 nm) at `610 e/A^2`.
- *Note:* The showcase capture is a demonstration extension (adding 196–368 s wall time) and is separate from the scored Challenge 3.11 run.

---

## How `emloop` Works: 5-Block Architecture

`emloop` separates perception (**Eyes**), pixel-free physics (**Solvers**), sequential decision policy (**Stages**), orchestration (**Supervisor & Recovery**), and hardware safety (**CameraGuard** wrapping the sole **AutoScript TEM** boundary). Every hardware command and frame is recorded to `trace.jsonl` for offline replay and audit.

![emloop 5-Block Architecture and Workflow](docs/figures/emloop_workflow.png)

1. **Column Prep & Height (`S0`, `S0b`, `S1`, `S1b`):** resets column state, nulls hidden beam tilt and calibrates the diffraction origin across multiple camera lengths on FluCam, then removes the initial 15–45 um eucentric height offset down to a few-nanometre residual.
2. **Search & Centring (`S2`, `S3`):** surveys at 21.5 kx under defocus using morphology-specific detectors, queues ranked backup targets, and centres the selected crystal from 59 kx to 150 kx with patch-correlation identity locking.
3. **3D Diffraction Orientation (`S6`, `tilt_index`):** forms a 17–23 nm probe, acquires a stage-tilt FluCam diffraction survey with periodic cross-scan drift tracking, solves the 3D crystal orientation with an ambiguity guard, and executes a single stage move to the nearest low-index zone axis.
4. **Focus & HRTEM (`S7`, `S8`):** re-centres the aligned crystal, runs a symmetric 8-frame beam-tilt focus series at 320 kx to separate defocus from drift, and acquires a dose-verified 660 kx Scherzer HRTEM frame (`<= 0.2 nm/px`) before stepping to the 320 kx end state.
5. **Hardware Safety, Orchestration & API Calibration (foundation):** `CameraGuard` authorizes every frame against dose limits around `autoscript_tem.py`; the Supervisor enforces budgets, triggers S6 candidate recovery on 0-move failure, and guarantees a saved final image; `emloop/calibrate/` measures instrument responses directly via the API.

---

## The Microscopy Physics Behind Each Step

![How emloop Solves Each Microscopy Problem](docs/figures/emloop_microscopy_physics.png)

### A. Why eucentric height and beam tilt come first (`S0b`, `S1`, `S1b`)
In a real TEM, a nanoparticle sitting 20–40 um off the eucentric plane walks hundreds of nanometres laterally as soon as the goniometer tilts, leaving a 20 nm diffraction probe immediately. `emloop` solves this in two layers before searching for crystals:
- **Multi-camera-length beam-tilt null (`S0b`):** On FluCam, the transmitted beam position shifts with camera length `L` as `c(L) = p/L + tau`. Measuring `c(L)` at 0.235, 0.59, and 0.295 m separates projector shift `p` from true illumination tilt `tau`, allowing both to be nulled cleanly without relying on vendor rotation-centre routines.
- **Coarse-to-fine eucentricity (`S1` + `S1b`):** A 21.5 kx `5 mrad` beam-tilt triple removes the bulk 15–45 um height offset, and crossed `+-5 deg` stage-tilt pairs at 46 kx measure specimen walk `s = z_E sin(Delta alpha)` to refine eucentric height down to a `2 nm` sigma floor (`5 nm` verify tolerance).

### B. Finding and keeping the right crystal (`S2`, `S3`)
At Gaussian focus, small nanoparticles lose phase contrast against carbon support film. `S2` surveys at 21.5 kx with `-20 um` defocus so Fresnel fringes make particles clearly visible, then arbitrates across morphology-specific eyes: Laplacian-of-Gaussian blobs + facet scoring for cubes/spheres (`ParticleEye`, `FacetEye`), plate detection (`PlateEye`) for Ag nanoprisms, and ridge detection (`RidgeEye`) for needles and nanotubes. Targets are ranked by isolation and confidence, with runner-ups saved in a backup queue for recovery. During magnification climb (`59 kx -> 150 kx`), `S3` locks onto the chosen crystal using `IdentityEye` (masked scene shift + patch normalized cross-correlation + `5 nm` reversal deadband) so noisy stage moves never swap the target for a nearby neighbour.

### C. Why 3D stage-tilt indexing beats small-angle beam rocking (`S6`, `tilt_index`)
A crystal starting 60–120 mrad away from any low-index zone axis often produces 0 or 1 Bragg reflections inside a stationary 35 mrad beam-rocking cone. `tilt_index` instead condenses a calibrated 17–23 nm probe onto the crystal (compensated for diffraction image shift) and samples an 88-point stage-tilt circle (`0.1643 rad`, ~9.4 deg) strictly on the FluCam (zero Ceta diffraction frames). Every 5 views, a 4-point `+-15 nm` cross-scan tracks the peak Bragg intensity to keep the probe centred on the drifting crystal. Observed spots are projected onto the Ewald sphere, Friedel-folded, matched in 3D via pair-seeded Kabsch alignment, and refined with a weighted free-scale position fit plus leave-one-out verification. An explicit ambiguity gate demands more views whenever a rival orientation reaches `>= 80%` support (`> 1.0 mrad` away). Only when verified does the stage execute a single one-sided move (`0.3 deg` backlash pre-step) onto the nearest reachable zone (`|u|, |v|, |w| <= 3`). If S6 cannot index without moving, the Supervisor switches to the next queued S2 candidate (up to 1 recovery).

> **Alternative opt-in route (`bayes_rock`):** Setting `EMLOOP_ORIENTATION=bayes_rock` ([`emloop/stages/bayes_rock.py`](emloop/stages/bayes_rock.py)) runs stationary FluCam nano-beam rocking with Lobato two-beam dynamical scattering ([`emloop/solvers/scattering_lobato.py`](emloop/solvers/scattering_lobato.py)) and Bayesian Active-OED. `tilt_index` is the default because wide stage tilts reliably capture 3D Bragg vectors even far from a zone axis (`0.794` mean over 24 runs vs. `0.610 / 0.295` on pass 201 for `bayes_rock`).

### D. Decoupling defocus from drift and protecting the camera (`S7`, `S8`, `CameraGuard`)
At 320 kx, specimen drift (`0.15–0.5 nm/s`) masquerades as beam-tilt image shift and corrupts simple two-frame autofocus. `S7` therefore acquires 8 symmetric beam-tilt frames (`+-5, +-10 mrad`) at `+150 nm` overfocus and jointly fits defocus `D` and linear drift velocity `v` (`shift = D * tilt + v * t`), reducing defocus error from `22–42 nm` (height-only) to a few nanometres. `S8` then moves to Scherzer defocus (`-1.2 sqrt(C_s lambda)`) minus the measured offset, verifies the dose rate at 150 kx, and captures the 660 kx final frame (`<= 0.2 nm/px`). Every frame request across the entire pipeline passes through `CameraGuard.authorize()`, which tracks cumulative and per-frame dose limits and guarantees zero over-exposed or damaged camera frames.

---

## Benchmark Results & API Calibration

### Score Progression on Challenge 3.11

All `tilt_index` and `base-official` runs below used `--twin official` on CPU (4 cores, `cloud-4cpu-15g`). `tilt-index-r1` and `tilt-index-tuning-r0` ran with `EMLOOP_ORIENTATION=tilt_index`, `EMLOOP_END_MAG=320000`, and `EMLOOP_S6_RECOVER=on` (now defaults); `tilt-index-fixcheck-r0` additionally includes S3 `accept_previous_rung: true` and commit `c3d441ad`. `tilt-index-final-9650c61` ran the shipped defaults without any override on a different machine (AMD Ryzen 9 7900X, 4 threads per bench slot); run time enters the score, so part of its difference to `0.794` may come from the machine. Source: [`reports/results_3_11.md`](reports/results_3_11.md).

> **Scorer comparability note:** Upstream fixed a scorer bug at `christophys/MLM3_Challenges@c1c12eb` (cherry-picked at `2c6ff3c`) so exact `0 mrad` alignment receives full credit instead of `0`. Pre-fix scores (`f13191c`, `3a2400d`) are therefore not directly comparable to post-fix scores (`bayes-rock-*`, `tilt-index-*`).

| Milestone / Run | Code | Coverage | Mean Score | Scoring Runs | Notes |
|---|---|---|---:|---:|---|
| Frozen overnight baseline | `f13191c` | 24 runs (8 x 3) | `0.046` | `2 / 24` | Pre-fix scorer; 3 over-exposed frames in 56 runs |
| Shape eyes + post-breaker merge | `3a2400d` | 24 runs (8 x 3) | `0.112` | `7 / 24` | Pre-fix scorer; `camera = 1.0` (0 over-exposed) |
| `bayes-rock-v2` (FluCam rocking) | `7628aad` | 24 runs (8 x 3) | `0.404` | `13 / 24` | Fixed scorer; `0.40 mrad` median aligned; `camera = 1.0` |
| `base-official` (`bayes_rock`, r0 / r1) | `ccdb1d0a` | pass 201 (8 each) | `0.610 / 0.295` | `6 / 8`, `4 / 8` | Previous default under `--twin official` |
| **`tilt-index-r1` (now default route)** | **`e5eff972`** | **pass 201 (8 runs)** | **`0.883`** | **`8 / 8`** | **0 zeros**; settings tuned on seed 201 |
| **`tilt-index-tuning-r0` (now default)** | **`e5eff972`** | **24 runs (8 x 3)** | **`0.794`** | **`22 / 24`** | Seed means `0.757 / 0.753 / 0.871`; 2 zeros |
| `tilt-index-fixcheck-r0` (post-fix check) | post-`c3d441ad` | 4 targeted runs | - | `4 / 4` | `MgO_small_cubes` 201/202: `0.877 / 0.874`; `nanotubes` 201/202: `0.810 / 0.822` |
| **`tilt-index-final-9650c61` (latest, shipped defaults)** | **`9650c61`** | **24 runs (8 x 3)** | **`0.825`** | **`22 / 24`** | Seed means `0.782 / 0.909 / 0.784`; 2 zeros (`nanotubes` s201, `Au` s203); `camera = 1.0` in 24 / 24 |

### Independent API-Only Instrument Calibration (`emloop/calibrate/`)

Rather than relying on external instrument constants, [`emloop/calibrate/`](emloop/calibrate/) measures microscope responses directly through the AutoScript API without ground truth ([`reports/calibration_own_3_11.md`](reports/calibration_own_3_11.md), stored in [`emloop/configs/instruments/edmore_talos_300kv.yaml`](emloop/configs/instruments/edmore_talos_300kv.yaml)):
- **Flucam diffraction screen width:** `20.0004` / `20.0007 +- 0.0005 mm` across 5 camera lengths (stored `20.0 mm`, `calibrated`).
- **Diffraction shift -> pattern position:** `0.0040000 mm/nm` (`250.00 nm/mm`, rotation `< 0.001 deg`, `calibrated`).
- **Image shift -> beam position in diffraction:** gain `0.209`, rotation `-36.2 deg` via diffraction cross-scans with drift fit (`0.3–1.2 nm` residual on MgO, `calibrated`; notably `84.3 deg` apart from the `-120.5 deg` imaging-mode view shift).
- **Probe radius law (spot 5, C2 `50 um`):** crossover `Ic = 0.478600–0.478602`, slope `8752 nm/unit` (`0.10–0.12 nm` rms, `calibrated`).
- **Post-tilt drift decay time:** weakly constrained across 4 series (`99 s` to `> 280 s`), so `120.0 s` remains unchanged and labelled `external` in `pipeline.yaml` (used only by recovery and off-by-default `drift_lead`).

### Known Limitations & Open Caveats

- **Untested ablations on `tilt_index`:** No comparison without the scorer-specific `end_state.magnification: 320000`, no `EMLOOP_PRIORS=off` sweep, and no `--twin reuse` or held-out seed pass have been run yet on `tilt_index` ([`reports/results_3_11.md`](reports/results_3_11.md)).
- **Remaining zeros (`tilt-index-final-9650c61`):** `nanotubes` s201 failed at the first S3 rung (21.5 kx), where `accept_previous_rung` has nothing to keep and the `s6_no_move` recovery (after S6 only) does not apply, so the stage was never tilted; `Au_on_holey_carbon` s203 is a silent failure: S6 indexed and verified a zone, but the scorer measured the crystal at the centre `53.5 mrad` off, most likely a neighbouring crystal.
- **Unexercised post-fix paths:** S3 `accept_previous_rung`, the `s6_no_move` recovery and the `c3d441ad` probe-cache fix did not fire in the 24 runs of `tilt-index-final-9650c61` (nor in `tilt-index-fixcheck-r0`), so they have still not been observed working live.
- **Run-to-run variance:** Single runs per specimen-seed cell show variance across twin realizations (e.g., `base-official` r0 vs. r1 on `ccdb1d0a`: `0.610` vs. `0.295`; `MgO_small_cubes` s202 scored `0.925` here after a zero in `tilt-index-tuning-r0`).

---

## Quickstart & Key Entry Points

Live twin runs target Linux (Python 3.13) and require an external upstream EDMORE v0.4.2 checkout (`$EDMORE`) plus the licensed AutoScript wheels and the official `MLM3_Challenges` evaluator.

```bash
# 1. Install core Python dependencies (+ AutoScript wheels from $EDMORE)
pip install -r requirements.txt
pip install "$EDMORE"/vendor/talos-twin/wheels/*.whl

# 2. Run offline unit tests
python -m pytest tests/emloop -q

# 3. Run via the official MLM3_Challenges evaluator (against a running EDMORE twin)
EDMORE=/path/to/EDMORE-upstream python -m mlm3.zone_axis /path/to/solution.py --seed 2026 --out tmp/za_runs

# 4. Run API-only instrument calibration against a live microscope server
python -m emloop.calibrate --host 127.0.0.1 --port 7524 --out tmp/cal_run
```

**Key directories:** [`solution.py`](solution.py) & [`solution_showcase.py`](solution_showcase.py) (entry points) · [`emloop/`](emloop/README.md) (`eyes/`, `solvers/`, `stages/`, `supervisor/`, `instrument/`, `calibrate/`, `configs/`) · [`bench311/`](bench311/README.md) (benchmark & calibration harness) · [`tests/emloop/`](tests/emloop/) (offline unit tests) · [`reports/`](reports/) ([`results_3_11.md`](reports/results_3_11.md), [`calibration_own_3_11.md`](reports/calibration_own_3_11.md), [`showcase_hrtem_3_11.md`](reports/showcase_hrtem_3_11.md)).

---

## Method Provenance & References

**Disclosure on `tilt_index` (day-2 orientation update):**
During web research on day 2 aimed at improving our existing orientation module, our coding agents encountered a public repository (`mrg9904/EDMORE-automation`, branch `AutoZoneAxis`, Hanyu Fu, commit `71e1612`) and studied its stage-tilt diffraction indexing approach. A team developer reviewed those ideas with the agents and used them to guide our own `tilt_index` implementation. Only during a later round of research near the end of the hackathon did we realize that this repository belonged to a fellow hackathon participant.

- **No code was copied.** All code in this repository was written independently.
- **Unambiguously original work (built prior to the day-2 `tilt_index` update):** `emloop`'s eye, configuration, solver, and stage architecture; `CameraGuard` and hardware-safety accounting; supervisor recovery; particle search (`S2`), centring (`S3`), focus (`S7`), and imaging (`S8`) stages; API-only instrument calibration (`emloop/calibrate/`); and the earlier `bayes_rock` orientation route.
- **Unaudited boundary on day-2 ideas:** Within the `tilt_index` update, we added solver and tracking components (weighted free-scale position fit, ambiguity rule, and diffraction probe tracking), but we have not yet had time to perform a full idea-by-idea audit separating which orientation-indexing concepts originated from `mrg9904/EDMORE-automation` versus other public literature and repositories.

**Literature references:**
- Zhang et al., *Ultramicroscopy* 211, 112941 (2020): referenced for building the diffraction orientation solver.
- I. Lobato and D. Van Dyck, *Acta Cryst.* A 70, 636–649 (2014): neutral-atom electron scattering factors implemented in [`emloop/solvers/scattering_lobato.py`](emloop/solvers/scattering_lobato.py) for the opt-in `bayes_rock` route and crystal phase tables.
