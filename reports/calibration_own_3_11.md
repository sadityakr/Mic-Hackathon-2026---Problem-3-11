# 3.11: own calibration of the `tilt_index` instrument responses (2026-12-17)

The opt-in route `tilt_index` used instrument numbers taken from an external solution's source. They are now measured
by us through the vendor API with `emloop.calibrate` (harness: `python -m bench311.calibrate`), without ground truth
and without reading twin or external source code. Four of five quantities are measured and stored with status
`calibrated`; the drift decay time is only weakly constrained and keeps its old value.

Tool: `emloop/calibrate/` (procedures, runner, CLI), `emloop/solvers/calibration.py` (fits),
`emloop/configs/calibrate.yaml` (settings), `bench311/calibrate.py` (starts the twin through `bench311.slot`).
Every run writes `trace.jsonl`, frames, `calibration.json` and `calibration.md`. Runs are under
`/home/user/live/cal_own/` (not in the repository).

## Results

| # | quantity | old value (external) | measured | stored | runs |
|---|---|---|---|---|---|
| 1 | Flucam screen width in diffraction | 20.0 mm | 20.0004 ± 0.0005 mm; 20.0007 ± 0.0005 mm | 20.0 mm, `calibrated` | run1, run4 |
| 2 | diffraction shift -> pattern position | 0.004 mm/nm (250 nm/mm), no rotation | 0.0040000 and 0.00400005 mm/nm (250.00 nm/mm), rotation < 0.001° | 0.004 mm/nm, `calibrated` | run1, run4 |
| 3 | image shift -> beam position (compensation in diffraction) | gain 0.209, −36.09° | 0.2086 ± 0.0003, −36.19 ± 0.07°; 0.2096 ± 0.0006, −36.24 ± 0.18° | 0.209, −36.2°, `calibrated` | run3, run6 |
| 4 | probe radius law, spot 5, C2 50 µm | crossover 0.4786, 8732.8 nm/unit | crossover 0.478601 / 0.478600 / 0.478602 (± 5e-6); 8752.4 / 8751.5 / 8752.3 nm/unit (± 7) | 0.4786, 8752 nm/unit, `calibrated` | run1, run2, run4 |
| 5 | drift decay time after a tilt step | 120 s | 99 s (90–112), 149 s (132–174), 174 s (159–198); a fourth series > 280 s, not constrained | 120 s unchanged, labelled external / not confirmed | run1, run4 |

Runs: run1 `run1_mgo_s201` (MgO_small_cubes seed 201, all procedures of the first tool version), run2
`run2_mgo_s201_probe`, run3 `run3_mgo_s201_diff`, run4 `run4_au_s202` (Au_on_holey_carbon seed 202, all six
procedures), run5 `run5_mgo_s203_diff` (failed, see below), run6 `run6_mgo_s203_diff` (MgO_small_cubes seed 203).

## Methods

1. **Screen width.** Position of the transmitted beam on the screen camera under beam-tilt steps of ±1.5 and ±3 mrad
   on both axes at camera lengths 0.235, 0.295, 0.38, 0.59 and 0.73 m; 2×2 least-squares response per camera length.
   The measured mrad per pixel equals the frame metadata pixel size (ratio 1.0000, spread 1e-4).
2. **Diffraction shift.** Position of the transmitted beam under ±400 and ±800 nm steps on both axes at camera
   lengths 0.235, 0.295 and 0.59 m. The displacement on the detector plane is the same at all three (spread 0.000),
   so the angle per nm scales as 1 / camera length.
3. **Image shift -> beam position.** Measured in diffraction, as the route uses it: a 17 nm probe on a centred
   object, the beam shift of the maximum of the summed spot counts (cross scans, 15 nm pitch) against diffraction
   shifts of 150, 400 and 800 nm; fit `p = p0 + K d + v t` with the object's drift as a nuisance term. run3: +x and
   +y only, 9 peaks, residual 0.3 nm. run6: both signs on both axes, 17 peaks, residual 1.2 nm.
4. **Radius law.** Beam-shape eye on the screen camera at 59 kx after stigmation, 13 intensities on both sides of the
   crossover. Fit `radius = offset + k |I − Ic|`, rms 0.10–0.12 nm. The constant (1.8 px, 3.6 nm at 59 kx) is the edge
   broadening of the disc eye. A fit with the radii in quadrature gives 8872 nm/unit at rms 1.2 nm and is not used.
   A check at 21.5 kx agrees within 0.2 %.
5. **Drift.** Scene registration on the Ceta at 59 kx for 110 s after a 9.4° alpha step and after the step back;
   exponential velocity decay against constant velocity. In run4 a 42 s series before the step was added.

## Failures and caveats

- **Drift decay is not well constrained.** The three constrained series spread from 99 to 174 s and one is
  unconstrained. In run4 the object already drifted at 0.10 nm/s before the tilt step, the same size as the drift
  after it (0.11 nm/s), so the step's own contribution is not separated. The value 120 s lies inside the range and is
  kept; it is used only by the recovery path and by `drift_lead` (off by default).
- **Quantity 3 failed on Au_on_holey_carbon seed 202** (run4): 3 of 17 signal peaks usable, no fit. The particles are
  small and close together, and one peak had twice the signal of the others (probably a neighbour). The stored value
  rests on MgO_small_cubes only (seeds 201 and 203).
- **run5 gave a wrong value** (gain 0.112, residual 14 nm) and is not used. The prelude did not centre the pattern
  (transmitted beam 11.5 mrad off the detector centre), and in 9 of 17 scans the summed counts were about 1e7, i.e.
  the transmitted beam was taken as a reflection. Fix: the prelude now runs the pattern-origin stage as the route
  does, and peaks with more than 5× the zero-shift signal are left out. run6 is the repeat with the fix. Why the spot
  eye counted the transmitted beam when the origin estimate was correct was not found.
- **Imaging and diffraction disagree for quantity 3.** In imaging the same tool measures the view displacement per
  image shift as 0.2087 · Rot(−120.5°) (probe centroid; Flucam −120.58 ± 0.14°, Ceta −120.45 ± 0.07°; run4
  −120.31 ± 0.08°). In diffraction the compensation is 0.209 · Rot(−36.2°): same gain, 84.3° apart. Only the
  diffraction value keeps the probe on the object in the route. The cause is not explained (twin source not read).
- The radius law was measured on one specimen class per run; a dependence on height or objective setting was not
  tested.

## Config changes

- `emloop/configs/instruments/edmore_talos_300kv.yaml`: quantities 1–4 with own values, status `calibrated`,
  provenance naming tool, specimen, seed, date and run. Changes of value: radius law 8732.8 → 8752 nm/unit (probe
  intensity for a 23 nm disc moves by 6e-6, 0.05 nm) and rotation −36.09 → −36.2° (0.5 nm at a 240 nm compensation).
- `emloop/configs/pipeline.yaml`: comments only (three lines for quantities 2–4, one for the drift label). No value
  changed; `diff_origin` intensity 0.486 = 0.4786 + 65 nm / 8752 nm per unit.
- `tests/emloop/test_diff_origin.py`: label assertions follow the new status and provenance.

## Live check of the route

Commit `97a2e932`, `EMLOOP_ORIENTATION=tilt_index EMLOOP_END_MAG=320000 EMLOOP_S6_RECOVER=on`, one twin, not
published.

| specimen, seed | score | misorientation | focus | time | run directory |
|---|---|---|---|---|---|
| Au_on_holey_carbon 201 | 0.881 | 0.11 mrad | 0.972 | 164 s | `/home/user/live/cal_own/check_au` |
| MgO_small_cubes 201 | 0.000 | 97.9 mrad | 0.982 | 222 s | `/home/user/live/cal_own/check_mgo` |

- Au: unchanged against the earlier route run (0.876, `/home/user/live/tilt_index_tuning0`, commit `e5eff972`).
- MgO: failed. S6 reported "not indexed after 32 views, 365 spots (ambiguous coplanar lattice)", the recovery
  re-entered and stopped with "cached placement: the disc eye lost the disc"; the stage was not moved. According to
  the main session this is a known stage bug fixed in commit `c3d441ad`, which this branch (based on `b7a39245`) does
  not contain. It was not verified here that the calibration values play no part: a comparison run with the old
  config values was started and stopped before it finished. The earlier route run that scored 0.871 on this specimen
  used a different specimen realisation (height −37.4 µm against −41.6 µm here), so it is not a like-for-like
  comparison either. The route must be re-checked on MgO after the merge with `c3d441ad`.

Offline: `tests/emloop` 466 passed, 10 deselected (prescribed command).

## Numbers still labelled external or spec (not changed)

- `pipeline.yaml`, `diff_origin` parameters: camera lengths and working camera length, first exposure, C2 50 µm and
  spot 5, eye thresholds, `near_axis_search_mrad`, `candidates`, `residual_good_mrad`, `residual_max_mrad`,
  `tau_max_mrad`, `margin_min_mm`, `p_max_mm`.
- `pipeline.yaml`, `height_pairs` parameters: `mag`, defocus values, coarse / check / fine steps and bounds,
  `amplitude_deg`, `repeat_above_nm`, `relocate_field_frac`, `field_radius_frac`, `max_shift_frac`, `min_dsin`,
  `transverse_rel`, `agree_rel`, joint-fit limits, `verify_weight`, `min_correction_nm`.
- `pipeline.yaml`, `tilt_index` route: `spot`, `c2_aperture_um`, probe radii and tolerance, `small_object_below_nm`,
  `camera_length_m`, exposures, `beam_check_*`, `solve_from_views`, anchor and empty-view limits, `drift_decay_s`
  (120 s), `approach_tol_mrad`.
- `tilt_index.yaml`: blocks with status `spec` (acquisition incl. `screen_width_mm: 20.0`, eye, survey, index),
  `counts_per_e: 0.05`, the half-pixel origin convention.
- Instrument file, not from the external solution but `source_read` (twin source or ground truth): `cs_mm`,
  `flucam_field_equals_ceta`, `stage_z -> defocus`, both `stage_xy` responses, `stage_tilt -> image_shift`, the two
  magnification-switch entries, `lattice_offset_reads_beam_tilt`.
