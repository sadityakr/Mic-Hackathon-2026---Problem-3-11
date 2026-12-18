# emloop

A microscope-control loop built as a chain of three parts kept strictly apart
(`docs/decisions/0009-3.11-eye-config-solver-architecture.md`):

1. **Eye** (`emloop/eyes/`): frames → physical features with uncertainty. Receives a `FrameView`
   (pixels + `Sampling`: nm/px or mrad/px, wavelength, gain, declared optical constants) and nothing
   else: no control values, no specimen name, no instrument identity. Reports quantities in the
   detector or beam frame only (`emloop.core.types.QUANTITIES`).
2. **Instrument configuration** (`emloop/configs/instruments/*.yaml` → `InstrumentConfig`): controls
   and ranges, detectors and limits, sampling tables, optics, and *responses* (how a control acts on a
   physical quantity), each with a `status`: `known`, `calibrated`, `measured_on_spot`, `unknown`, or
   `source_read` (taken from the twin's source code: allowed, but labelled for audit).
3. **Solver** (`emloop/solvers/`): features + configuration → hidden state (`Belief`) + `Action`s.
   Never reads pixels. Where a response is missing it returns a `PerturbationRequest`.

A **stage** (`emloop/stages/`) is a policy: what to acquire next, which eyes and solvers to run, when
the belief is good enough. The **supervisor** (`emloop/supervisor/`) sequences stages from
`emloop/configs/pipeline.yaml`, enforces budgets, and guarantees that `run()` never raises, always
returns ≥ 1 written image, and ends in the HRTEM imaging state.

Only the **instrument adapter** (`emloop/instrument/`) holds the vendor client. Every acquisition goes
through `CameraGuard.authorize`, which re-reads all dose-relevant state and refuses unsafe or
pathologically slow frames. `tests/emloop/test_contract.py` enforces the import rules.

Every run writes `<out_dir>/trace.jsonl` (bench311-compatible superset) and compressed frames under
`<out_dir>/frames/`. Read it with `python -m emloop.trace_view <out_dir>/trace.jsonl`.

## Core types (`emloop.core`)

| type | role |
|---|---|
| `Sampling`, `Frame`, `FrameView` | a frame and the only calibration an eye gets; `Frame.view()` drops readback |
| `PhysicalChange` | a known change in physical units (e.g. `{"defocus": [2000.0]}`) given to an eye with a frame pair |
| `Feature` | one physical quantity with value, covariance, reference frame, validity, source eye, input frame ids |
| `Belief` | hidden state, per-key mean + covariance (v0: no cross terms) |
| `Action`, `PerturbationRequest`, `SolverResult`, `Solver` | solver side |
| `Eye` | `observe(frames, change=None, hints=None) -> list[Feature]` |
| `InstrumentConfig`, `Control`, `Detector`, `Response`, `load_config` | configuration |
| `Instrument`, `AcquisitionRequest`, `GuardVerdict`, `CameraRefused` | the only path to the microscope |
| `Stage`, `StageContext`, `StageResult`, `Cost`, `Budget` | stages |
| `Trace` | the run trace |

After core v0 interface changes are **additive only** (new optional fields, new quantities).

## How to add …

- **an eye**: a class with `id`, `version`, `accepts` (`{"image"}`/`{"diffraction"}`), `produces`
  (quantity names; add new ones to `QUANTITIES`), `requires` (optics keys) and `observe()`. Import
  only `numpy`/`scipy`/`skimage`/`cv2` and `emloop.core`; never `emloop.instrument`, `emloop.configs`
  or a vendor module. Test it offline on stored frames (`out_dir/frames/*.npz` or the bench311 library).
- **a solver**: a class with `id`, `consumes`, `estimates`, `update(belief, features, config, applied)`.
  It reads responses via `config.response(control, quantity)` and must respect their `status`.
  No image operations on frames.
- **a stage**: a module in `emloop/stages/` exposing a class with `name`, `requires`, `provides`,
  `run(ctx) -> StageResult`; register it in `emloop/stages/__init__.py` (`REGISTRY`) and list it in
  `emloop/configs/pipeline.yaml` with its parameters (they arrive as `ctx.params`). Acquire only via
  `ctx.instrument.acquire(AcquisitionRequest(...))`; catch `CameraRefused` and degrade. Trace
  features, actions and beliefs with `ctx.tracer`.
- **an object class** (what kind of thing S2 selects and S3/S7 follow): a subclass of `ObjectClass` in
  `emloop/stages/objects.py` with `candidates()` (its eye's table turned into the particle eye's vocabulary),
  optionally `rank()`, `refine()`, `locate()`, `describe()`, decorated with `@register`; then a block under
  `object_classes` in `pipeline.yaml` (S2 params: `eye` = physical ranges, `survey` = S2 overrides, `centre` =
  ladder / frame size) and its name in `order`. Shipped: `compact` (particle eye), `elongated` (ridge eye
  `eyes/ridges.py`: midpoint, axis, length, width; needles, wires, tubes, fibres), `plate` (plate eye
  `eyes/plates.py`: centroid and outline of faceted plates). The survey writes the belief note `object`; no stage
  below S2 knows a specimen name. With priors on the specimen prior names the class (`object_class`); with priors
  off the classes of `order` are tried on the same survey frame and the most confident is taken.
- **an instrument**: a new YAML in `emloop/configs/instruments/` (honest `status` and `provenance` on
  every response and limit); a new adapter in `emloop/instrument/` only if its API is not AutoScript.
  Eyes, solvers and stages do not change.

Twin- or specimen-specific knowledge goes in `emloop/priors/` and `emloop/configs/specimens/`, behind
the switch `EMLOOP_PRIORS=on|off` (the supervisor passes `priors=None` when off).
