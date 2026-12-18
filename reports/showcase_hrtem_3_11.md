# Atomic-resolution HRTEM on the TEM twin: MgO and a carbon nanotube

These two images were taken fully automatically on the EDMORE TEM digital twin, with no operator input. The agent
finds the object, aligns it, prepares the beam and the objective lens, and then records one high-resolution frame:

- 1 350 000× magnification;
- 1024 × 1024 px on the BM-Ceta camera, 10 s exposure;
- 0.0421 nm per pixel, so a 43.1 nm field of view.

![MgO and nanotube showcase](showcase_3_11/panel_all.png)

*Each row shows three panels. Left: the full frame, with a box marking the crop. Middle: a 5.4 nm crop at native
resolution, where the lattice is strongest. Right: the Fourier transform (FFT) of the full frame, with the measured
lattice spacings circled. The rows are also available as separate figures: `showcase_3_11/mgo_small_cubes_s201.png`
and `showcase_3_11/nanotubes_s203.png`.*

## What the images show

| Specimen | Dose | Lattice spacings measured in the FFT (nm) | Identified as |
|---|---|---|---|
| MgO cube (MgO_small_cubes, seed 201) | 942 e/Å² | 0.211, 0.149, 0.105, 0.094 | MgO {200}, {220}, {400}, {420}, seen along the [001] zone axis |
| Carbon nanotube (nanotubes_on_lacey, seed 203) | 610 e/Å² | 0.335, 0.168, 0.123 | graphite {002}, {004}, {110} |

- **MgO:** the cube is aligned to within 0.13 mrad of the [001] zone axis. The cubic lattice is resolved down to the
  second-order fringes at 0.105 nm {400} and 0.094 nm {420}.
- **Nanotube:** the graphitic walls show as 0.335 nm {002} fringes, with their second order at 0.168 nm, and an
  in-plane {110} reflection at 0.123 nm.
- **How spacings are measured:** from pairs of opposite FFT peaks (Friedel pairs). A spacing is labelled with the
  nearest reflection family of the specimen's phases when it matches within 3 %.
- **Unidentified peaks:** a few weaker peaks match no family: 0.138 nm in MgO, and 0.305 and 0.376 nm in the nanotube.

## How the images were taken

The run has two parts:

1. **Normal challenge run.** The agent's usual pipeline searches for a particle, centres it, tilts it onto a zone
   axis using diffraction, focuses, and records the challenge's final image.
2. **Showcase capture.** An extra stage then records the atomic-resolution frame. It never changes the specimen tilt,
   and afterwards it restores the microscope state from the end of the normal run. Every camera frame first passes a
   dose check that keeps the camera below its damage limit.

The showcase capture works in six steps:

1. **Re-centre the object.**
   - Compact particles are found again on a magnification ladder (150 000×, then 320 000×).
   - Tubes and wires are longer than the atomic-resolution field, so a line detector is used instead. It finds
     straight objects crossing the frame and the stretches of each that hang over vacuum.
   - Vacuum and amorphous film are told apart by their texture. Film shows speckle at 0.5–2 nm; vacuum shows only
     shot noise.
   - A stretch over vacuum is moved onto the centre of the view (320 000×, then 450 000×). If no such stretch is in
     view, the stage follows the tube until one appears.
2. **Condense the beam.** The beam is focused to a disc just larger than the field: about 36 nm radius, against a
   target of 1.25 × half the field's diagonal (38 nm). On the way, the condenser stigmator is corrected, the beam
   crossover is located, and the disc is placed on the centre of the view. This raises the dose rate on the field to
   a few electrons per pixel per second.
3. **Correct the objective astigmatism on amorphous film.**
   - The agent moves to the nearest amorphous film beside the object: 28 nm from the MgO cube, 14 nm from the
     nanotube.
   - It records a short frame at about −460 nm defocus and fits the Thon rings in that frame's FFT, which gives the
     two-fold astigmatism and the defocus.
   - The response of the objective stigmator is measured on the spot with two small test steps, and the astigmatism
     is then cancelled.
   - A fit is accepted only if its defocus agrees with the set value. Otherwise the frame is retaken at a longer
     exposure.
4. **Go back to the object.** The beam is spread again, the object is found again (the stage has some backlash), and
   the beam is condensed again.
5. **Final centring at 1 350 000×.** One small frame, and at most one stage move. For a tube over vacuum, this frame
   is taken further from focus to give it more contrast.
6. **The high-resolution frame.** 1024 px, 10 s, at the working defocus found by the normal run's focusing step
   (−98 nm for MgO, −112 nm for the nanotube).

Objective astigmatism before and after the correction (Thon-ring fits, uncertainty 1–5 nm):

| Specimen | Before | After |
|---|---|---|
| MgO | 256 nm | 3 nm |
| Nanotube | 272 nm | 4 nm |

### Choices behind the acquisition

- **Dose:** well above the ~100 e/Å² usually needed for clear lattice fringes. The beam is condensed onto the field
  instead of lengthening the exposure.
- **Sampling:** 0.0421 nm/px gives 2.2 px across the finest MgO fringe (0.094 nm) and 8 px across the nanotube's
  wall fringe (0.335 nm).
- **Single frame or a sum:** the capture can also record several short frames, align them for drift and sum them.
  These two images are single 10 s frames.
- **Camera safety:** no frame in either run came near the camera's damage limit.

## Timing

| Specimen | Showcase capture | Whole run |
|---|---|---|
| MgO | 196 s | 567 s |
| Nanotube | 368 s | 696 s |

The showcase capture is for demonstration only. It adds wall time and is not part of the scored challenge run.

## Reproduce

With the EDMORE twin installed (`EDMORE` pointing to it):
```bash
python -m bench311.showcase --sample MgO_small_cubes --seed 201
python -m bench311.showcase --sample nanotubes_on_lacey --seed 203
```
Each command performs the run, records a captioned video of it, and writes the figure (`showcase.png`) with the
spacings it measured.
