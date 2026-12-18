"""Instrument calibration through the instrument adapter (``python -m emloop.calibrate``).

Measures the responses the instrument file lists as ``calibrated`` instead of taking them from documentation or
another program: the screen camera's angular scale in diffraction, the diffraction-shift response, the displacement
of the illuminated point by the image-shift deflector, the condensed-probe radius law and the decay of specimen drift
after a stage tilt. Driven by the instrument configuration and ``emloop/configs/calibrate.yaml``; no specimen
knowledge, no ground truth. Output: ``<out>/trace.jsonl`` + frames, ``calibration.json``, ``calibration.md``.

The values are NOT written into the instrument file by the tool: a person or agent copies them there with status
``calibrated`` and the run named in the provenance.
"""
from .runner import run_calibration  # noqa: F401
