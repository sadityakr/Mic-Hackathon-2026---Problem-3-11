"""bench311 self-test: a traced skeleton (two stages, a few cheap frames, a crash or a hang on demand).
BENCH311_SELFTEST=crash raises inside the second stage; =hang sleeps forever.  Not a 3.11 solution."""
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench311.trace import Tracer  # noqa: E402


def set_mag(m, nominal):
    mags = list(m.optics.magnification.available_values)
    m.optics.magnification.value = min(mags, key=lambda v: abs(math.log(v.nominal / nominal)))


def run(m, sample, out_dir):
    tr = Tracer(out_dir)
    with tr.stage("survey") as r:
        set_mag(m, 59000)
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.05)
        t0 = time.time()
        _ = float(np.asarray(img.data).std())
        tr.emit("compute", seconds=time.time() - t0)
        r.update(ok=True, estimate={"contrast": _})
    with tr.stage("walk") as r:
        m.specimen.stage.relative_move(StagePosition(a=math.radians(0.5)))
        m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.05)
        mode = os.environ.get("BENCH311_SELFTEST")
        if mode == "crash":
            raise RuntimeError("self-test crash")
        if mode == "hang":
            time.sleep(10 ** 6)
        r.update(ok=True)
    path = Path(out_dir) / "selftest.npy"
    np.save(path, np.asarray(img.data))
    return {"images": [str(path)]}
