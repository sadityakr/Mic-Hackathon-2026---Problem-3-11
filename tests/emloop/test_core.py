"""Core v0 smoke tests (offline)."""
import numpy as np

from emloop.core import (AcquisitionRequest, Action, Belief, Feature, Frame, Sampling, Trace)
from emloop.core import trace as tr


def test_frame_view_drops_meta():
    s = Sampling("image", 0.5)
    f = Frame("a", np.zeros((4, 4)), s, (0.0, 1.0), "cam", meta={"mag": 1e5})
    v = f.view()
    assert not hasattr(v, "meta") and v.sampling.pixel == 0.5


def test_belief_set_sigma():
    b = Belief()
    b.set("z_error_nm", 100.0, 25.0, cause="t")
    assert b.has("z_error_nm", max_sigma=5.0) and not b.has("z_error_nm", max_sigma=4.0)
    b.set("beam_tilt_mrad", [1, 2], [0.01, 0.04])
    assert np.allclose(b.sigma("beam_tilt_mrad"), [0.1, 0.2])
    assert "z_error_nm" in b.snapshot()


def test_trace_bench311_compatible(tmp_path):
    t = Trace(tmp_path)
    with t.stage("s0") as r:
        px = np.arange(16, dtype=np.uint16).reshape(4, 4)
        f = Frame(Frame.make_id(px, 1.0), px, Sampling("image", 0.3), (1.0, 2.0), "BM-Ceta", "test")
        t.frame(f, AcquisitionRequest("ceta", 4, 0.1))
        t.feature(Feature("defocus", np.array([5.0]), "nm", np.array([[4.0]]), "-", True, "eye@0", (f.id,)))
        t.action(Action("defocus", -60e-9), {"defocus": -60e-9})
        r["ok"] = True
    t.close()
    ev = tr.read(tmp_path / "trace.jsonl")
    kinds = [e["event"] for e in ev]
    assert kinds[0] == "stage_start" and kinds[-1] == "stage_end" and ev[-1]["ok"] is True
    fr = [e for e in ev if e["event"] == "frame"][0]
    assert {"detector", "t0", "t1", "size", "mode"} <= set(fr) and (tmp_path / fr["stored"]).is_file()
    assert all("t" in e for e in ev)


def test_trace_frames_lossless_and_replay_clips_old_float16(tmp_path):
    import numpy as np
    from emloop.core.trace import Trace
    from emloop.core.types import Frame, Sampling
    from emloop.instrument.replay import ReplayInstrument
    tr = Trace(tmp_path)
    tr.stage_name = "S5"
    big = np.full((8, 8), 1.5e5, np.float64)                       # > float16 max
    ints = np.arange(64, dtype=np.int32).reshape(8, 8)
    fl = np.linspace(0, 1, 64).reshape(8, 8)
    for i, a in enumerate((big, ints, fl)):
        tr.frame(Frame("f%d" % i, a, Sampling("mrad", 0.01), (0.0, 0.1), "ceta", "t", {}))
    tr.close()
    z = {i: np.load(tmp_path / "frames" / ("f%d.npz" % i))["pixels"] for i in range(3)}
    assert z[0].dtype == np.float32 and np.all(z[0] == 1.5e5)
    assert z[1].dtype == np.uint16 and np.array_equal(z[1], ints)
    assert z[2].dtype == np.float32 and np.allclose(z[2], fl)
    # an old-format file (float16 with inf) is read back finite
    np.savez_compressed(tmp_path / "frames" / "f0.npz", pixels=big.astype(np.float16), pixel=0.01, kind="mrad")
    frames = list(ReplayInstrument(tmp_path).frames())
    assert np.all(np.isfinite(frames[0].pixels)) and frames[0].pixels.max() == 65504.0
    assert np.array_equal(frames[1].pixels, ints)
