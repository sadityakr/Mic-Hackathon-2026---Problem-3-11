"""bench311: run a 3.11 solution over fixed seeds x specimens on the live twin and score it with the OFFICIAL scorer.

    cd /data/aditya/Projects/other/tem-column-challenge-311
    /data/aditya/Projects/other/tem-column-challenge/.venv/bin/python -m bench311 <solution.py> --set smoke
    ... --set pass201 | tuning | heldout          (sets in bench311/config.json)
    ... --samples MgO_small_cubes --seeds 201 202 (ad hoc)
    options: --out DIR (default tmp/bench/<solution>_<time>), --timeout S, --twin restart|reuse|external,
             --keep-twin (leave the twin running at the end), --label TEXT,
             --port N --link-port N --twin-threads N (or BENCH311_PORT / BENCH311_LINK_PORT / BENCH311_TWIN_THREADS;
             defaults 7524 / 8777 / 4)

Up to three twins may run on the machine at once.  Start every bench through the slot launcher, which takes a free
slot (ports and lock file), waits for memory and load, and sets the variables above:

    python -m bench311.slot python -m bench311 <solution.py> --samples ... --seeds ... --out ... --label ...

The old form `flock <shared tmp>/twin.lock python -m bench311 ...` still works and occupies slot 0 (7524/8777).
See bench311/README.md.

Each (specimen, seed) runs in its own worker process (bench311/worker.py): official prepare(m, sample, seed), the
solution's run(), official score_sample(); plus our own normalised angular residual, frame counts by detector
(client-side record of every acquire/move call), the twin's camera log, and the per-stage breakdown if the solution
writes out_dir/trace.jsonl (bench311/trace.py).  A crash or a timeout scores 0 for that run and the batch continues.

--twin restart (default): a fresh twin for every run (clean, reproducible state, ~10 s each).
--twin reuse: one twin; before each prepare() the worker resets stage z, defocus, beam tilt and image shift, which
              prepare() leaves as the previous run set them.  A timeout always restarts the twin.
--twin external: use whatever twin listens on 127.0.0.1:<port> (default 7524); never start or stop one.
--twin official: the condition of the official evaluate(): per seed ONE twin for all specimens in the official order
              (mlm3.zone_axis.SAMPLES), prepare() with seed + i for the i-th specimen, nothing reset between
              specimens.  Differences that remain (recorded in meta.official_mode_notes): one worker process per
              specimen (evaluate() uses one process), the stage-end observer runs (its time is subtracted), and a
              timeout restarts the twin.  The row's `seed` is the pass seed; `prepare_seed` is the seed used.

Writes <out>/results.json and <out>/results.md.  Total score: per seed, sum over the 8 specimens / 8 (a specimen
not run counts 0, as in the official evaluate()); also the mean over the specimens actually run."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import twin
from .report import write_report

WT = Path(__file__).resolve().parents[1]
CFG = json.loads((Path(__file__).with_name("config.json")).read_text())


def forbidden(seed):
    return any(lo <= seed <= hi for lo, hi in CFG["forbidden_seeds"])


def resolve(args):
    if args.set:
        s = CFG["sets"][args.set]
        specs = CFG["specimens"] if s["specimens"] == "all" else s["specimens"]
        seeds = CFG["seeds"][s["seeds"]] if isinstance(s["seeds"], str) else s["seeds"]
    else:
        specs, seeds = CFG["specimens"], CFG["seeds"]["tuning"]
    if args.samples:
        specs = args.samples
    if args.seeds:
        seeds = args.seeds
    bad = [s for s in specs if s not in CFG["specimens"]]
    if bad:
        raise SystemExit("unknown specimens: %s" % bad)
    if any(forbidden(s) for s in seeds):
        raise SystemExit("seeds 100-199 and 865-876 are not to be used: %s" % seeds)
    return specs, seeds


def preflight(out=None):
    disk = "/data" if os.path.isdir("/data") else str(out or WT)      # laufey: /data; elsewhere the results disk
    free_gb = shutil.disk_usage(disk).free / 1e9
    if free_gb < CFG["min_disk_free_gb"]:
        raise SystemExit("only %.1f GB free on %s (< %d): not running" % (free_gb, disk, CFG["min_disk_free_gb"]))
    _, avail = twin.tree_memory(os.getpid())
    if avail / 2**30 < CFG["min_mem_available_gib"]:
        raise SystemExit("only %.1f GiB memory available (< %d): not running" % (avail / 2**30, CFG["min_mem_available_gib"]))
    return free_gb, avail / 2**30


class MemWatch(threading.Thread):
    """Peak RSS of the twin's process tree and minimum MemAvailable during one run."""
    def __init__(self, pid, dt=0.5):
        super().__init__(daemon=True)
        self.pid, self.dt, self.stop_ = pid, dt, threading.Event()
        self.peak_rss, self.min_avail, self.base_avail = 0, None, None

    def run(self):
        while not self.stop_.is_set():
            if self.pid:
                rss, av = twin.tree_memory(self.pid)
                self.peak_rss = max(self.peak_rss, rss)
                self.base_avail = av if self.base_avail is None else self.base_avail
                self.min_avail = av if self.min_avail is None else min(self.min_avail, av)
            self.stop_.wait(self.dt)


def official_samples():
    """The official specimen order (mlm3.zone_axis.SAMPLES), read in the twin's python (this process may lack the twin)."""
    env = twin.env()
    env["PYTHONPATH"] = str(WT)
    r = subprocess.run([twin.PY, "-c", "import sys; sys.path.insert(0, 'MLM3_Challenges'); "
                        "from mlm3 import zone_axis as za; import json; print(json.dumps(za.SAMPLES))"],
                       cwd=str(WT), env=env, capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        raise SystemExit("could not read the official specimen list: %s" % r.stderr[-500:])
    return json.loads(r.stdout.strip().splitlines()[-1])


def run_one(sol, sample, seed, out_root, timeout, mode, prepare_seed=None):
    out = out_root / ("%s_s%d" % (sample, seed))
    res_path = out_root / ("%s_s%d.json" % (sample, seed))
    if mode == "restart":
        twin.restart(out_root / "twin.log")
    elif mode in ("reuse", "official"):
        twin.start(out_root / "twin.log")
    pid = twin.current_pid()
    cmd = [twin.PY, "-m", "bench311.worker", str(sol), sample, str(seed), str(out), str(res_path)]
    if mode in ("reuse", "external"):
        cmd.append("--neutralise")
    if prepare_seed is not None:
        cmd += ["--prepare-seed", str(prepare_seed)]
    env = twin.env()
    env["PYTHONPATH"] = str(WT)
    mw = MemWatch(pid)
    mw.start()
    t0 = time.time()
    with open(out_root / ("%s_s%d.log" % (sample, seed)), "wb") as lf:
        p = subprocess.Popen(["nice", "-n", "10", *cmd], cwd=str(WT / "MLM3_Challenges"), env=env, stdout=lf,
                             stderr=subprocess.STDOUT, start_new_session=True)
        try:
            rc = p.wait(timeout=timeout)
            status = "ok" if rc == 0 else "worker_exit_%d" % rc
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            status = "timeout"
        except BaseException:                         # bench interrupted or terminated: do not leave the worker behind
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            raise
    mw.stop_.set()
    mw.join()
    wall = time.time() - t0
    row = json.loads(res_path.read_text()) if res_path.is_file() and status == "ok" else \
        {"sample": sample, "seed": seed, "score": 0.0, "official": None, "error": status}
    row["status"] = status
    row["worker_wall_s"] = round(wall, 1)
    row["memory"] = {"twin_tree_peak_rss_gib": round(mw.peak_rss / 2**30, 2),
                     "min_mem_available_gib": round((mw.min_avail or 0) / 2**30, 2),
                     "base_mem_available_gib": round((mw.base_avail or 0) / 2**30, 2)}
    if status == "timeout" and mode in ("reuse", "official"):
        twin.restart(out_root / "twin.log")
    return row


def _terminate(signum, frame):
    raise SystemExit(128 + signum)


def code_provenance(sol: Path, out: Path) -> dict:
    """The code a run used: commit, branch and worktree of the solution's git checkout, and whether it had uncommitted
    changes (if so, the diff against HEAD is saved as <out>/code.diff so the exact checkout can be rebuilt)."""
    def git(*args):
        try:
            r = subprocess.run(["git", "-C", str(sol.parent), *args], capture_output=True, text=True, timeout=30)
            return r.stdout.strip() if r.returncode == 0 else None
        except Exception:
            return None
    commit = git("rev-parse", "HEAD")
    if not commit:
        return {"commit": None, "note": "solution is not in a git checkout"}
    status = git("status", "--porcelain", "--untracked-files=no") or ""
    info = {"commit": commit, "short": git("rev-parse", "--short", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "worktree": git("rev-parse", "--show-toplevel"), "dirty": bool(status), "dirty_files": status.splitlines()[:50],
            "committed_at": git("log", "-1", "--format=%cI")}
    if status:
        diff = git("diff", "HEAD")
        if diff:
            (out / "code.diff").write_text(diff + "\n")
            info["diff_file"] = "code.diff"
    return info


def machine_env() -> dict:
    """What the solution's solver will run on (asked of the twin's python, which is also the worker's)."""
    code = ("import json, os\n"
            "d = {'cpu_count': os.cpu_count(), 'emloop_device': os.environ.get('EMLOOP_DEVICE')}\n"
            "try:\n    import numpy; d['numpy'] = numpy.__version__\nexcept Exception: d['numpy'] = None\n"
            "try:\n    import torch; d['torch'] = torch.__version__; d['cuda'] = bool(torch.cuda.is_available())\n"
            "except Exception: d['torch'] = None; d['cuda'] = False\n"
            "print(json.dumps(d))")
    try:
        r = subprocess.run([twin.PY, "-c", code], capture_output=True, text=True, timeout=120)
        return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception as ex:
        return {"error": repr(ex)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("solution")
    ap.add_argument("--set", choices=sorted(CFG["sets"]))
    ap.add_argument("--samples", nargs="*")
    ap.add_argument("--seeds", nargs="*", type=int)
    ap.add_argument("--out")
    ap.add_argument("--timeout", type=float, default=CFG["timeout_s"])
    ap.add_argument("--twin", choices=["restart", "reuse", "external", "official"], default="restart")
    ap.add_argument("--official-seeds", action="store_true",
                    help="prepare() with seed + official index of the specimen, as evaluate() does (any twin mode)")
    ap.add_argument("--repeat", type=int, default=0, help="repeat index of this pass (recorded in meta and rows)")
    ap.add_argument("--keep-twin", action="store_true")
    ap.add_argument("--label", default="")
    ap.add_argument("--port", type=int, help="AutoScript port of the twin (default $BENCH311_PORT or 7524)")
    ap.add_argument("--link-port", type=int, help="link (WebSocket) port of the twin (default $BENCH311_LINK_PORT or 8777)")
    ap.add_argument("--twin-threads", type=int, help="OMP/MKL threads of twin and worker (default $BENCH311_TWIN_THREADS or 4)")
    a = ap.parse_args(argv)
    try:
        port, link_port, threads = twin.configure(a.port, a.link_port, a.twin_threads)
    except ValueError as ex:
        ap.error(str(ex))
    signal.signal(signal.SIGTERM, _terminate)        # so the finally below stops the twin when the bench is stopped
    sol = Path(a.solution).resolve()
    specs, seeds = resolve(a)
    out = Path(a.out) if a.out else WT / "tmp" / "bench" / ("%s_%s" % (sol.stem, time.strftime("%Y%m%d_%H%M%S")))
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    disk, mem = preflight(out)
    order = None
    if a.twin == "official" or a.official_seeds:
        order = official_samples()
        specs = [x for x in order if x in specs]            # official order; seed + i uses the official index
    meta = {"solution": str(sol), "label": a.label, "set": a.set, "specimens": specs, "seeds": seeds,
            "twin_mode": a.twin, "port": port, "link_port": link_port, "twin_threads": threads,
            "slot": os.environ.get("BENCH311_SLOT"), "timeout_s": a.timeout, "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "disk_free_gb_start": round(disk, 1), "mem_available_gib_start": round(mem, 1),
            "repeat": a.repeat, "official_seeds": bool(order),
            "emloop_env": {k: v for k, v in os.environ.items() if k.startswith("EMLOOP_")}, "machine_env": machine_env(), "code": code_provenance(sol, out)}
    if a.twin == "official":
        meta["official_mode_notes"] = ["one worker process per specimen", "stage-end observer on (time subtracted)",
                                       "a timeout restarts the twin", "prepare seed = pass seed + official index"]
    if a.twin == "external" and not twin.port_open():
        raise SystemExit("--twin external but nothing listens on 127.0.0.1:%d" % port)
    print("[bench311] twin on 127.0.0.1:%d (link %d), %d threads, pid file %s" % (port, link_port, threads,
                                                                                  twin.pidfile().name), flush=True)
    rows = []
    try:
        for seed in seeds:
            if a.twin == "official":
                twin.restart(out / "twin.log")               # one fresh twin per pass, kept for all its specimens
            for s in specs:
                pseed = seed + order.index(s) if order is not None else None
                print("[bench311] %s seed %d%s ..." % (s, seed, "" if pseed is None else " (prepare %d)" % pseed),
                      flush=True)
                r = run_one(sol, s, seed, out, a.timeout, a.twin, pseed)
                r["repeat"] = a.repeat
                rows.append(r)
                o = r.get("official") or {}
                print("[bench311]   score %.4f  found=%s mis=%s ind=%s focus=%s cam=%s t=%ss status=%s" % (
                    r["score"], o.get("found"), o.get("misorientation_mrad"),
                    (r.get("independent") or {}).get("theta_mrad"), o.get("focus"), o.get("camera"),
                    o.get("seconds"), r["status"]), flush=True)
                (out / "results.json").write_text(json.dumps({"meta": meta, "runs": rows}, indent=1, default=str))
    finally:
        if a.twin != "external" and not a.keep_twin:
            twin.stop()
    meta["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    summary = write_report(out, meta, rows, CFG["specimens"])
    print("[bench311] total (official-style, per seed /8): %s" % summary["total_by_seed"])
    print("[bench311] wrote %s" % (out / "results.md"))


if __name__ == "__main__":
    main()
