# bench311: running benches, up to three twins at once

Use this one line from now on (from the worktree root, with the usual environment exported):

    python -m bench311.slot python -m bench311 solution.py --samples ... --seeds ... --out ... --label ...

`bench311.slot` takes one of three machine-wide twin slots, runs the command under `nice -n 10` and holds the
slot until the command exits. The old form still works unchanged and occupies slot 0:

    flock /data/aditya/Projects/other/tem-column-challenge-311/tmp/twin.lock python -m bench311 solution.py ...

| slot | lock file (shared `tmp/`) | AutoScript port | link port |
|---|---|---|---|
| 0 | `twin.lock` | 7524 | 8777 |
| 1 | `twin.slot1.lock` | 7534 | 8797 |
| 2 | `twin.slot2.lock` | 7544 | 8807 |

What the launcher does, in order:

1. Waits while `MemAvailable` is below 9 GiB or the 1-minute load is above 14 (constants at the top of
   `slot.py`); it logs why it waits and holds no slot meanwhile.
2. Takes the first free slot, trying 1, 2, then 0, so slot 0 stays free for `flock twin.lock` users as long as
   another slot is free. A slot whose ports are in use although its lock is free is skipped. If all slots are
   busy it retries every 5 s.
3. Exports `BENCH311_SLOT`, `BENCH311_PORT`, `BENCH311_LINK_PORT`, `BENCH311_TWIN_THREADS` and
   `OMP_NUM_THREADS` / `OPENBLAS_NUM_THREADS` / `MKL_NUM_THREADS` (4 threads per slot, 12 in total).

Options: `--slots N` (or `BENCH311_SLOTS`, 1 to 3, default 3), `--threads N` (or `BENCH311_SLOT_THREADS`).

`python -m bench311` itself reads `BENCH311_PORT`, `BENCH311_LINK_PORT` and `BENCH311_TWIN_THREADS`, or the
flags `--port`, `--link-port`, `--twin-threads`; without them it runs as before on 7524/8777 with 4 threads.
The pid file is per port (`tmp/bench_twin.pid` at the default port, `tmp/bench_twin.<port>.pid` otherwise), so
several benches can run from one worktree; give each its own `--out`. The solution gets its `microscope` from
the harness and must not connect by itself. The official scorer is called with the port and is not modified.
`results.json` records `meta.port`, `meta.link_port`, `meta.slot` and the port of each run.

Anything else that needs a twin (for example `python -m bench311.record_library` with a twin you started) goes
through the launcher too, so the count of twins on the machine stays at three.
