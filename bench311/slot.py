"""Slot launcher: run a command that needs a twin in one of the machine's twin slots (three by default).

    python -m bench311.slot python -m bench311 solution.py --samples ... --seeds ... --out ... --label ...
    python -m bench311.slot [--slots N] [--threads N] [--] <command ...>

A slot is a lock file in the shared directory plus a pair of ports on 127.0.0.1:

    slot 0   twin.lock        7524 / 8777   (the old convention `flock twin.lock <command>` occupies this slot)
    slot 1   twin.slot1.lock  7534 / 8797
    slot 2   twin.slot2.lock  7544 / 8807

The launcher waits while memory is short or the load is high, takes the first free slot whose ports are free
(non-blocking flock(2), the same lock flock(1) uses; retries while all are busy), exports BENCH311_PORT,
BENCH311_LINK_PORT, BENCH311_SLOT, BENCH311_TWIN_THREADS and OMP/OPENBLAS/MKL_NUM_THREADS, and runs the command
under `nice -n 10`, holding the lock until the command exits.  Its exit status is the command's.

Environment: BENCH311_SLOTS (number of slots, 1-3), BENCH311_SLOT_THREADS (threads per slot),
BENCH311_SLOT_DIR (directory of the lock files).  Slots 1 and 2 are tried first, so that slot 0 stays free for
agents still using `flock twin.lock`."""
from __future__ import annotations

import argparse
import fcntl
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

MIN_MEM_AVAILABLE_GIB = 9.0        # wait while MemAvailable is below this
MAX_LOAD_1MIN = 14.0               # wait while the 1-minute load average is above this
N_SLOTS = 3                        # twins allowed on the machine at once
THREADS_PER_SLOT = 4               # OMP/OPENBLAS/MKL threads per slot (3 x 4 = 12, approved)
POLL_S = 5.0                       # pause between attempts while waiting
LOG_EVERY_S = 60.0                 # repeat the "waiting because ..." line this often
HOST = "127.0.0.1"
LOCK_DIR = Path("/data/aditya/Projects/other/tem-column-challenge/tmp")   # main checkout: shared by all worktrees
# (index, lock file, AutoScript port, link port); slot 0 is the pre-slot convention and must stay as it is
SLOTS = ((0, "twin.lock", 7524, 8777),
         (1, "twin.slot1.lock", 7534, 8797),
         (2, "twin.slot2.lock", 7544, 8807))
ORDER = (1, 2, 0)                  # preference: leave slot 0 to `flock twin.lock` users when another slot is free


def log(msg):
    print("[bench311.slot %s] %s" % (time.strftime("%H:%M:%S"), msg), file=sys.stderr, flush=True)


def mem_available_gib(path="/proc/meminfo"):
    for line in Path(path).read_text().splitlines():
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 2**20
    raise RuntimeError("no MemAvailable in %s" % path)


def load_1min():
    return os.getloadavg()[0]


def busy_reason(mem_gib, load, min_mem=None, max_load=None):
    """Why a twin must not start now, or None."""
    min_mem = MIN_MEM_AVAILABLE_GIB if min_mem is None else min_mem
    max_load = MAX_LOAD_1MIN if max_load is None else max_load
    why = []
    if mem_gib < min_mem:
        why.append("MemAvailable %.1f GiB < %.1f GiB" % (mem_gib, min_mem))
    if load > max_load:
        why.append("1-min load %.1f > %.1f" % (load, max_load))
    return "; ".join(why) or None


def port_open(port, host=HOST):
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def slot_table(n=N_SLOTS):
    if not 1 <= n <= len(SLOTS):
        raise ValueError("number of slots must be 1..%d, got %d" % (len(SLOTS), n))
    return [SLOTS[i] for i in ORDER if i < n]


def try_acquire(n=N_SLOTS, lock_dir=None, ports_busy=None, note=None):
    """Take the first free slot: returns (index, port, link_port, open lock file) or None.

    A slot whose lock is free but whose ports are in use (a twin left running outside the lock) is skipped."""
    lock_dir = Path(lock_dir or LOCK_DIR)
    lock_dir.mkdir(parents=True, exist_ok=True)
    ports_busy = ports_busy or (lambda port, link: port_open(port) or port_open(link))
    for idx, name, port, link in slot_table(n):
        f = open(lock_dir / name, "a")
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            f.close()
            continue
        if ports_busy(port, link):
            if note:
                note("slot %d is unlocked but port %d or %d is in use: skipped" % (idx, port, link))
            f.close()                                  # closing releases the lock
            continue
        return idx, port, link, f
    return None


def slot_env(idx, port, link, threads=THREADS_PER_SLOT, base=None):
    e = dict(os.environ if base is None else base)
    n = str(threads)
    e.update(BENCH311_SLOT=str(idx), BENCH311_PORT=str(port), BENCH311_LINK_PORT=str(link),
             BENCH311_TWIN_THREADS=n, OMP_NUM_THREADS=n, OPENBLAS_NUM_THREADS=n, MKL_NUM_THREADS=n)
    return e


def acquire(n=N_SLOTS, lock_dir=None, poll=POLL_S, sleep=time.sleep, clock=time.time,
            mem=mem_available_gib, load=load_1min, ports_busy=None):
    """Block until memory and load allow a twin AND a slot is free; return the slot (lock held)."""
    said = {}

    def say(key, msg):
        if clock() - said.get(key, -1e18) >= LOG_EVERY_S:
            said[key] = clock()
            log(msg)

    while True:
        why = busy_reason(mem(), load())
        if why:
            say("res", "waiting, no slot taken: %s" % why)
            sleep(poll)
            continue
        got = try_acquire(n, lock_dir, ports_busy, note=lambda m: say("port", m))
        if got is None:
            say("slots", "waiting: all %d slots are busy" % n)
            sleep(poll)
            continue
        return got


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bench311.slot", description=__doc__.split("\n")[0])
    ap.add_argument("--slots", type=int, default=int(os.environ.get("BENCH311_SLOTS") or N_SLOTS),
                    help="number of slots to use, 1-%d (default %d)" % (len(SLOTS), N_SLOTS))
    ap.add_argument("--threads", type=int, default=int(os.environ.get("BENCH311_SLOT_THREADS") or THREADS_PER_SLOT),
                    help="threads per slot (default %d)" % THREADS_PER_SLOT)
    ap.add_argument("command", nargs=argparse.REMAINDER, help="command to run in the slot")
    a = ap.parse_args(argv)
    cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not cmd:
        ap.error("no command given")
    if a.threads < 1:
        ap.error("--threads must be positive")
    try:
        slot_table(a.slots)
    except ValueError as ex:
        ap.error(str(ex))
    idx, port, link, lock = acquire(a.slots, os.environ.get("BENCH311_SLOT_DIR"))
    log("slot %d: ports %d/%d, %d threads, MemAvailable %.1f GiB, load %.1f; running: %s"
        % (idx, port, link, a.threads, mem_available_gib(), load_1min(), " ".join(cmd)))
    try:
        p = subprocess.Popen(["nice", "-n", "10", *cmd], env=slot_env(idx, port, link, a.threads))
    except OSError as ex:
        log("cannot start the command: %s" % ex)
        return 127
    for sig in (signal.SIGTERM, signal.SIGHUP):          # pass a stop request on; Ctrl-C reaches the child itself
        signal.signal(sig, lambda s, _f: p.send_signal(s))
    while True:
        try:
            rc = p.wait()
            break
        except KeyboardInterrupt:
            continue
    lock.close()
    log("slot %d released (exit status %d)" % (idx, rc))
    return rc if rc >= 0 else 128 - rc


if __name__ == "__main__":
    sys.exit(main())
