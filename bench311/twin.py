"""Start, check and stop the EDMORE TEM twin for bench311 (one instance per port pair, 127.0.0.1 only).

Ports and thread count come from the environment (``BENCH311_PORT``, ``BENCH311_LINK_PORT``,
``BENCH311_TWIN_THREADS``) or from ``configure()`` (the CLI flags); without either, the twin runs exactly as before
on 7524/8777 with 4 threads.  ``python -m bench311.slot <command>`` sets them for one of three machine-wide slots.

The pid written to ``tmp/pids`` (append-only log) and ``tmp/bench_twin.pid`` (current) is the twin's python
process; ``nice`` execs into it, so Popen's pid is that process.  Its headless Chromium exits with it."""
from __future__ import annotations

import os
import signal
import socket
import subprocess
import time
from pathlib import Path

WT = Path(__file__).resolve().parents[1]
TMP = WT / "tmp"
PIDLOG = Path(os.environ.get("BENCH311_PIDLOG") or TMP / "pids")
HOST = "127.0.0.1"
DEFAULT_PORT, DEFAULT_LINK_PORT, DEFAULT_THREADS = 7524, 8777, 4
# Machine paths: laufey's by default; another machine sets BENCH311_PY (python with the twin's dependencies) and
# EDMORE (upstream clone), and then its own PLAYWRIGHT_BROWSERS_PATH / TMPDIR / XDG_CACHE_HOME are kept as they are.
_LOCAL = bool(os.environ.get("BENCH311_PY") or os.environ.get("EDMORE"))
PY = os.environ.get("BENCH311_PY") or "/data/aditya/Projects/other/tem-column-challenge/.venv/bin/python"
EDMORE = os.environ.get("EDMORE") or "/data/aditya/Projects/other/EDMORE-upstream"
ENV = {"EDMORE": EDMORE, "TEM_TWIN_LEAN": "1"}
if not _LOCAL:
    ENV.update({
        "PLAYWRIGHT_BROWSERS_PATH": "/data/aditya/.cache/ms-playwright",
        "TMPDIR": "/data/aditya/tmp",
        "XDG_CACHE_HOME": "/data/aditya/.cache",
    })


def _env_int(name, default):
    v = os.environ.get(name, "").strip()
    if not v:
        return default
    n = int(v)
    if n < 1:
        raise ValueError("%s must be a positive integer, got %r" % (name, v))
    return n


PORT = _env_int("BENCH311_PORT", DEFAULT_PORT)                  # AutoScript server of the twin
LINK_PORT = _env_int("BENCH311_LINK_PORT", DEFAULT_LINK_PORT)   # WebSocket between the twin and its page
THREADS = _env_int("BENCH311_TWIN_THREADS", DEFAULT_THREADS)
THREADS_EXPLICIT = bool(os.environ.get("BENCH311_TWIN_THREADS", "").strip())


def configure(port=None, link_port=None, threads=None):
    """Set ports / thread count for this process and (through the environment) for the workers it starts."""
    global PORT, LINK_PORT, THREADS, THREADS_EXPLICIT
    if port is not None:
        PORT = int(port)
    if link_port is not None:
        LINK_PORT = int(link_port)
    if threads is not None:
        THREADS, THREADS_EXPLICIT = int(threads), True
    if PORT == LINK_PORT:
        raise ValueError("AutoScript port and link port must differ (both %d)" % PORT)
    if (PORT == DEFAULT_PORT) != (LINK_PORT == DEFAULT_LINK_PORT):
        raise ValueError("ports %d/%d: change both ports or neither (one default port would clash with the "
                         "default twin)" % (PORT, LINK_PORT))
    os.environ["BENCH311_PORT"], os.environ["BENCH311_LINK_PORT"] = str(PORT), str(LINK_PORT)
    if THREADS_EXPLICIT:
        os.environ["BENCH311_TWIN_THREADS"] = str(THREADS)
    return PORT, LINK_PORT, THREADS


def pidfile(port=None):
    """Per-port pid file, so two benches in one worktree do not clash; the default port keeps the old name."""
    port = PORT if port is None else port
    return TMP / ("bench_twin.pid" if port == DEFAULT_PORT else "bench_twin.%d.pid" % port)


def twin_args(port=None, link_port=None):
    """Port arguments for tem_twin3; none at the defaults, so the default command line is unchanged."""
    port = PORT if port is None else port
    link_port = LINK_PORT if link_port is None else link_port
    if port == DEFAULT_PORT and link_port == DEFAULT_LINK_PORT:
        return []
    return ["--port", str(port), "--link-port", str(link_port), "--host", HOST, "--web-host", HOST]


def env():
    e = dict(os.environ)
    e.update(ENV)
    n = str(THREADS)
    e["OMP_NUM_THREADS"] = e["MKL_NUM_THREADS"] = n
    if THREADS_EXPLICIT:                              # the default run never set this one; keep it that way
        e["OPENBLAS_NUM_THREADS"] = n
    e["BENCH311_PORT"], e["BENCH311_LINK_PORT"] = str(PORT), str(LINK_PORT)
    return e


def port_open(port=None, host=HOST):
    port = PORT if port is None else port
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def alive(pid):
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:                                            # a zombie is not alive
        return Path("/proc/%d/stat" % pid).read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def current_pid():
    try:
        pid = int(pidfile().read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return None
    return pid if alive(pid) else None


def _log(msg):
    TMP.mkdir(exist_ok=True)
    with open(PIDLOG, "a") as f:
        f.write("%s %s\n" % (time.strftime("%Y-%m-%dT%H:%M:%S"), msg))


def connect(port=None):
    """AutoScript client on this bench's twin, through the official connect() (which takes the port)."""
    import sys
    if str(WT / "MLM3_Challenges") not in sys.path:
        sys.path.insert(0, str(WT / "MLM3_Challenges"))
    from mlm3 import zone_axis as za
    return za.connect(host=HOST, port=PORT if port is None else port)


def ready(timeout=60.0, port=None):
    """True once an AutoScript client can connect and read the vacuum state."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        if port_open(port):
            try:
                m = connect(port)
                _ = m.vacuum.state
                return True
            except Exception:
                pass
        time.sleep(0.5)
    return False


def start(log_path=None, extra_args=(), timeout=90.0, headless=True):
    """Start a twin if none of ours is running and the port is free; return its pid.

    headless=False starts no browser: the twin waits for its page to be opened elsewhere (bench311.live)."""
    pid = current_pid()
    if pid is not None and port_open():
        return pid
    if port_open():
        raise RuntimeError("port %d is in use by a process bench311 did not start; refusing to start a second twin"
                           % PORT)
    if LINK_PORT != DEFAULT_LINK_PORT and port_open(LINK_PORT):
        raise RuntimeError("link port %d is in use; refusing to start a twin on it" % LINK_PORT)
    log_path = Path(log_path or TMP / "twin.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["nice", "-n", "10", PY, "-m", "tem_twin3", "--headless" if headless else "--no-browser", "--no-workbench",
           *twin_args(), *extra_args]
    with open(log_path, "ab") as lf:
        p = subprocess.Popen(cmd, cwd=EDMORE + "/vendor/talos-twin", env=env(), stdout=lf, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, start_new_session=True)
    TMP.mkdir(exist_ok=True)
    pidfile().write_text("%d\n" % p.pid)
    _log("%d twin started by bench311 (%s)" % (p.pid, " ".join(cmd[3:])))
    if not ready(timeout):
        stop()
        raise RuntimeError("twin did not become ready in %.0f s (see %s)" % (timeout, log_path))
    return p.pid


def stop(timeout=20.0):
    """Stop the twin bench311 started (by pid only).  Returns True if it is gone."""
    pid = current_pid()
    if pid is None:
        return True
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        pass
    t0 = time.time()
    while alive(pid) and time.time() - t0 < timeout:
        time.sleep(0.25)
    if alive(pid):
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
        time.sleep(1.0)
    t0 = time.time()
    while port_open() and time.time() - t0 < timeout:       # wait for the port to be released
        time.sleep(0.25)
    _log("%d twin stopped by bench311 (alive=%s)" % (pid, alive(pid)))
    pidfile().unlink(missing_ok=True)
    return not alive(pid)


def restart(log_path=None):
    stop()
    return start(log_path)


def tree_memory(pid):
    """(summed RSS of pid and its descendants in bytes, MemAvailable in bytes)."""
    kids = {}
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                ppid = int(Path("/proc/%s/stat" % d).read_text().rsplit(")", 1)[1].split()[1])
                kids.setdefault(ppid, []).append(int(d))
            except (OSError, ValueError, IndexError):
                pass
    tot, st = 0, [pid]
    while st:
        q = st.pop()
        st += kids.get(q, [])
        try:
            for line in Path("/proc/%d/status" % q).read_text().splitlines():
                if line.startswith("VmRSS"):
                    tot += int(line.split()[1]) * 1024
        except OSError:
            pass
    avail = 0
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable"):
            avail = int(line.split()[1]) * 1024
    return tot, avail
