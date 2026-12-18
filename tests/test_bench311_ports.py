"""bench311 port plumbing: environment / CLI -> twin command line, pid file, readiness check, connections."""
import importlib
import sys
import types

import pytest

VARS = ("BENCH311_PORT", "BENCH311_LINK_PORT", "BENCH311_TWIN_THREADS", "BENCH311_PIDLOG")


@pytest.fixture
def load(monkeypatch):
    """Import bench311.twin afresh under a given environment; restore the default module afterwards."""
    import bench311.twin as twin

    def _load(**env):
        for v in VARS:
            monkeypatch.delenv(v, raising=False)
        for k, v in env.items():
            monkeypatch.setenv(k, str(v))
        return importlib.reload(twin)

    import os
    before = {v: os.environ.get(v) for v in VARS}
    yield _load
    monkeypatch.undo()
    for v, old in before.items():                        # configure() writes os.environ directly
        os.environ.pop(v, None)
        if old is not None:
            os.environ[v] = old
    importlib.reload(twin)


def test_defaults_are_unchanged(load):
    t = load()
    assert (t.PORT, t.LINK_PORT, t.THREADS) == (7524, 8777, 4)
    assert t.twin_args() == []                           # the default twin command line carries no port option
    assert t.pidfile().name == "bench_twin.pid"
    e = t.env()
    assert e["OMP_NUM_THREADS"] == e["MKL_NUM_THREADS"] == "4" and e["TEM_TWIN_LEAN"] == "1"
    assert (e["BENCH311_PORT"], e["BENCH311_LINK_PORT"]) == ("7524", "8777")


def test_default_env_does_not_add_openblas(load, monkeypatch):
    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    assert "OPENBLAS_NUM_THREADS" not in load().env()


def test_environment_sets_ports_threads_and_pidfile(load):
    t = load(BENCH311_PORT=7534, BENCH311_LINK_PORT=8797, BENCH311_TWIN_THREADS=2)
    assert (t.PORT, t.LINK_PORT, t.THREADS) == (7534, 8797, 2)
    assert t.twin_args() == ["--port", "7534", "--link-port", "8797", "--host", "127.0.0.1", "--web-host", "127.0.0.1"]
    assert t.pidfile().name == "bench_twin.7534.pid" and t.pidfile() != t.pidfile(7544)
    e = t.env()
    assert e["OMP_NUM_THREADS"] == e["MKL_NUM_THREADS"] == e["OPENBLAS_NUM_THREADS"] == "2"
    assert (e["BENCH311_PORT"], e["BENCH311_LINK_PORT"]) == ("7534", "8797")


def test_configure_overrides_environment_and_reaches_workers(load):
    import os
    t = load(BENCH311_PORT=7534, BENCH311_LINK_PORT=8797)
    assert t.configure(7544, 8807, 3) == (7544, 8807, 3)
    assert (os.environ["BENCH311_PORT"], os.environ["BENCH311_LINK_PORT"], os.environ["BENCH311_TWIN_THREADS"]) == \
        ("7544", "8807", "3")
    assert t.env()["BENCH311_PORT"] == "7544" and t.pidfile().name == "bench_twin.7544.pid"
    assert t.configure() == (7544, 8807, 3)


def test_configure_rejects_half_default_or_equal_ports(load):
    t = load()
    for bad in ((7534, None), (None, 8797), (7600, 7600)):
        with pytest.raises(ValueError):
            t.configure(*bad)
        t = load()
    with pytest.raises(ValueError):
        load(BENCH311_PORT=0)


def test_port_checks_and_connection_use_the_configured_port(load, monkeypatch):
    t = load(BENCH311_PORT=7534, BENCH311_LINK_PORT=8797)
    seen = []

    class Sock:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def settimeout(self, _):
            pass

        def connect_ex(self, addr):
            seen.append(addr)
            return 0

    monkeypatch.setattr(t.socket, "socket", Sock)
    assert t.port_open() and t.port_open(8797)
    assert seen == [("127.0.0.1", 7534), ("127.0.0.1", 8797)]
    calls = []
    za = types.SimpleNamespace(connect=lambda host, port: calls.append((host, port)) or
                               types.SimpleNamespace(vacuum=types.SimpleNamespace(state="ok")))
    monkeypatch.setitem(sys.modules, "mlm3", types.SimpleNamespace(zone_axis=za))
    monkeypatch.setitem(sys.modules, "mlm3.zone_axis", za)
    assert t.ready(timeout=2.0)
    t.connect()
    assert calls == [("127.0.0.1", 7534)] * 2


def test_start_passes_ports_to_the_twin_and_writes_per_port_pidfile(load, monkeypatch, tmp_path):
    t = load(BENCH311_PORT=7544, BENCH311_LINK_PORT=8807, BENCH311_TWIN_THREADS=4)
    monkeypatch.setattr(t, "TMP", tmp_path)
    monkeypatch.setattr(t, "PIDLOG", tmp_path / "pids")
    monkeypatch.setattr(t, "port_open", lambda port=None, host=None: False)
    monkeypatch.setattr(t, "ready", lambda timeout=60.0, port=None: True)
    made = {}

    def popen(cmd, **kw):
        made.update(cmd=cmd, env=kw["env"])
        return types.SimpleNamespace(pid=424242)

    monkeypatch.setattr(t.subprocess, "Popen", popen)
    assert t.start(tmp_path / "twin.log") == 424242
    assert made["cmd"][:3] == ["nice", "-n", "10"]
    assert made["cmd"][4:] == ["-m", "tem_twin3", "--headless", "--no-workbench", "--port", "7544", "--link-port",
                               "8807", "--host", "127.0.0.1", "--web-host", "127.0.0.1"]
    assert made["env"]["OMP_NUM_THREADS"] == "4" and made["env"]["OPENBLAS_NUM_THREADS"] == "4"
    assert (tmp_path / "bench_twin.7544.pid").read_text() == "424242\n"
    assert not (tmp_path / "bench_twin.pid").exists()
    assert "424242 twin started" in (tmp_path / "pids").read_text()


def test_start_refuses_a_port_in_use(load, monkeypatch, tmp_path):
    t = load(BENCH311_PORT=7534, BENCH311_LINK_PORT=8797)
    monkeypatch.setattr(t, "TMP", tmp_path)
    monkeypatch.setattr(t, "port_open", lambda port=None, host=None: True)
    with pytest.raises(RuntimeError, match="port 7534"):
        t.start(tmp_path / "twin.log")


def test_cli_flags_reach_the_twin_module(load, monkeypatch, tmp_path):
    t = load()
    import bench311.__main__ as cli
    monkeypatch.setattr(cli, "twin", t)
    monkeypatch.setattr(cli, "preflight", lambda out=None: (100.0, 30.0))
    monkeypatch.setattr(cli.signal, "signal", lambda *a: None)
    monkeypatch.setattr(cli, "write_report", lambda out, meta, rows, specs: {"total_by_seed": {}})
    monkeypatch.setattr(t, "stop", lambda timeout=20.0: True)
    runs = []
    monkeypatch.setattr(cli, "run_one", lambda *a: runs.append((t.PORT, t.LINK_PORT, t.THREADS)) or
                        {"score": 0.0, "status": "ok"})
    cli.main(["solution.py", "--samples", "MgO_small_cubes", "--seeds", "201", "--out", str(tmp_path / "o"),
              "--port", "7534", "--link-port", "8797", "--twin-threads", "2"])
    assert runs == [(7534, 8797, 2)]
    import json
    meta = json.loads((tmp_path / "o" / "results.json").read_text())["meta"]
    assert (meta["port"], meta["link_port"], meta["twin_threads"]) == (7534, 8797, 2)


def test_no_state_leaks_out_of_these_tests():
    import os
    import bench311.twin as t
    assert not [v for v in VARS if v in os.environ]
    assert (t.PORT, t.LINK_PORT, t.THREADS, t.THREADS_EXPLICIT) == (7524, 8777, 4, False)
