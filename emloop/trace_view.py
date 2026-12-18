"""Microscopist-readable view of a run trace: ``python -m emloop.trace_view <trace.jsonl> [--all]``.

Stdlib + ``emloop.core.trace.read`` only. Never raises on missing keys or malformed lines.
By default noisy events (config_used, and unknown kinds) are listed only with --all."""
from __future__ import annotations

import sys
from collections import defaultdict
from typing import Any

from emloop.core.trace import read

MAXLEN = 110
DEFAULT_KINDS = {"run_start", "run_end", "stage_start", "stage_end", "frame", "feature", "action", "readback",
                 "belief", "guard", "estimate", "compute", "note"}


def g(x: float, n: int = 4) -> str:
    return "%.*g" % (n, x)


def fmt(v: Any, n: int = 4) -> str:
    if isinstance(v, bool) or v is None:
        return str(v)
    if isinstance(v, (int, float)):
        return g(v, n)
    if isinstance(v, (list, tuple)):
        return "[" + ",".join(fmt(x, n) for x in v[:6]) + (",..." if len(v) > 6 else "") + "]"
    if isinstance(v, dict):
        return kv(v, n)
    return str(v)


def kv(d: Any, n: int = 4, skip: tuple = ()) -> str:
    if not isinstance(d, dict):
        return fmt(d, n)
    return " ".join("%s=%s" % (k, fmt(v, n)) for k, v in d.items() if k not in skip)


def _num(x: Any) -> float | None:
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def describe(e: dict) -> str:
    k = e.get("event")
    if k in ("stage_start", "stage_end"):
        parts = []
        if k == "stage_end" and "status" in e:
            parts.append(str(e.get("status")))
        elif k == "stage_end" and "ok" in e:
            parts.append("ok" if e.get("ok") else "FAILED")
        for key in ("note", "error", "estimate"):
            if e.get(key) not in (None, "", {}):
                parts.append("%s: %s" % (key, fmt(e[key])))
        rest = kv(e, skip=("t", "event", "id", "stage", "ok", "note", "error", "estimate"))
        return " | ".join(parts + ([rest] if rest else []))
    if k == "frame":
        s = e.get("sampling") if isinstance(e.get("sampling"), dict) else {}
        t0, t1 = _num(e.get("t0")), _num(e.get("t1"))
        acq = " acq=%ss" % g(t1 - t0, 3) if t0 is not None and t1 is not None else ""
        px = "%s %s" % (fmt(s.get("pixel")), s.get("unit", "")) if "pixel" in s else "px=?"
        return "%s %sx%s %s %s purpose=%s%s -> %s" % (e.get("detector", "?"), e.get("size", "?"), e.get("size", "?"),
                                                    e.get("mode", "?"), px, e.get("purpose", "?"), acq,
                                                    e.get("stored") or "not stored")
    if k == "feature":
        sig = e.get("sigma")
        pm = " ± %s" % fmt(sig, 3) if sig is not None else ""
        return "%s = %s%s %s valid=%s src=%s" % (e.get("quantity", "?"), fmt(e.get("value"), 4), pm, e.get("unit", ""),
                                                 e.get("valid", "?"), e.get("source", "?"))
    if k == "action":
        rb = e.get("readback")
        return "%s -> %s mode=%s reason=%s%s" % (e.get("control", "?"), fmt(e.get("target")), e.get("mode", "?"),
                                                e.get("reason", ""), " readback: " + kv(rb) if rb else "")
    if k == "readback":
        return kv(e.get("values", {}))
    if k == "belief":
        b = e.get("belief") if isinstance(e.get("belief"), dict) else {}
        items = []
        for key, v in b.items():
            if isinstance(v, dict) and "mean" in v:
                items.append("%s=%s±%s" % (key, fmt(v["mean"], 3), fmt(v.get("sigma"), 2)))
        return "cause=%s %s" % (e.get("cause", ""), " ".join(items))
    if k == "guard":
        return "%s rule=%s %s%s" % ("ALLOWED" if e.get("allowed") else "REFUSED", e.get("rule", "?"),
                                    e.get("reason", ""),
                                    " peak_rate=%s" % fmt(e["predicted_peak_rate"]) if e.get("predicted_peak_rate")
                                    is not None else "")
    if k == "estimate":
        return "%s = %s%s" % (e.get("quantity", "?"), fmt(e.get("value")),
                              " ± %s" % fmt(e["sigma"], 3) if e.get("sigma") is not None else "")
    if k == "compute":
        return "%ss %s" % (fmt(e.get("seconds"), 3), e.get("what", ""))
    if k == "note":
        return str(e.get("text", ""))
    return kv(e, skip=("t", "event", "id", "stage")) if k not in ("run_start", "run_end") else \
        kv(e, skip=("t", "event", "id"))


def trunc(s: str) -> str:
    s = s.replace("\n", " ")
    return s if len(s) <= MAXLEN else s[:MAXLEN - 3] + "..."


def render(events: list[dict], show_all: bool = False) -> str:
    events = [e for e in events if isinstance(e, dict)]
    ts = [t for t in (_num(e.get("t")) for e in events) if t is not None]
    t0 = ts[0] if ts else 0.0
    lines = ["%8s  %-14s %-12s %s" % ("t[s]", "stage", "event", "what")]
    for e in events:
        kind = str(e.get("event", "?"))
        if not show_all and kind not in DEFAULT_KINDS:
            continue
        t = _num(e.get("t"))
        try:
            text = describe(e)
        except Exception as ex:                                   # never crash on odd content
            text = "(unreadable: %r)" % ex
        lines.append(trunc("%8s  %-14s %-12s %s" % (g(t - t0, 4) if t is not None else "?",
                                                    str(e.get("stage", ""))[:14], kind, text)))
    lines += ["", "Per-stage summary", "%-16s %-7s %8s  %-26s %8s %8s %7s" %
              ("stage", "status", "wall_s", "frames", "acq_s", "comp_s", "refused")]
    st: dict[str, dict] = defaultdict(lambda: {"ok": None, "t0": None, "t1": None, "det": defaultdict(int),
                                               "acq": 0.0, "comp": 0.0, "ref": 0})
    order: list[str] = []
    for e in events:
        name = str(e.get("stage", "-"))
        if name not in st:
            order.append(name)
        s, kind, t = st[name], e.get("event"), _num(e.get("t"))
        if t is not None:
            s["t0"] = t if s["t0"] is None else s["t0"]
            s["t1"] = t
        if kind == "stage_end":
            s["ok"] = e.get("status", e.get("ok"))
        elif kind == "frame":
            s["det"][str(e.get("detector", "?"))] += 1
            a, b = _num(e.get("t0")), _num(e.get("t1"))
            if a is not None and b is not None:
                s["acq"] += b - a
        elif kind == "compute":
            s["comp"] += _num(e.get("seconds")) or 0.0
        elif kind == "guard" and not e.get("allowed", True):
            s["ref"] += 1
    for name in order:
        s = st[name]
        status = "-" if s["ok"] is None else (s["ok"] if isinstance(s["ok"], str) else ("ok" if s["ok"] else "FAILED"))
        wall = g(s["t1"] - s["t0"], 4) if s["t0"] is not None else "?"
        det = ",".join("%s:%d" % kv_ for kv_ in s["det"].items()) or "-"
        lines.append("%-16s %-7s %8s  %-26s %8s %8s %7d" % (name[:16], status, wall, det[:26], g(s["acq"], 3),
                                                            g(s["comp"], 3), s["ref"]))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    show_all = "--all" in argv
    paths = [a for a in argv if not a.startswith("--")]
    if len(paths) != 1:
        print("usage: python -m emloop.trace_view <trace.jsonl> [--all]", file=sys.stderr)
        return 2
    events = read(paths[0])
    if not events:
        print("no events in %s" % paths[0], file=sys.stderr)
        return 1
    print(render(events, show_all))
    return 0


if __name__ == "__main__":
    sys.exit(main())
