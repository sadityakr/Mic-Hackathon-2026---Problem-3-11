"""Publish a bench311 result as a score record on the shared branch ``bench/results``.

    python -m bench311.publish <results dir or results.json> [--machine NAME] [--note TEXT] [--push] [--remote R]

One JSON file per results directory, ``records/<YYYY-MM>/<started>_<machine>_<label>_<id>.json``, schema
``dash311_bench/v1``: the code the run used (``meta.code``: commit, branch, dirty, diff hash), the machine, and per run
the official scorer's record, our own angle, stage statuses, camera log and timing. No frames, no traces.

The record is committed to ``bench/results`` with git plumbing: your checkout, index and current branch are not touched.
All worktrees of a clone share that branch, so a dashboard on the same machine sees the record at once. ``--push``
also pushes the branch (remote: ``--remote``, else ``git config bench311.remote``, else the remote ``main`` tracks);
a dashboard elsewhere picks it up on its next fetch. Publishing the same results twice adds nothing (content id).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

BRANCH = "bench/results"
REF = "refs/heads/" + BRANCH
SCHEMA = "dash311_bench/v1"
KEEP_RUN = ("sample", "seed", "status", "error", "scorer_error", "score", "official", "independent", "camlog",
            "truth_start", "truth_end", "stage_truth", "t_run_start", "t_run_end", "worker_wall_s", "prepare_s",
            "prepare_seed", "repeat")


def git(repo: Path, *args, env=None, check=True, input=None) -> str:
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, env=env, input=input)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout.strip()


def code_of(meta: dict, results_dir: Path) -> dict:
    code = dict(meta.get("code") or {})
    diff = results_dir / "code.diff"
    if diff.is_file():
        code["diff_sha256"] = hashlib.sha256(diff.read_bytes()).hexdigest()
        code["diff_lines"] = sum(1 for _ in diff.open(errors="replace"))
    code.pop("worktree", None)             # a local path; the branch and commit identify the code
    return code


def build_record(results: Path, machine: str, note: str | None) -> dict:
    d = json.loads(results.read_text())
    meta = d.get("meta") or {}
    runs = []
    for r in d.get("runs") or []:
        x = {k: r.get(k) for k in KEEP_RUN if k in r}
        x["stages"] = [{k: s.get(k) for k in ("stage", "status", "note", "wall_s", "frames", "acq_s", "outcome", "attempt", "tilt_truth")}
                       for s in ((r.get("returned") or {}).get("stages") or r.get("stages") or [])]
        ret = r.get("returned") or {}
        x["returned"] = {k: ret.get(k) for k in ("final_pixel_nm", "rule_compliant_image", "priors", "frames", "acq_s", "wall_s")}
        runs.append(x)
    sol = meta.get("solution") or ""
    rec = {
        "schema": SCHEMA, "machine": machine, "note": note,
        "label": meta.get("label"), "set": meta.get("set"), "started": meta.get("started"), "finished": meta.get("finished"),
        "twin_mode": meta.get("twin_mode"), "timeout_s": meta.get("timeout_s"), "specimens": meta.get("specimens"),
        "seeds": meta.get("seeds"), "solution": Path(sol).name if sol else None,
        "solution_kind": "zone_axis (teammate)" if "/zone_axis/" in sol else ("emloop" if sol.endswith("/solution.py") else None),
        "code": code_of(meta, results.parent), "summary": d.get("summary"), "runs": runs,
    }
    # identity = the runs themselves (not who published them or the note), so re-publishing never duplicates
    body = json.dumps({k: rec[k] for k in ("label", "set", "started", "code", "runs")}, sort_keys=True, default=str)
    rec["id"] = hashlib.sha256(body.encode()).hexdigest()[:16]
    rec["published_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    return rec


def record_path(rec: dict) -> str:
    st = (rec.get("started") or time.strftime("%Y-%m-%dT%H:%M:%S")).replace(":", "")
    safe = lambda s: "".join(c if c.isalnum() or c in "-." else "-" for c in str(s or "x"))[:40]
    return f"records/{st[:7]}/{st}_{safe(rec['machine'])}_{safe(rec.get('label') or rec.get('set'))}_{rec['id']}.json"


def commit_record(repo: Path, rec: dict, path: str) -> tuple[str, bool]:
    """Add the file to bench/results on top of its current tip. Returns (commit, added)."""
    for _ in range(5):
        old = git(repo, "rev-parse", "-q", "--verify", REF, check=False) or None
        if old:
            listing = git(repo, "ls-tree", "-r", "--name-only", old)
            if any(l.endswith("_" + rec["id"] + ".json") for l in listing.splitlines()):
                return old, False
        with tempfile.TemporaryDirectory() as td:
            env = dict(os.environ, GIT_INDEX_FILE=str(Path(td) / "index"))
            if old:
                git(repo, "read-tree", old, env=env)
            blob = git(repo, "hash-object", "-w", "--stdin", input=json.dumps(rec, indent=1, sort_keys=True, default=str) + "\n")
            git(repo, "update-index", "--add", "--cacheinfo", f"100644,{blob},{path}", env=env)
            tree = git(repo, "write-tree", env=env)
        msg = f"bench: {rec['machine']} {rec.get('label') or rec.get('set') or ''} @ {(rec['code'] or {}).get('short') or '?'}"
        new = git(repo, "commit-tree", tree, *(["-p", old] if old else []), "-m", msg)
        r = subprocess.run(["git", "-C", str(repo), "update-ref", REF, new, old or "0" * 40], capture_output=True, text=True)
        if r.returncode == 0:
            return new, True
        time.sleep(0.2)                    # someone else published at the same moment: retry on the new tip
    raise RuntimeError("could not update bench/results (concurrent updates)")


def default_remote(repo: Path) -> str:
    return (git(repo, "config", "bench311.remote", check=False) or git(repo, "config", "branch.main.remote", check=False) or "origin")


def push(repo: Path, remote: str) -> None:
    """Push bench/results; if the remote moved, merge its records (union of files, no conflicts possible) and retry."""
    for _ in range(5):
        r = subprocess.run(["git", "-C", str(repo), "push", remote, f"{REF}:{REF}"], capture_output=True, text=True)
        if r.returncode == 0:
            print(f"pushed {BRANCH} to {remote}")
            return
        incoming = "refs/bench311/incoming"
        f = subprocess.run(["git", "-C", str(repo), "fetch", "--quiet", remote, f"+{REF}:{incoming}"], capture_output=True, text=True)
        if f.returncode != 0:
            raise RuntimeError(f"push failed and fetch failed: {r.stderr.strip()} / {f.stderr.strip()}")
        theirs = git(repo, "rev-parse", incoming)
        ours = git(repo, "rev-parse", REF)
        with tempfile.TemporaryDirectory() as td:
            env = dict(os.environ, GIT_INDEX_FILE=str(Path(td) / "index"))
            git(repo, "read-tree", theirs, env=env)
            for line in git(repo, "ls-tree", "-r", ours).splitlines():
                meta, p = line.split("\t", 1)
                mode, _, sha = meta.split()
                git(repo, "update-index", "--add", "--cacheinfo", f"{mode},{sha},{p}", env=env)
            tree = git(repo, "write-tree", env=env)
        new = git(repo, "commit-tree", tree, "-p", theirs, "-p", ours, "-m", "bench: merge records")
        git(repo, "update-ref", REF, new, ours)
    raise RuntimeError("push kept failing")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("results", help="a bench311 output directory or its results.json")
    ap.add_argument("--machine", default=os.environ.get("BENCH311_MACHINE") or socket.gethostname().split(".")[0],
                    help="name for the machine/instance (default: $BENCH311_MACHINE or the host name)")
    ap.add_argument("--note", help="one line of context shown with the record")
    ap.add_argument("--push", action="store_true", help="also push bench/results to the shared remote")
    ap.add_argument("--remote", help="remote for --push (default: git config bench311.remote, else main's remote)")
    a = ap.parse_args(argv)
    res = Path(a.results)
    res = res / "results.json" if res.is_dir() else res
    if not res.is_file():
        sys.exit(f"no results.json at {res}")
    repo = Path(__file__).resolve().parent.parent
    rec = build_record(res, a.machine, a.note)
    if not rec["runs"]:
        sys.exit("results.json has no runs: nothing to publish")
    if not (rec.get("code") or {}).get("commit"):
        print("warning: results.json has no meta.code (run predates code recording); the record says so", file=sys.stderr)
    path = record_path(rec)
    commit, added = commit_record(repo, rec, path)
    print(("published " if added else "already published ") + f"{path} on {BRANCH} ({commit[:7]})")
    mean = sum((r.get("score") or 0) for r in rec["runs"]) / len(rec["runs"])
    print(f"  {len(rec['runs'])} runs, mean official score {mean:.4f}, code {(rec['code'] or {}).get('short') or '?'}"
          f"{' (dirty)' if (rec['code'] or {}).get('dirty') else ''}, machine {rec['machine']}")
    if a.push:
        push(repo, a.remote or default_remote(repo))


if __name__ == "__main__":
    main()
