#!/usr/bin/env python3
"""Drop result rows measured with code older than a fix, so the planner reruns them.

    python3 bench/drop_stale_rows.py --platform pm-gpu pm-cpu [--dry-run]
    python3 bench/drop_stale_rows.py --platform pm-gpu --host nid003464 --nodes 2   # one bad job

--host H... [--nodes N]: instead, drop every row (either code) whose first host is one of H (and
that ran on N nodes): the rows of one job whose allocation was wrong (weak-pm-gpu-n2 62188428 got
a 40 GB + an 80 GB A100 node, 2026-11-28).

Default rule: multi-device sparta_jax rows (procs > 1) whose code revision (row "rev") does not
contain the migration-buffer fix (2026-11-28, commit "Decomposed runs: migration buffers per
run ..."): before it, decomposed runs carried buffers 30-70x the traffic.  Rows are rewritten
in place under the platform's results directory (matrix.default_results()).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import matrix  # noqa: E402

FIX_GREP = "Decomposed runs: migration buffers per run"


def git(*args):
    return subprocess.run(["git", "-C", matrix.ROOT, *args], capture_output=True, text=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--platform", nargs="+", required=True)
    p.add_argument("--results", default=matrix.default_results())
    p.add_argument("--host", nargs="+", help="drop the rows whose host is one of these instead")
    p.add_argument("--nodes", type=int, help="with --host: only rows on this many nodes")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if a.host:
        for plat in a.platform:
            f = os.path.join(a.results, plat, "rows.jsonl")
            rows = [json.loads(ln) for ln in open(f) if ln.strip()]
            keep = [r for r in rows if not (r.get("host") in a.host and (a.nodes is None or r.get("nodes") == a.nodes))]
            print(f"{plat}: {len(rows) - len(keep)} rows on {a.host} dropped, {len(keep)} kept ({f})")
            if not a.dry_run:
                with open(f, "w") as fh:
                    fh.writelines(json.dumps(r) + "\n" for r in keep)
        return
    fix = git("log", "--format=%H", f"--grep={FIX_GREP}", "-1").stdout.strip()
    if not fix:
        sys.exit(f"no commit matching '{FIX_GREP}' here: git pull first")
    ok = {}

    def has_fix(rev):
        if rev not in ok:  # unknown revision -> stale
            ok[rev] = bool(rev) and git("merge-base", "--is-ancestor", fix, rev).returncode == 0
        return ok[rev]

    for plat in a.platform:
        f = os.path.join(a.results, plat, "rows.jsonl")
        rows = [json.loads(ln) for ln in open(f) if ln.strip()]
        keep = [r for r in rows if not (r["code"] == "jax" and r.get("procs", 1) > 1 and not has_fix(r.get("rev", "")))]
        print(f"{plat}: {len(rows) - len(keep)} stale multi-device JAX rows, {len(keep)} kept ({f})")
        if not a.dry_run:
            with open(f, "w") as fh:
                fh.writelines(json.dumps(r) + "\n" for r in keep)


if __name__ == "__main__":
    main()
