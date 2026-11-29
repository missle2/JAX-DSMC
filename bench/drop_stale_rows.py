#!/usr/bin/env python3
"""Drop result rows measured with code older than a fix, so the planner reruns them.

    python3 bench/drop_stale_rows.py --platform pm-gpu pm-cpu [--dry-run]
    python3 bench/drop_stale_rows.py --platform pm-gpu --host nid003464 --nodes 2   # one bad job
    python3 bench/drop_stale_rows.py --platform pm-gpu --deck sphere --fix-grep "Walk lane from"   # a later fix
    python3 bench/drop_stale_rows.py --platform pm-gpu --deck collide sphere --single-too --fix-grep "Collide prefix mode"

    python3 bench/drop_stale_rows.py --platform pm-cpu --variant kkomp32x4 --command-has '-k on t 8'

--variant V --command-has S: drop the rows of variant V whose SPARTA command contains S.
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
    p.add_argument("--variant", help="drop the rows of this variant whose command contains --command-has")
    p.add_argument("--command-has", help="with --variant: e.g. '-k on t 8' (switches of another deck)")
    p.add_argument("--fix-grep", default=None, help="commit message of the fix (default: the migration-buffer fix)")
    p.add_argument("--deck", nargs="+", default=None, help="only rows of these decks (default rule)")
    p.add_argument("--single-too", action="store_true",
                   help="default rule: single-device rows too (a fix inside the step, e.g. the collide prefix loops)")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if a.variant:
        for plat in a.platform:
            f = os.path.join(a.results, plat, "rows.jsonl")
            rows = [json.loads(ln) for ln in open(f) if ln.strip()]
            keep = [r for r in rows if not (r["variant"] == a.variant and (a.command_has or "") in (r.get("command") or ""))]
            print(f"{plat}: {len(rows) - len(keep)} {a.variant} rows with {a.command_has!r} dropped, {len(keep)} kept ({f})")
            if not a.dry_run:
                with open(f, "w") as fh:
                    fh.writelines(json.dumps(r) + "\n" for r in keep)
        return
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
    grep = a.fix_grep or FIX_GREP
    fix = git("log", "--format=%H", f"--grep={grep}", "-1").stdout.strip()
    if not fix:
        sys.exit(f"no commit matching '{grep}' here: git pull first")
    ok = {}

    def has_fix(rev):
        if rev not in ok:  # unknown revision -> stale
            ok[rev] = bool(rev) and git("merge-base", "--is-ancestor", fix, rev).returncode == 0
        return ok[rev]

    for plat in a.platform:
        f = os.path.join(a.results, plat, "rows.jsonl")
        rows = [json.loads(ln) for ln in open(f) if ln.strip()]
        keep = [r for r in rows if not (r["code"] == "jax" and (a.single_too or r.get("procs", 1) > 1)
                                        and (a.deck is None or r["deck"] in a.deck) and not has_fix(r.get("rev", "")))]
        what = "JAX" if a.single_too else "multi-device JAX"
        print(f"{plat}: {len(rows) - len(keep)} stale {what} rows, {len(keep)} kept ({f})")
        if not a.dry_run:
            with open(f, "w") as fh:
                fh.writelines(json.dumps(r) + "\n" for r in keep)


if __name__ == "__main__":
    main()
