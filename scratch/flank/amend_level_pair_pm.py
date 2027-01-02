"""Extend pending four-lane plans in place. Run from the submission checkout."""

import argparse
import os
from pathlib import Path
import re
import subprocess
import tempfile

from level_pair_cases import cases, paper_seeds, plan

LOGS = Path("examples/mesh/cluster/logs")
PART = r"examples/mesh/cluster/logs/levelpair\.[A-Za-z0-9]{8}\.\d{3}"


def run(*args):
    return subprocess.check_output(args, text=True).strip()


def pending(job):
    fields = dict(
        t.split("=", 1) for t in run("scontrol", "show", "job", "-o", job).split() if "=" in t
    )
    expected = {"JobId": job, "JobState": "PENDING"}
    errors = [
        f"{key}={fields.get(key)!r} (expected {value!r})"
        for key, value in expected.items()
        if fields.get(key) != value
    ]
    if fields.get("QOS") not in ("regular", "gpu_regular"):
        errors.append(f"QOS={fields.get('QOS')!r} (expected regular or gpu_regular)")
    if not fields.get("UserId", "").endswith(f"({os.getuid()})"):
        errors.append(f"UserId={fields.get('UserId')!r} (expected UID {os.getuid()})")
    workdir = fields.get("WorkDir")
    try:
        same = workdir and Path(workdir).samefile(Path.cwd())
    except OSError:
        same = False
    if not same:
        errors.append(f"Slurm WorkDir={workdir!r}, current directory={str(Path.cwd())!r}")
    if errors:
        raise ValueError(f"Job {job} failed preflight. " + ". ".join(errors))
    return fields


def parts(jobs):
    lines = run("sacct", "-X", "-nP", "-j", ",".join(jobs), "-o", "JobIDRaw,SubmitLine%4096")
    result = {}
    for line in lines.splitlines():
        job, _, command = line.partition("|")
        match = re.search(r"\bPLAN=(" + PART + r")(?=\s|$)", command)
        if match and job in jobs:
            result[job] = Path(match[1])
    return result


def expand(path, label):
    """Preserve the original wrapper, validate every original task, and allow retries."""
    if not re.fullmatch(PART, str(path)) or path.is_symlink():
        raise ValueError(path)
    gate = next(
        g for g in cases("paper_disk") if label in (f"pair_{g}_s2048", f"pair_fd_{g}_s2048")
    )
    n = paper_seeds(gate)
    prefix = label.removesuffix("2048")
    original = path.read_text()
    wrapper = original.splitlines()[0].split("\t", 1)[1].split("python3 -u ", 1)[0]
    lines = [
        f"{name}\t{wrapper}python3 -u {cmd}\n"
        for name, cmd in plan(gate, n)
        if name.startswith(prefix)
    ]
    if len(lines) != n or original not in ("".join(lines[:4]), "".join(lines)):
        raise ValueError(f"{path} does not match {label}")
    hours = max(4, n // 4 * (2 if "h1000" in gate else 1))
    return original, "".join(lines), hours


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", nargs="+", type=int)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument(
        "--prefix", help="Explicit original levelpair.XXXXXXXX path if sacct lacks SubmitLine"
    )
    args = parser.parse_args()
    jobs = list(map(str, args.jobs))
    paths = {} if args.prefix else parts(jobs)
    changes = {}
    labels = set()
    for job in jobs:
        info = pending(job)
        label = info["JobName"]
        if label in labels:
            raise ValueError(f"Duplicate job name {label}")
        labels.add(label)
        if args.prefix:
            matches = [
                p
                for p in LOGS.glob("levelpair.????????.[0-9][0-9][0-9]")
                if str(p)[:-4] == args.prefix and p.read_text().startswith(label + "\t")
            ]
            if len(matches) == 1:
                paths[job] = matches[0]
        if job not in paths:
            raise ValueError(
                f"No PLAN for {job}. Supply --prefix examples/mesh/cluster/logs/levelpair.XXXXXXXX"
            )
        path = paths[job]
        old, new, hours = expand(path, label)
        limit = f"{hours // 24}-{hours % 24:02}:00:00" if hours >= 24 else f"{hours:02}:00:00"
        print(
            job,
            label,
            path,
            len(old.splitlines()),
            "->",
            len(new.splitlines()),
            info["TimeLimit"],
            "->",
            limit,
            flush=True,
        )
        if old != new:
            changes[job] = path, label, old, new, limit
    if not args.apply:
        print("Dry run. Use --apply to update the listed pending jobs.")
        return
    for job, (path, label, old, new, limit) in changes.items():
        before = pending(job)
        if before["JobName"] != label or path.read_text() != old:
            raise ValueError(f"Changed since preview {job}")
        backup = path.with_name(path.name + ".pilot-" + job)
        if not backup.exists():
            backup.write_text(old)
        if backup.read_text() != old:
            raise ValueError(backup)
        with tempfile.NamedTemporaryFile(mode="w", dir=LOGS, delete=False) as stream:
            stream.write(new)
            tmp = Path(stream.name)
        try:
            if before["TimeLimit"] != limit:
                if before["TimeLimit"] != "04:00:00":
                    raise ValueError(f"Unexpected pilot limit for {job}")
                run("scontrol", "update", f"JobId={job}", f"TimeLimit={limit}")
            current = pending(job)
            if current["TimeLimit"] != limit or path.read_text() != old:
                raise ValueError(f"Verify time limit and PLAN for {job}")
            os.replace(tmp, path)
            print("Updated", job, flush=True)
        finally:
            tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
