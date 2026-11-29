#!/usr/bin/env python3
"""Profile both codes under Nsight Systems: one GPU, or one node's GPUs as a decomposed run.

    python3 bench/profile_plan.py --platform alp-h200 [--particles 4M] [--submit]
    python3 bench/profile_plan.py --platform pm-gpu --gpus 4 --codes jax --decks sphere \\
        --particles 16M 32M 64M --submit                       # one report per process

For each deck and size, SPARTA (headline build + GPU protocol) and sparta_jax (the platform's
tuned per-deck settings) run ``--steps`` timed steps under `nsys profile -t cuda,nvtx`, and
`nsys stats` turns each report into per-kernel and per-memcpy CSV summaries:
    ${RESULTS_DIR}/profile/<code>_<deck>_<size>[_g<G>_r<rank>].nsys-rep
    ${RESULTS_DIR}/profile/<code>_<deck>_<size>[...]_{cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum}.csv
With --gpus G > 1 the run is decomposed over the node's G GPUs (one process each, as in the
scaling runs) and every process writes its own report (_r<SLURM_PROCID>).  Why 4 GPUs: sphere
on one Perlmutter node runs no faster than one GPU at 16M / 64M / 65.5M particles, but 2.2-3.7x
faster at 32M / 128M, with identical per-particle work counters (2026-11-28).
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import matrix  # noqa: E402

NSYS = "bash ${PWD}/bench/env/nsys.sh"  # finds nsys; absolute (SPARTA runs from bench/decks)


def parse_n(s):
    return int(float(s[:-1]) * {"K": 1e3, "M": 1e6}[s[-1]])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--platform", required=True)
    p.add_argument("--particles", nargs="+", default=["4M"], help="total particles, e.g. 16M 32M 64M")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--decks", nargs="+", default=["free", "collide", "sphere"])
    p.add_argument("--codes", nargs="+", default=["sparta", "jax"])
    p.add_argument("--gpus", type=int, default=1, help="GPUs of one node (> 1: decomposed, one report per process)")
    p.add_argument("--hlo", action="store_true",
                   help="no profiler: dump XLA's optimized HLO and list its large copies (bench/hlo_copies.py)")
    p.add_argument("--submit", action="store_true")
    a = p.parse_args()
    pf = matrix.PLATFORMS[a.platform]
    if not pf["gpu"] or pf.get("vendor", "nvidia") == "amd" or "mi100" in a.platform:
        sys.exit("NVIDIA GPU platforms only (nsys)")
    G = a.gpus
    cfg = matrix.best_config(a.platform)
    out = '"${RESULTS_DIR}/profile"'
    if a.hlo:
        out = '"${RESULTS_DIR}/hlo"'
    lines = [f"mkdir -p {out}" if a.hlo else f"mkdir -p {out}; {NSYS} --version"]
    nrun = 0
    for size in a.particles:
        n = parse_n(size)
        for deck in a.decks:
            for code in a.codes:
                r = matrix.mk_run(a.platform, code, deck, n, 1, G, cfg)
                r.reps, r.steps, r.est_s = 1, a.steps, 300.0  # timeout 20 min per run
                if code == "jax":
                    # command buffers off: XLA runs the step loop as a CUDA graph with conditional
                    # (while) nodes, whose kernels Nsight does not trace even with graph-node tracing
                    # (L40 profiles: 45 setup kernels, none from the loop, 2026-11-28).  Tuning measured
                    # them at 0.98-1.01x for this code, so the kernel mix is representative.
                    xf = (r.env.get("XLA_FLAGS", "") + " --xla_gpu_enable_command_buffer=").strip()
                    r.env = dict(r.env, XLA_FLAGS=xf)
                tag = f"{code}_{deck}_{size}" + (f"_g{G}" if G > 1 else "")
                if a.hlo:
                    if code != "jax":
                        continue
                    # dumps stay outside results/ (sync_logs copies results/); only the summary syncs
                    # absolute: XLA_FLAGS is single-quoted in the plan line
                    dump = os.path.join(os.path.dirname(os.path.abspath(matrix.default_results())), "hlo_dump", tag)
                    r.env = dict(r.env, XLA_FLAGS=f"{r.env['XLA_FLAGS']} --xla_dump_to={dump} --xla_dump_hlo_as_text")
                    line = matrix.plan_line(r, a.platform)
                    line = line.replace(f"--variant {shlex.quote(r.variant)}", f"--variant hlo_{r.variant}")
                    line = line.replace('--out "${RESULTS_DIR}"', f"--out {out}")
                    lines.append(f"rm -rf {dump}; {line}")
                    lines.append(f"python3 bench/hlo_copies.py {dump} > ${{RESULTS_DIR}}/hlo/{tag}_copies.txt; "
                                 f"head -40 ${{RESULTS_DIR}}/hlo/{tag}_copies.txt")
                    nrun += 1
                    continue
                rep = f"${{RESULTS_DIR}}/profile/{tag}" + ("_r%q{SLURM_PROCID}" if G > 1 else "")
                # --cuda-graph-trace=node: XLA launches most of a step as CUDA graphs (command buffers),
                # which the default trace reports as one opaque graph launch, not its kernels (first
                # RTX PRO 6000 profile: 0.55 s of JAX kernels for a 6.5 s sphere run, 2026-11-28)
                prof = f"{NSYS} profile -t cuda,nvtx --cuda-graph-trace=node --force-overwrite true -o {rep}"
                line = matrix.plan_line(r, a.platform)
                line = line.replace(f"--variant {shlex.quote(r.variant)}", f"--variant prof_{r.variant}")
                line = line.replace('--out "${RESULTS_DIR}"', f"--out {out}")
                launch = f"$(pf_launch 1 {G} {'bind' if G == 1 else 'nobind'})"
                if code == "sparta":  # the profiler goes between srun and spa
                    line = line.replace(f'--launch "{launch}"', f"--launch \"{launch} {prof}\"")
                else:
                    line = line.replace(f"{launch} python3", f"{launch} {prof} python3")
                if prof not in line:
                    sys.exit(f"could not insert nsys into: {line}")
                lines.append(line)
                nrun += 1
                base = f"${{RESULTS_DIR}}/profile/{tag}"
                for k in range(G) if G > 1 else [None]:
                    rk = base if k is None else f"{base}_r{k}"
                    lines.append(f"{NSYS} stats --force-export=true --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,"
                                 f"cuda_api_sum --format csv --output {rk} {rk}.nsys-rep > /dev/null && ls {rk}_*.csv")
    plan_dir = os.path.join(matrix.ROOT, "bench", "plans", a.platform)
    os.makedirs(plan_dir, exist_ok=True)
    name = f"{'hlo' if a.hlo else 'profile'}-{a.platform}-g{G}-" + "-".join(a.particles)
    plan = os.path.join(plan_dir, f"{name}.plan")
    with open(plan, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"plan {plan}: {nrun} profiled runs")
    if a.submit:
        res = matrix.sbatch_args(a.platform, 1, 0 if G == pf["devices"] else G)
        os.makedirs(os.path.join(matrix.ROOT, "joblogs"), exist_ok=True)
        cmd = ["sbatch", *shlex.split(res), f"--time={'01:00:00' if G > 1 else '00:45:00'}", f"--job-name={name}",
               f"--output={os.path.join(matrix.ROOT, 'joblogs', '%x_%j.out')}",
               f"--export=ALL,PLATFORM={a.platform},PLAN={plan}", os.path.join(HERE, "jobs", "bench.sbatch")]
        print("+", " ".join(shlex.quote(c) for c in cmd))
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
