#!/usr/bin/env python3
"""Smoke test of JAX CPU multi-process collectives (gloo): context setup time, repeat calls,
and whether a skew between processes before a collective breaks it -- with and without a
coordination-service barrier in front.

Login node (P local processes, small):
    python3 bench/gloo_smoke.py --spawn 2 --devices 16 --mode basic
    python3 bench/gloo_smoke.py --spawn 2 --devices 16 --mode skew    --skew 45   # fails after 30 s
    python3 bench/gloo_smoke.py --spawn 2 --devices 16 --mode barrier --skew 45   # OK
Allocation (one process per node, the study's layout):
    srun -N 2 -n 2 -c 256 --cpu-bind=cores python3 bench/gloo_smoke.py --devices 128 --mode skew --skew 60

Why: the 2-node JAX CPU gate (62191950) connected 256 gloo ranks and ran one rep, then the next
run died in "Gloo context initialization failed: GetKeyValue() timed out" at its first
collective (2026-11-28).  Hypothesis: gloo's context setup waits a fixed time for every rank, so
a process that reaches the collective late (compiling while the other loaded from the
compilation cache, building geometry, ...) times the other out.  A barrier (no timeout to speak
of) before each first collective would then absorb the skew.

Result (laptop, jax 0.6.2, 2 x 2 devices, 2026-11-28): a 90 s skew before the FIRST collective
fails both processes after 30.0 s with exactly the cluster's error ("Gloo context initialization
failed: DEADLINE_EXCEEDED: GetKeyValue() timed out ... duration: 29.999999942s"); the same skew
behind wait_at_barrier passes; a skew before a LATER collective (context already set up) is
harmless.  -> sparta_jax.driver._sync barriers before particle creation and before each run.

--mode async / async_block (2026-11-29): two collective programs dispatched back to back without
waiting, as the timed loop does.  jax 0.6.2, 2 x 32 devices: hangs (2/2, after ~100-300
iterations); waiting between them passes.  jax 0.12.1 (the clusters'): passes 3/3 at 2 x 64
devices, 1500 iterations -- not the cause of the 2-node CPU timeouts (62197704).  Those were
per-rank recompiles of particle creation and a per-array process_allgather (sim3d.create_core,
decomp3d.reduce_stats): local 2 x 64, 4M free went from 200 / 140 / >300 s per rep to 43 / 39 / 39.
With those fixed, the next 2-node gate (62243739) hung in the first gloo collective of the run
(both processes in diag0's device_get, all 256 ranks connected), while 2 x 128 on one host passes.

--collectives mpi (MPItrampoline, `mpirun -np P ... --devices 1`; 2026-11-29, jax 0.12.1, Open
MPI 4.1): this smoke test passes 4 and 16 processes (with driver.mpi_exit_after_finalize), but the
real deck fails in random processes: XLA's MPI collectives accept calls only from the thread
that initialized MPI, and XLA:CPU runs them on pool threads (async dispatch off and
--xla_cpu_use_thunk_runtime=false do not help).
"""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time


def child(a):
    import jax

    jax.config.update("jax_platforms", "cpu")
    jax.config.update("jax_cpu_collectives_implementation", a.collectives)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from sparta_jax import driver as _drv
    if a.collectives == "mpi":
        _drv.mpi_exit_after_finalize()
    if "OMPI_COMM_WORLD_SIZE" in os.environ:  # mpirun (Open MPI) on one host
        jax.distributed.initialize(coordinator_address=a.coordinator or "127.0.0.1:61235",
                                   num_processes=int(os.environ["OMPI_COMM_WORLD_SIZE"]),
                                   process_id=int(os.environ["OMPI_COMM_WORLD_RANK"]))
        a.nproc = int(os.environ["OMPI_COMM_WORLD_SIZE"])
    elif a.coordinator:  # spawned locally
        jax.distributed.initialize(coordinator_address=a.coordinator, num_processes=a.nproc, process_id=a.pid)
    else:  # srun
        jax.distributed.initialize()
    import jax.numpy as jnp
    import numpy as np
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from sparta_jax.decomp3d import shard_map  # the repo's version shim
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from jax._src import distributed

    me, nd = jax.process_index(), jax.device_count()
    mesh = Mesh(np.array(jax.devices()), ("r",))
    sh = NamedSharding(mesh, P("r"))
    x = jax.make_array_from_callback((nd * 4,), sh, lambda idx: np.ones(4, np.float32))

    def mk(shift):
        def body(v):
            s = jax.lax.psum(jnp.sum(v), "r")
            p = jax.lax.ppermute(v, "r", [(i, (i + shift) % nd) for i in range(nd)])
            return p + s
        return jax.jit(shard_map(body, mesh, P("r"), P("r")))

    def timed(label, f):
        t0 = time.perf_counter()
        out = f(x)
        out.block_until_ready()
        print(f"[p{me}] {label}: {time.perf_counter() - t0:7.2f} s", flush=True)

    nfd = lambda: len(os.listdir("/proc/self/fd"))  # noqa: E731
    print(f"[p{me}] {jax.process_count()} processes, {nd} devices ({jax.local_device_count()} local), fds {nfd()}",
          flush=True)
    f1 = mk(1)
    f1.lower(x).compile()
    if a.mode in ("skew", "barrier"):
        # the production failure: a fresh process's FIRST collective (gloo context setup) with
        # one process late; once a context exists a skew is harmless (local test, 2026-11-28)
        if me == a.nproc - 1:
            print(f"[p{me}] sleeping {a.skew} s before the first collective (a late process)", flush=True)
            time.sleep(a.skew)
        if a.mode == "barrier":
            t0 = time.perf_counter()
            distributed.global_state.client.wait_at_barrier("smoke_first", int((a.skew + 600) * 1000))
            print(f"[p{me}] barrier waited {time.perf_counter() - t0:.1f} s", flush=True)
    timed(f"first collective (context setup + run; {a.mode})", f1)
    for k in range(3):
        timed(f"repeat {k + 1}", f1)
    print(f"[p{me}] fds after first context: {nfd()}", flush=True)
    if a.mode in ("skew2", "barrier2"):  # skew before a later collective (context exists): harmless
        f2 = mk(2)  # a new executable, compiled now (compile time differs per process)
        f2.lower(x).compile()
        if me == a.nproc - 1:
            print(f"[p{me}] sleeping {a.skew} s (a late process)", flush=True)
            time.sleep(a.skew)
        if a.mode == "barrier":
            t0 = time.perf_counter()
            distributed.global_state.client.wait_at_barrier("smoke_skew", int((a.skew + 600) * 1000))
            print(f"[p{me}] barrier waited {time.perf_counter() - t0:.1f} s", flush=True)
        timed(f"new collective after a {a.skew} s skew ({a.mode})", f2)
        timed("repeat", f2)
    if a.mode in ("async", "async_block"):
        # two different collective programs dispatched back to back, as the timed loop does
        # (step executable, then diagnostics); async_block waits for each before the next
        f2 = mk(2)
        f2.lower(x).compile()
        y = x
        t0 = time.perf_counter()
        for k in range(a.iters):
            y = f1(y)
            if a.mode == "async_block":
                y.block_until_ready()
            z = f2(y)
            if a.mode == "async_block":
                z.block_until_ready()
            if k % max(1, a.iters // 5) == 0:
                print(f"[p{me}] iter {k} dispatched ({time.perf_counter() - t0:.1f} s)", flush=True)
        jax.block_until_ready((y, z))
        print(f"[p{me}] {a.iters} async iterations done in {time.perf_counter() - t0:.1f} s", flush=True)
    print(f"[p{me}] OK, fds {nfd()}", flush=True)
    _drv.mpi_exit_ok()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--spawn", type=int, default=0, help="launch this many local processes (no srun)")
    p.add_argument("--devices", type=int, default=16, help="host devices per process")
    p.add_argument("--mode", choices=("basic", "skew", "barrier", "async", "async_block"), default="basic")
    p.add_argument("--skew", type=float, default=60.0, help="seconds the last process arrives late")
    p.add_argument("--collectives", choices=("gloo", "mpi"), default="gloo",
                   help="mpi: MPItrampoline (MPITRAMPOLINE_LIB = libmpiwrapper.so built against the system MPI)")
    p.add_argument("--iters", type=int, default=200, help="async modes: loop iterations")
    p.add_argument("--coordinator", default="")
    p.add_argument("--nproc", type=int, default=1)
    p.add_argument("--pid", type=int, default=0)
    a = p.parse_args()
    if a.spawn:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        env = dict(os.environ, XLA_FLAGS=f"--xla_force_host_platform_device_count={a.devices}", JAX_PLATFORMS="cpu")
        for k in [k for k in env if k.startswith("SLURM_")]:
            env.pop(k)
        procs = [subprocess.Popen([sys.executable, __file__, "--devices", str(a.devices), "--mode", a.mode,
                                   "--skew", str(a.skew), "--iters", str(a.iters), "--coordinator", f"127.0.0.1:{port}",
                                   "--nproc", str(a.spawn), "--pid", str(i)], env=env) for i in range(a.spawn)]
        t0 = time.time()
        rc = [q.wait() for q in procs]
        print(f"exit codes {rc} after {time.time() - t0:.0f} s -> {'OK' if not any(rc) else 'FAILED'}")
        sys.exit(1 if any(rc) else 0)
    os.environ.setdefault("XLA_FLAGS", f"--xla_force_host_platform_device_count={a.devices}")
    if not a.coordinator and "OMPI_COMM_WORLD_SIZE" not in os.environ:
        a.nproc = int(os.environ.get("SLURM_NTASKS", "1"))
    child(a)


if __name__ == "__main__":
    main()
