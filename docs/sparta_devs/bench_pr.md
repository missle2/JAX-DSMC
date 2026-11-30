<!-- Pull request for https://github.com/sparta/sparta.github.io (base: master), from branch
     bench-2026-perlmutter-alpine of a fork.  Title: -->
# Benchmarks: add 2026 results for NERSC Perlmutter (EPYC 7763, A100) and single H200 / RTX PRO 6000 / L40 GPUs

This PR adds new SPARTA/Kokkos results to `bench.html`, using the site's existing layout:
- Perlmutter at NERSC: CPU nodes (2x AMD EPYC 7763) and GPU nodes (4x NVIDIA A100 40 GB);
- single GPUs on CU Boulder's Alpine: H200, RTX PRO 6000 Blackwell and L40.

The existing results are unchanged.

**What changes**
- **The "best" tables** (`src/bench/plot_*_best.rst`): new columns. The core and node tables get `EPYC 7763`. The node tables also get `A100-4`, `A100-1`, `H200-1`, `RTX PRO 6000-1` and `L40-1`. The strong 8M/64M and weak 1M/16M tables get `EPYC 7763` and `A100-4`. Each table also gets "Run commands and logfile links" sections for the new columns, as for the existing ones.
- **The best plots** (`bench/plot_*_best*.jpg`): regenerated from the tables. The existing series keep their colours and circles; the additions are drawn as squares.
- **Per-machine pages:** the new machines get plot and table pages (`src/bench/plot_<bench>_{perlmutter,alpine-*}_*`), listed in each "performance details" table.
- **Log files:** one log per value, under the site's naming scheme (`bench/log.sparta.date=24Sep25.model=…`). Cluster paths are stripped from them.
- **`bench.rst`:**
  - new entries in "Machines and node hardware";
  - rows in the accelerator-package table;
  - the build environment of each new machine in "How to build SPARTA and run the benchmarks", in the site's format (compilers, modules, and the build script `bench/build_sparta.2026.sh` in place of a Makefile).
- **Input scripts:** `bench/in.{free,collide,sphere}.2026`, the scripts the run commands use.

**Reproducibility material** (not part of this PR): [missle2/JAX-DSMC/tree/sparta-match/bench/sparta_site](https://github.com/missle2/JAX-DSMC/tree/sparta-match/bench/sparta_site).
- `build_sparta.sh`: the builds (modules, CMake presets, Kokkos architectures);
- `runs/run_<column>.sh`: every run command, with its value and log file;
- `README_repro.md`: the run protocol and how the values were computed;
- `build_site.py`: the script that generated these pages and plots.

The rest of that repository is unrelated to these results.

**How the numbers were produced**
- **Code:** SPARTA af66be39 (24 Sep 2025), built with the bundled Kokkos 5.0.2 and the `kokkos_cuda`, `kokkos_omp` and `mpi` CMake presets, at `-O3`.
- **GPU runs:** follow the `*.gpu.steps` practice: stats every 100 steps and `global particle/reorder 10`. We also used reorder 10 for Free, where it helped by 27 % on the A100. Free and Collide time 1000 steps instead of `-v t 100`; the per-step rate after equilibration does not depend on the run length.
- **CPU runs:** follow the site's `in.free` / `in.collide` / `in.sphere`: stats every 100 steps, 100 (Free, Collide) or 1000 (Sphere) timed steps.
- **Values:** each is the median over 2–5 repetitions of the configuration tuned for that machine and benchmark (ranks × threads, build). The configuration is shown next to each value, in the site's notation.
- **Sizes:** "8M" is 8.0M particles (80×100×100) rather than the 2017 runs' 8.192M; similarly for the other sizes.

**Not included: AMD MI100.**
- With the HIP build, Sphere aborts on the device ("Surf_collide tsurf <= 0.0").
- Free and Collide run, but spend about 10× longer in `Move` than on the NVIDIA GPUs.
- We don't think those numbers represent SPARTA on that GPU, so we reported them separately as an issue: sparta/sparta#<issue>.

**Checks**
- **Published values unchanged:** all 786 published table values are identical before and after. The new columns are appended, and the existing run-command sections are kept verbatim.
- **Published values reproduce from the logs:** three of them were recomputed from their own log files (free strong 8M, collide node, sphere weak 16M). Free and Collide match exactly; Sphere is within 1 %, because its particle count changes during the run.
- **Site build:** `make html` builds with no errors, and no warnings beyond the duplicate-target warnings the unmodified site already gives.
- **Links:** `utils/link-check.py` finds 0 dead internal links or anchors.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
