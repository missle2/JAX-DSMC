# Reproducing the 2026 SPARTA benchmark results (perlmutter, alpine)

These are the SPARTA/Kokkos results added to the SPARTA benchmark page (`bench.html`, sparta.github.io) for:
- NERSC Perlmutter CPU nodes (2x AMD EPYC 7763) and GPU nodes (4x NVIDIA A100 40 GB);
- single H200, RTX PRO 6000 Blackwell and L40 GPUs on CU Boulder Alpine.

## Contents

| file | what |
|---|---|
| `build_sparta.sh` | the build of each machine: modules, CMake preset, Kokkos architecture, flags (on the site as `bench/build_sparta.2026.sh`) |
| `runs/run_<column>.sh` | every run behind a column of the tables: the `srun` line, the value and the log file it produced |
| `build_site.py` | the script that added the results to the site's pages and plots |

The input scripts are on the site: `bench/in.free.2026`, `bench/in.collide.2026`, `bench/in.sphere.2026`. Every table entry on the site lists its run command and links its log file (`log.sparta.date=24Sep25.model=…`).

The rest of this repository is unrelated to the SPARTA results; only this directory is needed.

## Input scripts

`in.*.2026` are `bench/in.free`, `in.collide` and `in.sphere` of the SPARTA repository at
af66be39, with four index variables added. Their defaults are the original values:
- `-v seed`
- `-v steps`: the length of the timed (last) run
- `-v statsevery`: the stats period
- `-v reorder`: `global particle/reorder`, default 0

The grid size is set with `-v x/y/z`, as in the original scripts.

**GPU runs** follow SPARTA's `in.*.gpu.steps` practice:
- `-v statsevery 100` (Kokkos copies all particles to the host for each stats output);
- `-v reorder 10`;
- `-v steps 1000` for Free and Collide (Sphere's timed run is already 1000 steps).

**CPU runs** follow the site's `in.free` / `in.collide` / `in.sphere`:
- `-v statsevery 100`;
- the scripts' 100 (Free, Collide) or 1000 (Sphere) timed steps.

## How a value is computed

Mpsps = particles × timed steps / the timed run's "Loop time" / 10^6, divided by the node count for the scaling tables.

Each table value is the median over 2–5 repetitions, with seeds 12345, 12346, … The configuration is the one tuned per machine and benchmark, given next to each value:
- MPI ranks × OpenMP threads;
- MPI-only vs Kokkos/OpenMP vs Kokkos/serial builds;
- the `particle/reorder` period on GPUs.

## Notes

- **Sizes:**
  - "8M" / "64M" strong scaling means 8.0M / 64.0M particles (80×100×100 and 160×200×200 grids);
  - weak scaling is 1.0M / 16.0M particles per node;
  - node sweeps double from 32,000 particles (one GPU) or 1,000,000 (a CPU node or a 4-GPU node).

  The 2017 results used 8.192M (128×80×80) etc.
- **Perlmutter GPU runs:** one MPI rank per GPU. `--gpu-bind=none` on full nodes; `--gpu-bind=closest` and `--gpus-per-task=1` on single GPUs.
- **Perlmutter CPU runs:** `--cpu-bind=cores`, with `OMP_PROC_BIND=spread OMP_PLACES=threads`.
- **Pure MPI on Perlmutter CPU nodes:** at 256 ranks per node (SMT) it segfaulted in random ranks in about 1 of 4 multi-node Collide runs. These runs are not in the tables: Collide uses Kokkos/OpenMP, 32 ranks × 4 threads per node, which was 0.8 % slower on one node and never failed.
- **AMD MI100 (Alpine):** not included. The Sphere benchmark aborts on the device with the HIP build, and Free/Collide run about 10× slower in `Move` than on the NVIDIA GPUs. This is reported separately as a SPARTA issue.
