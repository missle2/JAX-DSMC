<!-- GitHub issue for https://github.com/sparta/sparta/issues/new
     Title: SPARTA Kokkos/HIP on AMD MI100: `in.sphere` aborts with "Surf_collide tsurf <= 0.0", and the move kernel runs ~10x slower than on NVIDIA GPUs
     Body: everything below this comment; attach mi100_logs.zip -->

**Summary.**
- **Failure:** `bench/in.sphere`, built with the `kokkos_hip` CMake preset for MI100 (gfx908), aborts on its first surface collisions with the device-side assertion `Surf_collide tsurf <= 0.0`.
- **Same source, other GPUs:** the source revision, deck and command line run correctly with `kokkos_cuda` on A100, H200, RTX PRO 6000 and L40.
- **Why we think it's SPARTA and not our build:** the deck uses a constant wall temperature (`surf_collide 1 diffuse 300.0 1.0`), so the device can only take this branch if its copy of the surface-collision object differs from the host's. We think the `SurfCollideDiffuseKokkos` object embedded in the `UpdateKokkos` move functor reaches the device with wrong contents under HIP.
- **Performance:** the decks that do run (free, collide) spend 10x longer in `Move` on the MI100 than on an A100, which also points at the move functor.

We reproduced the abort with every build variant we could produce. They are listed below.

## Environment

| | |
|---|---|
| Machine | CU Boulder Alpine, AMD Instinct MI100 (gfx908), 1 GPU per run |
| ROCm / HIP | ROCm 6.4.4 (user install), HIP 6.4.43484-123eb5128, `hipcc` as `CMAKE_CXX_COMPILER` |
| Host toolchain | `--gcc-toolchain` GCC 14.2.0 |
| SPARTA | git `af66be394ef31c63a76781ae6c5dd7854a3b5d1d` (`SPARTA_VERSION "24 Sep 2025"`) |
| Kokkos | bundled `lib/kokkos` 5.0.2 |
| Configure | `cmake -C cmake/presets/kokkos_hip.cmake -D Kokkos_ARCH_AMD_GFX908=ON -D CMAKE_CXX_COMPILER=hipcc -D FFT_KOKKOS=KISS -D CMAKE_CXX_FLAGS="-O3 --gcc-toolchain=…"` (full lines in `mi100_logs/build_*.txt`) |

## Reproducer

```
srun -N 1 -n 1 --gpus-per-task=1 --gpu-bind=closest \
  spa -in bench/in.sphere -v x 16 -v y 20 -v z 20 -k on g 1 -sf kk
```
This is the stock `bench/in.sphere` at 64K particles. Our runs used a copy whose only differences are index variables with the stock values as defaults: `seed`, the length of the final `run`, the `stats` period, and `global particle/reorder` (default 0). The logged runs set a final run of 200 steps.

64K particles is enough: every test run below used 64K, and the abort first appeared in a single-GPU size sweep (job 36514785).

Output (`mi100_logs/sphere_abort_job36562588.txt`):
```
:0: : Device-side assertion `Surf_collide tsurf <= 0.0' failed.
...  (repeated by many device threads)
:0:rocdevice.cpp :2994: ... HSA_STATUS_ERROR_EXCEPTION: An HSAIL operation resulted in a hardware exception. code: 0x1016
Signal: Aborted (6)
```
In the same job, with the same binary, `in.collide` at 4.1M particles completes (192 Mpsps).

## Why the abort should be impossible for this deck

1. The deck sets a numeric wall temperature, `surf_collide 1 diffuse 300.0 1.0`. `SurfCollide` therefore uses `tmode = NUMERIC`, and `persurf_temperature = 0` (`src/surf_collide.cpp:189-190`: it is 1 only for `VARSURF`/`CUSTOM`).
2. On the device, the only path to the abort is (`src/KOKKOS/surf_collide_diffuse_kokkos.h:158-161`):
   ```cpp
   double tsurf_local = tsurf;
   if (persurf_temperature) {
     tsurf_local = d_t_persurf[isurf];
     if (tsurf_local <= 0.0) Kokkos::abort("Surf_collide tsurf <= 0.0");
   }
   ```
   It fires only if the device sees `persurf_temperature != 0`. In that case it also reads `d_t_persurf`, which is never allocated for a numeric temperature.
3. The object the device executes is a copy. `UpdateKokkos` holds `KKCopy<SurfCollideDiffuseKokkos> sc_kk_diffuse_copy[KOKKOS_MAX_SURF_COLL_PER_TYPE]` (`update_kokkos.h:166`). At setup these are filled by a raw `memcpy` of the host object (`kokkos_copy.h`, `KKCopy::copy`; `update_kokkos.cpp:679`). The whole `UpdateKokkos` functor, with these embedded copies, is then passed to the move kernel.

So the device's view of the embedded `SurfCollideDiffuseKokkos` differs from the host object it was copied from. Either `persurf_temperature` itself, or the memory the device reads at its offset, is wrong.

## What we tried (all on the same node type, same source)

| Build | Change from default | Builds? | `in.sphere` | `in.collide` 4.1M |
|---|---|---|---|---|
| default | (as above) | yes | **abort** | 172–192 Mpsps |
| tgt | explicit `-D GPU_TARGETS=gfx908 -D AMDGPU_TARGETS=gfx908` (the compile node has no GPU to detect) | yes | **abort** | 185 Mpsps |
| o1 | `-O1` instead of `-O3` | yes | **abort** | 192 Mpsps |
| mk | `-D Kokkos_ENABLE_HIP_MULTIPLE_KERNEL_INSTANTIATIONS=ON` | yes | **abort** | 193 Mpsps |
| res | `-O3 -Rpass-analysis=kernel-resource-usage` (resource remarks) | yes | **abort** | 194 Mpsps |
| dbg | `-O2 -g`, `-D Kokkos_ENABLE_DEBUG=ON -D Kokkos_ENABLE_DEBUG_BOUNDS_CHECK=ON` | **no**: "stack frame size (173928) exceeds limit (131056)" in `hip_parallel_launch_global_memory<…>` (`mi100_logs/dbg_build_errors.txt`) | – | – |
| k47 | external Kokkos 4.7.1 instead of the bundled 5.0.2 | **no**: this SPARTA revision needs the Kokkos 5 API (`grid_id_kokkos.cpp:26`: "no type named 'host_mirror_type' in 'Kokkos::UnorderedMap<unsigned int, int>'"), so an older Kokkos cannot be tried | – | – |

Notes:
- **Optimisation level:** `-O1` and `-O3` behave the same, which makes an optimiser bug unlikely.
- **Kernel launch path:** the debug-build error shows the move functor goes through Kokkos' `hip_parallel_launch_global_memory` path. The functor is large enough that Kokkos copies it into device global memory before launch, rather than passing it as kernel arguments.
- **Stack overflow ruled out:** the resource-usage remarks for the `-O3` build (`mi100_logs/resusage_summary.txt`, 1374 kernels) show the largest private ("scratch") segment is `UpdateKokkos` / `TagUpdateMove` at 1.76 KB per lane. They also show 6 spilled VGPRs and no dynamic stack. So a stack overflow at `-O3` does not explain the abort. The 174 KB frame is a property of the debug build only.

## Related: the move kernel is ~10x slower than on NVIDIA

These are SPARTA's timer sections for the timed run, in ms per step, at 16.4M particles on one GPU. The runs use stats every 100 steps and `global particle/reorder 10`, as in SPARTA's `*.gpu.steps` decks.

| GPU | deck | Move | Coll | Sort | total |
|---|---|---|---|---|---|
| MI100 | free | **67.6** | 0 | 1.5 | 69.9 |
| A100 40GB | free | 6.7 | 0 | 0.8 | 9.0 |
| L40 | free | 4.8 | 0 | 1.7 | 8.0 |
| MI100 | collide | **67.9** | 7.1 | 3.4 | 79.2 |
| A100 40GB | collide | 6.6 | 2.1 | 1.8 | 12.0 |

Peak throughput on the MI100 is 241 Mpsps (free) and 210 Mpsps (collide), against 1,800–3,600 and 1,300–2,400 on the four NVIDIA GPUs.

`Coll` and `Sort` are 2–4x slower than on the A100, roughly what the hardware difference would suggest. `Move` is 10x slower.

These decks have no surfaces (free, collide), so the surface-collision path never executes. The cost therefore comes from the move kernel itself, the same `UpdateKokkos` functor. Possible reasons:
- its size (global-memory launch);
- its 1.7 KB of private memory per lane, which on gfx908 is scratch backed by global memory.

## Suggested next steps

1. On HIP, compare host and device layouts of `SurfCollideDiffuseKokkos` and `UpdateKokkos`:
   - `sizeof(SurfCollideDiffuseKokkos)` and `offsetof(..., persurf_temperature)`, printed from the host;
   - the same values from a one-thread kernel (`printf`), together with the value of `persurf_temperature` as the move kernel sees it.

   A mismatch would mean a member that exists in only one compilation pass, which `KKCopy`'s `memcpy` would turn into a shifted read.
2. Check whether the functor contents survive the global-memory launch path for a functor of this size. For example, launch a trivial `parallel_for` with an `UpdateKokkos`-sized functor that carries a known bit pattern, and compare.
3. Shrink the move functor so it falls back to argument-based launches:
   - fewer embedded `KKCopy` objects;
   - pass the surface-collision parameters as small POD structs instead of copies of whole classes.

   This may fix both the abort and the `Move` slowdown.

We are happy to run test builds or instrumented binaries on the MI100 nodes.

## Files

Attached `mi100_logs.zip`:
- `build_{default,tgt,o1,mk,res}.txt`: build records (configure line, compiler, commit);
- `sphere_abort_job36562588.txt`: the abort, with the `in.collide` run of the same job;
- `dbg_build_errors.txt`: the debug-build stack-frame errors;
- `resusage_summary.txt`: per-kernel resources, largest scratch first.
