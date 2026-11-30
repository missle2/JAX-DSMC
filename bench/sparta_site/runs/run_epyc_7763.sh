#!/bin/bash
# Every run behind the column 'EPYC 7763' (one rep each; we ran 2-5 with -v seed 12345, 12346, ...).
# spa = the build of ../build_sparta.sh for this machine; in.*.2026 from the site's bench/.

# free core x=32000: 53.22 (CPU,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=cpu.kind=core.size=32K.node=1.mpi=1
OMP_NUM_THREADS=1 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 1 --ntasks-per-node=1 -c 2 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 10 -v y 16 -v z 20 -v statsevery 100 -v seed 12346 -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=cpu.kind=core.size=32K.node=1.mpi=1

# free core x=64000: 48.38 (CPU,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=cpu.kind=core.size=64K.node=1.mpi=1
OMP_NUM_THREADS=1 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 1 --ntasks-per-node=1 -c 2 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 16 -v y 20 -v z 20 -v statsevery 100 -v seed 12345 -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=cpu.kind=core.size=64K.node=1.mpi=1

# free core x=128000: 46.53 (CPU,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=cpu.kind=core.size=128K.node=1.mpi=1
OMP_NUM_THREADS=1 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 1 --ntasks-per-node=1 -c 2 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 20 -v y 20 -v z 32 -v statsevery 100 -v seed 12345 -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=cpu.kind=core.size=128K.node=1.mpi=1

# free core x=256000: 44.88 (CPU,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=cpu.kind=core.size=256K.node=1.mpi=1
OMP_NUM_THREADS=1 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 1 --ntasks-per-node=1 -c 2 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 25 -v y 32 -v z 32 -v statsevery 100 -v seed 12345 -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=cpu.kind=core.size=256K.node=1.mpi=1

# free core x=512000: 43.08 (CPU,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=cpu.kind=core.size=512K.node=1.mpi=1
OMP_NUM_THREADS=1 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 1 --ntasks-per-node=1 -c 2 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 32 -v y 40 -v z 40 -v statsevery 100 -v seed 12345 -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=cpu.kind=core.size=512K.node=1.mpi=1

# free core x=1024000: 39.43 (CPU,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=cpu.kind=core.size=1024K.node=1.mpi=1
OMP_NUM_THREADS=1 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 1 --ntasks-per-node=1 -c 2 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 40 -v y 40 -v z 64 -v statsevery 100 -v seed 12346 -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=cpu.kind=core.size=1024K.node=1.mpi=1

# free core x=2048000: 29.74 (CPU,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=cpu.kind=core.size=2048K.node=1.mpi=1
OMP_NUM_THREADS=1 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 1 --ntasks-per-node=1 -c 2 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 50 -v y 64 -v z 64 -v statsevery 100 -v seed 12346 -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=cpu.kind=core.size=2048K.node=1.mpi=1

# free core x=4096000: 16.42 (CPU,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=cpu.kind=core.size=4096K.node=1.mpi=1
OMP_NUM_THREADS=1 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 1 --ntasks-per-node=1 -c 2 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 64 -v y 80 -v z 80 -v statsevery 100 -v seed 12346 -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=cpu.kind=core.size=4096K.node=1.mpi=1

# free core x=8192000: 13.86 (CPU,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=cpu.kind=core.size=8192K.node=1.mpi=1
OMP_NUM_THREADS=1 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 1 --ntasks-per-node=1 -c 2 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 80 -v y 80 -v z 128 -v statsevery 100 -v seed 12346 -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=cpu.kind=core.size=8192K.node=1.mpi=1

# free core x=16384000: 12.9 (CPU,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=cpu.kind=core.size=16384K.node=1.mpi=1
OMP_NUM_THREADS=1 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 1 --ntasks-per-node=1 -c 2 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 100 -v y 128 -v z 128 -v statsevery 100 -v seed 12345 -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=cpu.kind=core.size=16384K.node=1.mpi=1

# free node x=1000000: 1762 (Kokkos/OMP,mpi=16,thread=8) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=node.size=1M.node=1.mpi=16.thread=8
OMP_NUM_THREADS=8 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 16 --ntasks-per-node=16 -c 16 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 40 -v y 50 -v z 50 -v statsevery 100 -v seed 12347 -k on t 8 -sf kk -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=node.size=1M.node=1.mpi=16.thread=8

# free node x=2000000: 2235 (Kokkos/OMP,mpi=16,thread=8) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=node.size=2M.node=1.mpi=16.thread=8
OMP_NUM_THREADS=8 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 16 --ntasks-per-node=16 -c 16 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 50 -v y 50 -v z 80 -v statsevery 100 -v seed 12345 -k on t 8 -sf kk -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=node.size=2M.node=1.mpi=16.thread=8

# free node x=4000000: 2551 (Kokkos/OMP,mpi=16,thread=8) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=node.size=4M.node=1.mpi=16.thread=8
OMP_NUM_THREADS=8 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 16 --ntasks-per-node=16 -c 16 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 50 -v y 80 -v z 100 -v statsevery 100 -v seed 12346 -k on t 8 -sf kk -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=node.size=4M.node=1.mpi=16.thread=8

# free node x=8000000: 2305 (Kokkos/OMP,mpi=16,thread=8) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=node.size=8M.node=1.mpi=16.thread=8
OMP_NUM_THREADS=8 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 16 --ntasks-per-node=16 -c 16 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 80 -v y 100 -v z 100 -v statsevery 100 -v seed 12346 -k on t 8 -sf kk -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=node.size=8M.node=1.mpi=16.thread=8

# free node x=16000000: 1643 (Kokkos/OMP,mpi=16,thread=8) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=node.size=16M.node=1.mpi=16.thread=8
OMP_NUM_THREADS=8 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 16 --ntasks-per-node=16 -c 16 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 100 -v y 125 -v z 128 -v statsevery 100 -v seed 12347 -k on t 8 -sf kk -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=node.size=16M.node=1.mpi=16.thread=8

# free node x=32000000: 1486 (Kokkos/OMP,mpi=16,thread=8) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=node.size=32M.node=1.mpi=16.thread=8
OMP_NUM_THREADS=8 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 16 --ntasks-per-node=16 -c 16 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 125 -v y 160 -v z 160 -v statsevery 100 -v seed 12346 -k on t 8 -sf kk -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=node.size=32M.node=1.mpi=16.thread=8

# free node x=64000000: 1036 (Kokkos/OMP,mpi=16,thread=8) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=node.size=64M.node=1.mpi=16.thread=8
OMP_NUM_THREADS=8 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 16 --ntasks-per-node=16 -c 16 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 160 -v y 200 -v z 200 -v statsevery 100 -v seed 12345 -k on t 8 -sf kk -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=node.size=64M.node=1.mpi=16.thread=8

# free node x=128000000: 861.3 (Kokkos/OMP,mpi=16,thread=8) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=node.size=128M.node=1.mpi=16.thread=8
OMP_NUM_THREADS=8 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 16 --ntasks-per-node=16 -c 16 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 200 -v y 250 -v z 256 -v statsevery 100 -v seed 12345 -k on t 8 -sf kk -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=node.size=128M.node=1.mpi=16.thread=8

# free node x=256000000: 783.5 (Kokkos/OMP,mpi=16,thread=8) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=node.size=256M.node=1.mpi=16.thread=8
OMP_NUM_THREADS=8 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 16 --ntasks-per-node=16 -c 16 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 250 -v y 320 -v z 320 -v statsevery 100 -v seed 12346 -k on t 8 -sf kk -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=node.size=256M.node=1.mpi=16.thread=8

# free node x=512000000: 744.6 (Kokkos/OMP,mpi=16,thread=8) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=node.size=512M.node=1.mpi=16.thread=8
OMP_NUM_THREADS=8 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 16 --ntasks-per-node=16 -c 16 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 320 -v y 400 -v z 400 -v statsevery 100 -v seed 12346 -k on t 8 -sf kk -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=node.size=512M.node=1.mpi=16.thread=8

# free node x=1024000000: 717.9 (Kokkos/OMP,mpi=16,thread=8) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=node.size=1024M.node=1.mpi=16.thread=8
OMP_NUM_THREADS=8 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 16 --ntasks-per-node=16 -c 16 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 400 -v y 500 -v z 512 -v statsevery 100 -v seed 12345 -k on t 8 -sf kk -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=node.size=1024M.node=1.mpi=16.thread=8

# free strong_8M x=1: 2305 (Kokkos/OMP,mpi=16,thread=8) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=8M.node=1.mpi=16.thread=8
OMP_NUM_THREADS=8 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 16 --ntasks-per-node=16 -c 16 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 80 -v y 100 -v z 100 -v statsevery 100 -v seed 12346 -k on t 8 -sf kk -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=8M.node=1.mpi=16.thread=8

# free strong_8M x=2: 2306 (Kokkos/OMP,mpi=16,thread=8) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=8M.node=2.mpi=16.thread=8
OMP_NUM_THREADS=8 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 2 -n 32 --ntasks-per-node=16 -c 16 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 80 -v y 100 -v z 100 -v statsevery 100 -v seed 12347 -k on t 8 -sf kk -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=8M.node=2.mpi=16.thread=8

# free strong_8M x=4: 1921 (Kokkos/OMP,mpi=16,thread=8) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=8M.node=4.mpi=16.thread=8
OMP_NUM_THREADS=8 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 4 -n 64 --ntasks-per-node=16 -c 16 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 80 -v y 100 -v z 100 -v statsevery 100 -v seed 12346 -k on t 8 -sf kk -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=8M.node=4.mpi=16.thread=8

# free strong_8M x=8: 1258 (Kokkos/OMP,mpi=16,thread=8) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=8M.node=8.mpi=16.thread=8
OMP_NUM_THREADS=8 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 8 -n 128 --ntasks-per-node=16 -c 16 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 80 -v y 100 -v z 100 -v statsevery 100 -v seed 12345 -k on t 8 -sf kk -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=8M.node=8.mpi=16.thread=8

# free strong_8M x=16: 739.1 (Kokkos/OMP,mpi=16,thread=8) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=8M.node=16.mpi=16.thread=8
OMP_NUM_THREADS=8 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 16 -n 256 --ntasks-per-node=16 -c 16 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 80 -v y 100 -v z 100 -v statsevery 100 -v seed 12345 -k on t 8 -sf kk -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=8M.node=16.mpi=16.thread=8

# free strong_8M x=32: 300.1 (Kokkos/OMP,mpi=16,thread=8) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=8M.node=32.mpi=16.thread=8
OMP_NUM_THREADS=8 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 32 -n 512 --ntasks-per-node=16 -c 16 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 80 -v y 100 -v z 100 -v statsevery 100 -v seed 12345 -k on t 8 -sf kk -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=8M.node=32.mpi=16.thread=8

# free strong_64M x=1: 1036 (Kokkos/OMP,mpi=16,thread=8) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=64M.node=1.mpi=16.thread=8
OMP_NUM_THREADS=8 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 16 --ntasks-per-node=16 -c 16 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 160 -v y 200 -v z 200 -v statsevery 100 -v seed 12345 -k on t 8 -sf kk -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=64M.node=1.mpi=16.thread=8

# free strong_64M x=2: 1469 (Kokkos/OMP,mpi=16,thread=8) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=64M.node=2.mpi=16.thread=8
OMP_NUM_THREADS=8 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 2 -n 32 --ntasks-per-node=16 -c 16 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 160 -v y 200 -v z 200 -v statsevery 100 -v seed 12346 -k on t 8 -sf kk -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=64M.node=2.mpi=16.thread=8

# free strong_64M x=4: 1505 (Kokkos/OMP,mpi=16,thread=8) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=64M.node=4.mpi=16.thread=8
OMP_NUM_THREADS=8 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 4 -n 64 --ntasks-per-node=16 -c 16 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 160 -v y 200 -v z 200 -v statsevery 100 -v seed 12347 -k on t 8 -sf kk -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=64M.node=4.mpi=16.thread=8

# free strong_64M x=8: 1881 (Kokkos/OMP,mpi=16,thread=8) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=64M.node=8.mpi=16.thread=8
OMP_NUM_THREADS=8 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 8 -n 128 --ntasks-per-node=16 -c 16 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 160 -v y 200 -v z 200 -v statsevery 100 -v seed 12345 -k on t 8 -sf kk -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=64M.node=8.mpi=16.thread=8

# free strong_64M x=16: 1895 (Kokkos/OMP,mpi=16,thread=8) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=64M.node=16.mpi=16.thread=8
OMP_NUM_THREADS=8 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 16 -n 256 --ntasks-per-node=16 -c 16 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 160 -v y 200 -v z 200 -v statsevery 100 -v seed 12345 -k on t 8 -sf kk -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=64M.node=16.mpi=16.thread=8

# free strong_64M x=32: 1693 (Kokkos/OMP,mpi=16,thread=8) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=64M.node=32.mpi=16.thread=8
OMP_NUM_THREADS=8 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 32 -n 512 --ntasks-per-node=16 -c 16 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 160 -v y 200 -v z 200 -v statsevery 100 -v seed 12345 -k on t 8 -sf kk -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=64M.node=32.mpi=16.thread=8

# free weak_1M x=1: 1762 (Kokkos/OMP,mpi=16,thread=8) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=1M.node=1.mpi=16.thread=8
OMP_NUM_THREADS=8 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 16 --ntasks-per-node=16 -c 16 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 40 -v y 50 -v z 50 -v statsevery 100 -v seed 12347 -k on t 8 -sf kk -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=1M.node=1.mpi=16.thread=8

# free weak_1M x=2: 1577 (Kokkos/OMP,mpi=16,thread=8) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=1M.node=2.mpi=16.thread=8
OMP_NUM_THREADS=8 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 2 -n 32 --ntasks-per-node=16 -c 16 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 50 -v y 50 -v z 80 -v statsevery 100 -v seed 12346 -k on t 8 -sf kk -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=1M.node=2.mpi=16.thread=8

# free weak_1M x=4: 1477 (Kokkos/OMP,mpi=16,thread=8) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=1M.node=4.mpi=16.thread=8
OMP_NUM_THREADS=8 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 4 -n 64 --ntasks-per-node=16 -c 16 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 50 -v y 80 -v z 100 -v statsevery 100 -v seed 12346 -k on t 8 -sf kk -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=1M.node=4.mpi=16.thread=8

# free weak_1M x=8: 1258 (Kokkos/OMP,mpi=16,thread=8) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=1M.node=8.mpi=16.thread=8
OMP_NUM_THREADS=8 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 8 -n 128 --ntasks-per-node=16 -c 16 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 80 -v y 100 -v z 100 -v statsevery 100 -v seed 12345 -k on t 8 -sf kk -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=1M.node=8.mpi=16.thread=8

# free weak_1M x=16: 976.4 (Kokkos/OMP,mpi=16,thread=8) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=1M.node=16.mpi=16.thread=8
OMP_NUM_THREADS=8 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 16 -n 256 --ntasks-per-node=16 -c 16 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 100 -v y 125 -v z 128 -v statsevery 100 -v seed 12345 -k on t 8 -sf kk -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=1M.node=16.mpi=16.thread=8

# free weak_1M x=32: 751.3 (Kokkos/OMP,mpi=16,thread=8) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=1M.node=32.mpi=16.thread=8
OMP_NUM_THREADS=8 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 32 -n 512 --ntasks-per-node=16 -c 16 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 125 -v y 160 -v z 160 -v statsevery 100 -v seed 12345 -k on t 8 -sf kk -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=1M.node=32.mpi=16.thread=8

# free weak_16M x=1: 1643 (Kokkos/OMP,mpi=16,thread=8) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=16M.node=1.mpi=16.thread=8
OMP_NUM_THREADS=8 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 16 --ntasks-per-node=16 -c 16 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 100 -v y 125 -v z 128 -v statsevery 100 -v seed 12347 -k on t 8 -sf kk -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=16M.node=1.mpi=16.thread=8

# free weak_16M x=2: 1632 (Kokkos/OMP,mpi=16,thread=8) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=16M.node=2.mpi=16.thread=8
OMP_NUM_THREADS=8 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 2 -n 32 --ntasks-per-node=16 -c 16 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 125 -v y 160 -v z 160 -v statsevery 100 -v seed 12345 -k on t 8 -sf kk -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=16M.node=2.mpi=16.thread=8

# free weak_16M x=4: 1505 (Kokkos/OMP,mpi=16,thread=8) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=16M.node=4.mpi=16.thread=8
OMP_NUM_THREADS=8 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 4 -n 64 --ntasks-per-node=16 -c 16 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 160 -v y 200 -v z 200 -v statsevery 100 -v seed 12347 -k on t 8 -sf kk -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=16M.node=4.mpi=16.thread=8

# free weak_16M x=8: 1381 (Kokkos/OMP,mpi=16,thread=8) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=16M.node=8.mpi=16.thread=8
OMP_NUM_THREADS=8 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 8 -n 128 --ntasks-per-node=16 -c 16 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 200 -v y 250 -v z 256 -v statsevery 100 -v seed 12345 -k on t 8 -sf kk -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=16M.node=8.mpi=16.thread=8

# free weak_16M x=16: 1198 (Kokkos/OMP,mpi=16,thread=8) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=16M.node=16.mpi=16.thread=8
OMP_NUM_THREADS=8 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 16 -n 256 --ntasks-per-node=16 -c 16 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 250 -v y 320 -v z 320 -v statsevery 100 -v seed 12345 -k on t 8 -sf kk -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=16M.node=16.mpi=16.thread=8

# free weak_16M x=32: 1075 (Kokkos/OMP,mpi=16,thread=8) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=16M.node=32.mpi=16.thread=8
OMP_NUM_THREADS=8 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 32 -n 512 --ntasks-per-node=16 -c 16 --cpu-bind=cores spa -in in.free.2026 -screen none -v x 320 -v y 400 -v z 400 -v statsevery 100 -v seed 12345 -k on t 8 -sf kk -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=16M.node=32.mpi=16.thread=8

# collide core x=32000: 25.77 (CPU,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=cpu.kind=core.size=32K.node=1.mpi=1
OMP_NUM_THREADS=1 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 1 --ntasks-per-node=1 -c 2 --cpu-bind=cores spa -in in.collide.2026 -screen none -v x 10 -v y 16 -v z 20 -v statsevery 100 -v seed 12345 -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=cpu.kind=core.size=32K.node=1.mpi=1

# collide core x=64000: 23.22 (CPU,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=cpu.kind=core.size=64K.node=1.mpi=1
OMP_NUM_THREADS=1 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 1 --ntasks-per-node=1 -c 2 --cpu-bind=cores spa -in in.collide.2026 -screen none -v x 16 -v y 20 -v z 20 -v statsevery 100 -v seed 12346 -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=cpu.kind=core.size=64K.node=1.mpi=1

# collide core x=128000: 21.35 (CPU,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=cpu.kind=core.size=128K.node=1.mpi=1
OMP_NUM_THREADS=1 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 1 --ntasks-per-node=1 -c 2 --cpu-bind=cores spa -in in.collide.2026 -screen none -v x 20 -v y 20 -v z 32 -v statsevery 100 -v seed 12346 -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=cpu.kind=core.size=128K.node=1.mpi=1

# collide core x=256000: 19.18 (CPU,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=cpu.kind=core.size=256K.node=1.mpi=1
OMP_NUM_THREADS=1 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 1 --ntasks-per-node=1 -c 2 --cpu-bind=cores spa -in in.collide.2026 -screen none -v x 25 -v y 32 -v z 32 -v statsevery 100 -v seed 12346 -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=cpu.kind=core.size=256K.node=1.mpi=1

# collide core x=512000: 15.76 (CPU,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=cpu.kind=core.size=512K.node=1.mpi=1
OMP_NUM_THREADS=1 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 1 --ntasks-per-node=1 -c 2 --cpu-bind=cores spa -in in.collide.2026 -screen none -v x 32 -v y 40 -v z 40 -v statsevery 100 -v seed 12346 -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=cpu.kind=core.size=512K.node=1.mpi=1

# collide core x=1024000: 14.6 (CPU,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=cpu.kind=core.size=1024K.node=1.mpi=1
OMP_NUM_THREADS=1 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 1 --ntasks-per-node=1 -c 2 --cpu-bind=cores spa -in in.collide.2026 -screen none -v x 40 -v y 40 -v z 64 -v statsevery 100 -v seed 12345 -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=cpu.kind=core.size=1024K.node=1.mpi=1

# collide core x=2048000: 13.08 (CPU,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=cpu.kind=core.size=2048K.node=1.mpi=1
OMP_NUM_THREADS=1 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 1 --ntasks-per-node=1 -c 2 --cpu-bind=cores spa -in in.collide.2026 -screen none -v x 50 -v y 64 -v z 64 -v statsevery 100 -v seed 12345 -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=cpu.kind=core.size=2048K.node=1.mpi=1

# collide core x=4096000: 11.3 (CPU,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=cpu.kind=core.size=4096K.node=1.mpi=1
OMP_NUM_THREADS=1 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 1 --ntasks-per-node=1 -c 2 --cpu-bind=cores spa -in in.collide.2026 -screen none -v x 64 -v y 80 -v z 80 -v statsevery 100 -v seed 12345 -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=cpu.kind=core.size=4096K.node=1.mpi=1

# collide core x=8192000: 10.01 (CPU,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=cpu.kind=core.size=8192K.node=1.mpi=1
OMP_NUM_THREADS=1 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 1 --ntasks-per-node=1 -c 2 --cpu-bind=cores spa -in in.collide.2026 -screen none -v x 80 -v y 80 -v z 128 -v statsevery 100 -v seed 12345 -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=cpu.kind=core.size=8192K.node=1.mpi=1

# collide core x=16384000: 8.45 (CPU,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=cpu.kind=core.size=16384K.node=1.mpi=1
OMP_NUM_THREADS=1 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 1 --ntasks-per-node=1 -c 2 --cpu-bind=cores spa -in in.collide.2026 -screen none -v x 100 -v y 128 -v z 128 -v statsevery 100 -v seed 12345 -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=cpu.kind=core.size=16384K.node=1.mpi=1

# collide node x=1000000: 1151 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=node.size=1M.node=1.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 32 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.collide.2026 -screen none -v x 40 -v y 50 -v z 50 -v statsevery 100 -v seed 12345 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=node.size=1M.node=1.mpi=32.thread=4

# collide node x=2000000: 1306 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=node.size=2M.node=1.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 32 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.collide.2026 -screen none -v x 50 -v y 50 -v z 80 -v statsevery 100 -v seed 12345 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=node.size=2M.node=1.mpi=32.thread=4

# collide node x=4000000: 1380 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=node.size=4M.node=1.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 32 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.collide.2026 -screen none -v x 50 -v y 80 -v z 100 -v statsevery 100 -v seed 12345 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=node.size=4M.node=1.mpi=32.thread=4

# collide node x=8000000: 1003 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=node.size=8M.node=1.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 32 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.collide.2026 -screen none -v x 80 -v y 100 -v z 100 -v statsevery 100 -v seed 12345 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=node.size=8M.node=1.mpi=32.thread=4

# collide node x=16000000: 742.6 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=node.size=16M.node=1.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 32 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.collide.2026 -screen none -v x 100 -v y 125 -v z 128 -v statsevery 100 -v seed 12346 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=node.size=16M.node=1.mpi=32.thread=4

# collide node x=32000000: 696.2 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=node.size=32M.node=1.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 32 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.collide.2026 -screen none -v x 125 -v y 160 -v z 160 -v statsevery 100 -v seed 12346 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=node.size=32M.node=1.mpi=32.thread=4

# collide node x=64000000: 597.6 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=node.size=64M.node=1.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 32 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.collide.2026 -screen none -v x 160 -v y 200 -v z 200 -v statsevery 100 -v seed 12345 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=node.size=64M.node=1.mpi=32.thread=4

# collide node x=128000000: 512.3 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=node.size=128M.node=1.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 32 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.collide.2026 -screen none -v x 200 -v y 250 -v z 256 -v statsevery 100 -v seed 12345 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=node.size=128M.node=1.mpi=32.thread=4

# collide node x=256000000: 467.4 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=node.size=256M.node=1.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 32 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.collide.2026 -screen none -v x 250 -v y 320 -v z 320 -v statsevery 100 -v seed 12346 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=node.size=256M.node=1.mpi=32.thread=4

# collide node x=512000000: 433.4 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=node.size=512M.node=1.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 32 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.collide.2026 -screen none -v x 320 -v y 400 -v z 400 -v statsevery 100 -v seed 12345 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=node.size=512M.node=1.mpi=32.thread=4

# collide strong_8M x=1: 1003 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=8M.node=1.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 32 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.collide.2026 -screen none -v x 80 -v y 100 -v z 100 -v statsevery 100 -v seed 12345 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=8M.node=1.mpi=32.thread=4

# collide strong_8M x=2: 1206 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=8M.node=2.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 2 -n 64 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.collide.2026 -screen none -v x 80 -v y 100 -v z 100 -v statsevery 100 -v seed 12346 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=8M.node=2.mpi=32.thread=4

# collide strong_8M x=4: 1174 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=8M.node=4.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 4 -n 128 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.collide.2026 -screen none -v x 80 -v y 100 -v z 100 -v statsevery 100 -v seed 12346 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=8M.node=4.mpi=32.thread=4

# collide strong_8M x=8: 911.7 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=8M.node=8.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 8 -n 256 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.collide.2026 -screen none -v x 80 -v y 100 -v z 100 -v statsevery 100 -v seed 12345 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=8M.node=8.mpi=32.thread=4

# collide strong_8M x=16: 694.7 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=8M.node=16.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 16 -n 512 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.collide.2026 -screen none -v x 80 -v y 100 -v z 100 -v statsevery 100 -v seed 12345 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=8M.node=16.mpi=32.thread=4

# collide strong_8M x=32: 448.1 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=8M.node=32.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 32 -n 1024 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.collide.2026 -screen none -v x 80 -v y 100 -v z 100 -v statsevery 100 -v seed 12345 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=8M.node=32.mpi=32.thread=4

# collide strong_64M x=1: 597.6 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=64M.node=1.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 32 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.collide.2026 -screen none -v x 160 -v y 200 -v z 200 -v statsevery 100 -v seed 12345 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=64M.node=1.mpi=32.thread=4

# collide strong_64M x=2: 690.7 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=64M.node=2.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 2 -n 64 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.collide.2026 -screen none -v x 160 -v y 200 -v z 200 -v statsevery 100 -v seed 12347 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=64M.node=2.mpi=32.thread=4

# collide strong_64M x=4: 715.2 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=64M.node=4.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 4 -n 128 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.collide.2026 -screen none -v x 160 -v y 200 -v z 200 -v statsevery 100 -v seed 12345 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=64M.node=4.mpi=32.thread=4

# collide strong_64M x=8: 863.5 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=64M.node=8.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 8 -n 256 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.collide.2026 -screen none -v x 160 -v y 200 -v z 200 -v statsevery 100 -v seed 12346 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=64M.node=8.mpi=32.thread=4

# collide strong_64M x=16: 884.7 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=64M.node=16.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 16 -n 512 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.collide.2026 -screen none -v x 160 -v y 200 -v z 200 -v statsevery 100 -v seed 12345 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=64M.node=16.mpi=32.thread=4

# collide strong_64M x=32: 985.5 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=64M.node=32.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 32 -n 1024 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.collide.2026 -screen none -v x 160 -v y 200 -v z 200 -v statsevery 100 -v seed 12345 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=64M.node=32.mpi=32.thread=4

# collide weak_1M x=1: 1151 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=1M.node=1.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 32 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.collide.2026 -screen none -v x 40 -v y 50 -v z 50 -v statsevery 100 -v seed 12345 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=1M.node=1.mpi=32.thread=4

# collide weak_1M x=2: 1048 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=1M.node=2.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 2 -n 64 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.collide.2026 -screen none -v x 50 -v y 50 -v z 80 -v statsevery 100 -v seed 12347 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=1M.node=2.mpi=32.thread=4

# collide weak_1M x=4: 958.3 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=1M.node=4.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 4 -n 128 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.collide.2026 -screen none -v x 50 -v y 80 -v z 100 -v statsevery 100 -v seed 12346 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=1M.node=4.mpi=32.thread=4

# collide weak_1M x=8: 911.7 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=1M.node=8.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 8 -n 256 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.collide.2026 -screen none -v x 80 -v y 100 -v z 100 -v statsevery 100 -v seed 12345 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=1M.node=8.mpi=32.thread=4

# collide weak_1M x=16: 853.2 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=1M.node=16.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 16 -n 512 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.collide.2026 -screen none -v x 100 -v y 125 -v z 128 -v statsevery 100 -v seed 12345 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=1M.node=16.mpi=32.thread=4

# collide weak_1M x=32: 780.3 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=1M.node=32.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 32 -n 1024 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.collide.2026 -screen none -v x 125 -v y 160 -v z 160 -v statsevery 100 -v seed 12345 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=1M.node=32.mpi=32.thread=4

# collide weak_16M x=1: 742.6 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=16M.node=1.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 32 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.collide.2026 -screen none -v x 100 -v y 125 -v z 128 -v statsevery 100 -v seed 12346 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=16M.node=1.mpi=32.thread=4

# collide weak_16M x=2: 722.8 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=16M.node=2.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 2 -n 64 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.collide.2026 -screen none -v x 125 -v y 160 -v z 160 -v statsevery 100 -v seed 12346 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=16M.node=2.mpi=32.thread=4

# collide weak_16M x=4: 715.2 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=16M.node=4.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 4 -n 128 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.collide.2026 -screen none -v x 160 -v y 200 -v z 200 -v statsevery 100 -v seed 12345 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=16M.node=4.mpi=32.thread=4

# collide weak_16M x=8: 690.3 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=16M.node=8.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 8 -n 256 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.collide.2026 -screen none -v x 200 -v y 250 -v z 256 -v statsevery 100 -v seed 12346 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=16M.node=8.mpi=32.thread=4

# collide weak_16M x=16: 675.3 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=16M.node=16.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 16 -n 512 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.collide.2026 -screen none -v x 250 -v y 320 -v z 320 -v statsevery 100 -v seed 12345 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=16M.node=16.mpi=32.thread=4

# collide weak_16M x=32: 655.6 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=16M.node=32.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 32 -n 1024 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.collide.2026 -screen none -v x 320 -v y 400 -v z 400 -v statsevery 100 -v seed 12345 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=16M.node=32.mpi=32.thread=4

# sphere core x=32000: 36.78 (CPU,mpi=1) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=cpu.kind=core.size=32K.node=1.mpi=1
OMP_NUM_THREADS=1 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 1 --ntasks-per-node=1 -c 2 --cpu-bind=cores spa -in in.sphere.2026 -screen none -v x 10 -v y 16 -v z 20 -v seed 12345 -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=cpu.kind=core.size=32K.node=1.mpi=1

# sphere core x=64000: 37.99 (CPU,mpi=1) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=cpu.kind=core.size=64K.node=1.mpi=1
OMP_NUM_THREADS=1 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 1 --ntasks-per-node=1 -c 2 --cpu-bind=cores spa -in in.sphere.2026 -screen none -v x 16 -v y 20 -v z 20 -v seed 12346 -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=cpu.kind=core.size=64K.node=1.mpi=1

# sphere core x=128000: 37.04 (CPU,mpi=1) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=cpu.kind=core.size=128K.node=1.mpi=1
OMP_NUM_THREADS=1 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 1 --ntasks-per-node=1 -c 2 --cpu-bind=cores spa -in in.sphere.2026 -screen none -v x 20 -v y 20 -v z 32 -v seed 12346 -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=cpu.kind=core.size=128K.node=1.mpi=1

# sphere core x=256000: 31.56 (CPU,mpi=1) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=cpu.kind=core.size=256K.node=1.mpi=1
OMP_NUM_THREADS=1 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 1 --ntasks-per-node=1 -c 2 --cpu-bind=cores spa -in in.sphere.2026 -screen none -v x 25 -v y 32 -v z 32 -v seed 12346 -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=cpu.kind=core.size=256K.node=1.mpi=1

# sphere core x=512000: 23.88 (CPU,mpi=1) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=cpu.kind=core.size=512K.node=1.mpi=1
OMP_NUM_THREADS=1 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 1 --ntasks-per-node=1 -c 2 --cpu-bind=cores spa -in in.sphere.2026 -screen none -v x 32 -v y 40 -v z 40 -v seed 12346 -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=cpu.kind=core.size=512K.node=1.mpi=1

# sphere core x=1024000: 21.4 (CPU,mpi=1) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=cpu.kind=core.size=1024K.node=1.mpi=1
OMP_NUM_THREADS=1 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 1 --ntasks-per-node=1 -c 2 --cpu-bind=cores spa -in in.sphere.2026 -screen none -v x 40 -v y 40 -v z 64 -v seed 12346 -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=cpu.kind=core.size=1024K.node=1.mpi=1

# sphere core x=2048000: 20.29 (CPU,mpi=1) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=cpu.kind=core.size=2048K.node=1.mpi=1
OMP_NUM_THREADS=1 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 1 --ntasks-per-node=1 -c 2 --cpu-bind=cores spa -in in.sphere.2026 -screen none -v x 50 -v y 64 -v z 64 -v seed 12345 -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=cpu.kind=core.size=2048K.node=1.mpi=1

# sphere node x=1000000: 1475 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=node.size=1M.node=1.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 32 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.sphere.2026 -screen none -v x 40 -v y 50 -v z 50 -v seed 12346 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=node.size=1M.node=1.mpi=32.thread=4

# sphere node x=2000000: 1697 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=node.size=2M.node=1.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 32 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.sphere.2026 -screen none -v x 50 -v y 50 -v z 80 -v seed 12346 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=node.size=2M.node=1.mpi=32.thread=4

# sphere node x=4000000: 1710 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=node.size=4M.node=1.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 32 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.sphere.2026 -screen none -v x 50 -v y 80 -v z 100 -v seed 12346 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=node.size=4M.node=1.mpi=32.thread=4

# sphere node x=8000000: 1182 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=node.size=8M.node=1.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 32 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.sphere.2026 -screen none -v x 80 -v y 100 -v z 100 -v seed 12346 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=node.size=8M.node=1.mpi=32.thread=4

# sphere node x=16000000: 887.3 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=node.size=16M.node=1.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 32 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.sphere.2026 -screen none -v x 100 -v y 125 -v z 128 -v seed 12347 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=node.size=16M.node=1.mpi=32.thread=4

# sphere node x=32000000: 815.2 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=node.size=32M.node=1.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 32 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.sphere.2026 -screen none -v x 125 -v y 160 -v z 160 -v seed 12345 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=node.size=32M.node=1.mpi=32.thread=4

# sphere node x=64000000: 700.4 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=node.size=64M.node=1.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 32 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.sphere.2026 -screen none -v x 160 -v y 200 -v z 200 -v seed 12347 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=node.size=64M.node=1.mpi=32.thread=4

# sphere strong_8M x=1: 1182 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=8M.node=1.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 32 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.sphere.2026 -screen none -v x 80 -v y 100 -v z 100 -v seed 12346 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=8M.node=1.mpi=32.thread=4

# sphere strong_8M x=2: 1549 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=8M.node=2.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 2 -n 64 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.sphere.2026 -screen none -v x 80 -v y 100 -v z 100 -v seed 12347 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=8M.node=2.mpi=32.thread=4

# sphere strong_8M x=4: 1232 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=8M.node=4.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 4 -n 128 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.sphere.2026 -screen none -v x 80 -v y 100 -v z 100 -v seed 12346 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=8M.node=4.mpi=32.thread=4

# sphere strong_8M x=8: 978.9 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=8M.node=8.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 8 -n 256 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.sphere.2026 -screen none -v x 80 -v y 100 -v z 100 -v seed 12345 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=8M.node=8.mpi=32.thread=4

# sphere strong_8M x=16: 688.1 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=8M.node=16.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 16 -n 512 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.sphere.2026 -screen none -v x 80 -v y 100 -v z 100 -v seed 12345 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=8M.node=16.mpi=32.thread=4

# sphere strong_8M x=32: 391.8 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=8M.node=32.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 32 -n 1024 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.sphere.2026 -screen none -v x 80 -v y 100 -v z 100 -v seed 12345 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=8M.node=32.mpi=32.thread=4

# sphere strong_64M x=1: 700.4 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=64M.node=1.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 32 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.sphere.2026 -screen none -v x 160 -v y 200 -v z 200 -v seed 12347 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=64M.node=1.mpi=32.thread=4

# sphere strong_64M x=2: 784.2 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=64M.node=2.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 2 -n 64 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.sphere.2026 -screen none -v x 160 -v y 200 -v z 200 -v seed 12345 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=64M.node=2.mpi=32.thread=4

# sphere strong_64M x=4: 789.2 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=64M.node=4.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 4 -n 128 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.sphere.2026 -screen none -v x 160 -v y 200 -v z 200 -v seed 12346 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=64M.node=4.mpi=32.thread=4

# sphere strong_64M x=8: 892 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=64M.node=8.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 8 -n 256 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.sphere.2026 -screen none -v x 160 -v y 200 -v z 200 -v seed 12345 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=64M.node=8.mpi=32.thread=4

# sphere strong_64M x=16: 1016 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=64M.node=16.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 16 -n 512 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.sphere.2026 -screen none -v x 160 -v y 200 -v z 200 -v seed 12345 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=64M.node=16.mpi=32.thread=4

# sphere strong_64M x=32: 709.5 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=64M.node=32.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 32 -n 1024 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.sphere.2026 -screen none -v x 160 -v y 200 -v z 200 -v seed 12345 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=strong.size=64M.node=32.mpi=32.thread=4

# sphere weak_1M x=1: 1475 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=1M.node=1.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 32 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.sphere.2026 -screen none -v x 40 -v y 50 -v z 50 -v seed 12346 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=1M.node=1.mpi=32.thread=4

# sphere weak_1M x=2: 1362 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=1M.node=2.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 2 -n 64 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.sphere.2026 -screen none -v x 50 -v y 50 -v z 80 -v seed 12347 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=1M.node=2.mpi=32.thread=4

# sphere weak_1M x=4: 1073 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=1M.node=4.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 4 -n 128 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.sphere.2026 -screen none -v x 50 -v y 80 -v z 100 -v seed 12347 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=1M.node=4.mpi=32.thread=4

# sphere weak_1M x=8: 978.9 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=1M.node=8.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 8 -n 256 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.sphere.2026 -screen none -v x 80 -v y 100 -v z 100 -v seed 12345 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=1M.node=8.mpi=32.thread=4

# sphere weak_1M x=16: 859.6 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=1M.node=16.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 16 -n 512 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.sphere.2026 -screen none -v x 100 -v y 125 -v z 128 -v seed 12345 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=1M.node=16.mpi=32.thread=4

# sphere weak_1M x=32: 631 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=1M.node=32.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 32 -n 1024 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.sphere.2026 -screen none -v x 125 -v y 160 -v z 160 -v seed 12345 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=1M.node=32.mpi=32.thread=4

# sphere weak_16M x=1: 887.3 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=16M.node=1.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 1 -n 32 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.sphere.2026 -screen none -v x 100 -v y 125 -v z 128 -v seed 12347 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=16M.node=1.mpi=32.thread=4

# sphere weak_16M x=2: 866.8 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=16M.node=2.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 2 -n 64 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.sphere.2026 -screen none -v x 125 -v y 160 -v z 160 -v seed 12346 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=16M.node=2.mpi=32.thread=4

# sphere weak_16M x=4: 789.2 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=16M.node=4.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 4 -n 128 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.sphere.2026 -screen none -v x 160 -v y 200 -v z 200 -v seed 12346 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=16M.node=4.mpi=32.thread=4

# sphere weak_16M x=8: 718.9 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=16M.node=8.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 8 -n 256 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.sphere.2026 -screen none -v x 200 -v y 250 -v z 256 -v seed 12346 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=16M.node=8.mpi=32.thread=4

# sphere weak_16M x=16: 693 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=16M.node=16.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 16 -n 512 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.sphere.2026 -screen none -v x 250 -v y 320 -v z 320 -v seed 12345 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=16M.node=16.mpi=32.thread=4

# sphere weak_16M x=32: 569 (Kokkos/OMP,mpi=32,thread=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=16M.node=32.mpi=32.thread=4
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads srun -N 32 -n 1024 --ntasks-per-node=32 -c 8 --cpu-bind=cores spa -in in.sphere.2026 -screen none -v x 320 -v y 400 -v z 400 -v seed 12345 -k on t 4 -sf kk -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_omp.kind=weak.size=16M.node=32.mpi=32.thread=4
