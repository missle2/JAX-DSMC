#!/bin/bash
# Every run behind the column 'A100-4' (one rep each; we ran 2-5 with -v seed 12345, 12346, ...).
# spa = the build of ../build_sparta.sh for this machine; in.*.2026 from the site's bench/.

# free node x=1000000: 1619 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=1M.node=1.mpi=4.gpu=4
srun -N 1 -n 4 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.free.2026 -screen none -v x 40 -v y 50 -v z 50 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=1M.node=1.mpi=4.gpu=4

# free node x=2000000: 2561 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=2M.node=1.mpi=4.gpu=4
srun -N 1 -n 4 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.free.2026 -screen none -v x 50 -v y 50 -v z 80 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=2M.node=1.mpi=4.gpu=4

# free node x=4000000: 3586 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=4M.node=1.mpi=4.gpu=4
srun -N 1 -n 4 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.free.2026 -screen none -v x 50 -v y 80 -v z 100 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=4M.node=1.mpi=4.gpu=4

# free node x=8000000: 4549 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=8M.node=1.mpi=4.gpu=4
srun -N 1 -n 4 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.free.2026 -screen none -v x 80 -v y 100 -v z 100 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=8M.node=1.mpi=4.gpu=4

# free node x=16000000: 5209 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=16M.node=1.mpi=4.gpu=4
srun -N 1 -n 4 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.free.2026 -screen none -v x 100 -v y 125 -v z 128 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=16M.node=1.mpi=4.gpu=4

# free node x=32000000: 5820 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=32M.node=1.mpi=4.gpu=4
srun -N 1 -n 4 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.free.2026 -screen none -v x 125 -v y 160 -v z 160 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=32M.node=1.mpi=4.gpu=4

# free node x=64000000: 6096 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=64M.node=1.mpi=4.gpu=4
srun -N 1 -n 4 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.free.2026 -screen none -v x 160 -v y 200 -v z 200 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=64M.node=1.mpi=4.gpu=4

# free node x=128000000: 6227 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=128M.node=1.mpi=4.gpu=4
srun -N 1 -n 4 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.free.2026 -screen none -v x 200 -v y 250 -v z 256 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=128M.node=1.mpi=4.gpu=4

# free node x=256000000: 6217 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=256M.node=1.mpi=4.gpu=4
srun -N 1 -n 4 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.free.2026 -screen none -v x 250 -v y 320 -v z 320 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=256M.node=1.mpi=4.gpu=4

# free node x=512000000: 6144 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=512M.node=1.mpi=4.gpu=4
srun -N 1 -n 4 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.free.2026 -screen none -v x 320 -v y 400 -v z 400 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=512M.node=1.mpi=4.gpu=4

# free strong_8M x=1: 4549 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=8M.node=1.mpi=4.gpu=4
srun -N 1 -n 4 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.free.2026 -screen none -v x 80 -v y 100 -v z 100 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=8M.node=1.mpi=4.gpu=4

# free strong_8M x=2: 2956 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=8M.node=2.mpi=4.gpu=4
srun -N 2 -n 8 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.free.2026 -screen none -v x 80 -v y 100 -v z 100 -v steps 1000 -v statsevery 100 -v seed 12347 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=8M.node=2.mpi=4.gpu=4

# free strong_8M x=4: 1674 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=8M.node=4.mpi=4.gpu=4
srun -N 4 -n 16 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.free.2026 -screen none -v x 80 -v y 100 -v z 100 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=8M.node=4.mpi=4.gpu=4

# free strong_8M x=8: 859.9 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=8M.node=8.mpi=4.gpu=4
srun -N 8 -n 32 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.free.2026 -screen none -v x 80 -v y 100 -v z 100 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=8M.node=8.mpi=4.gpu=4

# free strong_8M x=16: 396 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=8M.node=16.mpi=4.gpu=4
srun -N 16 -n 64 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.free.2026 -screen none -v x 80 -v y 100 -v z 100 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=8M.node=16.mpi=4.gpu=4

# free strong_8M x=32: 191.1 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=8M.node=32.mpi=4.gpu=4
srun -N 32 -n 128 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.free.2026 -screen none -v x 80 -v y 100 -v z 100 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=8M.node=32.mpi=4.gpu=4

# free strong_64M x=1: 6096 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=64M.node=1.mpi=4.gpu=4
srun -N 1 -n 4 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.free.2026 -screen none -v x 160 -v y 200 -v z 200 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=64M.node=1.mpi=4.gpu=4

# free strong_64M x=2: 5480 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=64M.node=2.mpi=4.gpu=4
srun -N 2 -n 8 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.free.2026 -screen none -v x 160 -v y 200 -v z 200 -v steps 1000 -v statsevery 100 -v seed 12347 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=64M.node=2.mpi=4.gpu=4

# free strong_64M x=4: 4438 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=64M.node=4.mpi=4.gpu=4
srun -N 4 -n 16 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.free.2026 -screen none -v x 160 -v y 200 -v z 200 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=64M.node=4.mpi=4.gpu=4

# free strong_64M x=8: 3321 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=64M.node=8.mpi=4.gpu=4
srun -N 8 -n 32 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.free.2026 -screen none -v x 160 -v y 200 -v z 200 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=64M.node=8.mpi=4.gpu=4

# free strong_64M x=16: 1815 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=64M.node=16.mpi=4.gpu=4
srun -N 16 -n 64 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.free.2026 -screen none -v x 160 -v y 200 -v z 200 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=64M.node=16.mpi=4.gpu=4

# free strong_64M x=32: 1169 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=64M.node=32.mpi=4.gpu=4
srun -N 32 -n 128 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.free.2026 -screen none -v x 160 -v y 200 -v z 200 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=64M.node=32.mpi=4.gpu=4

# free weak_1M x=1: 1619 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=1M.node=1.mpi=4.gpu=4
srun -N 1 -n 4 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.free.2026 -screen none -v x 40 -v y 50 -v z 50 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=1M.node=1.mpi=4.gpu=4

# free weak_1M x=2: 1190 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=1M.node=2.mpi=4.gpu=4
srun -N 2 -n 8 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.free.2026 -screen none -v x 50 -v y 50 -v z 80 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=1M.node=2.mpi=4.gpu=4

# free weak_1M x=4: 1020 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=1M.node=4.mpi=4.gpu=4
srun -N 4 -n 16 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.free.2026 -screen none -v x 50 -v y 80 -v z 100 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=1M.node=4.mpi=4.gpu=4

# free weak_1M x=8: 859.9 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=1M.node=8.mpi=4.gpu=4
srun -N 8 -n 32 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.free.2026 -screen none -v x 80 -v y 100 -v z 100 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=1M.node=8.mpi=4.gpu=4

# free weak_1M x=16: 700.2 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=1M.node=16.mpi=4.gpu=4
srun -N 16 -n 64 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.free.2026 -screen none -v x 100 -v y 125 -v z 128 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=1M.node=16.mpi=4.gpu=4

# free weak_1M x=32: 658.7 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=1M.node=32.mpi=4.gpu=4
srun -N 32 -n 128 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.free.2026 -screen none -v x 125 -v y 160 -v z 160 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=1M.node=32.mpi=4.gpu=4

# free weak_16M x=1: 5209 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=16M.node=1.mpi=4.gpu=4
srun -N 1 -n 4 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.free.2026 -screen none -v x 100 -v y 125 -v z 128 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=16M.node=1.mpi=4.gpu=4

# free weak_16M x=2: 4626 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=16M.node=2.mpi=4.gpu=4
srun -N 2 -n 8 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.free.2026 -screen none -v x 125 -v y 160 -v z 160 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=16M.node=2.mpi=4.gpu=4

# free weak_16M x=4: 4438 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=16M.node=4.mpi=4.gpu=4
srun -N 4 -n 16 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.free.2026 -screen none -v x 160 -v y 200 -v z 200 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=16M.node=4.mpi=4.gpu=4

# free weak_16M x=8: 3909 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=16M.node=8.mpi=4.gpu=4
srun -N 8 -n 32 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.free.2026 -screen none -v x 200 -v y 250 -v z 256 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=16M.node=8.mpi=4.gpu=4

# free weak_16M x=16: 3686 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=16M.node=16.mpi=4.gpu=4
srun -N 16 -n 64 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.free.2026 -screen none -v x 250 -v y 320 -v z 320 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=16M.node=16.mpi=4.gpu=4

# free weak_16M x=32: 3621 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=16M.node=32.mpi=4.gpu=4
srun -N 32 -n 128 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.free.2026 -screen none -v x 320 -v y 400 -v z 400 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=16M.node=32.mpi=4.gpu=4

# collide node x=1000000: 1259 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=1M.node=1.mpi=4.gpu=4
srun -N 1 -n 4 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.collide.2026 -screen none -v x 40 -v y 50 -v z 50 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=1M.node=1.mpi=4.gpu=4

# collide node x=2000000: 1969 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=2M.node=1.mpi=4.gpu=4
srun -N 1 -n 4 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.collide.2026 -screen none -v x 50 -v y 50 -v z 80 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=2M.node=1.mpi=4.gpu=4

# collide node x=4000000: 2767 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=4M.node=1.mpi=4.gpu=4
srun -N 1 -n 4 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.collide.2026 -screen none -v x 50 -v y 80 -v z 100 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=4M.node=1.mpi=4.gpu=4

# collide node x=8000000: 3488 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=8M.node=1.mpi=4.gpu=4
srun -N 1 -n 4 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.collide.2026 -screen none -v x 80 -v y 100 -v z 100 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=8M.node=1.mpi=4.gpu=4

# collide node x=16000000: 3976 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=16M.node=1.mpi=4.gpu=4
srun -N 1 -n 4 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.collide.2026 -screen none -v x 100 -v y 125 -v z 128 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=16M.node=1.mpi=4.gpu=4

# collide node x=32000000: 4381 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=32M.node=1.mpi=4.gpu=4
srun -N 1 -n 4 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.collide.2026 -screen none -v x 125 -v y 160 -v z 160 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=32M.node=1.mpi=4.gpu=4

# collide node x=64000000: 4576 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=64M.node=1.mpi=4.gpu=4
srun -N 1 -n 4 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.collide.2026 -screen none -v x 160 -v y 200 -v z 200 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=64M.node=1.mpi=4.gpu=4

# collide node x=128000000: 4710 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=128M.node=1.mpi=4.gpu=4
srun -N 1 -n 4 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.collide.2026 -screen none -v x 200 -v y 250 -v z 256 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=128M.node=1.mpi=4.gpu=4

# collide node x=256000000: 4660 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=256M.node=1.mpi=4.gpu=4
srun -N 1 -n 4 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.collide.2026 -screen none -v x 250 -v y 320 -v z 320 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=256M.node=1.mpi=4.gpu=4

# collide node x=512000000: 4642 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=512M.node=1.mpi=4.gpu=4
srun -N 1 -n 4 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.collide.2026 -screen none -v x 320 -v y 400 -v z 400 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=512M.node=1.mpi=4.gpu=4

# collide strong_8M x=1: 3488 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=8M.node=1.mpi=4.gpu=4
srun -N 1 -n 4 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.collide.2026 -screen none -v x 80 -v y 100 -v z 100 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=8M.node=1.mpi=4.gpu=4

# collide strong_8M x=2: 2394 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=8M.node=2.mpi=4.gpu=4
srun -N 2 -n 8 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.collide.2026 -screen none -v x 80 -v y 100 -v z 100 -v steps 1000 -v statsevery 100 -v seed 12347 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=8M.node=2.mpi=4.gpu=4

# collide strong_8M x=4: 1402 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=8M.node=4.mpi=4.gpu=4
srun -N 4 -n 16 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.collide.2026 -screen none -v x 80 -v y 100 -v z 100 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=8M.node=4.mpi=4.gpu=4

# collide strong_8M x=8: 744 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=8M.node=8.mpi=4.gpu=4
srun -N 8 -n 32 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.collide.2026 -screen none -v x 80 -v y 100 -v z 100 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=8M.node=8.mpi=4.gpu=4

# collide strong_8M x=16: 354.1 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=8M.node=16.mpi=4.gpu=4
srun -N 16 -n 64 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.collide.2026 -screen none -v x 80 -v y 100 -v z 100 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=8M.node=16.mpi=4.gpu=4

# collide strong_8M x=32: 173.7 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=8M.node=32.mpi=4.gpu=4
srun -N 32 -n 128 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.collide.2026 -screen none -v x 80 -v y 100 -v z 100 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=8M.node=32.mpi=4.gpu=4

# collide strong_64M x=1: 4576 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=64M.node=1.mpi=4.gpu=4
srun -N 1 -n 4 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.collide.2026 -screen none -v x 160 -v y 200 -v z 200 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=64M.node=1.mpi=4.gpu=4

# collide strong_64M x=2: 4198 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=64M.node=2.mpi=4.gpu=4
srun -N 2 -n 8 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.collide.2026 -screen none -v x 160 -v y 200 -v z 200 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=64M.node=2.mpi=4.gpu=4

# collide strong_64M x=4: 3538 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=64M.node=4.mpi=4.gpu=4
srun -N 4 -n 16 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.collide.2026 -screen none -v x 160 -v y 200 -v z 200 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=64M.node=4.mpi=4.gpu=4

# collide strong_64M x=8: 2739 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=64M.node=8.mpi=4.gpu=4
srun -N 8 -n 32 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.collide.2026 -screen none -v x 160 -v y 200 -v z 200 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=64M.node=8.mpi=4.gpu=4

# collide strong_64M x=16: 1553 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=64M.node=16.mpi=4.gpu=4
srun -N 16 -n 64 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.collide.2026 -screen none -v x 160 -v y 200 -v z 200 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=64M.node=16.mpi=4.gpu=4

# collide strong_64M x=32: 1024 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=64M.node=32.mpi=4.gpu=4
srun -N 32 -n 128 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.collide.2026 -screen none -v x 160 -v y 200 -v z 200 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=64M.node=32.mpi=4.gpu=4

# collide weak_1M x=1: 1259 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=1M.node=1.mpi=4.gpu=4
srun -N 1 -n 4 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.collide.2026 -screen none -v x 40 -v y 50 -v z 50 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=1M.node=1.mpi=4.gpu=4

# collide weak_1M x=2: 978.3 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=1M.node=2.mpi=4.gpu=4
srun -N 2 -n 8 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.collide.2026 -screen none -v x 50 -v y 50 -v z 80 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=1M.node=2.mpi=4.gpu=4

# collide weak_1M x=4: 867.2 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=1M.node=4.mpi=4.gpu=4
srun -N 4 -n 16 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.collide.2026 -screen none -v x 50 -v y 80 -v z 100 -v steps 1000 -v statsevery 100 -v seed 12347 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=1M.node=4.mpi=4.gpu=4

# collide weak_1M x=8: 744 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=1M.node=8.mpi=4.gpu=4
srun -N 8 -n 32 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.collide.2026 -screen none -v x 80 -v y 100 -v z 100 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=1M.node=8.mpi=4.gpu=4

# collide weak_1M x=16: 625 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=1M.node=16.mpi=4.gpu=4
srun -N 16 -n 64 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.collide.2026 -screen none -v x 100 -v y 125 -v z 128 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=1M.node=16.mpi=4.gpu=4

# collide weak_1M x=32: 592.1 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=1M.node=32.mpi=4.gpu=4
srun -N 32 -n 128 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.collide.2026 -screen none -v x 125 -v y 160 -v z 160 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=1M.node=32.mpi=4.gpu=4

# collide weak_16M x=1: 3976 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=16M.node=1.mpi=4.gpu=4
srun -N 1 -n 4 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.collide.2026 -screen none -v x 100 -v y 125 -v z 128 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=16M.node=1.mpi=4.gpu=4

# collide weak_16M x=2: 3603 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=16M.node=2.mpi=4.gpu=4
srun -N 2 -n 8 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.collide.2026 -screen none -v x 125 -v y 160 -v z 160 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=16M.node=2.mpi=4.gpu=4

# collide weak_16M x=4: 3538 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=16M.node=4.mpi=4.gpu=4
srun -N 4 -n 16 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.collide.2026 -screen none -v x 160 -v y 200 -v z 200 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=16M.node=4.mpi=4.gpu=4

# collide weak_16M x=8: 3170 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=16M.node=8.mpi=4.gpu=4
srun -N 8 -n 32 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.collide.2026 -screen none -v x 200 -v y 250 -v z 256 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=16M.node=8.mpi=4.gpu=4

# collide weak_16M x=16: 3056 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=16M.node=16.mpi=4.gpu=4
srun -N 16 -n 64 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.collide.2026 -screen none -v x 250 -v y 320 -v z 320 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=16M.node=16.mpi=4.gpu=4

# collide weak_16M x=32: 2978 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=16M.node=32.mpi=4.gpu=4
srun -N 32 -n 128 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.collide.2026 -screen none -v x 320 -v y 400 -v z 400 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=16M.node=32.mpi=4.gpu=4

# sphere node x=1000000: 697.3 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=1M.node=1.mpi=4.gpu=4
srun -N 1 -n 4 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.sphere.2026 -screen none -v x 40 -v y 50 -v z 50 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=1M.node=1.mpi=4.gpu=4

# sphere node x=2000000: 913.5 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=2M.node=1.mpi=4.gpu=4
srun -N 1 -n 4 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.sphere.2026 -screen none -v x 50 -v y 50 -v z 80 -v statsevery 100 -v seed 12346 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=2M.node=1.mpi=4.gpu=4

# sphere node x=4000000: 1153 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=4M.node=1.mpi=4.gpu=4
srun -N 1 -n 4 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.sphere.2026 -screen none -v x 50 -v y 80 -v z 100 -v statsevery 100 -v seed 12346 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=4M.node=1.mpi=4.gpu=4

# sphere node x=8000000: 1236 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=8M.node=1.mpi=4.gpu=4
srun -N 1 -n 4 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.sphere.2026 -screen none -v x 80 -v y 100 -v z 100 -v statsevery 100 -v seed 12346 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=8M.node=1.mpi=4.gpu=4

# sphere node x=16000000: 1256 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=16M.node=1.mpi=4.gpu=4
srun -N 1 -n 4 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.sphere.2026 -screen none -v x 100 -v y 125 -v z 128 -v statsevery 100 -v seed 12347 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=16M.node=1.mpi=4.gpu=4

# sphere node x=32000000: 1258 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=32M.node=1.mpi=4.gpu=4
srun -N 1 -n 4 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.sphere.2026 -screen none -v x 125 -v y 160 -v z 160 -v statsevery 100 -v seed 12346 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=32M.node=1.mpi=4.gpu=4

# sphere node x=64000000: 1209 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=64M.node=1.mpi=4.gpu=4
srun -N 1 -n 4 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.sphere.2026 -screen none -v x 160 -v y 200 -v z 200 -v statsevery 100 -v seed 12346 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=64M.node=1.mpi=4.gpu=4

# sphere node x=128000000: 1133 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=128M.node=1.mpi=4.gpu=4
srun -N 1 -n 4 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.sphere.2026 -screen none -v x 200 -v y 250 -v z 256 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=node.size=128M.node=1.mpi=4.gpu=4

# sphere strong_8M x=1: 1236 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=8M.node=1.mpi=4.gpu=4
srun -N 1 -n 4 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.sphere.2026 -screen none -v x 80 -v y 100 -v z 100 -v statsevery 100 -v seed 12346 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=8M.node=1.mpi=4.gpu=4

# sphere strong_8M x=2: 1028 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=8M.node=2.mpi=4.gpu=4
srun -N 2 -n 8 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.sphere.2026 -screen none -v x 80 -v y 100 -v z 100 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=8M.node=2.mpi=4.gpu=4

# sphere strong_8M x=4: 747 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=8M.node=4.mpi=4.gpu=4
srun -N 4 -n 16 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.sphere.2026 -screen none -v x 80 -v y 100 -v z 100 -v statsevery 100 -v seed 12346 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=8M.node=4.mpi=4.gpu=4

# sphere strong_8M x=8: 475.3 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=8M.node=8.mpi=4.gpu=4
srun -N 8 -n 32 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.sphere.2026 -screen none -v x 80 -v y 100 -v z 100 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=8M.node=8.mpi=4.gpu=4

# sphere strong_8M x=16: 272.8 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=8M.node=16.mpi=4.gpu=4
srun -N 16 -n 64 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.sphere.2026 -screen none -v x 80 -v y 100 -v z 100 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=8M.node=16.mpi=4.gpu=4

# sphere strong_8M x=32: 140.7 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=8M.node=32.mpi=4.gpu=4
srun -N 32 -n 128 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.sphere.2026 -screen none -v x 80 -v y 100 -v z 100 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=8M.node=32.mpi=4.gpu=4

# sphere strong_64M x=1: 1209 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=64M.node=1.mpi=4.gpu=4
srun -N 1 -n 4 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.sphere.2026 -screen none -v x 160 -v y 200 -v z 200 -v statsevery 100 -v seed 12346 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=64M.node=1.mpi=4.gpu=4

# sphere strong_64M x=2: 1156 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=64M.node=2.mpi=4.gpu=4
srun -N 2 -n 8 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.sphere.2026 -screen none -v x 160 -v y 200 -v z 200 -v statsevery 100 -v seed 12347 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=64M.node=2.mpi=4.gpu=4

# sphere strong_64M x=4: 1064 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=64M.node=4.mpi=4.gpu=4
srun -N 4 -n 16 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.sphere.2026 -screen none -v x 160 -v y 200 -v z 200 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=64M.node=4.mpi=4.gpu=4

# sphere strong_64M x=8: 916.6 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=64M.node=8.mpi=4.gpu=4
srun -N 8 -n 32 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.sphere.2026 -screen none -v x 160 -v y 200 -v z 200 -v statsevery 100 -v seed 12346 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=64M.node=8.mpi=4.gpu=4

# sphere strong_64M x=16: 770.8 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=64M.node=16.mpi=4.gpu=4
srun -N 16 -n 64 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.sphere.2026 -screen none -v x 160 -v y 200 -v z 200 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=64M.node=16.mpi=4.gpu=4

# sphere strong_64M x=32: 517.6 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=64M.node=32.mpi=4.gpu=4
srun -N 32 -n 128 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.sphere.2026 -screen none -v x 160 -v y 200 -v z 200 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=strong.size=64M.node=32.mpi=4.gpu=4

# sphere weak_1M x=1: 697.3 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=1M.node=1.mpi=4.gpu=4
srun -N 1 -n 4 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.sphere.2026 -screen none -v x 40 -v y 50 -v z 50 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=1M.node=1.mpi=4.gpu=4

# sphere weak_1M x=2: 605.2 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=1M.node=2.mpi=4.gpu=4
srun -N 2 -n 8 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.sphere.2026 -screen none -v x 50 -v y 50 -v z 80 -v statsevery 100 -v seed 12346 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=1M.node=2.mpi=4.gpu=4

# sphere weak_1M x=4: 551.4 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=1M.node=4.mpi=4.gpu=4
srun -N 4 -n 16 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.sphere.2026 -screen none -v x 50 -v y 80 -v z 100 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=1M.node=4.mpi=4.gpu=4

# sphere weak_1M x=8: 475.3 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=1M.node=8.mpi=4.gpu=4
srun -N 8 -n 32 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.sphere.2026 -screen none -v x 80 -v y 100 -v z 100 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=1M.node=8.mpi=4.gpu=4

# sphere weak_1M x=16: 446.2 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=1M.node=16.mpi=4.gpu=4
srun -N 16 -n 64 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.sphere.2026 -screen none -v x 100 -v y 125 -v z 128 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=1M.node=16.mpi=4.gpu=4

# sphere weak_1M x=32: 360.3 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=1M.node=32.mpi=4.gpu=4
srun -N 32 -n 128 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.sphere.2026 -screen none -v x 125 -v y 160 -v z 160 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=1M.node=32.mpi=4.gpu=4

# sphere weak_16M x=1: 1256 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=16M.node=1.mpi=4.gpu=4
srun -N 1 -n 4 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.sphere.2026 -screen none -v x 100 -v y 125 -v z 128 -v statsevery 100 -v seed 12347 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=16M.node=1.mpi=4.gpu=4

# sphere weak_16M x=2: 1161 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=16M.node=2.mpi=4.gpu=4
srun -N 2 -n 8 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.sphere.2026 -screen none -v x 125 -v y 160 -v z 160 -v statsevery 100 -v seed 12346 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=16M.node=2.mpi=4.gpu=4

# sphere weak_16M x=4: 1064 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=16M.node=4.mpi=4.gpu=4
srun -N 4 -n 16 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.sphere.2026 -screen none -v x 160 -v y 200 -v z 200 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=16M.node=4.mpi=4.gpu=4

# sphere weak_16M x=8: 915.8 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=16M.node=8.mpi=4.gpu=4
srun -N 8 -n 32 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.sphere.2026 -screen none -v x 200 -v y 250 -v z 256 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=16M.node=8.mpi=4.gpu=4

# sphere weak_16M x=16: 765 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=16M.node=16.mpi=4.gpu=4
srun -N 16 -n 64 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.sphere.2026 -screen none -v x 250 -v y 320 -v z 320 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=16M.node=16.mpi=4.gpu=4

# sphere weak_16M x=32: 755 (Kokkos/Cuda,mpi=4) -> log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=16M.node=32.mpi=4.gpu=4
srun -N 32 -n 128 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none spa -in in.sphere.2026 -screen none -v x 320 -v y 400 -v z 400 -v statsevery 100 -v seed 12345 -k on g 4 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=perlmutter.pkg=kokkos_cuda.kind=weak.size=16M.node=32.mpi=4.gpu=4
