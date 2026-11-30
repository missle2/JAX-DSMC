#!/bin/bash
# Every run behind the column 'H200-1' (one rep each; we ran 2-5 with -v seed 12345, 12346, ...).
# spa = the build of ../build_sparta.sh for this machine; in.*.2026 from the site's bench/.

# free node x=32000: 332.7 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=32K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.free.2026 -screen none -v x 10 -v y 16 -v z 20 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=32K.node=1.mpi=1.gpu=1

# free node x=64000: 601.9 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=64K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.free.2026 -screen none -v x 16 -v y 20 -v z 20 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=64K.node=1.mpi=1.gpu=1

# free node x=128000: 1077 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=128K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.free.2026 -screen none -v x 20 -v y 20 -v z 32 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=128K.node=1.mpi=1.gpu=1

# free node x=256000: 1716 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=256K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.free.2026 -screen none -v x 25 -v y 32 -v z 32 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=256K.node=1.mpi=1.gpu=1

# free node x=512000: 2238 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=512K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.free.2026 -screen none -v x 32 -v y 40 -v z 40 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=512K.node=1.mpi=1.gpu=1

# free node x=1024000: 2762 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=1024K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.free.2026 -screen none -v x 40 -v y 40 -v z 64 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=1024K.node=1.mpi=1.gpu=1

# free node x=2048000: 3157 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=2048K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.free.2026 -screen none -v x 50 -v y 64 -v z 64 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=2048K.node=1.mpi=1.gpu=1

# free node x=4096000: 3404 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=4096K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.free.2026 -screen none -v x 64 -v y 80 -v z 80 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=4096K.node=1.mpi=1.gpu=1

# free node x=8192000: 3503 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=8192K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.free.2026 -screen none -v x 80 -v y 80 -v z 128 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=8192K.node=1.mpi=1.gpu=1

# free node x=16384000: 3556 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=16384K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.free.2026 -screen none -v x 100 -v y 128 -v z 128 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=16384K.node=1.mpi=1.gpu=1

# free node x=32768000: 3527 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=32768K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.free.2026 -screen none -v x 128 -v y 160 -v z 160 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=32768K.node=1.mpi=1.gpu=1

# free node x=65536000: 3468 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=65536K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.free.2026 -screen none -v x 160 -v y 160 -v z 256 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=65536K.node=1.mpi=1.gpu=1

# free node x=131072000: 3322 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=131072K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.free.2026 -screen none -v x 200 -v y 256 -v z 256 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=131072K.node=1.mpi=1.gpu=1

# free node x=262144000: 3332 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=262144K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.free.2026 -screen none -v x 256 -v y 320 -v z 320 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=262144K.node=1.mpi=1.gpu=1

# collide node x=32000: 167.9 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=32K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.collide.2026 -screen none -v x 10 -v y 16 -v z 20 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=32K.node=1.mpi=1.gpu=1

# collide node x=64000: 315.1 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=64K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.collide.2026 -screen none -v x 16 -v y 20 -v z 20 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=64K.node=1.mpi=1.gpu=1

# collide node x=128000: 573.3 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=128K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.collide.2026 -screen none -v x 20 -v y 20 -v z 32 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=128K.node=1.mpi=1.gpu=1

# collide node x=256000: 941.2 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=256K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.collide.2026 -screen none -v x 25 -v y 32 -v z 32 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=256K.node=1.mpi=1.gpu=1

# collide node x=512000: 1330 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=512K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.collide.2026 -screen none -v x 32 -v y 40 -v z 40 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=512K.node=1.mpi=1.gpu=1

# collide node x=1024000: 1720 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=1024K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.collide.2026 -screen none -v x 40 -v y 40 -v z 64 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=1024K.node=1.mpi=1.gpu=1

# collide node x=2048000: 2039 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=2048K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.collide.2026 -screen none -v x 50 -v y 64 -v z 64 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=2048K.node=1.mpi=1.gpu=1

# collide node x=4096000: 2251 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=4096K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.collide.2026 -screen none -v x 64 -v y 80 -v z 80 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=4096K.node=1.mpi=1.gpu=1

# collide node x=8192000: 2336 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=8192K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.collide.2026 -screen none -v x 80 -v y 80 -v z 128 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=8192K.node=1.mpi=1.gpu=1

# collide node x=16384000: 2376 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=16384K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.collide.2026 -screen none -v x 100 -v y 128 -v z 128 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=16384K.node=1.mpi=1.gpu=1

# collide node x=32768000: 2396 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=32768K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.collide.2026 -screen none -v x 128 -v y 160 -v z 160 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=32768K.node=1.mpi=1.gpu=1

# collide node x=65536000: 2374 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=65536K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.collide.2026 -screen none -v x 160 -v y 160 -v z 256 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=65536K.node=1.mpi=1.gpu=1

# collide node x=131072000: 2290 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=131072K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.collide.2026 -screen none -v x 200 -v y 256 -v z 256 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=131072K.node=1.mpi=1.gpu=1

# collide node x=262144000: 2273 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=262144K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.collide.2026 -screen none -v x 256 -v y 320 -v z 320 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=262144K.node=1.mpi=1.gpu=1

# sphere node x=32000: 63.97 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=sphere.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=32K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.sphere.2026 -screen none -v x 10 -v y 16 -v z 20 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=32K.node=1.mpi=1.gpu=1

# sphere node x=64000: 121.8 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=sphere.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=64K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.sphere.2026 -screen none -v x 16 -v y 20 -v z 20 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=64K.node=1.mpi=1.gpu=1

# sphere node x=128000: 199.9 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=sphere.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=128K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.sphere.2026 -screen none -v x 20 -v y 20 -v z 32 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=128K.node=1.mpi=1.gpu=1

# sphere node x=256000: 289.9 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=sphere.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=256K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.sphere.2026 -screen none -v x 25 -v y 32 -v z 32 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=256K.node=1.mpi=1.gpu=1

# sphere node x=512000: 368.7 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=sphere.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=512K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.sphere.2026 -screen none -v x 32 -v y 40 -v z 40 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=512K.node=1.mpi=1.gpu=1

# sphere node x=1024000: 420.5 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=sphere.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=1024K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.sphere.2026 -screen none -v x 40 -v y 40 -v z 64 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=1024K.node=1.mpi=1.gpu=1

# sphere node x=2048000: 448.2 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=sphere.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=2048K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.sphere.2026 -screen none -v x 50 -v y 64 -v z 64 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=2048K.node=1.mpi=1.gpu=1

# sphere node x=4096000: 453.6 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=sphere.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=4096K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.sphere.2026 -screen none -v x 64 -v y 80 -v z 80 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=4096K.node=1.mpi=1.gpu=1

# sphere node x=8192000: 444.4 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=sphere.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=8192K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.sphere.2026 -screen none -v x 80 -v y 80 -v z 128 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=8192K.node=1.mpi=1.gpu=1

# sphere node x=16384000: 427 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=sphere.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=16384K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.sphere.2026 -screen none -v x 100 -v y 128 -v z 128 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=16384K.node=1.mpi=1.gpu=1

# sphere node x=32768000: 405 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=sphere.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=32768K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.sphere.2026 -screen none -v x 128 -v y 160 -v z 160 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=alpine-h200.pkg=kokkos_cuda.kind=node.size=32768K.node=1.mpi=1.gpu=1
