#!/bin/bash
# Every run behind the column 'RTX PRO 6000-1' (one rep each; we ran 2-5 with -v seed 12345, 12346, ...).
# spa = the build of ../build_sparta.sh for this machine; in.*.2026 from the site's bench/.

# free node x=32000: 343.6 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=32K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.free.2026 -screen none -v x 10 -v y 16 -v z 20 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=32K.node=1.mpi=1.gpu=1

# free node x=64000: 642.9 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=64K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.free.2026 -screen none -v x 16 -v y 20 -v z 20 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=64K.node=1.mpi=1.gpu=1

# free node x=128000: 1087 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=128K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.free.2026 -screen none -v x 20 -v y 20 -v z 32 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=128K.node=1.mpi=1.gpu=1

# free node x=256000: 1678 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=256K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.free.2026 -screen none -v x 25 -v y 32 -v z 32 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=256K.node=1.mpi=1.gpu=1

# free node x=512000: 2374 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=512K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.free.2026 -screen none -v x 32 -v y 40 -v z 40 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=512K.node=1.mpi=1.gpu=1

# free node x=1024000: 2839 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=1024K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.free.2026 -screen none -v x 40 -v y 40 -v z 64 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=1024K.node=1.mpi=1.gpu=1

# free node x=2048000: 2950 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=2048K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.free.2026 -screen none -v x 50 -v y 64 -v z 64 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=2048K.node=1.mpi=1.gpu=1

# free node x=4096000: 3144 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=4096K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.free.2026 -screen none -v x 64 -v y 80 -v z 80 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=4096K.node=1.mpi=1.gpu=1

# free node x=8192000: 3201 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=8192K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.free.2026 -screen none -v x 80 -v y 80 -v z 128 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=8192K.node=1.mpi=1.gpu=1

# free node x=16384000: 3251 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=16384K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.free.2026 -screen none -v x 100 -v y 128 -v z 128 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=16384K.node=1.mpi=1.gpu=1

# free node x=32768000: 3290 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=32768K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.free.2026 -screen none -v x 128 -v y 160 -v z 160 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=32768K.node=1.mpi=1.gpu=1

# free node x=65536000: 3317 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=65536K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.free.2026 -screen none -v x 160 -v y 160 -v z 256 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=65536K.node=1.mpi=1.gpu=1

# free node x=131072000: 3278 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=131072K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.free.2026 -screen none -v x 200 -v y 256 -v z 256 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=131072K.node=1.mpi=1.gpu=1

# free node x=262144000: 3238 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=262144K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.free.2026 -screen none -v x 256 -v y 320 -v z 320 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=262144K.node=1.mpi=1.gpu=1

# collide node x=32000: 135.7 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=32K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.collide.2026 -screen none -v x 10 -v y 16 -v z 20 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=32K.node=1.mpi=1.gpu=1

# collide node x=64000: 258.9 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=64K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.collide.2026 -screen none -v x 16 -v y 20 -v z 20 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=64K.node=1.mpi=1.gpu=1

# collide node x=128000: 469.9 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=128K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.collide.2026 -screen none -v x 20 -v y 20 -v z 32 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=128K.node=1.mpi=1.gpu=1

# collide node x=256000: 760.6 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=256K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.collide.2026 -screen none -v x 25 -v y 32 -v z 32 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=256K.node=1.mpi=1.gpu=1

# collide node x=512000: 1111 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=512K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.collide.2026 -screen none -v x 32 -v y 40 -v z 40 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=512K.node=1.mpi=1.gpu=1

# collide node x=1024000: 1393 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=1024K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.collide.2026 -screen none -v x 40 -v y 40 -v z 64 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=1024K.node=1.mpi=1.gpu=1

# collide node x=2048000: 1650 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=2048K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.collide.2026 -screen none -v x 50 -v y 64 -v z 64 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=2048K.node=1.mpi=1.gpu=1

# collide node x=4096000: 1826 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=4096K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.collide.2026 -screen none -v x 64 -v y 80 -v z 80 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=4096K.node=1.mpi=1.gpu=1

# collide node x=8192000: 1914 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=8192K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.collide.2026 -screen none -v x 80 -v y 80 -v z 128 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=8192K.node=1.mpi=1.gpu=1

# collide node x=16384000: 1979 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=16384K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.collide.2026 -screen none -v x 100 -v y 128 -v z 128 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=16384K.node=1.mpi=1.gpu=1

# collide node x=32768000: 2015 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=32768K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.collide.2026 -screen none -v x 128 -v y 160 -v z 160 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=32768K.node=1.mpi=1.gpu=1

# collide node x=65536000: 2036 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=65536K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.collide.2026 -screen none -v x 160 -v y 160 -v z 256 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=65536K.node=1.mpi=1.gpu=1

# collide node x=131072000: 2030 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=131072K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.collide.2026 -screen none -v x 200 -v y 256 -v z 256 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=131072K.node=1.mpi=1.gpu=1

# collide node x=262144000: 2021 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=262144K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.collide.2026 -screen none -v x 256 -v y 320 -v z 320 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=262144K.node=1.mpi=1.gpu=1

# sphere node x=32000: 49.69 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=sphere.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=32K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.sphere.2026 -screen none -v x 10 -v y 16 -v z 20 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=32K.node=1.mpi=1.gpu=1

# sphere node x=64000: 101.8 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=sphere.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=64K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.sphere.2026 -screen none -v x 16 -v y 20 -v z 20 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=64K.node=1.mpi=1.gpu=1

# sphere node x=128000: 188.2 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=sphere.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=128K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.sphere.2026 -screen none -v x 20 -v y 20 -v z 32 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=128K.node=1.mpi=1.gpu=1

# sphere node x=256000: 329.9 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=sphere.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=256K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.sphere.2026 -screen none -v x 25 -v y 32 -v z 32 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=256K.node=1.mpi=1.gpu=1

# sphere node x=512000: 521 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=sphere.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=512K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.sphere.2026 -screen none -v x 32 -v y 40 -v z 40 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=512K.node=1.mpi=1.gpu=1

# sphere node x=1024000: 670.5 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=sphere.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=1024K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.sphere.2026 -screen none -v x 40 -v y 40 -v z 64 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=1024K.node=1.mpi=1.gpu=1

# sphere node x=2048000: 765 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=sphere.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=2048K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.sphere.2026 -screen none -v x 50 -v y 64 -v z 64 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=2048K.node=1.mpi=1.gpu=1

# sphere node x=4096000: 834.5 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=sphere.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=4096K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.sphere.2026 -screen none -v x 64 -v y 80 -v z 80 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=4096K.node=1.mpi=1.gpu=1

# sphere node x=8192000: 872 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=sphere.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=8192K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.sphere.2026 -screen none -v x 80 -v y 80 -v z 128 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=8192K.node=1.mpi=1.gpu=1

# sphere node x=16384000: 862 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=sphere.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=16384K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.sphere.2026 -screen none -v x 100 -v y 128 -v z 128 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=16384K.node=1.mpi=1.gpu=1

# sphere node x=32768000: 835.4 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=sphere.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=32768K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.sphere.2026 -screen none -v x 128 -v y 160 -v z 160 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=32768K.node=1.mpi=1.gpu=1

# sphere node x=65536000: 794.7 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=sphere.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=65536K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 32 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.sphere.2026 -screen none -v x 160 -v y 160 -v z 256 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=alpine-rtx6000.pkg=kokkos_cuda.kind=node.size=65536K.node=1.mpi=1.gpu=1
