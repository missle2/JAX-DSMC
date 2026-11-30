#!/bin/bash
# Every run behind the column 'L40-1' (one rep each; we ran 2-5 with -v seed 12345, 12346, ...).
# spa = the build of ../build_sparta.sh for this machine; in.*.2026 from the site's bench/.

# free node x=32000: 208.4 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=32K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 21 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.free.2026 -screen none -v x 10 -v y 16 -v z 20 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=32K.node=1.mpi=1.gpu=1

# free node x=64000: 372.2 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=64K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 21 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.free.2026 -screen none -v x 16 -v y 20 -v z 20 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=64K.node=1.mpi=1.gpu=1

# free node x=128000: 673.6 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=128K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 21 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.free.2026 -screen none -v x 20 -v y 20 -v z 32 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=128K.node=1.mpi=1.gpu=1

# free node x=256000: 1082 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=256K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 21 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.free.2026 -screen none -v x 25 -v y 32 -v z 32 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=256K.node=1.mpi=1.gpu=1

# free node x=512000: 1546 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=512K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 21 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.free.2026 -screen none -v x 32 -v y 40 -v z 40 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=512K.node=1.mpi=1.gpu=1

# free node x=1024000: 1635 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=1024K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 21 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.free.2026 -screen none -v x 40 -v y 40 -v z 64 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=1024K.node=1.mpi=1.gpu=1

# free node x=2048000: 1784 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=2048K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 21 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.free.2026 -screen none -v x 50 -v y 64 -v z 64 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=2048K.node=1.mpi=1.gpu=1

# free node x=4096000: 1934 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=4096K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 21 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.free.2026 -screen none -v x 64 -v y 80 -v z 80 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=4096K.node=1.mpi=1.gpu=1

# free node x=8192000: 1983 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=8192K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 21 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.free.2026 -screen none -v x 80 -v y 80 -v z 128 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=8192K.node=1.mpi=1.gpu=1

# free node x=16384000: 2037 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=16384K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 21 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.free.2026 -screen none -v x 100 -v y 128 -v z 128 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=16384K.node=1.mpi=1.gpu=1

# free node x=32768000: 2077 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=32768K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 21 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.free.2026 -screen none -v x 128 -v y 160 -v z 160 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=32768K.node=1.mpi=1.gpu=1

# free node x=65536000: 2064 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=65536K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 21 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.free.2026 -screen none -v x 160 -v y 160 -v z 256 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=65536K.node=1.mpi=1.gpu=1

# free node x=131072000: 1995 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=free.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=131072K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 21 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.free.2026 -screen none -v x 200 -v y 256 -v z 256 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=free.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=131072K.node=1.mpi=1.gpu=1

# collide node x=32000: 110.1 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=32K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 21 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.collide.2026 -screen none -v x 10 -v y 16 -v z 20 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=32K.node=1.mpi=1.gpu=1

# collide node x=64000: 203.3 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=64K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 21 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.collide.2026 -screen none -v x 16 -v y 20 -v z 20 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=64K.node=1.mpi=1.gpu=1

# collide node x=128000: 368.9 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=128K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 21 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.collide.2026 -screen none -v x 20 -v y 20 -v z 32 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=128K.node=1.mpi=1.gpu=1

# collide node x=256000: 582.4 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=256K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 21 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.collide.2026 -screen none -v x 25 -v y 32 -v z 32 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=256K.node=1.mpi=1.gpu=1

# collide node x=512000: 847.6 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=512K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 21 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.collide.2026 -screen none -v x 32 -v y 40 -v z 40 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=512K.node=1.mpi=1.gpu=1

# collide node x=1024000: 978.1 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=1024K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 21 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.collide.2026 -screen none -v x 40 -v y 40 -v z 64 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=1024K.node=1.mpi=1.gpu=1

# collide node x=2048000: 1075 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=2048K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 21 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.collide.2026 -screen none -v x 50 -v y 64 -v z 64 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=2048K.node=1.mpi=1.gpu=1

# collide node x=4096000: 1197 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=4096K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 21 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.collide.2026 -screen none -v x 64 -v y 80 -v z 80 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=4096K.node=1.mpi=1.gpu=1

# collide node x=8192000: 1264 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=8192K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 21 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.collide.2026 -screen none -v x 80 -v y 80 -v z 128 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=8192K.node=1.mpi=1.gpu=1

# collide node x=16384000: 1303 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=16384K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 21 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.collide.2026 -screen none -v x 100 -v y 128 -v z 128 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=16384K.node=1.mpi=1.gpu=1

# collide node x=32768000: 1326 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=32768K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 21 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.collide.2026 -screen none -v x 128 -v y 160 -v z 160 -v steps 1000 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=32768K.node=1.mpi=1.gpu=1

# collide node x=65536000: 1335 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=collide.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=65536K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 21 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.collide.2026 -screen none -v x 160 -v y 160 -v z 256 -v steps 1000 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=collide.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=65536K.node=1.mpi=1.gpu=1

# sphere node x=32000: 45.08 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=sphere.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=32K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 21 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.sphere.2026 -screen none -v x 10 -v y 16 -v z 20 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=32K.node=1.mpi=1.gpu=1

# sphere node x=64000: 85.68 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=sphere.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=64K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 21 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.sphere.2026 -screen none -v x 16 -v y 20 -v z 20 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=64K.node=1.mpi=1.gpu=1

# sphere node x=128000: 155.1 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=sphere.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=128K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 21 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.sphere.2026 -screen none -v x 20 -v y 20 -v z 32 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=128K.node=1.mpi=1.gpu=1

# sphere node x=256000: 249.7 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=sphere.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=256K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 21 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.sphere.2026 -screen none -v x 25 -v y 32 -v z 32 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=256K.node=1.mpi=1.gpu=1

# sphere node x=512000: 352 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=sphere.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=512K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 21 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.sphere.2026 -screen none -v x 32 -v y 40 -v z 40 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=512K.node=1.mpi=1.gpu=1

# sphere node x=1024000: 402.2 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=sphere.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=1024K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 21 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.sphere.2026 -screen none -v x 40 -v y 40 -v z 64 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=1024K.node=1.mpi=1.gpu=1

# sphere node x=2048000: 454 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=sphere.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=2048K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 21 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.sphere.2026 -screen none -v x 50 -v y 64 -v z 64 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=2048K.node=1.mpi=1.gpu=1

# sphere node x=4096000: 480.8 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=sphere.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=4096K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 21 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.sphere.2026 -screen none -v x 64 -v y 80 -v z 80 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=4096K.node=1.mpi=1.gpu=1

# sphere node x=8192000: 488.3 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=sphere.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=8192K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 21 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.sphere.2026 -screen none -v x 80 -v y 80 -v z 128 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=8192K.node=1.mpi=1.gpu=1

# sphere node x=16384000: 476.2 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=sphere.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=16384K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 21 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.sphere.2026 -screen none -v x 100 -v y 128 -v z 128 -v statsevery 100 -v seed 12346 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=16384K.node=1.mpi=1.gpu=1

# sphere node x=32768000: 459 (Kokkos/Cuda,mpi=1) -> log.sparta.date=24Sep25.model=sphere.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=32768K.node=1.mpi=1.gpu=1
srun -N 1 -n 1 --ntasks-per-node=1 -c 21 --cpu-bind=cores --gpus-per-task=1 --gpu-bind=closest spa -in in.sphere.2026 -screen none -v x 128 -v y 160 -v z 160 -v statsevery 100 -v seed 12345 -k on g 1 -sf kk -v reorder 10 -log log.sparta.date=24Sep25.model=sphere.machine=alpine-l40.pkg=kokkos_cuda.kind=node.size=32768K.node=1.mpi=1.gpu=1
