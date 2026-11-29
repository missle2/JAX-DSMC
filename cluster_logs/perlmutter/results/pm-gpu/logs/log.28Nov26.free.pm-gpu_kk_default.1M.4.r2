SPARTA (24 Sep 2025)
KOKKOS mode is enabled (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/KOKKOS/kokkos.cpp:50)
  requested 4 GPU(s) per node
  requested 1 thread(s) per MPI task
Running on 4 MPI task(s)
package kokkos
# SPARTA bench/in.free, unchanged except: the seed and the timed (last) run's length are
# index variables with the original values as defaults (-v seed N, -v steps N), as SPARTA's
# own *.gpu.steps decks parametrise the run length.  `-v reorder N` sets global particle/reorder
# (default 0: off, SPARTA's default).  `-v statsevery N` sets the stats period (default: the
# deck's).  GPU runs use SPARTA's own GPU protocol (bench/in.*.gpu.steps of sparta.github.io:
# stats 100, particle/reorder 10 for collide and sphere) -- see bench/matrix.py GPU_PROTOCOL.
# advect particles via free molecular flow on a uniform grid
# particles reflect off global box boundaries

variable            x index 10
variable            y index 10
variable            z index 10

variable            lx equal $x*1.0e-5
variable            lx equal 40*1.0e-5
variable            ly equal $y*1.0e-5
variable            ly equal 50*1.0e-5
variable            lz equal $z*1.0e-5
variable            lz equal 50*1.0e-5

variable            n equal 10*$x*$y*$z
variable            n equal 10*40*$y*$z
variable            n equal 10*40*50*$z
variable            n equal 10*40*50*50

variable            seed index 12345
variable            steps index 100
seed                ${seed}
seed                12347
variable            reorder index 0
global              particle/reorder ${reorder}
global              particle/reorder 10
dimension   	    3
global              gridcut 1.0e-5

boundary	    rr rr rr

create_box  	    0 ${lx} 0 ${ly} 0 ${lz}
create_box  	    0 0.0004 0 ${ly} 0 ${lz}
create_box  	    0 0.0004 0 0.0005 0 ${lz}
create_box  	    0 0.0004 0 0.0005 0 0.0005
Created orthogonal box = (0 0 0) to (0.0004 0.0005 0.0005)
create_grid 	    $x $y $z
create_grid 	    40 $y $z
create_grid 	    40 50 $z
create_grid 	    40 50 50
WARNING: Could not acquire nearby ghost cells b/c grid partition is not clumped (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/grid.cpp:486)
Created 100000 child grid cells
  CPU time = 0.00460537 secs
  create/ghost percent = 90.4459 9.55414

balance_grid        rcb part
Balance grid migrated 75000 cells
  CPU time = 0.0159472 secs
  reassign/sort/migrate/ghost percent = 31.8347 0.299382 33.9913 33.8747

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

create_particles    air n $n
create_particles    air n 1000000
Created 1000000 particles
  CPU time = 0.087245 secs

variable            statsevery index 10
stats		    ${statsevery}
stats		    100
compute             temp temp
stats_style	    step cpu np nattempt ncoll c_temp

# equilibrate with large timestep to unsort particles
# then benchmark with normal timestep

timestep 	    7.00E-8
run                 30
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 25.164 25.164 25.164
  grid      (ave,min,max) = 6.07629 6.07629 6.07629
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 31.2403 31.2403 31.2403
Step CPU Np Natt Ncoll c_temp 
       0            0  1000000        0        0     272.8269 
      30  0.093735673  1000000        0        0     272.8269 
Loop time of 0.093776 on 4 procs for 30 steps with 1000000 particles
Performance: 319.911 timesteps/s, 319.911 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.036509   | 0.037617   | 0.038682   |   0.5 | 40.11
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0.0015743  | 0.001817   | 0.0019753  |   0.4 |  1.94
Comm    | 0.045706   | 0.046172   | 0.047067   |   0.3 | 49.24
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.0026925  | 0.0027188  | 0.0027299  |   0.0 |  2.90
MPI Sync| 0.003785   | 0.0054419  | 0.0072429  |   1.8 |  5.80
Other   |            | 9.2e-06    |            |       |  0.01

Particle moves    = 30000000 (30M)
Cells touched     = 147922846 (148M)
Particle comms    = 1582274 (1.58M)
Boundary collides = 2597725 (2.6M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 7.99778e+07
Particle-moves/step: 1e+06
Cell-touches/particle/step: 4.93076
Particle comm iterations/step: 3
Particle fraction communicated: 0.0527425
Particle fraction colliding with boundary: 0.0865908
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 250000 ave 250059 max 249877 min
Histogram: 1 0 0 0 0 0 0 1 0 2
Cells:      25000 ave 25000 max 25000 min
Histogram: 4 0 0 0 0 0 0 0 0 0
GhostCell: 2040 ave 2040 max 2040 min
Histogram: 4 0 0 0 0 0 0 0 0 0
EmptyCell: 0 ave 0 max 0 min
Histogram: 4 0 0 0 0 0 0 0 0 0
timestep 	    7.00E-9
run                 ${steps}
run                 1000
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 25.164 25.164 25.164
  grid      (ave,min,max) = 6.07629 6.07629 6.07629
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 31.2403 31.2403 31.2403
Step CPU Np Natt Ncoll c_temp 
      30            0  1000000        0        0     272.8269 
     100  0.047950519  1000000        0        0     272.8269 
     200   0.10948349  1000000        0        0     272.8269 
     300   0.17088158  1000000        0        0     272.8269 
     400   0.23189942  1000000        0        0     272.8269 
     500   0.29306853  1000000        0        0     272.8269 
     600   0.35418292  1000000        0        0     272.8269 
     700   0.41541485  1000000        0        0     272.8269 
     800   0.47629866  1000000        0        0     272.8269 
     900   0.53801542  1000000        0        0     272.8269 
    1000    0.5992574  1000000        0        0     272.8269 
    1030   0.61907193  1000000        0        0     272.8269 
Loop time of 0.619108 on 4 procs for 1000 steps with 1000000 particles
Performance: 1615.226 timesteps/s, 1.615 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.18813    | 0.18972    | 0.191      |   0.2 | 30.64
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0.019306   | 0.019338   | 0.019414   |   0.0 |  3.12
Comm    | 0.35079    | 0.35698    | 0.36489    |   0.9 | 57.66
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.023195   | 0.023334   | 0.02342    |   0.1 |  3.77
MPI Sync| 0.021682   | 0.029649   | 0.034597   |   3.1 |  4.79
Other   |            | 9.054e-05  |            |       |  0.01

Particle moves    = 1000000000 (1B)
Cells touched     = 1390840599 (1.39B)
Particle comms    = 5322248 (5.32M)
Boundary collides = 8654521 (8.65M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 4.03807e+08
Particle-moves/step: 1e+06
Cell-touches/particle/step: 1.39084
Particle comm iterations/step: 1
Particle fraction communicated: 0.00532225
Particle fraction colliding with boundary: 0.00865452
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 250000 ave 250656 max 249596 min
Histogram: 2 0 0 0 1 0 0 0 0 1
Cells:      25000 ave 25000 max 25000 min
Histogram: 4 0 0 0 0 0 0 0 0 0
GhostCell: 2040 ave 2040 max 2040 min
Histogram: 4 0 0 0 0 0 0 0 0 0
EmptyCell: 0 ave 0 max 0 min
Histogram: 4 0 0 0 0 0 0 0 0 0
