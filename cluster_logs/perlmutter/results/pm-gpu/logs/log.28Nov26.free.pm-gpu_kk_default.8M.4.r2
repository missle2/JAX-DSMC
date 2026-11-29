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
variable            lx equal 80*1.0e-5
variable            ly equal $y*1.0e-5
variable            ly equal 100*1.0e-5
variable            lz equal $z*1.0e-5
variable            lz equal 100*1.0e-5

variable            n equal 10*$x*$y*$z
variable            n equal 10*80*$y*$z
variable            n equal 10*80*100*$z
variable            n equal 10*80*100*100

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
create_box  	    0 0.0008 0 ${ly} 0 ${lz}
create_box  	    0 0.0008 0 0.001 0 ${lz}
create_box  	    0 0.0008 0 0.001 0 0.001
Created orthogonal box = (0 0 0) to (0.0008 0.001 0.001)
create_grid 	    $x $y $z
create_grid 	    80 $y $z
create_grid 	    80 100 $z
create_grid 	    80 100 100
WARNING: Could not acquire nearby ghost cells b/c grid partition is not clumped (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/grid.cpp:486)
Created 800000 child grid cells
  CPU time = 0.0284822 secs
  create/ghost percent = 91.7959 8.20408

balance_grid        rcb part
Balance grid migrated 600000 cells
  CPU time = 0.0909945 secs
  reassign/sort/migrate/ghost percent = 26.1685 0.947145 29.9046 42.9797

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

create_particles    air n $n
create_particles    air n 8000000
Created 8000000 particles
  CPU time = 0.72774 secs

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
  particles (ave,min,max) = 204.84 204.84 204.84
  grid      (ave,min,max) = 38.5763 38.5763 38.5763
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 243.416 243.416 243.416
Step CPU Np Natt Ncoll c_temp 
       0            0  8000000        0        0    273.22338 
      30   0.21578977  8000000        0        0    273.22338 
Loop time of 0.215828 on 4 procs for 30 steps with 8000000 particles
Performance: 139.000 timesteps/s, 1.112 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.11457    | 0.11518    | 0.11561    |   0.1 | 53.37
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0.0049114  | 0.0050115  | 0.0051083  |   0.1 |  2.32
Comm    | 0.073526   | 0.074028   | 0.074827   |   0.2 | 34.30
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.016796   | 0.016808   | 0.016817   |   0.0 |  7.79
MPI Sync| 0.0040394  | 0.0047926  | 0.0051692  |   0.6 |  2.22
Other   |            | 1.079e-05  |            |       |  0.00

Particle moves    = 240000000 (240M)
Cells touched     = 1191512083 (1.19B)
Particle comms    = 6361152 (6.36M)
Boundary collides = 10396312 (10.4M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.77999e+08
Particle-moves/step: 8e+06
Cell-touches/particle/step: 4.96463
Particle comm iterations/step: 3
Particle fraction communicated: 0.0265048
Particle fraction colliding with boundary: 0.043318
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 2e+06 ave 2.00225e+06 max 1.99772e+06 min
Histogram: 1 0 1 0 0 0 0 0 1 1
Cells:      200000 ave 200000 max 200000 min
Histogram: 4 0 0 0 0 0 0 0 0 0
GhostCell: 8080 ave 8080 max 8080 min
Histogram: 4 0 0 0 0 0 0 0 0 0
EmptyCell: 0 ave 0 max 0 min
Histogram: 4 0 0 0 0 0 0 0 0 0
timestep 	    7.00E-9
run                 ${steps}
run                 1000
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 204.84 204.84 204.84
  grid      (ave,min,max) = 38.5763 38.5763 38.5763
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 243.416 243.416 243.416
Step CPU Np Natt Ncoll c_temp 
      30            0  8000000        0        0    273.22338 
     100   0.12894099  8000000        0        0    273.22338 
     200   0.30598291  8000000        0        0    273.22338 
     300    0.4792857  8000000        0        0    273.22338 
     400   0.65311122  8000000        0        0    273.22338 
     500   0.82673533  8000000        0        0    273.22338 
     600    1.0007388  8000000        0        0    273.22338 
     700    1.1763051  8000000        0        0    273.22338 
     800    1.3493544  8000000        0        0    273.22338 
     900    1.5223414  8000000        0        0    273.22338 
    1000    1.6959435  8000000        0        0    273.22338 
    1030    1.7600689  8000000        0        0    273.22338 
Loop time of 1.76011 on 4 procs for 1000 steps with 8000000 particles
Performance: 568.148 timesteps/s, 4.545 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.98549    | 0.98698    | 0.98847    |   0.1 | 56.07
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0.10906    | 0.10928    | 0.10947    |   0.0 |  6.21
Comm    | 0.44614    | 0.45439    | 0.46016    |   0.8 | 25.82
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.18176    | 0.18185    | 0.18193    |   0.0 | 10.33
MPI Sync| 0.020604   | 0.0275     | 0.036948   |   3.7 |  1.56
Other   |            | 0.0001047  |            |       |  0.01

Particle moves    = 8000000000 (8B)
Cells touched     = 11162709558 (11.2B)
Particle comms    = 21301055 (21.3M)
Boundary collides = 34637084 (34.6M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 1.1363e+09
Particle-moves/step: 8e+06
Cell-touches/particle/step: 1.39534
Particle comm iterations/step: 1
Particle fraction communicated: 0.00266263
Particle fraction colliding with boundary: 0.00432964
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 2e+06 ave 2.0017e+06 max 1.99912e+06 min
Histogram: 2 0 1 0 0 0 0 0 0 1
Cells:      200000 ave 200000 max 200000 min
Histogram: 4 0 0 0 0 0 0 0 0 0
GhostCell: 8080 ave 8080 max 8080 min
Histogram: 4 0 0 0 0 0 0 0 0 0
EmptyCell: 0 ave 0 max 0 min
Histogram: 4 0 0 0 0 0 0 0 0 0
