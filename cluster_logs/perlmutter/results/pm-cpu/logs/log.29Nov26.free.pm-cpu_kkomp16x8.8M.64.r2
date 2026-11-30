SPARTA (24 Sep 2025)
KOKKOS mode is enabled (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/KOKKOS/kokkos.cpp:50)
  requested 0 GPU(s) per node
  requested 8 thread(s) per MPI task
Running on 64 MPI task(s)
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
global              particle/reorder 0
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
  CPU time = 0.0025532 secs
  create/ghost percent = 85.1185 14.8815

balance_grid        rcb part
Balance grid migrated 785000 cells
  CPU time = 0.0292137 secs
  reassign/sort/migrate/ghost percent = 41.5363 0.169321 24.6296 33.6648

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

create_particles    air n $n
create_particles    air n 8000000
Created 8000000 particles
  CPU time = 0.0325086 secs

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
  particles (ave,min,max) = 12.5 12.5 12.5
  grid      (ave,min,max) = 3.14172 2.95129 3.88879
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 15.6417 15.4513 16.3888
Step CPU Np Natt Ncoll c_temp 
       0            0  8000000        0        0    273.19861 
      30   0.16520124  8000000        0        0    273.19861 
Loop time of 0.16523 on 64 procs for 30 steps with 8000000 particles
Performance: 181.565 timesteps/s, 1.453 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.08901    | 0.093101   | 0.098855   |   0.7 | 56.35
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0          | 0          | 0          |   0.0 |  0.00
Comm    | 0.045039   | 0.05674    | 0.062639   |   1.2 | 34.34
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.00026759 | 0.00027797 | 0.00028503 |   0.0 |  0.17
MPI Sync| 0.0033594  | 0.015026   | 0.03048    |   3.7 |  9.09
Other   |            | 8.466e-05  |            |       |  0.05

Particle moves    = 240000000 (240M)
Cells touched     = 1200287250 (1.2B)
Particle comms    = 30133964 (30.1M)
Boundary collides = 10389600 (10.4M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.26956e+07
Particle-moves/step: 8e+06
Cell-touches/particle/step: 5.0012
Particle comm iterations/step: 3.1
Particle fraction communicated: 0.125558
Particle fraction colliding with boundary: 0.04329
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 125000 ave 125796 max 124066 min
Histogram: 3 1 4 7 12 12 9 8 4 4
Cells:      12500 ave 12500 max 12500 min
Histogram: 64 0 0 0 0 0 0 0 0 0
GhostCell: 3063.48 ave 5532 max 1696 min
Histogram: 8 12 10 8 9 6 7 1 2 1
EmptyCell: 0 ave 0 max 0 min
Histogram: 64 0 0 0 0 0 0 0 0 0
timestep 	    7.00E-9
run                 ${steps}
run                 100
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 12.5 12.5 12.5
  grid      (ave,min,max) = 3.14172 2.95129 3.88879
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 15.6417 15.4513 16.3888
Step CPU Np Natt Ncoll c_temp 
      30            0  8000000        0        0    273.19861 
     100  0.072777841  8000000        0        0    273.19861 
     130   0.10300239  8000000        0        0    273.19861 
Loop time of 0.103023 on 64 procs for 100 steps with 8000000 particles
Performance: 970.656 timesteps/s, 7.765 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.066557   | 0.070456   | 0.073878   |   0.6 | 68.39
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0          | 0          | 0          |   0.0 |  0.00
Comm    | 0.020158   | 0.024811   | 0.026998   |   0.9 | 24.08
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.00043221 | 0.00048263 | 0.00059853 |   0.0 |  0.47
MPI Sync| 0.0027883  | 0.0072658  | 0.014217   |   3.0 |  7.05
Other   |            | 7.507e-06  |            |       |  0.01

Particle moves    = 800000000 (800M)
Cells touched     = 1116239791 (1.12B)
Particle comms    = 10344232 (10.3M)
Boundary collides = 3462554 (3.46M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 1.21332e+08
Particle-moves/step: 8e+06
Cell-touches/particle/step: 1.3953
Particle comm iterations/step: 1
Particle fraction communicated: 0.0129303
Particle fraction colliding with boundary: 0.00432819
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 125000 ave 125700 max 124177 min
Histogram: 1 1 7 7 8 15 12 7 4 2
Cells:      12500 ave 12500 max 12500 min
Histogram: 64 0 0 0 0 0 0 0 0 0
GhostCell: 3063.48 ave 5532 max 1696 min
Histogram: 8 12 10 8 9 6 7 1 2 1
EmptyCell: 0 ave 0 max 0 min
Histogram: 64 0 0 0 0 0 0 0 0 0
