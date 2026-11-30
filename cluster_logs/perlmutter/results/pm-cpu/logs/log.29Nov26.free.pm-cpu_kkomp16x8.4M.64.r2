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
variable            lx equal 50*1.0e-5
variable            ly equal $y*1.0e-5
variable            ly equal 80*1.0e-5
variable            lz equal $z*1.0e-5
variable            lz equal 100*1.0e-5

variable            n equal 10*$x*$y*$z
variable            n equal 10*50*$y*$z
variable            n equal 10*50*80*$z
variable            n equal 10*50*80*100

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
create_box  	    0 0.0005 0 ${ly} 0 ${lz}
create_box  	    0 0.0005 0 0.0008 0 ${lz}
create_box  	    0 0.0005 0 0.0008 0 0.001
Created orthogonal box = (0 0 0) to (0.0005 0.0008 0.001)
create_grid 	    $x $y $z
create_grid 	    50 $y $z
create_grid 	    50 80 $z
create_grid 	    50 80 100
WARNING: Could not acquire nearby ghost cells b/c grid partition is not clumped (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/grid.cpp:486)
Created 400000 child grid cells
  CPU time = 0.00148768 secs
  create/ghost percent = 76.4664 23.5336

balance_grid        rcb part
Balance grid migrated 393822 cells
  CPU time = 0.0217988 secs
  reassign/sort/migrate/ghost percent = 51.3008 0.0976246 18.9757 29.6259

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

create_particles    air n $n
create_particles    air n 4000000
Created 4000000 particles
  CPU time = 0.0139905 secs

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
  particles (ave,min,max) = 6.25 6.25 6.25
  grid      (ave,min,max) = 2.08508 1.51379 2.45129
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 8.33508 7.76379 8.70129
Step CPU Np Natt Ncoll c_temp 
       0            0  4000000        0        0    273.16576 
      30   0.10344347  4000000        0        0    273.16576 
Loop time of 0.103465 on 64 procs for 30 steps with 4000000 particles
Performance: 289.952 timesteps/s, 1.160 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.046794   | 0.050443   | 0.053291   |   0.8 | 48.75
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0          | 0          | 0          |   0.0 |  0.00
Comm    | 0.031931   | 0.041732   | 0.047164   |   1.4 | 40.33
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.00014504 | 0.00015286 | 0.0001606  |   0.0 |  0.15
MPI Sync| 0.0030351  | 0.011051   | 0.023495   |   3.8 | 10.68
Other   |            | 8.619e-05  |            |       |  0.08

Particle moves    = 120000000 (120M)
Cells touched     = 599683385 (600M)
Particle comms    = 20106365 (20.1M)
Boundary collides = 6792735 (6.79M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 1.8122e+07
Particle-moves/step: 4e+06
Cell-touches/particle/step: 4.99736
Particle comm iterations/step: 3.03333
Particle fraction communicated: 0.167553
Particle fraction colliding with boundary: 0.0566061
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 62500 ave 63050 max 61927 min
Histogram: 1 4 10 6 8 9 14 4 6 2
Cells:      6250 ave 6250 max 6250 min
Histogram: 64 0 0 0 0 0 0 0 0 0
GhostCell: 2244.73 ave 3410 max 1394 min
Histogram: 6 5 16 4 10 7 9 3 1 3
EmptyCell: 0 ave 0 max 0 min
Histogram: 64 0 0 0 0 0 0 0 0 0
timestep 	    7.00E-9
run                 ${steps}
run                 100
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 6.25 6.25 6.25
  grid      (ave,min,max) = 2.08508 1.51379 2.45129
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 8.33508 7.76379 8.70129
Step CPU Np Natt Ncoll c_temp 
      30            0  4000000        0        0    273.16576 
     100   0.04739525  4000000        0        0    273.16576 
     130  0.067036032  4000000        0        0    273.16576 
Loop time of 0.0670611 on 64 procs for 100 steps with 4000000 particles
Performance: 1491.177 timesteps/s, 5.965 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.03692    | 0.03942    | 0.041297   |   0.5 | 58.78
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0          | 0          | 0          |   0.0 |  0.00
Comm    | 0.016446   | 0.020862   | 0.023422   |   1.0 | 31.11
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.00028323 | 0.00034666 | 0.00044788 |   0.0 |  0.52
MPI Sync| 0.0020372  | 0.0064254  | 0.012345   |   2.7 |  9.58
Other   |            | 7.168e-06  |            |       |  0.01

Particle moves    = 400000000 (400M)
Cells touched     = 557576895 (558M)
Particle comms    = 8507915 (8.51M)
Boundary collides = 2263492 (2.26M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 9.31986e+07
Particle-moves/step: 4e+06
Cell-touches/particle/step: 1.39394
Particle comm iterations/step: 1
Particle fraction communicated: 0.0212698
Particle fraction colliding with boundary: 0.00565873
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 62500 ave 62851 max 62010 min
Histogram: 3 3 4 6 9 9 3 11 8 8
Cells:      6250 ave 6250 max 6250 min
Histogram: 64 0 0 0 0 0 0 0 0 0
GhostCell: 2244.73 ave 3410 max 1394 min
Histogram: 6 5 16 4 10 7 9 3 1 3
EmptyCell: 0 ave 0 max 0 min
Histogram: 64 0 0 0 0 0 0 0 0 0
