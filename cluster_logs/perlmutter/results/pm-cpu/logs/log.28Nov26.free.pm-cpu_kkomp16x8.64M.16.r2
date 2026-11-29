SPARTA (24 Sep 2025)
KOKKOS mode is enabled (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/KOKKOS/kokkos.cpp:50)
  requested 0 GPU(s) per node
  requested 8 thread(s) per MPI task
Running on 16 MPI task(s)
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
variable            lx equal 160*1.0e-5
variable            ly equal $y*1.0e-5
variable            ly equal 200*1.0e-5
variable            lz equal $z*1.0e-5
variable            lz equal 200*1.0e-5

variable            n equal 10*$x*$y*$z
variable            n equal 10*160*$y*$z
variable            n equal 10*160*200*$z
variable            n equal 10*160*200*200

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
create_box  	    0 0.0016 0 ${ly} 0 ${lz}
create_box  	    0 0.0016 0 0.002 0 ${lz}
create_box  	    0 0.0016 0 0.002 0 0.002
Created orthogonal box = (0 0 0) to (0.0016 0.002 0.002)
create_grid 	    $x $y $z
create_grid 	    160 $y $z
create_grid 	    160 200 $z
create_grid 	    160 200 200
WARNING: Could not acquire nearby ghost cells b/c grid partition is not clumped (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/grid.cpp:486)
Created 6400000 child grid cells
  CPU time = 0.0580244 secs
  create/ghost percent = 89.0316 10.9684

balance_grid        rcb part
Balance grid migrated 6000000 cells
  CPU time = 0.301944 secs
  reassign/sort/migrate/ghost percent = 22.2936 0.884104 32.0776 44.7447

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

create_particles    air n $n
create_particles    air n 64000000
Created 64000000 particles
  CPU time = 1.18528 secs

variable            statsevery index 10
stats		    ${statsevery}
stats		    10
compute             temp temp
stats_style	    step cpu np nattempt ncoll c_temp

# equilibrate with large timestep to unsort particles
# then benchmark with normal timestep

timestep 	    7.00E-8
run                 30
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 399.174 399.174 399.174
  grid      (ave,min,max) = 73.795 73.3263 74.2638
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 472.969 472.501 473.438
Step CPU Np Natt Ncoll c_temp 
       0            0 64000000        0        0    273.18215 
      10    1.6256247 64000000        0        0    273.18215 
      20    3.6119135 64000000        0        0    273.18215 
      30    5.6137656 64000000        0        0    273.18215 
Loop time of 5.61379 on 16 procs for 30 steps with 64000000 particles
Performance: 5.344 timesteps/s, 342.015 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 4.4372     | 4.6532     | 4.8327     |   5.3 | 82.89
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0          | 0          | 0          |   0.0 |  0.00
Comm    | 0.48473    | 0.5808     | 0.61011    |   3.6 | 10.35
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.055998   | 0.056006   | 0.056043   |   0.0 |  1.00
MPI Sync| 0.1157     | 0.32366    | 0.55767    |  22.6 |  5.77
Other   |            | 8.201e-05  |            |       |  0.00

Particle moves    = 1920000000 (1.92B)
Cells touched     = 9575257995 (9.58B)
Particle comms    = 66580604 (66.6M)
Boundary collides = 41559866 (41.6M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.13759e+07
Particle-moves/step: 6.4e+07
Cell-touches/particle/step: 4.98711
Particle comm iterations/step: 3
Particle fraction communicated: 0.0346774
Particle fraction colliding with boundary: 0.0216458
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 4e+06 ave 4.00349e+06 max 3.99623e+06 min
Histogram: 2 1 0 0 5 2 2 2 1 1
Cells:      400000 ave 400000 max 400000 min
Histogram: 16 0 0 0 0 0 0 0 0 0
GhostCell: 26523 ave 30664 max 22382 min
Histogram: 8 0 0 0 0 0 0 0 0 8
EmptyCell: 0 ave 0 max 0 min
Histogram: 16 0 0 0 0 0 0 0 0 0
timestep 	    7.00E-9
run                 ${steps}
run                 100
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 399.174 399.174 399.174
  grid      (ave,min,max) = 73.795 73.3263 74.2638
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 472.969 472.501 473.438
Step CPU Np Natt Ncoll c_temp 
      30            0 64000000        0        0    273.18215 
      40   0.63253496 64000000        0        0    273.18215 
      50    1.2667615 64000000        0        0    273.18215 
      60    1.8993443 64000000        0        0    273.18215 
      70     2.532959 64000000        0        0    273.18215 
      80    3.1666302 64000000        0        0    273.18215 
      90    3.7994091 64000000        0        0    273.18215 
     100    4.4321662 64000000        0        0    273.18215 
     110    5.0654208 64000000        0        0    273.18215 
     120    5.6991704 64000000        0        0    273.18215 
     130     6.332811 64000000        0        0    273.18215 
Loop time of 6.33284 on 16 procs for 100 steps with 64000000 particles
Performance: 15.791 timesteps/s, 1.011 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 5.7779     | 5.8923     | 5.9472     |   1.8 | 93.04
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0          | 0          | 0          |   0.0 |  0.00
Comm    | 0.16547    | 0.19018    | 0.20098    |   1.9 |  3.00
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.17944    | 0.18032    | 0.18291    |   0.2 |  2.85
MPI Sync| 0.01563    | 0.070015   | 0.18182    |  15.9 |  1.11
Other   |            | 3.484e-05  |            |       |  0.00

Particle moves    = 6400000000 (6.4B)
Cells touched     = 8943795099 (8.94B)
Particle comms    = 22357523 (22.4M)
Boundary collides = 13858341 (13.9M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 6.31628e+07
Particle-moves/step: 6.4e+07
Cell-touches/particle/step: 1.39747
Particle comm iterations/step: 1
Particle fraction communicated: 0.00349336
Particle fraction colliding with boundary: 0.00216537
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 4e+06 ave 4.00391e+06 max 3.99659e+06 min
Histogram: 2 1 1 3 2 1 4 1 0 1
Cells:      400000 ave 400000 max 400000 min
Histogram: 16 0 0 0 0 0 0 0 0 0
GhostCell: 26523 ave 30664 max 22382 min
Histogram: 8 0 0 0 0 0 0 0 0 8
EmptyCell: 0 ave 0 max 0 min
Histogram: 16 0 0 0 0 0 0 0 0 0
