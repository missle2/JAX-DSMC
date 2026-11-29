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
variable            lx equal 100*1.0e-5
variable            ly equal $y*1.0e-5
variable            ly equal 125*1.0e-5
variable            lz equal $z*1.0e-5
variable            lz equal 128*1.0e-5

variable            n equal 10*$x*$y*$z
variable            n equal 10*100*$y*$z
variable            n equal 10*100*125*$z
variable            n equal 10*100*125*128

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
create_box  	    0 0.001 0 ${ly} 0 ${lz}
create_box  	    0 0.001 0 0.00125 0 ${lz}
create_box  	    0 0.001 0 0.00125 0 0.00128
Created orthogonal box = (0 0 0) to (0.001 0.00125 0.00128)
create_grid 	    $x $y $z
create_grid 	    100 $y $z
create_grid 	    100 125 $z
create_grid 	    100 125 128
WARNING: Could not acquire nearby ghost cells b/c grid partition is not clumped (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/grid.cpp:486)
Created 1600000 child grid cells
  CPU time = 0.0566151 secs
  create/ghost percent = 90.3868 9.61319

balance_grid        rcb part
Balance grid migrated 1203200 cells
  CPU time = 0.197631 secs
  reassign/sort/migrate/ghost percent = 22.4756 0.897019 25.3551 51.2723

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

create_particles    air n $n
create_particles    air n 16000000
Created 16000000 particles
  CPU time = 1.41673 secs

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
  particles (ave,min,max) = 399.174 399.174 399.174
  grid      (ave,min,max) = 75.5763 75.5763 75.5763
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 474.751 474.751 474.751
Step CPU Np Natt Ncoll c_temp 
       0            0 16000000        0        0    273.20153 
      30   0.35382813 16000000        0        0    273.20153 
Loop time of 0.353868 on 4 procs for 30 steps with 16000000 particles
Performance: 84.777 timesteps/s, 1.356 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.21021    | 0.21099    | 0.21201    |   0.1 | 59.62
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0.008568   | 0.0086671  | 0.0087686  |   0.1 |  2.45
Comm    | 0.095886   | 0.096805   | 0.098005   |   0.2 | 27.36
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.031307   | 0.031313   | 0.03132    |   0.0 |  8.85
MPI Sync| 0.004596   | 0.0060739  | 0.0078068  |   1.6 |  1.72
Other   |            | 1.906e-05  |            |       |  0.01

Particle moves    = 480000000 (480M)
Cells touched     = 2385433848 (2.39B)
Particle comms    = 10514279 (10.5M)
Boundary collides = 16506493 (16.5M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 3.3911e+08
Particle-moves/step: 1.6e+07
Cell-touches/particle/step: 4.96965
Particle comm iterations/step: 3
Particle fraction communicated: 0.0219047
Particle fraction colliding with boundary: 0.0343885
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 4e+06 ave 4.00068e+06 max 3.9984e+06 min
Histogram: 1 0 0 0 0 0 0 0 1 2
Cells:      400000 ave 400000 max 400000 min
Histogram: 4 0 0 0 0 0 0 0 0 0
GhostCell: 16000 ave 16000 max 16000 min
Histogram: 4 0 0 0 0 0 0 0 0 0
EmptyCell: 0 ave 0 max 0 min
Histogram: 4 0 0 0 0 0 0 0 0 0
timestep 	    7.00E-9
run                 ${steps}
run                 1000
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 399.174 399.174 399.174
  grid      (ave,min,max) = 75.5763 75.5763 75.5763
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 474.751 474.751 474.751
Step CPU Np Natt Ncoll c_temp 
      30            0 16000000        0        0    273.20153 
     100   0.22734655 16000000        0        0    273.20153 
     200   0.52997349 16000000        0        0    273.20153 
     300   0.83303862 16000000        0        0    273.20153 
     400    1.1357789 16000000        0        0    273.20153 
     500    1.4381535 16000000        0        0    273.20153 
     600    1.7409886 16000000        0        0    273.20153 
     700    2.0449418 16000000        0        0    273.20153 
     800    2.3466724 16000000        0        0    273.20153 
     900    2.6507532 16000000        0        0    273.20153 
    1000    2.9528005 16000000        0        0    273.20153 
    1030    3.0660417 16000000        0        0    273.20153 
Loop time of 3.06609 on 4 procs for 1000 steps with 16000000 particles
Performance: 326.148 timesteps/s, 5.218 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 1.8865     | 1.8927     | 1.9006     |   0.4 | 61.73
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0.2133     | 0.21406    | 0.21473    |   0.1 |  6.98
Comm    | 0.56943    | 0.57593    | 0.58183    |   0.8 | 18.78
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.34867    | 0.34873    | 0.34876    |   0.0 | 11.37
MPI Sync| 0.026576   | 0.034619   | 0.047789   |   4.3 |  1.13
Other   |            | 9.538e-05  |            |       |  0.00

Particle moves    = 16000000000 (16B)
Cells touched     = 22339586415 (22.3B)
Particle comms    = 48310430 (48.3M)
Boundary collides = 55018874 (55M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 1.30459e+09
Particle-moves/step: 1.6e+07
Cell-touches/particle/step: 1.39622
Particle comm iterations/step: 1
Particle fraction communicated: 0.0030194
Particle fraction colliding with boundary: 0.00343868
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 4e+06 ave 4.00136e+06 max 3.99749e+06 min
Histogram: 1 0 0 0 0 0 1 0 0 2
Cells:      400000 ave 400000 max 400000 min
Histogram: 4 0 0 0 0 0 0 0 0 0
GhostCell: 16000 ave 16000 max 16000 min
Histogram: 4 0 0 0 0 0 0 0 0 0
EmptyCell: 0 ave 0 max 0 min
Histogram: 4 0 0 0 0 0 0 0 0 0
