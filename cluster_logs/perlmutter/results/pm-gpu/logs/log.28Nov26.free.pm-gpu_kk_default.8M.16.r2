SPARTA (24 Sep 2025)
KOKKOS mode is enabled (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/KOKKOS/kokkos.cpp:50)
  requested 4 GPU(s) per node
  requested 1 thread(s) per MPI task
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
  CPU time = 0.00786601 secs
  create/ghost percent = 88.7306 11.2694

balance_grid        rcb part
Balance grid migrated 750000 cells
  CPU time = 0.0408013 secs
  reassign/sort/migrate/ghost percent = 32.0449 0.271374 23.5368 44.1469

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

create_particles    air n $n
create_particles    air n 8000000
Created 8000000 particles
  CPU time = 0.189252 secs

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
  particles (ave,min,max) = 49.0373 49.0373 49.0373
  grid      (ave,min,max) = 10.8888 10.5763 11.5763
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 59.9261 59.6136 60.6136
Step CPU Np Natt Ncoll c_temp 
       0            0  8000000        0        0    273.06211 
      30   0.19964362  8000000        0        0    273.06211 
Loop time of 0.199743 on 16 procs for 30 steps with 8000000 particles
Performance: 150.193 timesteps/s, 1.202 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.047484   | 0.049128   | 0.050711   |   0.4 | 24.60
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0.0021401  | 0.0023181  | 0.0024759  |   0.2 |  1.16
Comm    | 0.093354   | 0.11349    | 0.12778    |   4.3 | 56.82
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.0042537  | 0.0042677  | 0.0042822  |   0.0 |  2.14
MPI Sync| 0.015385   | 0.030526   | 0.051279   |   8.5 | 15.28
Other   |            | 9.665e-06  |            |       |  0.00

Particle moves    = 240000000 (240M)
Cells touched     = 1194810682 (1.19B)
Particle comms    = 16513173 (16.5M)
Boundary collides = 10387066 (10.4M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 7.50964e+07
Particle-moves/step: 8e+06
Cell-touches/particle/step: 4.97838
Particle comm iterations/step: 3
Particle fraction communicated: 0.0688049
Particle fraction colliding with boundary: 0.0432794
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 500000 ave 501100 max 498619 min
Histogram: 1 2 0 2 0 3 2 3 2 1
Cells:      50000 ave 50000 max 50000 min
Histogram: 16 0 0 0 0 0 0 0 0 0
GhostCell: 6351.81 ave 9976 max 4366 min
Histogram: 4 0 4 3 0 0 3 1 0 1
EmptyCell: 0 ave 0 max 0 min
Histogram: 16 0 0 0 0 0 0 0 0 0
timestep 	    7.00E-9
run                 ${steps}
run                 1000
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 49.0373 49.0373 49.0373
  grid      (ave,min,max) = 10.8888 10.5763 11.5763
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 59.9261 59.6136 60.6136
Step CPU Np Natt Ncoll c_temp 
      30            0  8000000        0        0    273.06211 
     100  0.085847563  8000000        0        0    273.06211 
     200   0.20341763  8000000        0        0    273.06211 
     300   0.32052237  8000000        0        0    273.06211 
     400   0.43815124  8000000        0        0    273.06211 
     500   0.55544211  8000000        0        0    273.06211 
     600   0.67450595  8000000        0        0    273.06211 
     700   0.79532077  8000000        0        0    273.06211 
     800   0.91519733  8000000        0        0    273.06211 
     900    1.0342356  8000000        0        0    273.06211 
    1000    1.1517535  8000000        0        0    273.06211 
    1030    1.1898833  8000000        0        0    273.06211 
Loop time of 1.18997 on 16 procs for 1000 steps with 8000000 particles
Performance: 840.358 timesteps/s, 6.723 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.29984    | 0.3035     | 0.30714    |   0.4 | 25.50
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0.032016   | 0.032278   | 0.032521   |   0.1 |  2.71
Comm    | 0.583      | 0.69485    | 0.73172    |   4.2 | 58.39
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.045831   | 0.046254   | 0.047557   |   0.2 |  3.89
MPI Sync| 0.074785   | 0.11298    | 0.22642    |  10.6 |  9.49
Other   |            | 0.0001043  |            |       |  0.01

Particle moves    = 8000000000 (8B)
Cells touched     = 11161774508 (11.2B)
Particle comms    = 55823585 (55.8M)
Boundary collides = 34629528 (34.6M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 4.20179e+08
Particle-moves/step: 8e+06
Cell-touches/particle/step: 1.39522
Particle comm iterations/step: 1
Particle fraction communicated: 0.00697795
Particle fraction colliding with boundary: 0.00432869
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 500000 ave 501984 max 498342 min
Histogram: 1 1 1 3 5 2 2 0 0 1
Cells:      50000 ave 50000 max 50000 min
Histogram: 16 0 0 0 0 0 0 0 0 0
GhostCell: 6351.81 ave 9976 max 4366 min
Histogram: 4 0 4 3 0 0 3 1 0 1
EmptyCell: 0 ave 0 max 0 min
Histogram: 16 0 0 0 0 0 0 0 0 0
