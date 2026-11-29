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
  CPU time = 0.0153497 secs
  create/ghost percent = 91.3235 8.67648

balance_grid        rcb part
Balance grid migrated 6300000 cells
  CPU time = 0.125341 secs
  reassign/sort/migrate/ghost percent = 28.4746 0.409891 30.6825 40.433

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

create_particles    air n $n
create_particles    air n 64000000
Created 64000000 particles
  CPU time = 0.292591 secs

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
  particles (ave,min,max) = 95.5595 95.5595 95.5595
  grid      (ave,min,max) = 19.9357 19.7013 20.6388
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 115.495 115.261 116.198
Step CPU Np Natt Ncoll c_temp 
       0            0 64000000        0        0    273.15803 
      10   0.38214698 64000000        0        0    273.15803 
      20   0.78227611 64000000        0        0    273.15803 
      30    1.1550904 64000000        0        0    273.15803 
Loop time of 1.15513 on 64 procs for 30 steps with 64000000 particles
Performance: 25.971 timesteps/s, 1.662 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.69042    | 0.71515    | 0.75879    |   1.7 | 61.91
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0          | 0          | 0          |   0.0 |  0.00
Comm    | 0.25319    | 0.3212     | 0.36091    |   3.7 | 27.81
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.015493   | 0.015517   | 0.015555   |   0.0 |  1.34
MPI Sync| 0.045521   | 0.10317    | 0.1899     |   9.3 |  8.93
Other   |            | 8.853e-05  |            |       |  0.01

Particle moves    = 1920000000 (1.92B)
Cells touched     = 9596876612 (9.6B)
Particle comms    = 122594875 (123M)
Boundary collides = 41558742 (41.6M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.5971e+07
Particle-moves/step: 6.4e+07
Cell-touches/particle/step: 4.99837
Particle comm iterations/step: 3.13333
Particle fraction communicated: 0.0638515
Particle fraction colliding with boundary: 0.0216452
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 1e+06 ave 1.0017e+06 max 998046 min
Histogram: 5 5 2 6 6 12 9 9 6 4
Cells:      100000 ave 100000 max 100000 min
Histogram: 64 0 0 0 0 0 0 0 0 0
GhostCell: 12057.6 ave 18976 max 6641 min
Histogram: 8 16 0 8 4 8 4 4 8 4
EmptyCell: 0 ave 0 max 0 min
Histogram: 64 0 0 0 0 0 0 0 0 0
timestep 	    7.00E-9
run                 ${steps}
run                 100
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 96.9033 95.5595 105.115
  grid      (ave,min,max) = 19.9357 19.7013 20.6388
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 116.839 115.261 125.754
Step CPU Np Natt Ncoll c_temp 
      30            0 64000000        0        0    273.15803 
      40   0.12452302 64000000        0        0    273.15803 
      50    0.2270784 64000000        0        0    273.15803 
      60   0.34751695 64000000        0        0    273.15803 
      70   0.46031695 64000000        0        0    273.15803 
      80   0.56330812 64000000        0        0    273.15803 
      90   0.68064302 64000000        0        0    273.15803 
     100   0.82905946 64000000        0        0    273.15803 
     110   0.93332761 64000000        0        0    273.15803 
     120    1.0380617 64000000        0        0    273.15803 
     130    1.1426152 64000000        0        0    273.15803 
Loop time of 1.14265 on 64 procs for 100 steps with 64000000 particles
Performance: 87.516 timesteps/s, 5.601 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.83511    | 0.84625    | 0.87946    |   0.8 | 74.06
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0          | 0          | 0          |   0.0 |  0.00
Comm    | 0.085236   | 0.13491    | 0.17725    |   5.9 | 11.81
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.045298   | 0.053301   | 0.061072   |   3.0 |  4.66
MPI Sync| 0.060871   | 0.10817    | 0.14976    |   5.5 |  9.47
Other   |            | 2.14e-05   |            |       |  0.00

Particle moves    = 6400000000 (6.4B)
Cells touched     = 8943714376 (8.94B)
Particle comms    = 41469321 (41.5M)
Boundary collides = 13851062 (13.9M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 8.75155e+07
Particle-moves/step: 6.4e+07
Cell-touches/particle/step: 1.39746
Particle comm iterations/step: 1
Particle fraction communicated: 0.00647958
Particle fraction colliding with boundary: 0.00216423
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 1e+06 ave 1.00208e+06 max 997574 min
Histogram: 2 0 4 9 12 14 11 4 5 3
Cells:      100000 ave 100000 max 100000 min
Histogram: 64 0 0 0 0 0 0 0 0 0
GhostCell: 12057.6 ave 18976 max 6641 min
Histogram: 8 16 0 8 4 8 4 4 8 4
EmptyCell: 0 ave 0 max 0 min
Histogram: 64 0 0 0 0 0 0 0 0 0
