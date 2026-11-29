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
global              particle/reorder 10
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
  CPU time = 0.0593416 secs
  create/ghost percent = 90.4464 9.55358

balance_grid        rcb part
Balance grid migrated 6000000 cells
  CPU time = 0.262061 secs
  reassign/sort/migrate/ghost percent = 23.9091 0.69639 22.7337 52.6608

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

create_particles    air n $n
create_particles    air n 64000000
Created 64000000 particles
  CPU time = 1.40005 secs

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
  grid      (ave,min,max) = 77.0763 76.5763 77.5763
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 476.251 475.751 476.751
Step CPU Np Natt Ncoll c_temp 
       0            0 64000000        0        0    273.17817 
      30   0.51087911 64000000        0        0    273.17817 
Loop time of 0.51097 on 16 procs for 30 steps with 64000000 particles
Performance: 58.712 timesteps/s, 3.758 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.21501    | 0.21997    | 0.22589    |   0.6 | 43.05
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0.0086509  | 0.010688   | 0.023787   |   4.1 |  2.09
Comm    | 0.16831    | 0.18684    | 0.211      |   2.9 | 36.56
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.032431   | 0.032443   | 0.03246    |   0.0 |  6.35
MPI Sync| 0.026796   | 0.061013   | 0.086471   |   6.4 | 11.94
Other   |            | 1.768e-05  |            |       |  0.00

Particle moves    = 1920000000 (1.92B)
Cells touched     = 9575209495 (9.58B)
Particle comms    = 66579276 (66.6M)
Boundary collides = 41561122 (41.6M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.34847e+08
Particle-moves/step: 6.4e+07
Cell-touches/particle/step: 4.98709
Particle comm iterations/step: 3
Particle fraction communicated: 0.0346767
Particle fraction colliding with boundary: 0.0216464
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 4e+06 ave 4.00316e+06 max 3.99599e+06 min
Histogram: 2 0 1 1 2 3 2 1 3 1
Cells:      400000 ave 400000 max 400000 min
Histogram: 16 0 0 0 0 0 0 0 0 0
GhostCell: 26523 ave 30664 max 22382 min
Histogram: 8 0 0 0 0 0 0 0 0 8
EmptyCell: 0 ave 0 max 0 min
Histogram: 16 0 0 0 0 0 0 0 0 0
timestep 	    7.00E-9
run                 ${steps}
run                 1000
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 399.174 399.174 399.174
  grid      (ave,min,max) = 77.0763 76.5763 77.5763
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 476.251 475.751 476.751
Step CPU Np Natt Ncoll c_temp 
      30            0 64000000        0        0    273.17817 
     100   0.26700161 64000000        0        0    273.17817 
     200   0.62364973 64000000        0        0    273.17817 
     300   0.98016545 64000000        0        0    273.17817 
     400    1.3380356 64000000        0        0    273.17817 
     500    1.6982966 64000000        0        0    273.17817 
     600    2.0581677 64000000        0        0    273.17817 
     700    2.4129924 64000000        0        0    273.17817 
     800    2.7733589 64000000        0        0    273.17817 
     900    3.1287712 64000000        0        0    273.17817 
    1000    3.4846204 64000000        0        0    273.17817 
    1030    3.6188829 64000000        0        0    273.17817 
Loop time of 3.61897 on 16 procs for 1000 steps with 64000000 particles
Performance: 276.322 timesteps/s, 17.685 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 1.8916     | 1.9053     | 1.9313     |   0.8 | 52.65
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0.21542    | 0.21644    | 0.21718    |   0.1 |  5.98
Comm    | 0.85375    | 0.99674    | 1.0399     |   4.2 | 27.54
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.37898    | 0.37959    | 0.38107    |   0.1 | 10.49
MPI Sync| 0.075671   | 0.12074    | 0.27569    |  13.1 |  3.34
Other   |            | 0.0001034  |            |       |  0.00

Particle moves    = 64000000000 (64B)
Cells touched     = 89437829584 (89.4B)
Particle comms    = 223560398 (224M)
Boundary collides = 138543013 (139M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 1.10529e+09
Particle-moves/step: 6.4e+07
Cell-touches/particle/step: 1.39747
Particle comm iterations/step: 1
Particle fraction communicated: 0.00349313
Particle fraction colliding with boundary: 0.00216473
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 4e+06 ave 4.00198e+06 max 3.99673e+06 min
Histogram: 1 1 0 2 1 2 1 4 0 4
Cells:      400000 ave 400000 max 400000 min
Histogram: 16 0 0 0 0 0 0 0 0 0
GhostCell: 26523 ave 30664 max 22382 min
Histogram: 8 0 0 0 0 0 0 0 0 8
EmptyCell: 0 ave 0 max 0 min
Histogram: 16 0 0 0 0 0 0 0 0 0
