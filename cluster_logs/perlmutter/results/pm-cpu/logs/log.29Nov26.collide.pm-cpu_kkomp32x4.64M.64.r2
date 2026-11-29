SPARTA (24 Sep 2025)
KOKKOS mode is enabled (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/KOKKOS/kokkos.cpp:50)
  requested 0 GPU(s) per node
  requested 4 thread(s) per MPI task
Running on 64 MPI task(s)
package kokkos
# SPARTA bench/in.collide, unchanged except: the seed and the timed (last) run's length are
# index variables with the original values as defaults (-v seed N, -v steps N), as SPARTA's
# own *.gpu.steps decks parametrise the run length.  `-v reorder N` sets global particle/reorder
# (default 0: off, SPARTA's default).  `-v statsevery N` sets the stats period (default: the
# deck's).  GPU runs use SPARTA's own GPU protocol (bench/in.*.gpu.steps of sparta.github.io:
# stats 100, particle/reorder 10 for collide and sphere) -- see bench/matrix.py GPU_PROTOCOL.
# advect particles via VSS collisional flow on a uniform grid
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
  CPU time = 0.0163751 secs
  create/ghost percent = 86.1868 13.8132

balance_grid        rcb part
Balance grid migrated 6300000 cells
  CPU time = 0.155463 secs
  reassign/sort/migrate/ghost percent = 26.8619 0.730345 36.2674 36.1404

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

collide		    vss air ar.vss

create_particles    air n $n
create_particles    air n 64000000
Created 64000000 particles
  CPU time = 0.439342 secs

variable            statsevery index 10
stats		    ${statsevery}
stats		    10
compute             temp temp
stats_style	    step cpu np nattempt ncoll c_temp

# first equilibrate with large timestep to unsort particles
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
       0            0 64000000        0        0    273.12096 
      10    1.3323333 64000000 61642607 45083416    273.12096 
      20    2.6750378 64000000 63336649 45168070    273.12096 
      30    4.0058414 64000000 64198503 45192463    273.12096 
Loop time of 4.0059 on 64 procs for 30 steps with 64000000 particles
Performance: 7.489 timesteps/s, 479.293 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 1.4922     | 1.554      | 1.7007     |   2.6 | 38.79
Coll    | 1.3965     | 1.4086     | 1.4234     |   0.5 | 35.16
Sort    | 0.35428    | 0.36       | 0.36817    |   0.5 |  8.99
Comm    | 0.31218    | 0.39891    | 0.44732    |   4.0 |  9.96
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.021343   | 0.031933   | 0.034721   |   1.2 |  0.80
MPI Sync| 0.080688   | 0.25229    | 0.37733    |   9.5 |  6.30
Other   |            | 0.0001655  |            |       |  0.00

Particle moves    = 1920000000 (1.92B)
Cells touched     = 9596163622 (9.6B)
Particle comms    = 122570055 (123M)
Boundary collides = 41556256 (41.6M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 1859021018 (1.86B)
Collide occurs    = 1349739234 (1.35B)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 7.48896e+06
Particle-moves/step: 6.4e+07
Cell-touches/particle/step: 4.998
Particle comm iterations/step: 3.03333
Particle fraction communicated: 0.0638386
Particle fraction colliding with boundary: 0.0216439
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.96824
Collisions/particle/step: 0.702989
Reactions/particle/step: 0

Particles: 1e+06 ave 1.0022e+06 max 997698 min
Histogram: 4 0 3 12 10 12 12 6 4 1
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
      30            0 64000000 64198503 45192463    273.12096 
      40   0.48154677 64000000  5779440  4512875    273.12096 
      50   0.94701778 64000000  5873680  4512521    273.12096 
      60    1.4105409 64000000  5951077  4515935    273.12096 
      70    1.8806808 64000000  6012232  4515111    273.12096 
      80    2.3554342 64000000  6064308  4518788    273.12096 
      90    2.8301597 64000000  6105340  4517890    273.12096 
     100     3.309146 64000000  6142086  4520084    273.12096 
     110    3.7805632 64000000  6171399  4519457    273.12096 
     120    4.2519988 64000000  6199896  4520203    273.12096 
     130    4.7236131 64000000  6223542  4519889    273.12096 
Loop time of 4.72366 on 64 procs for 100 steps with 64000000 particles
Performance: 21.170 timesteps/s, 1.355 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 2.0559     | 2.2005     | 2.2735     |   3.6 | 46.59
Coll    | 0.76609    | 0.78219    | 0.79933    |   0.8 | 16.56
Sort    | 1.1668     | 1.1914     | 1.214      |   0.9 | 25.22
Comm    | 0.13034    | 0.16497    | 0.19512    |   3.5 |  3.49
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.098434   | 0.109      | 0.11462    |   0.9 |  2.31
MPI Sync| 0.18431    | 0.27553    | 0.45574    |  12.5 |  5.83
Other   |            | 4.779e-05  |            |       |  0.00

Particle moves    = 6400000000 (6.4B)
Cells touched     = 8943538957 (8.94B)
Particle comms    = 41454491 (41.5M)
Boundary collides = 13853641 (13.9M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 599593635 (600M)
Collide occurs    = 449120022 (449M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.117e+07
Particle-moves/step: 6.4e+07
Cell-touches/particle/step: 1.39743
Particle comm iterations/step: 1
Particle fraction communicated: 0.00647726
Particle fraction colliding with boundary: 0.00216463
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0936865
Collisions/particle/step: 0.070175
Reactions/particle/step: 0

Particles: 1e+06 ave 1.00188e+06 max 997688 min
Histogram: 2 3 2 8 14 10 7 6 8 4
Cells:      100000 ave 100000 max 100000 min
Histogram: 64 0 0 0 0 0 0 0 0 0
GhostCell: 12057.6 ave 18976 max 6641 min
Histogram: 8 16 0 8 4 8 4 4 8 4
EmptyCell: 0 ave 0 max 0 min
Histogram: 64 0 0 0 0 0 0 0 0 0
