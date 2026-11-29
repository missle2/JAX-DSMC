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
  CPU time = 0.353892 secs
  create/ghost percent = 62.3374 37.6626

balance_grid        rcb part
Balance grid migrated 4800000 cells
  CPU time = 0.704903 secs
  reassign/sort/migrate/ghost percent = 23.7497 1.00225 27.0068 48.2413

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

create_particles    air n $n
create_particles    air n 64000000
Created 64000000 particles
  CPU time = 5.75827 secs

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
  particles (ave,min,max) = 1667.45 1667.45 1667.45
  grid      (ave,min,max) = 298.076 298.076 298.076
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 1965.53 1965.53 1965.53
Step CPU Np Natt Ncoll c_temp 
       0            0 64000000        0        0    273.15334 
      30    1.2319717 64000000        0        0    273.15334 
Loop time of 1.23202 on 4 procs for 30 steps with 64000000 particles
Performance: 24.350 timesteps/s, 1.558 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.81962    | 0.82062    | 0.82247    |   0.1 | 66.61
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0.032282   | 0.0324     | 0.032472   |   0.0 |  2.63
Comm    | 0.2191     | 0.23211    | 0.23742    |   1.6 | 18.84
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.13455    | 0.13457    | 0.13458    |   0.0 | 10.92
MPI Sync| 0.007424   | 0.012305   | 0.023443   |   5.9 |  1.00
Other   |            | 1.293e-05  |            |       |  0.00

Particle moves    = 1920000000 (1.92B)
Cells touched     = 9561988055 (9.56B)
Particle comms    = 25512107 (25.5M)
Boundary collides = 41560535 (41.6M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 3.89605e+08
Particle-moves/step: 6.4e+07
Cell-touches/particle/step: 4.9802
Particle comm iterations/step: 3
Particle fraction communicated: 0.0132876
Particle fraction colliding with boundary: 0.0216461
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 1.6e+07 ave 1.60045e+07 max 1.59945e+07 min
Histogram: 1 0 0 0 0 1 1 0 0 1
Cells:      1.6e+06 ave 1.6e+06 max 1.6e+06 min
Histogram: 4 0 0 0 0 0 0 0 0 0
GhostCell: 32160 ave 32160 max 32160 min
Histogram: 4 0 0 0 0 0 0 0 0 0
EmptyCell: 0 ave 0 max 0 min
Histogram: 4 0 0 0 0 0 0 0 0 0
timestep 	    7.00E-9
run                 ${steps}
run                 1000
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 1667.45 1667.45 1667.45
  grid      (ave,min,max) = 298.076 298.076 298.076
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 1965.53 1965.53 1965.53
Step CPU Np Natt Ncoll c_temp 
      30            0 64000000        0        0    273.15334 
     100   0.78997382 64000000        0        0    273.15334 
     200    1.8312079 64000000        0        0    273.15334 
     300    2.8706454 64000000        0        0    273.15334 
     400    3.9081246 64000000        0        0    273.15334 
     500    4.9503922 64000000        0        0    273.15334 
     600    5.9924182 64000000        0        0    273.15334 
     700    7.0320581 64000000        0        0    273.15334 
     800     8.073222 64000000        0        0    273.15334 
     900    9.1097216 64000000        0        0    273.15334 
    1000    10.144707 64000000        0        0    273.15334 
    1030    10.549201 64000000        0        0    273.15334 
Loop time of 10.5492 on 4 procs for 1000 steps with 64000000 particles
Performance: 94.794 timesteps/s, 6.067 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 7.2619     | 7.269      | 7.2784     |   0.3 | 68.91
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0.86082    | 0.86327    | 0.86586    |   0.2 |  8.18
Comm    | 0.87634    | 0.88052    | 0.88577    |   0.4 |  8.35
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 1.4974     | 1.4977     | 1.4979     |   0.0 | 14.20
MPI Sync| 0.032021   | 0.038718   | 0.046657   |   3.1 |  0.37
Other   |            | 0.000107   |            |       |  0.00

Particle moves    = 64000000000 (64B)
Cells touched     = 89437225990 (89.4B)
Particle comms    = 85225445 (85.2M)
Boundary collides = 138532833 (139M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 1.5167e+09
Particle-moves/step: 6.4e+07
Cell-touches/particle/step: 1.39746
Particle comm iterations/step: 1
Particle fraction communicated: 0.00133165
Particle fraction colliding with boundary: 0.00216458
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 1.6e+07 ave 1.60044e+07 max 1.59962e+07 min
Histogram: 2 0 0 0 0 0 0 1 0 1
Cells:      1.6e+06 ave 1.6e+06 max 1.6e+06 min
Histogram: 4 0 0 0 0 0 0 0 0 0
GhostCell: 32160 ave 32160 max 32160 min
Histogram: 4 0 0 0 0 0 0 0 0 0
EmptyCell: 0 ave 0 max 0 min
Histogram: 4 0 0 0 0 0 0 0 0 0
