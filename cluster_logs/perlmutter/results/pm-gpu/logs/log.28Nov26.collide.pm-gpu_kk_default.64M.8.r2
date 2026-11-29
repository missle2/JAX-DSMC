SPARTA (24 Sep 2025)
KOKKOS mode is enabled (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/KOKKOS/kokkos.cpp:50)
  requested 4 GPU(s) per node
  requested 1 thread(s) per MPI task
Running on 8 MPI task(s)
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
  CPU time = 0.125595 secs
  create/ghost percent = 80.3234 19.6766

balance_grid        rcb part
Balance grid migrated 5600000 cells
  CPU time = 0.430398 secs
  reassign/sort/migrate/ghost percent = 21.9091 0.824852 27.4576 49.8085

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

collide		    vss air ar.vss

create_particles    air n $n
create_particles    air n 64000000
Created 64000000 particles
  CPU time = 2.72531 secs

variable            statsevery index 10
stats		    ${statsevery}
stats		    100
compute             temp temp
stats_style	    step cpu np nattempt ncoll c_temp

# first equilibrate with large timestep to unsort particles
# then benchmark with normal timestep

timestep 	    7.00E-8
run                 30
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 777.878 777.878 777.878
  grid      (ave,min,max) = 152.076 152.076 152.076
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 929.954 929.954 929.954
Step CPU Np Natt Ncoll c_temp 
       0            0 64000000        0        0    273.11244 
      30   0.86243848 64000000 64206306 45198003    273.11244 
Loop time of 0.862577 on 8 procs for 30 steps with 64000000 particles
Performance: 34.780 timesteps/s, 2.226 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.39373    | 0.39555    | 0.39664    |   0.2 | 45.86
Coll    | 0.15999    | 0.16023    | 0.16045    |   0.0 | 18.58
Sort    | 0.041776   | 0.041956   | 0.042174   |   0.1 |  4.86
Comm    | 0.17784    | 0.18077    | 0.18592    |   0.6 | 20.96
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.061497   | 0.061583   | 0.061634   |   0.0 |  7.14
MPI Sync| 0.017485   | 0.022477   | 0.026067   |   1.8 |  2.61
Other   |            | 1.517e-05  |            |       |  0.00

Particle moves    = 1920000000 (1.92B)
Cells touched     = 9563288080 (9.56B)
Particle comms    = 41307374 (41.3M)
Boundary collides = 41555064 (41.6M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 1859036716 (1.86B)
Collide occurs    = 1349716712 (1.35B)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.78236e+08
Particle-moves/step: 6.4e+07
Cell-touches/particle/step: 4.98088
Particle comm iterations/step: 3
Particle fraction communicated: 0.0215143
Particle fraction colliding with boundary: 0.0216433
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.968248
Collisions/particle/step: 0.702977
Reactions/particle/step: 0

Particles: 8e+06 ave 8.00234e+06 max 7.99618e+06 min
Histogram: 1 0 1 1 0 1 0 0 0 4
Cells:      800000 ave 800000 max 800000 min
Histogram: 8 0 0 0 0 0 0 0 0 0
GhostCell: 36482 ave 36482 max 36482 min
Histogram: 8 0 0 0 0 0 0 0 0 0
EmptyCell: 0 ave 0 max 0 min
Histogram: 8 0 0 0 0 0 0 0 0 0
timestep 	    7.00E-9
run                 ${steps}
run                 1000
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 777.878 777.878 777.878
  grid      (ave,min,max) = 152.076 152.076 152.076
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 929.954 929.954 929.954
Step CPU Np Natt Ncoll c_temp 
      30            0 64000000 64206306 45198003    273.11244 
     100    0.5551351 64000000  6143156  4522927    273.11244 
     200    1.3037398 64000000  6337018  4522425    273.11244 
     300    2.0536781 64000000  6430481  4523573    273.11244 
     400    2.8069877 64000000  6489367  4522327    273.11244 
     500    3.5588645 64000000  6534538  4525198    273.11244 
     600    4.3095895 64000000  6565005  4523283    273.11244 
     700    5.0627508 64000000  6593277  4522584    273.11244 
     800    5.8163995 64000000  6616531  4524057    273.11244 
     900    6.5680178 64000000  6637792  4524776    273.11244 
    1000    7.3215699 64000000  6656839  4524123    273.11244 
    1030    7.5900599 64000000  6658977  4521310    273.11244 
Loop time of 7.5902 on 8 procs for 1000 steps with 64000000 particles
Performance: 131.749 timesteps/s, 8.432 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 3.6806     | 3.6943     | 3.7045     |   0.4 | 48.67
Coll    | 1.0838     | 1.1128     | 1.1574     |   2.5 | 14.66
Sort    | 1.0748     | 1.08       | 1.0854     |   0.4 | 14.23
Comm    | 0.91549    | 0.92227    | 0.93323    |   0.6 | 12.15
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.68668    | 0.68717    | 0.68756    |   0.0 |  9.05
MPI Sync| 0.043863   | 0.093458   | 0.12556    |  10.2 |  1.23
Other   |            | 8.481e-05  |            |       |  0.00

Particle moves    = 64000000000 (64B)
Cells touched     = 89435238075 (89.4B)
Particle comms    = 138409919 (138M)
Boundary collides = 138515397 (139M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 6476958781 (6.48B)
Collide occurs    = 4519886175 (4.52B)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 1.05399e+09
Particle-moves/step: 6.4e+07
Cell-touches/particle/step: 1.39743
Particle comm iterations/step: 1
Particle fraction communicated: 0.00216265
Particle fraction colliding with boundary: 0.0021643
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.101202
Collisions/particle/step: 0.0706232
Reactions/particle/step: 0

Particles: 8e+06 ave 8.00366e+06 max 7.99736e+06 min
Histogram: 2 1 0 1 2 0 0 0 0 2
Cells:      800000 ave 800000 max 800000 min
Histogram: 8 0 0 0 0 0 0 0 0 0
GhostCell: 36482 ave 36482 max 36482 min
Histogram: 8 0 0 0 0 0 0 0 0 0
EmptyCell: 0 ave 0 max 0 min
Histogram: 8 0 0 0 0 0 0 0 0 0
