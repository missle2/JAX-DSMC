SPARTA (24 Sep 2025)
KOKKOS mode is enabled (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/KOKKOS/kokkos.cpp:50)
  requested 0 GPU(s) per node
  requested 4 thread(s) per MPI task
Running on 128 MPI task(s)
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
  CPU time = 0.00892935 secs
  create/ghost percent = 86.8861 13.1139

balance_grid        rcb part
Balance grid migrated 6340000 cells
  CPU time = 0.112405 secs
  reassign/sort/migrate/ghost percent = 28.1812 0.474908 38.03 33.3138

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

collide		    vss air ar.vss

create_particles    air n $n
create_particles    air n 64000000
Created 64000000 particles
  CPU time = 0.211307 secs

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
  particles (ave,min,max) = 49.0373 49.0373 49.0373
  grid      (ave,min,max) = 10.7833 10.1388 11.0763
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 59.8206 59.1761 60.1136
Step CPU Np Natt Ncoll c_temp 
       0            0 64000000        0        0    273.15918 
      10   0.67349288 64000000 61644938 45080231    273.15918 
      20    1.3391354 64000000 63344619 45183103    273.15918 
      30    1.9979095 64000000 64204877 45193905    273.15918 
Loop time of 1.998 on 128 procs for 30 steps with 64000000 particles
Performance: 15.015 timesteps/s, 960.960 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.70944    | 0.73436    | 0.75628    |   1.2 | 36.75
Coll    | 0.68218    | 0.69053    | 0.70825    |   0.4 | 34.56
Sort    | 0.17485    | 0.17922    | 0.18482    |   0.5 |  8.97
Comm    | 0.21996    | 0.27053    | 0.29005    |   2.3 | 13.54
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.011083   | 0.015642   | 0.01717    |   0.8 |  0.78
MPI Sync| 0.060748   | 0.10754    | 0.17561    |   6.0 |  5.38
Other   |            | 0.0001787  |            |       |  0.01

Particle moves    = 1920000000 (1.92B)
Cells touched     = 9615418491 (9.62B)
Particle comms    = 171982329 (172M)
Boundary collides = 41552716 (41.6M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 1859068078 (1.86B)
Collide occurs    = 1349785368 (1.35B)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 7.5075e+06
Particle-moves/step: 6.4e+07
Cell-touches/particle/step: 5.00803
Particle comm iterations/step: 3.03333
Particle fraction communicated: 0.0895741
Particle fraction colliding with boundary: 0.021642
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.968265
Collisions/particle/step: 0.703013
Reactions/particle/step: 0

Particles: 500000 ave 501978 max 497804 min
Histogram: 1 3 10 19 22 27 27 11 5 3
Cells:      50000 ave 50000 max 50000 min
Histogram: 128 0 0 0 0 0 0 0 0 0
GhostCell: 8606.03 ave 14064 max 4366 min
Histogram: 8 4 28 18 24 6 20 12 6 2
EmptyCell: 0 ave 0 max 0 min
Histogram: 128 0 0 0 0 0 0 0 0 0
timestep 	    7.00E-9
run                 ${steps}
run                 100
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 49.0373 49.0373 49.0373
  grid      (ave,min,max) = 10.7833 10.1388 11.0763
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 59.8206 59.1761 60.1136
Step CPU Np Natt Ncoll c_temp 
      30            0 64000000 64204877 45193905    273.15918 
      40   0.22178272 64000000  5780368  4513236    273.15918 
      50   0.45933655 64000000  5871749  4511757    273.15918 
      60   0.69365043 64000000  5952635  4515591    273.15918 
      70   0.91898154 64000000  6014577  4515266    273.15918 
      80    1.1424297 64000000  6062968  4519878    273.15918 
      90    1.3724787 64000000  6108172  4518621    273.15918 
     100    1.5993975 64000000  6141353  4518268    273.15918 
     110     1.828117 64000000  6174066  4521417    273.15918 
     120    2.0585892 64000000  6200908  4521050    273.15918 
     130    2.2814851 64000000  6224182  4519767    273.15918 
Loop time of 2.28156 on 128 procs for 100 steps with 64000000 particles
Performance: 43.830 timesteps/s, 2.805 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.97777    | 1.0139     | 1.0427     |   1.3 | 44.44
Coll    | 0.34574    | 0.35335    | 0.36149    |   0.6 | 15.49
Sort    | 0.58963    | 0.60129    | 0.61282    |   0.7 | 26.35
Comm    | 0.085571   | 0.10397    | 0.11535    |   1.6 |  4.56
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.053598   | 0.061431   | 0.064525   |   0.8 |  2.69
MPI Sync| 0.1099     | 0.1476     | 0.19181    |   4.1 |  6.47
Other   |            | 3.493e-05  |            |       |  0.00

Particle moves    = 6400000000 (6.4B)
Cells touched     = 8943704089 (8.94B)
Particle comms    = 58454550 (58.5M)
Boundary collides = 13848219 (13.8M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 599627995 (600M)
Collide occurs    = 449124708 (449M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.19148e+07
Particle-moves/step: 6.4e+07
Cell-touches/particle/step: 1.39745
Particle comm iterations/step: 1
Particle fraction communicated: 0.00913352
Particle fraction colliding with boundary: 0.00216378
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0936919
Collisions/particle/step: 0.0701757
Reactions/particle/step: 0

Particles: 500000 ave 501423 max 498424 min
Histogram: 1 6 14 16 22 20 24 9 12 4
Cells:      50000 ave 50000 max 50000 min
Histogram: 128 0 0 0 0 0 0 0 0 0
GhostCell: 8606.03 ave 14064 max 4366 min
Histogram: 8 4 28 18 24 6 20 12 6 2
EmptyCell: 0 ave 0 max 0 min
Histogram: 128 0 0 0 0 0 0 0 0 0
