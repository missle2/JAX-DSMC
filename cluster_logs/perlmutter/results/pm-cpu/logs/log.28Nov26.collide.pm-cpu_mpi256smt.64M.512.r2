SPARTA (24 Sep 2025)
Running on 512 MPI task(s)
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
  CPU time = 0.0161398 secs
  create/ghost percent = 55.6682 44.3318

balance_grid        rcb part
Balance grid migrated 6385250 cells
  CPU time = 0.19815 secs
  reassign/sort/migrate/ghost percent = 40.594 0.663369 42.069 16.6736

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

collide		    vss air ar.vss

create_particles    air n $n
create_particles    air n 64000000
Created 64000000 particles
  CPU time = 0.0512587 secs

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
  particles (ave,min,max) = 12.5 12.5 12.5
  grid      (ave,min,max) = 3.3468 2.95129 3.88879
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 15.8468 15.4513 16.3888
Step CPU Np Natt Ncoll c_temp 
       0            0 64000000        0        0    273.14198 
      10    1.1820597 64000000 61643223 45087585    273.14198 
      20    2.3230142 64000000 63342183 45165206    273.14198 
      30    3.4699545 64000000 64210328 45192056    273.14198 
Loop time of 3.47003 on 512 procs for 30 steps with 64000000 particles
Performance: 8.645 timesteps/s, 553.309 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.99039    | 1.0861     | 1.1629     |   3.1 | 31.30
Coll    | 1.0514     | 1.075      | 1.1617     |   1.0 | 30.98
Sort    | 0.29191    | 0.3016     | 0.30884    |   0.5 |  8.69
Comm    | 0.59118    | 0.70413    | 0.75049    |   3.0 | 20.29
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.019085   | 0.045063   | 0.050013   |   1.5 |  1.30
MPI Sync| 0.15042    | 0.25814    | 0.4378     |   9.4 |  7.44
Other   |            | 1.916e-05  |            |       |  0.00

Particle moves    = 1920000000 (1.92B)
Cells touched     = 9655970582 (9.66B)
Particle comms    = 279542274 (280M)
Boundary collides = 41554390 (41.6M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 1859085530 (1.86B)
Collide occurs    = 1349780951 (1.35B)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 1.08068e+06
Particle-moves/step: 6.4e+07
Cell-touches/particle/step: 5.02915
Particle comm iterations/step: 3.56667
Particle fraction communicated: 0.145595
Particle fraction colliding with boundary: 0.0216429
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.968274
Collisions/particle/step: 0.703011
Reactions/particle/step: 0

Particles: 125000 ave 126080 max 123965 min
Histogram: 5 18 43 78 122 117 81 31 15 2
Cells:      12500 ave 12500 max 12500 min
Histogram: 512 0 0 0 0 0 0 0 0 0
GhostCell: 3720.25 ave 5532 max 1696 min
Histogram: 4 32 24 76 112 52 136 16 48 12
EmptyCell: 0 ave 0 max 0 min
Histogram: 512 0 0 0 0 0 0 0 0 0
timestep 	    7.00E-9
run                 ${steps}
run                 100
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 12.5 12.5 12.5
  grid      (ave,min,max) = 3.3468 2.95129 3.88879
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 15.8468 15.4513 16.3888
Step CPU Np Natt Ncoll c_temp 
      30            0 64000000 64210328 45192056    273.14198 
      40   0.45203325 64000000  5779516  4510526    273.14198 
      50   0.91699236 64000000  5874730  4512354    273.14198 
      60    1.3712385 64000000  5953418  4516068    273.14198 
      70    1.8303578 64000000  6014581  4516620    273.14198 
      80     2.281805 64000000  6062244  4516779    273.14198 
      90    2.7445743 64000000  6105281  4518481    273.14198 
     100     3.195531 64000000  6141976  4520954    273.14198 
     110    3.6507257 64000000  6173019  4520361    273.14198 
     120    4.1097857 64000000  6200328  4519799    273.14198 
     130    4.5623032 64000000  6224173  4521415    273.14198 
Loop time of 4.56238 on 512 procs for 100 steps with 64000000 particles
Performance: 21.918 timesteps/s, 1.403 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 2.1195     | 2.2457     | 2.3158     |   2.3 | 49.22
Coll    | 0.69709    | 0.73216    | 0.7649     |   1.3 | 16.05
Sort    | 0.96106    | 0.98459    | 1.0107     |   0.9 | 21.58
Comm    | 0.27066    | 0.31064    | 0.34237    |   2.3 |  6.81
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.084137   | 0.10341    | 0.11032    |   1.0 |  2.27
MPI Sync| 0.10239    | 0.18583    | 0.33221    |   9.2 |  4.07
Other   |            | 7.269e-05  |            |       |  0.00

Particle moves    = 6400000000 (6.4B)
Cells touched     = 8943628383 (8.94B)
Particle comms    = 96484300 (96.5M)
Boundary collides = 13856900 (13.9M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 599612322 (600M)
Collide occurs    = 449140105 (449M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.7398e+06
Particle-moves/step: 6.4e+07
Cell-touches/particle/step: 1.39744
Particle comm iterations/step: 1
Particle fraction communicated: 0.0150757
Particle fraction colliding with boundary: 0.00216514
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0936894
Collisions/particle/step: 0.0701781
Reactions/particle/step: 0

Particles: 125000 ave 125927 max 123709 min
Histogram: 3 7 15 38 82 133 110 82 34 8
Cells:      12500 ave 12500 max 12500 min
Histogram: 512 0 0 0 0 0 0 0 0 0
GhostCell: 3720.25 ave 5532 max 1696 min
Histogram: 4 32 24 76 112 52 136 16 48 12
EmptyCell: 0 ave 0 max 0 min
Histogram: 512 0 0 0 0 0 0 0 0 0
