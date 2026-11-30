SPARTA (24 Sep 2025)
KOKKOS mode is enabled (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/KOKKOS/kokkos.cpp:50)
  requested 0 GPU(s) per node
  requested 4 thread(s) per MPI task
Running on 32 MPI task(s)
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
  CPU time = 0.033141 secs
  create/ghost percent = 83.0825 16.9175

balance_grid        rcb part
Balance grid migrated 6200000 cells
  CPU time = 0.234663 secs
  reassign/sort/migrate/ghost percent = 23.0924 0.988922 36.2445 39.6742

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

collide		    vss air ar.vss

create_particles    air n $n
create_particles    air n 64000000
Created 64000000 particles
  CPU time = 0.934535 secs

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
  particles (ave,min,max) = 204.84 204.84 204.84
  grid      (ave,min,max) = 38.1232 37.8888 38.8263
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 242.963 242.729 243.666
Step CPU Np Natt Ncoll c_temp 
       0            0 64000000        0        0    273.14599 
      30    9.4065747 64000000 64206596 45191889    273.14599 
Loop time of 9.40663 on 32 procs for 30 steps with 64000000 particles
Performance: 3.189 timesteps/s, 204.111 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 4.6902     | 4.8347     | 4.9388     |   3.0 | 51.40
Coll    | 2.8164     | 2.8384     | 2.9131     |   1.1 | 30.17
Sort    | 0.81582    | 0.83043    | 0.8516     |   0.9 |  8.83
Comm    | 0.49356    | 0.57968    | 0.60957    |   3.2 |  6.16
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.014969   | 0.017583   | 0.01947    |   0.8 |  0.19
MPI Sync| 0.19147    | 0.30567    | 0.43838    |  12.4 |  3.25
Other   |            | 0.0001739  |            |       |  0.00

Particle moves    = 1920000000 (1.92B)
Cells touched     = 9585329813 (9.59B)
Particle comms    = 91591346 (91.6M)
Boundary collides = 41562465 (41.6M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 1859072688 (1.86B)
Collide occurs    = 1349701793 (1.35B)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 6.37848e+06
Particle-moves/step: 6.4e+07
Cell-touches/particle/step: 4.99236
Particle comm iterations/step: 3
Particle fraction communicated: 0.0477038
Particle fraction colliding with boundary: 0.0216471
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.968267
Collisions/particle/step: 0.70297
Reactions/particle/step: 0

Particles: 2e+06 ave 2.00235e+06 max 1.99599e+06 min
Histogram: 2 0 2 1 4 3 6 4 4 6
Cells:      200000 ave 200000 max 200000 min
Histogram: 32 0 0 0 0 0 0 0 0 0
GhostCell: 17484.5 ave 21728 max 13282 min
Histogram: 8 0 0 0 16 0 0 0 0 8
EmptyCell: 0 ave 0 max 0 min
Histogram: 32 0 0 0 0 0 0 0 0 0
timestep 	    7.00E-9
run                 ${steps}
run                 100
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 204.84 204.84 204.84
  grid      (ave,min,max) = 38.1232 37.8888 38.8263
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 242.963 242.729 243.666
Step CPU Np Natt Ncoll c_temp 
      30            0 64000000 64206596 45191889    273.14599 
     100    7.4918639 64000000  6142046  4519588    273.14599 
     130    10.706372 64000000  6222863  4519667    273.14599 
Loop time of 10.7064 on 32 procs for 100 steps with 64000000 particles
Performance: 9.340 timesteps/s, 597.772 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 5.5464     | 5.8296     | 6.0734     |   6.4 | 54.45
Coll    | 1.599      | 1.6206     | 1.6501     |   1.1 | 15.14
Sort    | 2.6112     | 2.6533     | 2.7269     |   2.0 | 24.78
Comm    | 0.16212    | 0.18929    | 0.20355    |   2.1 |  1.77
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.030124   | 0.035983   | 0.037853   |   0.8 |  0.34
MPI Sync| 0.096499   | 0.37754    | 0.68833    |  26.9 |  3.53
Other   |            | 4.856e-05  |            |       |  0.00

Particle moves    = 6400000000 (6.4B)
Cells touched     = 8943675720 (8.94B)
Particle comms    = 30854752 (30.9M)
Boundary collides = 13846244 (13.8M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 599594000 (600M)
Collide occurs    = 449111126 (449M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 1.86804e+07
Particle-moves/step: 6.4e+07
Cell-touches/particle/step: 1.39745
Particle comm iterations/step: 1
Particle fraction communicated: 0.00482106
Particle fraction colliding with boundary: 0.00216348
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0936866
Collisions/particle/step: 0.0701736
Reactions/particle/step: 0

Particles: 2e+06 ave 2.0032e+06 max 1.99645e+06 min
Histogram: 1 1 2 6 4 5 6 4 1 2
Cells:      200000 ave 200000 max 200000 min
Histogram: 32 0 0 0 0 0 0 0 0 0
GhostCell: 17484.5 ave 21728 max 13282 min
Histogram: 8 0 0 0 16 0 0 0 0 8
EmptyCell: 0 ave 0 max 0 min
Histogram: 32 0 0 0 0 0 0 0 0 0
