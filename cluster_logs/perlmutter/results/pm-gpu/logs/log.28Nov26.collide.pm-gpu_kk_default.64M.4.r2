SPARTA (24 Sep 2025)
KOKKOS mode is enabled (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/KOKKOS/kokkos.cpp:50)
  requested 4 GPU(s) per node
  requested 1 thread(s) per MPI task
Running on 4 MPI task(s)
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
  CPU time = 0.329674 secs
  create/ghost percent = 60.6541 39.3459

balance_grid        rcb part
Balance grid migrated 4800000 cells
  CPU time = 0.677288 secs
  reassign/sort/migrate/ghost percent = 23.3171 1.04877 28.6757 46.9584

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

collide		    vss air ar.vss

create_particles    air n $n
create_particles    air n 64000000
Created 64000000 particles
  CPU time = 5.80214 secs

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
  particles (ave,min,max) = 1667.45 1667.45 1667.45
  grid      (ave,min,max) = 298.076 298.076 298.076
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 1965.53 1965.53 1965.53
Step CPU Np Natt Ncoll c_temp 
       0            0 64000000        0        0    273.13881 
      30    1.5735261 64000000 64210230 45203748    273.13881 
Loop time of 1.57362 on 4 procs for 30 steps with 64000000 particles
Performance: 19.064 timesteps/s, 1.220 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.79437    | 0.79589    | 0.7974     |   0.1 | 50.58
Coll    | 0.31278    | 0.31296    | 0.3132     |   0.0 | 19.89
Sort    | 0.079304   | 0.079469   | 0.079661   |   0.0 |  5.05
Comm    | 0.22073    | 0.22273    | 0.22402    |   0.3 | 14.15
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.15277    | 0.1528     | 0.15286    |   0.0 |  9.71
MPI Sync| 0.0080134  | 0.0097415  | 0.011167   |   1.2 |  0.62
Other   |            | 2.228e-05  |            |       |  0.00

Particle moves    = 1920000000 (1.92B)
Cells touched     = 9561491510 (9.56B)
Particle comms    = 25508835 (25.5M)
Boundary collides = 41566173 (41.6M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 1859066365 (1.86B)
Collide occurs    = 1349750456 (1.35B)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 3.05029e+08
Particle-moves/step: 6.4e+07
Cell-touches/particle/step: 4.97994
Particle comm iterations/step: 3
Particle fraction communicated: 0.0132859
Particle fraction colliding with boundary: 0.021649
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.968264
Collisions/particle/step: 0.702995
Reactions/particle/step: 0

Particles: 1.6e+07 ave 1.60036e+07 max 1.5997e+07 min
Histogram: 1 0 1 0 0 1 0 0 0 1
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
      30            0 64000000 64210230 45203748    273.13881 
     100    1.0409793 64000000  6142508  4520512    273.13881 
     200    2.4367414 64000000  6338817  4523656    273.13881 
     300    3.8347034 64000000  6431579  4523434    273.13881 
     400    5.2201622 64000000  6490183  4524979    273.13881 
     500    6.6058777 64000000  6531039  4521415    273.13881 
     600     8.009606 64000000  6567391  4524329    273.13881 
     700    9.4092834 64000000  6593660  4523025    273.13881 
     800    10.809974 64000000  6616720  4523537    273.13881 
     900     12.19803 64000000  6638718  4523829    273.13881 
    1000     13.59822 64000000  6652442  4523158    273.13881 
    1030    14.113792 64000000  6661148  4524078    273.13881 
Loop time of 14.1139 on 4 procs for 1000 steps with 64000000 particles
Performance: 70.852 timesteps/s, 4.535 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 7.2239     | 7.2318     | 7.2405     |   0.2 | 51.24
Coll    | 2.0785     | 2.1163     | 2.1866     |   3.0 | 14.99
Sort    | 2.1336     | 2.1366     | 2.1424     |   0.2 | 15.14
Comm    | 0.8915     | 0.8984     | 0.90626    |   0.7 |  6.37
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 1.6439     | 1.6448     | 1.6453     |   0.0 | 11.65
MPI Sync| 0.025477   | 0.085963   | 0.12349    |  12.9 |  0.61
Other   |            | 7.027e-05  |            |       |  0.00

Particle moves    = 64000000000 (64B)
Cells touched     = 89436620543 (89.4B)
Particle comms    = 85223070 (85.2M)
Boundary collides = 138542972 (139M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 6476970420 (6.48B)
Collide occurs    = 4519928615 (4.52B)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 1.13364e+09
Particle-moves/step: 6.4e+07
Cell-touches/particle/step: 1.39745
Particle comm iterations/step: 1
Particle fraction communicated: 0.00133161
Particle fraction colliding with boundary: 0.00216473
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.101203
Collisions/particle/step: 0.0706239
Reactions/particle/step: 0

Particles: 1.6e+07 ave 1.60061e+07 max 1.59941e+07 min
Histogram: 1 0 0 0 2 0 0 0 0 1
Cells:      1.6e+06 ave 1.6e+06 max 1.6e+06 min
Histogram: 4 0 0 0 0 0 0 0 0 0
GhostCell: 32160 ave 32160 max 32160 min
Histogram: 4 0 0 0 0 0 0 0 0 0
EmptyCell: 0 ave 0 max 0 min
Histogram: 4 0 0 0 0 0 0 0 0 0
