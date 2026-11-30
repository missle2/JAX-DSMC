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
variable            lx equal 40*1.0e-5
variable            ly equal $y*1.0e-5
variable            ly equal 50*1.0e-5
variable            lz equal $z*1.0e-5
variable            lz equal 50*1.0e-5

variable            n equal 10*$x*$y*$z
variable            n equal 10*40*$y*$z
variable            n equal 10*40*50*$z
variable            n equal 10*40*50*50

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
create_box  	    0 0.0004 0 ${ly} 0 ${lz}
create_box  	    0 0.0004 0 0.0005 0 ${lz}
create_box  	    0 0.0004 0 0.0005 0 0.0005
Created orthogonal box = (0 0 0) to (0.0004 0.0005 0.0005)
create_grid 	    $x $y $z
create_grid 	    40 $y $z
create_grid 	    40 50 $z
create_grid 	    40 50 50
WARNING: Could not acquire nearby ghost cells b/c grid partition is not clumped (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/grid.cpp:486)
Created 100000 child grid cells
  CPU time = 0.00144622 secs
  create/ghost percent = 74.184 25.816

balance_grid        rcb part
Balance grid migrated 96544 cells
  CPU time = 0.0150325 secs
  reassign/sort/migrate/ghost percent = 63.0252 0.0803791 18.5792 18.3153

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

collide		    vss air ar.vss

create_particles    air n $n
create_particles    air n 1000000
Created 1000000 particles
  CPU time = 0.00660373 secs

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
  particles (ave,min,max) = 3.125 3.125 3.125
  grid      (ave,min,max) = 1.51379 1.51379 1.51379
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 4.63879 4.63879 4.63879
Step CPU Np Natt Ncoll c_temp 
       0            0  1000000        0        0    272.93738 
      30   0.12483063  1000000  1003081   705954    272.93738 
Loop time of 0.12485 on 32 procs for 30 steps with 1000000 particles
Performance: 240.288 timesteps/s, 240.288 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.043555   | 0.045591   | 0.047331   |   0.4 | 36.52
Coll    | 0.031441   | 0.031855   | 0.032299   |   0.1 | 25.51
Sort    | 0.006933   | 0.00721    | 0.0075706  |   0.2 |  5.77
Comm    | 0.025676   | 0.031411   | 0.033749   |   1.0 | 25.16
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 7.6729e-05 | 0.0002458  | 0.00030964 |   0.0 |  0.20
MPI Sync| 0.0051216  | 0.0083797  | 0.01348    |   2.3 |  6.71
Other   |            | 0.0001571  |            |       |  0.13

Particle moves    = 30000000 (30M)
Cells touched     = 149061383 (149M)
Particle comms    = 5765686 (5.77M)
Boundary collides = 2597871 (2.6M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 29051273 (29.1M)
Collide occurs    = 21087168 (21.1M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 7.50899e+06
Particle-moves/step: 1e+06
Cell-touches/particle/step: 4.96871
Particle comm iterations/step: 3
Particle fraction communicated: 0.19219
Particle fraction colliding with boundary: 0.0865957
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.968376
Collisions/particle/step: 0.702906
Reactions/particle/step: 0

Particles: 31250 ave 31547 max 30952 min
Histogram: 4 2 4 3 3 4 2 3 3 4
Cells:      3125 ave 3125 max 3125 min
Histogram: 32 0 0 0 0 0 0 0 0 0
GhostCell: 1443.81 ave 1600 max 991 min
Histogram: 2 0 0 0 12 0 0 0 0 18
EmptyCell: 0 ave 0 max 0 min
Histogram: 32 0 0 0 0 0 0 0 0 0
timestep 	    7.00E-9
run                 ${steps}
run                 100
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 3.125 3.125 3.125
  grid      (ave,min,max) = 1.51379 1.51379 1.51379
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 4.63879 4.63879 4.63879
Step CPU Np Natt Ncoll c_temp 
      30            0  1000000  1003081   705954    272.93738 
     100  0.061205505  1000000    95765    70405    272.93738 
     130  0.086617289  1000000    97116    70732    272.93738 
Loop time of 0.0866337 on 32 procs for 100 steps with 1000000 particles
Performance: 1154.285 timesteps/s, 1.154 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.030599   | 0.031788   | 0.032842   |   0.3 | 36.69
Coll    | 0.014566   | 0.014862   | 0.015292   |   0.1 | 17.16
Sort    | 0.01896    | 0.020037   | 0.020974   |   0.4 | 23.13
Comm    | 0.011303   | 0.01432    | 0.015855   |   0.8 | 16.53
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.00016028 | 0.00021596 | 0.00028051 |   0.0 |  0.25
MPI Sync| 0.0030466  | 0.0054024  | 0.0087876  |   1.8 |  6.24
Other   |            | 8.427e-06  |            |       |  0.01

Particle moves    = 100000000 (100M)
Cells touched     = 139084231 (139M)
Particle comms    = 2552972 (2.55M)
Boundary collides = 864394 (0.864M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 9365444 (9.37M)
Collide occurs    = 7016300 (7.02M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 3.60714e+07
Particle-moves/step: 1e+06
Cell-touches/particle/step: 1.39084
Particle comm iterations/step: 1
Particle fraction communicated: 0.0255297
Particle fraction colliding with boundary: 0.00864394
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0936544
Collisions/particle/step: 0.070163
Reactions/particle/step: 0

Particles: 31250 ave 31531 max 30795 min
Histogram: 1 0 1 4 3 5 7 4 4 3
Cells:      3125 ave 3125 max 3125 min
Histogram: 32 0 0 0 0 0 0 0 0 0
GhostCell: 1443.81 ave 1600 max 991 min
Histogram: 2 0 0 0 12 0 0 0 0 18
EmptyCell: 0 ave 0 max 0 min
Histogram: 32 0 0 0 0 0 0 0 0 0
