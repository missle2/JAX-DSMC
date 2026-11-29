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
global              particle/reorder 10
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
  CPU time = 0.00458995 secs
  create/ghost percent = 90.61 9.38998

balance_grid        rcb part
Balance grid migrated 75000 cells
  CPU time = 0.0175282 secs
  reassign/sort/migrate/ghost percent = 32.7541 0.297178 37.2917 29.657

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

collide		    vss air ar.vss

create_particles    air n $n
create_particles    air n 1000000
Created 1000000 particles
  CPU time = 0.0826472 secs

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
  particles (ave,min,max) = 25.164 25.164 25.164
  grid      (ave,min,max) = 6.07629 6.07629 6.07629
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 31.2403 31.2403 31.2403
Step CPU Np Natt Ncoll c_temp 
       0            0  1000000        0        0    272.76367 
      30   0.10799151  1000000  1003159   705997    272.76367 
Loop time of 0.108094 on 4 procs for 30 steps with 1000000 particles
Performance: 277.537 timesteps/s, 277.537 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.037424   | 0.039229   | 0.041294   |   0.7 | 36.29
Coll    | 0.010486   | 0.010603   | 0.010718   |   0.1 |  9.81
Sort    | 0.0031249  | 0.0033054  | 0.0034554  |   0.2 |  3.06
Comm    | 0.042987   | 0.044151   | 0.044784   |   0.3 | 40.85
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.0027486  | 0.0027547  | 0.0027613  |   0.0 |  2.55
MPI Sync| 0.0053984  | 0.0080314  | 0.010702   |   2.2 |  7.43
Other   |            | 1.902e-05  |            |       |  0.02

Particle moves    = 30000000 (30M)
Cells touched     = 147880766 (148M)
Particle comms    = 1580901 (1.58M)
Boundary collides = 2595460 (2.6M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 29035293 (29M)
Collide occurs    = 21081736 (21.1M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 6.93843e+07
Particle-moves/step: 1e+06
Cell-touches/particle/step: 4.92936
Particle comm iterations/step: 3
Particle fraction communicated: 0.0526967
Particle fraction colliding with boundary: 0.0865153
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.967843
Collisions/particle/step: 0.702725
Reactions/particle/step: 0

Particles: 250000 ave 250457 max 249591 min
Histogram: 1 1 0 0 0 0 0 1 0 1
Cells:      25000 ave 25000 max 25000 min
Histogram: 4 0 0 0 0 0 0 0 0 0
GhostCell: 2040 ave 2040 max 2040 min
Histogram: 4 0 0 0 0 0 0 0 0 0
EmptyCell: 0 ave 0 max 0 min
Histogram: 4 0 0 0 0 0 0 0 0 0
timestep 	    7.00E-9
run                 ${steps}
run                 1000
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 25.164 25.164 25.164
  grid      (ave,min,max) = 6.07629 6.07629 6.07629
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 31.2403 31.2403 31.2403
Step CPU Np Natt Ncoll c_temp 
      30            0  1000000  1003159   705997    272.76367 
     100  0.060296569  1000000    95968    70251    272.76367 
     200   0.13963739  1000000    98815    70581    272.76367 
     300   0.21868422  1000000   100226    70455    272.76367 
     400   0.29687933  1000000   101187    70624    272.76367 
     500   0.37595103  1000000   101862    70483    272.76367 
     600   0.45563258  1000000   102830    70804    272.76367 
     700   0.53457075  1000000   102949    70783    272.76367 
     800   0.61274337  1000000   103617    70789    272.76367 
     900   0.69119598  1000000   103442    70599    272.76367 
    1000   0.76964324  1000000   104123    70831    272.76367 
    1030   0.79475001  1000000   104117    70716    272.76367 
Loop time of 0.794818 on 4 procs for 1000 steps with 1000000 particles
Performance: 1258.150 timesteps/s, 1.258 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.19258    | 0.19379    | 0.19488    |   0.2 | 24.38
Coll    | 0.11383    | 0.11475    | 0.11577    |   0.2 | 14.44
Sort    | 0.068523   | 0.069439   | 0.070626   |   0.3 |  8.74
Comm    | 0.3534     | 0.36049    | 0.36828    |   0.9 | 45.36
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.023461   | 0.023523   | 0.023582   |   0.0 |  2.96
MPI Sync| 0.026703   | 0.032701   | 0.040469   |   2.9 |  4.11
Other   |            | 0.0001165  |            |       |  0.01

Particle moves    = 1000000000 (1B)
Cells touched     = 1390680955 (1.39B)
Particle comms    = 5319046 (5.32M)
Boundary collides = 8650260 (8.65M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 101182592 (101M)
Collide occurs    = 70607633 (70.6M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 3.14538e+08
Particle-moves/step: 1e+06
Cell-touches/particle/step: 1.39068
Particle comm iterations/step: 1
Particle fraction communicated: 0.00531905
Particle fraction colliding with boundary: 0.00865026
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.101183
Collisions/particle/step: 0.0706076
Reactions/particle/step: 0

Particles: 250000 ave 250298 max 249759 min
Histogram: 1 0 0 1 1 0 0 0 0 1
Cells:      25000 ave 25000 max 25000 min
Histogram: 4 0 0 0 0 0 0 0 0 0
GhostCell: 2040 ave 2040 max 2040 min
Histogram: 4 0 0 0 0 0 0 0 0 0
EmptyCell: 0 ave 0 max 0 min
Histogram: 4 0 0 0 0 0 0 0 0 0
