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
variable            lx equal 80*1.0e-5
variable            ly equal $y*1.0e-5
variable            ly equal 100*1.0e-5
variable            lz equal $z*1.0e-5
variable            lz equal 100*1.0e-5

variable            n equal 10*$x*$y*$z
variable            n equal 10*80*$y*$z
variable            n equal 10*80*100*$z
variable            n equal 10*80*100*100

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
create_box  	    0 0.0008 0 ${ly} 0 ${lz}
create_box  	    0 0.0008 0 0.001 0 ${lz}
create_box  	    0 0.0008 0 0.001 0 0.001
Created orthogonal box = (0 0 0) to (0.0008 0.001 0.001)
create_grid 	    $x $y $z
create_grid 	    80 $y $z
create_grid 	    80 100 $z
create_grid 	    80 100 100
WARNING: Could not acquire nearby ghost cells b/c grid partition is not clumped (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/grid.cpp:486)
Created 800000 child grid cells
  CPU time = 0.00506847 secs
  create/ghost percent = 86.0189 13.9811

balance_grid        rcb part
Balance grid migrated 775000 cells
  CPU time = 0.037434 secs
  reassign/sort/migrate/ghost percent = 37.4184 0.199081 26.6212 35.7613

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

collide		    vss air ar.vss

create_particles    air n $n
create_particles    air n 8000000
Created 8000000 particles
  CPU time = 0.0918867 secs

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
  particles (ave,min,max) = 25.164 25.164 25.164
  grid      (ave,min,max) = 5.85559 5.82629 6.76379
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 31.0196 30.9903 31.9278
Step CPU Np Natt Ncoll c_temp 
       0            0  8000000        0        0     273.1247 
      10   0.31195028  8000000  7706084  5637478     273.1247 
      20   0.61578191  8000000  7915354  5644369     273.1247 
      30   0.92183061  8000000  8026480  5650019     273.1247 
Loop time of 0.92188 on 32 procs for 30 steps with 8000000 particles
Performance: 32.542 timesteps/s, 260.338 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.34737    | 0.35782    | 0.36747    |   0.8 | 38.81
Coll    | 0.31404    | 0.31928    | 0.32489    |   0.6 | 34.63
Sort    | 0.078291   | 0.08082    | 0.083944   |   0.5 |  8.77
Comm    | 0.10212    | 0.12261    | 0.13278    |   1.7 | 13.30
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.0034341  | 0.0049945  | 0.006441   |   1.1 |  0.54
MPI Sync| 0.020626   | 0.0362     | 0.054552   |   4.6 |  3.93
Other   |            | 0.0001532  |            |       |  0.02

Particle moves    = 240000000 (240M)
Cells touched     = 1196922715 (1.2B)
Particle comms    = 22621413 (22.6M)
Boundary collides = 10388711 (10.4M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 232371251 (232M)
Collide occurs    = 168709067 (169M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 8.13555e+06
Particle-moves/step: 8e+06
Cell-touches/particle/step: 4.98718
Particle comm iterations/step: 3
Particle fraction communicated: 0.0942559
Particle fraction colliding with boundary: 0.0432863
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.968214
Collisions/particle/step: 0.702954
Reactions/particle/step: 0

Particles: 250000 ave 251109 max 248909 min
Histogram: 1 4 3 4 4 4 5 3 1 3
Cells:      25000 ave 25000 max 25000 min
Histogram: 32 0 0 0 0 0 0 0 0 0
GhostCell: 4695.84 ave 7928 max 2716 min
Histogram: 4 4 4 4 5 5 2 2 1 1
EmptyCell: 0 ave 0 max 0 min
Histogram: 32 0 0 0 0 0 0 0 0 0
timestep 	    7.00E-9
run                 ${steps}
run                 100
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 25.164 25.164 25.164
  grid      (ave,min,max) = 5.85559 5.82629 6.76379
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 31.0196 30.9903 31.9278
Step CPU Np Natt Ncoll c_temp 
      30            0  8000000  8026480  5650019     273.1247 
      40  0.079572542  8000000   722134   563566     273.1247 
      50   0.15848063  8000000   733964   563211     273.1247 
      60   0.23767597  8000000   743850   564425     273.1247 
      70   0.32095751  8000000   751926   564292     273.1247 
      80   0.40027918  8000000   757731   564345     273.1247 
      90   0.48265937  8000000   763905   565530     273.1247 
     100   0.56181126  8000000   767789   564771     273.1247 
     110   0.64103421  8000000   771138   565262     273.1247 
     120   0.72532887  8000000   775167   564655     273.1247 
     130   0.81060529  8000000   778369   565529     273.1247 
Loop time of 0.810636 on 32 procs for 100 steps with 8000000 particles
Performance: 123.360 timesteps/s, 986.880 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.32765    | 0.33725    | 0.34794    |   1.0 | 41.60
Coll    | 0.1626     | 0.16471    | 0.16743    |   0.3 | 20.32
Sort    | 0.20396    | 0.20736    | 0.21056    |   0.3 | 25.58
Comm    | 0.038314   | 0.047286   | 0.050371   |   1.3 |  5.83
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.014952   | 0.015948   | 0.016679   |   0.4 |  1.97
MPI Sync| 0.020648   | 0.038057   | 0.053892   |   4.1 |  4.69
Other   |            | 2.448e-05  |            |       |  0.00

Particle moves    = 800000000 (800M)
Cells touched     = 1116232148 (1.12B)
Particle comms    = 7703943 (7.7M)
Boundary collides = 3461323 (3.46M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 74953468 (75M)
Collide occurs    = 56135200 (56.1M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 3.084e+07
Particle-moves/step: 8e+06
Cell-touches/particle/step: 1.39529
Particle comm iterations/step: 1
Particle fraction communicated: 0.00962993
Particle fraction colliding with boundary: 0.00432665
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0936918
Collisions/particle/step: 0.070169
Reactions/particle/step: 0

Particles: 250000 ave 251149 max 248957 min
Histogram: 3 2 1 8 5 3 2 3 4 1
Cells:      25000 ave 25000 max 25000 min
Histogram: 32 0 0 0 0 0 0 0 0 0
GhostCell: 4695.84 ave 7928 max 2716 min
Histogram: 4 4 4 4 5 5 2 2 1 1
EmptyCell: 0 ave 0 max 0 min
Histogram: 32 0 0 0 0 0 0 0 0 0
