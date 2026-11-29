SPARTA (24 Sep 2025)
KOKKOS mode is enabled (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/KOKKOS/kokkos.cpp:50)
  requested 0 GPU(s) per node
  requested 8 thread(s) per MPI task
Running on 32 MPI task(s)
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
  CPU time = 0.00469705 secs
  create/ghost percent = 88.7625 11.2375

balance_grid        rcb part
Balance grid migrated 775000 cells
  CPU time = 0.0367708 secs
  reassign/sort/migrate/ghost percent = 37.8649 0.141447 27.5746 34.4191

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

create_particles    air n $n
create_particles    air n 8000000
Created 8000000 particles
  CPU time = 0.0657569 secs

variable            statsevery index 10
stats		    ${statsevery}
stats		    10
compute             temp temp
stats_style	    step cpu np nattempt ncoll c_temp

# equilibrate with large timestep to unsort particles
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
       0            0  8000000        0        0    273.11727 
      10  0.095101529  8000000        0        0    273.11727 
      20   0.18674874  8000000        0        0    273.11727 
      30     0.276756  8000000        0        0    273.11727 
Loop time of 0.276783 on 32 procs for 30 steps with 8000000 particles
Performance: 108.388 timesteps/s, 867.105 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.1732     | 0.17926    | 0.18955    |   0.9 | 64.77
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0          | 0          | 0          |   0.0 |  0.00
Comm    | 0.063713   | 0.075132   | 0.080043   |   1.5 | 27.14
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.0015062  | 0.0015159  | 0.0015315  |   0.0 |  0.55
MPI Sync| 0.010945   | 0.0208     | 0.036786   |   4.3 |  7.51
Other   |            | 7.146e-05  |            |       |  0.03

Particle moves    = 240000000 (240M)
Cells touched     = 1196913496 (1.2B)
Particle comms    = 22617333 (22.6M)
Boundary collides = 10390088 (10.4M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.7097e+07
Particle-moves/step: 8e+06
Cell-touches/particle/step: 4.98714
Particle comm iterations/step: 3.03333
Particle fraction communicated: 0.0942389
Particle fraction colliding with boundary: 0.043292
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 250000 ave 251343 max 248621 min
Histogram: 1 1 5 2 5 6 8 2 1 1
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
      30            0  8000000        0        0    273.11727 
      40  0.020052103  8000000        0        0    273.11727 
      50  0.037911817  8000000        0        0    273.11727 
      60  0.055293487  8000000        0        0    273.11727 
      70  0.072778756  8000000        0        0    273.11727 
      80  0.090125418  8000000        0        0    273.11727 
      90   0.10739468  8000000        0        0    273.11727 
     100   0.12472039  8000000        0        0    273.11727 
     110   0.14214617  8000000        0        0    273.11727 
     120   0.15961027  8000000        0        0    273.11727 
     130   0.17828296  8000000        0        0    273.11727 
Loop time of 0.178304 on 32 procs for 100 steps with 8000000 particles
Performance: 560.841 timesteps/s, 4.487 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.12249    | 0.1303     | 0.13801    |   1.0 | 73.08
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0          | 0          | 0          |   0.0 |  0.00
Comm    | 0.023881   | 0.029678   | 0.032431   |   1.3 | 16.64
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.0039781  | 0.0042322  | 0.0048209  |   0.3 |  2.37
MPI Sync| 0.0047184  | 0.014082   | 0.024959   |   4.2 |  7.90
Other   |            | 8.765e-06  |            |       |  0.00

Particle moves    = 800000000 (800M)
Cells touched     = 1116214338 (1.12B)
Particle comms    = 7702820 (7.7M)
Boundary collides = 3461526 (3.46M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 1.4021e+08
Particle-moves/step: 8e+06
Cell-touches/particle/step: 1.39527
Particle comm iterations/step: 1
Particle fraction communicated: 0.00962853
Particle fraction colliding with boundary: 0.00432691
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 250000 ave 251244 max 249027 min
Histogram: 4 5 3 1 3 6 5 1 3 1
Cells:      25000 ave 25000 max 25000 min
Histogram: 32 0 0 0 0 0 0 0 0 0
GhostCell: 4695.84 ave 7928 max 2716 min
Histogram: 4 4 4 4 5 5 2 2 1 1
EmptyCell: 0 ave 0 max 0 min
Histogram: 32 0 0 0 0 0 0 0 0 0
