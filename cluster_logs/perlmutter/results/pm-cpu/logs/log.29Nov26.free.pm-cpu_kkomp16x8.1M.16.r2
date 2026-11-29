SPARTA (24 Sep 2025)
KOKKOS mode is enabled (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/KOKKOS/kokkos.cpp:50)
  requested 0 GPU(s) per node
  requested 8 thread(s) per MPI task
Running on 16 MPI task(s)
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
  CPU time = 0.00132877 secs
  create/ghost percent = 80.8429 19.1571

balance_grid        rcb part
Balance grid migrated 93988 cells
  CPU time = 0.01401 secs
  reassign/sort/migrate/ghost percent = 56.597 0.119722 20.6266 22.6567

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

create_particles    air n $n
create_particles    air n 1000000
Created 1000000 particles
  CPU time = 0.013489 secs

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
  particles (ave,min,max) = 6.25 6.25 6.25
  grid      (ave,min,max) = 1.51379 1.51379 1.51379
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 7.76379 7.76379 7.76379
Step CPU Np Natt Ncoll c_temp 
       0            0  1000000        0        0    273.03816 
      10  0.031304797  1000000        0        0    273.03816 
      20  0.060533479  1000000        0        0    273.03816 
      30  0.089445317  1000000        0        0    273.03816 
Loop time of 0.089454 on 16 procs for 30 steps with 1000000 particles
Performance: 335.368 timesteps/s, 335.368 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.046726   | 0.048683   | 0.050769   |   0.7 | 54.42
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0          | 0          | 0          |   0.0 |  0.00
Comm    | 0.023195   | 0.032733   | 0.03737    |   1.9 | 36.59
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.00039164 | 0.00039781 | 0.00040563 |   0.0 |  0.44
MPI Sync| 0.0017389  | 0.0075673  | 0.018575   |   4.4 |  8.46
Other   |            | 7.265e-05  |            |       |  0.08

Particle moves    = 30000000 (30M)
Cells touched     = 148773318 (149M)
Particle comms    = 4203209 (4.2M)
Boundary collides = 2597026 (2.6M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.09605e+07
Particle-moves/step: 1e+06
Cell-touches/particle/step: 4.95911
Particle comm iterations/step: 3
Particle fraction communicated: 0.140107
Particle fraction colliding with boundary: 0.0865675
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 62500 ave 62869 max 62211 min
Histogram: 2 1 2 2 3 2 2 0 1 1
Cells:      6250 ave 6250 max 6250 min
Histogram: 16 0 0 0 0 0 0 0 0 0
GhostCell: 1735.25 ave 1940 max 1394 min
Histogram: 6 0 0 0 0 0 0 0 0 10
EmptyCell: 0 ave 0 max 0 min
Histogram: 16 0 0 0 0 0 0 0 0 0
timestep 	    7.00E-9
run                 ${steps}
run                 100
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 6.25 6.25 6.25
  grid      (ave,min,max) = 1.51379 1.51379 1.51379
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 7.76379 7.76379 7.76379
Step CPU Np Natt Ncoll c_temp 
      30            0  1000000        0        0    273.03816 
      40  0.005938494  1000000        0        0    273.03816 
      50  0.011807785  1000000        0        0    273.03816 
      60  0.017744586  1000000        0        0    273.03816 
      70  0.023682248  1000000        0        0    273.03816 
      80   0.02973818  1000000        0        0    273.03816 
      90  0.035724407  1000000        0        0    273.03816 
     100  0.041513992  1000000        0        0    273.03816 
     110  0.047145491  1000000        0        0    273.03816 
     120  0.052739929  1000000        0        0    273.03816 
     130     0.058414  1000000        0        0    273.03816 
Loop time of 0.0584213 on 16 procs for 100 steps with 1000000 particles
Performance: 1711.703 timesteps/s, 1.712 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.036615   | 0.038523   | 0.040037   |   0.5 | 65.94
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0          | 0          | 0          |   0.0 |  0.00
Comm    | 0.012707   | 0.014927   | 0.016389   |   0.9 | 25.55
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.001281   | 0.001438   | 0.0016652  |   0.3 |  2.46
MPI Sync| 0.0016744  | 0.0035267  | 0.0060446  |   2.4 |  6.04
Other   |            | 7.137e-06  |            |       |  0.01

Particle moves    = 100000000 (100M)
Cells touched     = 139093470 (139M)
Particle comms    = 1829637 (1.83M)
Boundary collides = 865765 (0.866M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 1.06981e+08
Particle-moves/step: 1e+06
Cell-touches/particle/step: 1.39093
Particle comm iterations/step: 1
Particle fraction communicated: 0.0182964
Particle fraction colliding with boundary: 0.00865765
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 62500 ave 62782 max 62150 min
Histogram: 1 1 1 0 1 6 3 0 0 3
Cells:      6250 ave 6250 max 6250 min
Histogram: 16 0 0 0 0 0 0 0 0 0
GhostCell: 1735.25 ave 1940 max 1394 min
Histogram: 6 0 0 0 0 0 0 0 0 10
EmptyCell: 0 ave 0 max 0 min
Histogram: 16 0 0 0 0 0 0 0 0 0
