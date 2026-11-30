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
  CPU time = 0.00790256 secs
  create/ghost percent = 93.3028 6.69722

balance_grid        rcb part
Balance grid migrated 750000 cells
  CPU time = 0.0514765 secs
  reassign/sort/migrate/ghost percent = 32.8728 0.153554 28.3262 38.6475

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

create_particles    air n $n
create_particles    air n 8000000
Created 8000000 particles
  CPU time = 0.142845 secs

variable            statsevery index 10
stats		    ${statsevery}
stats		    100
compute             temp temp
stats_style	    step cpu np nattempt ncoll c_temp

# equilibrate with large timestep to unsort particles
# then benchmark with normal timestep

timestep 	    7.00E-8
run                 30
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 49.0373 49.0373 49.0373
  grid      (ave,min,max) = 10.4318 10.1388 11.0763
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 59.469 59.1761 60.1136
Step CPU Np Natt Ncoll c_temp 
       0            0  8000000        0        0    273.06725 
      30   0.49994316  8000000        0        0    273.06725 
Loop time of 0.499964 on 16 procs for 30 steps with 8000000 particles
Performance: 60.004 timesteps/s, 480.034 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.33972    | 0.34725    | 0.35362    |   0.7 | 69.46
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0          | 0          | 0          |   0.0 |  0.00
Comm    | 0.098652   | 0.12761    | 0.14184    |   2.7 | 25.52
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.0020317  | 0.0020344  | 0.0020372  |   0.0 |  0.41
MPI Sync| 0.0068876  | 0.022966   | 0.056259   |   7.3 |  4.59
Other   |            | 9.574e-05  |            |       |  0.02

Particle moves    = 240000000 (240M)
Cells touched     = 1194809783 (1.19B)
Particle comms    = 16512409 (16.5M)
Boundary collides = 10391242 (10.4M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 3.00022e+07
Particle-moves/step: 8e+06
Cell-touches/particle/step: 4.97837
Particle comm iterations/step: 3
Particle fraction communicated: 0.0688017
Particle fraction colliding with boundary: 0.0432968
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 500000 ave 501797 max 498245 min
Histogram: 2 0 1 1 4 3 3 1 0 1
Cells:      50000 ave 50000 max 50000 min
Histogram: 16 0 0 0 0 0 0 0 0 0
GhostCell: 6351.81 ave 9976 max 4366 min
Histogram: 4 0 4 3 0 0 3 1 0 1
EmptyCell: 0 ave 0 max 0 min
Histogram: 16 0 0 0 0 0 0 0 0 0
timestep 	    7.00E-9
run                 ${steps}
run                 100
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 49.0373 49.0373 49.0373
  grid      (ave,min,max) = 10.4318 10.1388 11.0763
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 59.469 59.1761 60.1136
Step CPU Np Natt Ncoll c_temp 
      30            0  8000000        0        0    273.06725 
     100   0.24323931  8000000        0        0    273.06725 
     130   0.34729513  8000000        0        0    273.06725 
Loop time of 0.347332 on 16 procs for 100 steps with 8000000 particles
Performance: 287.909 timesteps/s, 2.303 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.2773     | 0.2829     | 0.2892     |   0.7 | 81.45
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0          | 0          | 0          |   0.0 |  0.00
Comm    | 0.038264   | 0.045183   | 0.048911   |   1.3 | 13.01
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.0042518  | 0.0043417  | 0.0044731  |   0.1 |  1.25
MPI Sync| 0.0071754  | 0.014887   | 0.02728    |   4.2 |  4.29
Other   |            | 1.768e-05  |            |       |  0.01

Particle moves    = 800000000 (800M)
Cells touched     = 1116180594 (1.12B)
Particle comms    = 5584348 (5.58M)
Boundary collides = 3460446 (3.46M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 1.43954e+08
Particle-moves/step: 8e+06
Cell-touches/particle/step: 1.39523
Particle comm iterations/step: 1
Particle fraction communicated: 0.00698044
Particle fraction colliding with boundary: 0.00432556
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 500000 ave 501337 max 498388 min
Histogram: 1 1 2 1 1 1 4 2 2 1
Cells:      50000 ave 50000 max 50000 min
Histogram: 16 0 0 0 0 0 0 0 0 0
GhostCell: 6351.81 ave 9976 max 4366 min
Histogram: 4 0 4 3 0 0 3 1 0 1
EmptyCell: 0 ave 0 max 0 min
Histogram: 16 0 0 0 0 0 0 0 0 0
