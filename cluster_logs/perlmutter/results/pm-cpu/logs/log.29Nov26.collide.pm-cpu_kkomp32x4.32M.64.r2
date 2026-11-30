SPARTA (24 Sep 2025)
KOKKOS mode is enabled (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/KOKKOS/kokkos.cpp:50)
  requested 0 GPU(s) per node
  requested 4 thread(s) per MPI task
Running on 64 MPI task(s)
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
variable            lx equal 125*1.0e-5
variable            ly equal $y*1.0e-5
variable            ly equal 160*1.0e-5
variable            lz equal $z*1.0e-5
variable            lz equal 160*1.0e-5

variable            n equal 10*$x*$y*$z
variable            n equal 10*125*$y*$z
variable            n equal 10*125*160*$z
variable            n equal 10*125*160*160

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
create_box  	    0 0.00125 0 ${ly} 0 ${lz}
create_box  	    0 0.00125 0 0.0016 0 ${lz}
create_box  	    0 0.00125 0 0.0016 0 0.0016
Created orthogonal box = (0 0 0) to (0.00125 0.0016 0.0016)
create_grid 	    $x $y $z
create_grid 	    125 $y $z
create_grid 	    125 160 $z
create_grid 	    125 160 160
WARNING: Could not acquire nearby ghost cells b/c grid partition is not clumped (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/grid.cpp:486)
Created 3200000 child grid cells
  CPU time = 0.00851851 secs
  create/ghost percent = 86.1324 13.8676

balance_grid        rcb part
Balance grid migrated 3150800 cells
  CPU time = 0.0870223 secs
  reassign/sort/migrate/ghost percent = 34.0621 0.59278 29.0816 36.2636

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

collide		    vss air ar.vss

create_particles    air n $n
create_particles    air n 32000000
Created 32000000 particles
  CPU time = 0.208313 secs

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
  particles (ave,min,max) = 49.0373 49.0373 49.0373
  grid      (ave,min,max) = 10.9884 10.1388 12.0138
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 60.0257 59.1761 61.0511
Step CPU Np Natt Ncoll c_temp 
       0            0 32000000        0        0    273.13538 
      30    1.9419256 32000000 32104723 22599909    273.13538 
Loop time of 1.94199 on 64 procs for 30 steps with 32000000 particles
Performance: 15.448 timesteps/s, 494.339 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.71499    | 0.73648    | 0.75864    |   1.1 | 37.92
Coll    | 0.6835     | 0.69014    | 0.69767    |   0.4 | 35.54
Sort    | 0.17464    | 0.18062    | 0.18548    |   0.4 |  9.30
Comm    | 0.20965    | 0.24618    | 0.26274    |   2.1 | 12.68
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.0012098  | 0.0050714  | 0.005642   |   1.1 |  0.26
MPI Sync| 0.048496   | 0.083322   | 0.12749    |   5.5 |  4.29
Other   |            | 0.0001786  |            |       |  0.01

Particle moves    = 960000000 (960M)
Cells touched     = 4789526091 (4.79B)
Particle comms    = 78892002 (78.9M)
Boundary collides = 26218039 (26.2M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 929583698 (930M)
Collide occurs    = 674882238 (675M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 7.72404e+06
Particle-moves/step: 3.2e+07
Cell-touches/particle/step: 4.98909
Particle comm iterations/step: 3
Particle fraction communicated: 0.0821792
Particle fraction colliding with boundary: 0.0273105
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.968316
Collisions/particle/step: 0.703002
Reactions/particle/step: 0

Particles: 500000 ave 501695 max 498542 min
Histogram: 2 3 11 12 12 6 9 2 5 2
Cells:      50000 ave 50000 max 50000 min
Histogram: 64 0 0 0 0 0 0 0 0 0
GhostCell: 10779.3 ave 15824 max 5473 min
Histogram: 2 8 7 6 7 15 2 5 8 4
EmptyCell: 0 ave 0 max 0 min
Histogram: 64 0 0 0 0 0 0 0 0 0
timestep 	    7.00E-9
run                 ${steps}
run                 100
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 49.0373 49.0373 49.0373
  grid      (ave,min,max) = 10.9884 10.1388 12.0138
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 60.0257 59.1761 61.0511
Step CPU Np Natt Ncoll c_temp 
      30            0 32000000 32104723 22599909    273.13538 
     100    1.5535396 32000000  3070590  2259635    273.13538 
     130    2.2118454 32000000  3111855  2259711    273.13538 
Loop time of 2.2119 on 64 procs for 100 steps with 32000000 particles
Performance: 45.210 timesteps/s, 1.447 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.96312    | 1.0145     | 1.0596     |   1.9 | 45.87
Coll    | 0.34591    | 0.35302    | 0.36577    |   0.6 | 15.96
Sort    | 0.58307    | 0.60113    | 0.61601    |   1.0 | 27.18
Comm    | 0.088486   | 0.10523    | 0.11448    |   1.6 |  4.76
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.0095856  | 0.01036    | 0.011118   |   0.3 |  0.47
MPI Sync| 0.074477   | 0.12761    | 0.17489    |   6.2 |  5.77
Other   |            | 3.527e-05  |            |       |  0.00

Particle moves    = 3200000000 (3.2B)
Cells touched     = 4470012405 (4.47B)
Particle comms    = 30439374 (30.4M)
Boundary collides = 8737307 (8.74M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 299788089 (300M)
Collide occurs    = 224571688 (225M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.2605e+07
Particle-moves/step: 3.2e+07
Cell-touches/particle/step: 1.39688
Particle comm iterations/step: 1
Particle fraction communicated: 0.0095123
Particle fraction colliding with boundary: 0.00273041
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0936838
Collisions/particle/step: 0.0701787
Reactions/particle/step: 0

Particles: 500000 ave 501685 max 498077 min
Histogram: 1 0 5 10 13 14 9 6 5 1
Cells:      50000 ave 50000 max 50000 min
Histogram: 64 0 0 0 0 0 0 0 0 0
GhostCell: 10779.3 ave 15824 max 5473 min
Histogram: 2 8 7 6 7 15 2 5 8 4
EmptyCell: 0 ave 0 max 0 min
Histogram: 64 0 0 0 0 0 0 0 0 0
