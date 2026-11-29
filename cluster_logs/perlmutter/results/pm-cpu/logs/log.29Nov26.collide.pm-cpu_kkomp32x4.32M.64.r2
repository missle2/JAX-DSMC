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
  CPU time = 0.00935843 secs
  create/ghost percent = 87.8519 12.1481

balance_grid        rcb part
Balance grid migrated 3150800 cells
  CPU time = 0.0873325 secs
  reassign/sort/migrate/ghost percent = 33.4474 0.586549 28.0792 37.8869

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

collide		    vss air ar.vss

create_particles    air n $n
create_particles    air n 32000000
Created 32000000 particles
  CPU time = 0.20843 secs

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
  particles (ave,min,max) = 49.0373 49.0373 49.0373
  grid      (ave,min,max) = 10.9884 10.1388 12.0138
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 60.0257 59.1761 61.0511
Step CPU Np Natt Ncoll c_temp 
       0            0 32000000        0        0     273.1354 
      10    0.6644838 32000000 30820943 22538137     273.1354 
      20    1.3168241 32000000 31667191 22587178     273.1354 
      30    1.9667333 32000000 32106156 22598648     273.1354 
Loop time of 1.96678 on 64 procs for 30 steps with 32000000 particles
Performance: 15.253 timesteps/s, 488.107 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.72364    | 0.74139    | 0.76838    |   1.1 | 37.70
Coll    | 0.68352    | 0.69195    | 0.70904    |   0.5 | 35.18
Sort    | 0.17613    | 0.18038    | 0.18541    |   0.4 |  9.17
Comm    | 0.20988    | 0.24937    | 0.26879    |   2.4 | 12.68
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.011521   | 0.016016   | 0.017395   |   0.8 |  0.81
MPI Sync| 0.03862    | 0.087504   | 0.13191    |   6.6 |  4.45
Other   |            | 0.0001815  |            |       |  0.01

Particle moves    = 960000000 (960M)
Cells touched     = 4789501023 (4.79B)
Particle comms    = 78894147 (78.9M)
Boundary collides = 26218207 (26.2M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 929553992 (930M)
Collide occurs    = 674885026 (675M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 7.62666e+06
Particle-moves/step: 3.2e+07
Cell-touches/particle/step: 4.98906
Particle comm iterations/step: 3
Particle fraction communicated: 0.0821814
Particle fraction colliding with boundary: 0.0273106
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.968285
Collisions/particle/step: 0.703005
Reactions/particle/step: 0

Particles: 500000 ave 501775 max 497507 min
Histogram: 1 0 2 4 16 9 15 13 1 3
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
      30            0 32000000 32106156 22598648     273.1354 
      40   0.21940576 32000000  2890738  2256493     273.1354 
      50   0.45027396 32000000  2936404  2255835     273.1354 
      60   0.67792568 32000000  2975546  2256256     273.1354 
      70   0.90354618 32000000  3007442  2258938     273.1354 
      80    1.1274462 32000000  3030850  2257868     273.1354 
      90    1.3580955 32000000  3051188  2258785     273.1354 
     100    1.5829472 32000000  3072542  2260595     273.1354 
     110    1.8050105 32000000  3086609  2259388     273.1354 
     120    2.0283967 32000000  3098968  2257854     273.1354 
     130    2.2490077 32000000  3111895  2259845     273.1354 
Loop time of 2.24906 on 64 procs for 100 steps with 32000000 particles
Performance: 44.463 timesteps/s, 1.423 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.97233    | 1.0141     | 1.054      |   1.5 | 45.09
Coll    | 0.3464     | 0.35232    | 0.35986    |   0.5 | 15.67
Sort    | 0.59174    | 0.60127    | 0.61203    |   0.6 | 26.73
Comm    | 0.088813   | 0.10449    | 0.11478    |   1.5 |  4.65
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.050706   | 0.059331   | 0.061699   |   0.8 |  2.64
MPI Sync| 0.062943   | 0.1175     | 0.16441    |   5.3 |  5.22
Other   |            | 3.459e-05  |            |       |  0.00

Particle moves    = 3200000000 (3.2B)
Cells touched     = 4470020595 (4.47B)
Particle comms    = 30434157 (30.4M)
Boundary collides = 8738507 (8.74M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 299790217 (300M)
Collide occurs    = 224552724 (225M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.22315e+07
Particle-moves/step: 3.2e+07
Cell-touches/particle/step: 1.39688
Particle comm iterations/step: 1
Particle fraction communicated: 0.00951067
Particle fraction colliding with boundary: 0.00273078
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0936844
Collisions/particle/step: 0.0701727
Reactions/particle/step: 0

Particles: 500000 ave 501844 max 498536 min
Histogram: 2 6 11 8 13 9 8 3 3 1
Cells:      50000 ave 50000 max 50000 min
Histogram: 64 0 0 0 0 0 0 0 0 0
GhostCell: 10779.3 ave 15824 max 5473 min
Histogram: 2 8 7 6 7 15 2 5 8 4
EmptyCell: 0 ave 0 max 0 min
Histogram: 64 0 0 0 0 0 0 0 0 0
