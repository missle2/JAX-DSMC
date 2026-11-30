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
  CPU time = 0.00289655 secs
  create/ghost percent = 78.6007 21.3993

balance_grid        rcb part
Balance grid migrated 785000 cells
  CPU time = 0.0335752 secs
  reassign/sort/migrate/ghost percent = 44.1698 0.142432 25.4418 30.246

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

collide		    vss air ar.vss

create_particles    air n $n
create_particles    air n 8000000
Created 8000000 particles
  CPU time = 0.0335949 secs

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
  particles (ave,min,max) = 12.5 12.5 12.5
  grid      (ave,min,max) = 3.14172 2.95129 3.88879
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 15.6417 15.4513 16.3888
Step CPU Np Natt Ncoll c_temp 
       0            0  8000000        0        0    273.13475 
      30   0.44086623  8000000  8023406  5647101    273.13475 
Loop time of 0.440911 on 64 procs for 30 steps with 8000000 particles
Performance: 68.041 timesteps/s, 544.328 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.17122    | 0.17564    | 0.18069    |   0.5 | 39.84
Coll    | 0.12742    | 0.13213    | 0.13796    |   0.6 | 29.97
Sort    | 0.027847   | 0.029065   | 0.030376   |   0.3 |  6.59
Comm    | 0.059398   | 0.073674   | 0.080765   |   1.8 | 16.71
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.00025813 | 0.00074304 | 0.00095835 |   0.0 |  0.17
MPI Sync| 0.01671    | 0.029489   | 0.047587   |   4.0 |  6.69
Other   |            | 0.0001665  |            |       |  0.04

Particle moves    = 240000000 (240M)
Cells touched     = 1200205256 (1.2B)
Particle comms    = 30131554 (30.1M)
Boundary collides = 10388989 (10.4M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 232365732 (232M)
Collide occurs    = 168712592 (169M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 8.50512e+06
Particle-moves/step: 8e+06
Cell-touches/particle/step: 5.00086
Particle comm iterations/step: 3.06667
Particle fraction communicated: 0.125548
Particle fraction colliding with boundary: 0.0432875
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.968191
Collisions/particle/step: 0.702969
Reactions/particle/step: 0

Particles: 125000 ave 125960 max 124486 min
Histogram: 5 12 10 11 11 8 6 0 0 1
Cells:      12500 ave 12500 max 12500 min
Histogram: 64 0 0 0 0 0 0 0 0 0
GhostCell: 3063.48 ave 5532 max 1696 min
Histogram: 8 12 10 8 9 6 7 1 2 1
EmptyCell: 0 ave 0 max 0 min
Histogram: 64 0 0 0 0 0 0 0 0 0
timestep 	    7.00E-9
run                 ${steps}
run                 100
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 12.5 12.5 12.5
  grid      (ave,min,max) = 3.14172 2.95129 3.88879
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 15.6417 15.4513 16.3888
Step CPU Np Natt Ncoll c_temp 
      30            0  8000000  8023406  5647101    273.13475 
     100   0.22068337  8000000   767661   564757    273.13475 
     130   0.33306133  8000000   778303   565158    273.13475 
Loop time of 0.333119 on 64 procs for 100 steps with 8000000 particles
Performance: 300.193 timesteps/s, 2.402 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.11523    | 0.12071    | 0.12573    |   0.6 | 36.24
Coll    | 0.054873   | 0.057688   | 0.060551   |   0.4 | 17.32
Sort    | 0.068591   | 0.071152   | 0.073518   |   0.5 | 21.36
Comm    | 0.032319   | 0.037557   | 0.040796   |   1.2 | 11.27
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.00060275 | 0.0007882  | 0.00093916 |   0.0 |  0.24
MPI Sync| 0.037942   | 0.045209   | 0.0563     |   2.0 | 13.57
Other   |            | 1.78e-05   |            |       |  0.01

Particle moves    = 800000000 (800M)
Cells touched     = 1116215106 (1.12B)
Particle comms    = 10346401 (10.3M)
Boundary collides = 3461602 (3.46M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 74950079 (75M)
Collide occurs    = 56143048 (56.1M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 3.75241e+07
Particle-moves/step: 8e+06
Cell-touches/particle/step: 1.39527
Particle comm iterations/step: 1
Particle fraction communicated: 0.012933
Particle fraction colliding with boundary: 0.004327
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0936876
Collisions/particle/step: 0.0701788
Reactions/particle/step: 0

Particles: 125000 ave 125910 max 124172 min
Histogram: 3 2 7 9 16 14 5 4 1 3
Cells:      12500 ave 12500 max 12500 min
Histogram: 64 0 0 0 0 0 0 0 0 0
GhostCell: 3063.48 ave 5532 max 1696 min
Histogram: 8 12 10 8 9 6 7 1 2 1
EmptyCell: 0 ave 0 max 0 min
Histogram: 64 0 0 0 0 0 0 0 0 0
