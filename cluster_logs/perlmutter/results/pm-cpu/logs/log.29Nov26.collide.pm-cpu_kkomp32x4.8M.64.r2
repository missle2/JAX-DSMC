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
  CPU time = 0.00294974 secs
  create/ghost percent = 79.3854 20.6146

balance_grid        rcb part
Balance grid migrated 785000 cells
  CPU time = 0.0329929 secs
  reassign/sort/migrate/ghost percent = 43.0305 0.121138 25.695 31.1534

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

collide		    vss air ar.vss

create_particles    air n $n
create_particles    air n 8000000
Created 8000000 particles
  CPU time = 0.0325863 secs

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
  particles (ave,min,max) = 12.5 12.5 12.5
  grid      (ave,min,max) = 3.14172 2.95129 3.88879
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 15.6417 15.4513 16.3888
Step CPU Np Natt Ncoll c_temp 
       0            0  8000000        0        0    273.13585 
      10   0.15175168  8000000  7707074  5635835    273.13585 
      20   0.29906537  8000000  7916373  5646234    273.13585 
      30   0.44372385  8000000  8025388  5648185    273.13585 
Loop time of 0.443766 on 64 procs for 30 steps with 8000000 particles
Performance: 67.603 timesteps/s, 540.826 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.17194    | 0.17621    | 0.18056    |   0.4 | 39.71
Coll    | 0.12819    | 0.1326     | 0.13916    |   0.6 | 29.88
Sort    | 0.027935   | 0.02911    | 0.03068    |   0.3 |  6.56
Comm    | 0.060685   | 0.075416   | 0.083295   |   1.6 | 16.99
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.0016386  | 0.0032833  | 0.0038082  |   0.6 |  0.74
MPI Sync| 0.01364    | 0.026993   | 0.04359    |   3.6 |  6.08
Other   |            | 0.0001575  |            |       |  0.04

Particle moves    = 240000000 (240M)
Cells touched     = 1200219930 (1.2B)
Particle comms    = 30123889 (30.1M)
Boundary collides = 10392450 (10.4M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 232379194 (232M)
Collide occurs    = 168715297 (169M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 8.4504e+06
Particle-moves/step: 8e+06
Cell-touches/particle/step: 5.00092
Particle comm iterations/step: 3.1
Particle fraction communicated: 0.125516
Particle fraction colliding with boundary: 0.0433019
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.968247
Collisions/particle/step: 0.70298
Reactions/particle/step: 0

Particles: 125000 ave 125806 max 124254 min
Histogram: 3 2 7 11 9 18 5 4 2 3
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
      30            0  8000000  8025388  5648185    273.13585 
      40  0.031981802  8000000   721762   563620    273.13585 
      50  0.065208864  8000000   733960   563736    273.13585 
      60  0.097059151  8000000   744085   563739    273.13585 
      70   0.12764338  8000000   751807   565322    273.13585 
      80   0.16058553  8000000   758250   564931    273.13585 
      90   0.19437419  8000000   763636   565369    273.13585 
     100   0.22386345  8000000   768835   566046    273.13585 
     110   0.25639263  8000000   771472   564659    273.13585 
     120   0.28909774  8000000   775020   565876    273.13585 
     130   0.32113422  8000000   778587   565563    273.13585 
Loop time of 0.321177 on 64 procs for 100 steps with 8000000 particles
Performance: 311.355 timesteps/s, 2.491 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.11647    | 0.12081    | 0.12581    |   0.6 | 37.61
Coll    | 0.055941   | 0.057464   | 0.060019   |   0.4 | 17.89
Sort    | 0.068062   | 0.070821   | 0.073825   |   0.4 | 22.05
Comm    | 0.025947   | 0.03196    | 0.035282   |   1.2 |  9.95
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.0041841  | 0.0047843  | 0.0055025  |   0.5 |  1.49
MPI Sync| 0.027508   | 0.035326   | 0.042321   |   1.8 | 11.00
Other   |            | 1.588e-05  |            |       |  0.00

Particle moves    = 800000000 (800M)
Cells touched     = 1116212192 (1.12B)
Particle comms    = 10347266 (10.3M)
Boundary collides = 3461740 (3.46M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 74951069 (75M)
Collide occurs    = 56141807 (56.1M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 3.89193e+07
Particle-moves/step: 8e+06
Cell-touches/particle/step: 1.39527
Particle comm iterations/step: 1
Particle fraction communicated: 0.0129341
Particle fraction colliding with boundary: 0.00432717
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0936888
Collisions/particle/step: 0.0701773
Reactions/particle/step: 0

Particles: 125000 ave 125833 max 124128 min
Histogram: 2 1 2 12 15 13 7 7 4 1
Cells:      12500 ave 12500 max 12500 min
Histogram: 64 0 0 0 0 0 0 0 0 0
GhostCell: 3063.48 ave 5532 max 1696 min
Histogram: 8 12 10 8 9 6 7 1 2 1
EmptyCell: 0 ave 0 max 0 min
Histogram: 64 0 0 0 0 0 0 0 0 0
