SPARTA (24 Sep 2025)
Running on 512 MPI task(s)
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
  CPU time = 0.00962321 secs
  create/ghost percent = 52.4606 47.5394

balance_grid        rcb part
Balance grid migrated 798297 cells
  CPU time = 0.106044 secs
  reassign/sort/migrate/ghost percent = 48.2575 0.584383 40.0615 11.0966

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

collide		    vss air ar.vss

create_particles    air n $n
create_particles    air n 8000000
Created 8000000 particles
  CPU time = 0.00903688 secs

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
  particles (ave,min,max) = 1.5625 1.5625 1.5625
  grid      (ave,min,max) = 1.51379 1.51379 1.51379
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 3.07629 3.07629 3.07629
Step CPU Np Natt Ncoll c_temp 
       0            0  8000000        0        0    273.24705 
      10   0.13482433  8000000  7705993  5638995    273.24705 
      20   0.26280799  8000000  7915846  5645307    273.24705 
      30   0.40553085  8000000  8026230  5650379    273.24705 
Loop time of 0.405594 on 512 procs for 30 steps with 8000000 particles
Performance: 73.966 timesteps/s, 591.724 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.088402   | 0.095693   | 0.10332    |   0.8 | 23.59
Coll    | 0.092788   | 0.10213    | 0.11636    |   0.9 | 25.18
Sort    | 0.014246   | 0.016986   | 0.01915    |   0.6 |  4.19
Comm    | 0.10715    | 0.13475    | 0.16103    |   2.2 | 33.22
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.00051257 | 0.0020876  | 0.0032158  |   0.9 |  0.51
MPI Sync| 0.025064   | 0.053942   | 0.091018   |   4.1 | 13.30
Other   |            | 7.254e-06  |            |       |  0.00

Particle moves    = 240000000 (240M)
Cells touched     = 1210924354 (1.21B)
Particle comms    = 68861329 (68.9M)
Boundary collides = 10393943 (10.4M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 232385775 (232M)
Collide occurs    = 168726749 (169M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 1.15571e+06
Particle-moves/step: 8e+06
Cell-touches/particle/step: 5.04552
Particle comm iterations/step: 3.46667
Particle fraction communicated: 0.286922
Particle fraction colliding with boundary: 0.0433081
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.968274
Collisions/particle/step: 0.703028
Reactions/particle/step: 0

Particles: 15625 ave 16052 max 15288 min
Histogram: 8 27 57 118 124 93 53 28 2 2
Cells:      1562.5 ave 1563 max 1562 min
Histogram: 256 0 0 0 0 0 0 0 0 256
GhostCell: 1246.25 ave 2022 max 747 min
Histogram: 29 94 51 92 132 18 63 7 21 5
EmptyCell: 0 ave 0 max 0 min
Histogram: 512 0 0 0 0 0 0 0 0 0
timestep 	    7.00E-9
run                 ${steps}
run                 100
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 1.5625 1.5625 1.5625
  grid      (ave,min,max) = 1.51379 1.51379 1.51379
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 3.07629 3.07629 3.07629
Step CPU Np Natt Ncoll c_temp 
      30            0  8000000  8026230  5650379    273.24705 
      40  0.026188327  8000000   722739   564411    273.24705 
      50  0.054105361  8000000   733821   563848    273.24705 
      60  0.079500813  8000000   743646   564538    273.24705 
      70   0.10388454  8000000   751824   564864    273.24705 
      80   0.12682598  8000000   757205   564156    273.24705 
      90   0.15060859  8000000   762201   564468    273.24705 
     100   0.17592601  8000000   768245   566171    273.24705 
     110    0.2007123  8000000   771030   564413    273.24705 
     120    0.2239447  8000000   775068   565299    273.24705 
     130   0.24834551  8000000   778265   565423    273.24705 
Loop time of 0.248417 on 512 procs for 100 steps with 8000000 particles
Performance: 402.548 timesteps/s, 3.220 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.063257   | 0.070689   | 0.07795    |   0.8 | 28.46
Coll    | 0.045197   | 0.049814   | 0.060556   |   1.0 | 20.05
Sort    | 0.01811    | 0.031113   | 0.036963   |   1.5 | 12.52
Comm    | 0.052118   | 0.064201   | 0.07222    |   1.3 | 25.84
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.0035455  | 0.0059107  | 0.0075522  |   0.8 |  2.38
MPI Sync| 0.013933   | 0.026674   | 0.044526   |   2.6 | 10.74
Other   |            | 1.693e-05  |            |       |  0.01

Particle moves    = 800000000 (800M)
Cells touched     = 1116285642 (1.12B)
Particle comms    = 27537713 (27.5M)
Boundary collides = 3465712 (3.47M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 74951791 (75M)
Collide occurs    = 56146004 (56.1M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 6.28982e+06
Particle-moves/step: 8e+06
Cell-touches/particle/step: 1.39536
Particle comm iterations/step: 1
Particle fraction communicated: 0.0344221
Particle fraction colliding with boundary: 0.00433214
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0936897
Collisions/particle/step: 0.0701825
Reactions/particle/step: 0

Particles: 15625 ave 16011 max 15259 min
Histogram: 6 16 46 87 112 126 61 39 16 3
Cells:      1562.5 ave 1563 max 1562 min
Histogram: 256 0 0 0 0 0 0 0 0 256
GhostCell: 1246.25 ave 2022 max 747 min
Histogram: 29 94 51 92 132 18 63 7 21 5
EmptyCell: 0 ave 0 max 0 min
Histogram: 512 0 0 0 0 0 0 0 0 0
