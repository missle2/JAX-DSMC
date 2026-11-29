SPARTA (24 Sep 2025)
KOKKOS mode is enabled (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/KOKKOS/kokkos.cpp:50)
  requested 4 GPU(s) per node
  requested 1 thread(s) per MPI task
Running on 8 MPI task(s)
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
variable            lx equal 50*1.0e-5
variable            ly equal $y*1.0e-5
variable            ly equal 50*1.0e-5
variable            lz equal $z*1.0e-5
variable            lz equal 80*1.0e-5

variable            n equal 10*$x*$y*$z
variable            n equal 10*50*$y*$z
variable            n equal 10*50*50*$z
variable            n equal 10*50*50*80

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
create_box  	    0 0.0005 0 ${ly} 0 ${lz}
create_box  	    0 0.0005 0 0.0005 0 ${lz}
create_box  	    0 0.0005 0 0.0005 0 0.0008
Created orthogonal box = (0 0 0) to (0.0005 0.0005 0.0008)
create_grid 	    $x $y $z
create_grid 	    50 $y $z
create_grid 	    50 50 $z
create_grid 	    50 50 80
WARNING: Could not acquire nearby ghost cells b/c grid partition is not clumped (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/grid.cpp:486)
Created 200000 child grid cells
  CPU time = 0.00529632 secs
  create/ghost percent = 90.2109 9.78914

balance_grid        rcb part
Balance grid migrated 174960 cells
  CPU time = 0.0220214 secs
  reassign/sort/migrate/ghost percent = 34.8716 0.311575 26.103 38.7138

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

create_particles    air n $n
create_particles    air n 2000000
Created 2000000 particles
  CPU time = 0.0888595 secs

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
  particles (ave,min,max) = 25.164 25.164 25.164
  grid      (ave,min,max) = 6.07629 6.07629 6.07629
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 31.2403 31.2403 31.2403
Step CPU Np Natt Ncoll c_temp 
       0            0  2000000        0        0    273.03495 
      30   0.19908927  2000000        0        0    273.03495 
Loop time of 0.19916 on 8 procs for 30 steps with 2000000 particles
Performance: 150.633 timesteps/s, 301.265 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.038144   | 0.038671   | 0.039062   |   0.2 | 19.42
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0.0015688  | 0.0017381  | 0.0019118  |   0.3 |  0.87
Comm    | 0.070818   | 0.091036   | 0.14314    |  10.0 | 45.71
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.0021891  | 0.002204   | 0.0022163  |   0.0 |  1.11
MPI Sync| 0.013131   | 0.065499   | 0.085494   |  11.7 | 32.89
Other   |            | 1.08e-05   |            |       |  0.01

Particle moves    = 60000000 (60M)
Cells touched     = 297169860 (297M)
Particle comms    = 4121433 (4.12M)
Boundary collides = 4194371 (4.19M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 3.76582e+07
Particle-moves/step: 2e+06
Cell-touches/particle/step: 4.95283
Particle comm iterations/step: 3
Particle fraction communicated: 0.0686906
Particle fraction colliding with boundary: 0.0699062
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 250000 ave 250886 max 249155 min
Histogram: 1 1 1 0 1 1 1 0 1 1
Cells:      25000 ave 25000 max 25000 min
Histogram: 8 0 0 0 0 0 0 0 0 0
GhostCell: 3054 ave 3392 max 2716 min
Histogram: 4 0 0 0 0 0 0 0 0 4
EmptyCell: 0 ave 0 max 0 min
Histogram: 8 0 0 0 0 0 0 0 0 0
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
      30            0  2000000        0        0    273.03495 
     100  0.060048862  2000000        0        0    273.03495 
     200   0.14304944  2000000        0        0    273.03495 
     300   0.22531893  2000000        0        0    273.03495 
     400   0.30736788  2000000        0        0    273.03495 
     500   0.38970235  2000000        0        0    273.03495 
     600   0.47196595  2000000        0        0    273.03495 
     700   0.55470911  2000000        0        0    273.03495 
     800   0.63680745  2000000        0        0    273.03495 
     900   0.72064131  2000000        0        0    273.03495 
    1000   0.80481459  2000000        0        0    273.03495 
    1030   0.83174763  2000000        0        0    273.03495 
Loop time of 0.831814 on 8 procs for 1000 steps with 2000000 particles
Performance: 1202.191 timesteps/s, 2.404 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.19034    | 0.19298    | 0.19484    |   0.4 | 23.20
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0.0193     | 0.019441   | 0.019659   |   0.1 |  2.34
Comm    | 0.51811    | 0.53266    | 0.54588    |   1.3 | 64.04
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.02368    | 0.023801   | 0.024029   |   0.1 |  2.86
MPI Sync| 0.052046   | 0.062833   | 0.079619   |   3.7 |  7.55
Other   |            | 0.0001006  |            |       |  0.01

Particle moves    = 2000000000 (2B)
Cells touched     = 2785155940 (2.79B)
Particle comms    = 13954007 (14M)
Boundary collides = 13984692 (14M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 3.00548e+08
Particle-moves/step: 2e+06
Cell-touches/particle/step: 1.39258
Particle comm iterations/step: 1
Particle fraction communicated: 0.006977
Particle fraction colliding with boundary: 0.00699235
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 250000 ave 250774 max 249184 min
Histogram: 2 0 0 0 1 2 1 1 0 1
Cells:      25000 ave 25000 max 25000 min
Histogram: 8 0 0 0 0 0 0 0 0 0
GhostCell: 3054 ave 3392 max 2716 min
Histogram: 4 0 0 0 0 0 0 0 0 4
EmptyCell: 0 ave 0 max 0 min
Histogram: 8 0 0 0 0 0 0 0 0 0
