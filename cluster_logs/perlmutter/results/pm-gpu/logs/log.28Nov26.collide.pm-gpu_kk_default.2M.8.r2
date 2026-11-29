SPARTA (24 Sep 2025)
KOKKOS mode is enabled (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/KOKKOS/kokkos.cpp:50)
  requested 4 GPU(s) per node
  requested 1 thread(s) per MPI task
Running on 8 MPI task(s)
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
  CPU time = 0.00593657 secs
  create/ghost percent = 90.0659 9.93406

balance_grid        rcb part
Balance grid migrated 174960 cells
  CPU time = 0.0299079 secs
  reassign/sort/migrate/ghost percent = 52.5124 0.226231 19.0783 28.1831

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

collide		    vss air ar.vss

create_particles    air n $n
create_particles    air n 2000000
Created 2000000 particles
  CPU time = 0.0866664 secs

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
  particles (ave,min,max) = 25.164 25.164 25.164
  grid      (ave,min,max) = 6.07629 6.07629 6.07629
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 31.2403 31.2403 31.2403
Step CPU Np Natt Ncoll c_temp 
       0            0  2000000        0        0    273.09614 
      30    0.1565723  2000000  2006414  1411889    273.09614 
Loop time of 0.156731 on 8 procs for 30 steps with 2000000 particles
Performance: 191.411 timesteps/s, 382.821 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.037842   | 0.038799   | 0.039487   |   0.3 | 24.75
Coll    | 0.010504   | 0.010656   | 0.010823   |   0.1 |  6.80
Sort    | 0.0034197  | 0.0045461  | 0.0062694  |   1.6 |  2.90
Comm    | 0.084818   | 0.087752   | 0.089443   |   0.5 | 55.99
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.0023404  | 0.0023714  | 0.0023983  |   0.0 |  1.51
MPI Sync| 0.0089163  | 0.012589   | 0.016666   |   2.4 |  8.03
Other   |            | 1.841e-05  |            |       |  0.01

Particle moves    = 60000000 (60M)
Cells touched     = 297175565 (297M)
Particle comms    = 4123357 (4.12M)
Boundary collides = 4193264 (4.19M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 58091981 (58.1M)
Collide occurs    = 42173972 (42.2M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 4.78526e+07
Particle-moves/step: 2e+06
Cell-touches/particle/step: 4.95293
Particle comm iterations/step: 3
Particle fraction communicated: 0.0687226
Particle fraction colliding with boundary: 0.0698877
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.9682
Collisions/particle/step: 0.7029
Reactions/particle/step: 0

Particles: 250000 ave 250418 max 249604 min
Histogram: 1 2 0 1 1 0 0 0 0 3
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
      30            0  2000000  2006414  1411889    273.09614 
     100  0.074921697  2000000   192099   141460    273.09614 
     200   0.17839989  2000000   198099   141502    273.09614 
     300   0.28191275  2000000   200762   141047    273.09614 
     400    0.3862472  2000000   203024   141564    273.09614 
     500   0.48913031  2000000   204366   141421    273.09614 
     600   0.59129062  2000000   205053   141119    273.09614 
     700   0.69357158  2000000   206447   141701    273.09614 
     800   0.79771843  2000000   206539   141061    273.09614 
     900   0.90270266  2000000   207275   141088    273.09614 
    1000    1.0071503  2000000   207817   141245    273.09614 
    1030    1.0398867  2000000   208123   141184    273.09614 
Loop time of 1.04003 on 8 procs for 1000 steps with 2000000 particles
Performance: 961.507 timesteps/s, 1.923 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.19464    | 0.19656    | 0.19939    |   0.4 | 18.90
Coll    | 0.11509    | 0.11626    | 0.11713    |   0.2 | 11.18
Sort    | 0.072205   | 0.072681   | 0.073326   |   0.1 |  6.99
Comm    | 0.54451    | 0.56054    | 0.57348    |   1.3 | 53.90
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.026005   | 0.026239   | 0.026541   |   0.1 |  2.52
MPI Sync| 0.056903   | 0.067691   | 0.085438   |   3.8 |  6.51
Other   |            | 6.658e-05  |            |       |  0.01

Particle moves    = 2000000000 (2B)
Cells touched     = 2785189080 (2.79B)
Particle comms    = 13953670 (14M)
Boundary collides = 13987307 (14M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 202402645 (202M)
Collide occurs    = 141246356 (141M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.40377e+08
Particle-moves/step: 2e+06
Cell-touches/particle/step: 1.39259
Particle comm iterations/step: 1
Particle fraction communicated: 0.00697683
Particle fraction colliding with boundary: 0.00699365
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.101201
Collisions/particle/step: 0.0706232
Reactions/particle/step: 0

Particles: 250000 ave 250568 max 248705 min
Histogram: 1 0 0 0 0 1 1 2 1 2
Cells:      25000 ave 25000 max 25000 min
Histogram: 8 0 0 0 0 0 0 0 0 0
GhostCell: 3054 ave 3392 max 2716 min
Histogram: 4 0 0 0 0 0 0 0 0 4
EmptyCell: 0 ave 0 max 0 min
Histogram: 8 0 0 0 0 0 0 0 0 0
