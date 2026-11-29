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
  CPU time = 0.0057136 secs
  create/ghost percent = 88.7518 11.2482

balance_grid        rcb part
Balance grid migrated 174960 cells
  CPU time = 0.023968 secs
  reassign/sort/migrate/ghost percent = 39.6727 0.311808 23.4656 36.5499

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

create_particles    air n $n
create_particles    air n 2000000
Created 2000000 particles
  CPU time = 0.103703 secs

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
      30   0.12979225  2000000        0        0    273.03495 
Loop time of 0.129864 on 8 procs for 30 steps with 2000000 particles
Performance: 231.011 timesteps/s, 462.022 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.037899   | 0.038557   | 0.039118   |   0.2 | 29.69
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0.0013686  | 0.0016393  | 0.0017975  |   0.3 |  1.26
Comm    | 0.073097   | 0.075212   | 0.077167   |   0.5 | 57.92
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.0022573  | 0.0022617  | 0.0022676  |   0.0 |  1.74
MPI Sync| 0.010485   | 0.012179   | 0.014044   |   1.1 |  9.38
Other   |            | 1.454e-05  |            |       |  0.01

Particle moves    = 60000000 (60M)
Cells touched     = 297169679 (297M)
Particle comms    = 4120893 (4.12M)
Boundary collides = 4194077 (4.19M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 5.77527e+07
Particle-moves/step: 2e+06
Cell-touches/particle/step: 4.95283
Particle comm iterations/step: 3
Particle fraction communicated: 0.0686815
Particle fraction colliding with boundary: 0.0699013
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 250000 ave 250809 max 249290 min
Histogram: 2 1 0 1 0 1 1 0 0 2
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
     100  0.058588915  2000000        0        0    273.03495 
     200   0.14128281  2000000        0        0    273.03495 
     300    0.2238709  2000000        0        0    273.03495 
     400   0.30558917  2000000        0        0    273.03495 
     500   0.38731471  2000000        0        0    273.03495 
     600   0.46869932  2000000        0        0    273.03495 
     700   0.55010476  2000000        0        0    273.03495 
     800   0.63219051  2000000        0        0    273.03495 
     900   0.71444436  2000000        0        0    273.03495 
    1000    0.7962293  2000000        0        0    273.03495 
    1030    0.8220941  2000000        0        0    273.03495 
Loop time of 0.822167 on 8 procs for 1000 steps with 2000000 particles
Performance: 1216.297 timesteps/s, 2.433 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.18855    | 0.19109    | 0.19363    |   0.4 | 23.24
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0.018493   | 0.01898    | 0.019567   |   0.3 |  2.31
Comm    | 0.51406    | 0.5252     | 0.53761    |   1.2 | 63.88
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.023745   | 0.023918   | 0.024009   |   0.1 |  2.91
MPI Sync| 0.051088   | 0.062865   | 0.073146   |   3.2 |  7.65
Other   |            | 0.0001065  |            |       |  0.01

Particle moves    = 2000000000 (2B)
Cells touched     = 2785155990 (2.79B)
Particle comms    = 13953973 (14M)
Boundary collides = 13984642 (14M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 3.04074e+08
Particle-moves/step: 2e+06
Cell-touches/particle/step: 1.39258
Particle comm iterations/step: 1
Particle fraction communicated: 0.00697699
Particle fraction colliding with boundary: 0.00699232
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 250000 ave 250868 max 249199 min
Histogram: 1 1 0 0 2 2 1 0 0 1
Cells:      25000 ave 25000 max 25000 min
Histogram: 8 0 0 0 0 0 0 0 0 0
GhostCell: 3054 ave 3392 max 2716 min
Histogram: 4 0 0 0 0 0 0 0 0 4
EmptyCell: 0 ave 0 max 0 min
Histogram: 8 0 0 0 0 0 0 0 0 0
