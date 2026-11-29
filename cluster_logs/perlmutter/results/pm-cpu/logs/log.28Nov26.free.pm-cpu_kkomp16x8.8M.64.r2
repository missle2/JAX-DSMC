SPARTA (24 Sep 2025)
KOKKOS mode is enabled (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/KOKKOS/kokkos.cpp:50)
  requested 0 GPU(s) per node
  requested 8 thread(s) per MPI task
Running on 64 MPI task(s)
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
  CPU time = 0.00295708 secs
  create/ghost percent = 86.4608 13.5392

balance_grid        rcb part
Balance grid migrated 785000 cells
  CPU time = 0.0292128 secs
  reassign/sort/migrate/ghost percent = 41.9764 0.13517 24.6539 33.2346

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

create_particles    air n $n
create_particles    air n 8000000
Created 8000000 particles
  CPU time = 0.0289366 secs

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
  particles (ave,min,max) = 12.5 12.5 12.5
  grid      (ave,min,max) = 3.14172 2.95129 3.88879
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 15.6417 15.4513 16.3888
Step CPU Np Natt Ncoll c_temp 
       0            0  8000000        0        0    273.20272 
      10  0.057787034  8000000        0        0    273.20272 
      20   0.11129847  8000000        0        0    273.20272 
      30   0.16435673  8000000        0        0    273.20272 
Loop time of 0.164378 on 64 procs for 30 steps with 8000000 particles
Performance: 182.506 timesteps/s, 1.460 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.088403   | 0.093281   | 0.097681   |   0.7 | 56.75
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0          | 0          | 0          |   0.0 |  0.00
Comm    | 0.042309   | 0.055896   | 0.062957   |   1.5 | 34.00
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.00081171 | 0.00083583 | 0.00086314 |   0.0 |  0.51
MPI Sync| 0.0028294  | 0.014284   | 0.031824   |   4.3 |  8.69
Other   |            | 8.186e-05  |            |       |  0.05

Particle moves    = 240000000 (240M)
Cells touched     = 1200295569 (1.2B)
Particle comms    = 30133060 (30.1M)
Boundary collides = 10389904 (10.4M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.28133e+07
Particle-moves/step: 8e+06
Cell-touches/particle/step: 5.00123
Particle comm iterations/step: 3.03333
Particle fraction communicated: 0.125554
Particle fraction colliding with boundary: 0.0432913
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 125000 ave 125710 max 124381 min
Histogram: 6 3 5 12 11 11 5 4 3 4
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
      30            0  8000000        0        0    273.20272 
      40  0.012389098  8000000        0        0    273.20272 
      50  0.023427148  8000000        0        0    273.20272 
      60   0.03384112  8000000        0        0    273.20272 
      70  0.044160169  8000000        0        0    273.20272 
      80  0.054471582  8000000        0        0    273.20272 
      90  0.064673634  8000000        0        0    273.20272 
     100  0.074925201  8000000        0        0    273.20272 
     110  0.085391204  8000000        0        0    273.20272 
     120  0.095640818  8000000        0        0    273.20272 
     130   0.10585684  8000000        0        0    273.20272 
Loop time of 0.105885 on 64 procs for 100 steps with 8000000 particles
Performance: 944.420 timesteps/s, 7.555 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.066848   | 0.070305   | 0.072729   |   0.6 | 66.40
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0          | 0          | 0          |   0.0 |  0.00
Comm    | 0.019594   | 0.025148   | 0.027394   |   1.0 | 23.75
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.0024147  | 0.0026584  | 0.0031567  |   0.3 |  2.51
MPI Sync| 0.003619   | 0.0077659  | 0.015686   |   3.1 |  7.33
Other   |            | 7.706e-06  |            |       |  0.01

Particle moves    = 800000000 (800M)
Cells touched     = 1116241396 (1.12B)
Particle comms    = 10344190 (10.3M)
Boundary collides = 3462274 (3.46M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 1.18052e+08
Particle-moves/step: 8e+06
Cell-touches/particle/step: 1.3953
Particle comm iterations/step: 1
Particle fraction communicated: 0.0129302
Particle fraction colliding with boundary: 0.00432784
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 125000 ave 125645 max 124257 min
Histogram: 2 3 5 6 10 13 11 6 6 2
Cells:      12500 ave 12500 max 12500 min
Histogram: 64 0 0 0 0 0 0 0 0 0
GhostCell: 3063.48 ave 5532 max 1696 min
Histogram: 8 12 10 8 9 6 7 1 2 1
EmptyCell: 0 ave 0 max 0 min
Histogram: 64 0 0 0 0 0 0 0 0 0
