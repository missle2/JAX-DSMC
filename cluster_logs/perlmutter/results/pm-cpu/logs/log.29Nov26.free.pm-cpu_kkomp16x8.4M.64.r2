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
variable            lx equal 50*1.0e-5
variable            ly equal $y*1.0e-5
variable            ly equal 80*1.0e-5
variable            lz equal $z*1.0e-5
variable            lz equal 100*1.0e-5

variable            n equal 10*$x*$y*$z
variable            n equal 10*50*$y*$z
variable            n equal 10*50*80*$z
variable            n equal 10*50*80*100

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
create_box  	    0 0.0005 0 ${ly} 0 ${lz}
create_box  	    0 0.0005 0 0.0008 0 ${lz}
create_box  	    0 0.0005 0 0.0008 0 0.001
Created orthogonal box = (0 0 0) to (0.0005 0.0008 0.001)
create_grid 	    $x $y $z
create_grid 	    50 $y $z
create_grid 	    50 80 $z
create_grid 	    50 80 100
WARNING: Could not acquire nearby ghost cells b/c grid partition is not clumped (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/grid.cpp:486)
Created 400000 child grid cells
  CPU time = 0.00149734 secs
  create/ghost percent = 76.1763 23.8237

balance_grid        rcb part
Balance grid migrated 393822 cells
  CPU time = 0.022611 secs
  reassign/sort/migrate/ghost percent = 50.9503 0.154204 19.272 29.6235

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

create_particles    air n $n
create_particles    air n 4000000
Created 4000000 particles
  CPU time = 0.0143021 secs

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
  particles (ave,min,max) = 6.25 6.25 6.25
  grid      (ave,min,max) = 2.08508 1.51379 2.45129
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 8.33508 7.76379 8.70129
Step CPU Np Natt Ncoll c_temp 
       0            0  4000000        0        0    273.15799 
      10  0.039616957  4000000        0        0    273.15799 
      20  0.075440591  4000000        0        0    273.15799 
      30   0.10976239  4000000        0        0    273.15799 
Loop time of 0.10979 on 64 procs for 30 steps with 4000000 particles
Performance: 273.249 timesteps/s, 1.093 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.046999   | 0.050763   | 0.054166   |   0.8 | 46.24
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0          | 0          | 0          |   0.0 |  0.00
Comm    | 0.032667   | 0.0443     | 0.050326   |   1.5 | 40.35
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.00044441 | 0.00047085 | 0.00049684 |   0.0 |  0.43
MPI Sync| 0.0050327  | 0.014172   | 0.028628   |   3.7 | 12.91
Other   |            | 8.402e-05  |            |       |  0.08

Particle moves    = 120000000 (120M)
Cells touched     = 599681612 (600M)
Particle comms    = 20104427 (20.1M)
Boundary collides = 6792950 (6.79M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 1.70781e+07
Particle-moves/step: 4e+06
Cell-touches/particle/step: 4.99735
Particle comm iterations/step: 3
Particle fraction communicated: 0.167537
Particle fraction colliding with boundary: 0.0566079
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 62500 ave 63034 max 61950 min
Histogram: 2 6 5 7 11 6 13 6 6 2
Cells:      6250 ave 6250 max 6250 min
Histogram: 64 0 0 0 0 0 0 0 0 0
GhostCell: 2244.73 ave 3410 max 1394 min
Histogram: 6 5 16 4 10 7 9 3 1 3
EmptyCell: 0 ave 0 max 0 min
Histogram: 64 0 0 0 0 0 0 0 0 0
timestep 	    7.00E-9
run                 ${steps}
run                 100
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 6.25 6.25 6.25
  grid      (ave,min,max) = 2.08508 1.51379 2.45129
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 8.33508 7.76379 8.70129
Step CPU Np Natt Ncoll c_temp 
      30            0  4000000        0        0    273.15799 
      40  0.007211062  4000000        0        0    273.15799 
      50  0.014310528  4000000        0        0    273.15799 
      60  0.021523684  4000000        0        0    273.15799 
      70  0.028606389  4000000        0        0    273.15799 
      80  0.035680997  4000000        0        0    273.15799 
      90  0.042773219  4000000        0        0    273.15799 
     100  0.049664533  4000000        0        0    273.15799 
     110  0.056567069  4000000        0        0    273.15799 
     120   0.06357053  4000000        0        0    273.15799 
     130  0.070505338  4000000        0        0    273.15799 
Loop time of 0.0705294 on 64 procs for 100 steps with 4000000 particles
Performance: 1417.848 timesteps/s, 5.671 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.036903   | 0.039734   | 0.042279   |   0.6 | 56.34
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0          | 0          | 0          |   0.0 |  0.00
Comm    | 0.017158   | 0.021715   | 0.024587   |   1.0 | 30.79
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.0015766  | 0.0019103  | 0.0024132  |   0.4 |  2.71
MPI Sync| 0.0021953  | 0.0071631  | 0.013365   |   2.8 | 10.16
Other   |            | 7.478e-06  |            |       |  0.01

Particle moves    = 400000000 (400M)
Cells touched     = 557576638 (558M)
Particle comms    = 8506829 (8.51M)
Boundary collides = 2262226 (2.26M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 8.86155e+07
Particle-moves/step: 4e+06
Cell-touches/particle/step: 1.39394
Particle comm iterations/step: 1
Particle fraction communicated: 0.0212671
Particle fraction colliding with boundary: 0.00565557
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 62500 ave 62939 max 61954 min
Histogram: 2 5 3 9 5 9 12 6 9 4
Cells:      6250 ave 6250 max 6250 min
Histogram: 64 0 0 0 0 0 0 0 0 0
GhostCell: 2244.73 ave 3410 max 1394 min
Histogram: 6 5 16 4 10 7 9 3 1 3
EmptyCell: 0 ave 0 max 0 min
Histogram: 64 0 0 0 0 0 0 0 0 0
