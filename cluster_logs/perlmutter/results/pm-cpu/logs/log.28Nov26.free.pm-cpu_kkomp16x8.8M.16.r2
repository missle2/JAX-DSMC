SPARTA (24 Sep 2025)
KOKKOS mode is enabled (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/KOKKOS/kokkos.cpp:50)
  requested 0 GPU(s) per node
  requested 8 thread(s) per MPI task
Running on 16 MPI task(s)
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
  CPU time = 0.00805837 secs
  create/ghost percent = 91.9539 8.04613

balance_grid        rcb part
Balance grid migrated 750000 cells
  CPU time = 0.0506823 secs
  reassign/sort/migrate/ghost percent = 32.4634 0.157615 28.4275 38.9515

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

create_particles    air n $n
create_particles    air n 8000000
Created 8000000 particles
  CPU time = 0.143622 secs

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
  particles (ave,min,max) = 49.0373 49.0373 49.0373
  grid      (ave,min,max) = 10.4318 10.1388 11.0763
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 59.469 59.1761 60.1136
Step CPU Np Natt Ncoll c_temp 
       0            0  8000000        0        0    273.06725 
      10   0.16881866  8000000        0        0    273.06725 
      20   0.33428636  8000000        0        0    273.06725 
      30   0.49798717  8000000        0        0    273.06725 
Loop time of 0.498007 on 16 procs for 30 steps with 8000000 particles
Performance: 60.240 timesteps/s, 481.921 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.34057    | 0.34639    | 0.35367    |   0.6 | 69.56
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0          | 0          | 0          |   0.0 |  0.00
Comm    | 0.097228   | 0.12342    | 0.13416    |   2.4 | 24.78
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.0069936  | 0.0070027  | 0.0070105  |   0.0 |  1.41
MPI Sync| 0.0099954  | 0.021109   | 0.048969   |   6.5 |  4.24
Other   |            | 8.272e-05  |            |       |  0.02

Particle moves    = 240000000 (240M)
Cells touched     = 1194818502 (1.19B)
Particle comms    = 16513675 (16.5M)
Boundary collides = 10388548 (10.4M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 3.01201e+07
Particle-moves/step: 8e+06
Cell-touches/particle/step: 4.97841
Particle comm iterations/step: 3
Particle fraction communicated: 0.068807
Particle fraction colliding with boundary: 0.0432856
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 500000 ave 501399 max 498999 min
Histogram: 2 3 1 3 1 2 2 0 0 2
Cells:      50000 ave 50000 max 50000 min
Histogram: 16 0 0 0 0 0 0 0 0 0
GhostCell: 6351.81 ave 9976 max 4366 min
Histogram: 4 0 4 3 0 0 3 1 0 1
EmptyCell: 0 ave 0 max 0 min
Histogram: 16 0 0 0 0 0 0 0 0 0
timestep 	    7.00E-9
run                 ${steps}
run                 100
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 49.0373 49.0373 49.0373
  grid      (ave,min,max) = 10.4318 10.1388 11.0763
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 59.469 59.1761 60.1136
Step CPU Np Natt Ncoll c_temp 
      30            0  8000000        0        0    273.06725 
      40  0.042283191  8000000        0        0    273.06725 
      50  0.083914257  8000000        0        0    273.06725 
      60   0.12574895  8000000        0        0    273.06725 
      70   0.16766244  8000000        0        0    273.06725 
      80   0.20946292  8000000        0        0    273.06725 
      90   0.25154739  8000000        0        0    273.06725 
     100   0.29369807  8000000        0        0    273.06725 
     110   0.33572361  8000000        0        0    273.06725 
     120   0.38353981  8000000        0        0    273.06725 
     130   0.42552621  8000000        0        0    273.06725 
Loop time of 0.425552 on 16 procs for 100 steps with 8000000 particles
Performance: 234.989 timesteps/s, 1.880 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.2801     | 0.29026    | 0.36177    |   3.6 | 68.21
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0          | 0          | 0          |   0.0 |  0.00
Comm    | 0.037853   | 0.047389   | 0.050715   |   1.5 | 11.14
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.020765   | 0.021115   | 0.022043   |   0.2 |  4.96
MPI Sync| 0.0038733  | 0.066772   | 0.076589   |   6.7 | 15.69
Other   |            | 1.976e-05  |            |       |  0.00

Particle moves    = 800000000 (800M)
Cells touched     = 1116177736 (1.12B)
Particle comms    = 5582746 (5.58M)
Boundary collides = 3463304 (3.46M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 1.17494e+08
Particle-moves/step: 8e+06
Cell-touches/particle/step: 1.39522
Particle comm iterations/step: 1
Particle fraction communicated: 0.00697843
Particle fraction colliding with boundary: 0.00432913
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 500000 ave 501372 max 498117 min
Histogram: 1 0 1 2 1 2 2 3 3 1
Cells:      50000 ave 50000 max 50000 min
Histogram: 16 0 0 0 0 0 0 0 0 0
GhostCell: 6351.81 ave 9976 max 4366 min
Histogram: 4 0 4 3 0 0 3 1 0 1
EmptyCell: 0 ave 0 max 0 min
Histogram: 16 0 0 0 0 0 0 0 0 0
