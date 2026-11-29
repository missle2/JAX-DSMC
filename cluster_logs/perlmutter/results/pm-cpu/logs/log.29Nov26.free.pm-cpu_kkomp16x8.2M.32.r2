SPARTA (24 Sep 2025)
KOKKOS mode is enabled (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/KOKKOS/kokkos.cpp:50)
  requested 0 GPU(s) per node
  requested 8 thread(s) per MPI task
Running on 32 MPI task(s)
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
global              particle/reorder 0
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
  CPU time = 0.001462 secs
  create/ghost percent = 77.5974 22.4026

balance_grid        rcb part
Balance grid migrated 193835 cells
  CPU time = 0.018654 secs
  reassign/sort/migrate/ghost percent = 52.1616 0.104685 18.2298 29.504

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

create_particles    air n $n
create_particles    air n 2000000
Created 2000000 particles
  CPU time = 0.0160531 secs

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
  grid      (ave,min,max) = 1.89465 1.51379 2.45129
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 8.14465 7.76379 8.70129
Step CPU Np Natt Ncoll c_temp 
       0            0  2000000        0        0    273.18863 
      10  0.039189319  2000000        0        0    273.18863 
      20  0.072719915  2000000        0        0    273.18863 
      30   0.10549248  2000000        0        0    273.18863 
Loop time of 0.10551 on 32 procs for 30 steps with 2000000 particles
Performance: 284.333 timesteps/s, 568.665 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.047603   | 0.050201   | 0.053573   |   0.8 | 47.58
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0          | 0          | 0          |   0.0 |  0.00
Comm    | 0.032993   | 0.042125   | 0.047136   |   1.4 | 39.92
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.00043853 | 0.00045083 | 0.00046389 |   0.0 |  0.43
MPI Sync| 0.0056263  | 0.012633   | 0.023742   |   3.3 | 11.97
Other   |            | 0.0001002  |            |       |  0.09

Particle moves    = 60000000 (60M)
Cells touched     = 298865726 (299M)
Particle comms    = 9318163 (9.32M)
Boundary collides = 4194018 (4.19M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 1.77708e+07
Particle-moves/step: 2e+06
Cell-touches/particle/step: 4.9811
Particle comm iterations/step: 3.03333
Particle fraction communicated: 0.155303
Particle fraction colliding with boundary: 0.0699003
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 62500 ave 62910 max 62036 min
Histogram: 1 3 2 3 3 10 0 5 2 3
Cells:      6250 ave 6250 max 6250 min
Histogram: 32 0 0 0 0 0 0 0 0 0
GhostCell: 2020.44 ave 2720 max 1394 min
Histogram: 6 0 3 0 10 3 0 5 0 5
EmptyCell: 0 ave 0 max 0 min
Histogram: 32 0 0 0 0 0 0 0 0 0
timestep 	    7.00E-9
run                 ${steps}
run                 100
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 6.25 6.25 6.25
  grid      (ave,min,max) = 1.89465 1.51379 2.45129
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 8.14465 7.76379 8.70129
Step CPU Np Natt Ncoll c_temp 
      30            0  2000000        0        0    273.18863 
      40  0.007354367  2000000        0        0    273.18863 
      50  0.014262797  2000000        0        0    273.18863 
      60  0.021128835  2000000        0        0    273.18863 
      70  0.027739798  2000000        0        0    273.18863 
      80  0.034223503  2000000        0        0    273.18863 
      90  0.040689734  2000000        0        0    273.18863 
     100  0.047100488  2000000        0        0    273.18863 
     110  0.053874487  2000000        0        0    273.18863 
     120  0.060332783  2000000        0        0    273.18863 
     130  0.067184292  2000000        0        0    273.18863 
Loop time of 0.0672027 on 32 procs for 100 steps with 2000000 particles
Performance: 1488.034 timesteps/s, 2.976 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.037585   | 0.039436   | 0.042062   |   0.6 | 58.68
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0          | 0          | 0          |   0.0 |  0.00
Comm    | 0.01398    | 0.018936   | 0.021201   |   1.1 | 28.18
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.0014411  | 0.0016854  | 0.002152   |   0.4 |  2.51
MPI Sync| 0.0038421  | 0.0071371  | 0.013089   |   2.5 | 10.62
Other   |            | 7.342e-06  |            |       |  0.01

Particle moves    = 200000000 (200M)
Cells touched     = 278532236 (279M)
Particle comms    = 3993492 (3.99M)
Boundary collides = 1399003 (1.4M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 9.30021e+07
Particle-moves/step: 2e+06
Cell-touches/particle/step: 1.39266
Particle comm iterations/step: 1
Particle fraction communicated: 0.0199675
Particle fraction colliding with boundary: 0.00699502
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 62500 ave 62978 max 62101 min
Histogram: 3 5 2 4 6 3 1 3 3 2
Cells:      6250 ave 6250 max 6250 min
Histogram: 32 0 0 0 0 0 0 0 0 0
GhostCell: 2020.44 ave 2720 max 1394 min
Histogram: 6 0 3 0 10 3 0 5 0 5
EmptyCell: 0 ave 0 max 0 min
Histogram: 32 0 0 0 0 0 0 0 0 0
