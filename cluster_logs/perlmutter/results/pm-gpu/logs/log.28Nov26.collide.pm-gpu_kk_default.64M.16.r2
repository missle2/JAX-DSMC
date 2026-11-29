SPARTA (24 Sep 2025)
KOKKOS mode is enabled (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/KOKKOS/kokkos.cpp:50)
  requested 4 GPU(s) per node
  requested 1 thread(s) per MPI task
Running on 16 MPI task(s)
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
variable            lx equal 160*1.0e-5
variable            ly equal $y*1.0e-5
variable            ly equal 200*1.0e-5
variable            lz equal $z*1.0e-5
variable            lz equal 200*1.0e-5

variable            n equal 10*$x*$y*$z
variable            n equal 10*160*$y*$z
variable            n equal 10*160*200*$z
variable            n equal 10*160*200*200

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
create_box  	    0 0.0016 0 ${ly} 0 ${lz}
create_box  	    0 0.0016 0 0.002 0 ${lz}
create_box  	    0 0.0016 0 0.002 0 0.002
Created orthogonal box = (0 0 0) to (0.0016 0.002 0.002)
create_grid 	    $x $y $z
create_grid 	    160 $y $z
create_grid 	    160 200 $z
create_grid 	    160 200 200
WARNING: Could not acquire nearby ghost cells b/c grid partition is not clumped (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/grid.cpp:486)
Created 6400000 child grid cells
  CPU time = 0.0581949 secs
  create/ghost percent = 90.1601 9.83985

balance_grid        rcb part
Balance grid migrated 6000000 cells
  CPU time = 0.248511 secs
  reassign/sort/migrate/ghost percent = 22.1884 0.733571 24.1511 52.927

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

collide		    vss air ar.vss

create_particles    air n $n
create_particles    air n 64000000
Created 64000000 particles
  CPU time = 1.42281 secs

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
  particles (ave,min,max) = 399.174 399.174 399.174
  grid      (ave,min,max) = 77.0763 76.5763 77.5763
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 476.251 475.751 476.751
Step CPU Np Natt Ncoll c_temp 
       0            0 64000000        0        0    273.15156 
      30   0.67078339 64000000 64198638 45196921    273.15156 
Loop time of 0.670969 on 16 procs for 30 steps with 64000000 particles
Performance: 44.711 timesteps/s, 2.862 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.21096    | 0.2181     | 0.22757    |   1.0 | 32.51
Coll    | 0.082484   | 0.083087   | 0.084297   |   0.2 | 12.38
Sort    | 0.019774   | 0.021438   | 0.025994   |   1.4 |  3.20
Comm    | 0.21565    | 0.24186    | 0.2688     |   3.1 | 36.05
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.033547   | 0.033591   | 0.033625   |   0.0 |  5.01
MPI Sync| 0.04344    | 0.072866   | 0.10821    |   6.8 | 10.86
Other   |            | 1.751e-05  |            |       |  0.00

Particle moves    = 1920000000 (1.92B)
Cells touched     = 9574733501 (9.57B)
Particle comms    = 66579356 (66.6M)
Boundary collides = 41551415 (41.6M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 1859021728 (1.86B)
Collide occurs    = 1349744212 (1.35B)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 1.78846e+08
Particle-moves/step: 6.4e+07
Cell-touches/particle/step: 4.98684
Particle comm iterations/step: 3
Particle fraction communicated: 0.0346767
Particle fraction colliding with boundary: 0.0216414
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.96824
Collisions/particle/step: 0.702992
Reactions/particle/step: 0

Particles: 4e+06 ave 4.00284e+06 max 3.99751e+06 min
Histogram: 1 2 1 3 1 2 3 2 0 1
Cells:      400000 ave 400000 max 400000 min
Histogram: 16 0 0 0 0 0 0 0 0 0
GhostCell: 26523 ave 30664 max 22382 min
Histogram: 8 0 0 0 0 0 0 0 0 8
EmptyCell: 0 ave 0 max 0 min
Histogram: 16 0 0 0 0 0 0 0 0 0
timestep 	    7.00E-9
run                 ${steps}
run                 1000
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 399.174 399.174 399.174
  grid      (ave,min,max) = 77.0763 76.5763 77.5763
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 476.251 475.751 476.751
Step CPU Np Natt Ncoll c_temp 
      30            0 64000000 64198638 45196921    273.15156 
     100   0.32828635 64000000  6143939  4520411    273.15156 
     200   0.77555564 64000000  6338977  4523532    273.15156 
     300    1.2260852 64000000  6431276  4523195    273.15156 
     400    1.6753517 64000000  6491186  4523724    273.15156 
     500    2.1238421 64000000  6530698  4522630    273.15156 
     600      2.57173 64000000  6566734  4524164    273.15156 
     700    3.0202215 64000000  6592017  4524222    273.15156 
     800    3.4688048 64000000  6617742  4526251    273.15156 
     900    3.9168314 64000000  6636127  4523043    273.15156 
    1000    4.3659082 64000000  6654678  4522164    273.15156 
    1030    4.5236677 64000000  6659406  4524059    273.15156 
Loop time of 4.52386 on 16 procs for 1000 steps with 64000000 particles
Performance: 221.050 timesteps/s, 14.147 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 1.873      | 1.8894     | 1.9163     |   0.8 | 41.77
Coll    | 0.58662    | 0.60206    | 0.62771    |   1.8 | 13.31
Sort    | 0.52461    | 0.53424    | 0.54164    |   0.7 | 11.81
Comm    | 0.85924    | 1.0022     | 1.0475     |   4.3 | 22.15
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.36633    | 0.36697    | 0.36858    |   0.1 |  8.11
MPI Sync| 0.079846   | 0.12886    | 0.29352    |  13.8 |  2.85
Other   |            | 8.585e-05  |            |       |  0.00

Particle moves    = 64000000000 (64B)
Cells touched     = 89437141874 (89.4B)
Particle comms    = 223561046 (224M)
Boundary collides = 138526331 (139M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 6477065611 (6.48B)
Collide occurs    = 4520040435 (4.52B)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 8.84201e+08
Particle-moves/step: 6.4e+07
Cell-touches/particle/step: 1.39746
Particle comm iterations/step: 1
Particle fraction communicated: 0.00349314
Particle fraction colliding with boundary: 0.00216447
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.101204
Collisions/particle/step: 0.0706256
Reactions/particle/step: 0

Particles: 4e+06 ave 4.00312e+06 max 3.9953e+06 min
Histogram: 1 0 0 3 2 3 1 2 1 3
Cells:      400000 ave 400000 max 400000 min
Histogram: 16 0 0 0 0 0 0 0 0 0
GhostCell: 26523 ave 30664 max 22382 min
Histogram: 8 0 0 0 0 0 0 0 0 8
EmptyCell: 0 ave 0 max 0 min
Histogram: 16 0 0 0 0 0 0 0 0 0
