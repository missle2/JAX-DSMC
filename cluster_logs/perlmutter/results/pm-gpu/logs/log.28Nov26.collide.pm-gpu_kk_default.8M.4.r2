SPARTA (24 Sep 2025)
KOKKOS mode is enabled (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/KOKKOS/kokkos.cpp:50)
  requested 4 GPU(s) per node
  requested 1 thread(s) per MPI task
Running on 4 MPI task(s)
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
global              particle/reorder 10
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
  CPU time = 0.0283024 secs
  create/ghost percent = 91.9515 8.04851

balance_grid        rcb part
Balance grid migrated 600000 cells
  CPU time = 0.0959388 secs
  reassign/sort/migrate/ghost percent = 28.1829 0.893738 29.5434 41.3799

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

collide		    vss air ar.vss

create_particles    air n $n
create_particles    air n 8000000
Created 8000000 particles
  CPU time = 0.751765 secs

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
  particles (ave,min,max) = 204.84 204.84 204.84
  grid      (ave,min,max) = 38.5763 38.5763 38.5763
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 243.416 243.416 243.416
Step CPU Np Natt Ncoll c_temp 
       0            0  8000000        0        0    273.02392 
      30   0.26743706  8000000  8025234  5648354    273.02392 
Loop time of 0.26752 on 4 procs for 30 steps with 8000000 particles
Performance: 112.141 timesteps/s, 897.128 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.11329    | 0.11343    | 0.11356    |   0.0 | 42.40
Coll    | 0.044658   | 0.044748   | 0.044976   |   0.1 | 16.73
Sort    | 0.010493   | 0.010554   | 0.010602   |   0.0 |  3.95
Comm    | 0.074604   | 0.07599    | 0.077859   |   0.5 | 28.41
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.016936   | 0.016943   | 0.016948   |   0.0 |  6.33
MPI Sync| 0.0040006  | 0.0058363  | 0.0073985  |   1.8 |  2.18
Other   |            | 1.958e-05  |            |       |  0.01

Particle moves    = 240000000 (240M)
Cells touched     = 1191151645 (1.19B)
Particle comms    = 6362078 (6.36M)
Boundary collides = 10383505 (10.4M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 232347637 (232M)
Collide occurs    = 168695040 (169M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.24282e+08
Particle-moves/step: 8e+06
Cell-touches/particle/step: 4.96313
Particle comm iterations/step: 3
Particle fraction communicated: 0.0265087
Particle fraction colliding with boundary: 0.0432646
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.968115
Collisions/particle/step: 0.702896
Reactions/particle/step: 0

Particles: 2e+06 ave 2.00131e+06 max 1.99786e+06 min
Histogram: 1 0 0 0 0 0 1 0 1 1
Cells:      200000 ave 200000 max 200000 min
Histogram: 4 0 0 0 0 0 0 0 0 0
GhostCell: 8080 ave 8080 max 8080 min
Histogram: 4 0 0 0 0 0 0 0 0 0
EmptyCell: 0 ave 0 max 0 min
Histogram: 4 0 0 0 0 0 0 0 0 0
timestep 	    7.00E-9
run                 ${steps}
run                 1000
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 204.84 204.84 204.84
  grid      (ave,min,max) = 38.5763 38.5763 38.5763
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 243.416 243.416 243.416
Step CPU Np Natt Ncoll c_temp 
      30            0  8000000  8025234  5648354    273.02392 
     100   0.16906026  8000000   768064   565094    273.02392 
     200   0.39600434  8000000   792240   565532    273.02392 
     300   0.62155318  8000000   805107   565808    273.02392 
     400   0.84795651  8000000   810627   564746    273.02392 
     500    1.0760753  8000000   816407   565260    273.02392 
     600    1.3024379  8000000   820829   564810    273.02392 
     700    1.5296931  8000000   824039   566028    273.02392 
     800    1.7559448  8000000   827548   565790    273.02392 
     900    1.9834132  8000000   829278   564588    273.02392 
    1000    2.2099166  8000000   831752   565068    273.02392 
    1030    2.2896339  8000000   832334   564667    273.02392 
Loop time of 2.2897 on 4 procs for 1000 steps with 8000000 particles
Performance: 436.738 timesteps/s, 3.494 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.98053    | 0.98326    | 0.9858     |   0.2 | 42.94
Coll    | 0.34185    | 0.34617    | 0.35056    |   0.7 | 15.12
Sort    | 0.28533    | 0.28658    | 0.28722    |   0.1 | 12.52
Comm    | 0.44801    | 0.45608    | 0.46137    |   0.8 | 19.92
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.18516    | 0.18529    | 0.18539    |   0.0 |  8.09
MPI Sync| 0.023332   | 0.032222   | 0.040864   |   3.8 |  1.41
Other   |            | 9.079e-05  |            |       |  0.00

Particle moves    = 8000000000 (8B)
Cells touched     = 11161551476 (11.2B)
Particle comms    = 21293699 (21.3M)
Boundary collides = 34626469 (34.6M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 809591545 (810M)
Collide occurs    = 564980063 (565M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 8.73476e+08
Particle-moves/step: 8e+06
Cell-touches/particle/step: 1.39519
Particle comm iterations/step: 1
Particle fraction communicated: 0.00266171
Particle fraction colliding with boundary: 0.00432831
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.101199
Collisions/particle/step: 0.0706225
Reactions/particle/step: 0

Particles: 2e+06 ave 2.00214e+06 max 1.99897e+06 min
Histogram: 2 0 1 0 0 0 0 0 0 1
Cells:      200000 ave 200000 max 200000 min
Histogram: 4 0 0 0 0 0 0 0 0 0
GhostCell: 8080 ave 8080 max 8080 min
Histogram: 4 0 0 0 0 0 0 0 0 0
EmptyCell: 0 ave 0 max 0 min
Histogram: 4 0 0 0 0 0 0 0 0 0
