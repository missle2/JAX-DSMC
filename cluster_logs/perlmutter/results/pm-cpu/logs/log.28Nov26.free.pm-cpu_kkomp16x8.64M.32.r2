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
global              particle/reorder 0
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
  CPU time = 0.0286301 secs
  create/ghost percent = 91.1294 8.87059

balance_grid        rcb part
Balance grid migrated 6200000 cells
  CPU time = 0.192096 secs
  reassign/sort/migrate/ghost percent = 25.2041 0.704985 30.6258 43.4651

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

create_particles    air n $n
create_particles    air n 64000000
Created 64000000 particles
  CPU time = 0.623541 secs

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
  particles (ave,min,max) = 204.84 204.84 204.84
  grid      (ave,min,max) = 38.1232 37.8888 38.8263
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 242.963 242.729 243.666
Step CPU Np Natt Ncoll c_temp 
       0            0 64000000        0        0    273.15695 
      10   0.67880793 64000000        0        0    273.15695 
      20    1.3509912 64000000        0        0    273.15695 
      30    2.0216233 64000000        0        0    273.15695 
Loop time of 2.02166 on 32 procs for 30 steps with 64000000 particles
Performance: 14.839 timesteps/s, 949.716 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 1.5118     | 1.5303     | 1.5596     |   1.1 | 75.70
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0          | 0          | 0          |   0.0 |  0.00
Comm    | 0.33218    | 0.38339    | 0.40606    |   2.3 | 18.96
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.029498   | 0.029511   | 0.02956    |   0.0 |  1.46
MPI Sync| 0.03751    | 0.078335   | 0.14754    |   8.4 |  3.87
Other   |            | 9.624e-05  |            |       |  0.00

Particle moves    = 1920000000 (1.92B)
Cells touched     = 9585839376 (9.59B)
Particle comms    = 91595234 (91.6M)
Boundary collides = 41562145 (41.6M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.96786e+07
Particle-moves/step: 6.4e+07
Cell-touches/particle/step: 4.99262
Particle comm iterations/step: 3
Particle fraction communicated: 0.0477059
Particle fraction colliding with boundary: 0.021647
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 2e+06 ave 2.00224e+06 max 1.99705e+06 min
Histogram: 1 0 6 4 4 0 5 6 2 4
Cells:      200000 ave 200000 max 200000 min
Histogram: 32 0 0 0 0 0 0 0 0 0
GhostCell: 17484.5 ave 21728 max 13282 min
Histogram: 8 0 0 0 16 0 0 0 0 8
EmptyCell: 0 ave 0 max 0 min
Histogram: 32 0 0 0 0 0 0 0 0 0
timestep 	    7.00E-9
run                 ${steps}
run                 100
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 204.84 204.84 204.84
  grid      (ave,min,max) = 38.1232 37.8888 38.8263
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 242.963 242.729 243.666
Step CPU Np Natt Ncoll c_temp 
      30            0 64000000        0        0    273.15695 
      40   0.22691263 64000000        0        0    273.15695 
      50   0.45654432 64000000        0        0    273.15695 
      60   0.68263438 64000000        0        0    273.15695 
      70   0.90890859 64000000        0        0    273.15695 
      80    1.1379025 64000000        0        0    273.15695 
      90    1.3633295 64000000        0        0    273.15695 
     100    1.5897232 64000000        0        0    273.15695 
     110    1.8161912 64000000        0        0    273.15695 
     120    2.0424746 64000000        0        0    273.15695 
     130     2.268536 64000000        0        0    273.15695 
Loop time of 2.26857 on 32 procs for 100 steps with 64000000 particles
Performance: 44.081 timesteps/s, 2.821 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 1.974      | 1.9913     | 2.0042     |   0.5 | 87.78
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0          | 0          | 0          |   0.0 |  0.00
Comm    | 0.12188    | 0.14356    | 0.15041    |   1.6 |  6.33
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.094926   | 0.095696   | 0.097849   |   0.2 |  4.22
MPI Sync| 0.023838   | 0.037987   | 0.060931   |   5.2 |  1.67
Other   |            | 3.531e-05  |            |       |  0.00

Particle moves    = 6400000000 (6.4B)
Cells touched     = 8943742025 (8.94B)
Particle comms    = 30857375 (30.9M)
Boundary collides = 13851930 (13.9M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 8.81614e+07
Particle-moves/step: 6.4e+07
Cell-touches/particle/step: 1.39746
Particle comm iterations/step: 1
Particle fraction communicated: 0.00482146
Particle fraction colliding with boundary: 0.00216436
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 2e+06 ave 2.00251e+06 max 1.99683e+06 min
Histogram: 1 1 3 2 5 7 5 3 2 3
Cells:      200000 ave 200000 max 200000 min
Histogram: 32 0 0 0 0 0 0 0 0 0
GhostCell: 17484.5 ave 21728 max 13282 min
Histogram: 8 0 0 0 16 0 0 0 0 8
EmptyCell: 0 ave 0 max 0 min
Histogram: 32 0 0 0 0 0 0 0 0 0
