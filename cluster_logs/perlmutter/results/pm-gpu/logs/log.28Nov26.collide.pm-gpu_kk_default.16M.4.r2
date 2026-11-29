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
variable            lx equal 100*1.0e-5
variable            ly equal $y*1.0e-5
variable            ly equal 125*1.0e-5
variable            lz equal $z*1.0e-5
variable            lz equal 128*1.0e-5

variable            n equal 10*$x*$y*$z
variable            n equal 10*100*$y*$z
variable            n equal 10*100*125*$z
variable            n equal 10*100*125*128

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
create_box  	    0 0.001 0 ${ly} 0 ${lz}
create_box  	    0 0.001 0 0.00125 0 ${lz}
create_box  	    0 0.001 0 0.00125 0 0.00128
Created orthogonal box = (0 0 0) to (0.001 0.00125 0.00128)
create_grid 	    $x $y $z
create_grid 	    100 $y $z
create_grid 	    100 125 $z
create_grid 	    100 125 128
WARNING: Could not acquire nearby ghost cells b/c grid partition is not clumped (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/grid.cpp:486)
Created 1600000 child grid cells
  CPU time = 0.0671564 secs
  create/ghost percent = 77.4253 22.5747

balance_grid        rcb part
Balance grid migrated 1203200 cells
  CPU time = 0.19983 secs
  reassign/sort/migrate/ghost percent = 23.8212 0.894026 25.3639 49.9209

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

collide		    vss air ar.vss

create_particles    air n $n
create_particles    air n 16000000
Created 16000000 particles
  CPU time = 1.43349 secs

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
  grid      (ave,min,max) = 75.5763 75.5763 75.5763
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 474.751 474.751 474.751
Step CPU Np Natt Ncoll c_temp 
       0            0 16000000        0        0    273.08808 
      30   0.44611512 16000000 16050309 11296653    273.08808 
Loop time of 0.446207 on 4 procs for 30 steps with 16000000 particles
Performance: 67.233 timesteps/s, 1.076 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.20316    | 0.20405    | 0.20548    |   0.2 | 45.73
Coll    | 0.083021   | 0.083175   | 0.083416   |   0.1 | 18.64
Sort    | 0.020135   | 0.020214   | 0.02028    |   0.0 |  4.53
Comm    | 0.099438   | 0.10056    | 0.10112    |   0.2 | 22.54
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.031913   | 0.03194    | 0.031969   |   0.0 |  7.16
MPI Sync| 0.0039444  | 0.00625    | 0.007529   |   1.7 |  1.40
Other   |            | 2.253e-05  |            |       |  0.01

Particle moves    = 480000000 (480M)
Cells touched     = 2384918310 (2.38B)
Particle comms    = 10508191 (10.5M)
Boundary collides = 16499323 (16.5M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 464767724 (465M)
Collide occurs    = 337419676 (337M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.68934e+08
Particle-moves/step: 1.6e+07
Cell-touches/particle/step: 4.96858
Particle comm iterations/step: 3
Particle fraction communicated: 0.0218921
Particle fraction colliding with boundary: 0.0343736
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.968266
Collisions/particle/step: 0.702958
Reactions/particle/step: 0

Particles: 4e+06 ave 4.00219e+06 max 3.99862e+06 min
Histogram: 2 0 0 0 1 0 0 0 0 1
Cells:      400000 ave 400000 max 400000 min
Histogram: 4 0 0 0 0 0 0 0 0 0
GhostCell: 16000 ave 16000 max 16000 min
Histogram: 4 0 0 0 0 0 0 0 0 0
EmptyCell: 0 ave 0 max 0 min
Histogram: 4 0 0 0 0 0 0 0 0 0
timestep 	    7.00E-9
run                 ${steps}
run                 1000
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 399.174 399.174 399.174
  grid      (ave,min,max) = 75.5763 75.5763 75.5763
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 474.751 474.751 474.751
Step CPU Np Natt Ncoll c_temp 
      30            0 16000000 16050309 11296653    273.08808 
     100   0.29260947 16000000  1535844  1130242    273.08808 
     200   0.68964193 16000000  1584421  1130818    273.08808 
     300    1.0861259 16000000  1607012  1130991    273.08808 
     400    1.4832357 16000000  1622009  1130604    273.08808 
     500    1.8828546 16000000  1632508  1130802    273.08808 
     600    2.2798203 16000000  1641397  1130175    273.08808 
     700    2.6797662 16000000  1647713  1130359    273.08808 
     800    3.0773779 16000000  1654188  1131382    273.08808 
     900    3.4746471 16000000  1660142  1131934    273.08808 
    1000    3.8728594 16000000  1664437  1131449    273.08808 
    1030    4.0145816 16000000  1664880  1130630    273.08808 
Loop time of 4.01465 on 4 procs for 1000 steps with 16000000 particles
Performance: 249.088 timesteps/s, 3.985 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 1.8789     | 1.8857     | 1.8924     |   0.4 | 46.97
Coll    | 0.58935    | 0.60332    | 0.62534    |   1.9 | 15.03
Sort    | 0.54376    | 0.5454     | 0.54741    |   0.2 | 13.59
Comm    | 0.58304    | 0.58836    | 0.59369    |   0.7 | 14.66
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.35122    | 0.35134    | 0.3515     |   0.0 |  8.75
MPI Sync| 0.027538   | 0.040388   | 0.053503   |   5.0 |  1.01
Other   |            | 0.000104   |            |       |  0.00

Particle moves    = 16000000000 (16B)
Cells touched     = 22338190708 (22.3B)
Particle comms    = 48285637 (48.3M)
Boundary collides = 55011023 (55M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 1619142625 (1.62B)
Collide occurs    = 1129972242 (1.13B)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 9.9635e+08
Particle-moves/step: 1.6e+07
Cell-touches/particle/step: 1.39614
Particle comm iterations/step: 1
Particle fraction communicated: 0.00301785
Particle fraction colliding with boundary: 0.00343819
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.101196
Collisions/particle/step: 0.0706233
Reactions/particle/step: 0

Particles: 4e+06 ave 4.00062e+06 max 3.99942e+06 min
Histogram: 1 0 1 0 0 0 1 0 0 1
Cells:      400000 ave 400000 max 400000 min
Histogram: 4 0 0 0 0 0 0 0 0 0
GhostCell: 16000 ave 16000 max 16000 min
Histogram: 4 0 0 0 0 0 0 0 0 0
EmptyCell: 0 ave 0 max 0 min
Histogram: 4 0 0 0 0 0 0 0 0 0
