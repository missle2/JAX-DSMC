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
variable            lx equal 125*1.0e-5
variable            ly equal $y*1.0e-5
variable            ly equal 160*1.0e-5
variable            lz equal $z*1.0e-5
variable            lz equal 160*1.0e-5

variable            n equal 10*$x*$y*$z
variable            n equal 10*125*$y*$z
variable            n equal 10*125*160*$z
variable            n equal 10*125*160*160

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
create_box  	    0 0.00125 0 ${ly} 0 ${lz}
create_box  	    0 0.00125 0 0.0016 0 ${lz}
create_box  	    0 0.00125 0 0.0016 0 0.0016
Created orthogonal box = (0 0 0) to (0.00125 0.0016 0.0016)
create_grid 	    $x $y $z
create_grid 	    125 $y $z
create_grid 	    125 160 $z
create_grid 	    125 160 160
WARNING: Could not acquire nearby ghost cells b/c grid partition is not clumped (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/grid.cpp:486)
Created 3200000 child grid cells
  CPU time = 0.05367 secs
  create/ghost percent = 89.5017 10.4983

balance_grid        rcb part
Balance grid migrated 2803200 cells
  CPU time = 0.219928 secs
  reassign/sort/migrate/ghost percent = 22.4663 0.824365 28.4814 48.2279

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

create_particles    air n $n
create_particles    air n 32000000
Created 32000000 particles
  CPU time = 1.43181 secs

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
  particles (ave,min,max) = 399.174 399.174 399.174
  grid      (ave,min,max) = 77.5763 77.5763 77.5763
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 476.751 476.751 476.751
Step CPU Np Natt Ncoll c_temp 
       0            0 32000000        0        0    273.20796 
      30   0.43442857 32000000        0        0    273.20796 
Loop time of 0.434499 on 8 procs for 30 steps with 32000000 particles
Performance: 69.045 timesteps/s, 2.209 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.21211    | 0.21358    | 0.21527    |   0.2 | 49.16
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0.0078242  | 0.0082385  | 0.0087005  |   0.4 |  1.90
Comm    | 0.14867    | 0.15204    | 0.15638    |   0.6 | 34.99
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.044494   | 0.044644   | 0.044796   |   0.1 | 10.27
MPI Sync| 0.013316   | 0.015979   | 0.019846   |   1.7 |  3.68
Other   |            | 2.075e-05  |            |       |  0.00

Particle moves    = 960000000 (960M)
Cells touched     = 4775615592 (4.78B)
Particle comms    = 26888384 (26.9M)
Boundary collides = 26217019 (26.2M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.7618e+08
Particle-moves/step: 3.2e+07
Cell-touches/particle/step: 4.9746
Particle comm iterations/step: 3
Particle fraction communicated: 0.0280087
Particle fraction colliding with boundary: 0.0273094
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 4e+06 ave 4.00414e+06 max 3.9969e+06 min
Histogram: 1 0 2 1 1 1 1 0 0 1
Cells:      400000 ave 400000 max 400000 min
Histogram: 8 0 0 0 0 0 0 0 0 0
GhostCell: 30336 ave 30336 max 30336 min
Histogram: 8 0 0 0 0 0 0 0 0 0
EmptyCell: 0 ave 0 max 0 min
Histogram: 8 0 0 0 0 0 0 0 0 0
timestep 	    7.00E-9
run                 ${steps}
run                 1000
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 399.174 399.174 399.174
  grid      (ave,min,max) = 77.5763 77.5763 77.5763
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 476.751 476.751 476.751
Step CPU Np Natt Ncoll c_temp 
      30            0 32000000        0        0    273.20796 
     100    0.2682985 32000000        0        0    273.20796 
     200    0.6232901 32000000        0        0    273.20796 
     300   0.97286396 32000000        0        0    273.20796 
     400    1.3299539 32000000        0        0    273.20796 
     500    1.6798242 32000000        0        0    273.20796 
     600    2.0300308 32000000        0        0    273.20796 
     700    2.3852545 32000000        0        0    273.20796 
     800    2.7344187 32000000        0        0    273.20796 
     900    3.0833599 32000000        0        0    273.20796 
    1000    3.4377545 32000000        0        0    273.20796 
    1030     3.574758 32000000        0        0    273.20796 
Loop time of 3.57483 on 8 procs for 1000 steps with 32000000 particles
Performance: 279.734 timesteps/s, 8.951 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 1.9715     | 1.998      | 2.0205     |   1.3 | 55.89
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0.19666    | 0.20989    | 0.22354    |   2.8 |  5.87
Comm    | 0.79002    | 0.81242    | 0.83063    |   1.4 | 22.73
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.46232    | 0.464      | 0.46548    |   0.2 | 12.98
MPI Sync| 0.038579   | 0.090416   | 0.13478    |  11.8 |  2.53
Other   |            | 0.0001081  |            |       |  0.00

Particle moves    = 32000000000 (32B)
Cells touched     = 44701573879 (44.7B)
Particle comms    = 116474331 (116M)
Boundary collides = 87391019 (87.4M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 1.11893e+09
Particle-moves/step: 3.2e+07
Cell-touches/particle/step: 1.39692
Particle comm iterations/step: 1
Particle fraction communicated: 0.00363982
Particle fraction colliding with boundary: 0.00273097
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 4e+06 ave 4.00223e+06 max 3.99811e+06 min
Histogram: 1 2 0 0 2 1 0 0 1 1
Cells:      400000 ave 400000 max 400000 min
Histogram: 8 0 0 0 0 0 0 0 0 0
GhostCell: 30336 ave 30336 max 30336 min
Histogram: 8 0 0 0 0 0 0 0 0 0
EmptyCell: 0 ave 0 max 0 min
Histogram: 8 0 0 0 0 0 0 0 0 0
