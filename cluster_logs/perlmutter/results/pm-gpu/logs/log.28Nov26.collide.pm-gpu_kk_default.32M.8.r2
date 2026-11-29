SPARTA (24 Sep 2025)
KOKKOS mode is enabled (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/KOKKOS/kokkos.cpp:50)
  requested 4 GPU(s) per node
  requested 1 thread(s) per MPI task
Running on 8 MPI task(s)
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
  CPU time = 0.0558346 secs
  create/ghost percent = 89.9651 10.0349

balance_grid        rcb part
Balance grid migrated 2803200 cells
  CPU time = 0.273058 secs
  reassign/sort/migrate/ghost percent = 24.6218 2.44071 33.2197 39.7177

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

collide		    vss air ar.vss

create_particles    air n $n
create_particles    air n 32000000
Created 32000000 particles
  CPU time = 1.42911 secs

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
  grid      (ave,min,max) = 77.5763 77.5763 77.5763
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 476.751 476.751 476.751
Step CPU Np Natt Ncoll c_temp 
       0            0 32000000        0        0    273.12209 
      30   0.53472487 32000000 32103368 22597259    273.12209 
Loop time of 0.534861 on 8 procs for 30 steps with 32000000 particles
Performance: 56.089 timesteps/s, 1.795 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.20459    | 0.20706    | 0.20922    |   0.4 | 38.71
Coll    | 0.083041   | 0.083198   | 0.083396   |   0.0 | 15.56
Sort    | 0.019941   | 0.0206     | 0.02126    |   0.4 |  3.85
Comm    | 0.16604    | 0.17312    | 0.17743    |   0.9 | 32.37
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.032249   | 0.032273   | 0.032295   |   0.0 |  6.03
MPI Sync| 0.012885   | 0.018586   | 0.026471   |   3.2 |  3.47
Other   |            | 1.967e-05  |            |       |  0.00

Particle moves    = 960000000 (960M)
Cells touched     = 4774912759 (4.77B)
Particle comms    = 26876762 (26.9M)
Boundary collides = 26212922 (26.2M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 929509100 (930M)
Collide occurs    = 674865528 (675M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.24358e+08
Particle-moves/step: 3.2e+07
Cell-touches/particle/step: 4.97387
Particle comm iterations/step: 3
Particle fraction communicated: 0.0279966
Particle fraction colliding with boundary: 0.0273051
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.968239
Collisions/particle/step: 0.702985
Reactions/particle/step: 0

Particles: 4e+06 ave 4.00207e+06 max 3.99863e+06 min
Histogram: 2 0 2 1 1 0 0 1 0 1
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
      30            0 32000000 32103368 22597259    273.12209 
     100   0.32321008 32000000  3071613  2261179    273.12209 
     200   0.76414479 32000000  3167968  2261037    273.12209 
     300    1.2051433 32000000  3216162  2261544    273.12209 
     400    1.6480021 32000000  3244619  2261108    273.12209 
     500    2.0898917 32000000  3267121  2262117    273.12209 
     600    2.5302232 32000000  3282780  2261807    273.12209 
     700     2.970325 32000000  3297906  2262275    273.12209 
     800    3.4114787 32000000  3307493  2261206    273.12209 
     900    3.8533965 32000000  3319675  2262027    273.12209 
    1000    4.2947898 32000000  3328434  2262692    273.12209 
    1030    4.4504629 32000000  3328179  2261470    273.12209 
Loop time of 4.45061 on 8 procs for 1000 steps with 32000000 particles
Performance: 224.688 timesteps/s, 7.190 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 1.9937     | 2.0033     | 2.0154     |   0.5 | 45.01
Coll    | 0.61216    | 0.62104    | 0.63541    |   0.9 | 13.95
Sort    | 0.58056    | 0.58261    | 0.58554    |   0.2 | 13.09
Comm    | 0.78729    | 0.81287    | 0.82852    |   1.4 | 18.26
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.35502    | 0.35545    | 0.35597    |   0.0 |  7.99
MPI Sync| 0.04797    | 0.075246   | 0.10713    |   6.7 |  1.69
Other   |            | 8.375e-05  |            |       |  0.00

Particle moves    = 32000000000 (32B)
Cells touched     = 44699699217 (44.7B)
Particle comms    = 116458286 (116M)
Boundary collides = 87380414 (87.4M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 3238418596 (3.24B)
Collide occurs    = 2259965352 (2.26B)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 8.98753e+08
Particle-moves/step: 3.2e+07
Cell-touches/particle/step: 1.39687
Particle comm iterations/step: 1
Particle fraction communicated: 0.00363932
Particle fraction colliding with boundary: 0.00273064
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.101201
Collisions/particle/step: 0.0706239
Reactions/particle/step: 0

Particles: 4e+06 ave 4.00161e+06 max 3.99782e+06 min
Histogram: 1 0 1 0 2 0 1 0 1 2
Cells:      400000 ave 400000 max 400000 min
Histogram: 8 0 0 0 0 0 0 0 0 0
GhostCell: 30336 ave 30336 max 30336 min
Histogram: 8 0 0 0 0 0 0 0 0 0
EmptyCell: 0 ave 0 max 0 min
Histogram: 8 0 0 0 0 0 0 0 0 0
