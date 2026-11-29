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
  CPU time = 0.0579723 secs
  create/ghost percent = 90.3814 9.61863

balance_grid        rcb part
Balance grid migrated 2803200 cells
  CPU time = 0.24875 secs
  reassign/sort/migrate/ghost percent = 28.8084 2.97869 25.1484 43.0645

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

create_particles    air n $n
create_particles    air n 32000000
Created 32000000 particles
  CPU time = 1.38838 secs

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
      30   0.41481343 32000000        0        0    273.20796 
Loop time of 0.414881 on 8 procs for 30 steps with 32000000 particles
Performance: 72.310 timesteps/s, 2.314 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.21298    | 0.21372    | 0.21502    |   0.2 | 51.51
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0.0084757  | 0.0086707  | 0.0087824  |   0.1 |  2.09
Comm    | 0.14276    | 0.14476    | 0.14649    |   0.3 | 34.89
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.032824   | 0.032837   | 0.032845   |   0.0 |  7.91
MPI Sync| 0.012774   | 0.014874   | 0.017065   |   1.0 |  3.59
Other   |            | 1.571e-05  |            |       |  0.00

Particle moves    = 960000000 (960M)
Cells touched     = 4775621353 (4.78B)
Particle comms    = 26883508 (26.9M)
Boundary collides = 26213414 (26.2M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.8924e+08
Particle-moves/step: 3.2e+07
Cell-touches/particle/step: 4.97461
Particle comm iterations/step: 3
Particle fraction communicated: 0.0280037
Particle fraction colliding with boundary: 0.0273056
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 4e+06 ave 4.0027e+06 max 3.99635e+06 min
Histogram: 1 0 0 1 1 1 1 1 1 1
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
     100   0.25509352 32000000        0        0    273.20796 
     200    0.5983574 32000000        0        0    273.20796 
     300   0.94302518 32000000        0        0    273.20796 
     400    1.2853248 32000000        0        0    273.20796 
     500    1.6280223 32000000        0        0    273.20796 
     600    1.9704402 32000000        0        0    273.20796 
     700     2.312595 32000000        0        0    273.20796 
     800    2.6554333 32000000        0        0    273.20796 
     900    2.9980128 32000000        0        0    273.20796 
    1000    3.3405834 32000000        0        0    273.20796 
    1030     3.466854 32000000        0        0    273.20796 
Loop time of 3.46692 on 8 procs for 1000 steps with 32000000 particles
Performance: 288.440 timesteps/s, 9.230 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 1.9988     | 2.0105     | 2.0251     |   0.6 | 57.99
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0.22203    | 0.2229     | 0.2234     |   0.1 |  6.43
Comm    | 0.77934    | 0.80287    | 0.81632    |   1.2 | 23.16
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.36269    | 0.36276    | 0.36289    |   0.0 | 10.46
MPI Sync| 0.039795   | 0.067797   | 0.091893   |   5.9 |  1.96
Other   |            | 0.0001051  |            |       |  0.00

Particle moves    = 32000000000 (32B)
Cells touched     = 44701575089 (44.7B)
Particle comms    = 116470837 (116M)
Boundary collides = 87389809 (87.4M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 1.15376e+09
Particle-moves/step: 3.2e+07
Cell-touches/particle/step: 1.39692
Particle comm iterations/step: 1
Particle fraction communicated: 0.00363971
Particle fraction colliding with boundary: 0.00273093
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 4e+06 ave 4.00166e+06 max 3.99772e+06 min
Histogram: 2 0 0 0 0 2 0 1 1 2
Cells:      400000 ave 400000 max 400000 min
Histogram: 8 0 0 0 0 0 0 0 0 0
GhostCell: 30336 ave 30336 max 30336 min
Histogram: 8 0 0 0 0 0 0 0 0 0
EmptyCell: 0 ave 0 max 0 min
Histogram: 8 0 0 0 0 0 0 0 0 0
