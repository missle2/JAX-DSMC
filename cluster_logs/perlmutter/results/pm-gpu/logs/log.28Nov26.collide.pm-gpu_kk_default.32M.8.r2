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
  CPU time = 0.0559832 secs
  create/ghost percent = 90.0491 9.95087

balance_grid        rcb part
Balance grid migrated 2803200 cells
  CPU time = 0.223667 secs
  reassign/sort/migrate/ghost percent = 22.3706 0.808664 28.6658 48.1549

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

collide		    vss air ar.vss

create_particles    air n $n
create_particles    air n 32000000
Created 32000000 particles
  CPU time = 1.41142 secs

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
      30   0.59292908 32000000 32103601 22605049    273.12209 
Loop time of 0.593077 on 8 procs for 30 steps with 32000000 particles
Performance: 50.584 timesteps/s, 1.619 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.20719    | 0.20804    | 0.20914    |   0.1 | 35.08
Coll    | 0.083139   | 0.083371   | 0.083537   |   0.0 | 14.06
Sort    | 0.018235   | 0.019212   | 0.020234   |   0.6 |  3.24
Comm    | 0.22532    | 0.2325     | 0.23663    |   0.7 | 39.20
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.032518   | 0.03272    | 0.032898   |   0.1 |  5.52
MPI Sync| 0.011806   | 0.017217   | 0.024126   |   2.6 |  2.90
Other   |            | 2.107e-05  |            |       |  0.00

Particle moves    = 960000000 (960M)
Cells touched     = 4774954368 (4.77B)
Particle comms    = 26875616 (26.9M)
Boundary collides = 26213568 (26.2M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 929503934 (930M)
Collide occurs    = 674870156 (675M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.02335e+08
Particle-moves/step: 3.2e+07
Cell-touches/particle/step: 4.97391
Particle comm iterations/step: 3
Particle fraction communicated: 0.0279954
Particle fraction colliding with boundary: 0.0273058
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.968233
Collisions/particle/step: 0.70299
Reactions/particle/step: 0

Particles: 4e+06 ave 4.00211e+06 max 3.99789e+06 min
Histogram: 2 0 0 1 1 0 2 1 0 1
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
      30            0 32000000 32103601 22605049    273.12209 
     100   0.32485373 32000000  3070727  2259992    273.12209 
     200   0.76539157 32000000  3170671  2261624    273.12209 
     300     1.206806 32000000  3217672  2262491    273.12209 
     400    1.6484385 32000000  3243215  2260652    273.12209 
     500    2.0895856 32000000  3266114  2261137    273.12209 
     600       2.5297 32000000  3282584  2261248    273.12209 
     700     2.971656 32000000  3297332  2262711    273.12209 
     800     3.412162 32000000  3309475  2261926    273.12209 
     900    3.8541348 32000000  3318728  2262757    273.12209 
    1000    4.2954394 32000000  3328723  2263500    273.12209 
    1030    4.4500414 32000000  3330112  2263108    273.12209 
Loop time of 4.45018 on 8 procs for 1000 steps with 32000000 particles
Performance: 224.710 timesteps/s, 7.191 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 1.9671     | 1.9881     | 2.0103     |   1.2 | 44.68
Coll    | 0.59892    | 0.61224    | 0.63129    |   1.5 | 13.76
Sort    | 0.5132     | 0.54948    | 0.58484    |   4.7 | 12.35
Comm    | 0.79606    | 0.82207    | 0.83887    |   1.4 | 18.47
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.35174    | 0.35353    | 0.35512    |   0.2 |  7.94
MPI Sync| 0.038446   | 0.12463    | 0.19017    |  16.0 |  2.80
Other   |            | 8.283e-05  |            |       |  0.00

Particle moves    = 32000000000 (32B)
Cells touched     = 44699718303 (44.7B)
Particle comms    = 116451770 (116M)
Boundary collides = 87381528 (87.4M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 3238522959 (3.24B)
Collide occurs    = 2259925905 (2.26B)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 8.98839e+08
Particle-moves/step: 3.2e+07
Cell-touches/particle/step: 1.39687
Particle comm iterations/step: 1
Particle fraction communicated: 0.00363912
Particle fraction colliding with boundary: 0.00273067
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.101204
Collisions/particle/step: 0.0706227
Reactions/particle/step: 0

Particles: 4e+06 ave 4.00223e+06 max 3.99637e+06 min
Histogram: 1 0 0 0 0 3 1 1 0 2
Cells:      400000 ave 400000 max 400000 min
Histogram: 8 0 0 0 0 0 0 0 0 0
GhostCell: 30336 ave 30336 max 30336 min
Histogram: 8 0 0 0 0 0 0 0 0 0
EmptyCell: 0 ave 0 max 0 min
Histogram: 8 0 0 0 0 0 0 0 0 0
