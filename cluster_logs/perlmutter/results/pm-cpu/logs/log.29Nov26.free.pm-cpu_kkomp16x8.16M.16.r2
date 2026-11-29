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
global              particle/reorder 0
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
  CPU time = 0.0146386 secs
  create/ghost percent = 93.8921 6.10786

balance_grid        rcb part
Balance grid migrated 1496832 cells
  CPU time = 0.0839164 secs
  reassign/sort/migrate/ghost percent = 29.7376 0.563343 28.5593 41.1397

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

create_particles    air n $n
create_particles    air n 16000000
Created 16000000 particles
  CPU time = 0.296152 secs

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
  particles (ave,min,max) = 95.5595 95.5595 95.5595
  grid      (ave,min,max) = 19.7013 19.7013 19.7013
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 115.261 115.261 115.261
Step CPU Np Natt Ncoll c_temp 
       0            0 16000000        0        0    273.11328 
      10   0.32870193 16000000        0        0    273.11328 
      20   0.65251239 16000000        0        0    273.11328 
      30    0.9912498 16000000        0        0    273.11328 
Loop time of 0.991274 on 16 procs for 30 steps with 16000000 particles
Performance: 30.264 timesteps/s, 484.226 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.69259    | 0.71133    | 0.73414    |   1.8 | 71.76
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0          | 0          | 0          |   0.0 |  0.00
Comm    | 0.19968    | 0.21938    | 0.22759    |   1.5 | 22.13
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.01482    | 0.014827   | 0.014844   |   0.0 |  1.50
MPI Sync| 0.018035   | 0.045652   | 0.082306   |   9.4 |  4.61
Other   |            | 7.915e-05  |            |       |  0.01

Particle moves    = 480000000 (480M)
Cells touched     = 2391296290 (2.39B)
Particle comms    = 26601848 (26.6M)
Boundary collides = 16503754 (16.5M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 3.02641e+07
Particle-moves/step: 1.6e+07
Cell-touches/particle/step: 4.98187
Particle comm iterations/step: 3
Particle fraction communicated: 0.0554205
Particle fraction colliding with boundary: 0.0343828
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 1e+06 ave 1.00172e+06 max 998618 min
Histogram: 2 0 2 3 4 0 2 2 0 1
Cells:      100000 ave 100000 max 100000 min
Histogram: 16 0 0 0 0 0 0 0 0 0
GhostCell: 10160 ave 14240 max 7712 min
Histogram: 8 0 0 0 0 4 0 0 0 4
EmptyCell: 0 ave 0 max 0 min
Histogram: 16 0 0 0 0 0 0 0 0 0
timestep 	    7.00E-9
run                 ${steps}
run                 100
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 96.1567 95.5595 105.115
  grid      (ave,min,max) = 19.7013 19.7013 19.7013
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 115.858 115.261 124.817
Step CPU Np Natt Ncoll c_temp 
      30            0 16000000        0        0    273.11328 
      40    0.1036685 16000000        0        0    273.11328 
      50   0.20244376 16000000        0        0    273.11328 
      60   0.30042716 16000000        0        0    273.11328 
      70   0.39948075 16000000        0        0    273.11328 
      80   0.49808947 16000000        0        0    273.11328 
      90   0.61136386 16000000        0        0    273.11328 
     100   0.70936997 16000000        0        0    273.11328 
     110   0.80808388 16000000        0        0    273.11328 
     120   0.90710315 16000000        0        0    273.11328 
     130    1.0206708 16000000        0        0    273.11328 
Loop time of 1.02069 on 16 procs for 100 steps with 16000000 particles
Performance: 97.973 timesteps/s, 1.568 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.83813    | 0.84712    | 0.85537    |   0.5 | 82.99
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0          | 0          | 0          |   0.0 |  0.00
Comm    | 0.090698   | 0.1011     | 0.10757    |   1.6 |  9.91
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.044453   | 0.0447     | 0.045501   |   0.1 |  4.38
MPI Sync| 0.015374   | 0.027746   | 0.042963   |   5.3 |  2.72
Other   |            | 2.298e-05  |            |       |  0.00

Particle moves    = 1600000000 (1.6B)
Cells touched     = 2233845596 (2.23B)
Particle comms    = 10510954 (10.5M)
Boundary collides = 5504422 (5.5M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 9.79725e+07
Particle-moves/step: 1.6e+07
Cell-touches/particle/step: 1.39615
Particle comm iterations/step: 1
Particle fraction communicated: 0.00656935
Particle fraction colliding with boundary: 0.00344026
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 1e+06 ave 1.00205e+06 max 998023 min
Histogram: 1 2 0 4 2 2 1 0 2 2
Cells:      100000 ave 100000 max 100000 min
Histogram: 16 0 0 0 0 0 0 0 0 0
GhostCell: 10160 ave 14240 max 7712 min
Histogram: 8 0 0 0 0 4 0 0 0 4
EmptyCell: 0 ave 0 max 0 min
Histogram: 16 0 0 0 0 0 0 0 0 0
