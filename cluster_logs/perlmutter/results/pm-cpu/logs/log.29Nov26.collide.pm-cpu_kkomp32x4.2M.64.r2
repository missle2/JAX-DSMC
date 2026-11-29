SPARTA (24 Sep 2025)
KOKKOS mode is enabled (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/KOKKOS/kokkos.cpp:50)
  requested 0 GPU(s) per node
  requested 4 thread(s) per MPI task
Running on 64 MPI task(s)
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
  CPU time = 0.0015873 secs
  create/ghost percent = 69.8631 30.1369

balance_grid        rcb part
Balance grid migrated 197028 cells
  CPU time = 0.0203292 secs
  reassign/sort/migrate/ghost percent = 58.8165 0.0773322 19.9712 21.135

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

collide		    vss air ar.vss

create_particles    air n $n
create_particles    air n 2000000
Created 2000000 particles
  CPU time = 0.00681425 secs

variable            statsevery index 10
stats		    ${statsevery}
stats		    10
compute             temp temp
stats_style	    step cpu np nattempt ncoll c_temp

# first equilibrate with large timestep to unsort particles
# then benchmark with normal timestep

timestep 	    7.00E-8
run                 30
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 3.125 3.125 3.125
  grid      (ave,min,max) = 1.51379 1.51379 1.51379
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 4.63879 4.63879 4.63879
Step CPU Np Natt Ncoll c_temp 
       0            0  2000000        0        0    273.19058 
      10  0.050913383  2000000  1927099  1409395    273.19058 
      20  0.092981021  2000000  1979691  1411862    273.19058 
      30   0.13429912  2000000  2007232  1412655    273.19058 
Loop time of 0.134348 on 64 procs for 30 steps with 2000000 particles
Performance: 223.300 timesteps/s, 446.601 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.043308   | 0.045939   | 0.047524   |   0.4 | 34.19
Coll    | 0.031356   | 0.031915   | 0.032609   |   0.1 | 23.76
Sort    | 0.0071476  | 0.0076141  | 0.0082344  |   0.2 |  5.67
Comm    | 0.029295   | 0.036808   | 0.039782   |   1.1 | 27.40
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.00045    | 0.00069718 | 0.00081756 |   0.0 |  0.52
MPI Sync| 0.0065254  | 0.011212   | 0.020233   |   2.6 |  8.35
Other   |            | 0.0001626  |            |       |  0.12

Particle moves    = 60000000 (60M)
Cells touched     = 299490124 (299M)
Particle comms    = 12442355 (12.4M)
Boundary collides = 4197194 (4.2M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 58104824 (58.1M)
Collide occurs    = 42178426 (42.2M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 6.97814e+06
Particle-moves/step: 2e+06
Cell-touches/particle/step: 4.9915
Particle comm iterations/step: 3
Particle fraction communicated: 0.207373
Particle fraction colliding with boundary: 0.0699532
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.968414
Collisions/particle/step: 0.702974
Reactions/particle/step: 0

Particles: 31250 ave 31590 max 30885 min
Histogram: 4 2 8 4 9 13 10 8 3 3
Cells:      3125 ave 3125 max 3125 min
Histogram: 64 0 0 0 0 0 0 0 0 0
GhostCell: 1606.98 ave 2050 max 991 min
Histogram: 2 1 12 1 6 18 6 9 0 9
EmptyCell: 0 ave 0 max 0 min
Histogram: 64 0 0 0 0 0 0 0 0 0
timestep 	    7.00E-9
run                 ${steps}
run                 100
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 3.125 3.125 3.125
  grid      (ave,min,max) = 1.51379 1.51379 1.51379
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 4.63879 4.63879 4.63879
Step CPU Np Natt Ncoll c_temp 
      30            0  2000000  2007232  1412655    273.19058 
      40  0.010125242  2000000   180747   141118    273.19058 
      50  0.019923393  2000000   183801   141347    273.19058 
      60  0.030064816  2000000   186038   141166    273.19058 
      70  0.039915349  2000000   187807   140913    273.19058 
      80  0.049580594  2000000   189632   141472    273.19058 
      90  0.058987821  2000000   190812   141296    273.19058 
     100  0.068134015  2000000   192037   141407    273.19058 
     110  0.077405221  2000000   192556   141080    273.19058 
     120  0.087018766  2000000   193534   141223    273.19058 
     130  0.096244714  2000000   194508   141626    273.19058 
Loop time of 0.0962736 on 64 procs for 100 steps with 2000000 particles
Performance: 1038.706 timesteps/s, 2.077 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.030665   | 0.032238   | 0.033541   |   0.3 | 33.49
Coll    | 0.014617   | 0.014926   | 0.015282   |   0.1 | 15.50
Sort    | 0.019632   | 0.020651   | 0.021855   |   0.3 | 21.45
Comm    | 0.015786   | 0.018975   | 0.021157   |   1.0 | 19.71
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.0016075  | 0.0021949  | 0.0026055  |   0.4 |  2.28
MPI Sync| 0.0041006  | 0.00728    | 0.010936   |   1.8 |  7.56
Other   |            | 8.282e-06  |            |       |  0.01

Particle moves    = 200000000 (200M)
Cells touched     = 278535340 (279M)
Particle comms    = 5763023 (5.76M)
Boundary collides = 1399631 (1.4M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 18737010 (18.7M)
Collide occurs    = 14035531 (14M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 3.24596e+07
Particle-moves/step: 2e+06
Cell-touches/particle/step: 1.39268
Particle comm iterations/step: 1
Particle fraction communicated: 0.0288151
Particle fraction colliding with boundary: 0.00699815
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0936851
Collisions/particle/step: 0.0701777
Reactions/particle/step: 0

Particles: 31250 ave 31713 max 30829 min
Histogram: 2 3 7 13 14 9 6 6 3 1
Cells:      3125 ave 3125 max 3125 min
Histogram: 64 0 0 0 0 0 0 0 0 0
GhostCell: 1606.98 ave 2050 max 991 min
Histogram: 2 1 12 1 6 18 6 9 0 9
EmptyCell: 0 ave 0 max 0 min
Histogram: 64 0 0 0 0 0 0 0 0 0
