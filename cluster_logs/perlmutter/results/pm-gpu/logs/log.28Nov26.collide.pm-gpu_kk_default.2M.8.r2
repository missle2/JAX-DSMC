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
global              particle/reorder 10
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
  CPU time = 0.00551146 secs
  create/ghost percent = 88.926 11.074

balance_grid        rcb part
Balance grid migrated 174960 cells
  CPU time = 0.0232888 secs
  reassign/sort/migrate/ghost percent = 34.2638 0.304645 26.222 39.2095

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

collide		    vss air ar.vss

create_particles    air n $n
create_particles    air n 2000000
Created 2000000 particles
  CPU time = 0.0871812 secs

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
  particles (ave,min,max) = 25.164 25.164 25.164
  grid      (ave,min,max) = 6.07629 6.07629 6.07629
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 31.2403 31.2403 31.2403
Step CPU Np Natt Ncoll c_temp 
       0            0  2000000        0        0    273.09614 
      30   0.18756784  2000000  2006807  1413501    273.09614 
Loop time of 0.18771 on 8 procs for 30 steps with 2000000 particles
Performance: 159.821 timesteps/s, 319.642 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.037357   | 0.03808    | 0.039171   |   0.3 | 20.29
Coll    | 0.010507   | 0.010617   | 0.010745   |   0.1 |  5.66
Sort    | 0.0034723  | 0.0085688  | 0.018485   |   6.8 |  4.56
Comm    | 0.088906   | 0.10387    | 0.11059    |   2.4 | 55.34
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.0022698  | 0.0023206  | 0.0023589  |   0.1 |  1.24
MPI Sync| 0.0094769  | 0.024236   | 0.04466    |   8.0 | 12.91
Other   |            | 1.452e-05  |            |       |  0.01

Particle moves    = 60000000 (60M)
Cells touched     = 297177282 (297M)
Particle comms    = 4121506 (4.12M)
Boundary collides = 4195913 (4.2M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 58091855 (58.1M)
Collide occurs    = 42176641 (42.2M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 3.99552e+07
Particle-moves/step: 2e+06
Cell-touches/particle/step: 4.95295
Particle comm iterations/step: 3
Particle fraction communicated: 0.0686918
Particle fraction colliding with boundary: 0.0699319
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.968198
Collisions/particle/step: 0.702944
Reactions/particle/step: 0

Particles: 250000 ave 250950 max 249490 min
Histogram: 3 1 1 0 0 1 0 1 0 1
Cells:      25000 ave 25000 max 25000 min
Histogram: 8 0 0 0 0 0 0 0 0 0
GhostCell: 3054 ave 3392 max 2716 min
Histogram: 4 0 0 0 0 0 0 0 0 4
EmptyCell: 0 ave 0 max 0 min
Histogram: 8 0 0 0 0 0 0 0 0 0
timestep 	    7.00E-9
run                 ${steps}
run                 1000
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 25.164 25.164 25.164
  grid      (ave,min,max) = 6.07629 6.07629 6.07629
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 31.2403 31.2403 31.2403
Step CPU Np Natt Ncoll c_temp 
      30            0  2000000  2006807  1413501    273.09614 
     100  0.071087934  2000000   192045   141117    273.09614 
     200   0.17005038  2000000   197861   141039    273.09614 
     300   0.26944354  2000000   200519   141328    273.09614 
     400   0.36917742  2000000   202618   141146    273.09614 
     500   0.46856622  2000000   203972   141313    273.09614 
     600   0.56790644  2000000   205608   141763    273.09614 
     700   0.66812992  2000000   205832   141399    273.09614 
     800    0.7691371  2000000   206318   140948    273.09614 
     900   0.86975571  2000000   207367   141338    273.09614 
    1000   0.96958457  2000000   207960   141190    273.09614 
    1030    1.0007338  2000000   208148   141180    273.09614 
Loop time of 1.00088 on 8 procs for 1000 steps with 2000000 particles
Performance: 999.122 timesteps/s, 1.998 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.19131    | 0.19322    | 0.19581    |   0.4 | 19.30
Coll    | 0.11419    | 0.11518    | 0.11616    |   0.2 | 11.51
Sort    | 0.070032   | 0.070947   | 0.072027   |   0.3 |  7.09
Comm    | 0.51794    | 0.53007    | 0.54142    |   1.2 | 52.96
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.024798   | 0.024936   | 0.025031   |   0.1 |  2.49
MPI Sync| 0.057751   | 0.066457   | 0.078206   |   3.3 |  6.64
Other   |            | 6.786e-05  |            |       |  0.01

Particle moves    = 2000000000 (2B)
Cells touched     = 2785177869 (2.79B)
Particle comms    = 13953594 (14M)
Boundary collides = 13981120 (14M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 202392509 (202M)
Collide occurs    = 141241277 (141M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.4978e+08
Particle-moves/step: 2e+06
Cell-touches/particle/step: 1.39259
Particle comm iterations/step: 1
Particle fraction communicated: 0.0069768
Particle fraction colliding with boundary: 0.00699056
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.101196
Collisions/particle/step: 0.0706206
Reactions/particle/step: 0

Particles: 250000 ave 250658 max 248839 min
Histogram: 1 0 0 0 1 1 2 0 1 2
Cells:      25000 ave 25000 max 25000 min
Histogram: 8 0 0 0 0 0 0 0 0 0
GhostCell: 3054 ave 3392 max 2716 min
Histogram: 4 0 0 0 0 0 0 0 0 4
EmptyCell: 0 ave 0 max 0 min
Histogram: 8 0 0 0 0 0 0 0 0 0
