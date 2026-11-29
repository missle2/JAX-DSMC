SPARTA (24 Sep 2025)
KOKKOS mode is enabled (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/KOKKOS/kokkos.cpp:50)
  requested 0 GPU(s) per node
  requested 4 thread(s) per MPI task
Running on 32 MPI task(s)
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
  CPU time = 0.0324044 secs
  create/ghost percent = 82.5735 17.4265

balance_grid        rcb part
Balance grid migrated 6200000 cells
  CPU time = 0.232114 secs
  reassign/sort/migrate/ghost percent = 23.3031 1.00157 35.7517 39.9436

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

collide		    vss air ar.vss

create_particles    air n $n
create_particles    air n 64000000
Created 64000000 particles
  CPU time = 0.88464 secs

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
  particles (ave,min,max) = 204.84 204.84 204.84
  grid      (ave,min,max) = 38.1232 37.8888 38.8263
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 242.963 242.729 243.666
Step CPU Np Natt Ncoll c_temp 
       0            0 64000000        0        0    273.14599 
      10    3.0052746 64000000 61646780 45078095    273.14599 
      20     6.215768 64000000 63331652 45163217    273.14599 
      30    9.4107349 64000000 64207889 45194725    273.14599 
Loop time of 9.41077 on 32 procs for 30 steps with 64000000 particles
Performance: 3.188 timesteps/s, 204.022 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 4.6684     | 4.8222     | 4.9415     |   2.8 | 51.24
Coll    | 2.812      | 2.833      | 2.8634     |   0.7 | 30.10
Sort    | 0.81802    | 0.83085    | 0.85012    |   0.9 |  8.83
Comm    | 0.4958     | 0.57576    | 0.61163    |   3.2 |  6.12
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.037595   | 0.060144   | 0.064832   |   1.9 |  0.64
MPI Sync| 0.1588     | 0.28859    | 0.43999    |  12.4 |  3.07
Other   |            | 0.0001945  |            |       |  0.00

Particle moves    = 1920000000 (1.92B)
Cells touched     = 9585467926 (9.59B)
Particle comms    = 91591199 (91.6M)
Boundary collides = 41554464 (41.6M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 1859085284 (1.86B)
Collide occurs    = 1349723847 (1.35B)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 6.37567e+06
Particle-moves/step: 6.4e+07
Cell-touches/particle/step: 4.99243
Particle comm iterations/step: 3
Particle fraction communicated: 0.0477037
Particle fraction colliding with boundary: 0.021643
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.968274
Collisions/particle/step: 0.702981
Reactions/particle/step: 0

Particles: 2e+06 ave 2.00259e+06 max 1.998e+06 min
Histogram: 4 0 5 7 6 3 1 3 2 1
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
      30            0 64000000 64207889 45194725    273.14599 
      40    1.0820895 64000000  5780230  4513262    273.14599 
      50    2.1776726 64000000  5874559  4512336    273.14599 
      60    3.2603036 64000000  5951339  4515424    273.14599 
      70    4.3424183 64000000  6013980  4517817    273.14599 
      80    5.4262017 64000000  6063826  4516345    273.14599 
      90    6.5141299 64000000  6106842  4518274    273.14599 
     100    7.5966135 64000000  6144663  4521776    273.14599 
     110    8.6754496 64000000  6171787  4519666    273.14599 
     120    9.7603803 64000000  6198988  4519125    273.14599 
     130     10.84213 64000000  6224627  4520969    273.14599 
Loop time of 10.8422 on 32 procs for 100 steps with 64000000 particles
Performance: 9.223 timesteps/s, 590.288 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 5.5063     | 5.8277     | 6.1122     |   6.8 | 53.75
Coll    | 1.5937     | 1.6169     | 1.6448     |   1.1 | 14.91
Sort    | 2.6014     | 2.6436     | 2.6902     |   1.4 | 24.38
Comm    | 0.16064    | 0.18973    | 0.2002     |   2.0 |  1.75
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.17067    | 0.1792     | 0.1845     |   0.8 |  1.65
MPI Sync| 0.084145   | 0.38501    | 0.74489    |  28.2 |  3.55
Other   |            | 4.858e-05  |            |       |  0.00

Particle moves    = 6400000000 (6.4B)
Cells touched     = 8943648233 (8.94B)
Particle comms    = 30861751 (30.9M)
Boundary collides = 13849674 (13.8M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 599609185 (600M)
Collide occurs    = 449115473 (449M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 1.84465e+07
Particle-moves/step: 6.4e+07
Cell-touches/particle/step: 1.39745
Particle comm iterations/step: 1
Particle fraction communicated: 0.00482215
Particle fraction colliding with boundary: 0.00216401
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0936889
Collisions/particle/step: 0.0701743
Reactions/particle/step: 0

Particles: 2e+06 ave 2.00242e+06 max 1.99738e+06 min
Histogram: 2 1 5 4 6 1 3 3 3 4
Cells:      200000 ave 200000 max 200000 min
Histogram: 32 0 0 0 0 0 0 0 0 0
GhostCell: 17484.5 ave 21728 max 13282 min
Histogram: 8 0 0 0 16 0 0 0 0 8
EmptyCell: 0 ave 0 max 0 min
Histogram: 32 0 0 0 0 0 0 0 0 0
