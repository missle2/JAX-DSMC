SPARTA (24 Sep 2025)
KOKKOS mode is enabled (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/KOKKOS/kokkos.cpp:50)
  requested 0 GPU(s) per node
  requested 4 thread(s) per MPI task
Running on 128 MPI task(s)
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
  CPU time = 0.0100738 secs
  create/ghost percent = 88.2325 11.7675

balance_grid        rcb part
Balance grid migrated 6340000 cells
  CPU time = 0.113677 secs
  reassign/sort/migrate/ghost percent = 27.8689 0.466915 39.1119 32.5523

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

collide		    vss air ar.vss

create_particles    air n $n
create_particles    air n 64000000
Created 64000000 particles
  CPU time = 0.213833 secs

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
  particles (ave,min,max) = 49.0373 49.0373 49.0373
  grid      (ave,min,max) = 10.7833 10.1388 11.0763
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 59.8206 59.1761 60.1136
Step CPU Np Natt Ncoll c_temp 
       0            0 64000000        0        0    273.15944 
      30    1.9874387 64000000 64203028 45202060    273.15944 
Loop time of 1.98751 on 128 procs for 30 steps with 64000000 particles
Performance: 15.094 timesteps/s, 966.032 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.70099    | 0.73274    | 0.76175    |   1.3 | 36.87
Coll    | 0.68252    | 0.69097    | 0.71618    |   0.5 | 34.77
Sort    | 0.17532    | 0.17953    | 0.18567    |   0.5 |  9.03
Comm    | 0.21937    | 0.26587    | 0.28504    |   2.3 | 13.38
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.001315   | 0.0053499  | 0.0058359  |   0.7 |  0.27
MPI Sync| 0.072384   | 0.11286    | 0.17576    |   6.0 |  5.68
Other   |            | 0.0001805  |            |       |  0.01

Particle moves    = 1920000000 (1.92B)
Cells touched     = 9615352269 (9.62B)
Particle comms    = 171990411 (172M)
Boundary collides = 41557230 (41.6M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 1859127949 (1.86B)
Collide occurs    = 1349800608 (1.35B)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 7.54712e+06
Particle-moves/step: 6.4e+07
Cell-touches/particle/step: 5.008
Particle comm iterations/step: 3.06667
Particle fraction communicated: 0.0895783
Particle fraction colliding with boundary: 0.0216444
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.968296
Collisions/particle/step: 0.703021
Reactions/particle/step: 0

Particles: 500000 ave 502642 max 497166 min
Histogram: 1 1 4 19 32 38 22 7 3 1
Cells:      50000 ave 50000 max 50000 min
Histogram: 128 0 0 0 0 0 0 0 0 0
GhostCell: 8606.03 ave 14064 max 4366 min
Histogram: 8 4 28 18 24 6 20 12 6 2
EmptyCell: 0 ave 0 max 0 min
Histogram: 128 0 0 0 0 0 0 0 0 0
timestep 	    7.00E-9
run                 ${steps}
run                 100
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 49.0373 49.0373 49.0373
  grid      (ave,min,max) = 10.7833 10.1388 11.0763
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 59.8206 59.1761 60.1136
Step CPU Np Natt Ncoll c_temp 
      30            0 64000000 64203028 45202060    273.15944 
     100    1.5760069 64000000  6142835  4519522    273.15944 
     130    2.2510344 64000000  6223180  4520211    273.15944 
Loop time of 2.25109 on 128 procs for 100 steps with 64000000 particles
Performance: 44.423 timesteps/s, 2.843 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.94868    | 1.0137     | 1.0486     |   1.6 | 45.03
Coll    | 0.34577    | 0.35308    | 0.36256    |   0.6 | 15.68
Sort    | 0.59064    | 0.60233    | 0.62022    |   0.8 | 26.76
Comm    | 0.081522   | 0.09933    | 0.10726    |   1.5 |  4.41
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.0063362  | 0.013371   | 0.014028   |   0.7 |  0.59
MPI Sync| 0.10995    | 0.1692     | 0.2356     |   4.6 |  7.52
Other   |            | 3.62e-05   |            |       |  0.00

Particle moves    = 6400000000 (6.4B)
Cells touched     = 8943732894 (8.94B)
Particle comms    = 58445313 (58.4M)
Boundary collides = 13851215 (13.9M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 599619988 (600M)
Collide occurs    = 449126486 (449M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.22115e+07
Particle-moves/step: 6.4e+07
Cell-touches/particle/step: 1.39746
Particle comm iterations/step: 1
Particle fraction communicated: 0.00913208
Particle fraction colliding with boundary: 0.00216425
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0936906
Collisions/particle/step: 0.070176
Reactions/particle/step: 0

Particles: 500000 ave 502727 max 498311 min
Histogram: 5 19 19 27 22 19 13 3 0 1
Cells:      50000 ave 50000 max 50000 min
Histogram: 128 0 0 0 0 0 0 0 0 0
GhostCell: 8606.03 ave 14064 max 4366 min
Histogram: 8 4 28 18 24 6 20 12 6 2
EmptyCell: 0 ave 0 max 0 min
Histogram: 128 0 0 0 0 0 0 0 0 0
