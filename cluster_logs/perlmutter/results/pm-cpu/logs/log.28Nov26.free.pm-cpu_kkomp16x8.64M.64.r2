SPARTA (24 Sep 2025)
KOKKOS mode is enabled (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/KOKKOS/kokkos.cpp:50)
  requested 0 GPU(s) per node
  requested 8 thread(s) per MPI task
Running on 64 MPI task(s)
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
  CPU time = 0.015336 secs
  create/ghost percent = 91.1863 8.81374

balance_grid        rcb part
Balance grid migrated 6300000 cells
  CPU time = 0.126205 secs
  reassign/sort/migrate/ghost percent = 27.725 0.422626 30.9398 40.9125

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

create_particles    air n $n
create_particles    air n 64000000
Created 64000000 particles
  CPU time = 0.29498 secs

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
  grid      (ave,min,max) = 19.9357 19.7013 20.6388
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 115.495 115.261 116.198
Step CPU Np Natt Ncoll c_temp 
       0            0 64000000        0        0    273.16019 
      10   0.37913649 64000000        0        0    273.16019 
      20   0.75926321 64000000        0        0    273.16019 
      30    1.1368779 64000000        0        0    273.16019 
Loop time of 1.13692 on 64 procs for 30 steps with 64000000 particles
Performance: 26.387 timesteps/s, 1.689 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.68941    | 0.71169    | 0.74725    |   1.6 | 62.60
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0          | 0          | 0          |   0.0 |  0.00
Comm    | 0.24285    | 0.30764    | 0.35199    |   3.8 | 27.06
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.015548   | 0.015577   | 0.015608   |   0.0 |  1.37
MPI Sync| 0.039154   | 0.10192    | 0.18185    |   9.5 |  8.96
Other   |            | 9.125e-05  |            |       |  0.01

Particle moves    = 1920000000 (1.92B)
Cells touched     = 9596907565 (9.6B)
Particle comms    = 122593323 (123M)
Boundary collides = 41558138 (41.6M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.6387e+07
Particle-moves/step: 6.4e+07
Cell-touches/particle/step: 4.99839
Particle comm iterations/step: 3
Particle fraction communicated: 0.0638507
Particle fraction colliding with boundary: 0.0216449
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 1e+06 ave 1.00202e+06 max 998209 min
Histogram: 6 3 10 6 6 12 12 1 4 4
Cells:      100000 ave 100000 max 100000 min
Histogram: 64 0 0 0 0 0 0 0 0 0
GhostCell: 12057.6 ave 18976 max 6641 min
Histogram: 8 16 0 8 4 8 4 4 8 4
EmptyCell: 0 ave 0 max 0 min
Histogram: 64 0 0 0 0 0 0 0 0 0
timestep 	    7.00E-9
run                 ${steps}
run                 100
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 96.3061 95.5595 105.115
  grid      (ave,min,max) = 19.9357 19.7013 20.6388
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 116.242 115.261 125.754
Step CPU Np Natt Ncoll c_temp 
      30            0 64000000        0        0    273.16019 
      40   0.14918233 64000000        0        0    273.16019 
      50   0.25069736 64000000        0        0    273.16019 
      60   0.35946124 64000000        0        0    273.16019 
      70   0.48406727 64000000        0        0    273.16019 
      80   0.58471271 64000000        0        0    273.16019 
      90   0.68620793 64000000        0        0    273.16019 
     100   0.81762525 64000000        0        0    273.16019 
     110   0.92204969 64000000        0        0    273.16019 
     120    1.0247805 64000000        0        0    273.16019 
     130    1.1309176 64000000        0        0    273.16019 
Loop time of 1.13096 on 64 procs for 100 steps with 64000000 particles
Performance: 88.420 timesteps/s, 5.659 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.8354     | 0.84775    | 0.86729    |   0.6 | 74.96
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0          | 0          | 0          |   0.0 |  0.00
Comm    | 0.084437   | 0.13414    | 0.18257    |   5.7 | 11.86
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.04667    | 0.056126   | 0.062133   |   2.7 |  4.96
MPI Sync| 0.053024   | 0.092921   | 0.14373    |   6.5 |  8.22
Other   |            | 2.128e-05  |            |       |  0.00

Particle moves    = 6400000000 (6.4B)
Cells touched     = 8943723205 (8.94B)
Particle comms    = 41472997 (41.5M)
Boundary collides = 13851884 (13.9M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 8.84203e+07
Particle-moves/step: 6.4e+07
Cell-touches/particle/step: 1.39746
Particle comm iterations/step: 1
Particle fraction communicated: 0.00648016
Particle fraction colliding with boundary: 0.00216436
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 1e+06 ave 1.00215e+06 max 998024 min
Histogram: 2 5 9 5 12 12 8 9 0 2
Cells:      100000 ave 100000 max 100000 min
Histogram: 64 0 0 0 0 0 0 0 0 0
GhostCell: 12057.6 ave 18976 max 6641 min
Histogram: 8 16 0 8 4 8 4 4 8 4
EmptyCell: 0 ave 0 max 0 min
Histogram: 64 0 0 0 0 0 0 0 0 0
