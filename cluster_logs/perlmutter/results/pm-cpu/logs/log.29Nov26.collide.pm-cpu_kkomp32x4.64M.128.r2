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
  CPU time = 0.00913664 secs
  create/ghost percent = 84.9775 15.0225

balance_grid        rcb part
Balance grid migrated 6340000 cells
  CPU time = 0.115036 secs
  reassign/sort/migrate/ghost percent = 28.3017 0.450393 38.9621 32.2858

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

collide		    vss air ar.vss

create_particles    air n $n
create_particles    air n 64000000
Created 64000000 particles
  CPU time = 0.214411 secs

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
  particles (ave,min,max) = 49.0373 49.0373 49.0373
  grid      (ave,min,max) = 10.7833 10.1388 11.0763
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 59.8206 59.1761 60.1136
Step CPU Np Natt Ncoll c_temp 
       0            0 64000000        0        0    273.15973 
      10    0.6803608 64000000 61645232 45074911    273.15973 
      20    1.3474306 64000000 63334900 45169239    273.15973 
      30    2.0131993 64000000 64208353 45199163    273.15973 
Loop time of 2.01326 on 128 procs for 30 steps with 64000000 particles
Performance: 14.901 timesteps/s, 953.676 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.70744    | 0.73519    | 0.78398    |   1.4 | 36.52
Coll    | 0.67447    | 0.69158    | 0.71493    |   0.5 | 34.35
Sort    | 0.17527    | 0.17947    | 0.18746    |   0.5 |  8.91
Comm    | 0.21959    | 0.27184    | 0.29442    |   2.4 | 13.50
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.010406   | 0.015464   | 0.017353   |   0.8 |  0.77
MPI Sync| 0.043667   | 0.11955    | 0.17957    |   6.1 |  5.94
Other   |            | 0.0001813  |            |       |  0.01

Particle moves    = 1920000000 (1.92B)
Cells touched     = 9615425070 (9.62B)
Particle comms    = 171981670 (172M)
Boundary collides = 41567594 (41.6M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 1859103174 (1.86B)
Collide occurs    = 1349799784 (1.35B)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 7.45059e+06
Particle-moves/step: 6.4e+07
Cell-touches/particle/step: 5.00803
Particle comm iterations/step: 3.06667
Particle fraction communicated: 0.0895738
Particle fraction colliding with boundary: 0.0216498
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.968283
Collisions/particle/step: 0.703021
Reactions/particle/step: 0

Particles: 500000 ave 501882 max 498394 min
Histogram: 5 10 20 16 21 19 20 10 3 4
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
      30            0 64000000 64208353 45199163    273.15973 
      40   0.22418584 64000000  5778616  4510409    273.15973 
      50   0.45324962 64000000  5873814  4511799    273.15973 
      60   0.67617899 64000000  5951691  4515018    273.15973 
      70   0.89687662 64000000  6013996  4516682    273.15973 
      80    1.1257775 64000000  6065154  4518942    273.15973 
      90    1.3638227 64000000  6107188  4518874    273.15973 
     100    1.5911182 64000000  6143743  4520067    273.15973 
     110     1.818283 64000000  6173099  4521908    273.15973 
     120    2.0427884 64000000  6201727  4521453    273.15973 
     130    2.2672472 64000000  6221760  4518012    273.15973 
Loop time of 2.26731 on 128 procs for 100 steps with 64000000 particles
Performance: 44.105 timesteps/s, 2.823 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.9697     | 1.0149     | 1.0423     |   1.3 | 44.76
Coll    | 0.34601    | 0.35262    | 0.36247    |   0.5 | 15.55
Sort    | 0.56098    | 0.60239    | 0.62053    |   1.0 | 26.57
Comm    | 0.086924   | 0.1044     | 0.11334    |   1.4 |  4.60
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.050564   | 0.057235   | 0.061493   |   0.6 |  2.52
MPI Sync| 0.099783   | 0.13572    | 0.18513    |   4.5 |  5.99
Other   |            | 3.755e-05  |            |       |  0.00

Particle moves    = 6400000000 (6.4B)
Cells touched     = 8943712464 (8.94B)
Particle comms    = 58443975 (58.4M)
Boundary collides = 13848654 (13.8M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 599626968 (600M)
Collide occurs    = 449133946 (449M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.20525e+07
Particle-moves/step: 6.4e+07
Cell-touches/particle/step: 1.39746
Particle comm iterations/step: 1
Particle fraction communicated: 0.00913187
Particle fraction colliding with boundary: 0.00216385
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0936917
Collisions/particle/step: 0.0701772
Reactions/particle/step: 0

Particles: 500000 ave 501879 max 497907 min
Histogram: 1 7 9 16 22 22 28 13 8 2
Cells:      50000 ave 50000 max 50000 min
Histogram: 128 0 0 0 0 0 0 0 0 0
GhostCell: 8606.03 ave 14064 max 4366 min
Histogram: 8 4 28 18 24 6 20 12 6 2
EmptyCell: 0 ave 0 max 0 min
Histogram: 128 0 0 0 0 0 0 0 0 0
