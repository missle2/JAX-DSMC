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
  CPU time = 0.00860896 secs
  create/ghost percent = 88.1624 11.8376

balance_grid        rcb part
Balance grid migrated 1550800 cells
  CPU time = 0.0661379 secs
  reassign/sort/migrate/ghost percent = 33.0011 0.637903 28.7086 37.6525

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

collide		    vss air ar.vss

create_particles    air n $n
create_particles    air n 16000000
Created 16000000 particles
  CPU time = 0.213821 secs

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
  grid      (ave,min,max) = 10.549 10.1388 11.0763
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 59.5862 59.1761 60.1136
Step CPU Np Natt Ncoll c_temp 
       0            0 16000000        0        0    273.11682 
      10    0.6387484 16000000 15410748 11270818    273.11682 
      20    1.2714591 16000000 15832535 11290958    273.11682 
      30    1.9033194 16000000 16055158 11302055    273.11682 
Loop time of 1.90336 on 32 procs for 30 steps with 16000000 particles
Performance: 15.762 timesteps/s, 252.186 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.71207    | 0.73127    | 0.75106    |   1.1 | 38.42
Coll    | 0.68533    | 0.69158    | 0.70048    |   0.4 | 36.33
Sort    | 0.17883    | 0.18114    | 0.1845     |   0.4 |  9.52
Comm    | 0.18312    | 0.21689    | 0.22889    |   2.1 | 11.40
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.01189    | 0.013969   | 0.015153   |   0.7 |  0.73
MPI Sync| 0.03515    | 0.068333   | 0.1082     |   6.7 |  3.59
Other   |            | 0.0001772  |            |       |  0.01

Particle moves    = 480000000 (480M)
Cells touched     = 2393686412 (2.39B)
Particle comms    = 37087842 (37.1M)
Boundary collides = 16503041 (16.5M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 464777526 (465M)
Collide occurs    = 337442532 (337M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 7.88081e+06
Particle-moves/step: 1.6e+07
Cell-touches/particle/step: 4.98685
Particle comm iterations/step: 3
Particle fraction communicated: 0.0772663
Particle fraction colliding with boundary: 0.0343813
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.968287
Collisions/particle/step: 0.703005
Reactions/particle/step: 0

Particles: 500000 ave 501962 max 498681 min
Histogram: 4 4 2 3 9 3 4 2 0 1
Cells:      50000 ave 50000 max 50000 min
Histogram: 32 0 0 0 0 0 0 0 0 0
GhostCell: 8092.19 ave 10690 max 5539 min
Histogram: 4 0 0 14 0 0 8 0 0 6
EmptyCell: 0 ave 0 max 0 min
Histogram: 32 0 0 0 0 0 0 0 0 0
timestep 	    7.00E-9
run                 ${steps}
run                 100
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 49.0373 49.0373 49.0373
  grid      (ave,min,max) = 10.549 10.1388 11.0763
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 59.5862 59.1761 60.1136
Step CPU Np Natt Ncoll c_temp 
      30            0 16000000 16055158 11302055    273.11682 
      40   0.21421305 16000000  1444919  1127960    273.11682 
      50   0.43876925 16000000  1469230  1128677    273.11682 
      60   0.66014582 16000000  1489686  1130596    273.11682 
      70   0.87644998 16000000  1503722  1130300    273.11682 
      80    1.0970567 16000000  1516730  1129559    273.11682 
      90    1.3185219 16000000  1526262  1129953    273.11682 
     100    1.5363182 16000000  1534977  1127966    273.11682 
     110    1.7579594 16000000  1542992  1129601    273.11682 
     120    1.9747866 16000000  1550025  1129809    273.11682 
     130    2.1975262 16000000  1555786  1129439    273.11682 
Loop time of 2.19757 on 32 procs for 100 steps with 16000000 particles
Performance: 45.505 timesteps/s, 728.077 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.97548    | 1.0122     | 1.0379     |   1.5 | 46.06
Coll    | 0.34784    | 0.35217    | 0.35835    |   0.5 | 16.03
Sort    | 0.58984    | 0.60335    | 0.61224    |   0.7 | 27.46
Comm    | 0.076363   | 0.089025   | 0.094518   |   1.6 |  4.05
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.045938   | 0.053204   | 0.055769   |   0.8 |  2.42
MPI Sync| 0.058091   | 0.08763    | 0.13016    |   5.9 |  3.99
Other   |            | 3.425e-05  |            |       |  0.00

Particle moves    = 1600000000 (1.6B)
Cells touched     = 2233821265 (2.23B)
Particle comms    = 14567259 (14.6M)
Boundary collides = 5502067 (5.5M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 149912315 (150M)
Collide occurs    = 112272909 (112M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.27524e+07
Particle-moves/step: 1.6e+07
Cell-touches/particle/step: 1.39614
Particle comm iterations/step: 1
Particle fraction communicated: 0.00910454
Particle fraction colliding with boundary: 0.00343879
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0936952
Collisions/particle/step: 0.0701706
Reactions/particle/step: 0

Particles: 500000 ave 501858 max 498566 min
Histogram: 1 2 6 6 5 5 4 2 0 1
Cells:      50000 ave 50000 max 50000 min
Histogram: 32 0 0 0 0 0 0 0 0 0
GhostCell: 8092.19 ave 10690 max 5539 min
Histogram: 4 0 0 14 0 0 8 0 0 6
EmptyCell: 0 ave 0 max 0 min
Histogram: 32 0 0 0 0 0 0 0 0 0
