SPARTA (24 Sep 2025)
Running on 256 MPI task(s)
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
  CPU time = 0.0257752 secs
  create/ghost percent = 63.1932 36.8068

balance_grid        rcb part
Balance grid migrated 6374450 cells
  CPU time = 0.204539 secs
  reassign/sort/migrate/ghost percent = 36.4678 1.12493 38.5741 23.8332

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

collide		    vss air ar.vss

create_particles    air n $n
create_particles    air n 64000000
Created 64000000 particles
  CPU time = 0.0895338 secs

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
  particles (ave,min,max) = 25 25 25
  grid      (ave,min,max) = 5.91418 5.82629 6.76379
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 30.9142 30.8263 31.7638
Step CPU Np Natt Ncoll c_temp 
       0            0 64000000        0        0    273.15719 
      10    2.6253784 64000000 61645591 45086008    273.15719 
      20     5.259601 64000000 63339915 45175008    273.15719 
      30    7.8677365 64000000 64210777 45204522    273.15719 
Loop time of 7.8678 on 256 procs for 30 steps with 64000000 particles
Performance: 3.813 timesteps/s, 244.033 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 2.5969     | 3.0833     | 3.4023     |   8.3 | 39.19
Coll    | 2.2129     | 2.307      | 2.4567     |   3.3 | 29.32
Sort    | 0.73488    | 0.74845    | 0.75886    |   0.6 |  9.51
Comm    | 0.93763    | 1.1116     | 1.1846     |   4.0 | 14.13
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.014187   | 0.052329   | 0.074651   |   5.6 |  0.67
MPI Sync| 0.19324    | 0.56506    | 0.99938    |  20.8 |  7.18
Other   |            | 1.809e-05  |            |       |  0.00

Particle moves    = 1920000000 (1.92B)
Cells touched     = 9632077384 (9.63B)
Particle comms    = 220160888 (220M)
Boundary collides = 41551259 (41.6M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 1859087546 (1.86B)
Collide occurs    = 1349787722 (1.35B)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 953253
Particle-moves/step: 6.4e+07
Cell-touches/particle/step: 5.01671
Particle comm iterations/step: 3.1
Particle fraction communicated: 0.114667
Particle fraction colliding with boundary: 0.0216413
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.968275
Collisions/particle/step: 0.703014
Reactions/particle/step: 0

Particles: 250000 ave 251356 max 248677 min
Histogram: 3 10 22 43 55 56 34 23 6 4
Cells:      25000 ave 25000 max 25000 min
Histogram: 256 0 0 0 0 0 0 0 0 0
GhostCell: 5800.25 ave 9496 max 2716 min
Histogram: 8 36 4 64 48 24 32 16 20 4
EmptyCell: 0 ave 0 max 0 min
Histogram: 256 0 0 0 0 0 0 0 0 0
timestep 	    7.00E-9
run                 ${steps}
run                 100
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 25 25 25
  grid      (ave,min,max) = 5.91418 5.82629 6.76379
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 30.9142 30.8263 31.7638
Step CPU Np Natt Ncoll c_temp 
      30            0 64000000 64210777 45204522    273.15719 
      40     1.040696 64000000  5779384  4514008    273.15719 
      50    2.0915263 64000000  5873622  4512083    273.15719 
      60    3.1466123 64000000  5952000  4515733    273.15719 
      70     4.196709 64000000  6011808  4515586    273.15719 
      80    5.2471219 64000000  6064493  4517980    273.15719 
      90    6.2964176 64000000  6105799  4517599    273.15719 
     100    7.3443819 64000000  6141581  4519396    273.15719 
     110    8.3940508 64000000  6172711  4520760    273.15719 
     120    9.4390447 64000000  6199230  4519739    273.15719 
     130    10.482359 64000000  6224289  4520518    273.15719 
Loop time of 10.4824 on 256 procs for 100 steps with 64000000 particles
Performance: 9.540 timesteps/s, 610.547 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 4.5201     | 5.1226     | 5.5587     |   6.8 | 48.87
Coll    | 1.5505     | 1.8251     | 2.7841     |  12.0 | 17.41
Sort    | 2.3638     | 2.4128     | 2.4543     |   1.0 | 23.02
Comm    | 0.33808    | 0.39549    | 0.44369    |   2.9 |  3.77
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.049397   | 0.15918    | 0.2213     |   9.0 |  1.52
MPI Sync| 0.17085    | 0.56713    | 0.92643    |  16.5 |  5.41
Other   |            | 7.816e-05  |            |       |  0.00

Particle moves    = 6400000000 (6.4B)
Cells touched     = 8943670955 (8.94B)
Particle comms    = 75375952 (75.4M)
Boundary collides = 13851998 (13.9M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 599614656 (600M)
Collide occurs    = 449157429 (449M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.38495e+06
Particle-moves/step: 6.4e+07
Cell-touches/particle/step: 1.39745
Particle comm iterations/step: 1
Particle fraction communicated: 0.0117775
Particle fraction colliding with boundary: 0.00216437
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0936898
Collisions/particle/step: 0.0701808
Reactions/particle/step: 0

Particles: 250000 ave 251281 max 248059 min
Histogram: 1 0 1 26 41 51 65 45 19 7
Cells:      25000 ave 25000 max 25000 min
Histogram: 256 0 0 0 0 0 0 0 0 0
GhostCell: 5800.25 ave 9496 max 2716 min
Histogram: 8 36 4 64 48 24 32 16 20 4
EmptyCell: 0 ave 0 max 0 min
Histogram: 256 0 0 0 0 0 0 0 0 0
