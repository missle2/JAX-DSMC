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
variable            lx equal 80*1.0e-5
variable            ly equal $y*1.0e-5
variable            ly equal 100*1.0e-5
variable            lz equal $z*1.0e-5
variable            lz equal 100*1.0e-5

variable            n equal 10*$x*$y*$z
variable            n equal 10*80*$y*$z
variable            n equal 10*80*100*$z
variable            n equal 10*80*100*100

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
create_box  	    0 0.0008 0 ${ly} 0 ${lz}
create_box  	    0 0.0008 0 0.001 0 ${lz}
create_box  	    0 0.0008 0 0.001 0 0.001
Created orthogonal box = (0 0 0) to (0.0008 0.001 0.001)
create_grid 	    $x $y $z
create_grid 	    80 $y $z
create_grid 	    80 100 $z
create_grid 	    80 100 100
WARNING: Could not acquire nearby ghost cells b/c grid partition is not clumped (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/grid.cpp:486)
Created 800000 child grid cells
  CPU time = 0.0108017 secs
  create/ghost percent = 53.9611 46.0389

balance_grid        rcb part
Balance grid migrated 796544 cells
  CPU time = 0.0726068 secs
  reassign/sort/migrate/ghost percent = 52.9697 0.359656 29.1458 17.5248

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

collide		    vss air ar.vss

create_particles    air n $n
create_particles    air n 8000000
Created 8000000 particles
  CPU time = 0.0168704 secs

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
       0            0  8000000        0        0    273.15157 
      10   0.28338928  8000000  7707119  5634677    273.15157 
      20   0.56502232  8000000  7915457  5647629    273.15157 
      30   0.85292101  8000000  8026380  5652666    273.15157 
Loop time of 0.852976 on 256 procs for 30 steps with 8000000 particles
Performance: 35.171 timesteps/s, 281.368 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.20796    | 0.21977    | 0.23288    |   1.1 | 25.77
Coll    | 0.22353    | 0.23335    | 0.30909    |   1.3 | 27.36
Sort    | 0.056424   | 0.060611   | 0.063618   |   0.6 |  7.11
Comm    | 0.20077    | 0.23984    | 0.25429    |   1.6 | 28.12
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.0005732  | 0.0081541  | 0.0098229  |   1.2 |  0.96
MPI Sync| 0.023658   | 0.091239   | 0.13035    |   4.1 | 10.70
Other   |            | 1.327e-05  |            |       |  0.00

Particle moves    = 240000000 (240M)
Cells touched     = 1206607817 (1.21B)
Particle comms    = 55334670 (55.3M)
Boundary collides = 10388879 (10.4M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 232366636 (232M)
Collide occurs    = 168731792 (169M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 1.09909e+06
Particle-moves/step: 8e+06
Cell-touches/particle/step: 5.02753
Particle comm iterations/step: 3.2
Particle fraction communicated: 0.230561
Particle fraction colliding with boundary: 0.043287
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.968194
Collisions/particle/step: 0.703049
Reactions/particle/step: 0

Particles: 31250 ave 31636 max 30732 min
Histogram: 1 11 18 18 41 54 46 28 24 15
Cells:      3125 ave 3125 max 3125 min
Histogram: 256 0 0 0 0 0 0 0 0 0
GhostCell: 1768.75 ave 2763 max 991 min
Histogram: 8 36 20 48 40 56 16 24 4 4
EmptyCell: 0 ave 0 max 0 min
Histogram: 256 0 0 0 0 0 0 0 0 0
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
      30            0  8000000  8026380  5652666    273.15157 
      40  0.081399986  8000000   722602   564751    273.15157 
      50   0.16415872  8000000   734796   564565    273.15157 
      60   0.24788955  8000000   743386   564528    273.15157 
      70   0.33049543  8000000   752585   565001    273.15157 
      80   0.41263615  8000000   758305   564970    273.15157 
      90   0.49457858  8000000   763615   565420    273.15157 
     100   0.57668391  8000000   767372   564525    273.15157 
     110   0.65971909  8000000   771854   564447    273.15157 
     120   0.74129946  8000000   774797   564899    273.15157 
     130   0.83982203  8000000   778139   565011    273.15157 
Loop time of 0.839867 on 256 procs for 100 steps with 8000000 particles
Performance: 119.066 timesteps/s, 952.532 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.24875    | 0.31583    | 0.3455     |   2.5 | 37.60
Coll    | 0.12937    | 0.13695    | 0.16413    |   0.9 | 16.31
Sort    | 0.13738    | 0.14708    | 0.15527    |   1.0 | 17.51
Comm    | 0.10802    | 0.12475    | 0.13391    |   1.4 | 14.85
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.0098034  | 0.016973   | 0.019616   |   0.7 |  2.02
MPI Sync| 0.053611   | 0.098253   | 0.18177    |   5.5 | 11.70
Other   |            | 3.174e-05  |            |       |  0.00

Particle moves    = 800000000 (800M)
Cells touched     = 1116232388 (1.12B)
Particle comms    = 23834642 (23.8M)
Boundary collides = 3464048 (3.46M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 74954646 (75M)
Collide occurs    = 56138902 (56.1M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 3.72083e+06
Particle-moves/step: 8e+06
Cell-touches/particle/step: 1.39529
Particle comm iterations/step: 1
Particle fraction communicated: 0.0297933
Particle fraction colliding with boundary: 0.00433006
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0936933
Collisions/particle/step: 0.0701736
Reactions/particle/step: 0

Particles: 31250 ave 31869 max 30670 min
Histogram: 1 11 23 40 56 66 39 15 3 2
Cells:      3125 ave 3125 max 3125 min
Histogram: 256 0 0 0 0 0 0 0 0 0
GhostCell: 1768.75 ave 2763 max 991 min
Histogram: 8 36 20 48 40 56 16 24 4 4
EmptyCell: 0 ave 0 max 0 min
Histogram: 256 0 0 0 0 0 0 0 0 0
