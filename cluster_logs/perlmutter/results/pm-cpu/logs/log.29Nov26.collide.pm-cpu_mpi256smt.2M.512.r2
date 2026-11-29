SPARTA (24 Sep 2025)
Running on 512 MPI task(s)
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
  CPU time = 0.0105063 secs
  create/ghost percent = 54.3227 45.6773

balance_grid        rcb part
Balance grid migrated 199654 cells
  CPU time = 0.079222 secs
  reassign/sort/migrate/ghost percent = 57.897 0.0824721 27.1231 14.8974

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

collide		    vss air ar.vss

create_particles    air n $n
create_particles    air n 2000000
Created 2000000 particles
  CPU time = 0.0138634 secs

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
  particles (ave,min,max) = 1.5625 1.5625 1.5625
  grid      (ave,min,max) = 1.51379 1.51379 1.51379
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 3.07629 3.07629 3.07629
Step CPU Np Natt Ncoll c_temp 
       0            0  2000000        0        0    273.13315 
      10  0.048116641  2000000  1926287  1409995    273.13315 
      20  0.083203571  2000000  1978722  1411517    273.13315 
      30   0.11737137  2000000  2005887  1412680    273.13315 
Loop time of 0.117438 on 512 procs for 30 steps with 2000000 particles
Performance: 255.455 timesteps/s, 510.909 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.021039   | 0.024078   | 0.027851   |   0.5 | 20.50
Coll    | 0.020869   | 0.024073   | 0.026275   |   0.6 | 20.50
Sort    | 0.0021593  | 0.0032047  | 0.0036058  |   0.3 |  2.73
Comm    | 0.03402    | 0.047098   | 0.051513   |   1.1 | 40.10
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.00039665 | 0.0006114  | 0.00078449 |   0.0 |  0.52
MPI Sync| 0.012352   | 0.018369   | 0.034528   |   2.2 | 15.64
Other   |            | 3.924e-06  |            |       |  0.00

Particle moves    = 60000000 (60M)
Cells touched     = 303854881 (304M)
Particle comms    = 26951392 (27M)
Boundary collides = 4194154 (4.19M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 58087980 (58.1M)
Collide occurs    = 42177342 (42.2M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 997870
Particle-moves/step: 2e+06
Cell-touches/particle/step: 5.06425
Particle comm iterations/step: 3.16667
Particle fraction communicated: 0.44919
Particle fraction colliding with boundary: 0.0699026
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.968133
Collisions/particle/step: 0.702956
Reactions/particle/step: 0

Particles: 3906.25 ave 4133 max 3727 min
Histogram: 10 22 61 119 129 78 57 28 5 3
Cells:      390.625 ave 391 max 390 min
Histogram: 192 0 0 0 0 0 0 0 0 320
GhostCell: 602.967 ave 1010 max 313 min
Histogram: 27 18 93 148 37 111 41 29 5 3
EmptyCell: 0 ave 0 max 0 min
Histogram: 512 0 0 0 0 0 0 0 0 0
timestep 	    7.00E-9
run                 ${steps}
run                 100
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 1.5625 1.5625 1.5625
  grid      (ave,min,max) = 1.51379 1.51379 1.51379
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 3.07629 3.07629 3.07629
Step CPU Np Natt Ncoll c_temp 
      30            0  2000000  2005887  1412680    273.13315 
      40  0.007362754  2000000   180456   140873    273.13315 
      50  0.014974851  2000000   183527   141281    273.13315 
      60   0.02296356  2000000   186256   141615    273.13315 
      70  0.034021341  2000000   187996   141370    273.13315 
      80  0.041858294  2000000   189210   140950    273.13315 
      90  0.049725617  2000000   190812   141259    273.13315 
     100  0.057485522  2000000   192069   141465    273.13315 
     110  0.065402972  2000000   192703   140816    273.13315 
     120  0.072884105  2000000   193485   141200    273.13315 
     130  0.083395605  2000000   194527   140984    273.13315 
Loop time of 0.0834564 on 512 procs for 100 steps with 2000000 particles
Performance: 1198.230 timesteps/s, 2.396 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.015247   | 0.016522   | 0.017805   |   0.3 | 19.80
Coll    | 0.0091678  | 0.010715   | 0.014978   |   1.0 | 12.84
Sort    | 0.0015002  | 0.0063522  | 0.0098894  |   2.1 |  7.61
Comm    | 0.027688   | 0.035522   | 0.043348   |   1.3 | 42.56
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.0018736  | 0.0024009  | 0.0034401  |   0.5 |  2.88
MPI Sync| 0.0058911  | 0.011934   | 0.021579   |   2.1 | 14.30
Other   |            | 1.015e-05  |            |       |  0.01

Particle moves    = 200000000 (200M)
Cells touched     = 278524520 (279M)
Particle comms    = 13161100 (13.2M)
Boundary collides = 1399430 (1.4M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 18732660 (18.7M)
Collide occurs    = 14035108 (14M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 4.68059e+06
Particle-moves/step: 2e+06
Cell-touches/particle/step: 1.39262
Particle comm iterations/step: 1
Particle fraction communicated: 0.0658055
Particle fraction colliding with boundary: 0.00699715
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0936633
Collisions/particle/step: 0.0701755
Reactions/particle/step: 0

Particles: 3906.25 ave 4112 max 3749 min
Histogram: 10 26 74 111 115 94 52 22 3 5
Cells:      390.625 ave 391 max 390 min
Histogram: 192 0 0 0 0 0 0 0 0 320
GhostCell: 602.967 ave 1010 max 313 min
Histogram: 27 18 93 148 37 111 41 29 5 3
EmptyCell: 0 ave 0 max 0 min
Histogram: 512 0 0 0 0 0 0 0 0 0
