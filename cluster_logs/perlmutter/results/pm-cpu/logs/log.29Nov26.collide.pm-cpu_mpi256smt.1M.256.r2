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
variable            lx equal 40*1.0e-5
variable            ly equal $y*1.0e-5
variable            ly equal 50*1.0e-5
variable            lz equal $z*1.0e-5
variable            lz equal 50*1.0e-5

variable            n equal 10*$x*$y*$z
variable            n equal 10*40*$y*$z
variable            n equal 10*40*50*$z
variable            n equal 10*40*50*50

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
create_box  	    0 0.0004 0 ${ly} 0 ${lz}
create_box  	    0 0.0004 0 0.0005 0 ${lz}
create_box  	    0 0.0004 0 0.0005 0 0.0005
Created orthogonal box = (0 0 0) to (0.0004 0.0005 0.0005)
create_grid 	    $x $y $z
create_grid 	    40 $y $z
create_grid 	    40 50 $z
create_grid 	    40 50 50
WARNING: Could not acquire nearby ghost cells b/c grid partition is not clumped (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/grid.cpp:486)
Created 100000 child grid cells
  CPU time = 0.00951184 secs
  create/ghost percent = 53.6235 46.3765

balance_grid        rcb part
Balance grid migrated 99668 cells
  CPU time = 0.0526731 secs
  reassign/sort/migrate/ghost percent = 59.5625 0.0569513 24.307 16.0735

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

collide		    vss air ar.vss

create_particles    air n $n
create_particles    air n 1000000
Created 1000000 particles
  CPU time = 0.00566654 secs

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
       0            0  1000000        0        0    273.01498 
      10  0.039722449  1000000   963721   705065    273.01498 
      20  0.071066091  1000000   990429   705678    273.01498 
      30   0.10205524  1000000  1003062   706376    273.01498 
Loop time of 0.102101 on 256 procs for 30 steps with 1000000 particles
Performance: 293.828 timesteps/s, 293.828 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.021005   | 0.023696   | 0.025386   |   0.6 | 23.21
Coll    | 0.020995   | 0.02425    | 0.028233   |   0.7 | 23.75
Sort    | 0.0023377  | 0.0032103  | 0.0034519  |   0.3 |  3.14
Comm    | 0.027953   | 0.038816   | 0.042149   |   1.1 | 38.02
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.00022879 | 0.00050389 | 0.00065803 |   0.0 |  0.49
MPI Sync| 0.006986   | 0.01162    | 0.026799   |   2.5 | 11.38
Other   |            | 3.438e-06  |            |       |  0.00

Particle moves    = 30000000 (30M)
Cells touched     = 151261781 (151M)
Particle comms    = 13096263 (13.1M)
Boundary collides = 2596633 (2.6M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 29056886 (29.1M)
Collide occurs    = 21091894 (21.1M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 1.14777e+06
Particle-moves/step: 1e+06
Cell-touches/particle/step: 5.04206
Particle comm iterations/step: 3.16667
Particle fraction communicated: 0.436542
Particle fraction colliding with boundary: 0.0865544
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.968563
Collisions/particle/step: 0.703063
Reactions/particle/step: 0

Particles: 3906.25 ave 4116 max 3695 min
Histogram: 1 3 24 31 62 73 40 16 4 2
Cells:      390.625 ave 391 max 390 min
Histogram: 96 0 0 0 0 0 0 0 0 160
GhostCell: 573.691 ave 1010 max 313 min
Histogram: 16 15 82 40 27 46 14 14 1 1
EmptyCell: 0 ave 0 max 0 min
Histogram: 256 0 0 0 0 0 0 0 0 0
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
      30            0  1000000  1003062   706376    273.01498 
      40  0.006553226  1000000    90293    70629    273.01498 
      50  0.013169905  1000000    91581    70349    273.01498 
      60  0.019659047  1000000    93304    70742    273.01498 
      70  0.026178218  1000000    93863    70518    273.01498 
      80  0.033122932  1000000    94615    70617    273.01498 
      90    0.0398623  1000000    95283    70721    273.01498 
     100  0.046611957  1000000    95948    70656    273.01498 
     110  0.053429285  1000000    96601    70584    273.01498 
     120   0.06010054  1000000    96964    70617    273.01498 
     130   0.06673831  1000000    97105    70525    273.01498 
Loop time of 0.0667807 on 256 procs for 100 steps with 1000000 particles
Performance: 1497.439 timesteps/s, 1.497 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.015683   | 0.016997   | 0.017922   |   0.3 | 25.45
Coll    | 0.0094507  | 0.010699   | 0.014457   |   1.0 | 16.02
Sort    | 0.0014266  | 0.0052391  | 0.0075831  |   1.7 |  7.85
Comm    | 0.018141   | 0.025131   | 0.029677   |   1.5 | 37.63
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.0012317  | 0.0017265  | 0.0026273  |   0.6 |  2.59
MPI Sync| 0.0030258  | 0.0069787  | 0.015897   |   2.8 | 10.45
Other   |            | 9.147e-06  |            |       |  0.01

Particle moves    = 100000000 (100M)
Cells touched     = 139080021 (139M)
Particle comms    = 6270411 (6.27M)
Boundary collides = 865628 (0.866M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 9368260 (9.37M)
Collide occurs    = 7017417 (7.02M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 5.84937e+06
Particle-moves/step: 1e+06
Cell-touches/particle/step: 1.3908
Particle comm iterations/step: 1
Particle fraction communicated: 0.0627041
Particle fraction colliding with boundary: 0.00865628
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0936826
Collisions/particle/step: 0.0701742
Reactions/particle/step: 0

Particles: 3906.25 ave 4071 max 3705 min
Histogram: 1 1 9 40 53 52 58 24 12 6
Cells:      390.625 ave 391 max 390 min
Histogram: 96 0 0 0 0 0 0 0 0 160
GhostCell: 573.691 ave 1010 max 313 min
Histogram: 16 15 82 40 27 46 14 14 1 1
EmptyCell: 0 ave 0 max 0 min
Histogram: 256 0 0 0 0 0 0 0 0 0
