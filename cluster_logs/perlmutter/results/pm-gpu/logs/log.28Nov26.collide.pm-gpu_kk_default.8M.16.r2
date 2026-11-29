SPARTA (24 Sep 2025)
KOKKOS mode is enabled (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/KOKKOS/kokkos.cpp:50)
  requested 4 GPU(s) per node
  requested 1 thread(s) per MPI task
Running on 16 MPI task(s)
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
global              particle/reorder 10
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
  CPU time = 0.00866593 secs
  create/ghost percent = 90.1168 9.88317

balance_grid        rcb part
Balance grid migrated 750000 cells
  CPU time = 0.0590387 secs
  reassign/sort/migrate/ghost percent = 53.7751 0.188224 15.795 30.2417

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

collide		    vss air ar.vss

create_particles    air n $n
create_particles    air n 8000000
Created 8000000 particles
  CPU time = 0.191355 secs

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
  grid      (ave,min,max) = 10.8888 10.5763 11.5763
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 59.9261 59.6136 60.6136
Step CPU Np Natt Ncoll c_temp 
       0            0  8000000        0        0    273.03792 
      30   0.25212363  8000000  8024899  5649442    273.03792 
Loop time of 0.252309 on 16 procs for 30 steps with 8000000 particles
Performance: 118.902 timesteps/s, 951.215 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.047195   | 0.048718   | 0.050767   |   0.4 | 19.31
Coll    | 0.01698    | 0.017196   | 0.017412   |   0.1 |  6.82
Sort    | 0.0045188  | 0.0047422  | 0.0049666  |   0.2 |  1.88
Comm    | 0.11239    | 0.14276    | 0.16231    |   4.8 | 56.58
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.0043347  | 0.004368   | 0.0043916  |   0.0 |  1.73
MPI Sync| 0.013905   | 0.034507   | 0.064013   |  10.0 | 13.68
Other   |            | 1.638e-05  |            |       |  0.01

Particle moves    = 240000000 (240M)
Cells touched     = 1194735565 (1.19B)
Particle comms    = 16515428 (16.5M)
Boundary collides = 10388039 (10.4M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 232354113 (232M)
Collide occurs    = 168705685 (169M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 5.94509e+07
Particle-moves/step: 8e+06
Cell-touches/particle/step: 4.97806
Particle comm iterations/step: 3
Particle fraction communicated: 0.0688143
Particle fraction colliding with boundary: 0.0432835
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.968142
Collisions/particle/step: 0.70294
Reactions/particle/step: 0

Particles: 500000 ave 501211 max 498785 min
Histogram: 2 0 3 3 0 2 1 2 0 3
Cells:      50000 ave 50000 max 50000 min
Histogram: 16 0 0 0 0 0 0 0 0 0
GhostCell: 6351.81 ave 9976 max 4366 min
Histogram: 4 0 4 3 0 0 3 1 0 1
EmptyCell: 0 ave 0 max 0 min
Histogram: 16 0 0 0 0 0 0 0 0 0
timestep 	    7.00E-9
run                 ${steps}
run                 1000
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 49.0373 49.0373 49.0373
  grid      (ave,min,max) = 10.8888 10.5763 11.5763
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 59.9261 59.6136 60.6136
Step CPU Np Natt Ncoll c_temp 
      30            0  8000000  8024899  5649442    273.03792 
     100    0.1008045  8000000   767307   563693    273.03792 
     200   0.24224483  8000000   792348   565812    273.03792 
     300   0.38532603  8000000   803583   565221    273.03792 
     400   0.52702417  8000000   810895   565611    273.03792 
     500   0.66973551  8000000   816889   565183    273.03792 
     600   0.81439633  8000000   820986   565610    273.03792 
     700   0.95734767  8000000   824563   565588    273.03792 
     800    1.1000079  8000000   826958   565350    273.03792 
     900    1.2420936  8000000   829976   565070    273.03792 
    1000    1.3837656  8000000   831999   565536    273.03792 
    1030    1.4293047  8000000   832709   565457    273.03792 
Loop time of 1.4295 on 16 procs for 1000 steps with 8000000 particles
Performance: 699.547 timesteps/s, 5.596 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.29868    | 0.30233    | 0.30614    |   0.4 | 21.15
Coll    | 0.15315    | 0.15564    | 0.15697    |   0.2 | 10.89
Sort    | 0.10252    | 0.10373    | 0.10486    |   0.2 |  7.26
Comm    | 0.58061    | 0.69815    | 0.74022    |   4.5 | 48.84
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.04748    | 0.047893   | 0.049164   |   0.2 |  3.35
MPI Sync| 0.078745   | 0.12167    | 0.24127    |  11.0 |  8.51
Other   |            | 8.467e-05  |            |       |  0.01

Particle moves    = 8000000000 (8B)
Cells touched     = 11161682453 (11.2B)
Particle comms    = 55823317 (55.8M)
Boundary collides = 34625805 (34.6M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 809563041 (810M)
Collide occurs    = 564930179 (565M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 3.49774e+08
Particle-moves/step: 8e+06
Cell-touches/particle/step: 1.39521
Particle comm iterations/step: 1
Particle fraction communicated: 0.00697791
Particle fraction colliding with boundary: 0.00432823
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.101195
Collisions/particle/step: 0.0706163
Reactions/particle/step: 0

Particles: 500000 ave 502122 max 498141 min
Histogram: 1 0 3 3 3 2 1 1 0 2
Cells:      50000 ave 50000 max 50000 min
Histogram: 16 0 0 0 0 0 0 0 0 0
GhostCell: 6351.81 ave 9976 max 4366 min
Histogram: 4 0 4 3 0 0 3 1 0 1
EmptyCell: 0 ave 0 max 0 min
Histogram: 16 0 0 0 0 0 0 0 0 0
