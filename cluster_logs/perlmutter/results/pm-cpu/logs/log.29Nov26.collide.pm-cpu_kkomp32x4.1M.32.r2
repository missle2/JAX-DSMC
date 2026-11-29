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
  CPU time = 0.00150441 secs
  create/ghost percent = 71.661 28.339

balance_grid        rcb part
Balance grid migrated 96544 cells
  CPU time = 0.0149398 secs
  reassign/sort/migrate/ghost percent = 63.6551 0.0738364 18.3051 17.9659

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

collide		    vss air ar.vss

create_particles    air n $n
create_particles    air n 1000000
Created 1000000 particles
  CPU time = 0.00687948 secs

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
       0            0  1000000        0        0    272.95115 
      10  0.046647795  1000000   963153   705164    272.95115 
      20   0.08678008  1000000   989864   706392    272.95115 
      30   0.12655635  1000000  1002845   706014    272.95115 
Loop time of 0.126571 on 32 procs for 30 steps with 1000000 particles
Performance: 237.021 timesteps/s, 237.021 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.042706   | 0.045609   | 0.047502   |   0.5 | 36.03
Coll    | 0.031096   | 0.031667   | 0.032184   |   0.1 | 25.02
Sort    | 0.0067686  | 0.0072733  | 0.0077641  |   0.3 |  5.75
Comm    | 0.026613   | 0.032912   | 0.035212   |   1.1 | 26.00
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.00035065 | 0.00065265 | 0.00077117 |   0.0 |  0.52
MPI Sync| 0.0042969  | 0.0083036  | 0.014153   |   2.8 |  6.56
Other   |            | 0.000154   |            |       |  0.12

Particle moves    = 30000000 (30M)
Cells touched     = 149053335 (149M)
Particle comms    = 5765421 (5.77M)
Boundary collides = 2596964 (2.6M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 29047144 (29M)
Collide occurs    = 21089886 (21.1M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 7.40692e+06
Particle-moves/step: 1e+06
Cell-touches/particle/step: 4.96844
Particle comm iterations/step: 3
Particle fraction communicated: 0.192181
Particle fraction colliding with boundary: 0.0865655
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.968238
Collisions/particle/step: 0.702996
Reactions/particle/step: 0

Particles: 31250 ave 31696 max 30835 min
Histogram: 1 2 2 9 2 7 5 3 0 1
Cells:      3125 ave 3125 max 3125 min
Histogram: 32 0 0 0 0 0 0 0 0 0
GhostCell: 1443.81 ave 1600 max 991 min
Histogram: 2 0 0 0 12 0 0 0 0 18
EmptyCell: 0 ave 0 max 0 min
Histogram: 32 0 0 0 0 0 0 0 0 0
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
      30            0  1000000  1002845   706014    272.95115 
      40   0.00976587  1000000    90389    70629    272.95115 
      50    0.0192007  1000000    91678    70329    272.95115 
      60  0.028391399  1000000    92861    70392    272.95115 
      70  0.037346352  1000000    93797    70458    272.95115 
      80  0.046436897  1000000    94543    70502    272.95115 
      90  0.054990014  1000000    95474    70749    272.95115 
     100  0.063626872  1000000    95912    70433    272.95115 
     110  0.072280343  1000000    96419    70776    272.95115 
     120  0.080853198  1000000    96931    70664    272.95115 
     130  0.089251195  1000000    97125    70452    272.95115 
Loop time of 0.0892681 on 32 procs for 100 steps with 1000000 particles
Performance: 1120.221 timesteps/s, 1.120 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.030469   | 0.031551   | 0.033013   |   0.3 | 35.34
Coll    | 0.014643   | 0.014973   | 0.016354   |   0.2 | 16.77
Sort    | 0.018316   | 0.020524   | 0.021673   |   0.5 | 22.99
Comm    | 0.01176    | 0.014543   | 0.01617    |   0.8 | 16.29
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.00092168 | 0.0012881  | 0.0016414  |   0.5 |  1.44
MPI Sync| 0.003973   | 0.0063812  | 0.0094839  |   1.9 |  7.15
Other   |            | 8.492e-06  |            |       |  0.01

Particle moves    = 100000000 (100M)
Cells touched     = 139076537 (139M)
Particle comms    = 2554102 (2.55M)
Boundary collides = 864424 (0.864M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 9369157 (9.37M)
Collide occurs    = 7016757 (7.02M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 3.50069e+07
Particle-moves/step: 1e+06
Cell-touches/particle/step: 1.39077
Particle comm iterations/step: 1
Particle fraction communicated: 0.025541
Particle fraction colliding with boundary: 0.00864424
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0936916
Collisions/particle/step: 0.0701676
Reactions/particle/step: 0

Particles: 31250 ave 31664 max 30964 min
Histogram: 3 4 4 4 4 8 3 0 1 1
Cells:      3125 ave 3125 max 3125 min
Histogram: 32 0 0 0 0 0 0 0 0 0
GhostCell: 1443.81 ave 1600 max 991 min
Histogram: 2 0 0 0 12 0 0 0 0 18
EmptyCell: 0 ave 0 max 0 min
Histogram: 32 0 0 0 0 0 0 0 0 0
