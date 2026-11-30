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
  CPU time = 0.00185824 secs
  create/ghost percent = 68.4199 31.5801

balance_grid        rcb part
Balance grid migrated 793995 cells
  CPU time = 0.030136 secs
  reassign/sort/migrate/ghost percent = 50.4888 0.0932241 25.8518 23.5662

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

collide		    vss air ar.vss

create_particles    air n $n
create_particles    air n 8000000
Created 8000000 particles
  CPU time = 0.0143929 secs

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
  particles (ave,min,max) = 6.25 6.25 6.25
  grid      (ave,min,max) = 2.20227 1.51379 2.45129
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 8.45227 7.76379 8.70129
Step CPU Np Natt Ncoll c_temp 
       0            0  8000000        0        0    273.18755 
      30   0.24611514  8000000  8026788  5651196    273.18755 
Loop time of 0.246166 on 128 procs for 30 steps with 8000000 particles
Performance: 121.869 timesteps/s, 974.953 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.085103   | 0.089302   | 0.092814   |   0.5 | 36.28
Coll    | 0.061258   | 0.062039   | 0.064919   |   0.2 | 25.20
Sort    | 0.013378   | 0.014611   | 0.015466   |   0.3 |  5.94
Comm    | 0.041898   | 0.056818   | 0.063271   |   1.6 | 23.08
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.00017637 | 0.00031299 | 0.00040714 |   0.0 |  0.13
MPI Sync| 0.013356   | 0.022916   | 0.040187   |   3.2 |  9.31
Other   |            | 0.0001663  |            |       |  0.07

Particle moves    = 240000000 (240M)
Cells touched     = 1203423363 (1.2B)
Particle comms    = 43146708 (43.1M)
Boundary collides = 10390012 (10.4M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 232364193 (232M)
Collide occurs    = 168720801 (169M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 7.61682e+06
Particle-moves/step: 8e+06
Cell-touches/particle/step: 5.01426
Particle comm iterations/step: 3.06667
Particle fraction communicated: 0.179778
Particle fraction colliding with boundary: 0.0432917
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.968184
Collisions/particle/step: 0.703003
Reactions/particle/step: 0

Particles: 62500 ave 63139 max 61960 min
Histogram: 6 10 14 18 28 22 12 13 1 4
Cells:      6250 ave 6250 max 6250 min
Histogram: 128 0 0 0 0 0 0 0 0 0
GhostCell: 2488.74 ave 4054 max 1394 min
Histogram: 8 6 27 18 31 11 12 9 4 2
EmptyCell: 0 ave 0 max 0 min
Histogram: 128 0 0 0 0 0 0 0 0 0
timestep 	    7.00E-9
run                 ${steps}
run                 100
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 6.25 6.25 6.25
  grid      (ave,min,max) = 2.20227 1.51379 2.45129
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 8.45227 7.76379 8.70129
Step CPU Np Natt Ncoll c_temp 
      30            0  8000000  8026788  5651196    273.18755 
     100   0.12099207  8000000   767168   564433    273.18755 
     130   0.17317642  8000000   778091   565139    273.18755 
Loop time of 0.17322 on 128 procs for 100 steps with 8000000 particles
Performance: 577.302 timesteps/s, 4.618 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.058918   | 0.061329   | 0.063225   |   0.4 | 35.41
Coll    | 0.027193   | 0.027576   | 0.028918   |   0.1 | 15.92
Sort    | 0.035071   | 0.037571   | 0.039592   |   0.4 | 21.69
Comm    | 0.019197   | 0.024775   | 0.027645   |   1.1 | 14.30
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.00041581 | 0.00054037 | 0.00066552 |   0.0 |  0.31
MPI Sync| 0.017314   | 0.021419   | 0.026906   |   1.4 | 12.37
Other   |            | 8.766e-06  |            |       |  0.01

Particle moves    = 800000000 (800M)
Cells touched     = 1116254277 (1.12B)
Particle comms    = 18065820 (18.1M)
Boundary collides = 3466296 (3.47M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 74956080 (75M)
Collide occurs    = 56147529 (56.1M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 3.60814e+07
Particle-moves/step: 8e+06
Cell-touches/particle/step: 1.39532
Particle comm iterations/step: 1
Particle fraction communicated: 0.0225823
Particle fraction colliding with boundary: 0.00433287
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0936951
Collisions/particle/step: 0.0701844
Reactions/particle/step: 0

Particles: 62500 ave 63298 max 61842 min
Histogram: 3 6 18 21 32 25 13 7 2 1
Cells:      6250 ave 6250 max 6250 min
Histogram: 128 0 0 0 0 0 0 0 0 0
GhostCell: 2488.74 ave 4054 max 1394 min
Histogram: 8 6 27 18 31 11 12 9 4 2
EmptyCell: 0 ave 0 max 0 min
Histogram: 128 0 0 0 0 0 0 0 0 0
