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
variable            lx equal 50*1.0e-5
variable            ly equal $y*1.0e-5
variable            ly equal 80*1.0e-5
variable            lz equal $z*1.0e-5
variable            lz equal 100*1.0e-5

variable            n equal 10*$x*$y*$z
variable            n equal 10*50*$y*$z
variable            n equal 10*50*80*$z
variable            n equal 10*50*80*100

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
create_box  	    0 0.0005 0 0.0008 0 ${lz}
create_box  	    0 0.0005 0 0.0008 0 0.001
Created orthogonal box = (0 0 0) to (0.0005 0.0008 0.001)
create_grid 	    $x $y $z
create_grid 	    50 $y $z
create_grid 	    50 80 $z
create_grid 	    50 80 100
WARNING: Could not acquire nearby ghost cells b/c grid partition is not clumped (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/grid.cpp:486)
Created 400000 child grid cells
  CPU time = 0.00169598 secs
  create/ghost percent = 67.991 32.009

balance_grid        rcb part
Balance grid migrated 397050 cells
  CPU time = 0.0241219 secs
  reassign/sort/migrate/ghost percent = 56.3968 0.0849808 24.6737 18.8445

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

collide		    vss air ar.vss

create_particles    air n $n
create_particles    air n 4000000
Created 4000000 particles
  CPU time = 0.00669352 secs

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
  particles (ave,min,max) = 3.125 3.125 3.125
  grid      (ave,min,max) = 1.51379 1.51379 1.51379
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 4.63879 4.63879 4.63879
Step CPU Np Natt Ncoll c_temp 
       0            0  4000000        0        0    273.17323 
      30    0.1438014  4000000  4011916  2824086    273.17323 
Loop time of 0.143841 on 128 procs for 30 steps with 4000000 particles
Performance: 208.563 timesteps/s, 834.253 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.043679   | 0.046006   | 0.05209    |   0.5 | 31.98
Coll    | 0.031274   | 0.03201    | 0.03387    |   0.2 | 22.25
Sort    | 0.0070576  | 0.0076749  | 0.0082065  |   0.3 |  5.34
Comm    | 0.031763   | 0.039666   | 0.043436   |   1.1 | 27.58
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.00010975 | 0.00019344 | 0.00026627 |   0.0 |  0.13
MPI Sync| 0.0087753  | 0.018115   | 0.028613   |   2.2 | 12.59
Other   |            | 0.0001766  |            |       |  0.12

Particle moves    = 120000000 (120M)
Cells touched     = 601149234 (601M)
Particle comms    = 26323552 (26.3M)
Boundary collides = 6797107 (6.8M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 116185485 (116M)
Collide occurs    = 84363486 (84.4M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 6.5176e+06
Particle-moves/step: 4e+06
Cell-touches/particle/step: 5.00958
Particle comm iterations/step: 3.03333
Particle fraction communicated: 0.219363
Particle fraction colliding with boundary: 0.0566426
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.968212
Collisions/particle/step: 0.703029
Reactions/particle/step: 0

Particles: 31250 ave 31807 max 30795 min
Histogram: 5 5 13 26 28 25 17 6 2 1
Cells:      3125 ave 3125 max 3125 min
Histogram: 128 0 0 0 0 0 0 0 0 0
GhostCell: 1687.19 ave 2395 max 991 min
Histogram: 4 2 22 10 28 24 12 14 6 6
EmptyCell: 0 ave 0 max 0 min
Histogram: 128 0 0 0 0 0 0 0 0 0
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
      30            0  4000000  4011916  2824086    273.17323 
     100  0.074071769  4000000   383909   282453    273.17323 
     130   0.10465155  4000000   388819   282410    273.17323 
Loop time of 0.104701 on 128 procs for 100 steps with 4000000 particles
Performance: 955.097 timesteps/s, 3.820 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.030924   | 0.032189   | 0.037798   |   0.4 | 30.74
Coll    | 0.014381   | 0.014835   | 0.015233   |   0.1 | 14.17
Sort    | 0.019448   | 0.020675   | 0.022049   |   0.3 | 19.75
Comm    | 0.017836   | 0.022045   | 0.024453   |   0.8 | 21.05
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.0002525  | 0.00033328 | 0.00043063 |   0.0 |  0.32
MPI Sync| 0.0051605  | 0.014616   | 0.019474   |   1.4 | 13.96
Other   |            | 8.867e-06  |            |       |  0.01

Particle moves    = 400000000 (400M)
Cells touched     = 557587359 (558M)
Particle comms    = 12506046 (12.5M)
Boundary collides = 2265276 (2.27M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 37476719 (37.5M)
Collide occurs    = 28070869 (28.1M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.98468e+07
Particle-moves/step: 4e+06
Cell-touches/particle/step: 1.39397
Particle comm iterations/step: 1
Particle fraction communicated: 0.0312651
Particle fraction colliding with boundary: 0.00566319
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0936918
Collisions/particle/step: 0.0701772
Reactions/particle/step: 0

Particles: 31250 ave 31628 max 30846 min
Histogram: 3 5 13 15 15 32 28 7 8 2
Cells:      3125 ave 3125 max 3125 min
Histogram: 128 0 0 0 0 0 0 0 0 0
GhostCell: 1687.19 ave 2395 max 991 min
Histogram: 4 2 22 10 28 24 12 14 6 6
EmptyCell: 0 ave 0 max 0 min
Histogram: 128 0 0 0 0 0 0 0 0 0
