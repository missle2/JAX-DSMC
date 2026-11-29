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
  CPU time = 0.00171115 secs
  create/ghost percent = 67.4062 32.5938

balance_grid        rcb part
Balance grid migrated 397050 cells
  CPU time = 0.025078 secs
  reassign/sort/migrate/ghost percent = 55.9099 0.0938114 24.8179 19.1784

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

collide		    vss air ar.vss

create_particles    air n $n
create_particles    air n 4000000
Created 4000000 particles
  CPU time = 0.00748826 secs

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
       0            0  4000000        0        0    273.16408 
      10  0.053319762  4000000  3852037  2818131    273.16408 
      20  0.098358887  4000000  3958463  2823284    273.16408 
      30   0.14182113  4000000  4013539  2824074    273.16408 
Loop time of 0.141881 on 128 procs for 30 steps with 4000000 particles
Performance: 211.444 timesteps/s, 845.778 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.043847   | 0.046225   | 0.048766   |   0.5 | 32.58
Coll    | 0.031266   | 0.031924   | 0.032502   |   0.1 | 22.50
Sort    | 0.0068184  | 0.0076246  | 0.0081895  |   0.3 |  5.37
Comm    | 0.034448   | 0.042312   | 0.045644   |   1.1 | 29.82
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.00068485 | 0.00096248 | 0.0011273  |   0.0 |  0.68
MPI Sync| 0.0071203  | 0.012668   | 0.022422   |   2.7 |  8.93
Other   |            | 0.0001655  |            |       |  0.12

Particle moves    = 120000000 (120M)
Cells touched     = 601129146 (601M)
Particle comms    = 26323089 (26.3M)
Boundary collides = 6794262 (6.79M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 116191439 (116M)
Collide occurs    = 84351346 (84.4M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 6.60764e+06
Particle-moves/step: 4e+06
Cell-touches/particle/step: 5.00941
Particle comm iterations/step: 3.06667
Particle fraction communicated: 0.219359
Particle fraction colliding with boundary: 0.0566188
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.968262
Collisions/particle/step: 0.702928
Reactions/particle/step: 0

Particles: 31250 ave 31686 max 30767 min
Histogram: 4 6 7 19 26 16 19 19 8 4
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
      30            0  4000000  4013539  2824074    273.16408 
      40  0.011286093  4000000   361407   282174    273.16408 
      50  0.022481309  4000000   366585   282203    273.16408 
      60  0.033375964  4000000   371695   281679    273.16408 
      70  0.043895122  4000000   375467   282216    273.16408 
      80  0.054372048  4000000   378714   282292    273.16408 
      90  0.064721999  4000000   381595   282270    273.16408 
     100  0.075158036  4000000   384041   282273    273.16408 
     110   0.08527237  4000000   385827   283194    273.16408 
     120  0.095267976  4000000   387053   282252    273.16408 
     130   0.10557298  4000000   388760   282534    273.16408 
Loop time of 0.105626 on 128 procs for 100 steps with 4000000 particles
Performance: 946.738 timesteps/s, 3.787 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.03034    | 0.032281   | 0.033774   |   0.3 | 30.56
Coll    | 0.014601   | 0.014899   | 0.015257   |   0.1 | 14.11
Sort    | 0.019333   | 0.020478   | 0.021947   |   0.4 | 19.39
Comm    | 0.017835   | 0.022598   | 0.024746   |   0.9 | 21.39
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.0025602  | 0.0029792  | 0.0035369  |   0.4 |  2.82
MPI Sync| 0.0084893  | 0.012382   | 0.017968   |   1.4 | 11.72
Other   |            | 8.912e-06  |            |       |  0.01

Particle moves    = 400000000 (400M)
Cells touched     = 557577638 (558M)
Particle comms    = 12503162 (12.5M)
Boundary collides = 2265991 (2.27M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 37471363 (37.5M)
Collide occurs    = 28069065 (28.1M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.95856e+07
Particle-moves/step: 4e+06
Cell-touches/particle/step: 1.39394
Particle comm iterations/step: 1
Particle fraction communicated: 0.0312579
Particle fraction colliding with boundary: 0.00566498
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0936784
Collisions/particle/step: 0.0701727
Reactions/particle/step: 0

Particles: 31250 ave 31655 max 30891 min
Histogram: 8 7 13 23 23 13 23 12 3 3
Cells:      3125 ave 3125 max 3125 min
Histogram: 128 0 0 0 0 0 0 0 0 0
GhostCell: 1687.19 ave 2395 max 991 min
Histogram: 4 2 22 10 28 24 12 14 6 6
EmptyCell: 0 ave 0 max 0 min
Histogram: 128 0 0 0 0 0 0 0 0 0
