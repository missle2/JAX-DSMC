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
  CPU time = 0.00843187 secs
  create/ghost percent = 86.935 13.065

balance_grid        rcb part
Balance grid migrated 1550800 cells
  CPU time = 0.0654063 secs
  reassign/sort/migrate/ghost percent = 32.4906 0.592148 29.2838 37.6335

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

collide		    vss air ar.vss

create_particles    air n $n
create_particles    air n 16000000
Created 16000000 particles
  CPU time = 0.206843 secs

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
  grid      (ave,min,max) = 10.549 10.1388 11.0763
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 59.5862 59.1761 60.1136
Step CPU Np Natt Ncoll c_temp 
       0            0 16000000        0        0    273.11831 
      30     1.873186 16000000 16051325 11298272    273.11831 
Loop time of 1.87323 on 32 procs for 30 steps with 16000000 particles
Performance: 16.015 timesteps/s, 256.242 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.70587    | 0.7296     | 0.75087    |   1.2 | 38.95
Coll    | 0.68259    | 0.68917    | 0.69557    |   0.4 | 36.79
Sort    | 0.1788     | 0.1811     | 0.18437    |   0.3 |  9.67
Comm    | 0.18431    | 0.21053    | 0.22162    |   1.8 | 11.24
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.0041654  | 0.0046664  | 0.0051617  |   0.4 |  0.25
MPI Sync| 0.029357   | 0.057974   | 0.092007   |   6.7 |  3.09
Other   |            | 0.0001955  |            |       |  0.01

Particle moves    = 480000000 (480M)
Cells touched     = 2393689732 (2.39B)
Particle comms    = 37096330 (37.1M)
Boundary collides = 16504863 (16.5M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 464776814 (465M)
Collide occurs    = 337451814 (337M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 8.00755e+06
Particle-moves/step: 1.6e+07
Cell-touches/particle/step: 4.98685
Particle comm iterations/step: 3
Particle fraction communicated: 0.077284
Particle fraction colliding with boundary: 0.0343851
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.968285
Collisions/particle/step: 0.703025
Reactions/particle/step: 0

Particles: 500000 ave 501580 max 498431 min
Histogram: 3 1 0 3 6 11 4 2 0 2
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
      30            0 16000000 16051325 11298272    273.11831 
     100    1.5067897 16000000  1535516  1129458    273.11831 
     130    2.1519965 16000000  1556771  1130784    273.11831 
Loop time of 2.15204 on 32 procs for 100 steps with 16000000 particles
Performance: 46.468 timesteps/s, 743.481 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.96666    | 1.0109     | 1.0557     |   1.9 | 46.97
Coll    | 0.34548    | 0.35114    | 0.36186    |   0.7 | 16.32
Sort    | 0.58421    | 0.60158    | 0.60889    |   0.7 | 27.95
Comm    | 0.074573   | 0.08737    | 0.093489   |   1.6 |  4.06
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.0097079  | 0.010326   | 0.010881   |   0.3 |  0.48
MPI Sync| 0.044719   | 0.09069    | 0.13925    |   7.5 |  4.21
Other   |            | 3.632e-05  |            |       |  0.00

Particle moves    = 1600000000 (1.6B)
Cells touched     = 2233845137 (2.23B)
Particle comms    = 14577407 (14.6M)
Boundary collides = 5499204 (5.5M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 149911744 (150M)
Collide occurs    = 112278367 (112M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.32338e+07
Particle-moves/step: 1.6e+07
Cell-touches/particle/step: 1.39615
Particle comm iterations/step: 1
Particle fraction communicated: 0.00911088
Particle fraction colliding with boundary: 0.003437
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0936948
Collisions/particle/step: 0.070174
Reactions/particle/step: 0

Particles: 500000 ave 501643 max 498903 min
Histogram: 3 5 3 5 6 5 2 2 0 1
Cells:      50000 ave 50000 max 50000 min
Histogram: 32 0 0 0 0 0 0 0 0 0
GhostCell: 8092.19 ave 10690 max 5539 min
Histogram: 4 0 0 14 0 0 8 0 0 6
EmptyCell: 0 ave 0 max 0 min
Histogram: 32 0 0 0 0 0 0 0 0 0
