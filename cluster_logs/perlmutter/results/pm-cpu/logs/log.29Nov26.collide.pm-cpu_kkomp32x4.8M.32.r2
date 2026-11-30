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
  CPU time = 0.00503822 secs
  create/ghost percent = 85.9798 14.0202

balance_grid        rcb part
Balance grid migrated 775000 cells
  CPU time = 0.0374948 secs
  reassign/sort/migrate/ghost percent = 37.4884 0.176928 26.8936 35.441

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

collide		    vss air ar.vss

create_particles    air n $n
create_particles    air n 8000000
Created 8000000 particles
  CPU time = 0.0921982 secs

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
  particles (ave,min,max) = 25.164 25.164 25.164
  grid      (ave,min,max) = 5.85559 5.82629 6.76379
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 31.0196 30.9903 31.9278
Step CPU Np Natt Ncoll c_temp 
       0            0  8000000        0        0    273.12098 
      30   0.92958112  8000000  8027087  5651468    273.12098 
Loop time of 0.929631 on 32 procs for 30 steps with 8000000 particles
Performance: 32.271 timesteps/s, 258.167 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.3511     | 0.36064    | 0.36992    |   0.8 | 38.79
Coll    | 0.31259    | 0.32015    | 0.32819    |   0.6 | 34.44
Sort    | 0.078676   | 0.081169   | 0.085738   |   0.6 |  8.73
Comm    | 0.10213    | 0.12415    | 0.13514    |   2.0 | 13.36
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.00054212 | 0.0028695  | 0.0036409  |   1.4 |  0.31
MPI Sync| 0.022678   | 0.040489   | 0.062693   |   4.7 |  4.36
Other   |            | 0.0001574  |            |       |  0.02

Particle moves    = 240000000 (240M)
Cells touched     = 1196889346 (1.2B)
Particle comms    = 22617759 (22.6M)
Boundary collides = 10389261 (10.4M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 232379573 (232M)
Collide occurs    = 168718116 (169M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 8.06771e+06
Particle-moves/step: 8e+06
Cell-touches/particle/step: 4.98704
Particle comm iterations/step: 3
Particle fraction communicated: 0.0942407
Particle fraction colliding with boundary: 0.0432886
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.968248
Collisions/particle/step: 0.702992
Reactions/particle/step: 0

Particles: 250000 ave 251056 max 248562 min
Histogram: 1 0 1 2 7 9 3 3 5 1
Cells:      25000 ave 25000 max 25000 min
Histogram: 32 0 0 0 0 0 0 0 0 0
GhostCell: 4695.84 ave 7928 max 2716 min
Histogram: 4 4 4 4 5 5 2 2 1 1
EmptyCell: 0 ave 0 max 0 min
Histogram: 32 0 0 0 0 0 0 0 0 0
timestep 	    7.00E-9
run                 ${steps}
run                 100
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 25.164 25.164 25.164
  grid      (ave,min,max) = 5.85559 5.82629 6.76379
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 31.0196 30.9903 31.9278
Step CPU Np Natt Ncoll c_temp 
      30            0  8000000  8027087  5651468    273.12098 
     100   0.54955732  8000000   768444   566275    273.12098 
     130   0.78702344  8000000   777494   565032    273.12098 
Loop time of 0.787052 on 32 procs for 100 steps with 8000000 particles
Performance: 127.056 timesteps/s, 1.016 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.32447    | 0.33625    | 0.34695    |   0.9 | 42.72
Coll    | 0.16207    | 0.16439    | 0.1659     |   0.3 | 20.89
Sort    | 0.2035     | 0.20622    | 0.20857    |   0.3 | 26.20
Comm    | 0.038802   | 0.04745    | 0.050795   |   1.3 |  6.03
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.0027995  | 0.0031775  | 0.0034046  |   0.2 |  0.40
MPI Sync| 0.014409   | 0.029536   | 0.043622   |   4.3 |  3.75
Other   |            | 2.424e-05  |            |       |  0.00

Particle moves    = 800000000 (800M)
Cells touched     = 1116228563 (1.12B)
Particle comms    = 7702371 (7.7M)
Boundary collides = 3462312 (3.46M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 74951597 (75M)
Collide occurs    = 56145473 (56.1M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 3.17641e+07
Particle-moves/step: 8e+06
Cell-touches/particle/step: 1.39529
Particle comm iterations/step: 1
Particle fraction communicated: 0.00962796
Particle fraction colliding with boundary: 0.00432789
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0936895
Collisions/particle/step: 0.0701818
Reactions/particle/step: 0

Particles: 250000 ave 251335 max 248760 min
Histogram: 3 0 3 5 5 5 8 2 0 1
Cells:      25000 ave 25000 max 25000 min
Histogram: 32 0 0 0 0 0 0 0 0 0
GhostCell: 4695.84 ave 7928 max 2716 min
Histogram: 4 4 4 4 5 5 2 2 1 1
EmptyCell: 0 ave 0 max 0 min
Histogram: 32 0 0 0 0 0 0 0 0 0
