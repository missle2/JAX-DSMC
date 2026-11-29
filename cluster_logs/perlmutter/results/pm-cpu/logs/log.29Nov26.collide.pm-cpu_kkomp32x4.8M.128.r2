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
  CPU time = 0.00182876 secs
  create/ghost percent = 69.752 30.248

balance_grid        rcb part
Balance grid migrated 793995 cells
  CPU time = 0.0303826 secs
  reassign/sort/migrate/ghost percent = 50.4279 0.100186 25.932 23.54

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

collide		    vss air ar.vss

create_particles    air n $n
create_particles    air n 8000000
Created 8000000 particles
  CPU time = 0.0137247 secs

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
  particles (ave,min,max) = 6.25 6.25 6.25
  grid      (ave,min,max) = 2.20227 1.51379 2.45129
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 8.45227 7.76379 8.70129
Step CPU Np Natt Ncoll c_temp 
       0            0  8000000        0        0    273.18225 
      10  0.090051281  8000000  7704085  5634456    273.18225 
      20   0.16940757  8000000  7916823  5642870    273.18225 
      30   0.24738206  8000000  8028172  5650432    273.18225 
Loop time of 0.247436 on 128 procs for 30 steps with 8000000 particles
Performance: 121.244 timesteps/s, 969.950 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.085709   | 0.08913    | 0.093037   |   0.5 | 36.02
Coll    | 0.061056   | 0.06206    | 0.063206   |   0.2 | 25.08
Sort    | 0.013665   | 0.014581   | 0.015329   |   0.2 |  5.89
Comm    | 0.040932   | 0.056548   | 0.064787   |   1.6 | 22.85
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.0011115  | 0.0016921  | 0.0019004  |   0.3 |  0.68
MPI Sync| 0.011447   | 0.023259   | 0.040405   |   3.2 |  9.40
Other   |            | 0.0001663  |            |       |  0.07

Particle moves    = 240000000 (240M)
Cells touched     = 1203439207 (1.2B)
Particle comms    = 43149876 (43.1M)
Boundary collides = 10388125 (10.4M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 232394965 (232M)
Collide occurs    = 168723971 (169M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 7.57773e+06
Particle-moves/step: 8e+06
Cell-touches/particle/step: 5.01433
Particle comm iterations/step: 3.03333
Particle fraction communicated: 0.179791
Particle fraction colliding with boundary: 0.0432839
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.968312
Collisions/particle/step: 0.703017
Reactions/particle/step: 0

Particles: 62500 ave 63114 max 61927 min
Histogram: 3 13 11 20 22 17 19 17 3 3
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
      30            0  8000000  8028172  5650432    273.18225 
      40  0.018687968  8000000   722576   564032    273.18225 
      50  0.036769208  8000000   733583   564110    273.18225 
      60  0.054050606  8000000   744526   565301    273.18225 
      70   0.07249988  8000000   751747   564478    273.18225 
      80  0.096094473  8000000   757644   564281    273.18225 
      90    0.1138982  8000000   764017   566154    273.18225 
     100   0.13344245  8000000   767865   564921    273.18225 
     110   0.15050794  8000000   772083   566190    273.18225 
     120   0.16788077  8000000   775833   565616    273.18225 
     130   0.18510934  8000000   778423   566031    273.18225 
Loop time of 0.185155 on 128 procs for 100 steps with 8000000 particles
Performance: 540.088 timesteps/s, 4.321 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.057579   | 0.060896   | 0.06413    |   0.5 | 32.89
Coll    | 0.027146   | 0.02766    | 0.028689   |   0.1 | 14.94
Sort    | 0.034981   | 0.03735    | 0.039177   |   0.4 | 20.17
Comm    | 0.021195   | 0.026649   | 0.030011   |   1.0 | 14.39
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.0041237  | 0.0055337  | 0.0061756  |   0.4 |  2.99
MPI Sync| 0.021107   | 0.027058   | 0.033342   |   1.4 | 14.61
Other   |            | 9.055e-06  |            |       |  0.00

Particle moves    = 800000000 (800M)
Cells touched     = 1116251365 (1.12B)
Particle comms    = 18067858 (18.1M)
Boundary collides = 3464609 (3.46M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 74954554 (75M)
Collide occurs    = 56147349 (56.1M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 3.37555e+07
Particle-moves/step: 8e+06
Cell-touches/particle/step: 1.39531
Particle comm iterations/step: 1
Particle fraction communicated: 0.0225848
Particle fraction colliding with boundary: 0.00433076
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0936932
Collisions/particle/step: 0.0701842
Reactions/particle/step: 0

Particles: 62500 ave 63137 max 61885 min
Histogram: 4 6 13 21 25 20 18 9 8 4
Cells:      6250 ave 6250 max 6250 min
Histogram: 128 0 0 0 0 0 0 0 0 0
GhostCell: 2488.74 ave 4054 max 1394 min
Histogram: 8 6 27 18 31 11 12 9 4 2
EmptyCell: 0 ave 0 max 0 min
Histogram: 128 0 0 0 0 0 0 0 0 0
