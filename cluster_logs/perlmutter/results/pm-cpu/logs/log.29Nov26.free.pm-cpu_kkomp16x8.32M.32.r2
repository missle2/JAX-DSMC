SPARTA (24 Sep 2025)
KOKKOS mode is enabled (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/KOKKOS/kokkos.cpp:50)
  requested 0 GPU(s) per node
  requested 8 thread(s) per MPI task
Running on 32 MPI task(s)
package kokkos
# SPARTA bench/in.free, unchanged except: the seed and the timed (last) run's length are
# index variables with the original values as defaults (-v seed N, -v steps N), as SPARTA's
# own *.gpu.steps decks parametrise the run length.  `-v reorder N` sets global particle/reorder
# (default 0: off, SPARTA's default).  `-v statsevery N` sets the stats period (default: the
# deck's).  GPU runs use SPARTA's own GPU protocol (bench/in.*.gpu.steps of sparta.github.io:
# stats 100, particle/reorder 10 for collide and sphere) -- see bench/matrix.py GPU_PROTOCOL.
# advect particles via free molecular flow on a uniform grid
# particles reflect off global box boundaries

variable            x index 10
variable            y index 10
variable            z index 10

variable            lx equal $x*1.0e-5
variable            lx equal 125*1.0e-5
variable            ly equal $y*1.0e-5
variable            ly equal 160*1.0e-5
variable            lz equal $z*1.0e-5
variable            lz equal 160*1.0e-5

variable            n equal 10*$x*$y*$z
variable            n equal 10*125*$y*$z
variable            n equal 10*125*160*$z
variable            n equal 10*125*160*160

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
create_box  	    0 0.00125 0 ${ly} 0 ${lz}
create_box  	    0 0.00125 0 0.0016 0 ${lz}
create_box  	    0 0.00125 0 0.0016 0 0.0016
Created orthogonal box = (0 0 0) to (0.00125 0.0016 0.0016)
create_grid 	    $x $y $z
create_grid 	    125 $y $z
create_grid 	    125 160 $z
create_grid 	    125 160 160
WARNING: Could not acquire nearby ghost cells b/c grid partition is not clumped (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/grid.cpp:486)
Created 3200000 child grid cells
  CPU time = 0.0150781 secs
  create/ghost percent = 92.6121 7.3879

balance_grid        rcb part
Balance grid migrated 3100520 cells
  CPU time = 0.103078 secs
  reassign/sort/migrate/ghost percent = 30.5997 0.532212 27.4191 41.4491

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

create_particles    air n $n
create_particles    air n 32000000
Created 32000000 particles
  CPU time = 0.294733 secs

variable            statsevery index 10
stats		    ${statsevery}
stats		    10
compute             temp temp
stats_style	    step cpu np nattempt ncoll c_temp

# equilibrate with large timestep to unsort particles
# then benchmark with normal timestep

timestep 	    7.00E-8
run                 30
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 95.5595 95.5595 95.5595
  grid      (ave,min,max) = 20.2286 19.7013 21.5763
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 115.788 115.261 117.136
Step CPU Np Natt Ncoll c_temp 
       0            0 32000000        0        0    273.14769 
      10   0.35441048 32000000        0        0    273.14769 
      20   0.73365056 32000000        0        0    273.14769 
      30    1.0773731 32000000        0        0    273.14769 
Loop time of 1.07741 on 32 procs for 30 steps with 32000000 particles
Performance: 27.845 timesteps/s, 891.029 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.68659    | 0.71479    | 0.75786    |   2.0 | 66.34
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0          | 0          | 0          |   0.0 |  0.00
Comm    | 0.23103    | 0.2666     | 0.29001    |   2.7 | 24.74
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.014718   | 0.014734   | 0.014761   |   0.0 |  1.37
MPI Sync| 0.031786   | 0.081192   | 0.13564    |   9.8 |  7.54
Other   |            | 8.619e-05  |            |       |  0.01

Particle moves    = 960000000 (960M)
Cells touched     = 4786508033 (4.79B)
Particle comms    = 58078821 (58.1M)
Boundary collides = 26211906 (26.2M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.78447e+07
Particle-moves/step: 3.2e+07
Cell-touches/particle/step: 4.98595
Particle comm iterations/step: 3
Particle fraction communicated: 0.0604988
Particle fraction colliding with boundary: 0.0273041
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 1e+06 ave 1.00203e+06 max 998220 min
Histogram: 1 1 7 4 8 5 0 2 2 2
Cells:      100000 ave 100000 max 100000 min
Histogram: 32 0 0 0 0 0 0 0 0 0
GhostCell: 14244 ave 23904 max 7584 min
Histogram: 8 0 0 8 8 0 2 0 4 2
EmptyCell: 0 ave 0 max 0 min
Histogram: 32 0 0 0 0 0 0 0 0 0
timestep 	    7.00E-9
run                 ${steps}
run                 100
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 96.1567 95.5595 105.115
  grid      (ave,min,max) = 20.2286 19.7013 21.5763
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 116.385 115.261 126.692
Step CPU Np Natt Ncoll c_temp 
      30            0 32000000        0        0    273.14769 
      40   0.10622594 32000000        0        0    273.14769 
      50   0.20699444 32000000        0        0    273.14769 
      60   0.32267445 32000000        0        0    273.14769 
      70   0.42399764 32000000        0        0    273.14769 
      80   0.53042313 32000000        0        0    273.14769 
      90   0.64839906 32000000        0        0    273.14769 
     100   0.74842636 32000000        0        0    273.14769 
     110   0.84878662 32000000        0        0    273.14769 
     120   0.94948431 32000000        0        0    273.14769 
     130    1.0498218 32000000        0        0    273.14769 
Loop time of 1.04985 on 32 procs for 100 steps with 32000000 particles
Performance: 95.252 timesteps/s, 3.048 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.8361     | 0.84847    | 0.85909    |   0.5 | 80.82
Coll    | 0          | 0          | 0          |   0.0 |  0.00
Sort    | 0          | 0          | 0          |   0.0 |  0.00
Comm    | 0.089744   | 0.10674    | 0.12097    |   3.2 | 10.17
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.045066   | 0.045537   | 0.046629   |   0.1 |  4.34
MPI Sync| 0.025167   | 0.049078   | 0.077977   |   6.4 |  4.67
Other   |            | 2.14e-05   |            |       |  0.00

Particle moves    = 3200000000 (3.2B)
Cells touched     = 4470038774 (4.47B)
Particle comms    = 21499976 (21.5M)
Boundary collides = 8741372 (8.74M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 0 (0K)
Collide occurs    = 0 (0K)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 9.52517e+07
Particle-moves/step: 3.2e+07
Cell-touches/particle/step: 1.39689
Particle comm iterations/step: 1
Particle fraction communicated: 0.00671874
Particle fraction colliding with boundary: 0.00273168
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0
Collisions/particle/step: 0
Reactions/particle/step: 0

Particles: 1e+06 ave 1.00204e+06 max 997971 min
Histogram: 1 0 5 5 8 3 4 3 1 2
Cells:      100000 ave 100000 max 100000 min
Histogram: 32 0 0 0 0 0 0 0 0 0
GhostCell: 14244 ave 23904 max 7584 min
Histogram: 8 0 0 8 8 0 2 0 4 2
EmptyCell: 0 ave 0 max 0 min
Histogram: 32 0 0 0 0 0 0 0 0 0
