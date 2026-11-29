SPARTA (24 Sep 2025)
KOKKOS mode is enabled (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/KOKKOS/kokkos.cpp:50)
  requested 4 GPU(s) per node
  requested 1 thread(s) per MPI task
Running on 8 MPI task(s)
package kokkos
# SPARTA bench/in.sphere, unchanged except: the seed and the timed (last) run's length are
# index variables with the original values as defaults (-v seed N, -v steps N), as SPARTA's
# own *.gpu.steps decks parametrise the run length.  `-v reorder N` sets global particle/reorder
# (default 0: off, SPARTA's default).  `-v statsevery N` sets the stats period (default: the
# deck's).  GPU runs use SPARTA's own GPU protocol (bench/in.*.gpu.steps of sparta.github.io:
# stats 100, particle/reorder 10 for collide and sphere) -- see bench/matrix.py GPU_PROTOCOL.
# flow around a sphere on a uniform grid
# particles are created initially and input at boundaries at stream velocity

variable            x index 10
variable            y index 10
variable            z index 10

variable            n equal 10*$x*$y*$z
variable            n equal 10*125*$y*$z
variable            n equal 10*125*160*$z
variable            n equal 10*125*160*160
variable            fnum equal 7.33e+21/v_n

variable            seed index 12345
variable            steps index 1000
seed                ${seed}
seed                12347
variable            reorder index 0
global              particle/reorder ${reorder}
global              particle/reorder 10
dimension   	    3
global              nrho 7.03E18
global              fnum ${fnum}
global              fnum 229062500000000
timestep 	    1.E-5
global              gridcut 0.1
global              surfmax 300

boundary	    o o o
create_box          -5.0 5.0 -5.0 5.0 -5.0 5.0
Created orthogonal box = (-5 -5 -5) to (5 5 5)
create_grid         $x $y $z
create_grid         125 $y $z
create_grid         125 160 $z
create_grid         125 160 160
WARNING: Could not acquire nearby ghost cells b/c grid partition is not clumped (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/grid.cpp:486)
Created 3200000 child grid cells
  CPU time = 0.0547662 secs
  create/ghost percent = 89.7987 10.2013

balance_grid        rcb cell
Balance grid migrated 2803200 cells
  CPU time = 0.221115 secs
  reassign/sort/migrate/ghost percent = 20.0077 0.814157 29.0931 50.085

species		    ar.species Ar

mixture             air Ar frac 1.0
mixture 	    air group species
mixture             air Ar vstream 2500.0 0.0 0.0 temp 300.00

fix		    in emit/face air all

collide		    vss air ar.vss

read_surf	    data.sphere
  1200 triangles
  -1 1 xlo xhi
  -1 1 ylo yhi
  -1 1 zlo zhi
  0.100631 min triangle edge length
  0.00439601 min triangle area
  4068 0 = cells overlapping surfs, overlap cells with unmarked corner pts
  250 tiny edges removed
  3184624 11308 4068 = cells outside/inside/overlapping surfs
  4068 = surf cells with 1,2,etc splits
  995.862 995.862 = cell-wise and global flow volume
  CPU time = 0.195562 secs
  read/check/sort/surf2grid/ghost/inout/particle percent = 2.28563 0.855367 7.16152 48.5628 41.1347 26.8232 0.014284
  surf2grid time = 0.0949702 secs
  map/comm1/comm2/comm3/comm4/split percent = 32.1085 0.731393 38.8946 3.23278 3.08138 8.04084
surf_collide	    1 diffuse 300.0 1.0
surf_modify         all collide 1

create_particles    air n 0
WARNING: Created unexpected # of particles: 30563274 versus 30563308 (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/create_particles.cpp:445)
Created 30563274 particles
  CPU time = 1.39235 secs

fix                 3 balance 100 1.1 rcb part
collide_modify      vremax 100 yes

#compute             1 grid all all nrho mass u v w
#fix                 1 ave/grid all 10 100 1000 c_1[*] ave running
#dump                1 grid all 1000 tmp_flow.* id xc yc zc f_1[*]

#compute             2 surf all all press ke
#fix		    2 ave/surf all 10 100 1000 c_2[*] ave running
#dump                2 surf all 1000 tmp_surf.* id f_2[*]

compute             g grid all all n
compute             max reduce max c_g[1]

stats_style	    step cpu np nattempt ncoll nscoll c_max
variable            statsevery index 100
stats		    ${statsevery}
stats		    100

# equilibrate flow for 1000 steps
# then benchmark for 1000 steps

run 		    1000
WARNING: One or more fix inflow faces oppose streaming velocity (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/fix_emit_face.cpp:210)
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 399.174 399.174 399.174
  grid      (ave,min,max) = 78.7289 78.7289 78.7289
  surf      (ave,min,max) = 0.151062 0.151062 0.151062
  modify    (ave,min,max) = 6.10352 6.10352 6.10352
  total     (ave,min,max) = 484.158 484.158 484.158
Step CPU Np Natt Ncoll Nscoll c_max 
       0            0 30563274        0        0        0           11 
     100    1.4236051 30563431    12314    10296     3679          133 
     200    2.8892016 30627995    15315    12841     3802          132 
     300    4.3415395 30892150    16268    13740     3749          129 
     400      5.74749 31210315    16723    14150     3884          141 
     500    7.1629858 31451645    16698    14126     3874          135 
     600    8.5608273 31570857    16707    14192     3839          136 
     700    9.9403697 31620691    16798    14200     3891          129 
     800    11.325684 31637469    16900    14240     3917          150 
     900     12.70817 31649513    16948    14357     3931          145 
    1000    14.091392 31649102    17033    14425     3786          139 
Loop time of 14.0916 on 8 procs for 1000 steps with 31649102 particles
Performance: 70.964 timesteps/s, 2.246 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 10.419     | 10.516     | 10.651     |   2.4 | 74.63
Coll    | 0.22081    | 0.29391    | 0.37361    |  12.7 |  2.09
Sort    | 0.46822    | 0.50484    | 0.54112    |   4.4 |  3.58
Comm    | 1.0771     | 1.1365     | 1.1698     |   2.7 |  8.07
Modify  | 0.89099    | 0.91006    | 0.9251     |   1.0 |  6.46
Output  | 0.33965    | 0.35226    | 0.35984    |   1.1 |  2.50
MPI Sync| 0.14809    | 0.37774    | 0.58163    |  26.6 |  2.68
Other   |            | 0.0001473  |            |       |  0.00

Particle moves    = 31321183836 (31.3B)
Cells touched     = 43092960106 (43.1B)
Particle comms    = 98816567 (98.8M)
Boundary collides = 0 (0K)
Boundary exits    = 87881937 (87.9M)
SurfColl checks   = 314863111 (315M)
SurfColl occurs   = 3778430 (3.78M)
Surf reactions    = 0 (0K)
Collide attempts  = 461062738 (461M)
Collide occurs    = 350819839 (351M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.77836e+08
Particle-moves/step: 3.13212e+07
Cell-touches/particle/step: 1.37584
Particle comm iterations/step: 1
Particle fraction communicated: 0.00315494
Particle fraction colliding with boundary: 0
Particle fraction exiting boundary: 0.00280583
Surface-checks/particle/step: 0.0100527
Surface-collisions/particle/step: 0.000120635
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0147205
Collisions/particle/step: 0.0112007
Reactions/particle/step: 0

Particles: 3.95614e+06 ave 3.98591e+06 max 3.92774e+06 min
Histogram: 4 0 0 0 0 0 0 0 0 4
Cells:      400000 ave 400000 max 400000 min
Histogram: 8 0 0 0 0 0 0 0 0 0
GhostCell: 37060 ave 37060 max 37060 min
Histogram: 8 0 0 0 0 0 0 0 0 0
EmptyCell: 0 ave 0 max 0 min
Histogram: 8 0 0 0 0 0 0 0 0 0
Surfs:    1200 ave 1200 max 1200 min
Histogram: 8 0 0 0 0 0 0 0 0 0
GhostSurf: 0 ave 0 max 0 min
Histogram: 8 0 0 0 0 0 0 0 0 0
collide_modify      vremax 100 no
run                 ${steps}
run                 1000
WARNING: One or more fix inflow faces oppose streaming velocity (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/fix_emit_face.cpp:210)
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 399.174 399.174 399.174
  grid      (ave,min,max) = 78.7289 78.7289 78.7289
  surf      (ave,min,max) = 0.151062 0.151062 0.151062
  modify    (ave,min,max) = 6.10352 6.10352 6.10352
  total     (ave,min,max) = 484.158 484.158 484.158
Step CPU Np Natt Ncoll Nscoll c_max 
    1000            0 31649102    17033    14425        0          139 
    1100    1.3653062 31654573    17002    14437     3885          137 
    1200    2.7320876 31653476    17078    14443     3891          135 
    1300    4.1111488 31655001    16821    14293     3769          137 
    1400     5.483453 31654100    16773    14166     3846          131 
    1500    6.8580745 31656084    17064    14416     3853          135 
    1600    8.2300362 31657640    16977    14275     3863          137 
    1700    9.6054619 31660132    16917    14320     3741          134 
    1800    10.990917 31655364    16987    14353     3857          138 
    1900    12.354005 31657616    16892    14281     3773          139 
    2000    13.717737 31659736    16885    14292     4022          133 
Loop time of 13.7179 on 8 procs for 1000 steps with 31659736 particles
Performance: 72.897 timesteps/s, 2.308 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 10.536     | 10.639     | 10.711     |   1.8 | 77.55
Coll    | 0.22326    | 0.29886    | 0.38358    |  13.0 |  2.18
Sort    | 0.47407    | 0.50878    | 0.54651    |   4.5 |  3.71
Comm    | 0.79872    | 0.83138    | 0.85507    |   1.8 |  6.06
Modify  | 0.89836    | 0.91779    | 0.93697    |   1.3 |  6.69
Output  | 0.34816    | 0.3688     | 0.38443    |   1.7 |  2.69
MPI Sync| 0.061641   | 0.15343    | 0.20515    |  12.1 |  1.12
Other   |            | 0.0001282  |            |       |  0.00

Particle moves    = 31744713822 (31.7B)
Cells touched     = 43721567920 (43.7B)
Particle comms    = 100956367 (101M)
Boundary collides = 0 (0K)
Boundary exits    = 88963452 (89M)
SurfColl checks   = 328518734 (329M)
SurfColl occurs   = 3870324 (3.87M)
Surf reactions    = 0 (0K)
Collide attempts  = 485208773 (485M)
Collide occurs    = 369245732 (369M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.89263e+08
Particle-moves/step: 3.17447e+07
Cell-touches/particle/step: 1.37729
Particle comm iterations/step: 1
Particle fraction communicated: 0.00318026
Particle fraction colliding with boundary: 0
Particle fraction exiting boundary: 0.00280247
Surface-checks/particle/step: 0.0103488
Surface-collisions/particle/step: 0.00012192
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0152847
Collisions/particle/step: 0.0116317
Reactions/particle/step: 0

Particles: 3.95747e+06 ave 3.98734e+06 max 3.92834e+06 min
Histogram: 4 0 0 0 0 0 0 0 0 4
Cells:      400000 ave 400000 max 400000 min
Histogram: 8 0 0 0 0 0 0 0 0 0
GhostCell: 37060 ave 37060 max 37060 min
Histogram: 8 0 0 0 0 0 0 0 0 0
EmptyCell: 0 ave 0 max 0 min
Histogram: 8 0 0 0 0 0 0 0 0 0
Surfs:    1200 ave 1200 max 1200 min
Histogram: 8 0 0 0 0 0 0 0 0 0
GhostSurf: 0 ave 0 max 0 min
Histogram: 8 0 0 0 0 0 0 0 0 0
