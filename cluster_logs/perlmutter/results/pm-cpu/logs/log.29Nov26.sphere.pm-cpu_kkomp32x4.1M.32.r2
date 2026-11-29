SPARTA (24 Sep 2025)
KOKKOS mode is enabled (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/KOKKOS/kokkos.cpp:50)
  requested 0 GPU(s) per node
  requested 4 thread(s) per MPI task
Running on 32 MPI task(s)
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
variable            n equal 10*40*$y*$z
variable            n equal 10*40*50*$z
variable            n equal 10*40*50*50
variable            fnum equal 7.33e+21/v_n

variable            seed index 12345
variable            steps index 1000
seed                ${seed}
seed                12347
variable            reorder index 0
global              particle/reorder ${reorder}
global              particle/reorder 0
dimension   	    3
global              nrho 7.03E18
global              fnum ${fnum}
global              fnum 7.33e+15
timestep 	    1.E-5
global              gridcut 0.1
global              surfmax 300

boundary	    o o o
create_box          -5.0 5.0 -5.0 5.0 -5.0 5.0
Created orthogonal box = (-5 -5 -5) to (5 5 5)
create_grid         $x $y $z
create_grid         40 $y $z
create_grid         40 50 $z
create_grid         40 50 50
WARNING: Could not acquire nearby ghost cells b/c grid partition is not clumped (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/grid.cpp:486)
Created 100000 child grid cells
  CPU time = 0.0014798 secs
  create/ghost percent = 71.8382 28.1618

balance_grid        rcb cell
Balance grid migrated 96248 cells
  CPU time = 0.0148036 secs
  reassign/sort/migrate/ghost percent = 62.6033 1.56833 18.6033 17.2251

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
  400 0 = cells overlapping surfs, overlap cells with unmarked corner pts
  80 tiny edges removed
  99360 240 400 = cells outside/inside/overlapping surfs
  400 = surf cells with 1,2,etc splits
  995.862 995.862 = cell-wise and global flow volume
  CPU time = 0.0720492 secs
  read/check/sort/surf2grid/ghost/inout/particle percent = 87.0765 3.60181 0.372941 5.24503 3.70369 1.30855 0.00662048
  surf2grid time = 0.003779 secs
  map/comm1/comm2/comm3/comm4/split percent = 27.6291 11.1985 10.0067 1.5566 4.08627 24.9629
surf_collide	    1 diffuse 300.0 1.0
surf_modify         all collide 1

create_particles    air n 0
Created 955103 particles
  CPU time = 0.00637431 secs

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
  particles (ave,min,max) = 3.125 3.125 3.125
  grid      (ave,min,max) = 1.66638 1.66638 1.66638
  surf      (ave,min,max) = 0.151062 0.151062 0.151062
  modify    (ave,min,max) = 0.0476837 0.0476837 0.0476837
  total     (ave,min,max) = 4.99013 4.99013 4.99013
Step CPU Np Natt Ncoll Nscoll c_max 
       0            0   955103        0        0        0           11 
     100  0.071280588   954439      324      290      104           64 
     200   0.13932226   956857      387      339       94           71 
     300   0.20890579   965038      430      378      110           66 
     400   0.27798895   975651      423      375      120           67 
     500   0.34580807   982771      459      405      123           66 
     600   0.41525744   986826      468      424      113           69 
     700    0.4833089   989152      444      393      125           64 
     800   0.55049658   990777      472      421      127           73 
     900   0.61694884   990619      456      406      130           70 
    1000   0.68371709   990363      464      416      115           68 
Loop time of 0.683738 on 32 procs for 1000 steps with 990363 particles
Performance: 1462.549 timesteps/s, 1.448 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.2233     | 0.24442    | 0.28709    |   3.3 | 35.75
Coll    | 0.046393   | 0.051005   | 0.070937   |   2.8 |  7.46
Sort    | 0.1587     | 0.17421    | 0.18816    |   2.0 | 25.48
Comm    | 0.068619   | 0.086082   | 0.095034   |   2.4 | 12.59
Modify  | 0.007631   | 0.029871   | 0.042099   |   5.5 |  4.37
Output  | 0.0017443  | 0.0019514  | 0.0021897  |   0.2 |  0.29
MPI Sync| 0.019981   | 0.095929   | 0.15041    |  10.7 | 14.03
Other   |            | 0.0002659  |            |       |  0.04

Particle moves    = 979260607 (979M)
Cells touched     = 1094573821 (1.09B)
Particle comms    = 9191027 (9.19M)
Boundary collides = 0 (0K)
Boundary exits    = 2745017 (2.75M)
SurfColl checks   = 64138298 (64.1M)
SurfColl occurs   = 115209 (0.115M)
Surf reactions    = 0 (0K)
Collide attempts  = 14290094 (14.3M)
Collide occurs    = 10908632 (10.9M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 4.47568e+07
Particle-moves/step: 979261
Cell-touches/particle/step: 1.11776
Particle comm iterations/step: 1
Particle fraction communicated: 0.00938568
Particle fraction colliding with boundary: 0
Particle fraction exiting boundary: 0.00280315
Surface-checks/particle/step: 0.0654967
Surface-collisions/particle/step: 0.000117649
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0145927
Collisions/particle/step: 0.0111397
Reactions/particle/step: 0

Particles: 30948.8 ave 33326 max 27878 min
Histogram: 4 0 0 8 6 2 0 0 1 11
Cells:      3125 ave 3125 max 3125 min
Histogram: 32 0 0 0 0 0 0 0 0 0
GhostCell: 1290.25 ave 1600 max 991 min
Histogram: 8 0 0 0 16 0 0 0 0 8
EmptyCell: 0 ave 0 max 0 min
Histogram: 32 0 0 0 0 0 0 0 0 0
Surfs:    1200 ave 1200 max 1200 min
Histogram: 32 0 0 0 0 0 0 0 0 0
GhostSurf: 0 ave 0 max 0 min
Histogram: 32 0 0 0 0 0 0 0 0 0
collide_modify      vremax 100 no
run                 ${steps}
run                 1000
WARNING: One or more fix inflow faces oppose streaming velocity (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/fix_emit_face.cpp:210)
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 3.71094 3.125 4.6875
  grid      (ave,min,max) = 1.66638 1.66638 1.66638
  surf      (ave,min,max) = 0.151062 0.151062 0.151062
  modify    (ave,min,max) = 0.0476837 0.0476837 0.0476837
  total     (ave,min,max) = 5.57607 4.99013 6.55263
Step CPU Np Natt Ncoll Nscoll c_max 
    1000            0   990363      464      416        0           68 
    1100   0.06682515   990347      469      411      115           70 
    1200   0.13351052   990742      465      414      120           71 
    1300   0.20037437   990461      468      414      105           73 
    1400   0.26833967   991000      457      403      123           75 
    1500   0.33752604   991085      484      435      110           70 
    1600   0.40422636   991067      462      416      112           69 
    1700   0.47131757   990045      461      413      122           73 
    1800   0.53802364   990002      471      411      121           74 
    1900   0.60461073   989494      445      396      116           65 
    2000   0.67115701   990437      469      425      120           74 
Loop time of 0.671184 on 32 procs for 1000 steps with 990437 particles
Performance: 1489.905 timesteps/s, 1.476 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.22178    | 0.24614    | 0.29284    |   3.8 | 36.67
Coll    | 0.046013   | 0.051942   | 0.073429   |   3.0 |  7.74
Sort    | 0.16292    | 0.17902    | 0.19647    |   2.3 | 26.67
Comm    | 0.065628   | 0.081155   | 0.088009   |   2.0 | 12.09
Modify  | 0.0065915  | 0.028017   | 0.040848   |   5.6 |  4.17
Output  | 0.0017826  | 0.0019649  | 0.0021112  |   0.2 |  0.29
MPI Sync| 0.0070652  | 0.082853   | 0.14176    |  12.1 | 12.34
Other   |            | 8.596e-05  |            |       |  0.01

Particle moves    = 993361912 (993M)
Cells touched     = 1110810992 (1.11B)
Particle comms    = 9395628 (9.4M)
Boundary collides = 0 (0K)
Boundary exits    = 2780764 (2.78M)
SurfColl checks   = 67748125 (67.7M)
SurfColl occurs   = 118296 (0.118M)
Surf reactions    = 0 (0K)
Collide attempts  = 15100453 (15.1M)
Collide occurs    = 11529864 (11.5M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 4.62505e+07
Particle-moves/step: 993362
Cell-touches/particle/step: 1.11823
Particle comm iterations/step: 1
Particle fraction communicated: 0.00945841
Particle fraction colliding with boundary: 0
Particle fraction exiting boundary: 0.00279935
Surface-checks/particle/step: 0.0682008
Surface-collisions/particle/step: 0.000119087
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0152014
Collisions/particle/step: 0.0116069
Reactions/particle/step: 0

Particles: 30951.2 ave 33364 max 27786 min
Histogram: 4 0 0 7 5 4 0 0 4 8
Cells:      3125 ave 3125 max 3125 min
Histogram: 32 0 0 0 0 0 0 0 0 0
GhostCell: 1290.25 ave 1600 max 991 min
Histogram: 8 0 0 0 16 0 0 0 0 8
EmptyCell: 0 ave 0 max 0 min
Histogram: 32 0 0 0 0 0 0 0 0 0
Surfs:    1200 ave 1200 max 1200 min
Histogram: 32 0 0 0 0 0 0 0 0 0
GhostSurf: 0 ave 0 max 0 min
Histogram: 32 0 0 0 0 0 0 0 0 0
