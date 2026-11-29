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
variable            n equal 10*80*$y*$z
variable            n equal 10*80*100*$z
variable            n equal 10*80*100*100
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
global              fnum 916250000000000
timestep 	    1.E-5
global              gridcut 0.1
global              surfmax 300

boundary	    o o o
create_box          -5.0 5.0 -5.0 5.0 -5.0 5.0
Created orthogonal box = (-5 -5 -5) to (5 5 5)
create_grid         $x $y $z
create_grid         80 $y $z
create_grid         80 100 $z
create_grid         80 100 100
WARNING: Could not acquire nearby ghost cells b/c grid partition is not clumped (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/grid.cpp:486)
Created 800000 child grid cells
  CPU time = 0.00510466 secs
  create/ghost percent = 85.0847 14.9153

balance_grid        rcb cell
Balance grid migrated 775000 cells
  CPU time = 0.0404943 secs
  reassign/sort/migrate/ghost percent = 34.5257 0.729463 24.9009 39.8439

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
  1600 0 = cells overlapping surfs, overlap cells with unmarked corner pts
  240 tiny edges removed
  795816 2584 1600 = cells outside/inside/overlapping surfs
  1600 = surf cells with 1,2,etc splits
  995.862 995.862 = cell-wise and global flow volume
  CPU time = 0.0348232 secs
  read/check/sort/surf2grid/ghost/inout/particle percent = 10.6908 6.97726 2.19612 48.3538 31.782 12.3476 0.0077391
  surf2grid time = 0.0168383 secs
  map/comm1/comm2/comm3/comm4/split percent = 48.2587 2.78613 17.1704 1.01013 2.14022 13.109
surf_collide	    1 diffuse 300.0 1.0
surf_modify         all collide 1

create_particles    air n 0
WARNING: Created unexpected # of particles: 7640821 versus 7640827 (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/create_particles.cpp:445)
Created 7640821 particles
  CPU time = 0.0809719 secs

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
  particles (ave,min,max) = 22.8765 22.8765 22.8765
  grid      (ave,min,max) = 6.15466 5.97888 6.91638
  surf      (ave,min,max) = 0.151062 0.151062 0.151062
  modify    (ave,min,max) = 0.38147 0.38147 0.38147
  total     (ave,min,max) = 29.5636 29.3879 30.3254
Step CPU Np Natt Ncoll Nscoll c_max 
       0            0  7640821        0        0        0           11 
     100   0.71281987  7639046     2932     2467      875           99 
     200    1.3775686  7655534     3671     3129      925          101 
     300    2.0571053  7722269     3997     3420      972          107 
     400    2.7295565  7801558     4017     3456      944          127 
     500    3.4015526  7864118     4079     3443      997          102 
     600    4.0727512  7893565     4059     3522      985          105 
     700    4.7537482  7907086     4059     3467      954          110 
     800    5.4468944  7912396     4067     3507      921          102 
     900    6.1268436  7914956     4123     3550      994          109 
    1000    6.8031459  7914627     4116     3548      945          108 
Loop time of 6.80318 on 32 procs for 1000 steps with 7914627 particles
Performance: 146.990 timesteps/s, 1.163 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 2.9513     | 3.1168     | 3.3786     |   6.0 | 45.81
Coll    | 0.38259    | 0.4312     | 0.58759    |   9.1 |  6.34
Sort    | 1.8751     | 2.0298     | 2.1637     |   4.7 | 29.84
Comm    | 0.24292    | 0.28213    | 0.30405    |   3.0 |  4.15
Modify  | 0.047029   | 0.13986    | 0.22446    |  15.4 |  2.06
Output  | 0.027901   | 0.03412    | 0.038433   |   1.3 |  0.50
MPI Sync| 0.21994    | 0.76887    | 1.1567     |  26.4 | 11.30
Other   |            | 0.0004121  |            |       |  0.01

Particle moves    = 7831092275 (7.83B)
Cells touched     = 9697984726 (9.7B)
Particle comms    = 30334831 (30.3M)
Boundary collides = 0 (0K)
Boundary exits    = 21965383 (22M)
SurfColl checks   = 158106035 (158M)
SurfColl occurs   = 938828 (0.939M)
Surf reactions    = 0 (0K)
Collide attempts  = 115029141 (115M)
Collide occurs    = 87615644 (87.6M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 3.59716e+07
Particle-moves/step: 7.83109e+06
Cell-touches/particle/step: 1.23839
Particle comm iterations/step: 1
Particle fraction communicated: 0.00387364
Particle fraction colliding with boundary: 0
Particle fraction exiting boundary: 0.00280489
Surface-checks/particle/step: 0.0201895
Surface-collisions/particle/step: 0.000119885
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0146888
Collisions/particle/step: 0.0111882
Reactions/particle/step: 0

Particles: 247332 ave 264130 max 223850 min
Histogram: 4 0 0 2 10 4 0 0 0 12
Cells:      25000 ave 25000 max 25000 min
Histogram: 32 0 0 0 0 0 0 0 0 0
GhostCell: 6006.25 ave 9481 max 2716 min
Histogram: 2 4 0 6 8 0 6 0 4 2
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
  particles (ave,min,max) = 25.5858 22.8765 27.6804
  grid      (ave,min,max) = 6.15466 5.97888 6.91638
  surf      (ave,min,max) = 0.151062 0.151062 0.151062
  modify    (ave,min,max) = 0.38147 0.38147 0.38147
  total     (ave,min,max) = 32.273 29.3879 35.1293
Step CPU Np Natt Ncoll Nscoll c_max 
    1000            0  7914627     4116     3548        0          108 
    1100   0.67236664  7917297     4071     3508     1046          111 
    1200    1.3405552  7918281     4057     3514      962          111 
    1300    2.0122549  7918059     4132     3556     1003          101 
    1400    2.6795563  7918658     4086     3512      922          109 
    1500    3.3550253  7917457     4108     3506      925          106 
    1600    4.0351421  7918810     4155     3577      998          114 
    1700    4.7018841  7921359     4056     3451      955          110 
    1800    5.3751298  7918653     4094     3531      889          106 
    1900    6.0499051  7915545     4076     3559      946          111 
    2000    6.7197526  7915897     4112     3528      993          113 
Loop time of 6.71979 on 32 procs for 1000 steps with 7915897 particles
Performance: 148.814 timesteps/s, 1.178 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 3.0503     | 3.1793     | 3.4234     |   6.0 | 47.31
Coll    | 0.38061    | 0.4459     | 0.61225    |  10.2 |  6.64
Sort    | 1.9313     | 2.0743     | 2.1794     |   5.0 | 30.87
Comm    | 0.23721    | 0.27742    | 0.29977    |   2.9 |  4.13
Modify  | 0.044532   | 0.12973    | 0.2144     |  15.7 |  1.93
Output  | 0.028321   | 0.034072   | 0.037958   |   1.3 |  0.51
MPI Sync| 0.070219   | 0.57877    | 0.90349    |  29.4 |  8.61
Other   |            | 0.0002643  |            |       |  0.00

Particle moves    = 7940286303 (7.94B)
Cells touched     = 9840031298 (9.84B)
Particle comms    = 31412505 (31.4M)
Boundary collides = 0 (0K)
Boundary exits    = 22242415 (22.2M)
SurfColl checks   = 165558110 (166M)
SurfColl occurs   = 962275 (0.962M)
Surf reactions    = 0 (0K)
Collide attempts  = 121215139 (121M)
Collide occurs    = 92337355 (92.3M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 3.69259e+07
Particle-moves/step: 7.94029e+06
Cell-touches/particle/step: 1.23925
Particle comm iterations/step: 1
Particle fraction communicated: 0.00395609
Particle fraction colliding with boundary: 0
Particle fraction exiting boundary: 0.00280121
Surface-checks/particle/step: 0.0208504
Surface-collisions/particle/step: 0.000121189
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0152658
Collisions/particle/step: 0.011629
Reactions/particle/step: 0

Particles: 247372 ave 264361 max 223429 min
Histogram: 4 0 0 3 9 4 0 0 0 12
Cells:      25000 ave 25000 max 25000 min
Histogram: 32 0 0 0 0 0 0 0 0 0
GhostCell: 6006.25 ave 9481 max 2716 min
Histogram: 2 4 0 6 8 0 6 0 4 2
EmptyCell: 0 ave 0 max 0 min
Histogram: 32 0 0 0 0 0 0 0 0 0
Surfs:    1200 ave 1200 max 1200 min
Histogram: 32 0 0 0 0 0 0 0 0 0
GhostSurf: 0 ave 0 max 0 min
Histogram: 32 0 0 0 0 0 0 0 0 0
