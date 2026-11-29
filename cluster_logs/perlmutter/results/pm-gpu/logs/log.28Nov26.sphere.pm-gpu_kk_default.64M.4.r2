SPARTA (24 Sep 2025)
KOKKOS mode is enabled (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/KOKKOS/kokkos.cpp:50)
  requested 4 GPU(s) per node
  requested 1 thread(s) per MPI task
Running on 4 MPI task(s)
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
variable            n equal 10*160*$y*$z
variable            n equal 10*160*200*$z
variable            n equal 10*160*200*200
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
global              fnum 114531250000000
timestep 	    1.E-5
global              gridcut 0.1
global              surfmax 300

boundary	    o o o
create_box          -5.0 5.0 -5.0 5.0 -5.0 5.0
Created orthogonal box = (-5 -5 -5) to (5 5 5)
create_grid         $x $y $z
create_grid         160 $y $z
create_grid         160 200 $z
create_grid         160 200 200
WARNING: Could not acquire nearby ghost cells b/c grid partition is not clumped (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/grid.cpp:486)
Created 6400000 child grid cells
  CPU time = 0.325651 secs
  create/ghost percent = 61.303 38.697

balance_grid        rcb cell
Balance grid migrated 4800000 cells
  CPU time = 0.667883 secs
  reassign/sort/migrate/ghost percent = 18.6113 2.78017 28.7172 49.8913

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
  6456 0 = cells overlapping surfs, overlap cells with unmarked corner pts
  905 tiny edges removed
  6370132 23412 6456 = cells outside/inside/overlapping surfs
  6456 = surf cells with 1,2,etc splits
  995.862 995.862 = cell-wise and global flow volume
  CPU time = 0.678037 secs
  read/check/sort/surf2grid/ghost/inout/particle percent = 0.598668 0.162221 10.2527 45.1781 43.8083 32.0272 0.0023953
  surf2grid time = 0.306324 secs
  map/comm1/comm2/comm3/comm4/split percent = 34.575 0.136155 36.1098 3.18603 4.11179 8.71009
surf_collide	    1 diffuse 300.0 1.0
surf_modify         all collide 1

create_particles    air n 0
WARNING: Created unexpected # of particles: 61126585 versus 61126616 (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/create_particles.cpp:445)
Created 61126585 particles
  CPU time = 5.32236 secs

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
  particles (ave,min,max) = 1515.86 1515.86 1515.86
  grid      (ave,min,max) = 306.229 306.229 306.229
  surf      (ave,min,max) = 0.151062 0.151062 0.151062
  modify    (ave,min,max) = 24.4141 24.4141 24.4141
  total     (ave,min,max) = 1846.66 1846.66 1846.66
Step CPU Np Natt Ncoll Nscoll c_max 
       0            0 61126585        0        0        0           11 
     100    5.1672432 61128868    25202    20752     7556          148 
     200    10.281515 61262221    31052    25998     7589          149 
     300    15.464283 61778290    33079    27700     7890          152 
     400      20.6491 62414558    33843    28488     7757          156 
     500    25.889847 62895478    34110    28567     7733          151 
     600    31.157017 63130259    34205    28780     7781          156 
     700    36.420559 63237294    34137    28562     7613          152 
     800    41.676758 63271577    34048    28683     7813          149 
     900    46.924016 63287128    34381    28832     7653          156 
    1000    52.175675 63297588    34124    28811     7754          149 
Loop time of 52.1758 on 4 procs for 1000 steps with 63297588 particles
Performance: 19.166 timesteps/s, 1.213 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 44.054     | 44.124     | 44.262     |   1.3 | 84.57
Coll    | 0.74659    | 0.78953    | 0.82482    |   3.6 |  1.51
Sort    | 1.8615     | 1.8773     | 1.8898     |   0.8 |  3.60
Comm    | 0.87193    | 0.89674    | 0.912      |   1.7 |  1.72
Modify  | 2.9548     | 2.9649     | 2.9897     |   0.8 |  5.68
Output  | 1.2418     | 1.2591     | 1.2707     |   0.9 |  2.41
MPI Sync| 0.083413   | 0.26404    | 0.3697     |  21.0 |  0.51
Other   |            | 0.0001611  |            |       |  0.00

Particle moves    = 62637611232 (62.6B)
Cells touched     = 92683227302 (92.7B)
Particle comms    = 30011925 (30M)
Boundary collides = 0 (0K)
Boundary exits    = 175762322 (176M)
SurfColl checks   = 467298557 (467M)
SurfColl occurs   = 7586789 (7.59M)
Surf reactions    = 0 (0K)
Collide attempts  = 922999730 (923M)
Collide occurs    = 702030953 (702M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 3.00128e+08
Particle-moves/step: 6.26376e+07
Cell-touches/particle/step: 1.47967
Particle comm iterations/step: 1
Particle fraction communicated: 0.000479136
Particle fraction colliding with boundary: 0
Particle fraction exiting boundary: 0.00280602
Surface-checks/particle/step: 0.00746035
Surface-collisions/particle/step: 0.000121122
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0147356
Collisions/particle/step: 0.0112078
Reactions/particle/step: 0

Particles: 1.58244e+07 ave 1.58255e+07 max 1.58233e+07 min
Histogram: 1 1 0 0 0 0 0 0 1 1
Cells:      1.6e+06 ave 1.6e+06 max 1.6e+06 min
Histogram: 4 0 0 0 0 0 0 0 0 0
GhostCell: 97440 ave 97440 max 97440 min
Histogram: 4 0 0 0 0 0 0 0 0 0
EmptyCell: 0 ave 0 max 0 min
Histogram: 4 0 0 0 0 0 0 0 0 0
Surfs:    1200 ave 1200 max 1200 min
Histogram: 4 0 0 0 0 0 0 0 0 0
GhostSurf: 0 ave 0 max 0 min
Histogram: 4 0 0 0 0 0 0 0 0 0
collide_modify      vremax 100 no
run                 ${steps}
run                 1000
WARNING: One or more fix inflow faces oppose streaming velocity (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/fix_emit_face.cpp:210)
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 1515.86 1515.86 1515.86
  grid      (ave,min,max) = 306.229 306.229 306.229
  surf      (ave,min,max) = 0.151062 0.151062 0.151062
  modify    (ave,min,max) = 24.4141 24.4141 24.4141
  total     (ave,min,max) = 1846.66 1846.66 1846.66
Step CPU Np Natt Ncoll Nscoll c_max 
    1000            0 63297588    34124    28811        0          149 
    1100    5.2567761 63300575    33986    28441     7620          153 
    1200     10.53227 63300048    34241    28774     7747          149 
    1300    15.776272 63296388    34272    28738     7763          153 
    1400    21.022189 63298521    34426    28857     7785          149 
    1500    26.267047 63300327    34162    28671     7711          155 
    1600    31.510209 63293178    34130    28667     7822          155 
    1700    36.754656 63297232    34154    28641     7678          156 
    1800     42.00103 63300495    34116    28726     7583          156 
    1900    47.256271 63301010    34180    28760     7940          155 
    2000     52.50209 63302951    34045    28596     7680          161 
Loop time of 52.5022 on 4 procs for 1000 steps with 63302951 particles
Performance: 19.047 timesteps/s, 1.206 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 44.7       | 44.775     | 44.917     |   1.3 | 85.28
Coll    | 0.76023    | 0.8048     | 0.84028    |   3.7 |  1.53
Sort    | 1.8806     | 1.8971     | 1.9106     |   0.8 |  3.61
Comm    | 0.63912    | 0.6449     | 0.65357    |   0.7 |  1.23
Modify  | 2.8986     | 2.9171     | 2.9307     |   0.7 |  5.56
Output  | 1.2481     | 1.2606     | 1.2814     |   1.1 |  2.40
MPI Sync| 0.029622   | 0.2023     | 0.30483    |  23.1 |  0.39
Other   |            | 0.0001398  |            |       |  0.00

Particle moves    = 63476614845 (63.5B)
Cells touched     = 94033335215 (94B)
Particle comms    = 32364784 (32.4M)
Boundary collides = 0 (0K)
Boundary exits    = 177938485 (178M)
SurfColl checks   = 486286454 (486M)
SurfColl occurs   = 7764668 (7.76M)
Surf reactions    = 0 (0K)
Collide attempts  = 970621660 (971M)
Collide occurs    = 738401414 (738M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 3.02257e+08
Particle-moves/step: 6.34766e+07
Cell-touches/particle/step: 1.48139
Particle comm iterations/step: 1
Particle fraction communicated: 0.000509869
Particle fraction colliding with boundary: 0
Particle fraction exiting boundary: 0.00280321
Surface-checks/particle/step: 0.00766088
Surface-collisions/particle/step: 0.000122323
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.015291
Collisions/particle/step: 0.0116327
Reactions/particle/step: 0

Particles: 1.58257e+07 ave 1.58286e+07 max 1.58239e+07 min
Histogram: 1 1 0 0 1 0 0 0 0 1
Cells:      1.6e+06 ave 1.6e+06 max 1.6e+06 min
Histogram: 4 0 0 0 0 0 0 0 0 0
GhostCell: 97440 ave 97440 max 97440 min
Histogram: 4 0 0 0 0 0 0 0 0 0
EmptyCell: 0 ave 0 max 0 min
Histogram: 4 0 0 0 0 0 0 0 0 0
Surfs:    1200 ave 1200 max 1200 min
Histogram: 4 0 0 0 0 0 0 0 0 0
GhostSurf: 0 ave 0 max 0 min
Histogram: 4 0 0 0 0 0 0 0 0 0
