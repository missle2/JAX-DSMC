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
global              particle/reorder 10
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
  CPU time = 0.016359 secs
  create/ghost percent = 92.5886 7.41139

balance_grid        rcb cell
Balance grid migrated 700000 cells
  CPU time = 0.0737913 secs
  reassign/sort/migrate/ghost percent = 30.8355 1.2669 24.6659 43.2317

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
  CPU time = 0.0561328 secs
  read/check/sort/surf2grid/ghost/inout/particle percent = 9.29398 2.90005 10.6875 41.9619 35.1565 15.6443 0.0466412
  surf2grid time = 0.0235544 secs
  map/comm1/comm2/comm3/comm4/split percent = 37.008 1.99645 33.9328 2.16421 2.29718 10.8052
surf_collide	    1 diffuse 300.0 1.0
surf_modify         all collide 1

create_particles    air n 0
WARNING: Created unexpected # of particles: 7640825 versus 7640827 (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/create_particles.cpp:445)
Created 7640825 particles
  CPU time = 0.367676 secs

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
  particles (ave,min,max) = 95.5595 95.5595 95.5595
  grid      (ave,min,max) = 20.7289 20.7289 20.7289
  surf      (ave,min,max) = 0.151062 0.151062 0.151062
  modify    (ave,min,max) = 1.52588 1.52588 1.52588
  total     (ave,min,max) = 117.965 117.965 117.965
Step CPU Np Natt Ncoll Nscoll c_max 
       0            0  7640825        0        0        0           11 
     100   0.46600894  7640960     2929     2481      945           93 
     200   0.89865026  7658753     3701     3169      960          108 
     300    1.3058747  7724825     3980     3377      963          110 
     400    1.7066432  7805201     4008     3448      936          101 
     500    2.1062672  7866436     4101     3540      908          109 
     600    2.5075189  7893359     4090     3520      940          116 
     700    2.8961446  7907016     4085     3512      984          112 
     800    3.2869523  7911119     4085     3516      911          106 
     900    3.6779003  7914993     4122     3558      955          107 
    1000    4.0683969  7915199     4098     3521      960          110 
Loop time of 4.06859 on 8 procs for 1000 steps with 7915199 particles
Performance: 245.785 timesteps/s, 1.945 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 2.4087     | 2.4328     | 2.4575     |   1.3 | 59.79
Coll    | 0.11329    | 0.16453    | 0.22632    |  12.5 |  4.04
Sort    | 0.1513     | 0.154      | 0.16047    |   0.7 |  3.78
Comm    | 0.63936    | 0.66777    | 0.68309    |   1.8 | 16.41
Modify  | 0.36173    | 0.37298    | 0.38047    |   1.1 |  9.17
Output  | 0.087509   | 0.094062   | 0.10047    |   1.2 |  2.31
MPI Sync| 0.088683   | 0.18232    | 0.29182    |  19.6 |  4.48
Other   |            | 0.0001412  |            |       |  0.00

Particle moves    = 7832476688 (7.83B)
Cells touched     = 9699589658 (9.7B)
Particle comms    = 22822291 (22.8M)
Boundary collides = 0 (0K)
Boundary exits    = 21968950 (22M)
SurfColl checks   = 158019239 (158M)
SurfColl occurs   = 937770 (0.938M)
Surf reactions    = 0 (0K)
Collide attempts  = 115062616 (115M)
Collide occurs    = 87636947 (87.6M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.40638e+08
Particle-moves/step: 7.83248e+06
Cell-touches/particle/step: 1.23838
Particle comm iterations/step: 1
Particle fraction communicated: 0.0029138
Particle fraction colliding with boundary: 0
Particle fraction exiting boundary: 0.00280485
Surface-checks/particle/step: 0.0201749
Surface-collisions/particle/step: 0.000119728
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0146905
Collisions/particle/step: 0.0111889
Reactions/particle/step: 0

Particles: 989400 ave 996602 max 981650 min
Histogram: 3 1 0 0 0 0 0 0 0 4
Cells:      100000 ave 100000 max 100000 min
Histogram: 8 0 0 0 0 0 0 0 0 0
GhostCell: 10864 ave 10864 max 10864 min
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
  particles (ave,min,max) = 95.5595 95.5595 95.5595
  grid      (ave,min,max) = 20.7289 20.7289 20.7289
  surf      (ave,min,max) = 0.151062 0.151062 0.151062
  modify    (ave,min,max) = 1.52588 1.52588 1.52588
  total     (ave,min,max) = 117.965 117.965 117.965
Step CPU Np Natt Ncoll Nscoll c_max 
    1000            0  7915199     4098     3521        0          110 
    1100   0.38773217  7914996     4140     3590     1045          105 
    1200   0.77363496  7916333     4097     3534      942          103 
    1300    1.1597663  7916883     4057     3521      915          107 
    1400    1.5569978  7917707     4090     3523     1012          112 
    1500    1.9441422  7919447     4061     3507      997          108 
    1600    2.3324497  7917090     4089     3540      905          108 
    1700    2.7182235  7918661     4127     3563      975          109 
    1800    3.1052827  7918950     4054     3490      939          110 
    1900    3.4904602  7919414     4093     3504      990          105 
    2000    3.8773214  7919509     4100     3512      972          102 
Loop time of 3.87751 on 8 procs for 1000 steps with 7919509 particles
Performance: 257.898 timesteps/s, 2.042 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 2.4418     | 2.4505     | 2.4618     |   0.4 | 63.20
Coll    | 0.1135     | 0.16811    | 0.23015    |  13.2 |  4.34
Sort    | 0.15079    | 0.15227    | 0.15429    |   0.2 |  3.93
Comm    | 0.50578    | 0.52859    | 0.5428     |   1.8 | 13.63
Modify  | 0.34407    | 0.35842    | 0.36749    |   1.5 |  9.24
Output  | 0.085223   | 0.091204   | 0.10131    |   1.8 |  2.35
MPI Sync| 0.064174   | 0.12825    | 0.20718    |  16.5 |  3.31
Other   |            | 0.000125   |            |       |  0.00

Particle moves    = 7940078618 (7.94B)
Cells touched     = 9839752211 (9.84B)
Particle comms    = 23232672 (23.2M)
Boundary collides = 0 (0K)
Boundary exits    = 22239953 (22.2M)
SurfColl checks   = 165817958 (166M)
SurfColl occurs   = 963162 (0.963M)
Surf reactions    = 0 (0K)
Collide attempts  = 121194642 (121M)
Collide occurs    = 92329842 (92.3M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.55966e+08
Particle-moves/step: 7.94008e+06
Cell-touches/particle/step: 1.23925
Particle comm iterations/step: 1
Particle fraction communicated: 0.002926
Particle fraction colliding with boundary: 0
Particle fraction exiting boundary: 0.00280097
Surface-checks/particle/step: 0.0208837
Surface-collisions/particle/step: 0.000121304
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0152637
Collisions/particle/step: 0.0116283
Reactions/particle/step: 0

Particles: 989939 ave 997405 max 982256 min
Histogram: 4 0 0 0 0 0 0 0 0 4
Cells:      100000 ave 100000 max 100000 min
Histogram: 8 0 0 0 0 0 0 0 0 0
GhostCell: 10864 ave 10864 max 10864 min
Histogram: 8 0 0 0 0 0 0 0 0 0
EmptyCell: 0 ave 0 max 0 min
Histogram: 8 0 0 0 0 0 0 0 0 0
Surfs:    1200 ave 1200 max 1200 min
Histogram: 8 0 0 0 0 0 0 0 0 0
GhostSurf: 0 ave 0 max 0 min
Histogram: 8 0 0 0 0 0 0 0 0 0
