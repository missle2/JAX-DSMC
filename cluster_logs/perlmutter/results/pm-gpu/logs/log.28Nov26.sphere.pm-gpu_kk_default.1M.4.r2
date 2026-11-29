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
global              particle/reorder 10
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
  CPU time = 0.00453032 secs
  create/ghost percent = 90.8071 9.19288

balance_grid        rcb cell
Balance grid migrated 75000 cells
  CPU time = 0.0157749 secs
  reassign/sort/migrate/ghost percent = 35.7066 0.298771 31.1332 32.8615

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
  CPU time = 0.0165936 secs
  read/check/sort/surf2grid/ghost/inout/particle percent = 25.9135 6.62918 1.99203 37.5866 27.8787 11.4876 0.0827847
  surf2grid time = 0.00623699 secs
  map/comm1/comm2/comm3/comm4/split percent = 26.4639 4.2685 26.39 2.54913 3.07796 26.6483
surf_collide	    1 diffuse 300.0 1.0
surf_modify         all collide 1

create_particles    air n 0
Created 955103 particles
  CPU time = 0.0780476 secs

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
  grid      (ave,min,max) = 6.22888 6.22888 6.22888
  surf      (ave,min,max) = 0.151062 0.151062 0.151062
  modify    (ave,min,max) = 0.38147 0.38147 0.38147
  total     (ave,min,max) = 29.6379 29.6379 29.6379
Step CPU Np Natt Ncoll Nscoll c_max 
       0            0   955103        0        0        0           11 
     100   0.19250056   955170      305      283      106           62 
     200   0.34237292   957799      412      374      114           62 
     300   0.48746908   965867      446      398      100           74 
     400   0.64948447   975566      455      400      111           75 
     500   0.79255732   982841      441      401      121           69 
     600    0.9345141   986343      482      437      122           73 
     700    1.0781456   988932      469      420      105           64 
     800    1.2214098   990685      466      406       97           69 
     900    1.3640503   991418      470      421      145           64 
    1000    1.5071683   990411      493      435      139           70 
Loop time of 1.50727 on 4 procs for 1000 steps with 990411 particles
Performance: 663.449 timesteps/s, 657.087 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.65822    | 0.66633    | 0.67848    |   1.0 | 44.21
Coll    | 0.12731    | 0.12925    | 0.13238    |   0.6 |  8.58
Sort    | 0.066417   | 0.067207   | 0.067866   |   0.2 |  4.46
Comm    | 0.30027    | 0.30739    | 0.31221    |   0.8 | 20.39
Modify  | 0.24979    | 0.25307    | 0.25586    |   0.5 | 16.79
Output  | 0.024223   | 0.025643   | 0.026221   |   0.5 |  1.70
MPI Sync| 0.042775   | 0.058259   | 0.072178   |   5.2 |  3.87
Other   |            | 0.0001235  |            |       |  0.01

Particle moves    = 979555262 (980M)
Cells touched     = 1094904920 (1.09B)
Particle comms    = 472486 (0.472M)
Boundary collides = 0 (0K)
Boundary exits    = 2745942 (2.75M)
SurfColl checks   = 64096378 (64.1M)
SurfColl occurs   = 115549 (0.116M)
Surf reactions    = 0 (0K)
Collide attempts  = 14305145 (14.3M)
Collide occurs    = 10920063 (10.9M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 1.62471e+08
Particle-moves/step: 979555
Cell-touches/particle/step: 1.11776
Particle comm iterations/step: 1
Particle fraction communicated: 0.000482347
Particle fraction colliding with boundary: 0
Particle fraction exiting boundary: 0.00280325
Surface-checks/particle/step: 0.0654342
Surface-collisions/particle/step: 0.000117961
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0146037
Collisions/particle/step: 0.011148
Reactions/particle/step: 0

Particles: 247603 ave 248181 max 247345 min
Histogram: 2 1 0 0 0 0 0 0 0 1
Cells:      25000 ave 25000 max 25000 min
Histogram: 4 0 0 0 0 0 0 0 0 0
GhostCell: 2040 ave 2040 max 2040 min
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
  particles (ave,min,max) = 25.164 25.164 25.164
  grid      (ave,min,max) = 6.22888 6.22888 6.22888
  surf      (ave,min,max) = 0.151062 0.151062 0.151062
  modify    (ave,min,max) = 0.38147 0.38147 0.38147
  total     (ave,min,max) = 31.9254 31.9254 31.9254
Step CPU Np Natt Ncoll Nscoll c_max 
    1000            0   990411      493      435        0           70 
    1100   0.14344956   990990      482      429      123           66 
    1200   0.28668777   990225      459      405      112           71 
    1300   0.42811662   990986      425      370      111           78 
    1400   0.57069081   990639      469      419      131           71 
    1500   0.71251393   990036      456      398      119           73 
    1600   0.85453801   990343      472      420      124           73 
    1700   0.99651218   990243      497      433      136           79 
    1800    1.1397948   990355      479      419      118           70 
    1900    1.2820997   990511      468      416      121           76 
    2000    1.4236389   991002      464      410      107           77 
Loop time of 1.42374 on 4 procs for 1000 steps with 991002 particles
Performance: 702.374 timesteps/s, 696.054 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.64912    | 0.65668    | 0.6681     |   1.0 | 46.12
Coll    | 0.13081    | 0.13218    | 0.13369    |   0.4 |  9.28
Sort    | 0.065221   | 0.065447   | 0.065745   |   0.1 |  4.60
Comm    | 0.26209    | 0.27052    | 0.27574    |   1.0 | 19.00
Modify  | 0.23243    | 0.23526    | 0.2382     |   0.4 | 16.52
Output  | 0.022496   | 0.023843   | 0.024766   |   0.6 |  1.67
MPI Sync| 0.028861   | 0.039703   | 0.052451   |   5.0 |  2.79
Other   |            | 0.0001142  |            |       |  0.01

Particle moves    = 993256840 (993M)
Cells touched     = 1110686616 (1.11B)
Particle comms    = 510157 (0.51M)
Boundary collides = 0 (0K)
Boundary exits    = 2779446 (2.78M)
SurfColl checks   = 67687785 (67.7M)
SurfColl occurs   = 118692 (0.119M)
Surf reactions    = 0 (0K)
Collide attempts  = 15097253 (15.1M)
Collide occurs    = 11528426 (11.5M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 1.7441e+08
Particle-moves/step: 993257
Cell-touches/particle/step: 1.11823
Particle comm iterations/step: 1
Particle fraction communicated: 0.00051362
Particle fraction colliding with boundary: 0
Particle fraction exiting boundary: 0.00279832
Surface-checks/particle/step: 0.0681473
Surface-collisions/particle/step: 0.000119498
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0151997
Collisions/particle/step: 0.0116067
Reactions/particle/step: 0

Particles: 247750 ave 247983 max 247502 min
Histogram: 1 0 0 1 0 0 0 1 0 1
Cells:      25000 ave 25000 max 25000 min
Histogram: 4 0 0 0 0 0 0 0 0 0
GhostCell: 2040 ave 2040 max 2040 min
Histogram: 4 0 0 0 0 0 0 0 0 0
EmptyCell: 0 ave 0 max 0 min
Histogram: 4 0 0 0 0 0 0 0 0 0
Surfs:    1200 ave 1200 max 1200 min
Histogram: 4 0 0 0 0 0 0 0 0 0
GhostSurf: 0 ave 0 max 0 min
Histogram: 4 0 0 0 0 0 0 0 0 0
