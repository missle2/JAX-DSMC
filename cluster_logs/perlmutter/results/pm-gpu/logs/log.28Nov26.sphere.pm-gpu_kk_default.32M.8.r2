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
  CPU time = 0.0568635 secs
  create/ghost percent = 89.972 10.028

balance_grid        rcb cell
Balance grid migrated 2803200 cells
  CPU time = 0.23091 secs
  reassign/sort/migrate/ghost percent = 23.1384 0.790198 27.2139 48.8575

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
  CPU time = 0.199254 secs
  read/check/sort/surf2grid/ghost/inout/particle percent = 2.27143 0.839547 7.05348 48.7052 41.1303 25.7974 0.0205662
  surf2grid time = 0.097047 secs
  map/comm1/comm2/comm3/comm4/split percent = 32.8661 0.732683 37.9841 3.06971 3.20692 8.0915
surf_collide	    1 diffuse 300.0 1.0
surf_modify         all collide 1

create_particles    air n 0
WARNING: Created unexpected # of particles: 30563276 versus 30563308 (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/create_particles.cpp:445)
Created 30563276 particles
  CPU time = 1.37367 secs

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
       0            0 30563276        0        0        0           11 
     100    1.5009526 30563994    12349    10337     3697          139 
     200    2.9721552 30628421    15249    12853     3801          130 
     300    4.3927038 30891179    16263    13754     3776          141 
     400    5.8038059 31209003    16651    14004     3797          145 
     500    7.1923072 31448339    16780    14267     3834          137 
     600    8.5741962 31571304    16807    14181     3815          135 
     700    9.9424707 31620445    16968    14286     3919          156 
     800    11.310272 31637650    16906    14332     3811          145 
     900    12.676424 31648411    17025    14358     3851          148 
    1000    14.041366 31652527    16861    14311     3853          144 
Loop time of 14.0416 on 8 procs for 1000 steps with 31652527 particles
Performance: 71.217 timesteps/s, 2.254 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 10.416     | 10.481     | 10.537     |   1.4 | 74.64
Coll    | 0.22121    | 0.2932     | 0.37022    |  12.8 |  2.09
Sort    | 0.53251    | 0.54036    | 0.5523     |   0.9 |  3.85
Comm    | 1.1158     | 1.1454     | 1.1816     |   2.3 |  8.16
Modify  | 0.89214    | 0.91483    | 0.92374    |   1.0 |  6.52
Output  | 0.33681    | 0.35154    | 0.36576    |   1.6 |  2.50
MPI Sync| 0.16052    | 0.31502    | 0.49158    |  24.8 |  2.24
Other   |            | 0.0001434  |            |       |  0.00

Particle moves    = 31320724964 (31.3B)
Cells touched     = 43092406118 (43.1B)
Particle comms    = 98811388 (98.8M)
Boundary collides = 0 (0K)
Boundary exits    = 87876555 (87.9M)
SurfColl checks   = 314842500 (315M)
SurfColl occurs   = 3780250 (3.78M)
Surf reactions    = 0 (0K)
Collide attempts  = 461080902 (461M)
Collide occurs    = 350837142 (351M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.78821e+08
Particle-moves/step: 3.13207e+07
Cell-touches/particle/step: 1.37584
Particle comm iterations/step: 1
Particle fraction communicated: 0.00315482
Particle fraction colliding with boundary: 0
Particle fraction exiting boundary: 0.0028057
Surface-checks/particle/step: 0.0100522
Surface-collisions/particle/step: 0.000120695
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0147213
Collisions/particle/step: 0.0112014
Reactions/particle/step: 0

Particles: 3.95657e+06 ave 3.9858e+06 max 3.92762e+06 min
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
    1000            0 31652527    16861    14311        0          144 
    1100    1.3732369 31655844    16864    14256     3962          134 
    1200    2.7357781 31656049    17052    14372     3896          142 
    1300    4.0988344 31656208    16931    14281     3765          148 
    1400    5.4633409 31657458    16962    14285     3785          145 
    1500    6.8245375 31658431    16947    14325     3755          132 
    1600    8.1833346 31657940    16695    14149     3973          132 
    1700    9.5506234 31659537    16836    14266     3902          132 
    1800    10.932707 31654199    16873    14281     3925          143 
    1900    12.298056 31657321    16880    14250     3774          147 
    2000    13.660089 31657565    16910    14283     3875          135 
Loop time of 13.6603 on 8 procs for 1000 steps with 31657565 particles
Performance: 73.205 timesteps/s, 2.317 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 10.537     | 10.622     | 10.731     |   2.3 | 77.76
Coll    | 0.22329    | 0.29803    | 0.37793    |  13.2 |  2.18
Sort    | 0.534      | 0.53958    | 0.54546    |   0.6 |  3.95
Comm    | 0.80434    | 0.82754    | 0.86104    |   2.1 |  6.06
Modify  | 0.9015     | 0.91332    | 0.92549    |   0.7 |  6.69
Output  | 0.33588    | 0.34837    | 0.36116    |   1.5 |  2.55
MPI Sync| 0.086903   | 0.1109     | 0.15467    |   6.3 |  0.81
Other   |            | 0.0001254  |            |       |  0.00

Particle moves    = 31745586549 (31.7B)
Cells touched     = 43722605227 (43.7B)
Particle comms    = 100941533 (101M)
Boundary collides = 0 (0K)
Boundary exits    = 88966980 (89M)
SurfColl checks   = 328279751 (328M)
SurfColl occurs   = 3869901 (3.87M)
Surf reactions    = 0 (0K)
Collide attempts  = 485173817 (485M)
Collide occurs    = 369242810 (369M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.90492e+08
Particle-moves/step: 3.17456e+07
Cell-touches/particle/step: 1.37728
Particle comm iterations/step: 1
Particle fraction communicated: 0.0031797
Particle fraction colliding with boundary: 0
Particle fraction exiting boundary: 0.0028025
Surface-checks/particle/step: 0.010341
Surface-collisions/particle/step: 0.000121904
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0152832
Collisions/particle/step: 0.0116313
Reactions/particle/step: 0

Particles: 3.9572e+06 ave 3.98648e+06 max 3.92822e+06 min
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
