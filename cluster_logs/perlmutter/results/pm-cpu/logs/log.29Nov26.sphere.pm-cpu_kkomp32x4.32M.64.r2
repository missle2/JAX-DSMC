SPARTA (24 Sep 2025)
KOKKOS mode is enabled (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/KOKKOS/kokkos.cpp:50)
  requested 0 GPU(s) per node
  requested 4 thread(s) per MPI task
Running on 64 MPI task(s)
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
global              particle/reorder 0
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
  CPU time = 0.00869201 secs
  create/ghost percent = 86.9589 13.0411

balance_grid        rcb cell
Balance grid migrated 3150760 cells
  CPU time = 0.0890459 secs
  reassign/sort/migrate/ghost percent = 32.0184 0.878163 27.7578 39.3457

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
  CPU time = 0.0894993 secs
  read/check/sort/surf2grid/ghost/inout/particle percent = 6.18364 3.51365 2.05947 57.6977 30.5455 14.1925 0.0114973
  surf2grid time = 0.051639 secs
  map/comm1/comm2/comm3/comm4/split percent = 50.9494 1.42741 12.7381 1.31076 8.18615 8.46553
surf_collide	    1 diffuse 300.0 1.0
surf_modify         all collide 1

create_particles    air n 0
WARNING: Created unexpected # of particles: 30563276 versus 30563308 (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/create_particles.cpp:445)
Created 30563276 particles
  CPU time = 0.201649 secs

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
  particles (ave,min,max) = 48.48 44.5794 49.0373
  grid      (ave,min,max) = 11.6976 11.2289 12.1664
  surf      (ave,min,max) = 0.151062 0.151062 0.151062
  modify    (ave,min,max) = 0.762939 0.762939 0.762939
  total     (ave,min,max) = 61.0917 57.6598 62.1176
Step CPU Np Natt Ncoll Nscoll c_max 
       0            0 30563276        0        0        0           11 
     100    1.9359181 30562307    12367    10350     3626          135 
     200    3.9692239 30628312    15372    12945     3763          153 
     300    5.8092135 30884316    16248    13685     3788          136 
     400    7.7433817 31210266    16742    14172     3823          139 
     500    9.6043367 31445095    16567    13962     3799          137 
     600    11.462387 31570956    16778    14275     3758          137 
     700     13.32627 31624011    16801    14167     3835          138 
     800    15.363858 31641214    16992    14367     3934          139 
     900    17.228163 31648693    16830    14216     3932          141 
    1000    19.051535 31650812    16788    14202     3839          140 
Loop time of 19.0516 on 64 procs for 1000 steps with 31650812 particles
Performance: 52.489 timesteps/s, 1.661 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 8.8885     | 9.3002     | 9.6737     |   6.1 | 48.82
Coll    | 0.81208    | 0.92635    | 1.4709     |  14.9 |  4.86
Sort    | 5.2229     | 5.4028     | 5.6734     |   4.3 | 28.36
Comm    | 0.96819    | 1.1502     | 1.237      |   4.9 |  6.04
Modify  | 0.41574    | 0.55518    | 0.80009    |  16.0 |  2.91
Output  | 0.071153   | 0.084771   | 0.09539    |   1.7 |  0.44
MPI Sync| 0.79523    | 1.6316     | 2.0809     |  23.1 |  8.56
Other   |            | 0.0005094  |            |       |  0.00

Particle moves    = 31319790726 (31.3B)
Cells touched     = 43090998308 (43.1B)
Particle comms    = 296832291 (297M)
Boundary collides = 0 (0K)
Boundary exits    = 87880327 (87.9M)
SurfColl checks   = 314678510 (315M)
SurfColl occurs   = 3775453 (3.78M)
Surf reactions    = 0 (0K)
Collide attempts  = 461045464 (461M)
Collide occurs    = 350816863 (351M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.56866e+07
Particle-moves/step: 3.13198e+07
Cell-touches/particle/step: 1.37584
Particle comm iterations/step: 1
Particle fraction communicated: 0.00947747
Particle fraction colliding with boundary: 0
Particle fraction exiting boundary: 0.0028059
Surface-checks/particle/step: 0.0100473
Surface-collisions/particle/step: 0.000120545
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0147206
Collisions/particle/step: 0.0112011
Reactions/particle/step: 0

Particles: 494544 ave 496083 max 492801 min
Histogram: 1 1 7 6 16 12 9 4 5 3
Cells:      50000 ave 60584 max 42356 min
Histogram: 4 8 1 13 15 19 0 0 0 4
GhostCell: 15609.8 ave 22515 max 9458 min
Histogram: 5 7 9 5 8 4 13 8 2 3
EmptyCell: 0 ave 0 max 0 min
Histogram: 64 0 0 0 0 0 0 0 0 0
Surfs:    1200 ave 1200 max 1200 min
Histogram: 64 0 0 0 0 0 0 0 0 0
GhostSurf: 0 ave 0 max 0 min
Histogram: 64 0 0 0 0 0 0 0 0 0
collide_modify      vremax 100 no
run                 ${steps}
run                 1000
WARNING: One or more fix inflow faces oppose streaming velocity (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/fix_emit_face.cpp:210)
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 50.2632 49.0373 53.941
  grid      (ave,min,max) = 12.1097 11.2289 14.5414
  surf      (ave,min,max) = 0.151062 0.151062 0.151062
  modify    (ave,min,max) = 0.762939 0.646301 0.924438
  total     (ave,min,max) = 63.2869 61.0646 67.9338
Step CPU Np Natt Ncoll Nscoll c_max 
    1000            0 31650812    16788    14202        0          140 
    1100     1.825081 31656703    17018    14350     3817          147 
    1200    3.6430977 31655407    16843    14186     3782          135 
    1300    5.4611279 31653753    16904    14273     3920          131 
    1400    7.2855484 31657472    16977    14382     3794          133 
    1500    9.1012886 31652884    16896    14345     3722          139 
    1600    10.912738 31654183    16893    14227     3828          133 
    1700    12.722011 31656893    16977    14392     3758          142 
    1800    14.549288 31656465    16875    14301     3853          135 
    1900    16.358929 31653890    16787    14232     3824          138 
    2000    18.188468 31652452    16971    14399     3803          132 
Loop time of 18.1885 on 64 procs for 1000 steps with 31652452 particles
Performance: 54.980 timesteps/s, 1.740 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 8.8623     | 9.5613     | 9.9429     |   7.2 | 52.57
Coll    | 0.80523    | 0.94247    | 1.7        |  19.3 |  5.18
Sort    | 5.2936     | 5.4407     | 5.6322     |   3.3 | 29.91
Comm    | 0.87592    | 1.041      | 1.1698     |   7.4 |  5.72
Modify  | 0.060466   | 0.20677    | 0.45298    |  28.2 |  1.14
Output  | 0.066251   | 0.085041   | 0.097984   |   2.1 |  0.47
MPI Sync| 0.27355    | 0.91083    | 1.6343     |  32.0 |  5.01
Other   |            | 0.0003292  |            |       |  0.00

Particle moves    = 31743626412 (31.7B)
Cells touched     = 43719749699 (43.7B)
Particle comms    = 303126907 (303M)
Boundary collides = 0 (0K)
Boundary exits    = 88964331 (89M)
SurfColl checks   = 328275703 (328M)
SurfColl occurs   = 3870468 (3.87M)
Surf reactions    = 0 (0K)
Collide attempts  = 485114743 (485M)
Collide occurs    = 369184825 (369M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.72696e+07
Particle-moves/step: 3.17436e+07
Cell-touches/particle/step: 1.37728
Particle comm iterations/step: 1
Particle fraction communicated: 0.00954922
Particle fraction colliding with boundary: 0
Particle fraction exiting boundary: 0.00280259
Surface-checks/particle/step: 0.0103415
Surface-collisions/particle/step: 0.000121929
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0152823
Collisions/particle/step: 0.0116302
Reactions/particle/step: 0

Particles: 494570 ave 496337 max 492895 min
Histogram: 3 1 10 10 11 8 10 5 4 2
Cells:      50000 ave 60584 max 42356 min
Histogram: 4 8 1 13 15 19 0 0 0 4
GhostCell: 15609.8 ave 22515 max 9458 min
Histogram: 5 7 9 5 8 4 13 8 2 3
EmptyCell: 0 ave 0 max 0 min
Histogram: 64 0 0 0 0 0 0 0 0 0
Surfs:    1200 ave 1200 max 1200 min
Histogram: 64 0 0 0 0 0 0 0 0 0
GhostSurf: 0 ave 0 max 0 min
Histogram: 64 0 0 0 0 0 0 0 0 0
