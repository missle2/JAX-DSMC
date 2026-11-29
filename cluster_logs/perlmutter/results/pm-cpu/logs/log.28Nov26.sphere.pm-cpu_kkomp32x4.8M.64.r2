SPARTA (24 Sep 2025)
KOKKOS mode is enabled (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/KOKKOS/kokkos.cpp:50)
  requested 0 GPU(s) per node
  requested 8 thread(s) per MPI task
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
  CPU time = 0.00335822 secs
  create/ghost percent = 80.775 19.225

balance_grid        rcb cell
Balance grid migrated 785000 cells
  CPU time = 0.0347347 secs
  reassign/sort/migrate/ghost percent = 40.5582 0.779258 25.1247 33.5378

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
  CPU time = 0.058711 secs
  read/check/sort/surf2grid/ghost/inout/particle percent = 53.8511 5.13555 0.767184 24.94 15.3062 4.64542 0.0204102
  surf2grid time = 0.0146425 secs
  map/comm1/comm2/comm3/comm4/split percent = 49.8424 5.05597 11.7742 1.22019 6.93306 13.7976
surf_collide	    1 diffuse 300.0 1.0
surf_modify         all collide 1

create_particles    air n 0
WARNING: Created unexpected # of particles: 7640822 versus 7640827 (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/create_particles.cpp:445)
Created 7640822 particles
  CPU time = 0.0491094 secs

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
  particles (ave,min,max) = 12.5 12.5 12.5
  grid      (ave,min,max) = 3.57263 3.10388 4.04138
  surf      (ave,min,max) = 0.151062 0.151062 0.151062
  modify    (ave,min,max) = 0.190735 0.190735 0.190735
  total     (ave,min,max) = 16.4144 15.9457 16.8832
Step CPU Np Natt Ncoll Nscoll c_max 
       0            0  7640822        0        0        0           11 
     100   0.22330887  7640650     2919     2511      945           99 
     200     0.517917  7656878     3702     3184      963          100 
     300   0.79034438  7721830     3896     3380      933          103 
     400    1.0158681  7803995     4063     3478      964          110 
     500    1.2571959  7865036     4092     3525      964          102 
     600    1.5236998  7896035     4134     3569      958          108 
     700    1.7525367  7909566     4150     3573      965          108 
     800      1.97082  7913378     4065     3516      972          101 
     900    2.1849675  7915756     4068     3516      994          111 
    1000    2.3945156  7915465     4084     3539      956          102 
Loop time of 2.39458 on 64 procs for 1000 steps with 7915465 particles
Performance: 417.609 timesteps/s, 3.306 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.89654    | 0.93075    | 1.0212     |   2.3 | 38.87
Coll    | 0.1303     | 0.14244    | 0.21389    |   3.6 |  5.95
Sort    | 0.36123    | 0.40376    | 0.44565    |   2.9 | 16.86
Comm    | 0.30697    | 0.35336    | 0.39207    |   3.5 | 14.76
Modify  | 0.14046    | 0.19549    | 0.26596    |   6.8 |  8.16
Output  | 0.011576   | 0.01644    | 0.019156   |   1.2 |  0.69
MPI Sync| 0.19024    | 0.352      | 0.44033    |   7.9 | 14.70
Other   |            | 0.000347   |            |       |  0.01

Particle moves    = 7832102480 (7.83B)
Cells touched     = 9699214115 (9.7B)
Particle comms    = 75211146 (75.2M)
Boundary collides = 0 (0K)
Boundary exits    = 21969127 (22M)
SurfColl checks   = 158294263 (158M)
SurfColl occurs   = 938751 (0.939M)
Surf reactions    = 0 (0K)
Collide attempts  = 115045672 (115M)
Collide occurs    = 87629085 (87.6M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 5.11056e+07
Particle-moves/step: 7.8321e+06
Cell-touches/particle/step: 1.23839
Particle comm iterations/step: 1
Particle fraction communicated: 0.00960293
Particle fraction colliding with boundary: 0
Particle fraction exiting boundary: 0.00280501
Surface-checks/particle/step: 0.020211
Surface-collisions/particle/step: 0.000119859
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.014689
Collisions/particle/step: 0.0111884
Reactions/particle/step: 0

Particles: 123679 ave 125813 max 122428 min
Histogram: 3 7 14 18 12 3 3 1 2 1
Cells:      12500 ave 15333 max 10565 min
Histogram: 4 8 4 12 32 0 0 0 0 4
GhostCell: 4597.19 ave 7142 max 2288 min
Histogram: 6 6 3 8 11 11 4 9 5 1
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
  particles (ave,min,max) = 12.8906 12.5 14.0625
  grid      (ave,min,max) = 3.98279 3.10388 4.04138
  surf      (ave,min,max) = 0.151062 0.151062 0.151062
  modify    (ave,min,max) = 0.190735 0.161209 0.233963
  total     (ave,min,max) = 17.2152 15.9439 18.4515
Step CPU Np Natt Ncoll Nscoll c_max 
    1000            0  7915465     4084     3539        0          102 
    1100   0.22198606  7916881     4063     3496      980          102 
    1200   0.45887283  7916310     4135     3568      948          105 
    1300   0.68698674  7916347     4071     3530      931          108 
    1400   0.89467265  7915012     4142     3612      981          103 
    1500    1.1037483  7915488     4085     3491      946          102 
    1600    1.3230163  7917367     4002     3479      954          105 
    1700    1.5323281  7917991     4091     3488      946          110 
    1800    1.7403224  7914849     4145     3562      921          110 
    1900    1.9473642  7913964     4112     3580      955          108 
    2000    2.1738833  7915536     4122     3539      952          108 
Loop time of 2.17395 on 64 procs for 1000 steps with 7915536 particles
Performance: 459.992 timesteps/s, 3.641 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.86242    | 0.91915    | 1.007      |   2.9 | 42.28
Coll    | 0.12745    | 0.1429     | 0.22271    |   5.1 |  6.57
Sort    | 0.35388    | 0.40882    | 0.43481    |   2.8 | 18.81
Comm    | 0.27734    | 0.32059    | 0.3497     |   3.1 | 14.75
Modify  | 0.024638   | 0.081278   | 0.15149    |  12.0 |  3.74
Output  | 0.0093795  | 0.015588   | 0.018901   |   1.6 |  0.72
MPI Sync| 0.097852   | 0.28546    | 0.37091    |  10.0 | 13.13
Other   |            | 0.0001656  |            |       |  0.01

Particle moves    = 7938234221 (7.94B)
Cells touched     = 9837561810 (9.84B)
Particle comms    = 78659754 (78.7M)
Boundary collides = 0 (0K)
Boundary exits    = 22237430 (22.2M)
SurfColl checks   = 165203796 (165M)
SurfColl occurs   = 960017 (0.96M)
Surf reactions    = 0 (0K)
Collide attempts  = 121104441 (121M)
Collide occurs    = 92266065 (92.3M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 5.70551e+07
Particle-moves/step: 7.93823e+06
Cell-touches/particle/step: 1.23926
Particle comm iterations/step: 1
Particle fraction communicated: 0.00990897
Particle fraction colliding with boundary: 0
Particle fraction exiting boundary: 0.00280131
Surface-checks/particle/step: 0.0208112
Surface-collisions/particle/step: 0.000120936
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0152558
Collisions/particle/step: 0.011623
Reactions/particle/step: 0

Particles: 123680 ave 126007 max 122361 min
Histogram: 1 7 20 20 5 5 1 2 2 1
Cells:      12500 ave 15333 max 10565 min
Histogram: 4 8 4 12 32 0 0 0 0 4
GhostCell: 4597.19 ave 7142 max 2288 min
Histogram: 6 6 3 8 11 11 4 9 5 1
EmptyCell: 0 ave 0 max 0 min
Histogram: 64 0 0 0 0 0 0 0 0 0
Surfs:    1200 ave 1200 max 1200 min
Histogram: 64 0 0 0 0 0 0 0 0 0
GhostSurf: 0 ave 0 max 0 min
Histogram: 64 0 0 0 0 0 0 0 0 0
