SPARTA (24 Sep 2025)
KOKKOS mode is enabled (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/KOKKOS/kokkos.cpp:50)
  requested 4 GPU(s) per node
  requested 1 thread(s) per MPI task
Running on 16 MPI task(s)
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
  CPU time = 0.0558808 secs
  create/ghost percent = 89.8585 10.1415

balance_grid        rcb cell
Balance grid migrated 6000000 cells
  CPU time = 0.249051 secs
  reassign/sort/migrate/ghost percent = 19.8019 0.725039 24.2504 55.2227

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
  CPU time = 0.257895 secs
  read/check/sort/surf2grid/ghost/inout/particle percent = 2.07092 0.807972 3.89232 52.3806 40.8482 33.1035 0.0195149
  surf2grid time = 0.135087 secs
  map/comm1/comm2/comm3/comm4/split percent = 47.8644 0.594726 24.8721 2.25974 2.2731 6.72926
surf_collide	    1 diffuse 300.0 1.0
surf_modify         all collide 1

create_particles    air n 0
WARNING: Created unexpected # of particles: 61126574 versus 61126616 (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/create_particles.cpp:445)
Created 61126574 particles
  CPU time = 1.383 secs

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
  particles (ave,min,max) = 381.03 362.886 399.174
  grid      (ave,min,max) = 80.7289 78.7289 82.7289
  surf      (ave,min,max) = 0.151062 0.151062 0.151062
  modify    (ave,min,max) = 6.10352 6.10352 6.10352
  total     (ave,min,max) = 468.013 450.869 485.158
Step CPU Np Natt Ncoll Nscoll c_max 
       0            0 61126574        0        0        0           11 
     100    1.6476455 61124991    25198    20851     7421          149 
     200    3.3003086 61257869    31335    26172     7459          162 
     300    4.9054127 61772282    32897    27559     7493          153 
     400     6.529363 62420066    33895    28434     7612          156 
     500    8.0975527 62897107    34091    28590     7836          153 
     600     9.666172 63135093    33955    28453     7592          154 
     700    11.202882 63236279    34084    28599     7845          152 
     800     12.71484 63274268    34066    28621     7577          157 
     900    14.226788 63290286    34195    28743     7630          155 
    1000    15.708682 63294863    34209    28802     7600          152 
Loop time of 15.709 on 16 procs for 1000 steps with 63294863 particles
Performance: 63.658 timesteps/s, 4.029 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 10.874     | 11.145     | 11.437     |   6.5 | 70.94
Coll    | 0.21489    | 0.27577    | 0.46679    |  18.1 |  1.76
Sort    | 0.46172    | 0.48493    | 0.52905    |   2.3 |  3.09
Comm    | 1.2402     | 1.5103     | 1.7009     |  13.2 |  9.61
Modify  | 0.92432    | 0.97328    | 1.0271     |   2.9 |  6.20
Output  | 0.35564    | 0.40493    | 0.44476    |   4.0 |  2.58
MPI Sync| 0.2137     | 0.91489    | 1.3641     |  39.9 |  5.82
Other   |            | 0.000143   |            |       |  0.00

Particle moves    = 62638712204 (62.6B)
Cells touched     = 92684528399 (92.7B)
Particle comms    = 212564392 (213M)
Boundary collides = 0 (0K)
Boundary exits    = 175766975 (176M)
SurfColl checks   = 467184212 (467M)
SurfColl occurs   = 7583281 (7.58M)
Surf reactions    = 0 (0K)
Collide attempts  = 923061495 (923M)
Collide occurs    = 702093389 (702M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.49216e+08
Particle-moves/step: 6.26387e+07
Cell-touches/particle/step: 1.47967
Particle comm iterations/step: 1
Particle fraction communicated: 0.0033935
Particle fraction colliding with boundary: 0
Particle fraction exiting boundary: 0.00280604
Surface-checks/particle/step: 0.00745839
Surface-collisions/particle/step: 0.000121064
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0147363
Collisions/particle/step: 0.0112086
Reactions/particle/step: 0

Particles: 3.95593e+06 ave 4.06863e+06 max 3.84133e+06 min
Histogram: 4 0 4 0 0 0 0 4 0 4
Cells:      400000 ave 400000 max 400000 min
Histogram: 16 0 0 0 0 0 0 0 0 0
GhostCell: 56084 ave 72976 max 39192 min
Histogram: 4 0 4 0 0 0 0 4 0 4
EmptyCell: 0 ave 0 max 0 min
Histogram: 16 0 0 0 0 0 0 0 0 0
Surfs:    1200 ave 1200 max 1200 min
Histogram: 16 0 0 0 0 0 0 0 0 0
GhostSurf: 0 ave 0 max 0 min
Histogram: 16 0 0 0 0 0 0 0 0 0
collide_modify      vremax 100 no
run                 ${steps}
run                 1000
WARNING: One or more fix inflow faces oppose streaming velocity (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/fix_emit_face.cpp:210)
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 399.174 399.174 399.174
  grid      (ave,min,max) = 80.7289 78.7289 82.7289
  surf      (ave,min,max) = 0.151062 0.151062 0.151062
  modify    (ave,min,max) = 6.10352 6.10352 6.10352
  total     (ave,min,max) = 486.158 484.158 488.158
Step CPU Np Natt Ncoll Nscoll c_max 
    1000            0 63294863    34209    28802        0          152 
    1100    1.4880659 63297468    34329    28919     7775          161 
    1200    2.9826646 63301207    34045    28566     7814          162 
    1300    4.4625683 63298677    34241    28747     7790          148 
    1400     5.938121 63304006    34023    28422     7612          153 
    1500    7.4269846 63303963    34208    28713     7759          159 
    1600    8.9164988 63305385    34259    28694     7648          159 
    1700    10.413424 63304600    34249    28652     7750          159 
    1800    11.901065 63304852    34068    28655     7741          151 
    1900    13.380957 63309112    34113    28596     7550          154 
    2000     14.86635 63306576    34056    28553     7773          161 
Loop time of 14.8666 on 16 procs for 1000 steps with 63306576 particles
Performance: 67.265 timesteps/s, 4.258 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 10.938     | 11.288     | 11.558     |   7.0 | 75.93
Coll    | 0.21365    | 0.27921    | 0.47935    |  18.8 |  1.88
Sort    | 0.46057    | 0.48566    | 0.50003    |   1.9 |  3.27
Comm    | 0.84294    | 0.94143    | 0.99968    |   4.8 |  6.33
Modify  | 0.88575    | 0.93823    | 0.96602    |   2.2 |  6.31
Output  | 0.3553     | 0.3827     | 0.42316    |   2.7 |  2.57
MPI Sync| 0.081035   | 0.55127    | 0.99338    |  42.4 |  3.71
Other   |            | 0.0001311  |            |       |  0.00

Particle moves    = 63480581612 (63.5B)
Cells touched     = 94039252392 (94B)
Particle comms    = 218387716 (218M)
Boundary collides = 0 (0K)
Boundary exits    = 177934608 (178M)
SurfColl checks   = 486641950 (487M)
SurfColl occurs   = 7767974 (7.77M)
Surf reactions    = 0 (0K)
Collide attempts  = 970781686 (971M)
Collide occurs    = 738509637 (739M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.66876e+08
Particle-moves/step: 6.34806e+07
Cell-touches/particle/step: 1.48139
Particle comm iterations/step: 1
Particle fraction communicated: 0.00344023
Particle fraction colliding with boundary: 0
Particle fraction exiting boundary: 0.00280298
Surface-checks/particle/step: 0.007666
Surface-collisions/particle/step: 0.000122368
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0152926
Collisions/particle/step: 0.0116336
Reactions/particle/step: 0

Particles: 3.95666e+06 ave 4.06972e+06 max 3.8414e+06 min
Histogram: 4 0 4 0 0 0 0 4 0 4
Cells:      400000 ave 400000 max 400000 min
Histogram: 16 0 0 0 0 0 0 0 0 0
GhostCell: 56084 ave 72976 max 39192 min
Histogram: 4 0 4 0 0 0 0 4 0 4
EmptyCell: 0 ave 0 max 0 min
Histogram: 16 0 0 0 0 0 0 0 0 0
Surfs:    1200 ave 1200 max 1200 min
Histogram: 16 0 0 0 0 0 0 0 0 0
GhostSurf: 0 ave 0 max 0 min
Histogram: 16 0 0 0 0 0 0 0 0 0
