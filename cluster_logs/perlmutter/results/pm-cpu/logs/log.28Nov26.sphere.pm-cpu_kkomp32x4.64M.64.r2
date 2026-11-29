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
global              particle/reorder 0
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
  CPU time = 0.0160582 secs
  create/ghost percent = 86.3188 13.6812

balance_grid        rcb cell
Balance grid migrated 6300000 cells
  CPU time = 0.16442 secs
  reassign/sort/migrate/ghost percent = 23.5125 0.838892 34.3528 41.2958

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
  CPU time = 0.156331 secs
  read/check/sort/surf2grid/ghost/inout/particle percent = 2.48586 2.08885 2.53468 58.5948 34.2958 28.6854 0.00893423
  surf2grid time = 0.091602 secs
  map/comm1/comm2/comm3/comm4/split percent = 55.2185 1.16921 13.6068 1.73642 9.15031 7.58669
surf_collide	    1 diffuse 300.0 1.0
surf_modify         all collide 1

create_particles    air n 0
WARNING: Created unexpected # of particles: 61126578 versus 61126616 (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/create_particles.cpp:445)
Created 61126578 particles
  CPU time = 0.396366 secs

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
  grid      (ave,min,max) = 21.4652 19.8539 22.6664
  surf      (ave,min,max) = 0.151062 0.151062 0.151062
  modify    (ave,min,max) = 1.52588 1.52588 1.52588
  total     (ave,min,max) = 118.702 117.09 119.903
Step CPU Np Natt Ncoll Nscoll c_max 
       0            0 61126578        0        0        0           11 
     100    4.1402723 61125889    25089    20678     7240          147 
     200    8.4961651 61260670    30895    25874     7492          151 
     300    12.521743 61775623    33064    27603     7583          153 
     400    16.598304 62413929    33675    28271     7615          152 
     500    20.666737 62890110    33907    28508     7801          157 
     600    24.709316 63131992    34165    28611     7677          157 
     700     28.76918 63230590    34265    28771     7871          146 
     800    32.809126 63268503    34248    28717     7728          158 
     900     37.25457 63286189    34083    28500     7639          152 
    1000    41.405683 63294337    34208    28720     7685          171 
Loop time of 41.4057 on 64 procs for 1000 steps with 63294337 particles
Performance: 24.151 timesteps/s, 1.529 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 19.908     | 21.946     | 23.632     |  20.7 | 53.00
Coll    | 1.7261     | 2.0578     | 4.428      |  39.4 |  4.97
Sort    | 10.614     | 11.042     | 11.524     |   5.5 | 26.67
Comm    | 1.6836     | 1.9789     | 2.0935     |   5.8 |  4.78
Modify  | 0.8461     | 1.119      | 1.839      |  26.9 |  2.70
Output  | 0.12449    | 0.16746    | 0.18669    |   3.0 |  0.40
MPI Sync| 0.99176    | 3.0944     | 5.7401     |  70.9 |  7.47
Other   |            | 0.0006422  |            |       |  0.00

Particle moves    = 62635588250 (62.6B)
Cells touched     = 92679399792 (92.7B)
Particle comms    = 589744018 (590M)
Boundary collides = 0 (0K)
Boundary exits    = 175763218 (176M)
SurfColl checks   = 467122647 (467M)
SurfColl occurs   = 7577481 (7.58M)
Surf reactions    = 0 (0K)
Collide attempts  = 922843009 (923M)
Collide occurs    = 701920281 (702M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.36364e+07
Particle-moves/step: 6.26356e+07
Cell-touches/particle/step: 1.47966
Particle comm iterations/step: 1
Particle fraction communicated: 0.00941548
Particle fraction colliding with boundary: 0
Particle fraction exiting boundary: 0.00280612
Surface-checks/particle/step: 0.00745778
Surface-collisions/particle/step: 0.000120977
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0147335
Collisions/particle/step: 0.0112064
Reactions/particle/step: 0

Particles: 988974 ave 991828 max 986758 min
Histogram: 4 6 4 15 11 14 4 3 1 2
Cells:      100000 ave 120967 max 84704 min
Histogram: 4 8 2 10 16 20 0 0 0 4
GhostCell: 27905.7 ave 41845 max 15367 min
Histogram: 5 7 7 10 7 1 10 12 0 5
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
  particles (ave,min,max) = 98.2471 95.5595 105.115
  grid      (ave,min,max) = 22.4877 20.7914 26.4789
  surf      (ave,min,max) = 0.151062 0.151062 0.151062
  modify    (ave,min,max) = 1.52588 1.29248 1.84581
  total     (ave,min,max) = 122.412 117.796 130.327
Step CPU Np Natt Ncoll Nscoll c_max 
    1000            0 63294337    34208    28720        0          171 
    1100    4.0624739 63292893    34194    28672     7660          157 
    1200    8.1124124 63296205    34113    28603     7754          158 
    1300    12.158858 63294385    34299    28687     7862          149 
    1400    16.199831 63294142    33931    28569     7812          158 
    1500    20.223106 63297384    34247    28734     7971          174 
    1600    24.250035 63297687    34000    28473     7651          151 
    1700    28.285422 63300592    34119    28678     7818          153 
    1800    32.318788 63293860    34283    28620     7813          159 
    1900    36.345031 63296614    34202    28725     7653          153 
    2000    40.371242 63301341    34290    28827     7899          150 
Loop time of 40.3713 on 64 procs for 1000 steps with 63301341 particles
Performance: 24.770 timesteps/s, 1.568 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 18.957     | 21.902     | 24.059     |  33.5 | 54.25
Coll    | 1.7231     | 2.1241     | 4.8546     |  48.3 |  5.26
Sort    | 10.885     | 11.202     | 11.546     |   4.6 | 27.75
Comm    | 1.6622     | 1.8954     | 2.027      |   7.1 |  4.69
Modify  | 0.12595    | 0.40342    | 1.1308     |  47.8 |  1.00
Output  | 0.12462    | 0.16184    | 0.18411    |   3.3 |  0.40
MPI Sync| 0.14763    | 2.6822     | 6.2017     | 114.2 |  6.64
Other   |            | 0.0004312  |            |       |  0.00

Particle moves    = 63473890797 (63.5B)
Cells touched     = 94029015910 (94B)
Particle comms    = 611701855 (612M)
Boundary collides = 0 (0K)
Boundary exits    = 177928520 (178M)
SurfColl checks   = 486214819 (486M)
SurfColl occurs   = 7760817 (7.76M)
Surf reactions    = 0 (0K)
Collide attempts  = 970511500 (971M)
Collide occurs    = 738313757 (738M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.45664e+07
Particle-moves/step: 6.34739e+07
Cell-touches/particle/step: 1.48138
Particle comm iterations/step: 1
Particle fraction communicated: 0.00963706
Particle fraction colliding with boundary: 0
Particle fraction exiting boundary: 0.00280318
Surface-checks/particle/step: 0.00766008
Surface-collisions/particle/step: 0.000122268
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0152899
Collisions/particle/step: 0.0116318
Reactions/particle/step: 0

Particles: 989083 ave 991386 max 987018 min
Histogram: 3 4 9 5 9 15 12 3 2 2
Cells:      100000 ave 120967 max 84704 min
Histogram: 4 8 2 10 16 20 0 0 0 4
GhostCell: 27905.7 ave 41845 max 15367 min
Histogram: 5 7 7 10 7 1 10 12 0 5
EmptyCell: 0 ave 0 max 0 min
Histogram: 64 0 0 0 0 0 0 0 0 0
Surfs:    1200 ave 1200 max 1200 min
Histogram: 64 0 0 0 0 0 0 0 0 0
GhostSurf: 0 ave 0 max 0 min
Histogram: 64 0 0 0 0 0 0 0 0 0
