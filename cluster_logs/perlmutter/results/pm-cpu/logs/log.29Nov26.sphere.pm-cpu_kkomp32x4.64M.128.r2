SPARTA (24 Sep 2025)
KOKKOS mode is enabled (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/KOKKOS/kokkos.cpp:50)
  requested 0 GPU(s) per node
  requested 4 thread(s) per MPI task
Running on 128 MPI task(s)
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
  CPU time = 0.00922089 secs
  create/ghost percent = 85.1103 14.8897

balance_grid        rcb cell
Balance grid migrated 6340000 cells
  CPU time = 0.124001 secs
  reassign/sort/migrate/ghost percent = 25.431 0.616257 36.0652 37.8876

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
  CPU time = 0.132732 secs
  read/check/sort/surf2grid/ghost/inout/particle percent = 3.04595 2.63548 1.30064 62.1838 30.8341 17.5753 0.0108549
  surf2grid time = 0.0825378 secs
  map/comm1/comm2/comm3/comm4/split percent = 62.0221 0.857483 9.13897 0.947215 8.68545 7.31401
surf_collide	    1 diffuse 300.0 1.0
surf_modify         all collide 1

create_particles    air n 0
WARNING: Created unexpected # of particles: 61126581 versus 61126616 (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/create_particles.cpp:445)
Created 61126581 particles
  CPU time = 0.206786 secs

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
  particles (ave,min,max) = 48.7586 44.5794 49.0373
  grid      (ave,min,max) = 12.0199 11.2289 13.1039
  surf      (ave,min,max) = 0.151062 0.151062 0.151062
  modify    (ave,min,max) = 0.762939 0.762939 0.762939
  total     (ave,min,max) = 61.6925 57.6598 63.0551
Step CPU Np Natt Ncoll Nscoll c_max 
       0            0 61126581        0        0        0           11 
     100    2.2388077 61127045    25068    20755     7329          143 
     200    4.2920136 61258071    31195    26123     7616          153 
     300    6.5092421 61773804    32956    27657     7550          166 
     400    8.4886953 62416625    33737    28281     7808          155 
     500    10.530649 62895637    34063    28546     7708          160 
     600    12.576074 63133851    34089    28627     7641          158 
     700    14.559539 63229204    34155    28777     7763          153 
     800    16.563654 63271651    34105    28607     7822          160 
     900     18.57547 63285498    34157    28688     7595          147 
    1000    20.578839 63292708    34094    28651     7718          157 
Loop time of 20.5789 on 128 procs for 1000 steps with 63292708 particles
Performance: 48.593 timesteps/s, 3.076 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 7.835      | 9.3416     | 10.414     |  11.9 | 45.39
Coll    | 0.8137     | 0.98922    | 3.2919     |  40.8 |  4.81
Sort    | 5.0563     | 5.2836     | 5.6004     |   4.7 | 25.67
Comm    | 1.3295     | 1.5847     | 1.7331     |   6.5 |  7.70
Modify  | 0.41416    | 0.57166    | 0.96602    |  21.1 |  2.78
Output  | 0.057569   | 0.093377   | 0.10718    |   2.6 |  0.45
MPI Sync| 0.97112    | 2.7142     | 4.3743     |  32.5 | 13.19
Other   |            | 0.000559   |            |       |  0.00

Particle moves    = 62636531185 (62.6B)
Cells touched     = 92681275371 (92.7B)
Particle comms    = 825280182 (825M)
Boundary collides = 0 (0K)
Boundary exits    = 175764268 (176M)
SurfColl checks   = 467015868 (467M)
SurfColl occurs   = 7578976 (7.58M)
Surf reactions    = 0 (0K)
Collide attempts  = 922854051 (923M)
Collide occurs    = 701947342 (702M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.37791e+07
Particle-moves/step: 6.26365e+07
Cell-touches/particle/step: 1.47967
Particle comm iterations/step: 1
Particle fraction communicated: 0.0131757
Particle fraction colliding with boundary: 0
Particle fraction exiting boundary: 0.0028061
Surface-checks/particle/step: 0.00745597
Surface-collisions/particle/step: 0.000120999
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0147335
Collisions/particle/step: 0.0112067
Reactions/particle/step: 0

Particles: 494474 ave 541942 max 481658 min
Histogram: 72 12 4 14 6 4 6 2 4 4
Cells:      50000 ave 73831 max 37660 min
Histogram: 4 3 23 90 1 3 0 0 0 4
GhostCell: 20843.8 ave 31697 max 10853 min
Histogram: 5 7 16 23 14 26 17 10 5 5
EmptyCell: 0 ave 0 max 0 min
Histogram: 128 0 0 0 0 0 0 0 0 0
Surfs:    1200 ave 1200 max 1200 min
Histogram: 128 0 0 0 0 0 0 0 0 0
GhostSurf: 0 ave 0 max 0 min
Histogram: 128 0 0 0 0 0 0 0 0 0
collide_modify      vremax 100 no
run                 ${steps}
run                 1000
WARNING: One or more fix inflow faces oppose streaming velocity (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/fix_emit_face.cpp:210)
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 50.1099 49.0373 53.941
  grid      (ave,min,max) = 12.5907 11.2289 17.4164
  surf      (ave,min,max) = 0.151062 0.151062 0.151062
  modify    (ave,min,max) = 0.762939 0.574646 1.12657
  total     (ave,min,max) = 63.6146 61.1833 70.4408
Step CPU Np Natt Ncoll Nscoll c_max 
    1000            0 63292708    34094    28651        0          157 
    1100    1.9964168 63291004    34008    28666     7512          169 
    1200    3.9963709 63296269    34209    28761     7850          152 
    1300    5.9985793 63296281    34117    28609     7775          154 
    1400    8.0000648 63297323    34213    28597     7760          159 
    1500     10.00397 63293129    34033    28578     7728          158 
    1600    12.003172 63295281    34233    28677     7752          160 
    1700    13.995873 63300128    34254    28901     7744          166 
    1800    15.994915 63296887    34094    28708     7720          155 
    1900    17.990317 63298166    34157    28793     7713          157 
    2000      19.9925 63297234    33904    28382     7751          158 
Loop time of 19.9926 on 128 procs for 1000 steps with 63297234 particles
Performance: 50.018 timesteps/s, 3.166 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 7.6128     | 9.4491     | 11.053     |  16.8 | 47.26
Coll    | 0.79969    | 1.0284     | 4.0155     |  46.1 |  5.14
Sort    | 4.9675     | 5.3352     | 5.9556     |   7.9 | 26.69
Comm    | 1.3282     | 1.5326     | 1.7152     |   6.2 |  7.67
Modify  | 0.067062   | 0.23133    | 0.63802    |  33.7 |  1.16
Output  | 0.054078   | 0.092539   | 0.11226    |   2.7 |  0.46
MPI Sync| 0.068646   | 2.3231     | 4.4004     |  47.7 | 11.62
Other   |            | 0.0003599  |            |       |  0.00

Particle moves    = 63474090812 (63.5B)
Cells touched     = 94029382445 (94B)
Particle comms    = 859425077 (859M)
Boundary collides = 0 (0K)
Boundary exits    = 177934221 (178M)
SurfColl checks   = 486060518 (486M)
SurfColl occurs   = 7760863 (7.76M)
Surf reactions    = 0 (0K)
Collide attempts  = 970450197 (970M)
Collide occurs    = 738278490 (738M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.48037e+07
Particle-moves/step: 6.34741e+07
Cell-touches/particle/step: 1.48138
Particle comm iterations/step: 1
Particle fraction communicated: 0.0135398
Particle fraction colliding with boundary: 0
Particle fraction exiting boundary: 0.00280326
Surface-checks/particle/step: 0.00765762
Surface-collisions/particle/step: 0.000122268
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0152889
Collisions/particle/step: 0.0116312
Reactions/particle/step: 0

Particles: 494510 ave 543145 max 481876 min
Histogram: 72 12 6 14 4 7 5 0 4 4
Cells:      50000 ave 73831 max 37660 min
Histogram: 4 3 23 90 1 3 0 0 0 4
GhostCell: 20843.8 ave 31697 max 10853 min
Histogram: 5 7 16 23 14 26 17 10 5 5
EmptyCell: 0 ave 0 max 0 min
Histogram: 128 0 0 0 0 0 0 0 0 0
Surfs:    1200 ave 1200 max 1200 min
Histogram: 128 0 0 0 0 0 0 0 0 0
GhostSurf: 0 ave 0 max 0 min
Histogram: 128 0 0 0 0 0 0 0 0 0
