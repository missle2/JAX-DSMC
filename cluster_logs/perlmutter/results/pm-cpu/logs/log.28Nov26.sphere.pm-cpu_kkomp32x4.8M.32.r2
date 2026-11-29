SPARTA (24 Sep 2025)
KOKKOS mode is enabled (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/KOKKOS/kokkos.cpp:50)
  requested 0 GPU(s) per node
  requested 8 thread(s) per MPI task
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
  CPU time = 0.00500634 secs
  create/ghost percent = 86.2383 13.7617

balance_grid        rcb cell
Balance grid migrated 775000 cells
  CPU time = 0.0394861 secs
  reassign/sort/migrate/ghost percent = 35.1824 0.755133 25.9192 38.1432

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
  CPU time = 0.0358008 secs
  read/check/sort/surf2grid/ghost/inout/particle percent = 11.9863 7.24785 2.18371 47.44 31.1421 11.8186 0.00923724
  surf2grid time = 0.0169839 secs
  map/comm1/comm2/comm3/comm4/split percent = 48.5297 2.47493 17.0958 1.03627 1.94924 12.8555
surf_collide	    1 diffuse 300.0 1.0
surf_modify         all collide 1

create_particles    air n 0
WARNING: Created unexpected # of particles: 7640822 versus 7640827 (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/create_particles.cpp:445)
Created 7640822 particles
  CPU time = 0.114229 secs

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
       0            0  7640822        0        0        0           11 
     100   0.70454144  7639516     2920     2493      869           91 
     200    1.3463944  7657093     3673     3190      967           97 
     300    1.9829258  7722777     3902     3375      954          115 
     400    2.6197201  7802793     3979     3396      939          103 
     500    3.2652079  7864077     4064     3495      954          105 
     600    3.8903524  7895460     4100     3563      983          108 
     700    4.5286111  7908557     4033     3481      957          103 
     800    5.1788673  7913602     4068     3573     1005          111 
     900    5.8483737  7915770     4134     3538      928          102 
    1000    6.4859624  7915845     4102     3552      965          107 
Loop time of 6.486 on 32 procs for 1000 steps with 7915845 particles
Performance: 154.178 timesteps/s, 1.220 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 2.7728     | 3.0965     | 3.3378     |   7.6 | 47.74
Coll    | 0.3378     | 0.36274    | 0.46929    |   5.4 |  5.59
Sort    | 1.6187     | 1.7495     | 1.8669     |   4.3 | 26.97
Comm    | 0.28116    | 0.31881    | 0.33985    |   2.7 |  4.92
Modify  | 0.060206   | 0.15703    | 0.24488    |  14.0 |  2.42
Output  | 0.024869   | 0.034211   | 0.039502   |   1.9 |  0.53
MPI Sync| 0.32545    | 0.76672    | 1.3067     |  26.6 | 11.82
Other   |            | 0.0004514  |            |       |  0.01

Particle moves    = 7832094129 (7.83B)
Cells touched     = 9699209556 (9.7B)
Particle comms    = 30336014 (30.3M)
Boundary collides = 0 (0K)
Boundary exits    = 21966547 (22M)
SurfColl checks   = 157930690 (158M)
SurfColl occurs   = 937356 (0.937M)
Surf reactions    = 0 (0K)
Collide attempts  = 115026016 (115M)
Collide occurs    = 87613761 (87.6M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 3.77356e+07
Particle-moves/step: 7.83209e+06
Cell-touches/particle/step: 1.23839
Particle comm iterations/step: 1
Particle fraction communicated: 0.0038733
Particle fraction colliding with boundary: 0
Particle fraction exiting boundary: 0.00280468
Surface-checks/particle/step: 0.0201646
Surface-collisions/particle/step: 0.000119681
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0146865
Collisions/particle/step: 0.0111865
Reactions/particle/step: 0

Particles: 247370 ave 264214 max 223792 min
Histogram: 4 0 0 4 8 4 0 0 0 12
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
  particles (ave,min,max) = 25.5072 22.8765 27.6804
  grid      (ave,min,max) = 6.15466 5.97888 6.91638
  surf      (ave,min,max) = 0.151062 0.151062 0.151062
  modify    (ave,min,max) = 0.38147 0.38147 0.38147
  total     (ave,min,max) = 32.1944 29.3879 34.1918
Step CPU Np Natt Ncoll Nscoll c_max 
    1000            0  7915845     4102     3552        0          107 
    1100   0.63287641  7914855     4101     3512     1004          114 
    1200    1.2650788  7915191     4053     3529      992          111 
    1300    1.8952538  7915320     4068     3497      951          113 
    1400    2.5380584  7913378     4084     3484      903           98 
    1500    3.1754094  7914217     4082     3507      983          107 
    1600    3.8071882  7914968     4117     3572      924          110 
    1700     4.451048  7917255     4072     3524      976          107 
    1800    5.0866835  7918215     4200     3580      992          114 
    1900    5.7227133  7916377     4081     3538      978          109 
    2000    6.3494957  7916154     4140     3554      957          112 
Loop time of 6.34956 on 32 procs for 1000 steps with 7916154 particles
Performance: 157.491 timesteps/s, 1.247 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 2.8396     | 3.1662     | 3.3985     |   7.6 | 49.87
Coll    | 0.33717    | 0.36697    | 0.47187    |   5.6 |  5.78
Sort    | 1.6653     | 1.7842     | 1.8871     |   4.7 | 28.10
Comm    | 0.27508    | 0.31405    | 0.33503    |   2.6 |  4.95
Modify  | 0.053975   | 0.14228    | 0.22919    |  14.4 |  2.24
Output  | 0.024701   | 0.033864   | 0.040552   |   2.2 |  0.53
MPI Sync| 0.13532    | 0.54174    | 1.0549     |  29.3 |  8.53
Other   |            | 0.0002787  |            |       |  0.00

Particle moves    = 7938077390 (7.94B)
Cells touched     = 9837316410 (9.84B)
Particle comms    = 31402792 (31.4M)
Boundary collides = 0 (0K)
Boundary exits    = 22236595 (22.2M)
SurfColl checks   = 165345127 (165M)
SurfColl occurs   = 962132 (0.962M)
Surf reactions    = 0 (0K)
Collide attempts  = 121121218 (121M)
Collide occurs    = 92281340 (92.3M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 3.9068e+07
Particle-moves/step: 7.93808e+06
Cell-touches/particle/step: 1.23926
Particle comm iterations/step: 1
Particle fraction communicated: 0.00395597
Particle fraction colliding with boundary: 0
Particle fraction exiting boundary: 0.00280126
Surface-checks/particle/step: 0.0208294
Surface-collisions/particle/step: 0.000121205
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0152583
Collisions/particle/step: 0.0116251
Reactions/particle/step: 0

Particles: 247380 ave 264343 max 224128 min
Histogram: 4 0 0 7 5 4 0 0 0 12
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
