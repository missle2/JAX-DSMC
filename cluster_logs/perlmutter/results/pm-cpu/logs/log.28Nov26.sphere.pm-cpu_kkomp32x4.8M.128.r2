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
  CPU time = 0.00177492 secs
  create/ghost percent = 69.2777 30.7223

balance_grid        rcb cell
Balance grid migrated 793700 cells
  CPU time = 0.0309124 secs
  reassign/sort/migrate/ghost percent = 47.5433 0.853868 26.7034 24.8994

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
  CPU time = 0.0440892 secs
  read/check/sort/surf2grid/ghost/inout/particle percent = 47.1107 7.2826 0.687191 32.0482 12.8713 6.42466 0.0261334
  surf2grid time = 0.0141298 secs
  map/comm1/comm2/comm3/comm4/split percent = 51.9287 4.46008 9.06696 1.32623 7.40958 14.0267
surf_collide	    1 diffuse 300.0 1.0
surf_modify         all collide 1

create_particles    air n 0
WARNING: Created unexpected # of particles: 7640821 versus 7640827 (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/create_particles.cpp:445)
Created 7640821 particles
  CPU time = 0.0127313 secs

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
  particles (ave,min,max) = 6.25 6.25 6.25
  grid      (ave,min,max) = 2.51599 1.66638 2.60388
  surf      (ave,min,max) = 0.151062 0.151062 0.151062
  modify    (ave,min,max) = 0.0953674 0.0953674 0.0953674
  total     (ave,min,max) = 9.01242 8.16281 9.10031
Step CPU Np Natt Ncoll Nscoll c_max 
       0            0  7640821        0        0        0           11 
     100   0.18918375  7640731     2952     2521      963           94 
     200   0.34062571  7657373     3738     3200      920          112 
     300   0.60803061  7720952     3924     3396      952          112 
     400   0.75522846  7803247     4006     3426      949          105 
     500   0.91107622  7863632     4093     3509      981          115 
     600    1.0620812  7895333     4095     3537      956          105 
     700    1.2364108  7908857     4035     3460      936          103 
     800    1.3960909  7913970     4065     3499      979          110 
     900    1.5526017  7915823     4086     3519      908          114 
    1000    1.7076187  7914813     4084     3537      948           97 
Loop time of 1.70768 on 128 procs for 1000 steps with 7914813 particles
Performance: 585.589 timesteps/s, 4.635 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.50079    | 0.52813    | 0.62292    |   2.3 | 30.93
Coll    | 0.080156   | 0.089646   | 0.23706    |   6.1 |  5.25
Sort    | 0.29121    | 0.3172     | 0.35429    |   2.0 | 18.58
Comm    | 0.19138    | 0.2544     | 0.28139    |   3.1 | 14.90
Modify  | 0.11014    | 0.14089    | 0.20605    |   5.3 |  8.25
Output  | 0.0048018  | 0.00612    | 0.0072241  |   0.6 |  0.36
MPI Sync| 0.099492   | 0.37101    | 0.43648    |   6.9 | 21.73
Other   |            | 0.0002789  |            |       |  0.02

Particle moves    = 7831861181 (7.83B)
Cells touched     = 9698969271 (9.7B)
Particle comms    = 124673483 (125M)
Boundary collides = 0 (0K)
Boundary exits    = 21967096 (22M)
SurfColl checks   = 158187968 (158M)
SurfColl occurs   = 938926 (0.939M)
Surf reactions    = 0 (0K)
Collide attempts  = 115049280 (115M)
Collide occurs    = 87634999 (87.6M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 3.58301e+07
Particle-moves/step: 7.83186e+06
Cell-touches/particle/step: 1.2384
Particle comm iterations/step: 1
Particle fraction communicated: 0.0159188
Particle fraction colliding with boundary: 0
Particle fraction exiting boundary: 0.00280484
Surface-checks/particle/step: 0.020198
Surface-collisions/particle/step: 0.000119885
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0146899
Collisions/particle/step: 0.0111895
Reactions/particle/step: 0

Particles: 61834.5 ave 62778 max 60945 min
Histogram: 1 2 10 24 35 31 19 3 0 3
Cells:      6250 ave 8156 max 4553 min
Histogram: 4 6 6 15 26 61 4 2 0 4
GhostCell: 3350.42 ave 5888 max 1279 min
Histogram: 2 9 15 29 25 17 19 9 1 2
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
  particles (ave,min,max) = 6.46973 6.25 7.8125
  grid      (ave,min,max) = 2.61951 2.60388 3.10388
  surf      (ave,min,max) = 0.151062 0.151062 0.151062
  modify    (ave,min,max) = 0.0953674 0.0694733 0.124451
  total     (ave,min,max) = 9.33566 9.07442 10.671
Step CPU Np Natt Ncoll Nscoll c_max 
    1000            0  7914813     4084     3537        0           97 
    1100    0.1564403  7915713     4051     3523      978          117 
    1200   0.31387423  7916968     4102     3523      995          111 
    1300   0.47085685  7916566     4122     3541      977          106 
    1400    0.6277753  7915805     4116     3570      924          113 
    1500   0.80600171  7916697     4137     3594      954          103 
    1600    0.9773205  7915577     4138     3528      997          107 
    1700    1.1347494  7915521     4089     3532      958          113 
    1800     1.291118  7915494     4034     3492      987          109 
    1900    1.4480929  7916776     4069     3489      915          103 
    2000    1.6048836  7914247     4074     3531      978          111 
Loop time of 1.60495 on 128 procs for 1000 steps with 7914247 particles
Performance: 623.074 timesteps/s, 4.931 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.49933    | 0.52877    | 0.65505    |   3.4 | 32.95
Coll    | 0.079965   | 0.094241   | 0.31708    |  10.8 |  5.87
Sort    | 0.29193    | 0.33384    | 0.35706    |   2.0 | 20.80
Comm    | 0.15043    | 0.21293    | 0.24674    |   3.5 | 13.27
Modify  | 0.0097832  | 0.041736   | 0.12036    |  12.7 |  2.60
Output  | 0.003486   | 0.0047756  | 0.0057949  |   0.8 |  0.30
MPI Sync| 0.035267   | 0.38854    | 0.4708     |  10.2 | 24.21
Other   |            | 0.0001063  |            |       |  0.01

Particle moves    = 7938294127 (7.94B)
Cells touched     = 9837684444 (9.84B)
Particle comms    = 119226369 (119M)
Boundary collides = 0 (0K)
Boundary exits    = 22240418 (22.2M)
SurfColl checks   = 165476167 (165M)
SurfColl occurs   = 961359 (0.961M)
Surf reactions    = 0 (0K)
Collide attempts  = 121135498 (121M)
Collide occurs    = 92281404 (92.3M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 3.86417e+07
Particle-moves/step: 7.93829e+06
Cell-touches/particle/step: 1.23927
Particle comm iterations/step: 1
Particle fraction communicated: 0.0150191
Particle fraction colliding with boundary: 0
Particle fraction exiting boundary: 0.00280166
Surface-checks/particle/step: 0.0208453
Surface-collisions/particle/step: 0.000121104
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0152596
Collisions/particle/step: 0.0116248
Reactions/particle/step: 0

Particles: 61830.1 ave 62600 max 61120 min
Histogram: 4 6 11 20 30 25 16 10 2 4
Cells:      6250 ave 8156 max 4553 min
Histogram: 4 6 6 15 26 61 4 2 0 4
GhostCell: 3350.42 ave 5888 max 1279 min
Histogram: 2 9 15 29 25 17 19 9 1 2
EmptyCell: 0 ave 0 max 0 min
Histogram: 128 0 0 0 0 0 0 0 0 0
Surfs:    1200 ave 1200 max 1200 min
Histogram: 128 0 0 0 0 0 0 0 0 0
GhostSurf: 0 ave 0 max 0 min
Histogram: 128 0 0 0 0 0 0 0 0 0
