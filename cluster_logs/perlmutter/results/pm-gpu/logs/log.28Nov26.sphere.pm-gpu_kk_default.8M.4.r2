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
  CPU time = 0.0405448 secs
  create/ghost percent = 64.9944 35.0056

balance_grid        rcb cell
Balance grid migrated 600000 cells
  CPU time = 0.106142 secs
  reassign/sort/migrate/ghost percent = 30.1424 2.87296 27.1456 39.839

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
  CPU time = 0.102138 secs
  read/check/sort/surf2grid/ghost/inout/particle percent = 4.8763 1.0632 4.23686 57.9794 31.8443 32.3084 0.0154007
  surf2grid time = 0.059219 secs
  map/comm1/comm2/comm3/comm4/split percent = 25.209 0.646976 26.2191 2.22976 14.8506 14.8777
surf_collide	    1 diffuse 300.0 1.0
surf_modify         all collide 1

create_particles    air n 0
WARNING: Created unexpected # of particles: 7640826 versus 7640827 (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/create_particles.cpp:445)
Created 7640826 particles
  CPU time = 0.675271 secs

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
  particles (ave,min,max) = 186.218 186.218 186.218
  grid      (ave,min,max) = 39.7289 39.7289 39.7289
  surf      (ave,min,max) = 0.151062 0.151062 0.151062
  modify    (ave,min,max) = 3.05176 3.05176 3.05176
  total     (ave,min,max) = 229.15 229.15 229.15
Step CPU Np Natt Ncoll Nscoll c_max 
       0            0  7640826        0        0        0           11 
     100   0.71236849  7639524     2912     2460      888           98 
     200    1.3452855  7655709     3676     3128      921          102 
     300     1.981485  7721088     3930     3365      961          105 
     400    2.6679694  7805365     4072     3477      932          114 
     500    3.3232019  7865470     4035     3487      962          111 
     600    3.9762016  7895270     4041     3474      942          103 
     700    4.6267766  7908493     4100     3499      923          106 
     800    5.2731943  7913148     4081     3543     1003          106 
     900    5.9253662  7911932     4108     3519      964          102 
    1000    6.5671531  7914297     4081     3483      950          106 
Loop time of 6.56728 on 4 procs for 1000 steps with 7914297 particles
Performance: 152.270 timesteps/s, 1.205 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 4.7461     | 4.7509     | 4.7623     |   0.3 | 72.34
Coll    | 0.23155    | 0.23633    | 0.23932    |   0.6 |  3.60
Sort    | 0.26617    | 0.26799    | 0.2688     |   0.2 |  4.08
Comm    | 0.45083    | 0.46084    | 0.47173    |   1.3 |  7.02
Modify  | 0.55122    | 0.56524    | 0.57906    |   1.4 |  8.61
Output  | 0.18771    | 0.19487    | 0.20452    |   1.5 |  2.97
MPI Sync| 0.065251   | 0.090973   | 0.11043    |   6.1 |  1.39
Other   |            | 0.000133   |            |       |  0.00

Particle moves    = 7831635792 (7.83B)
Cells touched     = 9698658622 (9.7B)
Particle comms    = 3760748 (3.76M)
Boundary collides = 0 (0K)
Boundary exits    = 21968830 (22M)
SurfColl checks   = 158057816 (158M)
SurfColl occurs   = 937890 (0.938M)
Surf reactions    = 0 (0K)
Collide attempts  = 115049464 (115M)
Collide occurs    = 87636711 (87.6M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.98131e+08
Particle-moves/step: 7.83164e+06
Cell-touches/particle/step: 1.2384
Particle comm iterations/step: 1
Particle fraction communicated: 0.0004802
Particle fraction colliding with boundary: 0
Particle fraction exiting boundary: 0.00280514
Surface-checks/particle/step: 0.020182
Surface-collisions/particle/step: 0.000119757
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0146903
Collisions/particle/step: 0.0111901
Reactions/particle/step: 0

Particles: 1.97857e+06 ave 1.97964e+06 max 1.97738e+06 min
Histogram: 1 0 0 0 1 0 1 0 0 1
Cells:      200000 ave 200000 max 200000 min
Histogram: 4 0 0 0 0 0 0 0 0 0
GhostCell: 16320 ave 16320 max 16320 min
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
  particles (ave,min,max) = 204.84 204.84 204.84
  grid      (ave,min,max) = 39.7289 39.7289 39.7289
  surf      (ave,min,max) = 0.151062 0.151062 0.151062
  modify    (ave,min,max) = 3.05176 3.05176 3.05176
  total     (ave,min,max) = 247.771 247.771 247.771
Step CPU Np Natt Ncoll Nscoll c_max 
    1000            0  7914297     4081     3483        0          106 
    1100     0.645756  7916326     3991     3456      924          102 
    1200    1.2896933  7916372     4044     3495      919          103 
    1300    1.9277064  7918739     4059     3509      938          100 
    1400    2.5684885  7916451     4078     3533      960          106 
    1500     3.213642  7916033     4066     3505      979          107 
    1600    3.8527328  7916326     4100     3534      967          102 
    1700    4.4908147  7916152     4062     3490      985          106 
    1800    5.1403922  7917113     4086     3495     1006          105 
    1900    5.7774076  7918624     4086     3517      975          111 
    2000    6.4199564  7918229     4089     3475      915          110 
Loop time of 6.42007 on 4 procs for 1000 steps with 7918229 particles
Performance: 155.761 timesteps/s, 1.233 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 4.7951     | 4.7993     | 4.8032     |   0.1 | 74.75
Coll    | 0.23311    | 0.23938    | 0.24347    |   0.8 |  3.73
Sort    | 0.26367    | 0.26495    | 0.26707    |   0.3 |  4.13
Comm    | 0.3338     | 0.33844    | 0.34053    |   0.5 |  5.27
Modify  | 0.5277     | 0.53476    | 0.54325    |   0.8 |  8.33
Output  | 0.1861     | 0.19651    | 0.2035     |   1.6 |  3.06
MPI Sync| 0.039941   | 0.046622   | 0.055202   |   2.8 |  0.73
Other   |            | 0.0001247  |            |       |  0.00

Particle moves    = 7939122869 (7.94B)
Cells touched     = 9838680312 (9.84B)
Particle comms    = 4063868 (4.06M)
Boundary collides = 0 (0K)
Boundary exits    = 22237025 (22.2M)
SurfColl checks   = 165600509 (166M)
SurfColl occurs   = 960797 (0.961M)
Surf reactions    = 0 (0K)
Collide attempts  = 121148578 (121M)
Collide occurs    = 92298499 (92.3M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 3.09152e+08
Particle-moves/step: 7.93912e+06
Cell-touches/particle/step: 1.23927
Particle comm iterations/step: 1
Particle fraction communicated: 0.000511879
Particle fraction colliding with boundary: 0
Particle fraction exiting boundary: 0.00280094
Surface-checks/particle/step: 0.0208588
Surface-collisions/particle/step: 0.000121021
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0152597
Collisions/particle/step: 0.0116258
Reactions/particle/step: 0

Particles: 1.97956e+06 ave 1.98063e+06 max 1.97869e+06 min
Histogram: 1 0 0 1 1 0 0 0 0 1
Cells:      200000 ave 200000 max 200000 min
Histogram: 4 0 0 0 0 0 0 0 0 0
GhostCell: 16320 ave 16320 max 16320 min
Histogram: 4 0 0 0 0 0 0 0 0 0
EmptyCell: 0 ave 0 max 0 min
Histogram: 4 0 0 0 0 0 0 0 0 0
Surfs:    1200 ave 1200 max 1200 min
Histogram: 4 0 0 0 0 0 0 0 0 0
GhostSurf: 0 ave 0 max 0 min
Histogram: 4 0 0 0 0 0 0 0 0 0
