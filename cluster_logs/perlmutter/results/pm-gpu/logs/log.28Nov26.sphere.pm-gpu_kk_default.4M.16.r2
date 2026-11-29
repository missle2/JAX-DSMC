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
variable            n equal 10*50*$y*$z
variable            n equal 10*50*80*$z
variable            n equal 10*50*80*100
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
global              fnum 1.8325e+15
timestep 	    1.E-5
global              gridcut 0.1
global              surfmax 300

boundary	    o o o
create_box          -5.0 5.0 -5.0 5.0 -5.0 5.0
Created orthogonal box = (-5 -5 -5) to (5 5 5)
create_grid         $x $y $z
create_grid         50 $y $z
create_grid         50 80 $z
create_grid         50 80 100
WARNING: Could not acquire nearby ghost cells b/c grid partition is not clumped (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/grid.cpp:486)
Created 400000 child grid cells
  CPU time = 0.00515895 secs
  create/ghost percent = 86.6264 13.3736

balance_grid        rcb cell
Balance grid migrated 375000 cells
  CPU time = 0.0264191 secs
  reassign/sort/migrate/ghost percent = 37.9481 0.310984 23.2362 38.5047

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
  1040 0 = cells overlapping surfs, overlap cells with unmarked corner pts
  160 tiny edges removed
  397784 1176 1040 = cells outside/inside/overlapping surfs
  1040 = surf cells with 1,2,etc splits
  995.862 995.862 = cell-wise and global flow volume
  CPU time = 0.0254151 secs
  read/check/sort/surf2grid/ghost/inout/particle percent = 17.1946 8.41266 1.79446 41.1872 31.4111 12.4969 0.160413
  surf2grid time = 0.0104677 secs
  map/comm1/comm2/comm3/comm4/split percent = 40.0991 5.19122 19.3218 2.6369 2.71664 17.1351
surf_collide	    1 diffuse 300.0 1.0
surf_modify         all collide 1

create_particles    air n 0
WARNING: Created unexpected # of particles: 3820410 versus 3820413 (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/create_particles.cpp:445)
Created 3820410 particles
  CPU time = 0.102146 secs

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
       0            0  3820410        0        0        0           11 
     100   0.28756371  3820643     1379     1209      483           74 
     200   0.49245768  3829204     1702     1476      462           83 
     300   0.75072522  3861458     1839     1623      450           77 
     400   0.94941274  3902415     1923     1695      523           82 
     500    1.1722566  3932498     1947     1726      468           92 
     600      1.36709  3948758     1957     1707      465           79 
     700    1.5530976  3954157     1895     1684      479           87 
     800    1.7405182  3956753     1884     1637      429           85 
     900    1.9211506  3958750     1952     1721      486           81 
    1000    2.1008493  3958140     2011     1768      506           87 
Loop time of 2.10108 on 16 procs for 1000 steps with 3958140 particles
Performance: 475.945 timesteps/s, 1.884 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.66305    | 0.67894    | 0.70746    |   2.1 | 32.31
Coll    | 0.079196   | 0.096955   | 0.14239    |   8.3 |  4.61
Sort    | 0.065679   | 0.069622   | 0.082877   |   1.6 |  3.31
Comm    | 0.52605    | 0.62844    | 0.70096    |   6.1 | 29.91
Modify  | 0.25166    | 0.26063    | 0.27274    |   1.2 | 12.40
Output  | 0.025418   | 0.027763   | 0.0297     |   0.8 |  1.32
MPI Sync| 0.20441    | 0.3386     | 0.44482    |  13.6 | 16.12
Other   |            | 0.0001357  |            |       |  0.01

Particle moves    = 3916443945 (3.92B)
Cells touched     = 4545708103 (4.55B)
Particle comms    = 13291617 (13.3M)
Boundary collides = 0 (0K)
Boundary exits    = 10981847 (11M)
SurfColl checks   = 112540348 (113M)
SurfColl occurs   = 462148 (0.462M)
Surf reactions    = 0 (0K)
Collide attempts  = 57366033 (57.4M)
Collide occurs    = 43737648 (43.7M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 1.16501e+08
Particle-moves/step: 3.91644e+06
Cell-touches/particle/step: 1.16067
Particle comm iterations/step: 1
Particle fraction communicated: 0.0033938
Particle fraction colliding with boundary: 0
Particle fraction exiting boundary: 0.00280404
Surface-checks/particle/step: 0.0287353
Surface-collisions/particle/step: 0.000118002
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0146475
Collisions/particle/step: 0.0111677
Reactions/particle/step: 0

Particles: 247384 ave 254699 max 239508 min
Histogram: 4 0 2 2 0 0 0 3 1 4
Cells:      25000 ave 25000 max 25000 min
Histogram: 16 0 0 0 0 0 0 0 0 0
GhostCell: 4315 ave 5914 max 2716 min
Histogram: 4 0 0 4 0 0 4 0 0 4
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
  particles (ave,min,max) = 25.164 25.164 25.164
  grid      (ave,min,max) = 6.22888 6.22888 6.22888
  surf      (ave,min,max) = 0.151062 0.151062 0.151062
  modify    (ave,min,max) = 0.38147 0.38147 0.38147
  total     (ave,min,max) = 31.9254 31.9254 31.9254
Step CPU Np Natt Ncoll Nscoll c_max 
    1000            0  3958140     2011     1768        0           87 
    1100   0.17987732  3959257     1966     1762      466           91 
    1200   0.35963143  3958197     1952     1701      525           85 
    1300   0.53920544  3958301     1998     1739      435           86 
    1400   0.71747687  3957677     1925     1691      494           86 
    1500    0.8945643  3958086     1946     1737      473           87 
    1600    1.0722454  3958923     1976     1731      468           86 
    1700    1.2526586  3961080     1925     1697      455           76 
    1800    1.4308331  3960503     1929     1695      514           83 
    1900    1.6094478  3959664     1938     1723      499           83 
    2000      1.79016  3958676     1925     1694      497           85 
Loop time of 1.79039 on 16 procs for 1000 steps with 3958676 particles
Performance: 558.536 timesteps/s, 2.211 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.64798    | 0.67175    | 0.69604    |   2.0 | 37.52
Coll    | 0.078787   | 0.097836   | 0.14635    |   8.7 |  5.46
Sort    | 0.064482   | 0.067519   | 0.070458   |   0.8 |  3.77
Comm    | 0.44535    | 0.50369    | 0.54185    |   3.7 | 28.13
Modify  | 0.23438    | 0.24022    | 0.2475     |   0.8 | 13.42
Output  | 0.024473   | 0.026376   | 0.027976   |   0.7 |  1.47
MPI Sync| 0.072322   | 0.18287    | 0.25175    |  14.2 | 10.21
Other   |            | 0.0001248  |            |       |  0.01

Particle moves    = 3970353869 (3.97B)
Cells touched     = 4613088728 (4.61B)
Particle comms    = 13662292 (13.7M)
Boundary collides = 0 (0K)
Boundary exits    = 11120821 (11.1M)
SurfColl checks   = 118231619 (118M)
SurfColl occurs   = 473860 (0.474M)
Surf reactions    = 0 (0K)
Collide attempts  = 60441233 (60.4M)
Collide occurs    = 46096020 (46.1M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 1.38599e+08
Particle-moves/step: 3.97035e+06
Cell-touches/particle/step: 1.16188
Particle comm iterations/step: 1
Particle fraction communicated: 0.00344108
Particle fraction colliding with boundary: 0
Particle fraction exiting boundary: 0.00280096
Surface-checks/particle/step: 0.0297786
Surface-collisions/particle/step: 0.00011935
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0152231
Collisions/particle/step: 0.0116101
Reactions/particle/step: 0

Particles: 247417 ave 254415 max 239589 min
Histogram: 4 0 2 2 0 0 0 2 2 4
Cells:      25000 ave 25000 max 25000 min
Histogram: 16 0 0 0 0 0 0 0 0 0
GhostCell: 4315 ave 5914 max 2716 min
Histogram: 4 0 0 4 0 0 4 0 0 4
EmptyCell: 0 ave 0 max 0 min
Histogram: 16 0 0 0 0 0 0 0 0 0
Surfs:    1200 ave 1200 max 1200 min
Histogram: 16 0 0 0 0 0 0 0 0 0
GhostSurf: 0 ave 0 max 0 min
Histogram: 16 0 0 0 0 0 0 0 0 0
