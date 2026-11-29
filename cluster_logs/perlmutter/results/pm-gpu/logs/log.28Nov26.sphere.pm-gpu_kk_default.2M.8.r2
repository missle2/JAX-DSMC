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
variable            n equal 10*50*$y*$z
variable            n equal 10*50*50*$z
variable            n equal 10*50*50*80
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
global              fnum 3.665e+15
timestep 	    1.E-5
global              gridcut 0.1
global              surfmax 300

boundary	    o o o
create_box          -5.0 5.0 -5.0 5.0 -5.0 5.0
Created orthogonal box = (-5 -5 -5) to (5 5 5)
create_grid         $x $y $z
create_grid         50 $y $z
create_grid         50 50 $z
create_grid         50 50 80
WARNING: Could not acquire nearby ghost cells b/c grid partition is not clumped (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/grid.cpp:486)
Created 200000 child grid cells
  CPU time = 0.00594668 secs
  create/ghost percent = 89.4828 10.5172

balance_grid        rcb cell
Balance grid migrated 174960 cells
  CPU time = 0.0218395 secs
  reassign/sort/migrate/ghost percent = 36.6834 0.317196 26.3443 36.655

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
  640 0 = cells overlapping surfs, overlap cells with unmarked corner pts
  80 tiny edges removed
  198824 536 640 = cells outside/inside/overlapping surfs
  640 = surf cells with 1,2,etc splits
  995.862 995.862 = cell-wise and global flow volume
  CPU time = 0.0232513 secs
  read/check/sort/surf2grid/ghost/inout/particle percent = 18.5386 6.67543 11.583 33.5483 29.6547 9.18199 0.0911389
  surf2grid time = 0.00780043 secs
  map/comm1/comm2/comm3/comm4/split percent = 31.329 7.34396 27.5443 3.04946 2.60143 16.6713
surf_collide	    1 diffuse 300.0 1.0
surf_modify         all collide 1

create_particles    air n 0
WARNING: Created unexpected # of particles: 1910205 versus 1910206 (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/create_particles.cpp:445)
Created 1910205 particles
  CPU time = 0.100105 secs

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
       0            0  1910205        0        0        0           11 
     100   0.21289159  1910002      671      589      205           72 
     200   0.38773256  1914465      864      750      255           78 
     300   0.55333695  1930760      965      844      229           79 
     400   0.78530153  1951470      966      844      249           80 
     500   0.95051644  1967563      988      873      254           74 
     600    1.1526331  1975086      964      842      233           81 
     700    1.3184042  1979345      988      866      241           77 
     800    1.4826363  1979120      950      828      237           84 
     900    1.6469851  1979880      987      860      233           81 
    1000    1.8101872  1979373     1007      878      240           91 
Loop time of 1.81036 on 8 procs for 1000 steps with 1979373 particles
Performance: 552.378 timesteps/s, 1.093 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.67044    | 0.68072    | 0.69626    |   1.2 | 37.60
Coll    | 0.082701   | 0.11035    | 0.13837    |   8.1 |  6.10
Sort    | 0.067756   | 0.06992    | 0.075066   |   0.8 |  3.86
Comm    | 0.49198    | 0.50357    | 0.52695    |   1.8 | 27.82
Modify  | 0.25075    | 0.25747    | 0.26266    |   0.7 | 14.22
Output  | 0.025756   | 0.027324   | 0.028338   |   0.6 |  1.51
MPI Sync| 0.096974   | 0.16088    | 0.21724    |  11.9 |  8.89
Other   |            | 0.0001269  |            |       |  0.01

Particle moves    = 1958836299 (1.96B)
Cells touched     = 2250857304 (2.25B)
Particle comms    = 5708286 (5.71M)
Boundary collides = 0 (0K)
Boundary exits    = 5491793 (5.49M)
SurfColl checks   = 84456448 (84.5M)
SurfColl occurs   = 233112 (0.233M)
Surf reactions    = 0 (0K)
Collide attempts  = 28702017 (28.7M)
Collide occurs    = 21888113 (21.9M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 1.35252e+08
Particle-moves/step: 1.95884e+06
Cell-touches/particle/step: 1.14908
Particle comm iterations/step: 1
Particle fraction communicated: 0.00291412
Particle fraction colliding with boundary: 0
Particle fraction exiting boundary: 0.0028036
Surface-checks/particle/step: 0.0431156
Surface-collisions/particle/step: 0.000119005
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0146526
Collisions/particle/step: 0.011174
Reactions/particle/step: 0

Particles: 247422 ave 249225 max 245201 min
Histogram: 1 2 0 1 0 0 0 0 1 3
Cells:      25000 ave 25000 max 25000 min
Histogram: 8 0 0 0 0 0 0 0 0 0
GhostCell: 2716 ave 2716 max 2716 min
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
  particles (ave,min,max) = 25.164 25.164 25.164
  grid      (ave,min,max) = 6.22888 6.22888 6.22888
  surf      (ave,min,max) = 0.151062 0.151062 0.151062
  modify    (ave,min,max) = 0.38147 0.38147 0.38147
  total     (ave,min,max) = 31.9254 31.9254 31.9254
Step CPU Np Natt Ncoll Nscoll c_max 
    1000            0  1979373     1007      878        0           91 
    1100   0.16603945  1981180      946      837      242           79 
    1200   0.33005576  1981269      974      840      233           84 
    1300   0.49174884  1982237      943      835      220           73 
    1400   0.65585833  1979974      959      845      232           78 
    1500    0.8189954  1979599      973      856      219           82 
    1600   0.98198733  1979603      927      825      234           81 
    1700    1.1445061  1979796      968      853      246           82 
    1800     1.309751  1980867      980      852      232           83 
    1900    1.4722341  1980986      950      833      231           85 
    2000    1.6340423  1980666      972      845      240           83 
Loop time of 1.63422 on 8 procs for 1000 steps with 1980666 particles
Performance: 611.911 timesteps/s, 1.212 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.66719    | 0.67222    | 0.68261    |   0.6 | 41.13
Coll    | 0.083374   | 0.11177    | 0.14067    |   8.3 |  6.84
Sort    | 0.066206   | 0.066946   | 0.067761   |   0.2 |  4.10
Comm    | 0.39724    | 0.41006    | 0.42318    |   1.7 | 25.09
Modify  | 0.23515    | 0.24085    | 0.24561    |   0.9 | 14.74
Output  | 0.025263   | 0.026461   | 0.027574   |   0.5 |  1.62
MPI Sync| 0.05083    | 0.1058     | 0.15647    |  14.3 |  6.47
Other   |            | 0.0001169  |            |       |  0.01

Particle moves    = 1986062156 (1.99B)
Cells touched     = 2283358885 (2.28B)
Particle comms    = 5811252 (5.81M)
Boundary collides = 0 (0K)
Boundary exits    = 5559541 (5.56M)
SurfColl checks   = 88462638 (88.5M)
SurfColl occurs   = 237604 (0.238M)
Surf reactions    = 0 (0K)
Collide attempts  = 30235568 (30.2M)
Collide occurs    = 23064337 (23.1M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 1.51912e+08
Particle-moves/step: 1.98606e+06
Cell-touches/particle/step: 1.14969
Particle comm iterations/step: 1
Particle fraction communicated: 0.00292602
Particle fraction colliding with boundary: 0
Particle fraction exiting boundary: 0.00279928
Surface-checks/particle/step: 0.0445417
Surface-collisions/particle/step: 0.000119636
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0152239
Collisions/particle/step: 0.0116131
Reactions/particle/step: 0

Particles: 247583 ave 249828 max 245696 min
Histogram: 4 0 0 0 0 0 0 1 1 2
Cells:      25000 ave 25000 max 25000 min
Histogram: 8 0 0 0 0 0 0 0 0 0
GhostCell: 2716 ave 2716 max 2716 min
Histogram: 8 0 0 0 0 0 0 0 0 0
EmptyCell: 0 ave 0 max 0 min
Histogram: 8 0 0 0 0 0 0 0 0 0
Surfs:    1200 ave 1200 max 1200 min
Histogram: 8 0 0 0 0 0 0 0 0 0
GhostSurf: 0 ave 0 max 0 min
Histogram: 8 0 0 0 0 0 0 0 0 0
