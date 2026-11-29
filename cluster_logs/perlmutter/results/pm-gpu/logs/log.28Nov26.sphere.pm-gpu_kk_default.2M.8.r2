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
  CPU time = 0.00606036 secs
  create/ghost percent = 90.3543 9.64567

balance_grid        rcb cell
Balance grid migrated 174960 cells
  CPU time = 0.0236414 secs
  reassign/sort/migrate/ghost percent = 36.9279 0.332564 25.4043 37.3352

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
  CPU time = 0.0214645 secs
  read/check/sort/surf2grid/ghost/inout/particle percent = 18.7137 7.48114 2.46642 38.3413 32.9974 9.77849 0.11212
  surf2grid time = 0.00822976 secs
  map/comm1/comm2/comm3/comm4/split percent = 32.6464 6.40409 27.7698 2.74488 2.63203 16.7362
surf_collide	    1 diffuse 300.0 1.0
surf_modify         all collide 1

create_particles    air n 0
Created 1910206 particles
  CPU time = 0.0811991 secs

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
       0            0  1910206        0        0        0           11 
     100   0.23828705  1909836      666      587      224           72 
     200   0.40605017  1914181      848      746      234           81 
     300    0.5924685  1930722      942      836      228           90 
     400   0.76506224  1951750      980      852      249           82 
     500    0.9523026  1967101     1002      881      230           83 
     600    1.1192695  1975730      954      842      232           79 
     700    1.2850883  1978618      970      842      257           80 
     800    1.4484793  1980068      933      822      237           85 
     900    1.6115141  1979477      952      836      219           80 
    1000    1.7802482  1978943      994      857      230           88 
Loop time of 1.78042 on 8 procs for 1000 steps with 1978943 particles
Performance: 561.664 timesteps/s, 1.112 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.66817    | 0.67815    | 0.68996    |   1.1 | 38.09
Coll    | 0.082853   | 0.10946    | 0.13791    |   7.9 |  6.15
Sort    | 0.065998   | 0.069748   | 0.07496    |   1.1 |  3.92
Comm    | 0.46722    | 0.48584    | 0.50996    |   2.0 | 27.29
Modify  | 0.25335    | 0.2581     | 0.2615     |   0.6 | 14.50
Output  | 0.02519    | 0.025869   | 0.026237   |   0.2 |  1.45
MPI Sync| 0.092123   | 0.15314    | 0.21216    |  13.5 |  8.60
Other   |            | 0.000123   |            |       |  0.01

Particle moves    = 1958695841 (1.96B)
Cells touched     = 2250704088 (2.25B)
Particle comms    = 5706757 (5.71M)
Boundary collides = 0 (0K)
Boundary exits    = 5492300 (5.49M)
SurfColl checks   = 84555269 (84.6M)
SurfColl occurs   = 232437 (0.232M)
Surf reactions    = 0 (0K)
Collide attempts  = 28683585 (28.7M)
Collide occurs    = 21872414 (21.9M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 1.37516e+08
Particle-moves/step: 1.9587e+06
Cell-touches/particle/step: 1.14908
Particle comm iterations/step: 1
Particle fraction communicated: 0.00291355
Particle fraction colliding with boundary: 0
Particle fraction exiting boundary: 0.00280406
Surface-checks/particle/step: 0.0431692
Surface-collisions/particle/step: 0.000118669
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0146442
Collisions/particle/step: 0.0111668
Reactions/particle/step: 0

Particles: 247368 ave 249149 max 245416 min
Histogram: 1 3 0 0 0 0 0 0 1 3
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
    1000            0  1978943      994      857        0           88 
    1100   0.16476174  1980157      966      864      225           82 
    1200   0.32866853  1981395      956      841      246           81 
    1300   0.49344784  1981713      957      847      237           82 
    1400   0.65484139  1980269      973      847      257           85 
    1500    0.8179565  1979644      978      855      224           85 
    1600   0.98083889  1980058      964      834      237           79 
    1700    1.1453813  1980115      965      839      231           81 
    1800    1.3063674  1981546      992      881      250           85 
    1900    1.4676426  1981915      970      862      227           80 
    2000    1.6288844  1981041      944      835      210           81 
Loop time of 1.62906 on 8 procs for 1000 steps with 1981041 particles
Performance: 613.852 timesteps/s, 1.216 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.66596    | 0.67082    | 0.677      |   0.5 | 41.18
Coll    | 0.083341   | 0.11101    | 0.13865    |   8.1 |  6.81
Sort    | 0.064488   | 0.066181   | 0.067511   |   0.4 |  4.06
Comm    | 0.3972     | 0.41079    | 0.42408    |   1.7 | 25.22
Modify  | 0.23702    | 0.24122    | 0.24528    |   0.6 | 14.81
Output  | 0.023755   | 0.024469   | 0.025117   |   0.3 |  1.50
MPI Sync| 0.054381   | 0.10445    | 0.15153    |  13.7 |  6.41
Other   |            | 0.0001163  |            |       |  0.01

Particle moves    = 1986168701 (1.99B)
Cells touched     = 2283493815 (2.28B)
Particle comms    = 5812908 (5.81M)
Boundary collides = 0 (0K)
Boundary exits    = 5559338 (5.56M)
SurfColl checks   = 88963572 (89M)
SurfColl occurs   = 239239 (0.239M)
Surf reactions    = 0 (0K)
Collide attempts  = 30246965 (30.2M)
Collide occurs    = 23077699 (23.1M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 1.52402e+08
Particle-moves/step: 1.98617e+06
Cell-touches/particle/step: 1.1497
Particle comm iterations/step: 1
Particle fraction communicated: 0.00292669
Particle fraction colliding with boundary: 0
Particle fraction exiting boundary: 0.00279903
Surface-checks/particle/step: 0.0447915
Surface-collisions/particle/step: 0.000120453
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0152288
Collisions/particle/step: 0.0116192
Reactions/particle/step: 0

Particles: 247630 ave 249792 max 245755 min
Histogram: 4 0 0 0 0 0 0 0 3 1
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
