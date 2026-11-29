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
  CPU time = 0.00857517 secs
  create/ghost percent = 89.6127 10.3873

balance_grid        rcb cell
Balance grid migrated 750000 cells
  CPU time = 0.0405044 secs
  reassign/sort/migrate/ghost percent = 32.6263 0.320859 23.2567 43.7961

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
  CPU time = 0.0395797 secs
  read/check/sort/surf2grid/ghost/inout/particle percent = 10.7704 5.14977 1.7265 47.0246 35.3288 13.5625 0.0993615
  surf2grid time = 0.0186122 secs
  map/comm1/comm2/comm3/comm4/split percent = 43.6732 3.05 25.0788 1.80469 1.73266 11.8525
surf_collide	    1 diffuse 300.0 1.0
surf_modify         all collide 1

create_particles    air n 0
WARNING: Created unexpected # of particles: 7640818 versus 7640827 (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/create_particles.cpp:445)
Created 7640818 particles
  CPU time = 0.176675 secs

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
  particles (ave,min,max) = 49.0373 49.0373 49.0373
  grid      (ave,min,max) = 11.4789 10.7289 11.7289
  surf      (ave,min,max) = 0.151062 0.151062 0.151062
  modify    (ave,min,max) = 0.762939 0.762939 0.762939
  total     (ave,min,max) = 61.4301 60.6801 61.6801
Step CPU Np Natt Ncoll Nscoll c_max 
       0            0  7640818        0        0        0           11 
     100   0.33315804  7640085     2937     2528      906           96 
     200   0.60979962  7656400     3638     3166      924          108 
     300   0.93538288  7721144     3898     3344      891          101 
     400    1.2472971  7801986     4057     3503      950          114 
     500    1.5206519  7862903     4049     3447      948          103 
     600     1.791832  7894048     4018     3490      923          107 
     700     2.064435  7908896     4076     3530      963          106 
     800    2.3300668  7913451     4101     3529     1026          108 
     900    2.6006457  7916004     4068     3494      971          128 
    1000    2.8703319  7915953     4077     3514      961          107 
Loop time of 2.87057 on 16 procs for 1000 steps with 7915953 particles
Performance: 348.363 timesteps/s, 2.758 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 1.2469     | 1.2811     | 1.3315     |   2.4 | 44.63
Coll    | 0.093517   | 0.12372    | 0.21269    |  13.8 |  4.31
Sort    | 0.098544   | 0.10274    | 0.11171    |   1.1 |  3.58
Comm    | 0.56168    | 0.67089    | 0.7409     |   6.0 | 23.37
Modify  | 0.2831     | 0.29404    | 0.30816    |   1.2 | 10.24
Output  | 0.047475   | 0.056799   | 0.064205   |   2.1 |  1.98
MPI Sync| 0.12313    | 0.34117    | 0.4674     |  18.1 | 11.89
Other   |            | 0.000133   |            |       |  0.00

Particle moves    = 7831482858 (7.83B)
Cells touched     = 9698354916 (9.7B)
Particle comms    = 26578982 (26.6M)
Boundary collides = 0 (0K)
Boundary exits    = 21964484 (22M)
SurfColl checks   = 157805220 (158M)
SurfColl occurs   = 937019 (0.937M)
Surf reactions    = 0 (0K)
Collide attempts  = 115004215 (115M)
Collide occurs    = 87598843 (87.6M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 1.70513e+08
Particle-moves/step: 7.83148e+06
Cell-touches/particle/step: 1.23838
Particle comm iterations/step: 1
Particle fraction communicated: 0.00339386
Particle fraction colliding with boundary: 0
Particle fraction exiting boundary: 0.00280464
Surface-checks/particle/step: 0.0201501
Surface-collisions/particle/step: 0.000119648
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0146849
Collisions/particle/step: 0.0111855
Reactions/particle/step: 0

Particles: 494747 ave 509023 max 479780 min
Histogram: 4 0 4 0 0 0 0 4 0 4
Cells:      50000 ave 50000 max 50000 min
Histogram: 16 0 0 0 0 0 0 0 0 0
GhostCell: 8630 ave 11828 max 5432 min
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
  particles (ave,min,max) = 49.0373 49.0373 49.0373
  grid      (ave,min,max) = 11.4789 10.7289 11.7289
  surf      (ave,min,max) = 0.151062 0.151062 0.151062
  modify    (ave,min,max) = 0.762939 0.762939 0.762939
  total     (ave,min,max) = 61.4301 60.6801 61.6801
Step CPU Np Natt Ncoll Nscoll c_max 
    1000            0  7915953     4077     3514        0          107 
    1100   0.26799385  7917261     4172     3634     1009          111 
    1200    0.5411658  7916403     4072     3507      948          108 
    1300   0.80907407  7915543     4081     3532      986          105 
    1400    1.0754238  7915846     4065     3500      946          105 
    1500    1.3389728  7916750     4037     3504      975          108 
    1600    1.6071573  7914980     4107     3535      986          111 
    1700    1.8731519  7917696     4047     3493      880          110 
    1800    2.1384144  7916370     4108     3566      934          111 
    1900    2.4037444  7917479     4100     3540      943          112 
    2000    2.6711066  7914951     4018     3480      984          106 
Loop time of 2.67136 on 16 procs for 1000 steps with 7914951 particles
Performance: 374.342 timesteps/s, 2.963 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 1.2428     | 1.2824     | 1.3249     |   2.4 | 48.01
Coll    | 0.093107   | 0.12569    | 0.21955    |  14.7 |  4.70
Sort    | 0.09684    | 0.10032    | 0.10423    |   0.7 |  3.76
Comm    | 0.49012    | 0.56736    | 0.61467    |   4.3 | 21.24
Modify  | 0.27078    | 0.28397    | 0.30113    |   1.4 | 10.63
Output  | 0.050434   | 0.060122   | 0.068532   |   2.1 |  2.25
MPI Sync| 0.067288   | 0.25132    | 0.34966    |  18.9 |  9.41
Other   |            | 0.0001187  |            |       |  0.00

Particle moves    = 7938668564 (7.94B)
Cells touched     = 9838041324 (9.84B)
Particle comms    = 27316835 (27.3M)
Boundary collides = 0 (0K)
Boundary exits    = 22242827 (22.2M)
SurfColl checks   = 165619806 (166M)
SurfColl occurs   = 962129 (0.962M)
Surf reactions    = 0 (0K)
Collide attempts  = 121148769 (121M)
Collide occurs    = 92280213 (92.3M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 1.85736e+08
Particle-moves/step: 7.93867e+06
Cell-touches/particle/step: 1.23926
Particle comm iterations/step: 1
Particle fraction communicated: 0.00344098
Particle fraction colliding with boundary: 0
Particle fraction exiting boundary: 0.00280183
Surface-checks/particle/step: 0.0208624
Surface-collisions/particle/step: 0.000121195
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0152606
Collisions/particle/step: 0.0116241
Reactions/particle/step: 0

Particles: 494684 ave 508921 max 479844 min
Histogram: 4 0 4 0 0 0 0 4 0 4
Cells:      50000 ave 50000 max 50000 min
Histogram: 16 0 0 0 0 0 0 0 0 0
GhostCell: 8630 ave 11828 max 5432 min
Histogram: 4 0 0 4 0 0 4 0 0 4
EmptyCell: 0 ave 0 max 0 min
Histogram: 16 0 0 0 0 0 0 0 0 0
Surfs:    1200 ave 1200 max 1200 min
Histogram: 16 0 0 0 0 0 0 0 0 0
GhostSurf: 0 ave 0 max 0 min
Histogram: 16 0 0 0 0 0 0 0 0 0
