SPARTA (24 Sep 2025)
Running on 1024 MPI task(s)
# SPARTA bench/in.collide, unchanged except: the seed and the timed (last) run's length are
# index variables with the original values as defaults (-v seed N, -v steps N), as SPARTA's
# own *.gpu.steps decks parametrise the run length.  `-v reorder N` sets global particle/reorder
# (default 0: off, SPARTA's default).  `-v statsevery N` sets the stats period (default: the
# deck's).  GPU runs use SPARTA's own GPU protocol (bench/in.*.gpu.steps of sparta.github.io:
# stats 100, particle/reorder 10 for collide and sphere) -- see bench/matrix.py GPU_PROTOCOL.
# advect particles via VSS collisional flow on a uniform grid
# particles reflect off global box boundaries

variable            x index 10
variable            y index 10
variable            z index 10

variable            lx equal $x*1.0e-5
variable            lx equal 50*1.0e-5
variable            ly equal $y*1.0e-5
variable            ly equal 80*1.0e-5
variable            lz equal $z*1.0e-5
variable            lz equal 100*1.0e-5

variable            n equal 10*$x*$y*$z
variable            n equal 10*50*$y*$z
variable            n equal 10*50*80*$z
variable            n equal 10*50*80*100

variable            seed index 12345
variable            steps index 100
seed                ${seed}
seed                12347
variable            reorder index 0
global              particle/reorder ${reorder}
global              particle/reorder 0
dimension   	    3
global              gridcut 1.0e-5

boundary	    rr rr rr

create_box  	    0 ${lx} 0 ${ly} 0 ${lz}
create_box  	    0 0.0005 0 ${ly} 0 ${lz}
create_box  	    0 0.0005 0 0.0008 0 ${lz}
create_box  	    0 0.0005 0 0.0008 0 0.001
Created orthogonal box = (0 0 0) to (0.0005 0.0008 0.001)
create_grid 	    $x $y $z
create_grid 	    50 $y $z
create_grid 	    50 80 $z
create_grid 	    50 80 100
WARNING: Could not acquire nearby ghost cells b/c grid partition is not clumped (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/grid.cpp:486)
Created 400000 child grid cells
  CPU time = 0.0102488 secs
  create/ghost percent = 53.0161 46.9839

balance_grid        rcb part
Balance grid migrated 399757 cells
  CPU time = 0.0956377 secs
  reassign/sort/migrate/ghost percent = 62.1378 0.0581653 23.4421 14.3619

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

collide		    vss air ar.vss

create_particles    air n $n
create_particles    air n 4000000
Created 4000000 particles
  CPU time = 0.0069007 secs

variable            statsevery index 10
stats		    ${statsevery}
stats		    10
compute             temp temp
stats_style	    step cpu np nattempt ncoll c_temp

# first equilibrate with large timestep to unsort particles
# then benchmark with normal timestep

timestep 	    7.00E-8
run                 30
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 1.5625 1.5625 1.5625
  grid      (ave,min,max) = 1.51379 1.51379 1.51379
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 3.07629 3.07629 3.07629
Step CPU Np Natt Ncoll c_temp 
       0            0  4000000        0        0    273.11416 
      10   0.04933169  4000000  3852514  2818471    273.11416 
      20  0.088136137  4000000  3960281  2825069    273.11416 
      30   0.12523097  4000000  4013513  2824948    273.11416 
Loop time of 0.125318 on 1024 procs for 30 steps with 4000000 particles
Performance: 239.390 timesteps/s, 957.562 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.021203   | 0.024182   | 0.027808   |   0.6 | 19.30
Coll    | 0.021158   | 0.024297   | 0.0294     |   0.7 | 19.39
Sort    | 0.0014146  | 0.0032377  | 0.0038742  |   0.4 |  2.58
Comm    | 0.037121   | 0.052553   | 0.057883   |   1.5 | 41.94
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.0004773  | 0.0011755  | 0.0013747  |   0.2 |  0.94
MPI Sync| 0.012062   | 0.01987    | 0.036425   |   2.7 | 15.86
Other   |            | 3.917e-06  |            |       |  0.00

Particle moves    = 120000000 (120M)
Cells touched     = 609856689 (610M)
Particle comms    = 54965914 (55M)
Boundary collides = 6789476 (6.79M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 116194308 (116M)
Collide occurs    = 84361676 (84.4M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 935119
Particle-moves/step: 4e+06
Cell-touches/particle/step: 5.08214
Particle comm iterations/step: 3.36667
Particle fraction communicated: 0.458049
Particle fraction colliding with boundary: 0.056579
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.968286
Collisions/particle/step: 0.703014
Reactions/particle/step: 0

Particles: 3906.25 ave 4167 max 3684 min
Histogram: 2 21 90 227 294 242 118 24 4 2
Cells:      390.625 ave 391 max 390 min
Histogram: 384 0 0 0 0 0 0 0 0 640
GhostCell: 615.883 ave 1010 max 313 min
Histogram: 13 29 192 338 42 251 77 64 9 9
EmptyCell: 0 ave 0 max 0 min
Histogram: 1024 0 0 0 0 0 0 0 0 0
timestep 	    7.00E-9
run                 ${steps}
run                 100
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 1.5625 1.5625 1.5625
  grid      (ave,min,max) = 1.51379 1.51379 1.51379
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 3.07629 3.07629 3.07629
Step CPU Np Natt Ncoll c_temp 
      30            0  4000000  4013513  2824948    273.11416 
      40  0.007761036  4000000   361166   282002    273.11416 
      50  0.015444091  4000000   366916   282227    273.11416 
      60  0.023151994  4000000   371993   282260    273.11416 
      70  0.030867361  4000000   375653   282097    273.11416 
      80  0.056664348  4000000   378801   282625    273.11416 
      90  0.084190038  4000000   381613   282723    273.11416 
     100  0.092360174  4000000   383739   282354    273.11416 
     110   0.10019833  4000000   385739   282827    273.11416 
     120   0.10855017  4000000   387642   282467    273.11416 
     130   0.11671623  4000000   389634   282675    273.11416 
Loop time of 0.116817 on 1024 procs for 100 steps with 4000000 particles
Performance: 856.039 timesteps/s, 3.424 Gparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.015409   | 0.016881   | 0.019027   |   0.3 | 14.45
Coll    | 0.0090845  | 0.010642   | 0.014716   |   1.0 |  9.11
Sort    | 0.0015379  | 0.0068586  | 0.02578    |   1.9 |  5.87
Comm    | 0.044905   | 0.05195    | 0.058536   |   0.9 | 44.47
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.0020665  | 0.002646   | 0.0037508  |   0.4 |  2.27
MPI Sync| 0.0088056  | 0.027829   | 0.036731   |   1.3 | 23.82
Other   |            | 1.009e-05  |            |       |  0.01

Particle moves    = 400000000 (400M)
Cells touched     = 557573129 (558M)
Particle comms    = 26386991 (26.4M)
Boundary collides = 2264911 (2.26M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 37473221 (37.5M)
Collide occurs    = 28070847 (28.1M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 3.3439e+06
Particle-moves/step: 4e+06
Cell-touches/particle/step: 1.39393
Particle comm iterations/step: 1
Particle fraction communicated: 0.0659675
Particle fraction colliding with boundary: 0.00566228
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0936831
Collisions/particle/step: 0.0701771
Reactions/particle/step: 0

Particles: 3906.25 ave 4121 max 3713 min
Histogram: 8 25 79 203 282 238 121 42 18 8
Cells:      390.625 ave 391 max 390 min
Histogram: 384 0 0 0 0 0 0 0 0 640
GhostCell: 615.883 ave 1010 max 313 min
Histogram: 13 29 192 338 42 251 77 64 9 9
EmptyCell: 0 ave 0 max 0 min
Histogram: 1024 0 0 0 0 0 0 0 0 0
