SPARTA (24 Sep 2025)
Running on 256 MPI task(s)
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
variable            lx equal 100*1.0e-5
variable            ly equal $y*1.0e-5
variable            ly equal 125*1.0e-5
variable            lz equal $z*1.0e-5
variable            lz equal 128*1.0e-5

variable            n equal 10*$x*$y*$z
variable            n equal 10*100*$y*$z
variable            n equal 10*100*125*$z
variable            n equal 10*100*125*128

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
create_box  	    0 0.001 0 ${ly} 0 ${lz}
create_box  	    0 0.001 0 0.00125 0 ${lz}
create_box  	    0 0.001 0 0.00125 0 0.00128
Created orthogonal box = (0 0 0) to (0.001 0.00125 0.00128)
create_grid 	    $x $y $z
create_grid 	    100 $y $z
create_grid 	    100 125 $z
create_grid 	    100 125 128
WARNING: Could not acquire nearby ghost cells b/c grid partition is not clumped (/pscratch/sd/a/aajain/sparta-scaling/src/sparta/src/grid.cpp:486)
Created 1600000 child grid cells
  CPU time = 0.0108252 secs
  create/ghost percent = 56.3873 43.6127

balance_grid        rcb part
Balance grid migrated 1593866 cells
  CPU time = 0.0854375 secs
  reassign/sort/migrate/ghost percent = 46.7594 0.625669 29.9219 22.693

species		    ar.species Ar
mixture		    air Ar vstream 0.0 0.0 0.0 temp 273.15

global              nrho 7.07043E22
global              fnum 7.07043E6

collide		    vss air ar.vss

create_particles    air n $n
create_particles    air n 16000000
Created 16000000 particles
  CPU time = 0.0254218 secs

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
  particles (ave,min,max) = 6.25 6.25 6.25
  grid      (ave,min,max) = 2.32678 1.51379 2.45129
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 8.57678 7.76379 8.70129
Step CPU Np Natt Ncoll c_temp 
       0            0 16000000        0        0    273.15567 
      10   0.56061453 16000000 15411793 11272102    273.15567 
      20    1.1066206 16000000 15830619 11292027    273.15567 
      30    1.6809642 16000000 16053219 11299488    273.15567 
Loop time of 1.68102 on 256 procs for 30 steps with 16000000 particles
Performance: 17.846 timesteps/s, 285.541 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.44763    | 0.47354    | 0.50428    |   1.6 | 28.17
Coll    | 0.49939    | 0.51161    | 0.52812    |   0.7 | 30.43
Sort    | 0.1293     | 0.13534    | 0.14095    |   0.5 |  8.05
Comm    | 0.36232    | 0.42521    | 0.44936    |   2.1 | 25.29
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.010924   | 0.021599   | 0.024155   |   1.1 |  1.28
MPI Sync| 0.072539   | 0.11371    | 0.17626    |   5.7 |  6.76
Other   |            | 1.876e-05  |            |       |  0.00

Particle moves    = 480000000 (480M)
Cells touched     = 2408905011 (2.41B)
Particle comms    = 87904781 (87.9M)
Boundary collides = 16502440 (16.5M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 464764449 (465M)
Collide occurs    = 337443484 (337M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 1.1154e+06
Particle-moves/step: 1.6e+07
Cell-touches/particle/step: 5.01855
Particle comm iterations/step: 3.16667
Particle fraction communicated: 0.183135
Particle fraction colliding with boundary: 0.0343801
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.968259
Collisions/particle/step: 0.703007
Reactions/particle/step: 0

Particles: 62500 ave 63100 max 61801 min
Histogram: 3 3 19 36 44 52 54 26 10 9
Cells:      6250 ave 6250 max 6250 min
Histogram: 256 0 0 0 0 0 0 0 0 0
GhostCell: 2873.76 ave 4922 max 1264 min
Histogram: 12 22 39 45 31 43 28 23 10 3
EmptyCell: 0 ave 0 max 0 min
Histogram: 256 0 0 0 0 0 0 0 0 0
timestep 	    7.00E-9
run                 ${steps}
run                 100
Memory usage per proc in Mbytes:
  particles (ave,min,max) = 6.25 6.25 6.25
  grid      (ave,min,max) = 2.32678 1.51379 2.45129
  surf      (ave,min,max) = 0 0 0
  modify    (ave,min,max) = 0 0 0
  total     (ave,min,max) = 8.57678 7.76379 8.70129
Step CPU Np Natt Ncoll c_temp 
      30            0 16000000 16053219 11299488    273.15567 
      40   0.21148606 16000000  1444573  1127482    273.15567 
      50   0.42560009 16000000  1469143  1129361    273.15567 
      60   0.63860205 16000000  1488255  1128571    273.15567 
      70   0.85757845 16000000  1502824  1129665    273.15567 
      80    1.0700912 16000000  1515234  1129993    273.15567 
      90    1.2890572 16000000  1526234  1129582    273.15567 
     100    1.5015572 16000000  1535636  1129899    273.15567 
     110    1.7191622 16000000  1543917  1130436    273.15567 
     120    1.9362581 16000000  1551226  1129839    273.15567 
     130    2.1495136 16000000  1556281  1131061    273.15567 
Loop time of 2.14956 on 256 procs for 100 steps with 16000000 particles
Performance: 46.521 timesteps/s, 744.338 Mparticle-step/s

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Move    | 0.92513    | 0.989      | 1.0291     |   1.6 | 46.01
Coll    | 0.29691    | 0.31392    | 0.35089    |   1.7 | 14.60
Sort    | 0.44194    | 0.47237    | 0.49434    |   0.9 | 21.97
Comm    | 0.17658    | 0.20842    | 0.23052    |   2.0 |  9.70
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0.047086   | 0.0545     | 0.05764    |   0.7 |  2.54
MPI Sync| 0.060707   | 0.11129    | 0.1797     |   5.9 |  5.18
Other   |            | 5.377e-05  |            |       |  0.00

Particle moves    = 1600000000 (1.6B)
Cells touched     = 2233878014 (2.23B)
Particle comms    = 36420539 (36.4M)
Boundary collides = 5502024 (5.5M)
Boundary exits    = 0 (0K)
SurfColl checks   = 0 (0K)
SurfColl occurs   = 0 (0K)
Surf reactions    = 0 (0K)
Collide attempts  = 149907401 (150M)
Collide occurs    = 112287247 (112M)
Reactions         = 0 (0K)
Particles stuck   = 0
Axisymm bad moves = 0

Particle-moves/CPUsec/proc: 2.90757e+06
Particle-moves/step: 1.6e+07
Cell-touches/particle/step: 1.39617
Particle comm iterations/step: 1
Particle fraction communicated: 0.0227628
Particle fraction colliding with boundary: 0.00343876
Particle fraction exiting boundary: 0
Surface-checks/particle/step: 0
Surface-collisions/particle/step: 0
Surf-reactions/particle/step: 0
Collision-attempts/particle/step: 0.0936921
Collisions/particle/step: 0.0701795
Reactions/particle/step: 0

Particles: 62500 ave 63133 max 61780 min
Histogram: 2 8 17 33 51 53 47 27 13 5
Cells:      6250 ave 6250 max 6250 min
Histogram: 256 0 0 0 0 0 0 0 0 0
GhostCell: 2873.76 ave 4922 max 1264 min
Histogram: 12 22 39 45 31 43 28 23 10 3
EmptyCell: 0 ave 0 max 0 min
Histogram: 256 0 0 0 0 0 0 0 0 0
