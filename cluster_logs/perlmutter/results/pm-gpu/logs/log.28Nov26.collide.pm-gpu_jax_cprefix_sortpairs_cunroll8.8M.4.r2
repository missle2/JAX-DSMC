sparta_jax 432ba1fc jax 0.12.1 gpu XLA_FLAGS='' overrides={'collide_mode': 'prefix', 'sort': 'full', 'collide_unroll': 8}
sparta_jax 3-D deck collide 80 100 100 on 4 x NVIDIA A100-SXM4-40GB layout (1, 2, 2)
Created 8000000 particles
Step CPU Np Natt Ncoll Nscoll temp maxpercell
       0            0   8000000         0         0       0     272.9983     11
      30     0.290877   8000000   8025481   5649510       0     272.9983     29
Loop time of 0.290877 on 4 procs for 30 steps with 8000000 particles

Step CPU Np Natt Ncoll Nscoll temp maxpercell
      30            0   8000000         0         0       0     272.9983     29
     130     0.238736   8000000    777657    564297       0     272.9983     28
     230     0.477471   8000000    796629    565868       0     272.9983     29
     330     0.716207   8000000    805998    565421       0     272.9983     30
     430     0.954943   8000000    812192    564720       0     272.9983     27
     530      1.19368   8000000    818397    565905       0     272.9983     28
     630      1.43241   8000000    822423    565343       0     272.9983     29
     730      1.67115   8000000    825443    566039       0     272.9983     29
     830      1.90989   8000000    826941    564999       0     272.9983     27
     930      2.14862   8000000    830855    566113       0     272.9983     29
    1030      2.38736   8000000    832841    564840       0     272.9983     27
Loop time of 2.38736 on 4 procs for 1000 steps with 8000000 particles

Particle moves = 8000000000
Particle-moves/CPUsec/proc: 8.377e+08
