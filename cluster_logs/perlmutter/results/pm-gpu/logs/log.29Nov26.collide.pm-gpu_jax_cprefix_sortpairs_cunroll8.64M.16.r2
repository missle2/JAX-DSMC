sparta_jax dcce088c jax 0.12.1 gpu XLA_FLAGS='' overrides={'collide_mode': 'prefix', 'sort': 'full', 'collide_unroll': 8}
sparta_jax 3-D deck collide 160 200 200 on 16 x NVIDIA A100-SXM4-40GB layout (2, 2, 4)
Created 64000000 particles
Step CPU Np Natt Ncoll Nscoll temp maxpercell
       0            0  64000000         0         0       0    272.96818     11
      30     0.449592  64000000  64200426  45186498       0    272.96818     31
Loop time of 0.449592 on 16 procs for 30 steps with 64000000 particles

Step CPU Np Natt Ncoll Nscoll temp maxpercell
      30            0  64000000         0         0       0    272.96818     31
     130     0.480509  64000000   6220249   4517807       0    272.96818     30
     230     0.961018  64000000   6369245   4522670       0    272.96818     29
     330      1.44153  64000000   6449409   4520857       0    272.96818     30
     430      1.92204  64000000   6503634   4520910       0    272.96818     31
     530      2.40254  64000000   6544158   4523472       0    272.96818     30
     630      2.88305  64000000   6574216   4521911       0    272.96818     32
     730      3.36356  64000000   6602309   4523470       0    272.96818     33
     830      3.84407  64000000   6622171   4524496       0    272.96818     31
     930      4.32458  64000000   6642922   4523435       0    272.96818     31
    1030      4.80509  64000000   6658776   4522369       0    272.96818     29
Loop time of 4.80509 on 16 procs for 1000 steps with 64000000 particles

Particle moves = 64000000000
Particle-moves/CPUsec/proc: 8.325e+08
