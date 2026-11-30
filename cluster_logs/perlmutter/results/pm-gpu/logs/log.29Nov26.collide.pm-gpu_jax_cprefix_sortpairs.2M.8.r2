sparta_jax 8fa6e089 jax 0.12.1 gpu XLA_FLAGS='' overrides={'collide_mode': 'prefix', 'sort': 'full'}
sparta_jax 3-D deck collide 50 50 80 on 8 x NVIDIA A100-SXM4-40GB layout (2, 2, 2)
Created 2000000 particles
Step CPU Np Natt Ncoll Nscoll temp maxpercell
       0            0   2000000         0         0       0    272.51377     10
      30     0.128786   2000000   2005857   1412028       0    272.51377     28
Loop time of 0.128786 on 8 procs for 30 steps with 2000000 particles

Step CPU Np Natt Ncoll Nscoll temp maxpercell
      30            0   2000000         0         0       0    272.51377     28
     130     0.122508   2000000    194260    141010       0    272.51377     28
     230     0.245017   2000000    198854    141572       0    272.51377     28
     330     0.367525   2000000    201486    141185       0    272.51377     30
     430     0.490033   2000000    203439    141566       0    272.51377     28
     530     0.612542   2000000    204207    141143       0    272.51377     26
     630      0.73505   2000000    205234    141545       0    272.51377     27
     730     0.857558   2000000    206318    141298       0    272.51377     30
     830     0.980066   2000000    206989    141824       0    272.51377     25
     930      1.10257   2000000    207844    141890       0    272.51377     27
    1030      1.22508   2000000    208408    141785       0    272.51377     27
Loop time of 1.22508 on 8 procs for 1000 steps with 2000000 particles

Particle moves = 2000000000
Particle-moves/CPUsec/proc: 2.041e+08
