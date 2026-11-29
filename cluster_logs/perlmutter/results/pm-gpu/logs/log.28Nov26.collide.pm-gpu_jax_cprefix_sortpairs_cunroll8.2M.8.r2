sparta_jax ba65f146 jax 0.12.1 gpu XLA_FLAGS='' overrides={'collide_mode': 'prefix', 'sort': 'full', 'collide_unroll': 8}
sparta_jax 3-D deck collide 50 50 80 on 8 x NVIDIA A100-SXM4-40GB layout (2, 2, 2)
Created 2000000 particles
Step CPU Np Natt Ncoll Nscoll temp maxpercell
       0            0   2000000         0         0       0    272.51377     10
      30     0.169036   2000000   2005857   1412028       0    272.51377     28
Loop time of 0.169036 on 8 procs for 30 steps with 2000000 particles

Step CPU Np Natt Ncoll Nscoll temp maxpercell
      30            0   2000000         0         0       0    272.51377     28
     130      0.13624   2000000    194260    141010       0    272.51377     28
     230      0.27248   2000000    198854    141572       0    272.51377     28
     330     0.408719   2000000    201486    141185       0    272.51377     30
     430     0.544959   2000000    203439    141566       0    272.51377     28
     530     0.681199   2000000    204207    141143       0    272.51377     26
     630     0.817439   2000000    205234    141545       0    272.51377     27
     730     0.953679   2000000    206318    141298       0    272.51377     30
     830      1.08992   2000000    206989    141824       0    272.51377     25
     930      1.22616   2000000    207844    141890       0    272.51377     27
    1030       1.3624   2000000    208408    141785       0    272.51377     27
Loop time of 1.3624 on 8 procs for 1000 steps with 2000000 particles

Particle moves = 2000000000
Particle-moves/CPUsec/proc: 1.835e+08
