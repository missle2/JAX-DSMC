sparta_jax dcce088c jax 0.12.1 gpu XLA_FLAGS='' overrides={'collide_mode': 'prefix', 'sort': 'full', 'collide_unroll': 8}
sparta_jax 3-D deck collide 80 100 100 on 8 x NVIDIA A100-SXM4-40GB layout (2, 2, 2)
Created 8000000 particles
Step CPU Np Natt Ncoll Nscoll temp maxpercell
       0            0   8000000         0         0       0    272.82227     11
      30     0.189833   8000000   8024185   5648900       0    272.82227     28
Loop time of 0.189833 on 8 procs for 30 steps with 8000000 particles

Step CPU Np Natt Ncoll Nscoll temp maxpercell
      30            0   8000000         0         0       0    272.82227     28
     130     0.172165   8000000    778417    565385       0    272.82227     27
     230     0.344329   8000000    796622    565963       0    272.82227     29
     330     0.516494   8000000    806722    565508       0    272.82227     28
     430     0.688658   8000000    813865    566474       0    272.82227     28
     530     0.860823   8000000    818159    565603       0    272.82227     27
     630      1.03299   8000000    821398    564144       0    272.82227     29
     730      1.20515   8000000    824729    565316       0    272.82227     29
     830      1.37732   8000000    827661    565570       0    272.82227     29
     930      1.54948   8000000    830002    566030       0    272.82227     29
    1030      1.72165   8000000    832676    565271       0    272.82227     28
Loop time of 1.72165 on 8 procs for 1000 steps with 8000000 particles

Particle moves = 8000000000
Particle-moves/CPUsec/proc: 5.808e+08
