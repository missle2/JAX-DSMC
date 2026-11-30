sparta_jax 8fa6e089 jax 0.12.1 gpu XLA_FLAGS='' overrides={'collide_mode': 'prefix', 'sort': 'full'}
sparta_jax 3-D deck collide 80 100 100 on 16 x NVIDIA A100-SXM4-40GB layout (2, 2, 4)
Created 8000000 particles
Step CPU Np Natt Ncoll Nscoll temp maxpercell
       0            0   8000000         0         0       0    272.79856     11
      30     0.157764   8000000   8024738   5648054       0    272.79856     29
Loop time of 0.157764 on 16 procs for 30 steps with 8000000 particles

Step CPU Np Natt Ncoll Nscoll temp maxpercell
      30            0   8000000         0         0       0    272.79856     29
     130     0.142475   8000000    777881    565306       0    272.79856     27
     230     0.284949   8000000    796311    566047       0    272.79856     30
     330     0.427424   8000000    806305    565608       0    272.79856     28
     430     0.569899   8000000    812413    565750       0    272.79856     28
     530     0.712374   8000000    817927    565422       0    272.79856     27
     630     0.854848   8000000    822111    565571       0    272.79856     29
     730     0.997323   8000000    825281    565463       0    272.79856     28
     830       1.1398   8000000    827384    565330       0    272.79856     28
     930      1.28227   8000000    829970    565286       0    272.79856     28
    1030      1.42475   8000000    832697    566446       0    272.79856     30
Loop time of 1.42475 on 16 procs for 1000 steps with 8000000 particles

Particle moves = 8000000000
Particle-moves/CPUsec/proc: 3.509e+08
