sparta_jax 8fa6e089 jax 0.12.1 gpu XLA_FLAGS='' overrides={'collide_mode': 'prefix', 'sort': 'full'}
sparta_jax 3-D deck collide 100 125 128 on 4 x NVIDIA A100-SXM4-40GB layout (1, 2, 2)
Created 16000000 particles
Step CPU Np Natt Ncoll Nscoll temp maxpercell
       0            0  16000000         0         0       0    272.96899     11
      30     0.366386  16000000  16049027  11293092       0    272.96899     29
Loop time of 0.366386 on 4 procs for 30 steps with 16000000 particles

Step CPU Np Natt Ncoll Nscoll temp maxpercell
      30            0  16000000         0         0       0    272.96899     29
     130     0.313959  16000000   1555590   1128629       0    272.96899     29
     230     0.627918  16000000   1592322   1129929       0    272.96899     29
     330     0.941877  16000000   1613087   1131962       0    272.96899     29
     430      1.25584  16000000   1625667   1131472       0    272.96899     33
     530      1.56979  16000000   1636356   1131290       0    272.96899     29
     630      1.88375  16000000   1643701   1131245       0    272.96899     31
     730      2.19771  16000000   1649967   1130067       0    272.96899     28
     830      2.51167  16000000   1655506   1131411       0    272.96899     28
     930      2.82563  16000000   1660417   1132068       0    272.96899     28
    1030      3.13959  16000000   1664224   1130427       0    272.96899     30
Loop time of 3.13959 on 4 procs for 1000 steps with 16000000 particles

Particle moves = 16000000000
Particle-moves/CPUsec/proc: 1.274e+09
