sparta_jax 432ba1fc jax 0.12.1 gpu XLA_FLAGS='' overrides={'collide_mode': 'prefix', 'sort': 'full', 'collide_unroll': 8}
sparta_jax 3-D deck collide 50 80 100 on 16 x NVIDIA A100-SXM4-40GB layout (2, 2, 4)
Created 4000000 particles
Step CPU Np Natt Ncoll Nscoll temp maxpercell
       0            0   4000000         0         0       0    272.51377     11
      30      0.17655   4000000   4010983   2823026       0    272.51377     30
Loop time of 0.17655 on 16 procs for 30 steps with 4000000 particles

Step CPU Np Natt Ncoll Nscoll temp maxpercell
      30            0   4000000         0         0       0    272.51377     30
     130     0.138315   4000000    388912    282819       0    272.51377     30
     230      0.27663   4000000    397477    282296       0    272.51377     28
     330     0.414945   4000000    402707    282473       0    272.51377     29
     430      0.55326   4000000    406136    282418       0    272.51377     28
     530     0.691575   4000000    409121    282854       0    272.51377     26
     630      0.82989   4000000    411274    283152       0    272.51377     26
     730     0.968205   4000000    412665    282782       0    272.51377     27
     830      1.10652   4000000    413555    282558       0    272.51377     29
     930      1.24483   4000000    415030    282901       0    272.51377     29
    1030      1.38315   4000000    416192    282355       0    272.51377     29
Loop time of 1.38315 on 16 procs for 1000 steps with 4000000 particles

Particle moves = 4000000000
Particle-moves/CPUsec/proc: 1.807e+08
