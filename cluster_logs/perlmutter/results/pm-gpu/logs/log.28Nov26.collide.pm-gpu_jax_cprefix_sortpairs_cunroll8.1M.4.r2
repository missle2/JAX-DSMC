sparta_jax 432ba1fc jax 0.12.1 gpu XLA_FLAGS='' overrides={'collide_mode': 'prefix', 'sort': 'full', 'collide_unroll': 8}
sparta_jax 3-D deck collide 40 50 50 on 4 x NVIDIA A100-SXM4-40GB layout (1, 2, 2)
Created 1000000 particles
Step CPU Np Natt Ncoll Nscoll temp maxpercell
       0            0   1000000         0         0       0    272.51377     10
      30     0.164636   1000000   1002714    706135       0    272.51377     26
Loop time of 0.164636 on 4 procs for 30 steps with 1000000 particles

Step CPU Np Natt Ncoll Nscoll temp maxpercell
      30            0   1000000         0         0       0    272.51377     26
     130     0.107797   1000000     97360     70690       0    272.51377     26
     230     0.215593   1000000     99287     70445       0    272.51377     27
     330      0.32339   1000000    100663     70731       0    272.51377     28
     430     0.431186   1000000    101823     71246       0    272.51377     27
     530     0.538983   1000000    102216     70856       0    272.51377     27
     630      0.64678   1000000    102466     70623       0    272.51377     29
     730     0.754576   1000000    102949     70568       0    272.51377     29
     830     0.862373   1000000    103649     70922       0    272.51377     27
     930      0.97017   1000000    103862     70662       0    272.51377     27
    1030      1.07797   1000000    104000     70503       0    272.51377     27
Loop time of 1.07797 on 4 procs for 1000 steps with 1000000 particles

Particle moves = 1000000000
Particle-moves/CPUsec/proc: 2.319e+08
