"""Rate of passings and hit-minus-miss value against the passing distance s (s < 0: hits), side control, R / J units."""
import sys, numpy as np
B = np.array([[float(x) for x in l.split()[1:]] for f in sys.argv[1:] for l in open(f) if l.startswith("batch")])
# the struct starts with gr[4][80]
NG = 40; g = B[:, :320].reshape(len(B), 4, 80); n, J = B[:, 320], B[:, 321]; ds = .2 / NG; s = (np.arange(80) + .5) * ds - .2
f = lambda a: 3 / J.sum() * a.sum(0) / ds; e = lambda a: 3 / J.sum() * a.std(0) * len(B) ** .5 / ds
print("s, passings fast, slow (per m, x 1e-0 U), V_hit - V_miss rate fast, slow (s<0: V_hit alone)")
U = .0769750
for i in range(0, 80, 4):
    z = g[:, :, i:i + 4].mean(2); v, w = f(z), e(z)
    print(f"{s[i:i+4].mean():+.3f}  {v[0]*U:.3f}({w[0]*U:.3f}) {v[1]*U:.3f}({w[1]*U:.3f})   {v[2]:+.3f}({w[2]:.3f}) {v[3]:+.3f}({w[3]:.3f})")
D = g[:, 2] + g[:, 3]
for b in (.02, .03, .04, .06, .08, .1, .15, .2):
    m = (s > 0) & (s < b); k = (4 - 6 * s[m] / b) / b * ds; a = D[:, m] @ k / ds; c = D[:, m].sum(1) / b
    q = lambda a: f"{3/J.sum()*a.sum():+.4f}+-{3/J.sum()*a.std()*len(B)**.5:.4f}"
    print(f"band {b}: linear {q(a * 1.0 )}  flat {q(c)}")
