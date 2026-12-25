// Exact telescoping of the switched difference by the first event of each step:
//   J(+-h) - J(0) = sum over nominal steps of [impulse + V(+-h)] after the perturbed move minus after the nominal one,
// split into classes, beside the wall terms of the same grouping.  Side control.  See bed_graze.py.
//   ./bed_class CASE threads seconds h pscale seed dt_factor
#define main bed_flow_main
#include "bed_flow.cpp"
#undef main
enum { SM, ED, SI, IN, T_LIFT, T_SIDE, T_ROT, T_CIN, T_COUT, T_SIL, T_CINW, NQ };
const int NBIN = 1440;  // fine angle bins: hits, slide weight, samples, value, tangential moment, spare
const int NS = 8;  // splits: (fast, slow) x (angle < 75, 75-90, 90-105, > 105)
const int NG = 40; const D SG = .2;  // passing distance from -SG to SG
struct Acc2 { D gr[4][2 * NG]; D n, J, q[NQ][NS], fd, m[K][K], b[2][K], s[NS][K], r[NS][K], z[6][NBIN]; };
inline int split(const D u, const D v, D c, D s) { D th = std::atan2(std::fabs(s), c) * 180 / PI; return (std::hypot(u, v) > .4 * U ? 0 : 4) + (th < 75 ? 0 : th < 90 ? 1 : th < 105 ? 2 : 3); }
inline D pre(P p, uint64_t key, const Body &B) {  // value before the step's collision
  if (gone(p)) return 0;
  Rng r(key, 1u << 30); collide(p, r); return value(p, 1, key, B);
}
int main(int c, char **a) {
  std::string cs = a[1]; int nt = atoi(a[2]); D secs = atof(a[3]), h = atof(a[4]); PSCALE = c > 5 ? atof(a[5]) : 1; int seed = c > 6 ? atoi(a[6]) : 0; D DTX = c > 7 ? atof(a[7]) : 1;
  D M, Kn, TW, T = 273.15, kb = 1.380649e-23, ms = 66.3e-27, d = 4.11e-10, TR = 273.15;
  if (cs == "hot") M = 10, Kn = .5, TW = 1000, DT = 2.5e-5; else if (cs == "cold") M = 10, Kn = .5, TW = T, DT = 2.5e-5;
  else if (cs == "m25") M = 25, Kn = .5, TW = T, DT = 1e-5; else if (cs == "m3") M = 3, Kn = .2, TW = T, DT = 2.5e-4 / 3; else M = 10, Kn = 10, TW = T, DT = 2.5e-5;
  DT *= DTX;
  U = M * std::sqrt(5. / 3 * kb * T / ms) * DT; CB = std::sqrt(2 * kb * T / ms) * DT; CW = std::sqrt(2 * kb * TW / ms) * DT;
  NINF = 1 / (std::sqrt(2.) * PI * d * d * std::pow(T / TR, .5 - OM) * Kn * 2 * R);
  // sigma g n dt with g in m / step: (g / DT)^(2 - 2 om)
  D top = 2 * U + 8 * std::max(CW, CB);
  SIG = NINF * PI * d * d * std::pow(4 * kb * TR / ms, OM - .5) / std::tgamma(2.5 - OM) * std::pow(1 / DT, 2 - 2 * OM) * DT;
  RTOP = rate(top * top); double t0 = omp_get_wtime(); D drag0 = 0; int warm = (cs == "m25" ? 5000 : 2800) / DTX, steps = 1500;
  D perc = cs == "m25" ? 12 : cs == "cold" ? 20 : 30;
  { D ps = PSCALE; background(steps, warm, perc, 11, drag0); PSCALE = ps; }
  fprintf(stderr, "background %.0f s\n", omp_get_wtime() - t0);

  D fx = U * YH, fy = CB / (2 * std::sqrt(PI)) * (XE - XL), face = fx + 2 * fy; const int k3 = 3;
  const int NB = 48; vector<Acc2> A(NB); for (auto &q : A) memset(&q, 0, sizeof q);
  const D BAND = .06;
#pragma omp parallel for schedule(dynamic, 1) num_threads(nt)
  for (int b = 0; b < NB; b++) {
    Acc2 &q = A[b]; double ts = omp_get_wtime(); D budget = secs * nt / NB; Rng ini(1000 + b + 1000 * seed, 5);
    const Body BP[2] = {{h, k3}, {-h, k3}};
    for (uint64_t it = 0; (it & 63) || omp_get_wtime() - ts < budget; it++) {
      uint64_t key = (uint64_t(b + 1 + 100 * seed) << 40) + it * 64; P p; D g1, g2, g3, g4, side = ini.u() * face;
      if (side > fx) { ini.nn(g1, g2); p.u = U + CB / M_SQRT2 * g1; p.w = CB / M_SQRT2 * g2; p.v = CB * std::sqrt(-std::log(ini.u())); bool up = side > fx + fy; p.y = p.v * ini.u(); if (up) { p.y = YH - p.y; p.v = -p.v; } p.x = XL + (XE - XL) * ini.u(); }
      else { do { ini.nn(g1, g2); ini.nn(g3, g4); p.u = U + CB / M_SQRT2 * g1; } while (p.u <= 0 || ini.u() * (U + 4 * CB) > p.u); p.v = CB / M_SQRT2 * g2; p.w = CB / M_SQRT2 * g3; p.y = YH * ini.u(); p.x = XL + p.u * ini.u(); }
      q.n++;
      for (int k = 0; k < 24000; k++) {
        Rng ra(key, 2 * k), rb(key, 2 * k + 1), ex(key + 7, k); D x = p.x - CX, y = p.y - CY;
        if (std::hypot(x, y) < R + SG + std::hypot(p.u, p.v)) {
          D aa = p.u * p.u + p.v * p.v, tf = -(x * p.u + y * p.v) / aa, X = x + tf * p.u, Y = y + tf * p.v, r = std::hypot(X, Y), s = r - R, t0 = hit(p, x, y, 1, O);
          bool miss = s > 0 && tf > 0 && tf < 1, in = s <= 0 && t0 >= 0;
          if ((miss || in) && std::fabs(s) < SG) {
            int ib = int((s + SG) / SG * NG), f = split(p.u, p.v, 0, 1) < 4 ? 0 : 1; D cc = X / r, ss = Y / r, w = wfun(k3, cc, ss); q.gr[f][ib] += w;
            if (miss) { P m = p, e = p; m.x = CX + X; m.y = CY + Y; e.x = CX + R * cc; e.y = CY + R * ss; D g = 0;
              for (int o = 0; o < 2; o++) { uint64_t ky = ex.next(); emit(e, cc, ss, ex); g += (p.u - e.u + value(e, 1 - tf, ky, O) - value(m, 1 - tf, ky, O)) / 2; }
              q.gr[2 + f][ib] += w * g; }
            else { P m = p, e = p; D z = t0; e.x = CX + x + z * p.u; e.y = CY + y + z * p.v; D nx = (e.x - CX) / R, ny = (e.y - CY) / R; uint64_t ky = ex.next(); emit(e, nx, ny, ex);
              // the hit made; the miss flies on undeflected past the wall (collisions as usual)
              Body off = {-R + 1e-3, 0}; (void)off; q.gr[2 + f][ib] += w * (p.u - e.u + value(e, 1 - z, ky, O)); }
          }
        }
        q.J += fly(p, 1, O, ra); if (gone(p)) break; collide(p, rb);
      }
    }
  }
  for (auto &q : A) { D *z = (D *)&q; printf("batch"); for (size_t i = 0; i < sizeof(Acc2) / sizeof(D); i++) printf(" %.10g", z[i]); printf("\n"); }
}
