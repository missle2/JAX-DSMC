// Exact telescoping of the switched difference by the first event of each step:
//   J(+-h) - J(0) = sum over nominal steps of [impulse + V(+-h)] after the perturbed move minus after the nominal one,
// split into classes, beside the wall terms of the same grouping.  Side control.  See bed_class.py.
//   ./bed_class CASE threads seconds h pscale seed dt_factor
#define main bed_flow_main
#include "bed_flow.cpp"
#undef main
enum { SM, ED, SI, IN, T_LIFT, T_SIDE, T_ROT, T_CIN, T_COUT, T_SIL, T_CINW, NQ };
const int NBIN = 1440;  // fine angle bins: hits, slide weight, samples, value, tangential moment, spare
const int NS = 8;  // splits: (fast, slow) x (angle < 75, 75-90, 90-105, > 105)
struct Acc2 { D n, J, q[NQ][NS], fd, m[K][K], b[2][K], s[NS][K], r[NS][K], z[6][NBIN]; };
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

  D fx = U * YH, fy = CB / (2 * std::sqrt(PI)) * (XE - XL), face = fx + 2 * fy; const int k3 = getenv("NARROW") ? 4 : 3;  // NARROW: the control sin^32, the flank alone
  const int NB = 48; vector<Acc2> A(NB); for (auto &q : A) memset(&q, 0, sizeof q);
  const D BAND = .03;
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
        if (std::hypot(x, y) < R + std::max(h, BAND) + std::hypot(p.u, p.v)) {
          D t0 = hit(p, x, y, 1, O); uint64_t ke = ex.next(), kv = ex.next();
          for (int g = 0; g < (h > 0 ? 2 : 0); g++) {
            const Body &B = BP[g]; D tp = hit(p, x, y, 1, B); if (t0 < 0 && tp < 0) continue;
            bool in = shape(x, y, B) < 0, r0 = hit(p, x, y, 1e9, O) >= 0, rp = hit(p, x, y, 1e9, B) >= 0;
            D pos = std::max(t0, tp), X = x + pos * p.u, Y = y + pos * p.v, rr = std::hypot(X, Y), wt = 1, sn = wfun(k3, X / rr, Y / rr);
            D pr = std::min(1.0, std::max(.02, 2 * sn)); if (ex.u() > pr) continue; wt = 1 / pr;
            P e = p, f = p; Rng z1(ke, 0), z2(ke, 0); D v = fly(e, 1, B, z1) - fly(f, 1, O, z2); v += pre(e, kv, B) - pre(f, kv, B);
            int cl = in ? IN : t0 >= 0 && tp >= 0 ? SM : r0 && rp ? ED : SI;
            q.q[cl][split(p.u, p.v, X / rr, Y / rr)] += (g ? -v : v) * wt / (2 * h);
          }
          D aa = p.u * p.u + p.v * p.v, tf = -(x * p.u + y * p.v) / aa;
          if (tf > 0 && tf < 1) { D X = x + tf * p.u, Y = y + tf * p.v, r = std::hypot(X, Y), s = r - R; if (s > 0 && s < BAND) {
            D cc = X / r, ss = Y / r; P m = p, e = p; m.x = CX + X; m.y = CY + Y; e.x = CX + R * cc; e.y = CY + R * ss; D g = 0;
            for (int o = 0; o < 3; o++) { uint64_t ky = ex.next(); emit(e, cc, ss, ex); g += (p.u - e.u + value(e, 1 - tf, ky, O) - value(m, 1 - tf, ky, O)) / 3; }
            q.q[T_SIL][split(p.u, p.v, cc, ss)] += g * (4 - 6 * s / BAND) / BAND * wfun(k3, cc, ss); } }
          if (t0 >= 0) {
            D nx = (x + t0 * p.u) / R, ny = (y + t0 * p.v) / R, vn = std::min(p.u * nx + p.v * ny, -.001 * std::sqrt(aa)), vt = -p.u * ny + p.v * nx, w = wfun(k3, nx, ny);
            D pr = std::min(1.0, std::max(.05, 1.5 * w)), W1 = 1 / pr; int ib = std::min(NBIN - 1, int((std::atan2(ny, nx) + PI) / (2 * PI) * NBIN)); q.z[0][ib]++; q.z[1][ib] += w * vt / vn / R;
            if (ex.u() < pr) {
              int sp = split(p.u, p.v, nx, ny); uint64_t ky = ex.next(); P W = p; W.x = CX + R * nx * (1 + 1e-9); W.y = CY + R * ny * (1 + 1e-9);
              P i1 = W; Rng rc(ky, 91); D cin = force(i1, rc); if (cin > 0) cin *= value(i1, 1, ky + 1, O) - value(W, 1, ky + 1, O);
              P e = W; Rng re(ky, 92); emit(e, nx, ny, re); D th = std::atan2(ny, nx), f[K], g[K], v3[2]; modes(th, f, g); v3[0] = -e.u + value(e, 1 - t0, ky + 2, O);
              P e1 = e; D cf = force(e1, re); if (cf > 0) cf *= value(e1, 1, ky + 3, O) - value(e, 1, ky + 3, O);
              D fl = std::sqrt(PI) / CW, cout = 0, turnv = 0, rot = 0; v3[1] = 0; const int REP = W1 < 4 ? 4 : 1; Rng rl(ky, 93);
              for (int o = 0; o < REP; o++) {
                D z1, z2, z3, z4; rl.nn(z1, z2); rl.nn(z3, z4); D gn = std::fabs(z1) * CW / M_SQRT2, gt = z2 * CW / M_SQRT2; P l0 = W; l0.u = gn * nx - gt * ny; l0.v = gn * ny + gt * nx; l0.w = z3 * CW / M_SQRT2;
                P l1 = l0, lg = l0; lg.u = -gt * ny; lg.v = gt * nx; D z = force(l1, rl); if (z > 0) cout += z * (value(l1, 1, ky + 9 + o, O) - value(l0, 1, ky + 9 + o, O)) / REP;
                if (!o) { D tl = rl.u(), vl = value(l0, tl, ky + 4, O), vg = value(lg, tl, ky + 4, O); v3[1] = gt * vl; turnv = 2 / (std::sqrt(PI) * CW) * gt * gt * vg - gn * vl; rot = fl * gt * (vl - l0.u); }
              }
              q.z[2][ib] += W1; q.z[3][ib] += W1 * v3[0]; q.z[4][ib] += W1 * v3[1] * fl / R;
              w *= W1; q.q[T_CIN][sp] += w * cin / vn; q.q[T_CINW][sp] += w * cin / vn * (6 * t0 - 2); q.q[T_COUT][sp] += -w * cf / vn; q.q[T_LIFT][sp] -= w * cout * fl; q.q[T_SIDE][sp] += w * fl / R * turnv; q.q[T_ROT][sp] -= W1 * dwfun(k3, nx, ny) / R * rot;
              for (int i = 0; i < K; i++) { q.b[0][i] += W1 * f[i] * v3[0]; q.b[1][i] += W1 * f[i] * v3[1]; for (int j = 0; j < K; j++) q.m[i][j] += W1 * f[i] * f[j]; q.s[sp][i] += w * vt / vn / R * g[i]; q.r[sp][i] -= w * fl / R * g[i]; }
            }
          }
        }
        q.J += fly(p, 1, O, ra); if (gone(p)) break; collide(p, rb);
      }
    }
  }
  for (auto &q : A) { D *z = (D *)&q; printf("batch"); for (size_t i = 0; i < sizeof(Acc2) / sizeof(D); i++) printf(" %.10g", z[i]); printf("\n"); }
}
