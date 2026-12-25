// Exact test bed on the actual flow: test particles over the frozen gas of a small nominal DSMC run
// (circle R = 3, diffuse wall, argon VSS), with DSMC's move-then-collide steps.
//   g++ -O3 -march=native -fopenmp bed_flow.cpp -o bed_flow
//   ./bed_flow CASE threads seconds h pscale seed dt_factor  -> lines read by bed_flow.py
// Units: metres and steps.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <omp.h>
#include <string>
#include <vector>
using std::vector;
typedef double D;
#ifndef OFF
#define OFF 0.0
#endif
const D PI = M_PI, R = 3, XL = -10, XH = 20, YH = 10, DX = 0.5, CX = 5 + OFF, CY = 5 + OFF;  // OFF = .25 puts the flank in the middle of a gas cell instead of on its face
const int NX = 60, NY = 20, NC = NX * NY, NW = 4, MODES = 12, K = 2 * MODES + 1, KEEP = 4096, SUB = 6;
D U, CB, CW, DT, SIG, OM = 0.81, AL = 1.40, PSCALE = 1, LAYER = 0, NINF;
struct Rng {  // splitmix64, reseeded per (stream, step) so that coupled histories share draws
  uint64_t s;
  Rng(uint64_t a = 1, uint64_t b = 0) { s = a * 0x9E3779B97F4A7C15ull ^ (b + 1) * 0xD1B54A32D192ED03ull; next(); }
  uint64_t next() { uint64_t z = (s += 0x9E3779B97F4A7C15ull); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31); }
  D u() { return ((next() >> 11) + 0.5) * 0x1p-53; }
  void nn(D &a, D &b) { D r = std::sqrt(-2 * std::log(u())), t = 2 * PI * u(); a = r * std::cos(t); b = r * std::sin(t); }
};
struct P { D x, y, u, v, w; };
struct Body { D h; int k; };
inline D wfun(int k, D c, D s) {
  switch (k) { case 0: return 1; case 1: return c * c - s * s; case 2: { D m = std::max(-c, 0.0); return m * m * m * m; } case 3: return s * s * s * s; default: { D q = s * s; q *= q; q *= q; q *= q; return q * q; } }
}
inline D dwfun(int k, D c, D s) {  // d w / d theta
  switch (k) { case 0: return 0; case 1: return -4 * s * c; case 2: { D m = std::max(-c, 0.0); return 4 * m * m * m * s; } case 3: return 4 * s * s * s * c; default: return s ? 32 * c / s * wfun(4, c, s) : 0; }
}
struct Cells { vector<D> n; vector<int> cnt; vector<float> v; } G;  // density / free stream, partners
inline int cell(D x, D y) {
  int i = std::min(std::max(int((x - XL) / DX), 0), NX - 1), j = std::min(std::max(int(y / DX), 0), NY - 1);
  return i * NY + j;
}
inline D rate(D g2) { return SIG * std::pow(std::max(g2, 1e-30), 1 - OM); }  // sigma g dt n_inf
inline void deflect(P &p, D *q, Rng &r) {  // VSS: p gets its post-collision velocity, q the partner's
  D a = p.u - q[0], b = p.v - q[1], c = p.w - q[2], g = std::sqrt(a * a + b * b + c * c);
  D ct = 2 * std::pow(r.u(), 1 / AL) - 1, st = std::sqrt(std::max(0.0, 1 - ct * ct)), e = 2 * PI * r.u();
  D gy = std::sqrt(b * b + c * c), ua, ub, uc;
  if (gy > 1e-9 * g) { ua = ct * a + st * std::sin(e) * gy; ub = ct * b + st * (g * c * std::cos(e) - a * b * std::sin(e)) / gy; uc = ct * c - st * (g * b * std::cos(e) + a * c * std::sin(e)) / gy; }
  else { ua = ct * a; ub = st * std::cos(e) * a; uc = st * std::sin(e) * a; }
  D m0 = (p.u + q[0]) / 2, m1 = (p.v + q[1]) / 2, m2 = (p.w + q[2]) / 2;
  p.u = m0 + ua / 2; p.v = m1 + ub / 2; p.w = m2 + uc / 2; q[0] = m0 - ua / 2; q[1] = m1 - ub / 2; q[2] = m2 - uc / 2;
}
// one candidate partner per step: collides with probability 1 - exp(-n sigma g dt)
inline D partner(const P &p, Rng &r, D *qq) {
  int c = cell(p.x, p.y); if (G.n[c] <= 0 || !G.cnt[c]) return 0;
  float *q = &G.v[3 * (size_t(c) * KEEP + int(r.u() * G.cnt[c]))]; qq[0] = q[0]; qq[1] = q[1]; qq[2] = q[2];
  D g2 = (p.u - qq[0]) * (p.u - qq[0]) + (p.v - qq[1]) * (p.v - qq[1]) + (p.w - qq[2]) * (p.w - qq[2]);
  return 1 - std::exp(-G.n[c] * rate(g2) * PSCALE);
}
D RTOP;  // rate at a bound on the relative speed: most steps end at the first draw
inline bool collide(P &p, Rng &r) {
  D ua = r.u(), n = G.n[cell(p.x, p.y)]; if (ua > n * RTOP * PSCALE) return false;
  D qq[3]; if (ua >= partner(p, r, qq)) return false;
  deflect(p, qq, r); return true;
}
inline D force(P &p, Rng &r) { D qq[3], pr = partner(p, r, qq); if (pr > 0) deflect(p, qq, r); return pr; }
inline void emit(P &p, D nx, D ny, Rng &r) {
  D a = CW * std::sqrt(-std::log(r.u())), b, c; r.nn(b, c); b *= CW / M_SQRT2; c *= CW / M_SQRT2;
  p.u = a * nx - b * ny; p.v = a * ny + b * nx; p.w = c;
}
inline D shape(D x, D y, const Body &B) { D r = std::hypot(x, y); return r - R - (B.h ? B.h * wfun(B.k, x / r, y / r) : 0); }
// first hit in (0, left]; x, y relative to the centre. returns time or -1
inline D hit(const P &p, D x, D y, D left, const Body &B) {
  D rb = R + std::fabs(B.h), a = p.u * p.u + p.v * p.v, b = x * p.u + y * p.v, c = x * x + y * y - rb * rb;
  if (b >= 0 && c > 0) return -1;
  D d = b * b - a * c;
  if (c > 0 && d <= 0) return -1;
  D t0 = c > 0 ? (-b - std::sqrt(d)) / a : 0;
  if (t0 > left) return -1;
  if (!B.h) { if (c <= 0 && b >= 0) return -1; return std::max(t0, 0.0); }
  D t1 = std::min(left, (-b + std::sqrt(std::max(d, 0.0))) / a), f0 = shape(x + t0 * p.u, y + t0 * p.v, B);
  if (f0 <= 1e-9) {  // on or inside the wall: hits now unless leaving
    if (t0 > 0) return t0;
    D e = 1e-4 / std::sqrt(a);
    return shape(x + e * p.u, y + e * p.v, B) < f0 ? 0 : -1;
  }
  const int M = 12; D tp = t0;
  for (int i = 1; i <= M; i++) {
    D t = t0 + (t1 - t0) * i / M;
    if (shape(x + t * p.u, y + t * p.v, B) < 0) {
      D lo = tp, hi = t;
      for (int j = 0; j < 40; j++) { D m = (lo + hi) / 2; (shape(x + m * p.u, y + m * p.v, B) < 0 ? hi : lo) = m; }
      return lo;
    }
    tp = t;
  }
  return -1;
}
inline void normal(D x, D y, const Body &B, D &nx, D &ny) {
  D r = std::hypot(x, y), c = x / r, s = y / r, q = B.h ? -B.h * dwfun(B.k, c, s) / r : 0, m = std::sqrt(1 + q * q);
  nx = (c - q * s) / m; ny = (s + q * c) / m;
}
struct Hit { bool ok; D t, nx, ny, u, v, w; };
inline D fly(P &p, D left, const Body &B, Rng &r, Hit *H = nullptr) {  // move; returns the x impulse
  D x = p.x - CX, y = p.y - CY, t = hit(p, x, y, left, B), pay = 0;
  if (H) H->ok = t >= 0;
  if (t >= 0) {
    D nx, ny; x += t * p.u; y += t * p.v; normal(x, y, B, nx, ny);
    if (H) { H->t = t; H->nx = nx; H->ny = ny; H->u = p.u; H->v = p.v; H->w = p.w; }
    D u0 = p.u; emit(p, nx, ny, r); pay = u0 - p.u;
    p.x = CX + x * (1 + 1e-12); p.y = CY + y * (1 + 1e-12); left -= t;
  }
  p.x += left * p.u; p.y += left * p.v;
  return pay;
}
const D XE = 10;  // the test particles' domain ends here
inline bool gone(const P &p) { return p.x < XL || p.x > XE || p.y < 0 || p.y > YH; }
inline D value(P p, D left, uint64_t key, const Body &B) {  // future impulse: move, collide, move ...
  D pay = 0;
  for (int k = 0; k < 6000; k++) {
    Rng a(key, 2 * k), b(key, 2 * k + 1);
    pay += fly(p, left, B, a); left = 1;
    if (gone(p)) break;
    collide(p, b);
  }
  return pay;
}
const Body O = {0, 0};
void background(int steps, int warm, D perc, uint64_t seed, D &drag) {
  // nominal DSMC, NTC-equivalent pair sampling per cell; perc = particles per free cell
  vector<D> vol(NC, 0); Rng r(seed, 0);
  for (int c = 0; c < NC; c++) { int in = 0; const int S = 400; for (int i = 0; i < S; i++) for (int j = 0; j < S; j++) { D x = XL + DX * (c / NY + (i + .5) / S) - CX, y = DX * (c % NY + (j + .5) / S) - CY; in += x * x + y * y > R * R; } vol[c] = D(in) / S / S; }
  vector<P> p; vector<D> sum(NC, 0); vector<vector<int>> list(NC); vector<D> seen(NC, 0);
  G.n.assign(NC, 0); G.cnt.assign(NC, 0); G.v.assign(size_t(3) * NC * KEEP, 0);
  D pay = 0; int layers = 1 + int((U + 4 * CB) / DX);
  vector<D> gmax(NC, U * U);
  for (int s = 0; s < warm + steps; s++) {
    for (int i = -layers; i < NX + layers; i++) for (int j = -1; j <= NY; j++) {  // fresh free stream all around
      if (i >= 0 && i < NX && j >= 0 && j < NY) continue;
      int m = int(perc + r.u());
      for (int q = 0; q < m; q++) {
        P a; D g1, g2, g3, g4; r.nn(g1, g2); r.nn(g3, g4); a.u = U + CB / M_SQRT2 * g1; a.v = CB / M_SQRT2 * g2; a.w = CB / M_SQRT2 * g3;
        a.x = XL + DX * (i + r.u()) + a.u; a.y = DX * (j + r.u()) + a.v;
        if (a.x > XL && a.x < XH && a.y > 0 && a.y < YH) { a.x += 1e6; p.push_back(a); }
      }
    }
    size_t k = 0; for (auto &l : list) l.clear();
    for (size_t i = 0; i < p.size(); i++) {
      P a = p[i];
      if (a.x > 5e5) a.x -= 1e6; else { D g = fly(a, 1, O, r); if (s >= warm) pay += g; }
      if (a.x < XL || a.x > XH || a.y < 0 || a.y > YH) continue;
      p[k] = a; list[cell(a.x, a.y)].push_back(k++);
    }
    p.resize(k);
    for (int c = 0; c < NC; c++) {
      auto &l = list[c]; int n = l.size(); if (n < 1) continue;
      if (s >= warm) { sum[c] += n; for (int i : l) { seen[c]++; size_t j = G.cnt[c] < KEEP ? G.cnt[c]++ : size_t(r.u() * seen[c]); if (j < size_t(KEEP)) { float *q = &G.v[3 * (size_t(c) * KEEP + j)]; q[0] = p[i].u; q[1] = p[i].v; q[2] = p[i].w; } } }
      if (n < 2 || vol[c] <= 0) continue;
      D w = 1 / (perc * vol[c]), top = rate(gmax[c]) * w * PSCALE; int m = int(0.5 * n * (n - 1) * top + r.u());
      for (int q = 0; q < m; q++) {
        int i = l[int(r.u() * n)], j = l[int(r.u() * n)]; if (i == j) continue;
        D g2 = pow(p[i].u - p[j].u, 2) + pow(p[i].v - p[j].v, 2) + pow(p[i].w - p[j].w, 2);
        gmax[c] = std::max(gmax[c], g2);
        if (r.u() * top < rate(g2) * w * PSCALE) { D z[3] = {p[j].u, p[j].v, p[j].w}; deflect(p[i], z, r); p[j].u = z[0]; p[j].v = z[1]; p[j].w = z[2]; }
      }
    }
  }
  for (int c = 0; c < NC; c++) if (vol[c] > 0) G.n[c] = sum[c] / steps / perc / vol[c];
  drag = pay / steps / (perc / (DX * DX));  // per free-stream density
}
// which: accumulators per control. FD, order with hit weights, order at the edge, lift, tangential lift,
// phase correction, silhouette, rotation; then nominal J, hits
enum { FD, ORD, EDGE, LIFT, SIDE, SIL, ROT, WOULD, WEDGE, NT };
struct Acc { D t[NT][NW], J, hits, n, m[K][K], b[3][K], s[NW][K], r[NW][K], a[NW][K], ph[2]; };
inline void modes(D th, D *f, D *g) { f[0] = 1; g[0] = 0; for (int i = 1; i <= MODES; i++) { D c = std::cos(i * th), s = std::sin(i * th); f[2 * i - 1] = c; f[2 * i] = s; g[2 * i - 1] = -i * s; g[2 * i] = i * c; } }
int main(int c, char **a) {
  const bool FDONLY = getenv("FDONLY");  // the switched difference alone
  const bool FLANK = getenv("FLANK");  // spend the samples on the side control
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
  D fx = U * YH, fy = CB / (2 * std::sqrt(PI)) * (XE - XL), face = fx + 2 * fy;  // free-stream particles entering per step at unit density
  printf("bg %s U %.5f CW %.5f drag/(rho U^2 D/2) %.4f\n", a[1], U, CW, drag0 / (U * U * R));
  for (int k = 0; k <= 12; k++) { D th = PI * (1 - k / 12.), x = CX + (R + .02) * std::cos(th), y = CY + (R + .02) * std::sin(th); int q = cell(x, y); D pr = 0; Rng r(3, k); for (int i = 0; i < 4000; i++) { P e; emit(e, std::cos(th), std::sin(th), r); float *z = &G.v[3 * (size_t(q) * KEEP + int(r.u() * std::max(G.cnt[q], 1)))]; pr += G.n[q] * rate(pow(e.u - z[0], 2) + pow(e.v - z[1], 2) + pow(e.w - z[2], 2)); } printf("layer theta %.0f n %.2f collisions/step of a re-emitted particle %.3f\n", th * 180 / PI, G.n[q], pr / 4000); }
  fflush(stdout);
  const int NB = 48; vector<Acc> A(NB); for (auto &q : A) memset(&q, 0, sizeof q);
  double t1 = omp_get_wtime();
#pragma omp parallel num_threads(nt)
  {
#pragma omp for schedule(dynamic, 1)
    for (int b = 0; b < NB; b++) {
      Acc &q = A[b]; double ts = omp_get_wtime(); D budget = secs * nt / NB; Rng ini(1000 + b + 1000 * seed, 5);
      for (uint64_t it = 0; (it & 63) || omp_get_wtime() - ts < budget; it++) {
        uint64_t key = (uint64_t(b + 1 + 100 * seed) << 40) + it * 64; P p; D g1, g2, g3, g4;
        D side = ini.u() * face;
        if (side > fx) { ini.nn(g1, g2); p.u = U + CB / M_SQRT2 * g1; p.w = CB / M_SQRT2 * g2; p.v = CB * std::sqrt(-std::log(ini.u())); bool up = side > fx + fy; p.y = p.v * ini.u(); if (up) { p.y = YH - p.y; p.v = -p.v; } p.x = XL + (XE - XL) * ini.u(); }
        else { do { ini.nn(g1, g2); ini.nn(g3, g4); p.u = U + CB / M_SQRT2 * g1; } while (p.u <= 0 || ini.u() * (U + 4 * CB) > p.u);
        p.v = CB / M_SQRT2 * g2; p.w = CB / M_SQRT2 * g3; p.y = YH * ini.u(); p.x = XL + p.u * ini.u(); } q.n++;
        bool branched = false; Body B[2 * NW]; P z[2 * NW];
        for (int k = 0; k < 6000; k++) {
          Rng ra(key, 2 * k), rb(key, 2 * k + 1); D x = p.x - CX, y = p.y - CY;
          if (!branched && std::hypot(x, y) < R + 2 * h + std::hypot(p.u, p.v)) {
            branched = true;
            for (int i = getenv("NOFD") ? 2 * NW : FLANK ? 6 : 0; i < 2 * NW; i++) {
              Body bd = {i & 1 ? -h : h, i / 2}; P e = p; D pay = 0;
              for (int l = k; l < 6000; l++) { Rng u(key, 2 * l), w(key, 2 * l + 1); pay += fly(e, 1, bd, u); if (gone(e)) break; collide(e, w); }
              q.t[FD][i / 2] += (i & 1 ? -pay : pay) / (2 * h);
            }
          }
          // near miss
          D aa = p.u * p.u + p.v * p.v, tf = -(x * p.u + y * p.v) / aa; const D BAND = getenv("BAND") ? atof(getenv("BAND")) : .08; Rng ex(key + 7, k);
          if (!FDONLY && tf > 0 && tf < 1) { D fx = x + tf * p.u, fy = y + tf * p.v, r = std::hypot(fx, fy), s = r - R; if (s > 0 && s < BAND) {
            D cc = fx / r, ss = fy / r; P m = p, e = p; m.x = CX + fx; m.y = CY + fy; e.x = CX + R * cc; e.y = CY + R * ss;
            D g = 0; const int REP = FLANK ? 4 : 1;
            for (int o = 0; o < REP; o++) { uint64_t ky = ex.next(); emit(e, cc, ss, ex); g += (p.u - e.u + value(e, 1 - tf, ky, O) - value(m, 1 - tf, ky, O)) / REP; }
            g *= (4 - 6 * s / BAND) / BAND;
            for (int j = 0; j < NW; j++) q.t[SIL][j] += g * wfun(j, cc, ss); } }
          Hit H; q.J += fly(p, 1, O, ra, &H);
          if (H.ok && FDONLY) q.hits++;
          else if (H.ok) {
            q.hits++; D nx = H.nx, ny = H.ny, vn = H.u * nx + H.v * ny, vt = -H.u * ny + H.v * nx; vn = std::min(vn, -.002 * std::sqrt(H.u * H.u + H.v * H.v));
            q.ph[0] += H.t; P W; W.x = CX + R * nx * (1 + 1e-9); W.y = CY + R * ny * (1 + 1e-9); uint64_t ky = ex.next();
            D W1 = 1; if (FLANK) { D pr = std::min(1.0, std::max(.08, 1.5 * std::pow(ny, 4))); if (ex.u() > pr) goto skip; W1 = 1 / pr; }
            {
            // order: collision of the incoming state at the wall (forced, weighted)
            P i0 = W; i0.u = H.u; i0.v = H.v; i0.w = H.w; P i1 = i0; Rng rc(ky, 91); D cin = force(i1, rc); if (cin > 0) cin *= value(i1, 1, ky + 1, O) - value(i0, 1, ky + 1, O);
            // value after a re-emission, Fourier in the angle
            P e = W; Rng re(ky, 92); emit(e, nx, ny, re); D v3[3], th = std::atan2(ny, nx), f[K], g[K]; modes(th, f, g);
            v3[0] = -e.u + value(e, 1 - H.t, ky + 2, O);
            // half-normal draw of v_n (weight fl): lift, tangential lift and rotation of the emission
            D z1, z2, z3, z4; Rng rl(ky, 93); rl.nn(z1, z2); rl.nn(z3, z4); D gn = std::fabs(z1) * CW / M_SQRT2, gt = z2 * CW / M_SQRT2, fl = std::sqrt(PI) / CW, tl = rl.u();
            P l0 = W; l0.u = gn * nx - gt * ny; l0.v = gn * ny + gt * nx; l0.w = z3 * CW / M_SQRT2; P l1 = l0, lg = l0; lg.u = -gt * ny; lg.v = gt * nx;
            D cout = force(l1, rl); if (cout > 0) cout *= value(l1, 1, ky + 3, O) - value(l0, 1, ky + 3, O);
            if (FLANK && W1 < 4) { const int REP = 6; for (int o = 1; o < REP; o++) { rl.nn(z1, z2); rl.nn(z3, z4); D an = std::fabs(z1) * CW / M_SQRT2, at = z2 * CW / M_SQRT2; P r0 = W; r0.u = an * nx - at * ny; r0.v = an * ny + at * nx; r0.w = z3 * CW / M_SQRT2; P r1 = r0; D z = force(r1, rl); if (z > 0) cout += z * (value(r1, 1, ky + 9 + o, O) - value(r0, 1, ky + 9 + o, O)); } cout /= REP; }
            D vl = value(l0, tl, ky + 4, O), vg = value(lg, tl, ky + 4, O);
            v3[1] = gt * vl; D turnv = 2 / (std::sqrt(PI) * CW) * gt * gt * vg - gn * vl, rot = fl * gt * (vl - l0.u);
            v3[2] = value(e, tl, ky + 5, O) - value(e, 1, ky + 5, O);
            for (int i = 0; i < K; i++) { for (int j = 0; j < 3; j++) q.b[j][i] += W1 * f[i] * v3[j]; for (int j = 0; j < K; j++) q.m[i][j] += W1 * f[i] * f[j]; }
            for (int j = 0; j < NW; j++) {
              D w = W1 * wfun(j, nx, ny); q.t[ORD][j] += w * cin / vn; q.t[EDGE][j] += w * cin / vn * (6 * H.t - 2); q.t[LIFT][j] -= w * cout * fl;
              q.t[SIDE][j] += w * fl / R * turnv; q.t[ROT][j] -= W1 * dwfun(j, nx, ny) / R * rot;
              for (int i = 0; i < K; i++) { q.s[j][i] += w * vt / vn / R * g[i]; q.r[j][i] -= w * fl / R * g[i]; q.a[j][i] -= w * (12 * H.t - 6) / vn * f[i]; }
            }
            }
            skip:;
          }
          if (gone(p)) break;
          // the same order term over the slots the collision acts on: those that would hit in the next move
          if (!FDONLY) { D x2 = p.x - CX, y2 = p.y - CY, t2 = hit(p, x2, y2, 1, O); if (t2 >= 0) {
            D nx = (x2 + t2 * p.u) / R, ny = (y2 + t2 * p.v) / R, pr = FLANK ? std::min(1.0, std::max(.08, 1.5 * std::pow(ny, 4))) : 1;
            if (ex.u() < pr) { P i0 = p; i0.x = CX + R * nx * (1 + 1e-9); i0.y = CY + R * ny * (1 + 1e-9); P i1 = i0; uint64_t ky = ex.next(); Rng rc(ky, 95); D cin = force(i1, rc);
              if (cin > 0) cin *= value(i1, 1, ky + 20, O) - value(i0, 1, ky + 20, O);
              D vn = std::min(p.u * nx + p.v * ny, -.002 * std::hypot(p.u, p.v));
              for (int j = 0; j < NW; j++) { D z = wfun(j, nx, ny) * cin / vn / pr; q.t[WOULD][j] += z; q.t[WEDGE][j] += z * (4 - 6 * t2); } } } }
          collide(p, rb);
        }
      }
    }
  }
  for (auto &q : A) { printf("batch %.0f %.10g %.10g %.10g", q.n, q.J, q.hits, q.ph[0]); for (auto &t : q.t) for (D v : t) printf(" %.10g", v); for (auto &t : q.m) for (D v : t) printf(" %.10g", v); for (auto *z : {q.b, q.s, q.r, q.a}) for (int i = 0; i < (z == q.b ? 3 : NW); i++) for (int j = 0; j < K; j++) printf(" %.10g", z[i][j]); printf("\n"); }
  printf("face %.10g\n", face); fprintf(stderr, "bed %.0f s\n", omp_get_wtime() - t1);
}
