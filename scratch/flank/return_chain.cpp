// Tagged first scatter and next wall return in a locally frozen gas patch.
// All distances in m, velocities in m/s. No integration at individual pair
// events.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
using namespace std;
struct Gas {
  double x, y, z, w;
};
struct Cap {
  double a[4], mid, r;
  // antiderivative of the angular density times streamwise impulse
  double eval(double t) const {
    return t * (a[0] + t * (a[1] + t * (a[2] + t * a[3])));
  }
  double through(double distance_over_dt, int moves) const {
    if (moves <= 0 || r < 1.e-10)
      return 0;
    double hi = (-distance_over_dt / moves - mid) / r;
    return hi <= -1 ? 0 : eval(min(1., hi)) - eval(-1.);
  }
};
Cap cap(double nx, double ny, double vx, double vy, double vz, Gas b, double cw,
        double diffuse) {
  double x = .5 * (vx - b.x), y = .5 * (vy - b.y), z = .5 * (vz - b.z);
  double r = sqrt(x * x + y * y + z * z),
         c = (x * nx + y * ny) / max(1.e-10, r);
  // Ar alpha=1.4. Retain Legendre moments 0,1,2. Integrate azimuth exactly.
  double p = 1. / 6., q = p * (-.6) / 3.4;
  double f0 = .5 * (1 - 1.25 * q * (3 * c * c - 1)), f1 = 1.5 * p * c,
         f2 = 1.875 * q * (3 * c * c - 1);
  double h = .5 * (vx + b.x) - cw * nx, l = r * nx;
  double t = x - r * c * nx, g0 = .75 * p * t, g1 = 3.75 * q * t * c;
  // For a specular bounce the tangential impulse vanishes. The normal
  // contribution is twice the incoming normal momentum, exactly zero at
  // grazing.
  const double mid = .5 * ((vx + b.x) * nx + (vy + b.y) * ny);
  h = diffuse * h + (1 - diffuse) * 2 * mid * nx;
  l *= 2 - diffuse;
  g0 *= diffuse;
  g1 *= diffuse;
  return {{f0 * h + g0, (f1 * h + f0 * l + g1) / 2, (f2 * h + f1 * l - g0) / 3,
           (f2 * l - g1) / 4},
          .5 * ((vx + b.x) * nx + (vy + b.y) * ny),
          r};
}
// Sum the cap polynomial by parts. There is one suffix table per
// query, shared by all local partner classes and all possible scatter times.
using Row = array<double, 5>;
Row expand(const Cap &f) {
  double t = -f.mid / f.r, q = -1 / f.r;
  const auto &a = f.a;
  return {f.eval(t) - f.eval(-1),
          q * (a[0] + t * (2 * a[1] + t * (3 * a[2] + t * 4 * a[3]))),
          q * q * (a[1] + t * (3 * a[2] + 6 * t * a[3])),
          q * q * q * (a[2] + 4 * t * a[3]), q * q * q * q * a[3]};
}
double interval(const Cap &f, const Row &poly, const vector<Row> &suffix,
                const vector<double> &powers, double loss, double d, int start,
                int end) {
  // v_n > 0 ensures mid+r >= 0. The upper cosine therefore never exceeds 1.
  double edges = powers[end - 1] * f.through(d, end) -
                 powers[start - 1] * f.through(d, start - 1);
  int l = max(start, 1 + int(d / (f.r - f.mid)));
  if (l >= end)
    return edges;
  double sum = 0;
  for (int n = 4; n >= 0; --n)
    sum = sum * d + poly[n] * (suffix[l][n] - suffix[end][n]);
  return edges + loss * sum;
}
int nextwidth(int i, int fine) { return fine ? 1 : max(1, i / 2); }
extern "C" void wall_chain(int N, int B, int first, int last, int fine,
                           double dt, double cw, double omega, double diffuse,
                           const double *X, const double *V, const Gas *gas,
                           double *out) {
  vector<Row> suffix(last + 2);
  vector<double> powers(last + 1, 1.);
  for (int i = 0; i < N; i++) {
    double x = X[2 * i] - 5, y = X[2 * i + 1] - 5, R = hypot(x, y), nx = x / R,
           ny = y / R;
    double vx = V[3 * i], vy = V[3 * i + 1], vz = V[3 * i + 2],
           vn = nx * vx + ny * vy;
    double rate = 0, weights[32];
    Cap caps[32];
    for (int b = 0; b < B; b++) {
      Gas g = gas[i * B + b];
      caps[b] = cap(nx, ny, vx, vy, vz, g, cw, diffuse);
      weights[b] = g.w * pow(4 * caps[b].r * caps[b].r, 1 - omega);
      rate += weights[b];
    }
    double now = 0, total = 0, immediate = 0;
    if (rate > 0 && last > 0) {
      bool fast = fine == 2 && vn >= 0.;
      Row poly[32];
      double loss = -expm1(-rate);
      if (fast) {
        for (int b = 0; b < B; b++)
          if (caps[b].r > 1.e-10)
            poly[b] = expand(caps[b]);
        double s = exp(-rate);
        for (int k = 1; k <= last; k++)
          powers[k] = powers[k - 1] * s;
        for (int k = last; k > 0; k--) {
          double term = powers[k - 1];
          for (int n = 0; n < 5; n++) {
            suffix[k][n] = suffix[k + 1][n] + term;
            term /= k;
          }
        }
      }
      // j outgoing free moves before scattering, k incoming moves after.
      // Group contiguous j and k intervals. Retain the exact reward edges.
      for (int j = 0; j < last;) {
        int count = min(last - j, nextwidth(j, fine));
        int a = j + (count - 1) / 2;
        double collision =
            fast ? powers[j] * loss / rate
                 : exp(-rate * j) * (-expm1(-rate * count)) / rate;
        double d = max(0., (R - 3) / dt + a * vn);
        int start = max(1, first - a), end = last - a;
        for (int b = 0; b < B; b++) {
          const auto &f = caps[b];
          if (weights[b] == 0 || f.r < 1.e-10 || d >= (f.r - f.mid) * end)
            continue;
          double prev = f.through(d, start - 1), sum = 0;
          if (fast)
            sum = interval(f, poly[b], suffix, powers, loss, d, start, end);
          else
            for (int k = start; k <= end;) {
              int m = min(end, k + nextwidth(k, fine) - 1);
              double val = f.through(d, m);
              sum += exp(-rate * (.5 * (k + m) - 1)) * (val - prev);
              prev = val;
              k = m + 1;
            }
          double w = weights[b] * collision;
          total += w * sum;
          if (j == 0) {
            now += w * sum;
            if (start == 1)
              immediate += w * f.through(d, 1);
          }
        }
        j += count;
      }
    }
    out[3 * i] = immediate;
    out[3 * i + 1] = now;
    out[3 * i + 2] = total;
  }
}

extern "C" void chain(int n, int b, int first, int last, int fine, double dt,
                      double cw, double omega, const double *x, const double *v,
                      const Gas *gas, double *out) {
  wall_chain(n, b, first, last, fine, dt, cw, omega, 1., x, v, gas, out);
}
