// VSS collision pullback for local wall-frame functions piecewise affine in
// normal speed and affine in (tangential velocity, total speed squared).
#include <algorithm>
#include <cmath>
using namespace std;

// Two one-sided grids, each containing its own zero. Interpolate at fixed
// total energy so the collision invariants are represented even off grid.
template <int M>
static void deposit(double *row, const double *grid, int n, double scale,
                    double u, double mass, double tangent, double transverse,
                    double energy) {
  int side = signbit(u) ? n : 0;
  double a = abs(u);
  int i = clamp(int(upper_bound(grid, grid + n, a) - grid) - 1, 0, n - 2);
  double t = (a - grid[i]) / (grid[i + 1] - grid[i]);
  for (int k = i; k <= i + 1; k++) {
    double m2 = (energy - mass * grid[k] * grid[k]) / (scale * scale);
    double m1 = tangent / scale, w = k == i ? 1 - t : t;
    double *b = row + M * (side + k);
    b[0] += w * (mass - m2);
    if constexpr (M == 3) {
      b[1] += w * .5 * (m2 + m1);
      b[2] += w * .5 * (m2 - m1);
    } else {
      // Three vertices of a regular triangle in the tangent plane.
      const double z = sqrt(3.) * transverse / scale;
      b[1] += w * (m2 + 2 * m1) / 3;
      b[2] += w * (m2 - m1 + z) / 3;
      b[3] += w * (m2 - m1 - z) / 3;
    }
  }
}

// gas rows are (normal, tangent, out-of-plane, density * dt * VSS prefactor).
template <int M>
static void build(int rows, int bins, int n, double scale, double omega,
                  double alpha, const double *grid, const double *gas,
                  double *tag, double *other) {
  const int dim = 2 * M * n;
  const double p = (alpha - 1) / (alpha + 1), q = p * (alpha - 2) / (alpha + 2);
  const double pts[] = {-sqrt(.6), 0, sqrt(.6)},
               wt[] = {5. / 9, 8. / 9, 5. / 9};
  for (int patch = 0; patch < rows; patch++, gas += bins * 4) {
    for (int j = 0; j < dim; j++, tag += dim, other += dim) {
      const int a = j % M;
      double vn = (j < M * n ? 1 : -1) * grid[(j / M) % n],
             vt = a == 0   ? 0
                  : a == 1 ? scale
                           : -scale / (M - 2),
             vz = a < 2 || M == 3 ? 0 : (a == 2 ? 1 : -1) * sqrt(.75) * scale;
      for (int k = 0; k < bins; k++) {
        auto b = gas + 4 * k;
        if (!b[3])
          continue;
        double mn = .5 * (vn + b[0]), mt = .5 * (vt + b[1]),
               mz = .5 * (vz + b[2]);
        double x = vn - mn, y = vt - mt, z = vz - mz,
               r = sqrt(x * x + y * y + z * z);
        if (r < 1.e-12)
          continue;
        double rate = b[3] * pow(4 * r * r, 1 - omega);
        tag[j] -= rate;
        deposit<M>(other, grid, n, scale, b[0], -rate, -rate * b[1],
                   -rate * b[2],
                   -rate * (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]));
        double c = x / r;
        // Integrate in the normal cosine t. Split at all normal grid knots
        // (including the grazing jump). Opposite direction for partner gain.
        for (int branch : {1, -1}) {
          auto row = branch == 1 ? tag : other;
          for (int side : {-1, 1}) {
            for (int h = 0; h < n - 1; h++) {
              double lo =
                  side > 0 ? grid[h] : (h == n - 2 ? -INFINITY : -grid[h + 1]);
              double hi =
                  side < 0 ? -grid[h] : (h == n - 2 ? INFINITY : grid[h + 1]);
              double a = max(-1., (lo - mn) / r), d = min(1., (hi - mn) / r);
              if (a >= d)
                continue;
              for (int l = 0; l < 3; l++) {
                double t = (a + d + (d - a) * pts[l]) * .5;
                double f = .5 * (1 + branch * 3 * p * c * t +
                                 1.25 * q * (3 * c * c - 1) * (3 * t * t - 1));
                double g = (.75 * branch * p + 3.75 * q * c * t) * (1 - t * t);
                double mass = rate * .5 * (d - a) * wt[l], u = mn + r * t;
                double et =
                    (mn * mn + mt * mt + mz * mz + r * r + 2 * mn * r * t) * f +
                    2 * (mt * y + mz * z) * g;
                deposit<M>(row, grid, n, scale, u, mass * f,
                           mass * (mt * f + y * g), mass * (mz * f + z * g),
                           mass * et);
              }
            }
          }
        }
      }
    }
  }
}

extern "C" void collision(int rows, int bins, int n, double scale, double omega,
                          double alpha, const double *grid, const double *gas,
                          double *tag, double *other) {
  build<3>(rows, bins, n, scale, omega, alpha, grid, gas, tag, other);
}

extern "C" void collision3d(int rows, int bins, int n, double scale,
                            double omega, double alpha, const double *grid,
                            const double *gas, double *tag, double *other) {
  build<4>(rows, bins, n, scale, omega, alpha, grid, gas, tag, other);
}
