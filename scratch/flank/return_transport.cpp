// Outgoing characteristic of a convex disk. The source is dt L*V including
// both particles' gains and losses. No second survival weight is applied.
#include <algorithm>
#include <cmath>
using namespace std;

static double eval(const double *beta, double x, double y, double r,
                   const double *v, double thermal, double h, int column) {
  const double nx = x / r, ny = y / r, xi = clamp(r - 3., 0., .58) / h;
  double a[11] = {1, nx}, radial[] = {1, .5 * xi, exp(-5 * xi), exp(-20 * xi)};
  a[6] = ny;
  for (int j = 2; j <= 5; j++) {
    a[j] = nx * a[j - 1] - ny * a[j + 4];
    a[j + 5] = ny * a[j - 1] + nx * a[j + 4];
  }
  double vn = tanh((nx * v[0] + ny * v[1]) / (2 * thermal));
  double vt = tanh((nx * v[1] - ny * v[0]) / (2 * thermal));
  double u[] = {1,
                vn,
                vt,
                v[0] / thermal,
                tanh(abs(v[2]) / 2),
                vn * vt,
                sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) / thermal};
  double out = 0;
  for (int j = 0; j < 44; j++) {
    double z = 0;
    for (int k = 0; k < 7; k++)
      z += u[k] * beta[2 * (7 * j + k) + column];
    out += a[j / 4] * radial[j % 4] * z;
  }
  return out;
}

extern "C" void propagate_cells(int n, int t, int end, int bin, double dt,
                                double thermal, double h, double inner,
                                double outer, const double *beta,
                                const double *x, const double *v, double *out) {
  for (int i = 0; i < n; i++, x += 2, v += 3, out += 3) {
    double px = x[0] - 5, py = x[1] - 5;
    double prev = 1, source = 0, exit = 0, early = 0;
    // Last move has no later drag. If a characteristic exits the recorded
    // region earlier, match the measured continuation over a band.
    for (int s = t; s < end - 1; s++, px += dt * v[0], py += dt * v[1]) {
      double r = hypot(px, py);
      double f = clamp((outer - (r - 3)) / (outer - inner), 0., 1.);
      double w = min(prev, f * f * (3 - 2 * f));
      const auto *b = beta + 616 * (s / bin);
      if (w < prev)
        exit += (prev - w) * eval(b, px, py, r, v, thermal, h, 0);
      if (w == 0)
        break;
      source += w * eval(b, px, py, r, v, thermal, h, 1);
      if (s - t < 12)
        early = source;
      prev = w;
    }
    out[0] = early;
    out[1] = source;
    out[2] = source + exit;
  }
}
