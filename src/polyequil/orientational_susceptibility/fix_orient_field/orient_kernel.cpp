// The aligning field of one segment: see orient_kernel.h.
//
// The expressions are those fix orient/field used inline before they moved
// here; keep their order of operations, since the fix's forces depend on it
// to the last bit.
//
// Andrea Aude, 12/2026. Part of polyequil (MIT license).

#include "orient_kernel.h"

#include <cmath>

int polyequil_orient_segment(const double del[3], const double axis[3], double strength,
                             double force[3], double *energy, double uu[6])
{
  const double r = std::sqrt(del[0] * del[0] + del[1] * del[1] + del[2] * del[2]);
  if (r == 0.0) return 1;
  const double u[3] = {del[0] / r, del[1] / r, del[2] / r};
  const double c = u[0] * axis[0] + u[1] * axis[1] + u[2] * axis[2];

  // force on the last atom: 3 h c (n - c u) / r; the opposite on the first
  const double pre = 3.0 * strength * c / r;
  for (int k = 0; k < 3; k++) force[k] = pre * (axis[k] - c * u[k]);

  *energy = -strength * (1.5 * c * c - 0.5);
  uu[0] = u[0] * u[0];
  uu[1] = u[1] * u[1];
  uu[2] = u[2] * u[2];
  uu[3] = u[0] * u[1];
  uu[4] = u[0] * u[2];
  uu[5] = u[1] * u[2];
  return 0;
}

std::size_t polyequil_orient_segments(std::size_t n, const double *del,
                                      const double axis[3], double strength, double *force,
                                      double *energy, double *uu)
{
  for (std::size_t s = 0; s < n; s++)
    if (polyequil_orient_segment(del + 3 * s, axis, strength, force + 3 * s, energy + s,
                                 uu + 6 * s))
      return s;
  return n;
}
