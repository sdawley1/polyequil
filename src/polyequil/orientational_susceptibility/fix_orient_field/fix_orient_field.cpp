// fix orient/field: see fix_orient_field.h.
//
// Andrea Aude, 12/2026. Part of polyequil (MIT license).

#include "fix_orient_field.h"

#include "atom.h"
#include "comm.h"
#include "error.h"
#include "force.h"
#include "memory.h"
#include "neighbor.h"
#include "update.h"

#include <cmath>
#include <cstring>

using namespace LAMMPS_NS;
using namespace FixConst;

/* ---------------------------------------------------------------------- */

FixOrientField::FixOrientField(LAMMPS *lmp, int narg, char **arg) :
    Fix(lmp, narg, arg), reduced(false), nmax(0), ffield(nullptr)
{
  if (narg != 7) error->all(FLERR, "Illegal fix orient/field command: expected h nx ny nz");
  strength = utils::numeric(FLERR, arg[3], false, lmp);
  double norm = 0.0;
  for (int k = 0; k < 3; k++) {
    axis[k] = utils::numeric(FLERR, arg[4 + k], false, lmp);
    norm += axis[k] * axis[k];
  }
  if (!std::isfinite(strength) || !std::isfinite(norm) || norm == 0.0)
    error->all(FLERR, "Fix orient/field needs a finite h and a non-zero, finite direction");
  for (int k = 0; k < 3; k++) axis[k] /= sqrt(norm);

  scalar_flag = 1;
  vector_flag = 1;
  size_vector = 6;
  global_freq = 1;
  extscalar = 1;
  extvector = 0;
  energy_global_flag = 1;
  virial_global_flag = 1;
  // a bond's second atom may be a ghost: its force goes back to the owner
  comm_reverse = 3;
  memset(local, 0, sizeof(local));
  memset(total, 0, sizeof(total));
}

/* ---------------------------------------------------------------------- */

FixOrientField::~FixOrientField()
{
  memory->destroy(ffield);
}

/* ---------------------------------------------------------------------- */

int FixOrientField::setmask()
{
  return POST_FORCE | MIN_POST_FORCE;
}

/* ---------------------------------------------------------------------- */

void FixOrientField::init()
{
  if (!atom->molecular || !force->bond)
    error->all(FLERR, "Fix orient/field needs bonds: a molecular system with a bond style");
  if (utils::strmatch(update->integrate_style, "^respa"))
    error->all(FLERR, "Fix orient/field does not support run_style respa");
}

/* ---------------------------------------------------------------------- */

void FixOrientField::setup(int vflag)
{
  post_force(vflag);
}

void FixOrientField::min_setup(int vflag)
{
  post_force(vflag);
}

void FixOrientField::min_post_force(int vflag)
{
  post_force(vflag);
}

/* ---------------------------------------------------------------------- */

void FixOrientField::post_force(int vflag)
{
  double **x = atom->x;
  double **f = atom->f;
  int *mask = atom->mask;
  const int nlocal = atom->nlocal;
  const int nall = nlocal + atom->nghost;
  const int newton_bond = force->newton_bond;
  int **bondlist = neighbor->bondlist;

  if (atom->nmax > nmax) {
    memory->destroy(ffield);
    nmax = atom->nmax;
    memory->create(ffield, nmax, 3, "orient/field:ffield");
  }
  if (nall > 0) memset(&ffield[0][0], 0, sizeof(double) * 3 * nall);
  memset(local, 0, sizeof(local));
  reduced = false;
  v_init(vflag);

  for (int m = 0; m < neighbor->nbondlist; m++) {
    const int i = bondlist[m][0];
    const int j = bondlist[m][1];
    if (!(mask[i] & groupbit) || !(mask[j] & groupbit)) continue;

    // the bond list holds the two images closest to each other
    const double del[3] = {x[j][0] - x[i][0], x[j][1] - x[i][1], x[j][2] - x[i][2]};
    const double r = sqrt(del[0] * del[0] + del[1] * del[1] + del[2] * del[2]);
    if (r == 0.0) error->one(FLERR, "Fix orient/field: a bond has zero length");
    const double u[3] = {del[0] / r, del[1] / r, del[2] / r};
    const double c = u[0] * axis[0] + u[1] * axis[1] + u[2] * axis[2];

    // force on atom j: 3 h c (n - c u) / r; the opposite on atom i
    const double pre = 3.0 * strength * c / r;
    const double fj[3] = {pre * (axis[0] - c * u[0]), pre * (axis[1] - c * u[1]),
                          pre * (axis[2] - c * u[2])};

    // with newton_bond off, each process owning one atom of a bond lists
    // it: every process then takes only the share of its own atoms
    const int owned = newton_bond ? 2 : (i < nlocal) + (j < nlocal);
    if (newton_bond || i < nlocal)
      for (int k = 0; k < 3; k++) ffield[i][k] -= fj[k];
    if (newton_bond || j < nlocal)
      for (int k = 0; k < 3; k++) ffield[j][k] += fj[k];

    const double share = 0.5 * owned;
    local[0] -= share * strength * (1.5 * c * c - 0.5);
    local[1] += share * u[0] * u[0];
    local[2] += share * u[1] * u[1];
    local[3] += share * u[2] * u[2];
    local[4] += share * u[0] * u[1];
    local[5] += share * u[0] * u[2];
    local[6] += share * u[1] * u[2];
    local[7] += share;

    if (evflag) {
      double v[6] = {del[0] * fj[0], del[1] * fj[1], del[2] * fj[2],
                     del[0] * fj[1], del[0] * fj[2], del[1] * fj[2]};
      int list[2] = {i, j};
      if (!newton_bond && i >= nlocal) list[0] = j;
      v_tally(owned, list, 2.0, v);
    }
  }

  if (newton_bond) comm->reverse_comm(this);
  for (int i = 0; i < nlocal; i++)
    for (int k = 0; k < 3; k++) f[i][k] += ffield[i][k];
}

/* ---------------------------------------------------------------------- */

void FixOrientField::reduce()
{
  if (reduced) return;
  MPI_Allreduce(local, total, NSUM, MPI_DOUBLE, MPI_SUM, world);
  reduced = true;
}

/* ---------------------------------------------------------------------- */

double FixOrientField::compute_scalar()
{
  reduce();
  return total[0];
}

/* ---------------------------------------------------------------------- */

double FixOrientField::compute_vector(int n)
{
  reduce();
  if (total[7] == 0.0) error->all(FLERR, "Fix orient/field: no bond in the fix group");
  return total[1 + n] / total[7] - (n < 3 ? 1.0 / 3.0 : 0.0);
}

/* ---------------------------------------------------------------------- */

int FixOrientField::pack_reverse_comm(int n, int first, double *buf)
{
  int m = 0;
  for (int i = first; i < first + n; i++)
    for (int k = 0; k < 3; k++) buf[m++] = ffield[i][k];
  return m;
}

/* ---------------------------------------------------------------------- */

void FixOrientField::unpack_reverse_comm(int n, int *list, double *buf)
{
  int m = 0;
  for (int i = 0; i < n; i++)
    for (int k = 0; k < 3; k++) ffield[list[i]][k] += buf[m++];
}

/* ---------------------------------------------------------------------- */

double FixOrientField::memory_usage()
{
  return 3.0 * nmax * sizeof(double);
}
