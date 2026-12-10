// fix orient/field: see fix_orient_field.h.
//
// Andrea Aude, 12/2026. Part of polyequil (MIT license).

#include "fix_orient_field.h"

#include "atom.h"
#include "comm.h"
#include "domain.h"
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
    Fix(lmp, narg, arg), nseg(1), reduced(false), nmax(0), ffield(nullptr)
{
  if (narg != 7 && narg != 9)
    error->all(FLERR, "Illegal fix orient/field command: expected h nx ny nz [nseg n_s]");
  if (narg == 9) {
    if (strcmp(arg[7], "nseg") != 0)
      error->all(FLERR, "Illegal fix orient/field command: unknown keyword {}", arg[7]);
    nseg = utils::tnumeric(FLERR, arg[8], false, lmp);
    if (nseg < 1) error->all(FLERR, "Fix orient/field: nseg must be at least 1, got {}", arg[8]);
  }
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
  // a segment's second atom may be a ghost: its force goes back to the owner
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
  if (nseg > 1) {
    if (!atom->molecule_flag)
      error->all(FLERR, "Fix orient/field with nseg > 1 needs molecule IDs");
    if (atom->map_style == Atom::MAP_NONE)
      error->all(FLERR, "Fix orient/field with nseg > 1 needs an atom map, see atom_modify");
    find_chain_ends();
  }
}

/* ----------------------------------------------------------------------
   Highest atom ID of every molecule, over all processes: it says which atoms
   start a segment of nseg bonds, so a second atom that is missing on a
   process is an error and never taken for a chain end. Segments by atom ID
   only make sense if a chain's atom IDs are consecutive, which is checked.
------------------------------------------------------------------------- */

void FixOrientField::find_chain_ends()
{
  const tagint *const tag = atom->tag;
  const tagint *const molecule = atom->molecule;
  const int nlocal = atom->nlocal;

  tagint top_here = 0, top = 0;
  for (int i = 0; i < nlocal; i++)
    if (molecule[i] > top_here) top_here = molecule[i];
  MPI_Allreduce(&top_here, &top, 1, MPI_LMP_TAGINT, MPI_MAX, world);

  const int count = static_cast<int>(top) + 1;
  std::vector<tagint> low(count, MAXTAGINT), high(count, 0), size(count, 0);
  for (int i = 0; i < nlocal; i++) {
    const tagint m = molecule[i];
    if (m <= 0) continue;
    if (tag[i] < low[m]) low[m] = tag[i];
    if (tag[i] > high[m]) high[m] = tag[i];
    size[m]++;
  }
  std::vector<tagint> first_tag(count, MAXTAGINT), total_size(count, 0);
  last_tag.assign(count, 0);
  MPI_Allreduce(low.data(), first_tag.data(), count, MPI_LMP_TAGINT, MPI_MIN, world);
  MPI_Allreduce(high.data(), last_tag.data(), count, MPI_LMP_TAGINT, MPI_MAX, world);
  MPI_Allreduce(size.data(), total_size.data(), count, MPI_LMP_TAGINT, MPI_SUM, world);

  for (int m = 1; m < count; m++)
    if (total_size[m] > 0 && total_size[m] != last_tag[m] - first_tag[m] + 1)
      error->all(FLERR,
                 "Fix orient/field: molecule {} has {} atoms but atom IDs from {} to {}; "
                 "with nseg > 1 the atom IDs of a chain must be consecutive",
                 m, total_size[m], first_tag[m], last_tag[m]);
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
  double **f = atom->f;
  const int nlocal = atom->nlocal;
  const int nall = nlocal + atom->nghost;

  if (atom->nmax > nmax) {
    memory->destroy(ffield);
    nmax = atom->nmax;
    memory->create(ffield, nmax, 3, "orient/field:ffield");
  }
  if (nall > 0) memset(&ffield[0][0], 0, sizeof(double) * 3 * nall);
  memset(local, 0, sizeof(local));
  reduced = false;
  v_init(vflag);

  const int newton_bond = force->newton_bond;
  if (nseg == 1)
    add_bonds(newton_bond);
  else
    add_long_segments();

  // forces put on ghost atoms go back to the processes that own them
  if (newton_bond || nseg > 1) comm->reverse_comm(this);
  for (int i = 0; i < nlocal; i++)
    for (int k = 0; k < 3; k++) f[i][k] += ffield[i][k];
}

/* ----------------------------------------------------------------------
   nseg = 1: the segments are the bonds of the bond list
------------------------------------------------------------------------- */

void FixOrientField::add_bonds(int newton_bond)
{
  double **x = atom->x;
  const int *const mask = atom->mask;
  const int nlocal = atom->nlocal;
  int **bondlist = neighbor->bondlist;

  for (int m = 0; m < neighbor->nbondlist; m++) {
    const int i = bondlist[m][0];
    const int j = bondlist[m][1];
    if (!(mask[i] & groupbit) || !(mask[j] & groupbit)) continue;

    // the bond list holds the two images closest to each other
    const double del[3] = {x[j][0] - x[i][0], x[j][1] - x[i][1], x[j][2] - x[i][2]};

    // with newton_bond off, each process owning one atom of a bond lists
    // it: every process then takes only the share of its own atoms
    add_segment(i, j, del, newton_bond || i < nlocal, newton_bond || j < nlocal);
  }
}

/* ----------------------------------------------------------------------
   nseg > 1: the segment of an owned atom ends at the atom nseg IDs further
   along its chain. The process owning the first atom takes the whole
   segment; the force on a second atom that is a ghost is sent to its owner.
------------------------------------------------------------------------- */

void FixOrientField::add_long_segments()
{
  double **x = atom->x;
  const int *const mask = atom->mask;
  const tagint *const tag = atom->tag;
  const tagint *const molecule = atom->molecule;
  const int nlocal = atom->nlocal;

  for (int i = 0; i < nlocal; i++) {
    const tagint m = molecule[i];
    if (!(mask[i] & groupbit) || m <= 0 || tag[i] + nseg > last_tag[m]) continue;

    const int j = atom->map(tag[i] + nseg);
    if (j < 0)
      error->one(FLERR,
                 "Fix orient/field: atom {} needs atom {} of its chain, which is not on this "
                 "process; increase the ghost cutoff with comm_modify cutoff",
                 tag[i], tag[i] + nseg);
    if (!(mask[j] & groupbit)) continue;

    // any image of atom j will do for the force; the separation is the nearest
    double del[3] = {x[j][0] - x[i][0], x[j][1] - x[i][1], x[j][2] - x[i][2]};
    domain->minimum_image(FLERR, del);
    add_segment(i, j, del, true, true);
  }
}

/* ----------------------------------------------------------------------
   One segment from atom i to atom j, del = x_j - x_i. take_i and take_j say
   whether this process adds the force on that atom; the segment's energy,
   order and virial are counted here in the same proportion.
------------------------------------------------------------------------- */

void FixOrientField::add_segment(int i, int j, const double *del, bool take_i, bool take_j)
{
  const double r = sqrt(del[0] * del[0] + del[1] * del[1] + del[2] * del[2]);
  if (r == 0.0) error->one(FLERR, "Fix orient/field: a segment has zero length");
  const double u[3] = {del[0] / r, del[1] / r, del[2] / r};
  const double c = u[0] * axis[0] + u[1] * axis[1] + u[2] * axis[2];

  // force on atom j: 3 h c (n - c u) / r; the opposite on atom i
  const double pre = 3.0 * strength * c / r;
  const double fj[3] = {pre * (axis[0] - c * u[0]), pre * (axis[1] - c * u[1]),
                        pre * (axis[2] - c * u[2])};
  if (take_i)
    for (int k = 0; k < 3; k++) ffield[i][k] -= fj[k];
  if (take_j)
    for (int k = 0; k < 3; k++) ffield[j][k] += fj[k];

  const int owned = (take_i ? 1 : 0) + (take_j ? 1 : 0);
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
    if (!take_i) list[0] = j;
    v_tally(owned, list, 2.0, v);
  }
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
  if (total[7] == 0.0) error->all(FLERR, "Fix orient/field: no segment in the fix group");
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
