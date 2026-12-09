// fix orient/field: the aligning field of the orientational susceptibility.
//
//   fix ID group orient/field h nx ny nz
//
// Adds U = -h sum_b P2(u_b . n) over every bond whose two atoms are in the
// group, u_b being the bond's unit vector and n the direction (nx, ny, nz),
// normalized here. The definition is polyequil's
// (conventions.ALIGNING_FIELD); field.py next to this directory is the
// reference implementation this fix is tested against.
//
// Global scalar: the field energy U (extensive). Global vector, 6 values:
// the mean order tensor sum_b (u_b u_b - I/3) / N_b as xx, yy, zz, xy, xz, yz.
// fix_modify energy yes adds U to the potential energy; fix_modify virial
// yes adds the field's virial, which is traceless (the force on a bond is
// perpendicular to it) and not symmetric (the field exerts a torque): the
// stored xy component is r_x F_y.
//
// Andrea Aude, 12/2026. Part of polyequil (MIT license).

#ifdef FIX_CLASS
// clang-format off
FixStyle(orient/field,FixOrientField);
// clang-format on
#else

#ifndef LMP_FIX_ORIENT_FIELD_H
#define LMP_FIX_ORIENT_FIELD_H

#include "fix.h"

namespace LAMMPS_NS {

class FixOrientField : public Fix {
 public:
  FixOrientField(class LAMMPS *, int, char **);
  ~FixOrientField() override;
  int setmask() override;
  void init() override;
  void setup(int) override;
  void min_setup(int) override;
  void post_force(int) override;
  void min_post_force(int) override;
  double compute_scalar() override;
  double compute_vector(int) override;
  int pack_reverse_comm(int, int, double *) override;
  void unpack_reverse_comm(int, int *, double *) override;
  double memory_usage() override;

 private:
  static constexpr int NSUM = 8;    // energy, six sums of u u, bond count
  double strength;                  // h
  double axis[3];                   // n, unit length
  double local[NSUM], total[NSUM];  // this process, all processes
  bool reduced;                     // total is current
  int nmax;                         // allocated length of ffield
  double **ffield;                  // field force on owned and ghost atoms

  void reduce();
};

}    // namespace LAMMPS_NS

#endif
#endif
