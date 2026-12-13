// fix orient/field: the aligning field of the orientational susceptibility.
//
//   fix ID group orient/field h nx ny nz [nseg n_s]
//
// Adds U = -h sum_s P2(u_s . n) over every segment whose two atoms are in
// the group, u_s being the segment's unit vector and n the direction
// (nx, ny, nz), normalized here. The definition is polyequil's
// (conventions.ALIGNING_FIELD); field.py next to this directory is the
// reference implementation this fix is tested against.
//
// nseg = 1 (the default): the segments are the bonds, taken from the bond
// list. nseg = n_s > 1: a segment joins the atoms with IDs i and i + n_s of
// one molecule, for every such i (polyequil's SEGMENT_DEFINITION). That
// needs an atom map, molecule IDs, atom IDs that are consecutive along every
// chain (checked), segments shorter than half the box, and, on several
// processes, a ghost cutoff longer than the longest segment (comm_modify
// cutoff; a segment whose second atom is out of reach is an error).
//
// Global scalar: the field energy U (extensive). Global vector, 6 values:
// the mean order tensor sum_s (u_s u_s - I/3) / N_s as xx, yy, zz, xy, xz, yz.
// fix_modify energy yes adds U to the potential energy; fix_modify virial
// yes adds the field's virial, which is traceless (the force on a bond is
// perpendicular to it) and not symmetric (the field exerts a torque): the
// stored xy component is r_x F_y.
//
// The arithmetic of one segment is orient_kernel.cpp, shared with
// polyequil.orientational_susceptibility.native, which calls it from Python.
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

#include <vector>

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
  static constexpr int NSUM = 8;    // energy, six sums of u u, segment count
  double strength;                  // h
  double axis[3];                   // n, unit length
  tagint nseg;                      // n_s: atom-ID offset of a segment's ends
  std::vector<tagint> last_tag;     // per molecule ID: its highest atom ID
  double local[NSUM], total[NSUM];  // this process, all processes
  bool reduced;                     // total is current
  int nmax;                         // allocated length of ffield
  double **ffield;                  // field force on owned and ghost atoms

  void find_chain_ends();
  void add_bonds(int);
  void add_long_segments();
  void add_segment(int, int, const double *, bool, bool);
  void reduce();
};

}    // namespace LAMMPS_NS

#endif
#endif
