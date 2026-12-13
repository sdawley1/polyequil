// The arithmetic of the aligning field for one segment, without LAMMPS.
//
// U_s = -h P2(u_s . n) for a segment of separation del = x_last - x_first,
// u_s = del / |del|, n a unit vector. fix orient/field (fix_orient_field.cpp)
// calls polyequil_orient_segment for every segment; polyequil loads the
// same source, compiled on its own into a shared library, through ctypes
// (polyequil.orientational_susceptibility.native) and checks it against the
// Python reference field.py. The functions have C linkage and plain double
// arrays so that any language can call them, and a polyequil_ prefix so that
// a LAMMPS plugin, which is loaded with global symbols, never binds another
// library's function of the same name in their place.
//
// Andrea Aude, 12/2026. Part of polyequil (MIT license).

#ifndef POLYEQUIL_ORIENT_KERNEL_H
#define POLYEQUIL_ORIENT_KERNEL_H

#include <cstddef>

extern "C" {

// One segment. axis must have unit length. On return, force holds the force
// on the segment's last atom, 3 h c (n - c u) / r with c = u . n (the first
// atom gets the opposite), energy holds -h P2(c), and uu the products u_a u_b
// as xx, yy, zz, xy, xz, yz. Returns 0, or 1 without writing any output if
// the segment has zero length (its orientation is undefined).
int polyequil_orient_segment(const double del[3], const double axis[3], double strength,
                             double force[3], double *energy, double uu[6]);

// n segments: del, force and uu are row-major arrays of shape (n, 3), (n, 3)
// and (n, 6), energy has n entries. Returns n, or the index of the first
// segment of zero length, where it stops.
std::size_t polyequil_orient_segments(std::size_t n, const double *del,
                                      const double axis[3], double strength, double *force,
                                      double *energy, double *uu);
}

#endif
