// Registers fix orient/field when LAMMPS loads this library: plugin load <file>.
//
// Andrea Aude, 12/2026. Part of polyequil (MIT license).

#include "lammpsplugin.h"

#include "version.h"

#include "fix_orient_field.h"

using namespace LAMMPS_NS;

static Fix *orient_field_creator(LAMMPS *lmp, int argc, char **argv)
{
  return new FixOrientField(lmp, argc, argv);
}

extern "C" void lammpsplugin_init(void *lmp, void *handle, void *regfunc)
{
  lammpsplugin_t plugin;
  lammpsplugin_regfunc register_plugin = (lammpsplugin_regfunc) regfunc;

  plugin.version = LAMMPS_VERSION;
  plugin.style = "fix";
  plugin.name = "orient/field";
  plugin.info = "polyequil aligning field -h sum P2(u.n) over bonds";
  plugin.author = "Andrea Aude";
  plugin.creator.v2 = (lammpsplugin_factory2 *) &orient_field_creator;
  plugin.handle = handle;
  (*register_plugin)(&plugin, lmp);
}
