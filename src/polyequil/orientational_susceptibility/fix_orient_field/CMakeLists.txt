# Builds fix orient/field as a LAMMPS plugin: orient_field_plugin.so. Its
# per-segment arithmetic is orient_kernel.cpp, which has no LAMMPS headers;
# polyequil.orientational_susceptibility.native compiles that file alone.
#
#   cmake -S . -B build -D LAMMPS_HEADER_DIR=/path/to/lammps/src
#   cmake --build build
#
# LAMMPS_HEADER_DIR is the src directory of the LAMMPS source tree of exactly
# the version of the executable that will load the plugin (lmp -h prints it),
# and the build must use the same integer sizes
# (-D LAMMPS_SIZES=smallbig|bigbig; lmp -h prints them). LAMMPS does not
# refuse a plugin built for another version: it only logs "compiled for
# LAMMPS version ..., loaded into LAMMPS version ..." and loads it, and such a
# plugin can crash or compute nonsense. polyequil-chi treats a run whose log
# has that line as failed.
# The executable needs the PLUGIN package. A serial executable ("MPI STUBS" in
# lmp -h) needs the default LAMMPS_MPI=OFF; for one built with MPI pass
# -D LAMMPS_MPI=ON.

cmake_minimum_required(VERSION 3.16)
project(orient_field_plugin LANGUAGES CXX)

set(LAMMPS_HEADER_DIR "" CACHE PATH "src directory of the LAMMPS source tree")
set(LAMMPS_SIZES "smallbig" CACHE STRING "integer sizes of the LAMMPS executable")
option(LAMMPS_MPI "the LAMMPS executable was built with an MPI library" OFF)
if(NOT EXISTS "${LAMMPS_HEADER_DIR}/lammpsplugin.h")
  message(FATAL_ERROR "set LAMMPS_HEADER_DIR to the src directory of the LAMMPS source")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(orient_field_plugin MODULE plugin.cpp fix_orient_field.cpp orient_kernel.cpp)
set_target_properties(orient_field_plugin PROPERTIES PREFIX "" SUFFIX ".so")
target_include_directories(orient_field_plugin PRIVATE "${LAMMPS_HEADER_DIR}")
string(TOUPPER "${LAMMPS_SIZES}" LAMMPS_SIZES_UPPER)
target_compile_definitions(orient_field_plugin PRIVATE LAMMPS_${LAMMPS_SIZES_UPPER})
if(LAMMPS_MPI)
  find_package(MPI REQUIRED COMPONENTS CXX)
  target_link_libraries(orient_field_plugin PRIVATE MPI::MPI_CXX)
else()
  target_include_directories(orient_field_plugin PRIVATE "${LAMMPS_HEADER_DIR}/STUBS")
endif()
if(APPLE)
  # LAMMPS symbols are resolved by the executable that loads the plugin
  target_link_options(orient_field_plugin PRIVATE -undefined dynamic_lookup)
endif()
