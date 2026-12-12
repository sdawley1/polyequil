"""
The study matrix as SLURM jobs: `polyequil-study`.

A study file (TOML) names the cells of the matrix of ``docs/design.md``
section 4 (model, bending stiffness, chain length and count, preparation)
and the stages run on each run set (the melt, then kappa-t, chi,
power-analysis, artifacts and the artifacts' analysis). `matrix` reads it
and expands it into jobs, one per command on one run set at one
temperature, with their dependencies; `slurm` writes each job as a batch
script from the one template (``templates/job.slurm``) and submits them;
`driver` is the command. Every job runs one of the package's own commands
(polyequil-kg, polyequil-grest, polyequil-hsu-kremer, polyequil-kappa-t,
polyequil-chi, polyequil-power-analysis, polyequil-artifacts,
polyequil-artifacts-analyse), whose LAMMPS input files ship with the
package; the user supplies only the LAMMPS executable, its performance
flags and the cluster's account, modules and Python environment.

Andrea Aude
12/2026
"""
