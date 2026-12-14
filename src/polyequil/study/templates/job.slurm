#!/bin/bash
#SBATCH --job-name=@{name}
#SBATCH --time=@{time}
#SBATCH --nodes=@{nodes}
#SBATCH --ntasks=@{ntasks}
#SBATCH --cpus-per-task=@{cpus_per_task}
#SBATCH --output=@{log}
#SBATCH --kill-on-invalid-dep=yes
#SBATCH --signal=B:TERM@120
@{optional_sbatch}
#
# polyequil-study: the @{stage} stage of the run set @{set}.
# Written by `polyequil-study write` from the study file; change the study
# file and write again rather than editing this script. Everything LAMMPS
# reads (the .in files) ships with polyequil; this script supplies only the
# environment and the command.

# ----- environment: [site] modules and setup of the study file -----
# Not under `set -u`: module and conda scripts read unset variables.
set -eo pipefail
@{modules}
@{setup}
set -u
# One LAMMPS process per core unless [lammps] threads says otherwise; the
# Python side stays serial (the commands run their replicas in parallel).
export OMP_NUM_THREADS=@{threads}
export NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# ----- the command -----
# Run in the background so that the TERM sbatch --signal sends two minutes
# before the time limit reaches the command: the melt commands stop their
# LAMMPS runs and remove their locks; the other commands stop theirs and
# exit (their flock locks go with them; D-125). The next `polyequil-study submit`
# resumes: finished runs are kept, melts continue from their checkpoints.
mkdir -p @{workdir}
cd @{workdir}
child=
trap '[ -n "$child" ] && kill -TERM "$child" 2>/dev/null; true' TERM
@{command} &
child=$!
status=0
wait "$child" || status=$?
# A TERM interrupts wait, not the command: wait until the command has ended.
while kill -0 "$child" 2>/dev/null; do
    status=0
    wait "$child" || status=$?
done
exit "$status"
