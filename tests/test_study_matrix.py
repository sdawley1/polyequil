"""Tests of the study matrix (polyequil.study.matrix): reading, expansion, checks.

No SLURM and no LAMMPS: the jobs are compared with the commands' own parsers
and with the melt driver's set names.
"""

import copy
import shlex
import tomllib
from importlib.metadata import entry_points
from pathlib import Path

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from polyequil.artifact_response import analysis as artifacts_analysis
from polyequil.artifact_response import driver as artifacts_driver
from polyequil.artifact_response._manifest import MANIFEST as ARTIFACTS_MANIFEST
from polyequil.errors import FormatError, ValidationError
from polyequil.isothermal_compressibility import driver as kappa_t_driver
from polyequil.melts import driver as melt_driver
from polyequil.melts.models import grest, hsu_kremer, kg
from polyequil.orientational_susceptibility import driver as chi_driver
from polyequil.power_analysis import driver as power_driver
from polyequil.study import matrix
from tests.conftest import GREST_CELL, STUDY_STAGES, make_run_set, study_table
from tests.strategies import study_tables

RUNS = Path("/scratch/gpfs/someone/study")
MODELS = {"kg": kg.MODEL, "grest": grest.MODEL, "hsu_kremer": hsu_kremer.MODEL}
PARSERS = {
    "polyequil-kappa-t": kappa_t_driver._parser,
    "polyequil-chi": chi_driver._parser,
    "polyequil-power-analysis": power_driver._parser,
    "polyequil-artifacts": artifacts_driver._parser,
    "polyequil-artifacts-analyse": artifacts_analysis._analyse_parser,
}


def study(**sections):
    return matrix.study_from_table(study_table(RUNS, **sections))


def edited(path, value, **sections):
    """A study table with one entry (a tuple of keys) set, or removed (None)."""
    root = copy.deepcopy(study_table(RUNS, **sections))
    table = root
    *parents, last = path
    for key in parents:
        table = table[key]
    if value is None:
        del table[last]
    else:
        table[last] = value
    return root


# ============================================================
# expansion
# ============================================================


def test_the_default_study_has_one_melt_and_four_branches_per_set():
    jobs = matrix.jobs(study())
    assert [job.name for job in jobs] == [
        "N50_k0.0_fjc-melt",
        "N50_k0.0_fjc-kappa-t",
        "N50_k0.0_fjc-chi",
        "N50_k0.0_fjc-power-analysis",
        "N50_k0.0_fjc-artifacts",
        "N50_k1.5_fjc-melt",
        "N50_k1.5_fjc-kappa-t",
        "N50_k1.5_fjc-chi",
        "N50_k1.5_fjc-power-analysis",
        "N50_k1.5_fjc-artifacts",
    ]
    melt, kappa_t = jobs[5], jobs[6]
    lammps = "/opt/lammps/bin/lmp -sf omp -pk omp 1"
    assert list(melt.command) == [
        "polyequil-kg", "--runs", str(RUNS), "--kappa", "1.5", "--replicas", "16",
        "--n-beads", "50", "--n-chains", "100", "--lammps", lammps, "--jobs", "16",
    ]  # fmt: skip
    assert list(kappa_t.command) == [
        "polyequil-kappa-t", str(RUNS / "N50_k1.5_fjc"),
        "--lammps", lammps, "--jobs", "16",
    ]  # fmt: skip
    assert melt.depends == () and kappa_t.depends == (melt.name,)
    assert kappa_t.script == Path("N50_k1.5_fjc/kappa-t.slurm")


def test_a_model_with_a_switch_on_gets_one_branch_job_per_temperature():
    cell = copy.deepcopy(GREST_CELL)
    cell["temperatures"] = [0.8, 0.6]
    cell["options"]["melt"] = ["--history", "stepwise", "--temperature", "0.6"]
    cell["options"]["melt"] += ["--temperature-step", "0.2", "--step-time", "100"]
    cell["options"]["melt"] += ["--switch-time", "1000"]
    jobs = matrix.jobs(study(cell=[cell]))
    name = "grest_N50_k1.5_fjc_stepwise_T0.6_P0"
    chi = [job for job in jobs if job.stage == "chi"]
    assert [job.name for job in chi] == [f"{name}-chi-T0.8", f"{name}-chi-T0.6"]
    assert [job.command[2:4] for job in chi] == [
        ("--temperature", "0.8"),
        ("--temperature", "0.6"),
    ]
    assert chi[1].script == Path(name, "chi-T0.6.slurm")
    (melt,) = [job for job in jobs if job.stage == "melt"]
    assert melt.temperatures == (0.8, 0.6)


def test_the_analysis_of_the_artifacts_depends_on_them():
    stages = [*STUDY_STAGES, "artifacts-analyse"]
    cell = study_table(RUNS)["cell"][0] | {
        "kappa": [0.0],
        "options": {"artifacts-analyse": ["--window", "100", "1000", "--k-fit", "1.5"]},
    }
    jobs = matrix.jobs(study(cell=[cell], study={"runs": str(RUNS), "stages": stages}))
    analyse = jobs[-1]
    assert analyse.stage == "artifacts-analyse"
    assert analyse.depends == ("N50_k0.0_fjc-artifacts",)
    assert list(analyse.command) == [
        "polyequil-artifacts-analyse", str(RUNS / "N50_k0.0_fjc" / "artifacts"),
        "--window", "100", "1000", "--k-fit", "1.5", "--jobs", "16",
    ]  # fmt: skip


def test_without_the_melt_stage_the_branches_read_existing_sets():
    jobs = matrix.jobs(study(study={"runs": str(RUNS), "stages": ["kappa-t"]}))
    assert [job.depends for job in jobs] == [(), ()]
    assert [job.stage for job in jobs] == ["kappa-t", "kappa-t"]


def test_the_root_seed_goes_to_the_melts_only():
    jobs = matrix.jobs(study(study={"runs": str(RUNS), "stages": STUDY_STAGES,
                                    "root_seed": 7}))  # fmt: skip
    for job in jobs:
        assert ("--root-seed" in job.command) == (job.stage == "melt")


def test_a_cell_may_run_fewer_stages_than_the_study():
    cell = study_table(RUNS)["cell"][0] | {"stages": ["melt", "kappa-t"]}
    jobs = matrix.jobs(study(cell=[cell]))
    assert [job.stage for job in jobs] == ["melt", "kappa-t"] * 2


def test_jobs_parallel_inside_a_job_are_its_cores_over_the_cores_of_a_run():
    lammps = {"binary": "/l/lmp", "launcher": "srun --exact -n 4", "cores_per_run": 4}
    lammps["plugin"] = "/l/orient_field_plugin.so"  # chi on several ranks needs it
    (melt, *_) = matrix.jobs(study(lammps=lammps))
    i = melt.command.index("--lammps")
    assert melt.command[i + 1 : i + 4] == ("srun --exact -n 4 /l/lmp", "--jobs", "4")


# ============================================================
# properties of every matrix
# ============================================================


def expected_count(table):
    stages = table["study"]["stages"]
    total = 0
    for cell in table["cell"]:
        temperatures = len(cell.get("temperatures", [None]))
        per_set = ("melt" in stages) + temperatures * (len(stages) - ("melt" in stages))
        total += len(cell["kappa"]) * len(cell["preparation"]) * per_set
    return total


@given(table=study_tables(RUNS))
def test_the_matrix_has_the_product_of_its_level_counts(table):
    assert len(matrix.jobs(matrix.study_from_table(table))) == expected_count(table)


@given(table=study_tables(RUNS))
def test_the_job_graph_is_ordered_unique_and_closed(table):
    jobs = matrix.jobs(matrix.study_from_table(table))
    names = [job.name for job in jobs]
    assert len(set(names)) == len(names)
    assert len({job.script for job in jobs}) == len(jobs)
    for position, job in enumerate(jobs):
        assert set(job.depends) <= set(names[:position])  # acyclic, parents first
        for parent in job.depends:
            assert jobs[names.index(parent)].set_dir == job.set_dir
    melts = [job.set_dir for job in jobs if job.stage == "melt"]
    assert len(set(melts)) == len(melts)
    if "melt" in table["study"]["stages"]:
        assert set(melts) == {job.set_dir for job in jobs}
        assert all(job.depends for job in jobs if job.stage != "melt")


@given(table=study_tables(RUNS))
def test_every_command_is_a_console_script_its_parser_accepts(table):
    """The test that keeps the job scripts from rotting: a renamed or removed
    option of any command fails here, not on the cluster."""
    scripts = {entry.name for entry in entry_points(group="console_scripts")}
    for job in matrix.jobs(matrix.study_from_table(table)):
        program, *argv = job.command
        assert program in scripts
        if job.stage == "melt":
            model = MODELS[program.removeprefix("polyequil-").replace("-", "_")]
            a = melt_driver._parser(model).parse_args(argv)
            assert melt_driver.set_directories(model, argv) == [job.set_dir]
            assert a.replicas == 16 and a.runs == RUNS
        else:
            a = PARSERS[program]().parse_args(argv)
        assert shlex.split(a.lammps)[:2] == ["/opt/lammps/bin/lmp", "-sf"]


@given(table=study_tables(RUNS))
def test_expansion_is_deterministic(table):
    once = matrix.jobs(matrix.study_from_table(table))
    assert once == matrix.jobs(matrix.study_from_table(copy.deepcopy(table)))


# ============================================================
# refused studies
# ============================================================


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("site", "acount"), "x", r"unknown key.*acount.*\[site\]"),
        (("lammps", "binary"), "", r"lammps\.binary"),
        (("lammps", "binary"), None, r"lammps\.binary"),
        (("lammps", "cores_per_run"), 0, r"cores_per_run"),
        (("lammps", "cores_per_run"), 32, r"cores_per_run 32"),
        (("study", "runs"), "relative/runs", r"absolute"),
        (("study", "runs"), "/scratch/my runs", r"white space"),
        (("study", "replicas"), True, r"study\.replicas"),
        (("study", "stages"), ["melt", "anneal"], r"anneal"),
        (("resources", "chi"), None, r"\[resources\.chi\]"),
        (("resources", "melt", "time"), "25 hours", r"25 hours"),
        (("resources", "melt", "cpus_per_task"), 0, r"cpus_per_task"),
        (("cell", 0, "model"), "lj", r"cell 1.*lj"),
        (("cell", 0, "n_chains"), None, r"cell 1.*n_chains"),
        (("cell", 0, "kappa"), [], r"cell 1.*kappa"),
        (("cell", 0, "preparation"), ["gentle"], r"cell 1.*gentle"),
        (("cell", 0, "temperatures"), [0.5], r"cell 1.*temperatures"),
        (("cell", 0, "options"), {"chi": ["--jobs", "2"]}, r"--jobs"),
        (("cell", 0, "options"), {"chi": ["--out=x"]}, r"--out"),
        (("cell", 0, "options"), {"melt": ["--protocl", "x"]}, r"protocl"),
        (("cell", 0, "options"), {"anneal": []}, r"anneal"),
    ],
)
def test_a_bad_study_is_refused_naming_the_key(path, value, message):
    with pytest.raises(ValidationError, match=message):
        matrix.jobs(matrix.study_from_table(edited(path, value)))


def test_two_cells_that_make_one_set_are_refused():
    cell = study_table(RUNS)["cell"][0]
    with pytest.raises(ValidationError, match=r"N50_k1.5_fjc.*cells 1 and 2"):
        matrix.jobs(study(cell=[cell, cell | {"kappa": [1.5]}]))


def test_chi_needs_four_parents():
    table = edited(("study", "replicas"), 3)
    with pytest.raises(ValidationError, match=r"chi.*4 replicas"):
        matrix.study_from_table(table)


def test_a_model_with_a_switch_on_needs_its_temperatures():
    cell = copy.deepcopy(GREST_CELL)
    del cell["temperatures"]
    with pytest.raises(ValidationError, match=r"cell 1.*temperatures"):
        study(cell=[cell])


PILOT = [("chi", "--discard"), ("artifacts", "--production")]


@pytest.mark.parametrize(("stage", "flag"), PILOT)
def test_no_pilot_default_is_used_outside_the_pilot_cell(stage, flag):
    """The defaults of --discard and --production hold for N = 50 Kremer-Grest
    at T = 1 only; any other cell must give them (no invented physics)."""
    cell = copy.deepcopy(GREST_CELL)
    cell["options"][stage] = []
    with pytest.raises(ValidationError, match=rf"cell 1.*{stage}.*{flag}"):
        study(cell=[cell])
    (other_stage, other_flag), *_ = [i for i in PILOT if i[0] != stage]
    other = study_table(RUNS)["cell"][0] | {"n_beads": 100}
    other["options"] = {other_stage: [other_flag, "10"]}
    with pytest.raises(ValidationError, match=rf"cell 1.*{stage}.*{flag}"):
        study(cell=[other])
    assert matrix.jobs(study())  # N = 50 Kremer-Grest: the defaults hold


@pytest.mark.parametrize("flags", ["-sf kk", "-k on t 4 -sf kk", "-sf gpu -pk gpu 1"])
def test_chi_refuses_accelerator_flags_without_the_plugin(flags):
    table = edited(("lammps", "flags"), flags)
    with pytest.raises(ValidationError, match=r"chi.*plugin"):
        matrix.study_from_table(table)
    table["lammps"]["plugin"] = "/home/someone/orient_field_plugin.so"
    jobs = matrix.jobs(matrix.study_from_table(table))
    chi = next(job for job in jobs if job.stage == "chi")
    assert chi.command[-2:] == ("--plugin", "/home/someone/orient_field_plugin.so")


def test_the_analysis_needs_the_artifacts():
    table = edited(("study", "stages"), ["melt", "artifacts-analyse"])
    with pytest.raises(ValidationError, match=r"artifacts-analyse.*artifacts"):
        matrix.study_from_table(table)


def test_a_file_that_is_not_toml_is_a_format_error(tmp_path):
    path = tmp_path / "study.toml"
    path.write_text("[site\n")
    with pytest.raises(FormatError, match=str(path)):
        matrix.read_study(path)


def test_read_study_reads_a_toml_file(tmp_path):
    path = tmp_path / "study.toml"
    path.write_text(
        '[site]\naccount = "a"\n[lammps]\nbinary = "/l/lmp"\n'
        f'[study]\nruns = "{RUNS}"\nstages = ["melt"]\n'
        '[resources.melt]\ntime = "10:00"\ncpus_per_task = 4\n'
        "[preparation.crude]\noptions = []\n"
        '[[cell]]\nmodel = "kg"\nkappa = [0.0]\nn_beads = 50\nn_chains = 100\n'
        'preparation = ["crude"]\n'
    )
    assert tomllib.loads(path.read_text())  # the file is valid TOML
    (melt,) = matrix.jobs(matrix.read_study(path))
    assert melt.command[-1] == "4" and melt.resources.time == "10:00"


# ============================================================
# done, and the estimate of the wall time
# ============================================================


def test_a_melt_is_done_when_every_replica_finished(tmp_path):
    jobs = matrix.jobs(study_table_at(tmp_path, replicas=4))
    melt = jobs[0]
    assert not matrix.is_done(melt, 4)  # no set yet
    make_run_set(melt.set_dir, finished=[(0, 1.0), (1, 1.0), (2, 1.0)])
    assert not matrix.is_done(melt, 4)
    (melt.set_dir / "rep003" / "final.restart").write_bytes(b"")
    assert matrix.is_done(melt, 4)


def test_a_branch_is_done_when_its_record_is_written(tmp_path):
    jobs = matrix.jobs(study_table_at(tmp_path, replicas=4))
    records = {
        "kappa-t": kappa_t_driver.RECORD,
        "chi": chi_driver.RECORD,
        "power-analysis": (power_driver.STAGE, power_driver.MANIFEST),
        "artifacts": (artifacts_driver.FOLDER, ARTIFACTS_MANIFEST),
    }
    for job in jobs[1:5]:
        path = job.set_dir.joinpath(*records[job.stage])
        assert matrix.output_file(job) == path
        assert not matrix.is_done(job, 4)
        path.parent.mkdir(parents=True)
        path.write_text("{}")
        assert matrix.is_done(job, 4)


def test_the_record_of_a_branch_at_a_temperature_is_in_its_folder():
    jobs = matrix.jobs(study(cell=[GREST_CELL]))
    (chi,) = [job for job in jobs if job.stage == "chi"]
    assert matrix.output_file(chi) == chi.set_dir / "chi" / "T0.6" / "chi.json"


def study_table_at(tmp_path, replicas):
    table = study_table(tmp_path / "runs")
    table["study"]["replicas"] = replicas
    return matrix.study_from_table(table)


def test_the_estimate_reproduces_the_measured_kremer_grest_replica():
    """One N = 50 replica of 100 chains, 2e6 steps, serial: LAMMPS's loop time
    was 1700 s on the Mac (about 29 min)."""
    assert matrix.estimate_seconds(5000, 2_000_000) == pytest.approx(1700.0)


@given(
    beads=st.integers(1, 10**6),
    steps=st.integers(0, 10**8),
    cores=st.integers(1, 64),
    factor=st.integers(1, 8),
)
@example(beads=5000, steps=2_000_000, cores=1, factor=2)
def test_the_estimate_is_linear_in_work_and_inverse_in_cores(
    beads, steps, cores, factor
):
    one = matrix.estimate_seconds(beads, steps, cores)
    assert one >= 0.0
    assert matrix.estimate_seconds(factor * beads, steps, cores) == pytest.approx(
        factor * one
    )
    assert matrix.estimate_seconds(beads, steps, factor * cores) == pytest.approx(
        one / factor
    )


def test_the_estimate_refuses_nonsense():
    with pytest.raises(ValidationError, match="cores"):
        matrix.estimate_seconds(10, 10, 0)


def test_the_estimate_of_a_melt_job_counts_its_waves():
    """16 replicas on 16 cores: one wave of one replica's production."""
    melt = matrix.jobs(study())[0]
    assert melt.estimate == pytest.approx(1700.0)
    table = edited(("resources", "melt", "cpus_per_task"), 8)
    assert matrix.jobs(matrix.study_from_table(table))[0].estimate == pytest.approx(
        3400.0
    )


# ============================================================
# review fixes (science): D-127 .. D-130 and the replica warning
# ============================================================


def kg_cell(**fields):
    return study_table(RUNS)["cell"][0] | fields


def test_regression_D127_pilot_defaults_are_refused_above_kappa_1_5():
    """chi's --discard (three Rouse times) and the artifacts' relaxation were
    piloted at k_theta <= 1.5; a stiffer cell must give its own."""
    with pytest.raises(ValidationError, match=r"cell 1.*chi.*--discard"):
        study(cell=[kg_cell(kappa=[2.5])])


@given(kappa=st.floats(0.0, 5.0, allow_nan=False))
@example(kappa=2.5)
@example(kappa=1.5)
def test_the_pilot_defaults_hold_up_to_kappa_1_5_only(kappa):
    cell = kg_cell(kappa=[0.0, kappa])
    if kappa <= matrix.PILOT_KAPPA:
        assert matrix.jobs(study(cell=[cell]))
    else:
        with pytest.raises(ValidationError, match=r"--discard|--production"):
            study(cell=[cell])
    cell["options"] = {
        "chi": ["--discard", "20000"],
        "artifacts": ["--production", "3000"],
    }
    assert matrix.jobs(study(cell=[cell]))


CHI_REFUSED = [
    ("-sf kk/host", ""), ("-suffix kk/device", ""), ("-sf hybrid gpu omp", ""),
    ("-sf hybrid kk omp", ""), ("-pk gpu 1", ""), ("-k on t 2", ""),
    ("", "srun --exact -n 4"), ("-sf opt", "mpirun -np 2"),
]  # fmt: skip
CHI_ACCEPTED = [("", ""), ("-sf opt", ""), ("-sf omp -pk omp 4", ""), ("-sf intel", "")]


def test_regression_D128_chi_refuses_a_launcher_without_the_plugin():
    """The Python field runs on one MPI process only (field.py): every chi run
    of a multi-rank launcher would die after the melts finished."""
    lammps = {"binary": "/l/lmp", "launcher": "srun --exact -n 4", "cores_per_run": 4}
    with pytest.raises(ValidationError, match=r"chi.*plugin"):
        study(lammps=lammps)


@given(st.sampled_from(CHI_REFUSED + CHI_ACCEPTED), st.booleans())
@example(("-sf kk/host", ""), False)
def test_chi_needs_the_plugin_exactly_for_ranks_and_accelerators(flags, plugin):
    lammps = {"binary": "/l/lmp", "flags": flags[0], "launcher": flags[1]}
    lammps["plugin"] = "/l/orient_field_plugin.so" if plugin else ""
    if flags in CHI_REFUSED and not plugin:
        with pytest.raises(ValidationError, match=r"chi.*plugin"):
            study(lammps=lammps)
    else:
        assert matrix.jobs(study(lammps=lammps))


STEPWISE = ["--history", "stepwise", "--temperature", "0.6", "--temperature-step",
            "0.2", "--step-time", "100", "--switch-time", "1000"]  # fmt: skip


def grest_cell(temperatures, melt=None):
    cell = copy.deepcopy(GREST_CELL) | {"temperatures": temperatures}
    if melt is not None:
        cell["options"]["melt"] = melt
    return cell


def test_regression_D129_temperatures_must_be_productions_of_the_history():
    """An isothermal history at 0.6 has no production at 0.5: the branches
    would fail on the cluster after the melt."""
    with pytest.raises(ValidationError, match=r"cell 1.*0\.5.*0\.6"):
        study(cell=[grest_cell([0.5])])


@given(st.lists(st.sampled_from([0.4, 0.6, 0.8, 1.0]), min_size=1, unique=True))
@example([0.5 + 0.1])
@example([0.4])
def test_temperatures_are_accepted_iff_the_history_produces_them(temperatures):
    """The stepwise history from 1 to 0.6 in steps of 0.2 produces at 0.8, 0.6."""
    if set(temperatures) <= {0.8, 0.6}:
        assert matrix.jobs(study(cell=[grest_cell(temperatures, STEPWISE)]))
    else:
        with pytest.raises(ValidationError, match="temperature"):
            study(cell=[grest_cell(temperatures, STEPWISE)])


def branch(jobs, stage):
    return next(job for job in jobs if job.stage == stage)


def test_regression_D130_the_estimate_follows_options_timestep_and_field():
    """Grest at dt = 0.005 with --discard 20000: chi is 7 runs of 30000 tau
    = 6e6 steps each, three times dearer with the Python field."""
    cell = grest_cell([0.6])
    cell["options"]["chi"] = ["--discard", "20000"]
    jobs = matrix.jobs(study(cell=[cell]))
    chi = branch(jobs, "chi")
    expected = 3 * matrix.estimate_seconds(5000, 7 * 6_000_000)
    assert chi.estimate == pytest.approx(expected)
    melt = branch(jobs, "melt")  # switch-on 1000 tau + hold 1000 tau + production
    steps = (1000 + 1000) / 0.005 + 2_000_000
    assert melt.estimate == pytest.approx(matrix.estimate_seconds(5000, steps))


@given(
    n_chains=st.integers(10, 2000),
    discard=st.sampled_from([100.0, 9000.0]),
    strengths=st.integers(1, 4),
    plugin=st.booleans(),
)
@example(n_chains=1000, discard=9000.0, strengths=3, plugin=False)
def test_the_branch_estimates_are_the_commands_step_counts(
    n_chains, discard, strengths, plugin
):
    beads = 50 * n_chains
    options = {"chi": ["--discard", str(discard), "--strengths",
                       *[str(0.05 * (i + 1)) for i in range(strengths)]]}  # fmt: skip
    lammps = {"binary": "/l/lmp", "plugin": "/l/p.so" if plugin else ""}
    cell = kg_cell(kappa=[0.0], n_chains=n_chains, options=options)
    jobs = matrix.jobs(study(cell=[cell], lammps=lammps))
    chi_steps = (1 + 2 * strengths) * (discard + 10_000) / 0.01
    factor = 1 if plugin else matrix.PYTHON_FIELD_COST
    assert branch(jobs, "chi").estimate == pytest.approx(
        factor * matrix.estimate_seconds(beads, chi_steps)
    )
    run = max(200.0, 1e7 / beads)
    assert branch(jobs, "kappa-t").estimate == pytest.approx(
        matrix.estimate_seconds(beads, 3 * 5 * (50 + run) / 0.01)
    )
    assert branch(jobs, "artifacts").estimate == pytest.approx(
        matrix.estimate_seconds(beads, 10 * (2 + 18 + 3000) / 0.01)
    )
    assert branch(jobs, "power-analysis").estimate == pytest.approx(
        matrix.estimate_seconds(beads, 500 / 0.01)
    )


def test_regression_D232_the_kappa_t_estimate_counts_the_npt_runs():
    """D-232: --npt-time 1000 adds one NPT run per parent of 1000 tau after
    its discard, max(50, 5 x 10) tau, which the wall-time estimate left out."""
    cell = kg_cell(
        kappa=[0.0], n_chains=200, options={"kappa-t": ["--npt-time", "1000"]}
    )
    jobs = matrix.jobs(study(cell=[cell]))
    beads = 50 * 200
    run = max(200.0, 1e7 / beads)
    steps = 3 * 5 * (50 + run) / 0.01 + (50 + 1000) / 0.01
    assert branch(jobs, "kappa-t").estimate == pytest.approx(
        matrix.estimate_seconds(beads, steps)
    )


@given(
    npt_time=st.sampled_from([0.0, 10.0, 1000.0]),
    damping=st.sampled_from([None, 1.0, 30.0]),
    discard=st.sampled_from([20.0, 50.0]),
)
@example(npt_time=1000.0, damping=None, discard=50.0)  # the repro
def test_the_kappa_t_estimate_is_its_response_and_npt_step_counts(
    npt_time, damping, discard
):
    """The NPT runs' steps are those the driver passes (nsteps of _plan):
    (max(discard, 5 x damping) + npt_time) / dt, none without --npt-time."""
    arguments = ["--discard", str(discard), "--npt-time", str(npt_time)]
    if damping is not None:
        arguments += ["--npt-damping", str(damping)]
    cell = kg_cell(kappa=[0.0], n_chains=200, options={"kappa-t": arguments})
    jobs = matrix.jobs(study(cell=[cell]))
    beads = 50 * 200
    run = max(200.0, 1e7 / beads)
    npt_discard = max(
        discard,
        kappa_t_driver.NPT_DISCARD_DAMPINGS
        * (kappa_t_driver.NPT_DAMPING if damping is None else damping),
    )
    npt = (npt_discard + npt_time) / 0.01 if npt_time else 0.0
    steps = 3 * 5 * (discard + run) / 0.01 + npt
    assert branch(jobs, "kappa-t").estimate == pytest.approx(
        matrix.estimate_seconds(beads, steps)
    )


def test_notes_warn_of_few_replicas_and_of_other_models():
    table = edited(("study", "replicas"), 4)
    notes = matrix.notes(matrix.study_from_table(table))
    assert any("replicas is 4" in note and "16" in note for note in notes)
    assert matrix.notes(study()) == []
    notes = matrix.notes(study(cell=[GREST_CELL]))
    assert any("grest" in note and "Kremer-Grest" in note for note in notes)


# ============================================================
# review fixes (standards): D-185 .. D-187
# ============================================================


@pytest.mark.parametrize("key", ["flags", "launcher"])
def test_regression_D185_unbalanced_quotes_in_lammps_strings_are_refused(key):
    """shlex.split raised a bare ValueError: a traceback from plan."""
    with pytest.raises(ValidationError, match=rf"lammps\.{key}.*-sf 'opt"):
        matrix.study_from_table(edited(("lammps", key), "-sf 'opt"))


@given(text=st.text(alphabet="ab -'\"\\", max_size=8))
@example(text="-sf 'opt")
def test_any_lammps_string_is_used_or_refused_naming_its_key(text):
    try:
        words = shlex.split(text)
    except ValueError:
        words = None
    for key in ("flags", "launcher"):
        table = edited(("lammps", key), text)
        if words is None:
            with pytest.raises(ValidationError, match=rf"lammps\.{key}"):
                matrix.study_from_table(table)
        elif key == "flags":  # a launcher is refused for chi without the plugin
            command = matrix.study_from_table(table).lammps.command()
            assert shlex.split(command)[1:] == words


def test_regression_D186_the_studys_types_and_functions_refuse_bad_input():
    """Resources("25 hours", 0, 0, 0, "") was accepted and rendered; an
    unknown stage or parent raised a bare KeyError."""
    with pytest.raises(ValidationError, match="25 hours"):
        matrix.Resources("25 hours", 1, 1, 1, "")
    with pytest.raises(ValidationError, match="cpus_per_task"):
        matrix.Resources("1:00:00", 0, 1, 1, "")
    with pytest.raises(ValidationError, match="binary"):
        matrix.Lammps("", "", "", 1, 1, "")
    hour = matrix.Resources("1:00:00", 1, 1, 1, "")
    job = matrix.Job("s-x", "anneal", Path("/r/s"), (), (), (), hour, Path("s/x"), 0.0)
    with pytest.raises(ValidationError, match="anneal"):
        matrix.output_file(job)


@given(
    time=st.sampled_from(["1:00:00", "25 hours", "", "1-"]),
    counts=st.tuples(st.integers(-1, 2), st.integers(-1, 2), st.integers(-1, 2)),
)
@example(time="25 hours", counts=(0, 0, 0))
def test_resources_are_valid_or_refused(time, counts):
    valid = time == "1:00:00" and min(counts) >= 1
    if valid:
        assert (
            matrix.Resources(time, *counts, "").cores
            == counts[0] * counts[1] * counts[2]
        )
    else:
        with pytest.raises(ValidationError):
            matrix.Resources(time, *counts, "")


def test_regression_D187_an_unknown_key_of_a_preparation_is_refused():
    table = study_table(RUNS)
    table["preparation"]["crude"]["x"] = 1
    with pytest.raises(ValidationError, match=r"unknown key.*x.*preparation\.crude"):
        matrix.study_from_table(table)


@given(key=st.text(alphabet="abcdefghijklmnopqrstuvwxyz_", min_size=1, max_size=8))
@example(key="x")
@example(key="options")
def test_a_preparation_takes_only_its_options(key):
    table = study_table(RUNS)
    table["preparation"]["crude"][key] = []
    if key == "options":
        assert matrix.study_from_table(table)
    else:
        with pytest.raises(ValidationError, match="unknown key"):
            matrix.study_from_table(table)


def test_the_records_are_the_drivers_own_names():
    """polyequil-study's done check reads the names the drivers write."""
    assert matrix.RECORDS["kappa-t"] == kappa_t_driver.RECORD
    assert matrix.RECORDS["chi"] == chi_driver.RECORD
    assert matrix.RECORDS["artifacts"][0] == artifacts_driver.FOLDER
    # The drivers still spell the names where they write (left so for the
    # merge with PR #43): a rename there without the constant is caught here.
    for module, names in ((kappa_t_driver, kappa_t_driver.RECORD),
                          (chi_driver, chi_driver.RECORD),
                          (artifacts_driver, (artifacts_driver.FOLDER,))):  # fmt: skip
        lines = Path(module.__file__).read_text().splitlines()
        uses = "\n".join(
            line for line in lines if not line.startswith(("RECORD", "FOLDER"))
        )
        for name in names:
            assert f'"{name}"' in uses, (module.__name__, name)


# ============================================================
# SLURM times
# ============================================================


@pytest.mark.parametrize(
    ("text", "seconds"),
    [("30", 1800), ("30:15", 1815), ("2:00:00", 7200), ("1-0", 86_400),
     ("1-02:03", 93_780), ("1-02:03:04", 93_784)],
)  # fmt: skip
def test_slurm_times_are_read_as_sbatch_reads_them(text, seconds):
    assert matrix.time_seconds(text) == seconds


@given(st.integers(0, 30), st.integers(0, 23), st.integers(0, 59), st.integers(0, 59))
@example(0, 0, 0, 0)
def test_a_formatted_time_reads_back(days, hours, minutes, seconds):
    total = ((days * 24 + hours) * 60 + minutes) * 60 + seconds
    assert (
        matrix.time_seconds(f"{days}-{hours:02d}:{minutes:02d}:{seconds:02d}") == total
    )
    assert matrix.time_seconds(f"{days * 24 + hours}:{minutes}:{seconds}") == total


@pytest.mark.parametrize("text", ["", "1:2:3:4", "a", "1-", "-1"])
def test_a_bad_time_is_refused(text):
    with pytest.raises(ValidationError, match="time"):
        matrix.time_seconds(text)
