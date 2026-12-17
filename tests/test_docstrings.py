"""Docstring structure required by docs/dev/style.md section 4."""

import importlib
import inspect
import pkgutil
import re
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

import polyequil
from polyequil.indices import density_index
from polyequil.observables.chain import radius_of_gyration
from polyequil.observables.extrapolation import fit_small_k, small_k_limit
from polyequil.observables.structure import (
    orientational_structure_factor,
    structure_factor,
)
from polyequil.observables.window import window_mean
from polyequil.reciprocal import collective_amplitudes

SECTION = re.compile(r"^(\w[\w ]*)\n-{3,}$", re.MULTILINE)
FULL_SECTIONS = frozenset({"Parameters", "Returns", "Yields", "Raises"})


def sections(obj: object) -> set[str]:
    """Return the NumPy-style section headings of an object's docstring."""
    return set(SECTION.findall(inspect.cleandoc(obj.__doc__ or "")))


def public_api() -> Iterator[tuple[str, object]]:
    """Yield (qualified name, object) for every public function, class, and
    method defined in a public polyequil module."""
    for info in pkgutil.walk_packages(polyequil.__path__, "polyequil."):
        if any(part.startswith("_") for part in info.name.split(".")):
            continue
        module = importlib.import_module(info.name)
        for name, obj in vars(module).items():
            defined_here = getattr(obj, "__module__", None) == module.__name__
            if name.startswith("_") or not defined_here:
                continue
            if inspect.isfunction(obj):
                yield f"{module.__name__}.{name}", obj
            elif inspect.isclass(obj):
                yield f"{module.__name__}.{name}", obj
                for attr, member in vars(obj).items():
                    if not attr.startswith("_") and inspect.isfunction(member):
                        yield f"{module.__name__}.{name}.{attr}", member


FULL_DOCSTRINGS = sorted(
    (name, obj) for name, obj in public_api() if sections(obj) & FULL_SECTIONS
)


def test_public_api_has_full_docstrings():
    """Guard the scan itself: it must find the functions it is meant to check."""
    names = {name for name, _ in FULL_DOCSTRINGS}
    assert "polyequil.observables.extrapolation.fit_small_k" in names
    assert "polyequil.topology.ChainTopology.make_whole" in names


@pytest.mark.parametrize(
    "obj", [obj for _, obj in FULL_DOCSTRINGS], ids=[n for n, _ in FULL_DOCSTRINGS]
)
def test_full_docstrings_have_examples(obj):
    """docs/dev/style.md section 4: a multi-section docstring has Examples."""
    assert "Examples" in sections(obj)
    assert ">>>" in (obj.__doc__ or "")


# ----- entry points -----

# Everything the README, the docs quick start, and the examples call. The
# course rubric asks that each be documented; these must keep a full NumPy
# docstring (parameters or attributes, and a runnable example).
ENTRY_POINTS: tuple[str, ...] = (
    "polyequil.box.Box.from_bounds",
    "polyequil.box.Box.minimum_image",
    "polyequil.box.Box.wrap",
    "polyequil.ensemble.TimeResolvedResult",
    "polyequil.ensemble.TrajectoryEnsemble",
    "polyequil.ensemble.TrajectoryEnsemble.evaluate",
    "polyequil.ensemble.TrajectoryEnsemble.evaluate_windows",
    "polyequil.execution.ExecutionPolicy",
    "polyequil.indices.Estimate",
    "polyequil.indices.density_index",
    "polyequil.indices.estimate_from",
    "polyequil.indices.normalized_msid",
    "polyequil.indices.orientational_index",
    "polyequil.io.atomistic.MonomerMapping",
    "polyequil.io.atomistic.convert_dcd",
    "polyequil.io.lammps.convert_lammps",
    "polyequil.observables.chain.msid",
    "polyequil.observables.chain.radius_of_gyration",
    "polyequil.observables.extrapolation.small_k_limit",
    "polyequil.observables.structure.orientational_structure_factor",
    "polyequil.observables.structure.structure_factor",
    "polyequil.observables.window.window_mean",
    "polyequil.reference.ReferenceFile",
    "polyequil.reference.ReferenceSet",
    "polyequil.reference.reference_ensemble",
    "polyequil.reference.reference_paths",
    "polyequil.trajectory.Trajectory",
    "polyequil.trajectory.Trajectory.window",
)


def resolve(dotted: str) -> object:
    """Import ``package.module.Name[.attribute]`` and return the object."""
    parts = dotted.split(".")
    for split in range(len(parts) - 1, 0, -1):
        try:
            obj: object = importlib.import_module(".".join(parts[:split]))
        except ModuleNotFoundError:
            continue
        for attr in parts[split:]:
            obj = getattr(obj, attr)
        return obj
    raise ModuleNotFoundError(dotted)


@pytest.mark.parametrize("name", ENTRY_POINTS)
def test_entry_points_are_fully_documented(name):
    """Rubric: every function a usage example calls is documented in full."""
    found = sections(resolve(name))
    assert found & {"Parameters", "Attributes"}, f"{name} lists no parameters"
    if "Parameters" in found:
        assert "Examples" in found, f"{name} has no Examples section"


# ----- D-003 -----

D003_FUNCTIONS: tuple[Callable[..., object], ...] = (
    small_k_limit,
    fit_small_k,
    structure_factor,
    orientational_structure_factor,
    window_mean,
    radius_of_gyration,
    collective_amplitudes,
    density_index,
)


@pytest.mark.parametrize("function", D003_FUNCTIONS, ids=lambda f: f.__name__)
def test_regression_D003_wp5_docstrings_document_raises(function):
    """D-003: these functions raise ValidationError, so they document it."""
    assert "Raises" in sections(function)
    raises = inspect.cleandoc(function.__doc__ or "").split("Raises\n------", 1)[1]
    assert "ValidationError" in raises


# ----- D-004 -----

D004_RAISES: dict[str, tuple[str, ...]] = {
    "polyequil.topology.ChainTopology": ("ValidationError",),
    "polyequil.topology.ChainTopology.make_whole": ("ValidationError",),
    "polyequil.io.lammps.iter_dump": ("FormatError",),
    "polyequil.ensemble.TrajectoryEnsemble": (
        "FileNotFoundError",
        "FormatError",
        "ValidationError",
    ),
    "polyequil.io.hdf5.TrajectoryWriter": ("ValidationError",),
    "polyequil.observables.autocorrelation.AutocorrelationTime": ("ValidationError",),
    "polyequil.ensemble.TimeResolvedResult": ("ValidationError",),
}


@pytest.mark.parametrize("name", sorted(D004_RAISES))
def test_regression_D004_core_docstrings_document_raises(name):
    """D-004: these raise for bad input, so their docstrings say what."""
    obj = resolve(name)
    assert "Raises" in sections(obj), f"{name} has no Raises section"
    raises = inspect.cleandoc(obj.__doc__ or "").split("Raises\n------", 1)[1]
    for error in D004_RAISES[name]:
        assert error in raises, f"{name} does not document {error}"


@pytest.mark.parametrize(
    "name",
    [
        "polyequil.melts.cell.build_melt.chain_statistics",
        "polyequil.melts.cell.build_melt.bond_order_tensor",
        "polyequil.melts.cell.affine.cell_measurements",
        "polyequil.artifact_response.estimate.amplitude_measure",
    ],
)
def test_zero_length_bond_errors_are_documented(name):
    """D-098, D-234: these now raise for a zero-length bond; Raises says so."""
    raises = inspect.cleandoc(resolve(name).__doc__ or "").split("Raises\n------")[1]
    assert "zero length" in " ".join(raises.split())


# ----- D-008 -----


def test_regression_D008_gamers_reference_gives_the_pages():
    """D-008: the reference gave the issue (1) as the page; Crossref's record
    of doi:10.1021/acs.jctc.5c01332 gives volume 22, issue 1, pages 441-455."""
    design = Path(__file__).parents[1] / "docs" / "design.md"
    (line,) = [
        line
        for line in design.read_text(encoding="utf-8").splitlines()
        if line.startswith("- J. K. Metcalfe")
    ]
    assert "**22**, 441\u2013455 (2026)" in line
    assert "10.1021/acs.jctc.5c01332" in line


# ----- D-175, D-177 -----


def usage_lines(module: str) -> list[str]:
    """Return the lines of the module docstring's ``Usage:`` block, if any."""
    doc = inspect.cleandoc(importlib.import_module(module).__doc__ or "")
    block = doc.partition("\nUsage:\n")[2].partition("\n\n")[0]
    return block.splitlines() if block else []


def modules_with_usage() -> list[str]:
    """Return every public module whose docstring has a ``Usage:`` block."""
    names = (
        info.name
        for info in pkgutil.walk_packages(polyequil.__path__, "polyequil.")
        if not any(part.startswith("_") for part in info.name.split("."))
    )
    return sorted(n for n in names if usage_lines(n))


def test_regression_D175_artifacts_usage_is_one_command_per_line():
    """D-175: two usage lines of polyequil-artifacts were continued on a
    deeper-indented line, which reStructuredText refuses ("Unexpected
    indentation"), so sphinx-build -W failed with the module documented."""
    lines = usage_lines("polyequil.artifact_response.driver")
    assert lines
    assert all(line.startswith("    polyequil-artifacts ") for line in lines)


def test_regression_D177_chi_usage_is_one_command_per_line():
    """D-177: the same continuation line in polyequil-chi's Usage block."""
    lines = usage_lines("polyequil.orientational_susceptibility.driver")
    assert lines
    assert all(line.startswith("    polyequil-chi ") for line in lines)


def test_the_usage_check_sees_every_command_driver():
    assert {
        "polyequil.artifact_response.driver",
        "polyequil.isothermal_compressibility.driver",
        "polyequil.melts.driver",
        "polyequil.orientational_susceptibility.driver",
    } <= set(modules_with_usage())


@pytest.mark.parametrize("module", modules_with_usage())
def test_usage_blocks_hold_one_command_per_line(module):
    """Generalizes D-175 and D-177 over every public module with a Usage
    block: a continuation line is invalid reStructuredText (sphinx -W fails
    once the module is in docs/api.md), so every line starts a command."""
    for line in usage_lines(module):
        assert re.match(r"^    polyequil-[a-z-]+( |$)", line), f"{module}: {line!r}"


# ----- D-176 -----

CELL_MODULES: tuple[str, ...] = (
    "polyequil.melts.cell",
    "polyequil.melts.cell.build_melt",
    "polyequil.melts.cell.prepack",
    "polyequil.melts.cell.affine",
    "polyequil.melts.cell.make_protocol",
)


def cell_docstrings() -> list[str]:
    """Return the dotted names of the melts.cell modules and their functions."""
    names = list(CELL_MODULES)
    for module_name in CELL_MODULES:
        module = importlib.import_module(module_name)
        names += sorted(
            f"{module_name}.{name}"
            for name, obj in vars(module).items()
            if not name.startswith("_")
            and inspect.isfunction(obj)
            and obj.__module__ == module_name
        )
    return names


# A substitution reference: "|" after a space, bracket or line start and
# before a character that is not a space, outside ``inline literals``.
SUBSTITUTION = re.compile(r"(?:^|(?<=[\s(\[{\-]))\|(?=[^\s|])", re.MULTILINE)


def test_regression_D176_melts_cell_modules_are_in_the_api_reference():
    """D-176: the melts.cell modules were left out of docs/api.md because
    their docstrings broke sphinx-build -W (absolute values read as
    substitutions, continued lines, a link target)."""
    docs = Path(__file__).parents[1] / "docs"
    pages = [docs / "api.md", *sorted((docs / "api").glob("*.md"))]
    api = "".join(page.read_text(encoding="utf-8") for page in pages)
    for module in CELL_MODULES:
        assert f".. automodule:: {module}\n" in api, module


@given(st.sampled_from(cell_docstrings()))
@example("polyequil.melts.cell.build_melt.bare_kuhn_ratio")  # D-176: |kappa|
@example("polyequil.melts.cell.prepack")  # D-176: |q|, |n|^2
def test_melts_cell_docstrings_hold_no_bare_absolute_value(name):
    """Generalizes D-176 without Sphinx (the docs CI job runs it with -W):
    an absolute value outside an inline literal is an undefined substitution."""
    doc = re.sub(r"``.*?``", "", inspect.cleandoc(resolve(name).__doc__ or ""))
    assert not SUBSTITUTION.search(doc), f"{name}: {SUBSTITUTION.search(doc)}"
