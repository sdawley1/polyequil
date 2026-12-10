"""
What the shared driver needs to know about one attractive bead-spring model.

A model is a folder holding a LAMMPS file forcefield.in, which sets the
interactions and nothing else, and two Python hooks: one that says whether a
bending stiffness is acceptable, and one that writes the model's tabulated
potentials and returns the LAMMPS variables forcefield.in needs. The driver
(polyequil.attractive.driver) is the same for every model.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ----- local -----
from polyequil.errors import ValidationError

# ============================================================
# CONSTANTS
# ============================================================

FORCEFIELD = "forcefield.in"  # the LAMMPS file every model folder holds

# ============================================================
# TYPES
# ============================================================


@dataclass(frozen=True, slots=True)
class Model:
    r"""One attractive bead-spring model, as the shared driver sees it.

    Parameters
    ----------
    name : str
        Lower-case identifier ("grest", "hsu_kremer"): the prefix of the
        model's run sets and, with "_" as "-", of its command.
    directory : Path
        Folder holding forcefield.in.
    files : tuple[str, ...]
        Files of `directory` whose SHA-256 goes into every replica's
        provenance; forcefield.in is always hashed and need not be listed.
    citation : str
        The paper(s) the model is from, recorded with every replica.
    check_kappa : Callable[[float], str | None]
        Called with every bending stiffness before anything is built. It
        raises ValidationError if the model refuses the value and returns a
        warning for the user, or None.
    write_files : Callable[[Path, float], tuple[dict[str, object], dict[str, Any]]]
        Called once per replica with (tables_dir, kappa). It writes the
        model's tabulated potentials (if any) into tables_dir, an existing
        directory, and returns the extra LAMMPS variables forcefield.in needs
        (name -> string or number) and a JSON-serialisable record of what it
        did, which the driver stores in the replica's seeds.json.
    notes : str, optional
        The model's own guidance for users (which stiffnesses, temperatures
        or times it is meant for), shown as written in the --help of the
        model's command after the driver's description. Default: none.

    Raises
    ------
    ValidationError
        If name is not a lower-case identifier, notes is not a string, or
        directory lacks forcefield.in or one of files.

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     _ = (Path(tmp) / "forcefield.in").write_text("pair_style lj/cut 2.5\n")
    ...     model = Model(
    ...         name="toy",
    ...         directory=Path(tmp),
    ...         files=(),
    ...         citation="none: an example",
    ...         check_kappa=lambda kappa: None,
    ...         write_files=lambda tables, kappa: ({}, {"tables": []}),
    ...     )
    ...     model.hashed_files()
    ('forcefield.in',)
    """

    name: str
    directory: Path
    files: tuple[str, ...]
    citation: str
    check_kappa: Callable[[float], str | None]
    write_files: Callable[[Path, float], tuple[dict[str, object], dict[str, Any]]]
    notes: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.notes, str):
            raise ValidationError(
                f"a model's notes must be a string, got {self.notes!r}"
            )
        if not re.fullmatch(r"[a-z][a-z0-9_]*", self.name):
            raise ValidationError(
                f"a model's name must be a lower-case identifier, got {self.name!r}"
            )
        for name in self.hashed_files():
            if not (self.directory / name).is_file():
                raise ValidationError(
                    f"model {self.name!r}: {self.directory / name} is missing"
                )

    def hashed_files(self) -> tuple[str, ...]:
        """Return the files of the folder that provenance hashes, sorted."""
        return tuple(sorted({FORCEFIELD, *self.files}))
