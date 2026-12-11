"""
What the shared driver needs to know about one bead-spring model.

A model is a folder holding a LAMMPS file forcefield.in, which sets the
interactions and nothing else, and two Python hooks: one that says whether a
bending stiffness is acceptable, and one that writes the model's tabulated
potentials and returns the LAMMPS variables forcefield.in needs. The driver
(polyequil.melts.driver) is the same for every model. Two fields say how a
model is run: the Kremer-Grest model (polyequil.melts.models.kg) is the one
melts are prepared with, so it has no switch-on and no thermal history, and
its run sets carry no model name.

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
    r"""One bead-spring model, as the shared driver sees it.

    Parameters
    ----------
    name : str
        Lower-case identifier ("kg", "grest", "hsu_kremer"): with "_" as "-",
        the end of its command's name (polyequil-hsu-kremer), and by default
        the prefix of its run sets (`set_prefix`).
    directory : Path
        Folder holding forcefield.in. The commands that read a finished set
        back (polyequil.melts.runset) find the force field of a model by its
        name, as ``polyequil/melts/models/<name>/forcefield.in``: a model
        whose sets are to be measured by them must have its folder there
        (those of polyequil do; a test compares).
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
        did, which the driver stores in the replica's seeds.json. Not called
        for a model without a switch-on, whose forcefield.in takes the
        bending stiffness (ktheta) alone.
    notes : str, optional
        The model's own guidance for users (which stiffnesses, temperatures
        or times it is meant for), shown as written in the --help of the
        model's command after the driver's description. Default: none.
    switch_on : bool, optional
        True (default): the melt is prepared as a Kremer-Grest melt, the
        model's interactions are then switched on at constant pressure, and
        a thermal history and NVT productions at the set's mean volume
        follow; the command takes the options of the history. False: the
        model is the one the melt is prepared with, so NVT production follows
        the preparation at once, at its density and T = 1, and the command
        has no thermal-history options. That production and its
        continuations run with the Kremer-Grest force field of the
        preparation (LAMMPS variable ``wca``), never with the model's own
        folder (``model``, which is what a switch-on switches to): False is
        for the model the melts are prepared with, polyequil.melts.models.kg.
    set_prefix : str, optional
        What the names of the model's run sets start with. Default (None):
        the name and an underscore (``grest_N50_k1.5_fjc_...``). The empty
        string gives sets named by their preparation alone
        (``N50_k1.5_fjc``), as polyequil-kg has always named them.

    Raises
    ------
    ValidationError
        If name is not a lower-case identifier, notes is not a string,
        switch_on is not a bool, set_prefix is neither None nor a string of
        lower-case letters, digits and "_", or directory lacks forcefield.in
        or one of files.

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
    ...     model.hashed_files(), model.prefix(), model.switch_on
    (('forcefield.in',), 'toy_', True)
    """

    name: str
    directory: Path
    files: tuple[str, ...]
    citation: str
    check_kappa: Callable[[float], str | None]
    write_files: Callable[[Path, float], tuple[dict[str, object], dict[str, Any]]]
    notes: str = ""
    switch_on: bool = True
    set_prefix: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.switch_on, bool):
            raise ValidationError(
                f"a model's switch_on must be True or False, got {self.switch_on!r}"
            )
        prefix = self.set_prefix
        if prefix is not None and not (
            isinstance(prefix, str) and re.fullmatch(r"[a-z0-9_]*", prefix)
        ):
            raise ValidationError(
                "a model's set_prefix must be None or lower-case letters, digits "
                f"and '_', got {prefix!r}"
            )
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

    def prefix(self) -> str:
        """Return what the names of the model's run sets start with."""
        return f"{self.name}_" if self.set_prefix is None else self.set_prefix

    def hashed_files(self) -> tuple[str, ...]:
        """Return the files of the folder that provenance hashes, sorted."""
        return tuple(sorted({FORCEFIELD, *self.files}))
