"""
Equilibration diagnostics for simulated polymer melts.

The public API re-exported here covers storage (``Trajectory``, HDF5 and
LAMMPS I/O in :mod:`polyequil.io`), data types (``Box``, ``ChainTopology``,
``ChainConfiguration``), and ensemble evaluation (``TrajectoryEnsemble``,
``ExecutionPolicy``, ``ObservableResult``).

Sam Dawley
10/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import logging
from importlib.metadata import version

# ----- local -----
from polyequil.box import Box
from polyequil.configuration import ChainConfiguration
from polyequil.ensemble import TimeResolvedResult, TrajectoryEnsemble
from polyequil.errors import (
    EnsembleError,
    FormatError,
    PolyequilError,
    ValidationError,
)
from polyequil.execution import ExecutionPolicy
from polyequil.indices import Detection, Estimate
from polyequil.results import ObservableResult, PointSet, SeparableAxes
from polyequil.topology import ChainTopology, linear_chains
from polyequil.trajectory import FrameRef, Trajectory, TrajectoryWindow, WindowData

__version__ = version("polyequil")

# A library adds no handler of its own: records go nowhere until an
# application (a console command, a user's script) configures logging.
logging.getLogger(__name__).addHandler(logging.NullHandler())

__all__ = [
    "Box",
    "ChainConfiguration",
    "ChainTopology",
    "Detection",
    "EnsembleError",
    "Estimate",
    "ExecutionPolicy",
    "FormatError",
    "FrameRef",
    "ObservableResult",
    "PointSet",
    "PolyequilError",
    "SeparableAxes",
    "TimeResolvedResult",
    "Trajectory",
    "TrajectoryEnsemble",
    "TrajectoryWindow",
    "ValidationError",
    "WindowData",
    "__version__",
    "linear_chains",
]
