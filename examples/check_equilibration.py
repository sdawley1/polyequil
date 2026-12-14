"""
Has the example polymer melt relaxed? A first look with polyequil.

Loads the three Kremer-Grest replicas of the reference set ``kg_N20_k0``
(``trajectories/ex`` of a clone, found by ``polyequil.reference``), then
evaluates three diagnostics over the ensemble, with error bars from the
independent replicas:

1. the squared radius of gyration R_g^2 at every saved frame,
2. the mean-squared internal distance per bond, <R^2(n)> / n, at every
   separation n along the chains, averaged over an early, a middle, and a late
   time window (t >= 1000 tau is taken as equilibrated for these N = 20
   chains; see ``trajectories/ex/README.md``), and
3. the monomer-monomer pair correlation function g(r) in the first and the
   last frame: local packing, unlike chain shape, has relaxed from the start.

Writes ``equilibration.png`` in the package's figure style
(``polyequil.plotting``) and prints a short summary. Run from the
repository root after ``uv sync``::

    uv run python examples/check_equilibration.py

``--data`` and ``--window`` point it at another set of replicas (for example
converted with ``polyequil.io.lammps.convert_lammps``) and their time windows.

Hong-Ye Wang
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
from collections.abc import Sequence
from pathlib import Path

# ----- third party -----
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from numpy.typing import NDArray

# ----- local -----
from polyequil import ExecutionPolicy, TimeResolvedResult, TrajectoryEnsemble, plotting
from polyequil.errors import ValidationError
from polyequil.observables import (
    msid,
    pair_correlation,
    radius_of_gyration,
    window_mean,
)
from polyequil.reference import reference_paths
from polyequil.results import SeparableAxes

# ============================================================
# CONSTANTS
# ============================================================

WINDOWS: tuple[tuple[float, float], ...] = (  # early, middle, late (in tau)
    (0.0, 95.0),
    (100.0, 900.0),
    (1000.0, 5000.0),
)
R_MAX = 3.0  # g(r) range in sigma: the first two neighbour shells
N_BINS = 60

# ============================================================
# ANALYSIS
# ============================================================


def analyse(
    data: Path | None = None,
    *,
    windows: Sequence[tuple[float, float]] = WINDOWS,
    parallel: bool = False,
) -> tuple[TimeResolvedResult, TimeResolvedResult, TimeResolvedResult]:
    """Return R_g^2 at every frame, windowed <R^2(n)>, and g(r) at both ends.

    ``data`` is a folder of replica .h5 files; None (default) loads the
    reference set kg_N20_k0. Raises ``ValidationError`` unless there are at
    least two replicas: the error bars are the spread across replicas.
    """
    paths = reference_paths("kg_N20_k0") if data is None else sorted(data.glob("*.h5"))
    if len(paths) < 2:
        raise ValidationError(
            f"{data} holds {len(paths)} .h5 replica(s); error bars need at least 2"
        )
    ensemble = TrajectoryEnsemble(paths)
    execution = ExecutionPolicy("outer") if parallel else None
    shortest = int(min(ensemble.topology.chain_lengths))
    rg2 = ensemble.evaluate(radius_of_gyration, execution=execution)
    r2 = ensemble.evaluate_windows(
        window_mean,
        windows=windows,
        frame_observable=msid,
        separations=range(1, shortest),  # every n that fits on every chain
        execution=execution,
    )
    first, last = float(rg2.times[0]), float(rg2.times[-1])
    gr = ensemble.evaluate_windows(  # one-frame windows: g(r) costs ~0.1 s a frame
        window_mean,
        windows=[(first, first), (last, last)],
        frame_observable=pair_correlation,
        r_max=R_MAX,
        n_bins=N_BINS,
        execution=execution,
    )
    return rg2, r2, gr


def plot(
    rg2: TimeResolvedResult, r2: TimeResolvedResult, gr: TimeResolvedResult, out: Path
) -> None:
    """Draw R_g^2(t), <R^2(n)>/n per window, and g(r); save to ``out``."""
    with plt.rc_context():  # keep the house style local to this figure
        plotting.use()
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), layout="constrained")
        plot_chain_size(axes[0], axes[1], rg2, r2)
        plot_packing(axes[2], gr)
        fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_chain_size(
    left: Axes, right: Axes, rg2: TimeResolvedResult, r2: TimeResolvedResult
) -> None:
    """Draw R_g^2(t) with the windows shaded, and <R^2(n)>/n for each window."""
    assert rg2.standard_error is not None
    assert r2.standard_error is not None
    left.errorbar(
        rg2.times, rg2.mean, yerr=rg2.standard_error, fmt="o", ms=3,
        c=plotting.SWATCHES["brown"], mfc=plotting.SWATCHES["brown"],
    )  # fmt: skip
    left.set_xscale("symlog", linthresh=10.0)  # t = 0 stays on a log-like axis
    left.set(xlabel=r"time $t$ ($\tau$)", ylabel=r"$R_g^2$ ($\sigma^2$)")
    left.set_title(f"Radius of gyration ({rg2.replica_count} replicas)")
    n = separations(r2)
    for k, ((t0, t1), mean, error) in enumerate(
        zip(r2.times, r2.mean, r2.standard_error, strict=True)
    ):
        label = rf"$t \in [{t0:g}, {t1:g}]\,\tau$"
        left.axvspan(t0, t1, color=f"C{k}", alpha=0.15)  # same colour as its curve
        right.errorbar(
            n, mean / n, yerr=error / n, fmt="o-", ms=4, c=f"C{k}", label=label
        )
    right.set(
        xlabel="bond separation $n$", ylabel=r"$\langle R^2(n)\rangle / n$ ($\sigma^2$)"
    )
    right.set_title("Internal distances per bond")
    right.legend()


def plot_packing(ax: Axes, gr: TimeResolvedResult) -> None:
    """Draw g(r) in the last frame (bold line) and the first (dots on top)."""
    assert isinstance(gr.coordinates, SeparableAxes)  # g(r) bins on one r axis
    r = gr.coordinates.axes[0][1]
    (t_first, _), (t_last, _) = gr.times
    plotting.highlight(ax, r, gr.mean[1], label=rf"$t = {t_last:g}\,\tau$")
    ax.plot(
        r, gr.mean[0], "o", ms=3, c=plotting.accent("navy"), markevery=1, zorder=4,
        label=rf"$t = {t_first:g}\,\tau$",
    )  # fmt: skip
    plotting.refline(ax, y=1.0, label="ideal gas")
    ax.set(xlabel=r"distance $r$ ($\sigma$)", ylabel="$g(r)$")
    ax.set_title("Local packing: pair correlation")
    ax.legend()


def separations(r2: TimeResolvedResult) -> NDArray[np.float64]:
    """Return the bond separations n of a windowed msid result, shape (k,)."""
    assert isinstance(r2.coordinates, SeparableAxes)  # msid bins on one n axis
    return r2.coordinates.axes[0][1]


def summary(r2: TimeResolvedResult) -> str:
    """Return one line per window: <R^2(n)>/n at the largest n, with its s.e."""
    assert r2.standard_error is not None
    n = int(separations(r2)[-1])
    lines = [f"<R^2({n})>/{n} per window (mean ± standard error over replicas):"]
    for (t0, t1), mean, error in zip(r2.times, r2.mean, r2.standard_error, strict=True):
        lines.append(
            f"  t in [{t0:g}, {t1:g}] tau: {mean[-1] / n:.3f} ± {error[-1] / n:.3f}"
        )
    return "\n".join(lines)


# ============================================================
# ENTRY POINT
# ============================================================


def main(argv: Sequence[str] | None = None) -> None:
    """Parse arguments, run the analysis, save the figure, print the summary."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument(
        "--data",
        type=Path,
        help="folder of replica .h5 files (default: the reference set kg_N20_k0)",
    )
    parser.add_argument(
        "--window",
        type=float,
        nargs=2,
        action="append",
        metavar=("T0", "T1"),
        help="time window in tau; repeat for several (default: early, middle, late)",
    )
    parser.add_argument("--out", type=Path, default=Path("equilibration.png"))
    parser.add_argument("--parallel", action="store_true", help="one process per CPU")
    args = parser.parse_args(argv)
    windows = [tuple(w) for w in args.window] if args.window else WINDOWS
    rg2, r2, gr = analyse(args.data, windows=windows, parallel=args.parallel)
    plot(rg2, r2, gr, args.out)
    print(summary(r2), flush=True)
    print(f"Figure written to {args.out}", flush=True)


if __name__ == "__main__":  # required: --parallel starts worker processes
    main()
