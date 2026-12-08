"""
House plotting style for polyequil figures (needs the ``plot`` extra).

One palette, built only from the 17 colors of the blue_orange gradient (navy ->
blue -> warm white -> orange -> rust), a matplotlib style sheet, and TeX Gyre
Heros, a free Helvetica clone shipped with the package (GUST Font License, in
``fonts/``), so figures look the same on every machine. Importing this module
changes nothing; :func:`use` applies the style.

How to use the colors:

- Unordered series (preparations, methods): ``PALETTES["base"]``, the default
  line cycle, in its fixed order navy, orange, sky, rust. At most four; more
  series go into small multiples, never a made-up fifth color.
- Ordered series (stiffness, chain length, time windows): one family, dark to
  light, ``PALETTES["blues"]`` or ``PALETTES["oranges"]``.
- Two groups of two (e.g. two stiffnesses x two preparations):
  ``PALETTES["paired"]``, a blue and an orange pair.
- Magnitudes on a grid: ``polyequil_blues`` or ``polyequil_oranges``. Signed
  data (differences, z-scores): ``polyequil_blue_orange`` with
  ``matplotlib.colors.TwoSlopeNorm(vcenter=0)``, so zero is the warm white.

The colors were checked with OKLab color differences (x 100) on white: every
pair of ``base`` is at least 19.1 apart for normal vision and 16.8 under
simulated protan/deutan color blindness, and each has at least 3:1 contrast
against white; ``tests/test_plotting.py`` keeps it so.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
from pathlib import Path
from typing import Any

# ----- third party -----
from numpy.typing import ArrayLike

# ----- local -----
from polyequil.errors import ValidationError

INSTALL_HINT = (
    "polyequil.plotting needs matplotlib; install it with "
    "`pip install 'polyequil[plot]'` (or `uv sync`, which includes it)"
)

try:
    import matplotlib as mpl
    from cycler import Cycler, cycler
    from matplotlib import font_manager
    from matplotlib import style as mpl_style
    from matplotlib.axes import Axes
    from matplotlib.colors import LinearSegmentedColormap, to_hex
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    from matplotlib.text import Annotation, Text
except ImportError as error:
    raise ImportError(INSTALL_HINT) from error

__all__ = [
    "ACCENTS",
    "BLUE_ORANGE",
    "COLORMAPS",
    "FONT_FAMILY",
    "NEUTRALS",
    "PALETTES",
    "STYLE_FILE",
    "SWATCHES",
    "accent",
    "colors",
    "context",
    "highlight",
    "note",
    "refline",
    "span",
    "star",
    "use",
    "use_cycle",
]

# ============================================================
# CONSTANTS
# ============================================================

# The blue_orange gradient, blue end -> orange end, warm white at index 8.
# Every color in this module is one of these.
BLUE_ORANGE: tuple[str, ...] = (
    "#273FBA", "#3450DF", "#4E67E2", "#687DE6", "#8193EA", "#9BAAEE",
    "#B6C1F2", "#D4DAF3", "#F4F3F3", "#F5D2BB", "#F3B088", "#F08E5A",
    "#E96B2B", "#CB5C24", "#AE4E1E", "#924117", "#763411",
)  # fmt: skip
_B = BLUE_ORANGE
_MIDDLE = 8

SWATCHES: dict[str, str] = {
    "navy": _B[0],
    "blue": _B[2],
    "sky": _B[3],
    "periwinkle": _B[4],
    "ice": _B[7],
    "white": _B[8],  # neutral middle; invisible as a line on white
    "peach": _B[10],
    "orange": _B[12],
    "copper": _B[14],
    "rust": _B[15],
    "brown": _B[16],
}

COLORMAPS: dict[str, tuple[str, ...]] = {
    # diverging: navy -> warm white -> brown; centre it with TwoSlopeNorm
    "polyequil_blue_orange": _B,
    # sequential, light -> dark (low values pale)
    "polyequil_blues": _B[_MIDDLE::-1],
    "polyequil_oranges": _B[_MIDDLE:],
    # dark -> light, only the steps that read as lines on white (>= 2.8:1)
    "polyequil_blues_lines": _B[0:5],
    "polyequil_oranges_lines": _B[16:11:-1],
}

PALETTES: dict[str, tuple[str, ...]] = {
    # default cycle, fixed order, for unordered series: navy, orange, sky, rust
    "base": (_B[0], _B[12], _B[3], _B[15]),
    # ordered series within one family, dark -> light
    "blues": (_B[0], _B[2], _B[4]),
    "oranges": (_B[16], _B[14], _B[12]),
    # light/dark pairs: blue pair, then orange pair
    "paired": (_B[3], _B[0], _B[12], _B[15]),
    # pale step of each base color, for bands under the matching line only
    "soft": (_B[5], _B[10], _B[7], _B[11]),
}

# One accent per figure, two at most; context lines stay pale blue.
ACCENTS: dict[str, str] = {"orange": _B[12], "navy": _B[0], "rust": _B[15]}
NEUTRALS: tuple[str, ...] = (_B[7], _B[6], _B[5])  # context lines, light -> dark

FONT_FAMILY = "TeX Gyre Heros"
STYLE_FILE = Path(__file__).with_name("polyequil.mplstyle")
_FONT_DIR = Path(__file__).with_name("fonts")
_LINESTYLES = ("-", "--", "-.", ":")
_MARKERS = ("o", "s", "^", "D")

# ============================================================
# PUBLIC API
# ============================================================


def use() -> None:
    """Apply the polyequil style: font, colormaps, style sheet, line cycle.

    Registers the bundled TeX Gyre Heros fonts and the ``polyequil_*``
    colormaps with matplotlib (each once per process), then applies
    ``polyequil.mplstyle``. Changes matplotlib's global settings; wrap the call
    in ``matplotlib.rc_context()`` to keep the change local.

    Examples
    --------
    >>> import matplotlib
    >>> from polyequil import plotting
    >>> with matplotlib.rc_context():
    ...     plotting.use()
    ...     print(matplotlib.rcParams["font.family"][0])
    ...     print(matplotlib.rcParams["image.cmap"])
    TeX Gyre Heros
    polyequil_blues
    """
    known = {entry.fname for entry in font_manager.fontManager.ttflist}
    for font in sorted(_FONT_DIR.glob("*.otf")):
        if str(font) not in known:
            font_manager.fontManager.addfont(str(font))
    for name in COLORMAPS:
        if name not in mpl.colormaps:
            cmap = _colormap(name)
            mpl.colormaps.register(cmap)
            mpl.colormaps.register(cmap.reversed())
    mpl_style.use(STYLE_FILE)
    mpl.rcParams["image.cmap"] = "polyequil_blues"


def use_cycle(name: str, *, cues: bool = True) -> None:
    """Set the default line cycle to one of :data:`PALETTES`.

    Affects axes created afterwards; for an existing axes call
    ``ax.set_prop_cycle(matplotlib.rcParams["axes.prop_cycle"])``.

    Parameters
    ----------
    name : str
        A key of :data:`PALETTES`, e.g. ``"base"``, ``"blues"``, ``"paired"``.
    cues : bool
        Also cycle line style and marker with the color (default), so lines
        stay distinguishable in grayscale. ``False`` gives plain solid lines.

    Raises
    ------
    ValidationError
        If ``name`` is not a palette.

    Examples
    --------
    >>> import matplotlib
    >>> from polyequil import plotting
    >>> with matplotlib.rc_context():
    ...     plotting.use_cycle("blues")
    ...     cycle = matplotlib.rcParams["axes.prop_cycle"].by_key()
    >>> cycle["color"] == list(plotting.PALETTES["blues"])
    True
    >>> cycle["linestyle"]
    ['-', '--', '-.']
    """
    if name not in PALETTES:
        raise ValidationError(f"unknown palette {name!r}; choose from {list(PALETTES)}")
    palette = PALETTES[name]
    n = len(palette)
    assert n <= len(_LINESTYLES), "every palette has a line style per color"
    cycle: Cycler[str, Any] = cycler(color=list(palette))
    if cues:
        # the two lines of a pair share a style and marker
        step = 2 if name == "paired" else 1
        cycle += cycler(
            linestyle=[_LINESTYLES[i // step] for i in range(n)],
            marker=[_MARKERS[i // step] for i in range(n)],
        )
        cycle += cycler(markevery=[0.1] * n)
    mpl.rcParams["axes.prop_cycle"] = cycle


def colors(name: str, n: int) -> list[str]:
    """Return n evenly spaced hex colors from one of :data:`COLORMAPS`.

    Parameters
    ----------
    name : str
        A key of :data:`COLORMAPS`.
    n : int
        Number of colors, at least 1. The first and last are the colormap's
        ends; a single color is its first.

    Returns
    -------
    list[str]
        Lowercase ``#rrggbb`` strings, first to last.

    Raises
    ------
    ValidationError
        If ``name`` is not a colormap or ``n`` is below 1.

    Examples
    --------
    Four ordered line colors, dark to light:

    >>> from polyequil import plotting
    >>> plotting.colors("polyequil_blues_lines", 4)[0]
    '#273fba'
    >>> plotting.colors("polyequil_blue_orange", 3)
    ['#273fba', '#f4f3f3', '#763411']
    """
    if name not in COLORMAPS:
        raise ValidationError(
            f"unknown colormap {name!r}; choose from {list(COLORMAPS)}"
        )
    if n < 1:
        raise ValidationError(f"n must be at least 1, got {n}")
    cmap = _colormap(name)
    if n == 1:
        return [to_hex(cmap(0.0))]
    return [to_hex(cmap(i / (n - 1))) for i in range(n)]


def accent(which: str | int = "orange") -> str:
    """Return the hex color of an accent by name or rank (1, 2, 3).

    Parameters
    ----------
    which : str or int
        A key of :data:`ACCENTS` or :data:`SWATCHES`, or the rank of an accent
        (1 = orange, 2 = navy, 3 = rust).

    Returns
    -------
    str
        The ``#RRGGBB`` color.

    Raises
    ------
    ValidationError
        If ``which`` names no accent or swatch, or the rank is not 1-3.

    Examples
    --------
    >>> from polyequil.plotting import accent
    >>> accent(), accent(2), accent("sky")
    ('#E96B2B', '#273FBA', '#687DE6')
    """
    if isinstance(which, int):
        if not 1 <= which <= len(ACCENTS):
            raise ValidationError(f"accent rank must be 1-{len(ACCENTS)}, got {which}")
        return list(ACCENTS.values())[which - 1]
    named = ACCENTS | SWATCHES
    if which not in named:
        raise ValidationError(f"unknown accent {which!r}; choose from {list(named)}")
    return named[which]


def context(
    ax: Axes, x: ArrayLike, y: ArrayLike, *, shade: int = 0, label: str | None = None
) -> Line2D:
    """Plot a thin pale-blue background line (no markers, cycle untouched).

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to draw on.
    x, y : array_like
        Line coordinates.
    shade : int
        Which of the three :data:`NEUTRALS` to use (light to dark), so several
        context lines stay distinguishable.
    label : str or None
        Legend label.

    Returns
    -------
    matplotlib.lines.Line2D
        The line.

    Raises
    ------
    ValidationError
        If ``shade`` is not 0, 1 or 2.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> from polyequil.plotting import NEUTRALS, context
    >>> fig, ax = plt.subplots()
    >>> context(ax, [0, 1], [0, 1], shade=1).get_color() == NEUTRALS[1]
    True
    >>> plt.close(fig)
    """
    if not 0 <= shade < len(NEUTRALS):
        raise ValidationError(f"shade must be 0-{len(NEUTRALS) - 1}, got {shade}")
    (line,) = ax.plot(
        x, y, color=NEUTRALS[shade], linestyle="-", linewidth=1.1, marker="",
        zorder=1.5, label=label,
    )  # fmt: skip
    return line


def highlight(
    ax: Axes,
    x: ArrayLike,
    y: ArrayLike,
    *,
    color: str | int = "orange",
    label: str | None = None,
) -> Line2D:
    """Plot the line a figure is about: bold, accent-colored, no markers.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to draw on.
    x, y : array_like
        Line coordinates.
    color : str or int
        Accent name or rank (see :func:`accent`).
    label : str or None
        Legend label.

    Returns
    -------
    matplotlib.lines.Line2D
        The line.

    Raises
    ------
    ValidationError
        If ``color`` is not an accent (from :func:`accent`).

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> from polyequil.plotting import highlight
    >>> fig, ax = plt.subplots()
    >>> highlight(ax, [0, 1], [0, 1], color="navy").get_color()
    '#273FBA'
    >>> plt.close(fig)
    """
    (line,) = ax.plot(
        x, y, color=accent(color), linestyle="-", linewidth=2.2, marker="",
        zorder=3, label=label,
    )  # fmt: skip
    return line


def span(
    ax: Axes,
    x0: float,
    x1: float,
    *,
    color: str | int = "navy",
    alpha: float = 0.12,
    label: str | None = None,
) -> Rectangle:
    """Shade the x range [x0, x1], e.g. a plateau window.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to draw on.
    x0, x1 : float
        Ends of the range, in data units, with x0 <= x1.
    color : str or int
        Accent name or rank (see :func:`accent`).
    alpha : float
        Opacity, in (0, 1].
    label : str or None
        Legend label.

    Returns
    -------
    matplotlib.patches.Rectangle
        The shaded region.

    Raises
    ------
    ValidationError
        If x0 > x1, ``alpha`` is outside (0, 1], or ``color`` is not an accent.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> from polyequil.plotting import span
    >>> fig, ax = plt.subplots()
    >>> round(span(ax, 2.0, 5.0).get_alpha(), 2)
    0.12
    >>> plt.close(fig)
    """
    if x0 > x1:
        raise ValidationError(f"x0 must not exceed x1, got {x0} > {x1}")
    if not 0.0 < alpha <= 1.0:
        raise ValidationError(f"alpha must be in (0, 1], got {alpha}")
    return ax.axvspan(
        x0, x1, color=accent(color), alpha=alpha, linewidth=0, zorder=0.5,
        label=label,
    )  # fmt: skip


def refline(
    ax: Axes,
    *,
    y: float | None = None,
    x: float | None = None,
    color: str | int = "navy",
    label: str | None = None,
) -> Line2D:
    """Draw a dashed reference line, horizontal at ``y`` or vertical at ``x``.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to draw on.
    y, x : float or None
        Give exactly one: the height of a horizontal line or the position of a
        vertical one, in data units.
    color : str or int
        Accent name or rank (see :func:`accent`).
    label : str or None
        Legend label.

    Returns
    -------
    matplotlib.lines.Line2D
        The line.

    Raises
    ------
    ValidationError
        If not exactly one of ``x`` and ``y`` is given, or ``color`` is not an
        accent.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> from polyequil.plotting import refline
    >>> fig, ax = plt.subplots()
    >>> refline(ax, y=1.0).get_linestyle()
    '--'
    >>> plt.close(fig)
    """
    if (x is None) == (y is None):
        raise ValidationError(f"give exactly one of x and y, got x={x}, y={y}")
    c = accent(color)
    if y is not None:
        return ax.axhline(
            y, color=c, linestyle="--", linewidth=1.6, zorder=2.5, label=label
        )
    assert x is not None
    return ax.axvline(
        x, color=c, linestyle="--", linewidth=1.6, zorder=2.5, label=label
    )


def note(
    ax: Axes,
    text: str,
    xy: tuple[float, float],
    *,
    xytext: tuple[float, float] | None = None,
    color: str | int = "orange",
) -> Text:
    """Write a bold accent-colored label at ``xy``, or at ``xytext`` with an arrow.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to draw on.
    text : str
        The label.
    xy : tuple of float
        Point labelled, in data units.
    xytext : tuple of float or None
        Where the text goes; if given, an arrow points from it to ``xy``.
    color : str or int
        Accent name or rank (see :func:`accent`).

    Returns
    -------
    matplotlib.text.Text
        The label (an :class:`~matplotlib.text.Annotation` when it has an
        arrow).

    Raises
    ------
    ValidationError
        If ``color`` is not an accent.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> from polyequil.plotting import note
    >>> fig, ax = plt.subplots()
    >>> note(ax, "plateau", (1.0, 2.0), xytext=(3.0, 4.0)).get_text()
    'plateau'
    >>> plt.close(fig)
    """
    c = accent(color)
    if xytext is None:
        return ax.text(*xy, text, color=c, fontweight="bold", ha="center")
    annotation: Annotation = ax.annotate(
        text, xy=xy, xytext=xytext, color=c, fontweight="bold", ha="center",
        va="center", arrowprops={"arrowstyle": "-|>", "color": c, "lw": 1.6},
    )  # fmt: skip
    return annotation


def star(
    ax: Axes,
    x: ArrayLike,
    y: ArrayLike,
    *,
    color: str | int = "orange",
    filled: bool = False,
    label: str | None = None,
) -> Line2D:
    """Mark one or more points with a star, outside the line cycle.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to draw on.
    x, y : array_like
        Point coordinates.
    color : str or int
        Accent name or rank (see :func:`accent`).
    filled : bool
        Fill the star with the color; by default it is hollow (white fill),
        like the line markers.
    label : str or None
        Legend label.

    Returns
    -------
    matplotlib.lines.Line2D
        The markers.

    Raises
    ------
    ValidationError
        If ``color`` is not an accent.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> from polyequil.plotting import star
    >>> fig, ax = plt.subplots()
    >>> star(ax, 1.0, 2.0).get_marker()
    '*'
    >>> plt.close(fig)
    """
    c = accent(color)
    (line,) = ax.plot(
        x, y, linestyle="none", marker="*", markersize=17, color=c,
        markevery=1,  # every point: the style's 0.1 hides a one-point line
        markerfacecolor=c if filled else "white",
        markeredgecolor="white" if filled else c,
        markeredgewidth=0.8 if filled else 2.2, zorder=5, clip_on=False,
        label=label,
    )  # fmt: skip
    return line


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _colormap(name: str) -> LinearSegmentedColormap:
    """Return a fresh, unregistered colormap built from ``COLORMAPS[name]``."""
    # 257 entries put every stop of a 17-, 9- or 5-stop map on an exact entry,
    # so colors() returns the gradient's own hex values at the stops.
    return LinearSegmentedColormap.from_list(name, list(COLORMAPS[name]), N=257)
