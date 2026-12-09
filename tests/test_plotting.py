"""WP13: the house plotting style (polyequil.plotting)."""

import itertools
import math
import subprocess
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pytest
from hypothesis import given
from hypothesis import strategies as st
from matplotlib import font_manager

from polyequil import plotting
from polyequil.errors import ValidationError


@pytest.fixture(autouse=True)
def _isolated_rcparams():
    """use() and use_cycle() change global matplotlib settings; undo them."""
    with mpl.rc_context():
        yield
    plt.close("all")


# ----- independent color science (references for the palette claims) -----

# Machado, Oliveira & Fernandes (2009), severity 1.0, on linear RGB.
CVD = {
    "protan": (
        (0.152286, 1.052583, -0.204868),
        (0.114503, 0.786281, 0.099216),
        (-0.003882, -0.048116, 1.051998),
    ),
    "deutan": (
        (0.367322, 0.860646, -0.227968),
        (0.280085, 0.672501, 0.047413),
        (-0.011820, 0.042940, 0.968881),
    ),
}


def linear_rgb(hex_color):
    channels = [int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    return [
        c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels
    ]


def oklab(rgb):
    r, g, b = rgb
    lms = (
        0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b,
        0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b,
        0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b,
    )
    l_, m_, s_ = (v ** (1 / 3) for v in lms)
    return (
        0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
    )


def delta_e(a, b, deficiency=None):
    """OKLab distance x 100, optionally under simulated color blindness."""

    def seen(hex_color):
        rgb = linear_rgb(hex_color)
        if deficiency is None:
            return oklab(rgb)
        m = CVD[deficiency]
        sim = [
            min(1.0, max(0.0, sum(m[i][j] * rgb[j] for j in range(3))))
            for i in range(3)
        ]
        return oklab(sim)

    return 100 * math.dist(seen(a), seen(b))


def contrast_on_white(hex_color):
    r, g, b = linear_rgb(hex_color)
    return 1.05 / (0.2126 * r + 0.7152 * g + 0.0722 * b + 0.05)


# ----- palette -----


def test_every_color_comes_from_the_gradient():
    used = [*plotting.SWATCHES.values(), *plotting.ACCENTS.values(), *plotting.NEUTRALS]
    used += [c for palette in plotting.PALETTES.values() for c in palette]
    used += [c for stops in plotting.COLORMAPS.values() for c in stops]
    assert set(used) <= set(plotting.BLUE_ORANGE)
    assert len(plotting.BLUE_ORANGE) == 17


def test_base_palette_is_distinguishable():
    """The docstring's claims: every pair >= 15 apart (normal vision) and >= 8
    under protan/deutan simulation; every color >= 3:1 against white."""
    base = plotting.PALETTES["base"]
    for a, b in itertools.combinations(base, 2):
        assert delta_e(a, b) >= 19.1 - 0.05
        assert min(delta_e(a, b, "protan"), delta_e(a, b, "deutan")) >= 16.8 - 0.05
    assert min(contrast_on_white(c) for c in base) >= 3.0


@pytest.mark.parametrize("name", ["blues", "oranges"])
def test_ordered_palettes_get_lighter(name):
    lightness = [oklab(linear_rgb(c))[0] for c in plotting.PALETTES[name]]
    assert all(b - a >= 0.06 for a, b in itertools.pairwise(lightness))


# ----- colors() -----


def test_colors_ends_are_the_gradient_stops():
    for name, stops in plotting.COLORMAPS.items():
        assert plotting.colors(name, 2) == [stops[0].lower(), stops[-1].lower()]
    assert plotting.colors("polyequil_blue_orange", 3)[1] == "#f4f3f3"


@given(name=st.sampled_from(sorted(plotting.COLORMAPS)), n=st.integers(1, 64))
def test_colors_property(name, n):
    """n hex colors, starting at the first stop; one-hue maps stay monotone."""
    out = plotting.colors(name, n)
    assert len(out) == n
    assert all(len(c) == 7 and c.startswith("#") for c in out)
    assert out[0] == plotting.COLORMAPS[name][0].lower()
    if name != "polyequil_blue_orange":
        lightness = [oklab(linear_rgb(c))[0] for c in out]
        steps = [b - a for a, b in itertools.pairwise(lightness)]
        assert all(s >= -1e-3 for s in steps) or all(s <= 1e-3 for s in steps)


@pytest.mark.parametrize(
    ("name", "n"),
    [("polyequil_reds", 3), ("polyequil_blues", 0), ("polyequil_blues", -2)],
)
def test_colors_rejects_bad_input(name, n):
    with pytest.raises(ValidationError):
        plotting.colors(name, n)


# ----- use() and use_cycle() -----


def test_use_applies_font_colormaps_and_cycle():
    plotting.use()
    family = mpl.rcParams["font.family"]
    font = font_manager.findfont(font_manager.FontProperties(family=family))
    assert Path(font).parent == Path(plotting.__file__).with_name("fonts")
    assert mpl.rcParams["image.cmap"] == "polyequil_blues"
    for name in plotting.COLORMAPS:
        assert name in mpl.colormaps
        assert f"{name}_r" in mpl.colormaps
    cycle = mpl.rcParams["axes.prop_cycle"].by_key()["color"]
    assert [c.lstrip("#").upper() for c in cycle] == [
        c.lstrip("#").upper() for c in plotting.PALETTES["base"]
    ]


def test_use_is_idempotent():
    plotting.use()
    count = len(font_manager.fontManager.ttflist)
    plotting.use()
    assert len(font_manager.fontManager.ttflist) == count


@pytest.mark.parametrize("ext", ["png", "pdf", "svg"])
def test_figure_renders_without_missing_glyphs(tmp_path, ext):
    """Warnings are errors here, so a glyph TeX Gyre Heros lacks (the angle
    brackets) must be filled by DejaVu Sans rather than warned about."""
    plotting.use()
    fig, ax = plt.subplots()
    ax.plot([1, 2, 3], label="k_θ = 1.5")
    ax.set(title="⟨R²(n)⟩ / n (σ²)", xlabel="t (τ)")
    ax.legend()
    fig.savefig(tmp_path / f"figure.{ext}")
    assert (tmp_path / f"figure.{ext}").stat().st_size > 0


def test_use_cycle_paired_shares_style_within_a_pair():
    plotting.use_cycle("paired")
    cycle = mpl.rcParams["axes.prop_cycle"].by_key()
    assert cycle["color"] == list(plotting.PALETTES["paired"])
    assert cycle["linestyle"] == ["-", "-", "--", "--"]
    assert cycle["marker"] == ["o", "o", "s", "s"]


def test_use_cycle_without_cues_is_color_only():
    plotting.use_cycle("oranges", cues=False)
    assert set(mpl.rcParams["axes.prop_cycle"].by_key()) == {"color"}


def test_use_cycle_rejects_unknown_palette():
    with pytest.raises(ValidationError, match="greens"):
        plotting.use_cycle("greens")


# ----- accent helpers -----


@pytest.mark.parametrize("which", [0, 4, "teal"])
def test_accent_rejects_unknown(which):
    with pytest.raises(ValidationError):
        plotting.accent(which)


def test_helpers_draw_with_accent_colors():
    _, ax = plt.subplots()
    assert plotting.highlight(ax, [0, 1], [0, 1]).get_color() == plotting.accent(1)
    assert plotting.refline(ax, x=0.5, color=3).get_color() == plotting.accent(3)
    star = plotting.star(ax, [0.5], [0.5], filled=True)
    assert star.get_markerfacecolor() == plotting.accent("orange")
    assert plotting.note(ax, "here", (0.5, 0.5)).get_text() == "here"
    assert plotting.span(ax, 0.0, 0.0).get_alpha() == pytest.approx(0.12)


def test_star_shows_a_single_point_under_the_style():
    """The style's markevery=0.1 would hide the marker of a one-point line."""
    plotting.use()
    _, ax = plt.subplots()
    assert plotting.star(ax, 1.0, 2.0).get_markevery() == 1


@pytest.mark.parametrize(
    "call",
    [
        lambda ax: plotting.context(ax, [0], [0], shade=3),
        lambda ax: plotting.span(ax, 2.0, 1.0),
        lambda ax: plotting.span(ax, 0.0, 1.0, alpha=0.0),
        lambda ax: plotting.refline(ax),
        lambda ax: plotting.refline(ax, x=1.0, y=1.0),
    ],
)
def test_helpers_reject_bad_input(call):
    _, ax = plt.subplots()
    with pytest.raises(ValidationError):
        call(ax)


# ----- optional extra -----


def test_import_without_matplotlib_names_the_extra():
    code = (
        "import sys; sys.modules['matplotlib'] = None\n"
        "try:\n    import polyequil.plotting\n"
        "except ImportError as e:\n    print(e)\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout
    assert "polyequil[plot]" in out
