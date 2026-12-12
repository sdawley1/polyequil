"""The retained amplitude of the WP8 branches (polyequil.artifact_response.estimate).

Every estimator is checked on frames built in code, without LAMMPS: the
operator's own output (exact), brute-force loops, and the closed forms of
isotropic bonds and freely rotating chains.
"""

import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from polyequil.artifact_response.estimate import (
    SCALES,
    amplitude_measure,
    retained_amplitude,
)
from polyequil.artifacts import align, stiffen
from polyequil.errors import ValidationError
from polyequil.melts.cell.affine import isotropic_bond_order
from tests.conftest import frc_msid, freely_rotating_frame
from tests.strategies import artifact_levels as levels
from tests.strategies import equal_chain_frames
from tests.strategies import stretch_axes as axes

PAIRS = [(operator, scale) for operator, scales in SCALES.items() for scale in scales]


def _chains(frame):
    """Unwrapped positions, shape (n_chains, n_beads, 3)."""
    return frame.unwrapped().reshape(frame.topology.n_chains, -1, 3)


def _brute_force(x, operator, scale, axis):
    """The measures, one chain and one bond at a time."""
    n_chains, n_beads, _ = x.shape
    if scale == "bond" or scale == "angle":
        values = []
        for c in range(n_chains):
            for i in range(n_beads - 1):
                u = x[c, i + 1] - x[c, i]
                u = u / math.sqrt(sum(v * v for v in u))
                if scale == "bond":
                    values.append(1.5 * u[axis] ** 2 - 0.5)
                elif i + 2 < n_beads:
                    w = x[c, i + 2] - x[c, i + 1]
                    w = w / math.sqrt(sum(v * v for v in w))
                    values.append(sum(a * b for a, b in zip(u, w, strict=True)))
        mean = sum(values) / len(values)
        return mean if scale == "bond" else math.log((1 + mean) / (1 - mean))
    along = across = total = 0.0
    for c in range(n_chains):
        r = x[c, -1] - x[c, 0]
        along += r[axis] ** 2 / n_chains
        total += sum(v * v for v in r) / n_chains
        across += sum(r[k] ** 2 for k in range(3) if k != axis) / (2 * n_chains)
    if operator == "align":
        return math.log(along / across) / 3.0
    return math.log(total)


# ----- the measures -----


@pytest.mark.parametrize(("operator", "scale"), PAIRS)
@pytest.mark.parametrize("axis", [0, 2])
def test_measures_are_the_brute_force_loops(operator, scale, axis):
    frame = freely_rotating_frame((9, 9, 9, 9), 0.3, seed=4)
    x = _chains(frame)
    assert amplitude_measure(x, operator, scale, axis=axis) == pytest.approx(
        _brute_force(x, operator, scale, axis), rel=1e-12, abs=1e-12
    )


@given(equal_chain_frames(), levels, axes)
def test_align_is_retained_exactly_on_the_chain_scale(frame, level, axis):
    """(1/3) ln(<R_a^2> / <R_perp^2>) moves by exactly the Hencky strain."""
    before = amplitude_measure(_chains(frame), "align", "chain", axis=axis)
    out = align(frame, level, axis=axis, max_bond=10.0)
    after = amplitude_measure(_chains(out), "align", "chain", axis=axis)
    assert after - before == pytest.approx(level, rel=1e-9, abs=1e-9)


@given(equal_chain_frames(), levels)
def test_stiffen_is_retained_exactly_on_the_angle_scale(frame, level):
    """ln((1 + c) / (1 - c)) moves by exactly lambda: the operator's definition."""
    before = amplitude_measure(_chains(frame), "stiffen", "angle")
    after = amplitude_measure(_chains(stiffen(frame, level)), "stiffen", "angle")
    assert after - before == pytest.approx(level, rel=1e-9, abs=1e-9)


@given(
    equal_chain_frames(),
    st.sampled_from(PAIRS),
    axes,
    hnp.arrays(np.float64, 3, elements=st.floats(-50, 50)),
    st.randoms(use_true_random=False),
)
def test_measures_ignore_translation_and_the_order_of_the_chains(
    frame, pair, axis, shift, random
):
    x = _chains(frame)
    order = list(range(len(x)))
    random.shuffle(order)
    moved = x[order] + shift
    assert amplitude_measure(moved, *pair, axis=axis) == pytest.approx(
        amplitude_measure(x, *pair, axis=axis), rel=1e-9, abs=1e-9
    )


def test_align_of_isotropic_bonds_retains_its_amplitude_on_the_bond_scale():
    """T5-like: isotropic dimers stretched affinely have <P2> = S(lambda) exactly
    in expectation, so the bond estimator gives lambda within its sampling error."""
    rng = np.random.default_rng(7)
    n, level = 200_000, 0.2
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    x = np.stack([np.zeros((n, 3)), u], axis=1)
    factors = np.exp([-level / 2, -level / 2, level])
    stretched = x * factors
    before = amplitude_measure(x, "align", "bond")
    after = amplitude_measure(stretched, "align", "bond")
    s = isotropic_bond_order(level)
    # per-bond paired differences of P2 set the sampling error
    w = stretched[:, 1] / np.linalg.norm(stretched[:, 1], axis=1, keepdims=True)
    d = 1.5 * (w[:, 2] ** 2 - u[:, 2] ** 2)
    error = level / s * d.std() / math.sqrt(n)
    assert level * (after - before) / s == pytest.approx(level, abs=4 * error)


def test_stiffened_freely_rotating_chains_follow_the_closed_form_on_the_chain_scale():
    """T4: stiffen keeps a freely rotating chain one, at the target cosine, so
    ln <R^2(N - 1)> moves by the log ratio of the closed forms.

    Every bond angle of the frame has cosine c exactly (only the torsions are
    random), and stiffen maps it to the target exactly, so the closed forms
    are exact for these chains and the tolerance is the sampling error of
    the measured R^2 alone: 4 standard errors (the seed's draw is 0.9 off)."""
    n_beads, c, level = 20, 0.3, 0.2
    frame = freely_rotating_frame((n_beads,) * 4000, c, seed=11)
    out = stiffen(frame, level)
    x0, x1 = _chains(frame), _chains(out)
    ratio = math.exp(level) * (1 + c) / (1 - c)
    target = (ratio - 1) / (ratio + 1)
    expected = math.log(frc_msid(n_beads - 1, target) / frc_msid(n_beads - 1, c))
    r0 = np.sum((x0[:, -1] - x0[:, 0]) ** 2, axis=1)
    r1 = np.sum((x1[:, -1] - x1[:, 0]) ** 2, axis=1)
    # delta method: the error of ln(mean r1) - ln(mean r0) from the paired chains
    d = r1 / r1.mean() - r0 / r0.mean()
    error = d.std() / math.sqrt(len(d))
    measured = amplitude_measure(x1, "stiffen", "chain") - amplitude_measure(
        x0, "stiffen", "chain"
    )
    assert measured == pytest.approx(expected, abs=4 * error)


def test_measures_refuse_what_they_cannot_measure():
    x = _chains(freely_rotating_frame((5, 5), 0.3, seed=1))
    with pytest.raises(ValidationError, match="operator"):
        amplitude_measure(x, "shear", "chain")
    with pytest.raises(ValidationError, match="scale"):
        amplitude_measure(x, "align", "angle")
    with pytest.raises(ValidationError, match="axis"):
        amplitude_measure(x, "align", "chain", axis=3)
    with pytest.raises(ValidationError, match="shape"):
        amplitude_measure(x[0], "align", "chain")
    bad = x.copy()
    bad[1, 2, 0] = np.inf
    with pytest.raises(ValidationError, match=r"chain 1, bead 2.*inf"):
        amplitude_measure(bad, "align", "chain")
    straight = np.zeros((1, 4, 3))
    straight[0, :, 0] = np.arange(4.0)
    with pytest.raises(ValidationError, match=r"not finite .*\(got nan\)"):
        amplitude_measure(straight, "align", "chain")  # no transverse extent
    with pytest.raises(ValidationError, match="not finite"):  # every angle straight
        amplitude_measure(straight, "stiffen", "angle")
    closed = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])
    with pytest.raises(ValidationError, match="not finite"):  # R^2 = 0 (D-071)
        amplitude_measure(closed, "stiffen", "chain")
    with pytest.raises(ValidationError, match="angle"):
        amplitude_measure(np.array([[[0.0, 0, 0], [1, 0, 0]]] * 2), "stiffen", "angle")


# ----- the paired estimate over parents -----


@given(
    hnp.arrays(np.float64, st.integers(2, 12), elements=st.floats(-5, 5)),
    st.data(),
    levels,
)
def test_retained_amplitude_is_the_paired_difference(base, data, level):
    shift = data.draw(hnp.arrays(np.float64, base.shape, elements=st.floats(-1, 1)))
    offset = data.draw(st.floats(-100, 100))
    for operator, scale in PAIRS:
        factor = level / isotropic_bond_order(level) if scale == "bond" else 1.0
        got = retained_amplitude(base + shift, base, operator, scale, level)
        d = factor * shift
        assert float(got.value) == pytest.approx(d.mean(), abs=1e-9)
        se = d.std(ddof=1) / math.sqrt(len(d))
        assert float(got.error) == pytest.approx(se, rel=1e-9, abs=1e-12)
        # a per-parent offset common to both branches cancels
        same = retained_amplitude(
            base + shift + offset, base + offset, operator, scale, level
        )
        assert float(same.value) == pytest.approx(float(got.value), abs=1e-6)


def test_retained_amplitude_by_hand():
    got = retained_amplitude([1.0, 2.0, 4.0], [0.0, 0.0, 1.0], "stiffen", "angle", 0.1)
    assert (float(got.value), float(got.error) ** 2) == pytest.approx((2.0, 1 / 3))


@pytest.mark.parametrize(
    ("args", "match"),
    [
        (([1.0, 2.0], [0.0, 0.0], "align", "bond", 0.0), "amplitude"),
        (([1.0, 2.0], [0.0, 0.0], "align", "bond", -0.1), "amplitude"),
        (([1.0, 2.0], [0.0, 0.0], "align", "bond", float("nan")), "amplitude"),
        (([1.0], [0.0], "align", "chain", 0.1), "2 parents"),
        (([1.0, 2.0], [0.0], "align", "chain", 0.1), "same shape"),
        (([[1.0, 2.0]], [[0.0, 0.0]], "align", "chain", 0.1), "one value per parent"),
        (([1.0, 2.0], [0.0, 0.0], "stiffen", "bond", 0.1), "scale"),
    ],
)
def test_retained_amplitude_refuses_bad_input(args, match):
    with pytest.raises(ValidationError, match=match):
        retained_amplitude(*args)
